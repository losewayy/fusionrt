#pragma once

#include "cuda_dispatch.h"
#include "cuda_moe_prefill.h"
#include "../core/global_expert_arena.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace fusionrt {

// Phase-shared elastic slot borrowing for large-T prefill. During a long
// prefill the coldest tail of the L1 resident range is repurposed in place (no
// cudaMalloc/cudaFree) as one or two streaming windows for whole-layer
// grouped MMQ / FP4 windows; the hot prefix keeps its slots. Leaving prefill
// restores the borrowed range and reports the exact displaced gids (hottest
// first) so the owner can background-refill them from L2 pinned RAM.
struct ElasticSlotPlan {
    static constexpr int kRingCount = 2;

    struct Range {
        int begin = 0;  // first borrowed L1 slot
        int end = 0;    // one past the last borrowed L1 slot

        constexpr int slots() const { return end - begin; }
        constexpr bool empty() const { return end <= begin; }
        constexpr bool contains(int slot) const { return slot >= begin && slot < end; }
        constexpr bool overlaps(const Range& other) const { return begin < other.end && other.begin < end; }
    };

    bool active = false;
    int l1_slots = 0;
    int borrow_begin = 0;  // the hot prefix is [0, borrow_begin)
    std::array<Range, kRingCount> rings{};

    Range borrowed() const { return {borrow_begin, active ? l1_slots : borrow_begin}; }
    int borrowed_slots() const { return active ? l1_slots - borrow_begin : 0; }
    int window_count() const { return active ? (rings[1].empty() ? 1 : kRingCount) : 0; }
};

// Backend-agnostic state machine. The arena's slot table stays authoritative;
// only the physical VRAM behind the borrowed slots is repurposed. The caller
// must suspend arena swap planning while a borrow is active so the slot table
// snapshot taken on enter stays exact.
class ElasticSlotBorrower {
public:
    struct Config {
        int min_prefill_tokens = 256;  // short prompts never borrow
        double min_fraction = 0.5;     // coldest tail clamp (spec: 50%-70%)
        double max_fraction = 0.7;
    };

    struct LeaveResult {
        bool released = false;
        ElasticSlotPlan::Range restored{};
        std::vector<int32_t> refill_list;  // displaced gids, hottest first
    };

    ElasticSlotBorrower() = default;
    explicit ElasticSlotBorrower(GlobalExpertArena& arena)
        : ElasticSlotBorrower(arena, Config{}) {}
    explicit ElasticSlotBorrower(GlobalExpertArena& arena, Config config)
        : arena_(&arena), config_(config) {}

    void bind(GlobalExpertArena& arena) { arena_ = &arena; }
    const Config& config() const { return config_; }
    bool active() const { return plan_.active; }
    const ElasticSlotPlan& plan() const { return plan_; }

    // Borrows the coldest tail of the L1 range for a double-buffered streaming
    // ring. Returns false (leaving state untouched) for short prompts, missing
    // arenas or a second enter while already active.
    bool enter_prefill(int token_count, double borrow_fraction = 0.6) {
        if (!arena_ || !std::isfinite(borrow_fraction)) return false;
        const int l1 = arena_->l1_slots();
        if (l1 < 4) return false;
        const double fraction = std::clamp(borrow_fraction, config_.min_fraction, config_.max_fraction);
        const int borrow = static_cast<int>(std::lround(fraction * static_cast<double>(l1)));
        return enter_prefill_slots(token_count, std::clamp(borrow, 0, l1 - 1));
    }

    bool enter_prefill_slots(int token_count, int borrow, int windows = ElasticSlotPlan::kRingCount) {
        if (plan_.active || !arena_ || !arena_->initialized() ||
            token_count < config_.min_prefill_tokens ||
            windows < 1 || windows > ElasticSlotPlan::kRingCount || borrow < windows)
            return false;
        const int l1 = arena_->l1_slots();
        if (borrow >= l1) return false;  // Preserve a nonempty fixed hot region.
        const int begin = l1 - borrow;

        std::vector<std::pair<double, int32_t>> displaced;
        displaced.reserve(static_cast<size_t>(borrow));
        for (int slot = begin; slot < l1; ++slot) {
            const int32_t gid = arena_->slot_expert(slot);
            if (gid < 0) return false;  // stale table: refuse rather than guess
            displaced.emplace_back(arena_->placement_heat(gid), gid);
        }
        std::sort(displaced.begin(), displaced.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.first != rhs.first) return lhs.first > rhs.first;
            return lhs.second < rhs.second;
        });

        ElasticSlotPlan next;
        next.active = true;
        next.l1_slots = l1;
        next.borrow_begin = begin;
        const int first_end = begin + borrow / windows;
        next.rings[0] = {begin, first_end};
        if (windows == 2) next.rings[1] = {first_end, l1};

        refill_gids_.clear();
        refill_gids_.reserve(displaced.size());
        for (const auto& entry : displaced) refill_gids_.push_back(entry.second);
        plan_ = next;
        return true;
    }

    // Restores the borrowed range and returns the displaced gids for background
    // refill. A second leave while inactive is rejected cleanly.
    LeaveResult leave_prefill() {
        LeaveResult result;
        if (!plan_.active) return result;
        result.released = true;
        result.restored = plan_.borrowed();
        result.refill_list = std::move(refill_gids_);
        refill_gids_.clear();
        plan_ = ElasticSlotPlan{};
        return result;
    }

private:
    GlobalExpertArena* arena_ = nullptr;
    Config config_{};
    ElasticSlotPlan plan_{};
    std::vector<int32_t> refill_gids_;  // already ordered hottest-first
};

}  // namespace fusionrt

#ifdef FUSIONRT_ENABLE_CUDA
#include <map>
#include <memory>

namespace fusionrt {

// Elastic MoE expert pool planned next to the fixed resident prefix. The same
// device bytes serve two states without reallocation:
//  - Resident (decode/verify): per-layer slices cache hot cold-experts. The
//    host keeps the authoritative copy, so eviction never writes back.
//  - Stream (large-T prefill): the pool becomes one or two whole-layer upload
//    windows. A private copy stream double-buffers layer L+1 while the compute
//    stream runs layer L's grouped MMQ over fixed residents plus the window.
struct MoeWindowPlan {
    size_t pool_bytes = 0;
    int windows = 1;      // 2 when the pool holds two missing-layer images
    int layer_count = 0;  // MoE layers with cold experts (resident slices)
};

// Minimum rows before whole-layer streaming beats the CPU complement: the
// upload must cost less than the CPU time it replaces. Falls back to a
// conservative block when bandwidths are unknown.
int moe_stream_min_rows(const CostHardware& hw, size_t upload_bytes, size_t expert_stride,
                        int top_k, int minimum_rows);

class CudaMoeWindow {
public:
    CudaMoeWindow(CudaContext& ctx, const MoeWindowPlan& plan);
    ~CudaMoeWindow();
    CudaMoeWindow(const CudaMoeWindow&) = delete;
    CudaMoeWindow& operator=(const CudaMoeWindow&) = delete;

    bool enabled() const { return plan_.pool_bytes != 0 && !disabled_; }
    size_t pool_bytes() const { return plan_.pool_bytes; }
    int windows() const { return plan_.windows; }

    // Returns true when stream_layer() is guaranteed to cover 100% of this
    // layer's cold experts on GPU with zero CPU complement, allowing the caller
    // to skip the per-layer D2H input packet and host synchronization.
    bool can_stream_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                               int M, int minimum_rows, bool add_to_output);

    // Large-T prefill: upload the layer's deterministic cold-expert prefix into
    // Window[parity], run the grouped MMQ on the compute stream and prefetch the
    // next registered layer into the other window. host_map (optional) receives
    // the window slot per expert (-1 = CPU complement). Returns false when
    // ineligible; the caller then keeps the legacy scratch-arena path.
    bool stream_layer(CudaContext& ctx, const CudaSparseMoELayer& layer, int M, int minimum_rows,
                      std::span<const int32_t> ids, int32_t* host_map, const float* x,
                      const int32_t* device_ids, const float* weights, float* output,
                      bool add_to_output, MoeTraceWork* trace);

    // Returns true when decode_full_layer() covers 100% of this layer's cold
    // experts in the resident prefix pool (zero CPU complement, zero D2H sync).
    bool can_decode_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer);

    // Zero-D2H small-T decode fast path for prefix-filled full-resident layers.
    bool decode_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                           const float* x, const int32_t* device_ids,
                           const float* weights, float* output,
                           bool add_to_output, MoeTraceWork* trace);

    // Small-T decode: compute routes that hit the resident cache on the GPU and
    // admit a bandwidth-priced fraction of the missing experts over the copy
    // stream while the CPU computes the complement. host_map receives the cache
    // slot per expert for CPU exclusion. Returns false when nothing ran on GPU.
    bool decode_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                      std::span<const int32_t> ids, std::span<const float> route_weights,
                      int32_t* host_map, const float* x, const int32_t* device_ids,
                      const float* weights, float* output, bool add_to_output, MoeTraceWork* trace);

    // Phase 3 hooks: when a borrow is active (and the pool was planned with two
    // windows) prefill windows are taken from the borrowed L1 slot range instead
    // of this window's private pool. `l1_slot_base` is the device base of the
    // arena's L1 slab and `l1_slot_bytes` the per-slot stride. Pass nullptr to
    // detach. The caller must route experts displaced from the borrowed range
    // through the streaming window while the borrow is active: their L1 bytes
    // are overwritten by the ring contents.
    void attach_slot_borrower(ElasticSlotBorrower* borrower, uint8_t* l1_slot_base, size_t l1_slot_bytes);
    ElasticSlotBorrower* slot_borrower() const { return borrower_; }
    bool borrowed_prefill_active() const;
    // Device pointer / capacity of borrowed ring `ring`, or nullptr / 0.
    void* borrowed_ring_base(int ring) const;
    size_t borrowed_ring_bytes(int ring) const;
    // Convenience forwarders onto the attached borrower.
    bool begin_prefill_borrow(int token_count, double borrow_fraction = 0.6);
    ElasticSlotBorrower::LeaveResult end_prefill_borrow();

    // Drain in-flight copies and release device/pinned resources. Idempotent;
    // also run by the destructor so mid-pipeline cancellation stays safe.
    void retire();

    // Pre-register the model's cold MoE layers so prefetch_next() can overlap
    // Layer 0 of Ubatch 0 and Decode starts with the resident cache populated.
    void register_layers(CudaContext& ctx, std::span<const CudaSparseMoELayer> layers);

private:
    struct LayerState {
        const CudaSparseMoELayer* layer = nullptr;
        int ordinal = -1;              // resident slice index
        size_t stride = 0;             // per-expert device bytes (3 projections)
        int capacity = 0;              // resident cache slots
        bool fully_resident = false;   // capacity covers 100% of this layer's cold experts
        Tensor gate, up, down;         // views into the resident slice
        Tensor map;                    // persistent device expert->slot map
        std::vector<int32_t> slot_to_expert, expert_to_slot;
        std::vector<uint64_t> last_use;
        // Zero-copy DMA: the contiguous host expert tensors stay pinned read-only
        // so the copy stream can pull them straight into the window without a
        // per-token std::memcpy packet. pinned_map mirrors the device map image.
        std::array<const void*, 3> registered_ptrs_{};
        size_t registered_bytes = 0;
        bool host_registered = false;
        int32_t* pinned_map = nullptr;
        int pinned_map_slots = -1;
    };

    bool ensure_allocated(CudaContext& ctx);
    // Lazy pinned staging ring: only allocated when the non-registered fallback
    // actually streams, so the zero-copy path never reserves a second 851 MiB.
    bool ensure_ring(CudaContext& ctx);
    // Streaming window geometry: borrowed L1 rings when a borrow is active and
    // the caller can DMA zero-copy, else the private pool halves (the memcpy
    // staging fallback is sized for those halves).
    struct PrefillWindows {
        int count = 1;
        size_t bytes = 0;
        bool borrowed = false;
    };
    PrefillWindows prefill_windows(bool allow_borrow) const;
    uint8_t* prefill_window_base(int window, bool borrowed) const;
    void enter_stream(CudaContext& ctx);
    void enter_resident(CudaContext& ctx);
    void reset_pipeline();
    LayerState& register_layer(CudaContext& ctx, const CudaSparseMoELayer& layer);
    // Pin the contiguous cold expert tensors read-only for direct DMA. Best
    // effort: on any failure the partial registration is rolled back and the
    // layer keeps using the memcpy-staged ring path.
    bool register_host(LayerState& state, const CudaSparseMoELayer& layer);
    void release_registered(LayerState& state);
    // Deterministic cold-expert selection shared by the actual upload and the
    // cross-layer prefetch (ascending expert id within the cold set).
    std::vector<int> cold_selection(const CudaSparseMoELayer& layer, int slots) const;
    void fill_stream_packet(CudaContext& ctx, const CudaSparseMoELayer& layer,
                            std::span<const int> experts, uint8_t* ring, int32_t* host_map);
    // Rewrite the layer's pinned map image (used as the tiny map DMA source).
    void fill_pinned_map(LayerState& state, std::span<const int> selected);
    // Direct registered host -> device DMA of the whole window (map + 3 planes).
    void enqueue_zero_copy_upload(CudaContext& ctx, LayerState& state, const CudaSparseMoELayer& layer,
                                  int slots, int window, bool borrowed);
    void enqueue_stream_upload(CudaContext& ctx, int window, size_t bytes, bool borrowed);
    bool prefetch_next(CudaContext& ctx, int moe_index);
    // Fill each layer's resident slice with the deterministic cold selection and
    // publish its map once (async H2D), so Decode keeps full hot residency.
    void populate_resident(CudaContext& ctx);
    int admit_experts(CudaContext& ctx, LayerState& state, const CudaSparseMoELayer& layer,
                      std::span<const int32_t> ids, std::span<const float> route_weights,
                      MoeTraceWork* trace);

    CudaContext& ctx_;
    MoeWindowPlan plan_;
    CUcontext driver_ = nullptr;
    bool disabled_ = false, allocated_ = false;
    enum class Mode { Resident, Stream } mode_ = Mode::Resident;

    CudaArena pool_;
    uint8_t* ring_ = nullptr;          // pinned staging, windows() * window_bytes
    size_t ring_half_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    std::array<cudaEvent_t, 2> upload_done_{}, compute_done_{};
    int next_window_ = 0, pending_layer_ = -1;
    bool events_recorded_ = false;
    // Set after populate_resident() enqueues the async cache fill; the first
    // decode step waits once on decode_upload_done_ before reading the slices.
    bool resident_prepopulated_ = false;
    bool wait_resident_upload_ = false;
    size_t resident_cursor_ = 0;

    // Decode admission bounce ring and its cross-stream contracts.
    uint8_t* bounce_ = nullptr;
    size_t bounce_stride_ = 0;
    std::array<cudaEvent_t, 4> bounce_ready_{};
    int bounce_cursor_ = 0;
    uint8_t* map_bounce_ = nullptr;
    size_t map_bounce_bytes_ = 0;
    cudaEvent_t map_ready_ = nullptr, decode_upload_done_ = nullptr, decode_done_ = nullptr;

    std::map<int, LayerState> layers_;
    uint64_t clock_ = 0;
    size_t registered_bytes_ = 0;
    size_t max_register_bytes_ = 0;

    ElasticSlotBorrower* borrower_ = nullptr;
    uint8_t* l1_slot_base_ = nullptr;
    size_t l1_slot_bytes_ = 0;
};

using CudaMoeWindowPtr = std::unique_ptr<CudaMoeWindow, void (*)(CudaMoeWindow*)>;
CudaMoeWindowPtr make_cuda_moe_window(CudaContext& ctx, const MoeWindowPlan& plan);

}  // namespace fusionrt
#endif