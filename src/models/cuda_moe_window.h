#pragma once

#include "cuda_dispatch.h"
#include "cuda_moe_prefill.h"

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
                                  int slots, int window);
    void enqueue_stream_upload(CudaContext& ctx, int window, size_t bytes);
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
};

using CudaMoeWindowPtr = std::unique_ptr<CudaMoeWindow, void (*)(CudaMoeWindow*)>;
CudaMoeWindowPtr make_cuda_moe_window(CudaContext& ctx, const MoeWindowPlan& plan);

}  // namespace fusionrt
#endif