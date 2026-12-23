#pragma once

#include "cuda_moe_window.h"
#include "../core/global_expert_arena.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../cuda/matmul/moe_device_dispatch.cuh"
#include "cuda_expert_cache.h"
#include "cuda_elastic_pinned_l2.h"
#include "../cuda/vmm_elastic_kv.h"
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace fusionrt {

struct CpuMoeL2Slabs;
class CudaSharedExpertPrefill;
class CudaMoePrefetch;
class CudaMoeAsyncDispatcher;
class CudaModelWeights;

// Shared cross-layer L1 GPU pool for a compatibility equivalence class of MoE
// layers (identical expert tensor geometry and quant codecs). Layers in the pool
// alias a single contiguous [l1_slots, ...] GPU slab via their per-layer
// d_expert_to_slot indirection maps, enabling:
//   1. True cross-layer uneven L1 residency (hot/flat layers borrow slots from cool ones)
//   2. Non-blocking async L2->L1 swaps on a private copy stream with 2-phase slot commits
//   3. Zero-malloc double-buffered ElasticSlotBorrower streaming during large-T prefill
//   4. End-of-prefill Bayes-optimal global top-K L1 warmup seeding before token #1
// Retains the prepared layer window while the logical chunk is evaluated in tiles.
struct CudaMoePrefillTile {
    int window = -1;
    bool last = false;
    int source_rows = 0;  // Original router/shared tile if expert projections are paired.
};

// Pure policy helpers for elastic VRAM regrow_margin_ lifecycle (used by
// CudaSessionManager::balance_elastic_experts, reset_kv_and_state, prepare_prefix).
struct ElasticRegrowPolicy {
    static size_t unplanned_pressure_margin(size_t displaced, size_t released,
                                            size_t yield_bytes, size_t pending_kv,
                                            size_t recoverable_backing,
                                            bool demotion_tracked = false) noexcept {
        const size_t overrun = yield_bytes > pending_kv ? (yield_bytes - pending_kv) : 0;
        const size_t external_overrun = overrun > recoverable_backing ? (overrun - recoverable_backing) : 0;
        const size_t clamped_external = released < external_overrun ? released : external_overrun;
        // When account_demotion() tracks persisting WDDM demotion on every call,
        // do not also copy displaced bytes into regrow_margin_ (avoid double-deduction).
        return demotion_tracked ? clamped_external
                                : (displaced > clamped_external ? displaced : clamped_external);
    }

    static size_t reduce_margin_on_reclaim(size_t margin, size_t freed_backing) noexcept {
        return margin > freed_backing ? (margin - freed_backing) : 0;
    }

    static bool should_regrow_after_prefix(bool has_elastic_vmm, size_t freed_qsa,
                                           bool has_reclaimable_kv, bool below_min_l1,
                                           int prefix, int old_cached_tokens) noexcept {
        return has_elastic_vmm &&
               (freed_qsa > 0 || has_reclaimable_kv || below_min_l1 || prefix < old_cached_tokens);
    }
};

struct CudaMoePool {
    struct LayerRef {
        CudaSparseMoELayer* layer = nullptr;
        int model_moe_index = -1;
        int E = 0;
        std::vector<int32_t> expert_to_l2_slot;  // -1 if resident in L1, else L2 slab slot
    };

    struct PendingCommit {
        int pool_layer = -1;
        int expert = -1;
        int slot = -1;
        int evict_layer = -1;
        int evict_expert = -1;
        int src_l2_slot = -1;
        int dst_l2_slot = -1;
    };

    struct L2Slab {
        int cap_slots = 0;
        std::shared_ptr<uint8_t> gate_host;
        std::shared_ptr<uint8_t> up_host;
        std::shared_ptr<uint8_t> down_host;
        const uint8_t* gate_dev = nullptr;
        const uint8_t* up_dev = nullptr;
        const uint8_t* down_dev = nullptr;
    };

    Tensor gpu_gate_up_w;   // [l1_slots, ...]
    Tensor gpu_up_w;        // optional [l1_slots, ...]
    Tensor gpu_down_w;      // [l1_slots, ...]
    Tensor d_slot_map;      // [layers.size() * E] I32 on device
    DType dtype_gate = DType::F32;
    DType dtype_up = DType::F32;
    DType dtype_down = DType::F32;
    size_t unit_gate = 0;
    size_t unit_up = 0;
    size_t unit_down = 0;
    int l1_slots = 0;
    int prefetch_slots = 0;  // physical capacity, including reserve-only controls
    // Optional 2 MiB CUDA Driver VMM elastic banks shared dynamically with CudaKvPool.
    std::unique_ptr<VmmElasticKv> vmm_gate;
    std::unique_ptr<VmmElasticKv> vmm_up;
    std::unique_ptr<VmmElasticKv> vmm_down;
    int max_l1_slots = 0;
    int min_l1_slots = 0;
    int prefill_floor_slots = 0;
    // Unpopulated VMM backing target expanded ahead of a multi-token prefill:
    // live arena/weights cover [0, l1_slots), while [l1_slots, deferred_l1_slots)
    // is pure free VMM backing that prefill windows borrow without clobbering or
    // double-uploading live experts. Populated once by commit_deferred_regrow().
    int deferred_l1_slots = 0;
    // Precomputed target assignment for deferred VMM regrow so shared single-sweep
    // prefill can D2D-capture cold experts straight from its GPU double window into
    // non-borrowed slots [l1_slots, deferred_capture_limit_) at HBM speed.
    std::unique_ptr<GlobalExpertArena> deferred_arena_;
    std::vector<std::pair<int32_t, int32_t>> deferred_added_;
    std::vector<int32_t> deferred_slot_by_gid_;
    mutable std::vector<uint8_t> deferred_captured_;
    int deferred_capture_limit_ = 0;
    void clear_deferred_plan() noexcept {
        deferred_arena_.reset();
        deferred_added_.clear();
        deferred_slot_by_gid_.clear();
        deferred_captured_.clear();
        deferred_capture_limit_ = 0;
    }
    void prepare_deferred_capture(int capture_limit);
    std::function<bool(CudaContext&, bool graph)> emergency_regrow_cb;
    // Lowest slot whose mapped value pages were left available for rotation.
    // Negative means that only the range restored by a sweep may rotate.
    int host_copy_begin = -1;
    size_t elastic_kv_floor_bytes = 0;
    CudaMoePrefetch* prefetch = nullptr;  // active issuer; not implied by capacity
    std::atomic<int> prefetch_l2_lease{-1};
    int E = 0;
    int device_id = -1;
    std::vector<LayerRef> layers;
    GlobalExpertArena arena;
    ElasticSlotBorrower borrower;

    // Non-blocking async decode/verify swap stream & pinned staging
    cudaStream_t swap_stream = nullptr;
    cudaEvent_t swap_ready_ev = nullptr;
    cudaEvent_t swap_done_ev = nullptr;
    std::shared_ptr<int32_t> pinned_slot_maps;   // [promotion/eviction][layers.size()][E]
    std::shared_ptr<uint8_t> pinned_swap_staging;
    size_t pinned_swap_capacity = 0;
    bool swap_in_flight = false;
    bool has_decoded_ = false;
    bool fprof_seeded = false;
    bool cold_start_promoted_ = false;
    bool has_decoded() const noexcept { return has_decoded_; }
    void promote_cold_start_from_prefill(CudaContext& ctx);
    std::vector<PendingCommit> pending_commits;
    int64_t decode_ticks = 0;
    int64_t window_routes = 0;
    int64_t window_misses = 0;
    std::vector<double> lifetime_counts;
    int64_t lifetime_observations = 0;

    // Elastic prefill double-buffered streaming state over borrowed L1 tail
    bool prefill_active = false;
    bool prefill_restore_failed = false;
    CudaSharedExpertPrefill* shared_prefill = nullptr;  // request-owned until end_prefill
    bool prefill_warmed = false;
    int ring_slots = 0;
    int ring_cursor = 0;
    int ring_queued_layer = -1;
    int ring_queued_parity = -1;
    std::array<cudaEvent_t, 2> ring_upload_done{};
    std::array<cudaEvent_t, 2> ring_compute_done{};
    std::array<bool, 2> ring_compute_recorded{false, false};
    std::vector<std::vector<int32_t>> prefill_missing_experts;  // sorted expert ids per pool_layer
    std::vector<uint8_t> prefill_layer_ok;
    std::array<std::shared_ptr<int32_t>, 2> prefill_pinned_maps;  // [2][layers * E] pinned
    std::shared_ptr<int32_t> prefill_pinned_idx;
    size_t prefill_pinned_idx_cap = 0;
    std::shared_ptr<int32_t> prefill_route_counts_host;
    int32_t* prefill_route_counts_device = nullptr;  // executor scratch, valid through end_prefill
    std::vector<std::pair<int, int>> prefill_recorded_batches;  // (pool_layer, count_ints)

    ~CudaMoePool();
    CudaMoePool(const CudaMoePool&) = delete;
    CudaMoePool& operator=(const CudaMoePool&) = delete;
    CudaMoePool() = default;

    void init_cuda_resources(CudaContext& ctx);
    void release_cuda_resources();
    bool init_vmm_banks(CudaContext& ctx, int max_slots, int min_slots, size_t kv_floor_bytes,
                        int64_t gu1, int64_t gu2, DType gu_dt,
                        int64_t up1, int64_t up2, DType up_dt,
                        int64_t d1, int64_t d2, DType d_dt,
                        size_t unit_g_override = 0, size_t unit_u_override = 0, size_t unit_d_override = 0);
    void release_vmm_banks();
    bool has_elastic_vmm() const { return vmm_gate != nullptr && max_l1_slots > min_l1_slots; }
    bool has_deferred_regrow() const noexcept { return deferred_l1_slots > l1_slots; }
    int effective_l1_slots() const noexcept { return has_deferred_regrow() ? deferred_l1_slots : l1_slots; }
    size_t elastic_vram_bytes() const;
    size_t elastic_shrinkable_bytes(bool allocation_failed, bool live_pressure = false) const;
    size_t reclaim_elastic_vram(CudaContext& ctx, size_t target_kv_bytes, size_t retry_bytes);
    size_t yield_elastic_vram(CudaContext& ctx, size_t bytes, bool live_pressure = false);
    size_t regrow_elastic_vram(CudaContext& ctx, size_t kv_reserved_bytes, size_t grow_bytes,
                               bool reserve_graph = false, bool defer_uploads = false);
    bool commit_deferred_regrow(CudaContext& ctx);
    void discard_deferred_regrow(CudaContext& ctx);
    static bool reclaim_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools,
                                      size_t target_kv_bytes, size_t retry_bytes, size_t extra_state_bytes);
    static bool yield_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools,
                                    size_t bytes, bool live_pressure = false);
    static bool regrow_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools,
                                     size_t kv_reserved_bytes, size_t grow_bytes,
                                     bool reserve_graph = false, bool defer_uploads = false);
    size_t slot_weight_bytes() const { return unit_gate + unit_up + unit_down; }
    std::shared_ptr<CudaExpertCache> readonly_cache;
    void append_readonly_upload(std::vector<ExpertUpload>&, const CudaSparseMoELayer&, int expert, int slot) const;
    void upload_experts_tiered(std::span<const std::pair<int32_t, int32_t>> slot_gids,
                               int capacity, cudaStream_t stream,
                               ExpertUploadPhase phase,
                               const CudaSharedExpertPrefill* shared = nullptr) const;
    void sync_slot_maps(CudaContext& ctx, int new_slots);

    void on_layer_step_begin(int pool_layer, cudaStream_t stream);
    void drain_swaps(cudaStream_t stream);
    void schedule_async_swaps(int pool_layer, std::span<const int32_t> recent_experts,
                              cudaStream_t stream, bool force, int max_moves,
                              double* out_host_ms = nullptr, size_t* out_bytes = nullptr, int* out_moves = nullptr);

    // Zero-doorbell graph-safe async MoE ring (decode / verify M=1..9)
    std::unique_ptr<cuda_ops::MoeAsyncRingState> async_ring;
    std::shared_ptr<CudaMoeAsyncDispatcher> async_dispatcher;
    int model_moe_layers = 0;
    std::vector<uint32_t> async_worker_seq;
    std::vector<uint32_t> async_consumed_seq;
    bool async_active_ = false;
    CpuWorkers* async_cpu_workers_ = nullptr;
    CpuMoeWorkspace* async_cpu_ws_ = nullptr;
    std::atomic<bool> async_cpu_q8_{true};
    bool async_step_in_flight = false;
    bool async_step_spec_profile = false;
    bool profile_async_wait = false;
    bool preserve_ranks = false;
    std::array<uint64_t, 2> profiled_wait_ns{}, profiled_cpu_misses{}, profiled_pcie_hits{};
    size_t async_swap_cursor = 0;

    // Elastic pinned L2 cold expert tier (--pin-l2 auto|0|GiB, default auto).
    // Populates pinned host slabs asynchronously in the background (zero load
    // stall), preserves all fast paths (ranked_moe, native prefill, rotations),
    // and trims tail slabs under OS RAM pressure.
    ElasticPinnedL2 pinned_l2;
    mutable std::vector<int32_t> pin_l2_cpu_scratch_map_;

    void init_pinned_l2(CudaContext& ctx, int ram_reserve_mib,
                        size_t pinned_cap_bytes, size_t total_cap_bytes = 0,
                        PinL2Share share = {}, std::shared_ptr<PinL2HostBudget> budget = {});
    std::vector<PinL2Candidate> pin_l2_candidates();
    int rotation_budget(const CostHardware& hw, int eligible) const noexcept;
    int pin_l2_begin(int retained = -1) const noexcept {
        return pin_l2_tail_begin(l1_slots, has_elastic_vmm() ? min_l1_slots : 0,
                                 static_cast<int>(layers.size()), retained);
    }
    void maintain_pinned_l2(cudaStream_t stream, bool after_prefill);
    int64_t l2_last_check_ = 0;
    void release_pinned_l2();
    bool pin_l2_active() const noexcept { return pinned_l2.active(); }
    bool pin_l2_has(int pool_layer, int expert) const noexcept { return pinned_l2.has(pool_layer, expert); }
    const uint8_t* pin_l2_ptr(int pool_layer, int expert, size_t plane,
                              bool require_pinned = false) const noexcept {
        return pinned_l2.ptr(pool_layer, expert, plane, nullptr, require_pinned);
    }
    bool try_copy_expert_plane_from_pinned_l2(int pool_layer, int expert, size_t plane,
                                              void* dst, cudaStream_t stream) const;
    bool try_copy_expert_from_pinned_l2(int pool_layer, int expert, int dst_slot,
                                        int capacity, cudaStream_t stream, int leased_slot = -1) const;
    bool fill_cpu_pinned_l2_slabs(int pool_layer, std::span<const int32_t> routes,
                                  const int32_t* mapping, std::span<const int32_t> offloaded,
                                  CpuMoeL2Slabs& out, bool allow_partial = false) const;

    // Disjoint pinned L2 host tier (L1 U L2 bijection across all pool layers)
    // Largest batch currently issued by the non-rotating swap scheduler.
    static constexpr int kMaxStaticSwapMoves = 64;
    // A layer may promote experts observed in earlier steps, beyond top-k.
    static constexpr int kMaxStaticSwapMovesPerLayer = 8;
    bool disjoint_l2 = false;
    int l2_slab_slots = 256;
    int l2_total_slots = 0;
    int l2_init_cursor = 0;
    std::vector<L2Slab> l2_slabs;
    std::vector<const uint8_t*> l2_gate_host_ptrs;
    std::vector<const uint8_t*> l2_up_host_ptrs;
    std::vector<const uint8_t*> l2_down_host_ptrs;
    std::vector<int32_t> l2_to_expert;
    std::vector<int32_t> l2_free_slots;
    std::atomic<bool> swap_d2h_inflight_{false};
    std::vector<int32_t> swap_inflight_evicts_;

    // Pinned host backup for borrowed prefill tail slots (d_bounce uses ctx.scratch_arena() during end_prefill)
    std::shared_ptr<uint8_t> borrow_backup_gate, borrow_backup_up, borrow_backup_down;
    const uint8_t* borrow_backup_gate_dev = nullptr;
    const uint8_t* borrow_backup_up_dev = nullptr;
    const uint8_t* borrow_backup_down_dev = nullptr;
    int borrow_backup_cap = 0;
    int borrow_backup_begin = 0;
    std::vector<int32_t> borrow_saved_gids;

    bool init_disjoint_l2(int cold_slots, int spare_slots, size_t pin_room);
    void assign_initial_l2(int pool_layer, int expert, const void* gate_src, const void* up_src, const void* down_src);
    bool fill_cpu_l2_slabs(int pool_layer, CpuMoeL2Slabs& out) const;
    void await_inflight_evict_if_needed(int pool_layer, std::span<const int32_t> routed_ids);

    bool ensure_async_ring(CudaContext& ctx);
    bool prepare_async_ring(CudaContext& ctx, int num_layers, int hidden, int top_k);
    void begin_async_step(CudaContext& ctx, cudaStream_t stream);
    void finish_async_step(CudaContext& ctx, cudaStream_t stream, bool sync_stream = true);
    void stop_async_worker();
    int rotation_first_slot() const {
        if (restored_tail_begin_ > 0) return restored_tail_begin_;
        if (host_copy_begin > 0) return std::min(l1_slots, host_copy_begin);
        return 0;
    }
    bool mapped_rotations() const {
        return readonly_cache && !disjoint_l2 && !prefetch &&
               rotation_first_slot() < l1_slots;
    }
    bool poll_async_layer(int pool_layer);
    void launch_swaps_for_layer(int pool_layer, std::span<const int32_t> recent_experts,
                                cudaStream_t stream, bool force, int max_moves,
                                double* out_host_ms = nullptr, size_t* out_bytes = nullptr, int* out_moves = nullptr);
    void launch_swaps_batch(std::span<const std::pair<int, std::span<const int32_t>>> layer_routes,
                            cudaStream_t stream, bool force, int total_budget, int per_layer_cap,
                            double* out_host_ms = nullptr, size_t* out_bytes = nullptr, int* out_moves = nullptr,
                            bool cadence_checked = false);

    // Elastic prefill lifecycle
    bool prefill_has_more_chunks = true;
    std::thread prefill_issuer_;
    std::mutex prefill_mu_;
    std::condition_variable prefill_cv_;
    std::vector<int> prefill_covered_layers_;
    std::vector<std::array<int, 3>> prefill_jobs_;
    size_t prefill_job_head_ = 0;
    int prefill_step_cursor_ = 0;
    int prefill_step_enqueued_ = 0;
    int prefill_step_submitted_ = -1;
    int prefill_chunk_end_step_ = 0;
    bool prefill_issuer_stop_ = false;
    bool prefill_issuer_busy_ = false;
    // Prefill and decode never share an upload phase. A decode job owns the
    // pending commit list until its DMA completion event has been recorded.
    bool decode_upload_queued_ = false;
    bool prefill_sync_pending_ = false;
    bool pinned_l2_prefill_held_ = false;
    int restored_tail_begin_ = 0;
    bool decode_upload_submitted(bool wait);
    void issue_decode_upload();
    std::string prefill_issuer_err_;

    void ensure_prefill_issuer();
    void stop_prefill_issuer();
    void prefill_issuer_loop();
    void set_prefill_has_more_chunks(bool more) { prefill_has_more_chunks = more; }
    void begin_prefill(CudaContext& ctx, int total_tokens, CudaSharedExpertPrefill* shared = nullptr);
    bool prefill_covers_layer(int pool_layer) const {
        if (!prefill_active || pool_layer < 0 || static_cast<size_t>(pool_layer) >= layers.size()) return false;
        return shared_prefill || (static_cast<size_t>(pool_layer) < prefill_layer_ok.size() &&
                                 prefill_layer_ok[static_cast<size_t>(pool_layer)] != 0);
    }
    void enqueue_prefill_ring(int pool_layer, int parity);
    bool prepare_prefill_layer(int pool_layer, cudaStream_t stream, int& out_parity, bool prefetch_next, bool has_more_chunks);
    void record_prefill_layer_done(int parity, cudaStream_t stream);
    void record_prefill_routes_async(int pool_layer, const int32_t* d_topk_idx, int count_ints, cudaStream_t stream);
    void end_prefill(CudaContext& ctx, bool shared_phase_finish = false);
    void finish_prefill_sync(CudaContext& ctx);
    void reclaim_after_prefill();

private:
    void stage_readonly_upload(std::vector<ExpertUpload>&, const CudaSparseMoELayer&,
                               int expert, int slot, int capacity) const;
};

// Covers exceptions and early exits after enqueueing a decode/verify step.
class CudaMoeAsyncStepScope {
public:
    CudaMoeAsyncStepScope(CudaContext& ctx, const CudaModelWeights& weights) : ctx_(ctx), weights_(weights) {}
    ~CudaMoeAsyncStepScope();
    CudaMoeAsyncStepScope(const CudaMoeAsyncStepScope&) = delete;
    CudaMoeAsyncStepScope& operator=(const CudaMoeAsyncStepScope&) = delete;
    void finish(bool sync_stream) const;

private:
    CudaContext& ctx_;
    const CudaModelWeights& weights_;
};

}  // namespace fusionrt
#endif
