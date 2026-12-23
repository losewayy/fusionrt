#pragma once

#include "../cuda/matmul/moe_window_mmq.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

namespace fusionrt {

struct CudaMoePool;
struct CudaSparseMoELayer;

// One request borrows a tail from a single resident pool. Every routed layer
// keeps its other resident weights in place and streams only its complement.
class CudaSharedExpertPrefill {
public:
    static std::unique_ptr<CudaSharedExpertPrefill> plan(
        CudaContext&, std::span<const std::shared_ptr<CudaMoePool>>,
        std::span<const CudaSparseMoELayer> ordered_layers, size_t grouped_workspace,
        size_t extra_scratch_bytes = 0, size_t extra_aux_scratch_bytes = 0,
        std::optional<size_t> compact_pending = std::nullopt);
    ~CudaSharedExpertPrefill();

    void start(int tokens = 0, bool allow_hybrid_share = true, int expected_sweeps = 1);
    void begin_chunk(bool has_next);
    int prepare(const CudaSparseMoELayer&, cudaStream_t, std::span<const int32_t> device_routes = {});
    int prepare_selected(const CudaSparseMoELayer&, cudaStream_t, std::span<const uint8_t> selected);
    std::span<const int32_t> host_locations(const CudaSparseMoELayer&) const;
    bool hybrid_cpu_share() const noexcept;
    bool hybrid_cpu_share(const CudaMoePool* pool) const noexcept;
    // Called by the dispatch thread after a successful nonempty CPU projection.
    void record_cpu_routes(size_t routes) {
        ++cpu_calls_;
        cpu_routes_ += routes;
    }
    double next_hybrid_share(const CudaMoePool* pool, size_t pool_layer_index) const noexcept;
    void observe_hybrid_layer(const CudaMoePool* pool, size_t pool_layer_index,
                              int cpu_experts, int gpu_experts,
                              double cpu_ms, double total_ms) noexcept;
    cuda_ops::MoeWindowBank bank(const CudaSparseMoELayer&, int index) const;
    void retire(const CudaSparseMoELayer&, int index, cudaStream_t);
    void mark_state_only_tail(const CudaSparseMoELayer&);
    // Caller relinquishes this prefix of the last layer's private HC buffer.
    void restore_aux_prefix(const CudaSparseMoELayer&, const void*, size_t, cudaStream_t, bool final_release);
    void finish();

    int retained_slots(const CudaMoePool&) const;
    std::array<bool, 3> restored_planes(const CudaMoePool&, int slot, int32_t gid) const;
    void* borrowed_scratch() const { return scratch_base_; }
    size_t borrowed_scratch_bytes() const { return scratch_bytes_; }
    void* borrowed_aux_scratch() const { return aux_scratch_base_; }
    size_t borrowed_aux_scratch_bytes() const { return aux_scratch_bytes_; }
    // Restore the same target the per-pool planner chose, but move weights
    // that are still live on the device without uploading them again.
    void reuse_resident(CudaMoePool&, std::span<const int32_t> target,
                        std::span<uint8_t> keep, cudaStream_t) const;

private:
    explicit CudaSharedExpertPrefill(CudaContext& ctx) : ctx_(ctx) {}

    struct Layer {
        const CudaSparseMoELayer* weights;
        int32_t* host_locations = nullptr;
        int32_t* device_locations = nullptr;
        MappedWeightLayout streamed_layout = MappedWeightLayout::Other;
    };
    struct RestoredSlot {
        int32_t gid = -1;
        std::array<bool, 3> ready{};
    };
    struct DonorPool {
        CudaMoePool* pool = nullptr;
        int cutoff = 0;
        std::vector<RestoredSlot> restored;
    };
    struct Window {
        std::array<uint8_t*, 3> planes{};
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
            ready{nullptr, cudaEventDestroy}, used{nullptr, cudaEventDestroy};
    };
    struct PoolHybridState {
        const CudaMoePool* pool = nullptr;
        bool enabled = false;
        bool ab_decided = false;
        double share = 0.0;
        double ab_gpu_ms = 0.0;
        double ab_hyb_ms = 0.0;
        int ab_gpu_count = 0;
        int ab_hyb_count = 0;
        double ema_cpu_ms_per_exp = 0.0;
        double ema_gpu_ms_per_exp = 0.0;
    };

    PoolHybridState* find_pool_hybrid(const CudaMoePool* pool) noexcept;
    const PoolHybridState* find_pool_hybrid(const CudaMoePool* pool) const noexcept;

    bool choose_donor(std::span<const std::shared_ptr<CudaMoePool>>, size_t extra_scratch_bytes,
                      size_t extra_aux_scratch_bytes);
    std::array<size_t, 3> cold_bytes(std::span<const CudaMoePool* const> candidate_pools,
                                     std::span<const size_t> candidate_retained) const;
    DonorPool* find_donor(const CudaMoePool&);
    const DonorPool* find_donor(const CudaMoePool&) const;
    void clear_restored();
    const Layer& current_layer(const CudaSparseMoELayer&) const;
    void open_stream();
    void issue_uploads();
    void restore_retired_window(size_t last_job);
    void prefetch_mmap_loop();
    void upload_layer(size_t job, std::span<const uint8_t> selected = {});
    void stop_issuer();

    CudaContext& ctx_;
    std::vector<DonorPool> donors_;
    void* scratch_base_ = nullptr;
    size_t scratch_bytes_ = 0;
    void* aux_scratch_base_ = nullptr;
    size_t aux_scratch_bytes_ = 0;
    CudaMoePool* aux_pool_ = nullptr;
    size_t aux_bank_ = 0;
    std::array<size_t, 3> plane_bytes_{};
    std::vector<Layer> layers_;
    std::vector<Window> windows_{2};
    std::unique_ptr<void, decltype(&cudaFree)> temporary_{nullptr, cudaFree};
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        copy_{nullptr, cudaStreamDestroy};
    std::thread issuer_;
    std::thread prefetcher_;
    std::atomic<size_t> upload_job_{0};
    std::atomic<bool> multi_chunk_{false};
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t consumed_ = 0;
    size_t submitted_ = 0;
    size_t reserved_ = 0;
    std::exception_ptr failure_;
    bool restoring_ = false;
    bool stopping_ = false;
    bool started_ = false;
    bool drained_ = false;
    size_t cpu_calls_ = 0;
    size_t cpu_routes_ = 0;
    std::vector<PoolHybridState> pool_hybrid_;
    std::atomic<bool> state_only_tail_{false};
};

// Owns the pool transition and drains the shared issuer before any pool
// restores its Decode slots, including when Prefill is cancelled.
class CudaExpertPrefillPhase {
public:
    CudaExpertPrefillPhase(CudaContext& ctx, std::span<const std::shared_ptr<CudaMoePool>> pools)
        : ctx_(ctx), pools_(pools) {}
    ~CudaExpertPrefillPhase();
    CudaExpertPrefillPhase(const CudaExpertPrefillPhase&) = delete;
    CudaExpertPrefillPhase& operator=(const CudaExpertPrefillPhase&) = delete;

    bool enter(int tokens, bool enable, std::span<const CudaSparseMoELayer> ordered_layers,
               size_t grouped_workspace, bool require_shared = false, size_t extra_scratch_bytes = 0,
               size_t extra_aux_scratch_bytes = 0, bool allow_hybrid_share = true,
               std::optional<size_t> compact_pending = std::nullopt, int expected_sweeps = 1);
    void begin_chunk(bool has_next);
    void finish();
    void* borrowed_scratch() const { return shared_ ? shared_->borrowed_scratch() : nullptr; }
    size_t borrowed_scratch_bytes() const { return shared_ ? shared_->borrowed_scratch_bytes() : 0; }
    void* borrowed_aux_scratch() const { return shared_ ? shared_->borrowed_aux_scratch() : nullptr; }
    size_t borrowed_aux_scratch_bytes() const { return shared_ ? shared_->borrowed_aux_scratch_bytes() : 0; }

private:
    CudaContext& ctx_;
    std::span<const std::shared_ptr<CudaMoePool>> pools_;
    std::unique_ptr<CudaSharedExpertPrefill> shared_;
    size_t opened_ = 0;
};

}  // namespace fusionrt
