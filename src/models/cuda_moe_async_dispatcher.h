#pragma once
#ifdef FUSIONRT_ENABLE_CUDA

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace fusionrt {

struct CudaMoePool;

// Single background polling thread shared across all CudaMoePools of a model.
// Polls layer doorbells in global model-layer order (0 -> N-1) so multi-pool
// mixed-quant models do not spawn competing busy-spin threads alongside CpuWorkers.
class CudaMoeAsyncDispatcher {
public:
    CudaMoeAsyncDispatcher() = default;
    ~CudaMoeAsyncDispatcher();

    CudaMoeAsyncDispatcher(const CudaMoeAsyncDispatcher&) = delete;
    CudaMoeAsyncDispatcher& operator=(const CudaMoeAsyncDispatcher&) = delete;

    // Registers a pool's async ring layers into the model-ordered polling schedule
    // and starts the worker thread on first attachment.
    bool attach(CudaMoePool* pool, int device_id);

    // Removes a pool from the polling schedule and blocks until the worker thread
    // has dropped all references to it (joining the thread when no pools remain).
    void detach(CudaMoePool* pool);

    // Idempotent per-pool active-step notification for sleep/wake control.
    void set_pool_active(CudaMoePool* pool, bool active);

    // Diagnostic/test helper: number of pools currently registered.
    size_t attached_pool_count() const;

private:
    struct Slot {
        CudaMoePool* pool = nullptr;
        int pool_layer = 0;
        int model_order = 0;
    };

    void rebuild_schedule_locked();
    void worker_loop();

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable ack_cv_;
    std::vector<CudaMoePool*> pools_;
    std::vector<CudaMoePool*> active_set_;
    std::vector<Slot> pending_schedule_;
    std::thread worker_;
    int device_id_ = -1;
    std::atomic<bool> stop_{false};
    std::atomic<int> active_count_{0};
    std::atomic<uint64_t> schedule_version_{0};
    uint64_t applied_version_ = 0;
    bool worker_running_ = false;
};

}  // namespace fusionrt
#endif
