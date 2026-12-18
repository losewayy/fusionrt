#include "cuda_moe_async_dispatcher.h"
#ifdef FUSIONRT_ENABLE_CUDA

#include "cuda_moe_pool.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace fusionrt {

CudaMoeAsyncDispatcher::~CudaMoeAsyncDispatcher() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pools_.clear();
        active_set_.clear();
        pending_schedule_.clear();
        active_count_.store(0, std::memory_order_release);
        stop_.store(true, std::memory_order_release);
        schedule_version_.fetch_add(1, std::memory_order_acq_rel);
        to_join = std::move(worker_);
    }
    cv_.notify_all();
    ack_cv_.notify_all();
    if (to_join.joinable()) to_join.join();
}

void CudaMoeAsyncDispatcher::rebuild_schedule_locked() {
    pending_schedule_.clear();
    for (CudaMoePool* pool : pools_) {
        if (!pool || !pool->async_ring) continue;
        const int L = static_cast<int>(pool->layers.size());
        for (int l = 0; l < L; ++l) {
            const auto& lr = pool->layers[static_cast<size_t>(l)];
            int order = l;
            if (lr.model_moe_index >= 0) {
                order = lr.model_moe_index;
            } else if (lr.layer && lr.layer->model_layer_index >= 0) {
                order = lr.layer->model_layer_index;
            }
            pending_schedule_.push_back(Slot{pool, l, order});
        }
    }
    std::stable_sort(pending_schedule_.begin(), pending_schedule_.end(),
                     [](const Slot& a, const Slot& b) { return a.model_order < b.model_order; });
}

bool CudaMoeAsyncDispatcher::attach(CudaMoePool* pool, int device_id) {
    if (!pool || !pool->async_ring) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const bool already = std::find(pools_.begin(), pools_.end(), pool) != pools_.end();
    if (!already) pools_.push_back(pool);
    if (device_id_ < 0 && device_id >= 0) device_id_ = device_id;
    rebuild_schedule_locked();
    schedule_version_.fetch_add(1, std::memory_order_acq_rel);
    if (!worker_.joinable()) {
        stop_.store(false, std::memory_order_release);
        worker_running_ = true;
        try {
            worker_ = std::thread([this]() { worker_loop(); });
        } catch (const std::system_error&) {
            worker_running_ = false;
            if (!already) {
                pools_.erase(std::remove(pools_.begin(), pools_.end(), pool), pools_.end());
                rebuild_schedule_locked();
                schedule_version_.fetch_add(1, std::memory_order_acq_rel);
            }
            return false;
        }
    } else {
        cv_.notify_one();
    }
    return true;
}

void CudaMoeAsyncDispatcher::detach(CudaMoePool* pool) {
    if (!pool) return;
    std::thread to_join;
    {
        std::unique_lock<std::mutex> lk(mu_);
        pools_.erase(std::remove(pools_.begin(), pools_.end(), pool), pools_.end());
        active_set_.erase(std::remove(active_set_.begin(), active_set_.end(), pool), active_set_.end());
        active_count_.store(static_cast<int>(active_set_.size()), std::memory_order_release);
        rebuild_schedule_locked();
        const uint64_t target = schedule_version_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (pools_.empty()) {
            stop_.store(true, std::memory_order_release);
            to_join = std::move(worker_);
            lk.unlock();
            cv_.notify_all();
            if (to_join.joinable()) to_join.join();
            return;
        }
        cv_.notify_all();
        if (worker_running_) {
            ack_cv_.wait(lk, [&]() { return !worker_running_ || applied_version_ >= target; });
        }
    }
}

void CudaMoeAsyncDispatcher::set_pool_active(CudaMoePool* pool, bool active) {
    if (!pool) return;
    bool wake = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find(active_set_.begin(), active_set_.end(), pool);
        if (active) {
            if (it == active_set_.end()) {
                const bool was_idle = active_set_.empty();
                active_set_.push_back(pool);
                active_count_.store(static_cast<int>(active_set_.size()), std::memory_order_release);
                wake = was_idle;
            }
        } else {
            if (it != active_set_.end()) {
                active_set_.erase(it);
                active_count_.store(static_cast<int>(active_set_.size()), std::memory_order_release);
            }
        }
    }
    if (wake) cv_.notify_one();
}

size_t CudaMoeAsyncDispatcher::attached_pool_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pools_.size();
}

void CudaMoeAsyncDispatcher::worker_loop() {
#ifdef _WIN32
    // Keep the single lightweight GPU-doorbell coordinator responsive under
    // background CPU oversubscription so k_moe_async_wait_done never stalls
    // for a full OS timeslice waiting to dispatch a layer's cold experts.
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
    }
    std::vector<Slot> local_schedule;
    uint64_t local_version = 0;
    int cursor = 0;
    auto last_work = std::chrono::steady_clock::now();

    while (!stop_.load(std::memory_order_acquire)) {
        const uint64_t cur_ver = schedule_version_.load(std::memory_order_acquire);
        if (cur_ver != local_version) {
            std::lock_guard<std::mutex> lk(mu_);
            local_schedule = pending_schedule_;
            local_version = schedule_version_.load(std::memory_order_acquire);
            applied_version_ = local_version;
            cursor = 0;
            ack_cv_.notify_all();
        }
        if (active_count_.load(std::memory_order_acquire) <= 0 || local_schedule.empty()) {
            const auto now = std::chrono::steady_clock::now();
            if (local_schedule.empty() || now - last_work > std::chrono::milliseconds(2)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           active_count_.load(std::memory_order_acquire) > 0 ||
                           schedule_version_.load(std::memory_order_acquire) != local_version;
                });
                if (stop_.load(std::memory_order_acquire)) break;
                if (schedule_version_.load(std::memory_order_acquire) != local_version) {
                    local_schedule = pending_schedule_;
                    local_version = schedule_version_.load(std::memory_order_acquire);
                    applied_version_ = local_version;
                    cursor = 0;
                    ack_cv_.notify_all();
                }
                last_work = std::chrono::steady_clock::now();
            }
        }
        bool did_work = false;
        const int N = static_cast<int>(local_schedule.size());
        for (int off = 0; off < N; ++off) {
            const int idx = (cursor + off) % N;
            const auto& slot = local_schedule[static_cast<size_t>(idx)];
            try {
                if (slot.pool->poll_async_layer(slot.pool_layer)) {
                    cursor = (idx + 1) % N;
                    did_work = true;
                    last_work = std::chrono::steady_clock::now();
                    break;
                }
            } catch (...) {
                for (const auto& s : local_schedule) {
                    if (s.pool && s.pool->async_ring) s.pool->async_ring->abort_worker();
                }
                std::lock_guard<std::mutex> lk(mu_);
                worker_running_ = false;
                ack_cv_.notify_all();
                return;
            }
        }
        if (!did_work) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    worker_running_ = false;
    ack_cv_.notify_all();
}

}  // namespace fusionrt
#endif
