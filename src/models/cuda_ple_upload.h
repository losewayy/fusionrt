#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include <algorithm>
#include <atomic>
#include <future>
#include <system_error>

namespace fusionrt {

// A model owns one staging slot, reserved before loading bulk pinned weights.
// The CUDA event protects CPU writes across both chunks and requests.
class PinnedPleHost {
public:
    static constexpr size_t kBytes = 8u * 1024 * 1024;

    PinnedPleHost() {
        FUSIONRT_CUDA_CHECK(cuda_host_alloc(reinterpret_cast<void**>(&data_), kBytes, cudaHostAllocDefault));
        const auto status = cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming);
        if (status != cudaSuccess) {
            (void)cuda_host_free(data_);
            FUSIONRT_CUDA_CHECK(status);
        }
    }

    PinnedPleHost(const PinnedPleHost&) = delete;
    PinnedPleHost& operator=(const PinnedPleHost&) = delete;

    ~PinnedPleHost() {
        if (pending_) (void)cudaEventSynchronize(copied_);
        (void)cudaEventDestroy(copied_);
        (void)cuda_host_free(data_);
    }

    int chunk_rows(int width) const {
        if (width <= 0 || static_cast<size_t>(width) > kBytes / sizeof(float)) {
            throw std::invalid_argument("A PLE embedding row exceeds the upload slot");
        }
        return static_cast<int>(kBytes / sizeof(float) / static_cast<size_t>(width));
    }

    float* acquire() {
        if (pending_) {
            FUSIONRT_CUDA_CHECK(cudaEventSynchronize(copied_));
            pending_ = false;
        }
        return data_;
    }

    void upload(float* dest, size_t count, cudaStream_t stream) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest, data_, count * sizeof(float), cudaMemcpyHostToDevice, stream));
        record_upload(stream);
    }

    // A captured H2D cannot rely on an internal captured event to protect
    // subsequent CPU reuse. Record the external fence after each replay.
    void record_upload(cudaStream_t stream) {
        const auto status = cudaEventRecord(copied_, stream);
        if (status != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            FUSIONRT_CUDA_CHECK(status);
        }
        pending_ = true;
    }

    // The caller owns the input spans until the returned future is joined.
    // An eager fallback can reuse the same slot if worker creation fails.
    template <class Lookup>
    std::future<void> start_lookup(size_t count, Lookup lookup) {
        ready_.store(false, std::memory_order_relaxed);
        auto fill = [this, count, lookup]() {
            try {
                lookup(data_);
            } catch (...) {
                // A submitted graph must still drain. get() rethrows before
                // verify can publish logits or commit speculative state.
                std::fill_n(data_, count, 0.f);
                publish_lookup();
                throw;
            }
            publish_lookup();
        };
        try {
            return std::async(std::launch::async, fill);
        } catch (const std::system_error&) {
            fill();
            return {};
        }
    }

    void enqueue_lookup(float* dest, size_t count, cudaStream_t stream) {
        FUSIONRT_CUDA_CHECK(cudaLaunchHostFunc(stream, wait_lookup, this));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest, data_, count * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

private:
    void publish_lookup() noexcept {
        ready_.store(true, std::memory_order_release);
        ready_.notify_all();
    }
    static void CUDART_CB wait_lookup(void* state) noexcept {
        // No CUDA calls here. Only the independent CPU pager can wake us.
        static_cast<PinnedPleHost*>(state)->ready_.wait(false, std::memory_order_acquire);
    }

    std::atomic<bool> ready_{true};
    float* data_ = nullptr;
    cudaEvent_t copied_ = nullptr;
    bool pending_ = false;
};

}  // namespace fusionrt
#endif
