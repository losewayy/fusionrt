#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"

namespace fusionrt {

// A model owns one staging slot, reserved before loading bulk pinned weights.
// The CUDA event protects CPU writes across both chunks and requests.
class PinnedPleHost {
public:
    static constexpr size_t kBytes = 2u * 1024 * 1024;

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
        const auto status = cudaEventRecord(copied_, stream);
        if (status != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            FUSIONRT_CUDA_CHECK(status);
        }
        pending_ = true;
    }

private:
    float* data_ = nullptr;
    cudaEvent_t copied_ = nullptr;
    bool pending_ = false;
};

}  // namespace fusionrt
#endif
