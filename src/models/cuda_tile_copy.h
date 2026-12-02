#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include <array>

namespace fusionrt {

// Shared by MoE expert tiles and dense layer windows. "Ready" protects the
// pinned source from reuse; "available" protects the device slot's consumers.
class CudaTileCopy {
public:
    CudaTileCopy() = default;
    CudaTileCopy(const CudaTileCopy&) = delete;
    CudaTileCopy& operator=(const CudaTileCopy&) = delete;
    ~CudaTileCopy() {
        if (stream_ && !submitted_) (void)cudaStreamSynchronize(stream_);
        for (auto event : available_) if (event) (void)cudaEventDestroy(event);
        for (auto event : ready_) if (event) (void)cudaEventDestroy(event);
        if (stream_) (void)cudaStreamDestroy(stream_);
    }

    void start(cudaStream_t compute) {
        FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        for (size_t i = 0; i < available_.size(); ++i) {
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&available_[i], cudaEventDisableTiming));
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming));
            // The arena slots may still be in use by earlier work.
            FUSIONRT_CUDA_CHECK(cudaEventRecord(available_[i], compute));
        }
    }

    cudaStream_t acquire(int slot, cudaStream_t compute, bool rewrite_source = true) const {
        if (!stream_) return compute;
        if (rewrite_source) FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ready_[slot]));
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream_, available_[slot], 0));
        return stream_;
    }

    cudaEvent_t source_ready(int slot) const { return ready_[slot]; }

    void submitted(int slot) const {
        if (stream_) FUSIONRT_CUDA_CHECK(cudaEventRecord(ready_[slot], stream_));
    }

    void wait_for_weights(int slot, cudaStream_t compute) const {
        if (stream_) FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(compute, ready_[slot], 0));
    }

    void release(int slot, cudaStream_t compute) const {
        if (stream_) FUSIONRT_CUDA_CHECK(cudaEventRecord(available_[slot], compute));
    }

    void release_on_error(int slot, cudaStream_t compute) const noexcept {
        if (stream_ && cudaEventRecord(available_[slot], compute) != cudaSuccess)
            (void)cudaStreamSynchronize(compute);
    }

    void finish() { submitted_ = true; }

private:
    cudaStream_t stream_ = nullptr;
    std::array<cudaEvent_t, 2> available_{}, ready_{};
    bool submitted_ = false;
};

}  // namespace fusionrt
#endif
