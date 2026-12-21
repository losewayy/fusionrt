#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/models.h"
#include "fusionrt/cuda/check.h"
#include <cuda_runtime.h>

namespace fusionrt {

struct CudaPrefillCancelled {};

// The caller already synchronizes at chunk boundaries. Within a long layer-
// major sweep, probe one outstanding event without stalling the stream. Only
// retired layers contribute to the *partial* count, never to committed tokens.
class CudaPrefillProgress {
public:
    explicit CudaPrefillProgress(const GenerationOptions& options) : options_(options) {}
    CudaPrefillProgress(const CudaPrefillProgress&) = delete;
    CudaPrefillProgress& operator=(const CudaPrefillProgress&) = delete;
    ~CudaPrefillProgress() { if (event_) (void)cudaEventDestroy(event_); }

    CudaPrefillProgress* enabled() { return options_.cancel || options_.on_prefill_progress ? this : nullptr; }
    void start(int cached) {
        cached_ = cached;
        completed_ = 0;
        if (options_.on_prefill_progress) options_.on_prefill_progress(cached_, 0, 0);
    }
    void layer(cudaStream_t stream, int rows, int completed_layers, int layers) {
        // A single sweep may span the whole prompt. Stop issuing layers even
        // without a progress subscriber, then drain before checkpoint rollback.
        if (options_.cancel && options_.cancel->load(std::memory_order_relaxed)) {
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
            throw CudaPrefillCancelled{};
        }
        if (!options_.on_prefill_progress) return;
        if (pending_ > 0) {
            if (cudaEventQuery(event_) != cudaSuccess) return;
            options_.on_prefill_progress(cached_, completed_, pending_);
            pending_ = 0;
        }
        if (completed_layers >= layers || unavailable_) return;
        if (!event_ && cudaEventCreateWithFlags(&event_, cudaEventDisableTiming) != cudaSuccess) {
            unavailable_ = true;
            return;
        }
        if (cudaEventRecord(event_, stream) == cudaSuccess)
            pending_ = static_cast<double>(rows) * completed_layers / layers;
        else unavailable_ = true;
    }
    void complete(int rows) {
        pending_ = 0;
        completed_ += rows;
        if (options_.on_prefill_progress) options_.on_prefill_progress(cached_, completed_, 0);
    }

private:
    const GenerationOptions& options_;
    cudaEvent_t event_ = nullptr;
    int cached_ = 0, completed_ = 0;
    double pending_ = 0;
    bool unavailable_ = false;
};

} // namespace fusionrt
#endif
