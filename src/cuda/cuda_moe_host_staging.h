#pragma once

#include "fusionrt/cuda_backend.h"
#include <array>
#include <cstring>
#include <exception>
#include <semaphore>
#include <thread>

namespace fusionrt {

// One worker for a double-buffered expert pass. At most one pageable-to-pinned
// copy is in flight, independently of the DMA and compute streams.
class CudaMoeHostStaging {
public:
    struct Range {
        const uint8_t* source = nullptr;
        uint8_t* pinned = nullptr;
        size_t bytes = 0;
    };

    explicit CudaMoeHostStaging(CUcontext context) : context_(context), worker_([this] { run(); }) {}
    ~CudaMoeHostStaging() {
        // Drain before the caller destroys the DMA events or releases weights.
        drain();
        stopping_ = true;
        work_.release();
        worker_.join();
    }

    void submit(const std::array<Range, 3>& ranges, cudaEvent_t previous_dma) {
        if (pending_) throw std::logic_error("Overlapping MoE host staging jobs");
        ranges_ = ranges;
        previous_dma_ = previous_dma;
        error_ = nullptr;
        pending_ = true;
        work_.release();
    }

    void wait() {
        drain();
        if (error_) std::rethrow_exception(error_);
    }

private:
    void drain() noexcept {
        if (!pending_) return;
        done_.acquire();
        pending_ = false;
    }

    void run() {
        for (;;) {
            work_.acquire();
            if (stopping_) return;
            try {
                if (previous_dma_) {
                    const CudaDeviceGuard device(context_);
                    FUSIONRT_CUDA_CHECK(cudaEventSynchronize(previous_dma_));
                }
                for (const auto& range : ranges_)
                    if (range.bytes) std::memcpy(range.pinned, range.source, range.bytes);
            } catch (...) {
                error_ = std::current_exception();
            }
            done_.release();
        }
    }

    CUcontext context_;
    std::array<Range, 3> ranges_{};
    cudaEvent_t previous_dma_ = nullptr;
    std::exception_ptr error_;
    bool stopping_ = false, pending_ = false;
    std::binary_semaphore work_{0}, done_{0};
    std::thread worker_;
};

}  // namespace fusionrt
