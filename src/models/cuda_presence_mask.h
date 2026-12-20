#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include <cstdint>
#include <span>
#include <vector>

namespace fusionrt {

// Per-request GPU completion presence bitset (1 byte per vocab entry = ~248 KB).
// Lazily allocated only when presence_penalty != 0 so zero-penalty requests pay
// nothing. Tracks already-seen tokens on host so each distinct emitted token
// triggers at most one 1-byte async H2D write.
class CudaPresenceMask {
public:
    CudaPresenceMask() = default;
    ~CudaPresenceMask() { release(); }
    CudaPresenceMask(const CudaPresenceMask&) = delete;
    CudaPresenceMask& operator=(const CudaPresenceMask&) = delete;

    void init(CudaContext& ctx, int vocab_size, std::span<const int32_t> history, size_t prompt_tokens) {
        if (vocab_size <= 0) return;
        vocab_size_ = vocab_size;
        seen_.assign(static_cast<size_t>(vocab_size), 0);
        FUSIONRT_CUDA_CHECK(cudaMalloc(&dev_, static_cast<size_t>(vocab_size)));
        if (prompt_tokens >= history.size()) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(dev_, 0, seen_.size(), ctx.stream()));
            return;
        }
        // Match the CPU sampler when the request already contains a partial
        // completion. Upload the mask once, even for a long continuation.
        for (int32_t id : history.subspan(prompt_tokens))
            if (id >= 0 && id < vocab_size_) seen_[static_cast<size_t>(id)] = 1;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_, seen_.data(), seen_.size(), cudaMemcpyHostToDevice, ctx.stream()));
    }

    void mark(CudaContext& ctx, int32_t token) {
        if (!dev_ || token < 0 || token >= vocab_size_) return;
        if (seen_[static_cast<size_t>(token)]) return;
        seen_[static_cast<size_t>(token)] = 1;
        static constexpr uint8_t kOne = 1;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_ + token, &kOne, 1, cudaMemcpyHostToDevice, ctx.stream()));
    }

    void release() noexcept {
        if (dev_) {
            (void)cudaFree(dev_);
            dev_ = nullptr;
        }
        seen_.clear();
        vocab_size_ = 0;
    }

    const uint8_t* device_ptr() const noexcept { return dev_; }

private:
    uint8_t* dev_ = nullptr;
    std::vector<uint8_t> seen_;
    int vocab_size_ = 0;
};

}  // namespace fusionrt
#endif
