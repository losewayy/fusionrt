#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_context.h"
#include "fusionrt/cuda/sequence_kernels.h"

#include <algorithm>
#include <cstdint>

namespace fusionrt::cuda_ops {

// At position p the indexer can see floor(p / block_tokens) complete blocks.
// A verification batch can contain both dense and sparse attention rows.
inline constexpr int kQsaVerifyMaxRows = 8;

inline constexpr int qsa_dense_prefix(int first, int rows, int block_tokens, int top_k) {
    if (rows <= 0) return 0;
    if (block_tokens <= 0 || top_k <= 0) return rows;
    const auto cutoff = (int64_t{top_k} + 1) * block_tokens;
    return static_cast<int>(std::clamp<int64_t>(cutoff - first, 0, rows));
}

inline constexpr int qsa_dense_capacity(int max_seq, int block_tokens, int top_k) {
    if (block_tokens <= 0 || top_k <= 0) return max_seq;
    return static_cast<int>(std::min<int64_t>(max_seq, (int64_t{top_k} + 1) * block_tokens));
}

// Q, output and all pages are owned by the caller. Temporary rows and partials
// use the current stream and scratch arena; no host staging or synchronization.
void qsa_verify_dense_f32(CudaContext& ctx, const float* q, int q_stride, CudaKvView kv,
                          float* out, int rows, int q_heads, int kv_heads, int head_dim,
                          int first, int capacity, int max_seq, float scale, int max_splits,
                          const int* kv_len_dev = nullptr);

}  // namespace fusionrt::cuda_ops
#endif
