#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "fusionrt/tensor.h"
#include <cstdint>

namespace fusionrt::cuda_ops {

// DeepSeek Sparse Attention (DSA) Lightning Indexer (DeepSeek-V3.2, GLM-5/GLM-MoE-DSA):
// 1. Applies LayerNorm + RoPE (half-split or interleaved) to indexer K and appends to k_cache.
// 2. Applies matching RoPE in-place to indexer Q.
// 3. Scores causal keys via sum_h (w[h] * H^-0.5 * ReLU(q[h] . k * D^-0.5)) and selects top-k indices.
void dsa_indexer_topk_f32(const float* q_idx, const float* k_raw,
                          const float* k_norm_w, const float* k_norm_b,
                          const float* weights, const float* frequencies,
                          float* q_rot_out, float* k_cache, float* score_scratch, int32_t* topk_out,
                          int rows, int n_heads, int head_dim, int rope_dims, int topk,
                          int score_stride, int start_pos, const int* pos_dev,
                          float eps, float rotary_amplitude, bool rope_neox, cudaStream_t stream);

// MLA causal attention restricted to top-k selected KV positions per query row.
// When kv_len <= topk, attends to all causal positions [0 .. kv_len - 1].
void mla_attention_dsa_f32(const float* q, const float* kv, const float* kv_norm,
                           const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                           const int32_t* topk_indices, int topk,
                           float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                           int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                           float eps, float scale, float rotary_amplitude, cudaStream_t stream);

// Kimi Delta Attention (KDA): channel-gated Gated Delta Net (per-channel decay along head_dim).
void kda_forward_f32(const float* qkv_proj, int qkv_stride,
                     const float* z, int z_stride,
                     const float* a, int a_stride,
                     const float* b, int b_stride,
                     const float* conv_w, const float* conv_bias,
                     const float* A_log, const float* dt_bias, const float* norm_w,
                     float* conv_state, float* ssm_state, float* out,
                     int rows, int num_heads, int head_dim, float eps, bool bf16_state, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
#endif
