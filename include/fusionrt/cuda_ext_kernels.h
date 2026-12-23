#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime.h>
#include "fusionrt/cuda/kv_view.h"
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

// DeepSeek-V4 primitives: mHC (Sinkhorn-Knopp), trailing interleaved/conjugate RoPE,
// HCA/CSA compressors & indexer, Shared-KV MQA with sinks, grouped output linear,
// sqrtsoftplus / hash MoE router, and clamped SwiGLU.
void dsv4_repeat_streams_f32(const float* x, float* streams, int rows, int hc_mult, int H, cudaStream_t stream);
void dsv4_unweighted_rmsnorm_f32(const float* x, float* out, int rows, int width, float eps, cudaStream_t stream);
void dsv4_mhc_pre_f32(const float* proj, const float* base, const float* scale, const float* streams,
                      float* collapsed, float* post_out, float* comb_out,
                      int rows, int hc_mult, int H, int sinkhorn_iters, float hc_eps, cudaStream_t stream);
void dsv4_mhc_post_f32(const float* streams_in, const float* block_out, const float* post, const float* comb,
                       float* streams_out, int rows, int hc_mult, int H, cudaStream_t stream);
void dsv4_mhc_head_f32(const float* mixes, const float* base, const float* scale, const float* streams,
                       float* out, int rows, int hc_mult, int H, float hc_eps, cudaStream_t stream);
void dsv4_trailing_rope_f32(float* x, const float* inv_freq, int rows, int heads, int head_dim, int rope_dim,
                            int start_pos, float sin_sign, cudaStream_t stream);
void dsv4_compress_windows_f32(const float* win_kv, const float* win_gate,
                               const float* overlap_kv, const float* overlap_gate,
                               const float* pos_bias, const float* kv_norm_w, const float* inv_freq,
                               float* comp_kv_out,
                               int n_windows, int ratio, int dim, int rope_dim,
                               int first_win_pos, bool overlap, bool has_prior_overlap,
                               float eps, cudaStream_t stream);
void dsv4_save_overlap_f32(const float* win_kv, const float* win_gate, const float* pos_bias,
                           float* overlap_kv_out, float* overlap_gate_out,
                           int last_w, int ratio, int dim, cudaStream_t stream);
void dsv4_csa_indexer_topk_f32(const float* q_idx, const float* comp_kv, const float* weights,
                               float* score_scratch, int32_t* topk_out,
                               int rows, int n_heads, int head_dim, int comp_len,
                               int topk, int compress_rate, int start_pos, cudaStream_t stream);
void dsv4_attention_f32(const float* q, const float* main_kv, const float* comp_kv,
                        const float* sinks, const int32_t* csa_topk,
                        float* out, int rows, int heads, int head_dim,
                        int start_pos, int sliding_window,
                        int layer_kind, int compress_rate, int comp_len, int csa_topk_k,
                        float scale, cudaStream_t stream);
void dsv4_grouped_linear_f32(const float* x, const Tensor& weight, float* out,
                             int rows, int o_groups, int in_per_group, int out_per_group, cudaStream_t stream);
void dsv4_route_f32(const float* logits, const float* bias, const int32_t* tid2eid, const int32_t* token_ids,
                    int32_t* topk_ids, float* topk_weights,
                    int rows, int num_experts, int top_k, int scoring_mode,
                    float routed_scaling_factor, cudaStream_t stream);
void dsv4_clamped_swiglu_f32(const float* gate_up, float* out, int rows, int inter, float limit, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
#endif
