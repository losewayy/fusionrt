#pragma once
#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// 1. Expand single embedding stream x_in[M, H] -> S-stream residual x_streams[M, S, H]
//    Each stream s in [0, S) receives x_in (or scaled by optional init_scale[S], default 1.0).
void gated_residual_expand_f32(const float* x_in, float* x_streams,
                               const float* init_scale,
                               int M, int S, int H, cudaStream_t stream);

// 2. Pre-sublayer Gated Residual Mix (O(1) fused per token):
//    Given x_streams[M, S, H], computes RMSNorm per stream with preserved offset norm (1.0f + norm_w[h])
//    when offset_norm == true (never pre-fold 1+w into low-bit weights!), otherwise norm_w[h].
//    Applies per-token stream weights alpha_pre[M, S] to produce the single sublayer input:
//      sublayer_in[m, h] = sum_{s=0..S-1} alpha_pre[m, s] * norm_x[m, s, h]
//    Note: alpha_pre may be computed dynamically from low-rank gate projections outside or passed directly.
//    If norm_w == nullptr, skips RMSNorm (identity).
void gated_residual_pre_mix_f32(const float* x_streams, const float* norm_w,
                                const float* alpha_pre, float* sublayer_in,
                                int M, int S, int H, float eps, bool offset_norm,
                                cudaStream_t stream);

// 3. Post-sublayer Gated Residual Combine (O(1) fused per token):
//    Updates S-stream residual out-of-place or in-place safely:
//      x_out[m, s, h] = sum_{j=0..S-1} H_res[m, s, j] * x_in[m, j, h] + beta_post[m, s] * sublayer_out[m, h]
//    Requires S <= 8 (registers hold all S values per (m, h) so x_out == x_in in-place is 100% race-free!).
void gated_residual_combine_f32(const float* x_in, const float* sublayer_out,
                                const float* H_res, const float* beta_post,
                                float* x_out, int M, int S, int H, cudaStream_t stream);

// 4. Final HC Mixer:
//    Reduces S-stream x_streams[M, S, H] into sample_hidden[M, H] using weights final_w[S]
//    (or uniform 1/S when final_w == nullptr), WITHOUT modifying x_streams (so MTP conditioning
//    continues to read the exact pre-mixer S-stream residual!).
void gated_residual_final_mix_f32(const float* x_streams, const float* final_w,
                                  float* sample_hidden, int M, int S, int H, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
#endif
