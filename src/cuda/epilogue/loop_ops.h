#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// Affine hidden-state blend with RMS magnitude matching to h_cur:
//   y[j]     = h_ref[j] + lambda * (h_cur[j] - h_ref[j])
//   rms_cur  = sqrt(mean(h_cur^2) + eps)
//   rms_y    = sqrt(mean(y^2) + eps)
//   h_out[j] = y[j] * (rms_cur / max(rms_y, eps))
// Safe for both out-of-place and in-place (h_out == h_cur or h_out == h_ref) with zero scratch.
void affine_blend_rmsmatch_f32(const float* h_ref, const float* h_cur, float* h_out,
                               int rows, int cols, float lambda, float eps,
                               cudaStream_t stream);

// Recompute exact FusionRT route_moe weights for pre-selected (pinned) expert IDs.
// Matches k_moe_topk_router and k_router_topk_warp probability math:
//   - router_logit_bias (optional, [num_experts]) added to logits before activation
//   - sigmoid_router ? sigmoid(logit) : softmax(logit) over all num_experts
//   - gather weights at pinned_ids[row * top_k + k] (out-of-range ids yield 0.0f)
//   - if norm_topk_prob: divide by max(sum_k w[k], 2^-14)
//   - multiply by expert_weights_scale
//   - if down_scale (optional, [num_experts]): multiply by down_scale[expert_id]
// Note: router_bias (selection_bias) only affects Top-K selection in route_moe, not weights.
// Pure kernel launch: CUDA Graph safe, no host sync, no dynamic allocation.
void moe_pinned_route_weights_f32(const float* logits, const int32_t* pinned_ids,
                                  float* out_weights, int rows, int num_experts, int top_k,
                                  bool norm_topk_prob, bool sigmoid_router,
                                  const float* router_logit_bias,
                                  float expert_weights_scale,
                                  const float* down_scale,
                                  cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
