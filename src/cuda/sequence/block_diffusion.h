#pragma once

#include "fusionrt/cuda_backend.h"

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt::cuda_ops {

// Block preview reads the committed convolution tail and recurrent state without updating either.
void gdn_preview_f32(const float* qkv, int qkv_stride, const float* z, int z_stride,
                     const float* left, const float* bias, const float* right, const float* norm,
                     const float* tail, const float* state, const float* logit_scale,
                     const float* history_bias, const float* history_length, float* conv, float* out,
                     int rows, int prefix, int nk, int nv, int dk, int dv, float eps, bool tiled,
                     cudaStream_t stream);
void moe_coreset_mask_f32(float* logits, const int32_t* ids, const float* probabilities,
                         int rows, int experts, int top_k, float top_p, cudaStream_t stream);
void moe_skip_zero_routes(int32_t* ids, const float* weights, int count, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
#endif
