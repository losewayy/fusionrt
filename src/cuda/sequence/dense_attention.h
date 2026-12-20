#pragma once
#include "fusionrt/cuda_context.h"

namespace fusionrt::cuda_ops {

// Unmasked self-attention, all tensors [rows, heads, dim]. Returns false
// if the shape or the caller's remaining scratch requires a streaming kernel.
bool try_dense_attention_f32(CudaContext& ctx, const float* q, const float* k, const float* v,
                             float* out, int rows, int heads, int dim, float scale);

}  // namespace fusionrt::cuda_ops
