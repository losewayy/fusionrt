#pragma once

#include "fusionrt/types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cstdint>

namespace fusionrt::cuda_ops {

// Vectorized BF16/FP32 router GEMV + warp-register Top-K selection with PDL.
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo).
// Returns false when geometry or options require the generic router path.
bool try_fast_moe_router_f32(
    const float* x, const void* router_w, DType router_dtype,
    float* logits, int32_t* topk_idx, float* topk_weight,
    int rows, int num_experts, int hidden, int top_k,
    bool norm_topk, const float* selection_bias, bool sigmoid_router,
    float scale, const float* down_scale, cudaStream_t stream);

// Also accepts consecutive full tiles whose router choices are independent.
decltype(try_fast_moe_router_f32) try_grouped_moe_router_f32;

}  // namespace fusionrt::cuda_ops
#endif
