#pragma once

#ifdef FUSIONRT_ENABLE_CUDA

#include "fusionrt/cuda/kv_view.h"

namespace fusionrt {
struct CostHardware;
class CudaContext;
}

namespace fusionrt::cuda_ops {

inline bool use_fp32_f16_prefill(DType dtype, int start, int rows, const int* image_bounds) {
    return dtype == DType::F16 && (image_bounds || int64_t{start} + rows <= 2 * kKvPageTokens);
}

// Scratch capacity from the number of CTAs actually launched per split.
int gqa_decode_split_capacity(const CostHardware& hw, int visible, int q_heads, int kv_heads,
                              int head_dim, DType dtype, int max_splits);

// Returns the number of splits launched, or zero if the caller should use online prefill.
int try_gqa_prefill_hd512_f16_split(CudaContext& ctx, const float* q, int q_stride, CudaKvView cache,
                                   float* out, int rows, int q_heads, int kv_heads, int start_pos, float scale,
                                   int sliding_window = 0, const int* image_bounds = nullptr);

}  // namespace fusionrt::cuda_ops
#endif
