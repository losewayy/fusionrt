#pragma once

#ifdef FUSIONRT_ENABLE_CUDA

#include "fusionrt/cuda_backend.h"

namespace fusionrt::cuda_ops {

// Returns the number of splits launched, or zero if the caller should use online prefill.
int try_gqa_prefill_hd512_f16_split(CudaContext& ctx, const float* q, int q_stride, CudaKvView cache,
                                   float* out, int rows, int q_heads, int kv_heads, int start_pos, float scale);

}  // namespace fusionrt::cuda_ops
#endif
