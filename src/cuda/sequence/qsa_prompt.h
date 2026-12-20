#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace fusionrt::cuda_ops::qsa_detail {

void launch_qsa_prompt_256(const float* q, const half* k, const half* v, const int32_t* ids,
                           float* out, int rows, int stride, int start, int blocks, float scale,
                           cudaStream_t stream);

}  // namespace fusionrt::cuda_ops::qsa_detail
