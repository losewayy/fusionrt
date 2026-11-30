#pragma once

#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

void rmsnorm_add_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                              int rows, int cols, float eps, float scale, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
