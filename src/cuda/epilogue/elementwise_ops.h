#pragma once

#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// Use the scalar decode reduction/packing for each independent row.
void quantize_decode_rows_q8_1(const float* x, const float* res, const float* norm, float* res_out,
                                void* q8_out, int rows, int cols, float eps, cudaStream_t stream);

void rmsnorm_add_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                              int rows, int cols, float eps, float scale, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
