#pragma once

#include "../cuda_common.cuh"

namespace fusionrt::cuda_ops {

void launch_mmq_expert_tiles(const BlockQ8_1* x, const Tensor& w, float* y, const int* counts,
                            const int32_t* order, int M, int divisor, int stride, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
