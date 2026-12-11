#pragma once

#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// x and y are [rows, channels], base is [taps, channels], and delta has
// [taps, channels/group] values per row with the given stride. History starts
// at zero for each call; these are proposal rows, not committed context rows.
// Residual may alias y, but x must not alias y.
void dynamic_grouped_conv_f32(const float* x, const float* delta, const float* base,
                              const float* residual, float* y, int rows, int channels,
                              int group, int taps, int delta_stride, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
