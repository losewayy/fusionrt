#pragma once

#include "fusionrt/cost_model.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace fusionrt::cuda_ops {

inline dim3 matrix_grid(int M, int N, int tile_m, int tile_n) {
    const auto rows = cost_detail::ceil_div(M, tile_m);
    if (rows > 65535) throw std::invalid_argument("Matrix launch exceeds CUDA grid Y limit (65535)");
    return {static_cast<unsigned>(cost_detail::ceil_div(N, tile_n)), static_cast<unsigned>(rows)};
}

}  // namespace fusionrt::cuda_ops
