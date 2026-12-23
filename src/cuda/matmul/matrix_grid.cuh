#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

namespace fusionrt::cuda_ops {

inline dim3 matrix_grid(int M, int N, int tile_m, int tile_n) {
    const auto ceil_div = [](int64_t n, int64_t d) { return n / d + (n % d != 0); };
    const auto rows = ceil_div(M, tile_m);
    if (rows > 65535) throw std::invalid_argument("Matrix launch exceeds CUDA grid Y limit (65535)");
    return {static_cast<unsigned>(ceil_div(N, tile_n)), static_cast<unsigned>(rows)};
}

}  // namespace fusionrt::cuda_ops
