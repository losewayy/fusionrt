#pragma once

#include <cuda_runtime.h>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kF32PrefillRows = 32;
constexpr int kF32PrefillCols = 64;
constexpr int kF32PrefillDepth = 32;
constexpr int kF32ThreadRows = 4;
constexpr int kF32ThreadCols = 4;
constexpr int kF32PrefillThreads = (kF32PrefillRows / kF32ThreadRows) * (kF32PrefillCols / kF32ThreadCols);

__global__ void __launch_bounds__(kF32PrefillThreads)
k_linear_gemm_register_f32(const float* __restrict__ x, const float* __restrict__ w,
                            float* __restrict__ y, int N, int K) {
    constexpr int BM = kF32PrefillRows, BN = kF32PrefillCols, BK = kF32PrefillDepth;
    constexpr int TM = kF32ThreadRows, TN = kF32ThreadCols;
    constexpr int vectors = BK / 4;
    __shared__ __align__(16) float sx[BM][BK];
    // Transpose the weight tile during the load. The padded stride avoids
    // bank conflicts as the warp reads across output columns.
    __shared__ float sw[BK][BN + 1];

    const int tid = threadIdx.x;
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int row = tid / (BN / TN) * TM;
    const int col = tid % (BN / TN) * TN;
    float dots[TM][TN]{};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = tid; i < BM * vectors; i += kF32PrefillThreads) {
            const int r = i / vectors;
            const int d = (i % vectors) * 4;
            const auto* in = x + static_cast<size_t>(row0 + r) * K + k0 + d;
            *reinterpret_cast<float4*>(&sx[r][d]) = *reinterpret_cast<const float4*>(in);
        }
        #pragma unroll
        for (int i = tid; i < BN * vectors; i += kF32PrefillThreads) {
            const int n = i / vectors;
            const int d = (i % vectors) * 4;
            const auto* in = w + static_cast<size_t>(col0 + n) * K + k0 + d;
            const auto v = *reinterpret_cast<const float4*>(in);
            sw[d][n] = v.x;
            sw[d + 1][n] = v.y;
            sw[d + 2][n] = v.z;
            sw[d + 3][n] = v.w;
        }
        __syncthreads();
        // Only change reuse. Each output accumulates every K in the original
        // order, so round-off does not change discrete routing decisions.
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float weights[TN];
            #pragma unroll
            for (int j = 0; j < TN; ++j) weights[j] = sw[k][col + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float value = sx[row + i][k];
                #pragma unroll
                for (int j = 0; j < TN; ++j) dots[i][j] = fmaf(value, weights[j], dots[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        auto* output = y + static_cast<size_t>(row0 + row + i) * N + col0 + col;
        *reinterpret_cast<float4*>(output) = make_float4(dots[i][0], dots[i][1], dots[i][2], dots[i][3]);
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
