#pragma once

#include <mma.h>

namespace fusionrt::cuda_ops {
namespace {

// The BF16 router uses the same conversion to FP16 and the same WMMA
// accumulation order as the generic kernel. For full tiles the next K-slice
// can be read into registers before the warp uses the current slice.
struct RouterChunk {
    float4 a[2];
    uint4 b[2];

    __device__ __forceinline__ void read(const float* x, const uint16_t* w, int k) {
        const int t = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = t + i * 128;
            a[i] = *reinterpret_cast<const float4*>(x + (u / 8) * 2048 + k + 4 * (u % 8));
            b[i] = *reinterpret_cast<const uint4*>(w + (u / 4) * 2048 + k + 8 * (u % 4));
        }
    }

    __device__ __forceinline__ static half2 decode(unsigned bits) {
        return __floats2half2_rn(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
    }

    __device__ __forceinline__ void push(half (*tile)[40]) const {
        const int t = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = t + i * 128;
            auto* aa = reinterpret_cast<half2*>(&tile[u / 8][4 * (u % 8)]);
            auto* bb = reinterpret_cast<half2*>(&tile[32 + u / 4][8 * (u % 4)]);
            aa[0] = __floats2half2_rn(a[i].x, a[i].y);
            aa[1] = __floats2half2_rn(a[i].z, a[i].w);
            bb[0] = decode(b[i].x);
            bb[1] = decode(b[i].y);
            bb[2] = decode(b[i].z);
            bb[3] = decode(b[i].w);
        }
    }
};

__global__ void k_router_panel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                float* __restrict__ y) {
    namespace wm = nvcuda::wmma;
    alignas(32) __shared__ half stage[2][96][40];
    wm::fragment<wm::accumulator, 16, 16, 16, float> c[2];
    wm::fill_fragment(c[0], 0.f);
    wm::fill_fragment(c[1], 0.f);
    const int r = blockIdx.y * 32, n = blockIdx.x * 64;
    const int ar = (threadIdx.x / 64) * 16, br = ((threadIdx.x / 32) & 1) * 32;
    RouterChunk chunk;
    chunk.read(x + r * 2048, w + n * 2048, 0);
    #pragma unroll 2
    for (int step = 0; step < 64; ++step) {
        auto* current = stage[step & 1];
        chunk.push(current);
        if (step + 1 < 64)
            chunk.read(x + r * 2048, w + n * 2048, (step + 1) * 32);
        // The other bank may still be in use. This barrier also makes
        // that bank writable at the start of the next iteration.
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::load_matrix_sync(a, &current[ar][k], 40);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
                wm::load_matrix_sync(b, &current[32 + br + 16 * j][k], 40);
                wm::mma_sync(c[j], a, b, c[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        wm::store_matrix_sync(y + (r + ar) * 256 + n + br + 16 * j, c[j], 256, wm::mem_row_major);
}

bool launch_router_panel(const float* x, const uint16_t* w, float* y,
                         int rows, int outputs, int width, cudaStream_t stream) {
    if (outputs != 256 || width != 2048 || rows < 128 || rows > 1024 || rows % 32 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) ||
        (reinterpret_cast<uintptr_t>(y) & 31u)) return false;
    k_router_panel<<<dim3(4, rows / 32), 128, 0, stream>>>(x, w, y);
    return true;
}

}  // namespace
}  // namespace fusionrt::cuda_ops
