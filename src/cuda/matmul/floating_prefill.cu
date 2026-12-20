#include "weight_tiles.cuh"
#include "linear_prefill_f32.cuh"
#include "matrix_grid.cuh"

#include <mma.h>
#include <stdexcept>
#include <string>

namespace fusionrt::cuda_ops {
namespace {

__global__ void k_linear_gemm_tiled_f32(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ y, int M, int N, int K) {
    constexpr int TILE = 16;
    __shared__ float sx[TILE][TILE];
    __shared__ float sw[TILE][TILE];

    const int64_t row = static_cast<int64_t>(blockIdx.y) * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;  // n
    float acc = 0.0f;

    for (int t = 0; t < K; t += TILE) {
        int kx = t + threadIdx.x;
        int kw = t + threadIdx.y;
        sx[threadIdx.y][threadIdx.x] = (row < M && kx < K) ? x[row * K + kx] : 0.0f;
        sw[threadIdx.y][threadIdx.x] = (col < N && kw < K) ? w[static_cast<int64_t>(col) * K + kw] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            acc += sx[threadIdx.y][k] * sw[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        y[row * N + col] = acc;
    }
}

template <int WK, bool HAS_NORM>
__global__ void k_gemm_wmma(const float* __restrict__ x,
                            const float* __restrict__ norm_w,
                            const void* __restrict__ w,
                            float* __restrict__ y,
                            int M, int N, int K, float eps) {
    // Tile 32(M) x 64(N) x 32(K) using 4 warps (128 threads), 2x2 warp grid of 16x32 each
    alignas(32) __shared__ half sA[32][40];
    alignas(32) __shared__ half sB[64][40];
    alignas(32) __shared__ float sC[4][256];
    __shared__ float red_buf[32];
    __shared__ float inv_rms_sh[32];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int bm = blockIdx.y * 32;
    int bn = blockIdx.x * 64;

    if constexpr (HAS_NORM) {
        int rows_here = min(32, M - bm);
        for (int lm = 0; lm < rows_here; ++lm) {
            const float* xm = x + static_cast<int64_t>(bm + lm) * K;
            float sum_sq = 0.0f;
            int k4 = K >> 2;
            const float4* xm4 = reinterpret_cast<const float4*>(xm);
            for (int i = tid; i < k4; i += 128) {
                float4 v = __ldg(xm4 + i);
                sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            for (int k = (k4 << 2) + tid; k < K; k += 128) {
                float v = __ldg(xm + k);
                sum_sq += v * v;
            }
            float tot = block_reduce_sum(sum_sq, red_buf);
            if (tid == 0) inv_rms_sh[lm] = rsqrtf(tot / static_cast<float>(K) + eps);
        }
        __syncthreads();
    }

    int warp_m = wid >> 1;
    int warp_n = (wid & 1) * 2;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag[2];
    nvcuda::wmma::fill_fragment(c_frag[0], 0.0f);
    nvcuda::wmma::fill_fragment(c_frag[1], 0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int lm = idx >> 5;
            int c = idx & 31;
            int gm = bm + lm;
            int gk = k0 + c;
            float v = (gm < M && gk < K) ? __ldg(&x[static_cast<int64_t>(gm) * K + gk]) : 0.0f;
            if constexpr (HAS_NORM) {
                if (gm < M && gk < K) v *= inv_rms_sh[lm] * __ldg(&norm_w[gk]);
            }
            sA[lm][c] = __float2half_rn(v);
        }
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            int ln = idx >> 5;
            int c = idx & 31;
            int gn = bn + ln;
            float wv = (gn < N && (k0 + c) < K) ? dequant_weight_elem<WK>(w, gn, k0, c, K) : 0.0f;
            sB[ln][c] = __float2half_rn(wv);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::load_matrix_sync(a_frag, &sA[warp_m * 16][ks], 40);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::load_matrix_sync(b_frag, &sB[(warp_n + j) * 16][ks], 40);
                nvcuda::wmma::mma_sync(c_frag[j], a_frag, b_frag, c_frag[j]);
            }
        }
        __syncthreads();
    }

    int lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        nvcuda::wmma::store_matrix_sync(sC[wid], c_frag[j], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int lm = warp_m * 16 + (idx >> 4);
            int ln = (warp_n + j) * 16 + (idx & 15);
            int gm = bm + lm;
            int gn = bn + ln;
            if (gm < M && gn < N) {
                y[static_cast<int64_t>(gm) * N + gn] = sC[wid][idx];
            }
        }
        __syncwarp();
    }
}

__global__ void k_dequant_q8_a_to_f16(const BlockQ8_A* __restrict__ w, half* __restrict__ out, int N, int K) {
    int ns = K >> 8;
    int s_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int total_s = N * ns;
    if (s_idx >= total_s) return;
    const BlockQ8_A& blk = w[s_idx];
    half* dst = out + static_cast<int64_t>(s_idx) * 256;
    for (int sb = 0; sb < 8; ++sb) {
        float d = half_bits_to_f32(__ldg(&blk.d[sb]));
        int8_t q = reinterpret_cast<const int8_t*>(&blk.qs[sb * 8])[lane];
        dst[sb * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
    }
}

__global__ void k_dequant_q4_0_to_f16(const BlockQ4_0* __restrict__ w, half* __restrict__ out, int N, int K) {
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int total_b = N * (K >> 5);
    if (b >= total_b) return;
    const BlockQ4_0& blk = w[b];
    float d = half_bits_to_f32(__ldg(&blk.d));
    uint8_t byte = __ldg(&blk.qs[lane & 15]);
    int q = (lane < 16) ? (static_cast<int>(byte & 0x0Fu) - 8) : (static_cast<int>(byte >> 4) - 8);
    out[static_cast<int64_t>(b) * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
}

__global__ void k_dequant_q8_0_to_f16(const BlockQ8_0* __restrict__ w, half* __restrict__ out, int N, int K) {
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int total_b = N * (K >> 5);
    if (b >= total_b) return;
    const BlockQ8_0& blk = w[b];
    float d = half_bits_to_f32(__ldg(&blk.d));
    int8_t q = __ldg(&blk.qs[lane]);
    out[static_cast<int64_t>(b) * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
}

__global__ void k_dequant_q4_1_to_f16(const BlockQ4_1* __restrict__ w, half* __restrict__ out, int total_b) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int b = tid / 4, word = tid % 4;
    if (b >= total_b) return;
    const BlockQ4_1& blk = w[b];
    float d = half_bits_to_f32(__ldg(&blk.d));
    float m = half_bits_to_f32(__ldg(&blk.m));
    unsigned packed = __ldg(reinterpret_cast<const unsigned*>(blk.qs) + word);
    half2* dst = reinterpret_cast<half2*>(out + static_cast<int64_t>(b) * 32 + word * 4);
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        unsigned q = (packed >> (part * 4)) & kNibbleMask;
        dst[part * 8] = __floats2half2_rn(fmaf(d, q & 15u, m), fmaf(d, (q >> 8) & 15u, m));
        dst[part * 8 + 1] = __floats2half2_rn(fmaf(d, (q >> 16) & 15u, m), fmaf(d, q >> 24, m));
    }
}

template <int WK>
__global__ void k_dequant_generic_to_f16(const void* __restrict__ w, half* __restrict__ out, int N, int K) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N) * K;
    if (idx >= total) return;
    int n = static_cast<int>(idx / K);
    int k = static_cast<int>(idx % K);
    int k0 = k & ~31;
    int c = k & 31;
    out[idx] = __float2half_rn(dequant_weight_elem<WK>(w, n, k0, c, K));
}

__global__ void k_dequant_f32_or_bf16_to_f16(const void* __restrict__ w, int is_bf16, half* __restrict__ out, int64_t total) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = is_bf16
        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w)[idx])
        : reinterpret_cast<const float*>(w)[idx];
    out[idx] = __float2half_rn(v);
}

__global__ void k_rmsnorm_or_copy_to_f16(const float* __restrict__ x,
                                         const float* __restrict__ norm_w,
                                         half* __restrict__ out,
                                         int K, float eps) {
    __shared__ float smem[32];
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float* xm = x + static_cast<int64_t>(m) * K;
    half* ym = out + static_cast<int64_t>(m) * K;
    if (norm_w != nullptr) {
        float sum_sq = 0.0f;
        for (int c = tid; c < K; c += blockDim.x) {
            float v = __ldg(&xm[c]);
            sum_sq += v * v;
        }
        float total_sq = block_reduce_sum(sum_sq, smem);
        float inv = rsqrtf(total_sq / static_cast<float>(K) + eps);
        for (int c = tid; c < K; c += blockDim.x) {
            ym[c] = __float2half_rn(__ldg(&xm[c]) * inv * __ldg(&norm_w[c]));
        }
    } else {
        for (int c = tid; c < K; c += blockDim.x) {
            ym[c] = __float2half_rn(__ldg(&xm[c]));
        }
    }
}

}  // namespace

namespace matmul {

void launch_gemm_tiled_f32(const float* x, const float* w, float* y,
                           int M, int N, int K, cudaStream_t stream) {
    // Keep narrow projections, tails and unaligned subviews on the original FP32 kernel.
    if (M >= 4 * kF32PrefillRows && N >= kF32PrefillCols && K >= 4 * kF32PrefillDepth &&
        M % kF32PrefillRows == 0 && N % kF32PrefillCols == 0 && K % kF32PrefillDepth == 0 &&
        reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(w) % alignof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(y) % alignof(float4) == 0) {
        const auto grid = matrix_grid(M, N, kF32PrefillRows, kF32PrefillCols);
        k_linear_gemm_register_f32<<<grid, kF32PrefillThreads, 0, stream>>>(x, w, y, N, K);
        return;
    }
    dim3 block(16, 16);
    const dim3 grid = matrix_grid(M, N, 16, 16);
    k_linear_gemm_tiled_f32<<<grid, block, 0, stream>>>(x, w, y, M, N, K);
}

template <int WK, bool HAS_NORM>
void launch_wmma(const float* x, const float* norm_w, const void* w, float* y,
                 int M, int N, int K, float eps, cudaStream_t stream) {
    dim3 block(128);
    const dim3 grid = matrix_grid(M, N, 32, 64);
    k_gemm_wmma<WK, HAS_NORM><<<grid, block, 0, stream>>>(x, norm_w, w, y, M, N, K, eps);
}

template void launch_wmma<0, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<0, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<1, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<1, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<2, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<2, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<3, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<3, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<4, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<4, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<5, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<5, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<6, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<6, true>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<7, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<8, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<9, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);
template void launch_wmma<10, false>(const float*, const float*, const void*, float*, int, int, int, float, cudaStream_t);

}  // namespace matmul

void dequantize_to_f16(const void* w, DType dt, uint16_t* out_f16, int N, int K, cudaStream_t stream) {
    half* out = reinterpret_cast<half*>(out_f16);
    if (dt == DType::Q8_A) {
        int total_s = N * (K >> 8);
        dim3 block(32, 4);
        k_dequant_q8_a_to_f16<<<(total_s + 3) / 4, block, 0, stream>>>(static_cast<const BlockQ8_A*>(w), out, N, K);
    } else if (dt == DType::Q4_0) {
        int total_b = N * (K >> 5);
        dim3 block(32, 4);
        k_dequant_q4_0_to_f16<<<(total_b + 3) / 4, block, 0, stream>>>(static_cast<const BlockQ4_0*>(w), out, N, K);
    } else if (dt == DType::Q8_0) {
        int total_b = N * (K >> 5);
        dim3 block(32, 4);
        k_dequant_q8_0_to_f16<<<(total_b + 3) / 4, block, 0, stream>>>(static_cast<const BlockQ8_0*>(w), out, N, K);
    } else if (dt == DType::Q4_1) {
        int total_b = N * (K >> 5);
        k_dequant_q4_1_to_f16<<<(total_b + 63) / 64, 256, 0, stream>>>(
            static_cast<const BlockQ4_1*>(w), out, total_b);
    } else if (dt == DType::Q2_K) {
        const int64_t total = static_cast<int64_t>(N) * K;
        k_dequant_generic_to_f16<10><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(w, out, N, K);
    } else if (dt == DType::Q5_K) {
        int64_t total = static_cast<int64_t>(N) * K;
        k_dequant_generic_to_f16<7><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(w, out, N, K);
    } else if (dt == DType::F32 || dt == DType::BF16) {
        int64_t total = static_cast<int64_t>(N) * K;
        k_dequant_f32_or_bf16_to_f16<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(w, dt == DType::BF16 ? 1 : 0, out, total);
    } else if (dt == DType::F16) {
        cudaMemcpyAsync(out, w, static_cast<size_t>(N) * K * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    }
}

void rmsnorm_or_copy_to_f16(const float* x, const float* norm_w, uint16_t* out_f16,
                            int M, int K, float eps, cudaStream_t stream) {
    int threads = std::min(1024, std::max(32, ((K + 31) / 32) * 32));
    k_rmsnorm_or_copy_to_f16<<<M, threads, 0, stream>>>(x, norm_w, reinterpret_cast<half*>(out_f16), K, eps);
}

void cublas_linear_f16_f32(cublasHandle_t handle, const uint16_t* x_f16, const uint16_t* w_f16,
                           float* y, int M, int N, int K, int output_stride, float alpha) {
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_f16, CUDA_R_16F, K,
        x_f16, CUDA_R_16F, K,
        &beta,
        y, CUDA_R_32F, output_stride ? output_stride : N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx failed with status " + std::to_string(static_cast<int>(st)));
    }
}

}  // namespace fusionrt::cuda_ops
