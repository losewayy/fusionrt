#include "weight_tiles.cuh"
#include "router_panel.cuh"
#include "../byte_interval.h"
#include "../epilogue/gated_residual.h"

#include <algorithm>

namespace fusionrt::cuda_ops {
namespace {

template<bool Aligned>
__device__ __forceinline__ float4 load_f32x4(const float* p) {
    if constexpr (Aligned) return __ldg(reinterpret_cast<const float4*>(p));
    else return {p[0], p[1], p[2], p[3]};
}

template<bool Aligned>
__device__ __forceinline__ float2 load_f32x2(const float* p) {
    if constexpr (Aligned) return __ldg(reinterpret_cast<const float2*>(p));
    else return {p[0], p[1]};
}

bool aligned_rows(const float* a, const float* b, const void* c, int stride) {
    // All rows can use a vector load only when both the bases and the row stride align.
    return stride % 4 == 0 &&
        ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(c)) & 15u) == 0;
}

template<class W>
void validate_residual_gemv(const float* x, const float* residual, const float* norm,
                            const void* weight, const float* out, const float* y, int N, int K) {
    if (K <= 0 || K % 256 != 0)
        throw std::invalid_argument("Fused residual GEMV requires complete K256 blocks");
    if (!x || !residual || !norm || !weight || !y || !aligned_rows(x, residual, norm, K) ||
        !aligned_rows(out, nullptr, weight, K) || reinterpret_cast<uintptr_t>(y) % alignof(float) != 0)
        throw std::invalid_argument("Missing or misaligned fused residual GEMV buffer");
    const size_t row_bytes = static_cast<size_t>(K) * sizeof(float);
    const ByteInterval projection(y, N, sizeof(float));
    const ByteInterval sum(out, 1, row_bytes);
    for (const auto input : {ByteInterval(x, 1, row_bytes), ByteInterval(residual, 1, row_bytes),
                             ByteInterval(norm, 1, row_bytes), ByteInterval(weight, N, K / 256 * sizeof(W))}) {
        if (projection.overlaps(input) || sum.overlaps(input))
            throw std::invalid_argument("Fused residual GEMV requires disjoint input and output buffers");
    }
    if (projection.overlaps(sum))
        throw std::invalid_argument("Fused residual GEMV requires disjoint outputs");
}

template<class W>
__global__ void k_dequant_f32(const W* src, float* dst, int K) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = K / 32;
    if (blk >= nb) return;
    const auto& b = src[static_cast<int64_t>(row) * nb + blk];
    const float d = half_bits_to_f32(b.d);
    auto* out = dst + static_cast<int64_t>(row) * K + blk * 32;
    if constexpr (std::is_same_v<W, BlockQ8_0>) {
        for (int i = 0; i < 32; ++i) out[i] = static_cast<float>(b.qs[i]) * d;
    } else {
        for (int i = 0; i < 16; ++i) {
            const uint8_t q = b.qs[i];
            out[i] = static_cast<float>((q & 15) - 8) * d;
            out[i + 16] = static_cast<float>((q >> 4) - 8) * d;
        }
    }
}

template<bool Aligned, bool Add = false>
__device__ __forceinline__ float row_inverse_rms(const float* x, int K, float eps, float* reduce,
                                                  const float* residual = nullptr, float* out = nullptr) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        float4 v = load_f32x4<Aligned>(x + 4 * i);
        if constexpr (Add) {
            const float4 r = load_f32x4<Aligned>(residual + 4 * i);
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
            if (out) reinterpret_cast<float4*>(out)[i] = v;
        }
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = (K & ~3) + threadIdx.x; i < K; i += blockDim.x) sum += x[i] * x[i];
    return rsqrtf(block_reduce_sum(sum, reduce) / static_cast<float>(K) + eps);
}

__device__ __forceinline__ float w_to_f32(half v) { return __half2float(v); }
__device__ __forceinline__ float w_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template<class W, int Rows, int Warps, bool HAS_NORM, bool Aligned, bool CacheX = false>
__global__ void k_gemv_float(const float* __restrict__ x, const float* __restrict__ norm_w,
                             const W* __restrict__ w, float* __restrict__ y, int M, int N, int K, float eps) {
    __shared__ float reduce[32];
    __shared__ float inv_rms[Rows];
    extern __shared__ float cached_x[];
    const int lane = threadIdx.x % 32;
    if constexpr (HAS_NORM) {
        for (int m = 0; m < M; ++m) {
            const float inv = row_inverse_rms<Aligned>(x + static_cast<int64_t>(m) * K, K, eps, reduce);
            if (threadIdx.x == 0) inv_rms[m] = inv;
            __syncthreads();
        }
    }
    if constexpr (CacheX) {
        for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
            float4 v = load_f32x4<Aligned>(x + 4 * i);
            if constexpr (HAS_NORM) {
                const float4 nw = load_f32x4<Aligned>(norm_w + 4 * i);
                const float inv = inv_rms[0];
                v = {v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w};
            }
            reinterpret_cast<float4*>(cached_x)[i] = v;
        }
        __syncthreads();
    }
    const int n = blockIdx.x * Warps + threadIdx.x / 32;
    if (n >= N) return;
    float acc[Rows] = {};
    if constexpr (std::is_same_v<W, float>) {
        const W* wr = w + static_cast<int64_t>(n) * K;
        int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            float4 wv = load_f32x4<Aligned>(wr + 4 * i);
            if constexpr (HAS_NORM) {
                float4 nw = load_f32x4<Aligned>(norm_w + 4 * i);
                wv.x *= nw.x; wv.y *= nw.y; wv.z *= nw.z; wv.w *= nw.w;
            }
            #pragma unroll
            for (int m = 0; m < Rows; ++m) if (m < M) {
                float4 xv = load_f32x4<Aligned>(x + static_cast<int64_t>(m) * K + 4 * i);
                acc[m] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
            }
        }
        for (int k = (k4 << 2) + lane; k < K; k += 32) {
            float wv = wr[k];
            if constexpr (HAS_NORM) wv *= norm_w[k];
            #pragma unroll
            for (int m = 0; m < Rows; ++m) if (m < M) {
                acc[m] += x[static_cast<int64_t>(m) * K + k] * wv;
            }
        }
    } else if constexpr (sizeof(W) == 2) {
        const W* wr = w + static_cast<int64_t>(n) * K;
        if constexpr (Aligned) {
            int k8 = K >> 3;
            const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
            for (int i = lane; i < k8; i += 32) {
                uint4 pack = __ldg(wr8 + i);
                const W* wp = reinterpret_cast<const W*>(&pack);
                float wv[8];
                int bk = i << 3;
                #pragma unroll
                for (int j = 0; j < 8; ++j) wv[j] = w_to_f32(wp[j]);
                if constexpr (HAS_NORM) {
                    float4 nw0 = load_f32x4<Aligned>(norm_w + bk);
                    float4 nw1 = load_f32x4<Aligned>(norm_w + bk + 4);
                    wv[0] *= nw0.x; wv[1] *= nw0.y; wv[2] *= nw0.z; wv[3] *= nw0.w;
                    wv[4] *= nw1.x; wv[5] *= nw1.y; wv[6] *= nw1.z; wv[7] *= nw1.w;
                }
                #pragma unroll
                for (int m = 0; m < Rows; ++m) if (m < M) {
                    const float* xm = x + static_cast<int64_t>(m) * K + bk;
                    float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
                    float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 4));
                    acc[m] += x0.x * wv[0] + x0.y * wv[1] + x0.z * wv[2] + x0.w * wv[3]
                            + x1.x * wv[4] + x1.y * wv[5] + x1.z * wv[6] + x1.w * wv[7];
                }
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                float wv = w_to_f32(__ldg(&wr[k]));
                if constexpr (HAS_NORM) wv *= __ldg(&norm_w[k]);
                #pragma unroll
                for (int m = 0; m < Rows; ++m) if (m < M) acc[m] += __ldg(&x[static_cast<int64_t>(m) * K + k]) * wv;
            }
        }
    } else if constexpr (std::is_same_v<W, BlockQ4_K> || std::is_same_v<W, BlockQ5_K>) {
        const int nb = K / 256;
        const W* wb = w + static_cast<int64_t>(n) * nb;

        for (int b = 0; b < nb; ++b) {
            const W* bp = wb + b;
            float d = half_bits_to_f32(__ldg(&bp->d));
            float dmin = half_bits_to_f32(__ldg(&bp->dmin));
            for (int g = 0; g < 4; ++g) {
                const unsigned sc0 = unpack_k_scale_min(bp->scales, 2 * g);
                const unsigned sc1 = unpack_k_scale_min(bp->scales, 2 * g + 1);
                const float d1 = d * (sc0 & 63), mv1 = dmin * (sc0 >> 8);
                const float d2 = d * (sc1 & 63), mv2 = dmin * (sc1 >> 8);
                uint8_t qb = __ldg(&bp->qs[g * 32 + lane]);
                int lo = qb & 15;
                int hi = qb >> 4;
                if constexpr (std::is_same_v<W, BlockQ5_K>) {
                    int bits = __ldg(&bp->qh[lane]) >> (2 * g);
                    lo |= (bits & 1) << 4;
                    hi |= (bits & 2) << 3;
                }
                float w0 = d1 * lo - mv1;
                float w1 = d2 * hi - mv2;
                int k0 = (b << 8) + g * 64 + lane;
                int k1 = k0 + 32;
                if constexpr (HAS_NORM) {
                    w0 *= __ldg(&norm_w[k0]);
                    w1 *= __ldg(&norm_w[k1]);
                }
                #pragma unroll
                for (int m = 0; m < Rows; ++m) if (m < M) {
                    const float* xm = x + static_cast<int64_t>(m) * K;
                    acc[m] += w0 * __ldg(&xm[k0]) + w1 * __ldg(&xm[k1]);
                }
            }
        }
    } else if constexpr (std::is_same_v<W, BlockQ6_K>) {
        const int nb = K / 256;
        const W* wb = w + static_cast<int64_t>(n) * nb;
        int is = lane >> 4;

        for (int b = 0; b < nb; ++b) {
            const BlockQ6_K* bp = wb + b;
            float d = half_bits_to_f32(__ldg(&bp->d));
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* ql = bp->ql + half_idx * 64;
                const uint8_t* qh = bp->qh + half_idx * 32;
                const int8_t* sc = bp->scales + half_idx * 8;
                uint8_t ql0 = __ldg(&ql[lane]);
                uint8_t ql1 = __ldg(&ql[lane + 32]);
                uint8_t qhv = __ldg(&qh[lane]);
                float s0 = d * static_cast<float>(__ldg(&sc[is + 0]));
                float s2 = d * static_cast<float>(__ldg(&sc[is + 2]));
                float s4 = d * static_cast<float>(__ldg(&sc[is + 4]));
                float s6 = d * static_cast<float>(__ldg(&sc[is + 6]));
                float w0 = s0 * static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
                float w1 = s2 * static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
                float w2 = s4 * static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
                float w3 = s6 * static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
                int kbase = (b << 8) + half_idx * 128 + lane;
                if constexpr (HAS_NORM && !CacheX) {
                    w0 *= __ldg(&norm_w[kbase + 0]);
                    w1 *= __ldg(&norm_w[kbase + 32]);
                    w2 *= __ldg(&norm_w[kbase + 64]);
                    w3 *= __ldg(&norm_w[kbase + 96]);
                }
                #pragma unroll
                for (int m = 0; m < Rows; ++m) if (m < M) {
                    if constexpr (CacheX) {
                        const float* xm = cached_x + kbase;
                        acc[m] += w0 * xm[0] + w1 * xm[32] + w2 * xm[64] + w3 * xm[96];
                    } else {
                        const float* xm = x + static_cast<int64_t>(m) * K + kbase;
                        acc[m] += w0 * __ldg(&xm[0]) + w1 * __ldg(&xm[32]) + w2 * __ldg(&xm[64]) + w3 * __ldg(&xm[96]);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<W, BlockQ8_0> || std::is_same_v<W, BlockQ8_A>) {
        const int nb = K / 32;
        const W* wb = w + static_cast<int64_t>(n) * (std::is_same_v<W, BlockQ8_A> ? K / 256 : nb);
        // 8 threads per 32-elem Q8_0 block -> 4 blocks processed in parallel per warp step
        int sub = lane & 7;
        int bi = lane >> 3;
        for (int b = bi; b < nb; b += 4) {
            unsigned word;
            float d;
            if constexpr (std::is_same_v<W, BlockQ8_0>) {
                const auto& bp = wb[b];
                d = half_bits_to_f32(__ldg(&bp.d));
                const auto* q16 = reinterpret_cast<const uint16_t*>(bp.qs) + 2 * sub;
                word = __ldg(q16) | (static_cast<unsigned>(__ldg(q16 + 1)) << 16);
            } else {
                const auto& bp = wb[b / 8];
                d = half_bits_to_f32(__ldg(&bp.d[b % 8]));
                word = __ldg(&bp.qs[(b % 8) * 8 + sub]);
            }
            float q0 = static_cast<float>(static_cast<int8_t>(word)) * d;
            float q1 = static_cast<float>(static_cast<int8_t>(word >> 8)) * d;
            float q2 = static_cast<float>(static_cast<int8_t>(word >> 16)) * d;
            float q3 = static_cast<float>(static_cast<int8_t>(word >> 24)) * d;
            int k_off = (b << 5) + (sub << 2);
            if constexpr (HAS_NORM) {
                float4 nw4 = __ldg(reinterpret_cast<const float4*>(norm_w + k_off));
                q0 *= nw4.x; q1 *= nw4.y; q2 *= nw4.z; q3 *= nw4.w;
            }
            #pragma unroll
            for (int m = 0; m < Rows; ++m) if (m < M) {
                float4 x4 = load_f32x4<Aligned>(x + static_cast<int64_t>(m) * K + k_off);
                acc[m] += q0 * x4.x + q1 * x4.y + q2 * x4.z + q3 * x4.w;
            }
        }
    } else {
        const int nb = K / 32;
        const W* wb = w + static_cast<int64_t>(n) * (std::is_same_v<W, BlockQ4_A> ? K / 256 : nb);
        // 8 threads per 32-elem Q4_0 block -> each thread reads 1 aligned uint16_t (4 nibbles)
        int sub = lane & 7;
        int bi = lane >> 3;
        for (int b = bi; b < nb; b += 4) {
            const uint16_t* qs;
            float d;
            if constexpr (std::is_same_v<W, BlockQ4_A>) {
                const auto& bp = wb[b / 8];
                d = TileQ4Trait<W>::scales(bp, b % 8).x;
                qs = reinterpret_cast<const uint16_t*>(TileQ4Trait<W>::nibbles(bp, b % 8));
            } else {
                d = half_bits_to_f32(__ldg(&wb[b].d));
                qs = reinterpret_cast<const uint16_t*>(wb[b].qs);
            }
            const uint16_t raw2 = __ldg(qs + sub);
            const auto dequant = [&](int q) {
                if constexpr (std::is_same_v<W, BlockQ4_1>) return q * d + half_bits_to_f32(__ldg(&wb[b].m));
                else return (q - 8) * d;
            };
            uint8_t b0 = raw2 & 0xFFu;
            uint8_t b1 = raw2 >> 8;
            float q0 = dequant(b0 & 0x0Fu);
            float q1 = dequant(b1 & 0x0Fu);
            float q2 = dequant(b0 >> 4);
            float q3 = dequant(b1 >> 4);
            int k_lo = (b << 5) + (sub << 1);
            int k_hi = k_lo + 16;
            if constexpr (HAS_NORM) {
                float2 nwl = load_f32x2<Aligned>(norm_w + k_lo);
                float2 nwh = load_f32x2<Aligned>(norm_w + k_hi);
                q0 *= nwl.x; q1 *= nwl.y;
                q2 *= nwh.x; q3 *= nwh.y;
            }
            #pragma unroll
            for (int m = 0; m < Rows; ++m) if (m < M) {
                const float* xm = x + static_cast<int64_t>(m) * K;
                float2 xl = load_f32x2<Aligned>(xm + k_lo);
                float2 xh = load_f32x2<Aligned>(xm + k_hi);
                acc[m] += q0 * xl.x + q1 * xl.y + q2 * xh.x + q3 * xh.y;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        if (m >= M) break;
        float sum = warp_reduce_sum(acc[m]);
        if constexpr (HAS_NORM && !CacheX) sum *= inv_rms[m];
        if (lane == 0) y[static_cast<int64_t>(m) * N + n] = sum;
    }
}

template<class W, bool HAS_NORM>
__global__ void k_gemv_float_coop(const float* __restrict__ x, const float* __restrict__ norm_w,
                                     const W* __restrict__ w, float* __restrict__ y, int N, int K, float eps) {
    __shared__ float reduce[32];
    const int n = blockIdx.x;
    if (n >= N) return;
    x += static_cast<int64_t>(blockIdx.y) * K;
    y += static_cast<int64_t>(blockIdx.y) * N;
    float inv = 1.0f;
    if constexpr (HAS_NORM) {
        inv = row_inverse_rms<true>(x, K, eps, reduce);
    }
    const W* wr = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    if constexpr (std::is_same_v<W, float>) {
        const int k4 = K >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            float4 wv = __ldg(reinterpret_cast<const float4*>(wr) + i);
            if constexpr (HAS_NORM) {
                const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w) + i);
                wv.x *= nw.x; wv.y *= nw.y; wv.z *= nw.z; wv.w *= nw.w;
            }
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x) + i);
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else if constexpr (sizeof(W) == 2) {
        const int k8 = K >> 3;
        const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
        for (int i = threadIdx.x; i < k8; i += blockDim.x) {
            const uint4 pack = __ldg(wr8 + i);
            const W* wp = reinterpret_cast<const W*>(&pack);
            float wv[8];
            const int bk = i << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = w_to_f32(wp[j]);
            if constexpr (HAS_NORM) {
                const float4 nw0 = __ldg(reinterpret_cast<const float4*>(norm_w + bk));
                const float4 nw1 = __ldg(reinterpret_cast<const float4*>(norm_w + bk + 4));
                wv[0] *= nw0.x; wv[1] *= nw0.y; wv[2] *= nw0.z; wv[3] *= nw0.w;
                wv[4] *= nw1.x; wv[5] *= nw1.y; wv[6] *= nw1.z; wv[7] *= nw1.w;
            }
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + bk));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + bk + 4));
            acc += x0.x * wv[0] + x0.y * wv[1] + x0.z * wv[2] + x0.w * wv[3]
                 + x1.x * wv[4] + x1.y * wv[5] + x1.z * wv[6] + x1.w * wv[7];
        }
    }
    float sum = block_reduce_sum(acc, reduce);
    if constexpr (HAS_NORM) sum *= inv;
    if (threadIdx.x == 0) y[n] = sum;
}

template<class W, bool Norm, bool CacheX = false>
void launch_float_gemv(const float* x, const float* norm, const void* weight, float* y,
                       int M, int N, int K, float eps, cudaStream_t stream) {
    const auto* w = static_cast<const W*>(weight);
    const bool aligned = (sizeof(W) != 2 || K % 8 == 0) &&
                         aligned_rows(x, norm, std::is_same_v<W, float> || sizeof(W) == 2 ? w : nullptr, K);
    if constexpr (std::is_same_v<W, float> || sizeof(W) == 2) {
        // Match decode reduction order for both the scalar shared expert
        // gate and the small multi-output hyperconnection projections.
        const bool verify_gate = std::is_same_v<W, float> && !Norm && M > 1 && M <= 8;
        if ((M == 1 || verify_gate) && !CacheX && aligned && N > 0 && N <= 32 && K >= 512 && K % 8 == 0) {
            const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M));
            k_gemv_float_coop<W, Norm><<<grid, 256, 0, stream>>>(x, norm, w, y, N, K, eps);
            return;
        }
    }
    auto launch = [&]<int Warps, int Rows, bool Aligned>(int first, int count) {
        const size_t smem = CacheX ? static_cast<size_t>(K) * sizeof(float) : 0;
        k_gemv_float<W, Rows, Warps, Norm, Aligned, CacheX><<<(N + Warps - 1) / Warps, Warps * 32, smem, stream>>>(
            x + static_cast<int64_t>(first) * K, norm, w, y + static_cast<int64_t>(first) * N, count, N, K, eps);
    };
    for (int m = 0; m < M; m += 8) {
        const int count = std::min(8, M - m);
        if constexpr (CacheX) {
            if constexpr (Norm) {
                if (N >= 16384) {
                    launch.template operator()<16, 1, true>(m, count);
                    continue;
                }
            }
            launch.template operator()<8, 1, true>(m, count);
        } else if (aligned) {
            if (count == 1) launch.template operator()<8, 1, true>(m, count);
            else launch.template operator()<8, 8, true>(m, count);
        } else {
            if (count == 1) launch.template operator()<8, 1, false>(m, count);
            else launch.template operator()<8, 8, false>(m, count);
        }
    }
}

struct Q8DotWeight {
    uint4 lo, hi;
    float d, lo_scale, hi_scale;
};

// A two-byte misalignment uses the preceding word and a bounded final halfword.
__device__ __forceinline__ uint4 load_quant16(const void* p) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    const auto* src = reinterpret_cast<const unsigned*>(address & ~uintptr_t{3});
    const unsigned shift = (address & 2) * 8;
    const unsigned a = __ldg(src), b = __ldg(src + 1), c = __ldg(src + 2), d = __ldg(src + 3);
    const unsigned end = __ldg(reinterpret_cast<const uint16_t*>(p) + 7);
    return make_uint4(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift),
                      __funnelshift_r(c, d, shift), __funnelshift_r(d, end, shift));
}

template<class W>
constexpr bool short_quant = std::is_same_v<W, BlockQ4_0> || std::is_same_v<W, BlockQ8_0>;
template<class W>
constexpr bool q6_quant = std::is_same_v<W, BlockQ6_K> || std::is_same_v<W, BlockQ6_A>;

template<class W>
__device__ __forceinline__ Q8DotWeight load_dot_weight(const W& w, int sub) {
    if constexpr (q6_quant<W>) {
        if constexpr (std::is_same_v<W, BlockQ6_A>) {
            const auto lo = __ldg(reinterpret_cast<const uint4*>(w.ql[sub]));
            const auto hi = __ldg(reinterpret_cast<const uint4*>(w.qh[sub / 2]));
            return {unpack_q6_a(lo, hi, 0, sub % 2), unpack_q6_a(lo, hi, 1, sub % 2),
                    half_bits_to_f32(w.d), float(w.scale[2 * sub]), float(w.scale[2 * sub + 1])};
        } else {
            const int part = sub % 4;
            const auto* ql = w.ql + sub / 4 * 64 + part % 2 * 32;
            const auto* qh = w.qh + sub / 4 * 32;
            return {unpack_q6_words(ql, qh, part), unpack_q6_words(ql + 16, qh + 16, part),
                    half_bits_to_f32(w.d), float(w.scales[2 * sub]), float(w.scales[2 * sub + 1])};
        }
    } else if constexpr (std::is_same_v<W, BlockQ8_0>) {
        return {load_quant16(w.qs), load_quant16(w.qs + 16), half_bits_to_f32(w.d), 0.f, 0.f};
    } else if constexpr (std::is_same_v<W, BlockQ8_A>) {
        const auto* q = reinterpret_cast<const uint4*>(w.qs + 8 * sub);
        return {__ldg(q), __ldg(q + 1), half_bits_to_f32(w.d[sub]), 0.f, 0.f};
    } else if constexpr (TileQ4_144<W> || std::is_same_v<W, BlockQ4_0>) {
        uint4 q;
        float2 scales;
        if constexpr (TileQ4_144<W>) {
            q = TileQ4Trait<W>::load_nibbles(w, sub);
            scales = TileQ4Trait<W>::scales(w, sub);
        } else {
            q = load_quant16(w.qs);
            scales = make_float2(half_bits_to_f32(w.d), 0.f);
        }
        return {unpack_q4_words(q, 0), unpack_q4_words(q, 4), scales.x, scales.y, 0.f};
    } else {
        const auto* q = reinterpret_cast<const uint4*>(w.qs + sub / 2 * 32);
        auto lo = unpack_q4_words(__ldg(q), sub % 2 * 4);
        auto hi = unpack_q4_words(__ldg(q + 1), sub % 2 * 4);
        if constexpr (std::is_same_v<W, BlockQ5_K>) {
            auto extend = [sub](uint4 low, uint4 high) {
                constexpr unsigned mask = 0x01010101u;
                return make_uint4(low.x | (((high.x >> sub) & mask) << 4),
                                  low.y | (((high.y >> sub) & mask) << 4),
                                  low.z | (((high.z >> sub) & mask) << 4),
                                  low.w | (((high.w >> sub) & mask) << 4));
            };
            const auto* high = reinterpret_cast<const uint4*>(w.qh);
            lo = extend(lo, __ldg(high));
            hi = extend(hi, __ldg(high + 1));
        }
        const unsigned scales = unpack_k_scale_min(w.scales, sub);
        return {lo, hi, half_bits_to_f32(w.d) * (scales & 63), half_bits_to_f32(w.dmin) * (scales >> 8), 0.f};
    }
}

template<class W>
__device__ __forceinline__ float dot_prepared(Q8DotWeight w, uint4 lo, uint4 hi, float4 stats) {
    const int l = dot_q8_words(w.lo, lo), h = dot_q8_words(w.hi, hi);
    if constexpr (q6_quant<W>)
        return w.d * (w.lo_scale * (stats.x * l - 32.f * stats.y) + w.hi_scale * (stats.x * h - 32.f * stats.z));
    else if constexpr (std::is_same_v<W, BlockQ4_A> || std::is_same_v<W, BlockQ4_0>)
        return w.d * (stats.x * (l + h) - 8.f * stats.w);
    else if constexpr (std::is_same_v<W, BlockQ8_A> || std::is_same_v<W, BlockQ8_0>)
        return w.d * stats.x * (l + h);
    else
        return w.d * stats.x * (l + h) - w.lo_scale * stats.w;
}

__device__ __forceinline__ uint4 load_q6_slice(const uint8_t* p) {
    // Q6_K's quant payload has scale bytes after it, so the final aligned window fits.
    const auto address = reinterpret_cast<uintptr_t>(p);
    const auto* src = reinterpret_cast<const uint2*>(address & ~uintptr_t{7});
    const uint2 a = __ldg(src), b = __ldg(src + 1), c = __ldg(src + 2);
    const bool word = (address & 4) != 0;
    const unsigned shift = (address & 2) * 8;
    return make_uint4(__funnelshift_r(word ? a.y : a.x, word ? b.x : a.y, shift),
                      __funnelshift_r(word ? b.x : a.y, word ? b.y : b.x, shift),
                      __funnelshift_r(word ? b.y : b.x, word ? c.x : b.y, shift),
                      __funnelshift_r(word ? c.x : b.y, word ? c.y : c.x, shift));
}

// Four lanes consume a block. Each loads three 16-byte slices once and reuses
// them across the four planes of its half block and all M tokens in the batch.
template <int Rows, int WARPS>
__global__ void k_gemv_stream_q6_k_batched(const BlockQ8_1* __restrict__ x,
                                           const BlockQ6_K* __restrict__ w,
                                           float* __restrict__ y, int M, int N, int K) {
    const int row = blockIdx.x * WARPS + threadIdx.x / 32;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int half = (lane / 2) % 2;
    const int slice = lane % 2;
    const int blocks = K / 256;
    const int64_t x_stride = K / 32;
    const auto* wr = w + static_cast<int64_t>(row) * blocks;
    float sum[Rows] = {};
    #pragma unroll 2
    for (int b = lane / 4; b < blocks; b += 8) {
        const auto& weight = wr[b];
        const int offset = 16 * slice;
        const uint4 l0 = load_q6_slice(weight.ql + half * 64 + offset);
        const uint4 l1 = load_q6_slice(weight.ql + half * 64 + offset + 32);
        const uint4 h = load_q6_slice(weight.qh + half * 32 + offset);
        const float wd = half_bits_to_f32(weight.d);
        float partial[Rows] = {};
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const uint4 low = unpack_q4_words(part % 2 ? l1 : l0, part / 2 * 4);
            const auto bits = [part](unsigned q) { return ((q >> (part * 2)) & 0x03030303u) << 4; };
            const uint4 q = make_uint4(low.x | bits(h.x), low.y | bits(h.y), low.z | bits(h.z), low.w | bits(h.w));
            const float scale = __ldg(&weight.scales[half * 8 + 2 * part + slice]);
            #pragma unroll
            for (int m = 0; m < Rows; ++m) {
                if (m >= M) break;
                const auto* act = x + static_cast<int64_t>(m) * x_stride + b * 8 + half * 4 + part;
                const uint4 a = __ldg(reinterpret_cast<const uint4*>(act) + slice);
                const float d = __ldg(&act->d);
                const float correction = __ldg(slice ? &act->s_hi : &act->s_lo);
                partial[m] += scale * (d * dot_q8_words(q, a) - 32.f * correction);
            }
        }
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            if (m >= M) break;
            sum[m] += wd * partial[m];
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        if (m >= M) break;
        const float total = warp_reduce_sum(sum[m]);
        if (lane == 0) y[static_cast<int64_t>(m) * N + row] = total;
    }
}

__device__ __forceinline__ float stream_q6_k(const BlockQ8_1* x, const BlockQ6_K* w, int blocks, int lane) {
    const int half = lane / 2 % 2, slice = lane % 2;
    float sum = 0.f;
    #pragma unroll 2
    for (int b = lane / 4; b < blocks; b += 8) {
        const auto& weight = w[b];
        const int offset = 16 * slice;
        const uint4 l0 = load_q6_slice(weight.ql + half * 64 + offset);
        const uint4 l1 = load_q6_slice(weight.ql + half * 64 + offset + 32);
        const uint4 h = load_q6_slice(weight.qh + half * 32 + offset);
        const auto* act = x + b * 8 + half * 4;
        float partial = 0.f;
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const uint4 low = unpack_q4_words(part % 2 ? l1 : l0, part / 2 * 4);
            const auto bits = [part](unsigned q) { return ((q >> (part * 2)) & 0x03030303u) << 4; };
            const uint4 q = make_uint4(low.x | bits(h.x), low.y | bits(h.y), low.z | bits(h.z), low.w | bits(h.w));
            const uint4 a = __ldg(reinterpret_cast<const uint4*>(act + part) + slice);
            const float d = __ldg(&act[part].d);
            const float correction = __ldg(slice ? &act[part].s_hi : &act[part].s_lo);
            const float scale = __ldg(&weight.scales[half * 8 + 2 * part + slice]);
            partial += scale * (d * dot_q8_words(q, a) - 32.f * correction);
        }
        sum += half_bits_to_f32(weight.d) * partial;
    }
    return sum;
}

template <typename W, int NR, int WARPS, bool StreamQ6 = false>
__device__ __forceinline__ void gemv_q8_1_rows(const BlockQ8_1* __restrict__ x, const W* __restrict__ w,
                                                float* __restrict__ y, int N, int K, int block) {
    int row = (block * WARPS + threadIdx.x / 32) * NR;
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    constexpr int groups = short_quant<W> ? 1 : 8;
    const int blocks = K / (32 * groups);
    const auto* wr = w + static_cast<int64_t>(row) * blocks;
    if constexpr (StreamQ6) {
        const float total = warp_reduce_sum(stream_q6_k(x, wr, blocks, lane));
        if (lane == 0) y[row] = total;
        return;
    }
    float acc[NR] = {};
    #pragma unroll (short_quant<W> ? 2 : 1)
    for (int b = lane; b < K / 32; b += 32) {
        const auto* qs = reinterpret_cast<const uint4*>(x + b);
        uint4 lo = __ldg(qs);
        uint4 hi = __ldg(qs + 1);
        float4 stats = __ldg(reinterpret_cast<const float4*>(qs + 2));
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r == 0 || row + r < N) {
                const auto basis = load_dot_weight(wr[r * blocks + b / groups], b % groups);
                acc[r] += dot_prepared<W>(basis, lo, hi, stats);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float total = warp_reduce_sum(acc[r]);
        if (lane == 0 && row + r < N) y[row + r] = total;
    }
}

template <typename W, int NR, int WARPS, bool StreamQ6>
__global__ void k_gemv_q8_1(const BlockQ8_1* x, const W* w, float* y, int N, int K) {
    gemv_q8_1_rows<W, NR, WARPS, StreamQ6>(x, w, y, N, K, blockIdx.x);
}

template <int NR, int WARPS>
__global__ void k_gemv_q4_a_and_q8_a(const BlockQ8_1* x, const BlockQ4_A* w4, const BlockQ8_A* w8,
                                      float* y4, float* y8, int N4, int N8, int K, int q4_blocks) {
    const int block = blockIdx.x;
    if (block < q4_blocks) gemv_q8_1_rows<BlockQ4_A, NR, WARPS>(x, w4, y4, N4, K, block);
    else gemv_q8_1_rows<BlockQ8_A, NR, WARPS>(x, w8, y8, N8, K, block - q4_blocks);
}

template <typename W, int NR = 2, int WARPS = 4>
void launch_gemv_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream) {
    constexpr int rows = NR * WARPS;
    const auto run = [&]<bool StreamQ6>() {
        k_gemv_q8_1<W, NR, WARPS, StreamQ6><<<(N + rows - 1) / rows, WARPS * 32, 0, stream>>>(
            static_cast<const BlockQ8_1*>(x), static_cast<const W*>(w), y, N, K);
    };
    if constexpr (std::is_same_v<W, BlockQ6_K> && NR == 1)
        if (N >= 100000 && K >= 4096 && (reinterpret_cast<uintptr_t>(w) & 7) == 0) return run.template operator()<true>();
    run.template operator()<false>();
}

template<int DefaultWarps = 4, class Launch>
void with_gemv_geometry(GemvGeometry geometry, const Launch& launch) {
    const int warps = geometry.warps == 4 || geometry.warps == 8 ? geometry.warps : DefaultWarps;
    if (warps == 4) {
        if (geometry.rows_per_warp == 1) launch.template operator()<1, 4>();
        else launch.template operator()<2, 4>();
    } else {
        if (geometry.rows_per_warp == 1) launch.template operator()<1, 8>();
        else launch.template operator()<2, 8>();
    }
}

template <typename W, int DefaultWarps = 4>
void launch_gemv_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream, GemvGeometry geometry) {
    with_gemv_geometry<DefaultWarps>(geometry, [&]<int Rows, int Warps>() {
        launch_gemv_q8_1<W, Rows, Warps>(x, w, y, N, K, stream);
    });
}

template<class W, int Rows, int OutputRows, bool Cache, bool Grouped = false>
__global__ void k_gemv_batched_q8_1(const uint4* __restrict__ x, const W* __restrict__ w,
                                    float* __restrict__ y, int M, int N, int K) {
    if constexpr (Grouped) {
        const int first = blockIdx.y * Rows;
        x += static_cast<int64_t>(first) * (K / 32) * 3;
        y += static_cast<int64_t>(first) * N;
    }
    constexpr int groups_per_block = short_quant<W> ? 1 : 8;
    const int groups = K / 32;
    const int kblocks = groups / groups_per_block;
    extern __shared__ uint4 cache[];
    if constexpr (Cache) {
        for (int i = threadIdx.x; i < 3 * M * groups; i += blockDim.x) cache[i] = __ldg(x + i);
        __syncthreads();
    }
    const int n = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * OutputRows;
    if (n >= N) return;
    const int lane = threadIdx.x % 32;
    float acc[OutputRows][Rows] = {};
    for (int b = lane; b < groups; b += 32) {
        decltype(load_dot_weight(*w, 0)) basis[OutputRows];
        #pragma unroll
        for (int r = 0; r < OutputRows; ++r) if (n + r < N) {
            const auto& weight = w[static_cast<int64_t>(n + r) * kblocks + b / groups_per_block];
            basis[r] = load_dot_weight(weight, b % groups_per_block);
        }
        #pragma unroll
        for (int m = 0; m < Rows; ++m) if (m < M) {
            const int i = 3 * (m * groups + b);
            const uint4 lo = Cache ? cache[i] : __ldg(x + i);
            const uint4 hi = Cache ? cache[i + 1] : __ldg(x + i + 1);
            const uint4 v = Cache ? cache[i + 2] : __ldg(x + i + 2);
            const float4 stats = make_float4(__uint_as_float(v.x), __uint_as_float(v.y),
                                              __uint_as_float(v.z), __uint_as_float(v.w));
            #pragma unroll
            for (int r = 0; r < OutputRows; ++r) if (n + r < N)
                acc[r][m] += dot_prepared<W>(basis[r], lo, hi, stats);
        }
    }
    #pragma unroll
    for (int r = 0; r < OutputRows; ++r) {
        #pragma unroll
        for (int m = 0; m < Rows; ++m) if (m < M) {
            const float sum = warp_reduce_sum(acc[r][m]);
            if (lane == 0 && n + r < N) y[static_cast<int64_t>(m) * N + n + r] = sum;
        }
    }
}

template<class W, int Rows, bool Cache>
__global__ void k_gemv_batched_q8_1_indexed(const uint4* __restrict__ x, const W* __restrict__ w,
                                            const int32_t* __restrict__ row_ids,
                                            float* __restrict__ y, int M, int N, int K) {
    constexpr int groups_per_block = short_quant<W> ? 1 : 8;
    const int groups = K / 32;
    const int kblocks = groups / groups_per_block;
    extern __shared__ uint4 cache[];
    if constexpr (Cache) {
        for (int i = threadIdx.x; i < 3 * M * groups; i += blockDim.x) cache[i] = __ldg(x + i);
        __syncthreads();
    }
    const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (n >= N) return;
    const int32_t wrow = __ldg(row_ids + n);
    const int lane = threadIdx.x % 32;
    float acc[Rows] = {};
    if (wrow >= 0) {
        for (int b = lane; b < groups; b += 32) {
            const auto& weight = w[static_cast<int64_t>(wrow) * kblocks + b / groups_per_block];
            const auto basis = load_dot_weight(weight, b % groups_per_block);
            #pragma unroll
            for (int m = 0; m < Rows; ++m) if (m < M) {
                const int i = 3 * (m * groups + b);
                const uint4 lo = Cache ? cache[i] : __ldg(x + i);
                const uint4 hi = Cache ? cache[i + 1] : __ldg(x + i + 1);
                const uint4 v = Cache ? cache[i + 2] : __ldg(x + i + 2);
                const float4 stats = make_float4(__uint_as_float(v.x), __uint_as_float(v.y),
                                                  __uint_as_float(v.z), __uint_as_float(v.w));
                acc[m] += dot_prepared<W>(basis, lo, hi, stats);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) if (m < M) {
        const float sum = wrow >= 0 ? warp_reduce_sum(acc[m]) : -INFINITY;
        if (lane == 0) y[static_cast<int64_t>(m) * N + n] = sum;
    }
}

__device__ __forceinline__ void cp_async_cg16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ int2 ld_global_cs_int2(const int2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int2 v;
    asm("ld.global.cs.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned v;
    asm("ld.global.cs.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint16_t>(v);
#else
    return __ldg(p);
#endif
}

// Match the original DP4A lane chains. Tensor cores only compute the
// integer dots; the order of all FP32 additions stays unchanged.
template<int K>
__global__ void __launch_bounds__(K <= 512 ? 64 : (K <= 1024 ? 128 : 256), K >= 2048 ? 3 : 4)
k_q4a_verify(const BlockQ8_1* __restrict__ x,
             const uint4* __restrict__ weights,
             float* __restrict__ y, int M, int N) {
    static_assert(K == 512 || K == 1024 || K == 2048 || K == 4096);
    constexpr int groups = K / 32;
    constexpr int TG = K == 512 ? 16 : 32;
    constexpr int stages = groups / TG;
    constexpr int bufs = stages > 1 ? 2 : 1;
    constexpr int warps = K <= 512 ? 2 : (K <= 1024 ? 4 : 8);
    constexpr int stage_iters = TG / warps;
    constexpr int total_chunks = (groups / 8) * (sizeof(BlockQ4_A) / sizeof(uint4));
    constexpr int stage_chunks = (TG / 8) * (sizeof(BlockQ4_A) / sizeof(uint4));
    static_assert(sizeof(BlockQ8_1) == 48);
    static_assert(sizeof(BlockQ4_A) == 144);
    static_assert(groups == stages * TG);
    static_assert(TG == stage_iters * warps);

    __shared__ uint4 tile[bufs][16][stage_chunks + 1];
    // [b_loc][token][word]: 40 B/group (drops s_lo/s_hi), zero LDS.64 bank conflicts.
    __shared__ uint2 sx_qs[TG][8][4];
    __shared__ float2 sx_ds[TG][8];
    __shared__ float partial[warps][128];

    const int tid = threadIdx.x, lane = tid & 31, sub = tid >> 5;
    const int base = blockIdx.x * 16;
    const int g = lane >> 2, word = lane & 3;
    const int token = min(g, M - 1);
    const int t0 = min(2 * word, M - 1), t1 = min(2 * word + 1, M - 1);

    auto issue_stage = [&](int stage, int buf) {
        const int64_t stage_off = static_cast<int64_t>(base) * total_chunks + stage * stage_chunks;
        for (int i = tid; i < 16 * stage_chunks; i += 32 * warps) {
            const int r = i / stage_chunks;
            const int c = i % stage_chunks;
            cp_async_cg16(&tile[buf][r][c], weights + stage_off + static_cast<int64_t>(r) * total_chunks + c);
        }
        cp_async_commit();
    };
    auto load_x_stage = [&](int stage) {
        const int b_base = stage * TG;
        for (int idx = tid; idx < TG * 8; idx += 32 * warps) {
            const int b_loc = idx >> 3;
            const int m = idx & 7;
            if (m < M) {
                const uint4* src = reinterpret_cast<const uint4*>(&x[static_cast<int64_t>(m) * groups + b_base + b_loc]);
                const uint4 qlo = __ldg(src);
                const uint4 qhi = __ldg(src + 1);
                const float4 meta = __ldg(reinterpret_cast<const float4*>(src + 2));
                sx_qs[b_loc][m][0] = make_uint2(qlo.x, qhi.x);
                sx_qs[b_loc][m][1] = make_uint2(qlo.y, qhi.y);
                sx_qs[b_loc][m][2] = make_uint2(qlo.z, qhi.z);
                sx_qs[b_loc][m][3] = make_uint2(qlo.w, qhi.w);
                sx_ds[b_loc][m] = make_float2(meta.x, meta.w);
            }
        }
    };

    float4 v[stage_iters] = {};
    issue_stage(0, 0);
    load_x_stage(0);
    cp_async_wait<0>();
    __syncthreads();

    // Each stage advances b by TG (32 for K>=1024), so v[i] accumulates the exact
    // same original DP4A lane chain (b = l, l+32, l+64, ...) sequentially.
    #pragma unroll 1
    for (int stage = 0; stage < stages; ++stage) {
        const int cur = stages > 1 ? (stage & 1) : 0;
        if constexpr (stages > 1) {
            if (stage + 1 < stages) issue_stage(stage + 1, cur ^ 1);
        }
        #pragma unroll
        for (int i = 0; i < stage_iters; ++i) {
            const int b_loc = i * warps + sub;
            const int blk = b_loc / 8;
            const int s = b_loc & 7;
            const auto& a = reinterpret_cast<const BlockQ4_A*>(tile[cur][g])[blk];
            const auto& c = reinterpret_cast<const BlockQ4_A*>(tile[cur][g + 8])[blk];
            const unsigned q0 = a.qs[s * 4 + word], q1 = c.qs[s * 4 + word];
            const uint2 act = sx_qs[b_loc][token][word];
            int4 dot;
            constexpr unsigned mask = 0x0f0f0f0fu;
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(dot.x), "=r"(dot.y), "=r"(dot.z), "=r"(dot.w)
                : "r"(q0 & mask), "r"(q1 & mask), "r"((q0 >> 4) & mask), "r"((q1 >> 4) & mask),
                  "r"(act.x), "r"(act.y), "r"(0));
            const float d0 = half_bits_to_f32(a.d[s]), d1 = half_bits_to_f32(c.d[s]);
            const float2 ds0 = sx_ds[b_loc][t0];
            const float2 ds1 = sx_ds[b_loc][t1];
            auto& acc = v[i];
            acc.x += d0 * (ds0.x * dot.x - 8.f * ds0.y);
            acc.y += d0 * (ds1.x * dot.y - 8.f * ds1.y);
            acc.z += d1 * (ds0.x * dot.z - 8.f * ds0.y);
            acc.w += d1 * (ds1.x * dot.w - 8.f * ds1.y);
        }
        if constexpr (stages > 1) {
            if (stage + 1 < stages) {
                __syncthreads();
                load_x_stage(stage + 1);
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }
    // Fold the high lane offsets locally and the remaining offsets across warps.
    #pragma unroll
    for (int step = stage_iters / 2; step; step /= 2) {
        #pragma unroll
        for (int j = 0; j < step; ++j) {
            v[j].x = __fadd_rn(v[j].x, v[j + step].x);
            v[j].y = __fadd_rn(v[j].y, v[j + step].y);
            v[j].z = __fadd_rn(v[j].z, v[j + step].z);
            v[j].w = __fadd_rn(v[j].w, v[j + step].w);
        }
    }
    partial[sub][lane]      = v[0].x;
    partial[sub][lane + 32] = v[0].y;
    partial[sub][lane + 64] = v[0].z;
    partial[sub][lane + 96] = v[0].w;
    __syncthreads();
    for (int out_idx = tid; out_idx < 128; out_idx += 32 * warps) {
        const int out_lane = out_idx & 31;
        const int out_sub  = out_idx >> 5;
        const int out_g    = out_lane >> 2;
        const int out_word = out_lane & 3;
        const int m = out_word * 2 + (out_sub & 1);
        if (m >= M) continue;
        float sums[warps / 2];
        #pragma unroll
        for (int j = 0; j < warps / 2; ++j)
            sums[j] = __fadd_rn(partial[j][out_idx], partial[j + warps / 2][out_idx]);
        #pragma unroll
        for (int step = warps / 4; step; step /= 2) {
            #pragma unroll
            for (int j = 0; j < step; ++j) sums[j] = __fadd_rn(sums[j], sums[j + step]);
        }
        y[static_cast<int64_t>(m) * N + base + out_g + (out_sub >> 1) * 8] = sums[0];
    }
}

// Each four-lane team owns one original K lane. Distribute its integer
// products for four tokens, then reduce-scatter before FP scaling.
// BN output rows reuse each activation load in registers and stream cold weights.
template<int Tiles, int BN = 1>
__global__ void k_hc_verify_q8(const BlockQ8_1* __restrict__ x, const BlockQ8_A* __restrict__ w,
                               float* __restrict__ y, int M, int N) {
    __shared__ float partial[BN][4 * Tiles][32];
    const int col_base = blockIdx.x * BN;
    const int lane = threadIdx.x >> 2, part = threadIdx.x & 3;
    const int m = min(part, M - 1);
    float sums[BN][Tiles] = {};
    #pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const int g = lane + 32 * i;
        int2 q[BN];
        float scale[BN];
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            const auto& block = w[static_cast<int64_t>(col_base + r) * 32 + g / 8];
            q[r] = ld_global_cs_int2(reinterpret_cast<const int2*>(block.qs) + (g & 7) * 4 + part);
            scale[r] = half_bits_to_f32(ld_global_cs_u16(&block.d[g & 7]));
        }
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            int d[BN][4];
            float xd_m = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = min(t * 4 + j, M - 1);
                const auto& a = x[row * 256 + g];
                const int2 p = __ldg(reinterpret_cast<const int2*>(a.qs) + part);
                const float xd = __ldg(&a.d);
                if (j == m) xd_m = xd;
                #pragma unroll
                for (int r = 0; r < BN; ++r)
                    d[r][j] = __dp4a(q[r].y, p.y, __dp4a(q[r].x, p.x, 0));
            }
            // Keep the token whose low bit equals ours, exchange the other.
            #pragma unroll
            for (int r = 0; r < BN; ++r) {
                const int lo = (part & 1) ? d[r][1] : d[r][0];
                const int hi = (part & 1) ? d[r][3] : d[r][2];
                const int al = lo + __shfl_xor_sync(0xffffffffu, (part & 1) ? d[r][0] : d[r][1], 1);
                const int ah = hi + __shfl_xor_sync(0xffffffffu, (part & 1) ? d[r][2] : d[r][3], 1);
                const int dot = ((part & 2) ? ah : al) +
                    __shfl_xor_sync(0xffffffffu, (part & 2) ? al : ah, 2);
                sums[r][t] += scale[r] * xd_m * dot;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) partial[r][4 * t + part][lane] = sums[r][t];
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int row = 4 * t + threadIdx.x / 32;
            const float value = warp_reduce_sum(partial[r][row][threadIdx.x % 32]);
            if (threadIdx.x % 32 == 0 && row < M) y[static_cast<int64_t>(row) * N + col_base + r] = value;
        }
    }
}

template<class W>
void launch_batched_q8_1(const void* x, const void* w, float* y, int M, int N, int K,
                         cudaStream_t stream, GemvGeometry geometry, bool cache) {
    const bool lm_head = (std::is_same_v<W, BlockQ4_K> || q6_quant<W>) && N >= 100000;
    if (std::is_same_v<W, BlockQ8_A> && N <= 512) {
        geometry.warps = N <= 64 ? 1 : 2;
        geometry.rows_per_warp = 1;
    }
    if (geometry.warps != 1 && geometry.warps != 2 && geometry.warps != 4 && geometry.warps != 8)
        geometry.warps = std::is_same_v<W, BlockQ6_K> && lm_head && K <= 1024 ? 8 : 4;
    if (geometry.rows_per_warp != 1 && geometry.rows_per_warp != 2) {
        const bool wide_q6_a = std::is_same_v<W, BlockQ6_A> && N >= 4096 && K >= 4096;
        geometry.rows_per_warp = M == 1 && !lm_head && !wide_q6_a ? 2 : 1;
    }
    if (M == 1 && !cache) {
        launch_gemv_q8_1<W>(x, w, y, N, K, stream, geometry);
        return;
    }
    if constexpr (std::is_same_v<W, BlockQ6_K>) {
        if (lm_head && K >= 4096 && !cache) {
            auto run_q6 = [&]<int Rows>() {
                constexpr int kWarps = 4;
                k_gemv_stream_q6_k_batched<Rows, kWarps><<<(N + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    static_cast<const BlockQ8_1*>(x), static_cast<const BlockQ6_K*>(w), y, M, N, K);
            };
            switch (M) {
                case 2: run_q6.template operator()<2>(); break;
                case 3: run_q6.template operator()<3>(); break;
                case 4: run_q6.template operator()<4>(); break;
                case 5: run_q6.template operator()<5>(); break;
                case 6: run_q6.template operator()<6>(); break;
                case 7: run_q6.template operator()<7>(); break;
                default: run_q6.template operator()<8>(); break;
            }
            return;
        }
    }
    const int warps = geometry.warps;
    const size_t bytes = static_cast<size_t>(M) * (K / 32) * sizeof(BlockQ8_1);
    cache = cache && bytes <= 48 * 1024;
    auto launch = [&]<int Rows>() {
        auto run = [&]<int OutputRows, bool Cache>() {
            const int cols = warps * OutputRows;
            k_gemv_batched_q8_1<W, Rows, OutputRows, Cache><<<(N - 1) / cols + 1, warps * 32, Cache ? bytes : 0, stream>>>(
                static_cast<const uint4*>(x), static_cast<const W*>(w), y, M, N, K);
        };
        if (geometry.rows_per_warp == 2) {
            if (cache) run.template operator()<2, true>();
            else run.template operator()<2, false>();
        } else {
            if (cache) run.template operator()<1, true>();
            else run.template operator()<1, false>();
        }
    };
    switch (M) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        default: launch.template operator()<8>(); break;
    }
}

template <int WARPS_PER_BLOCK, bool HAS_NORM, bool HAS_RES = false>
__device__ __forceinline__ void prepare_q8_smem(
    const float* __restrict__ x,
    const float* __restrict__ res_b,
    const float* __restrict__ norm_w,
    float* __restrict__ res_out,
    int K, float eps,
    float* __restrict__ sh_d,
    float* __restrict__ sh_neg8sum,
    int32_t* __restrict__ sh_q8_qs)
{
    __shared__ float red_buf[32];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float inv = 1.0f;
    if constexpr (HAS_NORM)
        inv = row_inverse_rms<true, HAS_RES>(x, K, eps, red_buf, res_b, blockIdx.x == 0 ? res_out : nullptr);
    const int nb = K / 32;
    for (int b = wid; b < nb; b += WARPS_PER_BLOCK) {
        int idx = (b << 5) + lane;
        float v = __ldg(&x[idx]);
        if constexpr (HAS_RES) v += __ldg(&res_b[idx]);
        if constexpr (HAS_NORM) v *= inv * __ldg(&norm_w[idx]);
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float d_x = amax / 127.0f;
        float id_x = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id_x)));

        const int q_sum = sh_neg8sum ? __reduce_add_sync(0xffffffffu, q) : 0;
        int q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
        int q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
        int q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
        if ((lane & 3) == 0) {
            sh_q8_qs[b * 9 + (lane >> 2)] =
                (q & 255u) | ((q1 & 255u) << 8) | ((q2 & 255u) << 16) | ((q3 & 255u) << 24);
        }
        if (lane == 0) {
            sh_d[b] = d_x;
            if (sh_neg8sum) sh_neg8sum[b] = -8.0f * d_x * static_cast<float>(q_sum);
        }
    }
    __syncthreads();
}

template<class W, int Warps, bool Norm, bool Residual>
__global__ void k_gemv_a_dp4a(const float* x, const float* res_b, const float* norm_w, const W* w,
                             float* res_out, float* y, int N, int K, float eps) {
    constexpr bool q4 = std::is_same_v<W, BlockQ4_A>;
    extern __shared__ float smem[];
    const int nb = K / 32;
    float* neg8sum = q4 ? smem + nb : nullptr;
    auto* words = reinterpret_cast<int*>(smem + (q4 ? 2 * nb : nb));
    prepare_q8_smem<Warps, Norm, Residual>(x, res_b, norm_w, res_out, K, eps, smem, neg8sum, words);

    const int n = blockIdx.x * Warps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (n >= N) return;
    const auto* wb = w + static_cast<int64_t>(n) * (K / 256);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const auto& block = wb[b / 8];
        const int sub = b % 8;
        const int* a = words + b * 9;
        const uint4 lo = make_uint4(a[0], a[1], a[2], a[3]);
        const uint4 hi = make_uint4(a[4], a[5], a[6], a[7]);
        const auto basis = load_dot_weight(block, sub);
        const int dot = dot_q8_words(basis.lo, lo) + dot_q8_words(basis.hi, hi);
        if constexpr (q4)
            acc += basis.d * (static_cast<float>(dot) * smem[b] + neg8sum[b]);
        else
            acc += basis.d * smem[b] * static_cast<float>(dot);
    }
    const float sum = warp_reduce_sum(acc);
    if (lane == 0) y[n] = sum;
}

template<class W, bool Norm, bool Residual>
void launch_a_dp4a(const float* x, const float* res_b, const float* norm, const void* weight,
                    float* res_out, float* y, int N, int K, float eps, cudaStream_t stream) {
    const size_t smem = static_cast<size_t>(K / 32) * (std::is_same_v<W, BlockQ4_A> ? 44 : 40);
    // The reduction buffer in prepare_q8_smem also counts against default shared memory.
    if (smem > 48 * 1024 - (Norm ? 32 * sizeof(float) : 0))
        throw std::invalid_argument("Fused GEMV exceeds the default CUDA shared-memory limit");
    const auto* w = static_cast<const W*>(weight);
    if (N <= 512)
        k_gemv_a_dp4a<W, 4, Norm, Residual><<<(N + 3) / 4, 128, smem, stream>>>(x, res_b, norm, w, res_out, y, N, K, eps);
    else
        k_gemv_a_dp4a<W, 8, Norm, Residual><<<(static_cast<int64_t>(N) + 7) / 8, 256, smem, stream>>>(x, res_b, norm, w, res_out, y, N, K, eps);
}

template<class W, bool Norm, int Kind = -1>
void linear_decode(const float* x, const float* norm, const void* w, float* y,
                   int M, int N, int K, float eps, cudaStream_t stream) {
    if constexpr (Kind >= 0) {
        if ((Kind == 7 && M > 8) || (M >= 16 && K % (Kind >= 5 ? 256 : 32) == 0)) {
            matmul::launch_wmma<Kind, Norm>(x, norm, w, y, M, N, K, eps, stream);
            return;
        }
    }
    if (M == 1 && K <= 8192 && K % 256 == 0) {
        if constexpr (std::is_same_v<W, BlockQ4_A> || std::is_same_v<W, BlockQ8_A>) {
            if (aligned_rows(x, norm, w, K)) {
                launch_a_dp4a<W, Norm, false>(x, nullptr, norm, w, nullptr, y, N, K, eps, stream);
                return;
            }
        } else if constexpr (std::is_same_v<W, BlockQ6_K>) {
            if (aligned_rows(x, norm, nullptr, K)) {
                launch_float_gemv<W, Norm, true>(x, norm, w, y, M, N, K, eps, stream);
                return;
            }
        }
    }
    launch_float_gemv<W, Norm>(x, norm, w, y, M, N, K, eps, stream);
}

template<class W>
void linear_unfused(const float* x, const void* w, float* y, int M, int N, int K,
                    void* scratch, cudaStream_t stream) {
    auto* weights = static_cast<float*>(scratch);
    k_dequant_f32<<<dim3((K / 32 + 127) / 128, N), 128, 0, stream>>>(static_cast<const W*>(w), weights, K);
    linear_f32(x, weights, y, M, N, K, stream);
}

template <int WK>
__global__ void k_repacked_k_linear(const float* x, const void* w, float* y, int N, int K) {
    const int n = blockIdx.x * 4 + threadIdx.x / 32;
    if (n >= N) return;
    const int m = blockIdx.y;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int k = lane; k < K; k += 32) {
        sum = fmaf(x[static_cast<int64_t>(m) * K + k], dequant_weight_elem<WK>(w, n, k - lane, lane, K), sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[static_cast<int64_t>(m) * N + n] = sum;
}

template<int Kind>
void launch_repacked_k(const float* x, const void* w, float* y, int M, int N, int K,
                        cudaStream_t stream, bool allow_wmma) {
    if (M >= 16 && allow_wmma) {
        matmul::launch_wmma<Kind, false>(x, nullptr, w, y, M, N, K, 0.f, stream);
        return;
    }
    for (int row = 0; row < M;) {
        const int count = std::min(M - row, 65535);
        k_repacked_k_linear<Kind><<<dim3((N + 3) / 4, count), 128, 0, stream>>>(
            x + static_cast<int64_t>(row) * K, w, y + static_cast<int64_t>(row) * N, N, K);
        row += count;
    }
}

template<class Codec, int Rows, bool Aligned, bool Native = false>
__global__ void k_codebook_gemv(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                float* __restrict__ y, int M, int N, int K) {
    constexpr int warps = 4;
    constexpr int groups = Codec::kBlockSize / 32;
    const int col = blockIdx.x * warps + threadIdx.x / 32;
    if (col >= N) return;
    const int lane = threadIdx.x % 32, word = lane % 8;
    const int blocks = K / Codec::kBlockSize;
    const auto* row = w + int64_t{col} * blocks * Codec::kBlockBytes;
    float acc[Rows]{};
    // A lane unpacks a full four-byte codebook entry once for all activation rows.
    for (int group = lane / 8; group < blocks * groups; group += 4) {
        const auto* block = row + group / groups * Codec::kBlockBytes;
        const int sub = group % groups;
        unsigned q;
        IntegerWeightGroup params;
        if constexpr (Native) {
            q = Codec::decode_word(block, sub * 8 + word);
            params = Codec::group_params(block, sub * 32 + word * 4);
        } else {
            q = Codec::mmq_codebook_word(block, sub, word);
            params = {Codec::codebook_scale(block, sub, Codec::kMmqScaleSize == 16 ? word / 4 : 0)};
        }
        const auto dequant = [&](unsigned packed) {
            const int value = codec_detail::signed_byte(packed);
            if constexpr (Native) return params.scale * value + params.offset;
            else return params.scale * value;
        };
        const float a = dequant(q), b = dequant(q >> 8), c = dequant(q >> 16), d = dequant(q >> 24);
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (i >= M) break;
            const auto v = load_f32x4<Aligned>(x + int64_t{i} * K + group * 32 + word * 4);
            acc[i] = fmaf(a, v.x, acc[i]);
            acc[i] = fmaf(b, v.y, acc[i]);
            acc[i] = fmaf(c, v.z, acc[i]);
            acc[i] = fmaf(d, v.w, acc[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        if (i >= M) break;
        const float sum = warp_reduce_sum(acc[i]);
        if (lane == 0) y[int64_t{i} * N + col] = sum;
    }
}

#include "ptq_decode_batched.cuh"

template<int Warps, int Rows, bool Prepacked = false>
__global__ void k_ptq_gemv_cached(const void* __restrict__ x, const uint8_t* __restrict__ w,
                                  float* __restrict__ y, int N, int blocks) {
    using Codec = WeightCodec<DType::PTQ1_0>;
    extern __shared__ int q8[];
    constexpr int record = 13;
    if constexpr (!Prepacked) {
        for (int i = threadIdx.x; i < blocks * 4 * record; i += blockDim.x) {
            const auto& src = static_cast<const BlockQ8_1*>(x)[i / record];
            const int j = i % record;
            if (j < 8) q8[i] = src.qs[j];
            else if (j < 12) {
                const int word = j - 8;
                // One correction per lane and K32, reused for every weight row.
                q8[i] = -__dp4a(0x01010101, src.qs[word], __dp4a(0x01010101, src.qs[word + 4], 0));
            } else q8[i] = __float_as_int(Codec::activation_scale(src.d));
        }
        __syncthreads();
    }
    const int lane = threadIdx.x % 32, word = lane % 4;
    const int row = (blockIdx.x * Warps + threadIdx.x / 32) * Rows;
    if (row >= N) return;
    const int64_t row_bytes = int64_t{blocks} * Codec::kBlockBytes;
    const auto* start = w + row * row_bytes;
    float accum[Rows]{};
    for (int k = lane / 4; k < blocks; k += 8) {
        codec_detail::Ptq1WarpBlock packed[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            packed[r] = Codec::load_int8_block(start + r * row_bytes + k * Codec::kBlockBytes, word);
        float inner[Rows]{};
        PtqDigits primary[Rows];
        PtqDigits secondary[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            primary[r] = ptq_digits(packed[r].primary);
            secondary[r] = ptq_digits(packed[r].secondary, word < 2 ? 1 : 3);
        }
        auto group = [&]<int Sub> {
            constexpr int sub = Sub;
            int4 a;
            if constexpr (Prepacked) {
                a = __ldg(static_cast<const int4*>(x) + (k * 4 + sub) * 4 + word);
            } else {
                const auto* p = q8 + (k * 4 + sub) * record;
                a = make_int4(p[word], p[word + 4], p[8 + word], p[12]);
            }
            const float scale = __int_as_float(a.w);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const auto q = ptq_next_words<Sub>(primary[r], secondary[r], packed[r].tail, word);
                const int dot = dot_ptq_digits(q.y, a.y, dot_ptq_digits(q.x, a.x, a.z));
                inner[r] = fmaf(scale, dot, inner[r]);
            }
        };
        group.template operator()<0>();
        group.template operator()<1>();
        group.template operator()<2>();
        group.template operator()<3>();
        #pragma unroll
        for (int r = 0; r < Rows; ++r) accum[r] = fmaf(packed[r].scale(), inner[r], accum[r]);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float sum = warp_reduce_sum(accum[r]);
        if (lane == 0) y[row + r] = sum;
    }
}

}  // namespace

template<class Codec, bool Native = false>
void launch_packed_gemv_f32(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream) {
    constexpr int warps = 4;
    const int grid = 1 + (N - 1) / warps;
    auto launch = [&]<int Rows> {
        const auto* packed = static_cast<const uint8_t*>(w);
        if (reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0)
            k_codebook_gemv<Codec, Rows, true, Native><<<grid, warps * 32, 0, stream>>>(x, packed, y, M, N, K);
        else
            k_codebook_gemv<Codec, Rows, false, Native><<<grid, warps * 32, 0, stream>>>(x, packed, y, M, N, K);
    };
    if (M == 1) launch.template operator()<1>();
    else if (M == 2) launch.template operator()<2>();
    else if (M <= 4) launch.template operator()<4>();
    else launch.template operator()<8>();
}

bool try_codebook_gemv(const float* x, const uint8_t* w, DType type, float* y,
                        int M, int N, int K, cudaStream_t stream) {
    // Q3_K already unpacks one byte into several dot terms in the single-row path.
    if (M > 8 || (M == 1 && type == DType::Q3_K)) return false;
    return visit_weight_codec(type, [&]<class Codec> {
        if constexpr (Codec::kHasInt8Sub32 || Codec::kFloatOnly) return false;
        else {
            launch_packed_gemv_f32<Codec>(x, w, y, M, N, K, stream);
            return true;
        }
    });
}

bool try_ptq_gemv_cached(const BlockQ8_1* x, const uint8_t* w, float* y, int N, int K, cudaStream_t stream) {
    const int blocks = K / 128;
    if (N < 1024 || blocks < 8 || blocks > 128) return false;
    constexpr int warps = 8;
    const int shared = blocks * 4 * 13 * sizeof(int);
    if (N % 2 == 0)
        k_ptq_gemv_cached<warps, 2><<<1 + (N - 1) / (2 * warps), warps * 32, shared, stream>>>(x, w, y, N, blocks);
    else
        k_ptq_gemv_cached<warps, 1><<<1 + (N - 1) / warps, warps * 32, shared, stream>>>(x, w, y, N, blocks);
    return true;
}

void ptq_gemv_planar_q8(const int32_t* packed, const void* weights, float* out,
                        int M, int N, int K, cudaStream_t stream, GemvGeometry geometry) {
    if (M < 2 || M > 8 || N <= 0 || K <= 0 || K % 128)
        throw std::invalid_argument("Invalid planar PTQ GEMV shape");
    // The arena guarantees sector alignment. External 16-byte aligned
    // buffers can still use the portable packed verifier.
    if (M > 4 && (reinterpret_cast<uintptr_t>(packed) & 31u)) {
        ptq_gemv_packed_decode_q8(packed, weights, out, M, N, K, stream);
        return;
    }
    const auto* w = static_cast<const uint8_t*>(weights);
    const int warps = geometry.warps == 8 ? 8 : geometry.warps == 2 ? 2 : 4;
    auto launch = [&]<int Tokens, int Outputs, bool Even> {
        const int grid = 1 + (N - 1) / (warps * Outputs);
        k_ptq_planar_pair<Tokens, Outputs, Even><<<grid, warps * 32, 0, stream>>>(packed, w, out, N, K / 128);
    };
    auto rows = [&]<int Tokens> {
        if (geometry.rows_per_warp != 2) launch.template operator()<Tokens, 1, true>();
        else if (N % 2 == 0) launch.template operator()<Tokens, 2, true>();
        else launch.template operator()<Tokens, 2, false>();
    };
    switch (M) {
        case 2: rows.template operator()<2>(); break;
        case 3: rows.template operator()<3>(); break;
        case 4: rows.template operator()<4>(); break;
        case 5: rows.template operator()<5>(); break;
        case 6: rows.template operator()<6>(); break;
        case 7: rows.template operator()<7>(); break;
        case 8: rows.template operator()<8>(); break;
    }
}

void ptq_gemv_soa(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || K % 128)
        throw std::invalid_argument("Invalid PTQ GEMV shape");
    constexpr int warps = 4;
    const auto* weight = static_cast<const uint8_t*>(w);
    if (N % 2 == 0)
        k_ptq_gemv_cached<warps, 2, true><<<1 + (N - 1) / (2 * warps), warps * 32, 0, stream>>>(
            x, weight, y, N, K / 128);
    else
        k_ptq_gemv_cached<warps, 1, true><<<1 + (N - 1) / warps, warps * 32, 0, stream>>>(
            x, weight, y, N, K / 128);
}

void linear_f32(const float* x, const float* w, float* y,
                int M, int N, int K, cudaStream_t stream) {
    if (M <= 8) launch_float_gemv<float, false>(x, nullptr, w, y, M, N, K, 0.0f, stream);
    else matmul::launch_gemm_tiled_f32(x, w, y, M, N, K, stream);
}

void linear_q8_0_unfused(const float* x, const void* w, float* y,
                         int M, int N, int K, void* scratch, cudaStream_t stream) {
    linear_unfused<BlockQ8_0>(x, w, y, M, N, K, scratch, stream);
}

void linear_q4_0_unfused(const float* x, const void* w, float* y,
                         int M, int N, int K, void* scratch, cudaStream_t stream) {
    linear_unfused<BlockQ4_0>(x, w, y, M, N, K, scratch, stream);
}

bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations) {
    bool used_mma;
    return gemv_batched_q8_1(x, w, dtype, y, M, N, K, stream, geometry, cache_activations, used_mma);
}

bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations, bool& used_mma) {
    used_mma = false;
    if (!x || !w || !y || M <= 0 || M > 8 || N <= 0 || K <= 0 || K % 32 != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) != 0) return false;
    if (K % 256 != 0 && dtype != DType::Q4_0 && dtype != DType::Q8_0) return false;
    if (!cache_activations && M >= 4) {
        const auto* in = static_cast<const BlockQ8_1*>(x);
        // Enough output tiles to amortize staging the weights in shared memory.
        if (dtype == DType::Q4_A && N % 16 == 0 && N >= 256) {
            const auto* weights = static_cast<const uint4*>(w);
            if (K == 512) {
                k_q4a_verify<512><<<N / 16, 64, 0, stream>>>(in, weights, y, M, N);
                used_mma = true;
                return true;
            }
            if (K == 1024) {
                k_q4a_verify<1024><<<N / 16, 128, 0, stream>>>(in, weights, y, M, N);
                used_mma = true;
                return true;
            }
            if (K == 2048) {
                k_q4a_verify<2048><<<N / 16, 256, 0, stream>>>(in, weights, y, M, N);
                used_mma = true;
                return true;
            }
            if (K == 4096) {
                k_q4a_verify<4096><<<N / 16, 256, 0, stream>>>(in, weights, y, M, N);
                used_mma = true;
                return true;
            }
        }
        if (dtype == DType::Q8_A && K == 8192 && N >= 256) {
            const auto* weights = static_cast<const BlockQ8_A*>(w);
            if (M == 4) k_hc_verify_q8<1, 1><<<N, 128, 0, stream>>>(in, weights, y, M, N);
            else k_hc_verify_q8<2, 1><<<N, 128, 0, stream>>>(in, weights, y, M, N);
            return true;
        }
    }
    if (dtype == DType::Q4_A && !cache_activations && M > 1) {
        cache_activations = true;
        if (N <= 256) geometry.warps = 2;
        else if (N <= 512) geometry.warps = 4;
    }
    auto launch = [&]<class W>() {
        launch_batched_q8_1<W>(x, w, y, M, N, K, stream, geometry, cache_activations);
        return true;
    };
    switch (dtype) {
        case DType::Q4_0: return launch.template operator()<BlockQ4_0>();
        case DType::Q8_0: return launch.template operator()<BlockQ8_0>();
        case DType::Q4_K: return launch.template operator()<BlockQ4_K>();
        case DType::Q5_K: return launch.template operator()<BlockQ5_K>();
        case DType::Q6_K: return launch.template operator()<BlockQ6_K>();
        case DType::Q4_A: return launch.template operator()<BlockQ4_A>();
        case DType::Q8_A: return launch.template operator()<BlockQ8_A>();
        case DType::Q4_KA: return launch.template operator()<BlockQ4_KA>();
        case DType::Q6_A: return launch.template operator()<BlockQ6_A>();
        default: return false;
    }
}

bool gemv_batched_q8_1_indexed(const void* x, const void* w, DType dtype, const int32_t* row_ids,
                               float* y, int M, int N, int K, cudaStream_t stream) {
    if (!x || !w || !row_ids || !y || M <= 0 || M > 8 || N <= 0 || K <= 0 || K % 32 != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) != 0) return false;
    if (K % 256 != 0 && dtype != DType::Q4_0 && dtype != DType::Q8_0) return false;
    const size_t bytes = static_cast<size_t>(M) * (K / 32) * sizeof(BlockQ8_1);
    const bool cache = bytes <= 48 * 1024;
    constexpr int warps = 4;
    const int blocks = (N - 1) / warps + 1;
    auto launch = [&]<class W>() {
        auto run = [&]<int Rows>() {
            if (cache) {
                k_gemv_batched_q8_1_indexed<W, Rows, true><<<blocks, warps * 32, bytes, stream>>>(
                    static_cast<const uint4*>(x), static_cast<const W*>(w), row_ids, y, M, N, K);
            } else {
                k_gemv_batched_q8_1_indexed<W, Rows, false><<<blocks, warps * 32, 0, stream>>>(
                    static_cast<const uint4*>(x), static_cast<const W*>(w), row_ids, y, M, N, K);
            }
        };
        if (M == 1) run.template operator()<1>();
        else if (M <= 2) run.template operator()<2>();
        else if (M <= 4) run.template operator()<4>();
        else run.template operator()<8>();
        return true;
    };
    switch (dtype) {
        case DType::Q6_A: return launch.template operator()<BlockQ6_A>();
        case DType::Q8_A: return launch.template operator()<BlockQ8_A>();
        case DType::Q4_A: return launch.template operator()<BlockQ4_A>();
        case DType::Q6_K: return launch.template operator()<BlockQ6_K>();
        case DType::Q5_K: return launch.template operator()<BlockQ5_K>();
        case DType::Q4_KA: return launch.template operator()<BlockQ4_KA>();
        case DType::Q4_K: return launch.template operator()<BlockQ4_K>();
        case DType::Q8_0: return launch.template operator()<BlockQ8_0>();
        case DType::Q4_0: return launch.template operator()<BlockQ4_0>();
        default: return false;
    }
}

void gemv_q4_a_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                    GemvGeometry geometry) {
    if (K <= 1024 || N <= 1024) launch_gemv_q8_1<BlockQ4_A, 1, 8>(x, w, y, N, K, stream);
    else launch_gemv_q8_1<BlockQ4_A, 8>(x, w, y, N, K, stream, geometry);
}

template <int WARPS>
__global__ void k_gemv_q8_a_k256(const BlockQ8_1* __restrict__ x, const BlockQ8_A* __restrict__ w,
                                 float* __restrict__ y, int N) {
    // 256 elements = 8 Q8_1 groups -> 4 rows per warp (8 lanes per row), zero idle lanes.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * WARPS + warp) * 4 + (lane >> 3);
    if (row >= N) return;
    const int g = lane & 7;
    const auto* qs = reinterpret_cast<const uint4*>(x + g);
    const uint4 lo = __ldg(qs);
    const uint4 hi = __ldg(qs + 1);
    const float d_x = __ldg(&x[g].d);
    const auto basis = load_dot_weight(w[row], g);
    float acc = basis.d * d_x * static_cast<float>(dot_q8_words(basis.lo, lo) + dot_q8_words(basis.hi, hi));
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (g == 0) y[row] = acc;
}

template <int WARPS, bool Packed = false>
__global__ void k_hc_up_pre_gated_mean_q8_a(const float* __restrict__ lo_silu, const float* __restrict__ xn,
                                            const BlockQ8_A* __restrict__ w_up, float* __restrict__ out,
                                            int M, int H, int hc, const BlockQ8_1* packed, HcReadRows input) {
    __shared__ alignas(16) int8_t s_qs[8][32];
    __shared__ float s_dx[8];

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (!Packed) {
        // The legacy read packs each of its eight activation groups in shared memory.
        const float v = __ldg(&lo_silu[static_cast<int64_t>(m) * 256 + tid]);
        const float amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fabsf(v))));
        const float mul = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
        const float d_q = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        s_qs[warp][lane] = static_cast<int8_t>(__float2int_rn(v * mul));
        if (lane == 0) s_dx[warp] = d_q;
        __syncthreads();
    }

    const int h = blockIdx.x * WARPS + warp;
    if (h >= H) return;

    const int c = lane >> 3;
    const int g = lane & 7;
    uint4 lo_q, hi_q;
    float dx;
    if constexpr (Packed) {
        const auto& activation = packed[m * 8 + g];
        const auto* words = reinterpret_cast<const uint4*>(activation.qs);
        lo_q = __ldg(words);
        hi_q = __ldg(words + 1);
        dx = __ldg(&activation.d);
    } else {
        lo_q = *reinterpret_cast<const uint4*>(&s_qs[g][0]);
        hi_q = *reinterpret_cast<const uint4*>(&s_qs[g][16]);
        dx = s_dx[g];
    }
    const auto basis = load_dot_weight(w_up[static_cast<int64_t>(c) * H + h], g);
    float acc = basis.d * dx * static_cast<float>(dot_q8_words(basis.lo, lo_q) + dot_q8_words(basis.hi, hi_q));
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    float term = 0.0f;
    if (g == 0) {
        const float sig = 1.0f / (1.0f + expf(-acc));
        if constexpr (Packed)
            term = sig * hc_normalized_value(input, m, c, h, hc, H);
        else
            term = sig * __ldg(&xn[(static_cast<int64_t>(m) * hc + c) * H + h]);
    }
    term += __shfl_xor_sync(0xffffffffu, term, 8);
    term += __shfl_xor_sync(0xffffffffu, term, 16);
    if (lane == 0) out[static_cast<int64_t>(m) * H + h] = term * 0.25f;
}

template <int WARPS, bool Grouped = false, int MaxRows = 8>
__global__ void k_hc_up_pre_gated_mean_q8_a_packed_multi(
    const BlockQ8_A* __restrict__ w_up, float* __restrict__ out,
    int M, int H, const BlockQ8_1* __restrict__ packed, HcReadRows input) {
    static_assert(MaxRows >= 1 && MaxRows <= 8);
    if constexpr (Grouped) {
        const int first = blockIdx.y * M;
        packed += first * 8;
        out += first * H;
        input.residual += first * 4 * H;
        input.inverse_rms += first * 4;
    }
    __shared__ uint4 s_lo[MaxRows][8];
    __shared__ uint4 s_hi[MaxRows][8];
    __shared__ float s_dx[MaxRows][8];
    __shared__ float s_sig[MaxRows][4][WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * WARPS + warp;
    const int c = lane >> 3;
    const int g = lane & 7;

    // Overlap cooperative 2.25 KiB stripped packed load with cold w_up DRAM fetch.
    if (tid < M * 8) {
        const int pm = tid >> 3;
        const int pg = tid & 7;
        const auto& activation = packed[pm * 8 + pg];
        const auto* words = reinterpret_cast<const uint4*>(activation.qs);
        s_lo[pm][pg] = __ldg(words);
        s_hi[pm][pg] = __ldg(words + 1);
        s_dx[pm][pg] = __ldg(&activation.d);
    }
    Q8DotWeight basis{};
    if (h < H) basis = load_dot_weight(w_up[static_cast<int64_t>(c) * H + h], g);
    __syncthreads();

    float acc[MaxRows] = {};
    if (h < H) {
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m < M) {
                const uint4 lo_q = s_lo[m][g];
                const uint4 hi_q = s_hi[m][g];
                const float dx = s_dx[m][g];
                acc[m] = basis.d * dx * static_cast<float>(dot_q8_words(basis.lo, lo_q) + dot_q8_words(basis.hi, hi_q));
            }
        }
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m < M) {
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 4);
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
                acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
                if (g == 0) s_sig[m][c][warp] = 1.0f / (1.0f + expf(-acc[m]));
            }
        }
    }
    __syncthreads();

    // Coalesced epilogue across the WARPS contiguous h indices, preserving XOR-8 then XOR-16 order.
    const int h_out = blockIdx.x * WARPS + tid;
    if (tid < WARPS && h_out < H) {
        const float n0 = __ldg(&input.norm[static_cast<int64_t>(0) * H + h_out]);
        const float n1 = __ldg(&input.norm[static_cast<int64_t>(1) * H + h_out]);
        const float n2 = __ldg(&input.norm[static_cast<int64_t>(2) * H + h_out]);
        const float n3 = __ldg(&input.norm[static_cast<int64_t>(3) * H + h_out]);
        auto read_res = [&](int64_t group) -> float {
            return input.residual_bf16
                ? __uint_as_float(static_cast<uint32_t>(__ldg(&input.residual_bf16[group * H + h_out])) << 16)
                : __ldg(&input.residual[group * H + h_out]);
        };
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m < M) {
                const int64_t g0 = static_cast<int64_t>(m) * 4;
                // Scalar decode rounds each product before the warp shuffle.
                // Prevent FMA contraction across that boundary in the packed path.
                const float t0 = __fmul_rn(s_sig[m][0][tid], read_res(g0 + 0) * __ldg(&input.inverse_rms[g0 + 0]) * n0);
                const float t1 = __fmul_rn(s_sig[m][1][tid], read_res(g0 + 1) * __ldg(&input.inverse_rms[g0 + 1]) * n1);
                const float t2 = __fmul_rn(s_sig[m][2][tid], read_res(g0 + 2) * __ldg(&input.inverse_rms[g0 + 2]) * n2);
                const float t3 = __fmul_rn(s_sig[m][3][tid], read_res(g0 + 3) * __ldg(&input.inverse_rms[g0 + 3]) * n3);
                out[static_cast<int64_t>(m) * H + h_out] = ((t0 + t1) + (t2 + t3)) * 0.25f;
            }
        }
    }
}

void gemv_q8_a_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                    GemvGeometry geometry) {
    if (K == 256 && N >= 64) {
        constexpr int warps = 8;
        k_gemv_q8_a_k256<warps><<<(N + warps * 4 - 1) / (warps * 4), warps * 32, 0, stream>>>(
            static_cast<const BlockQ8_1*>(x), static_cast<const BlockQ8_A*>(w), y, N);
        return;
    }
    if (N <= 64) {
        launch_gemv_q8_1<BlockQ8_A, 1, 1>(x, w, y, N, K, stream);
        return;
    }
    if (N <= 512) {
        launch_gemv_q8_1<BlockQ8_A, 1, 2>(x, w, y, N, K, stream);
        return;
    }
    launch_gemv_q8_1<BlockQ8_A>(x, w, y, N, K, stream, geometry);
}

void gemv_q6_k_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                    GemvGeometry geometry) {
    if (N >= 100000) {
        // The device-wide 8x2 profile loses on cold Q6_K vocabulary matrices.
        if (geometry.warps == 8 && geometry.rows_per_warp == 2) geometry = {};
        if (geometry.warps == 0) geometry.warps = K <= 1024 ? 8 : 4;
        if (geometry.rows_per_warp == 0) geometry.rows_per_warp = 1;
    }
    launch_gemv_q8_1<BlockQ6_K>(x, w, y, N, K, stream, geometry);
}

void gemv_q4_k_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                    GemvGeometry geometry) {
    launch_gemv_q8_1<BlockQ4_K>(x, w, y, N, K, stream, geometry);
}

void gemv_q4_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry) {
    if (N >= 4096 && K >= 4096 && geometry.warps == 8 && geometry.rows_per_warp != 1)
        geometry.warps = 4;
    launch_gemv_q8_1<BlockQ4_KA>(x, w, y, N, K, stream, geometry);
}
void gemv_q6_a_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry) {
    if (geometry.rows_per_warp == 0 && ((N >= 4096 && K >= 4096) || N >= 100000))
        geometry.rows_per_warp = 1;
    launch_gemv_q8_1<BlockQ6_A>(x, w, y, N, K, stream, geometry);
}

void gemv_q5_k_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                    GemvGeometry geometry) {
    launch_gemv_q8_1<BlockQ5_K, 8>(x, w, y, N, K, stream, geometry);
}

bool project_q4_a_and_q8_a(const void* x, const void* q4, const void* q8, float* y4, float* y8,
                          int M, int N4, int N8, int K, cudaStream_t stream, GemvGeometry geometry) {
    const bool decode = M == 1 && K > 1024;
    if (!decode && (M < 64 || N4 < 4096 || N8 > 64)) return false;
    if (N4 <= 0 || N8 <= 0 || K <= 0 || K % 256 != 0)
        throw std::invalid_argument("Fused projection requires positive dimensions and complete K256 blocks");
    if (!x || !q4 || !q8 || !y4 || !y8 || reinterpret_cast<uintptr_t>(x) % alignof(BlockQ8_1) != 0 ||
        (reinterpret_cast<uintptr_t>(q4) | reinterpret_cast<uintptr_t>(q8)) % 16 != 0 ||
        (reinterpret_cast<uintptr_t>(y4) | reinterpret_cast<uintptr_t>(y8)) % alignof(float) != 0)
        throw std::invalid_argument("Missing or misaligned fused projection buffer");
    const ByteInterval out4(y4, M, static_cast<size_t>(N4) * sizeof(float));
    const ByteInterval out8(y8, M, static_cast<size_t>(N8) * sizeof(float));
    for (const auto input : {ByteInterval(x, M, K / 32 * sizeof(BlockQ8_1)),
                             ByteInterval(q4, N4, K / 256 * sizeof(BlockQ4_A)),
                             ByteInterval(q8, N8, K / 256 * sizeof(BlockQ8_A))}) {
        if (out4.overlaps(input) || out8.overlaps(input))
            throw std::invalid_argument("Fused projection requires disjoint input and output buffers");
    }
    if (out4.overlaps(out8)) throw std::invalid_argument("Fused projection requires disjoint outputs");
    const auto* xq = static_cast<const BlockQ8_1*>(x);
    const auto* w4 = static_cast<const BlockQ4_A*>(q4);
    const auto* w8 = static_cast<const BlockQ8_A*>(q8);
    if (decode) {
        auto launch = [&]<int Rows, int Warps>() {
            constexpr int tile = Rows * Warps;
            const int q4_blocks = (static_cast<int64_t>(N4) + tile - 1) / tile;
            const int blocks = q4_blocks + (static_cast<int64_t>(N8) + tile - 1) / tile;
            k_gemv_q4_a_and_q8_a<Rows, Warps><<<blocks, Warps * 32, 0, stream>>>(
                xq, w4, w8, y4, y8, N4, N8, K, q4_blocks);
        };
        with_gemv_geometry<8>(geometry, launch);
        return true;
    }
    matmul::launch_mmq_q4_a_and_q8_a(xq, w4, w8, y4, y8, M, N4, N8, K, stream);
    return true;
}

void fused_rmsnorm_linear_f32(const float* x, const float* norm_w, const float* weight,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<float, true>(x, norm_w, weight, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_f16(const float* x, const float* norm_w, const uint16_t* weight_f16,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<half, true, 0>(x, norm_w, weight_f16, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_bf16(const float* x, const float* norm_w, const uint16_t* weight_bf16,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<__nv_bfloat16, true, 1>(x, norm_w, weight_bf16, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q8_0(const float* x, const float* norm_w, const void* weight_q8,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ8_0, true, 2>(x, norm_w, weight_q8, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q4_0(const float* x, const float* norm_w, const void* weight_q4,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ4_0, true, 3>(x, norm_w, weight_q4, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q4_1(const float* x, const float* norm_w, const void* weight_q4_1,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ4_1, true, 4>(x, norm_w, weight_q4_1, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q4_k(const float* x, const float* norm_w, const void* weight_q4_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ4_K, true, 5>(x, norm_w, weight_q4_k, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q6_k(const float* x, const float* norm_w, const void* weight_q6_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ6_K, true, 6>(x, norm_w, weight_q6_k, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q4_a(const float* x, const float* norm_w, const void* weight_q4_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ4_A, true>(x, norm_w, weight_q4_a, y, M, N, K, eps, stream);
}
void fused_rmsnorm_linear_q8_a(const float* x, const float* norm_w, const void* weight_q8_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream) {
    linear_decode<BlockQ8_A, true>(x, norm_w, weight_q8_a, y, M, N, K, eps, stream);
}
void fused_gemv_q8_0(const float* x, const void* w_q8, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ8_0, false, 2>(x, nullptr, w_q8, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q4_0(const float* x, const void* w_q4, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ4_0, false, 3>(x, nullptr, w_q4, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q4_1(const float* x, const void* w_q4_1, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    if (M >= 2 && M <= 8 && N > 0 && K > 0 && K % 32 == 0)
        return launch_packed_gemv_f32<IntegerWeightBasis<DType::Q4_1>, true>(x, w_q4_1, y, M, N, K, stream);
    linear_decode<BlockQ4_1, false, 4>(x, nullptr, w_q4_1, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q4_k(const float* x, const void* w_q4_k, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ4_K, false, 5>(x, nullptr, w_q4_k, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q6_k(const float* x, const void* w_q6_k, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ6_K, false, 6>(x, nullptr, w_q6_k, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q5_k(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ5_K, false, 7>(x, nullptr, w, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q4_a(const float* x, const void* w_q4_a, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ4_A, false>(x, nullptr, w_q4_a, y, M, N, K, 0.0f, stream);
}
void fused_gemv_q8_a(const float* x, const void* w_q8_a, float* y,
                     int M, int N, int K, cudaStream_t stream) {
    linear_decode<BlockQ8_A, false>(x, nullptr, w_q8_a, y, M, N, K, 0.0f, stream);
}
void linear_w_f16_f32(const float* x, const uint16_t* w, float* y,
                      int M, int N, int K, cudaStream_t stream) {
    linear_decode<half, false, 0>(x, nullptr, w, y, M, N, K, 0.0f, stream);
}
void linear_w_bf16_f32(const float* x, const uint16_t* w, float* y,
                       int M, int N, int K, cudaStream_t stream) {
    if (launch_router_panel(x, w, y, M, N, K, stream)) return;
    linear_decode<__nv_bfloat16, false, 1>(x, nullptr, w, y, M, N, K, 0.0f, stream);
}

void fused_add_rmsnorm_linear_q4_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q4_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream) {
    if (N <= 0) return;
    validate_residual_gemv<BlockQ4_A>(a, b, norm_w, weight_q4_a, res_out, y, N, K);
    launch_a_dp4a<BlockQ4_A, true, true>(a, b, norm_w, weight_q4_a, res_out, y, N, K, eps, stream);
}

void fused_add_rmsnorm_linear_q8_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q8_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream) {
    if (N <= 0) return;
    validate_residual_gemv<BlockQ8_A>(a, b, norm_w, weight_q8_a, res_out, y, N, K);
    launch_a_dp4a<BlockQ8_A, true, true>(a, b, norm_w, weight_q8_a, res_out, y, N, K, eps, stream);
}

void linear_repacked_k_f32(const float* x, const void* w, DType dtype, float* y,
                           int M, int N, int K, cudaStream_t stream) {
    if (dtype == DType::Q4_KA) launch_repacked_k<8>(x, w, y, M, N, K, stream, true);
    else launch_repacked_k<9>(x, w, y, M, N, K, stream, true);
}

void hc_up_pre_gated_mean_q8_a(const float* lo_silu, const float* xn, const void* w_up, float* out,
                               int M, int H, int hc, int K, cudaStream_t stream) {
    if (M <= 0 || H <= 0 || hc != 4 || K != 256)
        throw std::invalid_argument("Invalid hc_up_pre_gated_mean_q8_a dimensions");
    constexpr int warps = 8;
    const dim3 grid((H + warps - 1) / warps, M);
    k_hc_up_pre_gated_mean_q8_a<warps><<<grid, warps * 32, 0, stream>>>(
        lo_silu, xn, static_cast<const BlockQ8_A*>(w_up), out, M, H, hc, nullptr, {});
}

// Each Y index is an ordinary eight-token, one-output-per-warp GEMV.
void shared_q4a_groups8(const void* x, const void* w, float* y, int rows, int n, int k, cudaStream_t stream) {
    k_gemv_batched_q8_1<BlockQ4_A, 8, 1, false, true><<<dim3((n + 3) / 4, rows / 8), 128, 0, stream>>>(
        static_cast<const uint4*>(x), static_cast<const BlockQ4_A*>(w), y, 8, n, k);
}
void shared_gate_groups8(const float* x, const float* w, float* y, int rows, int k, cudaStream_t stream) {
    k_gemv_float_coop<float, false><<<dim3(1, rows), 256, 0, stream>>>(x, nullptr, w, y, 1, k, 0.f);
}

// Each grid row is one original eight-row HC dispatch. Keep its warp
// assignment and K reduction intact, including the multi-row gate/mean.
void hc_down_groups8(const void* x, const void* w, float* y, int rows, int n, int k, cudaStream_t stream) {
    const dim3 grid((n + 1) / 2, rows / 8);
    k_gemv_batched_q8_1<BlockQ8_A, 8, 1, false, true><<<grid, 64, 0, stream>>>(
        static_cast<const uint4*>(x), static_cast<const BlockQ8_A*>(w), y, 8, n, k);
}

void hc_up_groups8(const void* x, const void* w, HcReadRows input, float* y, int rows, int h,
                   cudaStream_t stream) {
    const dim3 grid((h + 7) / 8, rows / 8);
    k_hc_up_pre_gated_mean_q8_a_packed_multi<8, true><<<grid, 256, 0, stream>>>(
        static_cast<const BlockQ8_A*>(w), y, 8, h, static_cast<const BlockQ8_1*>(x), input);
}

void hc_up_gemv_q8_a(const void* packed, const void* up, HcReadRows input, float* mixed,
                     int width, cudaStream_t stream, int rows) {
    if (width <= 0 || rows <= 0 || !packed || !up || (!input.residual && !input.residual_bf16) || !input.norm || !input.inverse_rms || !mixed)
        throw std::invalid_argument("Invalid HC packed decode inputs");
    constexpr int warps = 8;
    const unsigned blocks = static_cast<unsigned>((width - 1) / warps + 1);
    if (rows > 1 && rows <= 8) {
        k_hc_up_pre_gated_mean_q8_a_packed_multi<warps><<<blocks, warps * 32, 0, stream>>>(
            static_cast<const BlockQ8_A*>(up), mixed, rows, width,
            static_cast<const BlockQ8_1*>(packed), input);
        return;
    }
    const dim3 grid(blocks, static_cast<unsigned>(rows));
    k_hc_up_pre_gated_mean_q8_a<warps, true><<<grid, warps * 32, 0, stream>>>(
        nullptr, nullptr, static_cast<const BlockQ8_A*>(up), mixed, rows, width, 4,
        static_cast<const BlockQ8_1*>(packed), input);
}

void linear_q2_k_f32(const float* x, const void* w, float* y,
                     int M, int N, int K, cudaStream_t stream, bool allow_wmma) {
    if (M > 0 && M <= 8 && N > 0 && K > 0 && K % 256 == 0)
        return launch_packed_gemv_f32<IntegerWeightBasis<DType::Q2_K>, true>(x, w, y, M, N, K, stream);
    launch_repacked_k<10>(x, w, y, M, N, K, stream, allow_wmma);
}

cudaError_t load_gemv_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_gemv_batched_q8_1<BlockQ8_A, 8, 1, false, false>);
}

}  // namespace fusionrt::cuda_ops
