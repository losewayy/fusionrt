#include "../context_id.h"
#include "weight_tiles.cuh"
#include "linear_prefill_f32.cuh"
#include "mmq_stream_k.cuh"
#include "moe_grouped_mmq.cuh"
#include "nvfp4_sm120.cuh"
#include "nvfp4_verify_tc.cuh"
#include "../epilogue/epilogue_common.cuh"
#include "../epilogue/gated_residual.h"

#include <mma.h>

#include <algorithm>
#include <cstdlib>
#include <cuda.h>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fusionrt::cuda_ops {

#ifdef FUSIONRT_MXFP4_SM120
namespace mxfp4_sm120 {
size_t panel_bytes(int rows, int K);
void pack_weights(const void* w, void* packed, int N, int K, cudaStream_t stream);
void launch(const BlockQ8_1* x, const void* w, const void* prepacked, float* y, int M, int N, int K,
            void* scratch, cudaStream_t stream);
}
#endif

namespace {

dim3 matrix_grid(int M, int N, int tile_m, int tile_n) {
    const auto rows = cost_detail::ceil_div(M, tile_m);
    if (rows > 65535) throw std::invalid_argument("Matrix launch exceeds CUDA grid Y limit (65535)");
    return {static_cast<unsigned>(cost_detail::ceil_div(N, tile_n)), static_cast<unsigned>(rows)};
}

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

__device__ __forceinline__ int4 mma_s8(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    int4 c;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    return c;
}

__device__ __forceinline__ int4 mma_s8_u8(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1, int correction0, int correction1) {
    int4 c;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%11,%11};"
        : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(correction0), "r"(correction1));
    return c;
}

__device__ __forceinline__ int4 mma_s8_k16(unsigned a0, unsigned a1, unsigned b0) {
    int4 c;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w)
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
    return c;
}

#include "ptq_mmq.cuh"

template <bool Gelu, bool Upper>
__device__ __forceinline__ void store_mmq_gated_row(const float4 (&acc)[8], BlockQ8_1* out, int lane) {
    float2 values[4];
    int max_bits = 0;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const auto g = acc[ni], u = acc[ni + 4];
        const float v0 = gated_activation<Gelu>(Upper ? g.z : g.x, Upper ? u.z : u.x);
        const float v1 = gated_activation<Gelu>(Upper ? g.w : g.y, Upper ? u.w : u.y);
        values[ni] = make_float2(v0, v1);
        max_bits = max(max_bits, max(__float_as_int(fabsf(v0)), __float_as_int(fabsf(v1))));
    }
    max_bits = max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, 1, 4));
    max_bits = max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, 2, 4));
    const float amax = __int_as_float(max_bits);
    const float mul = amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f;
    const int word = lane % 4;
    int lo = 0, hi = 0;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int q0 = __float2int_rn(values[ni].x * mul);
        const int q1 = __float2int_rn(values[ni].y * mul);
        if (ni < 2) lo += q0 + q1;
        else hi += q0 + q1;
        if (out) reinterpret_cast<uint16_t*>(out->qs)[ni * 4 + word] = (q0 & 255u) | ((q1 & 255u) << 8);
    }
    const unsigned mask = 0xfu << (lane & ~3);
    lo = __reduce_add_sync(mask, lo);
    hi = __reduce_add_sync(mask, hi);
    if (out && word == 0) {
        const float d = amax * (1.0f / 127.0f);
        *reinterpret_cast<float4*>(&out->d) = make_float4(d, d * lo, d * hi, d * (lo + hi));
    }
}

template <bool Gelu, int WM>
__device__ __forceinline__ void store_mmq_gated(const float4 (&acc)[WM][8], BlockQ8_1* y,
    int M, int N, int m, int n, int lane) {
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const int i0 = m + mi * 16 + lane / 4, i1 = i0 + 8;
        const int64_t stride = N / 32;
        // Even padded rows and column groups participate in the warp reductions.
        auto* lo = i0 < M && n < N ? y + i0 * stride + n / 32 : nullptr;
        auto* hi = i1 < M && n < N ? y + i1 * stride + n / 32 : nullptr;
        store_mmq_gated_row<Gelu, false>(acc[mi], lo, lane);
        store_mmq_gated_row<Gelu, true>(acc[mi], hi, lane);
    }
}

__device__ __forceinline__ void store_hc_mmq_row(float g0, float g1, float g2, float g3,
                                                 HcReadRows input, float* out,
                                                 int row, int col, int width) {
    const float gates[] = {g0, g1, g2, g3};
    float sum = 0.f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        sum = fmaf(hc_normalized_value(input, row, c, col, 4, width), gates[c], sum);
    }
    out[static_cast<int64_t>(row) * width + col] = sum * 0.25f;
}

template <int WM, int Fragments>
__device__ __forceinline__ void store_hc_mmq(const float4 (&acc)[WM][Fragments], HcReadRows input,
                                             float* out, int M, int width, int m, int n, int lane) {
    // m16n8 places a row's four consecutive stream gates on two adjacent lanes.
    // Exchange them before masking the partial output tile.
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const int row = m + mi * 16 + lane / 4;
        #pragma unroll
        for (int ni = 0; ni < Fragments; ++ni) {
            const float4 dot = acc[mi][ni];
            const float4 gate = make_float4(1.f / (1.f + expf(-dot.x)), 1.f / (1.f + expf(-dot.y)),
                                            1.f / (1.f + expf(-dot.z)), 1.f / (1.f + expf(-dot.w)));
            const float x = __shfl_xor_sync(0xffffffffu, gate.x, 1, 4);
            const float y = __shfl_xor_sync(0xffffffffu, gate.y, 1, 4);
            const float z = __shfl_xor_sync(0xffffffffu, gate.z, 1, 4);
            const float w = __shfl_xor_sync(0xffffffffu, gate.w, 1, 4);
            const int col = (n + ni * 8 + (lane % 4) * 2) / 4;
            if ((lane & 1) == 0 && col < width) {
                if (row < M) store_hc_mmq_row(gate.x, gate.y, x, y, input, out, row, col, width);
                if (row + 8 < M) store_hc_mmq_row(gate.z, gate.w, z, w, input, out, row + 8, col, width);
            }
        }
    }
}

// Convert the final 128x128 MMA fragment from four gates per column to a
// warp of contiguous residual columns. Two 64-row passes reuse the space
// occupied by matrix operands. The XOR only permutes pairs within a row.
__device__ __forceinline__ void store_hc_rows(const float4 (&acc)[8][2], HcReadRows input,
                                               float* out, int rows, int width, int m0, int n0,
                                               float2* scratch) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (int first = 0; first < 8; first += 4) {
        // No warp may reuse storage before all preceding reads finish.
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r = 16 * mi + lane / 4;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const float4 dot = acc[first + mi][ni];
                const int pair = (warp * 8 + ni * 4 + (lane & 3)) ^ ((r & 3) * 4);
                scratch[r * 64 + pair] = make_float2(dot.x, dot.y);
                scratch[(r + 8) * 64 + pair] = make_float2(dot.z, dot.w);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = warp + 8 * i;
            const int row = m0 + 16 * first + r;
            const int col = n0 / 4 + lane;
            if (row < rows && col < width) {
                const int pair = 64 * r + ((2 * lane) ^ ((r & 3) * 4));
                const float2 a = scratch[pair], b = scratch[pair + 1];
                store_hc_mmq_row(1.f / (1.f + expf(-a.x)), 1.f / (1.f + expf(-a.y)),
                                 1.f / (1.f + expf(-b.x)), 1.f / (1.f + expf(-b.y)),
                                 input, out, row, col, width);
            }
        }
    }
}

template <typename W, int BM, int BN, int WN, int BK, int WM = BM / 16, bool Gated = false,
          int Stages = 2, bool ExpandQ4 = false, bool HcMix = false, bool HcRows = false>
__device__ __forceinline__ void mmq_q8_1_tile(const BlockQ8_1* __restrict__ x, const W* __restrict__ w,
    std::conditional_t<Gated, BlockQ8_1, float>* __restrict__ y, int M, int N, int K, int m0, int n0,
    MmqBuffers<W, BM, BN, BK, Stages, Gated, ExpandQ4>& storage, bool geglu = false,
    float* partial = nullptr, int first_k = 0, int last_k = 0,
    const int32_t* rows = nullptr, int input_divisor = 1, int output_stride = 0,
    HcReadRows hc_input = {}) {
    static_assert(!Gated || WN == 4);
    static_assert(!HcMix || (!Gated && std::is_same_v<W, BlockQ8_A>));
    constexpr int fragments = Gated ? 2 * WN : WN;
    constexpr int warps_n = BN / (fragments * 8);
    constexpr int threads = (BM / (WM * 16)) * warps_n * 32;
    using Codec = WeightTileCodec<W, Gated, ExpandQ4>;
    constexpr bool split_scale = Codec::split_scale;
    constexpr bool min_scale = Codec::affine;
    auto& xs = storage.xs;
    auto& ws = storage.ws;
    int warp = threadIdx.x / 32;
    int warp_n = (warp % warps_n) * (fragments * 8);
    int warp_m = (warp / warps_n) * (WM * 16);
    int lane = threadIdx.x % 32, group = lane / 4, word = lane % 4;
    float4 acc[WM][fragments] = {};

    const int end_k = last_k ? last_k : K / 32;
    if constexpr (Stages == 2) {
        load_mmq_tile<W, BM, BN, BK, threads, Gated, ExpandQ4, HcMix ? 4 : 0>(x, w, xs[0], ws[0], m0, n0, M, N, K,
            first_k, rows, input_divisor);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    for (int kb = first_k; kb < end_k; kb += BK) {
        const int stage = ((kb - first_k) / BK) % Stages;
        const auto& a = xs[stage];
        const auto& b = ws[stage];
        const bool has_next = kb + BK < end_k;
        if constexpr (Stages == 1) {
            load_mmq_tile<W, BM, BN, BK, threads, Gated, ExpandQ4, HcMix ? 4 : 0>(x, w, xs[0], ws[0], m0, n0, M, N, K,
                kb, rows, input_divisor);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        } else if (has_next) {
            load_mmq_tile<W, BM, BN, BK, threads, Gated, ExpandQ4, HcMix ? 4 : 0>(x, w, xs[1 - stage], ws[1 - stage],
                                                       m0, n0, M, N, K, kb + BK, rows, input_divisor);
        }

        constexpr bool unroll_slots = !Gated && (WN != 4 || Codec::q5) &&
                                      (Stages == 2 || (WM < 8 && !Codec::compact_q6));
        #pragma unroll (unroll_slots ? BK : 1)
        for (int slot = 0; slot < BK; ++slot) {
            uint2 weights[fragments];
            std::conditional_t<Codec::compact_q6, float2, float4> scales[fragments];
            unsigned subgroup_pairs[fragments];
            if constexpr (Codec::expanded) {
                #pragma unroll
                for (int ni = 0; ni + 1 < fragments; ni += 2) {
                    const int j = warp_n + ni * 8 + lane % 8 + lane / 16 * 8;
                    const auto q = mmq_load_a(b.segment(j, slot * 2 + (lane / 8) % 2));
                    weights[ni] = make_uint2(q.x, q.y);
                    weights[ni + 1] = make_uint2(q.z, q.w);
                }
            } else if constexpr (Codec::packed_nibbles) {
                #pragma unroll
                for (int ni = 0; ni + 3 < fragments; ni += 4) {
                    const auto q = mmq_load_a(b.segment(warp_n + ni * 8 + lane, slot));
                    weights[ni] = Codec::unpack_nibbles(q.x);
                    weights[ni + 1] = Codec::unpack_nibbles(q.y);
                    weights[ni + 2] = Codec::unpack_nibbles(q.z);
                    weights[ni + 3] = Codec::unpack_nibbles(q.w);
                }
                if constexpr (fragments % 4 >= 2) {
                    constexpr int ni = fragments / 4 * 4;
                    const auto q = mmq_load_b(b.segment(warp_n + ni * 8 + lane % 16, slot));
                    weights[ni] = Codec::unpack_nibbles(q.x);
                    weights[ni + 1] = Codec::unpack_nibbles(q.y);
                }
            }
            constexpr int loaded = Codec::expanded || Codec::packed_nibbles ? fragments / 2 * 2 : 0;
            #pragma unroll
            for (int ni = 0; ni < fragments; ++ni) {
                const int j = warp_n + ni * 8;
                if (ni >= loaded)
                    weights[ni] = Codec::template fragment<BN, BK>(b, j + lane % 8, slot, lane);
                const int col = j + word * 2;
                if constexpr (Codec::compact_q6) {
                    scales[ni] = b.base_pair(col);
                    subgroup_pairs[ni] = b.subgroup_pair(slot, col);
                } else {
                    scales[ni] = b.scale_pair(slot, col);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int row = warp_m + mi * 16;
                const int i0 = row + group, i1 = i0 + 8;
                const uint4 av = mmq_load_a(a.segment(row + lane % 16, slot * 2 + lane / 16));
                const float ax = a.scale[slot][i0], ay = a.scale[slot][i1];
                int correction0, correction1;
                if constexpr (Codec::folded_q3) {
                    correction0 = a.correction[slot][i0];
                    correction1 = a.correction[slot][i1];
                }
                float sx, sy;
                if constexpr (min_scale) {
                    sx = a.sum[slot][i0];
                    sy = a.sum[slot][i1];
                }
                #pragma unroll
                for (int ni = 0; ni < fragments; ++ni) {
                    const uint2 bv = weights[ni];
                    const float bx = scales[ni].x, by = scales[ni].y;
                    int4 c;
                    // Q6 scales each 16-value dot separately.
                    if constexpr (split_scale && !Codec::folded_q2) c = mma_s8_k16(av.x, av.y, bv.x);
                    else if constexpr (Codec::folded_q3)
                        c = mma_s8_u8(av.x, av.y, av.z, av.w, bv.x, bv.y, correction0, correction1);
                    else c = mma_s8(av.x, av.y, av.z, av.w, bv.x, bv.y);
                    auto& f = acc[mi][ni];
                    if constexpr (Codec::compact_q6) {
                        const int4 hi = mma_s8_k16(av.z, av.w, bv.y);
                        const unsigned packed = subgroup_pairs[ni];
                        const int sc0 = static_cast<int8_t>(packed);
                        const int sc1 = static_cast<int8_t>(packed >> 8);
                        const int sc2 = static_cast<int8_t>(packed >> 16);
                        const int sc3 = static_cast<int8_t>(packed >> 24);
                        // Keep the FP32 subgroup scaling order used by the expanded Q6 tile.
                        f.x = fmaf(ax, fmaf(bx * sc1, hi.x, (bx * sc0) * c.x), f.x);
                        f.y = fmaf(ax, fmaf(by * sc3, hi.y, (by * sc2) * c.y), f.y);
                        f.z = fmaf(ay, fmaf(bx * sc1, hi.z, (bx * sc0) * c.z), f.z);
                        f.w = fmaf(ay, fmaf(by * sc3, hi.w, (by * sc2) * c.w), f.w);
                    } else if constexpr (split_scale && !Codec::folded_q2) {
                        const int4 hi = mma_s8_k16(av.z, av.w, bv.y);
                        float hx = scales[ni].z, hy = scales[ni].w;
                        f.x = fmaf(ax, fmaf(hx, hi.x, bx * c.x), f.x);
                        f.y = fmaf(ax, fmaf(hy, hi.y, by * c.y), f.y);
                        f.z = fmaf(ay, fmaf(hx, hi.z, bx * c.z), f.z);
                        f.w = fmaf(ay, fmaf(hy, hi.w, by * c.w), f.w);
                    } else {
                        f.x = fmaf(ax * bx, c.x, f.x);
                        f.y = fmaf(ax * by, c.y, f.y);
                        f.z = fmaf(ay * bx, c.z, f.z);
                        f.w = fmaf(ay * by, c.w, f.w);
                        if constexpr (min_scale && !Codec::split_affine) {
                            float dx = scales[ni].z, dy = scales[ni].w;
                            f.x = fmaf(sx, dx, f.x);
                            f.y = fmaf(sx, dy, f.y);
                            f.z = fmaf(sy, dx, f.z);
                            f.w = fmaf(sy, dy, f.w);
                        }
                    }
                    if constexpr (Codec::split_affine) {
                        const auto o = b.offset_pair(slot, warp_n + ni * 8 + word * 2);
                        const float shx = a.sum_hi[slot][i0], shy = a.sum_hi[slot][i1];
                        f.x = fmaf(shx, o.z, fmaf(sx, o.x, f.x));
                        f.y = fmaf(shx, o.w, fmaf(sx, o.y, f.y));
                        f.z = fmaf(shy, o.z, fmaf(sy, o.x, f.z));
                        f.w = fmaf(shy, o.w, fmaf(sy, o.y, f.w));
                    }
                }
            }
        }
        if (has_next) {
            if constexpr (Stages == 2) asm volatile("cp.async.wait_group 0;" ::: "memory");
            // All readers must finish before a subsequent load can overwrite this stage.
            __syncthreads();
        }
    }
    if constexpr (HcRows) {
        static_assert(HcMix && BM == 128 && BN == 128 && WM == 8 && WN == 2 && threads == 256);
        static_assert(sizeof(storage) >= 64 * 64 * sizeof(float2));
        store_hc_rows(acc, hc_input, y, M, N / 4, m0, n0, reinterpret_cast<float2*>(&storage));
    } else if constexpr (HcMix) {
        store_hc_mmq(acc, hc_input, y, M, N / 4, m0 + warp_m, n0 + warp_n, lane);
    } else if constexpr (Gated) {
        if (geglu) store_mmq_gated<true>(acc, y, M, N, m0 + warp_m, n0 + warp_n / 2, lane);
        else store_mmq_gated<false>(acc, y, M, N, m0 + warp_m, n0 + warp_n / 2, lane);
    } else {
        if (partial) {
            y = partial;
            m0 = n0 = 0;
            M = BM;
            N = BN;
        }
        const int stride = output_stride ? output_stride : N;
        const auto out_row = [&](int row) -> int64_t {
            return static_cast<int64_t>(rows ? rows[row] : row) * stride;
        };
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            int i0 = m0 + warp_m + mi * 16 + group, i1 = i0 + 8;
            #pragma unroll
            for (int ni = 0; ni < fragments; ++ni) {
                const int64_t j0 = static_cast<int64_t>(n0) + warp_n + ni * 8 + word * 2, j1 = j0 + 1;
                const auto& f = acc[mi][ni];
                if constexpr (BN >= 64) {
                    if (N % 2 == 0 && reinterpret_cast<uintptr_t>(y) % alignof(float2) == 0) {
                        if (i0 < M && j0 < N) *reinterpret_cast<float2*>(y + out_row(i0) + j0) = make_float2(f.x, f.y);
                        if (i1 < M && j0 < N) *reinterpret_cast<float2*>(y + out_row(i1) + j0) = make_float2(f.z, f.w);
                        continue;
                    }
                }
                if (i0 < M && j0 < N) y[out_row(i0) + j0] = f.x;
                if (i0 < M && j1 < N) y[out_row(i0) + j1] = f.y;
                if (i1 < M && j0 < N) y[out_row(i1) + j0] = f.z;
                if (i1 < M && j1 < N) y[out_row(i1) + j1] = f.w;
            }
        }
    }
}

template <typename W, int BM>
__device__ __forceinline__ void mmq_swizzle(int& mt, int& nt, int rows_total, int cols_total) {
    if constexpr (BM >= 64 && (WeightTileCodec<W>::affine || WeightTileCodec<W>::split_scale ||
                               WeightTileCodec<W>::folded_q3 || std::is_same_v<W, BlockQ8_A>)) {
        // Schedule nearby CTAs on the same weight rows before advancing across N.
        constexpr int rows_per_group = 4;
        const int first = mt / rows_per_group * rows_per_group;
        const int rows = min(rows_per_group, rows_total - first);
        const int64_t tile = static_cast<int64_t>(mt - first) * cols_total + nt;
        mt = first + static_cast<int>(tile % rows);
        nt = static_cast<int>(tile / rows);
    }
}

template<class W>
struct MmqStreamTile {
    using Weight = W;
    static constexpr int m = 128, n = 128, bk = 4, wm = 4, wn = 2;
    static constexpr int threads = (m / (wm * 16)) * (n / (wn * 8)) * 32;
    using Storage = MmqBuffers<W, m, n, bk, 1>;

    __device__ static void swizzle(int& mt, int& nt, int rows, int cols) {
        mmq_swizzle<W, m>(mt, nt, rows, cols);
    }

    __device__ static void run(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K,
                               int mt, int nt, Storage& storage, float* partial, int first, int last) {
        mmq_q8_1_tile<W, m, n, wn, bk, wm, false, 1>(x, w, y, M, N, K, mt * m, nt * n, storage,
            false, partial, first * bk, last * bk);
    }
};

template<class W>
bool try_mmq_stream_k(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K,
                      const CostHardware& hw, const cost_detail::MmqTile& base, int resident,
                      CudaArena* scratch, cudaStream_t stream) {
    using Tile = MmqStreamTile<W>;
    constexpr auto values = Tile::m * Tile::n;
    static_assert(sizeof(typename Tile::Storage) <= 48 * 1024);
    const int workers = hw.sm_count;
    if (!scratch || workers <= 1 || resident != 1 || base.m != Tile::m || base.n != Tile::n ||
        base.warp_m != Tile::wm || base.warp_n != Tile::wn ||
        !hw.mmq_measurements.empty() || K < 2 * 256) return false;
    const auto grid = matrix_grid(M, N, Tile::m, Tile::n);
    const int64_t tiles = int64_t{grid.x} * grid.y;
    const int stages = K / (32 * Tile::bk);
    if (tiles * stages < workers) return false;
    const int64_t slots = static_cast<int64_t>(workers) * resident;
    const auto padded = cost_detail::ceil_div(tiles, slots) * slots;
    if (tiles >= padded * 0.9) return false;
    const auto aligned = fusionrt::detail::checked_align_up(scratch->used(), size_t{256});
    const auto bytes = static_cast<size_t>(workers) * values * sizeof(float);
    if (aligned > scratch->capacity() || bytes > scratch->capacity() - aligned) return false;
    auto rewind = scratch->scoped_rewind();
    auto* partial = static_cast<float*>(scratch->alloc(bytes));
    const MmqStreamKPlan plan{static_cast<int>(grid.x), static_cast<int>(grid.y), stages, workers};
    k_mmq_stream_k<Tile><<<workers, Tile::threads, 0, stream>>>(x, w, y, partial, M, N, K, plan);
    k_mmq_stream_k_fixup<Tile><<<workers - 1, 256, 0, stream>>>(y, partial, M, N, plan);
    return true;
}

template <typename W, int BM, int BN, int WN, int BK = 4, int WM = BM / 16, int Stages = 2, bool ExpandQ4 = false>
__device__ __forceinline__ void mmq_q8_1_block(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K) {
    using Buffers = MmqBuffers<W, BM, BN, BK, Stages, false, ExpandQ4>;
    int mt = blockIdx.y;
    int nt = blockIdx.x;
    mmq_swizzle<W, BM>(mt, nt, gridDim.y, gridDim.x);
    if constexpr (sizeof(Buffers) > 48 * 1024) {
        extern __shared__ __align__(16) unsigned char mmq_smem[];
        auto& storage = *reinterpret_cast<Buffers*>(mmq_smem);
        mmq_q8_1_tile<W, BM, BN, WN, BK, WM, false, Stages, ExpandQ4>(x, w, y, M, N, K, mt * BM, nt * BN, storage);
    } else {
        __shared__ Buffers storage;
        mmq_q8_1_tile<W, BM, BN, WN, BK, WM, false, Stages, ExpandQ4>(x, w, y, M, N, K, mt * BM, nt * BN, storage);
    }
}

template <typename W, int BM, int BN, int WN, int BK, int WM, int Stages, bool ExpandQ4 = false>
__global__ void k_mmq_q8_1(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K) {
    mmq_q8_1_block<W, BM, BN, WN, BK, WM, Stages, ExpandQ4>(x, w, y, M, N, K);
}

constexpr int kHcUpTile = 128;

template <bool HcRows>
__global__ __maxnreg__(128) void k_hc_up_mmq(const BlockQ8_1* x, const BlockQ8_A* w, HcReadRows input,
                                           float* mixed, int rows, int width) {
    // Keep the wide Q8_A prefill tile so fusion does not give up weight reuse.
    using Storage = MmqBuffers<BlockQ8_A, kHcUpTile, kHcUpTile, 4, 1>;
    alignas(16) __shared__ Storage storage;
    mmq_q8_1_tile<BlockQ8_A, kHcUpTile, kHcUpTile, 2, 4, 8, false, 1, false, true, HcRows>(
        x, w, mixed, rows, 4 * width, 256, blockIdx.y * kHcUpTile, blockIdx.x * kHcUpTile,
        storage, false, nullptr, 0, 0, nullptr, 1, 0, input);
}

template <typename W, int BM, int BN, int WN, int BK, int WM, int Stages, bool ExpandQ4 = false>
__global__ __maxnreg__(128) void k_mmq_q8_1_wide(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K) {
    mmq_q8_1_block<W, BM, BN, WN, BK, WM, Stages, ExpandQ4>(x, w, y, M, N, K);
}

// Hopper's compiler needs an explicit block size to schedule this split-scale
// tile without spilling at the same 128-register limit.
template <typename W>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__launch_bounds__(512)
#else
__maxnreg__(128)
#endif
void k_mmq_q8_1_iq2_s_reuse(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K) {
    mmq_q8_1_block<W, 256, 128, 2, 4, 8, 1>(x, w, y, M, N, K);
}

template<class W, int BM, int BN, int WM, bool Window>
__global__ __launch_bounds__(128)
void k_mmq_expert_tiles(const BlockQ8_1* x, const W* w, float* y, const MoeExpertTile* tiles,
                        const int* tile_count, const int32_t* order, int N, int K,
                        int input_divisor, int output_stride, int columns,
                        const int32_t* locations, const W* window, int first_column, int width, int first_task) {
    constexpr int WN = 2, BK = 4;
    constexpr int stages = sizeof(MmqBuffers<W, BM, BN, BK>) <= 48 * 1024 ? 2 : 1;
    using Storage = MmqBuffers<W, BM, BN, BK, stages>;
    static_assert(sizeof(Storage) <= 48 * 1024);
    const int local_task = blockIdx.x / columns;
    const int task = local_task + max(first_task, 0);
    if (task >= *tile_count) return;
    const auto tile = tiles[task];
    const int n0 = (blockIdx.x % columns) * BN;
    const W* bank = w;
    int slot = tile.slot;
    if constexpr (Window) {
        slot = locations[slot];
        if (slot < 0) {
            bank = window;
            slot = ~slot;
        }
    }
    const int weight_stride = K / WeightTileCodec<W>::block_size;
    const auto* weight = bank + (static_cast<int64_t>(slot) * N + first_column) * weight_stride;
    __shared__ Storage storage;
    const int32_t* row_order = order + tile.first;
    if (first_task >= 0) {
        // A compact gate wave already laid out the input in task order.
        const int64_t row = static_cast<int64_t>(local_task) * BM;
        x += row * (K / 32);
        y += row * output_stride;
        row_order = nullptr;
    }
    mmq_q8_1_tile<W, BM, BN, WN, BK, WM, false, stages>(x, weight, y, tile.count, width, K, 0, n0, storage,
        false, nullptr, 0, 0, row_order, input_divisor, output_stride);
}

template <typename W, int BM, int BN, int WN, int BK, int WM, int Stages, bool ExpandQ4 = false>
constexpr auto mmq_kernel() {
    // Cap the 256-thread wide tile for dual residency, or the 16-warp
    // reuse tile for launchability. Q6 retains its natural allocation.
    if constexpr (BM == 256 && BN == 128 && WN == 2 && BK == 4 && WM == 8 && Stages == 1 &&
                  WeightTileCodec<W>::iq_format == DType::IQ2_S)
        return k_mmq_q8_1_iq2_s_reuse<W>;
    else if constexpr (ExpandQ4 || (Stages == 1 && WM == 8 && !WeightTileCodec<W>::compact_q6))
        return k_mmq_q8_1_wide<W, BM, BN, WN, BK, WM, Stages, ExpandQ4>;
    else
        return k_mmq_q8_1<W, BM, BN, WN, BK, WM, Stages, ExpandQ4>;
}

template <typename W, int BM, int InterTile, int WM, int Stages>
__global__ void k_mmq_gated_q8_1(const BlockQ8_1* x, const W* w, BlockQ8_1* y,
    int M, int inter_dim, int K, bool geglu) {
    using Buffers = MmqBuffers<W, BM, 2 * InterTile, 4, Stages, true>;
    const int m = blockIdx.y * BM;
    const int n = blockIdx.x * InterTile;
    if constexpr (sizeof(Buffers) > 48 * 1024) {
        extern __shared__ __align__(16) unsigned char gated_smem[];
        auto& storage = *reinterpret_cast<Buffers*>(gated_smem);
        mmq_q8_1_tile<W, BM, 2 * InterTile, 4, 4, WM, true, Stages>(x, w, y, M, inter_dim, K, m, n, storage, geglu);
    } else {
        __shared__ Buffers storage;
        mmq_q8_1_tile<W, BM, 2 * InterTile, 4, 4, WM, true, Stages>(x, w, y, M, inter_dim, K, m, n, storage, geglu);
    }
}

// Use the same tiles as the large Q4 projection and queue the narrow Q8 projection in the same launch.
__global__ void k_mmq_q4_a_and_q8_a(const BlockQ8_1* x, const BlockQ4_A* w4, const BlockQ8_A* w8,
                                     float* y4, float* y8, int M, int N4, int N8, int K,
                                     int q4_tiles, int q4_blocks) {
    __shared__ union {
        MmqBuffers<BlockQ4_A, 64, 128, 4> q4;
        MmqBuffers<BlockQ8_A, 16, 64, 4> q8;
    } storage;
    const int block = blockIdx.x;
    if (block < q4_blocks) {
        mmq_q8_1_tile<BlockQ4_A, 64, 128, 2, 4>(x, w4, y4, M, N4, K,
            block / q4_tiles * 64, block % q4_tiles * 128, storage.q4);
    } else {
        mmq_q8_1_tile<BlockQ8_A, 16, 64, 1, 4>(x, w8, y8, M, N8, K,
            (block - q4_blocks) * 16, 0, storage.q8);
    }
}

template <int SharedBytes, class Configure>
bool mmq_shared_available(Configure configure) {
    if constexpr (SharedBytes <= 48 * 1024) {
        return true;
    } else {
        static thread_local unsigned long long configured_context = 0;
        static thread_local bool fits = false;
        const auto context = cuda_context_id();
        if (configured_context != context) {
            int device = 0, limit = 0;
            FUSIONRT_CUDA_CHECK(cudaGetDevice(&device));
            FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
            const bool supported = SharedBytes <= limit;
            if (supported) FUSIONRT_CUDA_CHECK(configure(SharedBytes));
            fits = supported;
            configured_context = context;
        }
        return fits;
    }
}

template <typename W, int InterTile, int BM = 64, int WM = 1, int Stages = 2>
bool configure_gated_mmq() {
    constexpr int bytes = sizeof(MmqBuffers<W, BM, 2 * InterTile, 4, Stages, true>);
    static_assert(InterTile != 32 || bytes <= 48 * 1024);
    return mmq_shared_available<bytes>([](int size) {
        return cudaFuncSetAttribute(k_mmq_gated_q8_1<W, BM, InterTile, WM, Stages>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, size);
    });
}

template <typename W, int InterTile, int BM = 64, int WM = 1, int Stages = 2>
bool try_launch_gated_mmq(const BlockQ8_1* x, const W* w, BlockQ8_1* out, int M, int N, int K,
                          bool geglu, cudaStream_t stream) {
    constexpr int threads = (BM / (16 * WM)) * InterTile;
    constexpr int bytes = sizeof(MmqBuffers<W, BM, 2 * InterTile, 4, Stages, true>);
    constexpr int dynamic_bytes = bytes > 48 * 1024 ? bytes : 0;
    if (!configure_gated_mmq<W, InterTile, BM, WM, Stages>()) return false;
    const dim3 grid = matrix_grid(M, N, BM, InterTile);
    k_mmq_gated_q8_1<W, BM, InterTile, WM, Stages><<<grid, threads, dynamic_bytes, stream>>>(x, w, out, M, N, K, geglu);
    return true;
}

template <typename W, int BM, int BN, int WN, int WM = BM / 16, int Stages = 2, bool CheckResidency = false>
bool launch_codec_mmq_tile(const BlockQ8_1* x, const W* w, float* y, int M, int N, int K, cudaStream_t stream) {
    constexpr int bytes = sizeof(MmqBuffers<W, BM, BN, 4, Stages>);
    constexpr int dynamic = bytes > 48 * 1024 ? bytes : 0;
    constexpr int threads = (BM / (WM * 16)) * (BN / (WN * 8)) * 32;
    constexpr auto kernel = mmq_kernel<W, BM, BN, WN, 4, WM, Stages>();
    if (!mmq_shared_available<bytes>([&](int size) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, size);
    })) return false;
    if constexpr (CheckResidency) {
        static thread_local unsigned long long checked_context = 0;
        static thread_local bool resident = false;
        const auto context = cuda_context_id();
        if (checked_context != context) {
            cudaFuncAttributes attr{};
            FUSIONRT_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
            int device = 0, max_regs = 0, blocks = 0;
            FUSIONRT_CUDA_CHECK(cudaGetDevice(&device));
            FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&max_regs, cudaDevAttrMaxRegistersPerBlock, device));
            if (threads <= attr.maxThreadsPerBlock && attr.numRegs <= max_regs / threads)
                FUSIONRT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, dynamic));
            resident = blocks > 0;
            checked_context = context;
        }
        if (!resident) return false;
    }
    kernel<<<matrix_grid(M, N, BM, BN), threads, dynamic, stream>>>(x, w, y, M, N, K);
    return true;
}

template<int BM, int BN>
bool use_mmq_prefill_reuse(int M, int N, const CostHardware& hw) {
    if (M < 512 || N < 4096) return false;
    // Don't widen when it adds a padded 128-row half-tile or underfills the GPU.
    if constexpr (BM == 256) {
        if (M % BM != 0 && M % BM <= BM / 2) return false;
    }
    return cost_detail::ceil_div(M, BM) * cost_detail::ceil_div(N, BN) >= hw.sm_count;
}

template <class W> struct TunedMmqFormat;

#define FUSIONRT_MMQ_FORMAT(dtype, block, stem, alignment, wide) \
    template <> struct TunedMmqFormat<block> { \
        static constexpr DType type = DType::dtype; \
        static constexpr bool wide_menu = wide; \
    };
FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_FORMAT)
#undef FUSIONRT_MMQ_FORMAT

template <class Fn>
void visit_tuned_mmq(DType type, Fn&& fn) {
    switch (type) {
#define FUSIONRT_MMQ_VISIT(dtype, block, stem, alignment, wide) \
        case DType::dtype: return fn.template operator()<block>();
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_VISIT)
#undef FUSIONRT_MMQ_VISIT
        default: return;
    }
}

template <typename W>
struct MmqCandidate {
    int shared = 0;
    int (*probe)(int) = nullptr;
    void (*launch)(const BlockQ8_1*, const W*, float*, int, int, int, cudaStream_t) = nullptr;
};

template <typename W, MmqTileConfig Config, bool Compiled = true>
constexpr MmqCandidate<W> mmq_candidate() {
    if constexpr (!Compiled) {
        return {};
    } else {
        constexpr auto t = cost_detail::mmq_tiles[static_cast<unsigned>(Config)];
        constexpr int threads = t.warps() * 32;
        constexpr bool expand = Config == MmqTileConfig::M128N128Expanded && std::is_same_v<W, BlockQ4_KA>;
        constexpr int bytes = sizeof(MmqBuffers<W, t.m, t.n, t.k_groups, t.stages, false, expand>);
        constexpr int dynamic = bytes > 48 * 1024 ? bytes : 0;
        static_assert(t.stages != 1 || dynamic == 0);
        static_assert(Config != MmqTileConfig::M16N32 || dynamic == 0);
        constexpr auto kernel = mmq_kernel<W, t.m, t.n, t.warp_n, t.k_groups, t.warp_m, t.stages, expand>();
        return {bytes,
            [](int optin) {
                if (bytes > optin) return 0;
                if constexpr (dynamic > 0) {
                    FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
                }
                int active = 0;
                FUSIONRT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, dynamic));
                return active;
            },
            [](const BlockQ8_1* x, const W* w, float* y, int M, int N, int K, cudaStream_t stream) {
                constexpr auto tile = cost_detail::mmq_tiles[static_cast<unsigned>(Config)];
                kernel<<<matrix_grid(M, N, tile.m, tile.n), threads, dynamic, stream>>>(x, w, y, M, N, K);
            }};
    }
}

template <typename W>
constexpr auto mmq_candidate_table() {
    using enum MmqTileConfig;
    constexpr bool wide = TunedMmqFormat<W>::wide_menu;
    constexpr bool q8 = std::is_same_v<W, BlockQ8_A>;
    constexpr bool reuse = std::is_same_v<W, BlockQ4_KA> || WeightTileCodec<W>::q5_ka || q8;
    constexpr bool n128 = std::is_same_v<W, BlockQ4_A> || (wide && !TileQ4_144<W> && !WeightTileCodec<W>::q6_k);
    std::array<MmqCandidate<W>, std::size(cost_detail::mmq_tiles)> candidates{};
    auto add = [&]<MmqTileConfig Tile, bool Compiled = true> {
        candidates[static_cast<unsigned>(Tile)] = mmq_candidate<W, Tile, Compiled>();
    };
    add.template operator()<M16N32>();
    add.template operator()<M32N32>();
    add.template operator()<M32N64>();
    add.template operator()<M64N32>();
    add.template operator()<M64N64, wide>();
    add.template operator()<M64N64K256, q8>();
    add.template operator()<M64N64W1, std::is_same_v<W, BlockQ4_K>>();
    add.template operator()<M64N128, n128>();
    add.template operator()<M128N64, wide>();
    add.template operator()<M128N96, wide>();
    add.template operator()<M128N128, wide>();
    add.template operator()<M128N96Reuse, reuse>();
    add.template operator()<M128N128Reuse, reuse>();
    add.template operator()<M64N128Single, wide>();
    add.template operator()<M128N64Single, wide>();
    add.template operator()<M128N96Single, wide>();
    add.template operator()<M128N128Single, wide || std::is_same_v<W, BlockQ4_A>>();
    add.template operator()<M128N128SingleW2, wide>();
    add.template operator()<M128N128Expanded, std::is_same_v<W, BlockQ4_KA> || WeightTileCodec<W>::q5>();
    return candidates;
}

template <typename W>
constexpr auto mmq_candidates = mmq_candidate_table<W>();

template <typename W>
const cost_detail::MmqResidency& mmq_residency() {
    static thread_local unsigned long long cached_context = 0;
    static thread_local cost_detail::MmqResidency residency;
    const auto context = cuda_context_id();
    if (context != cached_context) {
        // Direct capture callers use the same occupancy and shared-memory setup as eager.
        int device = 0, optin = 0;
        FUSIONRT_CUDA_CHECK(cudaGetDevice(&device));
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        std::array<int, std::size(cost_detail::mmq_tiles)> active_ctas{};
        for (size_t i = 0; i < mmq_candidates<W>.size(); ++i) {
            const auto& candidate = mmq_candidates<W>[i];
            active_ctas[i] = candidate.probe ? candidate.probe(optin) : 0;
        }
        residency.active_ctas = active_ctas;
        cached_context = context;
    }
    return residency;
}

template <typename W>
void launch_mmq(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                const CostHardware& hw, CudaArena* scratch) {
    if constexpr (WeightTileCodec<W>::split_scale || std::is_same_v<W, BlockQ8_A>) {
        if (M < 0 || N < 0) throw std::invalid_argument("Invalid MMQ output dimensions");
        if (M == 0 || N == 0) return;
    } else if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    if (K <= 0 || K % WeightTileCodec<W>::block_size != 0)
        throw std::invalid_argument("MMQ K must contain complete weight blocks");
    constexpr size_t weight_alignment = cost_detail::mmq_weight_alignment(TunedMmqFormat<W>::type);
    if (!x || !w || !y || reinterpret_cast<uintptr_t>(x) % alignof(BlockQ8_1) != 0 ||
        reinterpret_cast<uintptr_t>(w) % weight_alignment != 0 ||
        reinterpret_cast<uintptr_t>(y) % alignof(float) != 0) {
        throw std::invalid_argument("Missing or misaligned MMQ buffer");
    }
    auto* qx = static_cast<const BlockQ8_1*>(x);
    auto* qw = static_cast<const W*>(w);
    if constexpr (std::is_same_v<W, BlockQ4_K> || std::is_same_v<W, BlockQ6_K>) {
        if (hw.mmq_measurements.empty()) {
            if constexpr (std::is_same_v<W, BlockQ4_K>) {
                // The compact nibbles and 36 KiB tile leave room for two CTAs.
                if (use_mmq_prefill_reuse<128, 128>(M, N, hw) &&
                    launch_codec_mmq_tile<W, 128, 128, 4, 4, 1, true>(qx, qw, y, M, N, K, stream)) return;
            } else {
                if (use_mmq_prefill_reuse<256, 96>(M, N, hw) &&
                    launch_codec_mmq_tile<W, 256, 96, 2, 8, 1, true>(qx, qw, y, M, N, K, stream)) return;
            }
        }
    }
    constexpr auto& candidates = mmq_candidates<W>;
    constexpr auto menu = [] {
        struct Menu {
            unsigned mask = 0;
            std::array<int, std::size(cost_detail::mmq_tiles)> shared{};
        } result;
        for (size_t i = 0; i < mmq_candidates<W>.size(); ++i) {
            result.shared[i] = mmq_candidates<W>[i].shared;
            if (result.shared[i] > 0) result.mask |= 1u << i;
        }
        return result;
    }();
    constexpr auto dtype = TunedMmqFormat<W>::type;
    constexpr bool wide = TunedMmqFormat<W>::wide_menu || std::is_same_v<W, BlockQ4_A>;
    const auto& residency = mmq_residency<W>();
    unsigned mask = menu.mask;
    if constexpr (std::is_same_v<W, BlockQ4_A>) {
        // Full input/output projections can keep the wide tile occupied.
        // Do not change the tile menu for incremental or boundary shapes.
        constexpr auto wide_id = static_cast<unsigned>(MmqTileConfig::M128N128Single);
        const bool projection = (K == 2048 && N >= 8192) || (K == 4096 && N == 2048);
        if (projection && M >= 1024 && M % 128 == 0 && N % 64 == 0 &&
            (mask & (1u << wide_id)) && residency.active_ctas && (*residency.active_ctas)[wide_id] > 0 &&
            menu.shared[wide_id] <= hw.shared_bytes_per_block) {
            candidates[wide_id].launch(qx, qw, y, M, N, K, stream);
            return;
        }
        mask &= ~(1u << wide_id);
    }
    const auto tile = select_mmq_tile(hw, M, N, K, sizeof(W), wide, true, mask, menu.shared.data(),
                                      dtype, &residency);
    if (tile == MmqTileConfig::Invalid)
        throw std::runtime_error("No eligible CUDA MMQ tile for the requested shape and shared memory limit");
    const auto id = static_cast<unsigned>(tile);
    if constexpr (std::is_same_v<W, BlockQ4_KA> || std::is_same_v<W, BlockQ6_A> || std::is_same_v<W, BlockQ6_K>) {
        if (try_mmq_stream_k(qx, qw, y, M, N, K, hw, cost_detail::mmq_tiles[id],
                            (*residency.active_ctas)[id], scratch, stream)) return;
    }
    candidates[id].launch(qx, qw, y, M, N, K, stream);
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

template<bool PackedActivation>
__global__ void k_q5_ka_gemv(const void* x, const BlockQ5_KA* w, float* y, int N, int K) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (col >= N) return;
    const int64_t row = blockIdx.y;
    const int groups = K / 32;
    const auto* weights = w + static_cast<int64_t>(col) * (K / 256);
    float sum = 0.0f;
    for (int group = lane; group < groups; group += 32) {
        const auto& b = weights[group / 8];
        const int sub = group % 8;
        const auto lo = __ldg(reinterpret_cast<const uint4*>(b.ql[sub]));
        const auto hi = __ldg(reinterpret_cast<const uint4*>(b.qh[sub / 4]));
        const unsigned scale_min = unpack_repacked_k_scales(b.scales, sub);
        const float gain = half_bits_to_f32(b.d) * (scale_min & 63);
        const float offset = -half_bits_to_f32(b.dmin) * (scale_min >> 6);
        int dot = 0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 q = make_uint4(unpack_q5_ka(lo.x, hi.x, sub, half), unpack_q5_ka(lo.y, hi.y, sub, half),
                                       unpack_q5_ka(lo.z, hi.z, sub, half), unpack_q5_ka(lo.w, hi.w, sub, half));
            if constexpr (PackedActivation) {
                const auto& a = static_cast<const BlockQ8_1*>(x)[row * groups + group];
                const auto aq = __ldg(reinterpret_cast<const uint4*>(a.qs) + half);
                dot += dot_q8_words(q, aq);
                if (half == 1) sum += (gain * a.d) * dot + offset * a.s_all;
            } else {
                const auto* a = static_cast<const float*>(x) + row * K + group * 32 + half * 16;
                const unsigned words[] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const auto quant = (words[i / 4] >> (8 * (i % 4))) & 255u;
                    sum = fmaf(a[i], fmaf(gain, quant, offset), sum);
                }
            }
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[row * N + col] = sum;
}

}  // namespace

template<int BM, bool WindowOnly>
static void launch_expert_mmq(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                              const int* tile_count, int capacity, const int32_t* order,
                              int divisor, int stride, int first_column, int width, cudaStream_t stream,
                              const int32_t* locations, const void* window, int first_task) {
    const int n = static_cast<int>(w.shape[1]), k = static_cast<int>(w.shape[2]);
    const auto launch = [&]<class W> {
        const auto launch_bank = [&]<bool Window, int BN, int WM> {
            constexpr int threads = (BM / (WM * 16)) * (BN / 16) * 32;
            const int columns = (width - 1) / BN + 1;
            k_mmq_expert_tiles<W, BM, BN, WM, Window><<<capacity * columns, threads, 0, stream>>>(
                x, w.ptr<W>(), y, tiles, tile_count, order, n, k, divisor, stride, columns,
                locations, static_cast<const W*>(window), first_column, width, first_task);
        };
        if constexpr (WindowOnly) {
            // A narrow panel has only one column group. Use four warps over
            // its 64 rows rather than keeping two row fragments per warp.
            if (width <= 16) launch_bank.template operator()<true, 16, 1>();
            else if (width <= 32) launch_bank.template operator()<true, 32, 4>();
            else launch_bank.template operator()<true, kMoeMmqColumns, 4>();
        } else if (locations) {
            launch_bank.template operator()<true, kMoeMmqColumns, 1>();
        } else {
            launch_bank.template operator()<false, kMoeMmqColumns, 1>();
        }
    };
    switch (w.dtype) {
#define FUSIONRT_MMQ_EXPERT(type, block, stem, alignment, wide) \
        case DType::type: return launch.template operator()<block>();
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_EXPERT)
#undef FUSIONRT_MMQ_EXPERT
        case DType::Q2_K: return launch.template operator()<MmqCodecBlock<IntegerWeightBasis<DType::Q2_K>>>();
        default: return visit_weight_codec(w.dtype, [&]<class Codec> {
            if constexpr (!Codec::kFloatOnly) launch.template operator()<MmqCodecBlock<Codec>>();
            else throw std::invalid_argument("Unsupported indexed expert MMQ dtype");
        });
    }
}

void launch_mmq_expert_tiles(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                            const int* tile_count, int capacity, const int32_t* order,
                            int divisor, int stride, cudaStream_t stream,
                            const int32_t* locations, const void* window) {
    launch_expert_mmq<kMoeTileRows, false>(x, w, y, tiles, tile_count, capacity, order, divisor, stride,
        0, static_cast<int>(w.shape[1]), stream, locations, window, -1);
}

void launch_mmq_expert_panel(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                             const int* tile_count, int capacity, const int32_t* order,
                             int divisor, int stride, int first_column, int width, cudaStream_t stream,
                             const int32_t* locations, const void* window, int first_task) {
    launch_expert_mmq<kMoeChunkTileRows, true>(x, w, y, tiles, tile_count, capacity, order, divisor, stride,
        first_column, width, stream, locations, window, first_task);
}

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

void launch_mmq_q4_a_and_q8_a(const BlockQ8_1* x, const BlockQ4_A* w4, const BlockQ8_A* w8,
                              float* y4, float* y8, int M, int N4, int N8, int K, cudaStream_t stream) {
    if (K <= 0 || K % 256 != 0)
        throw std::invalid_argument("Fused MMQ requires complete K256 blocks");
    if (M <= 0 || N4 <= 0 || N8 <= 0 || N8 > 64)
        throw std::invalid_argument("Invalid fused MMQ dimensions");
    const auto q4_tiles = cost_detail::ceil_div(N4, 128);
    const auto q4_blocks = q4_tiles * cost_detail::ceil_div(M, 64);
    const auto blocks = q4_blocks + cost_detail::ceil_div(M, 16);
    if (blocks > std::numeric_limits<int>::max())
        throw std::invalid_argument("Fused MMQ exceeds CUDA grid X limit");
    k_mmq_q4_a_and_q8_a<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        x, w4, w8, y4, y8, M, N4, N8, K, static_cast<int>(q4_tiles), static_cast<int>(q4_blocks));
}

}  // namespace matmul

// Prepare exactly the kernels the model's prefill/verification graph can use.
void prepare_mmq_capture(DType dtype, bool gated, bool wide_gated) {
    auto prepare = [&]<typename W> {
        mmq_residency<W>();
        if constexpr (WeightTileCodec<W>::q5_ka) {
            if (wide_gated) configure_gated_mmq<W, 64, 128, 2, 1>();
        }
        if constexpr (WeightTileCodec<W>::segments == 1 || std::is_same_v<W, BlockQ8_A>) {
            if (gated) configure_gated_mmq<W, 64>();
        }
    };
    visit_tuned_mmq(dtype, prepare);
}

void mmq_q4_a_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ4_A>(x, w, y, M, N, K, stream, hw, nullptr);
}

void hc_up_mmq_q8_a(const void* packed, const void* up, HcReadRows input, float* mixed,
                     int rows, int width, cudaStream_t stream) {
    if (rows <= 0 || width <= 0 || width > std::numeric_limits<int>::max() / 4 ||
        !packed || !up || (!input.residual && !input.residual_bf16) || !input.norm || !input.inverse_rms || !mixed)
        throw std::invalid_argument("Invalid HC packed prefill inputs");
    const auto grid = matrix_grid(rows, 4 * width, kHcUpTile, kHcUpTile);
    const auto* x = static_cast<const BlockQ8_1*>(packed);
    const auto* w = static_cast<const BlockQ8_A*>(up);
    if (rows >= 128 && width == 2048)
        k_hc_up_mmq<true><<<grid, 256, 0, stream>>>(x, w, input, mixed, rows, width);
    else
        k_hc_up_mmq<false><<<grid, 256, 0, stream>>>(x, w, input, mixed, rows, width);
}

void mmq_gated_q8_1(const void* x_q8, const void* w, DType weight_dtype, void* out_q8,
                    int M, int inter_dim, int K, bool geglu, cudaStream_t stream) {
    if (M < 0 || inter_dim < 0) throw std::invalid_argument("Invalid gated MMQ output dimensions");
    if (M == 0 || inter_dim == 0) return;
    if (inter_dim % 32 != 0 || K <= 0 || K % 256 != 0)
        throw std::invalid_argument("Gated MMQ requires inter_dim divisible by 32 and K divisible by 256");
    const size_t weight_alignment = cost_detail::mmq_weight_alignment(weight_dtype);
    if (!weight_alignment) throw std::invalid_argument("Unsupported gated MMQ weight type");
    if (!x_q8 || !w || !out_q8 || reinterpret_cast<uintptr_t>(x_q8) % alignof(BlockQ8_1) != 0 ||
        reinterpret_cast<uintptr_t>(w) % weight_alignment != 0 ||
        reinterpret_cast<uintptr_t>(out_q8) % alignof(BlockQ8_1) != 0)
        throw std::invalid_argument("Missing or misaligned gated MMQ buffer");

    const auto* x = static_cast<const BlockQ8_1*>(x_q8);
    auto* out = static_cast<BlockQ8_1*>(out_q8);
    auto launch = [&]<class W> {
        const auto* weights = static_cast<const W*>(w);
        if constexpr (WeightTileCodec<W>::q5_ka) {
            // Reuse each staged weight fragment across two activation fragments.
            if (M >= 256 && inter_dim >= 1024 &&
                try_launch_gated_mmq<W, 64, 128, 2, 1>(x, weights, out, M, inter_dim, K, geglu, stream)) return;
        }
        if constexpr (WeightTileCodec<W>::segments == 1 || std::is_same_v<W, BlockQ8_A>) {
            if (M >= 64 && inter_dim >= 64 &&
                try_launch_gated_mmq<W, 64>(x, weights, out, M, inter_dim, K, geglu, stream)) return;
        }
        try_launch_gated_mmq<W, 32>(x, weights, out, M, inter_dim, K, geglu, stream);
    };
    visit_tuned_mmq(weight_dtype, launch);
}

bool mxfp4_native_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("FUSIONRT_MXFP4_NATIVE");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool mxfp4_native_supported() {
#ifdef FUSIONRT_MXFP4_SM120
    static thread_local unsigned long long known_context = 0;
    static thread_local bool native = false;
    const auto context = cuda_context_id();
    if (context != known_context) {
        int device = 0, major = 0, minor = 0;
        FUSIONRT_CUDA_CHECK(cudaGetDevice(&device));
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        native = major == 12 && minor == 0;
        known_context = context;
    }
    return native;
#else
    return false;
#endif
}

size_t mxfp4_native_weight_bytes(int N, int K) {
#ifdef FUSIONRT_MXFP4_SM120
    if (N > 0 && K > 0 && K % 32 == 0) return mxfp4_sm120::panel_bytes(N, K);
#endif
    (void)N; (void)K;
    return 0;
}

void pack_mxfp4_native_weights(const void* w, void* packed, int N, int K, cudaStream_t stream) {
#ifdef FUSIONRT_MXFP4_SM120
    if (w && packed && reinterpret_cast<uintptr_t>(packed) % 16 == 0 &&
        mxfp4_native_weight_bytes(N, K) && mxfp4_native_supported()) {
        mxfp4_sm120::pack_weights(w, packed, N, K, stream);
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    (void)w; (void)packed; (void)N; (void)K; (void)stream;
    throw std::invalid_argument("Cannot prepack MXFP4 for native MMA");
}

bool try_mxfp4_native_q8_1(const void* x, const void* w, float* y, int M, int N, int K,
                          CudaArena& scratch, cudaStream_t stream, const void* prepacked) {
#ifdef FUSIONRT_MXFP4_SM120
    if (M <= 0 || N <= 0 || K <= 0 || K % 32 || !x || (!w && !prepacked) || !y ||
        reinterpret_cast<uintptr_t>(x) % alignof(BlockQ8_1) || reinterpret_cast<uintptr_t>(y) % alignof(float) ||
        reinterpret_cast<uintptr_t>(prepacked) % 16 || (M - 1) / 64 >= 65535 || !mxfp4_native_supported())
        return false;
    const auto aligned = fusionrt::detail::checked_align_up(scratch.used(), size_t{256});
    const bool need_weight_panel = !prepacked && M > 8;
    const auto bytes = mxfp4_sm120::panel_bytes(M, K) + (need_weight_panel ? mxfp4_sm120::panel_bytes(N, K) : 0);
    if (aligned > scratch.capacity() || bytes > scratch.capacity() - aligned) return false;
    auto rewind = scratch.scoped_rewind();
    mxfp4_sm120::launch(static_cast<const BlockQ8_1*>(x), w, prepacked, y, M, N, K, scratch.alloc(bytes), stream);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void)x; (void)w; (void)prepacked; (void)y; (void)M; (void)N; (void)K; (void)scratch; (void)stream;
    return false;
#endif
}

bool nvfp4_native_supported() {
#ifdef FUSIONRT_NVFP4_SM120
    return mxfp4_native_supported();
#else
    return false;
#endif
}

bool try_nvfp4_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                             float* res_out, const void* w, DType w_dtype, float* y,
                             int M, int N, int K, float eps,
                             CudaArena& scratch, cudaStream_t stream) {
#ifdef FUSIONRT_NVFP4_SM120
    if ((w_dtype != DType::NVFP4 && w_dtype != DType::NVFP4_SCALED) ||
        M < 2 || M > 8 || N <= 0 || K <= 0 || K % 64 != 0 ||
        !x || !w || !y || (!residual && res_out) ||
        reinterpret_cast<uintptr_t>(w) % 4 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        (residual && reinterpret_cast<uintptr_t>(residual) % 16 != 0) ||
        (res_out && reinterpret_cast<uintptr_t>(res_out) % 16 != 0) ||
        (norm_w && reinterpret_cast<uintptr_t>(norm_w) % 16 != 0) ||
        reinterpret_cast<uintptr_t>(y) % alignof(float) != 0 ||
        !nvfp4_native_supported()) {
        return false;
    }
    const size_t bytes = nvfp4_sm120::act_bytes(M, K);
    const size_t aligned = fusionrt::detail::checked_align_up(scratch.used(), size_t{256});
    if (bytes == 0 || aligned > scratch.capacity() || bytes > scratch.capacity() - aligned) return false;
    auto rewind = scratch.scoped_rewind();
    void* act_buf = scratch.alloc(bytes);
    nvfp4_sm120::quantize_add_rmsnorm_f32(x, residual, norm_w, res_out, eps, act_buf, M, K, stream);
    nvfp4_sm120::gemm_verify_tc(act_buf, w, w_dtype, y, M, N, K, stream);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void)x; (void)residual; (void)norm_w; (void)res_out; (void)w; (void)w_dtype; (void)y;
    (void)M; (void)N; (void)K; (void)eps; (void)scratch; (void)stream;
    return false;
#endif
}

bool try_nvfp4_verify_tc_shared_f32(const float* x, const Nvfp4VerifyTarget* targets,
                                    int target_count, int M, int K,
                                    CudaArena& scratch, cudaStream_t stream) {
#ifdef FUSIONRT_NVFP4_SM120
    if (!x || !targets || target_count <= 0 || M < 2 || M > 8 || K <= 0 || K % 64 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 || !nvfp4_native_supported()) {
        return false;
    }
    for (int i = 0; i < target_count; ++i) {
        const auto& t = targets[i];
        if (!t.weight || !t.output || t.N <= 0 ||
            (t.dtype != DType::NVFP4 && t.dtype != DType::NVFP4_SCALED) ||
            reinterpret_cast<uintptr_t>(t.weight) % 4 != 0 ||
            reinterpret_cast<uintptr_t>(t.output) % alignof(float) != 0) {
            return false;
        }
    }
    const size_t bytes = nvfp4_sm120::act_bytes(M, K);
    const size_t aligned = fusionrt::detail::checked_align_up(scratch.used(), size_t{256});
    if (bytes == 0 || aligned > scratch.capacity() || bytes > scratch.capacity() - aligned) return false;
    auto rewind = scratch.scoped_rewind();
    void* act_buf = scratch.alloc(bytes);
    nvfp4_sm120::quantize_f32(x, nullptr, 0.0f, act_buf, M, K, stream, false);
    for (int i = 0; i < target_count; ++i) {
        const auto& t = targets[i];
        nvfp4_sm120::gemm_verify_tc(act_buf, t.weight, t.dtype, t.output, M, t.N, K, stream);
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void)x; (void)targets; (void)target_count; (void)M; (void)K; (void)scratch; (void)stream;
    return false;
#endif
}

bool try_mxfp4_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                             float* res_out, const void* w, const void* prepacked, float* y,
                             int M, int N, int K, float eps,
                             CudaArena& scratch, cudaStream_t stream) {
#ifdef FUSIONRT_MXFP4_SM120
    if (M < 2 || M > 8 || N <= 0 || K <= 0 || K % 32 != 0 ||
        !x || (!w && !prepacked) || !y || (!residual && res_out) ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
        (residual && reinterpret_cast<uintptr_t>(residual) % 16 != 0) ||
        (res_out && reinterpret_cast<uintptr_t>(res_out) % 16 != 0) ||
        (norm_w && reinterpret_cast<uintptr_t>(norm_w) % 16 != 0) ||
        (prepacked && reinterpret_cast<uintptr_t>(prepacked) % 16 != 0) ||
        reinterpret_cast<uintptr_t>(y) % alignof(float) != 0 ||
        !mxfp4_native_supported()) {
        return false;
    }
    const size_t bytes = mxfp4_sm120::verify_act_bytes(M, K);
    const size_t aligned = fusionrt::detail::checked_align_up(scratch.used(), size_t{256});
    if (bytes == 0 || aligned > scratch.capacity() || bytes > scratch.capacity() - aligned) return false;
    auto rewind = scratch.scoped_rewind();
    void* act_buf = scratch.alloc(bytes);
    mxfp4_sm120::launch_verify_tc_f32(x, residual, norm_w, res_out, w, prepacked, y,
                                      M, N, K, eps, act_buf, stream);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void)x; (void)residual; (void)norm_w; (void)res_out; (void)w; (void)prepacked; (void)y;
    (void)M; (void)N; (void)K; (void)eps; (void)scratch; (void)stream;
    return false;
#endif
}

bool try_nvfp4_native_f32(const float* x, const float* norm_w, const void* w, DType w_dtype, float* y,
                          int M, int N, int K, float eps, CudaArena& scratch, cudaStream_t stream) {
#ifdef FUSIONRT_NVFP4_SM120
    if (M >= 2 && M <= 8) {
        return try_nvfp4_verify_tc_f32(x, nullptr, norm_w, nullptr, w, w_dtype, y,
                                       M, N, K, eps, scratch, stream);
    }
    if ((w_dtype != DType::NVFP4 && w_dtype != DType::NVFP4_SCALED) ||
        M < 16 || N <= 0 || K <= 0 || K % 64 != 0 ||
        !x || !w || !y || reinterpret_cast<uintptr_t>(w) % 4 != 0 ||
        reinterpret_cast<uintptr_t>(x) % 16 != 0 || reinterpret_cast<uintptr_t>(y) % alignof(float) != 0 ||
        (norm_w && reinterpret_cast<uintptr_t>(norm_w) % 16 != 0) ||
        (M - 1) / 64 >= 65535 || !nvfp4_native_supported()) {
        return false;
    }
    const size_t bytes = nvfp4_sm120::act_bytes(M, K);
    const size_t aligned = fusionrt::detail::checked_align_up(scratch.used(), size_t{256});
    if (bytes == 0 || aligned > scratch.capacity() || bytes > scratch.capacity() - aligned) return false;
    auto rewind = scratch.scoped_rewind();
    void* act_buf = scratch.alloc(bytes);
    nvfp4_sm120::quantize_f32(x, norm_w, eps, act_buf, M, K, stream);
    nvfp4_sm120::gemm_dense(act_buf, w, w_dtype, y, M, N, K, stream);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
    return true;
#else
    (void)x; (void)norm_w; (void)w; (void)w_dtype; (void)y;
    (void)M; (void)N; (void)K; (void)eps; (void)scratch; (void)stream;
    return false;
#endif
}

void ptq_mmq_d4_k_major(const BlockQ8MmqD4* x, const void* w, float* y, int M, int N, int K,
                        cudaStream_t stream, const CostHardware& hw, CudaArena* scratch) {
    using Tile = PtqMmqTile<128, 64>;
    constexpr int values = Tile::m * Tile::n;
    if (M <= 0 || M % Tile::m || N <= 0 || K <= 0 || K % 128)
        throw std::invalid_argument("Invalid K-major PTQ MMQ shape");
    const auto grid = matrix_grid(M, N, Tile::m, Tile::n);
    const int64_t tiles = int64_t{grid.x} * grid.y;
    const auto* qw = static_cast<const Tile::Weight*>(w);
    const int workers = hw.sm_count, stages = K / 128;
    if (scratch && workers > 1 && tiles * stages >= workers &&
        tiles < 0.9 * cost_detail::ceil_div(tiles, workers) * workers) {
        const auto aligned = fusionrt::detail::checked_align_up(scratch->used(), size_t{256});
        const auto bytes = static_cast<size_t>(workers) * values * sizeof(float);
        if (aligned <= scratch->capacity() && bytes <= scratch->capacity() - aligned) {
            auto rewind = scratch->scoped_rewind();
            auto* partial = static_cast<float*>(scratch->alloc(bytes));
            const MmqStreamKPlan plan{static_cast<int>(grid.x), static_cast<int>(grid.y), stages, workers};
            k_mmq_stream_k<Tile><<<workers, Tile::threads, 0, stream>>>(x, qw, y, partial, M, N, K, plan);
            k_mmq_stream_k_fixup<Tile><<<workers - 1, 256, 0, stream>>>(y, partial, M, N, plan);
            return;
        }
    }
    k_ptq_mmq<Tile><<<grid, Tile::threads, 0, stream>>>(x, qw, y, M, N, K);
}

void codec_mmq_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                     cudaStream_t stream, const CostHardware& hw, Q8Layout layout) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    using Ptq = WeightCodec<DType::PTQ1_0>;
    auto launch = [&]<class W> {
        if (K % WeightTileCodec<W>::block_size)
            throw std::invalid_argument("Invalid WeightCodec MMQ column count");
        const auto* qx = static_cast<const BlockQ8_1*>(x);
        const auto* qw = static_cast<const W*>(w);
        if constexpr (std::is_same_v<W, MmqCodecBlock<Ptq>> || std::is_same_v<W, MmqCodecBlock<Ptq, true>>) {
            if (use_wide_codec_mmq(dtype, M, N, hw)) {
                if constexpr (W::packed_d4) {
                    // A single stage leaves room for more resident CTAs on the packed path.
                    if (launch_codec_mmq_tile<W, 64, 128, 4, 2, 1>(qx, qw, y, M, N, K, stream)) return;
                }
                if (launch_codec_mmq_tile<W, 128, 128, 8, 2>(qx, qw, y, M, N, K, stream)) return;
            }
        }
        if constexpr (!WeightTileCodec<W>::packed_d4) {
            // Wide tiles amortize codec expansion across more queries. Single
            // buffering keeps the extra columns within the shared-memory budget.
            if (M >= 512 && N >= 4096) {
                constexpr DType iq = WeightTileCodec<W>::iq_format;
                if constexpr (iq_basis::supported<iq>) {
                    if (use_mmq_prefill_reuse<256, 128>(M, N, hw)) {
                        // IQ2_XS's split-scale decode needs more live registers.
                        // Narrow the warp's N span without shrinking the CTA tile.
                        constexpr int wn = iq == DType::IQ2_XS ? 1 : 2;
                        if (launch_codec_mmq_tile<W, 256, 128, wn, 16 / wn, 1, true>(qx, qw, y, M, N, K, stream)) return;
                    }
                }
                if constexpr (WeightTileCodec<W>::folded_q3) {
                    if (launch_codec_mmq_tile<W, 64, 128, 4, 2, 1>(qx, qw, y, M, N, K, stream)) return;
                } else {
                    if constexpr (iq == DType::IQ2_XS || iq == DType::IQ2_S || iq == DType::IQ3_S) {
                        // Stage 128 weight rows in one pass with 16 warps. Some
                        // architectures compile this tile with too many registers
                        // for 512 threads; keep the smaller CTA as the fallback.
                        if (launch_codec_mmq_tile<W, 128, 128, 2, 4, 1, true>(qx, qw, y, M, N, K, stream)) return;
                    }
                    if (launch_codec_mmq_tile<W, 128, 128, 4, 4, 1>(qx, qw, y, M, N, K, stream)) return;
                }
            }
        }
        if (M <= 16) launch_codec_mmq_tile<W, 16, 32, 1>(qx, qw, y, M, N, K, stream);
        else if (M <= 32) launch_codec_mmq_tile<W, 32, 64, 2>(qx, qw, y, M, N, K, stream);
        else launch_codec_mmq_tile<W, 64, 64, 2, 2>(qx, qw, y, M, N, K, stream);
    };
    if (layout == Q8Layout::MmqD4 && dtype == DType::PTQ1_0)
        return launch.template operator()<MmqCodecBlock<Ptq, true>>();
    if (layout != Q8Layout::LegacyAoS) throw std::invalid_argument("Unsupported activation layout for codec MMQ");
    switch (dtype) {
        case DType::Q2_K: return launch.template operator()<MmqCodecBlock<IntegerWeightBasis<DType::Q2_K>>>();
        case DType::Q4_0: return launch.template operator()<BlockQ4_0>();
        case DType::Q4_1: return launch.template operator()<BlockQ4_1>();
        case DType::Q8_0: return launch.template operator()<BlockQ8_0>();
        default: return visit_weight_codec(dtype, [&]<class Codec> {
            if constexpr (!Codec::kFloatOnly) launch.template operator()<MmqCodecBlock<Codec>>();
            else throw std::invalid_argument("FP8 weights do not use INT8 MMQ");
        });
    }
}

void mmq_q8_a_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ8_A>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q6_k_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ6_K>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q4_k_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ4_K>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q4_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ4_KA>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q6_a_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ6_A>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q5_k_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ5_K>(x, w, y, M, N, K, stream, hw, nullptr);
}

void mmq_q5_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw) {
    launch_mmq<BlockQ5_KA>(x, w, y, M, N, K, stream, hw, nullptr);
}

template<int Rows>
__global__ void k_q5_ka_gemv_batched(const BlockQ8_1* __restrict__ x, const BlockQ5_KA* __restrict__ w,
                                     float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (col >= N) return;
    const int groups = K / 32;
    const auto* weights = w + static_cast<int64_t>(col) * (K / 256);
    float sum[Rows]{};
    for (int group = lane; group < groups; group += 32) {
        const auto& b = weights[group / 8];
        const int sub = group % 8;
        const auto lo = __ldg(reinterpret_cast<const uint4*>(b.ql[sub]));
        const auto hi = __ldg(reinterpret_cast<const uint4*>(b.qh[sub / 4]));
        const unsigned scale_min = unpack_repacked_k_scales(b.scales, sub);
        const float gain = half_bits_to_f32(b.d) * (scale_min & 63);
        const float offset = -half_bits_to_f32(b.dmin) * (scale_min >> 6);
        const uint4 q0 = make_uint4(unpack_q5_ka(lo.x, hi.x, sub, 0), unpack_q5_ka(lo.y, hi.y, sub, 0),
                                    unpack_q5_ka(lo.z, hi.z, sub, 0), unpack_q5_ka(lo.w, hi.w, sub, 0));
        const uint4 q1 = make_uint4(unpack_q5_ka(lo.x, hi.x, sub, 1), unpack_q5_ka(lo.y, hi.y, sub, 1),
                                    unpack_q5_ka(lo.z, hi.z, sub, 1), unpack_q5_ka(lo.w, hi.w, sub, 1));
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const auto& a = x[static_cast<int64_t>(m) * groups + group];
            const auto aq0 = __ldg(reinterpret_cast<const uint4*>(a.qs));
            const auto aq1 = __ldg(reinterpret_cast<const uint4*>(a.qs) + 1);
            const int dot = dot_q8_words(q0, aq0) + dot_q8_words(q1, aq1);
            sum[m] += (gain * __ldg(&a.d)) * dot + offset * __ldg(&a.s_all);
        }
    }
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        const float total = warp_reduce_sum(sum[m]);
        if (lane == 0) y[static_cast<int64_t>(m) * N + col] = total;
    }
}

void gemv_batched_q5_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K,
                              cudaStream_t stream, GemvGeometry geometry) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::invalid_argument("Q5_KA GEMV requires complete K256 blocks");
    const int warps = geometry.warps > 0 ? std::min(geometry.warps, 16) : 4;
    if (M >= 2 && M <= 8) {
        const int blocks = (N + warps - 1) / warps;
        const auto* qx = static_cast<const BlockQ8_1*>(x);
        const auto* kw = static_cast<const BlockQ5_KA*>(w);
        auto launch = [&]<int Rows>() {
            k_q5_ka_gemv_batched<Rows><<<blocks, warps * 32, 0, stream>>>(qx, kw, y, N, K);
        };
        switch (M) {
            case 2: launch.template operator()<2>(); return;
            case 3: launch.template operator()<3>(); return;
            case 4: launch.template operator()<4>(); return;
            case 5: launch.template operator()<5>(); return;
            case 6: launch.template operator()<6>(); return;
            case 7: launch.template operator()<7>(); return;
            default: launch.template operator()<8>(); return;
        }
    }
    k_q5_ka_gemv<true><<<matrix_grid(M, N, 1, warps), warps * 32, 0, stream>>>(
        x, static_cast<const BlockQ5_KA*>(w), y, N, K);
}

void gemv_q5_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                      GemvGeometry geometry) {
    gemv_batched_q5_ka_q8_1(x, w, y, 1, N, K, stream, geometry);
}

void linear_q5_ka_f32(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::invalid_argument("Q5_KA linear requires complete K256 blocks");
    constexpr int warps = 4;
    k_q5_ka_gemv<false><<<matrix_grid(M, N, 1, warps), warps * 32, 0, stream>>>(
        x, static_cast<const BlockQ5_KA*>(w), y, N, K);
}

void mmq_tuned_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                    cudaStream_t stream, const CostHardware& hw, CudaArena* scratch) {
    switch (dtype) {
#define FUSIONRT_MMQ_LAUNCH(type, block, stem, alignment, wide) \
        case DType::type: return launch_mmq<block>(x, w, y, M, N, K, stream, hw, scratch);
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_LAUNCH)
#undef FUSIONRT_MMQ_LAUNCH
        default: throw std::invalid_argument("Unsupported tuned CUDA MMQ dtype");
    }
}

std::vector<std::pair<unsigned, int>> mmq_calibration_candidates(DType type, int m) {
    std::vector<std::pair<unsigned, int>> result;
    if (m <= 0) throw std::invalid_argument("MMQ calibration requires positive M");
    visit_tuned_mmq(type, [&]<class W> {
        const auto& active = *mmq_residency<W>().active_ctas;
        constexpr bool wide = TunedMmqFormat<W>::wide_menu || std::is_same_v<W, BlockQ4_A>;
        for (unsigned id = 0; id < mmq_candidates<W>.size(); ++id) {
            const auto& tile = cost_detail::mmq_tiles[id];
            if (active[id] > 0 && cost_detail::mmq_tile_supports_rows(tile, m, wide)) {
                result.emplace_back(id, mmq_candidates<W>[id].shared);
            }
        }
    });
    return result;
}

void launch_mmq_calibration_candidate(DType type, unsigned id, const void* x_q8, const void* w, float* y,
                                      int m, int n, int k, cudaStream_t stream) {
    const auto alignment = cost_detail::mmq_weight_alignment(type);
    if (!alignment || m <= 0 || n <= 0 || k <= 0 || k % 256 != 0 || !x_q8 || !w || !y ||
        reinterpret_cast<uintptr_t>(x_q8) % alignof(BlockQ8_1) ||
        reinterpret_cast<uintptr_t>(w) % alignment || reinterpret_cast<uintptr_t>(y) % alignof(float)) {
        throw std::invalid_argument("Invalid MMQ calibration buffers, dtype or shape");
    }
    visit_tuned_mmq(type, [&]<class W> {
        const auto& candidates = mmq_candidates<W>;
        const auto& active = *mmq_residency<W>().active_ctas;
        constexpr bool wide = TunedMmqFormat<W>::wide_menu || std::is_same_v<W, BlockQ4_A>;
        if (id >= candidates.size() || active[id] == 0 ||
            !cost_detail::mmq_tile_supports_rows(cost_detail::mmq_tiles[id], m, wide))
            throw std::invalid_argument("MMQ calibration candidate is unavailable on this device");
        candidates[id].launch(static_cast<const BlockQ8_1*>(x_q8), static_cast<const W*>(w), y, m, n, k, stream);
    });
}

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
