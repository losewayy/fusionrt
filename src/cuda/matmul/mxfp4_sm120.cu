#include "fusionrt/cuda/matmul_kernels.h"
#include "fusionrt/weight_codec.h"
#include "mxfp4_scale.h"
#include "nvfp4_verify_tc.cuh"

#include <cuda_fp4.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace fusionrt::cuda_ops::mxfp4_sm120 {
namespace {

constexpr int BK = 2, WN = 4;
constexpr int words_per_pair = 8;
constexpr unsigned unit_exponent = 127;

__host__ __device__ __forceinline__ int panel_groups(int K) { return (K - 1) / 64 + 1; }

struct Fp4Panels {
    unsigned* words;
    unsigned* scales;
};

__device__ uint32_t pack_q8_fp4(const BlockQ8_1& x, uint32_t* out) {
    const auto* qs = reinterpret_cast<const int8_t*>(x.qs);
    int maxq = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) maxq = max(maxq, abs(static_cast<int>(qs[j])));
    const auto [e, mul] = activation_scale(x.d, maxq);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = w * 8 + j * 2;
            const __nv_fp4x2_e2m1 pair(make_float2(mul * qs[pos], mul * qs[pos + 1]));
            word |= static_cast<uint32_t>(pair.__x) << (8 * j);
        }
        out[w] = word;
    }
    return e;
}

__device__ unsigned compact_nibbles(unsigned word) {
    const unsigned lo = word & 0x0f0f0f0fu;
    const unsigned pairs = (lo | (lo >> 4)) & 0x00ff00ffu;
    return (pairs | (pairs >> 8)) & 0xffffu;
}

__device__ unsigned pack_fp4_weight(const uint8_t* src, uint32_t* dst) {
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const unsigned a = codec_detail::le32(src + 1 + w * 8);
        const unsigned b = codec_detail::le32(src + 5 + w * 8);
        dst[w] = compact_nibbles(a) | (compact_nibbles(b) << 16);
        dst[w + 2] = compact_nibbles(a >> 4) | (compact_nibbles(b >> 4) << 16);
    }
    return src[0];
}

template<bool HasKTail>
__global__ void k_pack(const BlockQ8_1* x, const uint8_t* w, Fp4Panels a, Fp4Panels b,
                       size_t na, size_t nb, int groups) {
    const size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t index = start; index < na + nb; index += stride) {
        const bool activation = index < na;
        const size_t pair = activation ? index : index - na;
        size_t block = 2 * pair;
        bool has_high = true;
        if constexpr (HasKTail) {
            // Source rows have one fewer K32 block than the pair-padded rows.
            const size_t row = pair / groups;
            block -= row;
            has_high = pair - row * groups != groups - 1;
        }
        const auto panel = activation ? a : b;
        auto* dst = panel.words + pair * words_per_pair;
        const auto* src = activation ? nullptr : w + block * 17;
        const unsigned lo = activation ? pack_q8_fp4(x[block], dst) : pack_fp4_weight(src, dst);
        unsigned hi = unit_exponent;
        if (has_high) {
            hi = activation ? pack_q8_fp4(x[block + 1], dst + 4) : pack_fp4_weight(src + 17, dst + 4);
        } else {
#pragma unroll
            for (int i = 4; i < 8; ++i) dst[i] = 0;
        }
        panel.scales[pair] = lo | (hi << 8);
    }
}

template<int Bytes>
__device__ void copy_async(unsigned* dst, const unsigned* src, int size) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                 :: "r"(addr), "l"(src), "n"(Bytes), "r"(size) : "memory");
}

__device__ uint4 load_a(const unsigned* p) {
    uint4 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr));
    return v;
}

__device__ uint2 load_b(const unsigned* p) {
    uint2 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(v.x),"=r"(v.y):"r"(addr));
    return v;
}

__device__ void mma_fp4(float4& c, uint4 a, uint2 b, unsigned sa, unsigned sb) {
    asm("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10,{0,0},%11,{0,0};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb));
}

template<int Rows> struct Fp4Tile {
    alignas(16) unsigned words[Rows][BK * 8 + 4];
    unsigned scale[BK][Rows];
};

template<int BM, int BN, int Threads>
__device__ void stage(Fp4Tile<BM>& a, Fp4Tile<BN>& b, Fp4Panels x, Fp4Panels w,
                     int M, int N, int m0, int n0, int groups, int k) {
    for (int index = threadIdx.x; index < BK * (BM + BN); index += Threads) {
        const int part = index % BK;
        const int row = index / BK;
        const bool is_x = row < BM;
        const int r = is_x ? row : row - BM;
        const int global = is_x ? min(m0 + r, M - 1) : min(n0 + r, N - 1);
        const bool valid = k + part < groups;
        const auto source = is_x ? x : w;
        const auto block = static_cast<int64_t>(global) * groups + min(k + part, groups - 1);
        auto* dst = (is_x ? a.words[r] : b.words[r]) + part * 8;
        const auto* src = source.words + block * words_per_pair;
        copy_async<16>(dst, src, valid ? 16 : 0);
        copy_async<16>(dst + 4, src + 4, valid ? 16 : 0);
        auto* scale = is_x ? a.scale[part] + r : b.scale[part] + r;
        // Zero data with a finite exponent keeps padding out of the dot product.
        if (valid) copy_async<4>(scale, source.scales + block, 4);
        else *scale = unit_exponent | (unit_exponent << 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int BM, int BN, int WM, int Threads>
__global__ __maxnreg__(128) void k_mxfp4(Fp4Panels x, Fp4Panels w, float* y, int M, int N, int groups) {
    __shared__ Fp4Tile<BM> acts[2];
    __shared__ Fp4Tile<BN> weights[2];
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / (BN / (WN * 8))) * (WM * 16);
    const int wn = (warp % (BN / (WN * 8))) * (WN * 8);
    const int group = lane / 4, word = lane % 4;
    float4 c[WM][WN]{};
    stage<BM, BN, Threads>(acts[0], weights[0], x, w, M, N, m0, n0, groups, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (int k = 0; k < groups; k += BK) {
        const int buffer = (k / BK) % 2;
        const bool next = k + BK < groups;
        if (next)
            stage<BM, BN, Threads>(acts[1 - buffer], weights[1 - buffer], x, w, M, N, m0, n0, groups, k + BK);
        const auto& a = acts[buffer];
        const auto& b = weights[buffer];
#pragma unroll
        for (int part = 0; part < BK; ++part) {
            uint2 bv[WN];
            unsigned bs[WN];
#pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int n = wn + ni * 8;
                bv[ni] = load_b(b.words[n + lane % 8] + part * 8 + ((lane / 8) % 2) * 4);
                bs[ni] = b.scale[part][n + group];
            }
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int m = wm + mi * 16;
                const auto av = load_a(a.words[m + lane % 16] + part * 8 + (lane / 16) * 4);
                const auto as = a.scale[part][m + group + (lane % 2) * 8];
#pragma unroll
                for (int ni = 0; ni < WN; ++ni)
                    mma_fp4(c[mi][ni], av, bv[ni], as, bs[ni]);
            }
        }
        if (next) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
#pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const auto m = static_cast<int64_t>(m0 + wm + 16 * mi + group);
#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int n = n0 + wn + 8 * ni + 2 * word;
            const auto v = c[mi][ni];
            if (m < M && n < N) y[m * N + n] = v.x;
            if (m < M && n + 1 < N) y[m * N + n + 1] = v.y;
            if (m + 8 < M && n < N) y[(m + 8) * N + n] = v.z;
            if (m + 8 < M && n + 1 < N) y[(m + 8) * N + n + 1] = v.w;
        }
    }
}

__device__ __forceinline__ float fp4_val_f32(unsigned nib) {
    const unsigned m = nib & 7u;
    const float mag = (m < 2u)
        ? (0.5f * static_cast<float>(m))
        : (((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u)));
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ unsigned load_mxfp4_word(const uint8_t* src, int word) {
    const int w_half = word & 1;
    const unsigned shift = static_cast<unsigned>(word >> 1) * 4u;
    const unsigned a = codec_detail::le32(src + 1 + w_half * 8);
    const unsigned b = codec_detail::le32(src + 5 + w_half * 8);
    return compact_nibbles(a >> shift) | (compact_nibbles(b >> shift) << 16);
}

__host__ __device__ size_t align256(size_t v) {
    return (v + size_t{255}) & ~size_t{255};
}

struct Mxfp4Act2 {
    Fp4Panels hi;
    Fp4Panels lo;
};

Mxfp4Act2 make_verify_act_layout(void* buf, int rows, int K) {
    const size_t pairs = static_cast<size_t>(rows) * static_cast<size_t>(panel_groups(K));
    const size_t words_bytes = align256(pairs * words_per_pair * sizeof(unsigned));
    const size_t scales_bytes = align256(pairs * sizeof(unsigned));
    auto* base = static_cast<uint8_t*>(buf);
    Mxfp4Act2 out{};
    out.hi.words = reinterpret_cast<unsigned*>(base);
    out.lo.words = reinterpret_cast<unsigned*>(base + words_bytes);
    out.hi.scales = reinterpret_cast<unsigned*>(base + 2 * words_bytes);
    out.lo.scales = reinterpret_cast<unsigned*>(base + 2 * words_bytes + scales_bytes);
    return out;
}

template <bool HasRes, bool HasNorm>
__global__ void k_quantize_mxfp4_act2(const float* src,
                                      const float* residual,
                                      const float* __restrict__ norm_w,
                                      float* res_out,
                                      float eps, Mxfp4Act2 dst, int rows, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;

    const int blocks32 = K / 32;
    const int groups = panel_groups(K);
    const float* x_row = src + static_cast<int64_t>(row) * K;
    const float* r_row = HasRes ? (residual + static_cast<int64_t>(row) * K) : nullptr;
    float* ro_row = (HasRes && res_out) ? (res_out + static_cast<int64_t>(row) * K) : nullptr;

    float inv_rms = 1.0f;
    if constexpr (HasRes || HasNorm) {
        float sum_sq = 0.0f;
        for (int i = lane; i < K / 4; i += 32) {
            float4 xv = HasRes ? reinterpret_cast<const float4*>(x_row)[i]
                               : __ldg(reinterpret_cast<const float4*>(x_row) + i);
            if constexpr (HasRes) {
                const float4 rv = reinterpret_cast<const float4*>(r_row)[i];
                xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
                if (ro_row) reinterpret_cast<float4*>(ro_row)[i] = xv;
            }
            if constexpr (HasNorm) {
                sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            }
        }
        if constexpr (HasRes) {
            if (ro_row) __syncwarp();
        }
        if constexpr (HasNorm) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
            inv_rms = rsqrtf(sum_sq / static_cast<float>(K) + eps);
        }
    }

    auto quant_k32 = [&](int blk, unsigned* hi_out, unsigned* lo_out, unsigned& e1, unsigned& e2) {
        float v[32];
        float amax = 0.0f;
        const int base4 = blk * 8;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            float4 xv;
            if constexpr (HasRes) {
                if (ro_row) {
                    xv = reinterpret_cast<const float4*>(ro_row)[base4 + q];
                } else {
                    xv = __ldg(reinterpret_cast<const float4*>(x_row) + base4 + q);
                    const float4 rv = __ldg(reinterpret_cast<const float4*>(r_row) + base4 + q);
                    xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
                }
            } else {
                xv = __ldg(reinterpret_cast<const float4*>(x_row) + base4 + q);
            }
            if constexpr (HasNorm) {
                const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w) + base4 + q);
                xv.x *= inv_rms * nw.x;
                xv.y *= inv_rms * nw.y;
                xv.z *= inv_rms * nw.z;
                xv.w *= inv_rms * nw.w;
            }
            v[4 * q + 0] = xv.x; v[4 * q + 1] = xv.y; v[4 * q + 2] = xv.z; v[4 * q + 3] = xv.w;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
        }

        if (!(amax > 0.0f && amax <= FLT_MAX)) {
            e1 = unit_exponent;
            e2 = unit_exponent;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { hi_out[w] = 0u; lo_out[w] = 0u; }
            return;
        }
        e1 = activation_scale(amax, 1).exponent;
        const int shift_in1 = 127 - static_cast<int>(e1);
        const int shift_out1 = static_cast<int>(e1) - 127;
        float rmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned word = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = w * 8 + j * 2;
                const float a0 = ldexpf(v[pos], shift_in1);
                const float a1 = ldexpf(v[pos + 1], shift_in1);
                const __nv_fp4x2_e2m1 pair(make_float2(a0, a1));
                const unsigned raw = static_cast<unsigned>(pair.__x);
                word |= raw << (8 * j);
                const float r0 = v[pos] - ldexpf(fp4_val_f32(raw & 15u), shift_out1);
                const float r1 = v[pos + 1] - ldexpf(fp4_val_f32((raw >> 4) & 15u), shift_out1);
                v[pos] = r0;
                v[pos + 1] = r1;
                rmax = fmaxf(rmax, fmaxf(fabsf(r0), fabsf(r1)));
            }
            hi_out[w] = word;
        }

        if (!(rmax > 0.0f && rmax <= FLT_MAX)) {
            e2 = unit_exponent;
            #pragma unroll
            for (int w = 0; w < 4; ++w) lo_out[w] = 0u;
            return;
        }
        e2 = activation_scale(rmax, 1).exponent;
        const int shift_in2 = 127 - static_cast<int>(e2);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            unsigned word = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pos = w * 8 + j * 2;
                const __nv_fp4x2_e2m1 pair(make_float2(ldexpf(v[pos], shift_in2), ldexpf(v[pos + 1], shift_in2)));
                word |= static_cast<unsigned>(pair.__x) << (8 * j);
            }
            lo_out[w] = word;
        }
    };

    for (int kb = lane; kb < groups; kb += 32) {
        const size_t pair_idx = static_cast<size_t>(row) * groups + kb;
        unsigned* hw = dst.hi.words + pair_idx * words_per_pair;
        unsigned* lw = dst.lo.words + pair_idx * words_per_pair;
        unsigned e1_lo = unit_exponent, e2_lo = unit_exponent;
        unsigned e1_hi = unit_exponent, e2_hi = unit_exponent;
        quant_k32(2 * kb, hw, lw, e1_lo, e2_lo);
        if (2 * kb + 1 < blocks32) {
            quant_k32(2 * kb + 1, hw + 4, lw + 4, e1_hi, e2_hi);
        } else {
            #pragma unroll
            for (int w = 4; w < 8; ++w) { hw[w] = 0u; lw[w] = 0u; }
        }
        dst.hi.scales[pair_idx] = e1_lo | (e1_hi << 8);
        dst.lo.scales[pair_idx] = e2_lo | (e2_hi << 8);
    }
}

// Narrow-batch (M = 1..8) SM120 MXFP4 Tensor Core verify kernel.
// Transposed m16n8k64 orientation: operand A holds 16 weight rows (prepacked or
// decoded on-the-fly from raw 17-byte BlockMxfp4), operand B holds M <= 8 activations.
template <bool Prepacked, int Terms, int Warps = 4>
__global__ void __launch_bounds__(Warps * 32)
k_mxfp4_sm120_verify_tc(Fp4Panels a_hi, Fp4Panels a_lo, Fp4Panels w_panels,
                        const uint8_t* __restrict__ w_raw, float* __restrict__ y,
                        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (Prepacked) (void)w_raw;
    else (void)w_panels;
    if constexpr (Terms <= 1) (void)a_lo;
    __shared__ float s_red[Warps][16][9];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int word = lane & 3;
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;

    const int blocks32 = K / 32;
    const int groups = panel_groups(K);
    constexpr unsigned kUnitPair = unit_exponent | (unit_exponent << 8);

    const bool valid_lo = (n0 + group) < N;
    const bool valid_hi = (n0 + group + 8) < N;
    const bool active_m = group < M;
    const int64_t act_row_s = active_m ? static_cast<int64_t>(group) * groups : 0;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kb = wid; kb < groups; kb += Warps) {
        const bool has_hi_k = (2 * kb + 1) < blocks32;
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        unsigned sfa = kUnitPair;

        if constexpr (Prepacked) {
            if (valid_lo) {
                const int64_t p = static_cast<int64_t>(n0 + group) * groups + kb;
                av.x = __ldg(w_panels.words + p * words_per_pair + word);
                av.z = __ldg(w_panels.words + p * words_per_pair + 4 + word);
                if ((lane & 1) == 0) sfa = __ldg(w_panels.scales + p);
            }
            if (valid_hi) {
                const int64_t p = static_cast<int64_t>(n0 + group + 8) * groups + kb;
                av.y = __ldg(w_panels.words + p * words_per_pair + word);
                av.w = __ldg(w_panels.words + p * words_per_pair + 4 + word);
                if ((lane & 1) == 1) sfa = __ldg(w_panels.scales + p);
            }
        } else {
            if (valid_lo) {
                const uint8_t* blk = w_raw + (static_cast<int64_t>(n0 + group) * blocks32 + 2 * kb) * 17;
                av.x = load_mxfp4_word(blk, word);
                av.z = has_hi_k ? load_mxfp4_word(blk + 17, word) : 0u;
                if ((lane & 1) == 0) {
                    const unsigned e_lo = blk[0];
                    const unsigned e_hi = has_hi_k ? blk[17] : unit_exponent;
                    sfa = e_lo | (e_hi << 8);
                }
            }
            if (valid_hi) {
                const uint8_t* blk = w_raw + (static_cast<int64_t>(n0 + group + 8) * blocks32 + 2 * kb) * 17;
                av.y = load_mxfp4_word(blk, word);
                av.w = has_hi_k ? load_mxfp4_word(blk + 17, word) : 0u;
                if ((lane & 1) == 1) {
                    const unsigned e_lo = blk[0];
                    const unsigned e_hi = has_hi_k ? blk[17] : unit_exponent;
                    sfa = e_lo | (e_hi << 8);
                }
            }
        }

        uint2 bv0 = make_uint2(0u, 0u);
        unsigned sfb0 = kUnitPair;
        if (active_m) {
            const int64_t p = act_row_s + kb;
            bv0.x = __ldg(a_hi.words + p * words_per_pair + word);
            bv0.y = __ldg(a_hi.words + p * words_per_pair + 4 + word);
            sfb0 = __ldg(a_hi.scales + p);
        }
        mma_fp4(acc, av, bv0, sfa, sfb0);

        if constexpr (Terms > 1) {
            uint2 bv1 = make_uint2(0u, 0u);
            unsigned sfb1 = kUnitPair;
            if (active_m) {
                const int64_t p = act_row_s + kb;
                bv1.x = __ldg(a_lo.words + p * words_per_pair + word);
                bv1.y = __ldg(a_lo.words + p * words_per_pair + 4 + word);
                sfb1 = __ldg(a_lo.scales + p);
            }
            mma_fp4(acc, av, bv1, sfa, sfb1);
        }
    }

    s_red[wid][group][2 * word] = acc.x;
    s_red[wid][group][2 * word + 1] = acc.y;
    s_red[wid][group + 8][2 * word] = acc.z;
    s_red[wid][group + 8][2 * word + 1] = acc.w;
    __syncthreads();

    static_assert(Warps == 4);
    const int r = tid >> 3;
    const int m = tid & 7;
    if (n0 + r < N && m < M) {
        const float sum01 = s_red[0][r][m] + s_red[1][r][m];
        const float sum23 = s_red[2][r][m] + s_red[3][r][m];
        y[static_cast<int64_t>(m) * N + n0 + r] = sum01 + sum23;
    }
#else
    (void)a_hi; (void)a_lo; (void)w_panels; (void)w_raw; (void)y; (void)M; (void)N; (void)K;
#endif
}

}  // namespace

size_t panel_bytes(int rows, int K) {
    const auto bytes = static_cast<size_t>(rows) * panel_groups(K) * (words_per_pair + 1) * sizeof(unsigned);
    return (bytes + 15) & ~size_t{15};
}

static Fp4Panels panels(void* storage, size_t pairs) {
    auto* words = static_cast<unsigned*>(storage);
    return {words, words + pairs * words_per_pair};
}

static unsigned pack_grid(size_t count) {
    return static_cast<unsigned>(std::min((count - 1) / 128 + 1, size_t{65535}));
}

static void pack(const BlockQ8_1* x, const void* w, Fp4Panels a, Fp4Panels b,
                 size_t na, size_t nb, int K, cudaStream_t stream) {
    const auto* bytes = static_cast<const uint8_t*>(w);
    const auto grid = pack_grid(na + nb);
    if (K % 64)
        k_pack<true><<<grid, 128, 0, stream>>>(x, bytes, a, b, na, nb, panel_groups(K));
    else
        k_pack<false><<<grid, 128, 0, stream>>>(x, bytes, a, b, na, nb, panel_groups(K));
}

void pack_weights(const void* w, void* packed, int N, int K, cudaStream_t stream) {
    const size_t nb = static_cast<size_t>(N) * panel_groups(K);
    pack(nullptr, w, {}, panels(packed, nb), 0, nb, K, stream);
}

void launch(const BlockQ8_1* x, const void* w, const void* prepacked, float* y, int M, int N, int K,
            void* scratch, cudaStream_t stream) {
    const int groups = panel_groups(K);
    const size_t na = static_cast<size_t>(M) * groups, nb = static_cast<size_t>(N) * groups;
    if (M <= 8) {
        const auto a = panels(scratch, na);
        pack(x, nullptr, a, {}, na, 0, K, stream);
        const dim3 grid(static_cast<unsigned>((N + 15) / 16));
        if (prepacked) {
            const auto b = panels(const_cast<void*>(prepacked), nb);
            k_mxfp4_sm120_verify_tc<true, 1, 4><<<grid, 128, 0, stream>>>(
                a, {}, b, nullptr, y, M, N, K);
        } else {
            k_mxfp4_sm120_verify_tc<false, 1, 4><<<grid, 128, 0, stream>>>(
                a, {}, {}, static_cast<const uint8_t*>(w), y, M, N, K);
        }
        return;
    }
    auto* packed = prepacked ? const_cast<void*>(prepacked) : static_cast<uint8_t*>(scratch) + panel_bytes(M, K);
    const auto a = panels(scratch, na), b = panels(packed, nb);
    pack(x, w, a, b, na, prepacked ? 0 : nb, K, stream);
    if (M >= 128 && N >= 128)
        k_mxfp4<128, 128, 4, 256><<<dim3((N - 1) / 128 + 1, (M - 1) / 128 + 1), 256, 0, stream>>>(
            a, b, y, M, N, groups);
    else
        k_mxfp4<64, 64, 2, 128><<<dim3((N - 1) / 64 + 1, (M - 1) / 64 + 1), 128, 0, stream>>>(
            a, b, y, M, N, groups);
}

size_t verify_act_bytes(int rows, int K) {
    if (rows <= 0 || K <= 0 || K % 32 != 0) return 0;
    const size_t pairs = static_cast<size_t>(rows) * static_cast<size_t>(panel_groups(K));
    const size_t words_bytes = align256(pairs * words_per_pair * sizeof(unsigned));
    const size_t scales_bytes = align256(pairs * sizeof(unsigned));
    return 2 * words_bytes + 2 * scales_bytes;
}

void launch_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                          float* res_out, const void* w, const void* prepacked, float* y,
                          int M, int N, int K, float eps, void* scratch, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const auto act = make_verify_act_layout(scratch, M, K);
    const unsigned qgrid = static_cast<unsigned>(M);
    if (residual) {
        if (norm_w)
            k_quantize_mxfp4_act2<true, true><<<qgrid, 32, 0, stream>>>(
                x, residual, norm_w, res_out, eps, act, M, K);
        else
            k_quantize_mxfp4_act2<true, false><<<qgrid, 32, 0, stream>>>(
                x, residual, nullptr, res_out, eps, act, M, K);
    } else if (norm_w) {
        k_quantize_mxfp4_act2<false, true><<<qgrid, 32, 0, stream>>>(
            x, nullptr, norm_w, nullptr, eps, act, M, K);
    } else {
        k_quantize_mxfp4_act2<false, false><<<qgrid, 32, 0, stream>>>(
            x, nullptr, nullptr, nullptr, eps, act, M, K);
    }

    const dim3 grid(static_cast<unsigned>((N + 15) / 16));
    if (prepacked) {
        const size_t nb = static_cast<size_t>(N) * static_cast<size_t>(panel_groups(K));
        const auto b = panels(const_cast<void*>(prepacked), nb);
        k_mxfp4_sm120_verify_tc<true, 2, 4><<<grid, 128, 0, stream>>>(
            act.hi, act.lo, b, nullptr, y, M, N, K);
    } else {
        k_mxfp4_sm120_verify_tc<false, 2, 4><<<grid, 128, 0, stream>>>(
            act.hi, act.lo, {}, static_cast<const uint8_t*>(w), y, M, N, K);
    }
}

}  // namespace fusionrt::cuda_ops::mxfp4_sm120
