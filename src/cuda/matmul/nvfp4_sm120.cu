#include "nvfp4_quantize.cuh"
#include "nvfp4_sm120.cuh"
#include "nvfp4_verify_tc.cuh"
#include "moe_window_mmq.h"

#include <cmath>
#include <stdexcept>

namespace fusionrt::cuda_ops {

void launch_sm120_nvfp4_quantize(const void* x, DType dtype, float global, const float* dynamic_scale,
                               uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                               cudaStream_t stream) {
    launch_quantize_kernel(x, dtype, global, dynamic_scale, qdata, scales, rows, cols, packed_stride,
                           scale_layout(rows, cols), stream);
}

namespace nvfp4_sm120 {
namespace {

constexpr int kBlockElems = 64;
constexpr int kSubElems = 16;
constexpr int kDefaultKBlocks = 2;
constexpr int kWideKBlocks = kWideK / kBlockElems;
constexpr int kWN = 4;

struct Nvfp4Act2 {
    uint32_t* hi_words;
    uint32_t* hi_scales;
    uint32_t* lo_words;
    uint32_t* lo_scales;
    float* globals;
};

__host__ __device__ size_t align256(size_t v) {
    return (v + size_t{255}) & ~size_t{255};
}

Nvfp4Act2 make_act_layout(void* buf, int rows, int K) {
    const size_t groups = static_cast<size_t>(K / kBlockElems);
    const size_t r = static_cast<size_t>(rows);
    const size_t words_bytes = align256(r * groups * 8 * sizeof(uint32_t));
    const size_t scales_bytes = align256(r * groups * sizeof(uint32_t));
    auto* base = static_cast<uint8_t*>(buf);
    Nvfp4Act2 out{};
    out.hi_words = reinterpret_cast<uint32_t*>(base);
    out.lo_words = reinterpret_cast<uint32_t*>(base + words_bytes);
    out.hi_scales = reinterpret_cast<uint32_t*>(base + 2 * words_bytes);
    out.lo_scales = reinterpret_cast<uint32_t*>(base + 2 * words_bytes + scales_bytes);
    out.globals = reinterpret_cast<float*>(base + 2 * words_bytes + 2 * scales_bytes);
    return out;
}

__device__ __forceinline__ float fp4_val_f32(unsigned nib) {
    const unsigned m = nib & 7u;
    const float mag = (m < 2u)
        ? (0.5f * static_cast<float>(m))
        : (((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u)));
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    const uint8_t u = static_cast<uint8_t>(s) & 0x7fu;
    return u == 0x7fu ? 0x7eu : u;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t u) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u), __NV_E4M3)));
}

__device__ __forceinline__ unsigned clean_ue4m3_x4(unsigned v) {
    v &= 0x7f7f7f7fu;
    const unsigned mask7f = ((v + 0x01010101u) & 0x80808080u) >> 7;
    return v & ~(mask7f * 0x7fu);
}

__device__ __forceinline__ float silu_fn(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_fn(float x) {
    return (0.5f * x) * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

template <bool HasSwiglu, bool Geglu, bool HasNorm, int Terms = 2, bool HasRes = false>
__global__ void k_quantize_nvfp4_act2(const float* src, const float* __restrict__ norm_w,
                                      float eps, Nvfp4Act2 dst, int rows, int K,
                                      const float* residual = nullptr,
                                      float* res_out = nullptr) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;

    const int groups = K / kBlockElems;
    const int nb = K / kSubElems;
    float sum_sq = 0.0f;
    float row_amax = 0.0f;

    if constexpr (HasSwiglu) {
        const float* g_row = src + static_cast<int64_t>(row) * 2 * K;
        const float* u_row = g_row + K;
        for (int i = lane; i < K / 4; i += 32) {
            const float4 gv = __ldg(reinterpret_cast<const float4*>(g_row) + i);
            const float4 uv = __ldg(reinterpret_cast<const float4*>(u_row) + i);
            const float a0 = (Geglu ? gelu_tanh_fn(gv.x) : silu_fn(gv.x)) * uv.x;
            const float a1 = (Geglu ? gelu_tanh_fn(gv.y) : silu_fn(gv.y)) * uv.y;
            const float a2 = (Geglu ? gelu_tanh_fn(gv.z) : silu_fn(gv.z)) * uv.z;
            const float a3 = (Geglu ? gelu_tanh_fn(gv.w) : silu_fn(gv.w)) * uv.w;
            row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        }
    } else {
        const float* x_row = src + static_cast<int64_t>(row) * K;
        const float* r_row = HasRes ? (residual + static_cast<int64_t>(row) * K) : nullptr;
        float* ro_row = (HasRes && res_out) ? (res_out + static_cast<int64_t>(row) * K) : nullptr;
        for (int i = lane; i < K / 4; i += 32) {
            float4 xv = HasRes ? reinterpret_cast<const float4*>(x_row)[i]
                               : __ldg(reinterpret_cast<const float4*>(x_row) + i);
            if constexpr (HasRes) {
                const float4 rv = reinterpret_cast<const float4*>(r_row)[i];
                xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
                if (ro_row) reinterpret_cast<float4*>(ro_row)[i] = xv;
            }
            if constexpr (HasNorm) {
                const float4 nw = __ldg(reinterpret_cast<const float4*>(norm_w) + i);
                sum_sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(xv.x * nw.x), fabsf(xv.y * nw.y)),
                                                 fmaxf(fabsf(xv.z * nw.z), fabsf(xv.w * nw.w))));
            } else {
                row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)),
                                                 fmaxf(fabsf(xv.z), fabsf(xv.w))));
            }
        }
        if constexpr (HasRes) {
            if (ro_row) __syncwarp();
        }
    }

    float inv_rms = 1.0f;
    if constexpr (HasNorm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        inv_rms = rsqrtf(sum_sq / static_cast<float>(K) + eps);
    }
    row_amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(row_amax))) * inv_rms;

    const float g_a = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 256.0f))) : 0.0f;
    const float raw_inv_ga = (g_a > 0.0f) ? (1.0f / g_a) : 0.0f;
    const float inv_ga = isfinite(raw_inv_ga) ? raw_inv_ga : 0.0f;
    if (lane == 0) dst.globals[row] = g_a;

    uint32_t* row_hw = dst.hi_words + static_cast<int64_t>(row) * groups * 8;
    uint32_t* row_lw = dst.lo_words + static_cast<int64_t>(row) * groups * 8;
    uint32_t* row_hs = dst.hi_scales + static_cast<int64_t>(row) * groups;
    uint32_t* row_ls = dst.lo_scales + static_cast<int64_t>(row) * groups;

    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float bm = 0.0f;
        const int base4 = b * 4;
        if constexpr (HasSwiglu) {
            const float* g_row = src + static_cast<int64_t>(row) * 2 * K;
            const float* u_row = g_row + K;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 gv = __ldg(reinterpret_cast<const float4*>(g_row) + base4 + q);
                const float4 uv = __ldg(reinterpret_cast<const float4*>(u_row) + base4 + q);
                const float a0 = (Geglu ? gelu_tanh_fn(gv.x) : silu_fn(gv.x)) * uv.x;
                const float a1 = (Geglu ? gelu_tanh_fn(gv.y) : silu_fn(gv.y)) * uv.y;
                const float a2 = (Geglu ? gelu_tanh_fn(gv.z) : silu_fn(gv.z)) * uv.z;
                const float a3 = (Geglu ? gelu_tanh_fn(gv.w) : silu_fn(gv.w)) * uv.w;
                v[4 * q + 0] = a0; v[4 * q + 1] = a1; v[4 * q + 2] = a2; v[4 * q + 3] = a3;
                bm = fmaxf(bm, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
            }
        } else {
            const float* x_row = src + static_cast<int64_t>(row) * K;
            const float* r_row = HasRes ? (residual + static_cast<int64_t>(row) * K) : nullptr;
            const float* ro_row = (HasRes && res_out) ? (res_out + static_cast<int64_t>(row) * K) : nullptr;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 xv;
                if constexpr (HasRes) {
                    if (ro_row) {
                        // Read back from res_out via coherent L1 load (handles res_out == x or res_out == residual).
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
                bm = fmaxf(bm, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
            }
        }

        const uint8_t s1 = f32_to_ue4m3(bm * inv_ga * (1.0f / 6.0f));
        const float d1 = ue4m3_to_f32(s1) * g_a;
        const float raw_inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        const float inv1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;

        uint32_t w1_0 = 0, w1_1 = 0;
        float rm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x0 = v[2 * j], x1 = v[2 * j + 1];
            const __nv_fp4x2_e2m1 pair(make_float2(x0 * inv1, x1 * inv1));
            const unsigned raw = static_cast<unsigned>(pair.__x);
            if (j < 4) w1_0 |= raw << (8 * j);
            else w1_1 |= raw << (8 * (j - 4));
            if constexpr (Terms > 1) {
                const float r0 = x0 - d1 * fp4_val_f32(raw & 15u);
                const float r1 = x1 - d1 * fp4_val_f32((raw >> 4) & 15u);
                v[2 * j] = r0;
                v[2 * j + 1] = r1;
                rm = fmaxf(rm, fmaxf(fabsf(r0), fabsf(r1)));
            }
        }

        reinterpret_cast<uint2*>(row_hw + b * 2)[0] = make_uint2(w1_0, w1_1);
        const unsigned sh1 = static_cast<unsigned>(s1) << (8 * (lane & 3));
        const unsigned group_mask = 0xfu << (lane & ~3);
        const unsigned pair1 = sh1 | __shfl_xor_sync(group_mask, sh1, 1);
        const unsigned p1 = pair1 | __shfl_xor_sync(group_mask, pair1, 2);
        if ((lane & 3) == 0) row_hs[b >> 2] = p1;

        if constexpr (Terms > 1) {
            const uint8_t s2 = f32_to_ue4m3(rm * inv_ga * (1.0f / 6.0f));
            const float d2 = ue4m3_to_f32(s2) * g_a;
            const float raw_inv2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
            const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;

            uint32_t w2_0 = 0, w2_1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __nv_fp4x2_e2m1 pair(make_float2(v[2 * j] * inv2, v[2 * j + 1] * inv2));
                const unsigned raw = static_cast<unsigned>(pair.__x);
                if (j < 4) w2_0 |= raw << (8 * j);
                else w2_1 |= raw << (8 * (j - 4));
            }
            reinterpret_cast<uint2*>(row_lw + b * 2)[0] = make_uint2(w2_0, w2_1);

            const unsigned sh2 = static_cast<unsigned>(s2) << (8 * (lane & 3));
            const unsigned pair2 = sh2 | __shfl_xor_sync(group_mask, sh2, 1);
            const unsigned p2 = pair2 | __shfl_xor_sync(group_mask, pair2, 2);
            if ((lane & 3) == 0) row_ls[b >> 2] = p2;
        }
    }
}

__device__ __forceinline__ unsigned compact_nibbles(unsigned word) {
    const unsigned lo = word & 0x0f0f0f0fu;
    const unsigned pairs = (lo | (lo >> 4)) & 0x00ff00ffu;
    return (pairs | (pairs >> 8)) & 0xffffu;
}

__device__ __forceinline__ uint4 load_a_frag(const unsigned* p) {
    uint4 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    // The same shared address holds a different tile on the next K iteration.
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint2 load_b_frag(const unsigned* p) {
    uint2 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void mma_nvfp4(float4& c, uint4 a, uint2 b, unsigned sfa, unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
                   "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

template <int BM, int BN, int BK, int Terms = 2>
struct Nvfp4Smem {
    alignas(16) unsigned a_words[Terms][BM][BK * 8 + 4];
    unsigned a_scale[Terms][BK][BM];
    alignas(16) unsigned b_words[BN][BK * 8 + 4];
    unsigned b_scale[BK][BN];
    float b_global[BK][BN];
    int32_t in_rows[BM];
    int32_t out_rows[BM];
    float act_g[BM];
};

struct RegABlock {
    uint4 w0, w1;
    unsigned sc;
};

struct RegBBlock {
    uint4 w0, w1;
    unsigned sc;
    float wg;
};

__device__ __forceinline__ RegABlock load_a_global(const Nvfp4Act2& act, int term, int row, int kb, int groups, bool valid) {
    RegABlock out{};
    if (!valid || row < 0) return out;
    const uint32_t* wsrc = (term == 0 ? act.hi_words : act.lo_words) + (static_cast<int64_t>(row) * groups + kb) * 8;
    const uint32_t* ssrc = (term == 0 ? act.hi_scales : act.lo_scales) + (static_cast<int64_t>(row) * groups + kb);
    out.w0 = __ldg(reinterpret_cast<const uint4*>(wsrc));
    out.w1 = __ldg(reinterpret_cast<const uint4*>(wsrc) + 1);
    out.sc = clean_ue4m3_x4(__ldg(ssrc));
    return out;
}

template <bool Scaled, bool PackPairs>
__device__ __forceinline__ RegBBlock load_b_global(const uint8_t* w_base, int n_local, int n_valid, int kb, int groups, bool k_valid,
                                                    const unsigned* modelopt_scales = nullptr) {
    RegBBlock out{};
    if (!k_valid || n_local >= n_valid) return out;
    if constexpr (!Scaled) {
        if (modelopt_scales) {
            // One unmodified ModelOpt projection: 32-byte code vectors
            // followed by uint32 scale groups. Same fragment as unpacking.
            const int64_t b = static_cast<int64_t>(n_local) * groups + kb;
            const auto* q = reinterpret_cast<const uint4*>(w_base) + b * 2;
            out.w0 = __ldg(q);
            out.w1 = __ldg(q + 1);
            out.sc = clean_ue4m3_x4(__ldg(modelopt_scales + b));
            out.wg = 1.0f;
            return out;
        }
    }
    constexpr size_t blk_bytes = Scaled ? 40 : 36;
    const uint8_t* blk = w_base + (static_cast<int64_t>(n_local) * groups + kb) * blk_bytes;
    out.sc = clean_ue4m3_x4(__ldg(reinterpret_cast<const unsigned*>(blk)));
    unsigned mw[8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned a = __ldg(reinterpret_cast<const unsigned*>(blk + 4 + g * 8));
        const unsigned b = __ldg(reinterpret_cast<const unsigned*>(blk + 8 + g * 8));
        if constexpr (PackPairs) {
            // Gather even/odd nibbles from byte pairs before concatenating.
            constexpr unsigned pick = 0x00f000f0u;
            const auto al = (a & ~pick) | ((a >> 4) & pick);
            const auto bl = (b & ~pick) | ((b >> 4) & pick);
            const auto ah = ((a >> 4) & ~pick) | ((a >> 8) & pick);
            const auto bh = ((b >> 4) & ~pick) | ((b >> 8) & pick);
            mw[2 * g] = __byte_perm(al, bl, 0x6420);
            mw[2 * g + 1] = __byte_perm(ah, bh, 0x6420);
        } else {
            mw[2 * g] = compact_nibbles(a) | (compact_nibbles(b) << 16);
            mw[2 * g + 1] = compact_nibbles(a >> 4) | (compact_nibbles(b >> 4) << 16);
        }
    }
    out.w0 = make_uint4(mw[0], mw[1], mw[2], mw[3]);
    out.w1 = make_uint4(mw[4], mw[5], mw[6], mw[7]);
    out.wg = Scaled ? __ldg(reinterpret_cast<const float*>(blk + 36)) : 1.0f;
    return out;
}

template <int BM, int BN, bool Scaled, int BK, int Terms>
__device__ __forceinline__ void store_a_smem(Nvfp4Smem<BM, BN, BK, Terms>& sm, const RegABlock& r, int term, int m, int part) {
    unsigned* dst = sm.a_words[term][m] + part * 8;
    reinterpret_cast<uint4*>(dst)[0] = r.w0;
    reinterpret_cast<uint4*>(dst)[1] = r.w1;
    sm.a_scale[term][part][m] = r.sc;
}

template <int BM, int BN, bool Scaled, int BK, int Terms>
__device__ __forceinline__ void store_b_smem(Nvfp4Smem<BM, BN, BK, Terms>& sm, const RegBBlock& r, int n, int part) {
    unsigned* dst = sm.b_words[n] + part * 8;
    reinterpret_cast<uint4*>(dst)[0] = r.w0;
    reinterpret_cast<uint4*>(dst)[1] = r.w1;
    sm.b_scale[part][n] = r.sc;
    if constexpr (Scaled) sm.b_global[part][n] = r.wg;
}

// Exactly one warp per 512-wide row: retain all sixteen values while reducing the row maximum.
__global__ void k_quantize_swiglu(const float* src, Nvfp4Act2 dst, int rows) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    float v[16];
    float bm = 0.0f;
    const auto* values = reinterpret_cast<const float4*>(src) + row * 128 + lane * 4;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 a = __ldg(values + q);
        v[4*q] = a.x; v[4*q+1] = a.y; v[4*q+2] = a.z; v[4*q+3] = a.w;
        bm = fmaxf(bm, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    const float row_amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(bm)));
    const float g_a = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 256.0f))) : 0.0f;
    const float raw_inv_ga = (g_a > 0.0f) ? (1.0f / g_a) : 0.0f;
    const float inv_ga = isfinite(raw_inv_ga) ? raw_inv_ga : 0.0f;
    if (lane == 0) dst.globals[row] = g_a;
    auto* row_hw = dst.hi_words + row * 64;
    auto* row_hs = dst.hi_scales + row * 8;
    const int b = lane;
        const uint8_t s1 = f32_to_ue4m3(bm * inv_ga * (1.0f / 6.0f));
        const float d1 = ue4m3_to_f32(s1) * g_a;
        const float raw_inv1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
        const float inv1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;

        uint32_t w1_0 = 0, w1_1 = 0;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x0 = v[2 * j], x1 = v[2 * j + 1];
            const __nv_fp4x2_e2m1 pair(make_float2(x0 * inv1, x1 * inv1));
            const unsigned raw = static_cast<unsigned>(pair.__x);
            if (j < 4) w1_0 |= raw << (8 * j);
            else w1_1 |= raw << (8 * (j - 4));
        }
        reinterpret_cast<uint2*>(row_hw + b * 2)[0] = make_uint2(w1_0, w1_1);
        const unsigned sh1 = static_cast<unsigned>(s1) << (8 * (lane & 3));
        const unsigned group_mask = 0xfu << (lane & ~3);
        const unsigned pair1 = sh1 | __shfl_xor_sync(group_mask, sh1, 1);
        const unsigned p1 = pair1 | __shfl_xor_sync(group_mask, pair1, 2);
        if ((lane & 3) == 0) row_hs[b >> 2] = p1;

}

template <int BM, int BN, int WM, int Threads, bool Scaled, bool Grouped, int BK = kDefaultKBlocks, int Terms = 2, bool Paired = false>
__global__ __maxnreg__(128) void k_nvfp4_sm120_gemm(
    Nvfp4Act2 act, const uint8_t* __restrict__ w, float* __restrict__ y,
    int M, int N, int K,
    const MoeExpertTile* __restrict__ tiles, const int* __restrict__ tile_count,
    const int32_t* __restrict__ order, int input_divisor, int output_stride, int expert_rows,
    GroupedProjection projection = {}, const uint8_t* up = nullptr, GroupedProjection u = {}) {
    static_assert(!Paired || (Grouped && BM == 64 && BN == 128 && WM == 2 && !Scaled && BK == 4 && Terms == 1));
    __shared__ float up_g[Paired ? BM : 1];
    const uint8_t* up_tile = nullptr;
    const unsigned* up_scales = nullptr;
    __shared__ Nvfp4Smem<BM, BN, BK, Terms> sm;
    const int tid = threadIdx.x;
    const int groups = K / kBlockElems;
    constexpr size_t blk_bytes = Scaled ? 40 : 36;

    int tile_m_count = 0;
    int n0 = 0;
    int64_t m_stride_y = N;
    const uint8_t* w_tile = w;
    const unsigned* modelopt_scales = nullptr;

    if constexpr (Grouped) {
        const int task = blockIdx.y;
        if (task >= *tile_count) return;
        const MoeExpertTile tile = tiles[task];
        tile_m_count = tile.count;
        n0 = blockIdx.x * (Paired ? BN / 2 : BN);
        m_stride_y = output_stride;
        const int location = projection.locations ? projection.locations[tile.slot] : tile.slot;
        const auto* bank = location < 0 ? static_cast<const uint8_t*>(projection.streamed) : w;
        const int slot = location < 0 ? ~location : location;
        w_tile = bank + (static_cast<int64_t>(slot) * expert_rows + projection.first_column + n0) * groups * blk_bytes;
        if constexpr (!Scaled) {
            if (location < 0 && projection.streamed_layout == MappedWeightLayout::ModelOptNvfp4) {
                const int64_t plane_blocks = static_cast<int64_t>(expert_rows) * groups;
                const int64_t offset = static_cast<int64_t>(projection.first_column + n0) * groups;
                const auto* base = bank + slot * plane_blocks * blk_bytes;
                w_tile = base + offset * 32;
                modelopt_scales = reinterpret_cast<const unsigned*>(base + plane_blocks * 32) + offset;
            }
        }
        if constexpr (Paired) {
            const auto* up_bank = location < 0 ? static_cast<const uint8_t*>(u.streamed) : up;
            const auto* base = up_bank + static_cast<int64_t>(slot) * expert_rows * groups * blk_bytes;
            if (modelopt_scales) {
                up_tile = base + n0 * groups * 32;
                up_scales = reinterpret_cast<const unsigned*>(base + expert_rows * groups * 32) + n0 * groups;
            } else {
                up_tile = base + n0 * groups * blk_bytes;
            }
        }
        const int32_t* tile_order = order + tile.first;
        if (tid < BM) {
            if (tid < tile_m_count) {
                const int32_t route = tile_order[tid];
                const int32_t in_r = route / input_divisor;
                sm.in_rows[tid] = in_r;
                sm.out_rows[tid] = route;
                sm.act_g[tid] = __ldg(&act.globals[in_r]);
                if constexpr (Paired) {
                    up_g[tid] = sm.act_g[tid];
                    if (u.scales) up_g[tid] *= __ldg(u.scales + u.expert_ids[route]);
                }
                if (projection.scales) sm.act_g[tid] *= __ldg(projection.scales + projection.expert_ids[route]);
                if (projection.route_weights) sm.act_g[tid] *= __ldg(projection.route_weights + route);
            } else {
                sm.in_rows[tid] = -1;
                sm.out_rows[tid] = -1;
                sm.act_g[tid] = 0.0f;
            }
        }
    } else {
        const int m0 = blockIdx.y * BM;
        n0 = blockIdx.x * BN;
        tile_m_count = min(BM, M - m0);
        if (tile_m_count <= 0 || n0 >= N) return;
        w_tile = w + static_cast<int64_t>(n0) * groups * blk_bytes;
        if (tid < BM) {
            if (tid < tile_m_count) {
                const int gm = m0 + tid;
                sm.in_rows[tid] = gm;
                sm.out_rows[tid] = gm;
                sm.act_g[tid] = __ldg(&act.globals[gm]);
            } else {
                sm.in_rows[tid] = -1;
                sm.out_rows[tid] = -1;
                sm.act_g[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    const int n_valid = min(BN, N - n0);
    constexpr int ATotal = Terms * BM * BK;
    constexpr int BTotal = BN * BK;
    constexpr int ASteps = (ATotal + Threads - 1) / Threads;
    constexpr int BSteps = (BTotal + Threads - 1) / Threads;

    // Prologue: load k = 0 into SMEM.
    #pragma unroll
    for (int s = 0; s < ASteps; ++s) {
        const int idx = tid + s * Threads;
        if (idx < ATotal) {
            const int part = idx % BK;
            const int tmp = idx / BK;
            const int m = tmp % BM;
            const int term = tmp / BM;
            const auto r = load_a_global(act, term, sm.in_rows[m], part, groups, part < groups);
            store_a_smem<BM, BN, Scaled>(sm, r, term, m, part);
        }
    }
    #pragma unroll
    for (int s = 0; s < BSteps; ++s) {
        const int idx = tid + s * Threads;
        if (idx < BTotal) {
            const int part = idx % BK;
            const int n = idx / BK;
            const auto r = (Paired && n >= 64)
                    ? load_b_global<false, true>(up_tile, n - 64, 64, part, groups, true, up_scales)
                    : load_b_global<Scaled, BK == kWideKBlocks>(w_tile, n, n_valid, part, groups, part < groups, modelopt_scales);
            store_b_smem<BM, BN, Scaled>(sm, r, n, part);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    // In the wide grouped tile, distribute the first 32 rows over all
    // warps before assigning each warp another 16. No second B load.
    constexpr bool paired = Grouped && WM == 2;
    static_assert(!paired || (BM == 64 && !Scaled && Terms == 1 && BK == kWideKBlocks));
    constexpr int m_step = paired ? BM / WM : 16;
    const int wm = (warp / (BN / (kWN * 8))) * (paired ? 16 : WM * 16);
    const int wn = (warp % (BN / (kWN * 8))) * (kWN * 8);
    const int group = lane >> 2;
    const int word = lane & 3;

    float4 c[WM][kWN]{};

    for (int k = 0; k < groups; k += BK) {
        const int nk = k + BK;
        const bool has_next = nk < groups;
        RegABlock reg_a[ASteps > 0 ? ASteps : 1];
        RegBBlock reg_b[BSteps > 0 ? BSteps : 1];
        if (has_next) {
            #pragma unroll
            for (int s = 0; s < ASteps; ++s) {
                const int idx = tid + s * Threads;
                if (idx < ATotal) {
                    const int part = idx % BK;
                    const int tmp = idx / BK;
                    const int m = tmp % BM;
                    const int term = tmp / BM;
                    reg_a[s] = load_a_global(act, term, sm.in_rows[m], nk + part, groups, nk + part < groups);
                }
            }
            #pragma unroll
            for (int s = 0; s < BSteps; ++s) {
                const int idx = tid + s * Threads;
                if (idx < BTotal) {
                    const int part = idx % BK;
                    const int n = idx / BK;
                    reg_b[s] = (Paired && n >= 64)
                    ? load_b_global<false, true>(up_tile, n - 64, 64, nk + part, groups, true, up_scales)
                    : load_b_global<Scaled, BK == kWideKBlocks>(w_tile, n, n_valid, nk + part, groups, nk + part < groups, modelopt_scales);
                }
            }
        }

        #pragma unroll
        for (int part = 0; part < BK; ++part) {
            if constexpr (paired) {
                if (wm >= tile_m_count) continue; // warp-uniform, both CTA barriers remain outside
            }
            uint2 bv[kWN];
            unsigned bs[kWN];
            #pragma unroll
            for (int ni = 0; ni < kWN; ++ni) {
                const int n = Paired ? (wn / 2 + (ni & 1) * 8 + (ni / 2) * 64) : wn + ni * 8;
                bv[ni] = load_b_frag(sm.b_words[n + (lane & 7)] + part * 8 + ((lane >> 3) & 1) * 4);
                bs[ni] = sm.b_scale[part][n + group];
            }
            if constexpr (Scaled) {
                float4 p[WM][kWN]{};
                #pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        const int m = wm + mi * 16;
                        const uint4 av = load_a_frag(sm.a_words[term][m + (lane & 15)] + part * 8 + (lane >> 4) * 4);
                        const unsigned as = sm.a_scale[term][part][m + group + (lane & 1) * 8];
                        #pragma unroll
                        for (int ni = 0; ni < kWN; ++ni) {
                            mma_nvfp4(p[mi][ni], av, bv[ni], as, bs[ni]);
                        }
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < kWN; ++ni) {
                    const int n = wn + ni * 8 + 2 * word;
                    const float wg0 = sm.b_global[part][n];
                    const float wg1 = sm.b_global[part][n + 1];
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        c[mi][ni].x = fmaf(p[mi][ni].x, wg0, c[mi][ni].x);
                        c[mi][ni].y = fmaf(p[mi][ni].y, wg1, c[mi][ni].y);
                        c[mi][ni].z = fmaf(p[mi][ni].z, wg0, c[mi][ni].z);
                        c[mi][ni].w = fmaf(p[mi][ni].w, wg1, c[mi][ni].w);
                    }
                }
            } else {
                #pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        const int m = wm + mi * m_step;
                        if constexpr (paired) {
                            if (m >= tile_m_count) continue;
                        }
                        const uint4 av = load_a_frag(sm.a_words[term][m + (lane & 15)] + part * 8 + (lane >> 4) * 4);
                        const unsigned as = sm.a_scale[term][part][m + group + (lane & 1) * 8];
                        #pragma unroll
                        for (int ni = 0; ni < kWN; ++ni) {
                            mma_nvfp4(c[mi][ni], av, bv[ni], as, bs[ni]);
                        }
                    }
                }
            }
        }

        if (has_next) {
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < ASteps; ++s) {
                const int idx = tid + s * Threads;
                if (idx < ATotal) {
                    const int part = idx % BK;
                    const int tmp = idx / BK;
                    const int m = tmp % BM;
                    const int term = tmp / BM;
                    store_a_smem<BM, BN, Scaled>(sm, reg_a[s], term, m, part);
                }
            }
            #pragma unroll
            for (int s = 0; s < BSteps; ++s) {
                const int idx = tid + s * Threads;
                if (idx < BTotal) {
                    const int part = idx % BK;
                    const int n = idx / BK;
                    store_b_smem<BM, BN, Scaled>(sm, reg_b[s], n, part);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const int r0 = wm + m_step * mi + group;
        const int r1 = r0 + 8;
        const int32_t out0 = sm.out_rows[r0];
        const int32_t out1 = sm.out_rows[r1];
        const float ag0 = sm.act_g[r0];
        const float ag1 = sm.act_g[r1];
        if constexpr (Paired) {
            // Four original 8-column MMA accumulators per warp: two gate and two corresponding up.
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = n0 + wn / 2 + 8 * ni + 2 * word;
                const float4 g = c[mi][ni], v = c[mi][ni + 2];
                if (out0 >= 0) {
                    const float au = up_g[r0];
                    *reinterpret_cast<float2*>(y + static_cast<int64_t>(out0) * m_stride_y + col) =
                        make_float2(silu_fn(g.x * ag0) * (v.x * au), silu_fn(g.y * ag0) * (v.y * au));
                }
                if (out1 >= 0) {
                    const float au = up_g[r1];
                    *reinterpret_cast<float2*>(y + static_cast<int64_t>(out1) * m_stride_y + col) =
                        make_float2(silu_fn(g.z * ag1) * (v.z * au), silu_fn(g.w * ag1) * (v.w * au));
                }
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < kWN; ++ni) {
                const int n_rel = wn + 8 * ni + 2 * word;
                const int col = n0 + n_rel;
                const float4 v = c[mi][ni];
                if (out0 >= 0) {
                    float* yp0 = y + static_cast<int64_t>(out0) * m_stride_y + col;
                    if (col + 1 < N) {
                        if (reinterpret_cast<uintptr_t>(yp0) % alignof(float2) == 0)
                            *reinterpret_cast<float2*>(yp0) = make_float2(v.x * ag0, v.y * ag0);
                        else { yp0[0] = v.x * ag0; yp0[1] = v.y * ag0; }
                    } else if (col < N) {
                        yp0[0] = v.x * ag0;
                    }
                }
                if (out1 >= 0) {
                    float* yp1 = y + static_cast<int64_t>(out1) * m_stride_y + col;
                    if (col + 1 < N) {
                        if (reinterpret_cast<uintptr_t>(yp1) % alignof(float2) == 0)
                            *reinterpret_cast<float2*>(yp1) = make_float2(v.z * ag1, v.w * ag1);
                        else { yp1[0] = v.z * ag1; yp1[1] = v.w * ag1; }
                    } else if (col < N) {
                        yp1[0] = v.z * ag1;
                    }
                }
            }
        }
    }
}

// Narrow-batch (M = 2..8) SM120 NVFP4 / NVFP4_SCALED Tensor Core verify kernel.
// Transposed m16n8k64 orientation: operand A holds 16 output weight rows (n0..n0+15)
// and operand B holds M <= 8 activation rows, eliminating M-dimension padding waste,
// SMEM weight round-trips, and K-loop barriers while saturating all SMs (grid.x = ceil(N/16)).
template <bool Scaled, int Warps = 4>
__global__ void __launch_bounds__(Warps * 32)
k_nvfp4_sm120_verify_tc(Nvfp4Act2 act, const uint8_t* __restrict__ w, float* __restrict__ y,
                        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __shared__ float s_red[Warps][16][9];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int word = lane & 3;
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;

    const int groups = K / kBlockElems;
    constexpr size_t blk_bytes = Scaled ? 40 : 36;
    const int64_t row_stride = static_cast<int64_t>(groups) * blk_bytes;
    const bool valid_lo = (n0 + group) < N;
    const bool valid_hi = (n0 + group + 8) < N;
    const uint8_t* w_lo_row = valid_lo ? (w + static_cast<int64_t>(n0 + group) * row_stride) : nullptr;
    const uint8_t* w_hi_row = valid_hi ? (w + static_cast<int64_t>(n0 + group + 8) * row_stride) : nullptr;

    const int base_lane = group << 2;
    const int src_lo = base_lane + (word >> 1);
    const int src_hi = base_lane + 2 + (word >> 1);
    const bool active_m = group < M;
    const int64_t act_row_w = active_m ? static_cast<int64_t>(group) * groups * 8 : 0;
    const int64_t act_row_s = active_m ? static_cast<int64_t>(group) * groups : 0;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kb = wid; kb < groups; kb += Warps) {
        unsigned lo_even = 0u, lo_odd = 0u;
        unsigned hi_even = 0u, hi_odd = 0u;
        unsigned sfa = 0u;
        float wg_lo = 0.0f, wg_hi = 0.0f;

        if (valid_lo) {
            const uint8_t* blk = w_lo_row + static_cast<int64_t>(kb) * blk_bytes;
            const unsigned* qp = reinterpret_cast<const unsigned*>(blk + 4 + word * 8);
            const unsigned u0 = __ldg(qp);
            const unsigned u1 = __ldg(qp + 1);
            lo_even = compact_nibbles(u0) | (compact_nibbles(u1) << 16);
            lo_odd = compact_nibbles(u0 >> 4) | (compact_nibbles(u1 >> 4) << 16);
            if ((lane & 1) == 0) {
                sfa = clean_ue4m3_x4(__ldg(reinterpret_cast<const unsigned*>(blk)));
            }
            if constexpr (Scaled) {
                wg_lo = __ldg(reinterpret_cast<const float*>(blk + 36));
            }
        }
        if (valid_hi) {
            const uint8_t* blk = w_hi_row + static_cast<int64_t>(kb) * blk_bytes;
            const unsigned* qp = reinterpret_cast<const unsigned*>(blk + 4 + word * 8);
            const unsigned u0 = __ldg(qp);
            const unsigned u1 = __ldg(qp + 1);
            hi_even = compact_nibbles(u0) | (compact_nibbles(u1) << 16);
            hi_odd = compact_nibbles(u0 >> 4) | (compact_nibbles(u1 >> 4) << 16);
            if ((lane & 1) == 1) {
                sfa = clean_ue4m3_x4(__ldg(reinterpret_cast<const unsigned*>(blk)));
            }
            if constexpr (Scaled) {
                wg_hi = __ldg(reinterpret_cast<const float*>(blk + 36));
            }
        }

        uint4 av;
        {
            const unsigned e0 = __shfl_sync(0xffffffffu, lo_even, src_lo);
            const unsigned o0 = __shfl_sync(0xffffffffu, lo_odd, src_lo);
            const unsigned e1 = __shfl_sync(0xffffffffu, lo_even, src_hi);
            const unsigned o1 = __shfl_sync(0xffffffffu, lo_odd, src_hi);
            av.x = (word & 1) ? o0 : e0;
            av.z = (word & 1) ? o1 : e1;
        }
        {
            const unsigned e0 = __shfl_sync(0xffffffffu, hi_even, src_lo);
            const unsigned o0 = __shfl_sync(0xffffffffu, hi_odd, src_lo);
            const unsigned e1 = __shfl_sync(0xffffffffu, hi_even, src_hi);
            const unsigned o1 = __shfl_sync(0xffffffffu, hi_odd, src_hi);
            av.y = (word & 1) ? o0 : e0;
            av.w = (word & 1) ? o1 : e1;
        }

        uint2 bv0 = make_uint2(0u, 0u);
        uint2 bv1 = make_uint2(0u, 0u);
        unsigned sfb0 = 0u, sfb1 = 0u;
        if (active_m) {
            const int64_t woff = act_row_w + static_cast<int64_t>(kb) * 8;
            const int64_t soff = act_row_s + kb;
            bv0.x = __ldg(act.hi_words + woff + word);
            bv0.y = __ldg(act.hi_words + woff + 4 + word);
            sfb0 = clean_ue4m3_x4(__ldg(act.hi_scales + soff));
            bv1.x = __ldg(act.lo_words + woff + word);
            bv1.y = __ldg(act.lo_words + woff + 4 + word);
            sfb1 = clean_ue4m3_x4(__ldg(act.lo_scales + soff));
        }

        if constexpr (Scaled) {
            float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            mma_nvfp4(p, av, bv0, sfa, sfb0);
            mma_nvfp4(p, av, bv1, sfa, sfb1);
            acc.x = fmaf(p.x, wg_lo, acc.x);
            acc.y = fmaf(p.y, wg_lo, acc.y);
            acc.z = fmaf(p.z, wg_hi, acc.z);
            acc.w = fmaf(p.w, wg_hi, acc.w);
        } else {
            mma_nvfp4(acc, av, bv0, sfa, sfb0);
            mma_nvfp4(acc, av, bv1, sfa, sfb1);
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
        const float ag = __ldg(&act.globals[m]);
        y[static_cast<int64_t>(m) * N + n0 + r] = (sum01 + sum23) * ag;
    }
#else
    (void)act; (void)w; (void)y; (void)M; (void)N; (void)K;
#endif
}

}  // namespace

size_t act_bytes(int rows, int K) {
    if (rows <= 0 || K <= 0 || K % kBlockElems != 0) return 0;
    const size_t groups = static_cast<size_t>(K / kBlockElems);
    const size_t r = static_cast<size_t>(rows);
    const size_t words_bytes = align256(r * groups * 8 * sizeof(uint32_t));
    const size_t scales_bytes = align256(r * groups * sizeof(uint32_t));
    const size_t globals_bytes = align256(r * sizeof(float));
    return 2 * words_bytes + 2 * scales_bytes + globals_bytes;
}

void quantize_f32(const float* x, const float* norm_w, float eps, void* act_buf,
                  int rows, int K, cudaStream_t stream, bool single_term) {
    if (rows <= 0) return;
    if (K <= 0 || K % kBlockElems != 0)
        throw std::invalid_argument("nvfp4_sm120::quantize_f32 requires K divisible by 64");
    const auto dst = make_act_layout(act_buf, rows, K);
    const int warps = rows <= 8 ? 1 : 4;
    const int grid = (rows + warps - 1) / warps;
    if (single_term) {
        if (norm_w)
            k_quantize_nvfp4_act2<false, false, true, 1><<<grid, warps * 32, 0, stream>>>(x, norm_w, eps, dst, rows, K);
        else
            k_quantize_nvfp4_act2<false, false, false, 1><<<grid, warps * 32, 0, stream>>>(x, nullptr, eps, dst, rows, K);
        return;
    }
    if (norm_w)
        k_quantize_nvfp4_act2<false, false, true, 2><<<grid, warps * 32, 0, stream>>>(x, norm_w, eps, dst, rows, K);
    else
        k_quantize_nvfp4_act2<false, false, false, 2><<<grid, warps * 32, 0, stream>>>(x, nullptr, eps, dst, rows, K);
}

void quantize_add_rmsnorm_f32(const float* x, const float* residual, const float* norm_w,
                              float* res_out, float eps, void* act_buf,
                              int rows, int K, cudaStream_t stream) {
    if (rows <= 0) return;
    if (!residual) {
        quantize_f32(x, norm_w, eps, act_buf, rows, K, stream, false);
        return;
    }
    if (K <= 0 || K % kBlockElems != 0)
        throw std::invalid_argument("nvfp4_sm120::quantize_add_rmsnorm_f32 requires K divisible by 64");
    const auto dst = make_act_layout(act_buf, rows, K);
    const int warps = rows <= 8 ? 1 : 4;
    const int grid = (rows + warps - 1) / warps;
    if (norm_w)
        k_quantize_nvfp4_act2<false, false, true, 2, true><<<grid, warps * 32, 0, stream>>>(
            x, norm_w, eps, dst, rows, K, residual, res_out);
    else
        k_quantize_nvfp4_act2<false, false, false, 2, true><<<grid, warps * 32, 0, stream>>>(
            x, nullptr, eps, dst, rows, K, residual, res_out);
}

void gemm_verify_tc(const void* act_buf, const void* w, DType w_dtype, float* y,
                    int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const auto act = make_act_layout(const_cast<void*>(act_buf), M, K);
    const auto* wb = static_cast<const uint8_t*>(w);
    const dim3 grid(static_cast<unsigned>((N + 15) / 16));
    if (w_dtype == DType::NVFP4_SCALED)
        k_nvfp4_sm120_verify_tc<true, 4><<<grid, 128, 0, stream>>>(act, wb, y, M, N, K);
    else
        k_nvfp4_sm120_verify_tc<false, 4><<<grid, 128, 0, stream>>>(act, wb, y, M, N, K);
}

void swiglu_quantize_f32(const float* gate_up, void* act_buf, int rows, int inter,
                         bool geglu, cudaStream_t stream, bool single_term) {
    if (rows <= 0) return;
    if (inter <= 0 || inter % kBlockElems != 0)
        throw std::invalid_argument("nvfp4_sm120::swiglu_quantize_f32 requires inter divisible by 64");
    const auto dst = make_act_layout(act_buf, rows, inter);
    constexpr int warps = 4;
    const int grid = (rows + warps - 1) / warps;
    if (single_term) {
        if (geglu)
            k_quantize_nvfp4_act2<true, true, false, 1><<<grid, warps * 32, 0, stream>>>(gate_up, nullptr, 0.0f, dst, rows, inter);
        else
            k_quantize_nvfp4_act2<true, false, false, 1><<<grid, warps * 32, 0, stream>>>(gate_up, nullptr, 0.0f, dst, rows, inter);
        return;
    }
    if (geglu)
        k_quantize_nvfp4_act2<true, true, false, 2><<<grid, warps * 32, 0, stream>>>(gate_up, nullptr, 0.0f, dst, rows, inter);
    else
        k_quantize_nvfp4_act2<true, false, false, 2><<<grid, warps * 32, 0, stream>>>(gate_up, nullptr, 0.0f, dst, rows, inter);
}

void gemm_dense(const void* act_buf, const void* w, DType w_dtype, float* y,
                int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const auto act = make_act_layout(const_cast<void*>(act_buf), M, K);
    const auto* wb = static_cast<const uint8_t*>(w);
    const bool scaled = w_dtype == DType::NVFP4_SCALED;
    if (M >= 64) {
        const dim3 grid((N + 127) / 128, (M + 63) / 64);
        if (scaled)
            k_nvfp4_sm120_gemm<64, 128, 2, 256, true, false><<<grid, 256, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
        else
            k_nvfp4_sm120_gemm<64, 128, 2, 256, false, false><<<grid, 256, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
    } else if (M >= 32) {
        const dim3 grid((N + 127) / 128, (M + 31) / 32);
        if (scaled)
            k_nvfp4_sm120_gemm<32, 128, 1, 256, true, false><<<grid, 256, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
        else
            k_nvfp4_sm120_gemm<32, 128, 1, 256, false, false><<<grid, 256, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
    } else {
        const dim3 grid((N + 127) / 128, (M + 15) / 16);
        if (scaled)
            k_nvfp4_sm120_gemm<16, 128, 1, 128, true, false><<<grid, 128, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
        else
            k_nvfp4_sm120_gemm<16, 128, 1, 128, false, false><<<grid, 128, 0, stream>>>(
                act, wb, y, M, N, K, nullptr, nullptr, nullptr, 1, N, N);
    }
}

void quantize_swiglu(const float* x, void* dst, int rows, cudaStream_t stream) {
    k_quantize_swiglu<<<(rows + 3) / 4, 128, 0, stream>>>(x, make_act_layout(dst, rows, 512), rows);
}

void gemm_grouped_swiglu(const void* act_buf, int rows, const Tensor& gate, const Tensor& up, float* y,
                       const MoeExpertTile* tiles, const int* tile_count, const int32_t* order,
                       int capacity, GroupedProjection g, GroupedProjection u, cudaStream_t stream) {
    const auto act = make_act_layout(const_cast<void*>(act_buf), rows, 2048);
    const dim3 grid(8, capacity);
    k_nvfp4_sm120_gemm<64, 128, 2, 256, false, true, kWideKBlocks, 1, true><<<grid, 256, 0, stream>>>(
        act, gate.ptr<uint8_t>(), y, 0, 512, 2048, tiles, tile_count, order, 8, 512, 512, g, up.ptr<uint8_t>(), u);
}

void gemm_grouped_moe(const void* act_buf, int act_rows, const Tensor& w, float* y,
                      const MoeExpertTile* tiles, const int* tile_count, const int32_t* order,
                      int tile_rows, int tile_capacity, int N, int K,
                      int input_divisor, int output_stride, cudaStream_t stream,
                      GroupedProjection projection, bool single_term) {
    if (tile_capacity <= 0 || N <= 0 || act_rows <= 0) return;
    const int expert_rows = static_cast<int>(w.shape[1]);
    if (projection.first_column < 0 || projection.first_column > expert_rows - N)
        throw std::invalid_argument("Invalid NVFP4 expert column panel");
    const auto act = make_act_layout(const_cast<void*>(act_buf), act_rows, K);
    const auto* wb = w.ptr<uint8_t>();
    const bool scaled = w.dtype == DType::NVFP4_SCALED;
    const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>(tile_capacity));
    auto launch = [&]<int BM, int Threads, int KBlocks = kDefaultKBlocks, int Terms = 2>() {
        if (scaled)
            k_nvfp4_sm120_gemm<BM, 128, 1, Threads, true, true, kDefaultKBlocks, Terms><<<grid, Threads, 0, stream>>>(
                act, wb, y, 0, N, K, tiles, tile_count, order, input_divisor, output_stride, expert_rows, projection);
        else
            k_nvfp4_sm120_gemm<BM, 128, 1, Threads, false, true, KBlocks, Terms><<<grid, Threads, 0, stream>>>(
                act, wb, y, 0, N, K, tiles, tile_count, order, input_divisor, output_stride, expert_rows, projection);
    };
    if (tile_rows == 64) {
        if (!single_term || w.dtype != DType::NVFP4 || K % kWideK)
            throw std::invalid_argument("Invalid paired NVFP4 tile");
        k_nvfp4_sm120_gemm<64, 128, 2, 256, false, true, kWideKBlocks, 1><<<grid, 256, 0, stream>>>(
            act, wb, y, 0, N, K, tiles, tile_count, order, input_divisor, output_stride, expert_rows, projection);
        return;
    }
    if (single_term) {
        if (tile_rows != 32) {
            launch.template operator()<16, 128, kDefaultKBlocks, 1>();
        } else if (!scaled && K % (kBlockElems * kWideKBlocks) == 0) {
            launch.template operator()<32, 256, kWideKBlocks, 1>();
        } else {
            launch.template operator()<32, 256, kDefaultKBlocks, 1>();
        }
        return;
    }
    if (tile_rows != 32) {
        launch.template operator()<16, 128>();
    } else if (!scaled && K % (kBlockElems * kWideKBlocks) == 0) {
        // More K blocks per CTA barrier, with the same accumulation order.
        launch.template operator()<32, 256, kWideKBlocks>();
    } else {
        launch.template operator()<32, 256>();
    }
}

}  // namespace nvfp4_sm120
}  // namespace fusionrt::cuda_ops
