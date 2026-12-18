#pragma once

namespace {

// One warp transposes a 4-token x 32-channel tile. K pairs channels, V
// pairs tokens. A fragment keeps 8 4-bit codes and the scales in 8 bytes:
//   - K4V4:  2 x FP16 scales in uint2.y.
//   - NVFP4: 4 x FP8 E4M3 sub-block scales (lo/hi for token A, lo/hi for token B) in uint2.y.
// Expand it only in registers, in the original MMA operand order.
template <bool Nvfp4>
__global__ void qsa_pack_cells(CudaKvView cache, uint2* keys, uint2* values, int cell_begin) {
    const int b = cell_begin * 16 + blockIdx.x * 4 + threadIdx.x / 32;
    const int cell = b / 16, kvh = (b / 8) & 1, chunk = b & 7;
    const int l = threadIdx.x & 15;
    const bool is_value = (threadIdx.x & 16) != 0;
    const int token = 4 * cell + (is_value ? (l / 8) * 2 : l / 4);
    const int dim = 32 * chunk + (is_value ? (l & 7) : (l & 3) * 2);
    const int next = token + int(is_value), other = dim + int(!is_value);
    using CacheTag = std::conditional_t<Nvfp4, KvNvfp4, KvQ4>;
    const CacheTag* paged = nullptr;
    const auto* a = is_value ? kv_row<true>(paged, cache, token, kvh, 2, 256)
                             : kv_row<false>(paged, cache, token, kvh, 2, 256);
    const auto* c = is_value ? kv_row<true>(paged, cache, next, kvh, 2, 256) : a;
    const half d0 = is_value ? kv_scales<true, true>(cache, token, kvh, 256)[chunk]
                             : kv_scales<false, true>(cache, token, kvh, 256)[chunk];
    const half d1 = is_value ? kv_scales<true, true>(cache, next, kvh, 256)[chunk] : d0;
    unsigned bits = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Nvfp4) {
            const auto* ra = reinterpret_cast<const uint8_t*>(a);
            const auto* rc = reinterpret_cast<const uint8_t*>(c);
            const int da = dim + 8 * j;
            const int dc = other + 8 * j;
            const unsigned na = (da & 1) ? static_cast<unsigned>(ra[da >> 1] >> 4)
                                         : static_cast<unsigned>(ra[da >> 1] & 0xfu);
            const unsigned nc = (dc & 1) ? static_cast<unsigned>(rc[dc >> 1] >> 4)
                                         : static_cast<unsigned>(rc[dc >> 1] & 0xfu);
            bits |= na << (4 * j);
            bits |= nc << (16 + 4 * j);
        } else {
            bits |= unsigned(kv_q4_nibble(reinterpret_cast<const uint8_t*>(a), dim + 8 * j) + 8) << (4 * j);
            bits |= unsigned(kv_q4_nibble(reinterpret_cast<const uint8_t*>(c), other + 8 * j) + 8) << (16 + 4 * j);
        }
    }
    const unsigned scale = unsigned(__half_as_ushort(d0)) | (unsigned(__half_as_ushort(d1)) << 16);
    (is_value ? values : keys)[static_cast<size_t>(b) * 16 + l] = make_uint2(bits, scale);
}

template <bool Nvfp4>
__device__ __forceinline__ uint4 expand_cell(uint2 x) {
    unsigned result[4];
    if constexpr (Nvfp4) {
        const half2 sc0 = half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(x.y), __NV_E4M3));
        const half2 sc1 = half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(x.y >> 16), __NV_E4M3));
        const half2 s_lo = __halves2half2(__low2half(sc0), __low2half(sc1));
        const half2 s_hi = __halves2half2(__high2half(sc0), __high2half(sc1));
        const unsigned u_lo = *reinterpret_cast<const unsigned*>(&s_lo);
        const unsigned u_hi = *reinterpret_cast<const unsigned*>(&s_hi);
        constexpr uint32_t kE2m1HiLo = 0x3E3C3800u;
        constexpr uint32_t kE2m1HiHi = 0x46444240u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned n0 = (x.x >> (j * 4)) & 0xfu;
            const unsigned n1 = (x.x >> (16 + j * 4)) & 0xfu;
            unsigned f16_pair;
        #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200)
            const unsigned byte = n0 | (n1 << 4);
            asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(f16_pair) : "r"(byte));
        #else
            const unsigned sel = ((n0 & 7u) << 4) | ((n1 & 7u) << 12);
            const unsigned signs = ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
            f16_pair = __byte_perm(kE2m1HiLo, kE2m1HiHi, sel) | signs;
        #endif
            const unsigned s = (j < 2) ? u_lo : u_hi;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result[j]) : "r"(f16_pair), "r"(s));
        }
        return make_uint4(result[0], result[1], result[2], result[3]);
    } else {
        // Each half-word holds four unsigned nibbles in output order.
        // FP16(1024 + nibble) - FP16(1032) is the exact signed integer.
        // The integer times the original half scale is rounded once to FP16.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned h = ((x.x >> (j * 4)) & 0x000f000fu) | 0x64006400u;
            unsigned d;
            asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(h), "r"(0x64086408u));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result[j]) : "r"(d), "r"(x.y));
        }
        return make_uint4(result[0], result[1], result[2], result[3]);
    }
}

// One CTA per query and KV head. K Q^T and V^T P^T use all 16x8 MMA slots.
// Only 32 scores per head and the resulting probabilities cross warps.
template <bool Nvfp4>
__global__ void __launch_bounds__(64)
qsa_cell_attention(const float* __restrict__ q, const uint2* __restrict__ k,
                   const uint2* __restrict__ v, const int32_t* __restrict__ ids,
                   float* __restrict__ out, int stride, int start, int blocks, float scale) {
    __shared__ float scores[32][9];
    __shared__ unsigned prob[8][16];
    __shared__ float keep[8], denom[8];
    const int m = blockIdx.x, kvh = blockIdx.y, pos = start + m;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = lane >> 2, pair = 2 * (lane & 3);
    const auto* rows = ids + static_cast<int64_t>(m) * blocks;
    const auto* qr = q + static_cast<int64_t>(m) * stride + (kvh * 8 + h) * 256 + pair;
    uint2 query[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        query[i] = make_uint2(qsa_prompt_pair(qr + i * 16), qsa_prompt_pair(qr + i * 16 + 8));
    float4 output[8] = {};
    float peak[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, mass[4] = {};
    for (int tile = 0; tile <= blocks / 8; ++tile) {
        const int token = qsa_prompt_token(rows, tile, lane, pos, blocks);
        const bool valid = token >= 0;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
        if (!mask) continue;
        const int cell = valid ? (token >> 2) * 2 + kvh : 0;
        const int first = warp * 16 + h;
        const int a = __shfl_sync(0xffffffffu, cell, first);
        const int b = __shfl_sync(0xffffffffu, cell, first + 8);
        const int offset = (h & 3) * 4 + (lane & 3);
        const auto* k0 = k + static_cast<size_t>(a) * 128 + offset;
        const auto* k1 = k + static_cast<size_t>(b) * 128 + offset;
        float4 score = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 l = expand_cell<Nvfp4>(k0[16 * i]), r = expand_cell<Nvfp4>(k1[16 * i]);
            attention_mma(score, make_uint4(l.x, r.x, l.y, r.y), query[2 * i]);
            attention_mma(score, make_uint4(l.z, r.z, l.w, r.w), query[2 * i + 1]);
        }
        scores[first][pair] = score.x;
        scores[first][pair + 1] = score.y;
        scores[first + 8][pair] = score.z;
        scores[first + 8][pair + 1] = score.w;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int head = 2 * j + warp;
            const float x = valid ? scores[lane][head] * scale : -1e30f;
            const float mx = attention_warp_max(x);
            const float old = peak[j], prev = mass[j];
            peak[j] = prev > 0.f ? fmaxf(old, mx) : mx;
            const float factor = prev > 0.f ? expf(old - peak[j]) : 1.f;
            const float e = valid ? expf(x - peak[j]) : 0.f;
            const float right = __shfl_xor_sync(0xffffffffu, e, 1);
            if (!(lane & 1)) {
                const half2 p = __floats2half2_rn(e, right);
                unsigned bits;
                std::memcpy(&bits, &p, sizeof(bits));
                prob[head][lane / 2] = bits;
            }
            const float total = __shfl_sync(0xffffffffu, warp_reduce_sum(e), 0);
            // Match the online normalization in the regular prompt kernel.
            // A rounded product here can change greedy ties several layers later.
            mass[j] = __fmaf_rn(prev, factor, total);
            if (!lane) {
                keep[head] = prev > 0.f ? factor : 0.f;
                denom[head] = mass[j];
            }
        }
        __syncthreads();
        const float f0 = keep[pair], f1 = keep[pair + 1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            output[i].x *= f0; output[i].y *= f1;
            output[i].z *= f0; output[i].w *= f1;
        }
        #pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const int index = t + pair;
            const int c = __shfl_sync(0xffffffffu, cell, index);
            const int d = __shfl_sync(0xffffffffu, cell, index + 8);
            const int vcol = warp * 64 + (pair & 2) * 4 + h;
            const auto* v0 = v + static_cast<size_t>(c) * 128 + vcol;
            const auto* v1 = v + static_cast<size_t>(d) * 128 + vcol;
            const auto p = make_uint2(prob[h][index / 2], prob[h][index / 2 + 4]);
            const unsigned lmask = ((mask >> index) & 1u) * 0xffffu | ((mask >> (index + 1)) & 1u) * 0xffff0000u;
            const unsigned rmask = ((mask >> (index + 8)) & 1u) * 0xffffu | ((mask >> (index + 9)) & 1u) * 0xffff0000u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 l = expand_cell<Nvfp4>(v0[16 * i]), r = expand_cell<Nvfp4>(v1[16 * i]);
                attention_mma(output[2 * i], make_uint4(l.x & lmask, l.y & lmask, r.x & rmask, r.y & rmask), p);
                attention_mma(output[2 * i + 1], make_uint4(l.z & lmask, l.w & lmask, r.z & rmask, r.w & rmask), p);
            }
        }
    }
    const float inv0 = denom[pair] > 0.f ? 1.f / denom[pair] : 0.f;
    const float inv1 = denom[pair+1] > 0.f ? 1.f / denom[pair+1] : 0.f;
    auto* dst = out + (static_cast<int64_t>(m) * 16 + kvh * 8 + pair) * 256 + warp * 128 + h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i * 16] = output[i].x * inv0;
        dst[i * 16 + 256] = output[i].y * inv1;
        dst[i * 16 + 8] = output[i].z * inv0;
        dst[i * 16 + 264] = output[i].w * inv1;
    }
}

// Each warp owns all eight grouped-query heads. Its four scores per head
// already sit at the first two levels of the existing reduction tree.
template<int Warps, bool Nvfp4>
__global__ void __launch_bounds__(Warps * 32)
qsa_register_attention(const float* __restrict__ q, const uint2* __restrict__ k,
                       const uint2* __restrict__ v, const int32_t* __restrict__ ids,
                       float* __restrict__ out, int stride, int start, int blocks, float scale, int rows) {
    __shared__ __align__(16) unsigned prob[Warps][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int m = blockIdx.x * Warps + warp, kvh = blockIdx.y;
    if (m >= rows) return;
    const int pos = start + m, h = lane >> 2, pair = 2 * (lane & 3);
    const auto* selected = ids + static_cast<int64_t>(m) * blocks;
    const auto* qr = q + static_cast<int64_t>(m) * stride + (kvh * 8 + h) * 256 + pair;
    uint2 query[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        query[i] = make_uint2(qsa_prompt_pair(qr + i * 16), qsa_prompt_pair(qr + i * 16 + 8));
    float4 output[16] = {};
    float peak[2] = {-1e30f, -1e30f}, mass[2] = {};
    for (int tile = 0; tile <= blocks / 8; ++tile) {
        const int token = qsa_prompt_token(selected, tile, lane, pos, blocks);
        const unsigned mask = __ballot_sync(0xffffffffu, token >= 0);
        if (!mask) continue;
        const int cell = token >= 0 ? (token >> 2) * 2 + kvh : 0;
        float4 s[2] = {};
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int a = __shfl_sync(0xffffffffu, cell, part * 16 + h);
            const int b = __shfl_sync(0xffffffffu, cell, part * 16 + h + 8);
            const int offset = lane & 15;
            const auto* k0 = k + static_cast<size_t>(a) * 128 + offset;
            const auto* k1 = k + static_cast<size_t>(b) * 128 + offset;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 l = expand_cell<Nvfp4>(k0[16 * i]), r = expand_cell<Nvfp4>(k1[16 * i]);
                attention_mma(s[part], make_uint4(l.x, r.x, l.y, r.y), query[2 * i]);
                attention_mma(s[part], make_uint4(l.z, r.z, l.w, r.w), query[2 * i + 1]);
            }
        }
        float e[4][2], keep[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x[4] = {j ? s[0].y : s[0].x, j ? s[0].w : s[0].z,
                          j ? s[1].y : s[1].x, j ? s[1].w : s[1].z};
            int top = INT_MIN;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = (mask >> (h + 8 * i)) & 1u ? x[i] * scale : -1e30f;
                const int bits = __float_as_int(x[i]);
                top = max(top, bits < 0 ? bits ^ 0x7fffffff : bits);
            }
            #pragma unroll
            for (int d = 16; d >= 4; d >>= 1)
                top = max(top, __shfl_xor_sync(0xffffffffu, top, d));
            const float mx = __int_as_float(top < 0 ? top ^ 0x7fffffff : top);
            const float old = peak[j], prev = mass[j];
            peak[j] = prev > 0.f ? fmaxf(old, mx) : mx;
            const float factor = prev > 0.f ? expf(old - peak[j]) : 1.f;
            keep[j] = prev > 0.f ? factor : 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                e[i][j] = (mask >> (h + 8 * i)) & 1u ? expf(x[i] - peak[j]) : 0.f;
            // Tokens h + {0,16} and h + {8,24}, then offsets 4,2,1.
            float total = __fadd_rn(__fadd_rn(e[0][j], e[2][j]), __fadd_rn(e[1][j], e[3][j]));
            #pragma unroll
            for (int d = 16; d >= 4; d >>= 1)
                total = __fadd_rn(total, __shfl_xor_sync(0xffffffffu, total, d));
            mass[j] = __fmaf_rn(prev, factor, total);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half2 p = __floats2half2_rn(e[i][0], e[i][1]);
            unsigned bits;
            std::memcpy(&bits, &p, sizeof(bits));
            prob[warp][h + 8 * i][pair / 2] = bits;
        }
        __syncwarp();
        const auto p = attention_load_x4<true>(prob[warp][lane]);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            output[i].x *= keep[0]; output[i].y *= keep[1];
            output[i].z *= keep[0]; output[i].w *= keep[1];
        }
        #pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const int index = t + pair;
            const int c = __shfl_sync(0xffffffffu, cell, index);
            const int d = __shfl_sync(0xffffffffu, cell, index + 8);
            const int vcol = (pair & 2) * 4 + h;
            const auto* v0 = v + static_cast<size_t>(c) * 128 + vcol;
            const auto* v1 = v + static_cast<size_t>(d) * 128 + vcol;
            const uint2 b = t ? make_uint2(p.z, p.w) : make_uint2(p.x, p.y);
            const unsigned lm = ((mask >> index) & 1u) * 0xffffu | ((mask >> (index + 1)) & 1u) * 0xffff0000u;
            const unsigned rm = ((mask >> (index + 8)) & 1u) * 0xffffu | ((mask >> (index + 9)) & 1u) * 0xffff0000u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 l = expand_cell<Nvfp4>(v0[16 * i]), r = expand_cell<Nvfp4>(v1[16 * i]);
                attention_mma(output[2 * i], make_uint4(l.x & lm, l.y & lm, r.x & rm, r.y & rm), b);
                attention_mma(output[2 * i + 1], make_uint4(l.z & lm, l.w & lm, r.z & rm, r.w & rm), b);
            }
        }
    }
    const float inv0 = mass[0] > 0.f ? 1.f / mass[0] : 0.f;
    const float inv1 = mass[1] > 0.f ? 1.f / mass[1] : 0.f;
    auto* dst = out + (static_cast<int64_t>(m) * 16 + kvh * 8 + pair) * 256 + h;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dst[i * 16] = output[i].x * inv0;
        dst[i * 16 + 256] = output[i].y * inv1;
        dst[i * 16 + 8] = output[i].z * inv0;
        dst[i * 16 + 264] = output[i].w * inv1;
    }
}

}  // namespace

bool qsa_try_cells(CudaKvView cache, void* keys, void* values, const float* q, const int32_t* ids,
                   float* out, int m, int nq, int nkv, int hd, int blocks, int pos,
                   float scale, int stride, cudaStream_t stream,
                   int* packed_cells) {
    if (!cache.pages || (cache.dtype != DType::K4V4 && cache.dtype != DType::NVFP4) ||
        nq != 16 || nkv != 2 || hd != 256 ||
        m < 64 || pos < 0 || pos > INT_MAX / 4 - m || (pos + m) % 4 || blocks < 8 || blocks > 512 || blocks % 8 ||
        stride < 4096 || stride % 4 || !keys || !values || !q || !ids || !out ||
        ((reinterpret_cast<uintptr_t>(keys) | reinterpret_cast<uintptr_t>(values) |
          reinterpret_cast<uintptr_t>(q)) & 15u)) return false;
    auto* k = static_cast<uint2*>(keys);
    auto* v = static_cast<uint2*>(values);
    const int cell_end = (pos + m) / 4;
    const int cell_begin = packed_cells ? std::clamp(std::min(*packed_cells, pos / 4), 0, cell_end) : 0;
    auto run = [&]<bool Nvfp4>() {
        if (cell_end > cell_begin) {
            qsa_pack_cells<Nvfp4><<<(cell_end - cell_begin) * 4, 128, 0, stream>>>(cache, k, v, cell_begin);
        }
        if (m >= 512) {
            qsa_register_attention<2, Nvfp4><<<dim3((m + 1) / 2, 2), 64, 0, stream>>>(
                q, k, v, ids, out, stride, pos, blocks, scale, m);
        } else {
            qsa_cell_attention<Nvfp4><<<dim3(m, 2), 64, 0, stream>>>(
                q, k, v, ids, out, stride, pos, blocks, scale);
        }
    };
    if (cache.dtype == DType::NVFP4) run.template operator()<true>();
    else run.template operator()<false>();
    if (packed_cells) *packed_cells = std::max(*packed_cells, cell_end);
    return true;
}
