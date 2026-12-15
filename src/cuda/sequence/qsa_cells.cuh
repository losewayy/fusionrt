#pragma once

namespace {

// Store every four-token cell as register-ready FP16 fragments. K: one
// vector per token and K lane for two consecutive MMA steps. V: one vector
// per token pair and column lane for 32 output columns of the transposed PV.
__global__ void qsa_pack_cells(CudaKvView cache, uint4* keys, uint4* values) {
    const int cell = blockIdx.x / 16, kvh = (blockIdx.x / 8) & 1;
    const int chunk = blockIdx.x & 7;
    const int row = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = cell * 4 + row, d = chunk * 32 + lane;
    const auto* kr = kv_row<false>(static_cast<const KvQ4*>(nullptr), cache, tok, kvh, 2, 256);
    const auto* vr = kv_row<true>(static_cast<const KvQ4*>(nullptr), cache, tok, kvh, 2, 256);
    __shared__ unsigned short kt[4][32], vt[4][32];
    kt[row][lane] = __half_as_ushort(__float2half(kv_value_warp<false>(kr, cache, tok, kvh, 256, d)));
    vt[row][lane] = __half_as_ushort(__float2half(kv_value_warp<true>(vr, cache, tok, kvh, 256, d)));
    __syncthreads();
    if (threadIdx.x < 16) {
        const int t = lane / 4, col = (lane & 3) * 2;
        const int p = (lane / 8) * 2, dim = lane & 7;
        unsigned k[4], v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[j] = kt[t][col + 8 * j] |
                (static_cast<unsigned>(kt[t][col + 8 * j + 1]) << 16);
            v[j] = vt[p][dim + 8 * j] |
                (static_cast<unsigned>(vt[p + 1][dim + 8 * j]) << 16);
        }
        const size_t base = static_cast<size_t>(blockIdx.x) * 16;
        keys[base + lane] = make_uint4(k[0], k[1], k[2], k[3]);
        values[base + lane] = make_uint4(v[0], v[1], v[2], v[3]);
    }
}

// One CTA per query and KV head. K Q^T and V^T P^T use all 16x8 MMA slots.
// Only 32 scores per head and the resulting probabilities cross warps.
__global__ void __launch_bounds__(64)
qsa_cell_attention(const float* __restrict__ q, const uint4* __restrict__ k,
                   const uint4* __restrict__ v, const int32_t* __restrict__ ids,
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
            const uint4 l = k0[16 * i], r = k1[16 * i];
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
                const uint4 l = v0[16 * i], r = v1[16 * i];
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

}  // namespace

bool qsa_try_cells(CudaKvView cache, void* keys, void* values, const float* q, const int32_t* ids,
                   float* out, int m, int nq, int nkv, int hd, int blocks, int pos,
                   float scale, int stride, cudaStream_t stream) {
    if (!cache.pages || cache.dtype != DType::K4V4 || nq != 16 || nkv != 2 || hd != 256 ||
        m < 64 || pos < 0 || pos > INT_MAX / 4 - m || (pos + m) % 4 || blocks < 8 || blocks > 512 || blocks % 8 ||
        stride < 4096 || stride % 4 || !keys || !values || !q || !ids || !out ||
        ((reinterpret_cast<uintptr_t>(keys) | reinterpret_cast<uintptr_t>(values) |
          reinterpret_cast<uintptr_t>(q)) & 15u)) return false;
    auto* k = static_cast<uint4*>(keys);
    auto* v = static_cast<uint4*>(values);
    qsa_pack_cells<<<(pos + m) * 4, 128, 0, stream>>>(cache, k, v);
    qsa_cell_attention<<<dim3(m, 2), 64, 0, stream>>>(q, k, v, ids, out, stride, pos, blocks, scale);
    return true;
}
