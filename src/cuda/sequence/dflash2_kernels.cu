// Ring-native Split-K attention, batched top-K, and GPU candidate path kernels for DFlash 2.
// Candidate path and ring attention design adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo):
//   src/kernels/cuda/dense_ops.cu (candidate_dot, candidate_path_kernel)
//   src/kernels/cuda/gqa_attn.cu (ring-native Split-K window attention)

#include "dflash2_kernels.cuh"
#include "dflash2_path_ext.h"
#include "fusionrt/cuda_context.h"
#include "fusionrt/cuda_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__global__ void k_dflash2_fill_mask_rows(const float* __restrict__ mask_embed, float* __restrict__ x,
                                         int rows, int hidden) {
    pdl_launch_dependents();
    const int row = static_cast<int>(blockIdx.y) + 1;
    if (row >= rows) return;
    const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n4 = hidden >> 2;
    if (col4 >= n4) return;
    reinterpret_cast<float4*>(x + static_cast<size_t>(row) * hidden)[col4] =
        reinterpret_cast<const float4*>(mask_embed)[col4];
}

__global__ void k_dflash2_ring_qk_append(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ key_ring, __nv_bfloat16* __restrict__ value_ring,
    int num_q_heads, int num_kv_heads, int head_dim, int ring_cap,
    const int32_t* __restrict__ pos_dev, int host_pos,
    float rope_theta, float rms_eps) {
    pdl_launch_dependents();
    pdl_wait();
    extern __shared__ float smem[];
    float* red = smem;
    float* h_buf = smem + 32;

    const int head_block = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int base_pos = pos_dev ? *pos_dev : host_pos;
    const int pos = base_pos + m;
    const bool is_q = (q != nullptr) && (head_block < num_q_heads);
    const int q_heads_active = (q != nullptr) ? num_q_heads : 0;
    const int kh = head_block - q_heads_active;

    const float* src = is_q
        ? (q + (static_cast<size_t>(m) * num_q_heads + head_block) * head_dim)
        : (k + (static_cast<size_t>(m) * num_kv_heads + kh) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float val = src[i];
        h_buf[i] = val;
        sq += val * val;
    }
    if (nw) {
        float ws = warp_sum(sq);
        const int wid = tid >> 5, lane = tid & 31;
        if (lane == 0) red[wid] = ws;
        __syncthreads();
        float total = 0.0f;
        if (tid < 32) {
            const int nwarps = (blockDim.x + 31) >> 5;
            total = (tid < nwarps) ? red[tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) red[0] = rsqrtf(total / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();
        const float inv = red[0];
        for (int i = tid; i < head_dim; i += blockDim.x) {
            h_buf[i] = h_buf[i] * inv * nw[i];
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    const int half = head_dim >> 1;
    for (int i = tid; i < half; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float x0 = h_buf[i];
        const float x1 = h_buf[i + half];
        h_buf[i] = x0 * cs - x1 * sn;
        h_buf[i + half] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (is_q) {
        float* dst_q = q + (static_cast<size_t>(m) * num_q_heads + head_block) * head_dim;
        for (int i = tid; i < head_dim; i += blockDim.x) dst_q[i] = h_buf[i];
        return;
    }

    const int slot = pos % ring_cap;
    const size_t ring_off = (static_cast<size_t>(slot) * num_kv_heads + kh) * head_dim;
    const float* src_v = v + (static_cast<size_t>(m) * num_kv_heads + kh) * head_dim;
    __nv_bfloat16* kr = key_ring + ring_off;
    __nv_bfloat16* vr = value_ring + ring_off;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        kr[i] = __float2bfloat16_rn(h_buf[i]);
        vr[i] = __float2bfloat16_rn(src_v[i]);
    }
}

// Split-K ring-native BF16 GQA attention for head_dim == 128.
// Grid: (n_splits, num_kv_heads, n_row_tiles) where each tile covers up to 32 (row, q_head_in_group) pairs
// across 4 warps (up to 8 query rows per warp, 4 dims/lane = 128 dims/warp).
constexpr int kAttnChunk = 16;
constexpr int kMaxWarpRows = 8;

__global__ void __launch_bounds__(128)
k_dflash2_ring_attn_splitk_hd128(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ key_ring,
    const __nv_bfloat16* __restrict__ value_ring,
    float* __restrict__ part_buf,
    int rows, int num_q_heads, int num_kv_heads, int ring_cap, int window, bool causal,
    float scale, const int32_t* __restrict__ meta_dev) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ __align__(16) float s_k[kAttnChunk][128];
    __shared__ __align__(16) float s_v[kAttnChunk][128];

    const int split = static_cast<int>(blockIdx.x);
    const int n_splits = static_cast<int>(gridDim.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z);
    const int G = num_q_heads / num_kv_heads;
    const int total_r = rows * G;
    const int tile_r0 = tile * (4 * kMaxWarpRows);

    const int pos = meta_dev[1];
    const int min_pos = meta_dev[2];
    const int lo = max(min_pos, max(0, pos - window));
    const int hi = pos + rows;
    const int total_kv = hi - lo;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Each warp handles up to 8 query rows: warp + 4*j for j in 0..7.
    float4 q_reg[kMaxWarpRows];
    float4 o_acc[kMaxWarpRows];
    float m_val[kMaxWarpRows];
    float l_val[kMaxWarpRows];
    int q_pos_arr[kMaxWarpRows];
    int r_idx_arr[kMaxWarpRows];
    int n_my_rows = 0;

#pragma unroll
    for (int j = 0; j < kMaxWarpRows; ++j) {
        const int r = tile_r0 + warp + 4 * j;
        if (r < total_r) {
            const int row = r / G;
            const int qh = kvh * G + (r - row * G);
            const float* qp = q + (static_cast<size_t>(row) * num_q_heads + qh) * 128;
            q_reg[j] = reinterpret_cast<const float4*>(qp)[lane];
            o_acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            m_val[j] = -INFINITY;
            l_val[j] = 0.0f;
            q_pos_arr[j] = pos + row;
            r_idx_arr[j] = r;
            n_my_rows = j + 1;
        } else {
            r_idx_arr[j] = -1;
        }
    }

    const int n_chunks = (total_kv + kAttnChunk - 1) / kAttnChunk;
    const int kv_stride_elems = num_kv_heads * 128;

    for (int chunk = split; chunk < n_chunks; chunk += n_splits) {
        const int p0 = lo + chunk * kAttnChunk;
        // Cooperatively load kAttnChunk x 128 BF16 K and V via uint4 (8 BF16s per load).
        // 16 * 128 / 8 = 256 loads -> 2 loads per thread (128 threads).
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 128;
            const int c = idx >> 4;         // 0..15
            const int d8 = (idx & 15) << 3; // 0, 8, ..., 120
            const int p = p0 + c;
            if (p < hi) {
                const int slot = p % ring_cap;
                const size_t off = static_cast<size_t>(slot) * kv_stride_elems + static_cast<size_t>(kvh) * 128 + d8;
                const uint4 kw = *reinterpret_cast<const uint4*>(key_ring + off);
                const uint4 vw = *reinterpret_cast<const uint4*>(value_ring + off);
                const uint16_t* kh = reinterpret_cast<const uint16_t*>(&kw);
                const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vw);
                float4 kf0 = make_float4(bf16_to_f32(kh[0]), bf16_to_f32(kh[1]), bf16_to_f32(kh[2]), bf16_to_f32(kh[3]));
                float4 kf1 = make_float4(bf16_to_f32(kh[4]), bf16_to_f32(kh[5]), bf16_to_f32(kh[6]), bf16_to_f32(kh[7]));
                float4 vf0 = make_float4(bf16_to_f32(vh[0]), bf16_to_f32(vh[1]), bf16_to_f32(vh[2]), bf16_to_f32(vh[3]));
                float4 vf1 = make_float4(bf16_to_f32(vh[4]), bf16_to_f32(vh[5]), bf16_to_f32(vh[6]), bf16_to_f32(vh[7]));
                *reinterpret_cast<float4*>(&s_k[c][d8]) = kf0;
                *reinterpret_cast<float4*>(&s_k[c][d8 + 4]) = kf1;
                *reinterpret_cast<float4*>(&s_v[c][d8]) = vf0;
                *reinterpret_cast<float4*>(&s_v[c][d8 + 4]) = vf1;
            }
        }
        __syncthreads();

        const int c_lim = min(kAttnChunk, hi - p0);
        for (int c = 0; c < c_lim; ++c) {
            const int p = p0 + c;
            const float4 kv = reinterpret_cast<const float4*>(s_k[c])[lane];
            const float4 vv = reinterpret_cast<const float4*>(s_v[c])[lane];
            for (int j = 0; j < n_my_rows; ++j) {
                if (causal && p > q_pos_arr[j]) continue;
                const float4 qv = q_reg[j];
                const float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                const float score = warp_sum(dot) * scale;
                const float m_old = m_val[j];
                const float m_new = fmaxf(m_old, score);
                const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                const float beta = expf(score - m_new);
                l_val[j] = l_val[j] * alpha + beta;
                m_val[j] = m_new;
                o_acc[j].x = fmaf(o_acc[j].x, alpha, vv.x * beta);
                o_acc[j].y = fmaf(o_acc[j].y, alpha, vv.y * beta);
                o_acc[j].z = fmaf(o_acc[j].z, alpha, vv.z * beta);
                o_acc[j].w = fmaf(o_acc[j].w, alpha, vv.w * beta);
            }
        }
        __syncthreads();
    }

    // Write partial [row, qh, split, 132]: {m, l, pad, pad, o[0..127]} (16-byte aligned for float4).
    for (int j = 0; j < n_my_rows; ++j) {
        const int r = r_idx_arr[j];
        const int row = r / G;
        const int qh = kvh * G + (r - row * G);
        float* dst = part_buf + ((static_cast<size_t>(row) * num_q_heads + qh) * n_splits + split) * 132;
        if (lane == 0) {
            dst[0] = m_val[j];
            dst[1] = l_val[j];
        }
        reinterpret_cast<float4*>(dst + 4)[lane] = o_acc[j];
    }
}

// The query heads in each GQA group have identical visibility. Give one
// block to each (split, KV head, query token); a warp serves two heads.
// Keep the exact chunk itinerary, per-lane dot, reduction and online update.
__device__ __forceinline__ float4 ring_four(const __nv_bfloat16* data) {
    const uint2 x = *reinterpret_cast<const uint2*>(data);
    return make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xffff0000u),
                       __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xffff0000u));
}

__global__ void __launch_bounds__(128)
k_dflash2_ring_attn_pair(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ key_ring,
    const __nv_bfloat16* __restrict__ value_ring,
    float* __restrict__ part_buf,
    int num_kv_heads, int ring_cap, int window, float scale,
    const int32_t* __restrict__ meta_dev) {
    pdl_launch_dependents();
    pdl_wait();
    const int split = static_cast<int>(blockIdx.x);
    const int group = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x & 31;
    const int pair = (threadIdx.x >> 5) * 2;
    const size_t head = (static_cast<size_t>(row) * num_kv_heads + group) * 8 + pair;
    const int pos = meta_dev[1];
    const int lo = max(meta_dev[2], max(0, pos - window));
    const int end = pos + row + 1;
    const int stride = num_kv_heads * 128;
    const int col = group * 128 + lane * 4;

    float4 query[2], acc[2];
    float peak[2], norm[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        query[j] = reinterpret_cast<const float4*>(q + (head + j) * 128)[lane];
        acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        peak[j] = -INFINITY;
        norm[j] = 0.f;
    }
    // Ring capacity is at least one chunk. One division per chunk; no
    // shared-memory staging or block barriers between independent warps.
    const int visible = end - lo;
    for (int offset = split * kAttnChunk; offset < visible;
         offset += kDFlash2AttnSplits * kAttnChunk) {
        const int base = (lo + offset) % ring_cap;
        const int limit = min(visible - offset, kAttnChunk);
#pragma unroll 4
        for (int c = 0; c < limit; ++c) {
            int slot = base + c;
            if (slot >= ring_cap) slot -= ring_cap;
            const size_t addr = static_cast<size_t>(slot) * stride + col;
            const float4 kv = ring_four(key_ring + addr);
            const float4 vv = ring_four(value_ring + addr);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 qv = query[j];
                const float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                const float score = warp_sum(dot) * scale;
                const float old = peak[j];
                const float next = fmaxf(old, score);
                const float a = (old == -INFINITY) ? 0.f : expf(old - next);
                const float b = expf(score - next);
                norm[j] = norm[j] * a + b;
                peak[j] = next;
                acc[j].x = fmaf(acc[j].x, a, vv.x * b);
                acc[j].y = fmaf(acc[j].y, a, vv.y * b);
                acc[j].z = fmaf(acc[j].z, a, vv.z * b);
                acc[j].w = fmaf(acc[j].w, a, vv.w * b);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float* dst = part_buf + ((head + j) * kDFlash2AttnSplits + split) * 132;
        if (lane == 0) {
            dst[0] = peak[j];
            dst[1] = norm[j];
        }
        reinterpret_cast<float4*>(dst + 4)[lane] = acc[j];
    }
}

__global__ void __launch_bounds__(128)
k_dflash2_ring_attn_merge_hd128(
    const float* __restrict__ part_buf, float* __restrict__ out,
    int num_q_heads, int n_splits) {
    pdl_launch_dependents();
    pdl_wait();
    const int qh = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d = threadIdx.x;  // 0..127
    const float* base = part_buf + (static_cast<size_t>(row) * num_q_heads + qh) * n_splits * 132;

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = base[static_cast<size_t>(s) * 132];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const float* ps = base + static_cast<size_t>(s) * 132;
            const float ms = ps[0];
            const float ls = ps[1];
            if (ls > 0.0f && ms > -INFINITY) {
                const float w = expf(ms - m_max);
                l_sum += ls * w;
                o_sum = fmaf(ps[4 + d], w, o_sum);
            }
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[(static_cast<size_t>(row) * num_q_heads + qh) * 128 + d] = o_sum * inv_l;
}

// Batched 2-stage top-K over [rows, vocab] FP32 (k <= 32).
__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk_insert(float* vals, int32_t* ids, int k, float v, int32_t id) {
    if (!topk_better(v, id, vals[k - 1], ids[k - 1])) return;
    int pos = k - 1;
    while (pos > 0 && topk_better(v, id, vals[pos - 1], ids[pos - 1])) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos] = id;
}

template <bool FromParts>
__global__ void __launch_bounds__(256)
k_dflash2_topk_batch(const float* __restrict__ in_vals, const int32_t* __restrict__ in_ids,
                     int n, int k, float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
    pdl_wait();
    constexpr int kWarps = 8;
    __shared__ float s_vals[kWarps * 32];
    __shared__ int32_t s_ids[kWarps * 32];

    const int row = static_cast<int>(blockIdx.y);
    const int part = static_cast<int>(blockIdx.x);
    const int n_parts = static_cast<int>(gridDim.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row_vals = in_vals + static_cast<size_t>(row) * n;
    const int32_t* row_ids = FromParts ? (in_ids + static_cast<size_t>(row) * n) : in_ids;

    // Keep top-8 per thread in registers: covers stage-2 completely for k <= 32 (64*32 / 256 = 8 elems/thread).
    constexpr int kThreadCap = 8;
    float tv[kThreadCap];
    int32_t ti[kThreadCap];
#pragma unroll
    for (int j = 0; j < kThreadCap; ++j) { tv[j] = -INFINITY; ti[j] = -1; }
    const int chunk = (n + n_parts - 1) / n_parts;
    const int begin = part * chunk;
    const int end = min(n, begin + chunk);
    for (int i = begin + tid; i < end; i += blockDim.x) {
        const float v = row_vals[i];
        const int32_t id = row_ids ? row_ids[i] : i;
        if (id >= 0) topk_insert(tv, ti, kThreadCap, v, id);
    }

    // Extract warp top-k via iterative warp argmax.
    int cursor = 0;
    for (int r = 0; r < k; ++r) {
        float best_v = (cursor < kThreadCap) ? tv[cursor] : -INFINITY;
        int32_t best_i = (cursor < kThreadCap) ? ti[cursor] : -1;
        int best_lane = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            const int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
            if (topk_better(ov, oi, best_v, best_i)) {
                best_v = ov;
                best_i = oi;
                best_lane = ol;
            }
        }
        if (lane == 0) {
            s_vals[warp * 32 + r] = best_v;
            s_ids[warp * 32 + r] = best_i;
        }
        if (lane == best_lane && cursor < kThreadCap) ++cursor;
    }
    __syncthreads();
    pdl_launch_dependents();

    // Warp 0 merges the 8 warps' top-k (8 * k <= 256 entries) using iterative warp argmax.
    if (warp == 0) {
        int w_cur = 0;
        const bool active = lane < kWarps;
        float* dst_v = out_vals + (static_cast<size_t>(row) * n_parts + part) * k;
        int32_t* dst_i = out_ids + (static_cast<size_t>(row) * n_parts + part) * k;
        for (int r = 0; r < k; ++r) {
            float bv = (active && w_cur < k) ? s_vals[lane * 32 + w_cur] : -INFINITY;
            int32_t bi = (active && w_cur < k) ? s_ids[lane * 32 + w_cur] : -1;
            int bl = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ol = __shfl_xor_sync(0xffffffffu, bl, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bl = ol;
                }
            }
            if (lane == 0) {
                dst_v[r] = bv;
                dst_i[r] = bi;
            }
            if (lane == bl && active) ++w_cur;
        }
    }
}

// One warp copies both code rows for one changed column. Old reverse
// entries need no invalidation: only the current shortlist can reach the
// selector, and the anchor is inserted before the same flush.
__global__ void k_dflash2_refresh_shortlist(
    DFlash2ShortlistCache cache, const int32_t* ids, int first, int count,
    int vectors, const uint16_t* pred, const uint16_t* succ) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= count) return;
    const int col = first + row;
    const int id = ids[col];
    const int lane = threadIdx.x & 31;
    for (int i = lane; i < vectors; i += 32) {
        const size_t src = static_cast<size_t>(id) * vectors + i;
        const size_t dst = static_cast<size_t>(col) * vectors + i;
        reinterpret_cast<uint4*>(cache.pred)[dst] = reinterpret_cast<const uint4*>(pred)[src];
        reinterpret_cast<uint4*>(cache.succ)[dst] = reinterpret_cast<const uint4*>(succ)[src];
    }
    if (lane == 0) cache.column[id] = col;
}

__device__ __forceinline__ double splitmix64_uniform(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

// GPU candidate path selector (greedy when out_probs == nullptr or temp <= 0,
// calibrated stochastic with top_k / top_p truncation when temp > 0).
template <bool Stochastic>
__global__ void __launch_bounds__(256)
k_dflash2_candidate_path(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals,
    const float* __restrict__ projected,
    const uint16_t* __restrict__ pred_bf16,
    const uint16_t* __restrict__ succ_bf16,
    const int32_t* __restrict__ meta_dev,
    int limit, int top_k, int rank,
    DFlash2Pick* __restrict__ picks,
    float* __restrict__ out_probs,
    const int32_t* __restrict__ column,
    const uint8_t* __restrict__ presence_mask,
    float* __restrict__ out_scores,
    const int32_t* __restrict__ repeat_ids,
    int repeat_hist_len,
    float repeat_penalty) {
    pdl_wait();
    __shared__ float s_scores[64];
    __shared__ int32_t s_prev;
    __shared__ int32_t s_picked[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if (tid == 0) s_prev = meta_dev[0];
    __syncthreads();

    float temperature = 0.0f;
    float top_p = 1.0f;
    float presence_penalty = 0.0f;
    float min_p = 0.0f;
    int draft_top_k = 0;
    uint64_t seed = 0;
    if constexpr (Stochastic) {
        temperature = __uint_as_float(static_cast<unsigned>(meta_dev[3]));
        top_p = __uint_as_float(static_cast<unsigned>(meta_dev[4]));
        draft_top_k = meta_dev[5];
        seed = (static_cast<uint64_t>(static_cast<uint32_t>(meta_dev[7])) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(meta_dev[6]));
        presence_penalty = __uint_as_float(static_cast<unsigned>(meta_dev[8]));
        min_p = __uint_as_float(static_cast<unsigned>(meta_dev[9]));
    }

    for (int p = 0; p < limit; ++p) {
        const int32_t prev = s_prev;
        const int source = prev < 0 ? 0 : (column ? column[prev] : prev);
        const uint16_t* pr = pred_bf16 + static_cast<size_t>(source) * rank;
        const float* hp = projected + static_cast<size_t>(p) * rank;
        const int32_t* row_ids = top_ids + static_cast<size_t>(p) * top_k;
        const float* row_vals = top_vals + static_cast<size_t>(p) * top_k;

        for (int k = warp; k < top_k; k += nwarps) {
            const int32_t cand = row_ids[k];
            float dot = 0.0f;
            if (cand >= 0 && prev >= 0) {
                const int target = column ? column[cand] : cand;
                const uint16_t* sr = succ_bf16 + static_cast<size_t>(target) * rank;
                for (int i = lane; i < rank; i += 32) {
                    const float ph = __fmul_rn(bf16_to_f32(pr[i]), hp[i]);
                    dot = __fmaf_rn(ph, bf16_to_f32(sr[i]), dot);
                }
                dot = warp_sum(dot);
            }
            if (lane == 0) {
                float sc = (cand >= 0) ? (dot + row_vals[k]) : -INFINITY;
                if constexpr (Stochastic) {
                    if (cand >= 0 && presence_penalty != 0.0f) {
                        bool present = presence_mask && presence_mask[cand] != 0;
                        if (!present) {
                            const int n_prev = p < 16 ? p : 16;
                            for (int prev_p = 0; prev_p < n_prev; ++prev_p) {
                                if (s_picked[prev_p] == cand) { present = true; break; }
                            }
                        }
                        if (present) sc -= presence_penalty;
                    }
                    if (cand >= 0 && repeat_penalty > 1.0f) {
                        bool repeated = false;
                        for (int r = 0; r < repeat_hist_len; ++r) {
                            if (repeat_ids[r] == cand) { repeated = true; break; }
                        }
                        if (!repeated) {
                            const int n_prev = p < 16 ? p : 16;
                            for (int prev_p = 0; prev_p < n_prev; ++prev_p) {
                                if (s_picked[prev_p] == cand) { repeated = true; break; }
                            }
                        }
                        if (repeated) sc = sc < 0.0f ? (sc * repeat_penalty) : (sc / repeat_penalty);
                    }
                    if (out_scores) out_scores[static_cast<size_t>(p) * top_k + k] = sc;
                }
                s_scores[k] = sc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            if constexpr (!Stochastic) {
                int best = 0;
                float best_s = s_scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (s_scores[k] > best_s) {
                        best_s = s_scores[k];
                        best = k;
                    }
                }
                const int32_t picked = row_ids[best];
                float mass = 0.f;
                for (int k = 0; k < top_k; ++k) mass += expf(s_scores[k] - best_s);
                picks[p] = {picked, 1.f / mass};
                s_prev = picked;
            } else {
                int ord[64];
                for (int k = 0; k < top_k; ++k) ord[k] = k;
                for (int i = 1; i < top_k; ++i) {
                    const int key = ord[i];
                    const float ks = s_scores[key];
                    const int32_t ki = row_ids[key];
                    int j = i - 1;
                    while (j >= 0 && (s_scores[ord[j]] < ks || (s_scores[ord[j]] == ks && row_ids[ord[j]] > ki))) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = key;
                }
                const int active = (draft_top_k > 0 && draft_top_k < top_k) ? draft_top_k : top_k;
                const float best_s = s_scores[ord[0]];
                const float inv_t = temperature > 0.0f ? (1.0f / temperature) : 1.0f;
                float w[64];
                double total = 0.0;
                for (int i = 0; i < active; ++i) {
                    const int idx = ord[i];
                    const float sc = s_scores[idx];
                    const float val = (row_ids[idx] >= 0 && isfinite(sc)) ? expf((sc - best_s) * inv_t) : 0.0f;
                    w[i] = val;
                    total += static_cast<double>(val);
                }
                int kept = active;
                double retained = total;
                if (((top_p > 0.0f && top_p < 1.0f) || min_p > 0.0f) && total > 0.0) {
                    const double cutoff = (top_p > 0.0f && top_p < 1.0f) ? (total * static_cast<double>(top_p)) : total;
                    kept = 0;
                    retained = 0.0;
                    do {
                        retained += static_cast<double>(w[kept++]);
                    } while (kept < active && retained < cutoff && w[kept] >= min_p);
                }
                float* row_probs = out_probs + static_cast<size_t>(p) * top_k;
                for (int k = 0; k < top_k; ++k) row_probs[k] = 0.0f;
                const double inv_mass = retained > 0.0 ? (1.0 / retained) : 0.0;
                for (int i = 0; i < kept; ++i) {
                    row_probs[ord[i]] = static_cast<float>(static_cast<double>(w[i]) * inv_mass);
                }
                double draw = splitmix64_uniform(seed ^ (static_cast<uint64_t>(p + 1) * 0x9e3779b97f4a7c15ULL)) * retained;
                int chosen_i = kept > 0 ? kept - 1 : 0;
                for (int i = 0; i < kept; ++i) {
                    draw -= static_cast<double>(w[i]);
                    if (draw < 0.0) {
                        chosen_i = i;
                        break;
                    }
                }
                const int32_t picked = row_ids[ord[chosen_i]];
                // Only the parallel block logits are independent of this round's draws.
                // Conditional selector scores above still define the exact proposal law.
                float peak = -INFINITY;
                for (int i = 0; i < top_k; ++i)
                    if (row_ids[i] >= 0) peak = fmaxf(peak, row_vals[i]);
                float mass = 0.f;
                for (int i = 0; i < top_k; ++i)
                    if (row_ids[i] >= 0 && isfinite(row_vals[i])) mass += expf(row_vals[i] - peak);
                const float top1_conf = mass > 0.f ? 1.f / mass : 0.f;
                picks[p] = {picked, top1_conf};
                if (p < 16) s_picked[p] = picked;
                s_prev = picked;
            }
        }
        __syncthreads();
    }
}

}  // namespace

void dflash2_fill_mask_rows_f32(const float* mask_embed, float* x, int rows, int hidden, cudaStream_t stream) {
    if (rows <= 1) return;
    if ((hidden & 3) != 0) throw std::invalid_argument("dflash2_fill_mask_rows_f32 requires hidden % 4 == 0");
    const int n4 = hidden >> 2;
    const dim3 grid(static_cast<unsigned>((n4 + 255) / 256), static_cast<unsigned>(rows - 1));
    k_dflash2_fill_mask_rows<<<grid, 256, 0, stream>>>(mask_embed, x, rows, hidden);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void dflash2_ring_qk_append_f32(
    float* q, const float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    void* key_ring_bf16, void* value_ring_bf16,
    int rows, int num_q_heads, int num_kv_heads, int head_dim, int ring_cap,
    const int32_t* pos_dev, int host_pos,
    float rope_theta, float rms_eps, cudaStream_t stream) {
    if (rows <= 0) return;
    const int total_heads = (q ? num_q_heads : 0) + num_kv_heads;
    const int threads = std::min(256, std::max(32, ((head_dim + 31) / 32) * 32));
    const size_t smem = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(total_heads), static_cast<unsigned>(rows));
    launch_pdl(k_dflash2_ring_qk_append, grid, dim3(static_cast<unsigned>(threads)), smem, stream,
               q, k, v, q_norm_w, k_norm_w,
               static_cast<__nv_bfloat16*>(key_ring_bf16), static_cast<__nv_bfloat16*>(value_ring_bf16),
               num_q_heads, num_kv_heads, head_dim, ring_cap, pos_dev, host_pos, rope_theta, rms_eps);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

size_t dflash2_ring_attn_scratch_floats(int rows, int num_q_heads, int head_dim) {
    return static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads) *
           static_cast<size_t>(kDFlash2AttnSplits) * static_cast<size_t>(head_dim + 4);
}

void dflash2_ring_attn_splitk_f32(
    const float* q, const void* key_ring_bf16, const void* value_ring_bf16,
    float* out, float* part_buf,
    int rows, int num_q_heads, int num_kv_heads, int head_dim,
    int ring_cap, int window, bool causal, float scale,
    const int32_t* meta_dev, cudaStream_t stream) {
    if (head_dim != 128) throw std::invalid_argument("dflash2_ring_attn_splitk_f32 requires head_dim == 128");
    const int G = num_q_heads / num_kv_heads;
    if (causal && G == 8 && num_q_heads % num_kv_heads == 0 && ring_cap >= kAttnChunk) {
        const dim3 grid(static_cast<unsigned>(kDFlash2AttnSplits), static_cast<unsigned>(num_kv_heads),
                        static_cast<unsigned>(rows));
        launch_pdl(k_dflash2_ring_attn_pair, grid, dim3(128), 0, stream,
                   q, static_cast<const __nv_bfloat16*>(key_ring_bf16),
                   static_cast<const __nv_bfloat16*>(value_ring_bf16),
                   part_buf, num_kv_heads, ring_cap, window, scale, meta_dev);
    } else {
        const int total_r = rows * G;
        const int n_tiles = (total_r + 4 * kMaxWarpRows - 1) / (4 * kMaxWarpRows);
        const dim3 grid(static_cast<unsigned>(kDFlash2AttnSplits), static_cast<unsigned>(num_kv_heads),
                        static_cast<unsigned>(n_tiles));
        launch_pdl(k_dflash2_ring_attn_splitk_hd128, grid, dim3(128), 0, stream,
                   q, static_cast<const __nv_bfloat16*>(key_ring_bf16),
                   static_cast<const __nv_bfloat16*>(value_ring_bf16),
                   part_buf, rows, num_q_heads, num_kv_heads, ring_cap, window, causal, scale, meta_dev);
    }
    const dim3 mgrid(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(rows));
    launch_pdl(k_dflash2_ring_attn_merge_hd128, mgrid, dim3(128), 0, stream,
               part_buf, out, num_q_heads, kDFlash2AttnSplits);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void dflash2_topk_batch_f32(
    const float* logits, int rows, int vocab, int k,
    float* out_vals, int32_t* out_ids,
    float* part_vals, int32_t* part_ids,
    cudaStream_t stream, const int32_t* row_map) {
    if (rows <= 0 || vocab <= 0 || k <= 0 || k > 32)
        throw std::invalid_argument("Invalid dflash2_topk_batch_f32 dimensions");
    if (vocab > 4096) {
        const dim3 g1(static_cast<unsigned>(kDFlash2TopKParts), static_cast<unsigned>(rows));
        launch_pdl(k_dflash2_topk_batch<false>, g1, dim3(256), 0, stream,
                   logits, row_map, vocab, k, part_vals, part_ids);
        const dim3 g2(1u, static_cast<unsigned>(rows));
        launch_pdl(k_dflash2_topk_batch<true>, g2, dim3(256), 0, stream,
                   part_vals, part_ids, kDFlash2TopKParts * k, k, out_vals, out_ids);
    } else {
        const dim3 g(1u, static_cast<unsigned>(rows));
        launch_pdl(k_dflash2_topk_batch<false>, g, dim3(256), 0, stream,
                   logits, row_map, vocab, k, out_vals, out_ids);
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void dflash2_refresh_shortlist(DFlash2ShortlistCache cache, const int32_t* ids,
    int first, int count, int rank, const uint16_t* pred, const uint16_t* succ, cudaStream_t stream) {
    if (count <= 0) return;
    if (first < 0 || rank <= 0 || rank % 8)
        throw std::invalid_argument("Invalid DFlash 2 shortlist range or vector width");
    k_dflash2_refresh_shortlist<<<(count + 3) / 4, 128, 0, stream>>>(
        cache, ids, first, count, rank / 8, pred, succ);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void dflash2_candidate_path_scores_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, float* out_probs, float* out_scores,
    cudaStream_t stream, DFlash2ShortlistCache cache,
    const uint8_t* presence_mask,
    const int32_t* repeat_ids, int repeat_hist_len,
    float repeat_penalty) {
    if (limit <= 0 || top_k <= 0 || top_k > 64 || rank <= 0)
        throw std::invalid_argument("Invalid dflash2_candidate_path_f32 dimensions");
    const uint16_t* pred_ptr = cache.column ? static_cast<const uint16_t*>(cache.pred) : pred_bf16;
    const uint16_t* succ_ptr = cache.column ? static_cast<const uint16_t*>(cache.succ) : succ_bf16;
    const int32_t* col_ptr = static_cast<const int32_t*>(cache.column);
    if (out_probs) {
        launch_pdl(k_dflash2_candidate_path<true>, dim3(1), dim3(256), 0, stream,
                   top_ids, top_vals, projected, pred_ptr, succ_ptr,
                   meta_dev, limit, top_k, rank, picks, out_probs, col_ptr, presence_mask,
                   out_scores, repeat_ids, repeat_hist_len, repeat_penalty);
    } else {
        launch_pdl(k_dflash2_candidate_path<false>, dim3(1), dim3(256), 0, stream,
                   top_ids, top_vals, projected, pred_ptr, succ_ptr,
                   meta_dev, limit, top_k, rank, picks, nullptr, col_ptr, nullptr,
                   nullptr, nullptr, 0, 1.0f);
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void dflash2_candidate_path_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, float* out_probs, cudaStream_t stream, DFlash2ShortlistCache cache,
    const uint8_t* presence_mask) {
    dflash2_candidate_path_scores_f32(top_ids, top_vals, projected, pred_bf16, succ_bf16,
                                      meta_dev, limit, top_k, rank, picks, out_probs, nullptr,
                                      stream, cache, presence_mask, nullptr, 0, 1.0f);
}

void dflash2_candidate_path_greedy_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, cudaStream_t stream, DFlash2ShortlistCache cache) {
    dflash2_candidate_path_f32(top_ids, top_vals, projected, pred_bf16, succ_bf16,
                               meta_dev, limit, top_k, rank, picks, nullptr, stream, cache);
}

}  // namespace fusionrt::cuda_ops
