#include "../cuda_common.cuh"
#include "fusionrt/cuda/sequence_kernels.h"
#include "fusionrt/cuda_ext_kernels.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace fusionrt::cuda_ops {
namespace {

__global__ void k_dsv4_repeat_streams(const float* __restrict__ x, float* __restrict__ streams,
                                      int rows, int hc_mult, int H) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * hc_mult * H;
    if (idx >= total) return;
    const int h = static_cast<int>(idx % H);
    const int r = static_cast<int>(idx / (static_cast<int64_t>(hc_mult) * H));
    streams[idx] = x[static_cast<int64_t>(r) * H + h];
}

__global__ void k_dsv4_unweighted_rmsnorm(const float* __restrict__ x, float* __restrict__ out,
                                          int width, float eps) {
    const int row = blockIdx.x;
    const float* src = x + static_cast<int64_t>(row) * width;
    float* dst = out + static_cast<int64_t>(row) * width;
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_reduce_sum(ss, red) / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i] * inv;
}

__global__ void k_dsv4_mhc_pre(const float* __restrict__ proj, const float* __restrict__ base,
                               const float* __restrict__ scale, const float* __restrict__ streams,
                               float* __restrict__ collapsed, float* __restrict__ post_out,
                               float* __restrict__ comb_out,
                               int hc_mult, int H, int sinkhorn_iters, float hc_eps) {
    const int row = blockIdx.x;
    const int pstride = (2 + hc_mult) * hc_mult;
    __shared__ float s_pre[16];
    __shared__ float s_post[16];
    __shared__ float s_comb[256];  // up to hc_mult=16

    if (threadIdx.x == 0) {
        const float* p = proj + static_cast<int64_t>(row) * pstride;
        const float pre_s = scale[0], post_s = scale[1], comb_s = scale[2];
        for (int i = 0; i < hc_mult; ++i) {
            const float pv = p[i] * pre_s + base[i];
            s_pre[i] = 1.0f / (1.0f + expf(-pv)) + hc_eps;
            const float qv = p[hc_mult + i] * post_s + base[hc_mult + i];
            s_post[i] = 2.0f / (1.0f + expf(-qv));
        }
        // Softmax over last dim + hc_eps
        for (int i = 0; i < hc_mult; ++i) {
            float mx = -INFINITY;
            for (int j = 0; j < hc_mult; ++j) {
                const int idx = 2 * hc_mult + i * hc_mult + j;
                const float v = p[idx] * comb_s + base[idx];
                s_comb[i * hc_mult + j] = v;
                mx = fmaxf(mx, v);
            }
            float sum = 0.0f;
            for (int j = 0; j < hc_mult; ++j) {
                const float e = expf(s_comb[i * hc_mult + j] - mx);
                s_comb[i * hc_mult + j] = e;
                sum += e;
            }
            const float inv = 1.0f / sum;
            for (int j = 0; j < hc_mult; ++j) s_comb[i * hc_mult + j] = s_comb[i * hc_mult + j] * inv + hc_eps;
        }
        // Sinkhorn-Knopp: initial col norm, then (sinkhorn_iters - 1) x (row norm, col norm)
        auto col_norm = [&]() {
            for (int j = 0; j < hc_mult; ++j) {
                float cs = 0.0f;
                for (int i = 0; i < hc_mult; ++i) cs += s_comb[i * hc_mult + j];
                const float inv = 1.0f / (cs + hc_eps);
                for (int i = 0; i < hc_mult; ++i) s_comb[i * hc_mult + j] *= inv;
            }
        };
        auto row_norm = [&]() {
            for (int i = 0; i < hc_mult; ++i) {
                float rs = 0.0f;
                for (int j = 0; j < hc_mult; ++j) rs += s_comb[i * hc_mult + j];
                const float inv = 1.0f / (rs + hc_eps);
                for (int j = 0; j < hc_mult; ++j) s_comb[i * hc_mult + j] *= inv;
            }
        };
        if (sinkhorn_iters > 0) {
            col_norm();
            for (int it = 0; it < sinkhorn_iters - 1; ++it) {
                row_norm();
                col_norm();
            }
        }
        float* po = post_out + static_cast<int64_t>(row) * hc_mult;
        float* co = comb_out + static_cast<int64_t>(row) * hc_mult * hc_mult;
        for (int i = 0; i < hc_mult; ++i) po[i] = s_post[i];
        for (int i = 0; i < hc_mult * hc_mult; ++i) co[i] = s_comb[i];
    }
    __syncthreads();

    const float* st = streams + static_cast<int64_t>(row) * hc_mult * H;
    float* dst = collapsed + static_cast<int64_t>(row) * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < hc_mult; ++n) acc = fmaf(s_pre[n], st[static_cast<int64_t>(n) * H + h], acc);
        dst[h] = acc;
    }
}

__global__ void k_dsv4_mhc_post(const float* __restrict__ streams_in, const float* __restrict__ block_out,
                                const float* __restrict__ post, const float* __restrict__ comb,
                                float* __restrict__ streams_out, int hc_mult, int H) {
    const int row = blockIdx.x;
    const float* sin_r = streams_in + static_cast<int64_t>(row) * hc_mult * H;
    const float* bo = block_out + static_cast<int64_t>(row) * H;
    const float* pr = post + static_cast<int64_t>(row) * hc_mult;
    const float* cr = comb + static_cast<int64_t>(row) * hc_mult * hc_mult;
    float* sout_r = streams_out + static_cast<int64_t>(row) * hc_mult * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float bval = bo[h];
        for (int k = 0; k < hc_mult; ++k) {
            float acc = pr[k] * bval;
            // Transposed comb: sum_j comb[j, k] * streams_in[j, h]
            for (int j = 0; j < hc_mult; ++j)
                acc = fmaf(cr[j * hc_mult + k], sin_r[static_cast<int64_t>(j) * H + h], acc);
            sout_r[static_cast<int64_t>(k) * H + h] = acc;
        }
    }
}

__global__ void k_dsv4_mhc_head(const float* __restrict__ mixes, const float* __restrict__ base,
                                const float* __restrict__ scale, const float* __restrict__ streams,
                                float* __restrict__ out, int hc_mult, int H, float hc_eps) {
    const int row = blockIdx.x;
    __shared__ float s_pre[16];
    if (threadIdx.x == 0) {
        const float sc = scale[0];
        const float* m = mixes + static_cast<int64_t>(row) * hc_mult;
        for (int n = 0; n < hc_mult; ++n) {
            const float v = m[n] * sc + base[n];
            s_pre[n] = 1.0f / (1.0f + expf(-v)) + hc_eps;
        }
    }
    __syncthreads();
    const float* st = streams + static_cast<int64_t>(row) * hc_mult * H;
    float* dst = out + static_cast<int64_t>(row) * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < hc_mult; ++n) acc = fmaf(s_pre[n], st[static_cast<int64_t>(n) * H + h], acc);
        dst[h] = acc;
    }
}

__global__ void k_dsv4_trailing_rope(float* __restrict__ x, const float* __restrict__ inv_freq,
                                     int heads, int head_dim, int rope_dim, int start_pos, float sin_sign) {
    const int row = blockIdx.x / heads;
    const int pos = start_pos + row;
    float* vec = x + static_cast<int64_t>(blockIdx.x) * head_dim + (head_dim - rope_dim);
    const int pairs = rope_dim / 2;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        sincosf(static_cast<float>(pos) * inv_freq[p], &s, &c);
        s *= sin_sign;
        const float x0 = vec[2 * p];
        const float x1 = vec[2 * p + 1];
        vec[2 * p] = x0 * c - x1 * s;
        vec[2 * p + 1] = x0 * s + x1 * c;
    }
}

__global__ void k_dsv4_compress_windows(
    const float* __restrict__ win_kv, const float* __restrict__ win_gate,
    const float* __restrict__ overlap_kv, const float* __restrict__ overlap_gate,
    const float* __restrict__ pos_bias, const float* __restrict__ kv_norm_w,
    const float* __restrict__ inv_freq, float* __restrict__ comp_kv_out,
    int ratio, int dim, int rope_dim, int first_win_pos, bool overlap, bool has_prior_overlap, float eps) {
    const int w = blockIdx.x;
    const int raw_dim = overlap ? 2 * dim : dim;
    const int slots = overlap ? 2 * ratio : ratio;
    extern __shared__ float smem[];  // [dim]
    __shared__ float red[32];

    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        // Compute max gate across slots for numerical stability
        float mx = -INFINITY;
        for (int s = 0; s < slots; ++s) {
            float g = -INFINITY;
            if (!overlap) {
                const int64_t off = (static_cast<int64_t>(w) * ratio + s) * raw_dim + d;
                g = win_gate[off] + pos_bias[static_cast<int64_t>(s) * raw_dim + d];
            } else if (s < ratio) {
                if (w > 0) {
                    const int64_t off = (static_cast<int64_t>(w - 1) * ratio + s) * raw_dim + d;
                    g = win_gate[off] + pos_bias[static_cast<int64_t>(s) * raw_dim + d];
                } else if (has_prior_overlap) {
                    // overlap_gate already includes pos_bias[:, :dim]
                    g = overlap_gate[static_cast<int64_t>(s) * dim + d];
                }
            } else {
                const int j = s - ratio;
                const int64_t off = (static_cast<int64_t>(w) * ratio + j) * raw_dim + (dim + d);
                g = win_gate[off] + pos_bias[static_cast<int64_t>(j) * raw_dim + (dim + d)];
            }
            mx = fmaxf(mx, g);
        }
        float sum_w = 0.0f, acc = 0.0f;
        for (int s = 0; s < slots; ++s) {
            float g = -INFINITY, kv_v = 0.0f;
            if (!overlap) {
                const int64_t off = (static_cast<int64_t>(w) * ratio + s) * raw_dim + d;
                g = win_gate[off] + pos_bias[static_cast<int64_t>(s) * raw_dim + d];
                kv_v = win_kv[off];
            } else if (s < ratio) {
                if (w > 0) {
                    const int64_t off = (static_cast<int64_t>(w - 1) * ratio + s) * raw_dim + d;
                    g = win_gate[off] + pos_bias[static_cast<int64_t>(s) * raw_dim + d];
                    kv_v = win_kv[off];
                } else if (has_prior_overlap) {
                    g = overlap_gate[static_cast<int64_t>(s) * dim + d];
                    kv_v = overlap_kv[static_cast<int64_t>(s) * dim + d];
                }
            } else {
                const int j = s - ratio;
                const int64_t off = (static_cast<int64_t>(w) * ratio + j) * raw_dim + (dim + d);
                g = win_gate[off] + pos_bias[static_cast<int64_t>(j) * raw_dim + (dim + d)];
                kv_v = win_kv[off];
            }
            if (g != -INFINITY) {
                const float e = expf(g - mx);
                sum_w += e;
                acc = fmaf(e, kv_v, acc);
            }
        }
        const float pooled = sum_w > 0.0f ? acc / sum_w : 0.0f;
        smem[d] = pooled;
        ss = fmaf(pooled, pooled, ss);
    }
    const float inv = rsqrtf(block_reduce_sum(ss, red) / static_cast<float>(dim) + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        smem[d] = smem[d] * inv * (kv_norm_w ? kv_norm_w[d] : 1.0f);
    }
    __syncthreads();
    float* dst = comp_kv_out + static_cast<int64_t>(w) * dim;
    const int nope = dim - rope_dim;
    for (int d = threadIdx.x; d < nope; d += blockDim.x) dst[d] = smem[d];
    const int pos = first_win_pos + w * ratio;
    const int pairs = rope_dim / 2;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        sincosf(static_cast<float>(pos) * inv_freq[p], &s, &c);
        const float x0 = smem[nope + 2 * p];
        const float x1 = smem[nope + 2 * p + 1];
        dst[nope + 2 * p] = x0 * c - x1 * s;
        dst[nope + 2 * p + 1] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ uint32_t dsv4_f2u(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void k_dsv4_csa_score_topk(
    const float* __restrict__ q_idx, const float* __restrict__ comp_kv, const float* __restrict__ weights,
    float* __restrict__ score_scratch, int32_t* __restrict__ topk_out,
    int n_heads, int head_dim, int comp_len, int topk, int compress_rate, int start_pos) {
    const int row = blockIdx.x;
    const int pos = start_pos + row;
    const int causal_c = min(comp_len, (pos + 1) / compress_rate);
    int32_t* out = topk_out + static_cast<int64_t>(row) * topk;
    if (causal_c <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) out[i] = i < causal_c ? i : -1;
        return;
    }
    float* sc = score_scratch + static_cast<int64_t>(row) * comp_len;
    const float* qr = q_idx + static_cast<int64_t>(row) * n_heads * head_dim;
    const float* wr = weights + static_cast<int64_t>(row) * n_heads;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));
    const float w_scale = rsqrtf(static_cast<float>(n_heads));
    for (int t = threadIdx.x; t < causal_c; t += blockDim.x) {
        const float* kt = comp_kv + static_cast<int64_t>(t) * head_dim;
        float total = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = qr + static_cast<int64_t>(h) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot = fmaf(qh[d], kt[d], dot);
            total = fmaf(wr[h] * w_scale, fmaxf(0.0f, dot) * q_scale, total);
        }
        sc[t] = total;
    }
    __syncthreads();
    // Exact 32-bit ordered-uint32 threshold topk
    __shared__ uint32_t warp_sums[8];
    __shared__ uint32_t s_total;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        uint32_t c = 0u;
        for (int t = threadIdx.x; t < causal_c; t += blockDim.x) {
            if (dsv4_f2u(sc[t]) >= mid) ++c;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
        if (lane == 0) warp_sums[warp] = c;
        __syncthreads();
        if (warp == 0) {
            uint32_t v = lane < n_warps ? warp_sums[lane] : 0u;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) s_total = v;
        }
        __syncthreads();
        if (s_total >= static_cast<uint32_t>(topk)) lo = mid;
    }
    __shared__ int s_out;
    if (threadIdx.x == 0) s_out = 0;
    __syncthreads();
    for (int t = threadIdx.x; t < causal_c; t += blockDim.x) {
        if (dsv4_f2u(sc[t]) > lo) {
            const int p = atomicAdd(&s_out, 1);
            if (p < topk) out[p] = t;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < causal_c; t += blockDim.x) {
        if (dsv4_f2u(sc[t]) == lo) {
            const int p = atomicAdd(&s_out, 1);
            if (p < topk) out[p] = t;
        }
    }
}

__global__ void k_dsv4_attention(
    const float* __restrict__ q, const float* __restrict__ main_kv, const float* __restrict__ comp_kv,
    const float* __restrict__ sinks, const int32_t* __restrict__ csa_topk,
    float* __restrict__ out, int heads, int head_dim, int start_pos, int sliding_window,
    int layer_kind, int compress_rate, int comp_len, int csa_topk_k, float scale) {
    const int row = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const int pos = start_pos + row;
    const float* qv = q + static_cast<int64_t>(blockIdx.x) * head_dim;
    extern __shared__ float smem[];
    float* q_sh = smem;
    float* acc = q_sh + head_dim;
    __shared__ float red[32];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d] = qv[d];
        acc[d] = 0.0f;
    }
    __syncthreads();

    float peak = sinks ? sinks[head] : -INFINITY;
    float mass = sinks ? 1.0f : 0.0f;

    auto attend_vec = [&](const float* kv) {
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dot = fmaf(q_sh[d], kv[d], dot);
        const float score = block_reduce_sum(dot, red) * scale;
        const float next_peak = fmaxf(peak, score);
        const float keep = peak == -INFINITY ? 0.0f : expf(peak - next_peak);
        const float add = expf(score - next_peak);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) acc[d] = fmaf(add, kv[d], keep * acc[d]);
        mass = fmaf(keep, mass, add);
        peak = next_peak;
        __syncthreads();
    };

    // 1. Sliding window main K=V
    const int first_kv = sliding_window > 0 ? max(0, pos - sliding_window + 1) : 0;
    for (int t = first_kv; t <= pos; ++t) {
        attend_vec(main_kv + static_cast<int64_t>(t) * head_dim);
    }

    // 2. Compressed K=V (HCA or CSA)
    if (layer_kind == 1 && comp_kv && compress_rate > 0 && comp_len > 0) {
        const int causal_c = min(comp_len, (pos + 1) / compress_rate);
        for (int w = 0; w < causal_c; ++w) {
            attend_vec(comp_kv + static_cast<int64_t>(w) * head_dim);
        }
    } else if (layer_kind == 2 && comp_kv && csa_topk && csa_topk_k > 0 && comp_len > 0) {
        const int32_t* idx = csa_topk + static_cast<int64_t>(row) * csa_topk_k;
        for (int k = 0; k < csa_topk_k; ++k) {
            const int w = idx[k];
            if (w >= 0 && w < comp_len) attend_vec(comp_kv + static_cast<int64_t>(w) * head_dim);
        }
    }

    float* dst = out + static_cast<int64_t>(blockIdx.x) * head_dim;
    const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = acc[d] * inv;
}

template <typename W>
__global__ void k_dsv4_grouped_linear(const float* __restrict__ x, const W* __restrict__ w, float* __restrict__ out,
                                      int o_groups, int in_per_group, int out_per_group) {
    const int total_out = o_groups * out_per_group;
    const int row = blockIdx.x / total_out;
    const int oc = blockIdx.x % total_out;
    const int grp = oc / out_per_group;
    const float* x_grp = x + (static_cast<int64_t>(row) * o_groups + grp) * in_per_group;
    const W* w_row = w + static_cast<int64_t>(oc) * in_per_group;
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    for (int i = lane; i < in_per_group; i += 32) {
        float wv;
        if constexpr (std::is_same_v<W, float>) wv = w_row[i];
        else if constexpr (std::is_same_v<W, half>) wv = __half2float(w_row[i]);
        else wv = __bfloat162float(w_row[i]);
        acc = fmaf(x_grp[i], wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[static_cast<int64_t>(row) * total_out + oc] = acc;
}

__global__ void k_dsv4_route(const float* __restrict__ logits, const float* __restrict__ bias,
                             const int32_t* __restrict__ tid2eid, const int32_t* __restrict__ token_ids,
                             int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
                             int E, int K, int scoring_mode, float scale) {
    const int row = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* lg = logits + static_cast<int64_t>(row) * E;
    int32_t* ids_out = topk_ids + static_cast<int64_t>(row) * K;
    float* w_out = topk_weights + static_cast<int64_t>(row) * K;

    auto score_of = [&](int e, float mx, float sm_sum) -> float {
        const float v = lg[e];
        if (scoring_mode == 0) {
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            return sqrtf(fmaxf(0.0f, sp));
        }
        if (scoring_mode == 1) return 1.0f / (1.0f + expf(-v));
        return expf(v - mx) / sm_sum;
    };
    float mx = -INFINITY, sm_sum = 0.0f;
    if (scoring_mode == 2) {
        for (int e = 0; e < E; ++e) mx = fmaxf(mx, lg[e]);
        for (int e = 0; e < E; ++e) sm_sum += expf(lg[e] - mx);
    }

    if (tid2eid && token_ids) {
        const int tid = token_ids[row];
        const int32_t* row_eids = tid2eid + static_cast<int64_t>(tid) * K;
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int eid = row_eids[k];
            const int safe_eid = (eid >= 0 && eid < E) ? eid : 0;
            ids_out[k] = safe_eid;
            const float s = (eid >= 0 && eid < E) ? score_of(safe_eid, mx, sm_sum) : 0.0f;
            w_out[k] = s;
            wsum += s;
        }
        const float inv = scale / (wsum + 1e-20f);
        for (int k = 0; k < K; ++k) w_out[k] *= inv;
        return;
    }

    // Top-K selection over score + bias
    float best_val[16];
    int best_idx[16];
    for (int k = 0; k < K; ++k) { best_val[k] = -INFINITY; best_idx[k] = 0; }
    for (int e = 0; e < E; ++e) {
        const float s = score_of(e, mx, sm_sum) + (bias ? bias[e] : 0.0f);
        int min_k = 0;
        for (int k = 1; k < K; ++k) if (best_val[k] < best_val[min_k]) min_k = k;
        if (s > best_val[min_k]) {
            best_val[min_k] = s;
            best_idx[min_k] = e;
        }
    }
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        ids_out[k] = best_idx[k];
        const float s = score_of(best_idx[k], mx, sm_sum);
        w_out[k] = s;
        wsum += s;
    }
    const float inv = scale / (wsum + 1e-20f);
    for (int k = 0; k < K; ++k) w_out[k] *= inv;
}

__global__ void k_dsv4_clamped_swiglu(const float* __restrict__ gate_up, float* __restrict__ out,
                                      int rows, int inter, float limit) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * inter;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / inter);
    const int c = static_cast<int>(idx % inter);
    const float* row = gate_up + static_cast<int64_t>(r) * (2 * inter);
    float g = row[c];
    float u = row[inter + c];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[idx] = (g / (1.0f + expf(-g))) * u;
}

}  // namespace

void dsv4_repeat_streams_f32(const float* x, float* streams, int rows, int hc_mult, int H, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * hc_mult * H;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dsv4_repeat_streams<<<blocks, threads, 0, stream>>>(x, streams, rows, hc_mult, H);
}

void dsv4_unweighted_rmsnorm_f32(const float* x, float* out, int rows, int width, float eps, cudaStream_t stream) {
    k_dsv4_unweighted_rmsnorm<<<rows, 256, 0, stream>>>(x, out, width, eps);
}

void dsv4_mhc_pre_f32(const float* proj, const float* base, const float* scale, const float* streams,
                      float* collapsed, float* post_out, float* comb_out,
                      int rows, int hc_mult, int H, int sinkhorn_iters, float hc_eps, cudaStream_t stream) {
    if (hc_mult < 1 || hc_mult > 16 || sinkhorn_iters < 0)
        throw std::invalid_argument("DeepSeek-V4 mHC pre requires 1 <= hc_mult <= 16 and sinkhorn_iters >= 0");
    k_dsv4_mhc_pre<<<rows, 256, 0, stream>>>(proj, base, scale, streams, collapsed, post_out, comb_out,
                                             hc_mult, H, sinkhorn_iters, hc_eps);
}

void dsv4_mhc_post_f32(const float* streams_in, const float* block_out, const float* post, const float* comb,
                       float* streams_out, int rows, int hc_mult, int H, cudaStream_t stream) {
    k_dsv4_mhc_post<<<rows, 256, 0, stream>>>(streams_in, block_out, post, comb, streams_out, hc_mult, H);
}

void dsv4_mhc_head_f32(const float* mixes, const float* base, const float* scale, const float* streams,
                       float* out, int rows, int hc_mult, int H, float hc_eps, cudaStream_t stream) {
    if (hc_mult < 1 || hc_mult > 16)
        throw std::invalid_argument("DeepSeek-V4 mHC head requires 1 <= hc_mult <= 16");
    k_dsv4_mhc_head<<<rows, 256, 0, stream>>>(mixes, base, scale, streams, out, hc_mult, H, hc_eps);
}

void dsv4_trailing_rope_f32(float* x, const float* inv_freq, int rows, int heads, int head_dim, int rope_dim,
                            int start_pos, float sin_sign, cudaStream_t stream) {
    if (rope_dim <= 0 || !inv_freq) return;
    k_dsv4_trailing_rope<<<rows * heads, 128, 0, stream>>>(x, inv_freq, heads, head_dim, rope_dim, start_pos, sin_sign);
}

void dsv4_compress_windows_f32(const float* win_kv, const float* win_gate,
                               const float* overlap_kv, const float* overlap_gate,
                               const float* pos_bias, const float* kv_norm_w, const float* inv_freq,
                               float* comp_kv_out,
                               int n_windows, int ratio, int dim, int rope_dim,
                               int first_win_pos, bool overlap, bool has_prior_overlap,
                               float eps, cudaStream_t stream) {
    if (n_windows <= 0) return;
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    k_dsv4_compress_windows<<<n_windows, 256, smem, stream>>>(
        win_kv, win_gate, overlap_kv, overlap_gate, pos_bias, kv_norm_w, inv_freq, comp_kv_out,
        ratio, dim, rope_dim, first_win_pos, overlap, has_prior_overlap, eps);
}

namespace {
__global__ void k_dsv4_save_overlap(const float* __restrict__ win_kv, const float* __restrict__ win_gate,
                                    const float* __restrict__ pos_bias,
                                    float* __restrict__ overlap_kv_out, float* __restrict__ overlap_gate_out,
                                    int last_w, int ratio, int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(ratio) * dim;
    if (idx >= total) return;
    const int s = static_cast<int>(idx / dim);
    const int d = static_cast<int>(idx % dim);
    const int64_t src_off = (static_cast<int64_t>(last_w) * ratio + s) * (2 * dim) + d;
    overlap_kv_out[idx] = win_kv[src_off];
    overlap_gate_out[idx] = win_gate[src_off] + pos_bias[static_cast<int64_t>(s) * (2 * dim) + d];
}
}  // namespace

void dsv4_save_overlap_f32(const float* win_kv, const float* win_gate, const float* pos_bias,
                           float* overlap_kv_out, float* overlap_gate_out,
                           int last_w, int ratio, int dim, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(ratio) * dim;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dsv4_save_overlap<<<blocks, threads, 0, stream>>>(
        win_kv, win_gate, pos_bias, overlap_kv_out, overlap_gate_out, last_w, ratio, dim);
}

void dsv4_csa_indexer_topk_f32(const float* q_idx, const float* comp_kv, const float* weights,
                               float* score_scratch, int32_t* topk_out,
                               int rows, int n_heads, int head_dim, int comp_len,
                               int topk, int compress_rate, int start_pos, cudaStream_t stream) {
    k_dsv4_csa_score_topk<<<rows, 256, 0, stream>>>(
        q_idx, comp_kv, weights, score_scratch, topk_out,
        n_heads, head_dim, comp_len, topk, compress_rate, start_pos);
}

void dsv4_attention_f32(const float* q, const float* main_kv, const float* comp_kv,
                        const float* sinks, const int32_t* csa_topk,
                        float* out, int rows, int heads, int head_dim,
                        int start_pos, int sliding_window,
                        int layer_kind, int compress_rate, int comp_len, int csa_topk_k,
                        float scale, cudaStream_t stream) {
    const size_t smem = 2 * static_cast<size_t>(head_dim) * sizeof(float);
    k_dsv4_attention<<<rows * heads, 256, smem, stream>>>(
        q, main_kv, comp_kv, sinks, csa_topk, out, heads, head_dim, start_pos, sliding_window,
        layer_kind, compress_rate, comp_len, csa_topk_k, scale);
}

void dsv4_grouped_linear_f32(const float* x, const Tensor& weight, float* out,
                             int rows, int o_groups, int in_per_group, int out_per_group, cudaStream_t stream) {
    if (rows <= 0 || o_groups <= 0 || in_per_group <= 0 || out_per_group <= 0)
        throw std::invalid_argument("Invalid DeepSeek-V4 grouped linear dimensions");
    const int blocks = rows * o_groups * out_per_group;
    if (weight.dtype == DType::F32) {
        k_dsv4_grouped_linear<float><<<blocks, 32, 0, stream>>>(x, weight.ptr<float>(), out, o_groups, in_per_group, out_per_group);
    } else if (weight.dtype == DType::F16) {
        k_dsv4_grouped_linear<half><<<blocks, 32, 0, stream>>>(x, weight.ptr<half>(), out, o_groups, in_per_group, out_per_group);
    } else if (weight.dtype == DType::BF16) {
        k_dsv4_grouped_linear<__nv_bfloat16><<<blocks, 32, 0, stream>>>(x, weight.ptr<__nv_bfloat16>(), out, o_groups, in_per_group, out_per_group);
    } else {
        throw std::invalid_argument("Unsupported dtype for DeepSeek-V4 grouped o_a_proj");
    }
}

void dsv4_route_f32(const float* logits, const float* bias, const int32_t* tid2eid, const int32_t* token_ids,
                    int32_t* topk_ids, float* topk_weights,
                    int rows, int num_experts, int top_k, int scoring_mode,
                    float routed_scaling_factor, cudaStream_t stream) {
    if (top_k < 1 || top_k > 16 || num_experts < top_k)
        throw std::invalid_argument("DeepSeek-V4 router requires 1 <= top_k <= 16 and num_experts >= top_k");
    k_dsv4_route<<<rows, 32, 0, stream>>>(logits, bias, tid2eid, token_ids, topk_ids, topk_weights,
                                          num_experts, top_k, scoring_mode, routed_scaling_factor);
}

void dsv4_clamped_swiglu_f32(const float* gate_up, float* out, int rows, int inter, float limit, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * inter;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dsv4_clamped_swiglu<<<blocks, threads, 0, stream>>>(gate_up, out, rows, inter, limit);
}

}  // namespace fusionrt::cuda_ops
