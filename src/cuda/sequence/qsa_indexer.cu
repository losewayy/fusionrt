#include <climits>
#include "qsa_attention.h"
#include "../qwen4_prefill_policy.h"
#include "../cuda_common.cuh"
#include "attention_common.cuh"
#include "attention_mma.cuh"
#include "qsa_indexer_mma.cuh"
#include "qsa_verify_select.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace fusionrt::cuda_ops {

namespace {

constexpr int kQsaTopKMax = 64;
constexpr int kQsaLargeTopKMax = 512;
static_assert(kQsaLargeTopKMax <= kQsaVerifyThreads);
constexpr int kQsaIndexerThreads = 256;
constexpr int kQsaScoreWarps = 8;

int qsa_round_threads(int dim) {
    const int rounded = ((dim + 31) / 32) * 32;
    return std::min(256, std::max(32, rounded));
}

// -----------------------------------------------------------------------------
// Micro-block pooling of index keys (mean -> optional RMSNorm -> RoPE)
// -----------------------------------------------------------------------------
__device__ __forceinline__ int qsa_mrope_axis(int pair, CudaMultimodalRope mrope) {
    const int axis = pair % 3;
    const int limit = axis == 0 ? mrope.temporal_pairs : axis == 1 ? mrope.height_pairs : mrope.width_pairs;
    return pair / 3 < limit ? axis : 3;
}

template <bool HasNorm, bool HasMrope>
__global__ void k_qsa_pool(const float* __restrict__ raw, float* __restrict__ pooled,
                           const float* __restrict__ norm_w, int index_dim, int rope_dim,
                           float eps, bool offset_norm, float rope_theta, int block_offset,
                           CudaMultimodalRope mrope, int leading_tokens, CudaMultimodalRope pending) {
    extern __shared__ float smem[];
    float* vec = smem;               // [index_dim]
    float* red = smem + index_dim;   // [32]

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t src = static_cast<int64_t>(b) * kQsaBlockTokens * index_dim;

    for (int i = tid; i < index_dim; i += blockDim.x) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < kQsaBlockTokens; ++t) s += raw[src + static_cast<int64_t>(t) * index_dim + i];
        vec[i] = s * (1.0f / static_cast<float>(kQsaBlockTokens));
    }
    __syncthreads();

    if constexpr (HasNorm) {
        float sq = 0.0f;
        for (int i = tid; i < index_dim; i += blockDim.x) {
            const float v = vec[i];
            sq += v * v;
        }
        const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(index_dim) + eps);
        for (int i = tid; i < index_dim; i += blockDim.x) {
            const float w = offset_norm ? 1.0f + norm_w[i] : norm_w[i];
            vec[i] = vec[i] * inv * w;
        }
        __syncthreads();
    }

    const int half = rope_dim >> 1;
    if (half > 0) {
        const int block = block_offset + b;
        for (int p = tid; p < half; p += blockDim.x) {
            int pos = block;
            if constexpr (HasMrope) {
                const int row = b * kQsaBlockTokens - leading_tokens;
                const auto rope = row < 0 ? pending : mrope;
                const int token_pos = rope.positions
                    ? rope.positions[4 * max(0, row) + qsa_mrope_axis(p, rope)]
                    : block * kQsaBlockTokens + rope.offset;
                pos = token_pos / kQsaBlockTokens;
            }
            const float freq = powf(rope_theta, -static_cast<float>(2 * p) / static_cast<float>(rope_dim));
            const float angle = static_cast<float>(pos) * freq;
            float sn = 0.0f, cs = 0.0f;
            sincosf(angle, &sn, &cs);
            const float x0 = vec[p];
            const float x1 = vec[p + half];
            vec[p] = x0 * cs - x1 * sn;
            vec[p + half] = x0 * sn + x1 * cs;
        }
        __syncthreads();
    }

    float* dst = pooled + static_cast<int64_t>(b) * index_dim;
    for (int i = tid; i < index_dim; i += blockDim.x) dst[i] = vec[i];
}

template <bool HasNorm, bool HasMrope>
__global__ void k_qsa_append_and_pool_m1(const float* __restrict__ raw_k, float* __restrict__ pooled_k,
                                         float* __restrict__ raw_tail_k, const float* __restrict__ norm_w,
                                         const int* __restrict__ pos_dev, int start_pos, int block_tokens,
                                         int index_dim, int rope_dim, float eps, bool offset_norm,
                                         float rope_theta, CudaMultimodalRope mrope, int32_t* group_positions) {
    extern __shared__ float smem[];
    float* vec = smem;               // [index_dim]
    float* red = smem + index_dim;   // [32]

    const int tid = threadIdx.x;
    const int pos_cur = pos_dev ? *pos_dev : start_pos;
    const int tail_len = pos_cur % block_tokens;
    const int block_offset = pos_cur / block_tokens;

    if constexpr (HasMrope) {
        if (tail_len == 0 && group_positions && tid < 4)
            group_positions[tid] = mrope.positions ? mrope.positions[tid] : pos_cur + mrope.offset;
    }
    for (int i = tid; i < index_dim; i += blockDim.x) {
        raw_tail_k[static_cast<int64_t>(tail_len) * index_dim + i] = raw_k[i];
    }
    __syncthreads();
    if (tail_len + 1 != block_tokens) return;

    const float inv_bt = 1.0f / static_cast<float>(block_tokens);
    for (int i = tid; i < index_dim; i += blockDim.x) {
        float s = 0.0f;
        for (int t = 0; t < block_tokens; ++t) s += raw_tail_k[static_cast<int64_t>(t) * index_dim + i];
        vec[i] = s * inv_bt;
    }
    __syncthreads();

    if constexpr (HasNorm) {
        float sq = 0.0f;
        for (int i = tid; i < index_dim; i += blockDim.x) {
            const float v = vec[i];
            sq += v * v;
        }
        const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(index_dim) + eps);
        for (int i = tid; i < index_dim; i += blockDim.x) {
            const float w = offset_norm ? 1.0f + norm_w[i] : norm_w[i];
            vec[i] = vec[i] * inv * w;
        }
        __syncthreads();
    }

    const int half = rope_dim >> 1;
    if (half > 0) {
        for (int p = tid; p < half; p += blockDim.x) {
            int pos = block_offset;
            if constexpr (HasMrope) {
                const int token_pos = group_positions ? group_positions[qsa_mrope_axis(p, mrope)]
                    : block_offset * block_tokens + mrope.offset;
                pos = token_pos / block_tokens;
            }
            const float freq = powf(rope_theta, -static_cast<float>(2 * p) / static_cast<float>(rope_dim));
            const float angle = static_cast<float>(pos) * freq;
            float sn = 0.0f, cs = 0.0f;
            sincosf(angle, &sn, &cs);
            const float x0 = vec[p];
            const float x1 = vec[p + half];
            vec[p] = x0 * cs - x1 * sn;
            vec[p + half] = x0 * sn + x1 * cs;
        }
        __syncthreads();
    }

    float* dst = pooled_k + static_cast<int64_t>(block_offset) * index_dim;
    for (int i = tid; i < index_dim; i += blockDim.x) dst[i] = vec[i];
}

// -----------------------------------------------------------------------------
// Shared indexer Top-K block selection
// -----------------------------------------------------------------------------
__device__ __forceinline__ bool qsa_better(float av, int ab, float bv, int bb) {
    if (ab < 0) return false;
    if (bb < 0) return true;
    return av > bv || (av == bv && ab < bb);
}

__device__ __forceinline__ float qsa_score_reference(
    const float* qrow, const float* krow, int index_heads, int index_dim, int lane, bool relu_scores) {
    float acc = 0.0f;

    if (index_dim <= 256) {
        float k_reg[8];
        int nr = 0;
        for (int d = lane; d < index_dim; d += 32, ++nr) k_reg[nr] = krow[d];
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = qrow + static_cast<int64_t>(h) * index_dim;
            float dot = 0.0f;
            int r = 0;
            for (int d = lane; d < index_dim; d += 32, ++r) dot = fmaf(qh[d], k_reg[r], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            acc += relu_scores ? fmaxf(0.0f, dot) : dot;
        }
    } else {
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = qrow + static_cast<int64_t>(h) * index_dim;
            float dot = 0.0f;
            for (int d = lane; d < index_dim; d += 32) dot = fmaf(qh[d], krow[d], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            acc += relu_scores ? fmaxf(0.0f, dot) : dot;
        }
    }
    return acc;
}

template<bool Fixed>
__global__ void __launch_bounds__(kQsaScoreWarps * 32)
k_qsa_score_blocks(const float* __restrict__ index_q, const float* __restrict__ pooled_k,
                   float* __restrict__ score_scratch, int index_heads, int index_dim,
                   int total_blocks, int start_pos, int top_k, float score_scale, bool relu_scores,
                   const int* __restrict__ pos_dev) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * kQsaScoreWarps + warp;
    const int m = blockIdx.y;

    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    int eligible = q_pos / kQsaBlockTokens;
    if (eligible > total_blocks) eligible = total_blocks;
    if (eligible <= top_k || b >= eligible) return;

    const float* qrow = index_q + static_cast<int64_t>(m) * index_heads * index_dim;
    const float* krow = pooled_k + static_cast<int64_t>(b) * index_dim;
    const float score = qsa_score_reference(qrow, krow, Fixed ? 4 : index_heads,
                                            Fixed ? 128 : index_dim, lane, relu_scores) * score_scale;
    if (lane == 0) {
        score_scratch[static_cast<int64_t>(m) * total_blocks + b] = score;
    }
}

__device__ __forceinline__ void qsa_hist_add(int* hist, int bin, bool active) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const unsigned mask = __match_any_sync(0xffffffffu, active ? bin : -1);
    if (active) {
        const int lane = threadIdx.x & 31;
        if (__ffs(mask) - 1 == lane) atomicAdd(&hist[bin], __popc(mask));
    }
#else
    if (active) atomicAdd(&hist[bin], 1);
#endif
}

__device__ __forceinline__ uint2 qsa_radix_cutoff(
    const float* scores, int eligible, int top_k, int* hist, int* s_digit, int* s_above) {
    const int t = threadIdx.x;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += kQsaIndexerThreads) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int base = 0; base < eligible; base += kQsaIndexerThreads) {
            const int b = base + t;
            const bool in_range = b < eligible;
            const uint32_t k = in_range ? qsa_order_key(scores[b]) : 0u;
            const bool match = in_range && ((k & hi_mask) == (prefix & hi_mask));
            qsa_hist_add(hist, static_cast<int>((k >> shift) & 255), match);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_k) break;
                cum += hist[d];
            }
            *s_digit = d;
            *s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(*s_digit) << shift;
        above = *s_above;
        __syncthreads();
    }

    return make_uint2(prefix, static_cast<unsigned>(above));
}

struct QsaScoreRefinement {
    const float* queries = nullptr;
    const float* keys = nullptr;
    const unsigned* magnitude = nullptr;
    int heads = 0;
    int dim = 0;
    float scale = 0.f;
    bool relu = false;
};

template <bool Refine>
__global__ void __launch_bounds__(kQsaIndexerThreads)
k_qsa_radix_topk(float* __restrict__ score_scratch, int32_t* __restrict__ topk_blocks,
                 int total_blocks, int start_pos, int top_k, QsaScoreRefinement refine = {},
                 const int* __restrict__ pos_dev = nullptr) {
    constexpr int kMaxCandBuf = 1024;
    __shared__ int hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_eq_warp[8];
    __shared__ int s_digit;
    __shared__ int s_above;
    __shared__ int s_cand[Refine ? kMaxCandBuf : 1];
    __shared__ float s_q[Refine ? 512 : 1];
    __shared__ float s_qnorm[Refine ? 8 : 1];

    const int m = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    int eligible = q_pos / kQsaBlockTokens;
    if (eligible > total_blocks) eligible = total_blocks;
    int32_t* dst = topk_blocks + static_cast<int64_t>(m) * top_k;

    if (eligible <= top_k) {
        for (int i = t; i < top_k; i += blockDim.x) dst[i] = i < eligible ? i : -1;
        return;
    }

    float* scores = score_scratch + static_cast<int64_t>(m) * total_blocks;
    auto cutoff = qsa_radix_cutoff(scores, eligible, top_k, hist, &s_digit, &s_above);

    if constexpr (Refine) {
        __shared__ int count;
        const int q_elems = refine.heads * refine.dim;
        const float* qrow = refine.queries + static_cast<size_t>(m) * q_elems;
        if (q_elems <= 512) {
            for (int i = t; i < q_elems; i += kQsaIndexerThreads) s_q[i] = qrow[i];
            __syncthreads();
            if (warp < refine.heads) {
                float sq = 0.0f;
                for (int d = lane; d < refine.dim; d += 32) {
                    const float v = s_q[warp * refine.dim + d];
                    sq += v * v;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if (lane == 0) s_qnorm[warp] = sqrtf(sq);
            }
        }
        if (t == 0) count = 0;
        __syncthreads();

        const unsigned pivot_bits = cutoff.x & 0x80000000u ? (cutoff.x & 0x7fffffffu) : ~cutoff.x;
        const float pivot = __uint_as_float(pivot_bits);
        float q_norm_sum = 0.0f;
        if (q_elems <= 512) {
            for (int h = 0; h < refine.heads; ++h) q_norm_sum += s_qnorm[h];
        } else {
            q_norm_sum = static_cast<float>(q_elems) * __uint_as_float(refine.magnitude[0]);
        }
        const float q_max = __uint_as_float(refine.magnitude[0]);
        const float k_norm = __uint_as_float(refine.magnitude[1]);
        const float max_sum = q_norm_sum * k_norm;
        // 3-product split-TF32 truncation + 128-element FP32 accumulation diff <= 2^-16 * max_sum;
        // factor 2^-14 adds ~4x headroom on both sides of the coarse cutoff pivot.
        const float band = fabsf(refine.scale) * max_sum * 0x1p-14f + 0x1p-119f;
        const bool rescore_all = !isfinite(band) || !isfinite(pivot) || !isfinite(q_max);

        for (int b = t; b < eligible; b += kQsaIndexerThreads) {
            if (rescore_all || fabsf(scores[b] - pivot) <= band) {
                const int slot = atomicAdd(&count, 1);
                if (slot < kMaxCandBuf) s_cand[slot] = b;
            }
        }
        __syncthreads();

        const int total_cand = count;
        if (total_cand > 0) {
            const float* qsrc = (q_elems <= 512) ? s_q : qrow;
            constexpr int warps = kQsaIndexerThreads / 32;
            if (total_cand <= kMaxCandBuf) {
                for (int i = warp; i < total_cand; i += warps) {
                    const int b = s_cand[i];
                    const float value = qsa_score_reference(qsrc, refine.keys + static_cast<size_t>(b) * refine.dim,
                                                            refine.heads, refine.dim, lane, refine.relu);
                    if (lane == 0) scores[b] = value * refine.scale;
                }
            } else {
                // Rare >kMaxCandBuf ties: process only matching blocks in kMaxCandBuf batches
                // without recomputing non-band candidates.
                int pos = 0;
                while (pos < eligible) {
                    if (t == 0) count = 0;
                    __syncthreads();
                    int next_pos = eligible;
                    for (int base = pos; base < eligible; base += kQsaIndexerThreads) {
                        if (base > pos && count + kQsaIndexerThreads > kMaxCandBuf) {
                            next_pos = base;
                            break;
                        }
                        const int b = base + t;
                        if (b < eligible && (rescore_all || fabsf(scores[b] - pivot) <= band)) {
                            const int slot = atomicAdd(&count, 1);
                            s_cand[slot] = b;
                        }
                        __syncthreads();
                    }
                    const int batch = count;
                    for (int i = warp; i < batch; i += warps) {
                        const int b = s_cand[i];
                        const float value = qsa_score_reference(qsrc, refine.keys + static_cast<size_t>(b) * refine.dim,
                                                                refine.heads, refine.dim, lane, refine.relu);
                        if (lane == 0) scores[b] = value * refine.scale;
                    }
                    __syncthreads();
                    pos = next_pos;
                }
            }
            __syncthreads();
            cutoff = qsa_radix_cutoff(scores, eligible, top_k, hist, &s_digit, &s_above);
        }
    }

    const uint32_t thr = cutoff.x;
    const int eq_budget = top_k - static_cast<int>(cutoff.y);
    int out_pos = 0;
    int eq_taken = 0;

    for (int base = 0; base < eligible; base += kQsaIndexerThreads) {
        if (out_pos >= top_k) break;
        const int b = base + t;
        const bool in_range = b < eligible;
        const uint32_t k = in_range ? qsa_order_key(scores[b]) : 0u;
        const bool is_gt = in_range && (k > thr);
        const bool is_eq = in_range && (k == thr) && (eq_taken < eq_budget);
        if (!__syncthreads_or(is_gt || is_eq)) continue;

        const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) s_eq_warp[warp] = __popc(eq_mask);
        __syncthreads();
        if (t == 0) {
            int sum = 0;
            for (int w = 0; w < 8; ++w) {
                const int c = s_eq_warp[w];
                s_eq_warp[w] = sum;
                sum += c;
            }
            s_digit = sum;
        }
        __syncthreads();

        const int eq_rank = eq_taken + s_eq_warp[warp] + __popc(eq_mask & ((1u << lane) - 1u));
        const bool take = is_gt || (is_eq && eq_rank < eq_budget);
        const unsigned take_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0) s_warp[warp] = __popc(take_mask);
        __syncthreads();
        if (t == 0) {
            int sum = 0;
            for (int w = 0; w < 8; ++w) {
                const int c = s_warp[w];
                s_warp[w] = sum;
                sum += c;
            }
            s_above = sum;
        }
        __syncthreads();

        if (take) {
            const int local_idx = s_warp[warp] + __popc(take_mask & ((1u << lane) - 1u));
            dst[out_pos + local_idx] = b;
        }
        out_pos += s_above;
        eq_taken += s_digit;
        __syncthreads();
    }
}

template <bool HasMrope>
__global__ void k_qsa_norm_rope_q(float* __restrict__ index_q, const float* __restrict__ norm_w,
                                  int index_heads, int index_dim, int rope_dim, float eps,
                                  float rope_theta, int start_pos, const int* __restrict__ pos_dev,
                                  CudaMultimodalRope mrope) {
    __shared__ float red[32];
    const int row = blockIdx.x;  // m * index_heads + h
    const int m = row / index_heads;
    const int tid = threadIdx.x;
    float* q = index_q + static_cast<int64_t>(row) * index_dim;
    float sq = 0.0f;
    for (int d = tid; d < index_dim; d += blockDim.x) sq += q[d] * q[d];
    const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(index_dim) + eps);
    for (int d = tid; d < index_dim; d += blockDim.x) q[d] = q[d] * inv * norm_w[d];
    __syncthreads();
    const int half = rope_dim >> 1;
    const int pos = (pos_dev ? *pos_dev : start_pos) + m;
    for (int p = tid; p < half; p += blockDim.x) {
        int rope_pos = pos;
        if constexpr (HasMrope)
            rope_pos = mrope.positions ? mrope.positions[4 * m + qsa_mrope_axis(p, mrope)] : pos + mrope.offset;
        const float freq = powf(rope_theta, -static_cast<float>(2 * p) / static_cast<float>(rope_dim));
        float sn = 0.0f, cs = 0.0f;
        sincosf(static_cast<float>(rope_pos) * freq, &sn, &cs);
        const float x0 = q[p], x1 = q[p + half];
        q[p] = x0 * cs - x1 * sn;
        q[p + half] = x0 * sn + x1 * cs;
    }
}

__global__ void k_qsa_indexer_topk(const float* __restrict__ index_q, const float* __restrict__ pooled_k,
                                   int32_t* __restrict__ topk_blocks, int index_heads, int index_dim,
                                   int total_blocks, int start_pos, int top_k, float score_scale,
                                   bool relu_scores) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float redv[32];
    __shared__ int redb[32];
    __shared__ int resb;
    __shared__ int sel[kQsaTopKMax];

    const int q_pos = start_pos + m;
    int eligible = q_pos / kQsaBlockTokens;
    if (eligible > total_blocks) eligible = total_blocks;

    if (tid < kQsaTopKMax) sel[tid] = -1;
    __syncthreads();

    const float* qrow = index_q + static_cast<int64_t>(m) * index_heads * index_dim;

    for (int r = 0; r < top_k; ++r) {
        float best_v = -INFINITY;
        int best_b = -1;
        for (int b = tid; b < eligible; b += blockDim.x) {
            bool used = false;
            for (int q = 0; q < r; ++q) {
                if (sel[q] == b) { used = true; break; }
            }
            if (used) continue;
            const float* krow = pooled_k + static_cast<int64_t>(b) * index_dim;
            float acc = 0.0f;
            for (int h = 0; h < index_heads; ++h) {
                const float* qh = qrow + static_cast<int64_t>(h) * index_dim;
                float dot = 0.0f;
                for (int d = 0; d < index_dim; ++d) dot = fmaf(qh[d], krow[d], dot);
                acc += relu_scores ? fmaxf(0.0f, dot) : dot;
            }
            const float score = acc * score_scale;
            if (qsa_better(score, b, best_v, best_b)) { best_v = score; best_b = b; }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int ob = __shfl_down_sync(0xFFFFFFFFu, best_b, off);
            if (qsa_better(ov, ob, best_v, best_b)) { best_v = ov; best_b = ob; }
        }
        if (lane == 0) { redv[wid] = best_v; redb[wid] = best_b; }
        __syncthreads();

        if (wid == 0) {
            float v = lane < nwarps ? redv[lane] : -INFINITY;
            int b = lane < nwarps ? redb[lane] : -1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
                const int ob = __shfl_down_sync(0xFFFFFFFFu, b, off);
                if (qsa_better(ov, ob, v, b)) { v = ov; b = ob; }
            }
            if (lane == 0) resb = b;
        }
        __syncthreads();

        if (tid == 0 && resb >= 0) sel[r] = resb;
        __syncthreads();
        if (resb < 0) break;
    }

    if (tid == 0) {
        int valid[kQsaTopKMax];
        int count = 0;
        for (int r = 0; r < top_k; ++r) {
            if (sel[r] >= 0) valid[count++] = sel[r];
        }
        for (int i = 1; i < count; ++i) {
            const int key = valid[i];
            int j = i - 1;
            while (j >= 0 && valid[j] > key) { valid[j + 1] = valid[j]; --j; }
            valid[j + 1] = key;
        }
        int32_t* dst = topk_blocks + static_cast<int64_t>(m) * top_k;
        for (int i = 0; i < top_k; ++i) dst[i] = i < count ? valid[i] : -1;
    }
}


}  // namespace

void qsa_pool_index_keys_f32(const float* raw_index_k, float* pooled_k,
                             const float* norm_w, int num_complete_blocks,
                             int index_dim, int rope_dim, float eps, bool offset_norm,
                             float rope_theta, int block_offset, cudaStream_t stream,
                             CudaMultimodalRope mrope, int leading_tokens, CudaMultimodalRope pending) {
    if (num_complete_blocks <= 0) return;
    if (!raw_index_k || !pooled_k) throw std::invalid_argument("QSA pooling requires input and output");
    if (index_dim <= 0) throw std::invalid_argument("QSA pooling requires index_dim > 0");
    if (rope_dim < 0 || rope_dim > index_dim)
        throw std::invalid_argument("QSA pooling requires 0 <= rope_dim <= index_dim");

    const int threads = qsa_round_threads(index_dim);
    const size_t smem_bytes = (static_cast<size_t>(index_dim) + 32) * sizeof(float);
    auto launch = [&]<bool HasNorm, bool HasMrope>() {
        constexpr auto kernel = k_qsa_pool<HasNorm, HasMrope>;
        if (smem_bytes > 48 * 1024)
            FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        kernel<<<num_complete_blocks, threads, smem_bytes, stream>>>(
            raw_index_k, pooled_k, norm_w, index_dim, rope_dim, eps, offset_norm, rope_theta, block_offset,
            mrope, leading_tokens, pending);
    };
    if (mrope.positions || mrope.offset || pending.positions || pending.offset) {
        if (norm_w) launch.template operator()<true, true>();
        else launch.template operator()<false, true>();
    } else if (norm_w) launch.template operator()<true, false>();
    else launch.template operator()<false, false>();
}

void qsa_append_and_pool_m1_f32(const float* raw_index_k, float* pooled_k, float* raw_tail_k,
                                const float* norm_w, const int* pos_dev, int start_pos,
                                int block_tokens, int index_dim, int rope_dim, float eps,
                                bool offset_norm, float rope_theta, cudaStream_t stream,
                                CudaMultimodalRope mrope, int32_t* group_positions) {
    if (!raw_index_k || !pooled_k || !raw_tail_k)
        throw std::invalid_argument("QSA M=1 pool requires raw, pooled and tail buffers");
    if (block_tokens <= 0 || index_dim <= 0)
        throw std::invalid_argument("QSA M=1 pool requires positive block_tokens and index_dim");
    if (rope_dim < 0 || rope_dim > index_dim)
        throw std::invalid_argument("QSA M=1 pool requires 0 <= rope_dim <= index_dim");
    if (mrope.positions && !group_positions)
        throw std::invalid_argument("QSA M=1 MRoPE requires persistent group positions");

    const int threads = qsa_round_threads(index_dim);
    const size_t smem_bytes = (static_cast<size_t>(index_dim) + 32) * sizeof(float);
    auto launch = [&]<bool HasNorm, bool HasMrope>() {
        constexpr auto kernel = k_qsa_append_and_pool_m1<HasNorm, HasMrope>;
        if (smem_bytes > 48 * 1024)
            FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        kernel<<<1, threads, smem_bytes, stream>>>(
            raw_index_k, pooled_k, raw_tail_k, norm_w, pos_dev, start_pos, block_tokens,
            index_dim, rope_dim, eps, offset_norm, rope_theta, mrope, group_positions);
    };
    if (mrope.offset || group_positions) {
        if (norm_w) launch.template operator()<true, true>();
        else launch.template operator()<false, true>();
    } else if (norm_w) launch.template operator()<true, false>();
    else launch.template operator()<false, false>();
}

void qsa_indexer_topk_f32(const float* index_q, const float* pooled_k,
                          int32_t* topk_blocks, int M, int index_heads, int index_dim,
                          int total_blocks, int start_pos, int top_k, float score_scale,
                          cudaStream_t stream, bool relu_scores, float* score_scratch, unsigned* magnitude_scratch,
                          const int* pos_dev) {
    if (M == 0) return;
    if (M < 0 || start_pos < 0) throw std::invalid_argument("QSA indexer requires M >= 0 and start_pos >= 0");
    if (index_heads <= 0 || index_dim <= 0) throw std::invalid_argument("QSA indexer requires positive head/dim");
    if (total_blocks < 0) throw std::invalid_argument("QSA indexer requires total_blocks >= 0");
    if (top_k < 1 || top_k > kQsaLargeTopKMax) throw std::invalid_argument("QSA indexer requires 1 <= top_k <= 512");
    if (!index_q || !pooled_k || !topk_blocks) throw std::invalid_argument("QSA indexer requires all buffers");

    if (top_k > kQsaTopKMax || score_scratch != nullptr || pos_dev != nullptr) {
        if (!score_scratch) throw std::invalid_argument("QSA indexer with top_k > 64 or pos_dev requires score_scratch");
        const int max_q_pos = start_pos + M - 1;
        const int max_eligible = pos_dev ? total_blocks : std::min(max_q_pos / kQsaBlockTokens, total_blocks);
        const bool verify = pos_dev && M >= 2 && M <= 8;
        if (max_eligible > top_k) {
            int device = 0;
            int major = 0;
            if (!pos_dev && magnitude_scratch && qsa_indexer_mma_shape(M, index_heads, index_dim) &&
                reinterpret_cast<uintptr_t>(index_q) % alignof(float4) == 0 &&
                reinterpret_cast<uintptr_t>(pooled_k) % alignof(float4) == 0 &&
                cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                major >= 8) {
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(magnitude_scratch, 0, kQsaScoreMagnitudeBytes, stream));
                k_qsa_max_magnitude<<<dim3(128, 2), 256, 0, stream>>>(
                    index_q, pooled_k, static_cast<size_t>(M) * index_heads * index_dim,
                    static_cast<size_t>(max_eligible) * index_dim, magnitude_scratch);
                const dim3 grid((max_eligible + kQsaMmaKeys - 1) / kQsaMmaKeys,
                                (M + kQsaMmaQueries - 1) / kQsaMmaQueries);
                k_qsa_score_mma<4, 128><<<grid, kQsaMmaThreads, 0, stream>>>(
                    index_q, pooled_k, score_scratch, M, total_blocks, start_pos, total_blocks,
                    top_k, score_scale, relu_scores);
                const QsaScoreRefinement refine{index_q, pooled_k, magnitude_scratch, index_heads,
                                                index_dim, score_scale, relu_scores};
                k_qsa_radix_topk<true><<<M, kQsaIndexerThreads, 0, stream>>>(
                    score_scratch, topk_blocks, total_blocks, start_pos, top_k, refine);
                return;
            }
            const dim3 score_grid(static_cast<unsigned>((max_eligible + kQsaScoreWarps - 1) / kQsaScoreWarps),
                                  static_cast<unsigned>(M));
            if (verify && index_heads == 4 && index_dim == 128) {
                k_qsa_score_blocks<true><<<score_grid, kQsaScoreWarps * 32, 0, stream>>>(
                    index_q, pooled_k, score_scratch, index_heads, index_dim, total_blocks,
                    start_pos, top_k, score_scale, relu_scores, pos_dev);
            } else {
                k_qsa_score_blocks<false><<<score_grid, kQsaScoreWarps * 32, 0, stream>>>(
                    index_q, pooled_k, score_scratch, index_heads, index_dim, total_blocks,
                    start_pos, top_k, score_scale, relu_scores, pos_dev);
            }
        }
        if (verify && total_blocks <= kQsaVerifyCapacity) {
            k_qsa_verify_select<<<M, kQsaVerifyThreads, 0, stream>>>(
                score_scratch, topk_blocks, total_blocks, top_k, pos_dev);
            return;
        }
        k_qsa_radix_topk<false><<<M, kQsaIndexerThreads, 0, stream>>>(
            score_scratch, topk_blocks, total_blocks, start_pos, top_k, {}, pos_dev);
    } else {
        k_qsa_indexer_topk<<<M, kQsaIndexerThreads, 0, stream>>>(
            index_q, pooled_k, topk_blocks, index_heads, index_dim, total_blocks, start_pos,
            top_k, score_scale, relu_scores);
    }
}

void qsa_norm_rope_q_f32(float* index_q, const float* norm_w, int M, int index_heads,
                         int index_dim, int rope_dim, float eps, float rope_theta,
                         int start_pos, cudaStream_t stream, const int* pos_dev, CudaMultimodalRope mrope) {
    if (M <= 0) return;
    const int threads = qsa_round_threads(index_dim);
    if (mrope.positions || mrope.offset)
        k_qsa_norm_rope_q<true><<<M * index_heads, threads, 0, stream>>>(
            index_q, norm_w, index_heads, index_dim, rope_dim, eps, rope_theta, start_pos, pos_dev, mrope);
    else
        k_qsa_norm_rope_q<false><<<M * index_heads, threads, 0, stream>>>(
            index_q, norm_w, index_heads, index_dim, rope_dim, eps, rope_theta, start_pos, pos_dev, mrope);
}


cudaError_t load_qsa_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_qsa_pool<true, false>);
}

}  // namespace fusionrt::cuda_ops
