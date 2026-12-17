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
constexpr int kQsaSparseChunkCells = 64;
constexpr int kQsaSparseMaxGroup = 16;
constexpr int kQsaSparseMaxHeadDim = 256;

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

// -----------------------------------------------------------------------------
// Sparse GQA over selected micro-blocks plus the query's incomplete tail block
// -----------------------------------------------------------------------------
__device__ __forceinline__ float2 qsa_softmax_update(float score, bool first, float& peak, float& mass) {
    const float next = fmaxf(peak, score);
    const float keep = first ? 0.0f : expf(peak - next);
    const float weight = expf(score - next);
    mass = mass * keep + weight;
    peak = next;
    return {keep, weight};
}

template <typename Cache>
__global__ void k_qsa_sparse_gqa(const float* __restrict__ q, const Cache* __restrict__ k_src,
                                 const Cache* __restrict__ v_src, CudaKvView cache,
                                 const int32_t* __restrict__ topk_blocks, float* __restrict__ out,
                                 int q_heads, int kv_heads, int head_dim,
                                 int top_k, int start_pos, float attn_scale, const int* __restrict__ pos_dev, int q_stride) {
    extern __shared__ float smem[];
    float* red = smem;             // [32]
    float* q_sh = red + 32;        // [head_dim]

    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (qh >= q_heads) return;

    const int group = q_heads / kv_heads;
    const int kvh = qh / group;
    const int64_t row_base = (static_cast<int64_t>(m) * q_heads + qh) * head_dim;

    const int64_t query = static_cast<int64_t>(m) * q_stride + qh * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) q_sh[d] = q[query + d];
    __syncthreads();

    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;

    constexpr int kQsaMaxElemsPerThread = 4;  // Supports head_dim up to 4 * 256 = 1024.
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_j[kQsaMaxElemsPerThread] = {};
    bool first = true;

    auto process = [&](int t) {
        const auto* keys = kv_row<false>(k_src, cache, t, kvh, kv_heads, head_dim);
        const auto* values = kv_row<true>(v_src, cache, t, kvh, kv_heads, head_dim);
        float qk_part = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            qk_part += q_sh[d] * kv_value<false>(keys, cache, t, kvh, head_dim, d);
        }
        const float score = block_reduce_sum(qk_part, red) * attn_scale;
        const float2 upd = qsa_softmax_update(score, first, m_i, l_i);
        #pragma unroll
        for (int elem = 0; elem < kQsaMaxElemsPerThread; ++elem) {
            const int d = tid + elem * blockDim.x;
            if (d < head_dim) {
                o_j[elem] = o_j[elem] * upd.x + upd.y * kv_value<true>(values, cache, t, kvh, head_dim, d);
            }
        }
        first = false;
        __syncthreads();
    };

    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    for (int i = 0; i < top_k; ++i) {
        const int b = rows[i];
        if (b < 0) continue;
        const int base = b * kQsaBlockTokens;
        #pragma unroll
        for (int j = 0; j < kQsaBlockTokens; ++j) {
            const int t = base + j;
            if (t <= q_pos) process(t);
        }
    }
    const int tail_start = cur_block * kQsaBlockTokens;
    for (int t = tail_start; t <= q_pos; ++t) process(t);

    #pragma unroll
    for (int elem = 0; elem < kQsaMaxElemsPerThread; ++elem) {
        const int d = tid + elem * blockDim.x;
        if (d < head_dim) out[row_base + d] = l_i > 0.0f ? o_j[elem] / l_i : 0.0f;
    }
}

__device__ __forceinline__ float qsa_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float qsa_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <typename Cache, int MAX_GROUP>
__global__ void __launch_bounds__(256)
k_qsa_sparse_gqa_grouped(const float* __restrict__ q, const Cache* __restrict__ k_src,
                         const Cache* __restrict__ v_src, CudaKvView cache,
                         const int32_t* __restrict__ topk_blocks, float* __restrict__ out,
                         float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
                         int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                         float attn_scale, int n_splits, const int* __restrict__ pos_dev, int q_stride) {
    extern __shared__ float smem[];
    const int group = q_heads / kv_heads;
    float* sq = smem;                                       // [group * head_dim]
    float* sp = sq + group * head_dim;                      // [group * kQsaSparseChunkCells]
    float* sm_acc = sp + group * kQsaSparseChunkCells;      // [group]
    float* sl_acc = sm_acc + group;                         // [group]
    float* s_keep = sl_acc + group;                         // [group]
    int* s_t = reinterpret_cast<int*>(s_keep + group);      // [kQsaSparseChunkCells]

    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < group) {
        sm_acc[tid] = -1e30f;
        sl_acc[tid] = 0.0f;
        s_keep[tid] = 1.0f;
    }
    const int q_base_head = kvh * group;
    for (int i = tid; i < group * head_dim; i += 256) {
        const int h = i / head_dim;
        const int d = i - h * head_dim;
        sq[i] = q[static_cast<int64_t>(m) * q_stride + (q_base_head + h) * head_dim + d];
    }

    float acc[MAX_GROUP] = {};
    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;
    const int tail_start = cur_block * kQsaBlockTokens;
    const int tail_len = q_pos - tail_start + 1;
    const int block_slots = top_k * kQsaBlockTokens;
    const int total_slots = block_slots + tail_len;
    const int n_tiles = (total_slots + kQsaSparseChunkCells - 1) / kQsaSparseChunkCells;
    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    __syncthreads();

    for (int tile = split; tile < n_tiles; tile += n_splits) {
        const int c0 = tile * kQsaSparseChunkCells;
        const int n_here = min(kQsaSparseChunkCells, total_slots - c0);
        if (tid < kQsaSparseChunkCells) {
            int tok = -1;
            if (tid < n_here) {
                const int idx = c0 + tid;
                if (idx < block_slots) {
                    const int b = rows[idx >> 2];
                    if (b >= 0) {
                        const int cand = (b << 2) + (idx & 3);
                        if (cand <= q_pos) tok = cand;
                    }
                } else {
                    tok = tail_start + (idx - block_slots);
                }
            }
            s_t[tid] = tok;
        }
        __syncthreads();

        for (int c = warp; c < n_here; c += 8) {
            const int tok = s_t[c];
            if (tok < 0) {
                if (lane < group) sp[lane * kQsaSparseChunkCells + c] = -1e30f;
                continue;
            }
            const auto* keys = kv_row<false>(k_src, cache, tok, kvh, kv_heads, head_dim);
            float k_reg[8];
            int nr = 0;
            const bool warp_tq3 = (head_dim & 31) == 0;
            for (int d = lane; d < head_dim; d += 32, ++nr) {
                k_reg[nr] = warp_tq3 ? kv_value_warp<false>(keys, cache, tok, kvh, head_dim, d)
                                     : kv_value<false>(keys, cache, tok, kvh, head_dim, d);
            }
            for (int h = 0; h < group; ++h) {
                const float* qh = sq + h * head_dim;
                float dot = 0.0f;
                int r = 0;
                for (int d = lane; d < head_dim; d += 32, ++r) {
                    dot = fmaf(qh[d], k_reg[r], dot);
                }
                dot = qsa_warp_sum(dot);
                if (lane == 0) sp[h * kQsaSparseChunkCells + c] = dot * attn_scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < group; h += 8) {
            const bool va = (lane < n_here && s_t[lane] >= 0);
            const bool vb = (lane + 32 < n_here && s_t[lane + 32] >= 0);
            const float a = va ? sp[h * kQsaSparseChunkCells + lane] : -1e30f;
            const float b = vb ? sp[h * kQsaSparseChunkCells + lane + 32] : -1e30f;
            const float mt = qsa_warp_max(fmaxf(a, b));
            const bool has_any = (mt > -1e29f);
            const float m_old = sm_acc[h];
            const float l_old = sl_acc[h];
            const float m_new = has_any ? ((l_old > 0.0f) ? fmaxf(m_old, mt) : mt) : m_old;
            const float keep = (has_any && l_old > 0.0f) ? expf(m_old - m_new) : 1.0f;
            const float ea = (has_any && va) ? expf(a - m_new) : 0.0f;
            const float eb = (has_any && vb) ? expf(b - m_new) : 0.0f;
            sp[h * kQsaSparseChunkCells + lane] = ea;
            sp[h * kQsaSparseChunkCells + lane + 32] = eb;
            const float lt = qsa_warp_sum(ea + eb);
            if (lane == 0) {
                s_keep[h] = (l_old > 0.0f) ? keep : 0.0f;
                if (has_any) {
                    sm_acc[h] = m_new;
                    sl_acc[h] = l_old * keep + lt;
                }
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) acc[h] *= s_keep[h];
            const bool warp_tq3 = (head_dim & 31) == 0;
            for (int c = 0; c < n_here; ++c) {
                const int tok = s_t[c];
                if (tok < 0) continue;
                const auto* values = kv_row<true>(v_src, cache, tok, kvh, kv_heads, head_dim);
                const float v = warp_tq3 ? kv_value_warp<true>(values, cache, tok, kvh, head_dim, tid)
                                         : kv_value<true>(values, cache, tok, kvh, head_dim, tid);
                for (int h = 0; h < group; ++h) {
                    acc[h] = fmaf(sp[h * kQsaSparseChunkCells + c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) {
                const int qh = q_base_head + h;
                const float l = sl_acc[h];
                out[(static_cast<int64_t>(m) * q_heads + qh) * head_dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
            }
        }
    } else {
        if (tid < group) {
            const int qh = q_base_head + tid;
            const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
            part_m[slot] = sm_acc[tid];
            part_l[slot] = sl_acc[tid];
        }
        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) {
                const int qh = q_base_head + h;
                const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
                part_out[slot * head_dim + tid] = acc[h];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_qsa_sparse_gqa_merge(const float* __restrict__ part_out, const float* __restrict__ part_m,
                       const float* __restrict__ part_l, float* __restrict__ out,
                       int q_heads, int head_dim, int n_splits) {
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int64_t base = (static_cast<int64_t>(m) * q_heads + qh) * n_splits;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_max = fmaxf(m_max, part_m[base + s]);
    }

    float acc = 0.0f;
    float l_sum = 0.0f;
    if (m_max > -1e29f) {
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_l[base + s];
            if (ls <= 0.0f) continue;
            const float scale = expf(part_m[base + s] - m_max);
            acc = fmaf(scale, part_out[(base + s) * head_dim + d], acc);
            l_sum += ls * scale;
        }
    }
    out[(static_cast<int64_t>(m) * q_heads + qh) * head_dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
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

template <typename Cache, int HD, int Bc, bool IsValue>
__device__ __forceinline__ void qsa_load_kv_half_tile(
    const Cache* __restrict__ src, CudaKvView cache, const int* __restrict__ s_t,
    half* __restrict__ dst, int kvh, int kv_heads) {
    if constexpr (std::is_same_v<Cache, KvTq3>) {
        constexpr int kBlocksPerRow = HD / 32;
        constexpr int kTotalBlocks = Bc * kBlocksPerRow;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int bi = warp; bi < kTotalBlocks; bi += 4) {
            const int c = bi / kBlocksPerRow;
            const int blk = bi % kBlocksPerRow;
            const int tok = s_t[c];
            float v = 0.0f;
            if (tok >= 0) {
                const auto* row_ptr = kv_row<IsValue>(src, cache, tok, kvh, kv_heads, HD);
                const half scale = __ldg(kv_scales<IsValue, false, true>(cache, tok, kvh, HD) + blk);
                v = kv_dequantize_tq3_warp(reinterpret_cast<const uint8_t*>(row_ptr), scale, blk * 32 + lane);
            }
            const float v_next = __shfl_down_sync(0xffffffffu, v, 1);
            if ((lane & 1) == 0) {
                *reinterpret_cast<half2*>(dst + attention_offset<HD>(c, blk * 32 + lane)) =
                    __floats2half2_rn(v, v_next);
            }
        }
        return;
    }
    constexpr int kRowThreads = HD / 8;
    constexpr int kRowsPerPass = 128 / kRowThreads;
    const int tid = threadIdx.x;
    const int col8 = (tid % kRowThreads) * 8;
    for (int c = tid / kRowThreads; c < Bc; c += kRowsPerPass) {
        const int tok = s_t[c];
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tok >= 0) {
            const auto* row_ptr = kv_row<IsValue>(src, cache, tok, kvh, kv_heads, HD);
            if constexpr (std::is_same_v<Cache, half>) {
                val = *reinterpret_cast<const uint4*>(row_ptr + col8);
            } else if constexpr (std::is_same_v<Cache, __nv_bfloat16>) {
                const uint4 bf = *reinterpret_cast<const uint4*>(row_ptr + col8);
                const auto cvt = [](unsigned u) -> unsigned {
                    __nv_bfloat162 b2;
                    std::memcpy(&b2, &u, sizeof(u));
                    const half2 h2 = __float22half2_rn(__bfloat1622float2(b2));
                    unsigned out = 0u;
                    std::memcpy(&out, &h2, sizeof(out));
                    return out;
                };
                val = make_uint4(cvt(bf.x), cvt(bf.y), cvt(bf.z), cvt(bf.w));
            } else if constexpr (std::is_same_v<Cache, float>) {
                const float4 f0 = *reinterpret_cast<const float4*>(row_ptr + col8);
                const float4 f1 = *reinterpret_cast<const float4*>(row_ptr + col8 + 4);
                auto pack2 = [](float a, float b) -> unsigned {
                    const half2 h2 = __floats2half2_rn(a, b);
                    unsigned out = 0u;
                    std::memcpy(&out, &h2, sizeof(out));
                    return out;
                };
                val = make_uint4(pack2(f0.x, f0.y), pack2(f0.z, f0.w),
                                 pack2(f1.x, f1.y), pack2(f1.z, f1.w));
            } else if constexpr (std::is_same_v<Cache, int8_t> ||
                                 (std::is_same_v<Cache, uint8_t> && !IsValue)) {
                const half scale = __ldg(kv_scales<IsValue, false>(cache, tok, kvh, HD) + (col8 >> 5));
                const uint2 q8 = *reinterpret_cast<const uint2*>(row_ptr + col8);
                const auto pack = [scale](unsigned bytes, unsigned selector) -> unsigned {
                    // Combine two biased int8s with the FP16 exponent of 1024, then
                    // subtract 1152 to recover the signed values exactly in half2.
                    const unsigned word = __byte_perm(bytes ^ 0x80808080u, 0x64646464u, selector);
                    __half2_raw biased;
                    biased.x = static_cast<unsigned short>(word);
                    biased.y = static_cast<unsigned short>(word >> 16);
                    const half2 bias = __half2half2(__ushort_as_half(0x6480u));
                    const __half2_raw value = __hmul2(__hsub2(half2(biased), bias), __half2half2(scale));
                    return static_cast<unsigned>(value.x) | (static_cast<unsigned>(value.y) << 16);
                };
                val = make_uint4(pack(q8.x, 0x5150u), pack(q8.x, 0x5352u),
                                 pack(q8.y, 0x5150u), pack(q8.y, 0x5352u));
            } else if constexpr (kv_nvfp4_plane<Cache>) {
                const half raw_scale = __ldg(kv_scales<IsValue, true>(cache, tok, kvh, HD) + (col8 >> 5));
                const half2 sc = kv_nvfp4_unpack_scales(raw_scale);
                const half2 s2 = (col8 & 16) ? __high2half2(sc) : __low2half2(sc);
                const uint32_t raw_w = *reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(row_ptr) + (col8 >> 1));
                uint32_t out4[4];
                kv_nvfp4_unpack8_half2(raw_w, s2, out4);
                val = make_uint4(out4[0], out4[1], out4[2], out4[3]);
            } else if constexpr (kv_q4_plane<IsValue, Cache>) {
                const half scale = __ldg(kv_scales<IsValue, true>(cache, tok, kvh, HD) + (col8 >> 5));
                const int byte_off = (col8 >> 5) * 16 + (col8 & 15);
                const int shift = (col8 & 16) ? 4 : 0;
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint8_t*>(row_ptr) + byte_off);
                const unsigned q0 = (raw.x >> shift) & 0x0f0f0f0fu;
                const unsigned q1 = (raw.y >> shift) & 0x0f0f0f0fu;
                const auto pack = [scale](unsigned nibs, unsigned selector) -> unsigned {
                    // Combine two 4-bit unsigned nibbles [0..15] with FP16 exponent 1024,
                    // then subtract 1032 (0x6408) to recover signed [-8..7] in half2.
                    const unsigned word = __byte_perm(nibs, 0x64646464u, selector);
                    __half2_raw biased;
                    biased.x = static_cast<unsigned short>(word);
                    biased.y = static_cast<unsigned short>(word >> 16);
                    const half2 bias = __half2half2(__ushort_as_half(0x6408u));
                    const __half2_raw value = __hmul2(__hsub2(half2(biased), bias), __half2half2(scale));
                    return static_cast<unsigned>(value.x) | (static_cast<unsigned>(value.y) << 16);
                };
                val = make_uint4(pack(q0, 0x5150u), pack(q0, 0x5352u),
                                 pack(q1, 0x5150u), pack(q1, 0x5352u));
            }
        }
        *reinterpret_cast<uint4*>(dst + attention_offset<HD>(c, col8)) = val;
    }
}

#include "qsa_prompt.cuh"

template <typename Cache, int HD>
__global__ void __launch_bounds__(128)
k_qsa_sparse_gqa_mma(const float* __restrict__ q,
                     const Cache* __restrict__ k_src, const Cache* __restrict__ v_src,
                     CudaKvView cache, const int32_t* __restrict__ topk_blocks,
                     float* __restrict__ out,
                     float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
                     int q_heads, int kv_heads, int top_k, int start_pos,
                     float attn_scale, int n_splits, const int* __restrict__ pos_dev, int q_stride) {
    static_assert(HD == 128 || HD == 256);
    constexpr int kRows = 16;
    constexpr int kBc = 32;
    constexpr int kSpStride = kBc + 8;  // 80 bytes = 5 * 16B: 16B aligned & bank-conflict-free for ldmatrix.
    constexpr int kNOutTiles = HD / 32; // 4 warps each compute HD / 4 cols in slices of 8.

    struct Smem {
        alignas(16) half sq[kRows * HD];
        alignas(16) half skv[kBc * HD];
        alignas(16) float sp_f[kRows * kBc];
        alignas(16) half sp_h[kRows * kSpStride];
        float sm_acc[kRows];
        float sl_acc[kRows];
        float s_keep[kRows];
        int s_t[kBc];
    };
    __shared__ Smem sm;

    const int group = q_heads / kv_heads;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < kRows) {
        sm.sm_acc[tid] = -1e30f;
        sm.sl_acc[tid] = 0.0f;
        sm.s_keep[tid] = 1.0f;
    }

    const int q_base_head = kvh * group;
    const float* q_ptr = q + static_cast<int64_t>(m) * q_stride + q_base_head * HD;
    {
        constexpr int kRowThreads = HD / 8;
        constexpr int kRowsPerPass = 128 / kRowThreads;
        const int col8 = (tid % kRowThreads) * 8;
        for (int h = tid / kRowThreads; h < kRows; h += kRowsPerPass) {
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (h < group) {
                const float4 f0 = *reinterpret_cast<const float4*>(q_ptr + h * HD + col8);
                const float4 f1 = *reinterpret_cast<const float4*>(q_ptr + h * HD + col8 + 4);
                auto pack2 = [](float a, float b) -> unsigned {
                    const half2 h2 = __floats2half2_rn(a, b);
                    unsigned u = 0u;
                    std::memcpy(&u, &h2, sizeof(u));
                    return u;
                };
                val = make_uint4(pack2(f0.x, f0.y), pack2(f0.z, f0.w),
                                 pack2(f1.x, f1.y), pack2(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(sm.sq + attention_offset<HD>(h, col8)) = val;
        }
    }

    float4 o_acc[kNOutTiles] = {};
    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;
    const int tail_start = cur_block * kQsaBlockTokens;
    const int tail_len = q_pos - tail_start + 1;
    const int block_slots = top_k * kQsaBlockTokens;
    const int total_slots = block_slots + tail_len;
    const int n_tiles = (total_slots + kBc - 1) / kBc;
    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    __syncthreads();

    const int grp_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n0_k = warp * 8;

    for (int tile = split; tile < n_tiles; tile += n_splits) {
        const int c0 = tile * kBc;
        const int n_here = min(kBc, total_slots - c0);
        if (tid < kBc) {
            int tok = -1;
            if (tid < n_here) {
                const int idx = c0 + tid;
                if (idx < block_slots) {
                    const int b = rows[idx >> 2];
                    if (b >= 0) {
                        const int cand = (b << 2) + (idx & 3);
                        if (cand <= q_pos) tok = cand;
                    }
                } else {
                    tok = tail_start + (idx - block_slots);
                }
            }
            sm.s_t[tid] = tok;
        }
        __syncthreads();

        qsa_load_kv_half_tile<Cache, HD, kBc, false>(k_src, cache, sm.s_t, sm.skv, kvh, kv_heads);
        __syncthreads();

        float4 s_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < HD; k0 += 16) {
            const uint4 a = attention_load_x4(sm.sq + attention_offset<HD>(lane & 15, k0 + ((lane >> 4) & 1) * 8));
            const uint2 b = attention_load_b<false>(sm.skv + attention_offset<HD>(n0_k + (lane & 7), k0 + ((lane >> 3) & 1) * 8));
            attention_mma(s_acc, a, b);
        }
        sm.sp_f[grp_id * kBc + n0_k + tid_in_grp * 2] = s_acc.x;
        sm.sp_f[grp_id * kBc + n0_k + tid_in_grp * 2 + 1] = s_acc.y;
        sm.sp_f[(grp_id + 8) * kBc + n0_k + tid_in_grp * 2] = s_acc.z;
        sm.sp_f[(grp_id + 8) * kBc + n0_k + tid_in_grp * 2 + 1] = s_acc.w;
        __syncthreads();

        const bool va = (lane < n_here && sm.s_t[lane] >= 0);
        const bool any_valid = __any_sync(0xffffffffu, va);
        for (int h = warp; h < group; h += 4) {
            const float a = va ? (sm.sp_f[h * kBc + lane] * attn_scale) : -1e30f;
            const float mt = attention_warp_max(a);
            const float m_old = sm.sm_acc[h];
            const float l_old = sm.sl_acc[h];
            const float m_new = any_valid ? ((l_old > 0.0f) ? fmaxf(m_old, mt) : mt) : m_old;
            const float keep = (any_valid && l_old > 0.0f) ? expf(m_old - m_new) : 1.0f;
            const float ea = (any_valid && va) ? expf(a - m_new) : 0.0f;
            sm.sp_h[h * kSpStride + lane] = __float2half(ea);
            const float lt = warp_reduce_sum(ea);
            if (lane == 0) {
                sm.s_keep[h] = (l_old > 0.0f) ? keep : 0.0f;
                if (any_valid) {
                    sm.sm_acc[h] = m_new;
                    sm.sl_acc[h] = l_old * keep + lt;
                }
            }
        }
        __syncthreads();

        if (!any_valid) continue;

        qsa_load_kv_half_tile<Cache, HD, kBc, true>(v_src, cache, sm.s_t, sm.skv, kvh, kv_heads);
        __syncthreads();

        const float keep0 = sm.s_keep[grp_id];
        const float keep1 = sm.s_keep[grp_id + 8];
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            o_acc[ni].x *= keep0;
            o_acc[ni].y *= keep0;
            o_acc[ni].z *= keep1;
            o_acc[ni].w *= keep1;
        }
        #pragma unroll
        for (int kp = 0; kp < kBc; kp += 16) {
            const uint4 a = attention_load_x4(sm.sp_h + (lane & 15) * kSpStride + kp + ((lane >> 4) & 1) * 8);
            #pragma unroll
            for (int ni = 0; ni < kNOutTiles; ++ni) {
                const int d0 = (warp + ni * 4) * 8;
                const uint2 b = attention_load_b<true>(sm.skv + attention_offset<HD>(kp + (lane & 15), d0));
                attention_mma(o_acc[ni], a, b);
            }
        }
        __syncthreads();
    }

    const int r0 = grp_id, r1 = grp_id + 8;
    if (n_splits == 1) {
        const float inv0 = (r0 < group && sm.sl_acc[r0] > 0.0f) ? (1.0f / sm.sl_acc[r0]) : 0.0f;
        const float inv1 = (r1 < group && sm.sl_acc[r1] > 0.0f) ? (1.0f / sm.sl_acc[r1]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            const int col = (warp + ni * 4) * 8 + tid_in_grp * 2;
            if (r0 < group) {
                *reinterpret_cast<float2*>(
                    out + (static_cast<int64_t>(m) * q_heads + q_base_head + r0) * HD + col) =
                    make_float2(o_acc[ni].x * inv0, o_acc[ni].y * inv0);
            }
            if (r1 < group) {
                *reinterpret_cast<float2*>(
                    out + (static_cast<int64_t>(m) * q_heads + q_base_head + r1) * HD + col) =
                    make_float2(o_acc[ni].z * inv1, o_acc[ni].w * inv1);
            }
        }
    } else {
        if (tid < group) {
            const int qh = q_base_head + tid;
            const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
            part_m[slot] = sm.sm_acc[tid];
            part_l[slot] = sm.sl_acc[tid];
        }
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            const int col = (warp + ni * 4) * 8 + tid_in_grp * 2;
            if (r0 < group) {
                const int64_t slot0 = (static_cast<int64_t>(m) * q_heads + q_base_head + r0) * n_splits + split;
                *reinterpret_cast<float2*>(part_out + slot0 * HD + col) =
                    make_float2(o_acc[ni].x, o_acc[ni].y);
            }
            if (r1 < group) {
                const int64_t slot1 = (static_cast<int64_t>(m) * q_heads + q_base_head + r1) * n_splits + split;
                *reinterpret_cast<float2*>(part_out + slot1 * HD + col) =
                    make_float2(o_acc[ni].z, o_acc[ni].w);
            }
        }
    }
}

int qsa_sparse_gqa_splits(int M, int kv_heads, int top_k, int head_dim, int q_heads) {
    if (M <= 0 || kv_heads <= 0 || top_k <= 0 || head_dim > kQsaSparseMaxHeadDim ||
        (q_heads / kv_heads) > kQsaSparseMaxGroup) {
        return 1;
    }
    const int max_slots = top_k * kQsaBlockTokens + kQsaBlockTokens;
    const int n_tiles = (max_slots + kQsaSparseChunkCells - 1) / kQsaSparseChunkCells;
    if (n_tiles <= 1) return 1;
    if (qwen4_prefill::active) return 1;
    // A draft window must use the same partition per head as single-row
    // decode. Otherwise the softmax reduction order depends on draft length.
    const int max_splits = M <= 8 ? std::max(1, 96 / kv_heads)
                                  : std::max(1, 64 / M / kv_heads);
    return std::clamp(n_tiles, 1, max_splits);
}

size_t qsa_sparse_gqa_split_floats(int M, int q_heads, int kv_heads, int head_dim, int top_k) {
    const int splits = qsa_sparse_gqa_splits(M, kv_heads, top_k, head_dim, q_heads);
    if (splits <= 1) return 0;
    return static_cast<size_t>(M) * q_heads * splits * (static_cast<size_t>(head_dim) + 2);
}

template <typename Cache>
__global__ void __launch_bounds__(128)
k_qsa_dequant_kv_to_f16(CudaKvView cache, half* __restrict__ k_out, half* __restrict__ v_out,
                        int num_tokens, int kv_heads, int head_dim) {
    const int blocks_per_row = head_dim >> 5;
    const int total_rows = num_tokens * kv_heads;
    const int total_blocks = total_rows * blocks_per_row;
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int row = warp_global / blocks_per_row;
    const int blk = warp_global % blocks_per_row;
    const int tok = row / kv_heads;
    const int kvh = row % kv_heads;
    const int d = blk * 32 + lane;
    const auto* kr = kv_row<false>(static_cast<const Cache*>(nullptr), cache, tok, kvh, kv_heads, head_dim);
    const auto* vr = kv_row<true>(static_cast<const Cache*>(nullptr), cache, tok, kvh, kv_heads, head_dim);
    const float kv = kv_value_warp<false>(kr, cache, tok, kvh, head_dim, d);
    const float vv = kv_value_warp<true>(vr, cache, tok, kvh, head_dim, d);
    const float kv_next = __shfl_down_sync(0xffffffffu, kv, 1);
    const float vv_next = __shfl_down_sync(0xffffffffu, vv, 1);
    if ((lane & 1) == 0) {
        const int64_t out_off = static_cast<int64_t>(row) * head_dim + d;
        *reinterpret_cast<half2*>(k_out + out_off) = __floats2half2_rn(kv, kv_next);
        *reinterpret_cast<half2*>(v_out + out_off) = __floats2half2_rn(vv, vv_next);
    }
}

void qsa_dequant_kv_to_f16(CudaKvView kv_view, void* k_f16, void* v_f16,
                           int num_tokens, int kv_heads, int head_dim, cudaStream_t stream) {
    if (num_tokens <= 0 || kv_heads <= 0 || head_dim <= 0) return;
    if (!kv_view.pages || !k_f16 || !v_f16 || (head_dim % 32) != 0)
        throw std::invalid_argument("qsa_dequant_kv_to_f16 requires paged KV and head_dim % 32 == 0");
    const int total_blocks = num_tokens * kv_heads * (head_dim / 32);
    const int grid = (total_blocks + 3) / 4;
    auto* ko = static_cast<half*>(k_f16);
    auto* vo = static_cast<half*>(v_f16);
    if (kv_view.dtype == DType::TQ3)
        k_qsa_dequant_kv_to_f16<KvTq3><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else if (kv_view.dtype == DType::K8V4)
        k_qsa_dequant_kv_to_f16<uint8_t><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else if (kv_view.dtype == DType::K4V4)
        k_qsa_dequant_kv_to_f16<KvQ4><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else if (kv_view.dtype == DType::NVFP4)
        k_qsa_dequant_kv_to_f16<KvNvfp4><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else if (kv_view.dtype == DType::Q8_0)
        k_qsa_dequant_kv_to_f16<int8_t><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else if (kv_view.dtype == DType::BF16)
        k_qsa_dequant_kv_to_f16<__nv_bfloat16><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
    else
        throw std::invalid_argument("qsa_dequant_kv_to_f16 unsupported KV dtype");
}

#include "qsa_cells.cuh"


void qsa_sparse_gqa_f32(const float* q, const float* k_contig, const float* v_contig,
                        CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                        int M, int q_heads, int kv_heads, int head_dim,
                        int top_k, int start_pos, float attn_scale, cudaStream_t stream,
                        float* split_scratch, size_t split_scratch_floats,
                        const int* pos_dev, int q_stride) {
    if (M == 0) return;
    if (M < 0 || start_pos < 0) throw std::invalid_argument("QSA GQA requires M >= 0 and start_pos >= 0");
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0)
        throw std::invalid_argument("QSA GQA requires positive q_heads divisible by kv_heads");
    if (head_dim <= 0 || head_dim > 1024) throw std::invalid_argument("QSA GQA requires 1 <= head_dim <= 1024");
    if (top_k < 1 || top_k > kQsaLargeTopKMax) throw std::invalid_argument("QSA GQA requires 1 <= top_k <= 512");
    if (q_heads > INT32_MAX / head_dim || (q_stride && q_stride < q_heads * head_dim))
        throw std::invalid_argument("QSA GQA query stride is smaller than a complete row");
    if (!q_stride) q_stride = q_heads * head_dim;
    if (!q || !out || !topk_blocks) throw std::invalid_argument("QSA GQA requires q, out and topk_blocks");
    if (!kv_view.pages && (!k_contig || !v_contig))
        throw std::invalid_argument("QSA GQA requires contiguous K/V without a paged cache");

    const int group = q_heads / kv_heads;
    const int splits = qsa_sparse_gqa_splits(M, kv_heads, top_k, head_dim, q_heads);
    const size_t needed = splits > 1 ? static_cast<size_t>(M) * q_heads * splits * (head_dim + 2) : 0;
    const bool use_grouped = head_dim <= kQsaSparseMaxHeadDim && group <= kQsaSparseMaxGroup &&
                             (splits == 1 || (split_scratch != nullptr && split_scratch_floats >= needed));

    if (use_grouped) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(kv_heads), static_cast<unsigned>(M));
        float* part_out = splits > 1 ? split_scratch : nullptr;
        float* part_m = splits > 1 ? (part_out + static_cast<size_t>(M) * q_heads * splits * head_dim) : nullptr;
        float* part_l = splits > 1 ? (part_m + static_cast<size_t>(M) * q_heads * splits) : nullptr;

        const bool contig_f16 = !kv_view.pages && kv_view.dtype == DType::F16 && k_contig != nullptr && v_contig != nullptr;
        const bool use_mma = (head_dim == 128 || head_dim == 256) && q_stride % 4 == 0 &&
                             reinterpret_cast<uintptr_t>(q) % alignof(float4) == 0 &&
                             (contig_f16 ||
                              (kv_view.pages != nullptr &&
                               (kv_view.dtype == DType::F16 || kv_view.dtype == DType::BF16 ||
                                kv_view.dtype == DType::Q8_0 || kv_view.dtype == DType::K8V4 ||
                                kv_view.dtype == DType::K4V4 || kv_view.dtype == DType::NVFP4 ||
                                kv_view.dtype == DType::TQ3)));
        if (use_mma) {
            if (contig_f16 && head_dim == 256 && q_heads == 16 && kv_heads == 2 &&
                M >= 64 && splits == 1 && !pos_dev && top_k % 8 == 0 &&
                ((reinterpret_cast<uintptr_t>(k_contig) | reinterpret_cast<uintptr_t>(v_contig)) & 15u) == 0) {
                k_qsa_prompt_async_256<<<dim3(M, 2), 128, 0, stream>>>(
                    q, reinterpret_cast<const half*>(k_contig), reinterpret_cast<const half*>(v_contig),
                    topk_blocks, out, q_stride, start_pos, top_k, attn_scale);
                return;
            }
            auto launch_mma = [&]<typename Cache>() {
                const Cache* kc = contig_f16 ? reinterpret_cast<const Cache*>(k_contig) : nullptr;
                const Cache* vc = contig_f16 ? reinterpret_cast<const Cache*>(v_contig) : nullptr;
                if (head_dim == 128) {
                    k_qsa_sparse_gqa_mma<Cache, 128><<<grid, 128, 0, stream>>>(
                        q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
                        q_heads, kv_heads, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
                } else {
                    k_qsa_sparse_gqa_mma<Cache, 256><<<grid, 128, 0, stream>>>(
                        q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
                        q_heads, kv_heads, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
                }
            };
            if (kv_view.dtype == DType::F16) launch_mma.template operator()<half>();
            else if (kv_view.dtype == DType::BF16) launch_mma.template operator()<__nv_bfloat16>();
            else if (kv_view.dtype == DType::Q8_0) launch_mma.template operator()<int8_t>();
            else if (kv_view.dtype == DType::K8V4) launch_mma.template operator()<uint8_t>();
            else if (kv_view.dtype == DType::K4V4) launch_mma.template operator()<KvQ4>();
            else if (kv_view.dtype == DType::NVFP4) launch_mma.template operator()<KvNvfp4>();
            else launch_mma.template operator()<KvTq3>();

            if (splits > 1) {
                const dim3 merge_grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(M));
                k_qsa_sparse_gqa_merge<<<merge_grid, head_dim, 0, stream>>>(
                    part_out, part_m, part_l, out, q_heads, head_dim, splits);
            }
            return;
        }

        const size_t smem_bytes =
            (static_cast<size_t>(group) * (head_dim + kQsaSparseChunkCells + 3) + kQsaSparseChunkCells) * sizeof(float);

        auto launch_group = [&]<typename Cache, int MAX_G>() {
            const Cache* kc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(k_contig);
            const Cache* vc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(v_contig);
            k_qsa_sparse_gqa_grouped<Cache, MAX_G><<<grid, 256, smem_bytes, stream>>>(
                q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
                q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
        };
        auto dispatch_group = [&]<typename Cache>() {
            if (group <= 1) launch_group.template operator()<Cache, 1>();
            else if (group <= 2) launch_group.template operator()<Cache, 2>();
            else if (group <= 4) launch_group.template operator()<Cache, 4>();
            else if (group <= 8) launch_group.template operator()<Cache, 8>();
            else launch_group.template operator()<Cache, kQsaSparseMaxGroup>();
        };
        if (!kv_view.pages) dispatch_group.template operator()<float>();
        else if (kv_view.dtype == DType::F16) dispatch_group.template operator()<half>();
        else if (kv_view.dtype == DType::BF16) dispatch_group.template operator()<__nv_bfloat16>();
        else if (kv_view.dtype == DType::F32) dispatch_group.template operator()<float>();
        else if (kv_view.dtype == DType::Q8_0) dispatch_group.template operator()<int8_t>();
        else if (kv_view.dtype == DType::K8V4) dispatch_group.template operator()<uint8_t>();
        else if (kv_view.dtype == DType::K4V4) dispatch_group.template operator()<KvQ4>();
        else if (kv_view.dtype == DType::NVFP4) dispatch_group.template operator()<KvNvfp4>();
        else if (kv_view.dtype == DType::TQ3) dispatch_group.template operator()<KvTq3>();
        else throw std::invalid_argument("QSA paged GQA unsupported KV dtype");

        if (splits > 1) {
            const dim3 merge_grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(M));
            k_qsa_sparse_gqa_merge<<<merge_grid, head_dim, 0, stream>>>(
                part_out, part_m, part_l, out, q_heads, head_dim, splits);
        }
        return;
    }

    const int threads = qsa_round_threads(head_dim);
    const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(M));

    auto launch = [&]<typename Cache>() {
        const Cache* kc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(k_contig);
        const Cache* vc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(v_contig);
        k_qsa_sparse_gqa<Cache><<<grid, threads, smem_bytes, stream>>>(
            q, kc, vc, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride);
    };
    if (!kv_view.pages) launch.template operator()<float>();
    else if (kv_view.dtype == DType::F16) launch.template operator()<half>();
    else if (kv_view.dtype == DType::BF16) launch.template operator()<__nv_bfloat16>();
    else if (kv_view.dtype == DType::F32) launch.template operator()<float>();
    else if (kv_view.dtype == DType::Q8_0) launch.template operator()<int8_t>();
    else if (kv_view.dtype == DType::K8V4) launch.template operator()<uint8_t>();
    else if (kv_view.dtype == DType::K4V4) launch.template operator()<KvQ4>();
    else if (kv_view.dtype == DType::NVFP4) launch.template operator()<KvNvfp4>();
    else if (kv_view.dtype == DType::TQ3) launch.template operator()<KvTq3>();
    else throw std::invalid_argument("QSA paged GQA unsupported KV dtype");
}

cudaError_t load_qsa_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_qsa_pool<true, false>);
}

}  // namespace fusionrt::cuda_ops
