#include "qsa_attention.h"
#include "../cuda_common.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace fusionrt::cuda_ops {

namespace {

constexpr int kQsaTopKMax = 64;
constexpr int kQsaLargeTopKMax = 512;
constexpr int kQsaIndexerThreads = 256;

int qsa_round_threads(int dim) {
    const int rounded = ((dim + 31) / 32) * 32;
    return std::min(256, std::max(32, rounded));
}

// -----------------------------------------------------------------------------
// Micro-block pooling of index keys (mean -> optional RMSNorm -> RoPE)
// -----------------------------------------------------------------------------
template <bool HasNorm>
__global__ void k_qsa_pool(const float* __restrict__ raw, float* __restrict__ pooled,
                           const float* __restrict__ norm_w, int index_dim, int rope_dim,
                           float eps, bool offset_norm, float rope_theta, int block_offset) {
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
        const int pos = block_offset + b * kQsaBlockTokens;
        for (int p = tid; p < half; p += blockDim.x) {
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

// -----------------------------------------------------------------------------
// Shared indexer Top-K block selection
// -----------------------------------------------------------------------------
__device__ __forceinline__ bool qsa_better(float av, int ab, float bv, int bb) {
    if (ab < 0) return false;
    if (bb < 0) return true;
    return av > bv || (av == bv && ab < bb);
}

__global__ void k_qsa_indexer_topk_large(const float* __restrict__ index_q, const float* __restrict__ pooled_k,
                                         float* __restrict__ score_scratch, int32_t* __restrict__ topk_blocks,
                                         int index_heads, int index_dim, int total_blocks,
                                         int start_pos, int top_k, float score_scale, bool relu_scores) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float redv[32];
    __shared__ int redb[32];
    __shared__ int resb;
    __shared__ int sel[kQsaLargeTopKMax];

    const int q_pos = start_pos + m;
    int eligible = q_pos / kQsaBlockTokens;
    if (eligible > total_blocks) eligible = total_blocks;
    int32_t* dst = topk_blocks + static_cast<int64_t>(m) * top_k;

    if (eligible <= top_k) {
        for (int i = tid; i < top_k; i += blockDim.x) dst[i] = i < eligible ? i : -1;
        return;
    }

    const float* qrow = index_q + static_cast<int64_t>(m) * index_heads * index_dim;
    float* scores = score_scratch + static_cast<int64_t>(m) * total_blocks;
    for (int b = tid; b < eligible; b += blockDim.x) {
        const float* krow = pooled_k + static_cast<int64_t>(b) * index_dim;
        float acc = 0.0f;
        for (int h = 0; h < index_heads; ++h) {
            const float* qh = qrow + static_cast<int64_t>(h) * index_dim;
            float dot = 0.0f;
            for (int d = 0; d < index_dim; ++d) dot = fmaf(qh[d], krow[d], dot);
            acc += relu_scores ? fmaxf(0.0f, dot) : dot;
        }
        scores[b] = acc * score_scale;
    }
    __syncthreads();

    for (int r = 0; r < top_k; ++r) {
        float best_v = -INFINITY;
        int best_b = -1;
        for (int b = tid; b < eligible; b += blockDim.x) {
            const float s = scores[b];
            if (qsa_better(s, b, best_v, best_b)) { best_v = s; best_b = b; }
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
        if (tid == 0) {
            sel[r] = resb;
            if (resb >= 0) scores[resb] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int i = 1; i < top_k; ++i) {
            const int key = sel[i];
            int j = i - 1;
            while (j >= 0 && sel[j] > key) { sel[j + 1] = sel[j]; --j; }
            sel[j + 1] = key;
        }
    }
    __syncthreads();
    for (int i = tid; i < top_k; i += blockDim.x) dst[i] = sel[i];
}

__global__ void k_qsa_norm_rope_q(float* __restrict__ index_q, const float* __restrict__ norm_w,
                                  int index_heads, int index_dim, int rope_dim, float eps,
                                  float rope_theta, int start_pos) {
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
    const int pos = start_pos + m;
    for (int p = tid; p < half; p += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * p) / static_cast<float>(rope_dim));
        float sn = 0.0f, cs = 0.0f;
        sincosf(static_cast<float>(pos) * freq, &sn, &cs);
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
                                 int top_k, int start_pos, float attn_scale) {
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

    for (int d = tid; d < head_dim; d += blockDim.x) q_sh[d] = q[row_base + d];
    __syncthreads();

    const int q_pos = start_pos + m;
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

}  // namespace

void qsa_pool_index_keys_f32(const float* raw_index_k, float* pooled_k,
                             const float* norm_w, int num_complete_blocks,
                             int index_dim, int rope_dim, float eps, bool offset_norm,
                             float rope_theta, int block_offset, cudaStream_t stream) {
    if (num_complete_blocks <= 0) return;
    if (!raw_index_k || !pooled_k) throw std::invalid_argument("QSA pooling requires input and output");
    if (index_dim <= 0) throw std::invalid_argument("QSA pooling requires index_dim > 0");
    if (rope_dim < 0 || rope_dim > index_dim)
        throw std::invalid_argument("QSA pooling requires 0 <= rope_dim <= index_dim");

    const int threads = qsa_round_threads(index_dim);
    const size_t smem_bytes = (static_cast<size_t>(index_dim) + 32) * sizeof(float);
    auto launch = [&]<bool HasNorm>() {
        constexpr auto kernel = k_qsa_pool<HasNorm>;
        if (smem_bytes > 48 * 1024)
            FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        kernel<<<num_complete_blocks, threads, smem_bytes, stream>>>(
            raw_index_k, pooled_k, norm_w, index_dim, rope_dim, eps, offset_norm, rope_theta, block_offset);
    };
    if (norm_w) launch.template operator()<true>();
    else launch.template operator()<false>();
}

void qsa_indexer_topk_f32(const float* index_q, const float* pooled_k,
                          int32_t* topk_blocks, int M, int index_heads, int index_dim,
                          int total_blocks, int start_pos, int top_k, float score_scale,
                          cudaStream_t stream, bool relu_scores, float* score_scratch) {
    if (M == 0) return;
    if (M < 0 || start_pos < 0) throw std::invalid_argument("QSA indexer requires M >= 0 and start_pos >= 0");
    if (index_heads <= 0 || index_dim <= 0) throw std::invalid_argument("QSA indexer requires positive head/dim");
    if (total_blocks < 0) throw std::invalid_argument("QSA indexer requires total_blocks >= 0");
    if (top_k < 1 || top_k > kQsaLargeTopKMax) throw std::invalid_argument("QSA indexer requires 1 <= top_k <= 512");
    if (!index_q || !pooled_k || !topk_blocks) throw std::invalid_argument("QSA indexer requires all buffers");

    if (top_k > kQsaTopKMax || score_scratch != nullptr) {
        if (!score_scratch) throw std::invalid_argument("QSA indexer with top_k > 64 requires score_scratch");
        k_qsa_indexer_topk_large<<<M, kQsaIndexerThreads, 0, stream>>>(
            index_q, pooled_k, score_scratch, topk_blocks, index_heads, index_dim, total_blocks,
            start_pos, top_k, score_scale, relu_scores);
    } else {
        k_qsa_indexer_topk<<<M, kQsaIndexerThreads, 0, stream>>>(
            index_q, pooled_k, topk_blocks, index_heads, index_dim, total_blocks, start_pos,
            top_k, score_scale, relu_scores);
    }
}

void qsa_norm_rope_q_f32(float* index_q, const float* norm_w, int M, int index_heads,
                         int index_dim, int rope_dim, float eps, float rope_theta,
                         int start_pos, cudaStream_t stream) {
    if (M <= 0) return;
    const int threads = qsa_round_threads(index_dim);
    k_qsa_norm_rope_q<<<M * index_heads, threads, 0, stream>>>(
        index_q, norm_w, index_heads, index_dim, rope_dim, eps, rope_theta, start_pos);
}

void qsa_sparse_gqa_f32(const float* q, const float* k_contig, const float* v_contig,
                        CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                        int M, int q_heads, int kv_heads, int head_dim,
                        int top_k, int start_pos, float attn_scale, cudaStream_t stream) {
    if (M == 0) return;
    if (M < 0 || start_pos < 0) throw std::invalid_argument("QSA GQA requires M >= 0 and start_pos >= 0");
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0)
        throw std::invalid_argument("QSA GQA requires positive q_heads divisible by kv_heads");
    if (head_dim <= 0 || head_dim > 1024) throw std::invalid_argument("QSA GQA requires 1 <= head_dim <= 1024");
    if (top_k < 1 || top_k > kQsaLargeTopKMax) throw std::invalid_argument("QSA GQA requires 1 <= top_k <= 512");
    if (!q || !out || !topk_blocks) throw std::invalid_argument("QSA GQA requires q, out and topk_blocks");
    if (!kv_view.pages && (!k_contig || !v_contig))
        throw std::invalid_argument("QSA GQA requires contiguous K/V without a paged cache");

    const int threads = qsa_round_threads(head_dim);
    const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(M));

    auto launch = [&]<typename Cache>() {
        const Cache* kc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(k_contig);
        const Cache* vc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(v_contig);
        k_qsa_sparse_gqa<Cache><<<grid, threads, smem_bytes, stream>>>(
            q, kc, vc, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale);
    };
    if (!kv_view.pages) launch.template operator()<float>();
    else if (kv_view.dtype == DType::F16) launch.template operator()<half>();
    else if (kv_view.dtype == DType::BF16) launch.template operator()<__nv_bfloat16>();
    else if (kv_view.dtype == DType::F32) launch.template operator()<float>();
    else if (kv_view.dtype == DType::Q8_0) launch.template operator()<int8_t>();
    else if (kv_view.dtype == DType::K8V4) launch.template operator()<uint8_t>();
    else if (kv_view.dtype == DType::K4V4) launch.template operator()<KvQ4>();
    else throw std::invalid_argument("QSA paged GQA unsupported KV dtype");
}

}  // namespace fusionrt::cuda_ops
