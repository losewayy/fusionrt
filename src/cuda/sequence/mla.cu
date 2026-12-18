#include "attention_common.cuh"
#include "fusionrt/cuda_ext_kernels.h"

#include <algorithm>

namespace fusionrt::cuda_ops {
namespace {

template <typename T>
__device__ void rotate_pair(const float* x, T* y, int pair, int pos,
                            const float* frequencies, float amplitude) {
    const int i = 2 * pair;
    if (!frequencies) {
        y[i] = static_cast<T>(x[i] * amplitude);
        y[i + 1] = static_cast<T>(x[i + 1] * amplitude);
        return;
    }
    float s, c;
    sincosf(pos * frequencies[pair], &s, &c);
    y[i] = static_cast<T>((x[i] * c - x[i + 1] * s) * amplitude);
    y[i + 1] = static_cast<T>((x[i] * s + x[i + 1] * c) * amplitude);
}

template <typename Cache>
__global__ void k_mla_append(const float* kv, const float* norm, const float* frequencies,
                             CudaKvView cache, int rank, int rope, int start, const int* pos_dev,
                             float eps, float amplitude) {
    const int row = blockIdx.x;
    const int pos = (pos_dev ? *pos_dev : start) + row;
    const int width = rank + rope;
    const float* src = kv + static_cast<size_t>(row) * width;
    auto* dst = kv_row<false>(static_cast<Cache*>(nullptr), cache, pos, 0, 1, width);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) sum += src[i] * src[i];
    __shared__ float reduction[32];
    const float rms = rsqrtf(block_reduce_sum(sum, reduction) / rank + eps);
    auto transform = [&]<typename T>(T* output) {
        for (int i = threadIdx.x; i < rank; i += blockDim.x)
            output[i] = static_cast<T>(src[i] * rms * norm[i]);
        for (int i = threadIdx.x; i < rope / 2; i += blockDim.x)
            rotate_pair(src + rank, output + rank, i, pos, frequencies, amplitude);
    };
    if constexpr (std::is_same_v<Cache, int8_t>) {
        extern __shared__ float latent[];
        transform(latent);
        __syncthreads();
        auto* scales = kv_scales<false>(cache, pos, 0, width);
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            kv_quantize(latent[i], dst, scales, i);
    } else {
        transform(dst);
    }
}

// Each warp projects one output channel of its head. The Q projection also
// copies the independently rotated positional channels beside the absorbed Q.
template <typename Weight, bool Query>
__global__ void k_mla_project(const float* x, const Weight* weights, float* out,
                              const float* frequencies, int heads, int in_dim, int out_dim,
                              int rope, int start, const int* pos_dev, float amplitude) {
    const int row = blockIdx.x / heads, head = blockIdx.x % heads;
    const int lane = threadIdx.x & 31;
    const int input_stride = in_dim + (Query ? rope : 0);
    const int output_stride = out_dim + (Query ? rope : 0);
    const float* src = x + static_cast<size_t>(blockIdx.x) * input_stride;
    float* dst = out + static_cast<size_t>(blockIdx.x) * output_stride;
    const Weight* matrix = weights + static_cast<size_t>(head) * out_dim * in_dim;
    for (int o = threadIdx.x / 32; o < out_dim; o += blockDim.x / 32) {
        float sum = 0.0f;
        const Weight* w = matrix + static_cast<size_t>(o) * in_dim;
        for (int i = lane; i < in_dim; i += 32)
            sum = fmaf(src[i], static_cast<float>(w[i]), sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) dst[o] = sum;
    }
    if constexpr (Query) {
        const int pos = (pos_dev ? *pos_dev : start) + row;
        for (int i = threadIdx.x; i < rope / 2; i += blockDim.x)
            rotate_pair(src + in_dim, dst + out_dim, i, pos, frequencies, amplitude);
    }
}

template <typename Cache>
__global__ void k_mla_causal(const float* queries, float* out, CudaKvView cache,
                             int heads, int rank, int width, int start, const int* pos_dev, float scale,
                             int splits, float* partial_ml) {
    const int row = blockIdx.x / heads;
    const int last = (pos_dev ? *pos_dev : start) + row;
    const float* src = queries + static_cast<size_t>(blockIdx.x) * width;
    extern __shared__ float scratch[];
    float* q = scratch;
    float* acc = q + width;
    __shared__ float reduction[32];
    for (int i = threadIdx.x; i < width; i += blockDim.x) q[i] = src[i];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    float max_score = -INFINITY, mass = 0.0f;
    const int split = blockIdx.y;
    const int first = static_cast<int>(static_cast<int64_t>(last + 1) * split / splits);
    const int end = static_cast<int>(static_cast<int64_t>(last + 1) * (split + 1) / splits);
    for (int token = first; token < end; ++token) {
        const auto* kv = kv_row<false>(static_cast<Cache*>(nullptr), cache, token, 0, 1, width);
        float dot = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            dot = fmaf(q[i], kv_value<false>(kv, cache, token, 0, width, i), dot);
        const float score = block_reduce_sum(dot, reduction) * scale;
        if (score == -INFINITY) {
            __syncthreads();
            continue;
        }
        const float peak = fmaxf(max_score, score);
        const float keep = expf(max_score - peak), add = expf(score - peak);
        for (int i = threadIdx.x; i < rank; i += blockDim.x)
            acc[i] = fmaf(add, kv_value<false>(kv, cache, token, 0, width, i), keep * acc[i]);
        mass = keep * mass + add;
        max_score = peak;
        __syncthreads();
    }
    const size_t part = static_cast<size_t>(blockIdx.x) * splits + split;
    if (partial_ml && threadIdx.x == 0) {
        partial_ml[2 * part] = max_score;
        partial_ml[2 * part + 1] = mass;
    }
    float* dst = out + part * rank;
    const float inv = partial_ml ? 1.0f : (mass > 0.0f ? 1.0f / mass : 0.0f);
    for (int i = threadIdx.x; i < rank; i += blockDim.x) dst[i] = acc[i] * inv;
}

constexpr int MlaWarps = 4;

// Broadcast the sum in the reduction itself. Both the score owner and all
// latent output lanes consume the result.
__device__ __forceinline__ float mla_warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

template <typename Cache, int Tile>
__device__ __forceinline__ void stage_mla(float* dst, CudaKvView cache, int base, int end, int width) {
    static_assert(kKvPageTokens % Tile == 0);
    const int valid = (end - base) * width;
    if constexpr (std::is_same_v<Cache, float>) {
        if (width % 4 == 0) {
            const auto* src = kv_row<false>(static_cast<float*>(nullptr), cache, base, 0, 1, width);
            for (int i = threadIdx.x * 4; i < Tile * width; i += 4 * blockDim.x)
                attention_copy_16(dst + i, src + i, i < valid ? 16 : 0);
            attention_commit();
            return;
        }
    }
    for (int i = threadIdx.x; i < Tile * width; i += blockDim.x) {
        float value = 0.0f;
        if (i < valid) {
            const int token = base + i / width;
            const auto* src = kv_row<false>(static_cast<Cache*>(nullptr), cache, token, 0, 1, width);
            value = kv_value<false>(src, cache, token, 0, width, i % width);
        }
        dst[i] = value;
    }
    attention_commit();
}

template <int Chunks>
inline constexpr int mla_tile = Chunks <= 8 ? 16 : Chunks <= 18 ? 8 : 4;

// Each warp owns one head. All four heads consume the same FP32 latent tile
// for both the absorbed QK dot products and the weighted latent output.
template <typename Cache, int Chunks, int FixedRank = 0>
__global__ __launch_bounds__(32 * MlaWarps)
void k_mla_grouped(const float* queries, float* out, CudaKvView cache, int heads, int groups,
                    int rank, int width, int start, const int* pos_dev, float scale,
                    int splits, float* partial_ml) {
    constexpr int Tile = mla_tile<Chunks>;
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (FixedRank != 0) {
        rank = FixedRank;
        width = 32 * Chunks;
    }
    extern __shared__ __align__(16) float tile[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x / groups, head = (blockIdx.x % groups) * MlaWarps + warp;
    const int split = blockIdx.y, len = (pos_dev ? *pos_dev : start) + row + 1;
    const int begin = attention_split_tile<Tile>(0, len, split, splits);
    const int end = attention_split_tile<Tile>(0, len, split + 1, splits);
    const size_t query_id = static_cast<size_t>(row) * heads + head;
    const bool active = head < heads;
    float q[Chunks], acc[Chunks]{};
    if (active) {
        const float* src = queries + query_id * width;
        #pragma unroll
        for (int d = 0; d < Chunks; ++d) {
            const int col = 32 * d + lane;
            q[d] = col < width ? src[col] : 0.0f;
        }
    }
    auto load = [&](int stage, int base) {
        stage_mla<Cache, Tile>(tile + stage * Tile * width, cache, base, len, width);
    };
    float peak = -INFINITY, mass = 0.0f;
    if (begin < end) {
        load(0, begin);
        attention_wait();
        __syncthreads();
    }
    int stage = 0;
    for (int base = begin; base < end; base += Tile, stage ^= 1) {
        const bool more = base + Tile < end;
        if (more) load(stage ^ 1, base + Tile);
        if (active) {
            const auto* latent = tile + stage * Tile * width;
            const int count = min(Tile, len - base);
            float score = -INFINITY;
            #pragma unroll 1
            for (int t = 0; t < count; ++t) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < Chunks; ++d) {
                    const int col = 32 * d + lane;
                    if (col < width) dot = fmaf(q[d], latent[t * width + col], dot);
                }
                dot = mla_warp_sum(dot);
                if (lane == t) score = dot * scale;
            }
            float next = fmaxf(score, peak);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                next = fmaxf(next, __shfl_xor_sync(mask, next, off));
            const float keep = peak == next ? 1.0f : __expf(peak - next);
            const float p = score != -INFINITY ? __expf(score - next) : 0.0f;
            mass = fmaf(keep, mass, mla_warp_sum(p));
            peak = next;
            #pragma unroll
            for (auto& a : acc) a *= keep;
            #pragma unroll 1
            for (int t = 0; t < count; ++t) {
                const float w = __shfl_sync(mask, p, t);
                if (w == 0.0f) continue;
                #pragma unroll
                for (int d = 0; d < Chunks; ++d) {
                    const int col = 32 * d + lane;
                    if (col < rank) acc[d] = fmaf(w, latent[t * width + col], acc[d]);
                }
            }
        }
        if (more) {
            attention_wait();
            __syncthreads();
        }
    }
    if (active) {
        const size_t part = query_id * splits + split;
        if (partial_ml && lane == 0) {
            partial_ml[2 * part] = peak;
            partial_ml[2 * part + 1] = mass;
        }
        float* dst = out + part * rank;
        const float inv = partial_ml ? 1.0f : (mass > 0.0f ? 1.0f / mass : 0.0f);
        #pragma unroll
        for (int d = 0; d < Chunks; ++d) {
            const int col = 32 * d + lane;
            if (col < rank) dst[col] = acc[d] * inv;
        }
    }
}

__global__ void k_mla_split_reduce(const float* partial_out, const float* partial_ml,
                                    float* out, int rank, int splits) {
    const size_t row = blockIdx.x, part = row * splits;
    // Round the loop bound up so that all lanes reach the warp shuffles.
    for (int col = threadIdx.x; col < ((rank + 31) / 32) * 32; col += blockDim.x) {
        const float v = attention_merge_splits(partial_out + part * rank, partial_ml + 2 * part,
                                                col, rank, splits);
        if (col < rank) out[row * rank + col] = v;
    }
}

}  // namespace

void mla_attention_splitk_f32(const float* q, const float* kv, const float* kv_norm,
                              const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                              float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                              int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                              float eps, float scale, float rotary_amplitude,
                              int splits, float* split_workspace, cudaStream_t stream) {
    const int rank = static_cast<int>(k_b.shape[1]), nope = static_cast<int>(k_b.shape[2]);
    const int rope = head_dim - nope, width = rank + rope, value_dim = static_cast<int>(v_b.shape[1]);
    constexpr int threads = 128;
    const int blocks = rows * heads;
    if (splits < 1 || (splits > 1 && !split_workspace))
        throw std::invalid_argument("MLA split attention requires a positive split count and workspace for multiple splits");
    float* partial_ml = splits > 1 ? split_workspace : nullptr;
    float* partial_out = partial_ml ? partial_ml + 2 * static_cast<size_t>(blocks) * splits : latent_out;
    const auto dispatch_cache = [&]<typename Fun>(Fun&& fn) {
        switch (cache.dtype) {
            case DType::F32: fn.template operator()<float>(); break;
            case DType::F16: fn.template operator()<half>(); break;
            case DType::Q8_0: fn.template operator()<int8_t>(); break;
            default: throw std::invalid_argument("MLA latent KV supports F32, F16 and Q8_0");
        }
    };
    if (cache.dtype == DType::Q8_0 && width % 32 != 0)
        throw std::invalid_argument("Q8_0 MLA requires a latent width divisible by 32");
    dispatch_cache([&]<typename Cache>() {
        const size_t bytes = std::is_same_v<Cache, int8_t> ? width * sizeof(float) : 0;
        k_mla_append<Cache><<<rows, threads, bytes, stream>>>(kv, kv_norm, frequencies, cache, rank, rope,
                                                           start_pos, pos_dev, eps, rotary_amplitude);
    });
    if (k_b.dtype == DType::F32) {
        k_mla_project<float, true><<<blocks, threads, 0, stream>>>(q, k_b.ptr<float>(), q_absorbed, frequencies,
            heads, nope, rank, rope, start_pos, pos_dev, rotary_amplitude);
    } else {
        k_mla_project<half, true><<<blocks, threads, 0, stream>>>(q, k_b.ptr<half>(), q_absorbed, frequencies,
            heads, nope, rank, rope, start_pos, pos_dev, rotary_amplitude);
    }
    dispatch_cache([&]<typename Cache>() {
        if (width <= 1024) {
            const int groups = (heads + MlaWarps - 1) / MlaWarps;
            const dim3 grid(rows * groups, splits);
            auto launch = [&]<int Chunks, int FixedRank = 0>() {
                const size_t bytes = 2 * mla_tile<Chunks> * width * sizeof(float);
                k_mla_grouped<Cache, Chunks, FixedRank><<<grid, 32 * MlaWarps, bytes, stream>>>(
                    q_absorbed, partial_out, cache, heads, groups, rank, width, start_pos, pos_dev, scale, splits, partial_ml);
            };
            if (rank == 512 && width == 576) launch.template operator()<18, 512>();
            else if (width <= 128) launch.template operator()<4>();
            else if (width <= 256) launch.template operator()<8>();
            else if (width <= 576) launch.template operator()<18>();
            else launch.template operator()<32>();
        } else {
            const dim3 grid(blocks, splits);
            k_mla_causal<Cache><<<grid, threads, (width + rank) * sizeof(float), stream>>>(
                q_absorbed, partial_out, cache, heads, rank, width, start_pos, pos_dev, scale, splits, partial_ml);
        }
    });
    if (partial_ml) {
        const int reduce_threads = std::min(1024, ((rank + 31) / 32) * 32);
        k_mla_split_reduce<<<blocks, reduce_threads, 0, stream>>>(partial_out, partial_ml, latent_out, rank, splits);
    }
    if (v_b.dtype == DType::F32) {
        k_mla_project<float, false><<<blocks, threads, 0, stream>>>(latent_out, v_b.ptr<float>(), out,
            nullptr, heads, rank, value_dim, 0, 0, nullptr, 1.0f);
    } else {
        k_mla_project<half, false><<<blocks, threads, 0, stream>>>(latent_out, v_b.ptr<half>(), out,
            nullptr, heads, rank, value_dim, 0, 0, nullptr, 1.0f);
    }
}

size_t mla_attention_splitk_workspace_bytes(int rows, int heads, int rank, int splits) {
    return splits > 1 ? static_cast<size_t>(rows) * heads * splits * (rank + 2) * sizeof(float) : 0;
}

void mla_attention_f32(const float* q, const float* kv, const float* kv_norm,
                       const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                       float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                       int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                       float eps, float scale, float rotary_amplitude, cudaStream_t stream) {
    mla_attention_splitk_f32(q, kv, kv_norm, k_b, v_b, frequencies, q_absorbed, latent_out, out,
        cache, rows, heads, head_dim, start_pos, pos_dev, eps, scale, rotary_amplitude, 1, nullptr, stream);
}

namespace {

__device__ __forceinline__ void apply_dsa_rope_vec(const float* src, float* dst, int head_dim, int rope_dims,
                                                   int pos, const float* frequencies, float amplitude, bool rope_neox) {
    const int half = rope_dims / 2;
    for (int pair = threadIdx.x; pair < half; pair += blockDim.x) {
        float s, c;
        sincosf(pos * frequencies[pair], &s, &c);
        if (rope_neox) {
            const float x0 = src[pair];
            const float x1 = src[pair + half];
            dst[pair] = (x0 * c - x1 * s) * amplitude;
            dst[pair + half] = (x0 * s + x1 * c) * amplitude;
        } else {
            const int i = 2 * pair;
            const float x0 = src[i];
            const float x1 = src[i + 1];
            dst[i] = (x0 * c - x1 * s) * amplitude;
            dst[i + 1] = (x0 * s + x1 * c) * amplitude;
        }
    }
    for (int i = rope_dims + threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void k_dsa_prep_k(const float* k_raw, const float* k_norm_w, const float* k_norm_b,
                             const float* frequencies, float* k_cache,
                             int head_dim, int rope_dims, int start_pos, const int* pos_dev,
                             float eps, float amplitude, bool rope_neox) {
    const int row = blockIdx.x;
    const int pos = (pos_dev ? *pos_dev : start_pos) + row;
    const float* src = k_raw + static_cast<size_t>(row) * head_dim;
    extern __shared__ float smem[];
    __shared__ float red[32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = src[i];
        smem[i] = v;
        sum += v;
    }
    const float mean = block_reduce_sum(sum, red) / static_cast<float>(head_dim);
    __syncthreads();
    float var = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float d = smem[i] - mean;
        var += d * d;
    }
    const float inv_std = rsqrtf(block_reduce_sum(var, red) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float w = k_norm_w ? k_norm_w[i] : 1.0f;
        const float b = k_norm_b ? k_norm_b[i] : 0.0f;
        smem[i] = (smem[i] - mean) * inv_std * w + b;
    }
    __syncthreads();
    float* dst = k_cache + static_cast<size_t>(pos) * head_dim;
    if (frequencies && rope_dims > 0) {
        apply_dsa_rope_vec(smem, dst, head_dim, rope_dims, pos, frequencies, amplitude, rope_neox);
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = smem[i];
    }
}

__global__ void k_dsa_prep_q(const float* q_idx, const float* frequencies, float* q_rot_out,
                             int n_heads, int head_dim, int rope_dims, int start_pos, const int* pos_dev,
                             float amplitude, bool rope_neox) {
    const int row = blockIdx.x / n_heads;
    const int pos = (pos_dev ? *pos_dev : start_pos) + row;
    const float* src = q_idx + static_cast<size_t>(blockIdx.x) * head_dim;
    float* dst = q_rot_out + static_cast<size_t>(blockIdx.x) * head_dim;
    if (frequencies && rope_dims > 0) {
        apply_dsa_rope_vec(src, dst, head_dim, rope_dims, pos, frequencies, amplitude, rope_neox);
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
    }
}

__global__ void k_dsa_score(const float* q_rot, const float* k_cache, const float* weights, float* scores,
                            int n_heads, int head_dim, int topk, int score_stride,
                            int start_pos, const int* pos_dev) {
    const int row = blockIdx.y;
    const int pos = (pos_dev ? *pos_dev : start_pos) + row;
    const int kv_len = pos + 1;
    if (kv_len <= topk) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + warp;
    if (t >= score_stride) return;
    if (t >= kv_len) {
        if (lane == 0) scores[static_cast<size_t>(row) * score_stride + t] = -INFINITY;
        return;
    }
    const float* kt = k_cache + static_cast<size_t>(t) * head_dim;
    const float* qr = q_rot + static_cast<size_t>(row) * n_heads * head_dim;
    const float* wr = weights + static_cast<size_t>(row) * n_heads;
    const float q_scale = rsqrtf(static_cast<float>(head_dim));
    const float w_scale = rsqrtf(static_cast<float>(n_heads));
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = qr + static_cast<size_t>(h) * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot = fmaf(qh[d], kt[d], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float s = fmaxf(0.0f, dot * q_scale);
            total = fmaf(wr[h] * w_scale, s, total);
        }
    }
    if (lane == 0) scores[static_cast<size_t>(row) * score_stride + t] = total;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void k_dsa_select_topk(const float* scores, int32_t* topk_out,
                                  int topk, int score_stride, int start_pos, const int* pos_dev) {
    const int row = blockIdx.x;
    const int pos = (pos_dev ? *pos_dev : start_pos) + row;
    const int kv_len = pos + 1;
    int32_t* out = topk_out + static_cast<size_t>(row) * topk;
    if (kv_len <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) out[i] = i < kv_len ? i : -1;
        return;
    }
    const float* sc = scores + static_cast<size_t>(row) * score_stride;
    __shared__ uint32_t warp_sums[8];
    __shared__ uint32_t s_total;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        uint32_t c = 0u;
        for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
            if (float_to_ordered_u32(sc[t]) >= mid) ++c;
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
    __shared__ int s_out_idx;
    if (threadIdx.x == 0) s_out_idx = 0;
    __syncthreads();
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        if (float_to_ordered_u32(sc[t]) > lo) {
            const int p = atomicAdd(&s_out_idx, 1);
            if (p < topk) out[p] = t;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < kv_len; t += blockDim.x) {
        if (float_to_ordered_u32(sc[t]) == lo) {
            const int p = atomicAdd(&s_out_idx, 1);
            if (p < topk) out[p] = t;
        }
    }
}

template <typename Cache>
__global__ void k_mla_causal_sparse(const float* queries, float* out, CudaKvView cache,
                                    const int32_t* topk_indices, int topk,
                                    int heads, int rank, int width, int start, const int* pos_dev, float scale) {
    const int row = blockIdx.x / heads;
    const int kv_len = (pos_dev ? *pos_dev : start) + row + 1;
    const float* src = queries + static_cast<size_t>(blockIdx.x) * width;
    extern __shared__ float scratch[];
    float* q = scratch;
    float* acc = q + width;
    __shared__ float reduction[32];
    for (int i = threadIdx.x; i < width; i += blockDim.x) q[i] = src[i];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    const bool use_sparse = topk_indices && kv_len > topk;
    const int count = use_sparse ? topk : kv_len;
    const int32_t* row_idx = use_sparse ? (topk_indices + static_cast<size_t>(row) * topk) : nullptr;
    float max_score = -INFINITY, mass = 0.0f;
    for (int idx = 0; idx < count; ++idx) {
        const int token = use_sparse ? row_idx[idx] : idx;
        if (token < 0 || token >= kv_len) continue;
        const auto* kv = kv_row<false>(static_cast<Cache*>(nullptr), cache, token, 0, 1, width);
        float dot = 0.0f;
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            dot = fmaf(q[i], kv_value<false>(kv, cache, token, 0, width, i), dot);
        const float score = block_reduce_sum(dot, reduction) * scale;
        if (score == -INFINITY) {
            __syncthreads();
            continue;
        }
        const float peak = fmaxf(max_score, score);
        const float keep = expf(max_score - peak), add = expf(score - peak);
        for (int i = threadIdx.x; i < rank; i += blockDim.x)
            acc[i] = fmaf(add, kv_value<false>(kv, cache, token, 0, width, i), keep * acc[i]);
        mass = keep * mass + add;
        max_score = peak;
        __syncthreads();
    }
    float* dst = out + static_cast<size_t>(blockIdx.x) * rank;
    const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) dst[i] = acc[i] * inv;
}

}  // namespace

void dsa_indexer_topk_f32(const float* q_idx, const float* k_raw,
                          const float* k_norm_w, const float* k_norm_b,
                          const float* weights, const float* frequencies,
                          float* q_rot_out, float* k_cache, float* score_scratch, int32_t* topk_out,
                          int rows, int n_heads, int head_dim, int rope_dims, int topk,
                          int score_stride, int start_pos, const int* pos_dev,
                          float eps, float rotary_amplitude, bool rope_neox, cudaStream_t stream) {
    constexpr int threads = 128;
    k_dsa_prep_k<<<rows, threads, static_cast<size_t>(head_dim) * sizeof(float), stream>>>(
        k_raw, k_norm_w, k_norm_b, frequencies, k_cache,
        head_dim, rope_dims, start_pos, pos_dev, eps, rotary_amplitude, rope_neox);
    k_dsa_prep_q<<<rows * n_heads, threads, 0, stream>>>(
        q_idx, frequencies, q_rot_out, n_heads, head_dim, rope_dims,
        start_pos, pos_dev, rotary_amplitude, rope_neox);
    const int warps_per_block = 4;
    const dim3 score_grid((score_stride + warps_per_block - 1) / warps_per_block, rows);
    k_dsa_score<<<score_grid, warps_per_block * 32, 0, stream>>>(
        q_rot_out, k_cache, weights, score_scratch,
        n_heads, head_dim, topk, score_stride, start_pos, pos_dev);
    k_dsa_select_topk<<<rows, 256, 0, stream>>>(
        score_scratch, topk_out, topk, score_stride, start_pos, pos_dev);
}

void mla_attention_dsa_f32(const float* q, const float* kv, const float* kv_norm,
                           const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                           const int32_t* topk_indices, int topk,
                           float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                           int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                           float eps, float scale, float rotary_amplitude, cudaStream_t stream) {
    const int rank = static_cast<int>(k_b.shape[1]), nope = static_cast<int>(k_b.shape[2]);
    const int rope = head_dim - nope, width = rank + rope, value_dim = static_cast<int>(v_b.shape[1]);
    constexpr int threads = 128;
    const int blocks = rows * heads;
    const auto dispatch_cache = [&]<typename Fun>(Fun&& fn) {
        switch (cache.dtype) {
            case DType::F32: fn.template operator()<float>(); break;
            case DType::F16: fn.template operator()<half>(); break;
            case DType::Q8_0: fn.template operator()<int8_t>(); break;
            default: throw std::invalid_argument("MLA latent KV supports F32, F16 and Q8_0");
        }
    };
    if (cache.dtype == DType::Q8_0 && width % 32 != 0)
        throw std::invalid_argument("Q8_0 MLA requires a latent width divisible by 32");
    dispatch_cache([&]<typename Cache>() {
        const size_t bytes = std::is_same_v<Cache, int8_t> ? width * sizeof(float) : 0;
        k_mla_append<Cache><<<rows, threads, bytes, stream>>>(kv, kv_norm, frequencies, cache, rank, rope,
                                                           start_pos, pos_dev, eps, rotary_amplitude);
    });
    if (k_b.dtype == DType::F32) {
        k_mla_project<float, true><<<blocks, threads, 0, stream>>>(q, k_b.ptr<float>(), q_absorbed, frequencies,
            heads, nope, rank, rope, start_pos, pos_dev, rotary_amplitude);
    } else {
        k_mla_project<half, true><<<blocks, threads, 0, stream>>>(q, k_b.ptr<half>(), q_absorbed, frequencies,
            heads, nope, rank, rope, start_pos, pos_dev, rotary_amplitude);
    }
    dispatch_cache([&]<typename Cache>() {
        k_mla_causal_sparse<Cache><<<blocks, threads, (width + rank) * sizeof(float), stream>>>(
            q_absorbed, latent_out, cache, topk_indices, topk, heads, rank, width, start_pos, pos_dev, scale);
    });
    if (v_b.dtype == DType::F32) {
        k_mla_project<float, false><<<blocks, threads, 0, stream>>>(latent_out, v_b.ptr<float>(), out,
            nullptr, heads, rank, value_dim, 0, 0, nullptr, 1.0f);
    } else {
        k_mla_project<half, false><<<blocks, threads, 0, stream>>>(latent_out, v_b.ptr<half>(), out,
            nullptr, heads, rank, value_dim, 0, 0, nullptr, 1.0f);
    }
}

}  // namespace fusionrt::cuda_ops
