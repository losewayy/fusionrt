#include "flash_attention_impl.cuh"
#include "fusionrt/cost_model.h"

namespace fusionrt::cuda_ops {

namespace {
inline int gqa_effective_decode_splits(int visible, int kv_heads, int max_splits, bool fixed_splits,
                                       int tile, int length) {
    if (tile == 32) return select_decode_splits({}, visible, kv_heads, max_splits, true);
    if (fixed_splits) return max_splits;
    const int populated = visible > 0 ? (length - 1) / tile - (length - visible) / tile + 1 : 1;
    return std::min(populated, select_decode_splits({}, visible, kv_heads, max_splits));
}

template <bool Quantized, bool Batched = false>
__global__ void k_gqa_splitk_reduce(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    float* __restrict__ out,
    BlockQ8_1* __restrict__ q8_out, const float* __restrict__ gate,
    int num_q_heads, int head_dim, int num_splits, CudaPagedDecodeBatch batch = {},
    const float* __restrict__ attn_sinks = nullptr)
{
    const int qh = blockIdx.x, j = threadIdx.x;
    if (qh >= num_q_heads) return;

    const int64_t head = static_cast<int64_t>(Batched ? blockIdx.y : 0) * num_q_heads + qh;
    const int64_t row = head * num_splits;
    const int split_count = (Batched && batch.rows) ? batch.rows[blockIdx.y].splits : num_splits;
    const float sink = attn_sinks ? attn_sinks[qh] : -INFINITY;
    float value = attention_merge_splits(partial_out + row * head_dim,
        partial_ml + 2 * row, j, head_dim, split_count, sink);
    if (j >= head_dim) return;
    const int64_t col = head * head_dim + j;
    if constexpr (Quantized) {
        if (gate) value *= 1.0f / (1.0f + expf(-gate[col]));
        store_q8_1(value, q8_out + col / 32);
    } else {
        out[col] = value;
    }
}


}  // namespace

using namespace flash_detail;

int gqa_decode_split_capacity(const CostHardware& hw, int visible, int q_heads, int kv_heads,
                              int head_dim, DType dtype, int max_splits) {
    int blocks = q_heads;
    if (gqa_tile_shape(head_dim) && gqa_tile_dtype(dtype)) {
        const int group = q_heads / kv_heads, warps = gqa_decode_warps(group, head_dim);
        blocks = kv_heads * ((group + warps - 1) / warps);
    }
    return select_decode_splits(hw, visible, blocks, max_splits);
}

int gqa_paged_decode_row_splits(int q_heads, int kv_heads, int head_dim, int length,
                               int split_capacity, CudaKvView cache, int sliding_window) {
    const int visible = length - attention_first_key(length, sliding_window);
    const int tile = gqa_decode_tile(q_heads / kv_heads, head_dim, visible, split_capacity, cache.dtype, cache);
    // A batch uses one tile shape, but has independent lengths and split counts.
    // Use the same capacities as the equivalent standalone launch.
    return gqa_effective_decode_splits(visible, kv_heads, split_capacity, true, tile, length);
}


GqaDecodeLaunch gqa_splitk_decode_f32(
    const float* q, const void* k_cache, const void* v_cache,
    float* out, float* partial_out, float* partial_ml,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, int max_seq,
    float scale, int max_splits, cudaStream_t stream, bool fixed_splits, DType kv_dtype,
    BlockQ8_1* q8_out, const float* gate, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch,
    const float* attn_sinks)
{
    const bool shared_verify = !batch.rows && batch.count >= 2;
    if (batch.rows && (batch.count < 2 || batch.q_stride < int64_t{num_q_heads} * head_dim || !cache.pages ||
        cache.latent || kv_len_dev || (!q8_out && !out) || !partial_out || !partial_ml || max_splits < 1))
        throw std::invalid_argument("Invalid batched paged GQA decode binding");
    if (shared_verify && (batch.q_stride < int64_t{num_q_heads} * head_dim || cache.latent ||
        (!q8_out && !out) || !partial_out || !partial_ml || max_splits < 1))
        throw std::invalid_argument("Invalid batched verify GQA decode binding");
    const bool is_batched = batch.rows != nullptr || shared_verify;
    const int group = num_q_heads / num_kv_heads;
    const int visible = kv_len_host - attention_first_key(kv_len_host, sliding_window);
    const bool grouped_kernel = gqa_tile_shape(head_dim) && gqa_tile_dtype(kv_dtype);
    const int tile = grouped_kernel ? gqa_decode_tile(group, head_dim, visible, max_splits, kv_dtype, cache) : 1;
    const int num_splits = is_batched ? max_splits : gqa_effective_decode_splits(visible, num_kv_heads, max_splits,
        fixed_splits || kv_len_dev || q8_out, tile, kv_len_host);
    if (!is_batched) batch.count = 1;
    const bool write_partials = num_splits > 1 || q8_out || is_batched || attn_sinks != nullptr;
    const int threads = std::min(1024, std::max(32, ((head_dim + 31) / 32) * 32));
    const KvTileSource source{cache, k_cache, v_cache, int64_t{max_seq} * num_kv_heads * head_dim};
    auto* dst = write_partials ? partial_out : out;
    auto* stats = write_partials ? partial_ml : nullptr;

    auto dispatch_fp = [&]<bool Batched>() {
        if (kv_dtype == DType::F16)
            launch_gqa_splitk_part1_typed<Batched, half>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::BF16)
            launch_gqa_splitk_part1_typed<Batched, __nv_bfloat16>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::F8_E4M3)
            launch_gqa_splitk_part1_typed<Batched, __nv_fp8_e4m3>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::Q8_0 || kv_dtype == DType::K8V4 || kv_dtype == DType::K4V4 ||
                 kv_dtype == DType::NVFP4 || kv_dtype == DType::TQ3)
            gqa_splitk_part1_quant(kv_dtype, Batched, grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache,
                int64_t{max_seq} * num_kv_heads * head_dim, sliding_window, batch, stream);
        else
            launch_gqa_splitk_part1_typed<Batched, float>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
    };
    if (is_batched) dispatch_fp.template operator()<true>();
    else dispatch_fp.template operator()<false>();
    if (is_batched) {
        const dim3 grid(num_q_heads, batch.count);
        if (q8_out) {
            k_gqa_splitk_reduce<true, true><<<grid, threads, 0, stream>>>(
                partial_out, partial_ml, nullptr, q8_out, gate, num_q_heads, head_dim, num_splits, batch, attn_sinks);
        } else {
            k_gqa_splitk_reduce<false, true><<<grid, threads, 0, stream>>>(
                partial_out, partial_ml, out, nullptr, nullptr, num_q_heads, head_dim, num_splits, batch, attn_sinks);
        }
    } else if (q8_out) {
        k_gqa_splitk_reduce<true><<<num_q_heads, threads, 0, stream>>>(
            partial_out, partial_ml, nullptr, q8_out, gate, num_q_heads, head_dim, num_splits, {}, attn_sinks);
    } else if (num_splits > 1 || attn_sinks) {
        k_gqa_splitk_reduce<false><<<num_q_heads, threads, 0, stream>>>(
            partial_out, partial_ml, out, nullptr, nullptr, num_q_heads, head_dim, num_splits, {}, attn_sinks);
    }
    const int first = kv_len_host - visible;
    const int populated = visible > 0 ? std::min(num_splits, (kv_len_host - 1) / tile - first / tile + 1) : 0;
    return {num_splits, populated, tile, grouped_kernel};
}

void gqa_prefill_causal_f32(
    const float* q, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, int max_seq, float scale, cudaStream_t stream,
    int q_row_stride, DType kv_dtype, CudaKvView cache, int sliding_window, bool causal, const int* image_bounds,
    const float* attn_sinks)
{
    if (M == 0) return;
    const int qs = (q_row_stride > 0) ? q_row_stride : (num_q_heads * head_dim);
    if (!cache.pages && kv_is_block_quantized(kv_dtype) && !attn_sinks && sliding_window >= 0) {
        if (!gqa_tile_shape(head_dim))
            throw std::invalid_argument("Contiguous packed KV requires a tiled GQA head dimension");
        cache.dtype = kv_dtype;
        gqa_prefill_online_f32(q, qs, cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos,
            scale, stream, sliding_window, image_bounds, k_cache, v_cache, max_seq, causal);
        return;
    }
    if (kv_dtype == DType::F16)
        launch_gqa_prefill_causal_typed<half>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::BF16)
        launch_gqa_prefill_causal_typed<__nv_bfloat16>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::F8_E4M3)
        launch_gqa_prefill_causal_typed<__nv_fp8_e4m3>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::Q8_0 || kv_dtype == DType::K8V4 || kv_dtype == DType::K4V4 ||
             kv_dtype == DType::NVFP4 || kv_dtype == DType::TQ3)
        gqa_prefill_causal_quant(kv_dtype, q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else
        launch_gqa_prefill_causal_typed<float>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
}

}  // namespace fusionrt::cuda_ops
