#include "flash_attention_impl.cuh"

namespace fusionrt::cuda_ops::flash_detail {

void gqa_splitk_part1_quant(
    DType kv_dtype, bool batched, bool grouped_kernel, int tile, int num_splits, int threads,
    const float* q, const void* k_cache, const void* v_cache,
    float* dst, float* stats,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, float scale,
    CudaKvView cache, int64_t plane_elements, int sliding_window,
    CudaPagedDecodeBatch batch, cudaStream_t stream) {
    const KvTileSource source{cache, k_cache, v_cache, plane_elements};
    auto dispatch = [&]<bool Batched>() {
        if (kv_dtype == DType::K8V4)
            launch_gqa_splitk_part1_typed<Batched, uint8_t>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::Q8_0)
            launch_gqa_splitk_part1_typed<Batched, int8_t>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::K4V4)
            launch_gqa_splitk_part1_typed<Batched, KvQ4>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else if (kv_dtype == DType::NVFP4)
            launch_gqa_splitk_part1_typed<Batched, KvNvfp4>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
        else
            launch_gqa_splitk_part1_typed<Batched, KvTq3>(grouped_kernel, tile, num_splits, threads, q, k_cache, v_cache, dst, stats,
                num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, cache, source, sliding_window, batch, stream);
    };
    if (batched) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
}

void gqa_prefill_causal_quant(
    DType kv_dtype, const float* q, int qs, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int start_pos, float scale,
    CudaKvView cache, int sliding_window, bool causal, const int* image_bounds, cudaStream_t stream,
    const float* attn_sinks) {
    if (kv_dtype == DType::K8V4)
        launch_gqa_prefill_causal_typed<uint8_t>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::Q8_0)
        launch_gqa_prefill_causal_typed<int8_t>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::K4V4)
        launch_gqa_prefill_causal_typed<KvQ4>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else if (kv_dtype == DType::NVFP4)
        launch_gqa_prefill_causal_typed<KvNvfp4>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
    else
        launch_gqa_prefill_causal_typed<KvTq3>(q, qs, k_cache, v_cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale, cache, sliding_window, causal, image_bounds, stream, attn_sinks);
}

}  // namespace fusionrt::cuda_ops::flash_detail
