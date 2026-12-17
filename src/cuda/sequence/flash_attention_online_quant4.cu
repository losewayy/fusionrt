#include "flash_attention_online.cuh"

namespace fusionrt::cuda_ops {

namespace flash_detail {

void gqa_prefill_online_quant4(
    DType dtype, int head_dim, const float* q, int q_stride,
    CudaKvView cache, const void* k_cache, const void* v_cache, int64_t plane_elements, float* out,
    int rows, int q_heads, int kv_heads, int start_pos, float scale2,
    int sliding_window, const int* image_bounds, bool causal, cudaStream_t stream) {
    const KvTileSource source{cache, k_cache, v_cache, plane_elements};
    auto dispatch = [&]<int HD, int Warps>() {
        if (dtype == DType::K4V4)
            launch_gqa_prefill_online_typed<HD, Warps, KvQ4>(q, q_stride, source, out, rows, q_heads, kv_heads,
                                                             start_pos, scale2, sliding_window, image_bounds, causal, stream);
        else if (dtype == DType::NVFP4)
            launch_gqa_prefill_online_typed<HD, Warps, KvNvfp4>(q, q_stride, source, out, rows, q_heads, kv_heads,
                                                                start_pos, scale2, sliding_window, image_bounds, causal, stream);
        else
            launch_gqa_prefill_online_typed<HD, Warps, KvTq3>(q, q_stride, source, out, rows, q_heads, kv_heads,
                                                              start_pos, scale2, sliding_window, image_bounds, causal, stream);
    };
    if (head_dim == 64) dispatch.template operator()<64, 4>();
    else if (head_dim == 128) dispatch.template operator()<128, 4>();
    else if (head_dim == 256) dispatch.template operator()<256, 4>();
    else dispatch.template operator()<512, 4>();
}

}  // namespace flash_detail

cudaError_t load_gqa_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, flash_detail::k_gqa_prefill_online<256, 4, KvQ4, false, false>);
}

}  // namespace fusionrt::cuda_ops
