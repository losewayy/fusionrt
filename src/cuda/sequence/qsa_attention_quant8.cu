#include "qsa_attention_impl.cuh"

namespace fusionrt::cuda_ops::qsa_detail {

void qsa_dequant_kv_to_f16_quant8(CudaKvView kv_view, half* ko, half* vo,
                                  int num_tokens, int kv_heads, int head_dim,
                                  int grid, cudaStream_t stream) {
    if (kv_view.dtype == DType::K8V4)
        launch_qsa_dequant_typed<uint8_t>(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
    else
        launch_qsa_dequant_typed<int8_t>(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
}

void qsa_sparse_gqa_mma_quant8(DType dtype, const float* q, CudaKvView kv_view,
                               const int32_t* topk_blocks, float* out,
                               float* part_out, float* part_m, float* part_l,
                               int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                               float attn_scale, int splits, const int* pos_dev, int q_stride,
                               dim3 grid, cudaStream_t stream) {
    if (dtype == DType::K8V4)
        launch_qsa_mma_typed<uint8_t>(q, nullptr, nullptr, false, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                      q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
    else
        launch_qsa_mma_typed<int8_t>(q, nullptr, nullptr, false, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                     q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
}

void qsa_sparse_gqa_grouped_quant8(DType dtype, const float* q, CudaKvView kv_view,
                                   const int32_t* topk_blocks, float* out,
                                   float* part_out, float* part_m, float* part_l,
                                   int q_heads, int kv_heads, int head_dim, int group, int top_k, int start_pos,
                                   float attn_scale, int splits, const int* pos_dev, int q_stride,
                                   dim3 grid, size_t smem_bytes, cudaStream_t stream) {
    if (dtype == DType::K8V4)
        launch_qsa_grouped_typed<uint8_t>(q, nullptr, nullptr, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                          q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
    else
        launch_qsa_grouped_typed<int8_t>(q, nullptr, nullptr, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                         q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
}

void qsa_sparse_gqa_scalar_quant8(DType dtype, const float* q, CudaKvView kv_view,
                                  const int32_t* topk_blocks, float* out,
                                  int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                                  float attn_scale, const int* pos_dev, int q_stride,
                                  dim3 grid, int threads, size_t smem_bytes, cudaStream_t stream) {
    if (dtype == DType::K8V4)
        launch_qsa_scalar_typed<uint8_t>(q, nullptr, nullptr, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else
        launch_qsa_scalar_typed<int8_t>(q, nullptr, nullptr, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
}

}  // namespace fusionrt::cuda_ops::qsa_detail
