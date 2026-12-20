#include "qsa_attention_impl.cuh"
#include "qsa_prompt.h"
#include "../qwen4_prompt_math.h"

namespace fusionrt::cuda_ops {

namespace {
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

using namespace qsa_detail;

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


void qsa_dequant_kv_to_f16(CudaKvView kv_view, void* k_f16, void* v_f16,
                           int num_tokens, int kv_heads, int head_dim, cudaStream_t stream) {
    if (num_tokens <= 0 || kv_heads <= 0 || head_dim <= 0) return;
    if (!kv_view.pages || !k_f16 || !v_f16 || (head_dim % 32) != 0)
        throw std::invalid_argument("qsa_dequant_kv_to_f16 requires paged KV and head_dim % 32 == 0");
    const int total_blocks = num_tokens * kv_heads * (head_dim / 32);
    const int grid = (total_blocks + 3) / 4;
    auto* ko = static_cast<half*>(k_f16);
    auto* vo = static_cast<half*>(v_f16);
    if (kv_view.dtype == DType::BF16)
        launch_qsa_dequant_typed<__nv_bfloat16>(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
    else if (kv_view.dtype == DType::Q8_0 || kv_view.dtype == DType::K8V4)
        qsa_dequant_kv_to_f16_quant8(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
    else if (kv_view.dtype == DType::K4V4 || kv_view.dtype == DType::NVFP4)
        qsa_dequant_kv_to_f16_quant4(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
    else if (kv_view.dtype == DType::TQ3)
        qsa_dequant_kv_to_f16_tq3(kv_view, ko, vo, num_tokens, kv_heads, head_dim, grid, stream);
    else
        throw std::invalid_argument("qsa_dequant_kv_to_f16 unsupported KV dtype");
}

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
                launch_qsa_prompt_256(q, reinterpret_cast<const half*>(k_contig), reinterpret_cast<const half*>(v_contig),
                                      topk_blocks, out, M, q_stride, start_pos, top_k, attn_scale, stream);
                return;
            }
            if (kv_view.dtype == DType::F16)
                launch_qsa_mma_typed<half>(q, k_contig, v_contig, contig_f16, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                           q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
            else if (kv_view.dtype == DType::BF16)
                launch_qsa_mma_typed<__nv_bfloat16>(q, k_contig, v_contig, contig_f16, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                                    q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
            else if (kv_view.dtype == DType::Q8_0 || kv_view.dtype == DType::K8V4)
                qsa_sparse_gqa_mma_quant8(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                          q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
            else if (kv_view.dtype == DType::K4V4 || kv_view.dtype == DType::NVFP4)
                qsa_sparse_gqa_mma_quant4(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                          q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);
            else
                qsa_sparse_gqa_mma_tq3(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                       q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, stream);

            if (splits > 1) {
                const dim3 merge_grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(M));
                k_qsa_sparse_gqa_merge<<<merge_grid, head_dim, 0, stream>>>(
                    part_out, part_m, part_l, out, q_heads, head_dim, splits);
            }
            return;
        }

        const size_t smem_bytes =
            (static_cast<size_t>(group) * (head_dim + kQsaSparseChunkCells + 3) + kQsaSparseChunkCells) * sizeof(float);

        if (!kv_view.pages || kv_view.dtype == DType::F32)
            launch_qsa_grouped_typed<float>(q, k_contig, v_contig, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                            q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else if (kv_view.dtype == DType::F16)
            launch_qsa_grouped_typed<half>(q, k_contig, v_contig, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                           q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else if (kv_view.dtype == DType::BF16)
            launch_qsa_grouped_typed<__nv_bfloat16>(q, k_contig, v_contig, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                                    q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else if (kv_view.dtype == DType::Q8_0 || kv_view.dtype == DType::K8V4)
            qsa_sparse_gqa_grouped_quant8(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                          q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else if (kv_view.dtype == DType::K4V4 || kv_view.dtype == DType::NVFP4)
            qsa_sparse_gqa_grouped_quant4(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                          q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else if (kv_view.dtype == DType::TQ3)
            qsa_sparse_gqa_grouped_tq3(kv_view.dtype, q, kv_view, topk_blocks, out, part_out, part_m, part_l,
                                       q_heads, kv_heads, head_dim, group, top_k, start_pos, attn_scale, splits, pos_dev, q_stride, grid, smem_bytes, stream);
        else
            throw std::invalid_argument("QSA paged GQA unsupported KV dtype");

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

    if (!kv_view.pages || kv_view.dtype == DType::F32)
        launch_qsa_scalar_typed<float>(q, k_contig, v_contig, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else if (kv_view.dtype == DType::F16)
        launch_qsa_scalar_typed<half>(q, k_contig, v_contig, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else if (kv_view.dtype == DType::BF16)
        launch_qsa_scalar_typed<__nv_bfloat16>(q, k_contig, v_contig, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else if (kv_view.dtype == DType::Q8_0 || kv_view.dtype == DType::K8V4)
        qsa_sparse_gqa_scalar_quant8(kv_view.dtype, q, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else if (kv_view.dtype == DType::K4V4 || kv_view.dtype == DType::NVFP4)
        qsa_sparse_gqa_scalar_quant4(kv_view.dtype, q, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else if (kv_view.dtype == DType::TQ3)
        qsa_sparse_gqa_scalar_tq3(kv_view.dtype, q, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride, grid, threads, smem_bytes, stream);
    else
        throw std::invalid_argument("QSA paged GQA unsupported KV dtype");
}

}  // namespace fusionrt::cuda_ops
