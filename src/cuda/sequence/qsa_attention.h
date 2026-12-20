#pragma once
#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda/sequence_kernels.h"

namespace fusionrt::cuda_ops {

inline constexpr int kQsaBlockTokens = 4;
inline constexpr int kQsaTopkPartBlocks = 4096;
inline constexpr size_t kQsaScoreMagnitudeBytes = 2 * sizeof(unsigned);
inline constexpr size_t kQsaL2WindowBytes = 24ULL << 20;

inline constexpr bool qsa_indexer_mma_shape(int rows, int heads, int dim) {
    return rows >= 16 && heads == 4 && dim == 128;
}

inline constexpr bool qsa_indexer_bf16_shape(int rows, int heads, int dim, int top_k, bool relu_scores) {
    return rows >= 32 && heads == 4 && dim == 128 && top_k >= 64 && top_k <= 512 && relu_scores;
}

inline constexpr size_t qsa_indexer_part_scratch_bytes(int rows, int total_blocks, int top_k) {
    if (rows <= 0 || total_blocks <= kQsaTopkPartBlocks || top_k <= 0) return 0;
    const size_t parts = static_cast<size_t>((total_blocks + kQsaTopkPartBlocks - 1) / kQsaTopkPartBlocks);
    return static_cast<size_t>(rows) * parts * static_cast<size_t>(top_k) * sizeof(uint64_t);
}

// 1. Pool complete 4-token micro-blocks of raw index keys [kv_len, index_dim] ->
//    pooled_k[num_complete_blocks, index_dim], applying optional RMSNorm (norm_w, eps, offset_norm)
//    and RoPE at the block index. For MRoPE use the first token's coordinates,
//    compressed into block units. leading_tokens come from the previous chunk.
void qsa_pool_index_keys_f32(const float* raw_index_k, float* pooled_k,
                             const float* norm_w, int num_complete_blocks,
                             int index_dim, int rope_dim, float eps, bool offset_norm,
                             float rope_theta, int block_offset, cudaStream_t stream,
                             CudaMultimodalRope mrope = {}, int leading_tokens = 0,
                             CudaMultimodalRope pending = {});

void qsa_append_and_pool_m1_f32(const float* raw_index_k, float* pooled_k, float* raw_tail_k,
                                const float* norm_w, const int* pos_dev, int start_pos,
                                int block_tokens, int index_dim, int rope_dim, float eps,
                                bool offset_norm, float rope_theta, cudaStream_t stream,
                                CudaMultimodalRope mrope = {}, int32_t* group_positions = nullptr);

// 2. Shared QSA Indexer Top-K block selection:
//    index_q: [M, index_heads, index_dim] (already normed/RoPE'd)
//    pooled_k: [total_blocks, index_dim]
//    For query m at q_pos = start_pos + m, considers all complete blocks b in [0, q_pos / 4),
//    computes shared score(m, b) = sum_{h} (relu ? max(0, dot) : dot)(index_q[m, h], pooled_k[b]) * score_scale,
//    writes top-K block indices (sorted ascending by block id; -1 padded if < top_k eligible)
//    into topk_blocks[M, top_k]. Deterministic tie-break: smaller block index wins.
//    When top_k > 64 (up to 512), pass score_scratch[M, total_blocks].
//    Optional magnitude_scratch[2] enables tiled Tensor Core scores on supported shapes/devices;
//    candidates near the selection boundary are rescored with the scalar FP32 dot product.
void qsa_indexer_topk_f32(const float* index_q, const float* pooled_k,
                          int32_t* topk_blocks, int M, int index_heads, int index_dim,
                          int total_blocks, int start_pos, int top_k, float score_scale,
                          cudaStream_t stream, bool relu_scores = false, float* score_scratch = nullptr,
                          unsigned* magnitude_scratch = nullptr, const int* pos_dev = nullptr,
                          uint64_t* part_scratch = nullptr, size_t part_scratch_bytes = 0);

// 3. Sparse GQA Attention over contiguous F32 K/V or paged CudaKvView (F32 / F16 / BF16 / Q8_0 / K8V4 / K4V4):
//    q: [M, q_heads, head_dim]
//    topk_blocks: [M, top_k] (complete blocks < q_pos / 4, -1 padded)
//    out: [M, q_heads, head_dim]
//    Attends to all tokens in valid topk_blocks[m] (4 tokens each) PLUS tail tokens
//    [ (q_pos / 4) * 4 .. q_pos ] with online softmax in FP32. Indexer scores are NOT added.
//    Optional split_scratch (of size >= qsa_sparse_gqa_split_floats(...) floats) enables
//    parallel Split-K execution across SMs for long top_k.
int qsa_sparse_gqa_splits(int M, int kv_heads, int top_k, int head_dim, int q_heads);
size_t qsa_sparse_gqa_split_floats(int M, int q_heads, int kv_heads, int head_dim, int top_k);

// 3b. Dequantize paged quantized KV [0 .. num_tokens) once into contiguous FP16 [num_tokens, kv_heads, head_dim]
//     so multi-query sparse QSA prefill attends over flat FP16 without repeating per-query dequantization.
void qsa_dequant_kv_to_f16(CudaKvView kv_view, void* k_f16, void* v_f16,
                           int num_tokens, int kv_heads, int head_dim, cudaStream_t stream);

// Compact K4V4/NVFP4 cells: one byte per element per plane, with the same FP16 MMA operands.
// Optional packed_cells tracks already-packed 4-token cells across consecutive tiles so long
// prefill sweeps pack each prefix cell once instead of repacking [0..pos+m) on every tile.
bool qsa_try_cells(CudaKvView cache, void* keys, void* values, const float* q, const int32_t* ids,
                   float* out, int m, int nq, int nkv, int hd, int blocks, int pos,
                   float scale, int stride, cudaStream_t stream,
                   int* packed_cells = nullptr);

// q_stride is the distance between Q rows in floats. Zero means
// contiguous. A packed projection stores K and V after each Q row.
void qsa_sparse_gqa_f32(const float* q, const float* k_contig, const float* v_contig,
                        CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                        int M, int q_heads, int kv_heads, int head_dim,
                        int top_k, int start_pos, float attn_scale, cudaStream_t stream,
                        float* split_scratch = nullptr, size_t split_scratch_floats = 0,
                        const int* pos_dev = nullptr, int q_stride = 0);

// 4. QSA Indexer Q norm + partial NeoX RoPE in-place on index_q[M, index_heads, index_dim].
void qsa_norm_rope_q_f32(float* index_q, const float* norm_w, int M, int index_heads,
                         int index_dim, int rope_dim, float eps, float rope_theta,
                         int start_pos, cudaStream_t stream, const int* pos_dev = nullptr,
                         CudaMultimodalRope mrope = {});

}  // namespace fusionrt::cuda_ops
#endif
