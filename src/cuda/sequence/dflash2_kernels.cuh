#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fusionrt::cuda_ops {

constexpr int kDFlash2AttnSplits = 32;
constexpr int kDFlash2TopKParts = 64;

// Copies mask_embed[hidden] into x[1..rows-1, hidden] (leaving row 0 = anchor untouched).
void dflash2_fill_mask_rows_f32(const float* mask_embed, float* x, int rows, int hidden, cudaStream_t stream);

// Device-driven or host-driven Q/K per-head RMSNorm + NeoX RoPE + BF16 ring append.
// Writes K, V into ring[(pos + r) % cap, kv_heads * head_dim].
// If pos_dev != nullptr, reads pos = *pos_dev (100% CUDA Graph safe); otherwise uses host_pos.
// If q == nullptr, only updates K, V rings (used by commit()).
void dflash2_ring_qk_append_f32(
    float* q, const float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    void* key_ring_bf16, void* value_ring_bf16,
    int rows, int num_q_heads, int num_kv_heads, int head_dim, int ring_cap,
    const int32_t* pos_dev, int host_pos,
    float rope_theta, float rms_eps, cudaStream_t stream);

// Split-K ring-native BF16 GQA attention for DFlash 2 (ZERO copy_ring).
// meta_dev[3] = {anchor, pos, min_pos}. Attends over [max(min_pos, pos - window), pos + rows).
// part_buf needs at least rows * num_q_heads * kDFlash2AttnSplits * (head_dim + 2) floats.
size_t dflash2_ring_attn_scratch_floats(int rows, int num_q_heads, int head_dim);

void dflash2_ring_attn_splitk_f32(
    const float* q, const void* key_ring_bf16, const void* value_ring_bf16,
    float* out, float* part_buf,
    int rows, int num_q_heads, int num_kv_heads, int head_dim,
    int ring_cap, int window, bool causal, float scale,
    const int32_t* meta_dev, cudaStream_t stream);

// Single-launch batched top-K over [rows, vocab] FP32 logits (k <= 32).
// If row_map != nullptr, maps local column index i -> row_map[i] directly in stage 1.
// part_vals needs rows * kDFlash2TopKParts * k floats; part_ids needs rows * kDFlash2TopKParts * k int32s.
void dflash2_topk_batch_f32(
    const float* logits, int rows, int vocab, int k,
    float* out_vals, int32_t* out_ids,
    float* part_vals, int32_t* part_ids,
    cudaStream_t stream, const int32_t* row_map = nullptr);

// A non-owning view. Columns mirror the current unique token list. Refresh
// changed columns on the proposal stream before using the cached selector.
struct DFlash2ShortlistCache {
    uint16_t* pred;
    uint16_t* succ;
    int32_t* column;
};

void dflash2_refresh_shortlist(DFlash2ShortlistCache cache, const int32_t* ids,
    int first, int count, int rank, const uint16_t* pred, const uint16_t* succ, cudaStream_t stream);

// GPU candidate path selector (greedy when meta_dev[3]==0, stochastic when >0).
// meta_dev[10] = {anchor, pos, ring_start, temp_bits, top_p_bits, draft_top_k,
//                 seed_lo, seed_hi, presence_penalty_bits, min_p_bits}.
// When out_probs != nullptr (stochastic), writes normalized conditional draft probabilities
// [limit, top_k] aligned with top_ids.
struct DFlash2Pick {
    int32_t id;
    float confidence;
};
void dflash2_candidate_path_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, float* out_probs, cudaStream_t stream, DFlash2ShortlistCache cache = {},
    const uint8_t* presence_mask = nullptr);
void dflash2_candidate_path_greedy_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, cudaStream_t stream, DFlash2ShortlistCache cache = {});

}  // namespace fusionrt::cuda_ops
