#pragma once

#include "cuda_session.h"
#include "cuda_weights.h"
#include "gdn_replay_records.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cstdint>
#include <span>
#include <vector>

namespace fusionrt {

// Read-only verify records for Qwen4Exp PLE conv state and QSA indexer tails.
// Mirrors GdnReplay so speculative verification never mutates live state and
// folds the accepted prefix in O(1) without recomputation.
struct Qwen4ExpReplay {
    Tensor ple_norm_record;          // [max_rows, hc * H] F32 (empty if no PLE)
    std::vector<Tensor> qsa_raw_k;   // per QSA layer: [max_rows, idx_dim] F32
    std::vector<int32_t> tokens;     // tokens passed to the last verify call
    int start_pos = 0;

    Qwen4ExpReplay(CudaContext& ctx, const CudaModelWeights& weights, int max_rows);

    void fold(CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& state, int columns) const;
};

// Executes the full Qwen4Exp trunk (layers 0 .. num_layers - 1) and optionally
// computes final logits via output_hc_{norm,down,up} + lm_head.
// When nextn_out != nullptr, writes pre-mixer res_hc [M, hc * H] into nextn_out.
void execute_qwen4exp_trunk_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const Tensor& tok_embd_in, std::span<const int32_t> host_tokens, Tensor& logits_buf,
    int M, int start_pos, bool use_fused, bool compute_logits, bool all_logits,
    bool verify = false, float* nextn_out = nullptr,
    GdnReplay* gdn_replay = nullptr, Qwen4ExpReplay* q4_replay = nullptr,
    LayerTrace* layer_trace = nullptr);

// Populates KV cache and QSA indexer K cache for verified Qwen4Exp MTP rows (blk.num_layers).
// `seed` has shape [rows, hc * H] (or [rows - 1, hc * H] when zero_first is true).
void append_qwen4exp_mtp_kv_rows_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& ids, const float* seed,
    int position, int rows, bool zero_first, bool use_fused);

// Runs one Qwen4Exp MTP draft step (blk.num_layers): projects (token, seed [1, hc*H]),
// runs HC-QSA + HC-MoE, writes updated res_hc [1, hc*H] into next_hidden_out, and writes
// draft logits [vocab] into logits_buf via nextn.hc_head_{norm,down,up} + head.
void execute_qwen4exp_mtp_step_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& tok_id_dev,
    const float* seed_hc, float* next_hidden_out, Tensor& logits_buf,
    int position, bool use_draft_hidden, bool use_fused);

}  // namespace fusionrt
#endif
