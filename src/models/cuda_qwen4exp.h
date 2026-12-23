#pragma once

#include "cuda_session.h"
#include "cuda_weights.h"
#include "gdn_replay_records.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cstdint>
#include <span>
#include <vector>

namespace fusionrt {

struct DraftObservation;
class CudaPromptGroup;
struct CudaPromptSuffix;
class CudaPrefillProgress;

// Read-only verify records for Qwen4Exp PLE conv state and QSA indexer tails.
// Mirrors GdnReplay so speculative verification never mutates live state and
// folds the accepted prefix in O(1) without recomputation.
struct Qwen4ExpReplay {
    Tensor ple_norm_record;          // [max_rows, hc * H] F32 (empty if no PLE)
    std::vector<Tensor> qsa_raw_k;   // per QSA layer: [max_rows, idx_dim] F32
    std::vector<int32_t> tokens;     // tokens passed to the last verify call
    int start_pos = 0;
    cuda_ops::CudaMultimodalRope mrope{};

    Qwen4ExpReplay(CudaContext& ctx, const CudaModelWeights& weights, int max_rows);

    void fold(CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& state, int columns) const;
};

// Per-layer split CUDA Graph cache for M=1..9 qwen4exp decode/verify
// (pre-MoE per layer, QSA post-attention/pre-MoE, and final HC + LM head tail).
struct Qwen4ExpGraphCache {
    struct Key {
        const void* tok_embd = nullptr;
        const void* ple_emb = nullptr;
        const void* ple_source = nullptr;
        const void* res_hc = nullptr;
        const void* mixed = nullptr;
        const void* block_out = nullptr;
        const void* inject = nullptr;
        const void* logits = nullptr;
        const void* nextn_out = nullptr;
        const void* ple_conv = nullptr;
        const void* gdn_first = nullptr;
        const void* ple_norm_record = nullptr;
        const void* gdn_replay = nullptr;
        const void* q4_replay = nullptr;
        const void* pos_dev = nullptr;
        const void* kv_len_dev = nullptr;
        const void* draft_features = nullptr;
        std::vector<int> draft_layers;
        size_t scratch_offset = 0;
        bool use_fused = true;
        bool compute_logits = true;
        bool all_logits = false;
        bool verify = false;
        bool moe_fused = false;
        bool qsa_in_graph = false;
        bool qsa_sparse = false;
        int qsa_cap = 0;
        int M = 1;
        int num_layers = 0;

        bool operator==(const Key& o) const = default;
    };

    Key key{};
    bool initialized = false;
    bool capture_failed = false;
    bool headroom_denied = false;
    bool had_failure = false;
    int64_t last_shortfall_bytes = 0;
    bool last_step_captured = false;
    bool last_step_headroom_denied = false;
    bool last_step_capture_failed = false;
    bool last_step_recovered = false;
    bool last_step_used_graph = false;
    std::vector<std::unique_ptr<CudaGraphExec>> pre_attn;
    std::vector<std::unique_ptr<CudaGraphExec>> qsa_post_attn;
    std::vector<std::unique_ptr<CudaGraphExec>> fused_segments;
    std::unique_ptr<CudaGraphExec> tail;

    void reset() {
        for (auto& g : pre_attn) if (g) g->reset();
        for (auto& g : qsa_post_attn) if (g) g->reset();
        for (auto& g : fused_segments) if (g) g->reset();
        if (tail) tail->reset();
        pre_attn.clear();
        qsa_post_attn.clear();
        fused_segments.clear();
        tail.reset();
        initialized = false;
    }
};

// Split CUDA Graph cache for the M=1 Qwen4Exp MTP draft step (layer blk.num_layers):
// captures project+hc_attn before QSA, hc_post+hc_ffn after QSA, and final head tail after MoE.
struct Qwen4ExpMtpGraphCache {
    struct Key {
        const void* tok_id = nullptr;
        const void* seed_hc = nullptr;
        const void* next_hidden_out = nullptr;
        const void* logits = nullptr;
        const void* res_hc = nullptr;
        const void* mixed = nullptr;
        const void* block_out = nullptr;
        const void* inject = nullptr;
        const void* shortlist_ids = nullptr;
        int shortlist_len = 0;
        size_t scratch_offset = 0;
        bool use_fused = true;

        bool operator==(const Key& o) const = default;
    };

    Key key{};
    bool initialized = false;
    bool capture_failed = false;
    std::unique_ptr<CudaGraphExec> pre_attn;
    std::unique_ptr<CudaGraphExec> post_attn;
    std::unique_ptr<CudaGraphExec> tail;

    void reset() {
        if (pre_attn) pre_attn->reset();
        if (post_attn) post_attn->reset();
        if (tail) tail->reset();
        pre_attn.reset();
        post_attn.reset();
        tail.reset();
        initialized = false;
    }
};

struct LayeredGraphStepOutcome {
    bool used_graph = false;
    bool captured = false;
    bool headroom_denied = false;
    bool capture_failed = false;
    bool recovered = false;
    int64_t last_shortfall_bytes = 0;
};

struct LayeredGraphSlotSummary {
    int width = 0;
    bool ready = false;
    bool headroom_denied = false;
    bool capture_failed = false;
};

LayeredGraphStepOutcome layered_trunk_last_step_outcome(CudaSessionManager& sessions, int rows);
std::vector<LayeredGraphSlotSummary> layered_trunk_graph_slots_summary(const CudaSessionManager& sessions);
std::vector<LayeredGraphSlotSummary> layered_trunk_graph_slots_snapshot();
void clear_layered_graph_slots_snapshot();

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
    LayerTrace* layer_trace = nullptr, bool use_graph = false, bool reuse_embedding_scratch = false,
    const int* pos_dev = nullptr, const int* kv_len_dev = nullptr,
    CudaSessionManager* verify_sessions = nullptr, int verify_kv_end = 0,
    const int32_t* mrope_positions = nullptr, int rope_offset = 0,
    const DraftObservation* draft_observation = nullptr, CudaPromptGroup* group = nullptr,
    CudaPromptSuffix* suffix = nullptr, CudaPrefillProgress* progress = nullptr,
    bool bf16_res_hc = false);

// Populates KV cache and QSA indexer K cache for verified Qwen4Exp MTP rows (blk.num_layers).
// `seed` has shape [rows, hc * H] (or [rows - 1, hc * H] when zero_first is true).
void append_qwen4exp_mtp_kv_rows_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& ids, const float* seed,
    int position, int rows, bool zero_first, bool use_fused, std::span<const int32_t> host_tokens,
    const int32_t* mrope_positions = nullptr, int rope_offset = 0);

// Runs one Qwen4Exp MTP draft step (blk.num_layers): projects (token, seed [1, hc*H]),
// runs HC-QSA + HC-MoE, writes updated res_hc [1, hc*H] into next_hidden_out, and writes
// draft logits [vocab] into logits_buf via nextn.hc_head_{norm,down,up} + head.
void execute_qwen4exp_mtp_step_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& tok_id_dev,
    const float* seed_hc, float* next_hidden_out, Tensor& logits_buf,
    int position, int32_t host_token, bool use_draft_hidden, bool use_fused, bool use_graph = false,
    int rope_offset = 0, const int32_t* shortlist_ids = nullptr, int shortlist_len = 0);

}  // namespace fusionrt
#endif
