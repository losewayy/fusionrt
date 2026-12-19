#pragma once

#include "fusionrt/model_types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <memory>
#include <span>

namespace fusionrt {

class CudaModelWeights;
class CudaSessionManager;
struct GdnReplay;
struct DraftObservation;
class CudaPromptGroup;
struct CudaPromptSuffix;
class CudaPrefillProgress;
struct CudaTrunkReplay;

// Layered trunks own their graph segments and expose the width of the residual
// carried between layers. IR trunks use executor-owned graph segments.
struct CudaTrunkPolicy {
    int layered_residual_streams = 0;
    bool is_layered() const { return layered_residual_streams > 0; }
    int draft_seed_columns(int hidden) const {
        return is_layered() ? layered_residual_streams * hidden : hidden;
    }

    static CudaTrunkPolicy from(const HybridModelConfig& cfg) {
        if (cfg.qwen4exp.enabled()) return {cfg.qwen4exp.residual_streams};
        if (cfg.deepseek_v4.enabled()) return {cfg.deepseek_v4.hc_mult};
        return {0};
    }
};

struct CudaTrunkReplayDeleter {
    void operator()(CudaTrunkReplay*) const;
};
using CudaTrunkReplayPtr = std::unique_ptr<CudaTrunkReplay, CudaTrunkReplayDeleter>;

CudaTrunkReplayPtr make_layered_trunk_replay(CudaContext&, const CudaModelWeights&, int rows);
size_t layered_fold_workspace(const CudaModelWeights&, const CudaSessionManager&, int rows);
void fold_layered_trunk_replay(CudaContext&, const CudaModelWeights&, CudaSessionManager&,
                               const CudaTrunkReplay&, int columns);
bool layered_trunk_graph_ready(CudaSessionManager&, int rows);
void prepare_layered_verification(CudaContext&, CudaSessionManager&, int rows, int first, int end);
bool layered_verification_deferred(CudaSessionManager&, int rows);
bool layered_draft_graph_ready(CudaSessionManager&);

void execute_layered_trunk(CudaContext&, const CudaModelWeights&, CudaSessionManager&,
    const Tensor& embeddings, std::span<const int32_t> host_tokens, Tensor& logits,
    int rows, int start_pos, bool fused, bool compute_logits, bool all_logits,
    bool verify, float* draft_seed, GdnReplay*, CudaTrunkReplay*, LayerTrace*,
    bool use_graph, bool reuse_embedding_scratch = false,
    const int* pos_dev = nullptr, const int* kv_len_dev = nullptr, int sam_graph_kv_end = 0,
    const int32_t* mrope_positions = nullptr, int rope_offset = 0,
    const DraftObservation* observation = nullptr, CudaPromptGroup* group = nullptr,
    CudaPromptSuffix* suffix = nullptr, CudaPrefillProgress* progress = nullptr,
    bool bf16_res_hc = false);

void append_layered_draft_kv(CudaContext&, const CudaModelWeights&, CudaSessionManager&,
    const Tensor& ids, const float* seed, int position, int rows, bool zero_first,
    bool fused, std::span<const int32_t> host_tokens);

void execute_layered_draft(CudaContext&, const CudaModelWeights&, CudaSessionManager&,
    const Tensor& id, const float* seed, float* next_hidden, Tensor& logits,
    int position, int32_t host_token, bool use_draft_hidden, bool fused, bool use_graph,
    const int32_t* shortlist_ids = nullptr, int shortlist_len = 0);

}  // namespace fusionrt
#endif
