#pragma once

#include "cuda_executor.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include "cuda_ir.h"
#include "cuda_layer_prefill.h"
#include "cuda_memory_budget.h"
#include "cuda_profile.h"
#include "cuda_prompt_tail.h"
#include "../core/moe_residency.h"
#include "../core/spec_cost.h"

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace fusionrt {

struct CudaExecutor::PrefillReplay {
    std::vector<std::unique_ptr<CudaGraphExec>> chunks;
    uint64_t residency = 0;
    int capacity = 0;
    bool enabled = true;
    bool replayed = false;
};

struct CudaExecutor::VerifyHostStaging {
    static constexpr int kMaxRows = MtpDepthController::max_depth + 1;
    std::unique_ptr<void, decltype(&cuda_host_free)> block{nullptr, cuda_host_free};
    int32_t* ids = nullptr;
    int32_t* positions = nullptr;
    int32_t* argmax = nullptr;
    int32_t* repeat = nullptr;
    float* topk_vals = nullptr;
    int32_t* topk_ids = nullptr;

    void init(CudaContext& ctx) {
        if (block) return;
        const auto device = ctx.activate();
        const size_t topk_elems = static_cast<size_t>(kMaxRows) * cuda_ops::kTopKMax;
        const size_t bytes =
            (16 + 16 + 16 + cuda_ops::kTopKMaxRepeatWindow + topk_elems) * sizeof(int32_t) +
            topk_elems * sizeof(float);
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocDefault) != cudaSuccess) return;
        block.reset(raw);
        auto* p32 = static_cast<int32_t*>(raw);
        ids = p32; p32 += 16;
        positions = p32; p32 += 16;
        argmax = p32; p32 += 16;
        repeat = p32; p32 += cuda_ops::kTopKMaxRepeatWindow;
        topk_ids = p32; p32 += topk_elems;
        topk_vals = reinterpret_cast<float*>(p32);
    }
};

namespace cuda_exec_detail {

struct PrefillRowPrune {
    std::optional<CudaPrefillTail> tail;
    bool compact_last = false;
};

PrefillRowPrune prefill_row_prune(CudaContext& ctx, const CudaModelWeights& weights,
                                  const MiniGraph& ir, bool capture_mtp_hidden);

void apply_device_tuning(CudaContext& ctx);
int decode_split_bucket(const CudaContext& ctx, const DenseGQAConfig& cfg, int rows, int visible, bool use_fused);
void decode_argmax(CudaContext& ctx, const Tensor& logits, Tensor& token, int vocab_size,
                   int* graph_pos = nullptr, int* graph_kv_len = nullptr);
bool all_experts_resident(const std::vector<CudaSparseMoELayer>& layers);
bool all_experts_graph_eligible(CudaContext* ctx, const std::vector<CudaSparseMoELayer>& layers);
std::optional<std::pair<int, int>> resident_graph_prefix(
    const MiniGraph& graph, const std::vector<CudaSparseMoELayer>& layers, CudaIRWorkspace* ws = nullptr);
void embed_tokens(CudaContext& ctx, const Tensor& table, const Tensor& ids, Tensor& hidden,
                  int rows, int width, float scale, int* invalid_token = nullptr);
void replace_image_embeddings(CudaContext& ctx, const Tensor& dest, int begin, int rows, int width,
                              std::span<const InputEmbedding> spans);
bool run_forward_token_step_cuda(
    CudaContext& ctx, const HybridModelConfig& cfg,
    const Tensor& tok_embeddings, const MiniGraph& ir, CudaIRWorkspace& ws,
    Tensor& hidden_buf, Tensor& logits_buf, Tensor& tok_id_dev, Tensor& pos_dev, Tensor& kv_len_dev, int* invalid_token,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    const CudaSessionManager& sessions, DecodeGraphAdmission& capture_admission,
    CudaGraphExec& decode_graph, bool& graph_captured, bool& graph_fused_flag, bool& graph_has_argmax,
    int& graph_split_bucket, int& graph_prefix_cut,
    int pos, bool use_fused, bool use_graph, bool with_argmax, bool first_step = true,
    OpTrace* trace = nullptr, CudaOpTimer* timer = nullptr, int rope_offset = 0, int kv_end = 0);

}  // namespace cuda_exec_detail

}  // namespace fusionrt

#endif
