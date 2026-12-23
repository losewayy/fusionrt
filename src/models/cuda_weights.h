#pragma once

#include <mutex>
#include <optional>

#include "fusionrt/model_types.h"
#include "cuda_weight_staging.h"
#include "loop_plan.h"
#include "../core/global_expert_arena.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/host_checkpoint_budget.h"
#include "../cuda/matmul/moe_device_dispatch.cuh"

namespace fusionrt {

class Qwen4PleTable;
class PinnedPleHost;
class CudaMoePrefetch;
namespace model_io { struct LoadedModelRaw; }

struct CudaQwen4ExpLayer {
    int kind = 0;         // 0=QSA, 1=GDN
    size_t sub_index = 0; // index into dense_layers_ or gdn_layers_
    int moe_index = -1;
    int qsa_compress_ratio = 0;
    int qsa_index = -1;   // index into per-session QSA indexer cache
    bool has_ple = false;
    Tensor hc_attn_norm, hc_attn_down_inject, hc_attn_down, hc_attn_up, hc_attn_inject;
    Tensor hc_ffn_norm, hc_ffn_down_inject, hc_ffn_down, hc_ffn_up, hc_ffn_inject;
    Tensor indexer_q_proj, indexer_q_norm, indexer_k_proj, indexer_k_norm;
    Tensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
};

struct CudaQwen4ExpWeights {
    Tensor output_hc_norm, output_hc_down, output_hc_up;
    Tensor mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up;
    std::vector<CudaQwen4ExpLayer> layers;
    int qsa_layer_count = 0;
    std::shared_ptr<Qwen4PleTable> ple_table;
    std::shared_ptr<PinnedPleHost> ple_upload;
    HostTensor host_token_embeddings;
};

// The facade wires runtime resources into the loader without making the loader depend on them.
struct CudaLoadSettings {
    size_t requested_kv_bytes;
    size_t releasable_session_bytes;
    int commitment_tokens;
    int slots;
    size_t attached_device_bytes = 0;           // Pending allocations beyond this model.
    size_t attached_resident_device_bytes = 0;  // Count only against a separate profile cap.
    size_t pending_scratch_bytes = 0;           // Startup scratch withheld during preflight.
    size_t host_kv_budget_bytes = 0;            // Explicit or current host KV spill budget.
    size_t host_checkpoint_budget_bytes = 0;    // Current host recurrent-checkpoint budget.
    bool adaptive_host_budget = false;          // Re-derive host budgets from free RAM after planning.
    bool mapped_expert_source = false;          // The GGUF loader can retain immutable expert views.
    bool speculative_graph = false;           // Draft verification may capture multiple graph widths.
    DType gdn_state_dtype = DType::F32;         // Recurrent state storage precision (fp32 or bf16).
};

struct CudaPlacementCommitment {
    size_t kv_bytes;
    size_t graph_bytes;
    // Set only when the planner re-derived adaptive host budgets; unset keeps
    // the budgets already applied through the session setters.
    std::optional<size_t> host_kv_bytes;
    struct CheckpointBytes { size_t target, pageable_spare; };
    std::optional<CheckpointBytes> host_checkpoint_bytes;
    std::optional<size_t> host_pinned_bytes;
    size_t kv_page_bytes = 0;
    size_t active_kv_bytes = 0;
    size_t recurrent_bytes = 0;
};

struct CudaLoadHooks {
    std::function<void()> release_sessions;
    std::function<void(DType, CudaPlacementCommitment)> set_placement;
    std::function<void(CudaArena&, int, int, int)> allocate_workspace;
    std::function<void(DType, size_t)> start_sessions;
    std::function<void(CudaArena&, int)> allocate_mtp_seed;
    std::function<HostCheckpointBudget()> host_credit = {};
};

struct CudaDeepseekV4LayerWeights {
    int attn_kind = 0;  // 0=sliding, 1=hca, 2=csa
    int compress_rate = 0;
    int moe_index = -1;
    bool is_hash_moe = false;
    Tensor tid2eid;
    Tensor attn_norm_w, mlp_norm_w;
    Tensor attn_hc_fn, attn_hc_base, attn_hc_scale;
    Tensor ffn_hc_fn, ffn_hc_base, ffn_hc_scale;
    Tensor q_a_proj, q_a_norm, q_b_proj;
    Tensor kv_proj, kv_norm;
    Tensor o_a_proj, o_b_proj, sinks;
    Tensor comp_kv_proj, comp_gate_proj, comp_pos_bias, comp_kv_norm;
    Tensor idx_kv_proj, idx_gate_proj, idx_pos_bias, idx_kv_norm;
    Tensor idx_q_b_proj, idx_weights_proj;
};

struct CudaDeepseekV4Weights {
    Tensor hc_head_fn, hc_head_base, hc_head_scale;
    Tensor inv_freq_main, inv_freq_compress;
    std::vector<CudaDeepseekV4LayerWeights> layers;
};

class CudaModelWeights {
public:
    explicit CudaModelWeights(HybridModelConfig& config) : cfg_(config) {}

    ~CudaModelWeights();

    void init_synthetic(CudaContext&, uint64_t seed, const CudaLoadHooks&);
    bool load_gguf(CudaContext&, const std::string&, std::string*, int, bool,
                   CudaLoadSettings, const CudaLoadHooks&, CudaPlacementReport* preflight = nullptr);
    bool load_safetensors(CudaContext&, const std::string&, std::string*, int, CudaLoadSettings,
                          const CudaLoadHooks&);
    void set_moe_gpu_experts(int count);
    void enable_auto_fit(bool enabled) { auto_fit_ = enabled; }
    bool streams_weights() const { return stage_.capacity() != 0; }
    size_t private_allocation_bytes() const { return gguf_weights_.capacity() + stage_.capacity(); }
    const CudaWeightStaging& weight_staging() const { return stage_; }
    int recurrent_weight_stage(size_t index) const { return streams_weights() ? gdn_stages_.at(index) : -1; }
    void set_device_profile(CudaContext&, const DeviceProfile&);
    void set_loop_spec(std::string spec) {
        loop_spec_ = LoopSpec::parse(spec);
        cfg_.loop_spec = loop_spec_.active() ? loop_spec_.to_string() : std::string{};
    }
    const LoopSpec& loop_spec() const { return loop_spec_; }
    const LoopPlan& loop_plan() const { return loop_plan_; }
    size_t kv_slot_dense_index(size_t kv_slot) const {
        if (kv_slot < dense_layers_.size()) return kv_slot;
        size_t base_kv = 0;
        for (const auto& l : dense_layers_) if (l.kv_source_layer < 0) ++base_kv;
        const size_t mapped = base_kv + (kv_slot - dense_layers_.size());
        return mapped < loop_plan_.kv_slot_to_dense.size() ? loop_plan_.kv_slot_to_dense[mapped] : kv_slot;
    }
    void build_loop_plan();
    void rebuild_ir();
    void inspect_cuda(CudaContext&, ModelMemory&) const;
    void release(CudaContext&);
    int layered_ple_width() const;
    const auto& placement() const { return placement_; }
    void enable_native_mtp(bool enabled) { load_mtp_ = enabled; }
    void set_mtp_sidecar(std::string path) {
        mtp_sidecar_path_ = std::move(path);
        if (!mtp_sidecar_path_.empty()) load_mtp_ = true;
    }
    void set_mtp_draft_head(int mode) { mtp_draft_head_mode_ = mode; }
    bool has_native_mtp() const { return mtp_.projection.data != nullptr; }
    bool recommended_cuda_graph() const;
    const auto& checkpoint_paths() const { return checkpoint_paths_; }
    const HybridModelConfig& config() const { return cfg_; }
    const Tensor& embeddings() const { return tok_embeddings_; }
    bool upload_token_rows(CudaContext&, std::span<const int32_t> tokens, float* dest, float scale = 1.f) const;
    const Tensor& lm_head() const { return lm_head_w_; }
    const Tensor& final_norm() const { return final_norm_w_; }
    const auto& dense_layers() const { return dense_layers_; }
    const auto& gdn_layers() const { return gdn_layers_; }
    const auto& moe_layers() const { return moe_layers_; }
    const std::shared_ptr<GlobalExpertArena>& global_expert_arena() const { return global_expert_arena_; }
    const CudaQwen4ExpWeights& qwen4exp() const { return qwen4exp_; }
    const CudaDeepseekV4Weights& deepseek_v4() const { return deepseek_v4_; }
    // Device-planned zero-doorbell MoE state, mirrored from the global arena.
    cuda_ops::MoeDeviceDispatchState& moe_device_dispatch() { return moe_dispatch_; }
    const cuda_ops::MoeDeviceDispatchState& moe_device_dispatch() const { return moe_dispatch_; }
    void sync_moe_device_dispatch(CudaContext&);
    std::span<CudaSparseMoELayer> borrowable_experts() { return moe_layers_; }
    const std::vector<std::shared_ptr<CudaMoePool>>& moe_pools() const { return moe_pools_; }
    std::vector<std::shared_ptr<CudaMoePool>>& moe_pools() { return moe_pools_; }
    CudaWarmupStatus warmup_status() const;
    void set_foreground_active(bool active) noexcept;
    struct ScopedForeground {
        CudaModelWeights* weights = nullptr;
        explicit ScopedForeground(CudaModelWeights* w) noexcept : weights(w) {
            if (weights) weights->set_foreground_active(true);
        }
        ~ScopedForeground() {
            if (weights) weights->set_foreground_active(false);
        }
        ScopedForeground(const ScopedForeground&) = delete;
        ScopedForeground& operator=(const ScopedForeground&) = delete;
    };
    void sync_warmup_pools();
    void clear_warmup_pools();
    CudaMoePrefetch* moe_prefetch() const { return moe_prefetch_.get(); }
    void finish_moe_async_step(CudaContext& ctx, bool sync_stream = true) const;
    const auto& raw_ir() const { return raw_ir_graph_; }
    const auto& fused_ir() const { return fused_ir_graph_; }
    const auto& ir(bool fused) const { return fused ? fused_ir_graph_ : raw_ir_graph_; }
    const auto& preview_ir(bool fused) const { return fused ? preview_fused_ir_graph_ : preview_ir_graph_; }
    bool has_per_layer_embeddings() const { return gemma_inputs_.token_embeddings.data != nullptr; }

    int64_t per_layer_embedding_width() const { return gemma_inputs_.token_embeddings.shape[1]; }

    struct NativeMtp {
        Tensor projection, embedding, enorm, hnorm, head_norm, head;
        Tensor draft_head_q4;
        Tensor d2t;
        std::vector<int32_t> d2t_host;
        static constexpr int kShortlistBase = 24576;
        static constexpr int kShortlistDyn = 8192;
        static constexpr int kShortlistCap = kShortlistBase + kShortlistDyn;

        int output_rows(int vocab) const {
            return d2t_host.empty() ? vocab : static_cast<int>(d2t_host.size());
        }
        bool can_shortlist(const Tensor& weights, int cols, int vocab) const;
        float projection_scale = 1.f, head_scale = 1.f;
        MiniGraph graph;
    };
    const NativeMtp& mtp() const { return mtp_; }

private:
    HybridModelConfig& cfg_;
    CudaArena gguf_weights_;
    CudaWeightStaging stage_;
    std::vector<int> gdn_stages_;
    Tensor tok_embeddings_, embedding_norm_w_, final_norm_w_, lm_head_w_;
    GemmaLayerInputWeights<Tensor> gemma_inputs_;
    std::vector<int> layer_kinds_;
    std::vector<size_t> layer_indices_;
    std::vector<CudaDenseGQALayer> dense_layers_;
    std::vector<CudaGatedDeltaNetLayer> gdn_layers_;
    std::vector<CudaSparseMoELayer> moe_layers_;
    std::shared_ptr<GlobalExpertArena> global_expert_arena_;
    std::vector<std::shared_ptr<CudaMoePool>> moe_pools_;
    mutable std::mutex warmup_mu_;
    std::vector<std::shared_ptr<CudaMoePool>> warmup_pools_;
    std::shared_ptr<CudaMoePrefetch> moe_prefetch_;
    cuda_ops::MoeDeviceDispatchState moe_dispatch_;
    CudaQwen4ExpWeights qwen4exp_;
    CudaDeepseekV4Weights deepseek_v4_;
    NativeMtp mtp_;
    MiniGraph raw_ir_graph_, fused_ir_graph_, preview_ir_graph_, preview_fused_ir_graph_;
    CudaArena& select_load_arena(CudaContext& ctx, bool private_weights, bool& resize);
    bool finalize_load(CudaContext& ctx, model_io::LoadedModelRaw& raw, bool own_weights, bool allow_pack_native,
                       bool safetensors_mapped_reads, CudaLoadSettings settings, const CudaLoadHooks& hooks,
                       CudaPlacementReport* preflight, void* win_mapped_reads = nullptr);
    std::shared_ptr<int> weight_arena_owner_ = std::make_shared<int>(0);
    std::shared_ptr<void> mapped_tok_embeddings_;
    std::optional<CudaPlacementReport> placement_;
    int moe_gpu_experts_override_ = -1;
    bool load_mtp_ = false;
    std::string mtp_sidecar_path_;
    std::vector<std::string> checkpoint_paths_;
    bool auto_fit_ = false;
    int mtp_draft_head_mode_ = 0;  // 0=native, 1=auto, 2=q4
    bool recommend_cuda_graph_ = false;
    LoopSpec loop_spec_{};
    LoopPlan loop_plan_{};
};

}  // namespace fusionrt
#endif
