#pragma once

#include "fusionrt/model_types.h"
#include "fusionrt/sampler.h"
#include <atomic>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>

namespace fusionrt {

#ifdef FUSIONRT_ENABLE_CUDA
class CudaModelWeights;
class CudaSessionManager;
class CudaExecutor;
class DraftProvider;
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
struct VulkanModelRuntime;
struct VulkanCacheInfo {
    ModelMemory memory;
    std::optional<DType> dtype;
    int slots = 0;
};
#endif

struct EvalPplResult {
    double ppl = 0.0;
    double mean_nll = 0.0;
    double tok_s = 0.0;
    double mtp_accept_pct = 0.0;
    double vram_hit_pct = 0.0;
    int tokens = 0;
    int l1_slots = 0;
};

class FusionModel;
class BpeTokenizer;
class SamDraftIndex;

struct GenerationOptions {
    SamplingParams sampling;
    bool reuse_prefix = false;
    std::function<bool(int32_t)> on_token;  // Return false to stop.
    OpTrace* op_trace = nullptr;
    LayerTrace* layer_trace = nullptr;
    const JsonConstraint* json_constraint = nullptr;
    int spec_ngram = 0;
    bool spec_mtp = false;
    FusionModel* draft_model = nullptr;
    int draft_tokens = 4;
    float spec_p_min = 0.1f;
    std::span<const InputEmbedding> inputs_embeds;
    bool warn_on_graph_fallback = false;
    const std::atomic_bool* cancel = nullptr;
    bool block_diffusion = false;
    bool auto_draft_tokens = false;  // Native MTP or external draft: calibrate up to draft_tokens. Zero selects the full adaptive range.
    std::function<bool(int prompt_tokens, int cached_tokens)> on_prefill;  // Before output; false cancels.
    int thinking_budget = 0;         // >0 forces think_close_id after this many initial thinking tokens.
    int32_t think_close_id = -1;     // Token ID for </think>.
    bool open_thought = false;       // Prompt already ended inside an open <think> block.
    int prefix_anchor_tokens = 0;    // Pin a GDN checkpoint at this token offset if >0.
    std::shared_ptr<const SamDraftIndex> spec_corpus;
    const BpeTokenizer* spec_tokenizer = nullptr;  // Enables lazy JSON/diff shadow SAM on BPE-shifted copies.
    std::string dflash2_checkpoint;   // Optional HF draft using this target's embedding and head.
    std::optional<bool> adaptive_draft = std::nullopt;  // Opt in for greedy DFlash 2 on partially offloaded MoE.
    std::optional<bool> dflash2_pin_graph = std::nullopt;  // Pin segmented CUDA Graphs for all DFlash 2 widths (2..8).
    // New prompt rows only. Layer-major execution can report equivalent
    // rows in the unfinished chunk separately from fully committed rows.
    std::function<void(int cached, int completed, double partial)> on_prefill_progress;
    // The prompt includes generated output inside the same external request.
    bool internal_continuation = false;
};

// Cooperative inference: one prefill chunk or one decode step per call.
// Waiting means no KV lease has been acquired yet.
enum class GenerationProgress { more, waiting, done };
// Opaque, non-owning ticket valid while the corresponding step is suspended.
struct GenerationBatchItem {
    virtual ~GenerationBatchItem() = default;
    // The dispatcher must see failures even if cancellation prevents the next step.
    std::exception_ptr fused_error;
};

struct GenerationStep {
    explicit GenerationStep(std::function<GenerationProgress()> advance,
                            std::function<GenerationBatchItem*()> ready = {})
        : advance_(std::move(advance)), ready_(std::move(ready)) {}
    GenerationProgress operator()() const { return advance_(); }
    GenerationBatchItem* ready_batch_item() const { return ready_ ? ready_() : nullptr; }
private:
    std::function<GenerationProgress()> advance_;
    std::function<GenerationBatchItem*()> ready_;
};

class FusionModel {
public:
    explicit FusionModel(HybridModelConfig cfg);

    const HybridModelConfig& config() const { return cfg_; }
    void set_experimental_loop_layers(std::string spec);

#ifdef FUSIONRT_ENABLE_CUDA
    ~FusionModel();
    void set_num_slots(int n);
    int num_slots() const;
    void enable_secondary_cache_slot(bool enabled);
    void set_kv_vram_budget_bytes(size_t bytes);
    void set_kv_commitment_tokens(int tokens);
    void enable_native_mtp(bool enabled);
    void set_mtp_sidecar(std::string path);
    void set_mtp_draft_head(int mode);
    bool has_native_mtp() const;
    void validate_cuda_kv_capacity(int tokens) const;
    size_t cuda_generation_reserve_bytes() const;
    size_t cuda_transient_vision_reserve_bytes() const;
    size_t yield_cuda_expert_memory(CudaContext& ctx, size_t bytes);
    size_t cuda_private_allocation_bytes() const;
    void set_kv_host_budget_bytes(size_t bytes);
    void configure_nvme_kv(std::optional<size_t> budget, std::filesystem::path directory);
    void configure_kv_disk_cache(std::filesystem::path, uint64_t budget, unsigned min_tokens);
    void flush_kv_disk_cache(CudaContext&);
    void enable_adaptive_host_cache(bool enabled);
    void set_gdn_state_dtype(DType dtype);
    void set_moe_gpu_experts(int count);
    void enable_auto_fit(bool enabled);
    void init_synthetic(CudaContext& ctx, uint64_t seed = 42);
    bool load_gguf(CudaContext& ctx, const std::string& path, std::string* err = nullptr,
                   int max_seq_override = 0, bool own_weights = false, size_t attached_device_bytes = 0,
                   size_t attached_resident_device_bytes = 0, bool speculative_graph = false);
    bool load_safetensors(CudaContext& ctx, const std::string& path, std::string* err = nullptr,
                          int max_seq_override = 0, size_t attached_device_bytes = 0,
                          size_t attached_resident_device_bytes = 0, bool speculative_graph = false);

    void reset_kv_and_state(CudaContext& ctx);
    std::vector<float> forward_token_cuda(CudaContext& ctx, int32_t token_id, int pos,
                                          bool use_fused = true, bool use_graph = false);
    std::vector<float> forward_prefill_cuda(CudaContext& ctx, const std::vector<int32_t>& token_ids,
                                            int start_pos, bool use_fused = true,
                                            std::span<const InputEmbedding> inputs_embeds = {});
    std::vector<float> prefill_cached_cuda(CudaContext& ctx, const std::vector<int32_t>& prompt_ids,
                                          bool use_fused = true, int* prefilled_tokens = nullptr,
                                          LayerTrace* trace = nullptr, OpTrace* op_trace = nullptr,
                                          const std::atomic_bool* cancel = nullptr,
                                          int prefix_anchor_tokens = 0,
                                          std::span<const InputEmbedding> inputs_embeds = {});
    std::vector<int32_t> generate_cuda(CudaContext& ctx, const std::vector<int32_t>& prompt_ids,
                                       int max_new_tokens, bool use_fused = true, bool use_graph = false,
                                       GenerationStats* stats = nullptr, bool keep_state = false, int start_pos = 0,
                                       int32_t stop_eos_id = -1, const GenerationOptions& options = {});
    // For a single serving worker with exclusive ownership of this model/context.
    // Prompt, stats and callback/embedding inputs must outlive the returned step.
    GenerationStep serve_cuda_steps(CudaContext&, const std::vector<int32_t>& prompt, int max_new_tokens,
                                    bool graph, GenerationStats& stats, GenerationOptions options);
    bool can_serve_cuda_decode_batch() const;
    void serve_cuda_decode_batch(CudaContext&, std::span<GenerationBatchItem* const>);
    std::vector<GenerationStats> bench_model_cuda(CudaContext& ctx, int pp, int tg, int reps, bool use_graph,
                                                  OpTrace* trace = nullptr, int decode_prefix = 0);
    void set_device_profile(CudaContext& ctx, const DeviceProfile& profile);
    bool recommended_cuda_graph() const;
    ModelMemory cuda_cache_memory() const;
    int cuda_max_active_tokens() const;
    DType cuda_kv_dtype() const;
    ModelMemory inspect_cuda(CudaContext& ctx);
    CudaPlacementReport preflight_cuda_gguf(CudaContext& ctx, const std::string& path, int context,
                                           size_t attached_device_bytes, size_t pending_scratch_bytes, bool speculative_graph = false);
    std::optional<CudaPlacementReport> cuda_placement() const;
    CudaWarmupStatus cuda_warmup_status() const;
    size_t cuda_moe_lifetime_observations() const;
    bool save_moe_fprof_cuda(const std::string& path, size_t min_observations = 0) const;
    EvalPplResult eval_ppl_cuda(CudaContext& ctx, std::span<const int32_t> tokens,
                                bool use_fused = true, bool use_graph = true,
                                bool spec_mtp = false, int draft_tokens = 2,
                                float spec_p_min = 0.1f, int prompt_prefix = 1);
    int prefill_batch_limit(CudaContext& ctx, bool verify = false) const;

    const std::vector<CudaDenseGQALayer>& dense_layers() const;
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers() const;
    const std::vector<CudaSparseMoELayer>& moe_layers() const;
    size_t cuda_borrowed_expert_bytes() const;
    const MiniGraph& raw_ir_graph() const;
    const MiniGraph& fused_ir_graph() const;
    void rebuild_cuda_ir();
    bool cuda_is_loaded() const;
    bool cuda_is_sleeping() const;
    void sleep_cuda(CudaContext& ctx);
    bool wake_cuda(CudaContext& ctx);
    void unload_cuda(CudaContext& ctx);
    void load_dflash2_cuda(CudaContext& ctx, const std::string& checkpoint);
    void unload_dflash2_cuda();
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
    // Configure paged prefix slots before loading the Vulkan model.
    void set_num_slots(VkContext&, int count);
    void set_moe_gpu_experts(VkContext&, int count);
    void enable_native_mtp(VkContext&, bool enabled);
    bool has_native_mtp(const VkContext&) const;
    void set_vulkan_speculation(int ngram, FusionModel* draft, int depth, bool mtp, float p_min,
                                std::shared_ptr<const SamDraftIndex> corpus = {});
    std::vector<float> forward_verify_vulkan(VkContext&, std::span<const int32_t> tokens, int start_pos);
    void init_synthetic_vulkan(VkContext& ctx, uint64_t seed = 42);
    bool load_gguf_vulkan(VkContext& ctx, const std::string& path, std::string* err = nullptr, int max_seq_override = 0);
    bool load_safetensors_vulkan(VkContext& ctx, const std::string& path, std::string* err = nullptr, int max_seq_override = 0);

    VulkanCacheInfo vulkan_cache_info() const;
    void reset_kv_and_state_vulkan(VkContext& ctx);
    std::vector<float> forward_token_vulkan(VkContext& ctx, int32_t token_id, int pos);
    std::vector<float> forward_prefill_vulkan(VkContext&, std::span<const int32_t> tokens, int start_pos);
    std::vector<int32_t> generate_vulkan(VkContext& ctx, const std::vector<int32_t>& prompt_ids,
                                         int max_new_tokens, GenerationStats* stats = nullptr,
                                         bool keep_state = false, int start_pos = 0,
                                         int32_t stop_eos_id = -1, const GenerationOptions& options = {});
#endif

private:
    HybridModelConfig cfg_;

#ifdef FUSIONRT_ENABLE_CUDA
    void require_cuda_context(const CudaContext& ctx) const;
    void bind_cuda_context(const CudaContext& ctx);
    std::vector<int32_t> generate_block_diffusion_cuda(CudaContext&, const std::vector<int32_t>&, int max_new_tokens,
        bool fused, bool graph, GenerationStats*, int32_t stop_eos_id, const GenerationOptions&);
    mutable std::recursive_mutex cuda_mutex_;
    uint64_t cuda_context_id_ = 0;
    CUcontext cuda_driver_context_ = nullptr;
    bool cuda_sleeping_ = false;
    size_t sleep_scratch_bytes_ = 0;
    std::unique_ptr<CudaModelWeights> weights_;
    std::unique_ptr<CudaSessionManager> sessions_;
    std::unique_ptr<CudaExecutor> executor_;
    std::unique_ptr<DraftProvider> dflash2_;
    std::string dflash2_path_;
    std::string experimental_loop_spec_;
    friend struct CudaReviewTestAccess;
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
    std::shared_ptr<VulkanModelRuntime> vulkan_;
    int vulkan_gpu_experts_ = -1;
    int vulkan_slots_ = 0;
    bool vulkan_load_mtp_ = false;
#endif
};

}  // namespace fusionrt
