#pragma once

#include "fusionrt/tensor.h"
#include "fusionrt/graph_ir.h"
#include "fusionrt/device_profile.h"
#include "fusionrt/transition_profile.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_context.h"
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
#include "fusionrt/vulkan_backend.h"
#endif
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fusionrt {

struct MlaConfig {
    int query_rank = 0;
    int latent_rank = 0;
    int rope_dims = 0;
    int value_dim = 0;
    int leading_dense_layers = 0;
    float attention_scale = 0.0f;
    float rope_amplitude = 1.0f;

    int latent_width() const { return latent_rank + rope_dims; }
};

struct DenseGQAConfig {
    int hidden_size = 512;
    int num_attention_heads = 8;
    int num_key_value_heads = 2;
    int head_dim = 64;
    int intermediate_size = 1536;
    int max_seq_len = 4096;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    float partial_rotary_factor = 1.0f;  // 1.0 = full RoPE; <1.0 = partial RoPE
    bool qk_norm = true;                 // Qwen3/Gemma3 style Q/K RMSNorm before RoPE
    bool rope_neox = true;               // NeoX split-half RoPE vs interleaved
    bool gated_q_attn = false;           // Qwen3.5 full-attn joint [Q, gate] projection
    std::array<int, 3> mrope_sections{}; // Interleaved temporal, height and width frequency pairs.
    MlaConfig mla;
    DType weight_dtype = DType::F32;     // F32, F16, BF16, Q8_0, or Q4_0

    float post_norm_eps = 0.0f; // Zero inherits the input RMSNorm epsilon.
    float post_epsilon() const { return post_norm_eps > 0.f ? post_norm_eps : rms_norm_eps; }

    int rotary_dims() const {
        if (head_dim <= 0 || !std::isfinite(partial_rotary_factor) || partial_rotary_factor < 0.0f ||
            partial_rotary_factor > 1.0f || !std::isfinite(rope_theta) || rope_theta <= 0.0f)
            throw std::invalid_argument("Invalid attention RoPE geometry");
        const double width = static_cast<double>(head_dim) * static_cast<double>(partial_rotary_factor);
        const int dims = (width >= static_cast<double>(head_dim)
                              ? head_dim
                              : static_cast<int>(std::floor(width + 1e-4))) & ~1;
        if (!dims && partial_rotary_factor != 0.0f)
            throw std::invalid_argument("Attention RoPE requires at least one pair when enabled");
        return dims;
    }
};

struct GatedDeltaNetConfig {
    int hidden_size = 512;
    int num_k_heads = 4;
    int num_v_heads = 8;
    int head_k_dim = 64;
    int head_v_dim = 64;
    int conv_kernel_size = 4;
    int intermediate_size = 1536;
    float rms_norm_eps = 1e-6f;
    DType weight_dtype = DType::F32;
    bool tiled_value_heads = false;
    bool sigmoid_output_gate = false;
    bool channel_decay = false;
};

struct MoEConfig {
    int hidden_size = 512;
    int intermediate_size = 512;
    int num_experts = 8;
    int top_k = 2;
    bool norm_topk_prob = true;
    bool sigmoid_router = false;
    bool scale_expert_input = false;
    float swiglu_limit = 0.0f;
    float swiglu_alpha = 1.0f;
    float swiglu_up_bias = 0.0f;
    float expert_weights_scale = 1.0f;
    int expert_groups = 1;
    int expert_groups_used = 1;
    int gpu_resident_experts = 8;
    float rms_norm_eps = 1e-6f;
    bool has_shared_expert = true;
    int shared_intermediate_size = 512;
    DType weight_dtype = DType::F32;
    std::string route_profile;
    bool dynamic_cache = false;
    // Unified global expert arena (partial-offload CUDA MoE). Per-layer
    // placement stays available through --no-moe-global-arena and 100%-resident
    // models never use the arena path.
    bool global_arena = true;
    std::string heat_profile;      // .fprof heat profile loaded/saved by placement
    // Optional extra space outside automatic placement, in MiB. Zero adds no
    // margin to the device commitments or host allocations already accounted for.
    int vram_reserve_mib = 0;
    int ram_reserve_mib = 0;
    // Opt-in pinned L2 cold expert tier (0 = off [default], -1 = auto, >0 = GiB cap).
    // Always preserves a >= 5 GiB Windows/OS safety floor.
    int pin_l2_gib = 0;
    // Compact Q2_0 MTP draft head instead of the default Q4_0 retarget.
    bool mtp_draft_q2 = false;
};

struct MoeRoutePin {
    int32_t* ids = nullptr;
    bool write = false;
};

// Same-position preview followed by causal replay for each completed block.
struct BlockDiffusionConfig {
    static constexpr int max_block_size = 64;
    int block_size = 0;
    int32_t mask_token = -1;
    int32_t alternate_eos = -1;
    int32_t think_end_token = -1;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    float confidence_threshold = 0.95f;
    float coreset_top_p = 0.0f;  // 0 disables block-wide expert selection.
};

template <class T>
struct GdnPreviewWeights {
    T right_conv, logit_scale, history_bias, history_length;
};

struct Qwen4ExpConfig {
    int residual_streams = 1;       // 4 for qwen4exp HC streams
    int hc_low_rank = 0;            // 256 for qwen4exp HC low-rank bottleneck
    int qsa_block_tokens = 4;       // 4-token micro-block index pooling
    int qsa_top_k = 0;              // shared Top-K complete micro-blocks
    int indexer_head_count = 0;     // QSA indexer query heads
    int indexer_key_length = 0;     // QSA indexer key/query head dim
    int indexer_top_k = 0;          // QSA token budget (qsa_top_k * qsa_block_tokens)
    std::vector<int> ple_layers{};  // Layers applying Qwen4Exp n-gram PLE
    int ple_head_dim = 0;           // 128
    int ple_ngram_size = 0;         // 3
    int ple_heads_per_ngram = 0;    // 8
    int ple_conv_kernel = 0;        // 4
    int32_t ple_eos_token_id = 0;
    int32_t ple_image_token_id = 0;
    float ple_scale = 1.0f;
    std::vector<uint64_t> ple_layer_multipliers{};
    std::vector<uint64_t> ple_head_offsets{};
    std::vector<uint64_t> ple_head_vocab_sizes{};
    struct PleShard {
        std::string path;
        uint64_t data_offset = 0;
        uint64_t row_start = 0;
        uint64_t row_count = 0;
    };
    uint64_t ple_table_offset = 0;
    uint64_t ple_table_rows = 0;
    DType ple_table_dtype = DType::IQ4_NL;
    std::vector<PleShard> ple_table_shards{};
    std::string ngram_table_path{}; // split shard or sidecar file for n-gram PLE table
    size_t ngram_ram_budget_bytes = 256ull * 1024 * 1024;
    // Optional int8 Hyper-Connection residual weights (int8_t + per-row fp16 scale).
    // Off by default so exact FP32 HC parity tests keep their reference path.
    bool hc8 = false;

    bool enabled() const { return residual_streams > 1 && hc_low_rank > 0; }
    bool has_ple() const {
        return !ple_layers.empty() && ple_head_dim > 0 && (!ngram_table_path.empty() || !ple_table_shards.empty());
    }
};

struct DeepseekV4Config {
    int hc_mult = 0;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    int q_lora_rank = 0;
    int o_groups = 0;
    int o_lora_rank = 0;
    int sliding_window = 0;
    int csa_compress_rate = 4;
    int hca_compress_rate = 128;
    int index_n_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;
    int rope_dim = 0;
    int scoring_mode = 0;  // 0=sqrtsoftplus, 1=sigmoid, 2=softmax

    bool enabled() const { return hc_mult > 1 && o_groups > 0 && o_lora_rank > 0; }
};

struct HybridModelConfig {
    std::string arch = "dense";  // "dense", "hybrid", "moe"
    int vocab_size = 512;
    int num_layers = 4;
    DenseGQAConfig dense;
    GatedDeltaNetConfig gdn;
    MoEConfig moe;
    Qwen4ExpConfig qwen4exp;
    DeepseekV4Config deepseek_v4;
    std::vector<int> gpu_experts;  // Per transformer layer, zero where there are no routed experts.
    std::string model_architecture;
    int deepstack_layers = 0;
    BlockDiffusionConfig block_diffusion;
    float embed_scale = 1.0f;
    float final_logit_softcapping = 0.0f;
    float logit_multiplier = 1.0f;
    std::string loop_spec;
};

struct PromptContextError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

inline PromptContextError prompt_context_error(size_t tokens, int context) {
    return PromptContextError("Prompt (" + std::to_string(tokens) + " tokens) exceeds model context (" +
                                 std::to_string(context) + ")");
}

inline void validate_token_id(int32_t id, size_t position, int vocab_size) {
    if (id < 0 || id >= vocab_size)
        throw std::invalid_argument("Token ID " + std::to_string(id) + " at position " + std::to_string(position) +
                                    " is outside vocabulary size " + std::to_string(vocab_size));
}

inline void validate_token_ids(std::span<const int32_t> ids, size_t start, int vocab_size) {
    for (size_t i = 0; i < ids.size(); ++i) validate_token_id(ids[i], start + i, vocab_size);
}

enum class DraftFallback { none, context_limit, kv_capacity, no_proposals, state_not_rewindable, insufficient_scratch };

// Existing small-M quantized decode kernels support up to eight rows.
inline constexpr int kMaxFusedDecodeRows = 8;

struct GraphWidthStats {
    int graph_steps = 0;
    int eager_steps = 0;
    int capture_ok = 0;
    int headroom_denied = 0;
    int capture_failed = 0;
    bool recovered = false;
    int64_t last_shortfall_bytes = 0;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double prefix_prepare_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_s = 0.0;
    double decode_tok_per_s = 0.0;
    int prefilled_tokens = 0;
    // External prompt only. A backend that didn't compare prefixes leaves common unset.
    struct PrefixReuse {
        int common = -1;
        int restored = 0;
        int gap() const { return common - restored; }
    } prefix_reuse;
    int spec_proposed = 0;
    int spec_accepted = 0;
    bool used_cuda_graph = false;
    bool cancelled = false;
    bool json_complete = false;
    bool speculative_active = false;
    std::array<int, 7> mtp_proposed_by_depth{}, mtp_accepted_by_depth{};
    std::array<int, 7> mtp_checked_by_depth{};
    int mtp_cutoffs = 0;
    int mtp_verify_graph_steps = 0, mtp_draft_graph_steps = 0;
    int mtp_reused_kv_rows = 0, mtp_rewound_kv_rows = 0;
    int mtp_prefill_kv_rows = 0;
    int draft_cached_tokens = 0, draft_prefilled_tokens = 0, draft_cutoff_position = 0;
    double draft_prefill_ms = 0.0;
    DraftFallback draft_fallback = DraftFallback::none;

    void finish_speculation(bool enabled, bool ngram) {
        speculative_active = enabled && (!ngram || spec_proposed > 0);
        if (enabled && ngram && !spec_proposed) draft_fallback = DraftFallback::no_proposals;
    }

    int diffusion_blocks = 0, diffusion_rounds = 0, diffusion_confident = 0, diffusion_fallbacks = 0;
    int diffusion_replay_rows = 0;
    double diffusion_preview_ms = 0.0, diffusion_sampling_ms = 0.0, diffusion_replay_ms = 0.0;
    int fused_decode_steps = 0;
    bool prefill_rows_pruned = false;
    // Real per-request MoE routing outcomes (no profiling required).
    int64_t total_expert_routes = 0;
    int64_t vram_hit_routes = 0;
    int64_t pcie_hit_routes = 0;
    int64_t cpu_fallback_routes = 0;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    // Decode tokens that needed a host-tier MoE expert (arena/window spill).
    int decode_windows = 0;
    int sam_verify_graph_steps = 0;
    int speculative_verifications = 0;
    // Conditioning rows available at the end of prefill, before any proposals.
    int draft_window_tokens = 0, draft_window_expected_tokens = 0;
    std::array<GraphWidthStats, 9> graph_by_width{};
    int cuda_graph_eager_fallback_steps = 0;
    bool cuda_graph_partial_fallback = false;
    std::string cuda_graph_fallback_reason;
    TransitionProfileSnapshot transition_profile{};
};

struct MoeTraceWork {
    int64_t hot_routes = 0, borrowed_routes = 0, cold_routes = 0, grouped_routes = 0;
    int64_t gpu_bytes = 0, cpu_bytes = 0, pcie_d2h_bytes = 0, pcie_h2d_bytes = 0;
    int64_t streamed_routes = 0, cpu_routes = 0, cpu_tiles = 0, cpu_weight_bytes = 0;
    double input_wait_ms = 0., staging_ms = 0., cpu_compute_ms = 0., admission_ms = 0.;
    void add(const MoeTraceWork& other);
};

struct OpTiming {
    std::string name;
    std::string kind;
    int64_t calls = 0;
    double total_ms = 0.0;
    int64_t bytes = 0;
    int64_t flops = 0;
    int64_t working_set_bytes = 0;  // Peak per-call footprint when available.
    std::string compute_class{};
    std::string execution{};
    std::optional<MoeTraceWork> moe{};
};

struct OpTrace {
    std::string mode;
    std::vector<OpTiming> ops;
    DeviceIdentity device{};
    double device_batch_ms = 0.0;
    double traced_wall_ms = 0.0; // Wall time of the profiled pass, not the speed run.
    void bind_device(DeviceIdentity identity);
    void add(OpTiming work);
    void write(const std::string& path, const std::string& model, const DeviceProfile* profile = nullptr) const;
};

struct LayerTrace {
    std::vector<std::vector<float>> outputs;
    void write(const std::string& path, const std::string& model) const;
};

struct InputEmbedding {
    int start = 0;  // Offset into prompt token IDs.
    Tensor rows;
    bool bidirectional = false;
    HostTensor host_rows{};
    int grid_width = 0, grid_height = 0;
    std::span<const Tensor> deepstack{};
    std::optional<uint64_t> content_hash{};
};

struct PrefixRestoreStats {
    bool enabled = false;
    uint64_t attempts = 0;
    uint64_t hits = 0;
    uint64_t restored_tokens = 0;
};

struct ModelMemory {
    size_t static_scratch_bytes = 0;
    size_t kv_bytes = 0;
    int kv_pages = 0;
    size_t kv_reserved_bytes = 0;
    size_t host_kv_bytes = 0;
    int host_kv_pages = 0;
    size_t nvme_kv_bytes = 0;
    int nvme_kv_pages = 0;
    size_t nvme_kv_budget_bytes = 0;
    size_t archived_slots = 0;
    size_t ssm_bytes = 0;
    size_t host_ssm_bytes = 0;
    size_t persistent_bytes = 0;
    std::map<DType, size_t> weight_bytes;
    size_t host_weight_bytes = 0;
    size_t weight_stream_window_bytes = 0;
    PrefixRestoreStats disk_prefix;
    size_t kv_vram_budget_bytes = 0;
    size_t kv_page_ins = 0;
    size_t kv_page_outs = 0;
};

#ifdef FUSIONRT_ENABLE_CUDA
struct CudaPlacementReport {
    size_t device_budget_bytes = 0;
    size_t required_device_bytes = 0;
    size_t attached_device_bytes = 0;
    int total_layers = 0;
    int gpu_resident_layers = 0;
    size_t host_streamed_weight_bytes = 0;
    int total_experts = 0;
    int gpu_resident_experts = 0;
    DType kv_dtype = DType::F16;
    int max_seq = 0;
    int max_active_tokens = 0;
    size_t host_kv_budget_bytes = 0;
    size_t host_checkpoint_budget_bytes = 0;
    size_t moe_window_bytes = 0;
    int moe_windows = 0;
    double moe_pcie_frac = -1.0;
    size_t tier3_ssd_bytes = 0;
    size_t tier3_ram_lru_bytes = 0;
    double storage_read_256k_gbps = 0.0;
    double storage_rand4k_read_us = 0.0;
    // Unified global expert arena (4-class VRAM/RAM budget split).
    bool moe_global_arena = false;
    int l1_expert_slots = 0;
    int l2_expert_slots = 0;
    size_t l2_pinned_bytes = 0;
    size_t l2_pageable_bytes = 0;
    size_t expert_ssd_spill_bytes = 0;
};

struct CudaWarmupStatus {
    bool complete = true;
    bool pinned_l2_enabled = false;
    bool pinned_l2_active = false;
    int pinned_l2_slots = 0;
    int pinned_l2_target_slots = 0;
    size_t pinned_l2_bytes = 0;
    size_t pinned_l2_target_bytes = 0;
};

struct CudaDenseGQALayer {
    DenseGQAConfig cfg;
    int moe_index = -1;
    int kv_source_layer = -1;
    int sliding_window = 0;
    float attention_scale = 0.0f;  // 0 selects 1 / sqrt(head_dim).
    float output_scale = 1.0f;
    float irope_attn_scale = 0.0f;
    float irope_floor_scale = 0.0f;
    bool v_norm = false;
    bool geglu = false;
    bool full_qk_norm = false;
    Tensor attn_post_norm_w, ffn_post_norm_w, dense_post_norm_w, routed_post_norm_w;
    Tensor attn_norm_w;     // [hidden]
    Tensor q_proj;          // [q_dim, hidden]
    Tensor k_proj;          // [kv_dim, hidden]
    Tensor v_proj;          // [kv_dim, hidden]
    std::array<Tensor, 3> projection_packs;
    Tensor q_bias, k_bias, v_bias, o_bias, attn_sinks;
    struct DsaIndexer {
        int n_heads = 0;
        int head_dim = 0;
        int rope_dims = 0;
        int topk = 0;
        bool rope_neox = true;
        bool shared = false;
        Tensor wq_b;
        Tensor wk;
        Tensor k_norm_w;
        Tensor k_norm_b;
        Tensor weights_proj;
        bool active() const { return head_dim > 0 && topk > 0 && !shared && wq_b.data != nullptr; }
    } dsa;
    Tensor mla_q_a, mla_q_a_norm, mla_kv_a, mla_kv_a_norm, mla_k_b, mla_v_b;
    Tensor q_norm_w;        // [head_dim] (optional)
    Tensor k_norm_w;        // [head_dim] (optional)
    Tensor rope_factors;    // [rotary_dims / 2] (optional)
    Tensor o_proj;          // [hidden, q_dim]
    Tensor mlp_norm_w;      // [hidden]
    Tensor gate_up_proj;    // [2*inter, hidden]
    Tensor gate_proj, up_proj;  // Separate when the gate and up weights use different formats.
    Tensor down_proj;       // [hidden, inter]
    Tensor ple_gate, ple_projection, ple_post_norm;


};

struct CudaGatedDeltaNetLayer {
    GatedDeltaNetConfig cfg;
    int moe_index = -1;
    Tensor attn_norm_w;     // [hidden]
    Tensor qkv_proj;        // [conv_dim, hidden]
    Tensor z_a_proj;        // [dv, hidden] (optional low-rank KDA gate)
    Tensor z_proj;          // [nv*dv, hidden or dv]
    Tensor a_a_proj;        // [dk, hidden] (optional low-rank KDA forget gate)
    Tensor a_proj;          // [nv or nv*dk, hidden or dk]
    Tensor b_proj;          // [nv, hidden]
    std::array<Tensor, 4> projection_packs;
    Tensor conv_w;          // [conv_dim, 4]
    Tensor conv_bias;       // [conv_dim] (optional)
    GdnPreviewWeights<Tensor> preview;
    Tensor A_log;           // [nv]
    Tensor dt_bias;         // [nv]
    Tensor norm_w;          // [dv]
    Tensor o_proj;          // [hidden, nv*dv]
    Tensor mlp_norm_w;      // [hidden]
    Tensor gate_up_proj;    // [2*inter, hidden]
    Tensor gate_proj, up_proj;
    Tensor down_proj;       // [hidden, inter]
};

struct CudaGdnState {
    Tensor convolution, recurrence;
};

class MoeDynamicCache;
struct CpuMoePreparedWeights;
struct CudaMoePool;
struct CudaMoePrefillTile;

struct CudaSparseMoELayer {
    MoEConfig cfg;
    int model_layer_index = -1;
    Tensor norm_w;                // [hidden]
    Tensor router_w;              // [num_experts, hidden]
    Tensor router_bias;           // Optional correction for expert selection.
    Tensor router_logit_bias;     // Optional additive bias on router logits before softmax/topk.
    Tensor experts_gate_up_bias;  // Optional [E, 2*inter] expert gate/up bias.
    Tensor experts_down_bias;     // Optional [E, hidden] expert down bias.
    Tensor router_scale, shared_gate_w, gate_scale, up_scale, down_scale;
    HostTensor cpu_gate_scale, cpu_up_scale;
    bool geglu = false;
    Tensor gpu_gate_up_w;         // [gpu_resident_experts, (2*)inter, hidden]
    Tensor gpu_up_w;              // Separate up projection for unpacked gate/up weights.
    Tensor gpu_down_w;            // [gpu_resident_experts, hidden, inter]
    Tensor borrowed_gate_up_w, borrowed_up_w, borrowed_down_w;
    mutable std::vector<int32_t> expert_to_slot;
    Tensor d_expert_to_slot;
    std::shared_ptr<MoeDynamicCache> dynamic_cache;
    std::shared_ptr<CudaMoePool> global_pool;
    int pool_layer_index = -1;
    double measured_h2d_gbps = 0.0;
    mutable double measured_cpu_gbps = 0.0;
    HostTensor cpu_gate_up_w;     // [offloaded, (2*)inter, hidden]
    HostTensor cpu_up_w;
    HostTensor cpu_down_w;        // [offloaded, hidden, inter]
    std::shared_ptr<const CpuMoePreparedWeights> cpu_prepared_w;
    std::shared_ptr<const class ExpertStore> expert_store;
    Tensor shared_gate_up_w;      // [2*shared_inter, hidden]
    Tensor shared_down_w;         // [hidden, shared_inter]

    void forward_cuda(CudaContext& ctx, Tensor& x_in_out, bool use_fused = true, int moe_index = -1) const {
        forward_prefill_cuda(ctx, x_in_out, 1, use_fused, moe_index);
    }
    void forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused = true,
                              int moe_index = -1, int route_pos = -1) const;
    void forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused,
                              int moe_index, int route_pos, bool allow_grouped, MoeTraceWork* observation = nullptr,
                              bool device_routing = false, float coreset_top_p = 0.0f,
                              CudaMoePrefillTile* tile = nullptr,
                              const MoeRoutePin* route_pin = nullptr) const;
    bool try_prefill_expert_chunk(CudaContext& ctx, Tensor& activations, const Tensor& staging,
                                  int rows, int row_tile,
                                  bool use_fused, int route_pos) const;
};
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
struct VkDenseGQALayer {
    DenseGQAConfig cfg;
    int moe_index = -1;
    int kv_source_layer = -1;
    int sliding_window = 0;
    float attention_scale = 0.0f;  // 0 selects 1 / sqrt(head_dim).
    float output_scale = 1.0f;
    bool v_norm = false;
    bool geglu = false;
    Tensor attn_post_norm_w, ffn_post_norm_w;
    Tensor attn_norm_w;
    Tensor q_proj;
    Tensor k_proj;
    Tensor v_proj;
    Tensor qkv_proj_fused;
    Tensor q_bias, k_bias, v_bias;
    Tensor q_norm_w;
    Tensor k_norm_w;
    Tensor o_proj;
    Tensor mlp_norm_w;
    Tensor gate_up_proj;
    Tensor down_proj;
    Tensor k_cache;
    Tensor v_cache;
};

struct VkGatedDeltaNetLayer {
    GatedDeltaNetConfig cfg;
    int moe_index = -1;
    Tensor attn_norm_w;
    Tensor qkv_proj;
    Tensor z_proj;
    Tensor a_proj;
    Tensor b_proj;
    Tensor conv_w;
    Tensor conv_bias;
    Tensor A_log;
    Tensor dt_bias;
    Tensor norm_w;
    Tensor o_proj;
    Tensor mlp_norm_w;
    Tensor gate_up_proj;
    Tensor down_proj;
    Tensor conv_state;
    Tensor ssm_state;
};

struct VkSparseMoELayer {
    MoEConfig cfg;
    Tensor shared_gate_w;
    Tensor norm_w;
    Tensor router_w;
    Tensor gpu_gate_up_w;
    Tensor gpu_down_w;
    Tensor shared_gate_up_w;
    Tensor shared_down_w;
};
#endif

}  // namespace fusionrt
