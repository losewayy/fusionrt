#include "cuda_placement.h"
#include "cuda_expert_cache.h"
#include "expert_store.h"
#include "cuda_memory_budget.h"
#include "cuda_moe_window.h"
#include "../core/cpu_moe.h"
#include "../core/global_expert_arena.h"
#include "../core/moe_residency.h"
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/repack.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace fusionrt {
using model_io::LoadedModelRaw;

namespace {
thread_local bool g_cuda_dense_q8 = false;
}  // namespace

void set_cuda_dense_q8_compression(bool enabled) { g_cuda_dense_q8 = enabled; }
bool cuda_dense_q8_compression() { return g_cuda_dense_q8; }

size_t raw_heap_storage_bytes(const LoadedModelRaw& raw) {
    size_t total = 0;
    auto add = [&](const HostTensor& t) {
        if (!t.is_file_backed()) total += t.storage.capacity();
    };
    for (const auto* t : {&raw.tok_embeddings, &raw.final_norm_w, &raw.lm_head_w, &raw.rope_factors,
                          &raw.output_hc_norm, &raw.output_hc_down, &raw.output_hc_up,
                          &raw.mtp_projection, &raw.mtp_embedding, &raw.mtp_enorm, &raw.mtp_hnorm,
                          &raw.mtp_head, &raw.mtp_head_norm,
                          &raw.mtp_hc_head_norm, &raw.mtp_hc_head_down, &raw.mtp_hc_head_up}) {
        add(*t);
    }
    for (const auto& l : raw.layers) {
        for (const auto* t : {&l.attn_norm, &l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj,
                              &l.qkv_proj, &l.z_proj, &l.a_proj, &l.b_proj,
                              &l.router_w, &l.shared_gate_up, &l.shared_down,
                              &l.experts_gate_up, &l.experts_up, &l.experts_down,
                              &l.hc_attn_down, &l.hc_attn_up, &l.hc_ffn_down, &l.hc_ffn_up,
                              &l.indexer_q_proj, &l.indexer_k_proj}) {
            add(*t);
        }
    }
    return total;
}

DType cuda_matrix_dtype(const CostHardware& hw, const HostTensor& t, bool is_vocab_head) {
    const auto& desc = t.desc;
    if (desc.ndim != 2 || !std::in_range<int>(desc.shape[0]) || !std::in_range<int>(desc.shape[1])) {
        return desc.dtype;
    }
    const int rows = static_cast<int>(desc.shape[0]), cols = static_cast<int>(desc.shape[1]);
    // Q5 token lookups still consume the original GGUF layout.
    if (is_vocab_head && desc.dtype == DType::Q5_K) return desc.dtype;
    // Compress large BF16 dense linears to 8-bit to free VRAM for L1 experts.
    // Target Q8_A (the block-repacked Q8_0 the tuned decode/prefill kernels
    // consume); the 256-column guard keeps small conv/kernel tensors (GDN conv,
    // etc.) in their original layout, and only matrices that route through
    // upload_cuda_matrix() reach here, so budget and upload stay in sync.
    if (g_cuda_dense_q8 && desc.dtype == DType::BF16 && cols >= 256 && cols % 256 == 0 &&
        !desc.hadamard_block && !t.hadamard_signs) {
        return DType::Q8_A;
    }
    const bool allow_q6_a = desc.dtype == DType::Q6_K && should_repack_q6_a(hw, rows, cols, is_vocab_head);
    return repack::repacked_dtype_for(desc.dtype, rows, cols, allow_q6_a);
}

size_t cuda_mxfp4_panel_bytes(const HostTensor& src) {
    const auto& d = src.desc;
    if (d.dtype != DType::MXFP4 || d.ndim != 2 || !std::in_range<int>(d.shape[0]) ||
        !std::in_range<int>(d.shape[1]) || !cuda_ops::mxfp4_native_enabled() || !cuda_ops::mxfp4_native_supported()) return 0;
    return cuda_ops::mxfp4_native_weight_bytes(static_cast<int>(d.shape[0]), static_cast<int>(d.shape[1]));
}

DType mla_weight_dtype(DType source) {
    return source == DType::F32 ? DType::F32 : DType::F16;
}

bool mapped_moe_slots(const MoEConfig& config) {
    return config.dynamic_cache || !config.route_profile.empty();
}

std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost> costs, const MoEConfig& config) {
    const auto& path = config.route_profile;
    return moe_layer_heat(costs, std::filesystem::path(std::u8string(path.begin(), path.end())), config.dynamic_cache);
}

namespace {

// MoE layers must share one expert count for the unified global id space.
std::vector<int> uniform_moe_layers(std::span<const MoeLayerCost> costs, int* experts_per_layer) {
    std::vector<int> layers;
    int experts = 0;
    for (size_t i = 0; i < costs.size(); ++i) {
        if (!costs[i].experts) continue;
        if (!experts) experts = costs[i].experts;
        else if (costs[i].experts != experts) return {};
        layers.push_back(static_cast<int>(i));
    }
    if (experts_per_layer) *experts_per_layer = experts;
    return layers;
}

std::filesystem::path utf8_fs_path(const std::string& path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

// Rebuilds per-layer MoeLayerHeat from a saved .fprof profile. Returns an empty
// vector when the profile is absent, unreadable or sized for another model.
std::vector<MoeLayerHeat> fprof_layer_heat(const std::vector<MoeLayerCost>& costs,
                                           const std::vector<int>& moe_layers, int experts_per_layer,
                                           const std::string& path) {
    if (path.empty() || experts_per_layer <= 0 || moe_layers.empty()) return {};
    GlobalExpertArena::Config arena_config{};
    arena_config.num_layers = static_cast<int>(moe_layers.size());
    arena_config.experts_per_layer = experts_per_layer;
    arena_config.l1_slots = experts_per_layer;
    GlobalExpertArena arena(arena_config);
    if (!arena.load_fprof(utf8_fs_path(path))) return {};
    std::vector<MoeLayerHeat> result;
    result.reserve(costs.size());
    std::vector<double> heat(static_cast<size_t>(experts_per_layer));
    for (size_t i = 0; i < costs.size(); ++i) {
        const auto it = std::find(moe_layers.begin(), moe_layers.end(), static_cast<int>(i));
        if (it == moe_layers.end()) {
            result.emplace_back(std::span<const double>{});
            continue;
        }
        const int layer = static_cast<int>(it - moe_layers.begin());
        for (int expert = 0; expert < experts_per_layer; ++expert)
            heat[static_cast<size_t>(expert)] = arena.heat(GlobalExpertArena::global_id(layer, expert, experts_per_layer));
        result.emplace_back(heat);
    }
    return result;
}

}  // namespace

size_t cuda_model_arena_bytes(const LoadedModelRaw& raw, const CostHardware& hw,
                                     std::span<const int> placements, bool pack_native,
                             const fit_offload::Plan* fit, std::span<size_t> trunk_bytes,
                             bool offload_tok_embeddings) {
    size_t bytes = 0;
    auto reserve = [&](size_t n) { bytes += (n + 255) & ~size_t{255}; };
    auto weight = [&](const HostTensor& t, bool is_vocab_head = false) {
        if (t.bytes().empty()) return;
        const auto dtype = cuda_matrix_dtype(hw, t, is_vocab_head);
        reserve(t.desc.numel() / dtype_block_size(dtype) * dtype_type_size(dtype));
        if (pack_native && !is_vocab_head) reserve(cuda_mxfp4_panel_bytes(t));
        if (t.hadamard_signs) reserve(t.hadamard_signs->size());
    };
    if (raw.lm_head_w.bytes().empty()) weight(raw.tok_embeddings, true);
    else if (!offload_tok_embeddings) {
        reserve(raw.tok_embeddings.bytes().size());
        if (raw.tok_embeddings.hadamard_signs) reserve(raw.tok_embeddings.hadamard_signs->size());
    }
    reserve(raw.gemma_inputs.token_embeddings.bytes().size());
    for (const auto* t : {&raw.final_norm_w, &raw.rope_factors, &raw.gemma_inputs.projection, &raw.gemma_inputs.norm,
                          &raw.output_hc_norm, &raw.output_hc_down, &raw.output_hc_up}) weight(*t);
    weight(raw.lm_head_w, true);
    const auto& d = raw.cfg.dense;
    reserve(sizeof(float) * static_cast<size_t>(d.hidden_size));
    reserve(sizeof(float) * static_cast<size_t>(raw.cfg.vocab_size));
    reserve(sizeof(int32_t) * (1 + static_cast<size_t>(d.max_seq_len)));
    reserve(sizeof(int32_t));
    reserve(sizeof(int32_t));
    reserve(sizeof(int32_t));
    if (raw.layers.size() > static_cast<size_t>(raw.cfg.num_layers)) {
        for (const auto* tensor : {&raw.mtp_projection, &raw.mtp_embedding, &raw.mtp_enorm, &raw.mtp_hnorm,
                                   &raw.mtp_head_norm, &raw.mtp_hc_head_norm, &raw.mtp_hc_head_down,
                                   &raw.mtp_hc_head_up}) weight(*tensor);
        weight(raw.mtp_head, true);
        const size_t seed_cols = raw.cfg.qwen4exp.enabled()
            ? static_cast<size_t>(raw.cfg.qwen4exp.residual_streams) * d.hidden_size
            : static_cast<size_t>(d.hidden_size);
        reserve(seed_cols * sizeof(float));
    }
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& l = raw.layers[i];
        const auto before = bytes;
        for (const auto* t : {&l.attn_norm, &l.q_proj, &l.k_proj, &l.v_proj, &l.q_norm, &l.k_norm,
                             &l.q_bias, &l.k_bias, &l.v_bias, &l.o_proj, &l.mlp_norm, &l.gate_up,
                             &l.attn_post_norm, &l.ffn_post_norm,
                             &l.ple_gate, &l.ple_projection, &l.ple_post_norm,
                             &l.mla_q_a, &l.mla_q_a_norm, &l.mla_kv_a, &l.mla_kv_a_norm,
                             &l.gate, &l.up, &l.down, &l.z_proj, &l.a_proj, &l.b_proj,
                             &l.conv_w, &l.conv_bias, &l.A_log, &l.dt_bias, &l.gdn_norm_w,
                             &l.preview.right_conv, &l.preview.logit_scale, &l.preview.history_bias, &l.preview.history_length,
                             &l.router_w, &l.router_bias, &l.shared_gate_up, &l.shared_down, &l.shared_gate,
                             &l.router_scale, &l.routed_norm, &l.dense_post_norm, &l.routed_post_norm,
                             &l.expert_gate_scale, &l.expert_up_scale, &l.expert_down_scale,
                             &l.hc_attn_norm, &l.hc_attn_down_inject, &l.hc_attn_down, &l.hc_attn_up, &l.hc_attn_inject,
                             &l.hc_ffn_norm, &l.hc_ffn_down_inject, &l.hc_ffn_down, &l.hc_ffn_up, &l.hc_ffn_inject,
                             &l.indexer_q_proj, &l.indexer_q_norm, &l.indexer_k_proj, &l.indexer_k_norm,
                             &l.qwen4_ple_key, &l.qwen4_ple_value, &l.qwen4_ple_norm_key, &l.qwen4_ple_norm_query,
                             &l.qwen4_ple_norm_conv, &l.qwen4_ple_conv1d}) {
            weight(*t);
        }
        if (d.mla.latent_rank > 0) {
            const auto split_bytes = [](const HostTensor& t) {
                return t.desc.numel() * dtype_type_size(mla_weight_dtype(t.desc.dtype));
            };
            if (l.mla_kv_b.bytes().empty()) {
                reserve(split_bytes(l.mla_k_b));
                reserve(split_bytes(l.mla_v_b));
            } else {
                const size_t unit = static_cast<size_t>(d.num_attention_heads) * d.mla.latent_rank *
                    dtype_type_size(mla_weight_dtype(l.mla_kv_b.desc.dtype));
                reserve(unit * (d.head_dim - d.mla.rope_dims));
                reserve(unit * d.mla.value_dim);
            }
        }
        if (l.kind == 1) weight(l.qkv_proj);
        if ((fit || !trunk_bytes.empty()) && l.kind != 2 && !l.router_w.bytes().empty() &&
            l.router_scale.bytes().empty() && l.mlp_norm.bytes().empty()) {
            // The attention/recurrent and expert block each upload this norm in this layout.
            weight(l.attn_norm);
        }
        if (i < trunk_bytes.size()) trunk_bytes[i] = bytes - before;
        if (fit && i >= fit->resident_layers && i < static_cast<size_t>(raw.cfg.num_layers)) bytes = before;
        const int resident = placements.empty() ? 0 : placements[i];
        if (l.expert_store) {
            for (size_t p = 0; p < 3; ++p) reserve(l.expert_store->expert_bytes(p) * resident);
        } else {
            for (const auto* t : {&l.experts_gate_up, &l.experts_up, &l.experts_down}) {
                if (t->bytes().empty()) continue;
                const auto experts = static_cast<size_t>(t->desc.shape[0]);
                reserve(t->bytes().size() / experts * resident);
            }
        }
        if (!placements.empty() && placements[i] > 0 && mapped_moe_slots(raw.cfg.moe))
            reserve(l.router_w.desc.shape[0] * sizeof(int32_t));
    }
    return bytes;
}

CudaWeightPlacement plan_cuda_placement(CudaContext& ctx, LoadedModelRaw& raw, int override_count,
    const CudaLoadSettings& settings, DType& dtype, bool owns_arena, size_t reclaim_bytes,
    MoePlacement& choice, bool* pack_native, fit_offload::Plan* fit, std::span<size_t> trunk_bytes,
    bool persist_heat_profile) {
    const auto& d = raw.cfg.dense;
    const auto requested_kv_bytes = settings.requested_kv_bytes;
    const auto attached_device_bytes = settings.attached_device_bytes;
    int active_tokens = settings.commitment_tokens;
    const int slots = settings.slots;
    const auto requested_dtype = ctx.requested_kv_dtype();
    const bool mla = d.mla.latent_rank > 0;
    if (mla && requested_dtype && *requested_dtype != DType::F32 && *requested_dtype != DType::F16 &&
        *requested_dtype != DType::Q8_0)
        throw std::invalid_argument("CUDA MLA latent KV supports F32, F16 and Q8_0");
    dtype = mla ? requested_dtype.value_or(DType::F32) : ctx.kv_dtype();
    bool q8_compatible = true;
    size_t kv_page_bytes = 0, q8_page_bytes = 0, session_bytes = 0, recurrent_bytes = 0;
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const size_t max_pages = 1 + (d.max_seq_len - 1) / kKvPageTokens;
    std::vector<MoeLayerCost> costs(raw.layers.size());
    int expert_layers = 0;
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& layer = raw.layers[i];
        if (layer.kind == 0 && layer.kv_source_layer < 0) {
            const int heads = layer.kv_heads > 0 ? layer.kv_heads : d.num_key_value_heads;
            const int dim = mla ? d.mla.latent_width() : layer.head_dim > 0 ? layer.head_dim : d.head_dim;
            q8_compatible &= dim % 32 == 0;
            if (kv_key_dtype(dtype) == DType::Q8_0 && dim % 32)
                throw std::invalid_argument("Q8_0 KV requires an aligned head dimension or MLA latent width");
            kv_page_bytes += fit_offload::kv_page_bytes(dtype, kKvPageTokens, heads, dim, mla);
            if (q8_compatible)
                q8_page_bytes += fit_offload::kv_page_bytes(DType::Q8_0, kKvPageTokens, heads, dim, mla);
            session_bytes += align(max_pages * sizeof(uint8_t*));
        } else if (layer.kind == 1) {
            const auto& g = raw.cfg.gdn;
            const auto bytes = align(layer.conv_w.desc.shape[0] * 3 * sizeof(float)) +
                align(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim *
                      dtype_type_size(settings.gdn_state_dtype));
            session_bytes += bytes;
            recurrent_bytes += bytes;
        }
        if (raw.cfg.qwen4exp.enabled()) {
            const auto& q4 = raw.cfg.qwen4exp;
            if (layer.has_qwen4_ple && q4.ple_conv_kernel > 1) {
                const size_t hist = static_cast<size_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
                const size_t ple_bytes = align(hist * static_cast<size_t>(q4.residual_streams) * d.hidden_size * sizeof(float));
                session_bytes += ple_bytes;
                recurrent_bytes += ple_bytes;
            }
            if (layer.kind == 0 && !layer.indexer_k_proj.bytes().empty() && q4.qsa_block_tokens > 0) {
                const size_t max_pools = static_cast<size_t>((d.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens);
                const size_t idx_dim = static_cast<size_t>(q4.indexer_key_length);
                session_bytes += align(max_pools * idx_dim * sizeof(float)) +
                                 align(static_cast<size_t>(q4.qsa_block_tokens) * idx_dim * sizeof(float));
            }
        }
        if (layer.router_w.bytes().empty()) continue;
        auto& c = costs[i];
        c.experts = static_cast<int>(layer.router_w.desc.shape[0]);
        c.top_k = raw.cfg.moe.top_k;
        c.hidden = raw.cfg.moe.hidden_size;
        c.mapped_slots = mapped_moe_slots(raw.cfg.moe);
        if (layer.expert_store) {
            for (size_t p = 0; p < 3; ++p) c.expert_tensor_bytes[p] = layer.expert_store->expert_bytes(p);
        } else {
            c.expert_tensor_bytes = {layer.experts_gate_up.bytes().size() / c.experts, layer.experts_up.bytes().size() / c.experts,
                                     layer.experts_down.bytes().size() / c.experts};
        }
        ++expert_layers;
    }
    const size_t trunk_cost_count = std::min<size_t>(costs.size(), static_cast<size_t>(raw.cfg.num_layers));
    int experts_per_layer = 0;
    const auto moe_layer_ids = uniform_moe_layers(
        std::span<const MoeLayerCost>(costs.data(), trunk_cost_count), &experts_per_layer);
    const bool uniform_moe = !moe_layer_ids.empty() &&
        static_cast<int>(moe_layer_ids.size()) == std::count_if(
            costs.begin(), costs.begin() + static_cast<std::ptrdiff_t>(trunk_cost_count),
            [](const MoeLayerCost& cost) { return cost.experts > 0; });

    if (active_tokens <= 0) active_tokens = d.max_seq_len;
    active_tokens = std::min(active_tokens, d.max_seq_len);
    const auto desired_pages = static_cast<size_t>(1 + (active_tokens - 1) / kKvPageTokens);
    auto bytes_for = [&](size_t page) { return fit_offload::kv_commitment(page, requested_kv_bytes, desired_pages); };
    if (kv_is_block_quantized(dtype) && !q8_compatible)
        throw std::invalid_argument(std::string(dtype_name(dtype)) + " KV requires head dimensions divisible by 32");
    size_t kv_bytes = bytes_for(kv_page_bytes);
    session_bytes *= static_cast<size_t>(slots);
    const auto active_capacity = [&]() {
        return kv_page_bytes == 0 ? d.max_seq_len : static_cast<int>(std::min(
            static_cast<size_t>(d.max_seq_len), kv_bytes / kv_page_bytes * kKvPageTokens));
    };
    auto log_kv = [&] {
        if (kv_page_bytes && !kv_bytes)
            throw std::invalid_argument("KV budget requires one page of " + std::to_string(kv_page_bytes) +
                                        " bytes, but configured " + std::to_string(requested_kv_bytes) + " bytes");
        std::clog << "KV placement kv_dtype_requested=" << (requested_dtype ? dtype_name(*requested_dtype) : "auto")
              << " kv_dtype=" << dtype_name(dtype)
              << " committed_bytes=" << kv_bytes
              << " page_table_and_state_bytes=" << session_bytes << " slots=" << slots
                  << " active_token_capacity=" << active_capacity() << '\n';
    };

    raw.cfg.gpu_experts.assign(raw.layers.size(), 0);
    const auto memory = sample_cuda_memory(ctx, true);
    const size_t scratch = ctx.scratch_arena().capacity();
    // Live measurements include scratch and resident attachments; use known
    // allocations as a lower bound if residency reporting lags.
    const auto pending_device_bytes = fit_offload::add(attached_device_bytes, settings.pending_scratch_bytes);
    size_t all_expert_bytes = 0;
    for (const auto& cost : costs)
        if (cost.experts) all_expert_bytes += cost.gpu_bytes(cost.experts);
    const auto plan_resources = [&](bool live) {
        return plan_cuda_resources(memory, live, ctx.device_profile().vram_total_mb, reclaim_bytes,
            fit_offload::add(scratch, settings.attached_resident_device_bytes),
            pending_device_bytes, ctx.device_profile().elastic_vram);
    };
    const auto physical = plan_resources(true);
    bool live_expert_budget = false;
    if (settings.mapped_expert_source && raw.cfg.moe.global_arena && all_expert_bytes && override_count < 0) {
        const size_t resident_bytes = cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, false);
        const size_t mandatory_bytes = fit_offload::add(session_bytes, kv_bytes);
        const size_t full_bytes = fit_offload::add(fit_offload::add(resident_bytes, all_expert_bytes), mandatory_bytes);
        const size_t live_budget = physical.live_headroom -
            std::min(physical.live_headroom, physical.residency_reserve);
        // A profile-sized placement of an otherwise resident model is a
        // separate policy. Bypass stale capacity only for physical offload.
        live_expert_budget = full_bytes > physical.available(live_budget);
    }
    const auto resources = live_expert_budget ? physical : plan_resources(false);
    const bool profile_capped = resources.profile_headroom.has_value();
    const size_t profile_limit = resources.profile_headroom.value_or(memory.total);
    const size_t headroom = resources.live_headroom;
    auto static_reserve = resources.residency_reserve;
    const auto model_budget_after_attachments = [&](size_t bytes) { return resources.available(bytes); };
    auto effective = model_budget_after_attachments(headroom - std::min(headroom, static_reserve));
    // Runtime growth is already covered by the local cushion with live NVML,
    // but keep charging it within an independent, explicitly lower profile cap.
    const auto growth = memory.nvml_free && !profile_capped ? 0 : fit_offload::kRuntimeHeadroom;
    auto runtime_reserve = fit ? fit_offload::add(growth, recurrent_bytes) : 0;
    auto available = effective - std::min(effective, runtime_reserve);
    // 4-class budget split: the global expert arena keeps an explicit VRAM
    // reserve outside the expert pool so swap staging and graph growth never
    // fight resident experts. Only partial offload pays it, and the reserve is
    // capped at 5% of the budget so a tiny device cannot be starved by the
    // default 400 MiB.
    if (raw.cfg.moe.global_arena && expert_layers > 0 && all_expert_bytes > available / 2 &&
        available >= (size_t{256} << 20) && raw.cfg.moe.vram_reserve_mib > 0) {
        const size_t base_reserve = static_cast<size_t>(raw.cfg.moe.vram_reserve_mib) << 20;
        // Reserve extra CUDA Graph & workspace headroom when native MTP verify is active.
        const size_t mtp_extra = raw.layers.size() > static_cast<size_t>(raw.cfg.num_layers)
            ? (size_t{128} << 20)
            : 0;
        const size_t reserve = std::min(base_reserve + mtp_extra, available / 8);
        effective -= reserve;
        available -= reserve;
        std::clog << "MoE global arena vram_reserve_bytes=" << reserve << '\n';
    }
    const auto log_memory = [&] {
        std::clog << " cuda_free_bytes=" << memory.free << " cuda_total_bytes=" << memory.total;
        if (memory.wddm)
            std::clog << " wddm_budget_bytes=" << memory.wddm->budget
                      << " wddm_current_usage_bytes=" << memory.wddm->usage;
        if (memory.nvml_free) std::clog << " nvml_free_bytes=" << *memory.nvml_free;
        std::clog << " wddm_residency_reserve_bytes=" << static_reserve
                  << " reclaimable_bytes=" << reclaim_bytes << " allocated_scratch_bytes=" << scratch
                  << " attached_device_bytes=" << attached_device_bytes
                  << " pending_scratch_bytes=" << settings.pending_scratch_bytes
                  << " attached_resident_device_bytes=" << settings.attached_resident_device_bytes
                  << " profile_limit_bytes=" << profile_limit << " effective_budget_bytes=" << effective
                  << " runtime_reserve_bytes=" << runtime_reserve << " usable_bytes=" << available;
    };
    const size_t reclaimable_raw_heap = raw_heap_storage_bytes(raw);
    const size_t tok_emb_bytes = raw.tok_embeddings.bytes().size();
    const auto pin_usage = cuda_pinned_host_usage();
    const size_t pinned_headroom = pin_usage.limit_bytes - std::min(pin_usage.limit_bytes, pin_usage.reserved_bytes);
    const size_t cache_pins = settings.mapped_expert_source ?
        CudaExpertCache::slot_count * CudaExpertCache::slot_bytes : 0;
    const bool can_offload_tok_emb = owns_arena && !raw.lm_head_w.bytes().empty() &&
        !raw.tok_embeddings.hadamard_signs && !raw.tok_embeddings.desc.hadamard_block &&
        expert_layers > 0 && all_expert_bytes > available / 2 &&
        tok_emb_bytes >= (size_t{64} << 20);
    // The PLE executor already receives the host token IDs on all its trunk
    // and draft entry points. Reuse its staging slot instead of pinning a table.
    const bool gather_tok_emb = can_offload_tok_emb && raw.cfg.qwen4exp.has_ple() &&
        raw.tok_embeddings.is_file_backed();
    const bool offload_tok_emb = gather_tok_emb || (can_offload_tok_emb &&
        tok_emb_bytes <= pinned_headroom - std::min(pinned_headroom, cache_pins) &&
        (query_host_available_memory_bytes() + reclaimable_raw_heap) >= (tok_emb_bytes + (size_t{4} << 30)));
    if (offload_tok_emb)
        std::clog << "MoE tok_embeddings " << (gather_tok_emb ? "mmap row upload" : "mapped-host offload")
                  << " bytes=" << tok_emb_bytes << '\n';
    const auto arena_remaining = owns_arena ? std::numeric_limits<size_t>::max() :
        ctx.weight_arena().capacity() - ctx.weight_arena().used();
    const size_t all_fixed = cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, false, nullptr, trunk_bytes,
                                                    offload_tok_emb);
    size_t fixed = all_fixed;
    if (!fit && fixed > arena_remaining) throw std::runtime_error("CUDA weight arena cannot fit mandatory model weights");
    size_t explicit_expert_bytes = 0;
    if (override_count >= 0) {
        for (size_t i = 0; i < costs.size(); ++i) {
            raw.cfg.gpu_experts[i] = std::min(override_count, costs[i].experts);
            explicit_expert_bytes += costs[i].gpu_bytes(raw.cfg.gpu_experts[i]);
        }
    }
    const auto q8_bytes = bytes_for(q8_page_bytes);
    auto select_q8 = [&] {
        dtype = DType::Q8_0;
        kv_bytes = q8_bytes;
        kv_page_bytes = q8_page_bytes;
    };
    if (fit) {
        int copy_engines = 0;
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&copy_engines, cudaDevAttrAsyncEngineCount, ctx.info().device_id));
        const auto shared = all_fixed - std::accumulate(trunk_bytes.begin(), trunk_bytes.end(), size_t{0});
        fit_offload::Budget budget{available, arena_remaining, fit_offload::add(shared, explicit_expert_bytes),
                                   session_bytes, kv_bytes, owns_arena};
        *fit = fit_offload::plan(budget, trunk_bytes, copy_engines > 0);
        // Do not override an explicit dtype (or shrink context). In auto mode try Q8_0
        // if it can keep more layers resident or reach the requested page count.
        const bool recovers_pages = kv_page_bytes && (!kv_bytes ||
            (q8_bytes && kv_bytes / kv_page_bytes < desired_pages && q8_bytes / q8_page_bytes >= desired_pages));
        if (!requested_dtype && q8_compatible && q8_bytes &&
            (!fit->fits || fit->resident_layers < trunk_bytes.size() || recovers_pages)) {
            budget.kv_bytes = q8_bytes;
            const auto q8 = fit_offload::plan(budget, trunk_bytes, copy_engines > 0);
            const bool gains_overlap = q8.resident_layers == fit->resident_layers && q8.slots[1] && !fit->slots[1];
            if ((!fit->fits && q8.minimum_device_bytes < fit->minimum_device_bytes) ||
                (q8.fits && (!fit->fits || q8.resident_layers > fit->resident_layers || gains_overlap || recovers_pages))) {
                *fit = q8;
                select_q8();
            }
        }
        bool tight_eager = false;
        if (!expert_layers && !profile_capped && fit->resident_layers < trunk_bytes.size()) {
            const size_t tight_available = model_budget_after_attachments(memory.tight_eager_headroom(reclaim_bytes));
            if (tight_available > available) {
                auto eager_budget = budget;
                eager_budget.device_bytes = tight_available;
                eager_budget.kv_bytes = kv_bytes;
                // The capture guard still requires the normal local margin plus
                // Graph headroom; optional checkpoints can be kept on the host.
                const auto full = [&](const fit_offload::Plan& p) {
                    return p.fits && p.resident_layers == trunk_bytes.size();
                };
                auto eager = fit_offload::plan(eager_budget, trunk_bytes, copy_engines > 0);
                if (!full(eager) && !requested_dtype && q8_compatible && q8_bytes && q8_bytes < kv_bytes) {
                    eager_budget.kv_bytes = q8_bytes;
                    eager = fit_offload::plan(eager_budget, trunk_bytes, copy_engines > 0);
                    if (full(eager)) select_q8();
                }
                if (full(eager)) {
                    *fit = eager;
                    tight_eager = true;
                    available = effective = tight_available;
                    static_reserve = fit_offload::kRuntimeHeadroom;
                    runtime_reserve = 0;
                }
            }
        }
        std::clog << "Fit budget";
        if (tight_eager) std::clog << " tight_eager_residency=true";
        log_memory();
        std::clog << '\n';
        if (!fit->fits) {
            log_kv();
            throw std::runtime_error(fit_offload::failure_message(budget, *fit));
        }
        fixed = fit->resident_weights - explicit_expert_bytes;
    }
    const size_t overhead = fit_offload::add(owns_arena ? fixed : 0,
        fit_offload::add(session_bytes, fit ? fit->window_bytes : 0));
    const auto arena_limit = owns_arena ? arena_remaining : arena_remaining - fixed;
    const size_t fixed_budget = fit_offload::add(overhead, owns_arena ? explicit_expert_bytes : 0);
    auto fits = [&](size_t bytes) { return fixed_budget <= available && bytes <= available - fixed_budget; };
    if (!fit && !requested_dtype && q8_compatible && q8_bytes && fits(q8_bytes) &&
        (!fits(kv_bytes) || !kv_bytes ||
         (kv_bytes / kv_page_bytes < desired_pages && q8_bytes / q8_page_bytes >= desired_pages))) {
        select_q8();
    }
    double dispatch_us = 0;
    // Cross-layer L1 placement. For a uniform, partially offloaded model backed
    // by the unified arena, the VRAM expert slots must be spread over every MoE
    // layer and hot experts must migrate per layer through the dynamic cache.
    // Prefix/prefix_boundary layouts (all residents in the first layers, zero
    // elsewhere) only suit explicitly overridden, fully resident or tiny-budget
    // test configurations, which are all excluded here.
    const bool arena_cross_layer = raw.cfg.moe.global_arena && uniform_moe && expert_layers > 0 &&
        override_count < 0 && available >= (size_t{256} << 20) && all_expert_bytes > available / 2;
    if (arena_cross_layer && !raw.cfg.moe.dynamic_cache) {
        raw.cfg.moe.dynamic_cache = true;
        std::clog << "MoE cross-layer arena: enabling per-layer dynamic expert cache\n";
    }
    if (arena_cross_layer)
        for (auto& cost : costs)
            if (cost.experts) cost.mapped_slots = true;
    std::vector<MoeLayerHeat> heat;
    bool heat_from_fprof = false;
    if (raw.cfg.moe.route_profile.empty() && raw.cfg.moe.global_arena && uniform_moe) {
        heat = fprof_layer_heat(costs, moe_layer_ids, experts_per_layer, raw.cfg.moe.heat_profile);
        heat_from_fprof = !heat.empty();
        if (heat_from_fprof) std::clog << "MoE global arena loaded fprof heat " << raw.cfg.moe.heat_profile << '\n';
        else if (!raw.cfg.moe.heat_profile.empty())
            std::clog << "MoE global arena ignoring unusable fprof " << raw.cfg.moe.heat_profile
                      << " (falling back to the route prior)\n";
    }
    if (heat.empty()) heat = load_moe_heat(costs, raw.cfg.moe);
    const bool balanced = raw.cfg.moe.route_profile.empty() && !heat_from_fprof;
    // Reserve capture separately from the WDDM cushion: the live guard needs
    // that cushion to remain even after lazy runtime allocations and KV growth.
    const size_t graph_target = !raw.cfg.qwen4exp.enabled() && expert_layers && ctx.device_profile().recommend_cuda_graph
        ? memory.graph_reserve() : 0;
    const size_t graph_growth = graph_target ? (fit_offload::kRuntimeHeadroom - (fit ? growth : 0)) : 0;
    const auto budget_for = [&](size_t kv) {
        return cuda_moe_device_budget(available, fixed_budget, kv, graph_target, graph_growth);
    };
    if (expert_layers && override_count < 0) {
        auto& pool = ctx.cpu_workers();
        auto empty = [](int64_t, int64_t) {};
        pool.run(pool.count(), empty);
        const auto start = std::chrono::steady_clock::now();
        constexpr int trials = 32;
        for (int i = 0; i < trials; ++i) pool.run(pool.count(), empty);
        dispatch_us = 2.0 * std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / trials;
        if (owns_arena && (!fit || !fit->window_bytes) && !requested_dtype && dtype == DType::F16 &&
            q8_compatible && q8_bytes && kv_bytes) {
            const auto min_kv = std::min(kv_bytes, q8_bytes);
            const auto budget = budget_for(min_kv);
            if (budget.fits) {
                auto moe_fit = select_moe_kv_precision(costs, budget.expert_bytes + min_kv, arena_limit,
                    kv_bytes, q8_bytes, ctx.cost_hardware(), dispatch_us, heat, balanced);
                if (moe_fit.dtype == DType::Q8_0) select_q8();
                choice = std::move(moe_fit.experts);
            }
        }
    }
    log_kv();
    if (fit) {
        std::clog << "Fit placement gpu_resident_layers=" << fit->resident_layers << '/' << trunk_bytes.size()
                  << " host_streamed_layers=" << trunk_bytes.size() - fit->resident_layers
                  << " planned_host_weight_bytes=" << all_fixed - fixed
                  << " resident_shared_and_layer_bytes=" << fixed << " weight_window_bytes=" << fit->window_bytes
                  << " active_kv_bytes=" << kv_bytes << " active_kv_device=true"
                  << " required_device_bytes=" << fixed_budget + kv_bytes;
        std::clog << " staging_slots=" << (fit->slots[0] != 0) + (fit->slots[1] != 0);
        std::clog << '\n';
    }
    const auto budget = budget_for(kv_bytes);
    if (!budget.fits) throw std::runtime_error("Model mandatory weights, KV commitment, and session state need " +
        std::to_string(fit_offload::add(fixed_budget, kv_bytes)) + " VRAM bytes, but the current budget is " +
        std::to_string(available));
    size_t native_panel_bytes = 0;
    auto consider_native_panels = [&](size_t margin) {
        if (!pack_native || !owns_arena || (fit && fit->window_bytes) ||
            !cuda_ops::mxfp4_native_enabled() || !cuda_ops::mxfp4_native_supported()) return;
        const auto additional = cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, true, fit, {}, offload_tok_emb) - fixed;
        *pack_native = additional > 0 && additional <= margin;
        if (*pack_native) native_panel_bytes = additional;
    };
    // Adaptive host cache: re-derive the spill/checkpoint budgets from free RAM
    // once the CPU-resident weight volume (streamed layers + cold experts) is known.
    size_t host_kv_budget = settings.host_kv_budget_bytes;
    size_t host_checkpoint_budget = settings.host_checkpoint_budget_bytes;
    size_t reported_window_bytes = 0;
    int reported_windows = 0;
    size_t tier3_ssd_bytes = 0;
    size_t tier3_ram_lru_bytes = 0;
    if (!raw.cfg.qwen4exp.ple_table_shards.empty()) {
        const size_t row_bytes = static_cast<size_t>(raw.cfg.qwen4exp.ple_head_dim) *
                                 dtype_type_size(raw.cfg.qwen4exp.ple_table_dtype);
        tier3_ssd_bytes = static_cast<size_t>(raw.cfg.qwen4exp.ple_table_rows) * row_bytes;
        tier3_ram_lru_bytes = std::min<size_t>(raw.cfg.qwen4exp.ngram_ram_budget_bytes, size_t{512} << 20);
    } else if (!raw.cfg.qwen4exp.ngram_table_path.empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(
            std::filesystem::path(std::u8string(raw.cfg.qwen4exp.ngram_table_path.begin(),
                                                raw.cfg.qwen4exp.ngram_table_path.end())), ec);
        if (!ec && sz > 0) {
            tier3_ssd_bytes = static_cast<size_t>(sz);
            tier3_ram_lru_bytes = std::min<size_t>(raw.cfg.qwen4exp.ngram_ram_budget_bytes, size_t{512} << 20);
        }
    }
    const auto& dev_profile = ctx.device_profile();
    CudaPlacementCommitment host_commit{};
    const auto make_report = [&](size_t expert_bytes, int expert_count, int resident_experts) {
        const auto state_bytes = fit_offload::add(kv_bytes, fit_offload::add(budget.graph_bytes, budget.graph_growth_bytes));
        const auto weight_bytes = fit_offload::add(owns_arena ? expert_bytes : 0, native_panel_bytes);
        const auto required_bytes = fit_offload::add(overhead, fit_offload::add(state_bytes, weight_bytes));
        return CudaPlacementReport{
            .device_budget_bytes = fit_offload::add(available, attached_device_bytes),
            .required_device_bytes = fit_offload::add(required_bytes, attached_device_bytes),
            .attached_device_bytes = attached_device_bytes,
            .total_layers = raw.cfg.num_layers,
            .gpu_resident_layers = fit ? static_cast<int>(fit->resident_layers) : raw.cfg.num_layers,
            .host_streamed_weight_bytes = all_fixed - fixed,
            .total_experts = expert_count,
            .gpu_resident_experts = resident_experts,
            .kv_dtype = dtype,
            .max_seq = d.max_seq_len,
            .max_active_tokens = active_capacity(),
            .host_kv_budget_bytes = host_kv_budget,
            .host_checkpoint_budget_bytes = host_checkpoint_budget,
            .moe_window_bytes = reported_window_bytes,
            .moe_windows = reported_window_bytes ? reported_windows : 0,
            .moe_pcie_frac = ctx.moe_pcie_frac(),
            .tier3_ssd_bytes = tier3_ssd_bytes,
            .tier3_ram_lru_bytes = tier3_ram_lru_bytes,
            .storage_read_256k_gbps = dev_profile.storage_read_256k_gbps,
            .storage_rand4k_read_us = dev_profile.storage_rand4k_read_us,
        };
    };
    const auto apply_host_budget = [&](size_t cpu_weight_bytes) {
        if (!settings.adaptive_host_budget) return;
        const size_t raw_avail = query_host_available_memory_bytes() + reclaimable_raw_heap;
        const size_t emb_host = offload_tok_emb && !gather_tok_emb ? tok_emb_bytes : 0;
        const size_t effective_avail = raw_avail - std::min(raw_avail, emb_host);
        const auto host = select_host_cache_budget(effective_avail,
            query_host_total_memory_bytes(), cpu_weight_bytes + emb_host);
        host_kv_budget = host.kv_bytes;
        host_checkpoint_budget = host.checkpoint_bytes;
        host_commit.host_kv_bytes = host.kv_bytes;
        host_commit.host_checkpoint_bytes = host.checkpoint_bytes;
        host_commit.host_pinned_bytes = host.pinned_bytes;
        std::clog << "Host cache budget host_kv_bytes=" << host.kv_bytes
                  << " host_checkpoint_bytes=" << host.checkpoint_bytes
                  << " pinned_limit_bytes=" << host.pinned_bytes
                  << " cpu_weight_bytes=" << cpu_weight_bytes << '\n';
    };
    if (!expert_layers) {
        consider_native_panels(budget.expert_bytes);
        ctx.attach_moe_window(make_cuda_moe_window(ctx, {}));
        apply_host_budget(all_fixed - fixed);
        return {{kv_bytes, 0, host_commit.host_kv_bytes, host_commit.host_checkpoint_bytes,
                 host_commit.host_pinned_bytes}, make_report(0, 0, 0)};
    }
    // Explicit GPU slots were already charged in fixed_budget. Suballocating
    // an already resident arena uses its own limit, not additional device bytes.
    size_t expert_budget = owns_arena ? budget.expert_bytes + explicit_expert_bytes : arena_limit;
    const bool pin_mtp_moe = override_count < 0 &&
        costs.size() > static_cast<size_t>(raw.cfg.num_layers) &&
        costs.back().experts > 0 &&
        costs.back().gpu_bytes(costs.back().experts) <= expert_budget / 2;
    const size_t mtp_pin_bytes = pin_mtp_moe ? costs.back().gpu_bytes(costs.back().experts) : 0;
    auto plan_experts = [&](size_t avail_budget) {
        if (!pin_mtp_moe) {
            return select_moe_placement(costs, avail_budget, ctx.cost_hardware(), dispatch_us, heat, balanced);
        }
        const size_t trunk_n = costs.size() - 1;
        auto res = select_moe_placement(
            std::span<const MoeLayerCost>(costs.data(), trunk_n),
            avail_budget - mtp_pin_bytes, ctx.cost_hardware(), dispatch_us,
            std::span<const MoeLayerHeat>(heat.data(), std::min(heat.size(), trunk_n)), balanced);
        res.gpu_experts.push_back(costs.back().experts);
        if (!res.ranked_experts.empty()) {
            res.ranked_experts.push_back(heat.size() == costs.size() ? heat.back().ranked_experts : std::vector<int32_t>{});
        }
        return res;
    };
    std::shared_ptr<GlobalExpertArena> fprof_prior_arena;
    if (override_count < 0) {
        if (choice.gpu_experts.empty() || pin_mtp_moe)
            choice = plan_experts(expert_budget);
        raw.cfg.gpu_experts = std::move(choice.gpu_experts);
        if (heat_from_fprof && uniform_moe && !moe_layer_ids.empty() && experts_per_layer > 0) {
            int trunk_gpu_slots = 0;
            for (const int li : moe_layer_ids) trunk_gpu_slots += raw.cfg.gpu_experts[static_cast<size_t>(li)];
            if (trunk_gpu_slots > 0 && trunk_gpu_slots < static_cast<int>(moe_layer_ids.size()) * experts_per_layer) {
                GlobalExpertArena::Config prior_cfg{};
                prior_cfg.num_layers = static_cast<int>(moe_layer_ids.size());
                prior_cfg.experts_per_layer = experts_per_layer;
                prior_cfg.l1_slots = trunk_gpu_slots;
                auto loaded_prior = std::make_shared<GlobalExpertArena>(prior_cfg);
                if (loaded_prior->load_fprof(utf8_fs_path(raw.cfg.moe.heat_profile))) {
                    std::vector<int> counts(moe_layer_ids.size(), 0);
                    for (int s = 0; s < loaded_prior->l1_slots(); ++s) {
                        const int32_t gid = loaded_prior->slot_expert(s);
                        if (gid >= 0) ++counts[static_cast<size_t>(gid / experts_per_layer)];
                    }
                    // Ensure every trunk pool layer keeps >= 1 L1 slot so CudaMoePool tracks all layers.
                    if (trunk_gpu_slots >= static_cast<int>(moe_layer_ids.size())) {
                        for (size_t a = 0; a < counts.size(); ++a) {
                            if (counts[a] > 0) continue;
                            const auto donor_it = std::max_element(counts.begin(), counts.end());
                            if (*donor_it <= 1) break;
                            const size_t donor = static_cast<size_t>(donor_it - counts.begin());
                            --counts[donor];
                            ++counts[a];
                        }
                    }
                    if (choice.ranked_experts.size() < raw.layers.size())
                        choice.ranked_experts.resize(raw.layers.size());
                    for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                        const int li = moe_layer_ids[a];
                        raw.cfg.gpu_experts[static_cast<size_t>(li)] = counts[a];
                        auto& ranked = choice.ranked_experts[static_cast<size_t>(li)];
                        ranked.resize(static_cast<size_t>(experts_per_layer));
                        std::iota(ranked.begin(), ranked.end(), 0);
                        std::sort(ranked.begin(), ranked.end(), [&](int32_t lhs, int32_t rhs) {
                            const double hl = loaded_prior->heat(
                                GlobalExpertArena::global_id(static_cast<int>(a), lhs, experts_per_layer));
                            const double hr = loaded_prior->heat(
                                GlobalExpertArena::global_id(static_cast<int>(a), rhs, experts_per_layer));
                            if (hl != hr) return hl > hr;
                            return lhs < rhs;
                        });
                    }
                    fprof_prior_arena = std::move(loaded_prior);
                }
            }
        }
    } else {
        for (const auto& layer : heat) choice.ranked_experts.push_back(layer.ranked_experts);
    }

    // Elastic MoE window: carve a dual-streaming pool out of the expert budget
    // and re-plan the fixed resident prefix against the remainder. The same pool
    // serves decode residency, so no VRAM sits idle between phases. Only the
    // auto-owned arena placement reserves it; preflight/explicit overrides keep
    // their requested bytes.
    size_t window_pool = 0;
    int window_count = 1, window_layers = 0;
    const auto missing_bytes = [&](size_t& max_missing, int& layers) {
        max_missing = 0;
        layers = 0;
        for (size_t i = 0; i < costs.size(); ++i) {
            const auto& c = costs[i];
            if (!c.experts) continue;
            const int n = raw.cfg.gpu_experts[i];
            if (n >= c.experts) continue;
            ++layers;
            size_t missing = align(static_cast<size_t>(c.experts) * sizeof(int32_t));
            for (const auto unit : c.expert_tensor_bytes)
                missing += align(unit) * static_cast<size_t>(c.experts - n);
            max_missing = std::max(max_missing, missing);
        }
    };
    // The window only pays off when whole-layer MMQ streaming is viable: Q8
    // activations plus measured PCIe/HBM bandwidths (the same preconditions
    // streamed_expert_stride checks). Without them the pool could never stream,
    // so reserving it would idle VRAM and displace fixed residents for nothing.
    const auto& window_hw = ctx.cost_hardware();
    const bool window_streamable = ctx.cpu_moe_q8() && window_hw.pcie_h2d_gbps > 0 && window_hw.hbm_bw_gbps > 0;
    // The arena's per-layer dynamic cache owns admission/swapping in cross-layer
    // mode, so the static streaming window is not carved out of the expert pool.
    if (owns_arena && override_count < 0 && window_streamable && !arena_cross_layer) {
        size_t max_missing = 0;
        missing_bytes(max_missing, window_layers);
        size_t elastic = std::min(2 * max_missing, expert_budget * 2 / 5);
        if (window_layers && max_missing && elastic >= max_missing && elastic < expert_budget) {
            // Large-T cold-MoE prefill scans host experts once per ubatch.
            // Growing the scratch arena to fit ubatch=4096 (or 2048) cuts PCIe
            // sweeps 2-4x while keeping >=75% of the remaining expert budget.
            const auto prefill_scratch_bytes = [&](int rows) -> size_t {
                const auto& g = raw.cfg.gdn;
                const int q = d.num_attention_heads * d.head_dim;
                const int kv = d.num_key_value_heads * d.head_dim;
                const int64_t dense_extra = std::max<int64_t>(3LL * d.intermediate_size, 4LL * q + 2LL * kv);
                const size_t layer_rows = static_cast<size_t>(rows);
                const size_t dense = static_cast<size_t>(dense_extra) * layer_rows;
                size_t recurrent = 0;
                if (recurrent_bytes > 0) {
                    const int recurrent_cols = 2 * g.num_k_heads * g.head_k_dim + 3 * g.num_v_heads * g.head_v_dim +
                                               2 * g.num_v_heads;
                    recurrent = std::max(static_cast<size_t>(3) * g.intermediate_size * layer_rows,
                        static_cast<size_t>(recurrent_cols) * layer_rows +
                        cuda_ops::gated_deltanet_prefill_scratch_floats(rows, g.num_k_heads, g.num_v_heads,
                                                                       g.head_k_dim, g.head_v_dim));
                }
                const size_t moe = (4 * static_cast<size_t>(d.hidden_size) + raw.cfg.moe.num_experts +
                    2 * raw.cfg.moe.top_k + 3 * raw.cfg.moe.shared_intermediate_size) * layer_rows +
                    static_cast<size_t>(raw.cfg.moe.top_k) * raw.cfg.moe.intermediate_size;
                const size_t layer = std::max({dense, recurrent, moe});
                const size_t live = (size_t{10} * d.hidden_size * layer_rows + layer) * sizeof(float);
                constexpr size_t kStep = 16 * 1024 * 1024;
                return (live + 32 * 1024 * 1024 + kStep - 1) / kStep * kStep;
            };
            const size_t current_scratch = ctx.scratch_arena().capacity();
            if (current_scratch > 0 && ctx.scratch_arena().used() == 0 && d.max_seq_len >= 2048) {
                // Keep decode-resident experts protected: cap extra prefill scratch
                // at 1/16 of remaining expert budget (at most 256 MiB) so long-context
                // ubatch growth does not evict whole GPU expert layers from decode.
                const size_t max_extra = std::min((expert_budget - elastic) / 16, size_t{256} << 20);
                for (const int target_rows : {4096, 2048}) {
                    if (target_rows > d.max_seq_len) continue;
                    const size_t need = prefill_scratch_bytes(target_rows);
                    if (need <= current_scratch) break;
                    const size_t extra = need - current_scratch;
                    if (extra <= max_extra && ctx.grow_scratch_arena(need)) {
                        expert_budget -= extra;
                        elastic = std::min(2 * max_missing, expert_budget * 2 / 5);
                        break;
                    }
                }
            }
            choice = plan_experts(expert_budget - elastic);
            raw.cfg.gpu_experts = choice.gpu_experts;
            missing_bytes(max_missing, window_layers);
            window_pool = std::min(2 * max_missing, elastic);
            window_pool -= window_pool % 256;
            window_count = window_pool >= 2 * max_missing ? 2 : 1;
        }
    }

    size_t expert_gpu = 0, expert_cpu = 0;
    int full_layers = 0, boundary = -1, full_prefix = 0, experts_total = 0, experts_gpu = 0;
    for (size_t i = 0; i < costs.size(); ++i) {
        const auto& c = costs[i];
        if (!c.experts) continue;
        const int n = raw.cfg.gpu_experts[i];
        expert_gpu += c.gpu_bytes(n);
        expert_cpu += static_cast<size_t>(c.experts - n) *
            std::accumulate(c.expert_tensor_bytes.begin(), c.expert_tensor_bytes.end(), size_t{0});
        experts_total += c.experts;
        experts_gpu += n;
        if (n == c.experts) {
            ++full_layers;
            if (boundary < 0) ++full_prefix;
        } else if (boundary < 0) boundary = static_cast<int>(i);
    }
    if (expert_gpu + window_pool > expert_budget) throw std::invalid_argument("Requested GPU expert placement needs " +
        std::to_string(expert_gpu + window_pool) + " bytes, but the expert budget is " + std::to_string(expert_budget));
    consider_native_panels(expert_budget - expert_gpu - window_pool);
    apply_host_budget(all_fixed - fixed + expert_cpu);
    raw.cfg.moe.gpu_resident_experts = *std::max_element(raw.cfg.gpu_experts.begin(), raw.cfg.gpu_experts.end());
    std::clog << "MoE VRAM snapshot";
    log_memory();
    std::clog << " shared_bytes=" << fixed << " active_kv_bytes=" << kv_bytes
              << " graph_reserve_bytes=" << budget.graph_bytes
              << " graph_runtime_growth_bytes=" << budget.graph_growth_bytes
              << " expert_budget_bytes=" << expert_budget << " expert_gpu_bytes=" << expert_gpu
              << " expert_cpu_bytes=" << expert_cpu << " margin_bytes=" << expert_budget - expert_gpu
              << " window_pool_bytes=" << window_pool << " windows=" << (window_pool ? window_count : 0)
              << " window_layers=" << window_layers << '\n';
    constexpr const char* names[] = {"uniform", "prefix", "prefix_boundary", "route_heat"};
    std::clog << "MoE placement gpu_resident_total=" << experts_gpu << " cpu_cold_total=" << experts_total - experts_gpu
              << " full_gpu_layers=" << full_layers << " full_gpu_prefix=" << full_prefix << " boundary_layer=" << boundary
              << " threads=" << ctx.cpu_workers().count() << " layout=" << (override_count < 0 ? names[choice.choice] : "explicit");
    if (override_count < 0) {
        const auto& hw = ctx.cost_hardware();
        std::clog << " uniform_us=" << choice.candidate_us[0] << " prefix_us=" << choice.candidate_us[1]
                  << " prefix_boundary_us=" << choice.candidate_us[2] << " cpu_dispatch_us=" << dispatch_us
                  << " cpu_gbps=" << hw.cpu_q4_gemv_gbps << " gpu_gbps=" << hw.hbm_bw_gbps;
        if (!heat.empty()) std::clog << " route_heat_us=" << choice.candidate_us[3];
    }
    std::clog << " gpu_experts=";
    for (size_t i = 0; i < raw.cfg.gpu_experts.size(); ++i) std::clog << (i ? "," : "") << raw.cfg.gpu_experts[i];
    std::clog << '\n';
    reported_window_bytes = window_pool;
    reported_windows = window_pool ? window_count : 0;
    ctx.attach_moe_window(make_cuda_moe_window(ctx, MoeWindowPlan{window_pool, window_count, window_layers}));
    CudaPlacementReport report = make_report(expert_gpu + window_pool, experts_total, experts_gpu);
    const bool encoded_experts = std::ranges::any_of(raw.layers, [](const auto& l) { return bool(l.expert_store); });
    const bool mapped_experts = (live_expert_budget || encoded_experts) &&
        std::ranges::all_of(raw.layers, [](const auto& layer) {
            return layer.router_w.bytes().empty() ||
                layer.expert_store ||
                ExpertStore::supports_mapped(layer.experts_gate_up, layer.experts_up, layer.experts_down);
        });
    if (encoded_experts && !mapped_experts)
        throw std::runtime_error("A composite expert checkpoint needs immutable backing for all routed layers");
    std::shared_ptr<GlobalExpertArena> built_arena;
    if (raw.cfg.moe.global_arena && expert_layers > 0 && !uniform_moe)
        std::clog << "MoE global arena skipped: layers do not share one expert count\n";
    // Unified global expert arena for partial-offload MoE. It mirrors the
    // planner's chosen residents into one uniform id space, records the exact
    // L2 host complement and derives the 4-class VRAM/RAM/SSD budget split.
    // Non-uniform or fully resident models keep the per-layer path untouched.
    if (raw.cfg.moe.global_arena && uniform_moe && experts_per_layer > 0 && experts_gpu > 0 &&
        experts_gpu < experts_total) {
        GlobalExpertArena::Config arena_config{};
        arena_config.num_layers = static_cast<int>(moe_layer_ids.size());
        arena_config.experts_per_layer = experts_per_layer;
        arena_config.l1_slots = experts_gpu;
        // push_recent() records every routed expert per layer (~8 per layer * num_layers per token),
        // so size the window in token-steps (32 tokens) rather than raw pushes.
        arena_config.recent_window = std::max(64, arena_config.num_layers * 8 * 32);
        arena_config.swap_margin = 1.25;
        GlobalExpertArena arena(arena_config);
        std::vector<int32_t> resident;
        resident.reserve(static_cast<size_t>(experts_gpu));
        for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
            const int count = std::min(raw.cfg.gpu_experts[moe_layer_ids[a]], experts_per_layer);
            const auto& layer_heat = heat.size() == costs.size() ? &heat[moe_layer_ids[a]] : nullptr;
            const bool ranked = layer_heat &&
                layer_heat->ranked_experts.size() == static_cast<size_t>(experts_per_layer);
            const auto* choice_ranked = (!ranked && moe_layer_ids[a] < choice.ranked_experts.size() &&
                choice.ranked_experts[moe_layer_ids[a]].size() == static_cast<size_t>(experts_per_layer))
                ? &choice.ranked_experts[moe_layer_ids[a]]
                : nullptr;
            for (int r = 0; r < count; ++r) {
                const int expert = ranked ? layer_heat->ranked_experts[r]
                    : (choice_ranked ? (*choice_ranked)[static_cast<size_t>(r)] : r);
                resident.push_back(GlobalExpertArena::global_id(static_cast<int>(a), expert, experts_per_layer));
            }
        }
        if (resident.size() == static_cast<size_t>(experts_gpu) && arena.set_resident(resident) &&
            arena.check_invariants(nullptr)) {
            if (fprof_prior_arena) {
                // Normalize loaded prior heats so the L1 boundary slot starts around 2.0
                // regardless of calibration length, allowing new domains to adapt while
                // shielding stable residents behind swap_margin.
                std::vector<double> all_prior;
                all_prior.reserve(moe_layer_ids.size() * static_cast<size_t>(experts_per_layer));
                double max_prior = 0.0;
                for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                    for (int e = 0; e < experts_per_layer; ++e) {
                        const double h = fprof_prior_arena->heat(
                            GlobalExpertArena::global_id(static_cast<int>(a), e, experts_per_layer));
                        all_prior.push_back(h);
                        max_prior = std::max(max_prior, h);
                    }
                }
                double scale = 1.0;
                if (experts_gpu > 0 && static_cast<size_t>(experts_gpu) <= all_prior.size()) {
                    const size_t nth = static_cast<size_t>(experts_gpu - 1);
                    std::nth_element(all_prior.begin(), all_prior.begin() + nth, all_prior.end(),
                                     [](double x, double y) { return x > y; });
                    const double prior_boundary = all_prior[nth];
                    if (prior_boundary > 0.0) scale = 2.0 / prior_boundary;
                    else if (max_prior > 0.0) scale = 8.0 / max_prior;
                } else if (max_prior > 0.0) {
                    scale = 8.0 / max_prior;
                }
                std::vector<double> raw_heat(static_cast<size_t>(experts_per_layer));
                for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                    for (int e = 0; e < experts_per_layer; ++e) {
                        const double h = fprof_prior_arena->heat(
                            GlobalExpertArena::global_id(static_cast<int>(a), e, experts_per_layer));
                        raw_heat[static_cast<size_t>(e)] = std::min(32.0, h * scale);
                    }
                    arena.set_heat(static_cast<int>(a), raw_heat);
                }
            } else if (heat.size() == costs.size()) {
                std::vector<double> frequencies(static_cast<size_t>(experts_per_layer));
                for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                    const auto& layer_heat = heat[moe_layer_ids[a]];
                    if (layer_heat.ranked_experts.size() != static_cast<size_t>(experts_per_layer)) continue;
                    for (int r = 0; r < experts_per_layer; ++r)
                        frequencies[layer_heat.ranked_experts[r]] =
                            layer_heat.cumulative_hits[r + 1] - layer_heat.cumulative_hits[r];
                    arena.set_heat(static_cast<int>(a), frequencies);
                }
            }
            size_t l2_bytes = 0;
            size_t max_unit = 0;
            for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                const auto& cost = costs[moe_layer_ids[a]];
                const int cold = experts_per_layer - std::min(raw.cfg.gpu_experts[moe_layer_ids[a]], experts_per_layer);
                size_t unit = 0;
                for (const auto bytes : cost.expert_tensor_bytes) unit += (bytes + 255) & ~size_t{255};
                max_unit = std::max(max_unit, unit);
                l2_bytes += unit * static_cast<size_t>(std::max(0, cold));
            }
            const size_t raw_host_avail = query_host_available_memory_bytes() + reclaimable_raw_heap;
            const size_t host_avail = raw_host_avail - std::min(raw_host_avail, offload_tok_emb ? tok_emb_bytes : size_t{0});
            if (mapped_experts && (arena_cross_layer || encoded_experts)) {
                // The mmap owns every CPU expert; the only pinned weight bytes
                // belong to the model-wide staging cache, not the complement.
                report.expert_ssd_spill_bytes = l2_bytes;
            } else if (host_avail > 0) {
                const size_t ram_reserve = static_cast<size_t>(std::max(0, raw.cfg.moe.ram_reserve_mib)) << 20;
                const size_t usable = host_avail - std::min(host_avail, ram_reserve);
                // Allow page-locking up to 80% of usable host RAM for the L2 expert complement
                // plus small exchange spare slots when available (avoiding arbitrary 3 GiB caps).
                const auto pins = cuda_pinned_host_usage();
                const size_t pin_headroom = pins.limit_bytes - pins.reserved_bytes;
                // Capacity for decode bridge, session pages and loaders is not
                // part of the legacy L2 complement.
                constexpr size_t other_host_pins = size_t{512} << 20;
                const size_t pinned_cap = std::min(usable - usable / 5,
                    pin_headroom - std::min(pin_headroom, other_host_pins));
                const size_t spare = size_t{32} * max_unit;
                report.l2_pinned_bytes = std::min(l2_bytes + spare, pinned_cap);
                report.l2_pageable_bytes = std::min(l2_bytes, usable) - std::min(l2_bytes, report.l2_pinned_bytes);
                report.expert_ssd_spill_bytes = l2_bytes - std::min(l2_bytes, usable);
            } else {
                report.l2_pageable_bytes = l2_bytes;
            }
            report.moe_global_arena = true;
            report.l1_expert_slots = arena.l1_slots();
            report.l2_expert_slots = arena.l2_slots();
            if (persist_heat_profile && !raw.cfg.moe.heat_profile.empty() &&
                !raw.cfg.moe.route_profile.empty()) {
                if (arena.save_fprof(utf8_fs_path(raw.cfg.moe.heat_profile)))
                    std::clog << "MoE global arena saved fprof " << raw.cfg.moe.heat_profile << '\n';
                else
                    std::clog << "MoE global arena could not write fprof " << raw.cfg.moe.heat_profile << '\n';
            }
            std::clog << "MoE global arena l1_slots=" << report.l1_expert_slots
                      << " l2_slots=" << report.l2_expert_slots << " l2_bytes=" << l2_bytes
                      << " l2_pinned_bytes=" << report.l2_pinned_bytes
                      << " l2_pageable_bytes=" << report.l2_pageable_bytes
                      << " expert_ssd_spill_bytes=" << report.expert_ssd_spill_bytes << '\n';
            built_arena = std::make_shared<GlobalExpertArena>(std::move(arena));
        } else {
            std::clog << "MoE global arena fallback: slot table failed validation, keeping per-layer placement\n";
        }
    }
    const bool readonly_cache = encoded_experts || (mapped_experts && arena_cross_layer && built_arena);
    return {{kv_bytes, budget.graph_bytes, host_commit.host_kv_bytes, host_commit.host_checkpoint_bytes,
             host_commit.host_pinned_bytes}, std::move(report), std::move(built_arena), offload_tok_emb,
             readonly_cache, gather_tok_emb, static_cast<bool>(fprof_prior_arena)};
}

JsonObject cuda_placement_json(const CudaPlacementReport& report) {
    JsonObject out{
        {"schema", "fusionrt.placement.v1"},
        {"device_budget_bytes", static_cast<int64_t>(report.device_budget_bytes)},
        {"required_device_bytes", static_cast<int64_t>(report.required_device_bytes)},
        {"attached_device_bytes", static_cast<int64_t>(report.attached_device_bytes)},
        {"total_layers", report.total_layers},
        {"gpu_resident_layers", report.gpu_resident_layers},
        {"host_streamed_weight_bytes", static_cast<int64_t>(report.host_streamed_weight_bytes)},
        {"total_experts", report.total_experts},
        {"gpu_resident_experts", report.gpu_resident_experts},
        {"kv_dtype", dtype_name(report.kv_dtype)},
        {"max_seq", report.max_seq},
        {"max_active_tokens", report.max_active_tokens},
        {"host_kv_budget_bytes", static_cast<int64_t>(report.host_kv_budget_bytes)},
        {"host_checkpoint_budget_bytes", static_cast<int64_t>(report.host_checkpoint_budget_bytes)},
    };
    if (report.moe_window_bytes > 0) {
        out["moe_window_bytes"] = static_cast<int64_t>(report.moe_window_bytes);
        out["moe_windows"] = report.moe_windows;
    }
    if (report.moe_pcie_frac >= 0.0) out["moe_pcie_frac"] = report.moe_pcie_frac;
    if (report.tier3_ssd_bytes > 0) {
        out["tier3_ssd_bytes"] = static_cast<int64_t>(report.tier3_ssd_bytes);
        out["tier3_ram_lru_bytes"] = static_cast<int64_t>(report.tier3_ram_lru_bytes);
    }
    if (report.storage_read_256k_gbps > 0.0) out["storage_read_256k_gbps"] = report.storage_read_256k_gbps;
    if (report.storage_rand4k_read_us > 0.0) out["storage_rand4k_read_us"] = report.storage_rand4k_read_us;
    if (report.moe_global_arena) {
        out["moe_global_arena"] = true;
        out["l1_expert_slots"] = report.l1_expert_slots;
        out["l2_expert_slots"] = report.l2_expert_slots;
        out["l2_pinned_bytes"] = static_cast<int64_t>(report.l2_pinned_bytes);
        out["l2_pageable_bytes"] = static_cast<int64_t>(report.l2_pageable_bytes);
        out["expert_ssd_spill_bytes"] = static_cast<int64_t>(report.expert_ssd_spill_bytes);
    }
    return out;
}

}  // namespace fusionrt
#endif
