#include "cuda_placement.h"
#include "fusionrt/cost_model.h"
#include "loop_plan.h"
#include "cuda_weight_layout.h"
#include "cuda_expert_cache.h"
#include "cuda_elastic_pinned_l2.h"
#include "../cuda/vmm_elastic_kv.h"
#include "expert_store.h"
#include "cuda_memory_budget.h"
#include "cuda_moe_window.h"
#include "cuda_moe_prefetch.h"
#include "../core/cpu_moe.h"
#include "../core/global_expert_arena.h"
#include "../core/moe_residency.h"
#include "../core/moe_elastic_budget.h"
#include "../core/moe_loan.h"
#include "../core/unified_cost_planner.h"
#include "fusionrt/cuda_kernels.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "cuda_weight_layout.inc"

namespace fusionrt {
using model_io::LoadedModelRaw;

#include "cuda_placement_arena.inc"

std::vector<CudaMoeBucket> cuda_moe_buckets(const LoadedModelRaw& raw, std::span<const int> placement) {
    std::vector<CudaMoeBucket> buckets;
    for (int i = 0; i < raw.cfg.num_layers; ++i) {
        const auto& lr = raw.layers[static_cast<size_t>(i)];
        if (lr.router_w.bytes().empty()) continue;
        const int E = static_cast<int>(lr.router_w.desc.shape[0]);
        const int res = placement[static_cast<size_t>(i)];
        if (res <= 0 || res >= E) continue;
        const bool has_up = lr.expert_store ? lr.expert_store->expert_bytes(1) != 0 : !lr.experts_up.bytes().empty();
        const CudaMoeBucket::Key k{
            lr.experts_gate_up.desc.dtype,
            has_up ? lr.experts_up.desc.dtype : DType::F32,
            lr.experts_down.desc.dtype,
            lr.experts_gate_up.desc.shape[1], lr.experts_gate_up.desc.shape[2],
            has_up ? lr.experts_up.desc.shape[1] : 0, has_up ? lr.experts_up.desc.shape[2] : 0,
            lr.experts_down.desc.shape[1], lr.experts_down.desc.shape[2],
            lr.expert_store ? lr.expert_store->expert_bytes(0) : size_t{0},
            lr.expert_store ? lr.expert_store->expert_bytes(1) : size_t{0},
            lr.expert_store ? lr.expert_store->expert_bytes(2) : size_t{0},
            E, !lr.router_scale.bytes().empty()
        };
        auto found = std::ranges::find(buckets, k, &CudaMoeBucket::key);
        if (found == buckets.end()) {
            buckets.push_back({k, {}, 0, {}});
            found = buckets.end() - 1;
        }
        found->raw_layers.push_back(static_cast<size_t>(i));
        found->total_slots += res;
    }
    return buckets;
}

namespace {

size_t checked_host_mul(size_t count, size_t bytes) {
    if (bytes && count > std::numeric_limits<size_t>::max() / bytes)
        throw std::overflow_error("CUDA host byte count overflow");
    return count * bytes;
}

size_t remaining_host_bytes(size_t available, size_t used) {
    return available - std::min(available, used);
}

}  // namespace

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
    bool tq3_compatible = !mla;
    size_t kv_page_bytes = 0, session_bytes = 0, recurrent_bytes = 0;
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const size_t max_pages = 1 + (d.max_seq_len - 1) / kKvPageTokens;
    std::vector<std::pair<int, int>> kv_layer_geom;
    std::vector<MoeLayerCost> costs(raw.layers.size());
    const LoopSpec loop_spec = LoopSpec::parse(raw.cfg.loop_spec);
    std::vector<LoopLayerDesc> loop_descs;
    std::vector<size_t> dense_to_raw, gdn_to_raw, qsa_to_raw;
    if (loop_spec.active()) loop_descs.reserve(raw.layers.size());
    int expert_layers = 0;
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& layer = raw.layers[i];
        if (layer.kind == 0 && layer.kv_source_layer < 0) {
            const int heads = layer.kv_heads > 0 ? layer.kv_heads : d.num_key_value_heads;
            const int dim = mla ? d.mla.latent_width() : layer.head_dim > 0 ? layer.head_dim : d.head_dim;
            q8_compatible &= dim % 32 == 0;
            tq3_compatible &= (dim == 64 || dim == 128 || dim == 256 || dim == 512);
            if (kv_key_dtype(dtype) == DType::Q8_0 && dim % 32)
                throw std::invalid_argument("Q8_0 KV requires an aligned head dimension or MLA latent width");
            kv_layer_geom.emplace_back(heads, dim);
            kv_page_bytes += fit_offload::kv_page_bytes(dtype, kKvPageTokens, heads, dim, mla);
            session_bytes += align(max_pages * sizeof(uint8_t*));
            if (layer.dsa.head_dim > 0 && !layer.dsa.shared && !layer.dsa.wq_b.bytes().empty()) {
                session_bytes += align(static_cast<size_t>(d.max_seq_len) * layer.dsa.head_dim * sizeof(float));
            }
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
            if (layer.qwen4.ple.enabled && q4.ple_conv_kernel > 1) {
                const size_t hist = static_cast<size_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
                const size_t ple_bytes = align(hist * static_cast<size_t>(q4.residual_streams) * d.hidden_size * sizeof(float));
                session_bytes += ple_bytes;
                recurrent_bytes += ple_bytes;
            }
            if (layer.kind == 0 && !layer.qwen4.indexer.k_proj.bytes().empty() && q4.qsa_block_tokens > 0) {
                const size_t max_pools = static_cast<size_t>((d.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens);
                const size_t idx_dim = static_cast<size_t>(q4.indexer_key_length);
                const size_t full_pool_bytes = align(max_pools * idx_dim * sizeof(float));
                const bool elastic_pooled = full_pool_bytes > (size_t{2} << 20) &&
                    VmmElasticKv::is_supported(ctx.info().device_id);
                session_bytes += (elastic_pooled ? (size_t{2} << 20) : full_pool_bytes) +
                                 align(static_cast<size_t>(q4.qsa_block_tokens) * idx_dim * sizeof(float));
            }
        }
        if (raw.cfg.deepseek_v4.enabled()) {
            const auto& v4 = raw.cfg.deepseek_v4;
            const int max_s = d.max_seq_len;
            const int hd = d.head_dim;
            session_bytes += align(static_cast<size_t>(max_s) * hd * sizeof(float));
            if (layer.dsv4.attn_kind == 1 || layer.dsv4.attn_kind == 2) {
                const int r = std::max(1, layer.dsv4.compress_rate);
                const size_t max_w = static_cast<size_t>((max_s + r - 1) / r);
                const bool is_csa = layer.dsv4.attn_kind == 2;
                const int raw_d = is_csa ? 2 * hd : hd;
                session_bytes += align(max_w * hd * sizeof(float)) +
                                 2 * align(static_cast<size_t>(r) * raw_d * sizeof(float));
                if (is_csa) {
                    const int id = v4.index_head_dim;
                    session_bytes += 2 * align(static_cast<size_t>(r) * hd * sizeof(float)) +
                                     align(max_w * id * sizeof(float)) +
                                     2 * align(static_cast<size_t>(r) * (2 * id) * sizeof(float)) +
                                     2 * align(static_cast<size_t>(r) * id * sizeof(float));
                }
            }
        }
        if (loop_spec.active()) {
            LoopLayerDesc ld;
            if (layer.kind == 0) {
                ld.has_kv = true;
                ld.dense_index = dense_to_raw.size();
                dense_to_raw.push_back(i);
                ld.kv_source_layer = layer.kv_source_layer;
                ld.has_shared_kv = layer.kv_source_layer >= 0;
            } else if (layer.kind == 1) {
                ld.has_gdn = true;
                ld.gdn_index = gdn_to_raw.size();
                gdn_to_raw.push_back(i);
            }
            if (raw.cfg.qwen4exp.enabled() && layer.kind == 0 && !layer.qwen4.indexer.q_proj.bytes().empty()) {
                ld.has_qsa = true;
                ld.qsa_index = qsa_to_raw.size();
                qsa_to_raw.push_back(i);
            }
            ld.has_moe = !layer.router_w.bytes().empty();
            loop_descs.push_back(ld);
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
    if (loop_spec.active()) {
        const LoopPlan loop_plan = LoopPlan::build(loop_spec, loop_descs);
        const size_t base_kv = kv_layer_geom.size();
        const size_t base_gdn = gdn_to_raw.size();
        const size_t base_qsa = qsa_to_raw.size();
        for (size_t s = base_kv; s < loop_plan.kv_slot_to_dense.size(); ++s) {
            const auto& layer = raw.layers[dense_to_raw[loop_plan.kv_slot_to_dense[s]]];
            const int heads = layer.kv_heads > 0 ? layer.kv_heads : d.num_key_value_heads;
            const int dim = mla ? d.mla.latent_width() : layer.head_dim > 0 ? layer.head_dim : d.head_dim;
            kv_layer_geom.emplace_back(heads, dim);
            kv_page_bytes += fit_offload::kv_page_bytes(dtype, kKvPageTokens, heads, dim, mla);
            session_bytes += align(max_pages * sizeof(uint8_t*));
            if (layer.dsa.head_dim > 0 && !layer.dsa.shared && !layer.dsa.wq_b.bytes().empty()) {
                session_bytes += align(static_cast<size_t>(d.max_seq_len) * layer.dsa.head_dim * sizeof(float));
            }
        }
        const auto& g = raw.cfg.gdn;
        for (size_t s = base_gdn; s < loop_plan.gdn_slot_to_gdn.size(); ++s) {
            const auto& layer = raw.layers[gdn_to_raw[loop_plan.gdn_slot_to_gdn[s]]];
            const auto bytes = align(layer.conv_w.desc.shape[0] * 3 * sizeof(float)) +
                align(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim *
                      dtype_type_size(settings.gdn_state_dtype));
            session_bytes += bytes;
            recurrent_bytes += bytes;
        }
        if (raw.cfg.qwen4exp.enabled() && raw.cfg.qwen4exp.qsa_block_tokens > 0) {
            const auto& q4 = raw.cfg.qwen4exp;
            const size_t max_pools = static_cast<size_t>((d.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens);
            const size_t idx_dim = static_cast<size_t>(q4.indexer_key_length);
            const size_t full_pool_bytes = align(max_pools * idx_dim * sizeof(float));
            const bool elastic_pooled = full_pool_bytes > (size_t{2} << 20) &&
                VmmElasticKv::is_supported(ctx.info().device_id);
            const size_t per_qsa_bytes = (elastic_pooled ? (size_t{2} << 20) : full_pool_bytes) +
                align(static_cast<size_t>(q4.qsa_block_tokens) * idx_dim * sizeof(float)) +
                align(4 * sizeof(int32_t));
            for (size_t s = base_qsa; s < loop_plan.qsa_slot_to_qsa.size(); ++s) {
                session_bytes += per_qsa_bytes;
            }
        }
    }
    const size_t trunk_cost_count = std::min<size_t>(costs.size(), static_cast<size_t>(raw.cfg.num_layers));
    int experts_per_layer = 0;
    const auto moe_layer_ids = uniform_moe_layers(
        std::span<const MoeLayerCost>(costs.data(), trunk_cost_count), &experts_per_layer);
    const bool uniform_moe = !moe_layer_ids.empty() &&
        static_cast<int>(moe_layer_ids.size()) == std::count_if(
            costs.begin(), costs.begin() + static_cast<std::ptrdiff_t>(trunk_cost_count),
            [](const MoeLayerCost& cost) { return cost.experts > 0; });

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

    // A valid heat prior ranks experts even for static placements. The upload
    // then allocates a local slot map, independent of dynamic cache ownership.
    if (heat_from_fprof)
        for (size_t i = 0; i < costs.size(); ++i)
            if (!heat[i].ranked_experts.empty()) costs[i].mapped_slots = true;

    if (active_tokens <= 0) active_tokens = d.max_seq_len;
    active_tokens = std::min(active_tokens, d.max_seq_len);
    const auto desired_pages = static_cast<size_t>(1 + (active_tokens - 1) / kKvPageTokens);
    auto bytes_for = [&](size_t page) { return fit_offload::kv_commitment(page, requested_kv_bytes, desired_pages); };
    // Planned working-context KV footprint for auto-precision selection:
    // lazy initial KV allocation may commit only a few pages at load time, while
    // the session intends to grow up to max_pages (capped by explicit kv_vram_budget).
    auto working_kv_for = [&](size_t page) {
        if (!page) return size_t{0};
        size_t pages = std::max(desired_pages, max_pages);
        if (requested_kv_bytes > 0) {
            const size_t cap_pages = requested_kv_bytes / page;
            if (cap_pages == 0) return size_t{0};
            pages = std::min(pages, cap_pages);
        }
        return checked_host_mul(pages, page);
    };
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
    // Recurrent GDN/PLE state bytes are already charged in `session_bytes`.
    const auto growth = memory.nvml_free && !profile_capped ? 0 : fit_offload::kRuntimeHeadroom;
    auto runtime_reserve = fit ? growth : 0;
    auto available = effective - std::min(effective, runtime_reserve);
    const char* disable_vmm_env = std::getenv("FUSIONRT_DISABLE_VMM_MOE");
    const bool vmm_supported = (!disable_vmm_env || disable_vmm_env[0] != '1') &&
        VmmElasticKv::is_supported(ctx.info().device_id);
    // headroom already intersects DXGI and NVML. Capture and lazy runtime
    // growth have their own budget below, including for speculative graphs.
    if (expert_layers > 0 && raw.cfg.moe.global_arena && raw.cfg.moe.vram_reserve_mib > 0) {
        const size_t reserve = cuda_moe_arena_reserve(available, raw.cfg.moe.vram_reserve_mib);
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
    const bool dense_tight_tok_emb = owns_arena && expert_layers == 0 &&
        !raw.lm_head_w.bytes().empty() && !raw.tok_embeddings.hadamard_signs &&
        !raw.tok_embeddings.desc.hadamard_block && tok_emb_bytes >= (size_t{64} << 20) &&
        cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, false, nullptr, {}, false) +
            (size_t{768} << 20) > available;
    const bool can_offload_tok_emb = dense_tight_tok_emb || (owns_arena && !raw.lm_head_w.bytes().empty() &&
        !raw.tok_embeddings.hadamard_signs && !raw.tok_embeddings.desc.hadamard_block &&
        expert_layers > 0 && all_expert_bytes > available / 2 &&
        tok_emb_bytes >= (size_t{64} << 20));
    // The PLE executor already receives the host token IDs on all its trunk
    // and draft entry points. Reuse its staging slot instead of pinning a table.
    const bool gather_tok_emb = can_offload_tok_emb && raw.cfg.qwen4exp.has_ple() &&
        raw.tok_embeddings.is_file_backed();
    const bool offload_tok_emb = gather_tok_emb || (can_offload_tok_emb &&
        tok_emb_bytes <= pinned_headroom - std::min(pinned_headroom, cache_pins) &&
        fit_offload::add(query_host_available_memory_bytes(), reclaimable_raw_heap) >=
            fit_offload::add(tok_emb_bytes, size_t{4} << 30));
    if (offload_tok_emb)
        std::clog << (expert_layers > 0 ? "MoE" : "Dense") << " tok_embeddings "
                  << (gather_tok_emb ? "mmap row upload" : "mapped-host offload")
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
    const auto page_bytes_for = [&](DType dt) {
        size_t sum = 0;
        for (const auto& [heads, dim] : kv_layer_geom)
            sum += fit_offload::kv_page_bytes(dt, kKvPageTokens, heads, dim, mla);
        return sum;
    };
    const bool prefer_nvfp4_kv = ctx.info().sm_major >= 12;
    std::vector<DType> auto_kv_dtypes{dtype};
    if (!requested_dtype && !kv_layer_geom.empty()) {
        auto add_dt = [&](DType dt) {
            if (std::find(auto_kv_dtypes.begin(), auto_kv_dtypes.end(), dt) == auto_kv_dtypes.end())
                auto_kv_dtypes.push_back(dt);
        };
        if (q8_compatible) add_dt(DType::Q8_0);
        if (!mla && q8_compatible) {
            add_dt(DType::K8V4);
            add_dt(DType::NVFP4);
            add_dt(DType::K4V4);
            if (tq3_compatible) add_dt(DType::TQ3);
        }
    }
    auto select_kv_dtype = [&](DType dt) {
        dtype = dt;
        kv_page_bytes = page_bytes_for(dt);
        kv_bytes = bytes_for(kv_page_bytes);
    };
    if (fit) {
        int copy_engines = 0;
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&copy_engines, cudaDevAttrAsyncEngineCount, ctx.info().device_id));
        const auto shared = all_fixed - std::accumulate(trunk_bytes.begin(), trunk_bytes.end(), size_t{0});
        fit_offload::Budget budget{available, arena_remaining, fit_offload::add(shared, explicit_expert_bytes),
                                   session_bytes, kv_bytes, owns_arena};
        *fit = fit_offload::plan(budget, trunk_bytes, copy_engines > 0);
        // Unified end-to-end auto KV selection across all compatible KV dtypes:
        // minimizes predicted decode step latency (KV scan + PCIe trunk streaming)
        // while preserving quality when VRAM is unconstrained.
        if (!requested_dtype && auto_kv_dtypes.size() > 1) {
            std::vector<UnifiedKvCandidate> cands;
            std::vector<fit_offload::Plan> plans;
            cands.reserve(auto_kv_dtypes.size());
            plans.reserve(auto_kv_dtypes.size());
            for (const DType dt : auto_kv_dtypes) {
                const size_t pb = page_bytes_for(dt);
                const size_t kb = bytes_for(pb);
                if (pb && !kb) continue;
                const size_t wkb = working_kv_for(pb);
                auto b = budget;
                b.kv_bytes = kb;
                const auto p = fit_offload::plan(b, trunk_bytes, copy_engines > 0);
                UnifiedKvCandidate c{};
                c.dtype = dt;
                c.kv_bytes = expert_layers ? kb : wkb;
                c.kv_page_bytes = pb;
                c.fits = p.fits;
                c.reaches_desired_pages = !pb || (kb / pb >= desired_pages);
                c.resident_layers = p.resident_layers;
                c.total_layers = trunk_bytes.size();
                c.resident_weight_bytes = p.resident_weights;
                c.offloaded_trunk_bytes = all_fixed > p.resident_weights ? (all_fixed - p.resident_weights) : 0;
                if (!expert_layers && p.fits && wkb > kb) {
                    const size_t free_after_commit = available > p.device_bytes
                        ? (available - p.device_bytes) : 0;
                    const size_t kv_vram_cap = fit_offload::add(kb, free_after_commit);
                    c.host_spill_kv_bytes = wkb > kv_vram_cap ? (wkb - kv_vram_cap) : 0;
                }
                c.has_double_buffer = p.slots[1] != 0;
                cands.push_back(c);
                plans.push_back(p);
            }
            if (!cands.empty()) {
                const size_t best_idx = select_unified_kv_candidate(cands, ctx.cost_hardware(), 0.5, prefer_nvfp4_kv);
                if (plans[best_idx].fits || plans[best_idx].minimum_device_bytes < fit->minimum_device_bytes) {
                    *fit = plans[best_idx];
                    select_kv_dtype(cands[best_idx].dtype);
                }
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
                if (!full(eager) && !requested_dtype) {
                    for (const DType dt : auto_kv_dtypes) {
                        const size_t pb = page_bytes_for(dt);
                        const size_t kb = bytes_for(pb);
                        if (!kb || kb >= kv_bytes) continue;
                        eager_budget.kv_bytes = kb;
                        auto trial = fit_offload::plan(eager_budget, trunk_bytes, copy_engines > 0);
                        if (full(trial)) {
                            eager = trial;
                            select_kv_dtype(dt);
                            break;
                        }
                    }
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
    if (!fit && !requested_dtype && (!expert_layers || override_count >= 0) && auto_kv_dtypes.size() > 1) {
        std::vector<UnifiedKvCandidate> cands;
        cands.reserve(auto_kv_dtypes.size());
        const size_t kv_vram_cap = available > fixed_budget ? (available - fixed_budget) : 0;
        for (const DType dt : auto_kv_dtypes) {
            const size_t pb = page_bytes_for(dt);
            const size_t kb = bytes_for(pb);
            if (pb && !kb) continue;
            const size_t wkb = working_kv_for(pb);
            UnifiedKvCandidate c{};
            c.dtype = dt;
            c.kv_bytes = wkb;
            c.kv_page_bytes = pb;
            c.fits = fits(kb);
            c.reaches_desired_pages = !pb || (kb / pb >= desired_pages);
            c.resident_weight_bytes = fit_offload::add(all_fixed, explicit_expert_bytes);
            c.host_spill_kv_bytes = (c.fits && wkb > kv_vram_cap) ? (wkb - kv_vram_cap) : 0;
            cands.push_back(c);
        }
        if (!cands.empty()) {
            const size_t best_idx = select_unified_kv_candidate(cands, ctx.cost_hardware(), 0.5, prefer_nvfp4_kv);
            if (cands[best_idx].fits) select_kv_dtype(cands[best_idx].dtype);
        }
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
    if (heat.empty()) heat = load_moe_heat(costs, raw.cfg.moe);
    const bool balanced = raw.cfg.moe.route_profile.empty() && !heat_from_fprof;
    // Reserve capture separately from the WDDM cushion: the live guard needs
    // that cushion to remain even after lazy runtime allocations and KV growth.
    // The mapped cross-layer arena also replays split graphs for ordinary
    // single-token decode. Do not give their working space to expert slots
    // before the first request can sample the live WDDM budget.
    const bool graph_capable = !raw.cfg.qwen4exp.enabled() || settings.speculative_graph ||
        (arena_cross_layer && settings.mapped_expert_source && owns_arena && vmm_supported);
    const size_t graph_target = graph_capable && expert_layers && ctx.device_profile().recommend_cuda_graph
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
        if (owns_arena && (!fit || !fit->window_bytes) && !requested_dtype && auto_kv_dtypes.size() > 1 && kv_page_bytes) {
            const int total_experts = std::accumulate(costs.begin(), costs.end(), 0,
                [](int n, const MoeLayerCost& l) { return n + l.experts; });
            std::vector<UnifiedKvCandidate> cands;
            std::vector<MoePlacement> placements;
            cands.reserve(auto_kv_dtypes.size());
            placements.reserve(auto_kv_dtypes.size());
            for (const DType dt : auto_kv_dtypes) {
                const size_t pb = page_bytes_for(dt);
                const size_t kb = bytes_for(pb);
                if (pb && !kb) continue;
                const size_t wkb = working_kv_for(pb);
                const auto b = budget_for(kb);
                // Elastic VMM trades MoE L1 expert slots for growing KV at working context.
                // Evaluate steady-state latency at 50% of max_seq while retaining load-time `mp`.
                const size_t active_wkb = std::max(kb, wkb / 2);
                const auto bw = budget_for(active_wkb);
                UnifiedKvCandidate c{};
                c.dtype = dt;
                c.kv_bytes = wkb;
                c.kv_page_bytes = pb;
                c.fits = b.fits;
                c.reaches_desired_pages = !pb || (kb / pb >= desired_pages);
                c.resident_weight_bytes = fixed;
                c.moe_total_experts = total_experts;
                MoePlacement mp{};
                if (b.fits) {
                    mp = select_moe_placement(costs, std::min(b.expert_bytes, arena_limit),
                                              ctx.cost_hardware(), dispatch_us, heat, balanced);
                    if (bw.fits) {
                        const auto mw = (active_wkb == kb)
                            ? mp
                            : select_moe_placement(costs, std::min(bw.expert_bytes, arena_limit),
                                                   ctx.cost_hardware(), dispatch_us, heat, balanced);
                        c.moe_step_us = mw.candidate_us[mw.choice];
                        c.moe_resident_experts = std::accumulate(mw.gpu_experts.begin(), mw.gpu_experts.end(), 0);
                    } else {
                        c.moe_step_us = mp.candidate_us[mp.choice];
                        c.moe_resident_experts = std::accumulate(mp.gpu_experts.begin(), mp.gpu_experts.end(), 0);
                        const size_t cap = available > fixed_budget ? (available - fixed_budget) : 0;
                        c.host_spill_kv_bytes = wkb > cap ? (wkb - cap) : 0;
                    }
                }
                cands.push_back(c);
                placements.push_back(std::move(mp));
            }
            if (!cands.empty()) {
                const size_t best_idx = select_unified_kv_candidate(cands, ctx.cost_hardware(), 0.5, prefer_nvfp4_kv);
                if (cands[best_idx].fits) {
                    select_kv_dtype(cands[best_idx].dtype);
                    choice = std::move(placements[best_idx]);
                }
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
        const size_t row_bytes = row_nbytes(raw.cfg.qwen4exp.ple_table_dtype, raw.cfg.qwen4exp.ple_head_dim);
        tier3_ssd_bytes = static_cast<size_t>(raw.cfg.qwen4exp.ple_table_rows) * row_bytes;
        tier3_ram_lru_bytes = std::min<size_t>(raw.cfg.qwen4exp.ngram_ram_budget_bytes, tier3_ssd_bytes);
    } else if (!raw.cfg.qwen4exp.ngram_table_path.empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(
            std::filesystem::path(std::u8string(raw.cfg.qwen4exp.ngram_table_path.begin(),
                                                raw.cfg.qwen4exp.ngram_table_path.end())), ec);
        if (!ec && sz > 0) {
            tier3_ssd_bytes = static_cast<size_t>(sz);
            tier3_ram_lru_bytes = std::min<size_t>(raw.cfg.qwen4exp.ngram_ram_budget_bytes, tier3_ssd_bytes);
        }
    }
    const auto& dev_profile = ctx.device_profile();
    CudaPlacementCommitment host_commit{};
    size_t elastic_kv_floor_bytes = 0;
    detail::ElasticLoan loan;
    int elastic_vmm_min_slots = 0;
    const auto make_report = [&](size_t expert_bytes, int expert_count, int resident_experts) {
        const auto state_bytes = fit_offload::add(kv_bytes, fit_offload::add(budget.graph_bytes, budget.graph_growth_bytes));
        const auto weight_bytes = fit_offload::add(owns_arena ? expert_bytes : 0, native_panel_bytes);
        const auto committed = fit_offload::add(weight_bytes, loan.rounding) - loan.bytes;
        const auto required_bytes = fit_offload::add(overhead, fit_offload::add(state_bytes, committed));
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
    // Size the shared pool only after choosing precision, weights and native
    // panels. Extra slots must never force a lower KV format or displace experts.
    const auto pool_budget = [&](CudaPlacementReport& report) {
        if (slots <= 1 || requested_kv_bytes || settings.commitment_tokens || !kv_page_bytes ||
            report.host_streamed_weight_bytes || report.gpu_resident_experts != report.total_experts ||
            loan.bytes) return kv_bytes;
        auto spare = report.device_budget_bytes - std::min(report.device_budget_bytes, report.required_device_bytes);
        const auto reserve = [&](size_t needed, size_t charged) {
            if (needed > charged) spare -= std::min(spare, needed - charged);
        };
        reserve(memory.graph_reserve(), budget.graph_bytes);
        reserve(fit_offload::kRuntimeHeadroom, runtime_reserve + budget.graph_growth_bytes);
        reserve(checked_host_mul(slots, static_cast<size_t>(raw.cfg.vocab_size) * sizeof(float)), 0);
        const auto extra = fit_offload::extra_slot_kv_bytes(kv_page_bytes, kv_bytes, slots, spare);
        report.required_device_bytes += extra;
        std::clog << "KV pool per_sequence_bytes=" << kv_bytes << " pool_budget_bytes=" << kv_bytes + extra
                  << " slots=" << slots << '\n';
        return kv_bytes + extra;
    };
    const auto apply_host_budget = [&](size_t cpu_weight_bytes, bool readonly_mapped = false,
                                       size_t expert_pins = 0) {
        if (!settings.adaptive_host_budget) return;
        const size_t total = query_host_total_memory_bytes();
        const size_t available = fit_offload::add(query_host_available_memory_bytes(), reclaimable_raw_heap);
        const size_t emb_host = offload_tok_emb && !gather_tok_emb ? tok_emb_bytes : 0;
        if (readonly_mapped)
            expert_pins = checked_host_mul(CudaExpertCache::slot_count, CudaExpertCache::slot_bytes);
        const auto pins = cuda_pinned_host_usage();
        const size_t pending_pins = fit_offload::add(expert_pins, emb_host);
        const size_t pin_spare = remaining_host_bytes(remaining_host_bytes(pins.limit_bytes, pins.reserved_bytes),
                                                      pending_pins);
        const size_t resident = fit_offload::add(fit_offload::add(cpu_weight_bytes, emb_host),
            fit_offload::add(tier3_ram_lru_bytes, readonly_mapped ? expert_pins : 0));
        const size_t reserve = checked_host_mul(static_cast<size_t>(std::max(0, raw.cfg.moe.ram_reserve_mib)),
                                                size_t{1} << 20);
        const size_t max_kv_bytes = kv_page_bytes > 0 ? checked_host_mul(max_pages, kv_page_bytes) : 0;
        const auto host = plan_workload_host_cache_budget(
            available, total, resident, reserve, pin_spare, readonly_mapped, recurrent_bytes, max_kv_bytes);
        host_kv_budget = host.kv_bytes;
        host_checkpoint_budget = host.checkpoint_bytes;
        host_commit.host_kv_bytes = host.kv_bytes;
        host_commit.host_checkpoint_bytes = CudaPlacementCommitment::CheckpointBytes{
            host.checkpoint_bytes, host.pageable_spare};
        host_commit.host_pinned_bytes = host.pinned_bytes;
        std::clog << "Host cache budget host_kv_bytes=" << host.kv_bytes
                  << " host_checkpoint_bytes=" << host.checkpoint_bytes
                  << " checkpoint_pageable_spare=" << host.pageable_spare
                  << " pinned_limit_bytes=" << host.pinned_bytes
                  << " cpu_weight_bytes=" << cpu_weight_bytes << '\n';
    };
    if (!expert_layers) {
        consider_native_panels(budget.expert_bytes);
        ctx.attach_moe_window(make_cuda_moe_window(ctx, {}));
        apply_host_budget(all_fixed - fixed);
        auto report = make_report(0, 0, 0);
        return {{pool_budget(report), 0, host_commit.host_kv_bytes, host_commit.host_checkpoint_bytes,
                 host_commit.host_pinned_bytes}, std::move(report)};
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
    const bool encoded_experts = std::ranges::any_of(raw.layers, [](const auto& l) { return bool(l.expert_store); });
    const bool mapped_experts = (live_expert_budget || encoded_experts) &&
        std::ranges::all_of(raw.layers, [](const auto& layer) {
            return layer.router_w.bytes().empty() ||
                layer.expert_store ||
                ExpertStore::supports_mapped(layer.experts_gate_up, layer.experts_up, layer.experts_down);
        });
    // A tentative loan can grow the placement. Validate the physical buckets
    // after heat redistribution: a fully resident layer has no host fallback.
    const size_t ordinary_budget = expert_budget;
    size_t granularity = 0;
    if (owns_arena && override_count < 0 && arena_cross_layer && settings.mapped_expert_source &&
        mapped_experts && (!fit || !fit->window_bytes) && vmm_supported && ctx.device_profile().elastic_vram &&
        kv_page_bytes && all_expert_bytes > expert_budget) {
        granularity = VmmElasticKv::allocation_granularity(ctx.info().device_id);
        size_t full = mtp_pin_bytes, rounding = 0;
        for (const int li : moe_layer_ids) {
            const auto& cost = costs[static_cast<size_t>(li)];
            full = fit_offload::add(full, cost.gpu_bytes(cost.experts));
        }
        // Price every possible bucket once when establishing the search limit.
        const std::vector<int> one_per_layer(trunk_cost_count, 1);
        for (const auto& b : cuda_moe_buckets(raw, one_per_layer))
            for (const auto plane : costs[b.raw_layers.front()].expert_tensor_bytes)
                if (granularity) rounding += granularity - std::gcd(plane, granularity);
        const size_t share = granularity ? detail::elastic_kv_loan(kv_bytes, kv_page_bytes, rounding,
                                                                   expert_budget, full) : 0;
        if (share) {
            const auto base_choice = plan_experts(expert_budget);
            auto loan_choice = plan_experts(expert_budget + share);
            const auto trunk_slots = [&](const auto& plan) {
                int count = 0;
                for (const int li : moe_layer_ids)
                    count += plan.gpu_experts[static_cast<size_t>(li)];
                return count;
            };
            const int base = trunk_slots(base_choice), proposed = trunk_slots(loan_choice);
            if (base >= static_cast<int>(moe_layer_ids.size()) && proposed > base &&
                proposed < static_cast<int>(moe_layer_ids.size()) * experts_per_layer) {
                expert_budget += share;
                choice = std::move(loan_choice);
            }
        }
    }
    std::shared_ptr<GlobalExpertArena> fprof_prior_arena;
    const auto place_layers = [&] {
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
                    // The planner already ranked experts within each layer using this profile.
                    // Only replace its byte-aware distribution if the global ranking fits.
                    if (!apply_moe_heat_counts(costs, expert_budget, moe_layer_ids, counts, raw.cfg.gpu_experts))
                        std::clog << "MoE global heat redistribution skipped, keeping budgeted layer counts\n";
                    fprof_prior_arena = std::move(loaded_prior);
                }
            }
        }
    };
    if (override_count < 0) {
        place_layers();
        if (expert_budget > ordinary_budget) {
            size_t charge = 0;
            for (size_t i = 0; i < costs.size(); ++i)
                charge = fit_offload::add(charge, costs[i].gpu_bytes(raw.cfg.gpu_experts[i]));
            std::vector<detail::ElasticLoanPool> pools;
            for (const auto& b : cuda_moe_buckets(raw, raw.cfg.gpu_experts))
                pools.push_back({costs[b.raw_layers.front()].expert_tensor_bytes, b.total_slots,
                                 static_cast<int>(b.raw_layers.size())});
            const auto window = detail::elastic_kv_window_pages(kv_page_bytes) * kv_page_bytes;
            loan = detail::plan_elastic_loan(pools, granularity, charge, ordinary_budget, kv_bytes - window);
            if (loan.bytes) {
                expert_budget = charge;  // do not spend unused loan room on fixed native panels
                elastic_kv_floor_bytes = kv_bytes - loan.bytes;
                elastic_vmm_min_slots = std::accumulate(loan.minimum.begin(), loan.minimum.end(), 0);
                std::clog << "MoE VMM elastic KV share: share_bytes=" << loan.bytes
                          << " kv_floor_bytes=" << elastic_kv_floor_bytes
                          << " min_l1_slots=" << elastic_vmm_min_slots
                          << " vmm_rounding_bytes=" << loan.rounding << '\n';
            } else {
                expert_budget = ordinary_budget;
                choice = {};
                fprof_prior_arena.reset();
                place_layers();
                std::clog << "MoE VMM loan unavailable after placement; using unborrowed budget\n";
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
        expert_gpu = fit_offload::add(expert_gpu, c.gpu_bytes(n));
        const size_t unit = std::accumulate(c.expert_tensor_bytes.begin(), c.expert_tensor_bytes.end(),
                                           size_t{0}, fit_offload::add);
        expert_cpu = fit_offload::add(expert_cpu, checked_host_mul(static_cast<size_t>(c.experts - n), unit));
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
    if (encoded_experts && !mapped_experts)
        throw std::runtime_error("A composite expert checkpoint needs immutable backing for all routed layers");
    int trunk_experts_gpu = 0;
    for (const int li : moe_layer_ids) trunk_experts_gpu += raw.cfg.gpu_experts[static_cast<size_t>(li)];
    const int trunk_experts_total = static_cast<int>(moe_layer_ids.size()) * experts_per_layer;
    std::shared_ptr<GlobalExpertArena> built_arena;
    if (raw.cfg.moe.global_arena && expert_layers > 0 && !uniform_moe)
        std::clog << "MoE global arena skipped: layers do not share one expert count\n";
    // Only uniform, partially offloaded MoE can use the shared resident ID map.
    if (raw.cfg.moe.global_arena && uniform_moe && experts_per_layer > 0 && trunk_experts_gpu > 0 &&
        trunk_experts_gpu < trunk_experts_total) {
        built_arena = build_placement_arena(raw.cfg.moe, costs, heat, moe_layer_ids, experts_per_layer,
            raw.cfg.gpu_experts, trunk_experts_gpu, choice.ranked_experts, fprof_prior_arena.get(), persist_heat_profile,
            override_count < 0 && raw.cfg.moe.pin_l2_gib != 0 &&
                !(mapped_experts && (arena_cross_layer || encoded_experts)), reclaimable_raw_heap,
            offload_tok_emb && !gather_tok_emb ? tok_emb_bytes : 0, report);
    }
    // Failure to seed the global heat table may fall back to per-bucket
    // rankings. It cannot turn a committed VMM loan into fixed allocations.
    const bool readonly_cache = encoded_experts ||
        (mapped_experts && arena_cross_layer && (built_arena || loan.bytes));
    // A short context may have no KV loan. The process budget can still
    // shrink independently of draft attachment or graph capture.
    // Keep the exact same initial expert count and KV commitment.
    if (!elastic_vmm_min_slots && memory.uses_wddm &&
        override_count < 0 && ctx.device_profile().elastic_vram &&
        owns_arena && arena_cross_layer && built_arena && readonly_cache && vmm_supported &&
        !moe_prefetch_allowed(ctx, moe_prefetch_mode(), readonly_cache) &&
        trunk_experts_gpu > static_cast<int>(moe_layer_ids.size())) {
        elastic_vmm_min_slots = trunk_experts_gpu;
        elastic_kv_floor_bytes = kv_bytes;
    }
    const size_t host_experts = readonly_cache ? 0 : std::max(expert_cpu,
        fit_offload::add(report.l2_pinned_bytes, report.l2_pageable_bytes));
    apply_host_budget(fit_offload::add(all_fixed - fixed, host_experts), readonly_cache, report.l2_pinned_bytes);
    report.host_kv_budget_bytes = host_kv_budget;
    report.host_checkpoint_budget_bytes = host_checkpoint_budget;
    return {{pool_budget(report), budget.graph_bytes, host_commit.host_kv_bytes, host_commit.host_checkpoint_bytes,
             host_commit.host_pinned_bytes, kv_page_bytes, std::min(kv_bytes, checked_host_mul(max_pages, kv_page_bytes)),
             recurrent_bytes}, std::move(report), std::move(built_arena), offload_tok_emb,
             readonly_cache, gather_tok_emb, static_cast<bool>(fprof_prior_arena),
             readonly_cache ? elastic_vmm_min_slots : 0,
             readonly_cache ? elastic_kv_floor_bytes : 0,
             readonly_cache ? loan.bytes : 0, std::move(loan.minimum)};
}

}  // namespace fusionrt
#endif
