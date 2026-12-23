#include "expert_store.h"
#include "fusionrt/cost_model.h"
#include "vulkan_weights.h"
#include "vulkan_session.h"
#include "vulkan_spec_moe.h"
#include "../core/unified_cost_planner.h"
#include "fusionrt/vulkan_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace fusionrt {
using namespace model_io;

namespace {

VkDeviceSize ptq_plane_bytes(const VkContext& ctx, const Tensor& source) {
    if (source.dtype != DType::PTQ1_0 || source.ndim != 2 || source.shape[1] % 1024 != 0) return 0;
    const auto bytes = source.nbytes();
    const auto limit = ctx.info().max_storage_buffer_range;
    if (bytes < 8u * 1024u * 1024u || bytes > limit) return 0;
    const auto packed = bytes / 28u * 34u;
    return packed <= limit ? packed : 0;
}

Tensor upload_ptq_planes(VkContext& ctx, const HostTensor& source, VkDeviceSize bytes) {
    if (!ctx.try_reserve_scratch_memory(source.desc.nbytes() + ctx.info().min_storage_offset_align)) return {};
    auto restore = ctx.scratch_arena().scoped_rewind();
    const auto raw = ctx.upload(source, false);
    auto encoded = ctx.weight_arena().alloc_tensor({static_cast<int64_t>(bytes / sizeof(uint32_t))}, DType::I32);
    const auto blocks = static_cast<uint32_t>(source.desc.nbytes() / 28u);
    const auto groups = (blocks + 31u) / 32u;
    const auto x = std::min(groups, ctx.info().max_compute_groups_x);
    const VkBatchDispatch pack{"matmul/repack_ptq_planes.spv", x, (groups + x - 1) / x, 1,
                               {raw, encoded}, &blocks, sizeof(blocks)};
    ctx.dispatch_single(pack, false);
    return encoded;
}

bool shader_embedding(const Tensor& tensor, const VkContext& ctx) {
    const auto dtype = tensor.dtype;
    const auto range = ctx.info().max_storage_buffer_range & ~uint32_t{3};
    return tensor.nbytes() <= range && (dtype == DType::F32 || dtype == DType::F16 ||
           dtype == DType::BF16 || dtype_is_quantized(dtype));
}

bool fits_bf16_exactly(const HostTensor& tensor) {
    if (tensor.desc.dtype != DType::F32 || tensor.desc.ndim != 2 || tensor.desc.hadamard_block) return false;
    const auto bytes = tensor.payload();
    if (bytes.empty()) return false;
    for (size_t offset = 0; offset < bytes.size(); offset += sizeof(uint32_t)) {
        uint32_t bits;
        std::memcpy(&bits, bytes.data() + offset, sizeof(bits));
        if ((bits & 0xffffu) || (bits & 0x7fffffffu) >= 0x7f800000u) return false;
    }
    return true;
}

bool pack_vk_qkv(const model_io::LoadedAttentionWeights& l) {
    return !l.gated_q_attn && !l.full_qk_norm && !l.attn_norm.bytes().empty() &&
           !l.k_proj.bytes().empty() && !l.v_proj.bytes().empty() &&
           l.q_bias.bytes().empty() && l.k_bias.bytes().empty() && l.v_bias.bytes().empty() &&
           l.q_proj.desc.dtype == l.k_proj.desc.dtype && l.q_proj.desc.dtype == l.v_proj.desc.dtype &&
           same_weight_basis(l.q_proj, l.k_proj) && same_weight_basis(l.q_proj, l.v_proj);
}

DenseGQAConfig dense_config(const HybridModelConfig& cfg, const LoadedLayerRaw& l) {
    auto d = cfg.dense;
    d.gated_q_attn = l.gated_q_attn;
    d.qk_norm = !l.q_norm.bytes().empty() && !l.full_qk_norm;
    if (l.query_heads > 0) d.num_attention_heads = l.query_heads;
    if (l.kv_heads > 0) d.num_key_value_heads = l.kv_heads;
    if (l.head_dim > 0) d.head_dim = l.head_dim;
    if (l.rope_theta > 0.0f) d.rope_theta = l.rope_theta;
    if (l.no_rope) d.partial_rotary_factor = 0.0f;
    else if (l.rotary_dims > 0) d.partial_rotary_factor = static_cast<float>(l.rotary_dims) / d.head_dim;
    if (!l.down.bytes().empty() && l.down.desc.ndim == 2) d.intermediate_size = static_cast<int>(l.down.desc.shape[1]);
    return d;
}

VkDeviceSize aligned(VkDeviceSize bytes, VkDeviceSize alignment) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

DType mla_matrix_dtype(const HostTensor& source) {
    return source.desc.dtype == DType::F32 ? DType::F32 : DType::F16;
}

std::pair<VkDeviceSize, VkDeviceSize> vulkan_model_bytes(const VkContext& ctx, const LoadedModelRaw& raw,
                                                       DType kv_type, std::span<const int> resident, bool repack_ptq, int slots) {
    const auto align = ctx.info().min_storage_offset_align;
    VkDeviceSize bytes = 0, state = 0;
    auto add = [&](VkDeviceSize n) {
        if (n) bytes = aligned(bytes, align) + std::max<VkDeviceSize>(16, aligned(n, 4));
    };
    std::unordered_set<const void*> signs;
    const auto matrix = [&](const HostTensor& t, bool linear = false) {
        const auto packed = repack_ptq && linear ? ptq_plane_bytes(ctx, t.desc) : 0;
        add(packed ? packed : t.desc.nbytes());
        if (t.hadamard_signs && signs.insert(t.hadamard_signs.get()).second) add(t.hadamard_signs->size());
    };
    const auto f32 = [&](const HostTensor& t) { add(static_cast<VkDeviceSize>(t.desc.numel()) * sizeof(float)); };
    const auto state_tensor = [&](VkDeviceSize n) {
        const auto before = bytes;
        add(n);
        state += bytes - before;
    };

    const auto cache_tokens = [slots](int logical) { return VulkanSessionManager::storage_tokens(logical, slots); };
    if (slots) state_tensor(cache_tokens(raw.cfg.dense.max_seq_len) / VulkanSessionManager::page_tokens * sizeof(uint32_t));
    add(16);
    matrix(raw.tok_embeddings);
    matrix(raw.lm_head_w);
    f32(raw.final_norm_w);
    f32(raw.rope_factors);
    matrix(raw.gemma_inputs.token_embeddings);
    matrix(raw.gemma_inputs.projection);
    f32(raw.gemma_inputs.norm);
    if (!raw.mtp_projection.bytes().empty()) {
        matrix(raw.mtp_projection);
        matrix(raw.mtp_embedding);
        matrix(raw.mtp_head);
        for (const auto* t : {&raw.mtp_enorm, &raw.mtp_hnorm, &raw.mtp_head_norm}) f32(*t);
        state_tensor(static_cast<VkDeviceSize>(cache_tokens(raw.cfg.dense.max_seq_len)) * raw.cfg.dense.hidden_size * sizeof(float));
        state_tensor(static_cast<VkDeviceSize>(raw.cfg.dense.hidden_size) * sizeof(float));
    }
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& l = raw.layers[i];
        f32(l.attn_norm);
        f32(l.mlp_norm);
        for (const auto* t : {&l.o_proj, &l.gate_up, &l.gate, &l.up, &l.down}) matrix(*t, true);
        matrix(l.ple_gate);
        matrix(l.ple_projection);
        for (const auto* t : {&l.attn_post_norm, &l.ffn_post_norm, &l.ple_post_norm, &l.dense_post_norm, &l.routed_post_norm})
            f32(*t);
        if (!l.router_w.bytes().empty()) {
            for (const auto* t : {&l.router_w, &l.router_bias, &l.router_scale, &l.routed_norm,
                                 &l.expert_gate_scale, &l.expert_up_scale, &l.expert_down_scale})
                f32(*t);
            for (const auto* t : {&l.shared_gate_up, &l.shared_down, &l.shared_gate}) matrix(*t);
            const auto experts = l.router_w.desc.shape[0];
            if (resident[i] > 0) {
                const auto expert_bytes = [&](size_t idx, const HostTensor& tensor) -> size_t {
                    if (l.expert_store) return l.expert_store->expert_bytes(idx);
                    return tensor.desc.nbytes() / experts;
                };
                add(expert_bytes(0, l.experts_gate_up) * resident[i]);
                add(expert_bytes(1, l.experts_up) * resident[i]);
                add(expert_bytes(2, l.experts_down) * resident[i]);
                if (resident[i] < experts) add(experts * sizeof(int32_t));
            }
        }
        if (l.kind == 0) {
            const auto d = dense_config(raw.cfg, l);
            if (pack_vk_qkv(l)) {
                if (!l.qkv_proj.bytes().empty()) matrix(l.qkv_proj, true);
                else {
                    auto shape = l.q_proj.desc;
                    shape.shape[0] += l.k_proj.desc.shape[0] + l.v_proj.desc.shape[0];
                    const auto packed = repack_ptq ? ptq_plane_bytes(ctx, shape) : 0;
                    add(packed ? packed : l.q_proj.desc.nbytes() + l.k_proj.desc.nbytes() + l.v_proj.desc.nbytes());
                    if (l.q_proj.hadamard_signs && signs.insert(l.q_proj.hadamard_signs.get()).second)
                        add(l.q_proj.hadamard_signs->size());
                }
            } else {
                for (const auto* t : {&l.q_proj, &l.k_proj, &l.v_proj}) matrix(*t, d.mla.latent_rank == 0);
            }
            for (const auto* t : {&l.q_norm, &l.k_norm, &l.q_bias, &l.k_bias, &l.v_bias}) f32(*t);
            if (d.mla.latent_rank > 0) {
                for (const auto* t : {&l.mla_q_a, &l.mla_kv_a}) matrix(*t);
                f32(l.mla_q_a_norm);
                f32(l.mla_kv_a_norm);
                const auto& m = d.mla;
                const auto& k = l.mla_kv_b.bytes().empty() ? l.mla_k_b : l.mla_kv_b;
                const auto& v = l.mla_kv_b.bytes().empty() ? l.mla_v_b : l.mla_kv_b;
                const auto plane = [&](int width, const HostTensor& t) {
                    return d.num_attention_heads * aligned(static_cast<VkDeviceSize>(m.latent_rank) * width *
                        dtype_type_size(mla_matrix_dtype(t)), align);
                };
                add(plane(d.head_dim - m.rope_dims, k));
                add(plane(m.value_dim, v));
                state_tensor(static_cast<VkDeviceSize>(cache_tokens(d.max_seq_len)) * m.latent_width() * dtype_type_size(kv_type));
            } else if (l.kv_source_layer < 0) {
                const auto rows = static_cast<VkDeviceSize>(cache_tokens(d.max_seq_len)) * d.num_key_value_heads;
                state_tensor(rows * row_nbytes(kv_key_dtype(kv_type), d.head_dim));
                state_tensor(rows * row_nbytes(kv_value_dtype(kv_type), d.head_dim));
            }
        } else if (l.kind == 1) {
            const auto& g = raw.cfg.gdn;
            for (const auto* t : {&l.qkv_proj, &l.z_proj, &l.a_proj, &l.b_proj}) matrix(*t, true);
            for (const auto* t : {&l.conv_w, &l.conv_bias, &l.A_log, &l.dt_bias, &l.gdn_norm_w}) f32(*t);
            for (int copy = 0; copy < 2 + 2 * slots; ++copy) {
                state_tensor(static_cast<VkDeviceSize>(l.conv_w.desc.shape[0]) * std::max(1, g.conv_kernel_size - 1) * sizeof(float));
                state_tensor(static_cast<VkDeviceSize>(g.num_v_heads) * g.head_k_dim * g.head_v_dim * sizeof(float));
            }
        }
    }
    // The final state allocation need not end at the same alignment as the counted order.
    add(align);
    return {bytes - state, state};
}

std::vector<Tensor> upload_mla_matrix(VkContext& ctx, const HostTensor& fp, DType dtype) {
    const int heads = static_cast<int>(fp.desc.shape[0]);
    const auto matrix_bytes = static_cast<VkDeviceSize>(fp.desc.shape[1] * fp.desc.shape[2]) * dtype_type_size(dtype);
    const auto stride = aligned(matrix_bytes, ctx.info().min_storage_offset_align);
    const auto source = dtype == fp.desc.dtype ? fp : quantize_host_matrix(fp, dtype);
    HostTensor packed({static_cast<int64_t>(heads * stride)}, DType::U8);
    for (int head = 0; head < heads; ++head)
        std::memcpy(packed.data<uint8_t>() + head * stride, source.bytes().data() + head * matrix_bytes, matrix_bytes);
    const auto storage = ctx.upload(packed, true);
    std::vector<Tensor> views;
    views.reserve(heads);
    for (int head = 0; head < heads; ++head) {
        auto view = Tensor::make_contiguous({fp.desc.shape[1], fp.desc.shape[2]}, dtype, Backend::Vulkan);
        view.vk_buffer = storage.vk_buffer;
        view.vk_offset = storage.vk_offset + head * stride;
        views.push_back(view);
    }
    return views;
}

void upload_mla_b(VkContext& ctx, const model_io::LoadedMlaWeights& raw, VulkanDenseWeights& layer) {
    if (raw.mla_kv_b.bytes().empty()) {
        layer.mla_k_b = upload_mla_matrix(ctx, to_f32_host(raw.mla_k_b), mla_matrix_dtype(raw.mla_k_b));
        layer.mla_v_b = upload_mla_matrix(ctx, to_f32_host(raw.mla_v_b), mla_matrix_dtype(raw.mla_v_b));
        return;
    }
    const auto& d = layer.cfg;
    const int heads = d.num_attention_heads, rank = d.mla.latent_rank, dv = d.mla.value_dim;
    const int nope = d.head_dim - d.mla.rope_dims;
    const auto combined = to_f32_host(raw.mla_kv_b);
    HostTensor k({heads, rank, nope}, DType::F32), v({heads, dv, rank}, DType::F32);
    for (int h = 0; h < heads; ++h) {
        const auto* src = combined.data<float>() + static_cast<size_t>(h) * (nope + dv) * rank;
        auto* dst = k.data<float>() + static_cast<size_t>(h) * rank * nope;
        for (int r = 0; r < rank; ++r)
            for (int i = 0; i < nope; ++i)
                dst[r * nope + i] = src[i * rank + r];
        std::copy_n(src + static_cast<size_t>(nope) * rank, static_cast<size_t>(dv) * rank,
                    v.data<float>() + static_cast<size_t>(h) * dv * rank);
    }
    const auto dtype = mla_matrix_dtype(raw.mla_kv_b);
    layer.mla_k_b = upload_mla_matrix(ctx, k, dtype);
    layer.mla_v_b = upload_mla_matrix(ctx, v, dtype);
}

HostTensor synthetic_matrix(const HostTensor& fp32, DType dtype) {
    if (dtype != DType::Q4_K) return quantize_host_matrix(fp32, dtype);
    if (fp32.desc.shape[1] % 256 != 0)
        throw std::invalid_argument("Synthetic Q4_K matrices require a multiple of 256 columns");
    HostTensor quant({fp32.desc.shape[0], fp32.desc.shape[1]}, dtype);
    // A common scale and zero point for each 256-element synthetic block.
    for (int64_t b = 0; b < fp32.desc.numel() / 256; ++b) {
        auto& block = quant.data<BlockQ4_K>()[b];
        const auto* row = fp32.data<float>() + b * 256;
        const auto [lo, hi] = std::minmax_element(row, row + 256);
        block.d = fp32_to_fp16(std::max(std::abs(*lo), std::abs(*hi)) / 7.0f);
        const float step = fp16_to_fp32(block.d);
        block.dmin = fp32_to_fp16(step * 8.0f);
        std::fill_n(block.scales, 8, 1);
        std::fill_n(block.scales + 8, 4, 0x11);
        const auto code = [step](float v) {
            return step == 0.0f ? 8 : std::clamp(static_cast<int>(std::round(v / step)) + 8, 0, 15);
        };
        for (int i = 0; i < 256; i += 64)
            for (int j = 0; j < 32; ++j)
                block.qs[i / 2 + j] = static_cast<uint8_t>(code(row[i + j]) | (code(row[i + j + 32]) << 4));
    }
    return quant;
}

HostTensor gather_host_rows(const HostTensor& table, std::span<const int32_t> tokens) {
    if (table.bytes().empty()) return {};
    const auto hidden = table.desc.shape[1];
    HostTensor rows({static_cast<int64_t>(tokens.size()), hidden}, DType::F32);
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto encoded = table.slice_dim0(tokens[i], 1);
        // Gather the folded values. The executor applies the inverse basis after lookup.
        encoded.desc.hadamard_block = 0;
        const auto row = to_f32_host(encoded);
        std::copy_n(row.data<float>(), hidden, rows.data<float>() + i * hidden);
    }
    return rows;
}

}  // namespace

HostTensor VulkanModelWeights::gather_host_embeddings(std::span<const int32_t> tokens) const {
    return gather_host_rows(host_embeddings_, tokens);
}

HostTensor VulkanModelWeights::gather_mtp_embeddings(std::span<const int32_t> tokens) const {
    return gather_host_rows(mtp_.host_embedding, tokens);
}

HostTensor VulkanModelWeights::gather_host_ple(std::span<const int32_t> tokens) const {
    return gather_host_rows(host_ple_, tokens);
}

bool VulkanModelWeights::has_dynamic_expert_cache() const {
    return std::any_of(moe_layers_.begin(), moe_layers_.end(), [](const auto& layer) { return layer.cache.has_value(); });
}

void VulkanModelWeights::set_expert_admission_paused(bool paused) const {
    for (const auto& layer : moe_layers_)
        if (layer.cache) layer.cache->set_admission_paused(paused);
}

void validate_vulkan_model(const model_io::LoadedModelRaw& raw) {
    if (!raw.embedding_norm_w.bytes().empty() || raw.cfg.logit_multiplier != 1.f || raw.cfg.dense.post_norm_eps > 0.f)
        throw std::invalid_argument("Embedding normalization, separate post-norm epsilon and logit scaling require CUDA");
    const auto& cfg = raw.cfg;
    const auto& q4 = cfg.qwen4exp;
    if (cfg.model_architecture == "qwen4exp" || q4.enabled() || q4.has_ple() ||
        q4.residual_streams != 1 || q4.hc_low_rank > 0 || q4.qsa_top_k > 0 ||
        q4.indexer_top_k > 0 || !q4.ple_layers.empty() ||
        !q4.ple_table_shards.empty() || !raw.qwen4.ple_table_views.empty())
        throw std::invalid_argument("Unsupported Vulkan graph: qwen4exp requires CUDA");
    // Text uses the same position on every MRoPE axis, so the normal
    // rotary kernel applies unchanged. Reject image positions at generation.
    const auto& sections = cfg.dense.mrope_sections;
    if (sections != std::array<int, 3>{} &&
        (std::any_of(sections.begin(), sections.end(), [](int n) { return n < 0; }) ||
         int64_t{sections[0]} + sections[1] + sections[2] != cfg.dense.rotary_dims() / 2))
        throw std::invalid_argument("Invalid Vulkan MRoPE sections for rotary width");
    if (cfg.deepstack_layers > 0)
        throw std::invalid_argument("Unsupported Vulkan graph: DeepStack requires CUDA");
    if (cfg.deepseek_v4.enabled())
        throw std::invalid_argument("Unsupported Vulkan graph: DeepSeek-V4 mHC/compressor requires CUDA");
    if (cfg.gdn.channel_decay)
        throw std::invalid_argument("Unsupported Vulkan GDN graph: KDA channel decay requires CUDA");
    if (cfg.moe.swiglu_limit > 0.0f || cfg.moe.swiglu_alpha != 1.0f || cfg.moe.swiglu_up_bias != 0.0f ||
        cfg.moe.scale_expert_input)
        throw std::invalid_argument("Unsupported Vulkan MoE graph: custom SwiGLU/input-scaling requires CUDA");
    for (const auto& l : raw.layers) {
        if (l.kind < 0 || l.kind > 2)
            throw std::invalid_argument("Unsupported Vulkan layer kind");
        if (!l.qwen4.empty())
            throw std::invalid_argument("Unsupported Vulkan layer graph: qwen4exp extensions require CUDA");
        if (l.kind == 1 && (cfg.gdn.sigmoid_output_gate || !l.a_a_proj.bytes().empty() || !l.z_a_proj.bytes().empty()))
            throw std::invalid_argument("Unsupported Vulkan GDN graph: sigmoid/low-rank gates require CUDA");
        if (!l.attn_sinks.bytes().empty() || !l.o_bias.bytes().empty() || l.sliding_window < 0 ||
            l.irope_attn_scale != 0.0f)
            throw std::invalid_argument("Unsupported Vulkan attention feature (sinks/o_bias/chunked/iRoPE) requires CUDA");
        if (l.dsa.topk > 0 || l.dsa.shared)
            throw std::invalid_argument("Unsupported Vulkan MLA feature: DSA Lightning Indexer requires CUDA");
        if (!l.router_logit_bias.bytes().empty() || !l.experts_gate_up_bias.bytes().empty() ||
            !l.experts_down_bias.bytes().empty())
            throw std::invalid_argument("Unsupported Vulkan MoE feature: router/expert biases require CUDA");
        if (l.expert_store && l.expert_store->has_encoded_planes())
            throw std::invalid_argument("Unsupported Vulkan composite expert weights: encoded expert planes require packed weights or CUDA");
        if (!l.router_w.bytes().empty()) {
            const int64_t experts = l.router_w.desc.shape[0];
            const bool has_store_planes = l.expert_store && l.expert_store->expert_bytes(0) > 0 && l.expert_store->expert_bytes(2) > 0;
            const bool has_raw_planes = !l.experts_gate_up.bytes().empty() && !l.experts_down.bytes().empty();
            if (experts <= 0 || (!has_store_planes && !has_raw_planes))
                throw std::invalid_argument("Unsupported or incomplete Vulkan MoE expert weights");
        }
    }
}

void VulkanModelWeights::upload(VkContext& ctx, const LoadedModelRaw& raw, const VulkanLoadHooks& hooks,
                                DType default_kv_type) {
    validate_vulkan_model(raw);
    const auto& cfg = raw.cfg;
    const bool mla = cfg.dense.mla.latent_rank > 0;
    DType kv_type = ctx.kv_dtype().value_or(mla ? DType::F32 : default_kv_type);
    if (mla && (kv_type != DType::F32 && kv_type != DType::F16))
        throw std::invalid_argument("Vulkan MLA cache supports F32 or F16");
    bool can_fallback = false;
    for (const auto& l : raw.layers) {
        if (l.kind == 1) {
            const auto& g = cfg.gdn;
            if (g.conv_kernel_size < 1 || g.conv_kernel_size > 4 || g.head_k_dim < 1 || g.head_k_dim > 128 ||
                g.head_v_dim < 1 || g.head_v_dim > 256 || g.num_k_heads < 1 || g.num_v_heads < 1 ||
                g.num_v_heads % g.num_k_heads != 0)
                throw std::invalid_argument("Unsupported Vulkan GDN geometry");
        }
        if (l.kind != 0) continue;
        const auto d = dense_config(cfg, l);
        if (mla) {
            if (d.mla.latent_rank > 1024 || d.mla.rope_dims <= 0 || d.mla.rope_dims % 2 != 0 ||
                d.mla.rope_dims >= d.head_dim || d.mla.value_dim <= 0)
                throw std::invalid_argument("Unsupported Vulkan MLA geometry");
            continue;
        }
        if (d.head_dim < 1 || d.head_dim > 512)
            throw std::invalid_argument("Vulkan attention supports head dimensions from 1 to 512");
        if (kv_is_block_quantized(kv_type) && d.head_dim % 32 != 0)
            throw std::invalid_argument("Block-quantized Vulkan KV requires a head dimension divisible by 32");
        can_fallback = true;
    }
    can_fallback = can_fallback && std::all_of(raw.layers.begin(), raw.layers.end(), [&](const auto& l) {
        return l.kind != 0 || dense_config(cfg, l).head_dim % 32 == 0;
    });
    const auto costs = vulkan_detail::moe_costs(raw);
    const auto& route_profile = cfg.moe.route_profile;
    const auto heat = moe_layer_heat(costs, std::filesystem::path(std::u8string(route_profile.begin(), route_profile.end())),
                                     cfg.moe.dynamic_cache);
    std::vector<int> resident(costs.size());
    const bool has_experts = std::any_of(costs.begin(), costs.end(), [](const auto& cost) { return cost.experts > 0; });
    if (has_experts) {
        const auto scratch = vulkan_detail::moe_scratch_reserve(ctx, raw, costs);
        if (!ctx.try_reserve_scratch_memory(scratch))
            throw std::runtime_error("Vulkan MoE scratch cannot fit the device budget");
    }
    bool repack_ptq = !has_experts && ctx.supports_packed_dot() && ctx.info().has_tensor_matmul;
    const auto vulkan_kv_bytes = [&](DType type) -> size_t {
        size_t total = 0;
        const auto cache_tokens = [&](int logical) { return VulkanSessionManager::storage_tokens(logical, hooks.slots); };
        for (const auto& l : raw.layers) {
            if (l.kind != 0 || l.kv_source_layer >= 0) continue;
            const auto d = dense_config(cfg, l);
            if (d.mla.latent_rank > 0) {
                total += static_cast<size_t>(cache_tokens(d.max_seq_len)) * d.mla.latent_width() * dtype_type_size(type);
            } else {
                const auto rows = static_cast<size_t>(cache_tokens(d.max_seq_len)) * d.num_key_value_heads;
                total += rows * (row_nbytes(kv_key_dtype(type), d.head_dim) + row_nbytes(kv_value_dtype(type), d.head_dim));
            }
        }
        return total;
    };

    const auto reserve = [&](DType type, bool use_planes) {
        std::fill(resident.begin(), resident.end(), 0);
        const auto [fixed, state] = vulkan_model_bytes(ctx, raw, type, resident, use_planes, hooks.slots);
        const auto available = vulkan_detail::model_budget(ctx);
        size_t budget = available - std::min(available, fixed + state);
        for (;;) {
            if (gpu_experts_ < 0) {
                resident = select_moe_placement(costs, budget, vulkan_detail::moe_hardware(ctx),
                    ctx.device_profile().launch_floor_us, heat, cfg.moe.dynamic_cache && route_profile.empty()).gpu_experts;
            } else {
                for (size_t i = 0; i < costs.size(); ++i) resident[i] = std::min(costs[i].experts, gpu_experts_);
            }
            const auto [weights, context] = vulkan_model_bytes(ctx, raw, type, resident, use_planes, hooks.slots);
            try {
                ctx.reserve_model_memory(weights, context);
                return;
            } catch (const std::runtime_error&) {
                if (gpu_experts_ >= 0 || weights + context == fixed + state) throw;
                // The driver's live budget can be below its reported device capacity.
                budget -= std::max<size_t>(budget / 8, 1);
            }
        }
    };
    const auto reserve_layout = [&](DType type) {
        if (repack_ptq) {
            try {
                reserve(type, true);
                return;
            } catch (const std::runtime_error&) {
                repack_ptq = false;
            }
        }
        reserve(type, false);
    };
    if (!ctx.kv_dtype() && !mla && can_fallback && kv_type == DType::F16) {
        constexpr std::array<DType, 4> kVulkanKvOrder = {DType::F16, DType::Q8_0, DType::K8V4, DType::K4V4};
        const auto hw = vulkan_detail::moe_hardware(ctx);
        const auto available = vulkan_detail::model_budget(ctx);
        const std::vector<int> zero_resident(costs.size(), 0);
        int total_experts = 0;
        for (const auto& c : costs) total_experts += c.experts;

        std::array<UnifiedKvCandidate, 4> candidates{};
        for (size_t i = 0; i < kVulkanKvOrder.size(); ++i) {
            const DType type = kVulkanKvOrder[i];
            auto& cand = candidates[i];
            cand.dtype = type;
            cand.kv_bytes = vulkan_kv_bytes(type);
            cand.resident_layers = raw.layers.size();
            cand.total_layers = raw.layers.size();
            cand.moe_total_experts = total_experts;
            const auto [fixed, state] = vulkan_model_bytes(ctx, raw, type, zero_resident, repack_ptq, hooks.slots);
            if (fixed + state > available) {
                cand.fits = false;
                continue;
            }
            const size_t budget = available - (fixed + state);
            std::vector<int> plan_res(costs.size(), 0);
            if (has_experts) {
                if (gpu_experts_ < 0) {
                    const auto placement = select_moe_placement(costs, budget, hw,
                        ctx.device_profile().launch_floor_us, heat, cfg.moe.dynamic_cache && route_profile.empty());
                    plan_res = placement.gpu_experts;
                    cand.moe_step_us = placement.candidate_us[placement.choice];
                } else {
                    for (size_t l = 0; l < costs.size(); ++l) plan_res[l] = std::min(costs[l].experts, gpu_experts_);
                }
                for (int n : plan_res) cand.moe_resident_experts += n;
            }
            const auto [weights, context] = vulkan_model_bytes(ctx, raw, type, plan_res, repack_ptq, hooks.slots);
            cand.fits = (weights + context <= available);
            cand.reaches_desired_pages = cand.fits;
            cand.resident_weight_bytes = weights;
        }

        const size_t start_idx = select_unified_kv_candidate(candidates, hw, 0.5, false);
        bool reserved = false;
        for (size_t i = start_idx; i < kVulkanKvOrder.size(); ++i) {
            kv_type = kVulkanKvOrder[i];
            try {
                reserve_layout(kv_type);
                reserved = true;
                break;
            } catch (const std::runtime_error&) {
                if (i + 1 == kVulkanKvOrder.size()) throw;
            }
        }
        if (!reserved) reserve_layout(kv_type);
    } else {
        reserve_layout(kv_type);
    }

    auto& arena = ctx.weight_arena();
    auto restore = arena.scoped_rewind();
    std::unordered_map<const void*, Tensor> sign_buffers;
    hadamard_signs_.clear();
    ptq_planes_.clear();
    hadamard_width_ = 0;
    dot_input_width_ = 0;
    q4k_int8_input_width_ = 0;
    prefill_input_width_ = 0;
    const auto upload_vk_weight = [&](const HostTensor& ht, bool linear = false) {
        if (ht.bytes().empty()) return Tensor{};
        const auto bytes = repack_ptq && linear ? ptq_plane_bytes(ctx, ht.desc) : 0;
        const auto encoded = bytes ? upload_ptq_planes(ctx, ht, bytes) : Tensor{};
        auto t = encoded.vk_buffer ? ht.desc : ctx.upload(ht, true);
        if (encoded.vk_buffer) {
            t.backend = Backend::Vulkan;
            t.data = nullptr;
            t.vk_buffer = encoded.vk_buffer;
            t.vk_offset = encoded.vk_offset;
            ptq_planes_.emplace(t.vk_offset, encoded);
        }
        t.hadamard_block = ht.desc.hadamard_block;
        t.hadamard_head_dim = ht.desc.hadamard_head_dim;
        t.hadamard_key_heads = ht.desc.hadamard_key_heads;
        if (t.hadamard_block) hadamard_width_ = std::max(hadamard_width_, static_cast<int>(t.shape[t.ndim - 1]));
        if (t.dtype == DType::PTQ1_0 && t.ndim == 2)
            dot_input_width_ = std::max(dot_input_width_, static_cast<int>(t.shape[1]));
        if (t.dtype == DType::Q4_K && t.ndim == 2)
            q4k_int8_input_width_ = std::max(q4k_int8_input_width_, static_cast<int>(t.shape[1]));
        if (t.ndim == 2 && vk_ops::tensor_panel_format(t.dtype))
            prefill_input_width_ = std::max(prefill_input_width_, static_cast<int>(t.shape[1]));
        if (ht.hadamard_signs) {
            const auto& signs = *ht.hadamard_signs;
            auto [it, inserted] = sign_buffers.try_emplace(&signs);
            if (inserted) {
                HostTensor packed({static_cast<int64_t>(signs.size())}, DType::U8);
                std::memcpy(packed.storage.data(), signs.data(), signs.size());
                it->second = ctx.upload(packed, true);
            }
            hadamard_signs_.emplace(t.vk_offset, it->second);
        }
        return t;
    };
    const auto upload_f32 = [&](const HostTensor& ht) {
        return ht.bytes().empty() ? Tensor{} : ctx.upload(to_f32_host(ht), true);
    };
    const auto upload_exact_linear = [&](const HostTensor& ht) {
        if (ctx.info().has_bf16_tensor_matmul && fits_bf16_exactly(ht)) {
            auto packed = quantize_host_matrix(ht, DType::BF16);
            packed.desc.name = ht.desc.name;
            return upload_vk_weight(packed);
        }
        return upload_vk_weight(ht);
    };
    dummy_ = ctx.upload(make_zeros_f32({4}), true);
    tok_embeddings_ = upload_vk_weight(raw.tok_embeddings);
    host_embeddings_ = shader_embedding(tok_embeddings_, ctx) ? HostTensor{} : raw.tok_embeddings;
    final_norm_ = upload_f32(raw.final_norm_w);
    lm_head_ = raw.lm_head_w.bytes().empty() ? tok_embeddings_ : upload_vk_weight(raw.lm_head_w);
    mtp_ = {};
    if (!raw.mtp_projection.bytes().empty()) {
        mtp_.projection = upload_vk_weight(raw.mtp_projection);
        mtp_.embedding = raw.mtp_embedding.bytes().empty() ? tok_embeddings_ : upload_vk_weight(raw.mtp_embedding);
        mtp_.host_embedding = raw.mtp_embedding.bytes().empty() ? host_embeddings_ :
            shader_embedding(mtp_.embedding, ctx) ? HostTensor{} : raw.mtp_embedding;
        mtp_.embedding_norm = upload_f32(raw.mtp_enorm);
        mtp_.hidden_norm = upload_f32(raw.mtp_hnorm);
        mtp_.head = raw.mtp_head.bytes().empty() ? lm_head_ : upload_vk_weight(raw.mtp_head);
        mtp_.head_norm = raw.mtp_head_norm.bytes().empty() ? final_norm_ : upload_f32(raw.mtp_head_norm);
        mtp_.projection_scale = raw.mtp_projection_scale;
        mtp_.head_scale = raw.mtp_head_scale;
        mtp_.trunk_hidden = ctx.weight_arena().alloc_tensor(
            {VulkanSessionManager::storage_tokens(cfg.dense.max_seq_len, hooks.slots), cfg.dense.hidden_size}, DType::F32, "vk_mtp_trunk_hidden");
        mtp_.draft_hidden = ctx.weight_arena().alloc_tensor({1, cfg.dense.hidden_size}, DType::F32, "vk_mtp_draft_hidden");
    }
    const auto rope_factors = upload_f32(raw.rope_factors);
    gemma_inputs_ = {upload_vk_weight(raw.gemma_inputs.token_embeddings),
                     upload_vk_weight(raw.gemma_inputs.projection), upload_f32(raw.gemma_inputs.norm)};
    host_ple_ = shader_embedding(gemma_inputs_.token_embeddings, ctx) ? HostTensor{} : raw.gemma_inputs.token_embeddings;

    layer_kinds_.clear();
    layer_indices_.clear();
    dense_layers_.clear();
    gdn_layers_.clear();
    moe_layers_.clear();

    auto upload_moe = [&](const LoadedLayerRaw& lr) {
        VulkanMoeWeights L;
        L.cfg = cfg.moe;
        L.cfg.has_shared_expert = lr.has_shared;
        L.cfg.num_experts = static_cast<int>(lr.router_w.desc.shape[0]);
        L.cfg.intermediate_size = static_cast<int>((lr.expert_store ? lr.expert_store->plane(2) : lr.experts_down).desc.shape[2]);
        L.norm_w = upload_f32(!lr.router_scale.bytes().empty() ? lr.routed_norm :
                              lr.mlp_norm.bytes().empty() ? lr.attn_norm : lr.mlp_norm);
        L.router_w = upload_f32(lr.router_w);
        L.router_bias = upload_f32(lr.router_bias);
        L.router_scale = upload_f32(lr.router_scale);
        L.gate_scale = upload_f32(lr.expert_gate_scale);
        L.up_scale = upload_f32(lr.expert_up_scale);
        L.down_scale = upload_f32(lr.expert_down_scale);
        L.shared_gate_w = upload_vk_weight(lr.shared_gate);
        const size_t layer = &lr - raw.layers.data();
        std::vector<int32_t> ranking;
        if (resident[layer] > 0 && resident[layer] < L.cfg.num_experts) {
            if (!heat.empty()) ranking = heat[layer].ranked_experts;
            else {
                ranking.resize(L.cfg.num_experts);
                std::iota(ranking.begin(), ranking.end(), 0);
            }
        }
        vulkan_detail::upload_experts(ctx, L, lr, resident[layer], ranking);
        L.gate_region = L.gpu_gate_up_w;
        if (L.gpu_up_w.vk_buffer) {
            // Both native matrices live in the same arena. Bind one byte range across them.
            const auto& up = L.gpu_up_w;
            const auto offset = up.vk_offset - L.gpu_gate_up_w.vk_offset;
            if (offset + up.nbytes() > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("Vulkan MoE gate/up weights exceed shader address range");
            L.up_offset = static_cast<uint32_t>(offset);
            L.up_dtype = up.dtype;
            L.gate_region = Tensor::make_contiguous({static_cast<int64_t>(offset + up.nbytes())}, DType::U8, Backend::Vulkan);
            L.gate_region.vk_buffer = L.gpu_gate_up_w.vk_buffer;
            L.gate_region.vk_offset = L.gpu_gate_up_w.vk_offset;
        }
        if (lr.has_shared) {
            L.cfg.shared_intermediate_size = static_cast<int>(lr.shared_down.desc.shape[1]);
            L.shared_gate_up_w = upload_vk_weight(lr.shared_gate_up);
            L.shared_down_w = upload_vk_weight(lr.shared_down);
        }
        moe_layers_.push_back(std::move(L));
        return static_cast<int>(moe_layers_.size() - 1);
    };

    const auto upload_ffn = [&](auto& layer, const LoadedLayerRaw& lr) {
        layer.mlp_norm_w = upload_f32(lr.mlp_norm);
        if (lr.gate_up.bytes().empty()) {
            layer.gate_proj = upload_vk_weight(lr.gate, true);
            layer.up_proj = upload_vk_weight(lr.up, true);
        } else {
            layer.gate_up_proj = upload_vk_weight(lr.gate_up, true);
        }
        layer.down_proj = upload_vk_weight(lr.down, true);
    };

    for (const auto& lr : raw.layers) {
        if (lr.kind == 0) {
            VulkanDenseWeights L;
            L.cfg = dense_config(cfg, lr);
            L.geglu = lr.geglu;
            L.v_norm = lr.v_norm;
            L.full_qk_norm = lr.full_qk_norm;
            L.attention_scale = lr.attention_scale;
            L.sliding_window = lr.sliding_window;
            L.output_scale = lr.output_scale;
            L.attn_norm_w = upload_f32(lr.attn_norm);
            L.attn_post_norm = upload_f32(lr.attn_post_norm);
            L.ffn_post_norm = upload_f32(lr.ffn_post_norm);
            L.ple_gate = upload_exact_linear(lr.ple_gate);
            L.ple_projection = upload_exact_linear(lr.ple_projection);
            L.ple_post_norm = upload_f32(lr.ple_post_norm);
            L.dense_post_norm = upload_f32(lr.dense_post_norm);
            L.routed_post_norm = upload_f32(lr.routed_post_norm);
            if (!lr.no_rope && (!L.sliding_window || L.cfg.rope_theta == cfg.dense.rope_theta)) L.rope_factors = rope_factors;
            if (lr.kv_source_layer >= 0) {
                const auto source = static_cast<size_t>(lr.kv_source_layer);
                if (source >= layer_indices_.size() || layer_kinds_[source] != 0)
                    throw std::invalid_argument("Invalid Vulkan shared KV layer");
                L.kv_source = static_cast<int>(layer_indices_[source]);
                L.q_proj = upload_vk_weight(lr.q_proj);
            } else if (mla) {
                L.q_proj = upload_vk_weight(lr.q_proj);
                L.mla_q_a = upload_vk_weight(lr.mla_q_a);
                L.mla_q_a_norm = upload_f32(lr.mla_q_a_norm);
                L.mla_kv_a = upload_vk_weight(lr.mla_kv_a);
                L.mla_kv_a_norm = upload_f32(lr.mla_kv_a_norm);
                upload_mla_b(ctx, lr, L);
            } else if (pack_vk_qkv(lr)) {
                L.qkv_proj_fused = upload_vk_weight(lr.qkv_proj.bytes().empty()
                    ? concat_rows_same_dtype({lr.q_proj, lr.k_proj, lr.v_proj}) : lr.qkv_proj, true);
            } else {
                L.q_proj = upload_vk_weight(lr.q_proj, true);
                L.k_proj = upload_vk_weight(lr.k_proj, true);
                L.v_proj = upload_vk_weight(lr.v_proj, true);
            }
            L.q_bias = upload_f32(lr.q_bias);
            L.k_bias = upload_f32(lr.k_bias);
            L.v_bias = upload_f32(lr.v_bias);
            L.q_norm_w = upload_f32(lr.q_norm);
            L.k_norm_w = upload_f32(lr.k_norm);
            L.o_proj = upload_vk_weight(lr.o_proj, true);
            if (!lr.router_w.bytes().empty()) L.moe_index = upload_moe(lr);
            if (L.moe_index < 0 || L.dense_post_norm.vk_buffer) upload_ffn(L, lr);
            if (L.kv_source < 0) hooks.allocate_dense(L.cfg, kv_type);
            else hooks.share_dense(L.kv_source);
            layer_indices_.push_back(dense_layers_.size());
            dense_layers_.push_back(std::move(L));
        } else if (lr.kind == 1) {
            VulkanGdnWeights L;
            L.cfg = cfg.gdn;
            L.attn_norm_w = ctx.upload(to_f32_host(lr.attn_norm), true);
            L.qkv_proj = upload_vk_weight(lr.qkv_proj, true);
            L.z_proj = upload_vk_weight(lr.z_proj, true);
            L.a_proj = upload_vk_weight(lr.a_proj, true);
            L.b_proj = upload_vk_weight(lr.b_proj, true);
            L.conv_w = ctx.upload(to_f32_host(lr.conv_w), true);
            L.conv_bias = upload_f32(lr.conv_bias);
            L.A_log = ctx.upload(to_f32_host(lr.A_log), true);
            L.dt_bias = ctx.upload(to_f32_host(lr.dt_bias), true);
            L.norm_w = ctx.upload(to_f32_host(lr.gdn_norm_w), true);
            L.o_proj = upload_vk_weight(lr.o_proj, true);
            if (lr.router_w.bytes().empty()) {
                upload_ffn(L, lr);
            } else {
                L.moe_index = upload_moe(lr);
            }
            hooks.allocate_gdn(L.cfg, static_cast<int>(lr.conv_w.desc.shape[0]));
            layer_indices_.push_back(gdn_layers_.size());
            gdn_layers_.push_back(std::move(L));
        } else {
            layer_indices_.push_back(upload_moe(lr));
        }
        layer_kinds_.push_back(lr.kind);
    }
    if (hooks.allocate_page_table) hooks.allocate_page_table(cfg.dense.max_seq_len, mtp_.trunk_hidden);
    ctx.synchronize();
    cfg_ = cfg;
    cfg_.gpu_experts = resident;
    if (!moe_layers_.empty())
        cfg_.moe.gpu_resident_experts = *std::max_element(resident.begin(), resident.end());
    restore.commit();
}

void VulkanModelWeights::init_synthetic_vulkan(VkContext& ctx, uint64_t seed, const VulkanLoadHooks& hooks) {
    std::mt19937_64 rng(seed);
    int H = (cfg_.arch == "hybrid") ? cfg_.gdn.hidden_size
          : (cfg_.arch == "moe") ? cfg_.moe.hidden_size
          : cfg_.dense.hidden_size;

    LoadedModelRaw raw;
    raw.cfg = cfg_;
    raw.tok_embeddings = make_rand_f32({cfg_.vocab_size, H}, rng, 0.1f);
    raw.final_norm_w = make_ones_f32({H});
    raw.lm_head_w = make_rand_f32({cfg_.vocab_size, H}, rng, 0.05f);
    if (cfg_.arch == "dense" && cfg_.dense.weight_dtype == DType::Q4_K) {
        raw.tok_embeddings = synthetic_matrix(raw.tok_embeddings, DType::Q4_K);
        raw.lm_head_w = synthetic_matrix(raw.lm_head_w, DType::Q4_K);
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        LoadedLayerRaw lr;
        if (cfg_.arch == "hybrid") lr.kind = ((l % 4) == 3) ? 0 : 1;
        else if (cfg_.arch == "moe") lr.kind = 2;
        else lr.kind = 0;

        if (lr.kind == 0) {
            DType wdt = cfg_.dense.weight_dtype;
            int q_dim = cfg_.dense.num_attention_heads * cfg_.dense.head_dim;
            int kv_dim = cfg_.dense.num_key_value_heads * cfg_.dense.head_dim;
            int I = cfg_.dense.intermediate_size;
            lr.attn_norm = make_ones_f32({H});
            HostTensor hq = make_rand_f32({q_dim, H}, rng, 0.04f);
            HostTensor hk = make_rand_f32({kv_dim, H}, rng, 0.04f);
            HostTensor hv = make_rand_f32({kv_dim, H}, rng, 0.04f);
            lr.q_proj = synthetic_matrix(hq, wdt);
            lr.k_proj = synthetic_matrix(hk, wdt);
            lr.v_proj = synthetic_matrix(hv, wdt);
            lr.qkv_proj = synthetic_matrix(concat_rows_same_dtype({hq, hk, hv}), wdt);
            if (cfg_.dense.qk_norm) {
                lr.q_norm = make_ones_f32({cfg_.dense.head_dim});
                lr.k_norm = make_ones_f32({cfg_.dense.head_dim});
            }
            lr.o_proj = synthetic_matrix(make_rand_f32({H, q_dim}, rng, 0.04f), wdt);
            lr.mlp_norm = make_ones_f32({H});
            lr.gate_up = synthetic_matrix(make_rand_f32({2 * I, H}, rng, 0.04f), wdt);
            lr.down = synthetic_matrix(make_rand_f32({H, I}, rng, 0.04f), wdt);
        } else if (lr.kind == 1) {
            DType wdt = cfg_.gdn.weight_dtype;
            int nk = cfg_.gdn.num_k_heads, nv = cfg_.gdn.num_v_heads, dk = cfg_.gdn.head_k_dim, dv = cfg_.gdn.head_v_dim;
            int conv_dim = 2 * nk * dk + nv * dv, v_dim = nv * dv, I = cfg_.gdn.intermediate_size;
            lr.attn_norm = make_ones_f32({H});
            lr.qkv_proj = synthetic_matrix(make_rand_f32({conv_dim, H}, rng, 0.04f), wdt);
            lr.z_proj = synthetic_matrix(make_rand_f32({v_dim, H}, rng, 0.04f), wdt);
            lr.a_proj = synthetic_matrix(make_rand_f32({nv, H}, rng, 0.04f), wdt);
            lr.b_proj = synthetic_matrix(make_rand_f32({nv, H}, rng, 0.04f), wdt);
            lr.conv_w = make_rand_f32({conv_dim, cfg_.gdn.conv_kernel_size}, rng, 0.1f);
            lr.conv_bias = make_rand_f32({conv_dim}, rng, 0.01f);
            lr.A_log = HostTensor::create({nv}, DType::F32);
            for (int i = 0; i < nv; ++i) lr.A_log.data<float>()[i] = -2.0f;
            lr.dt_bias = make_rand_f32({nv}, rng, 0.02f);
            lr.gdn_norm_w = make_ones_f32({dv});
            lr.o_proj = synthetic_matrix(make_rand_f32({H, v_dim}, rng, 0.04f), wdt);
            lr.mlp_norm = make_ones_f32({H});
            lr.gate_up = synthetic_matrix(make_rand_f32({2 * I, H}, rng, 0.04f), wdt);
            lr.down = synthetic_matrix(make_rand_f32({H, I}, rng, 0.04f), wdt);
        } else {
            int I = cfg_.moe.intermediate_size, E = cfg_.moe.num_experts;
            lr.attn_norm = make_ones_f32({H});
            lr.router_w = make_rand_f32({E, H}, rng, 0.1f);
            lr.experts_gate_up = make_rand_f32({E, 2 * I, H}, rng, 0.04f);
            lr.experts_down = make_rand_f32({E, H, I}, rng, 0.04f);
            if (cfg_.moe.has_shared_expert) {
                lr.has_shared = true;
                lr.shared_gate_up = make_rand_f32({2 * cfg_.moe.shared_intermediate_size, H}, rng, 0.04f);
                lr.shared_down = make_rand_f32({H, cfg_.moe.shared_intermediate_size}, rng, 0.04f);
            }
        }
        raw.layers.push_back(std::move(lr));
    }
    if (load_mtp_) {
        if (raw.layers.empty() || cfg_.arch == "moe") throw std::invalid_argument("Synthetic NextN requires dense or GDN layers");
        raw.layers.push_back(raw.layers.front());
        raw.mtp_projection = make_rand_f32({H, 2 * H}, rng, 0.04f);
        raw.mtp_enorm = make_ones_f32({H});
        raw.mtp_hnorm = make_ones_f32({H});
    }
    upload(ctx, raw, hooks, DType::F32);
}

bool VulkanModelWeights::load_gguf_vulkan(VkContext& ctx, const std::string& path, std::string* err,
                                         int max_seq_override, const VulkanLoadHooks& hooks) {
    HybridModelConfig meta;
    if (model_io::inspect_model_config(path, max_seq_override, meta) && meta.model_architecture == "qwen4exp")
        throw std::invalid_argument("Unsupported Vulkan graph: qwen4exp requires CUDA");
    LoadedModelRaw raw;
    if (!parse_gguf_model_raw(path, max_seq_override, raw, err)) return false;
    if (load_mtp_ && raw.mtp_projection.bytes().empty()) {
        if (err) *err = "--spec-mtp requires a Qwen GGUF with an integrated NextN block";
        return false;
    }
    if (!load_mtp_) {
        raw.layers.resize(raw.cfg.num_layers);
        raw.mtp_projection = {};
        raw.mtp_embedding = {};
        raw.mtp_head = {};
    }
    raw.cfg.moe.route_profile = cfg_.moe.route_profile;
    raw.cfg.moe.dynamic_cache = cfg_.moe.dynamic_cache;
    upload(ctx, raw, hooks, DType::F16);
    return true;
}

bool VulkanModelWeights::load_safetensors_vulkan(VkContext& ctx, const std::string& path, std::string* err,
                                         int max_seq_override, const VulkanLoadHooks& hooks) {
    LoadedModelRaw raw;
    if (load_mtp_) {
        if (err) *err = "--spec-mtp requires a GGUF model";
        return false;
    }
    HybridModelConfig meta;
    if (model_io::inspect_model_config(path, max_seq_override, meta) && meta.model_architecture == "qwen4exp")
        throw std::invalid_argument("Unsupported Vulkan graph: qwen4exp requires CUDA");
    if (!parse_safetensors_model_raw(path, max_seq_override, raw, err, model_io::ExpertMapping::Nvfp4)) return false;
    raw.cfg.moe.route_profile = cfg_.moe.route_profile;
    raw.cfg.moe.dynamic_cache = cfg_.moe.dynamic_cache;
    upload(ctx, raw, hooks, DType::F16);
    return true;
}

}  // namespace fusionrt
