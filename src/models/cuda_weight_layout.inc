// Single implementation, compiled with cuda_placement.cpp.
#include "fusionrt/repack.h"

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
    for (const auto* t : {&raw.tok_embeddings, &raw.embedding_norm_w, &raw.final_norm_w, &raw.lm_head_w, &raw.rope_factors,
                          &raw.qwen4.output.norm, &raw.qwen4.output.down, &raw.qwen4.output.up,
                          &raw.mtp_projection, &raw.mtp_embedding, &raw.mtp_enorm, &raw.mtp_hnorm,
                          &raw.mtp_head, &raw.mtp_head_norm,
                          &raw.qwen4.draft_output.norm, &raw.qwen4.draft_output.down, &raw.qwen4.draft_output.up}) {
        add(*t);
    }
    for (const auto& l : raw.layers) {
        for (const auto* t : {&l.attn_norm, &l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj,
                              &l.qkv_proj, &l.z_proj, &l.a_proj, &l.b_proj,
                              &l.router_w, &l.shared_gate_up, &l.shared_down,
                              &l.experts_gate_up, &l.experts_up, &l.experts_down,
                              &l.qwen4.attention.down, &l.qwen4.attention.up, &l.qwen4.feed_forward.down, &l.qwen4.feed_forward.up,
                              &l.qwen4.indexer.q_proj, &l.qwen4.indexer.k_proj}) {
            add(*t);
        }
    }
    return total;
}

DType cuda_matrix_dtype(const CostHardware& hw, const HostTensor& t, bool is_vocab_head, bool keep_q8) {
    const auto& desc = t.desc;
    if (desc.ndim != 2 || !std::in_range<int>(desc.shape[0]) || !std::in_range<int>(desc.shape[1])) {
        return desc.dtype;
    }
    const int rows = static_cast<int>(desc.shape[0]), cols = static_cast<int>(desc.shape[1]);
    // Q5 token lookups still consume the original GGUF layout.
    if (is_vocab_head && desc.dtype == DType::Q5_K) return desc.dtype;
    // Compress large BF16 dense linears to free VRAM for L1 experts.
    // HC matrices keep Q8_A so the fused trunk HC path stays active; lm_head keeps
    // Q6_A for output logit fidelity and DFlash 2 draft acceptance parity; other
    // large dense linears (GDN, QSA, shared_expert, PLE) use Q4_A (4.5 bpw vs
    // 7.0 bpw) to recover ~445 MiB (+260 L1 slots) and cut dense decode bandwidth by ~36%.
    if (g_cuda_dense_q8 && desc.dtype == DType::BF16 && cols >= 256 && cols % 256 == 0 &&
        !desc.hadamard_block && !t.hadamard_signs) {
        if (keep_q8) return DType::Q8_A;
        return is_vocab_head ? DType::Q6_A : DType::Q4_A;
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

size_t cuda_model_arena_bytes(const LoadedModelRaw& raw, const CostHardware& hw,
                                     std::span<const int> placements, bool pack_native,
                             const fit_offload::Plan* fit, std::span<size_t> trunk_bytes,
                             bool offload_tok_embeddings, bool vmm_pooled_experts,
                             std::span<const std::vector<int32_t>> ranked_experts) {
    if (!ranked_experts.empty() && ranked_experts.size() != raw.layers.size())
        throw std::invalid_argument("MoE ranking must have one entry per model layer");
    size_t bytes = 0;
    auto reserve = [&](size_t n) { bytes += (n + 255) & ~size_t{255}; };
    auto weight = [&](const HostTensor& t, bool is_vocab_head = false, bool keep_q8 = false) {
        if (t.bytes().empty()) return;
        const auto dtype = cuda_matrix_dtype(hw, t, is_vocab_head, keep_q8);
        reserve(t.desc.numel() / dtype_block_size(dtype) * dtype_type_size(dtype));
        if (pack_native && !is_vocab_head) reserve(cuda_mxfp4_panel_bytes(t));
        if (t.hadamard_signs) reserve(t.hadamard_signs->size());
    };
    auto raw_weight = [&](const HostTensor& t) {
        if (t.bytes().empty()) return;
        reserve(t.bytes().size());
        if (t.hadamard_signs) reserve(t.hadamard_signs->size());
    };
    if (raw.lm_head_w.bytes().empty()) weight(raw.tok_embeddings, true);
    else if (!offload_tok_embeddings) {
        reserve(raw.tok_embeddings.bytes().size());
        if (raw.tok_embeddings.hadamard_signs) reserve(raw.tok_embeddings.hadamard_signs->size());
    }
    reserve(raw.gemma_inputs.token_embeddings.bytes().size());
    for (const auto* t : {&raw.embedding_norm_w, &raw.final_norm_w, &raw.rope_factors, &raw.gemma_inputs.projection, &raw.gemma_inputs.norm,
                          &raw.qwen4.output.norm,
                          &raw.dsv4.hc_head_fn, &raw.dsv4.hc_head_base, &raw.dsv4.hc_head_scale,
                          &raw.dsv4.inv_freq_main, &raw.dsv4.inv_freq_compress}) weight(*t);
    for (const auto* t : {&raw.qwen4.output.down, &raw.qwen4.output.up}) weight(*t, false, true);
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
                                   &raw.mtp_head_norm, &raw.qwen4.draft_output.norm}) weight(*tensor);
        for (const auto* tensor : {&raw.qwen4.draft_output.down, &raw.qwen4.draft_output.up}) weight(*tensor, false, true);
        weight(raw.mtp_head, true);
        if (!raw.mtp_d2t.empty()) reserve(raw.mtp_d2t.size() * sizeof(int32_t));
        const size_t seed_cols = raw.cfg.qwen4exp.enabled()
            ? static_cast<size_t>(raw.cfg.qwen4exp.residual_streams) * d.hidden_size
            : static_cast<size_t>(d.hidden_size);
        reserve(seed_cols * sizeof(float));
    }
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& l = raw.layers[i];
        const auto before = bytes;
        for (const auto* t : {&l.attn_norm, &l.q_proj, &l.k_proj, &l.v_proj, &l.q_norm, &l.k_norm,
                             &l.q_bias, &l.k_bias, &l.v_bias, &l.o_bias, &l.attn_sinks, &l.o_proj, &l.mlp_norm, &l.gate_up,
                             &l.attn_post_norm, &l.ffn_post_norm,
                             &l.ple_gate, &l.ple_projection, &l.ple_post_norm,
                             &l.mla_q_a, &l.mla_q_a_norm, &l.mla_kv_a, &l.mla_kv_a_norm,
                             &l.dsa.wq_b, &l.dsa.wk, &l.dsa.k_norm_w, &l.dsa.k_norm_b, &l.dsa.weights_proj,
                             &l.gate, &l.up, &l.down, &l.z_a_proj, &l.z_proj, &l.a_a_proj, &l.a_proj, &l.b_proj,
                             &l.conv_w, &l.conv_bias, &l.A_log, &l.dt_bias, &l.gdn_norm_w,
                             &l.preview.right_conv, &l.preview.logit_scale, &l.preview.history_bias, &l.preview.history_length,
                             &l.router_bias, &l.router_logit_bias, &l.experts_gate_up_bias, &l.experts_down_bias,
                             &l.shared_gate_up, &l.shared_down, &l.shared_gate,
                             &l.router_scale, &l.routed_norm, &l.dense_post_norm, &l.routed_post_norm,
                             &l.expert_gate_scale, &l.expert_up_scale, &l.expert_down_scale,
                             &l.qwen4.attention.norm, &l.qwen4.feed_forward.norm,
                             &l.qwen4.indexer.q_proj, &l.qwen4.indexer.q_norm, &l.qwen4.indexer.k_proj, &l.qwen4.indexer.k_norm,
                             &l.qwen4.ple.key, &l.qwen4.ple.value, &l.qwen4.ple.norm_key, &l.qwen4.ple.norm_query,
                             &l.qwen4.ple.norm_conv, &l.qwen4.ple.conv1d,
                             &l.dsv4.tid2eid,
                             &l.dsv4.attn_hc_fn, &l.dsv4.attn_hc_base, &l.dsv4.attn_hc_scale,
                             &l.dsv4.ffn_hc_fn, &l.dsv4.ffn_hc_base, &l.dsv4.ffn_hc_scale,
                             &l.dsv4.q_a_proj, &l.dsv4.q_a_norm, &l.dsv4.q_b_proj,
                             &l.dsv4.kv_proj, &l.dsv4.kv_norm,
                             &l.dsv4.o_a_proj, &l.dsv4.o_b_proj, &l.dsv4.sinks,
                             &l.dsv4.comp_kv_proj, &l.dsv4.comp_gate_proj, &l.dsv4.comp_pos_bias, &l.dsv4.comp_kv_norm,
                             &l.dsv4.idx_kv_proj, &l.dsv4.idx_gate_proj, &l.dsv4.idx_pos_bias, &l.dsv4.idx_kv_norm,
                             &l.dsv4.idx_q_b_proj, &l.dsv4.idx_weights_proj}) {
            weight(*t);
        }
        raw_weight(l.router_w);
        for (const auto* t : {&l.qwen4.attention.down_inject, &l.qwen4.attention.down, &l.qwen4.attention.up, &l.qwen4.attention.inject,
                              &l.qwen4.feed_forward.down_inject, &l.qwen4.feed_forward.down, &l.qwen4.feed_forward.up, &l.qwen4.feed_forward.inject}) {
            weight(*t, false, true);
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
        const int total_experts = l.router_w.bytes().empty() ? 0 : static_cast<int>(l.router_w.desc.shape[0]);
        const bool pooled_in_vmm = vmm_pooled_experts && i < static_cast<size_t>(raw.cfg.num_layers) &&
            resident > 0 && resident < total_experts && mapped_moe_slots(raw.cfg.moe);
        if (!pooled_in_vmm) {
            if (l.expert_store) {
                for (size_t p = 0; p < 3; ++p) reserve(l.expert_store->expert_bytes(p) * resident);
            } else {
                for (const auto* t : {&l.experts_gate_up, &l.experts_up, &l.experts_down}) {
                    if (t->bytes().empty()) continue;
                    const auto experts = static_cast<size_t>(t->desc.shape[0]);
                    reserve(t->bytes().size() / experts * resident);
                }
            }
        }
        const bool ranked = !ranked_experts.empty() && !ranked_experts[i].empty();
        if (resident > 0 && (ranked || mapped_moe_slots(raw.cfg.moe)))
            reserve(l.router_w.desc.shape[0] * sizeof(int32_t));
    }
    return bytes;
}

}  // namespace fusionrt
