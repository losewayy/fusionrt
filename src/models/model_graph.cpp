#include "cuda_weights.h"
#include <algorithm>
#include <span>

namespace fusionrt {

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

int norm(MiniGraph& graph, int input, const Tensor& weight, int width, float eps,
         const std::string& name, const std::string& tag) {
    const int output = graph.new_value(width, name);
    IRNode node;
    node.op = OpKind::RMSNORM;
    node.inputs = {input};
    node.out = output;
    node.input_cols = node.output_cols = width;
    node.norm_weight = &weight;
    node.norm_eps = eps;
    node.tag = tag;
    graph.add_node(std::move(node));
    return output;
}

int linear(MiniGraph& graph, int input, const Tensor& weight, const std::string& tag,
           const Tensor* packed_weight = nullptr, bool output_logits = false, bool ple_projection = false,
           const Tensor* bias = nullptr) {
    const int output = graph.new_value(static_cast<int>(weight.shape[0]), tag);
    IRNode node;
    node.inputs = {input};
    node.out = output;
    node.input_cols = static_cast<int>(weight.shape[1]);
    node.output_cols = static_cast<int>(weight.shape[0]);
    node.weight = &weight;
    node.packed_weight = packed_weight;
    node.bias = bias;
    node.output_logits = output_logits;
    node.ple_projection = ple_projection;
    node.tag = tag;
    graph.add_node(std::move(node));
    return output;
}

template <size_t Count>
std::vector<int> projections(MiniGraph& graph, int input, const std::array<const Tensor*, Count>& weights,
                             std::span<const Tensor> packs, const std::array<std::string, Count>& tags) {
    std::vector<int> values;
    const Tensor* pack = nullptr;
    int remaining = 0;
    for (size_t i = 0; i < Count; ++i) {
        if (remaining == 0) {
            pack = packs[i].data ? &packs[i] : nullptr;
            remaining = pack ? static_cast<int>(pack->shape[0]) : static_cast<int>(weights[i]->shape[0]);
        }
        values.push_back(linear(graph, input, *weights[i], tags[i], pack));
        remaining -= static_cast<int>(weights[i]->shape[0]);
    }
    return values;
}

int residual(MiniGraph& graph, int input, int update, const std::string& name, const std::string& tag,
             float scale = 1.0f) {
    const int output = graph.new_value(graph.hidden_size, name);
    IRNode node;
    node.op = OpKind::ADD_RESIDUAL;
    node.output_scale = scale;
    node.inputs = {input, update};
    node.out = output;
    node.output_cols = graph.hidden_size;
    node.tag = tag;
    graph.add_node(std::move(node));
    return output;
}

template <typename Layer>
int append_ffn(MiniGraph& graph, int input, const Layer& layer, const std::string& prefix,
               const Tensor* post_norm = nullptr, bool geglu = false, float scale = 1.0f,
               bool add_residual = true) {
    const int normalized = layer.mlp_norm_w.data
        ? norm(graph, input, layer.mlp_norm_w, graph.hidden_size, layer.cfg.rms_norm_eps,
               prefix + "n2", prefix + "mnorm")
        : input;
    const int width = layer.cfg.intermediate_size;
    const int activated = graph.new_value(width, prefix + "sw");
    IRNode swiglu;
    swiglu.op = geglu ? OpKind::GEGLU_INTERLEAVED : OpKind::SWIGLU_INTERLEAVED;
    if (layer.gate_up_proj.data) {
        swiglu.inputs = {linear(graph, normalized, layer.gate_up_proj, prefix + "gu")};
    } else {
        swiglu.inputs = {linear(graph, normalized, layer.gate_proj, prefix + "gate"),
                         linear(graph, normalized, layer.up_proj, prefix + "up")};
    }
    swiglu.out = activated;
    swiglu.output_cols = width;
    swiglu.tag = prefix + (geglu ? "geglu" : "swiglu");
    graph.add_node(std::move(swiglu));
    int down = linear(graph, activated, layer.down_proj, prefix + "down");
    if (post_norm && post_norm->data) {
        float eps = layer.cfg.rms_norm_eps;
        if constexpr (requires { layer.cfg.post_epsilon(); }) eps = layer.cfg.post_epsilon();
        down = norm(graph, down, *post_norm, graph.hidden_size, eps,
                    prefix + "ffn_post_norm", prefix + "ffn_post_norm");
    }
    return add_residual ? residual(graph, input, down, prefix + "h2", prefix + "add2", scale) : down;
}

int append_moe(MiniGraph& graph, int input, int index, const std::string& prefix,
               int route_pin_slot = -1, bool route_pin_write = false) {
    const int output = graph.new_value(graph.hidden_size, prefix + "moe_out");
    IRNode node;
    node.op = OpKind::MOE_FFN_BLOCK;
    node.inputs = {input};
    node.out = output;
    node.layer_index = index;
    node.output_cols = graph.hidden_size;
    if (route_pin_slot >= 0) {
        node.route_pin_slot = route_pin_slot;
        node.route_pin_write = route_pin_write;
    }
    node.tag = prefix + "moe";
    graph.add_node(std::move(node));
    return output;
}

int append_dense(MiniGraph& graph, int input, int index, const CudaDenseGQALayer& layer,
                 const std::string& prefix, int kv_state_slot = -1,
                 int route_pin_slot = -1, bool route_pin_write = false) {
    const auto& cfg = layer.cfg;
    const int normalized = layer.attn_norm_w.data
        ? norm(graph, input, layer.attn_norm_w, graph.hidden_size, cfg.rms_norm_eps,
               prefix + "n1", prefix + "anorm")
        : input;
    const bool mla = cfg.mla.latent_rank > 0;
    const int output_cols = cfg.num_attention_heads * (mla ? cfg.mla.value_dim : cfg.head_dim);
    const int output = graph.new_value(output_cols, prefix + "attn");
    IRNode node;
    node.op = mla ? OpKind::MLA_ATTN_BLOCK : OpKind::GQA_ATTN_BLOCK;
    if (mla) {
        int query_input = normalized;
        if (layer.mla_q_a.data) {
            const int low_rank = linear(graph, normalized, layer.mla_q_a, prefix + "q_a");
            query_input = norm(graph, low_rank, layer.mla_q_a_norm, cfg.mla.query_rank,
                               cfg.rms_norm_eps, prefix + "q_a_norm", prefix + "q_a_norm");
        }
        node.inputs = {linear(graph, query_input, layer.q_proj, prefix + "q"),
                       linear(graph, normalized, layer.mla_kv_a, prefix + "kv_a")};
        if (layer.dsa.active()) {
            node.inputs.push_back(linear(graph, query_input, layer.dsa.wq_b, prefix + "dsa_q"));
            node.inputs.push_back(linear(graph, normalized, layer.dsa.wk, prefix + "dsa_k"));
            node.inputs.push_back(linear(graph, normalized, layer.dsa.weights_proj, prefix + "dsa_w"));
        }
    } else if (layer.kv_source_layer >= 0) {
        node.inputs = {linear(graph, normalized, layer.q_proj, prefix + "q")};
    } else if (!layer.v_proj.data) {
        node.inputs = projections<2>(graph, normalized, {&layer.q_proj, &layer.k_proj}, layer.projection_packs,
                                  {prefix + "qk", prefix + "k"});
    } else {
        node.inputs = projections<3>(graph, normalized, {&layer.q_proj, &layer.k_proj, &layer.v_proj},
                                  layer.projection_packs, {prefix + "qkv", prefix + "k", prefix + "v"});
    }
    if (!mla && layer.full_qk_norm && layer.q_norm_w.data && layer.k_norm_w.data && node.inputs.size() >= 2) {
        const int q_dim = cfg.num_attention_heads * cfg.head_dim;
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        node.inputs[0] = norm(graph, node.inputs[0], layer.q_norm_w, q_dim, cfg.rms_norm_eps,
                              prefix + "q_full_norm", prefix + "q_full_norm");
        node.inputs[1] = norm(graph, node.inputs[1], layer.k_norm_w, kv_dim, cfg.rms_norm_eps,
                              prefix + "k_full_norm", prefix + "k_full_norm");
    }
    node.out = output;
    node.output_cols = output_cols;
    node.layer_index = index;
    node.state_slot = kv_state_slot;
    const bool per_head_qk = !layer.full_qk_norm;
    node.attention = {cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                      cfg.rotary_dims(),
                      cfg.max_seq_len, cfg.rope_theta, cfg.gated_q_attn, cfg.rope_neox,
                      (per_head_qk && layer.q_norm_w.data) ? &layer.q_norm_w : nullptr,
                      (per_head_qk && layer.k_norm_w.data) ? &layer.k_norm_w : nullptr,
                      layer.rope_factors.data ? &layer.rope_factors : nullptr,
                      mla ? cfg.mla.latent_width() : 0};
    node.norm_eps = cfg.rms_norm_eps;
    node.tag = prefix + (mla ? "mla" : "gqa");
    graph.add_node(std::move(node));
    int projected = linear(graph, output, layer.o_proj, prefix + "o", nullptr, false, false,
                           layer.o_bias.data ? &layer.o_bias : nullptr);
    if (layer.attn_post_norm_w.data) {
        projected = norm(graph, projected, layer.attn_post_norm_w, graph.hidden_size, cfg.post_epsilon(),
                         prefix + "attn_post_norm", prefix + "attn_post_norm");
    }
    const int next = residual(graph, input, projected, prefix + "h1", prefix + "add1");
    if (layer.moe_index >= 0 && !layer.dense_post_norm_w.data)
        return append_moe(graph, next, layer.moe_index, prefix, route_pin_slot, route_pin_write);
    int ffn;
    if (layer.dense_post_norm_w.data) {
        const int shared = append_ffn(graph, next, layer, prefix, &layer.dense_post_norm_w, layer.geglu, 1.f, false);
        const int routed = append_moe(graph, next, layer.moe_index, prefix, route_pin_slot, route_pin_write);
        const int routed_norm = norm(graph, routed, layer.routed_post_norm_w, graph.hidden_size, cfg.rms_norm_eps,
                                     prefix + "routed_norm", prefix + "routed_norm");
        const int combined = residual(graph, shared, routed_norm, prefix + "ffn_sum", prefix + "ffn_sum");
        const int post = norm(graph, combined, layer.ffn_post_norm_w, graph.hidden_size, cfg.post_epsilon(),
                              prefix + "ffn_post_norm", prefix + "ffn_post_norm");
        ffn = residual(graph, next, post, prefix + "h2", prefix + "add2",
                       layer.ple_gate.data ? 1.f : layer.output_scale);
    } else {
        if (!layer.ple_gate.data)
            return append_ffn(graph, next, layer, prefix, &layer.ffn_post_norm_w, layer.geglu, layer.output_scale);
        ffn = append_ffn(graph, next, layer, prefix, &layer.ffn_post_norm_w, layer.geglu);
    }
    if (!layer.ple_gate.data) return ffn;
    const int gate = linear(graph, ffn, layer.ple_gate, prefix + "ple_gate", nullptr, false, true);
    IRNode gated;
    gated.op = OpKind::GEMMA_PLE_PROJECT;
    gated.inputs = {gate};
    gated.input_cols = static_cast<int>(layer.ple_projection.shape[1]);
    gated.output_cols = static_cast<int>(layer.ple_projection.shape[0]);
    gated.out = graph.new_value(gated.output_cols, prefix + "ple_proj");
    gated.weight = &layer.ple_projection;
    gated.layer_index = index;
    gated.tag = prefix + "ple_gelu_proj";
    const int update = gated.out;
    graph.add_node(std::move(gated));
    IRNode finish;
    finish.op = OpKind::FUSED_RMSNORM_RESIDUAL;
    finish.inputs = {ffn, update};
    finish.input_cols = finish.output_cols = graph.hidden_size;
    finish.out = graph.new_value(finish.output_cols, prefix + "h2_ple");
    finish.norm_eps = cfg.rms_norm_eps;
    finish.norm_weight = &layer.ple_post_norm;
    finish.output_scale = layer.output_scale;
    finish.tag = prefix + "ple_norm_add";
    const int updated = finish.out;
    graph.add_node(std::move(finish));
    return updated;
}

int append_recurrent(MiniGraph& graph, int input, int index, const CudaGatedDeltaNetLayer& layer,
                     const std::string& prefix, bool preview, int gdn_state_slot = -1,
                     int route_pin_slot = -1, bool route_pin_write = false) {
    const auto& cfg = layer.cfg;
    const int normalized = layer.attn_norm_w.data
        ? norm(graph, input, layer.attn_norm_w, graph.hidden_size, cfg.rms_norm_eps,
               prefix + "n1", prefix + "anorm")
        : input;
    const int output_cols = cfg.num_v_heads * cfg.head_v_dim;
    const int output = graph.new_value(output_cols, prefix + "gdn");
    IRNode node;
    node.op = preview ? OpKind::GDN_PREVIEW_BLOCK : OpKind::GDN_RECURRENT_BLOCK;
    if (preview) {
        node.inputs = projections<2>(graph, normalized, {&layer.qkv_proj, &layer.z_proj},
                                      layer.projection_packs, {prefix + "qkvz", prefix + "z"});
    } else if (layer.z_a_proj.data || layer.a_a_proj.data) {
        const int qkv = linear(graph, normalized, layer.qkv_proj, prefix + "qkv");
        const int z_in = layer.z_a_proj.data ? linear(graph, normalized, layer.z_a_proj, prefix + "z_a") : normalized;
        const int z = linear(graph, z_in, layer.z_proj, prefix + "z");
        const int a_in = layer.a_a_proj.data ? linear(graph, normalized, layer.a_a_proj, prefix + "a_a") : normalized;
        const int a = linear(graph, a_in, layer.a_proj, prefix + "a");
        const int b = linear(graph, normalized, layer.b_proj, prefix + "b");
        node.inputs = {qkv, z, a, b};
    } else {
        node.inputs = projections<4>(graph, normalized, {&layer.qkv_proj, &layer.z_proj, &layer.a_proj, &layer.b_proj},
                                      layer.projection_packs, {prefix + "qkvzab", prefix + "z", prefix + "a", prefix + "b"});
    }
    node.out = output;
    node.output_cols = output_cols;
    node.layer_index = index;
    node.state_slot = gdn_state_slot;
    node.recurrent = {cfg.num_k_heads, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim,
                      cfg.tiled_value_heads, cfg.channel_decay};
    node.norm_eps = cfg.rms_norm_eps;
    node.tag = prefix + "gdn";
    graph.add_node(std::move(node));
    const int projected = linear(graph, output, layer.o_proj, prefix + "o");
    const int next = residual(graph, input, projected, prefix + "h1", prefix + "add1");
    if (layer.moe_index >= 0) return append_moe(graph, next, layer.moe_index, prefix, route_pin_slot, route_pin_write);
    return append_ffn(graph, next, layer, prefix);
}

}  // namespace

void CudaModelWeights::build_loop_plan() {
    std::vector<LoopLayerDesc> descs;
    if (cfg_.qwen4exp.enabled() && !qwen4exp_.layers.empty()) {
        const size_t n = std::min(qwen4exp_.layers.size(), static_cast<size_t>(cfg_.num_layers));
        descs.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& ql = qwen4exp_.layers[i];
            LoopLayerDesc d;
            if (ql.kind == 0) {
                d.has_kv = true;
                d.dense_index = ql.sub_index;
                if (ql.sub_index < dense_layers_.size()) {
                    d.kv_source_layer = dense_layers_[ql.sub_index].kv_source_layer;
                    d.has_shared_kv = d.kv_source_layer >= 0;
                }
            } else if (ql.kind == 1) {
                d.has_gdn = true;
                d.gdn_index = ql.sub_index;
            }
            if (ql.qsa_index >= 0) {
                d.has_qsa = true;
                d.qsa_index = static_cast<size_t>(ql.qsa_index);
            }
            d.has_moe = ql.moe_index >= 0;
            descs.push_back(d);
        }
    } else if (!layer_kinds_.empty() && layer_indices_.size() >= layer_kinds_.size()) {
        const size_t n = std::min(layer_kinds_.size(), static_cast<size_t>(cfg_.num_layers));
        descs.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            LoopLayerDesc d;
            const int kind = layer_kinds_[i];
            const size_t sub = layer_indices_[i];
            if (kind == 0) {
                d.has_kv = true;
                d.dense_index = sub;
                if (sub < dense_layers_.size()) {
                    d.kv_source_layer = dense_layers_[sub].kv_source_layer;
                    d.has_shared_kv = d.kv_source_layer >= 0;
                    d.has_moe = dense_layers_[sub].moe_index >= 0;
                }
            } else if (kind == 1) {
                d.has_gdn = true;
                d.gdn_index = sub;
                if (sub < gdn_layers_.size()) {
                    d.has_moe = gdn_layers_[sub].moe_index >= 0;
                }
            } else {
                d.has_moe = true;
            }
            descs.push_back(d);
        }
    }
    if (descs.empty() && loop_spec_.active()) {
        loop_plan_ = {};
        loop_plan_.spec = loop_spec_;
        return;
    }
    loop_plan_ = LoopPlan::build(loop_spec_, descs);
}

void CudaModelWeights::rebuild_ir() {
    if (cfg_.deepseek_v4.enabled() && loop_spec_.active()) {
        throw std::invalid_argument("Loop transformer is not supported for deepseek_v4");
    }
    build_loop_plan();
    if (cfg_.qwen4exp.enabled() || cfg_.deepseek_v4.enabled()) {
        MiniGraph stub;
        stub.hidden_size = cfg_.dense.hidden_size;
        stub.input_value = stub.new_value(stub.hidden_size, cfg_.deepseek_v4.enabled() ? "deepseek_v4_in" : "qwen4exp_in");
        stub.output_value = stub.input_value;
        raw_ir_graph_ = stub;
        fused_ir_graph_ = stub;
        preview_ir_graph_ = {};
        preview_fused_ir_graph_ = {};
        if (has_native_mtp()) mtp_.graph = stub;
        return;
    }
    MiniGraph graph;
    graph.hidden_size = static_cast<int>(lm_head_w_.shape[1]);
    graph.final_logit_softcapping = cfg_.final_logit_softcapping;
    graph.logit_multiplier = cfg_.logit_multiplier;
    if (gemma_inputs_.token_embeddings.data) {
        graph.gemma_inputs = {&gemma_inputs_.token_embeddings, &gemma_inputs_.projection, &gemma_inputs_.norm};
        graph.gemma_input_eps = cfg_.dense.rms_norm_eps;
    }
    auto append_trunk = [&](MiniGraph& plan, bool preview) {
        plan.input_value = plan.new_value(plan.hidden_size, "hidden_in");
        int hidden = plan.input_value;
        if (embedding_norm_w_.data)
            hidden = norm(plan, hidden, embedding_norm_w_, plan.hidden_size, cfg_.dense.rms_norm_eps,
                          "embedding_norm", "embedding_norm");
        if (!loop_plan_.enabled()) {
            for (int i = 0; i < cfg_.num_layers; ++i) {
                const auto index = static_cast<int>(layer_indices_[i]);
                const std::string prefix = "L" + std::to_string(i) + "_";
                const size_t first_node = plan.nodes.size();
                if (layer_kinds_[i] == 0) hidden = append_dense(plan, hidden, index, dense_layers_[index], prefix);
                else if (layer_kinds_[i] == 1) hidden = append_recurrent(plan, hidden, index, gdn_layers_[index], prefix, preview);
                else hidden = append_moe(plan, hidden, index, prefix);
                if (i < cfg_.deepstack_layers) plan.nodes.back().deepstack_index = i;
                if (stage_.has_layer(i)) {
                    for (size_t n = first_node; n < plan.nodes.size(); ++n) plan.nodes[n].weight_stage = i;
                }
            }
        } else {
            size_t base_kv = 0;
            for (const auto& l : dense_layers_) if (l.kv_source_layer < 0) ++base_kv;
            int h_ref = -1;
            for (const auto& step : loop_plan_.steps) {
                const int i = step.physical_layer;
                const auto index = static_cast<int>(layer_indices_[static_cast<size_t>(i)]);
                const std::string prefix = (step.pass_idx == 0)
                    ? ("L" + std::to_string(i) + "_")
                    : ("L" + std::to_string(i) + "_p" + std::to_string(step.pass_idx) + "_");
                if (step.is_loop_block_start && step.pass_idx >= 1) h_ref = hidden;
                const size_t first_node = plan.nodes.size();
                int kv_slot = -1;
                int gdn_slot = -1;
                if (step.pass_idx >= 1) {
                    if (step.kv_slot >= 0) {
                        kv_slot = static_cast<int>(dense_layers_.size()) +
                                  (step.kv_slot - static_cast<int>(base_kv));
                    }
                    if (step.gdn_slot >= 0) gdn_slot = step.gdn_slot;
                }
                if (layer_kinds_[static_cast<size_t>(i)] == 0)
                    hidden = append_dense(plan, hidden, index, dense_layers_[index], prefix,
                                          kv_slot, step.route_pin_slot, step.route_pin_write);
                else if (layer_kinds_[static_cast<size_t>(i)] == 1)
                    hidden = append_recurrent(plan, hidden, index, gdn_layers_[index], prefix, preview,
                                              gdn_slot, step.route_pin_slot, step.route_pin_write);
                else
                    hidden = append_moe(plan, hidden, index, prefix,
                                        step.route_pin_slot, step.route_pin_write);
                if (step.pass_idx == 0 && i < cfg_.deepstack_layers)
                    plan.nodes.back().deepstack_index = i;
                if (step.is_loop_block_end && step.pass_idx >= 1 && step.blend_lambda != 1.0f) {
                    if (h_ref < 0) throw std::logic_error("Loop block end missing saved h_ref");
                    const int blend_out = plan.new_value(plan.hidden_size, prefix + "loop_blend");
                    IRNode blend;
                    blend.op = OpKind::LOOP_AFFINE_BLEND;
                    blend.inputs = {h_ref, hidden};
                    blend.out = blend_out;
                    blend.input_cols = blend.output_cols = plan.hidden_size;
                    blend.blend_lambda = step.blend_lambda;
                    blend.blend_eps = cfg_.dense.rms_norm_eps > 0.0f ? cfg_.dense.rms_norm_eps : 1e-6f;
                    blend.tag = prefix + "loop_blend";
                    plan.add_node(std::move(blend));
                    hidden = blend_out;
                }
                if (stage_.has_layer(i)) {
                    for (size_t n = first_node; n < plan.nodes.size(); ++n) plan.nodes[n].weight_stage = i;
                }
            }
        }
        const int normalized = norm(plan, hidden, final_norm_w_, plan.hidden_size, cfg_.dense.rms_norm_eps,
                                    "final_norm", "fnorm");
        plan.output_value = linear(plan, normalized, lm_head_w_, "lm_head", nullptr, true);
        plan.stats.raw_nodes = plan.stats.opt_nodes = static_cast<int>(plan.nodes.size());
        return normalized;
    };
    const int normalized = append_trunk(graph, false);
    preview_ir_graph_ = {};
    preview_fused_ir_graph_ = {};
    if (cfg_.block_diffusion.block_size) {
        preview_ir_graph_.hidden_size = graph.hidden_size;
        preview_ir_graph_.block_preview = true;
        preview_ir_graph_.moe_coreset_top_p = cfg_.block_diffusion.coreset_top_p;
        append_trunk(preview_ir_graph_, true);
        preview_fused_ir_graph_ = preview_ir_graph_;
        optimize_graph(preview_fused_ir_graph_);
    }
    if (has_native_mtp()) {
        graph.nextn_hidden = normalized;
        MiniGraph draft;
        draft.hidden_size = graph.hidden_size;
        draft.input_value = draft.new_value(draft.hidden_size, "nextn_input");
        const int layer = static_cast<int>(layer_indices_.back());
        const int next = append_dense(draft, draft.input_value, layer, dense_layers_[layer], "nextn_");
        draft.nextn_hidden = norm(draft, next, mtp_.head_norm, draft.hidden_size,
                                  cfg_.dense.rms_norm_eps, "nextn_hidden", "nextn_norm");
        draft.output_value = linear(draft, draft.nextn_hidden,
            mtp_.draft_head_q4.data ? mtp_.draft_head_q4 : mtp_.head, "nextn_head", nullptr, true);
        optimize_graph(draft);
        mtp_.graph = std::move(draft);
    }
    raw_ir_graph_ = std::move(graph);
    fused_ir_graph_ = raw_ir_graph_;
    optimize_graph(fused_ir_graph_);
}
#endif

}  // namespace fusionrt
