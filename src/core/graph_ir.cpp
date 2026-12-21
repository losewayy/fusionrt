#include "fusionrt/graph_ir.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>
#include <sstream>
#include <unordered_map>

namespace fusionrt {

int MiniGraph::new_value(int cols, std::string name) {
    int id = static_cast<int>(values.size());
    values.push_back(ValueMeta{id, cols, std::move(name)});
    return id;
}

int MiniGraph::add_node(IRNode node) {
    node.id = static_cast<int>(nodes.size());
    node.alive = true;
    nodes.push_back(std::move(node));
    return nodes.back().id;
}

void MiniGraph::compact_dead_nodes() {
    std::vector<IRNode> kept;
    kept.reserve(nodes.size());
    for (auto& n : nodes) {
        if (n.alive) {
            n.id = static_cast<int>(kept.size());
            kept.push_back(std::move(n));
        }
    }
    nodes = std::move(kept);
}

namespace {

bool linear_weight(const Tensor* w, int64_t rows, int cols) {
    return w && w->data && w->ndim == 2 && w->shape[0] == rows && w->shape[1] == cols &&
           (w->dtype == DType::F32 || w->dtype == DType::F16 || w->dtype == DType::BF16 ||
            (dtype_is_quantized(w->dtype) && w->dtype != DType::Q8_1)) &&
           w->is_contiguous() && w->nbytes() != 0;
}

bool gated_linear_weight(const Tensor* w) {
    return supports_ir_q8_1_weight(w) ||
           (w && w->dtype == DType::PTQ1_0 && w->hadamard_block == 1024 &&
            w->ndim == 2 && w->shape[1] % w->hadamard_block == 0);
}

bool norm_weight(const Tensor* w, int cols) {
    return w && w->data && w->dtype == DType::F32 && w->numel() == cols &&
           w->is_contiguous() && w->nbytes() != 0;
}

}  // namespace

void MiniGraph::validate() const {
    const auto valid = [&](int value) { return value >= 0 && static_cast<size_t>(value) < values.size(); };
    if (!valid(input_value) || !valid(output_value) || hidden_size <= 0 ||
        values[input_value].cols != hidden_size || nextn_hidden < -1 ||
        (nextn_hidden >= 0 && (!valid(nextn_hidden) || values[nextn_hidden].cols != hidden_size)))
        throw std::invalid_argument("Invalid graph entry, output or hidden width");
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i].id < 0 || static_cast<size_t>(values[i].id) != i || values[i].cols <= 0)
            throw std::invalid_argument("Invalid graph value");
    }
    const auto& gemma = gemma_inputs;
    int ple_width = 0;
    int64_t ple_cols = 0;
    if (gemma.token_embeddings || gemma.projection || gemma.norm) {
        if (!gemma.norm || !gemma.token_embeddings || !gemma.projection ||
            !std::in_range<int>(gemma.norm->shape[0]) ||
            !std::in_range<int>(gemma.token_embeddings->shape[0]) ||
            !std::in_range<int>(gemma.token_embeddings->shape[1]))
            throw std::invalid_argument("Invalid graph per-layer embeddings");
        ple_width = static_cast<int>(gemma.norm->shape[0]);
        ple_cols = gemma.token_embeddings->shape[1];
        if (ple_width <= 0 || ple_cols <= 0 || ple_cols % ple_width ||
            !norm_weight(gemma.norm, ple_width) ||
            !linear_weight(gemma.token_embeddings, gemma.token_embeddings->shape[0], static_cast<int>(ple_cols)) ||
            !linear_weight(gemma.projection, ple_cols, hidden_size))
            throw std::invalid_argument("Invalid graph per-layer embedding layout");
    }

    std::vector<bool> produced(values.size());
    std::vector<bool> packed(values.size());
    produced[input_value] = true;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        if (!node.alive) continue;
        const auto require = [&](bool ok) {
            if (!ok) throw std::invalid_argument("Invalid graph node " + std::to_string(i) +
                                                 " (" + op_kind_name(node.op) + "): " + node.tag);
        };
        const auto arity = node.inputs.size();
        require(node.id >= 0 && static_cast<size_t>(node.id) == i && arity >= 1 &&
                arity <= node.input_offsets.size() && valid(node.out) &&
                values[node.out].cols == node.output_cols);
        const bool offsets = node.op == OpKind::GQA_ATTN_BLOCK || node.op == OpKind::GDN_RECURRENT_BLOCK ||
            node.op == OpKind::GDN_PREVIEW_BLOCK;
        for (size_t j = 0; j < arity; ++j) {
            const int input = node.inputs[j];
            require(valid(input) && produced[input]);
            const int offset = node.input_offsets[j];
            require(offset >= 0 && offset < values[input].cols && (offsets || offset == 0));
            if (packed[input]) {
                require((node.op == OpKind::LINEAR || node.op == OpKind::SHARED_Q8_PROJECTIONS) &&
                        supports_ir_q8_1_weight(node.weight));
            }
        }
        const auto fits = [&](size_t j, int64_t width) {
            return width > 0 && width <= values[node.inputs[j]].cols - node.input_offsets[j];
        };
        const auto width = [&](size_t j, int64_t expected) { return values[node.inputs[j]].cols == expected; };
        const bool add_norm = node.op == OpKind::FUSED_ADD_RMSNORM ||
                              node.op == OpKind::FUSED_ADD_RMSNORM_LINEAR;
        const bool shared = node.op == OpKind::SHARED_Q8_PROJECTIONS;
        const bool linear = shared || node.op == OpKind::LINEAR || node.op == OpKind::FUSED_RMSNORM_LINEAR ||
                            node.op == OpKind::FUSED_ADD_RMSNORM_LINEAR || node.op == OpKind::SWIGLU_Q8_LINEAR ||
                            node.op == OpKind::GEGLU_Q8_LINEAR || node.op == OpKind::GEMMA_PLE_PROJECT;
        require(add_norm == (node.residual_out >= 0) && shared == (node.secondary_out >= 0) &&
                shared == (node.secondary_weight != nullptr) &&
                (!node.output_logits || (linear && node.out == output_value)));
        if (linear) require(linear_weight(node.weight, node.output_cols, node.input_cols));
        if (node.packed_weight)
            require(linear_weight(node.packed_weight, node.packed_weight->shape[0], node.input_cols) &&
                    node.packed_weight->shape[0] <= INT_MAX &&
                    node.weight && node.packed_weight->dtype == node.weight->dtype);
        if (node.share_quantized_activation)
            require((node.op == OpKind::RMSNORM || node.op == OpKind::FUSED_ADD_RMSNORM) &&
                    node.input_cols > 0 && node.input_cols % 256 == 0 &&
                    node.out != nextn_hidden && node.out != output_value);
        switch (node.op) {
        case OpKind::RMSNORM:
        case OpKind::FUSED_ADD_RMSNORM:
        case OpKind::FUSED_RMSNORM_LINEAR:
        case OpKind::FUSED_ADD_RMSNORM_LINEAR:
            require(arity == (add_norm ? 2u : 1u) && width(0, node.input_cols) &&
                    (!add_norm || width(1, node.input_cols)) && (linear || node.output_cols == node.input_cols) &&
                    norm_weight(node.norm_weight, node.input_cols) && std::isfinite(node.norm_eps) && node.norm_eps >= 0);
            break;
        case OpKind::SHARED_Q8_PROJECTIONS:
            require(valid(node.secondary_out) && node.weight->dtype == DType::Q4_A &&
                    node.secondary_weight->dtype == DType::Q8_A &&
                    linear_weight(node.secondary_weight, values[node.secondary_out].cols, node.input_cols));
            [[fallthrough]];
        case OpKind::LINEAR:
            require(arity == 1 && width(0, node.input_cols));
            break;
        case OpKind::FUSED_RMSNORM_RESIDUAL:
            require(norm_weight(node.norm_weight, node.output_cols) &&
                    std::isfinite(node.norm_eps) && node.norm_eps >= 0);
            [[fallthrough]];
        case OpKind::ADD_RESIDUAL:
            require(arity == 2 && width(0, node.output_cols) && width(1, node.output_cols) &&
                    std::isfinite(node.output_scale));
            break;
        case OpKind::SWIGLU_INTERLEAVED:
        case OpKind::GEGLU_INTERLEAVED:
            require((arity == 1 && width(0, 2LL * node.output_cols)) ||
                    (arity == 2 && width(0, node.output_cols) && width(1, node.output_cols)));
            break;
        case OpKind::SWIGLU_Q8_LINEAR:
        case OpKind::GEGLU_Q8_LINEAR:
            require(arity == 1 && width(0, 2LL * node.input_cols) && gated_linear_weight(node.weight));
            break;
        case OpKind::GQA_ATTN_BLOCK:
        case OpKind::MLA_ATTN_BLOCK: {
            const auto& a = node.attention;
            const bool mla = node.op == OpKind::MLA_ATTN_BLOCK;
            require(node.layer_index >= 0 && a.head_dim > 0 && a.query_heads > 0 && a.kv_heads > 0 &&
                    a.query_heads % a.kv_heads == 0 && a.max_context > 0 &&
                    a.rotary_dims >= 0 && a.rotary_dims <= a.head_dim && a.rotary_dims % 2 == 0 &&
                    (!a.query_norm || norm_weight(a.query_norm, a.head_dim)) &&
                    (!a.key_norm || norm_weight(a.key_norm, a.head_dim)) &&
                    (!a.rotary_factors || norm_weight(a.rotary_factors, a.rotary_dims / 2)));
            const int64_t q = int64_t{a.query_heads} * a.head_dim;
            const int64_t kv = int64_t{a.kv_heads} * a.head_dim;
            if (mla) require((arity == 2 || arity == 5) && width(0, q) && a.latent_width > 0 && width(1, a.latent_width));
            else require(arity <= 3 && q == node.output_cols && fits(0, a.gated ? 2 * q : q) &&
                         (arity < 2 || fits(1, kv)) && (arity < 3 || fits(2, kv)));
            break;
        }
        case OpKind::GDN_RECURRENT_BLOCK:
        case OpKind::GDN_PREVIEW_BLOCK: {
            const auto& r = node.recurrent;
            const bool preview = node.op == OpKind::GDN_PREVIEW_BLOCK;
            require(arity == (preview ? 2 : 4) && node.layer_index >= 0 && r.key_heads > 0 && r.key_dim > 0 &&
                    r.value_heads > 0 && r.value_dim > 0 && r.value_heads % r.key_heads == 0);
            const int64_t k = int64_t{r.key_heads} * r.key_dim;
            const int64_t v = int64_t{r.value_heads} * r.value_dim;
            require(k <= INT_MAX && v == node.output_cols && fits(0, 2 * k + v) &&
                    fits(1, v) && (preview || (fits(2, r.channel_decay ? v : r.value_heads) && fits(3, r.value_heads))));
            break;
        }
        case OpKind::MOE_FFN_BLOCK:
            require(arity == 1 && node.layer_index >= 0 && width(0, node.output_cols));
            break;
        case OpKind::GEMMA_PLE_PROJECT:
            require(arity == 1 && node.layer_index >= 0 && node.input_cols == ple_width &&
                    width(0, ple_width) && (int64_t{node.layer_index} + 1) * ple_width <= ple_cols);
            break;
        case OpKind::LOOP_AFFINE_BLEND:
            require(arity == 2 && node.output_cols > 0 &&
                    width(0, node.output_cols) && width(1, node.output_cols) &&
                    std::isfinite(node.blend_lambda) && node.blend_lambda > 0.0f &&
                    std::isfinite(node.blend_eps) && node.blend_eps >= 0.0f);
            break;
        default:
            require(false);
        }
        const auto produce = [&](int value, int cols) {
            require(valid(value) && !produced[value] && values[value].cols == cols);
            produced[value] = true;
        };
        produce(node.out, node.output_cols);
        if (add_norm) produce(node.residual_out, node.input_cols);
        if (shared) produce(node.secondary_out, values[node.secondary_out].cols);
        packed[node.out] = node.share_quantized_activation;
    }
    if (!produced[output_value] || (nextn_hidden >= 0 && !produced[nextn_hidden]))
        throw std::invalid_argument("Graph output has no producer");
}

std::string MiniGraph::summary() const {
    std::ostringstream oss;
    oss << "MiniGraph(raw=" << stats.raw_nodes
        << " -> opt=" << stats.opt_nodes
        << ", sibling_merges=" << stats.sibling_merges
        << ", norm_linear=" << stats.norm_linear_fusions
        << ", add_norm_linear=" << stats.add_norm_linear_fusions << ")";
    return oss.str();
}

namespace {

std::vector<int> compute_use_counts(const MiniGraph& g) {
    std::vector<int> uses(g.values.size(), 0);
    for (const auto& n : g.nodes) {
        if (!n.alive) continue;
        for (int vid : n.inputs) {
            if (vid >= 0 && vid < static_cast<int>(uses.size())) uses[vid]++;
        }
    }
    if (g.output_value >= 0 && g.output_value < static_cast<int>(uses.size())) {
        uses[g.output_value]++;
    }
    if (g.nextn_hidden >= 0) uses[g.nextn_hidden]++;
    return uses;
}

void replace_value_uses_after(MiniGraph& g, size_t start_idx, int old_val, int new_val) {
    for (size_t i = start_idx; i < g.nodes.size(); ++i) {
        if (!g.nodes[i].alive) continue;
        for (int& v : g.nodes[i].inputs) {
            if (v == old_val) v = new_val;
        }
    }
    if (g.output_value == old_val) g.output_value = new_val;
}

}  // namespace

void optimize_graph(MiniGraph& g) {
    g.validate();
    int alive0 = 0;
    for (const auto& n : g.nodes) {
        if (n.alive) ++alive0;
    }
    g.stats.raw_nodes = alive0;

    // Merge contiguous projections whose consumers can read packed row slices.
    const auto initial_uses = compute_use_counts(g);
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        auto& first = g.nodes[i];
        if (!first.alive || !first.packed_weight) continue;
        size_t end = i + 1;
        while (end < g.nodes.size() && g.nodes[end].weight_stage == first.weight_stage &&
               g.nodes[end].packed_weight == first.packed_weight &&
               g.nodes[end].inputs == first.inputs) ++end;
        if (end == i + 1) continue;

        // A different packed group can precede the attention/recurrent node.
        size_t consumer_index = end;
        while (consumer_index < g.nodes.size() && g.nodes[consumer_index].op == OpKind::LINEAR) ++consumer_index;
        if (consumer_index == g.nodes.size()) continue;
        auto& block = g.nodes[consumer_index];
        if (block.op != OpKind::GQA_ATTN_BLOCK && block.op != OpKind::GDN_RECURRENT_BLOCK &&
            block.op != OpKind::GDN_PREVIEW_BLOCK) continue;

        bool valid = true;
        for (size_t j = i; j < end; ++j) {
            const int value = g.nodes[j].out;
            valid &= initial_uses[value] == 1 &&
                     std::find(block.inputs.begin(), block.inputs.end(), value) != block.inputs.end();
        }
        if (!valid) continue;
        const int cols = static_cast<int>(first.packed_weight->shape[0]);
        int64_t projected = 0;
        for (size_t j = i; j < end; ++j) projected += g.nodes[j].output_cols;
        if (projected != cols) continue;
        const int packed = g.new_value(cols, first.tag + "_packed");
        int offset = 0;
        for (size_t j = i; j < end; ++j) {
            auto& node = g.nodes[j];
            const auto slot = std::find(block.inputs.begin(), block.inputs.end(), node.out) - block.inputs.begin();
            block.inputs[slot] = packed;
            block.input_offsets[slot] = offset;
            offset += node.output_cols;
            if (j != i) node.alive = false;
        }
        first.weight = first.packed_weight;
        first.output_cols = cols;
        first.out = packed;
        first.tag += "_merged";
        ++g.stats.sibling_merges;
    }

    // Pass 2: Fold RMSNORM -> LINEAR into FUSED_RMSNORM_LINEAR
    {
        auto uses = compute_use_counts(g);
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            IRNode& norm = g.nodes[i];
            if (!norm.alive || norm.op != OpKind::RMSNORM ||
                norm.state_slot >= 0 || norm.route_pin_slot >= 0 || norm.route_pin_write) continue;
            int norm_out = norm.out;
            if (norm_out < 0 || uses[norm_out] != 1) continue;
            for (size_t j = i + 1; j < g.nodes.size(); ++j) {
                IRNode& lin = g.nodes[j];
                if (!lin.alive) continue;
                if (lin.op == OpKind::LOOP_AFFINE_BLEND) break;
                if (lin.op != OpKind::LINEAR) continue;
                if (lin.weight_stage == norm.weight_stage && !lin.bias && lin.inputs.size() == 1 && lin.inputs[0] == norm_out) {
                    lin.op = OpKind::FUSED_RMSNORM_LINEAR;
                    lin.inputs[0] = norm.inputs[0];
                    lin.norm_weight = norm.norm_weight;
                    lin.norm_eps = norm.norm_eps;
                    norm.alive = false;
                    g.stats.norm_linear_fusions++;
                    break;
                }
            }
        }
    }

    for (auto& norm : g.nodes) {
        if (!norm.alive || norm.op != OpKind::RMSNORM || norm.out == g.nextn_hidden ||
            norm.out == g.output_value || norm.input_cols <= 0 || norm.input_cols % 256 != 0) continue;
        int consumers = 0;
        bool supported = true;
        for (const auto& node : g.nodes) {
            if (!node.alive || std::find(node.inputs.begin(), node.inputs.end(), norm.out) == node.inputs.end()) continue;
            ++consumers;
            supported &= node.op == OpKind::LINEAR && supports_ir_q8_1_weight(node.weight);
        }
        norm.share_quantized_activation = supported && consumers > 1;
    }

    // Pass 3: Fold ADD_RESIDUAL(a, b -> v_res) + FUSED_RMSNORM_LINEAR(v_res -> y)
    // into FUSED_ADD_RMSNORM_LINEAR(a, b -> y, aux_out = v_res_upd) when no other reader precedes FUSED_RMSNORM_LINEAR
    {
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            IRNode& add = g.nodes[i];
            if (!add.alive || add.op != OpKind::ADD_RESIDUAL || add.output_scale != 1.0f || add.deepstack_index >= 0 ||
                add.state_slot >= 0 || add.route_pin_slot >= 0 || add.route_pin_write) continue;
            int v_res = add.out;
            int first_use_idx = -1;
            for (size_t j = i + 1; j < g.nodes.size(); ++j) {
                const IRNode& c = g.nodes[j];
                if (!c.alive) continue;
                if (c.op == OpKind::LOOP_AFFINE_BLEND) break;
                bool reads_v = std::find(c.inputs.begin(), c.inputs.end(), v_res) != c.inputs.end();
                if (reads_v) {
                    first_use_idx = static_cast<int>(j);
                    break;
                }
            }
            if (first_use_idx < 0) continue;
            IRNode& fus = g.nodes[static_cast<size_t>(first_use_idx)];
            if (add.weight_stage != fus.weight_stage ||
                (fus.op != OpKind::FUSED_RMSNORM_LINEAR && !fus.share_quantized_activation) ||
                fus.inputs.size() != 1 || fus.inputs[0] != v_res) {
                continue;
            }
            // Ensure add inputs are distinct from updated residual target
            int v_res_upd = g.new_value(g.values[static_cast<size_t>(v_res)].cols, g.values[static_cast<size_t>(v_res)].name + "_upd");
            fus.op = fus.share_quantized_activation ? OpKind::FUSED_ADD_RMSNORM : OpKind::FUSED_ADD_RMSNORM_LINEAR;
            fus.inputs = add.inputs;  // {res_a, res_b}
            fus.residual_out = v_res_upd;
            add.alive = false;
            replace_value_uses_after(g, static_cast<size_t>(first_use_idx) + 1, v_res, v_res_upd);
            g.stats.add_norm_linear_fusions++;
        }
    }

    auto uses = compute_use_counts(g);
    for (size_t i = 1; i < g.nodes.size(); ++i) {
        IRNode& act = g.nodes[i - 1];
        IRNode& lin = g.nodes[i];
        const bool geglu = act.op == OpKind::GEGLU_INTERLEAVED;
        if (!act.alive || (act.op != OpKind::SWIGLU_INTERLEAVED && !geglu) || act.inputs.size() != 1 || uses[act.out] != 1 ||
            act.state_slot >= 0 || act.route_pin_slot >= 0 || act.route_pin_write ||
            !lin.alive || lin.weight_stage != act.weight_stage || lin.op != OpKind::LINEAR || lin.inputs.size() != 1 ||
            lin.inputs[0] != act.out || lin.input_cols != act.output_cols || !gated_linear_weight(lin.weight)) continue;
        lin.op = geglu ? OpKind::GEGLU_Q8_LINEAR : OpKind::SWIGLU_Q8_LINEAR;
        lin.inputs[0] = act.inputs[0];
        act.alive = false;
    }

    g.compact_dead_nodes();
    std::vector<bool> quantized(g.values.size());
    for (const auto& node : g.nodes) {
        if (node.alive && node.share_quantized_activation) quantized[node.out] = true;
    }
    for (size_t i = 1; i < g.nodes.size(); ++i) {
        auto& a = g.nodes[i - 1];
        auto& b = g.nodes[i];
        if (!a.alive || !b.alive || a.op != OpKind::LINEAR || b.op != OpKind::LINEAR ||
            a.weight_stage != b.weight_stage || a.inputs != b.inputs || !quantized[a.inputs[0]] ||
            a.state_slot != b.state_slot || a.route_pin_slot != b.route_pin_slot || a.route_pin_write != b.route_pin_write ||
            a.weight->dtype != DType::Q4_A || b.weight->dtype != DType::Q8_A ||
            a.output_cols < 4096 || b.output_cols > 64) continue;
        a.op = OpKind::SHARED_Q8_PROJECTIONS;
        a.secondary_weight = b.weight;
        a.secondary_out = b.out;
        b.alive = false;
    }

    g.compact_dead_nodes();
    g.stats.opt_nodes = static_cast<int>(g.nodes.size());
    g.validate();
}

}  // namespace fusionrt
