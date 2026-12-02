#pragma once

#include "fusionrt/graph_ir.h"

#include <optional>
#include <utility>

namespace fusionrt {

inline bool cuda_ir_can_split(const MiniGraph& graph, int cut, int boundary) {
    const auto valid_value = [&](int id) { return id >= 0 && static_cast<size_t>(id) < graph.values.size(); };
    if (cut <= 0 || static_cast<size_t>(cut) >= graph.nodes.size() || !valid_value(boundary) ||
        boundary == graph.input_value || !valid_value(graph.input_value) ||
        graph.values[boundary].cols != graph.hidden_size)
        return false;

    // The suffix starts with just the copied activation. Every other input
    // must be produced by an earlier live suffix node.
    std::vector<bool> available(graph.values.size());
    const auto& producer = graph.nodes[cut - 1];
    if (!producer.alive || producer.out != boundary || producer.output_cols != graph.hidden_size ||
        (producer.op != OpKind::MOE_FFN_BLOCK && producer.op != OpKind::ADD_RESIDUAL))
        return false;
    available[boundary] = true;
    for (size_t i = cut; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        if (!node.alive) continue;
        for (const int id : node.inputs) {
            if (!valid_value(id) || !available[id]) return false;
        }
        for (const int id : {node.out, node.residual_out, node.secondary_out}) {
            if (id == -1) continue;
            if (!valid_value(id)) return false;
            available[id] = true;
        }
    }
    return valid_value(graph.output_value) && available[graph.output_value];
}

template<class ExpertResident, class CanSplit>
std::optional<std::pair<int, int>> find_cuda_graph_prefix(const MiniGraph& graph,
                                                         ExpertResident expert_resident, CanSplit can_split) {
    // PLE needs the original input activation as well as the boundary.
    if (graph.gemma_inputs.token_embeddings) return std::nullopt;
    const auto prove = [&](int cut, int hidden) -> std::optional<std::pair<int, int>> {
        if (can_split(cut, hidden)) return {{cut, hidden}};
        return std::nullopt;
    };
    std::optional<std::pair<int, int>> moe_prefix;
    int last = -1;
    for (int i = 0; i < static_cast<int>(graph.nodes.size()); ++i) {
        const auto& node = graph.nodes[i];
        if (!node.alive) continue;
        if (node.weight_stage >= 0) {
            if (last >= 0) return prove(last + 1, graph.nodes[last].out);
            return std::nullopt;
        }
        if (node.op == OpKind::MOE_FFN_BLOCK) {
            if (!expert_resident(node)) {
                if (moe_prefix) {
                    if (auto prefix = prove(moe_prefix->first, moe_prefix->second)) return prefix;
                }
                if (graph.block_preview && node.inputs.size() == 1) return prove(i, node.inputs.front());
                return std::nullopt;
            }
            moe_prefix = {i + 1, node.out};
        }
        last = i;
    }
    return std::nullopt;
}

}  // namespace fusionrt
