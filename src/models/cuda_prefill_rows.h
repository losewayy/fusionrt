#pragma once

#include "fusionrt/graph_ir.h"
#include "fusionrt/model_types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cost_model.h"
#include <optional>
#include <span>

namespace fusionrt {

// The layered trunk tiles attention and recurrence first. MoE keeps the
// full matrix for longer, and can reuse the embedding only when it tiles.
// Eager and borrowed scratch must describe the same live tensors.
struct CudaPrefillRows {
    size_t attention;
    size_t experts;
    size_t hidden_copies;
};

// Checkpoints and the final chunk can be narrower than the planned frame.
// Those partial tiles use FP32 even when the full frame supports BF16.
inline constexpr size_t prefill_residual_column_bytes(size_t rows, bool bf16) {
    if (!bf16) return rows * sizeof(float);
    const size_t tail = std::min(rows, size_t{kMoePrefillLayerTileRows - 1});
    return std::max(rows * sizeof(uint16_t), tail * sizeof(float));
}

inline constexpr CudaPrefillRows cuda_prefill_rows(size_t rows, bool layered_prefill) {
    const auto tile = layered_prefill ? std::min(rows, size_t{kMoePrefillLayerTileRows}) : rows;
    if (layered_prefill && rows > kMoePrefillUntiledRows) return {tile, tile, 1};
    return {tile, rows, 2};
}

struct CudaPrefillTail {
    int first_node;
    int hidden;
};

namespace prefill_rows_detail {

// Only operators with no side effects outside their activation buffers are movable.
// Shared GQA is checked separately against the producer of its session KV.
inline bool row_local(OpKind op) {
    switch (op) {
        case OpKind::RMSNORM:
        case OpKind::LINEAR:
        case OpKind::FUSED_RMSNORM_LINEAR:
        case OpKind::ADD_RESIDUAL:
        case OpKind::FUSED_ADD_RMSNORM_LINEAR:
        case OpKind::SWIGLU_INTERLEAVED:
        case OpKind::SWIGLU_Q8_LINEAR:
        case OpKind::FUSED_ADD_RMSNORM:
        case OpKind::SHARED_Q8_PROJECTIONS:
        case OpKind::GEGLU_INTERLEAVED:
        case OpKind::GEGLU_Q8_LINEAR:
        case OpKind::GEMMA_PLE_PROJECT:
        case OpKind::FUSED_RMSNORM_RESIDUAL:
            return true;
        default:
            return false;
    }
}

}  // namespace prefill_rows_detail

// Analyze the validated execution graph, not the model's nominal layer order.
inline std::optional<CudaPrefillTail> plan_cuda_prefill_tail(
    const MiniGraph& graph, std::span<const CudaDenseGQALayer> dense) {
    if (graph.block_preview || graph.nextn_hidden >= 0) return std::nullopt;

    int last_required = -1;
    int last_shared = -1;
    bool has_logits = false;
    std::vector<bool> written(dense.size());
    for (int i = 0; i < static_cast<int>(graph.nodes.size()); ++i) {
        const auto& node = graph.nodes[i];
        if (!node.alive) continue;
        has_logits |= node.output_logits;
        bool local = prefill_rows_detail::row_local(node.op);
        if (node.op == OpKind::GQA_ATTN_BLOCK && static_cast<size_t>(node.layer_index) < dense.size()) {
            const auto& layer = dense[node.layer_index];
            const int source = layer.kv_source_layer;
            if (source < 0) {
                written[node.layer_index] = node.inputs.size() >= 2 && layer.cfg.mla.latent_rank == 0;
            } else if (static_cast<size_t>(source) < dense.size() && written[source] && node.inputs.size() == 1) {
                const auto& owner = dense[source].cfg;
                local = owner.head_dim == node.attention.head_dim &&
                        owner.num_key_value_heads == node.attention.kv_heads &&
                        owner.max_seq_len >= node.attention.max_context;
                if (local) last_shared = i;
            }
        }
        if (!local || node.deepstack_index >= 0) last_required = i;
    }
    if (!has_logits || last_shared <= last_required) return std::nullopt;

    std::vector<bool> live(graph.values.size());
    int live_count = 0;
    const auto set_live = [&](int id, bool needed) {
        if (id < 0 || live[id] == needed) return;
        live[id] = needed;
        live_count += needed ? 1 : -1;
    };
    set_live(graph.output_value, true);
    std::optional<CudaPrefillTail> tail;
    for (int i = static_cast<int>(graph.nodes.size()) - 1; i > last_required; --i) {
        const auto& node = graph.nodes[i];
        if (!node.alive) continue;
        // A completed FP32 residual gives the suffix a single live-in and does
        // not split the executor's forward projection fusions.
        if (i < last_shared && live_count == 1 && live[node.out] &&
            node.output_cols == graph.hidden_size &&
            (node.op == OpKind::ADD_RESIDUAL || node.op == OpKind::FUSED_RMSNORM_RESIDUAL))
            tail = CudaPrefillTail{i + 1, node.out};
        set_live(node.out, false);
        set_live(node.residual_out, false);
        set_live(node.secondary_out, false);
        for (int id : node.inputs) set_live(id, true);
    }
    return tail;
}

}  // namespace fusionrt
#endif
