#include "cuda_layer_prefill.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_executor.h"
#include "cuda_prefill_progress.h"
#include "cuda_moe_pool.h"

#include <algorithm>

namespace fusionrt {

std::vector<CudaIRSegment> plan_cuda_layer_prefill(CudaIRWorkspace& workspace) {
    const auto& graph = *workspace.plan_graph;
    if (graph.block_preview || graph.gemma_inputs.token_embeddings) return {};
    std::vector<CudaIRSegment> segments;
    int first = 0;
    int input = graph.input_value;
    for (int i = 0; i < static_cast<int>(graph.nodes.size()); ++i) {
        const auto& node = graph.nodes[i];
        if (!node.alive) continue;
        // Starting a new segment for each tile would re-upload staged dense
        // weights. Noncausal preview state is not composable across row tiles.
        if (node.weight_stage >= 0 || node.op == OpKind::GDN_PREVIEW_BLOCK) return {};
        if (node.op != OpKind::MOE_FFN_BLOCK) continue;
        if (!workspace.can_split(i + 1, node.out)) return {};
        segments.push_back({first, i + 1, input, node.out});
        first = i + 1;
        input = node.out;
    }
    if (segments.empty()) return {};
    segments.push_back({first, static_cast<int>(graph.nodes.size()), input});
    return segments;
}

void execute_cuda_layer_prefill(CudaContext& ctx, CudaIRWorkspace& workspace, const CudaSessionManager& sessions,
                                std::span<const CudaIRSegment> segments, Tensor& hidden, const Tensor& ids,
                                Tensor& logits, int position, int rows, int tile_rows,
                                bool compute_logits, const std::atomic_bool* cancel, CudaPrefillProgress* progress) {
    const auto& graph = *workspace.plan_graph;
    const auto& weights = *workspace.weights;
    int layers = 0;
    for (auto segment : segments) {
        CudaMoePrefillTile tile;
        const bool routed = segment.boundary_value >= 0;
        for (int row = 0; row < rows; row += tile_rows) {
            if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
            const int count = std::min(tile_rows, rows - row);
            auto residual = hidden.slice_dim0(row, count);
            tile.last = row + count == rows;
            segment.boundary = routed ? &residual : nullptr;
            segment.moe_tile = routed ? &tile : nullptr;
            // Each layer advances KV and recurrent state in token order.
            // Its expert window remains live until the final tile retires it.
            execute_ir_graph_cuda(graph, workspace, ctx, residual, ids.slice_dim0(row, count), logits,
                count, position + row, position + row, nullptr, nullptr, weights.dense_layers(),
                weights.gdn_layers(), sessions.kv(), sessions.gdn(), weights.moe_layers(), true,
                nullptr, nullptr, nullptr, compute_logits && !routed && tile.last, false, &segment);
        }
        if (progress) progress->layer(ctx.stream(), rows, ++layers, static_cast<int>(segments.size()));
    }
}

}  // namespace fusionrt
#endif
