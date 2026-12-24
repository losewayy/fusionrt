#include "cuda_layer_prefill.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_executor.h"
#include "cuda_prefill_progress.h"
#include "cuda_moe_pool.h"

#include <algorithm>

namespace fusionrt {

size_t cuda_dense_prefill_floats_per_row(const DenseGQAConfig& d, std::span<const CudaDenseGQALayer> layers) {
    const int64_t q_w = int64_t{d.num_attention_heads} * d.head_dim;
    const int64_t kv_w = int64_t{d.num_key_value_heads} * d.head_dim;
    int64_t dense_extra = std::max<int64_t>(3LL * d.intermediate_size, 4LL * q_w + 2LL * kv_w);
    if (d.mla.latent_rank > 0) {
        const int64_t heads = d.num_attention_heads;
        dense_extra = std::max(dense_extra, q_w + d.mla.latent_width() + int64_t{2} * d.mla.query_rank +
            heads * (d.mla.latent_width() + d.mla.latent_rank + d.mla.value_dim));
    }
    for (const auto& layer : layers) {
        const auto& a = layer.cfg;
        int64_t ffn = int64_t{3} * a.intermediate_size;
        // The down projection may pack its input while gate, up and their
        // product are still live. Native FP4 can also fall back to Q8_1.
        if (a.intermediate_size > 0 && supports_cuda_mmq_prefill(layer.down_proj.dtype))
            ffn += row_nbytes(DType::Q8_1, a.intermediate_size) / sizeof(float);
        dense_extra = std::max({dense_extra, ffn,
            (int64_t{4} * a.num_attention_heads + int64_t{2} * a.num_key_value_heads) * a.head_dim});
    }
    return static_cast<size_t>(dense_extra);
}

size_t cuda_layer_prefill_scratch_bytes(const CudaModelWeights& weights, int logical_rows, int tile_rows,
                                        size_t grouped_floor) {
    const auto& d = weights.config().dense;
    const auto& g = weights.config().gdn;
    const size_t H = static_cast<size_t>(weights.embeddings().shape[1]);
    const size_t t_rows = static_cast<size_t>(tile_rows);
    const size_t dense_extra = cuda_dense_prefill_floats_per_row(d, weights.dense_layers());
    size_t rec_sub = 0;
    if (!weights.gdn_layers().empty()) {
        const int rec_cols = 2 * g.num_k_heads * g.head_k_dim + 3 * g.num_v_heads * g.head_v_dim + 2 * g.num_v_heads;
        rec_sub = std::max(3 * static_cast<size_t>(g.intermediate_size) * t_rows,
            static_cast<size_t>(rec_cols) * t_rows +
            cuda_ops::gated_deltanet_prefill_scratch_floats(tile_rows, g.num_k_heads, g.num_v_heads,
                                                          g.head_k_dim, g.head_v_dim));
    }
    const size_t moe_sub = weights.moe_layers().empty() ? 0 :
        (4 * static_cast<size_t>(d.hidden_size) + weights.config().moe.num_experts +
         2 * weights.config().moe.top_k + 3 * weights.config().moe.shared_intermediate_size) * t_rows +
        static_cast<size_t>(weights.config().moe.top_k) * weights.config().moe.intermediate_size;
    const size_t ple_w = weights.has_per_layer_embeddings()
        ? static_cast<size_t>(weights.per_layer_embedding_width()) : 0;
    const size_t layer_live = std::max({dense_extra * t_rows, rec_sub, moe_sub});
    constexpr size_t kCarrySlots = 8;
    const size_t tile_live = std::max(
        (kCarrySlots + 2) * static_cast<size_t>(d.hidden_size) * t_rows + layer_live + ple_w * t_rows,
        static_cast<size_t>(d.hidden_size) * t_rows + 3 * ple_w * t_rows) * sizeof(float);
    const size_t frame_bytes = detail::checked_align_up(
        static_cast<size_t>(logical_rows) * (H * sizeof(float) + sizeof(int32_t)) + 4096, size_t{256});
    return detail::checked_align_up(frame_bytes + tile_live + grouped_floor + (size_t{16} << 20), size_t{256});
}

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
                                bool compute_logits, const std::atomic_bool* cancel, CudaPrefillProgress* progress,
                                int rope_offset) {
    const auto& graph = *workspace.plan_graph;
    const auto& weights = *workspace.weights;
    workspace.dsa_keys = &sessions.dsa_keys();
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
                nullptr, nullptr, nullptr, compute_logits && !routed && tile.last, false, &segment,
                nullptr, nullptr, nullptr, CudaIRVision{nullptr, rope_offset, {}, 0});
        }
        if (progress) progress->layer(ctx.stream(), rows, ++layers, static_cast<int>(segments.size()));
    }
}

}  // namespace fusionrt
#endif
