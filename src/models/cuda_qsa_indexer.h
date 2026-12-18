#pragma once

#include "../cuda/sequence/qsa_attention.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>

namespace fusionrt {

// Score tiles share the same stream and may reuse their arena range. On long
// contexts, cap score scratch to kQsaL2WindowBytes so scores stay hot in GPU L2
// between the BF16 MMA scorer and the partitioned 1-pass Top-K selector.
inline void qsa_indexer_topk_tiled(CudaContext& ctx, const float* index_q, const float* pooled_k,
                                   int32_t* topk_blocks, int rows, int heads, int dim, int total_blocks,
                                   int start_pos, int top_k, float score_scale, bool relu_scores,
                                   const int* pos_dev = nullptr) {
    if (rows == 0) return;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    const size_t aligned = detail::checked_align_up(arena.used(), size_t{256});
    const size_t available = arena.capacity() - std::min(aligned, arena.capacity());
    const size_t row_bytes = static_cast<size_t>(std::max(1, total_blocks)) * sizeof(float);

    const bool prefer_bf16 = !pos_dev && cuda_ops::qsa_indexer_bf16_shape(rows, heads, dim, top_k, relu_scores);
    const size_t part_row_bytes = prefer_bf16
        ? cuda_ops::qsa_indexer_part_scratch_bytes(1, total_blocks, top_k)
        : 0;

    int tile_rows = 0;
    uint64_t* part_scratch = nullptr;
    size_t part_bytes = 0;
    if (prefer_bf16) {
        const size_t per_row_total = row_bytes + part_row_bytes;
        const size_t l2_cap_rows = std::max<size_t>(32, cuda_ops::kQsaL2WindowBytes / row_bytes);
        const size_t fit_rows = available > 256 ? (available - 256) / per_row_total : 0;
        size_t chosen = std::min({static_cast<size_t>(rows), l2_cap_rows, fit_rows});
        if (chosen >= 32 && chosen < static_cast<size_t>(rows)) {
            chosen = (chosen / 32) * 32;  // align to BF16 MMA 32-query CTA tile
        }
        tile_rows = static_cast<int>(chosen);
    }
    if (tile_rows >= 32) {
        const size_t score_bytes = detail::checked_align_up(static_cast<size_t>(tile_rows) * row_bytes, size_t{256});
        part_bytes = static_cast<size_t>(tile_rows) * part_row_bytes;
        auto* raw = static_cast<uint8_t*>(arena.alloc(score_bytes + part_bytes));
        auto* scores = reinterpret_cast<float*>(raw);
        if (part_bytes > 0) part_scratch = reinterpret_cast<uint64_t*>(raw + score_bytes);
        for (int begin = 0; begin < rows;) {
            const int count = std::min(tile_rows, rows - begin);
            const auto offset = static_cast<size_t>(begin);
            cuda_ops::qsa_indexer_topk_f32(index_q + offset * heads * dim, pooled_k,
                topk_blocks + offset * top_k, count, heads, dim, total_blocks, start_pos + begin,
                top_k, score_scale, ctx.stream(), relu_scores, scores, nullptr, pos_dev,
                part_scratch, part_bytes);
            begin += count;
        }
        return;
    }

    tile_rows = static_cast<int>(std::min(static_cast<size_t>(rows), available / row_bytes));
    if (tile_rows == 0) throw CudaArenaExhausted("QSA indexer workspace cannot fit one score row");
    const size_t score_bytes = static_cast<size_t>(tile_rows) * row_bytes;
    const bool use_mma = !pos_dev && cuda_ops::qsa_indexer_mma_shape(tile_rows, heads, dim) &&
                         available - score_bytes >= cuda_ops::kQsaScoreMagnitudeBytes;
    const size_t extra = use_mma ? cuda_ops::kQsaScoreMagnitudeBytes : 0;
    auto* scores = static_cast<float*>(arena.alloc(score_bytes + extra));
    auto* magnitude = use_mma
        ? reinterpret_cast<unsigned*>(reinterpret_cast<uint8_t*>(scores) + score_bytes)
        : nullptr;

    for (int begin = 0; begin < rows;) {
        const int count = std::min(tile_rows, rows - begin);
        const auto offset = static_cast<size_t>(begin);
        cuda_ops::qsa_indexer_topk_f32(index_q + offset * heads * dim, pooled_k,
            topk_blocks + offset * top_k, count, heads, dim, total_blocks, start_pos + begin,
            top_k, score_scale, ctx.stream(), relu_scores, scores, magnitude, pos_dev);
        begin += count;
    }
}

}  // namespace fusionrt
#endif
