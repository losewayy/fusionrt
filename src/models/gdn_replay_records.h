#pragma once

#include "cuda_dispatch.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fusionrt {

inline float* alloc_gdn_verify_y_raw(CudaContext& ctx, int rows, int nv, int dk, int dv) {
    if (dk != 128 || dv != 128 || rows < 1 || rows > 8 || nv <= 0) return nullptr;
    auto& arena = ctx.scratch_arena();
    const size_t start = detail::checked_align_up(arena.used(), size_t{256});
    if (start > arena.capacity()) return nullptr;
    const size_t row_head_bytes = static_cast<size_t>(rows) * static_cast<size_t>(dv) * sizeof(float);
    const size_t nv_u = static_cast<size_t>(nv);
    if (nv_u > (arena.capacity() - start) / row_head_bytes) return nullptr;
    return static_cast<float*>(arena.alloc(nv_u * row_head_bytes));
}

// ReplaySSM: verify reads S0 without mutating it and emits compact per-layer records
// (normalized keys, FP32 deltas, scalar decays, raw conv inputs). After acceptance the
// committed prefix is folded into the live state in one dispatch per layer, so neither a full
// target-state snapshot nor a per-token rejection replay is needed.
struct GdnReplay {
    struct LayerRecords {
        Tensor khat;         // [rows, nk*dk]
        Tensor delta;        // [rows, nv*dv]
        Tensor alpha;        // [rows, nv]
        Tensor conv_record;  // [rows, conv_dim]
    };

    std::vector<LayerRecords> layers;
    Tensor commit;  // I32[1] device scalar: committed columns m in [0, rows]

    GdnReplay(CudaContext& ctx, const std::vector<CudaGatedDeltaNetLayer>& gdn_layers, int rows) {
        commit = cuda_scratch(ctx, {1}, DType::I32);
        for (const auto& layer : gdn_layers) {
            const auto& c = layer.cfg;
            const int conv_dim = 2 * c.num_k_heads * c.head_k_dim + c.num_v_heads * c.head_v_dim;
            layers.push_back({cuda_scratch(ctx, {rows, c.num_k_heads * c.head_k_dim}),
                              cuda_scratch(ctx, {rows, c.num_v_heads * c.head_v_dim}),
                              cuda_scratch(ctx, {rows, c.num_v_heads}),
                              cuda_scratch(ctx, {rows, conv_dim})});
        }
    }

    size_t layer_count() const { return layers.size(); }

    cuda_ops::GdnReplayLayerView view(size_t index) const {
        const auto& r = layers[index];
        return {r.khat.ptr<float>(), r.delta.ptr<float>(), r.alpha.ptr<float>(), r.conv_record.ptr<float>()};
    }

    // Read-only forward over `rows` verify columns; writes the gated readout and records.
    void record(CudaContext& ctx, size_t index, const CudaGatedDeltaNetLayer& layer,
                const CudaGdnState& state, int rows, std::array<const float*, 4> inputs,
                std::array<int, 4> strides, float* out, float eps,
                float* y_raw_scratch = nullptr, BlockQ8_1* out_q8_1 = nullptr) const {
        const auto& c = layer.cfg;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(c.head_k_dim));
        auto& arena = ctx.scratch_arena();
        auto rewind = arena.scoped_rewind();
        if (!y_raw_scratch) {
            y_raw_scratch = alloc_gdn_verify_y_raw(ctx, rows, c.num_v_heads, c.head_k_dim, c.head_v_dim);
        }
        cuda_ops::gdn_verify_record_f32(inputs[0], strides[0], inputs[1], strides[1],
            inputs[2], strides[2], inputs[3], strides[3],
            layer.conv_w.ptr<float>(), layer.conv_bias.ptr<float>(), layer.A_log.ptr<float>(),
            layer.dt_bias.ptr<float>(), layer.norm_w.ptr<float>(),
            state.convolution.ptr<float>(), state.recurrence.ptr<float>(), out, view(index),
            rows, c.num_k_heads, c.num_v_heads, c.head_k_dim, c.head_v_dim, eps, q_scale,
            c.tiled_value_heads, c.conv_kernel_size, ctx.stream(),
            state.recurrence.dtype == DType::BF16, c.sigmoid_output_gate,
            y_raw_scratch, out_q8_1);
    }

    // Fold the first `columns` recorded columns into the live state. columns == 0 is a
    // strict no-op on device. Needs no weights, so it is staging- and graph-friendly.
    void fold(CudaContext& ctx, const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
              const std::vector<CudaGdnState>& states, int columns) const {
        if (columns < 0 || (layers.size() && columns > layers.front().khat.shape[0]))
            throw std::invalid_argument("GDN replay commit columns out of range");
        const int32_t m = columns;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(commit.ptr(), &m, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& c = gdn_layers[i].cfg;
            const bool bf16 = states[i].recurrence.dtype == DType::BF16;
            cuda_ops::gdn_replay_fold_f32(states[i].convolution.ptr<float>(),
                states[i].recurrence.ptr<float>(), view(i), commit.ptr<int>(),
                c.num_k_heads, c.num_v_heads, c.head_k_dim, c.head_v_dim,
                c.tiled_value_heads, c.conv_kernel_size, ctx.stream(), bf16);
        }
    }
};

}  // namespace fusionrt
#endif
