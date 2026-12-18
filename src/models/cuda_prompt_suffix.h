#pragma once

#include "cuda_qwen4exp.h"
#include "cuda_moe_pool.h"
#include "cuda_ple_upload.h"
#include "draft_provider.h"
#include "../core/ngram_table.h"
#include "../cuda/matmul/moe_window_mmq.h"
#include <algorithm>
#include <memory>
#include <utility>

namespace fusionrt {

// The live state is the anchor. Only append-only KV and complete QSA cells
// are shared. Compute the suffix against private copies of mutable state.
struct CudaPromptSuffix {
    // Shared-window routing already selects a separate short tile for this range.
    static constexpr int max_rows = 64;
    std::span<const int32_t> tokens;
    std::vector<CudaGdnState> gdn;
    CudaQwen4ExpState state;
    Tensor hidden, residual, mixed, inject, block, ple, features;
    std::vector<int> taps;

    static void copy(const Tensor& to, const Tensor& from, cudaStream_t stream) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(to.ptr(), from.ptr(), from.nbytes(),
                                           cudaMemcpyDeviceToDevice, stream));
    }
    static void copy(const CudaGdnState& to, const CudaGdnState& from, cudaStream_t stream) {
        copy(to.convolution, from.convolution, stream);
        copy(to.recurrence, from.recurrence, stream);
    }
    static void copy(CudaQsaIndexerState& to, const CudaQsaIndexerState& from, cudaStream_t stream) {
        copy(to.raw_tail_k, from.raw_tail_k, stream);
        copy(to.tail_positions, from.tail_positions, stream);
        to.tail_rope = from.tail_rope;
    }
    // Called while the original arena is still active, before the executor
    // redirects scratch to the borrowed frame. Never shrink a projection tile.
    static std::unique_ptr<CudaPromptSuffix> prepare(CudaContext& ctx, const CudaModelWeights& weights,
            CudaSessionManager& sessions, std::span<const int32_t> suffix, bool need_features) {
        const auto& config = weights.config();
        const auto& q4 = config.qwen4exp;
        const auto& trunk = weights.qwen4exp();
        const auto& live = sessions.qwen4exp_state();
        const int n = static_cast<int>(suffix.size());
        const int h = config.dense.hidden_size;
        if (h <= 0 || n <= 0 || n > max_rows || !q4.enabled() || q4.residual_streams != 4 || q4.qsa_block_tokens != 4 ||
            !q4.has_ple() || !trunk.ple_table || !trunk.ple_upload || !live.ple_conv_state.data ||
            !trunk.host_token_embeddings.is_file_backed() || weights.streams_weights() ||
            ctx.moe_timing || !cuda_ops::native_fp4_moe(DType::NVFP4) ||
            (ctx.kv_dtype() != DType::K4V4 && ctx.kv_dtype() != DType::NVFP4) ||
            weights.moe_layers().size() != trunk.layers.size() ||
            static_cast<size_t>(config.num_layers) != trunk.layers.size()) return {};
        const int ple_cols = trunk.ple_table->config().output_dim();
        if (ple_cols <= 0 || n > trunk.ple_upload->chunk_rows(ple_cols)) return {};
        int ple_layers = 0;
        size_t ng = 0, nq = 0;
        for (size_t il = 0; il < trunk.layers.size(); ++il) {
            const auto& l = trunk.layers[il];
            const auto& moe = weights.moe_layers()[il];
            if (l.moe_index != static_cast<int>(il) || !moe.global_pool ||
                !moe.global_pool->shared_prefill || moe.global_pool->prefetch ||
                moe.gpu_gate_up_w.dtype != DType::NVFP4 || moe.cfg.hidden_size != h) return {};
            if (l.has_ple) ++ple_layers;
            if (l.kind == 1) {
                if (l.sub_index != ng) return {};
                ++ng;
            } else {
                if (l.sub_index != nq || l.qsa_index != static_cast<int>(nq) || !l.indexer_k_proj.data ||
                    (l.qsa_compress_ratio > 0 && l.qsa_compress_ratio != q4.qsa_block_tokens)) return {};
                ++nq;
            }
        }
        if (ple_layers != 1 || ng != sessions.gdn().size() || nq != live.qsa.size()) return {};
        auto& arena = ctx.scratch_arena();
        auto scope = arena.scoped_rewind();
        auto result = std::make_unique<CudaPromptSuffix>();
        auto& a = *result;
        a.tokens = suffix;
        a.gdn = sessions.gdn();
        a.state.ple_conv_state = live.ple_conv_state;
        a.state.qsa = live.qsa;
        const auto clone = [&](Tensor& t) {
            t.data = arena.alloc(t.nbytes());
            t.byte_offset = 0;
        };
        try {
            for (auto& st : a.gdn) {
                clone(st.convolution);
                clone(st.recurrence);
            }
            clone(a.state.ple_conv_state);
            for (auto& qs : a.state.qsa) {
                clone(qs.raw_tail_k);
                clone(qs.tail_positions);
            }
            a.hidden = arena.alloc_tensor({n, h}, DType::F32);
            a.residual = arena.alloc_tensor({n, int64_t{h} * q4.residual_streams}, DType::F32);
            a.mixed = arena.alloc_tensor({n, h}, DType::F32);
            a.inject = arena.alloc_tensor({n, q4.residual_streams}, DType::F32);
            a.block = arena.alloc_tensor({n, h}, DType::F32);
            a.ple = arena.alloc_tensor({n, ple_cols}, DType::F32);
            if (need_features) {
                // observe() supplies the actual taps only after scratch is redirected.
                // Reserve at most one tap per layer; a smaller arena can still fit the
                // real observation. Only the compact observed prefix is ever accessed.
                const size_t per_tap = static_cast<size_t>(n) * h * sizeof(float);
                const size_t available = arena.capacity() - arena.used();
                const size_t capacity = std::min(trunk.layers.size(), available / per_tap);
                if (!capacity) return {};
                a.features = arena.alloc_tensor({n, static_cast<int64_t>(h) * static_cast<int64_t>(capacity)}, DType::F32);
            }
        } catch (const CudaArenaExhausted&) {
            return {};
        }
        scope.commit();
        return result;
    }

    bool bind(CudaContext& ctx, const CudaModelWeights& weights, const DraftObservation* observation) {
        if (observation) {
            const auto layers = observation->after_layers;
            const auto h = hidden.shape[1];
            if (!observation->features.data || observation->features.ndim != 2 || layers.empty() ||
                layers.size() > static_cast<size_t>(features.shape[1] / h) ||
                observation->features.dtype != DType::F32 ||
                observation->features.shape[1] != static_cast<int64_t>(layers.size()) * h) return false;
            for (int tap : layers) {
                if (tap < -1 || tap >= weights.config().num_layers - 1 ||
                    std::find(taps.begin(), taps.end(), tap) != taps.end()) return false;
                taps.push_back(tap);
            }
        }
        return weights.upload_token_rows(ctx, tokens, hidden.ptr<float>(), weights.config().embed_scale);
    }

    void record_tap(int layer, const float* x, cudaStream_t stream) const {
        const auto it = std::find(taps.begin(), taps.end(), layer - 1);
        if (it == taps.end()) return;
        const size_t bytes = static_cast<size_t>(hidden.shape[1]) * sizeof(float);
        auto* dst = features.ptr<uint8_t>() + static_cast<size_t>(it - taps.begin()) * bytes;
        FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(dst, taps.size() * bytes, x, bytes, bytes,
                                             tokens.size(), cudaMemcpyDeviceToDevice, stream));
    }

    void publish(CudaContext& ctx, CudaSessionManager& sessions, DraftProvider* draft, int pos) {
        const int n = static_cast<int>(tokens.size());
        const auto stream = ctx.stream();
        const auto obs = draft ? draft->observe(ctx, pos, n) : DraftObservation{};
        if (draft && (obs.skip_rows || !obs.features.data || obs.features.ndim != 2 ||
            obs.features.dtype != DType::F32 || !obs.features.is_contiguous() ||
            obs.features.shape[0] != n ||
            obs.features.nbytes() != static_cast<size_t>(n) * taps.size() * hidden.shape[1] * sizeof(float) ||
            !std::ranges::equal(obs.after_layers, taps)))
            throw std::logic_error("DFlash observation layout changed at the anchor");
        auto& live = sessions.qwen4exp_state();
        for (size_t i = 0; i < gdn.size(); ++i) copy(sessions.gdn()[i], gdn[i], stream);
        copy(live.ple_conv_state, state.ple_conv_state, stream);
        live.ple_prev_tokens = std::move(state.ple_prev_tokens);
        for (size_t i = 0; i < live.qsa.size(); ++i) copy(live.qsa[i], state.qsa[i], stream);
        live.committed_tokens = pos + n;
        live.draft_append_start = pos;
        live.draft_append_rows = n;
        if (draft) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(obs.features.ptr(), features.ptr(), obs.features.nbytes(),
                                               cudaMemcpyDeviceToDevice, stream));
            draft->commit(ctx, pos, n, tokens);
        }
    }
};

}  // namespace fusionrt
