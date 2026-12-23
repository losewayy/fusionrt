#include "cuda_qwen4exp.h"
#include "fusionrt/cost_model.h"
#include "cuda_deepseek_v4.h"
#include "../cuda/matmul/prompt_panels.h"
#include <climits>
#include "cuda_memory_budget.h"
#include "../cuda/qwen4_prefill_policy.h"
#include "cuda_trunk_policy.h"
#include "draft_provider.h"
#include "cuda_dispatch.h"
#include "cuda_moe_pool.h"
#include "cuda_prompt_group.h"
#include "cuda_ple_upload.h"
#include "cuda_ir.h"
#include "cuda_profile.h"
#include "cuda_qsa_indexer.h"
#include "../core/moe_route_trace.h"
#include "../core/ngram_table.h"
#include "../cuda/epilogue/gated_residual.h"
#include "../cuda/epilogue/loop_ops.h"
#include "../cuda/sequence/flash_attention.h"
#include "../cuda/sequence/gdn_output.h"
#include "../cuda/sequence/qsa_attention.h"
#include "../cuda/sequence/qsa_verify.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_prompt_suffix.h"
#include "cuda_prefill_progress.h"
#include "cuda_shared_expert_prefill.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace fusionrt {
namespace {

std::mutex g_graph_slots_mutex;
std::array<LayeredGraphSlotSummary, 10> g_graph_slots_snapshot{};

void update_layered_graph_slots_snapshot(const CudaQwen4ExpState& state) {
    std::array<LayeredGraphSlotSummary, 10> next{};
    for (int m = 1; m <= 9; ++m) {
        const auto& gc = state.graph_caches[static_cast<size_t>(m)];
        if (!gc) continue;
        next[static_cast<size_t>(m)] = {
            m,
            gc->initialized && !gc->capture_failed,
            gc->headroom_denied,
            gc->capture_failed && !gc->headroom_denied,
        };
    }
    std::lock_guard lock(g_graph_slots_mutex);
    g_graph_slots_snapshot = next;
}

void update_ple_prev_tokens(std::vector<int32_t>& prev, std::span<const int32_t> tokens, int keep) {
    if (keep <= 0 || tokens.empty()) return;
    if (static_cast<int>(tokens.size()) >= keep) {
        prev.assign(tokens.end() - keep, tokens.end());
        return;
    }
    prev.insert(prev.end(), tokens.begin(), tokens.end());
    if (static_cast<int>(prev.size()) > keep) {
        prev.erase(prev.begin(), prev.end() - keep);
    }
}

void advance_ple_conv_state(CudaContext& ctx, Tensor& conv_state, const float* norm_rows,
                            int M, int C, int hist) {
    if (M <= 0 || hist <= 0 || !conv_state.data) return;
    const auto stream = ctx.stream();
    const size_t row_bytes = static_cast<size_t>(C) * sizeof(float);
    if (M >= hist) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            conv_state.ptr(),
            norm_rows + static_cast<size_t>(M - hist) * C,
            static_cast<size_t>(hist) * row_bytes,
            cudaMemcpyDeviceToDevice, stream));
    } else {
        auto tmp = cuda_scratch(ctx, {hist - M, C});
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            tmp.ptr(),
            conv_state.ptr<float>() + static_cast<size_t>(M) * C,
            static_cast<size_t>(hist - M) * row_bytes,
            cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            conv_state.ptr(),
            tmp.ptr(),
            static_cast<size_t>(hist - M) * row_bytes,
            cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            conv_state.ptr<float>() + static_cast<size_t>(hist - M) * C,
            norm_rows,
            static_cast<size_t>(M) * row_bytes,
            cudaMemcpyDeviceToDevice, stream));
    }
}

void update_qsa_indexer_cache(CudaContext& ctx, CudaQsaIndexerState& qs,
                              const float* k_raw, const Tensor& k_norm,
                              int M, int start_pos, int block_tokens, int idx_dim,
                              int rot_dim, float eps, float rope_theta, bool update_tail,
                              cuda_ops::CudaMultimodalRope mrope, bool already_pooled = false) {
    if (M <= 0 || block_tokens <= 0 || !qs.pooled_k.data) return;
    const auto stream = ctx.stream();
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const int tail_len = start_pos % block_tokens;
    const int total_raw = tail_len + M;
    const int new_blocks = total_raw / block_tokens;
    const int new_tail = total_raw % block_tokens;
    const int block_offset = start_pos / block_tokens;

    const float* raw_src = k_raw;
    Tensor assembled;
    if (tail_len > 0) {
        assembled = cuda_scratch(ctx, {total_raw, idx_dim});
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            assembled.ptr(), qs.raw_tail_k.ptr(),
            static_cast<size_t>(tail_len) * idx_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            assembled.ptr<float>() + static_cast<size_t>(tail_len) * idx_dim, k_raw,
            static_cast<size_t>(M) * idx_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        raw_src = assembled.ptr<float>();
    }
    if (!already_pooled && new_blocks > 0) {
        auto pending = mrope;
        const bool has_pending_rope = tail_len && qs.tail_rope.block == block_offset;
        pending.positions = has_pending_rope && qs.tail_rope.explicit_positions
            ? qs.tail_positions.ptr<int32_t>() : nullptr;
        pending.offset = has_pending_rope ? qs.tail_rope.offset : 0;
        float* dst_pool = qs.pooled_k.ptr<float>() + static_cast<size_t>(block_offset) * idx_dim;
        cuda_ops::qsa_pool_index_keys_f32(
            raw_src, dst_pool, k_norm.ptr<float>(), new_blocks, idx_dim, rot_dim,
            eps, /*offset_norm=*/false, rope_theta, block_offset, stream, mrope, tail_len, pending);
    }
    if (update_tail && new_tail > 0) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            qs.raw_tail_k.ptr(),
            raw_src + static_cast<size_t>(new_blocks) * block_tokens * idx_dim,
            static_cast<size_t>(new_tail) * idx_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        if (new_blocks > 0 || tail_len == 0) {
            qs.tail_rope = {};
            if (mrope.positions || mrope.offset) {
                qs.tail_rope = {block_offset + new_blocks, mrope.offset, mrope.positions != nullptr};
                if (mrope.positions) {
                    const int row = new_blocks * block_tokens - tail_len;
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(qs.tail_positions.ptr(),
                        mrope.positions + 4 * row, qs.tail_positions.nbytes(), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    } else if (update_tail) {
        qs.tail_rope = {};
    }
}

struct PrefillInnerProf {
    bool on = false;
    double hc_norm = 0, hc_down = 0, hc_up = 0, hc_mean = 0;
    double gdn_proj = 0, gdn_rec = 0, gdn_out = 0;
    double qsa_proj = 0, qsa_idx = 0, qsa_attn = 0, qsa_out = 0;
    void reset(bool en) {
        on = en;
        hc_norm = hc_down = hc_up = hc_mean = 0;
        gdn_proj = gdn_rec = gdn_out = 0;
        qsa_proj = qsa_idx = qsa_attn = qsa_out = 0;
    }
};
thread_local PrefillInnerProf g_pp_inner;

template <typename Fn>
void pp_inner_time(double& acc, cudaStream_t stream, Fn&& fn) {
    if (!g_pp_inner.on) { fn(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

enum class HcMixPath { Reference, Trunk, Groups8 };

void run_hc_mix(CudaContext& ctx, void* res_hc_raw,
                const Tensor& w_norm, const Tensor& w_down_inject,
                const Tensor& w_down, const Tensor& w_up, const Tensor& w_inject,
                float* mixed_out, float* inject_out,
                int M, int hc, int H, int hc_lr, float eps, bool use_fused, bool verify,
                HcMixPath path = HcMixPath::Reference, const float* previous_out = nullptr,
                bool res_bf16 = false, const void* packed_down = nullptr) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int hc_dim = hc * H;
    auto* res_hc_f32 = res_bf16 ? nullptr : static_cast<float*>(res_hc_raw);
    auto* res_hc_bf16 = res_bf16 ? static_cast<uint16_t*>(res_hc_raw) : nullptr;
    const auto& down = w_down_inject.data ? w_down_inject : w_down;
    const bool combined = w_down_inject.data && inject_out;
    const bool canonical_small = !verify && qwen4_prefill::short_rows(M);
    const bool groups8 = path == HcMixPath::Groups8;
    const bool decode_small = groups8 || (M >= 1 && M <= 8 && !canonical_small);
    const bool prefill = canonical_small || (!verify && M >= std::max(16, ctx.mmq_crossover_m()));
    if ((groups8 || path == HcMixPath::Trunk) && use_fused && ctx.info().sm_major >= 8 &&
        (decode_small || prefill) && hc == 4 && H % 64 == 0 && hc_lr == 256 &&
        down.dtype == DType::Q8_A && w_up.dtype == DType::Q8_A &&
        !down.hadamard_block && !w_up.hadamard_block &&
        (combined || (!w_down_inject.data && !w_inject.data && !inject_out))) {
        auto inverse = cuda_scratch(ctx, {M, hc});
        auto raw_down = cuda_scratch(ctx, {M, hc_lr + (combined ? hc : 0)});
        auto& arena = ctx.scratch_arena();
        auto* low = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, hc_lr));
        {
            auto down_rewind = arena.scoped_rewind();
            auto* input = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, hc_dim));
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
            const uintptr_t res_align_mask = res_bf16 ? 7u : 15u;
            if (M == 1024 && H == 2048 && combined && !groups8 && !verify && prefill &&
                ctx.info().sm_major == 12 && w_norm.data && down.is_contiguous() && w_up.is_contiguous() &&
                down.nbytes() == 260 * 32 * sizeof(BlockQ8_A) &&
                w_up.nbytes() == 8192 * sizeof(BlockQ8_A) &&
                !down.hadamard_signs && !w_up.hadamard_signs &&
                (reinterpret_cast<uintptr_t>(res_hc_raw) & res_align_mask) == 0 &&
                ((reinterpret_cast<uintptr_t>(w_norm.ptr()) |
                  reinterpret_cast<uintptr_t>(previous_out) | reinterpret_cast<uintptr_t>(down.ptr()) |
                  reinterpret_cast<uintptr_t>(w_up.ptr()) | reinterpret_cast<uintptr_t>(input)) & 15u) == 0) {
                cudaStreamCaptureStatus capture{};
                FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
                if (capture == cudaStreamCaptureStatusNone) {
                    if (res_bf16) {
                        cuda_ops::hc_prompt_bulk_bf16(res_hc_bf16, w_norm.ptr<float>(), previous_out,
                            down.ptr(), w_up.ptr(), mixed_out, inject_out, eps, inverse.ptr<float>(),
                            raw_down.ptr<float>(), low, input, stream, packed_down);
                    } else {
                        cuda_ops::hc_prompt_bulk(res_hc_f32, w_norm.ptr<float>(), previous_out,
                            down.ptr(), w_up.ptr(), mixed_out, inject_out, eps, inverse.ptr<float>(),
                            raw_down.ptr<float>(), low, input, stream, packed_down);
                    }
                    FUSIONRT_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
#endif
            pp_inner_time(g_pp_inner.hc_norm, stream, [&]() {
                if (res_bf16) {
                    cuda_ops::hc_norm_pack_q8_1_bf16(res_hc_bf16, w_norm.ptr<float>(), previous_out,
                        previous_out ? inject_out : nullptr, inverse.ptr<float>(), input, M, hc, H, eps, stream);
                } else {
                    cuda_ops::hc_norm_pack_q8_1(res_hc_f32, w_norm.ptr<float>(), previous_out,
                        previous_out ? inject_out : nullptr, inverse.ptr<float>(), input, M, hc, H, eps, stream);
                }
            });
            pp_inner_time(g_pp_inner.hc_down, stream, [&]() {
                const int channels = hc_lr + (combined ? hc : 0);
                if (M == 1) {
                    cuda_ops::gemv_q8_a_q8_1(input, down.ptr(), raw_down.ptr<float>(), channels, hc_dim,
                                             stream, ctx.preferred_gemv_geometry());
                } else if (groups8) {
                    cuda_ops::hc_down_groups8(input, down.ptr(), raw_down.ptr<float>(), M, channels, hc_dim, stream);
                } else if (decode_small) {
                    dispatch_q8_1_decode_rows(ctx, input, down, raw_down.ptr<float>(), M, channels, hc_dim, nullptr);
                } else {
                    cuda_ops::mmq_tuned_q8_1(input, down.ptr(), down.dtype, raw_down.ptr<float>(),
                                            M, channels, hc_dim, stream, ctx.cost_hardware(), &arena);
                }
                cuda_ops::hc_scale_silu_pack_q8_1(raw_down.ptr<float>(), low, inject_out, M, hc, hc_lr,
                                                   decode_small, stream);
            });
        }
        const cuda_ops::HcReadRows rows{res_hc_f32, w_norm.ptr<float>(), inverse.ptr<float>(), res_hc_bf16};
        pp_inner_time(g_pp_inner.hc_up, stream, [&]() {
            if (groups8) {
                cuda_ops::hc_up_groups8(low, w_up.ptr(), rows, mixed_out, M, H, stream);
            } else if (decode_small) {
                cuda_ops::hc_up_gemv_q8_a(low, w_up.ptr(), rows, mixed_out, H, stream, M);
            } else {
                cuda_ops::hc_up_mmq_q8_a(low, w_up.ptr(), rows, mixed_out, M, H, stream);
            }
        });
        return;
    }
    if (previous_out) {
        if (res_bf16) cuda_ops::hc_post_inject_bf16(res_hc_bf16, previous_out, inject_out, M, hc, H, stream);
        else cuda_ops::hc_post_inject_f32(res_hc_f32, previous_out, inject_out, M, hc, H, stream);
    }
    auto xn = cuda_scratch(ctx, {M, hc_dim});
    pp_inner_time(g_pp_inner.hc_norm, stream, [&]() {
        if (res_bf16) cuda_ops::hc_grouped_rmsnorm_bf16_to_f32(res_hc_bf16, w_norm.ptr<float>(), xn.ptr<float>(), M, hc, H, eps, stream);
        else cuda_ops::hc_grouped_rmsnorm_f32(res_hc_f32, w_norm.ptr<float>(), xn.ptr<float>(), M, hc, H, eps, stream);
    });

    auto lo_silu = cuda_scratch(ctx, {M, hc_lr});
    const float inv_hc = 1.0f / static_cast<float>(hc);
    pp_inner_time(g_pp_inner.hc_down, stream, [&]() {
        if (w_down_inject.data) {
            auto lo_inject = cuda_scratch(ctx, {M, hc_lr + hc});
            dispatch_linear(ctx, xn.ptr<float>(), w_down_inject, lo_inject.ptr<float>(),
                            M, hc_lr + hc, hc_dim, use_fused, verify);
            cuda_ops::hc_scale_silu_split_f32(lo_inject.ptr<float>(), lo_silu.ptr<float>(), inject_out,
                                              M, hc_lr, hc, inv_hc, stream);
        } else {
            auto lo_raw = cuda_scratch(ctx, {M, hc_lr});
            dispatch_linear(ctx, xn.ptr<float>(), w_down, lo_raw.ptr<float>(),
                            M, hc_lr, hc_dim, use_fused, verify);
            cuda_ops::hc_scale_silu_split_f32(lo_raw.ptr<float>(), lo_silu.ptr<float>(), nullptr,
                                              M, hc_lr, hc, inv_hc, stream);
            if (inject_out && w_inject.data) {
                dispatch_linear(ctx, xn.ptr<float>(), w_inject, inject_out,
                                M, hc, hc_dim, use_fused, verify);
                cuda_ops::scale_f32(inject_out, M * hc, inv_hc, stream);
            }
        }
    });

    if (M >= 1 && M <= 8 && w_up.dtype == DType::Q8_A && hc_lr == 256 && hc == 4) {
        pp_inner_time(g_pp_inner.hc_up, stream, [&]() {
            cuda_ops::hc_up_pre_gated_mean_q8_a(lo_silu.ptr<float>(), xn.ptr<float>(), w_up.ptr(),
                                                 mixed_out, M, H, hc, hc_lr, stream);
        });
    } else {
        auto gate = cuda_scratch(ctx, {M, hc_dim});
        pp_inner_time(g_pp_inner.hc_up, stream, [&]() {
            dispatch_linear(ctx, lo_silu.ptr<float>(), w_up, gate.ptr<float>(),
                            M, hc_dim, hc_lr, use_fused, verify);
        });
        pp_inner_time(g_pp_inner.hc_mean, stream, [&]() {
            cuda_ops::hc_pre_gated_mean_f32(xn.ptr<float>(), gate.ptr<float>(), mixed_out, M, hc, H, stream);
        });
    }
}

void run_qwen4_ple(CudaContext& ctx, const CudaQwen4ExpLayer& q4l, const Qwen4ExpConfig& q4,
                   CudaQwen4ExpState& q4_state, const Tensor& ple_emb, void* res_hc_raw,
                   int M, int hc, int H, float eps, bool use_fused, bool verify,
                   Qwen4ExpReplay* q4_replay, bool res_bf16 = false) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int hc_dim = hc * H;
    const int ple_in_dim = static_cast<int>(ple_emb.shape[1]);

    auto key_raw = cuda_scratch(ctx, {M, hc_dim});
    auto val = cuda_scratch(ctx, {M, H});
    const std::array<SharedLinearTarget, 2> ple_targets{{
        {&q4l.ple_key, key_raw.ptr<float>()},
        {&q4l.ple_value, val.ptr<float>()},
    }};
    if (!verify && qwen4_prefill::short_rows(M)) {
        // Padding stateless dense projections only; live recurrence sees exactly M.
        constexpr int padded = 16;
        auto p_ple = cuda_scratch(ctx, {padded, ple_in_dim});
        auto p_key = cuda_scratch(ctx, {padded, hc_dim});
        auto p_val = cuda_scratch(ctx, {padded, H});
        const auto bytes = static_cast<size_t>(M) * ple_in_dim * sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(p_ple.ptr(), 0, p_ple.nbytes(), stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(p_ple.ptr(), ple_emb.ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
        const std::array<SharedLinearTarget,2> padded_targets{{
            {&q4l.ple_key, p_key.ptr<float>()}, {&q4l.ple_value, p_val.ptr<float>()}
        }};
        if (!dispatch_shared_q8_1_linears(ctx, p_ple.ptr<float>(), padded, ple_in_dim, padded_targets, use_fused, verify)) {
            dispatch_linear(ctx, p_ple.ptr<float>(), q4l.ple_key, p_key.ptr<float>(), padded, hc_dim, ple_in_dim, use_fused, verify);
            dispatch_linear(ctx, p_ple.ptr<float>(), q4l.ple_value, p_val.ptr<float>(), padded, H, ple_in_dim, use_fused, verify);
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(key_raw.ptr(), p_key.ptr(), key_raw.nbytes(), cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(val.ptr(), p_val.ptr(), val.nbytes(), cudaMemcpyDeviceToDevice, stream));
    } else if (!dispatch_shared_q8_1_linears(ctx, ple_emb.ptr<float>(), M, ple_in_dim, ple_targets, use_fused, verify)) {
        dispatch_linear(ctx, ple_emb.ptr<float>(), q4l.ple_key, key_raw.ptr<float>(), M, hc_dim, ple_in_dim, use_fused, verify);
        dispatch_linear(ctx, ple_emb.ptr<float>(), q4l.ple_value, val.ptr<float>(), M, H, ple_in_dim, use_fused, verify);
    }

    auto key = cuda_scratch(ctx, {M, hc_dim});
    auto query = cuda_scratch(ctx, {M, hc_dim});
    cuda_ops::hc_grouped_rmsnorm_f32(key_raw.ptr<float>(), q4l.ple_norm_key.ptr<float>(), key.ptr<float>(), M, hc, H, eps, stream);
    if (res_bf16) {
        cuda_ops::hc_grouped_rmsnorm_bf16_to_f32(static_cast<const uint16_t*>(res_hc_raw), q4l.ple_norm_query.ptr<float>(), query.ptr<float>(), M, hc, H, eps, stream);
    } else {
        cuda_ops::hc_grouped_rmsnorm_f32(static_cast<const float*>(res_hc_raw), q4l.ple_norm_query.ptr<float>(), query.ptr<float>(), M, hc, H, eps, stream);
    }

    // Reuse dead activation buffers: key_raw died after key rmsnorm; key/query die after gating.
    Tensor gated = key_raw;
    cuda_ops::ple_gate_value_f32(key.ptr<float>(), query.ptr<float>(), val.ptr<float>(), gated.ptr<float>(), M, hc, H, stream);

    Tensor norm_gated = key;
    cuda_ops::hc_grouped_rmsnorm_f32(gated.ptr<float>(), q4l.ple_norm_conv.ptr<float>(), norm_gated.ptr<float>(), M, hc, H, eps, stream);

    const bool read_only = q4_replay != nullptr;
    if (read_only && q4_replay->ple_norm_record.data) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            q4_replay->ple_norm_record.ptr(), norm_gated.ptr(),
            static_cast<size_t>(M) * hc_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
    if (res_bf16) {
        cuda_ops::ple_dilated_conv1d_silu_add_bf16(
            norm_gated.ptr<float>(), q4l.ple_conv1d.ptr<float>(), q4_state.ple_conv_state.ptr<float>(),
            gated.ptr<float>(), static_cast<uint16_t*>(res_hc_raw), M, hc_dim, q4.ple_conv_kernel, q4.ple_ngram_size,
            /*update_state=*/!read_only, stream);
    } else {
        cuda_ops::ple_dilated_conv1d_silu_add_f32(
            norm_gated.ptr<float>(), q4l.ple_conv1d.ptr<float>(), q4_state.ple_conv_state.ptr<float>(),
            gated.ptr<float>(), static_cast<float*>(res_hc_raw), M, hc_dim, q4.ple_conv_kernel, q4.ple_ngram_size,
            /*update_state=*/!read_only, stream);
    }
}

struct PromptPanel {
    const Tensor* weight = nullptr;
    const void* packed = nullptr;

    bool project(CudaContext& ctx, const float* x, const Tensor& w, float* y, int rows, int n, int k) const {
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
        if (!packed || &w != weight || rows != 1024 || k != 2048 || w.shape[0] != n ||
            !x || !y || (reinterpret_cast<uintptr_t>(y) & 7u)) return false;
        auto& arena = ctx.scratch_arena();
        auto frame = arena.scoped_rewind();
        const size_t first = detail::checked_align_up(arena.used(), size_t{256});
        const auto bytes = cuda_ops::q4_panel_bytes(rows);
        if ((reinterpret_cast<uintptr_t>(x) & 15u) || first > arena.capacity() ||
            bytes > arena.capacity() - first) return false;
        FUSIONRT_CUDA_CHECK(cuda_ops::project_q4_panel(x, arena.alloc(bytes), packed, y, n, ctx.stream()));
        return true;
#else
        (void)ctx; (void)x; (void)w; (void)y; (void)rows; (void)n; (void)k;
        return false;
#endif
    }
};

#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
PromptPanel prepare_prompt_panel(CudaContext& ctx, const Tensor& w, bool ple, bool bf16) {
    constexpr int n = 2 * 16 * 128 + 2 * 32 * 128 + 2 * 32;
    if (!w.data || w.dtype != DType::Q4_A || w.hadamard_block || w.ndim != 2 ||
        w.shape[0] != n || w.shape[1] != 2048 || !w.is_contiguous() ||
        (reinterpret_cast<uintptr_t>(w.ptr()) & 15u)) return {};
    // All allocations are carved out of existing scratch. Keep the packed
    // projection, its 4096-wide output and the recurrent workspace usable.
    constexpr size_t rows = 1024, h = 2048, hc = 4, v = 32 * 128;
    const size_t rec = cuda_ops::gated_deltanet_prefill_scratch_floats(rows, 16, 32, 128, 128) * sizeof(float);
    const size_t q8 = rows * row_nbytes(DType::Q8_1, v);
    const size_t post = cuda_ops::gdn_can_pack_output(rows, 128, 128, bf16)
        ? q8 + rec : rows * v * sizeof(float) + detail::checked_align_up(rec, size_t{256}) + q8;
    const size_t pre = cuda_ops::q4_panel_bytes(rows);
    const size_t gdn = rows * n * sizeof(float) + std::max(pre, post);
    // PLE materializes key_raw, key, query and value using the same scratch.
    const size_t reserve = std::max(gdn, ple ? (3 * hc + 1) * h * rows * sizeof(float) : 0);
    auto& arena = ctx.scratch_arena();
    const size_t first = detail::checked_align_up(arena.used(), size_t{256});
    const auto bytes = cuda_ops::q4_panel_bytes(n);
    const auto room = arena.capacity() - std::min(arena.capacity(), first);
    if (bytes + reserve > room) return {};
    auto rewind = arena.scoped_rewind();
    auto* panel = arena.alloc(bytes);
    const auto status = cuda_ops::prepare_q4_panel(w.ptr<BlockQ4_A>(), panel, n, ctx.stream());
    if (status == cudaErrorNotSupported) return {};
    FUSIONRT_CUDA_CHECK(status);
    rewind.commit();
    return {&w, panel};
}
#endif


void run_qwen4_gdn(CudaContext& ctx, const CudaGatedDeltaNetLayer& L, const CudaGdnState& state,
                   size_t gdn_index, const float* attn_in, float* attn_out,
                   int M, bool use_fused, bool verify, GdnReplay* replay, int recurrence_rows = 0,
                   PromptPanel panel = {}) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& c = L.cfg;
    const int H = c.hidden_size;
    const int nk = c.num_k_heads, nv = c.num_v_heads, dk = c.head_k_dim, dv = c.head_v_dim;
    const int conv_dim = 2 * nk * dk + nv * dv;
    const int v_dim = nv * dv;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    const bool bf16_state = state.recurrence.dtype == DType::BF16;

    const float* qkv_p = nullptr;
    const float* z_p = nullptr;
    const float* a_p = nullptr;
    const float* b_p = nullptr;
    int s_qkv = conv_dim, s_z = v_dim, s_a = nv, s_b = nv;

    const int total_proj = conv_dim + v_dim + 2 * nv;
    Tensor packed_out, qkv_t, z_t, a_t, b_t;
    pp_inner_time(g_pp_inner.gdn_proj, stream, [&]() {
        if (L.projection_packs[0].data && L.projection_packs[0].shape[0] == total_proj) {
            packed_out = cuda_scratch(ctx, {M, total_proj});
            if (!panel.project(ctx, attn_in, L.projection_packs[0], packed_out.ptr<float>(), M, total_proj, H))
                dispatch_linear(ctx, attn_in, L.projection_packs[0], packed_out.ptr<float>(), M, total_proj, H, use_fused, verify);
            qkv_p = packed_out.ptr<float>();
            z_p = qkv_p + conv_dim;
            a_p = z_p + v_dim;
            b_p = a_p + nv;
            s_qkv = s_z = s_a = s_b = total_proj;
        } else {
            qkv_t = cuda_scratch(ctx, {M, conv_dim});
            z_t = cuda_scratch(ctx, {M, v_dim});
            a_t = cuda_scratch(ctx, {M, nv});
            b_t = cuda_scratch(ctx, {M, nv});
            const std::array<SharedLinearTarget, 4> gdn_targets{{
                {&L.qkv_proj, qkv_t.ptr<float>()},
                {&L.z_proj, z_t.ptr<float>()},
                {&L.a_proj, a_t.ptr<float>()},
                {&L.b_proj, b_t.ptr<float>()},
            }};
            if (!dispatch_shared_q8_1_linears(ctx, attn_in, M, H, gdn_targets, use_fused, verify)) {
                dispatch_linear(ctx, attn_in, L.qkv_proj, qkv_t.ptr<float>(), M, conv_dim, H, use_fused, verify);
                dispatch_linear(ctx, attn_in, L.z_proj, z_t.ptr<float>(), M, v_dim, H, use_fused, verify);
                dispatch_linear(ctx, attn_in, L.a_proj, a_t.ptr<float>(), M, nv, H, use_fused, verify);
                dispatch_linear(ctx, attn_in, L.b_proj, b_t.ptr<float>(), M, nv, H, use_fused, verify);
            }
            qkv_p = qkv_t.ptr<float>();
            z_p = z_t.ptr<float>();
            a_p = a_t.ptr<float>();
            b_p = b_t.ptr<float>();
        }
    });

    const auto& output_weight = L.o_proj;
    const auto dtype = output_weight.dtype;
    float* y_raw = (verify && replay) ? alloc_gdn_verify_y_raw(ctx, M, nv, dk, dv) : nullptr;
    // Only fuse into the same native Q8_1 consumer dispatch_linear would use.
    const bool can_pack_base = use_fused && ctx.info().sm_major >= 8 &&
        cuda_ops::gdn_can_pack_output(M, dk, dv, bf16_state) && !output_weight.hadamard_block &&
        !is_weight_codec_dtype(dtype) && v_dim % dtype_block_size(dtype) == 0;
    const bool can_pack = can_pack_base && !verify && !replay;
    const auto gemv = can_pack && M == 1 ? decode_gemv(dtype) : nullptr;
    const bool mmq = can_pack && M > 1 && M >= ctx.mmq_crossover_m() && prefill_mmq(dtype);
    const bool is_fp4_or_mxfp4 = dtype == DType::NVFP4 || dtype == DType::NVFP4_SCALED || dtype == DType::MXFP4;
    const bool batched = can_pack_base && verify && replay && y_raw && !is_fp4_or_mxfp4 &&
        !cuda_ops::supports_packed_gemv_q8_1(dtype) && H > 0 &&
        use_batched_q8_1(ctx, output_weight, M, v_dim, use_fused, verify);
    cuda_ops::GdnOutput gdn_y;
    if (gemv || mmq || batched) {
        gdn_y.q8_1 = static_cast<BlockQ8_1*>(ctx.scratch_arena().alloc(
            static_cast<size_t>(M) * row_nbytes(DType::Q8_1, v_dim)));
    } else {
        gdn_y.f32 = cuda_scratch(ctx, {M, v_dim}).ptr<float>();
    }
    pp_inner_time(g_pp_inner.gdn_rec, stream, [&]() {
        if (replay && M > 1) {
            replay->record(ctx, gdn_index, L, state, M, {qkv_p, z_p, a_p, b_p},
                           {s_qkv, s_z, s_a, s_b}, gdn_y.f32, c.rms_norm_eps,
                           y_raw, gdn_y.q8_1);
        } else if (M == 1) {
            if (use_fused) {
                float* scratch = nullptr;
                if (dv >= 64 && (dk == 64 || dk == 128)) {
                    scratch = cuda_scratch(ctx, {conv_dim + v_dim + 2 * nv}).ptr<float>();
                }
                cuda_ops::fused_gated_deltanet_step(
                    qkv_p, z_p, a_p, b_p,
                    L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                    L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                    gdn_y, nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream, scratch,
                    c.tiled_value_heads, c.conv_kernel_size, bf16_state, c.sigmoid_output_gate);
            } else {
                auto sqkv = cuda_scratch(ctx, {conv_dim});
                auto sy = cuda_scratch(ctx, {v_dim});
                cuda_ops::unfused_gated_deltanet_step_f32(
                    qkv_p, z_p, a_p, b_p,
                    L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                    L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                    gdn_y.f32, sqkv.ptr<float>(), sy.ptr<float>(),
                    nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream, c.tiled_value_heads, c.conv_kernel_size,
                    bf16_state, c.sigmoid_output_gate);
            }
        } else {
            const int tile = recurrence_rows > 0 && M % recurrence_rows == 0 ? recurrence_rows : M;
            // Group independent projections without changing the recurrent
            // boundary. If workspace is tight, keep issuing one tile at a time.
            const auto grouped_floats = gdn_y.q8_1 && tile < M
                ? cuda_ops::gdn_grouped_scratch_floats(M, tile, nk, nv, dk, dv) : 0;
            const auto& arena = ctx.scratch_arena();
            const size_t start = detail::checked_align_up(arena.used(), size_t{256});
            const bool group_tiles = grouped_floats && start <= arena.capacity() &&
                grouped_floats <= (arena.capacity() - start) / sizeof(float);
            const int step = group_tiles ? M : tile;
            const size_t workspace = group_tiles ? grouped_floats
                : cuda_ops::gated_deltanet_prefill_scratch_floats(step, nk, nv, dk, dv);
            auto gdn_ws = cuda_scratch(ctx, {static_cast<int64_t>(workspace)});
            for (int row = 0; row < M; row += step) {
                const size_t r = static_cast<size_t>(row);
                auto dst = gdn_y;
                if (dst.q8_1) dst.q8_1 += r * static_cast<size_t>(v_dim / 32);
                if (dst.f32) dst.f32 += r * static_cast<size_t>(v_dim);
                cuda_ops::fused_gated_deltanet_prefill(
                    qkv_p + r * s_qkv, s_qkv, z_p + r * s_z, s_z, a_p + r * s_a, s_a, b_p + r * s_b, s_b,
                    L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                    L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                    dst, step, nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream,
                    gdn_ws.ptr<float>(), gdn_ws.numel(), c.tiled_value_heads, c.conv_kernel_size,
                    ctx.cost_hardware().sm_count, bf16_state, c.sigmoid_output_gate, group_tiles ? tile : 0);
            }
        }
    });
    pp_inner_time(g_pp_inner.gdn_out, stream, [&]() {
        if (gemv) {
            gemv(gdn_y.q8_1, output_weight.ptr(), attn_out, H, v_dim, stream, ctx.preferred_gemv_geometry());
        } else if (mmq) {
            cuda_ops::mmq_tuned_q8_1(gdn_y.q8_1, output_weight.ptr(), dtype, attn_out, M, H, v_dim,
                                   stream, ctx.cost_hardware(), &ctx.scratch_arena());
        } else if (batched) {
            if (dtype == DType::Q5_KA) {
                cuda_ops::gemv_batched_q5_ka_q8_1(gdn_y.q8_1, output_weight.ptr(), attn_out, M, H, v_dim,
                                                  stream, ctx.preferred_gemv_geometry());
            } else {
                bool used_mma = false;
                if (!cuda_ops::gemv_batched_q8_1(gdn_y.q8_1, output_weight.ptr(), dtype, attn_out, M, H, v_dim,
                                                 stream, {ctx.preferred_gemv_geometry().warps, 1}, false, used_mma)) {
                    throw std::runtime_error("Fused GDN verify Q8_1 batched GEMV failed to launch");
                }
            }
        } else {
            dispatch_linear(ctx, gdn_y.f32, output_weight, attn_out, M, H, v_dim, use_fused, verify);
        }
    });
}

struct QsaHoistedCells {
    void* keys = nullptr;
    void* values = nullptr;
    int capacity_tokens = 0;
    int packed_cells = 0;
};

void run_qwen4_qsa(CudaContext& ctx, const CudaDenseGQALayer& L, const CudaQwen4ExpLayer& q4l,
                   const Qwen4ExpConfig& q4, const CudaKvView& kv_state, CudaQwen4ExpState& q4_state,
                   const float* attn_in, float* attn_out, int M, int start_pos,
                   bool use_fused, bool verify, Qwen4ExpReplay* q4_replay,
                   const int* pos_dev = nullptr, const int* kv_len_dev = nullptr, int qsa_cap = 0,
                   const int32_t* mrope_positions = nullptr, int rope_offset = 0,
                   CudaQsaIndexerState* indexer_state = nullptr,
                   QsaHoistedCells* hoisted_cells = nullptr) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& c = L.cfg;
    const int H = c.hidden_size;
    const int nq = c.num_attention_heads, nkv = c.num_key_value_heads, hd = c.head_dim;
    const int q_dim = nq * hd, kv_dim = nkv * hd;
    const int rot_dim = c.rotary_dims();
    const float scale = L.attention_scale > 0.0f ? L.attention_scale : 1.0f / std::sqrt(static_cast<float>(hd));

    // 1. Project Q (+gate), K, V, and optional QSA indexer K/Q together so decode quantizes attn_in once.
    const bool has_indexer = q4l.qsa_index >= 0 && q4l.indexer_k_proj.data != nullptr;
    const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
    const int idx_h = q4.indexer_head_count;
    const int idx_d = q4.indexer_key_length;
    const cuda_ops::CudaMultimodalRope mrope{mrope_positions, rope_offset,
        c.mrope_sections[0], c.mrope_sections[1], c.mrope_sections[2]};
    const bool qsa_graph = (pos_dev != nullptr && kv_len_dev != nullptr &&
                            (M == 1 ? !q4_replay : (verify && q4_replay != nullptr)));
    const int max_q_pos = start_pos + M - 1;
    const bool use_sparse = attn_out && has_indexer && block_tokens > 0 && q4.qsa_top_k > 0 &&
                            (max_q_pos / block_tokens) > q4.qsa_top_k;
    const bool pad_qsa = !verify && qwen4_prefill::short_rows(M);
    const int proj_rows = pad_qsa ? 16 : M;
    const float* proj_in = attn_in;
    if (pad_qsa) {
        const auto in = cuda_scratch(ctx, {proj_rows, H});
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(in.ptr(), 0, in.nbytes(), stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(in.ptr(), attn_in, static_cast<size_t>(M)*H*sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream));
        proj_in = in.ptr<float>();
    }
    const int q_proj_rows = c.gated_q_attn ? 2 * q_dim : q_dim;
    const int total_qkv = q_proj_rows + 2 * kv_dim;
    const bool packed_qkv_ok = L.projection_packs[0].data && L.projection_packs[0].shape[0] == total_qkv;
    // A state-only pass can address just K and V in a row-packed matrix.
    // A transformed or separate projection retains its usual layout.
    const bool kv_only = !attn_out && packed_qkv_ok && L.projection_packs[0].dtype == DType::Q4_A &&
        !L.projection_packs[0].hadamard_block && L.projection_packs[0].ndim == 2 && L.projection_packs[0].is_contiguous();
    const auto kv_projection = kv_only ? L.projection_packs[0].slice_dim0(q_proj_rows, 2 * kv_dim) : Tensor{};
    const Tensor& qkv_projection = kv_only ? kv_projection : L.projection_packs[0];
    const int projection_width = kv_only ? 2 * kv_dim : total_qkv;
    // When gated Q attention splits Q and gate into dedicated buffers, allocate the
    // attention-live buffers first so dead QKV/indexer projections (~38.5 MiB at M=1024)
    // rewind cleanly before sparse attention executes.
    const bool release_proj_early = attn_out != nullptr && c.gated_q_attn;
    Tensor q_split, gate_split, attn_raw, topk_blocks;
    if (release_proj_early) {
        q_split = cuda_scratch(ctx, {M, q_dim});
        gate_split = cuda_scratch(ctx, {M, q_dim});
        attn_raw = cuda_scratch(ctx, {M, q_dim});
        if (use_sparse) topk_blocks = cuda_scratch(ctx, {M, q4.qsa_top_k}, DType::I32);
    }
    const auto proj_mark = ctx.scratch_arena().mark();
    Tensor k_idx_raw, q_idx, packed_qkv, q_full_t, k_t, v_t;
    float* q_full_p = nullptr;
    float* k_p = nullptr;
    float* v_p = nullptr;
    int q_stride = q_proj_rows, k_stride = kv_dim, v_stride = kv_dim;

    if (packed_qkv_ok) {
        packed_qkv = cuda_scratch(ctx, {proj_rows, projection_width});
        q_full_p = packed_qkv.ptr<float>();
        k_p = q_full_p + (kv_only ? 0 : q_proj_rows);
        v_p = k_p + kv_dim;
        q_stride = k_stride = v_stride = projection_width;
    } else {
        q_full_t = cuda_scratch(ctx, {proj_rows, q_proj_rows});
        k_t = cuda_scratch(ctx, {proj_rows, kv_dim});
        v_t = cuda_scratch(ctx, {proj_rows, kv_dim});
        q_full_p = q_full_t.ptr<float>();
        k_p = k_t.ptr<float>();
        v_p = v_t.ptr<float>();
    }
    if (has_indexer) k_idx_raw = cuda_scratch(ctx, {proj_rows, idx_d});
    if (use_sparse) q_idx = cuda_scratch(ctx, {proj_rows, idx_h * idx_d});

    std::array<SharedLinearTarget, 5> qsa_targets{};
    size_t qsa_target_count = 0;
    if (has_indexer) qsa_targets[qsa_target_count++] = {&q4l.indexer_k_proj, k_idx_raw.ptr<float>()};
    if (use_sparse) qsa_targets[qsa_target_count++] = {&q4l.indexer_q_proj, q_idx.ptr<float>()};
    if (packed_qkv_ok) {
        qsa_targets[qsa_target_count++] = {&qkv_projection, packed_qkv.ptr<float>()};
    } else {
        qsa_targets[qsa_target_count++] = {&L.q_proj, q_full_p};
        qsa_targets[qsa_target_count++] = {&L.k_proj, k_p};
        qsa_targets[qsa_target_count++] = {&L.v_proj, v_p};
    }
    bool shared_qsa_ok = false;
    pp_inner_time(g_pp_inner.qsa_proj, stream, [&]() {
        shared_qsa_ok = dispatch_shared_q8_1_linears(
            ctx, proj_in, proj_rows, H, std::span<const SharedLinearTarget>(qsa_targets.data(), qsa_target_count),
            use_fused, verify);
        if (!shared_qsa_ok) {
            if (has_indexer) {
                dispatch_linear(ctx, proj_in, q4l.indexer_k_proj, k_idx_raw.ptr<float>(), proj_rows, idx_d, H, use_fused, verify);
            }
            if (packed_qkv_ok) {
                dispatch_linear(ctx, proj_in, qkv_projection, packed_qkv.ptr<float>(), proj_rows, projection_width, H, use_fused, verify);
            } else {
                dispatch_linear(ctx, proj_in, L.q_proj, q_full_p, proj_rows, q_proj_rows, H, use_fused, verify);
                dispatch_linear(ctx, proj_in, L.k_proj, k_p, proj_rows, kv_dim, H, use_fused, verify);
                dispatch_linear(ctx, proj_in, L.v_proj, v_p, proj_rows, kv_dim, H, use_fused, verify);
            }
        }
    });
    CudaQsaIndexerState* qs_ptr = has_indexer
        ? (indexer_state ? indexer_state : &q4_state.qsa[static_cast<size_t>(q4l.qsa_index)])
        : nullptr;
    if (has_indexer) {
        auto& qs = *qs_ptr;
        if (qsa_graph && M == 1 && qs.pooled_k.data && qs.raw_tail_k.data) {
            cuda_ops::qsa_append_and_pool_m1_f32(
                k_idx_raw.ptr<float>(), qs.pooled_k.ptr<float>(), qs.raw_tail_k.ptr<float>(),
                q4l.indexer_k_norm.ptr<float>(), pos_dev, start_pos, block_tokens, idx_d, rot_dim,
                c.rms_norm_eps, /*offset_norm=*/false, c.rope_theta, stream);
        } else {
            if (q4_replay) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    q4_replay->qsa_raw_k[static_cast<size_t>(q4l.qsa_index)].ptr(),
                    k_idx_raw.ptr(), static_cast<size_t>(M) * idx_d * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (qsa_graph && q4_replay && qs.pooled_k.data && qs.raw_tail_k.data) {
                cuda_ops::qsa_pool_verify_dev_f32(
                    k_idx_raw.ptr<float>(), qs.pooled_k.ptr<float>(), qs.raw_tail_k.ptr<float>(),
                    q4l.indexer_k_norm.ptr<float>(), pos_dev, M, block_tokens, idx_d, rot_dim,
                    c.rms_norm_eps, /*offset_norm=*/false, c.rope_theta, stream);
            } else {
                update_qsa_indexer_cache(ctx, qs,
                                         k_idx_raw.ptr<float>(), q4l.indexer_k_norm, M, start_pos,
                                         block_tokens, idx_d, rot_dim, c.rms_norm_eps, c.rope_theta,
                                         /*update_tail=*/q4_replay == nullptr, mrope);
            }
        }
    }

    float* q_p = q_full_p;
    float* gate_p = nullptr;
    if (attn_out && c.gated_q_attn) {
        cuda_ops::split_q_gate_f32(q_full_p, q_split.ptr<float>(), gate_split.ptr<float>(), M, nq, hd, stream, q_stride);
        q_p = q_split.ptr<float>();
        gate_p = gate_split.ptr<float>();
        q_stride = q_dim;
    }

    cuda_ops::batched_qk_norm_rope_kv_append_f32(
        q_p, k_p, v_p, L.q_norm_w.ptr<float>(), L.k_norm_w.ptr<float>(),
        nullptr, nullptr, M, attn_out ? nq : 0, nkv, hd, rot_dim, start_pos, c.max_seq_len,
        c.rope_theta, c.rms_norm_eps, c.rope_neox, stream, q_stride, k_stride, v_stride,
        L.rope_factors.ptr<float>(), kv_state.dtype, kv_state, L.v_norm, qsa_graph ? pos_dev : nullptr, mrope, nullptr);

    // State-only prompt: normalized keys and values and the indexer's rolling
    // state are complete. No caller observes the gated attention output.
    if (!attn_out) return;
    // 3. Attention: sparse QSA when eligible blocks exceed top_k, otherwise exact dense GQA
    if (!release_proj_early) {
        attn_raw = cuda_scratch(ctx, {M, q_dim});
        if (use_sparse) topk_blocks = cuda_scratch(ctx, {M, q4.qsa_top_k}, DType::I32);
    }
    // A verify batch can straddle the sparse cutoff. Use the decode
    // reduction for its dense prefix and for short ungated prompt tails.
    // Gated prompts must retain their original prefill reduction order.
    const bool match_decode = verify || !c.gated_q_attn;
    const bool dense_graph = qsa_graph && !use_sparse && has_indexer && kv_state.pages && !kv_state.latent &&
                             M > 1 && M <= cuda_ops::kQsaVerifyMaxRows;
    const int dense_rows = match_decode && (!qsa_graph || dense_graph) && has_indexer && kv_state.pages && !kv_state.latent &&
                           M > 1 && M <= cuda_ops::kQsaVerifyMaxRows
        ? (dense_graph ? M : cuda_ops::qsa_dense_prefix(start_pos, M, block_tokens, q4.qsa_top_k)) : 0;
    if (dense_rows) {
        const int capacity = dense_graph && qsa_cap > 0
            ? qsa_cap : cuda_ops::qsa_dense_capacity(c.max_seq_len, block_tokens, q4.qsa_top_k);
        cuda_ops::qsa_verify_dense_f32(ctx, q_p, q_stride, kv_state, attn_raw.ptr<float>(), dense_rows,
                                       nq, nkv, hd, start_pos, capacity, c.max_seq_len, scale, kMaxDecodeSplits,
                                       dense_graph ? kv_len_dev : nullptr);
    }
    if (use_sparse) {
        pp_inner_time(g_pp_inner.qsa_idx, stream, [&]() {
            if (!shared_qsa_ok) {
                dispatch_linear(ctx, proj_in, q4l.indexer_q_proj, q_idx.ptr<float>(), proj_rows, idx_h * idx_d, H, use_fused, verify);
            }
            cuda_ops::qsa_norm_rope_q_f32(q_idx.ptr<float>(), q4l.indexer_q_norm.ptr<float>(),
                                          M, idx_h, idx_d, rot_dim, c.rms_norm_eps, c.rope_theta, start_pos, stream,
                                          qsa_graph ? pos_dev : nullptr, mrope);
            const int total_blocks = qsa_graph && qsa_cap > 0 ? qsa_cap : ((start_pos + M) / block_tokens);
            const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_d));
            qsa_indexer_topk_tiled(
                ctx, q_idx.ptr<float>(), qs_ptr->pooled_k.ptr<float>(),
                topk_blocks.ptr<int32_t>(), M, idx_h, idx_d, total_blocks, start_pos,
                q4.qsa_top_k, idx_scale, /*relu_scores=*/true, qsa_graph ? pos_dev : nullptr);
        });
        // Reclaim dead packed_qkv + k_idx_raw + q_idx (~38.5 MiB) before QSA attention.
        if (release_proj_early) ctx.scratch_arena().reset(proj_mark);
        pp_inner_time(g_pp_inner.qsa_attn, stream, [&]() {
            const auto rewind_split = ctx.scratch_arena().scoped_rewind();
            const bool dequant_f16 = !qwen4_prefill::active && !qsa_graph && M >= 64 && kv_state.pages != nullptr &&
                (hd == 128 || hd == 256) &&
                (kv_state.dtype == DType::TQ3 || kv_state.dtype == DType::NVFP4 ||
                 kv_state.dtype == DType::K8V4 || kv_state.dtype == DType::K4V4 || kv_state.dtype == DType::Q8_0);
            const int total_kv_toks = start_pos + M;
            const size_t f16_plane_bytes = static_cast<size_t>(total_kv_toks) * nkv * hd * sizeof(uint16_t);
            const size_t avail_scratch = ctx.scratch_arena().capacity() > ctx.scratch_arena().used()
                ? (ctx.scratch_arena().capacity() - ctx.scratch_arena().used()) : 0;
            // Both compact Q4 planes fit in the space of one FP16 plane.
            // Try packed cells before allocating split_scratch (which qsa_try_cells never uses).
            constexpr size_t headroom = 8ULL << 20;
            bool packed = false;
            if (dequant_f16 && (kv_state.dtype == DType::K4V4 || kv_state.dtype == DType::NVFP4) && hd == 256) {
                if (hoisted_cells && hoisted_cells->keys && hoisted_cells->values &&
                    total_kv_toks <= hoisted_cells->capacity_tokens) {
                    packed = cuda_ops::qsa_try_cells(
                        kv_state, hoisted_cells->keys, hoisted_cells->values, q_p,
                        topk_blocks.ptr<int32_t>(), attn_raw.ptr<float>(),
                        M, nq, nkv, hd, q4.qsa_top_k, start_pos, scale, q_stride, stream,
                        &hoisted_cells->packed_cells);
                } else if (f16_plane_bytes + headroom <= avail_scratch) {
                    auto rewind_cells = ctx.scratch_arena().scoped_rewind();
                    auto cells = cuda_scratch(ctx, {total_kv_toks, nkv, hd}, DType::F16);
                    auto* keys = cells.ptr<uint8_t>();
                    packed = cuda_ops::qsa_try_cells(
                        kv_state, keys, keys + f16_plane_bytes / 2, q_p,
                        topk_blocks.ptr<int32_t>(), attn_raw.ptr<float>(),
                        M, nq, nkv, hd, q4.qsa_top_k, start_pos, scale, q_stride, stream);
                }
            }
            if (!packed) {
                const int sparse_rows = M - dense_rows;
                const size_t split_floats =
                    cuda_ops::qsa_sparse_gqa_split_floats(sparse_rows, nq, nkv, hd, q4.qsa_top_k);
                Tensor split_scratch;
                if (split_floats > 0) {
                    split_scratch = cuda_scratch(ctx, {static_cast<int64_t>(split_floats)});
                }
                const size_t avail_after_split = ctx.scratch_arena().capacity() > ctx.scratch_arena().used()
                    ? (ctx.scratch_arena().capacity() - ctx.scratch_arena().used()) : 0;
                if (dequant_f16 && f16_plane_bytes * 2 + headroom <= avail_after_split) {
                    auto k_f16 = cuda_scratch(ctx, {total_kv_toks, nkv, hd}, DType::F16);
                    auto v_f16 = cuda_scratch(ctx, {total_kv_toks, nkv, hd}, DType::F16);
                    cuda_ops::qsa_dequant_kv_to_f16(kv_state, k_f16.ptr(), v_f16.ptr(), total_kv_toks, nkv, hd, stream);
                    CudaKvView flat_f16{};
                    flat_f16.dtype = DType::F16;
                    cuda_ops::qsa_sparse_gqa_f32(
                        q_p, reinterpret_cast<const float*>(k_f16.ptr()), reinterpret_cast<const float*>(v_f16.ptr()),
                        flat_f16, topk_blocks.ptr<int32_t>(),
                        attn_raw.ptr<float>(), M, nq, nkv, hd, q4.qsa_top_k, start_pos, scale, stream,
                        split_floats > 0 ? split_scratch.ptr<float>() : nullptr, split_floats,
                        nullptr, q_stride);
                } else {
                    cuda_ops::qsa_sparse_gqa_f32(
                        q_p + static_cast<size_t>(dense_rows) * q_stride, nullptr, nullptr, kv_state,
                        topk_blocks.ptr<int32_t>() + dense_rows * q4.qsa_top_k,
                        attn_raw.ptr<float>() + dense_rows * q_dim, sparse_rows, nq, nkv, hd, q4.qsa_top_k,
                        start_pos + dense_rows, scale, stream,
                        split_floats > 0 ? split_scratch.ptr<float>() : nullptr, split_floats,
                        qsa_graph ? pos_dev : nullptr, q_stride);
                }
            }
            if (c.gated_q_attn) {
                cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, M * q_dim, stream);
            }
        });
    } else if (dense_rows) {
        if (release_proj_early) ctx.scratch_arena().reset(proj_mark);
        if (c.gated_q_attn)
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, M * q_dim, stream);
    } else if (M == 1) {
        const int visible = qsa_graph && qsa_cap > 0 ? qsa_cap : (start_pos + 1);
        const int splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), visible,
            nq, nkv, hd, kv_state.dtype, kMaxDecodeSplits);
        auto part_out = cuda_scratch(ctx, {nq, splits, hd});
        auto part_ml = cuda_scratch(ctx, {nq, splits, 2});
        cuda_ops::gqa_splitk_decode_f32(
            q_p, nullptr, nullptr, attn_raw.ptr<float>(), part_out.ptr<float>(), part_ml.ptr<float>(),
            nq, nkv, hd, qsa_graph ? kv_len_dev : nullptr, visible, c.max_seq_len, scale, splits, stream, true,
            kv_state.dtype, nullptr, nullptr, kv_state, 0);
        if (c.gated_q_attn) {
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, q_dim, stream);
        }
    } else if ((hd == 64 || hd == 128 || hd == 256 || hd == 512) &&
               (kv_state.dtype == DType::F16 || kv_state.dtype == DType::Q8_0 ||
                kv_state.dtype == DType::K8V4 || kv_state.dtype == DType::K4V4 ||
                kv_state.dtype == DType::NVFP4 || kv_state.dtype == DType::TQ3 ||
                kv_state.dtype == DType::BF16 || kv_state.dtype == DType::F8_E4M3 ||
                (hd != 512 && kv_state.dtype == DType::F32 && start_pos + M >= 512))) {
        cuda_ops::gqa_prefill_online_f32(
            q_p, q_stride, kv_state, attn_raw.ptr<float>(), M, nq, nkv, hd, start_pos, scale, stream, 0, nullptr);
        if (c.gated_q_attn) {
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, M * q_dim, stream);
        }
    } else {
        cuda_ops::gqa_prefill_causal_f32(
            q_p, nullptr, nullptr, attn_raw.ptr<float>(), M, nq, nkv, hd, start_pos, c.max_seq_len,
            scale, stream, q_stride, kv_state.dtype, kv_state, 0, true, nullptr);
        if (c.gated_q_attn) {
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, M * q_dim, stream);
        }
    }

    pp_inner_time(g_pp_inner.qsa_out, stream, [&]() {
        if (pad_qsa) {
            auto p_input = cuda_scratch(ctx, {proj_rows, q_dim});
            auto p_output = cuda_scratch(ctx, {proj_rows, H});
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(p_input.ptr(), 0, p_input.nbytes(), stream));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(p_input.ptr(), attn_raw.ptr(), attn_raw.nbytes(),
                                                cudaMemcpyDeviceToDevice, stream));
            dispatch_linear(ctx, p_input.ptr<float>(), L.o_proj, p_output.ptr<float>(), proj_rows, H, q_dim, use_fused, verify);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(attn_out, p_output.ptr(), static_cast<size_t>(M)*H*sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
        } else {
            dispatch_linear(ctx, attn_raw.ptr<float>(), L.o_proj, attn_out, M, H, q_dim, use_fused, verify);
        }
    });
}

void project_qwen4_mtp_hc(CudaContext& ctx, const CudaModelWeights& weights,
                          const Tensor& ids, const float* seed_hc, float* res_hc_out,
                          int rows, bool zero_first, bool use_fused, const float* staged_embeddings = nullptr) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = weights.config();
    const auto& mtp = weights.mtp();
    const int H = cfg.dense.hidden_size;
    const int hc = cfg.qwen4exp.residual_streams;
    const int hc_dim = hc * H;
    const float eps = cfg.dense.rms_norm_eps;

    if (!staged_embeddings) {
        const auto emb = cuda_scratch(ctx, {rows, H});
        cuda_ops::embed_lookup_f32(mtp.embedding.ptr(), mtp.embedding.dtype, ids.ptr<int32_t>(),
                                   emb.ptr<float>(), rows, H, static_cast<int>(mtp.embedding.shape[0]), stream);
        staged_embeddings = emb.ptr<float>();
    }
    auto e_norm = cuda_scratch(ctx, {rows, H});
    cuda_ops::rmsnorm_f32(staged_embeddings, mtp.enorm.ptr<float>(), e_norm.ptr<float>(), rows, H, eps, stream);

    auto h_norm = cuda_scratch(ctx, {rows, hc_dim});
    const int zero_rows = zero_first ? 1 : 0;
    if (zero_first) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(h_norm.ptr(), 0, static_cast<size_t>(hc_dim) * sizeof(float), stream));
    }
    if (rows > zero_rows) {
        // The draft stem shares one RMS across all residual streams, unlike the trunk HC mixer.
        cuda_ops::rmsnorm_f32(seed_hc, mtp.hnorm.ptr<float>(),
                              h_norm.ptr<float>() + static_cast<size_t>(zero_rows) * hc_dim,
                              rows - zero_rows, hc_dim, eps, stream);
    }

    auto concat = cuda_scratch(ctx, {rows * hc, 2 * H});
    cuda_ops::mtp_hc_concat_f32(e_norm.ptr<float>(), h_norm.ptr<float>(), concat.ptr<float>(), rows, hc, H, stream);
    dispatch_linear(ctx, concat.ptr<float>(), mtp.projection, res_hc_out, rows * hc, H, 2 * H, use_fused);
    if (mtp.projection_scale != 1.0f) {
        cuda_ops::scale_f32(res_hc_out, rows * hc_dim, mtp.projection_scale, stream);
    }
}

}  // namespace

Qwen4ExpReplay::Qwen4ExpReplay(CudaContext& ctx, const CudaModelWeights& weights, int max_rows) {
    const auto& cfg = weights.config();
    const auto& q4 = cfg.qwen4exp;
    const int hc_dim = q4.residual_streams * cfg.dense.hidden_size;
    if (q4.has_ple() && q4.ple_conv_kernel > 1) {
        ple_norm_record = cuda_scratch(ctx, {max_rows, hc_dim});
    }
    const int qsa_n = weights.qwen4exp().qsa_layer_count;
    if (qsa_n > 0 && q4.indexer_key_length > 0) {
        qsa_raw_k.reserve(static_cast<size_t>(qsa_n));
        for (int i = 0; i < qsa_n; ++i) {
            qsa_raw_k.push_back(cuda_scratch(ctx, {max_rows, q4.indexer_key_length}));
        }
    }
}

void Qwen4ExpReplay::fold(CudaContext& ctx, const CudaModelWeights& weights,
                          CudaQwen4ExpState& state, int columns) const {
    if (columns <= 0) return;
    const auto& cfg = weights.config();
    const auto& q4 = cfg.qwen4exp;
    const auto& q4w = weights.qwen4exp();
    const int hc_dim = q4.residual_streams * cfg.dense.hidden_size;
    if (ple_norm_record.data && state.ple_conv_state.data) {
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const int hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
        advance_ple_conv_state(ctx, state.ple_conv_state, ple_norm_record.ptr<float>(), columns, hc_dim, hist);
    }
    if (q4.has_ple() && !tokens.empty()) {
        const int take = std::min(columns, static_cast<int>(tokens.size()));
        update_ple_prev_tokens(state.ple_prev_tokens, std::span<const int32_t>(tokens.data(), take),
                               q4.ple_ngram_size - 1);
    }
    const int rot_dim = cfg.dense.rotary_dims();
    for (int il = 0; il < cfg.num_layers; ++il) {
        const auto& q4l = q4w.layers[static_cast<size_t>(il)];
        if (q4l.qsa_index < 0 || static_cast<size_t>(q4l.qsa_index) >= qsa_raw_k.size()) continue;
        const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
        // Verify already pooled every complete block while this layer
        // was resident. Its staged norm may now belong to a later layer.
        update_qsa_indexer_cache(ctx, state.qsa[static_cast<size_t>(q4l.qsa_index)],
                                 qsa_raw_k[static_cast<size_t>(q4l.qsa_index)].ptr<float>(),
                                 q4l.indexer_k_norm, columns, start_pos, block_tokens,
                                 q4.indexer_key_length, rot_dim, cfg.dense.rms_norm_eps,
                                 cfg.dense.rope_theta, /*update_tail=*/true, mrope,
                                 /*already_pooled=*/weights.weight_staging().streams_layer(il));
    }
    state.committed_tokens = start_pos + columns;
}

void execute_qwen4exp_trunk_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const Tensor& tok_embd_in, std::span<const int32_t> host_tokens, Tensor& logits_buf,
    int M, int start_pos, bool use_fused, bool compute_logits, bool all_logits,
    bool verify, float* nextn_out,
    GdnReplay* gdn_replay, Qwen4ExpReplay* q4_replay,
    LayerTrace* layer_trace, bool use_graph, bool reuse_embedding_scratch,
    const int* pos_dev, const int* kv_len_dev,
    CudaSessionManager* verify_sessions, int verify_kv_end,
    const int32_t* mrope_positions, int rope_offset,
    const DraftObservation* draft_observation, CudaPromptGroup* group, CudaPromptSuffix* suffix, CudaPrefillProgress* progress,
    bool bf16_res_hc) {
    const qwen4_prefill::ScopedPromptMath canonical(!verify && !q4_replay && M >= 2 && qwen4_prefill::enabled());
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = weights.config();
    const auto& q4 = cfg.qwen4exp;
    const auto& q4w = weights.qwen4exp();
    const int H = cfg.dense.hidden_size;
    const int hc = q4.residual_streams;
    const int hc_dim = hc * H;
    const int hc_lr = q4.hc_low_rank;
    const float eps = cfg.dense.rms_norm_eps;
    if (q4_replay) {
        q4_replay->mrope = {mrope_positions, rope_offset,
            cfg.dense.mrope_sections[0], cfg.dense.mrope_sections[1], cfg.dense.mrope_sections[2]};
    }

    const auto& loop_plan = weights.loop_plan();
    const bool loop_enabled = loop_plan.enabled();
    if (loop_enabled && (q4_replay || gdn_replay)) {
        throw std::logic_error("Qwen4Exp replay verification is not supported when loop_plan is enabled");
    }
    if (loop_enabled) {
        group = nullptr;
        suffix = nullptr;
    }

    // 1. Lookup PLE n-gram embeddings on CPU/SSD pager and upload [M, ple_in_dim]
    auto& dp = decode_step_prof();
    const bool step_prof = dp.active && M == 1;
    const bool pending_mrope = !q4_state.qsa.empty() && q4_state.qsa.front().tail_rope.block >= 0 &&
        start_pos % q4.qsa_block_tokens != 0 &&
        q4_state.qsa.front().tail_rope.block == start_pos / q4.qsa_block_tokens;
    // DFlash receives device positions only for reusable verification widths.
    // Avoid capturing one-off tail graphs on memory-constrained devices.
    const bool graph_m_ok = draft_observation ? (verify && pos_dev && kv_len_dev) : (M >= 1 && M <= 8);
    const bool can_graph = !loop_enabled && !group && use_graph && !weights.streams_weights() && !mrope_positions &&
        graph_m_ok && !layer_trace && !ctx.moe_route_trace && !step_prof &&
        (!draft_observation || draft_observation->skip_rows == 0);

    static const bool prefill_prof_env = []() {
        const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
        return e && e[0] == '1';
    }();
    // Timers synchronize the stream, which invalidates capture. Replayed
    // segments also bypass the host callbacks that delimit each measurement.
    const bool prefill_prof = prefill_prof_env && M > 1 && !can_graph;
    struct PrefillProf {
        bool on = false;
        double ple_lookup_ms = 0, ple_h2d_ms = 0, ple_proj_ms = 0;
        double hc_ms = 0, gdn_ms = 0, qsa_ms = 0, moe_ms = 0, lm_ms = 0;
        std::chrono::steady_clock::time_point t_wall0;
    } pp{prefill_prof};
    auto pp_run = [&](double& acc, auto&& fn) {
        if (!pp.on) { fn(); return; }
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (pp.on) { pp.t_wall0 = std::chrono::steady_clock::now(); g_pp_inner.reset(true); }
    else { g_pp_inner.on = false; }
    auto ensure_ev = [](cudaEvent_t& ev) {
        if (!ev) FUSIONRT_CUDA_CHECK(cudaEventCreate(&ev));
    };
    // Speculative rows are immutable until verify returns. Keep the same
    // n-gram arithmetic and the same pinned slot, but allow independent
    // layers to run before the first PLE consumer. A std::async future
    // joins on unwind; only the host thread ever calls CUDA APIs.
    std::future<void> lookup;
    float* ple_src = nullptr;
    size_t ple_count = 0;
    int first_ple = 0;
    Tensor ple_emb;
    auto finish_lookup = [&]() {
        if (lookup.valid()) lookup.get();
        q4w.ple_upload->upload(ple_emb.ptr<float>(), ple_count, stream);
    };
    if (q4.has_ple() && q4w.ple_table) {
        if (static_cast<int>(host_tokens.size()) < M) {
            throw std::invalid_argument("Qwen4Exp PLE lookup requires host token IDs");
        }
        const int ple_in_dim = q4w.ple_table->config().output_dim();
        auto& upload = *q4w.ple_upload;
        const int chunk_limit = upload.chunk_rows(ple_in_dim);
        const auto tokens = host_tokens.first(static_cast<size_t>(M));
        std::vector<int32_t> chunk_history;
        auto history = std::span<const int32_t>(q4_state.ple_prev_tokens);
        ple_emb = cuda_scratch(ctx, {M, ple_in_dim});
        if (verify && q4_replay && M > 1 && M <= chunk_limit && use_graph &&
            pos_dev && kv_len_dev && !group && !pp.on && !layer_trace && !ctx.moe_route_trace &&
            !mrope_positions && !rope_offset && !weights.streams_weights()) {
            while (first_ple < cfg.num_layers && !q4w.layers[static_cast<size_t>(first_ple)].has_ple)
                ++first_ple;
        }
        if (first_ple > 0 && first_ple < cfg.num_layers) {
            ple_src = upload.acquire();
            ple_count = static_cast<size_t>(M) * ple_in_dim;
            lookup = upload.start_lookup(ple_count,
                [table = q4w.ple_table, tokens, history](float* dst) {
                    table->lookup_tokens(tokens, history, dst);
                });
        }
        for (int row = 0; !ple_src && row < M;) {
            const int count = std::min(chunk_limit, M - row);
            const auto chunk = tokens.subspan(static_cast<size_t>(row), static_cast<size_t>(count));
            const auto t_ple0 = (step_prof || pp.on) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            q4w.ple_table->lookup_tokens(chunk, history, upload.acquire());
            if (step_prof || pp.on) {
                const double ple_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ple0).count();
                if (step_prof) dp.ple_lookup_ms += ple_ms;
                if (pp.on) pp.ple_lookup_ms += ple_ms;
            }
            if (step_prof) {
                ensure_ev(dp.ev_ple_a);
                ensure_ev(dp.ev_ple_b);
                dp.has_ple_h2d = true;
                FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_ple_a, stream));
            }
            pp_run(pp.ple_h2d_ms, [&]() {
                upload.upload(ple_emb.ptr<float>() + static_cast<size_t>(row) * ple_in_dim,
                              chunk.size() * ple_in_dim, stream);
            });
            if (step_prof) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_ple_b, stream));

            row += count;
            if (row < M) {
                // The upload tiles do not define the model's n-gram boundaries.
                // Carry the tail locally; speculative verification must not change the live history.
                if (row == count) chunk_history.assign(history.begin(), history.end());
                update_ple_prev_tokens(chunk_history, chunk, q4.ple_ngram_size - 1);
                history = chunk_history;
            }
        }
        if (q4_replay) {
            q4_replay->tokens.assign(host_tokens.begin(), host_tokens.begin() + M);
            q4_replay->start_pos = start_pos;
        } else {
            update_ple_prev_tokens(q4_state.ple_prev_tokens, host_tokens.first(static_cast<size_t>(M)),
                                   q4.ple_ngram_size - 1);
        }
    } else if (q4_replay) {
        q4_replay->tokens.assign(host_tokens.begin(), host_tokens.begin() + M);
        q4_replay->start_pos = start_pos;
    }

    // 2. Expand input embeddings [M, H] -> res_hc [M, hc, H]
    // Alias res_hc directly to nextn_out during prefill so M=4096 fits inside 384 MiB Arena
    // without duplicating the 128 MiB [M, hc*H] residual buffer.
    // Group only independent projections. Each recurrent update and sparse
    // attention step keeps the same row count as an ungrouped prompt.
    const bool grouped_prompt = group && start_pos > 0 && M > CudaPromptGroup::tile &&
        M % CudaPromptGroup::tile == 0 && M <= CudaPromptGroup::max_rows &&
        !verify && use_fused && !qwen4_prefill::active && !q4_replay && !gdn_replay &&
        !mrope_positions && !rope_offset && ctx.mmq_crossover_m() <= CudaPromptGroup::tile;
    const bool group_hc = grouped_prompt && CudaPromptGroup::tile == 8 &&
        ctx.info().sm_major >= 8 && hc == 4 && hc_lr == 256 && H == 2048;
    const int sub_cap = group ? CudaPromptGroup::tile :
        (!verify && !q4_replay && !gdn_replay) ? std::min(M, kMoePrefillLayerTileRows) : M;
    const bool tiled_moe = reuse_embedding_scratch && M > kMoePrefillUntiledRows;
    const bool alias_nextn = nextn_out != nullptr && !verify;
    const bool use_bf16_res = !loop_enabled && bf16_res_hc && alias_nextn && !verify && !layer_trace &&
        !all_logits && !group && !use_graph && M >= kMoePrefillLayerTileRows;
    auto res_hc = alias_nextn
        ? Tensor::make_contiguous({M, hc_dim}, use_bf16_res ? DType::BF16 : DType::F32, Backend::CUDA, nextn_out)
        : cuda_scratch(ctx, {M, hc_dim});
    // The prefill executor owns this scratch tensor and the stream consumes it
    // in the residual expand before any layer writes to its storage.
    auto mixed = tiled_moe ? tok_embd_in.slice_dim0(0, M) : cuda_scratch(ctx, {M, H});
    auto block_out = cuda_scratch(ctx, {grouped_prompt ? M : sub_cap, H});
    auto inject = cuda_scratch(ctx, {M, hc});

    const auto& dense_layers = weights.dense_layers();
    const auto& gdn_layers = weights.gdn_layers();
    const auto& moe_layers = weights.moe_layers();
    const int route_pos = ctx.moe_route_trace && ctx.moe_route_trace->enabled_for(&moe_layers) ? start_pos : -1;

    Tensor h_ref_buf;
    std::vector<Tensor> route_pin_bufs;
    if (loop_enabled) {
        if (loop_plan.spec.lambda != 1.0f) {
            h_ref_buf = cuda_scratch(ctx, {M, hc_dim});
        }
        if (loop_plan.num_route_pin_slots > 0) {
            std::vector<int> slot_topk(static_cast<size_t>(loop_plan.num_route_pin_slots), 0);
            for (const auto& st : loop_plan.steps) {
                if (st.route_pin_slot >= 0 && st.route_pin_write) {
                    const auto& st_q4l = q4w.layers[static_cast<size_t>(st.physical_layer)];
                    slot_topk[static_cast<size_t>(st.route_pin_slot)] =
                        moe_layers[static_cast<size_t>(st_q4l.moe_index)].cfg.top_k;
                }
            }
            route_pin_bufs.resize(static_cast<size_t>(loop_plan.num_route_pin_slots));
            for (int s = 0; s < loop_plan.num_route_pin_slots; ++s) {
                const int k = slot_topk[static_cast<size_t>(s)];
                if (k <= 0) {
                    throw std::logic_error("Loop route pin slot has invalid top_k");
                }
                route_pin_bufs[static_cast<size_t>(s)] = cuda_scratch(ctx, {M, k}, DType::I32);
            }
        }
    }

    const bool async_moe_ready = !loop_enabled && !group && (M >= 1 && M <= cuda_ops::kMoeAsyncMaxM && !layer_trace && !ctx.moe_route_trace) && [&]() {
        if (!ctx.cpu_moe_q8()) return false;
        for (const auto& ml : moe_layers) {
            if (ml.cfg.gpu_resident_experts >= ml.cfg.num_experts) continue;
            auto* p = ml.global_pool.get();
            if (!p || ml.pool_layer_index < 0 || p->prefill_active ||
                ml.cfg.top_k > cuda_ops::kMoeAsyncMaxK || !p->ensure_async_ring(ctx))
                return false;
        }
        return true;
    }();

    const bool m8_qsa_sparse_all = [&]() {
        if (!(M > 1 && verify && q4_replay != nullptr && pos_dev != nullptr && kv_len_dev != nullptr &&
              q4.qsa_top_k > 0 && !q4w.layers.empty())) return false;
        int qsa_seen = 0;
        for (const auto& q4l : q4w.layers) {
            if (q4l.kind == 1) continue;
            ++qsa_seen;
            if (q4l.qsa_index < 0 || !q4l.indexer_k_proj.data) return false;
            const int bt = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
            if (bt <= 0 || (start_pos / bt) <= q4.qsa_top_k) return false;
            const auto qs_idx = static_cast<size_t>(q4l.qsa_index);
            if (qs_idx >= q4_state.qsa.size() || !q4_state.qsa[qs_idx].pooled_k.data ||
                !q4_state.qsa[qs_idx].raw_tail_k.data) return false;
        }
        return qsa_seen > 0;
    }();
    const bool m8_qsa_dense_all = [&]() {
        if (!(M > 1 && M <= cuda_ops::kQsaVerifyMaxRows && verify && q4_replay != nullptr &&
              pos_dev != nullptr && kv_len_dev != nullptr && q4.qsa_top_k > 0 && !q4w.layers.empty()))
            return false;
        int qsa_seen = 0;
        for (const auto& q4l : q4w.layers) {
            if (q4l.kind == 1) continue;
            ++qsa_seen;
            if (q4l.qsa_index < 0 || !q4l.indexer_k_proj.data) return false;
            const int bt = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
            if (bt <= 0 || ((start_pos + M - 1) / bt) > q4.qsa_top_k) return false;
            if (q4l.sub_index < 0) return false;
            const auto kv_idx = static_cast<size_t>(q4l.sub_index);
            if (kv_idx >= kv_states.size() || kv_states[kv_idx].pages == nullptr || kv_states[kv_idx].latent)
                return false;
            const auto qs_idx = static_cast<size_t>(q4l.qsa_index);
            if (qs_idx >= q4_state.qsa.size() || !q4_state.qsa[qs_idx].pooled_k.data ||
                !q4_state.qsa[qs_idx].raw_tail_k.data)
                return false;
        }
        return qsa_seen > 0;
    }();
    // Image offsets and partial image blocks belong to the live request.
    // Keep QSA eager between reusable segments so neither is captured.
    const bool qsa_in_graph = !rope_offset && !pending_mrope &&
        ((M == 1 && pos_dev && kv_len_dev && !verify && !q4_replay && !gdn_replay) ||
         m8_qsa_sparse_all || m8_qsa_dense_all);
    bool qsa_sparse_any = false;
    int qsa_cap = 0;
    if (can_graph && qsa_in_graph && !q4w.layers.empty()) {
        const int default_bt = q4.qsa_block_tokens > 0 ? q4.qsa_block_tokens : cuda_ops::kQsaBlockTokens;
        int bt = default_bt;
        int max_bt = 0;
        int max_pooled = 0;
        for (const auto& q4l : q4w.layers) {
            if (q4l.kind != 1 && q4l.qsa_index >= 0 && q4l.indexer_k_proj.data) {
                const int layer_bt = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : default_bt;
                bt = layer_bt;
                max_bt = std::max(max_bt, layer_bt);
                const auto qs_idx = static_cast<size_t>(q4l.qsa_index);
                if (qs_idx < q4_state.qsa.size() && q4_state.qsa[qs_idx].pooled_k.data) {
                    max_pooled = std::max(max_pooled, static_cast<int>(q4_state.qsa[qs_idx].pooled_k.shape[0]));
                }
                if (q4.qsa_top_k > 0 && (start_pos / layer_bt) > q4.qsa_top_k) qsa_sparse_any = true;
            }
        }
        if (qsa_sparse_any) {
            const int needed = std::max(q4.qsa_top_k + 1, (start_pos + M) / bt + 1);
            int cap = 1024;
            while (cap < needed) cap *= 2;
            qsa_cap = max_pooled > 0 ? std::min(cap, max_pooled) : cap;
        } else if (q4.qsa_top_k > 0 && max_bt > 0) {
            qsa_cap = static_cast<int>(std::min<int64_t>(
                cfg.dense.max_seq_len, (int64_t{q4.qsa_top_k} + 1) * max_bt));
        } else {
            int cap = 256;
            while (cap < start_pos + 1 && cap < cfg.dense.max_seq_len) cap *= 2;
            qsa_cap = std::min(cap, cfg.dense.max_seq_len);
        }
    }
    Qwen4ExpGraphCache* gc = nullptr;
    const bool defer_lookup = ple_src && can_graph && qsa_in_graph && async_moe_ready && cfg.num_layers > 0;
    struct GraphSnapshotGuard {
        const CudaQwen4ExpState& state;
        bool active = false;
        ~GraphSnapshotGuard() {
            if (active) update_layered_graph_slots_snapshot(state);
        }
    } snapshot_guard{q4_state, can_graph};
    if (can_graph) {
        auto& slot = q4_state.graph_caches[static_cast<size_t>(M)];
        if (!slot) slot = std::make_shared<Qwen4ExpGraphCache>();
        gc = slot.get();
        gc->last_step_captured = false;
        gc->last_step_headroom_denied = false;
        gc->last_step_capture_failed = false;
        gc->last_step_recovered = false;
        gc->last_step_used_graph = false;
        if (!gc->capture_failed) {
            Qwen4ExpGraphCache::Key key;
            key.tok_embd = tok_embd_in.ptr();
            key.ple_emb = ple_emb.data ? ple_emb.ptr() : nullptr;
            key.ple_source = defer_lookup ? ple_src : nullptr;
            key.res_hc = res_hc.ptr();
            key.mixed = mixed.ptr();
            key.block_out = block_out.ptr();
            key.inject = inject.ptr();
            key.logits = compute_logits ? logits_buf.ptr() : nullptr;
            key.nextn_out = nextn_out;
            key.ple_conv = q4_state.ple_conv_state.data ? q4_state.ple_conv_state.ptr() : nullptr;
            key.gdn_first = gdn_states.empty() ? nullptr : gdn_states[0].recurrence.ptr();
            key.ple_norm_record = (q4_replay && q4_replay->ple_norm_record.data) ? q4_replay->ple_norm_record.ptr() : nullptr;
            key.gdn_replay = gdn_replay ? (!gdn_replay->layers.empty() ? gdn_replay->layers[0].khat.ptr() : nullptr) : nullptr;
            key.q4_replay = q4_replay;
            key.pos_dev = qsa_in_graph ? pos_dev : nullptr;
            key.kv_len_dev = qsa_in_graph ? kv_len_dev : nullptr;
            if (draft_observation) {
                key.draft_features = draft_observation->features.ptr();
                key.draft_layers.assign(draft_observation->after_layers.begin(), draft_observation->after_layers.end());
            }
            key.scratch_offset = ctx.scratch_arena().used();
            key.use_fused = use_fused;
            key.compute_logits = compute_logits;
            key.all_logits = all_logits;
            key.verify = verify;
            key.moe_fused = async_moe_ready;
            key.qsa_in_graph = qsa_in_graph;
            key.qsa_sparse = qsa_sparse_any;
            key.qsa_cap = qsa_cap;
            key.M = M;
            key.num_layers = cfg.num_layers;
            if (!gc->initialized || !(gc->key == key)) {
                const bool prev_had_failure = gc->had_failure;
                const int64_t prev_shortfall = gc->last_shortfall_bytes;
                gc->reset();
                if (verify_sessions) {
                    // Prepare memory before capturing or binding any segment.
                    // Resizing elastic pools may call invalidate_qwen4exp_graphs(),
                    // so re-fetch the cache slot afterwards to avoid dangling gc.
                    verify_sessions->prepare_cuda_graph_memory(ctx, start_pos, verify_kv_end);
                    auto& refreshed = q4_state.graph_caches[static_cast<size_t>(M)];
                    if (!refreshed) {
                        refreshed = std::make_shared<Qwen4ExpGraphCache>();
                        refreshed->had_failure = prev_had_failure;
                        refreshed->last_shortfall_bytes = prev_shortfall;
                    }
                    gc = refreshed.get();
                }
                gc->key = key;
                gc->pre_attn.resize(static_cast<size_t>(cfg.num_layers));
                gc->qsa_post_attn.resize(static_cast<size_t>(cfg.num_layers));
                if (key.moe_fused) {
                    if (key.qsa_in_graph) {
                        gc->fused_segments.resize(1);
                    } else {
                        int qsa_count = 0;
                        for (const auto& q4l : q4w.layers) {
                            if (q4l.kind != 1) ++qsa_count;
                        }
                        gc->fused_segments.resize(static_cast<size_t>(qsa_count) + 1);
                    }
                }
                gc->initialized = true;
            }
        }
    }

    // Start async MoE step AFTER any graph-memory preparation (which may shrink
    // elastic VMM pools and call finish_async_step()). Starting it earlier would
    // leave async_moe_ready=true while async_step_in_flight was cleared, causing
    // the GPU to stall waiting on a closed host worker signal.
    if (async_moe_ready) {
        if (weights.moe_prefetch() && std::ranges::any_of(weights.moe_pools(), [](const auto& pool) {
                return pool && pool->async_step_in_flight;
            })) {
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
            weights.finish_moe_async_step(ctx, false);
        }
        for (const auto& p : weights.moe_pools()) {
            if (p) p->begin_async_step(ctx, stream);
        }
    }

    const bool defer_post_moe = (gc != nullptr && !gc->capture_failed && cfg.num_layers > 0);
    if (step_prof) dp.graph_mode = defer_post_moe;
    bool reported_capture = false;
    auto reset_gc_segments = [&]() {
        for (auto& graph : gc->pre_attn) graph.reset();
        for (auto& graph : gc->qsa_post_attn) graph.reset();
        for (auto& graph : gc->fused_segments) graph.reset();
        gc->tail.reset();
    };
    auto run_segment = [&](std::unique_ptr<CudaGraphExec>& slot, auto&& fn) {
        if (!gc || gc->capture_failed) {
            fn();
            return;
        }
        if (!slot) slot = std::make_unique<CudaGraphExec>();
        if (!slot->valid()) {
            try {
                if (verify_sessions) {
                    verify_sessions->require_cuda_graph_headroom(ctx, *slot, start_pos, verify_kv_end);
                }
                slot->capture(stream, fn);
                gc->last_step_captured = true;
                if (gc->had_failure) {
                    gc->last_step_recovered = true;
                    gc->had_failure = false;
                    std::clog << "qwen4exp: CUDA Graph recovered (M=" << M << ")\n";
                }
                if (prefill_prof_env && M > 1 && !reported_capture) {
                    std::clog << "[PREFILL_GRAPH M=" << M << "] segment captured, synchronous timing skipped\n";
                    reported_capture = true;
                }
            } catch (const CudaGraphHeadroomError& e) {
                gc->headroom_denied = true;
                gc->capture_failed = true;
                gc->had_failure = true;
                gc->last_step_headroom_denied = true;
                gc->last_step_used_graph = false;
                if (verify_sessions) {
                    gc->last_shortfall_bytes = static_cast<int64_t>(verify_sessions->last_headroom_shortfall_bytes());
                }
                std::clog << "qwen4exp: CUDA Graph capture failed (M=" << M << "), falling back to eager: "
                          << e.what() << '\n';
                reset_gc_segments();
                fn();
                return;
            } catch (const std::exception& e) {
                gc->capture_failed = true;
                gc->had_failure = true;
                gc->last_step_capture_failed = true;
                gc->last_step_used_graph = false;
                std::clog << "qwen4exp: CUDA Graph capture failed (M=" << M << "), falling back to eager: "
                          << e.what() << '\n';
                // Continue this traversal eagerly with the same segment boundaries.
                // Later layers still index the slot vectors for this invocation.
                reset_gc_segments();
                fn();
                return;
            }
        }
        slot->launch(stream);
        gc->last_step_used_graph = true;
    };

    auto run_tail = [&]() {
        if (defer_post_moe) {
            cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
        }
        if (nextn_out && nextn_out != res_hc.ptr()) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                nextn_out, res_hc.ptr(), static_cast<size_t>(M) * hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (compute_logits) {
            auto tail_rewind = ctx.scratch_arena().scoped_rewind();
            const bool tail_only = !all_logits && M > 1;
            const int logit_rows = tail_only ? 1 : M;
            Tensor final_hc_f32;
            float* hc_src = nullptr;
            if (use_bf16_res) {
                final_hc_f32 = cuda_scratch(ctx, {logit_rows, hc_dim});
                const uint16_t* bf_src = tail_only
                    ? (res_hc.ptr<uint16_t>() + static_cast<size_t>(M - 1) * hc_dim)
                    : res_hc.ptr<uint16_t>();
                cuda_ops::bf16_to_f32_rows(bf_src, final_hc_f32.ptr<float>(),
                                           static_cast<int64_t>(logit_rows) * hc_dim, stream);
                hc_src = final_hc_f32.ptr<float>();
            } else {
                hc_src = tail_only ? (res_hc.ptr<float>() + static_cast<size_t>(M - 1) * hc_dim)
                                   : res_hc.ptr<float>();
            }
            auto final_h = cuda_scratch(ctx, {logit_rows, H});
            const Tensor empty;
            pp_run(pp.hc_ms, [&]() {
                run_hc_mix(ctx, hc_src, q4w.output_hc_norm, empty, q4w.output_hc_down, q4w.output_hc_up, empty,
                           final_h.ptr<float>(), nullptr, logit_rows, hc, H, hc_lr, eps, use_fused, verify, HcMixPath::Trunk);
            });
            pp_run(pp.lm_ms, [&]() {
                dispatch_linear(ctx, final_h.ptr<float>(), weights.lm_head(), logits_buf.ptr<float>(),
                                logit_rows, cfg.vocab_size, H, use_fused, verify);
            });
        }
    };

    const auto record_draft_tap = [&](int layer, const float* mixed_rows, int offset, int rows) {
        if (!draft_observation || offset + rows <= draft_observation->skip_rows) return;
        const auto layers = draft_observation->after_layers;
        const auto match = std::find(layers.begin(), layers.end(), layer - 1);
        if (match == layers.end()) return;
        const auto tap = static_cast<size_t>(match - layers.begin());
        const int first = std::max(offset, draft_observation->skip_rows);
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
        const size_t stride = row_bytes * layers.size();
        auto* dst = draft_observation->features.ptr<uint8_t>() +
            static_cast<size_t>(first - draft_observation->skip_rows) * stride + tap * row_bytes;
        const auto* src = mixed_rows + static_cast<size_t>(first - offset) * H;
        FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(dst, stride, src, row_bytes, row_bytes, offset + rows - first,
                                            cudaMemcpyDeviceToDevice, stream));
    };

    if (ple_src && (!defer_lookup || !defer_post_moe)) finish_lookup();
    if (defer_post_moe && gc->key.moe_fused) {
        auto emit_pre_attn = [&](int il) {
            const auto& q4l = q4w.layers[static_cast<size_t>(il)];
            if (il == 0) {
                cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
            } else {
                cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
            }
            if (q4l.has_ple && ple_emb.data) {
                run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                              M, hc, H, eps, use_fused, verify, q4_replay);
            }
            run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                       q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                       mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify, HcMixPath::Trunk);
            record_draft_tap(il, mixed.ptr<float>(), 0, M);
        };
        auto emit_post_attn_moe = [&](int il) {
            const auto& q4l = q4w.layers[static_cast<size_t>(il)];
            run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                       q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                       mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify,
                       HcMixPath::Trunk, block_out.ptr<float>());
            auto moe_rewind = ctx.scratch_arena().scoped_rewind();
            Tensor moe_io = (M == 1) ? mixed.view({H}) : mixed;
            moe_layers[static_cast<size_t>(q4l.moe_index)].forward_prefill_cuda(
                ctx, moe_io, M, use_fused, q4l.moe_index, -1, true);
        };
        std::unique_ptr<CudaGraphExec> fallback_slot;
        if (gc->key.qsa_in_graph) {
            auto& seg_slot = (!gc->capture_failed && !gc->fused_segments.empty())
                ? gc->fused_segments[0] : fallback_slot;
            const auto emit_verify = [&]() {
                bool loaded = false;
                for (int il = 0; il < cfg.num_layers; ++il) {
                    if (defer_lookup && !loaded && q4w.layers[static_cast<size_t>(il)].has_ple) {
                        if (gc->capture_failed) {
                            // Capture was discarded, no host node will run.
                            finish_lookup();
                        } else {
                            q4w.ple_upload->enqueue_lookup(ple_emb.ptr<float>(), ple_count, stream);
                        }
                        loaded = true;
                    }
                    emit_pre_attn(il);
                    const auto& q4l = q4w.layers[static_cast<size_t>(il)];
                    if (q4l.kind == 1) {
                        run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[q4l.sub_index], q4l.sub_index,
                                      mixed.ptr<float>(), block_out.ptr<float>(), M, use_fused, verify, gdn_replay);
                    } else {
                        run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[q4l.sub_index], q4_state,
                                      mixed.ptr<float>(), block_out.ptr<float>(), M, start_pos, use_fused, verify,
                                      q4_replay, pos_dev, kv_len_dev, gc->key.qsa_cap, mrope_positions, rope_offset);
                    }
                    emit_post_attn_moe(il);
                }
                run_tail();
            };
            try {
                run_segment(seg_slot, emit_verify);
                if (defer_lookup && !gc->capture_failed) q4w.ple_upload->record_upload(stream);
                ctx.submit_moe_gpu_work();
                if (lookup.valid()) lookup.get();
            } catch (...) {
                // A partially enqueued graph may retain the slot even if the
                // post-launch fence failed. Drain before transfers resume.
                if (defer_lookup) (void)cudaStreamSynchronize(stream);
                throw;
            }
            return;
        }
        std::vector<int> qsa_layers;
        for (int il = 0; il < cfg.num_layers; ++il) {
            if (q4w.layers[static_cast<size_t>(il)].kind != 1) qsa_layers.push_back(il);
        }
        const size_t seg_count = qsa_layers.size() + 1;
        for (size_t seg = 0; seg < seg_count; ++seg) {
            const int prev_qsa = (seg == 0) ? -1 : qsa_layers[seg - 1];
            const int next_qsa = (seg < qsa_layers.size()) ? qsa_layers[seg] : cfg.num_layers;
            auto& seg_slot = (!gc->capture_failed && seg < gc->fused_segments.size())
                ? gc->fused_segments[seg] : fallback_slot;
            run_segment(seg_slot, [&]() {
                if (prev_qsa >= 0) emit_post_attn_moe(prev_qsa);
                for (int il = prev_qsa + 1; il < next_qsa; ++il) {
                    emit_pre_attn(il);
                    const auto& q4l = q4w.layers[static_cast<size_t>(il)];
                    run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[q4l.sub_index], q4l.sub_index,
                                  mixed.ptr<float>(), block_out.ptr<float>(), M, use_fused, verify, gdn_replay);
                    emit_post_attn_moe(il);
                }
                if (next_qsa < cfg.num_layers) emit_pre_attn(next_qsa);
                else run_tail();
            });
            ctx.submit_moe_gpu_work();
            if (next_qsa < cfg.num_layers) {
                const auto& q4l = q4w.layers[static_cast<size_t>(next_qsa)];
                run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[q4l.sub_index], q4_state,
                              mixed.ptr<float>(), block_out.ptr<float>(), M, start_pos, use_fused, verify, q4_replay,
                              nullptr, nullptr, 0, mrope_positions, rope_offset);
            }
        }
        return;
    }

    if (!defer_post_moe) {
        if (use_bf16_res) {
            cuda_ops::gated_residual_expand_bf16(tok_embd_in.ptr<float>(), res_hc.ptr<uint16_t>(), nullptr, M, hc, H, stream);
        } else {
            cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
        }
    }
    if (suffix) {
        auto& a = *suffix;
        const int n = static_cast<int>(a.tokens.size());
        a.state.ple_prev_tokens = q4_state.ple_prev_tokens;
        auto& upload = *q4w.ple_upload;
        q4w.ple_table->lookup_tokens(a.tokens, a.state.ple_prev_tokens, upload.acquire());
        upload.upload(a.ple.ptr<float>(), a.ple.numel(), stream);
        update_ple_prev_tokens(a.state.ple_prev_tokens, a.tokens, q4.ple_ngram_size - 1);
        cuda_ops::gated_residual_expand_f32(a.hidden.ptr<float>(), a.residual.ptr<float>(), nullptr, n, hc, H, stream);
    }
    const double pp_pre_loop_ms = pp.on
        ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp.t_wall0).count()
        : 0.0;

    // A streamed layer's tensors point into reusable staging slots. The
    // layered trunk bypasses the IR executor, so it must bind each image
    // itself and keep the slot live through the last FFN read.
    const auto& staging = weights.weight_staging();
    CudaWeightStaging::Pass pass(&staging, stream);
    // Let the next attention norm consume the MoE output while reading the
    // residual. PLE, trace and final outputs require the update immediately.
    const bool fuse_residual = !loop_enabled && tiled_moe && M >= 1024 && !defer_post_moe && !verify &&
        !q4_replay && !gdn_replay && !layer_trace && !ctx.moe_route_trace && !weights.streams_weights() &&
        !group && use_fused && hc == 4 && H == 2048 && hc_lr == 256 && ctx.info().sm_major >= 8;
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
    bool use_panels = false;
    if (fuse_residual && !qwen4_prefill::active && !pos_dev && !kv_len_dev &&
        !mrope_positions && !rope_offset && M >= 2048 && start_pos >= 0 && start_pos <= INT_MAX - M &&
        ctx.info().sm_major == 12 &&
        ctx.mmq_crossover_m() <= 1024 && prefill_mmq(DType::Q4_A)) {
        cudaStreamCaptureStatus capture{};
        FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        use_panels = capture == cudaStreamCaptureStatusNone;
    }
#endif
    // With no consumer for the final residual, the last QSA layer
    // advances only KV, the indexer and draft taps. Use the same proof
    // for the scheduler and the compute path.
    CudaSharedExpertPrefill* state_only_tail = nullptr;
    if (!loop_enabled && cfg.num_layers > 0 && tiled_moe && alias_nextn && !group && !compute_logits &&
        !all_logits && !verify && !layer_trace && !use_graph && !q4_replay && !gdn_replay &&
        !ctx.moe_route_trace && !mrope_positions && !rope_offset && !step_prof) {
        const auto& last = q4w.layers[static_cast<size_t>(cfg.num_layers - 1)];
        if (last.kind != 1 && static_cast<size_t>(last.moe_index) < moe_layers.size()) {
            const auto& moe = moe_layers[static_cast<size_t>(last.moe_index)];
            const auto& pool = moe.global_pool;
            if (pool && pool->shared_prefill && pool->shared_prefill->borrowed_aux_scratch() == res_hc.ptr()) {
                state_only_tail = pool->shared_prefill;
                if (suffix) state_only_tail->mark_state_only_tail(moe);
            }
        }
    }
    bool pending_residual = false;
    const size_t step_count = loop_enabled ? loop_plan.steps.size() : static_cast<size_t>(cfg.num_layers);
    for (size_t step_idx = 0; step_idx < step_count; ++step_idx) {
        const LoopStep* step = loop_enabled ? &loop_plan.steps[step_idx] : nullptr;
        const int il = step ? step->physical_layer : static_cast<int>(step_idx);
        const bool updates_temporal = step ? step->updates_temporal : true;
        if (staging.streams_layer(il)) {
            pass.enter(il);
            if (step_idx + 1 < step_count) {
                const int next_il = loop_enabled ? loop_plan.steps[step_idx + 1].physical_layer : static_cast<int>(step_idx + 1);
                if (next_il != il) pass.prefetch(next_il);
            }
        }
        const auto t_layer0 = pp.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const double h0 = pp.hc_ms, g0 = pp.gdn_ms, q0 = pp.qsa_ms, m0 = pp.moe_ms, p0 = pp.ple_proj_ms;
        const auto& q4l = q4w.layers[static_cast<size_t>(il)];
        const size_t gdn_slot = (q4l.kind == 1)
            ? (step ? static_cast<size_t>(step->gdn_slot) : static_cast<size_t>(q4l.sub_index))
            : 0;
        const size_t kv_slot = (q4l.kind != 1)
            ? (step ? static_cast<size_t>(step->kv_slot) : static_cast<size_t>(q4l.sub_index))
            : 0;
        CudaQsaIndexerState* virtual_qsa_state = nullptr;
        if (step && q4l.kind != 1) {
            if (step->kv_slot < 0 || static_cast<size_t>(step->kv_slot) >= kv_states.size()) {
                throw std::logic_error("Loop step kv_slot out of range");
            }
            if (q4l.qsa_index >= 0) {
                if (step->qsa_slot < 0 || static_cast<size_t>(step->qsa_slot) >= q4_state.qsa.size()) {
                    throw std::logic_error("Loop step qsa_slot out of range");
                }
                virtual_qsa_state = &q4_state.qsa[static_cast<size_t>(step->qsa_slot)];
            }
        }
        if (step && q4l.kind == 1) {
            if (step->gdn_slot < 0 || static_cast<size_t>(step->gdn_slot) >= gdn_states.size()) {
                throw std::logic_error("Loop step gdn_slot out of range");
            }
        }
        MoeRoutePin route_pin{};
        const MoeRoutePin* route_pin_ptr = nullptr;
        if (step && step->route_pin_slot >= 0) {
            route_pin.ids = route_pin_bufs[static_cast<size_t>(step->route_pin_slot)].ptr<int32_t>();
            route_pin.write = step->route_pin_write;
            route_pin_ptr = &route_pin;
        }
        if (step && step->is_loop_block_start && step->pass_idx >= 1 && loop_plan.spec.lambda != 1.0f) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                h_ref_buf.ptr(), res_hc.ptr(),
                static_cast<size_t>(M) * hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (defer_post_moe) {
            auto* le = step_prof ? &dp.layer(il) : nullptr;
            if (q4l.kind == 1) {
                // GDN layer (30 of 40): fold previous post-MoE inject + PLE + HC attn + GDN + post-attn inject + HC ffn
                // into a single zero-pos-dependence CUDA Graph.
                if (le) {
                    ++dp.gdn_layers;
                    le->is_qsa = false;
                    le->has_pre = true;
                    ensure_ev(le->pre_a);
                    ensure_ev(le->pre_b);
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_a, stream));
                }
                run_segment(gc->pre_attn[static_cast<size_t>(il)], [&]() {
                    if (il == 0) {
                        cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
                    } else {
                        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    }
                    if (q4l.has_ple && ple_emb.data) {
                        run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                                      M, hc, H, eps, use_fused, verify, q4_replay);
                    }
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify, HcMixPath::Trunk);
                    record_draft_tap(il, mixed.ptr<float>(), 0, M);
                    run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[q4l.sub_index], q4l.sub_index,
                                  mixed.ptr<float>(), block_out.ptr<float>(), M, use_fused, verify, gdn_replay);
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify,
                               HcMixPath::Trunk, block_out.ptr<float>());
                });
                if (le) FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_b, stream));
            } else {
                // QSA layer (10 of 40): graph-capture pre-attention (prev post-MoE + PLE + HC attn) and
                // post-attention (post-attn inject + HC ffn), keeping pos-dependent QSA attention eager.
                if (le) {
                    ++dp.qsa_layers;
                    le->is_qsa = true;
                    le->has_pre = true;
                    le->has_qsa = true;
                    le->has_post = true;
                    ensure_ev(le->pre_a);
                    ensure_ev(le->pre_b);
                    ensure_ev(le->qsa_a);
                    ensure_ev(le->qsa_b);
                    ensure_ev(le->post_a);
                    ensure_ev(le->post_b);
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_a, stream));
                }
                run_segment(gc->pre_attn[static_cast<size_t>(il)], [&]() {
                    if (il == 0) {
                        cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
                    } else {
                        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    }
                    if (q4l.has_ple && ple_emb.data) {
                        run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                                      M, hc, H, eps, use_fused, verify, q4_replay);
                    }
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify, HcMixPath::Trunk);
                    record_draft_tap(il, mixed.ptr<float>(), 0, M);
                });
                if (le) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_b, stream));
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->qsa_a, stream));
                }
                run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[q4l.sub_index], q4_state,
                              mixed.ptr<float>(), block_out.ptr<float>(), M, start_pos, use_fused, verify, q4_replay,
                              nullptr, nullptr, 0, mrope_positions, rope_offset);
                if (le) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->qsa_b, stream));
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->post_a, stream));
                }
                run_segment(gc->qsa_post_attn[static_cast<size_t>(il)], [&]() {
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify,
                               HcMixPath::Trunk, block_out.ptr<float>());
                });
                if (le) FUSIONRT_CUDA_CHECK(cudaEventRecord(le->post_b, stream));
            }
            {
                auto moe_rewind = ctx.scratch_arena().scoped_rewind();
                Tensor moe_io = (M == 1) ? mixed.view({H}) : mixed;
                moe_layers[static_cast<size_t>(q4l.moe_index)].forward_prefill_cuda(
                    ctx, moe_io, M, use_fused, q4l.moe_index, -1, true);
            }
            continue;
        }

        auto* le = step_prof ? &dp.layer(il) : nullptr;
        if (le) {
            if (q4l.kind == 1) ++dp.gdn_layers;
            else ++dp.qsa_layers;
            le->is_qsa = (q4l.kind != 1);
            le->has_pre = true;
            ensure_ev(le->pre_a);
            ensure_ev(le->pre_b);
            FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_a, stream));
        }

        // Prepare causal tiles in order. The routed FFN below keeps its expert
        // window for the complete logical chunk, independent of those tiles.
        // Independent linear work spans a full group. The recurrent state
        // and sparse attention still advance by exactly one old tile.
        // Only the two combined Q8_A HC projections may use grouped decode math.
        const auto grouped_weights = [](const Tensor& down, const Tensor& up) {
            return down.data && up.data && down.dtype == DType::Q8_A && up.dtype == DType::Q8_A &&
                !down.hadamard_block && !up.hadamard_block &&
                (reinterpret_cast<uintptr_t>(down.ptr()) & 15) == 0;
        };
        const bool wide_hc = group_hc && !q4l.has_ple &&
            grouped_weights(q4l.hc_attn_down_inject, q4l.hc_attn_up) &&
            grouped_weights(q4l.hc_ffn_down_inject, q4l.hc_ffn_up);
        const auto mix_path = wide_hc ? HcMixPath::Groups8 : HcMixPath::Trunk;
        const bool wide_gdn = grouped_prompt && !q4l.has_ple && q4l.kind == 1;
        const int span = wide_hc || wide_gdn ? M : sub_cap;
        const int hc_rows = wide_hc ? M : sub_cap;
        // The panel is immutable over a layer. Release it before the partial
        // tile and before the routed FFN, preserving their full scratch budget.
        auto panel_frame = ctx.scratch_arena().scoped_rewind();
        PromptPanel panel;
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
        const auto tile_weight = [](const Tensor& t) {
            return t.data && !t.hadamard_block && (t.dtype == DType::Q4_A || t.dtype == DType::Q8_A);
        };
        if (use_panels && span == 1024 && q4l.kind == 1 && hc == 4 && H == 2048 &&
            tile_weight(q4l.hc_attn_down_inject) && tile_weight(q4l.hc_attn_up) &&
            tile_weight(q4l.hc_ffn_down_inject) && tile_weight(q4l.hc_ffn_up) &&
            (!q4l.has_ple || (ple_emb.data && ple_emb.shape[1] <= H &&
                              tile_weight(q4l.ple_key) && tile_weight(q4l.ple_value)))) {
            const auto& layer = gdn_layers[q4l.sub_index];
            const auto& g = layer.cfg;
            if (g.hidden_size == 2048 && g.num_k_heads == 16 && g.num_v_heads == 32 &&
                g.head_k_dim == 128 && g.head_v_dim == 128 && layer.o_proj.dtype == DType::Q4_A &&
                !layer.o_proj.hadamard_block)
                panel = prepare_prompt_panel(ctx, layer.projection_packs[0], q4l.has_ple,
                                             gdn_states[gdn_slot].recurrence.dtype == DType::BF16);
        }
#endif
        auto* state_only = (!loop_enabled && step_idx + 1 == step_count) ? state_only_tail : nullptr;
        const void* hc_attn_down_panel = nullptr;
        const void* hc_ffn_down_panel = nullptr;
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
        if (M >= 2048 && span == 1024 && !wide_hc && !verify && use_fused && hc == 4 && H == 2048 && hc_lr == 256 &&
            ctx.info().sm_major == 12 && !qwen4_prefill::active) {
            const auto can_pack_hc_down = [](const Tensor& w) {
                return w.data && w.dtype == DType::Q8_A && w.is_contiguous() &&
                    w.nbytes() == 260 * 32 * sizeof(BlockQ8_A) && !w.hadamard_block && !w.hadamard_signs &&
                    (reinterpret_cast<uintptr_t>(w.ptr()) & 15u) == 0;
            };
            const size_t pbytes = cuda_ops::hc_down_panel_bytes();
            const size_t avail_hc = ctx.scratch_arena().capacity() > ctx.scratch_arena().used()
                ? (ctx.scratch_arena().capacity() - ctx.scratch_arena().used()) : 0;
            const size_t need_panels = (can_pack_hc_down(q4l.hc_attn_down_inject) ? pbytes : 0) +
                                       (!state_only && can_pack_hc_down(q4l.hc_ffn_down_inject) ? pbytes : 0);
            if (need_panels > 0 && need_panels + (160ULL << 20) <= avail_hc) {
                if (can_pack_hc_down(q4l.hc_attn_down_inject)) {
                    void* p = ctx.scratch_arena().alloc(pbytes);
                    cuda_ops::prepare_hc_down_panel(q4l.hc_attn_down_inject.ptr(), p, stream);
                    hc_attn_down_panel = p;
                }
                if (!state_only && can_pack_hc_down(q4l.hc_ffn_down_inject)) {
                    void* p = ctx.scratch_arena().alloc(pbytes);
                    cuda_ops::prepare_hc_down_panel(q4l.hc_ffn_down_inject.ptr(), p, stream);
                    hc_ffn_down_panel = p;
                }
            }
        }
#endif
        // Hoist packed QSA K4V4/NVFP4 cells once per QSA layer sweep so sub-tiles only
        // incrementally pack newly appended KV cells instead of repacking [0..pos+m) on every tile.
        QsaHoistedCells hoisted_cells{};
        if (!loop_enabled && q4l.kind != 1 && !state_only && !verify && !qwen4_prefill::active &&
            !q4_replay && !pos_dev && M > sub_cap && sub_cap >= 64) {
            const auto& dl = dense_layers[q4l.sub_index];
            const auto& kv_st = kv_states[kv_slot];
            const int bt = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
            const bool sparse_any = q4l.qsa_index >= 0 && q4l.indexer_k_proj.data != nullptr &&
                bt > 0 && q4.qsa_top_k >= 8 && q4.qsa_top_k <= 512 && (q4.qsa_top_k % 8 == 0) &&
                ((start_pos + M - 1) / bt) > q4.qsa_top_k;
            if (sparse_any && kv_st.pages != nullptr &&
                (kv_st.dtype == DType::K4V4 || kv_st.dtype == DType::NVFP4) &&
                dl.cfg.num_attention_heads == 16 && dl.cfg.num_key_value_heads == 2 && dl.cfg.head_dim == 256) {
                const int cap_toks = ((start_pos + M) + 3) & ~3;
                const size_t plane_bytes = static_cast<size_t>(cap_toks) * 2u * 256u * sizeof(uint16_t);
                const size_t avail = ctx.scratch_arena().capacity() > ctx.scratch_arena().used()
                    ? (ctx.scratch_arena().capacity() - ctx.scratch_arena().used()) : 0;
                // Reserve headroom for one QSA sub-tile's projections, Q/gate/out, and 24 MiB L2 indexer window.
                constexpr size_t qsa_tile_reserve = 144ULL << 20;
                if (plane_bytes + qsa_tile_reserve <= avail) {
                    auto cells = cuda_scratch(ctx, {cap_toks, 2, 256}, DType::F16);
                    auto* base = cells.ptr<uint8_t>();
                    hoisted_cells.keys = base;
                    hoisted_cells.values = base + plane_bytes / 2;
                    hoisted_cells.capacity_tokens = cap_toks;
                    hoisted_cells.packed_cells = 0;
                }
            }
        }
        size_t last_release = 0;
        for (int sub = 0; sub < M; sub += span) {
            const int sm = std::min(span, M - sub);
            if (panel.packed && sm != 1024) {
                panel_frame.rewind();
                panel = {};
                hc_attn_down_panel = nullptr;
                hc_ffn_down_panel = nullptr;
            }
            auto sub_res_hc_at = [&](int row_off) -> void* {
                const size_t idx = static_cast<size_t>(sub + row_off) * hc_dim;
                return use_bf16_res ? static_cast<void*>(res_hc.ptr<uint16_t>() + idx)
                                    : static_cast<void*>(res_hc.ptr<float>() + idx);
            };
            float* sub_mixed = mixed.ptr<float>() + static_cast<size_t>(sub) * H;
            float* sub_inject = inject.ptr<float>() + static_cast<size_t>(sub) * hc;
            const Tensor sub_ple = (updates_temporal && q4l.has_ple && ple_emb.data)
                ? (sub_cap < M ? ple_emb.slice_dim0(sub, sm) : ple_emb)
                : Tensor{};

            if (updates_temporal && q4l.has_ple && sub_ple.data) {
                pp_run(pp.ple_proj_ms, [&]() {
                    run_qwen4_ple(ctx, q4l, q4, q4_state, sub_ple, sub_res_hc_at(0),
                                  sm, hc, H, eps, use_fused, verify, q4_replay, use_bf16_res);
                });
            }

            // Attention / GDN sublayer
            pp_run(pp.hc_ms, [&]() {
                for (int r = 0; r < sm; r += hc_rows) {
                    run_hc_mix(ctx, sub_res_hc_at(r), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                               sub_mixed + r * H, sub_inject + r * hc, std::min(hc_rows, sm - r),
                               hc, H, hc_lr, eps, use_fused, verify, mix_path,
                               pending_residual ? sub_mixed + r * H : nullptr,
                               use_bf16_res, hc_attn_down_panel);
                }
            });
            record_draft_tap(il, sub_mixed, sub, sm);
            if (q4l.kind == 1) {
                pp_run(pp.gdn_ms, [&]() {
                    run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[gdn_slot], q4l.sub_index,
                                  sub_mixed, block_out.ptr<float>(), sm, use_fused, verify, gdn_replay,
                                  wide_gdn ? sub_cap : 0, panel);
                });
            } else {
                if (le) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->pre_b, stream));
                    le->has_qsa = true;
                    ensure_ev(le->qsa_a);
                    ensure_ev(le->qsa_b);
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->qsa_a, stream));
                }
                pp_run(pp.qsa_ms, [&]() {
                    for (int r = 0; r < sm; r += sub_cap) {
                        run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[kv_slot], q4_state,
                                      sub_mixed + r * H, state_only ? nullptr : block_out.ptr<float>() + r * H, std::min(sub_cap, sm - r),
                                      start_pos + sub + r, use_fused, verify, q4_replay, nullptr, nullptr, 0,
                                      mrope_positions ? mrope_positions + 4 * (sub + r) : nullptr, rope_offset,
                                      virtual_qsa_state, hoisted_cells.keys ? &hoisted_cells : nullptr);
                    }
                });
                if (le) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->qsa_b, stream));
                    le->has_post = true;
                    ensure_ev(le->post_a);
                    ensure_ev(le->post_b);
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(le->post_a, stream));
                }
            }
            if (!state_only) pp_run(pp.hc_ms, [&]() {
                // MoE FFN sublayer
                for (int r = 0; r < sm; r += hc_rows) {
                    run_hc_mix(ctx, sub_res_hc_at(r), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                               sub_mixed + r * H, sub_inject + r * hc, std::min(hc_rows, sm - r),
                               hc, H, hc_lr, eps, use_fused, verify, mix_path, block_out.ptr<float>() + r * H,
                               use_bf16_res, hc_ffn_down_panel);
                }
            });
            if (state_only && suffix) {
                const size_t bytes = static_cast<size_t>(sub + sm) * hc_dim *
                                     (use_bf16_res ? sizeof(uint16_t) : sizeof(float));
                if (bytes - last_release >= CudaExpertCache::slot_bytes || sub + sm == M) {
                    const auto& moe = moe_layers[static_cast<size_t>(q4l.moe_index)];
                    state_only->restore_aux_prefix(moe, res_hc.ptr(), bytes, stream, sub + sm == M);
                    last_release = bytes;
                }
            }
        }
        panel_frame.rewind();
        panel_frame.commit();
        if (le) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(le->is_qsa ? le->post_b : le->pre_b, stream));
        }
        pp_run(pp.moe_ms, [&]() {
            const auto& moe = moe_layers[static_cast<size_t>(q4l.moe_index)];
            if (group) {
                group->forward(ctx, moe, mixed);
                return;
            }
            if (!tiled_moe) {
                Tensor moe_io = (M == 1) ? mixed.view({H}) : mixed;
                moe.forward_prefill_cuda(ctx, moe_io, M, use_fused, q4l.moe_index, route_pos, true,
                                         nullptr, false, 0.0f, nullptr, route_pin_ptr);
                return;
            }
            // Attention no longer uses block_out; both paths use the same stream.
            if (!state_only && !suffix && !route_pin_ptr && moe.try_prefill_expert_chunk(ctx, mixed, block_out, M, sub_cap, use_fused, route_pos))
                return;
            CudaMoePrefillTile tile;
            if (state_only) {
                // Retire the window in order, including a skipped upload.
                const int window = state_only->prepare(moe, stream);
                state_only->retire(moe, window, stream);
            } else {
                const int projection = moe_detail::expert_projection_rows(ctx, moe, M, sub_cap, use_fused, route_pos);
                const int min_tile = cuda_mmq_prefill_min_rows(ctx);
                for (int row = 0; row < M;) {
                    const int rem = M - row;
                    int rows = rem >= projection ? projection : std::min(sub_cap, rem);
                    if (rows < rem && rem - rows < min_tile && rows > min_tile) {
                        rows = std::min(sub_cap, std::max(min_tile, (rem / 2) & ~15));
                    }
                    tile.source_rows = rows > sub_cap ? sub_cap : 0;
                    auto activations = mixed.slice_dim0(row, rows);
                    tile.last = !suffix && row + rows == M;
                    MoeRoutePin tile_pin{};
                    if (route_pin_ptr) {
                        tile_pin.ids = route_pin_ptr->ids + static_cast<size_t>(row) * static_cast<size_t>(moe.cfg.top_k);
                        tile_pin.write = route_pin_ptr->write;
                    }
                    moe.forward_prefill_cuda(ctx, activations, rows, use_fused, q4l.moe_index,
                                             route_pos < 0 ? route_pos : route_pos + row, true,
                                             nullptr, false, 0.0f, &tile, route_pin_ptr ? &tile_pin : nullptr);
                    row += rows;
                }
            }
            if (suffix) {
                if (!state_only && tile.window < 0) throw std::logic_error("Lost shared expert window before suffix");
                // Save the work of a second expert transfer. Finish this
                // layer for the suffix before releasing the same window.
                auto& a = *suffix;
                const int n = static_cast<int>(a.tokens.size());
                auto* res = a.residual.ptr<float>();
                auto* x = a.mixed.ptr<float>();
                auto* inj = a.inject.ptr<float>();
                auto* y = a.block.ptr<float>();
                if (q4l.has_ple) {
                    CudaPromptSuffix::copy(a.state.ple_conv_state, q4_state.ple_conv_state, stream);
                    run_qwen4_ple(ctx, q4l, q4, a.state, a.ple, res, n, hc, H, eps, use_fused, false, nullptr);
                }
                run_hc_mix(ctx, res, q4l.hc_attn_norm, q4l.hc_attn_down_inject, q4l.hc_attn_down,
                    q4l.hc_attn_up, q4l.hc_attn_inject, x, inj, n, hc, H, hc_lr, eps, use_fused, false, HcMixPath::Trunk);
                a.record_tap(il, x, stream);
                const auto idx = q4l.sub_index;
                if (q4l.kind == 1) {
                    CudaPromptSuffix::copy(a.gdn[idx], gdn_states[idx], stream);
                    run_qwen4_gdn(ctx, gdn_layers[idx], a.gdn[idx], idx, x, y, n, use_fused, false, nullptr);
                } else {
                    CudaPromptSuffix::copy(a.state.qsa[idx], q4_state.qsa[idx], stream);
                    run_qwen4_qsa(ctx, dense_layers[idx], q4l, q4, kv_states[idx], a.state, x,
                        state_only ? nullptr : y, n, start_pos + M, use_fused, false, nullptr);
                    if (state_only) return;
                }
                run_hc_mix(ctx, res, q4l.hc_ffn_norm, q4l.hc_ffn_down_inject, q4l.hc_ffn_down,
                    q4l.hc_ffn_up, q4l.hc_ffn_inject, x, inj, n, hc, H, hc_lr, eps, use_fused, false,
                    HcMixPath::Trunk, y);
                tile.last = true;
                tile.source_rows = 0;
                moe.forward_prefill_cuda(ctx, a.mixed, n, use_fused, q4l.moe_index,
                                         -1, true, nullptr, false, 0.0f, &tile);
                cuda_ops::hc_post_inject_f32(res, x, inj, n, hc, H, stream);
            }
        });
        pending_residual = fuse_residual && step_idx + 1 < step_count &&
            !q4w.layers[static_cast<size_t>(il + 1)].has_ple;
        if (!pending_residual && !state_only) pp_run(pp.hc_ms, [&]() {
            if (use_bf16_res) {
                cuda_ops::hc_post_inject_bf16(res_hc.ptr<uint16_t>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
            } else {
                cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
            }
        });
        if (step && step->is_loop_block_end && step->pass_idx >= 1 && step->blend_lambda != 1.0f) {
            cuda_ops::affine_blend_rmsmatch_f32(
                h_ref_buf.ptr<float>(), res_hc.ptr<float>(), res_hc.ptr<float>(),
                M, hc_dim, step->blend_lambda, eps, stream);
        }

        if (layer_trace) {
            if (layer_trace->outputs.size() <= static_cast<size_t>(il)) layer_trace->outputs.resize(static_cast<size_t>(il) + 1);
            layer_trace->outputs[static_cast<size_t>(il)].resize(H);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                layer_trace->outputs[static_cast<size_t>(il)].data(),
                res_hc.ptr<float>() + static_cast<size_t>(M - 1) * hc_dim,
                static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }

        if (progress) progress->layer(stream, M, static_cast<int>(step_idx) + 1, static_cast<int>(step_count));
        if (pp.on && M >= 3968) {
            const double lw = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_layer0).count();
            if (lw > 75.0 || il == 0 || il == cfg.num_layers - 1) {
                std::cerr << "[P_LAYER L" << il << " M=" << M << "] wall=" << lw
                          << " ple=" << (pp.ple_proj_ms - p0)
                          << " hc=" << (pp.hc_ms - h0)
                          << " gdn=" << (pp.gdn_ms - g0)
                          << " qsa=" << (pp.qsa_ms - q0)
                          << " moe=" << (pp.moe_ms - m0) << "ms\n";
            }
        }
    }

    pass.finish();
    if (step_prof) {
        ensure_ev(dp.ev_tail_a);
        ensure_ev(dp.ev_tail_b);
        dp.has_tail = true;
        FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_tail_a, stream));
    }
    if (defer_post_moe) {
        run_segment(gc->tail, run_tail);
    } else {
        run_tail();
    }
    if (step_prof) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_tail_b, stream));
    if (pp.on) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pp.t_wall0).count();
        std::cerr << "[PREFILL_PROF M=" << M << " pos=" << start_pos << " sub_cap=" << sub_cap << "]"
                  << " wall=" << wall_ms << "ms"
                  << " pre_loop=" << pp_pre_loop_ms << "ms"
                  << " ple_lookup=" << pp.ple_lookup_ms << "ms"
                  << " ple_h2d=" << pp.ple_h2d_ms << "ms"
                  << " ple_proj=" << pp.ple_proj_ms << "ms"
                  << " hc=" << pp.hc_ms << "ms"
                  << " gdn=" << pp.gdn_ms << "ms"
                  << " qsa=" << pp.qsa_ms << "ms"
                  << " moe=" << pp.moe_ms << "ms"
                  << " lm=" << pp.lm_ms << "ms\n";
        std::cerr << "[PREFILL_INNER M=" << M << "]"
                  << " hc(norm=" << g_pp_inner.hc_norm << ",dn=" << g_pp_inner.hc_down
                  << ",up=" << g_pp_inner.hc_up << ",mn=" << g_pp_inner.hc_mean << ")"
                  << " gdn(p=" << g_pp_inner.gdn_proj << ",r=" << g_pp_inner.gdn_rec << ",o=" << g_pp_inner.gdn_out << ")"
                  << " qsa(p=" << g_pp_inner.qsa_proj << ",i=" << g_pp_inner.qsa_idx
                  << ",a=" << g_pp_inner.qsa_attn << ",o=" << g_pp_inner.qsa_out << ")ms\n";
        g_pp_inner.on = false;
    }
}

void append_qwen4exp_mtp_kv_rows_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& ids, const float* seed,
    int position, int rows, bool zero_first, bool use_fused, std::span<const int32_t> host_tokens,
    const int32_t* mrope_positions, int rope_offset) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = weights.config();
    const auto& q4 = cfg.qwen4exp;
    const auto& q4w = weights.qwen4exp();
    const int H = cfg.dense.hidden_size;
    const int hc = q4.residual_streams;
    const int hc_dim = hc * H;
    const int hc_lr = q4.hc_low_rank;
    const float eps = cfg.dense.rms_norm_eps;

    const auto& q4l = q4w.layers.back();
    const auto& layer = weights.dense_layers().back();
    const auto& cache = kv_states.back();
    const auto& d = layer.cfg;
    const int K = d.num_key_value_heads * d.head_dim;
    const int rot_dim = d.rotary_dims();

    for (int off = 0; off < rows; off += 1024) {
        auto chunk_rewind = ctx.scratch_arena().scoped_rewind();
        const int cr = std::min(1024, rows - off);
        Tensor sub_ids = (cr == rows && off == 0) ? ids : ids.slice_dim0(off, cr);
        const float* sub_seed = zero_first
            ? (off == 0 ? seed : seed + static_cast<size_t>(off - 1) * hc_dim)
            : (seed + static_cast<size_t>(off) * hc_dim);
        const bool sub_zero_first = zero_first && (off == 0);
        const int sub_pos = position + off;
        const cuda_ops::CudaMultimodalRope mrope{mrope_positions ? mrope_positions + 4 * off : nullptr,
            rope_offset, d.mrope_sections[0], d.mrope_sections[1], d.mrope_sections[2]};

        auto res_hc = cuda_scratch(ctx, {cr, hc_dim});
        Tensor embedding_rows;
        if (!weights.mtp().embedding.data) {
            embedding_rows = cuda_scratch(ctx, {cr, H});
            if (!weights.upload_token_rows(ctx, host_tokens.subspan(off, cr), embedding_rows.ptr<float>()))
                throw std::logic_error("Missing MTP input embedding table");
        }
        project_qwen4_mtp_hc(ctx, weights, sub_ids, sub_seed, res_hc.ptr<float>(), cr, sub_zero_first, use_fused,
                           embedding_rows.ptr<float>());

        auto mixed = cuda_scratch(ctx, {cr, H});
        run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                   q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                   mixed.ptr<float>(), nullptr, cr, hc, H, hc_lr, eps, use_fused, false);

        if (q4l.qsa_index >= 0 && q4l.indexer_k_proj.data) {
            const int idx_d = q4.indexer_key_length;
            const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
            auto k_idx_raw = cuda_scratch(ctx, {cr, idx_d});
            dispatch_linear(ctx, mixed.ptr<float>(), q4l.indexer_k_proj, k_idx_raw.ptr<float>(), cr, idx_d, H, use_fused);
            update_qsa_indexer_cache(ctx, q4_state.qsa[static_cast<size_t>(q4l.qsa_index)],
                                     k_idx_raw.ptr<float>(), q4l.indexer_k_norm, cr, sub_pos,
                                     block_tokens, idx_d, rot_dim, eps, d.rope_theta, /*update_tail=*/true, mrope);
        }

        auto key = cuda_scratch(ctx, {cr, K});
        auto value = cuda_scratch(ctx, {cr, K});
        dispatch_linear(ctx, mixed.ptr<float>(), layer.k_proj, key.ptr<float>(), cr, K, H, use_fused);
        dispatch_linear(ctx, mixed.ptr<float>(), layer.v_proj, value.ptr<float>(), cr, K, H, use_fused);
        cuda_ops::fused_bias_qk_norm_rope_kv_append_f32(
            nullptr, key.ptr<float>(), value.ptr<float>(),
            nullptr, layer.k_norm_w.ptr<float>(), nullptr, layer.k_bias.ptr<float>(), layer.v_bias.ptr<float>(),
            false, nullptr, nullptr, cr, 0, d.num_key_value_heads, d.head_dim, rot_dim, sub_pos, nullptr,
            d.rope_theta, d.rms_norm_eps, d.rope_neox, stream, 0, K, K, layer.rope_factors.ptr<float>(),
            cache.dtype, cache, layer.v_norm, mrope);
    }
}

void execute_qwen4exp_mtp_step_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& tok_id_dev,
    const float* seed_hc, float* next_hidden_out, Tensor& logits_buf,
    int position, int32_t host_token, bool use_draft_hidden, bool use_fused, bool use_graph, int rope_offset,
    const int32_t* shortlist_ids, int shortlist_len) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = weights.config();
    const auto& q4 = cfg.qwen4exp;
    const auto& q4w = weights.qwen4exp();
    const auto& mtp = weights.mtp();
    const int H = cfg.dense.hidden_size;
    const int hc = q4.residual_streams;
    const int hc_dim = hc * H;
    const int hc_lr = q4.hc_low_rank;
    const float eps = cfg.dense.rms_norm_eps;

    const auto& q4l = q4w.layers.back();
    const auto& layer = weights.dense_layers().back();
    const auto& moe = weights.moe_layers()[static_cast<size_t>(q4l.moe_index)];
    const auto& cache = kv_states.back();

    auto res_hc = cuda_scratch(ctx, {1, hc_dim});
    auto mixed = cuda_scratch(ctx, {1, H});
    auto block_out = cuda_scratch(ctx, {1, H});
    auto inject = cuda_scratch(ctx, {1, hc});
    Tensor embedding_rows;
    if (!mtp.embedding.data) {
        // Replay only consumes the device row; never capture the host upload.
        embedding_rows = cuda_scratch(ctx, {1, H});
        if (!weights.upload_token_rows(ctx, {&host_token, 1}, embedding_rows.ptr<float>()))
            throw std::logic_error("Missing MTP input embedding table");
    }

    Qwen4ExpMtpGraphCache* gc = nullptr;
    if (use_graph && !rope_offset) {
        if (!q4_state.mtp_graph_cache) q4_state.mtp_graph_cache = std::make_shared<Qwen4ExpMtpGraphCache>();
        gc = q4_state.mtp_graph_cache.get();
        if (!gc->capture_failed) {
            Qwen4ExpMtpGraphCache::Key key;
            key.tok_id = embedding_rows.data ? embedding_rows.ptr() : tok_id_dev.ptr();
            key.seed_hc = seed_hc;
            key.next_hidden_out = next_hidden_out;
            key.logits = logits_buf.ptr();
            key.res_hc = res_hc.ptr();
            key.mixed = mixed.ptr();
            key.block_out = block_out.ptr();
            key.inject = inject.ptr();
            key.shortlist_ids = shortlist_ids;
            key.shortlist_len = shortlist_len;
            key.scratch_offset = ctx.scratch_arena().used();
            key.use_fused = use_fused;
            if (!gc->initialized || !(gc->key == key)) {
                gc->reset();
                gc->key = key;
                gc->initialized = true;
            }
        }
    }
    auto run_seg = [&](std::unique_ptr<CudaGraphExec>* slot, auto&& fn) {
        if (!gc || gc->capture_failed || !slot) {
            fn();
            return;
        }
        if (!*slot) *slot = std::make_unique<CudaGraphExec>();
        if (!(*slot)->valid()) {
            try {
                (*slot)->capture(stream, fn);
            } catch (const std::exception& e) {
                gc->capture_failed = true;
                std::clog << "qwen4exp MTP: CUDA Graph capture failed, falling back to eager: "
                          << e.what() << '\n';
                gc->reset();
                fn();
                return;
            }
        }
        (*slot)->launch(stream);
    };

    run_seg(gc ? &gc->pre_attn : nullptr, [&]() {
        project_qwen4_mtp_hc(ctx, weights, tok_id_dev, seed_hc, res_hc.ptr<float>(), 1, false, use_fused,
                           embedding_rows.ptr<float>());
        run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                   q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                   mixed.ptr<float>(), inject.ptr<float>(), 1, hc, H, hc_lr, eps, use_fused, false);
    });
    // The first draft input is the pending token, which verification always
    // commits. Later proposals may be discarded; don't overwrite its raw tail.
    CudaQsaIndexerState* chained = nullptr;
    if (q4l.qsa_index >= 0 && q4l.indexer_k_proj.data) {
        if (!use_draft_hidden) {
            q4_state.first_draft_position = position;
        } else {
            chained = &q4_state.chained_draft_qsa;
            if (position == q4_state.first_draft_position + 1) {
                const auto& live = q4_state.qsa[static_cast<size_t>(q4l.qsa_index)];
                chained->pooled_k = live.pooled_k;
                chained->tail_rope = live.tail_rope;
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(chained->raw_tail_k.ptr(), live.raw_tail_k.ptr(),
                    live.raw_tail_k.nbytes(), cudaMemcpyDeviceToDevice, stream));
                if (live.tail_rope.explicit_positions)
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(chained->tail_positions.ptr(), live.tail_positions.ptr(),
                        live.tail_positions.nbytes(), cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    run_qwen4_qsa(ctx, layer, q4l, q4, cache, q4_state,
                  mixed.ptr<float>(), block_out.ptr<float>(), 1, position, use_fused, false, nullptr,
                  nullptr, nullptr, 0, nullptr, rope_offset, chained);

    run_seg(gc ? &gc->post_attn : nullptr, [&]() {
        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), block_out.ptr<float>(), inject.ptr<float>(), 1, hc, H, stream);
        run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                   q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                   mixed.ptr<float>(), inject.ptr<float>(), 1, hc, H, hc_lr, eps, use_fused, false);
    });
    {
        auto moe_rewind = ctx.scratch_arena().scoped_rewind();
        Tensor moe_io = mixed.view({H});
        moe.forward_prefill_cuda(ctx, moe_io, 1, use_fused, q4l.moe_index, -1, true);
    }
    run_seg(gc ? &gc->tail : nullptr, [&]() {
        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), 1, hc, H, stream);
        if (next_hidden_out) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(next_hidden_out, res_hc.ptr(),
                                                static_cast<size_t>(hc_dim) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream));
        }
        auto final_h = cuda_scratch(ctx, {1, H});
        const Tensor empty;
        run_hc_mix(ctx, res_hc.ptr<float>(), q4w.mtp_hc_head_norm, empty,
                   q4w.mtp_hc_head_down, q4w.mtp_hc_head_up, empty,
                   final_h.ptr<float>(), nullptr, 1, hc, H, hc_lr, eps, use_fused, false);
        const Tensor& head = mtp.draft_head_q4.data ? mtp.draft_head_q4 : mtp.head;
        if (shortlist_ids && shortlist_len > 0) {
            auto* q8 = ctx.scratch_arena().alloc(row_nbytes(DType::Q8_1, H));
            cuda_ops::quantize_x_q8_1(final_h.ptr<float>(), nullptr, nullptr, nullptr, q8, 1, H, 0.0f, stream);
            if (!cuda_ops::gemv_batched_q8_1_indexed(q8, head.ptr(), head.dtype, shortlist_ids,
                                                     logits_buf.ptr<float>(), 1, shortlist_len, H, stream))
                throw std::logic_error("gemv_batched_q8_1_indexed declined Qwen4Exp shortlisted MTP head");
        } else {
            dispatch_linear(ctx, final_h.ptr<float>(), head, logits_buf.ptr<float>(), 1, cfg.vocab_size, H, use_fused);
        }
    });
}

struct CudaTrunkReplay {
    Qwen4ExpReplay records;
};

void CudaTrunkReplayDeleter::operator()(CudaTrunkReplay* replay) const { delete replay; }

CudaTrunkReplayPtr make_layered_trunk_replay(CudaContext& ctx, const CudaModelWeights& weights, int rows) {
    return CudaTrunkReplayPtr(new CudaTrunkReplay{{ctx, weights, rows}});
}

size_t layered_fold_workspace(const CudaModelWeights& weights, const CudaSessionManager& sessions, int rows) {
    // One temporary at a time: PLE history shift or a QSA tail plus new keys.
    const auto& history = sessions.qwen4exp_state().ple_conv_state;
    const auto& q = weights.config().qwen4exp;
    int block = q.qsa_block_tokens;
    for (const auto& layer : weights.qwen4exp().layers)
        block = std::max(block, layer.qsa_compress_ratio);
    const size_t keys = (static_cast<size_t>(std::max(0, block)) + static_cast<size_t>(rows)) *
                        static_cast<size_t>(std::max(0, q.indexer_key_length)) * sizeof(float);
    return std::max(keys, history.data ? history.nbytes() : size_t{0});
}

void fold_layered_trunk_replay(CudaContext& ctx, const CudaModelWeights& weights, CudaSessionManager& sessions,
                               const CudaTrunkReplay& replay, int columns) {
    replay.records.fold(ctx, weights, sessions.qwen4exp_state(), columns);
}

bool layered_verification_deferred(CudaSessionManager& sessions, int rows) {
    const auto& cache = sessions.qwen4exp_state().graph_caches[static_cast<size_t>(rows)];
    return cache && cache->headroom_denied;
}

void prepare_layered_verification(CudaContext& ctx, CudaSessionManager& sessions,
                                  int rows, int first, int end) {
    auto& cache = sessions.qwen4exp_state().graph_caches[static_cast<size_t>(rows)];
    // Retry only a memory refusal on a later request. Never recapture
    // inside a traversal that still references this cache's segment arrays.
    // Preserve had_failure/last_shortfall_bytes so a subsequent successful capture
    // reports recovery cleanly.
    if (cache && cache->headroom_denied) {
        cache->reset();
        cache->headroom_denied = false;
        cache->capture_failed = false;
        sessions.prepare_cuda_graph_memory(ctx, first, end);
    } else if (!cache || !cache->initialized) {
        sessions.prepare_cuda_graph_memory(ctx, first, end);
    }
    update_layered_graph_slots_snapshot(sessions.qwen4exp_state());
}

LayeredGraphStepOutcome layered_trunk_last_step_outcome(CudaSessionManager& sessions, int rows) {
    if (rows < 0 || static_cast<size_t>(rows) >= sessions.qwen4exp_state().graph_caches.size()) return {};
    const auto& gc = sessions.qwen4exp_state().graph_caches[static_cast<size_t>(rows)];
    if (!gc) return {};
    return {
        gc->last_step_used_graph,
        gc->last_step_captured,
        gc->last_step_headroom_denied,
        gc->last_step_capture_failed,
        gc->last_step_recovered,
        gc->last_shortfall_bytes,
    };
}

std::vector<LayeredGraphSlotSummary> layered_trunk_graph_slots_summary(const CudaSessionManager& sessions) {
    std::vector<LayeredGraphSlotSummary> out;
    const auto& caches = sessions.qwen4exp_state().graph_caches;
    for (int m = 1; m < static_cast<int>(caches.size()); ++m) {
        const auto& gc = caches[static_cast<size_t>(m)];
        if (!gc) continue;
        out.push_back({
            m,
            gc->initialized && !gc->capture_failed,
            gc->headroom_denied,
            gc->capture_failed && !gc->headroom_denied,
        });
    }
    return out;
}

std::vector<LayeredGraphSlotSummary> layered_trunk_graph_slots_snapshot() {
    std::lock_guard lock(g_graph_slots_mutex);
    std::vector<LayeredGraphSlotSummary> out;
    for (const auto& s : g_graph_slots_snapshot) {
        if (s.width > 0) out.push_back(s);
    }
    return out;
}

void clear_layered_graph_slots_snapshot() {
    std::lock_guard lock(g_graph_slots_mutex);
    g_graph_slots_snapshot = {};
}

bool layered_trunk_graph_ready(CudaSessionManager& sessions, int rows) {
    const auto& graph = sessions.qwen4exp_state().graph_caches[static_cast<size_t>(rows)];
    return graph && graph->initialized && !graph->capture_failed;
}

bool layered_draft_graph_ready(CudaSessionManager& sessions) {
    const auto& state = sessions.qwen4exp_state();
    const auto& graph = state.mtp_graph_cache;
    return !state.rope_offset && graph && graph->initialized && !graph->capture_failed;
}

void execute_layered_trunk(CudaContext& ctx, const CudaModelWeights& weights, CudaSessionManager& sessions,
    const Tensor& embeddings, std::span<const int32_t> host_tokens, Tensor& logits,
    int rows, int start_pos, bool fused, bool compute_logits, bool all_logits,
    bool verify, float* draft_seed, GdnReplay* gdn, CudaTrunkReplay* replay, LayerTrace* trace,
    bool use_graph, bool reuse_embedding_scratch, const int* pos_dev, const int* kv_len_dev, int sam_graph_kv_end,
    const int32_t* mrope_positions, int rope_offset, const DraftObservation* observation, CudaPromptGroup* group,
    CudaPromptSuffix* suffix, CudaPrefillProgress* progress, bool bf16_res_hc) {
    if (weights.config().deepseek_v4.enabled()) {
        execute_deepseek_v4_trunk_cuda(ctx, weights, sessions.deepseek_v4_state(), embeddings, host_tokens,
                                       logits, rows, start_pos, fused, compute_logits, all_logits);
        return;
    }
    execute_qwen4exp_trunk_cuda(ctx, weights, sessions.qwen4exp_state(), sessions.kv(), sessions.gdn(),
        embeddings, host_tokens, logits, rows, start_pos, fused, compute_logits, all_logits, verify,
        draft_seed, gdn, replay ? &replay->records : nullptr, trace, use_graph, reuse_embedding_scratch,
        pos_dev, kv_len_dev, sam_graph_kv_end > 0 ? &sessions : nullptr, sam_graph_kv_end,
        mrope_positions, rope_offset, observation, group, suffix, progress, bf16_res_hc);
    auto& state = sessions.qwen4exp_state();
    if (!verify) state.committed_tokens = start_pos + rows;
    state.rope_offset = rope_offset;
    state.draft_append_positions = !verify && draft_seed ? mrope_positions : nullptr;
    state.draft_append_start = start_pos;
    state.draft_append_rows = rows;
}

void append_layered_draft_kv(CudaContext& ctx, const CudaModelWeights& weights, CudaSessionManager& sessions,
    const Tensor& ids, const float* seed, int position, int rows, bool zero_first,
    bool fused, std::span<const int32_t> host_tokens) {
    auto& state = sessions.qwen4exp_state();
    const auto* positions = std::exchange(state.draft_append_positions, nullptr);
    if (positions && (position != state.draft_append_start || rows != state.draft_append_rows))
        throw std::logic_error("Qwen4 MTP append does not match the MRoPE prefill chunk");
    append_qwen4exp_mtp_kv_rows_cuda(ctx, weights, state, sessions.kv(),
        ids, seed, position, rows, zero_first, fused, host_tokens, positions, state.rope_offset);
    state.draft_last_mrope_row = positions ? position + rows - 1 : -1;
    if (positions) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(state.draft_last_mrope.ptr(), positions + 4 * (rows - 1),
            state.draft_last_mrope.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

void execute_layered_draft(CudaContext& ctx, const CudaModelWeights& weights, CudaSessionManager& sessions,
    const Tensor& id, const float* seed, float* next_hidden, Tensor& logits,
    int position, int32_t host_token, bool use_draft_hidden, bool fused, bool use_graph,
    const int32_t* shortlist_ids, int shortlist_len) {
    auto& state = sessions.qwen4exp_state();
    if (state.draft_append_positions)
        throw std::logic_error("Qwen4 MTP draft cannot run before appending the MRoPE prefill chunk");
    if (state.draft_last_mrope_row >= 0) {
        // Text positions are equal on the three axes; at an image's last
        // patch the largest axis gives the position immediately before text.
        const auto last = ctx.download(state.draft_last_mrope);
        const auto* p = last.data<int32_t>();
        state.rope_offset = std::max({p[0], p[1], p[2]}) - state.draft_last_mrope_row;
        state.draft_last_mrope_row = -1;
    }
    execute_qwen4exp_mtp_step_cuda(ctx, weights, state, sessions.kv(), id,
        seed, next_hidden, logits, position, host_token, use_draft_hidden, fused, use_graph, state.rope_offset,
        shortlist_ids, shortlist_len);
}

}  // namespace fusionrt
#endif
