#include "cuda_qwen4exp.h"
#include "cuda_dispatch.h"
#include "cuda_ir.h"
#include "../core/ngram_table.h"
#include "../cuda/epilogue/gated_residual.h"
#include "../cuda/sequence/flash_attention.h"
#include "../cuda/sequence/qsa_attention.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fusionrt {
namespace {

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
                              int rot_dim, float eps, float rope_theta, bool update_tail) {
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
    if (new_blocks > 0) {
        float* dst_pool = qs.pooled_k.ptr<float>() + static_cast<size_t>(block_offset) * idx_dim;
        cuda_ops::qsa_pool_index_keys_f32(
            raw_src, dst_pool, k_norm.ptr<float>(), new_blocks, idx_dim, rot_dim,
            eps, /*offset_norm=*/false, rope_theta, block_offset, stream);
    }
    if (update_tail && new_tail > 0) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            qs.raw_tail_k.ptr(),
            raw_src + static_cast<size_t>(new_blocks) * block_tokens * idx_dim,
            static_cast<size_t>(new_tail) * idx_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
}

void run_hc_mix(CudaContext& ctx, const float* res_hc,
                const Tensor& w_norm, const Tensor& w_down_inject,
                const Tensor& w_down, const Tensor& w_up, const Tensor& w_inject,
                float* mixed_out, float* inject_out,
                int M, int hc, int H, int hc_lr, float eps, bool use_fused, bool verify) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int hc_dim = hc * H;
    auto xn = cuda_scratch(ctx, {M, hc_dim});
    cuda_ops::hc_grouped_rmsnorm_f32(res_hc, w_norm.ptr<float>(), xn.ptr<float>(), M, hc, H, eps, stream);

    auto lo_silu = cuda_scratch(ctx, {M, hc_lr});
    const float inv_hc = 1.0f / static_cast<float>(hc);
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

    auto gate = cuda_scratch(ctx, {M, hc_dim});
    dispatch_linear(ctx, lo_silu.ptr<float>(), w_up, gate.ptr<float>(),
                    M, hc_dim, hc_lr, use_fused, verify);
    cuda_ops::hc_pre_gated_mean_f32(xn.ptr<float>(), gate.ptr<float>(), mixed_out, M, hc, H, stream);
}

void run_qwen4_ple(CudaContext& ctx, const CudaQwen4ExpLayer& q4l, const Qwen4ExpConfig& q4,
                   CudaQwen4ExpState& q4_state, const Tensor& ple_emb, float* res_hc,
                   int M, int hc, int H, float eps, bool use_fused, bool verify,
                   Qwen4ExpReplay* q4_replay) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int hc_dim = hc * H;
    const int ple_in_dim = static_cast<int>(ple_emb.shape[1]);

    auto key_raw = cuda_scratch(ctx, {M, hc_dim});
    auto val = cuda_scratch(ctx, {M, H});
    dispatch_linear(ctx, ple_emb.ptr<float>(), q4l.ple_key, key_raw.ptr<float>(), M, hc_dim, ple_in_dim, use_fused, verify);
    dispatch_linear(ctx, ple_emb.ptr<float>(), q4l.ple_value, val.ptr<float>(), M, H, ple_in_dim, use_fused, verify);

    auto key = cuda_scratch(ctx, {M, hc_dim});
    auto query = cuda_scratch(ctx, {M, hc_dim});
    cuda_ops::hc_grouped_rmsnorm_f32(key_raw.ptr<float>(), q4l.ple_norm_key.ptr<float>(), key.ptr<float>(), M, hc, H, eps, stream);
    cuda_ops::hc_grouped_rmsnorm_f32(res_hc, q4l.ple_norm_query.ptr<float>(), query.ptr<float>(), M, hc, H, eps, stream);

    auto gated = cuda_scratch(ctx, {M, hc_dim});
    cuda_ops::ple_gate_value_f32(key.ptr<float>(), query.ptr<float>(), val.ptr<float>(), gated.ptr<float>(), M, hc, H, stream);

    auto norm_gated = cuda_scratch(ctx, {M, hc_dim});
    cuda_ops::hc_grouped_rmsnorm_f32(gated.ptr<float>(), q4l.ple_norm_conv.ptr<float>(), norm_gated.ptr<float>(), M, hc, H, eps, stream);

    const bool read_only = q4_replay != nullptr;
    if (read_only && q4_replay->ple_norm_record.data) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            q4_replay->ple_norm_record.ptr(), norm_gated.ptr(),
            static_cast<size_t>(M) * hc_dim * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
    cuda_ops::ple_dilated_conv1d_silu_add_f32(
        norm_gated.ptr<float>(), q4l.ple_conv1d.ptr<float>(), q4_state.ple_conv_state.ptr<float>(),
        gated.ptr<float>(), res_hc, M, hc_dim, q4.ple_conv_kernel, q4.ple_ngram_size,
        /*update_state=*/!read_only, stream);
}

void run_qwen4_gdn(CudaContext& ctx, const CudaGatedDeltaNetLayer& L, const CudaGdnState& state,
                   size_t gdn_index, const float* attn_in, float* attn_out,
                   int M, bool use_fused, bool verify, GdnReplay* replay) {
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
    if (L.projection_packs[0].data && L.projection_packs[0].shape[0] == total_proj) {
        packed_out = cuda_scratch(ctx, {M, total_proj});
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
        dispatch_linear(ctx, attn_in, L.qkv_proj, qkv_t.ptr<float>(), M, conv_dim, H, use_fused, verify);
        dispatch_linear(ctx, attn_in, L.z_proj, z_t.ptr<float>(), M, v_dim, H, use_fused, verify);
        dispatch_linear(ctx, attn_in, L.a_proj, a_t.ptr<float>(), M, nv, H, use_fused, verify);
        dispatch_linear(ctx, attn_in, L.b_proj, b_t.ptr<float>(), M, nv, H, use_fused, verify);
        qkv_p = qkv_t.ptr<float>();
        z_p = z_t.ptr<float>();
        a_p = a_t.ptr<float>();
        b_p = b_t.ptr<float>();
    }

    auto gdn_y = cuda_scratch(ctx, {M, v_dim});
    if (replay && M > 1) {
        replay->record(ctx, gdn_index, L, state, M, {qkv_p, z_p, a_p, b_p},
                       {s_qkv, s_z, s_a, s_b}, gdn_y.ptr<float>(), c.rms_norm_eps);
    } else if (M == 1) {
        if (use_fused) {
            float* scratch = nullptr;
            if (dv >= 64 && (dk == 64 || dk == 128)) {
                scratch = cuda_scratch(ctx, {conv_dim + v_dim + 2 * nv}).ptr<float>();
            }
            cuda_ops::fused_gated_deltanet_step_f32(
                qkv_p, z_p, a_p, b_p,
                L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                gdn_y.ptr<float>(), nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream, scratch,
                c.tiled_value_heads, c.conv_kernel_size, bf16_state, c.sigmoid_output_gate);
        } else {
            auto sqkv = cuda_scratch(ctx, {conv_dim});
            auto sy = cuda_scratch(ctx, {v_dim});
            cuda_ops::unfused_gated_deltanet_step_f32(
                qkv_p, z_p, a_p, b_p,
                L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                gdn_y.ptr<float>(), sqkv.ptr<float>(), sy.ptr<float>(),
                nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream, c.tiled_value_heads, c.conv_kernel_size,
                bf16_state, c.sigmoid_output_gate);
        }
    } else {
        auto gdn_ws = cuda_scratch(ctx, {static_cast<int64_t>(
            cuda_ops::gated_deltanet_prefill_scratch_floats(M, nk, nv, dk, dv))});
        cuda_ops::fused_gated_deltanet_prefill_f32(
            qkv_p, s_qkv, z_p, s_z, a_p, s_a, b_p, s_b,
            L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
            L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
            gdn_y.ptr<float>(), M, nk, nv, dk, dv, c.rms_norm_eps, q_scale, stream,
            gdn_ws.ptr<float>(), gdn_ws.numel(), c.tiled_value_heads, c.conv_kernel_size,
            ctx.cost_hardware().sm_count, bf16_state, c.sigmoid_output_gate);
    }
    dispatch_linear(ctx, gdn_y.ptr<float>(), L.o_proj, attn_out, M, H, v_dim, use_fused, verify);
}

void run_qwen4_qsa(CudaContext& ctx, const CudaDenseGQALayer& L, const CudaQwen4ExpLayer& q4l,
                   const Qwen4ExpConfig& q4, const CudaKvView& kv_state, CudaQwen4ExpState& q4_state,
                   const float* attn_in, float* attn_out, int M, int start_pos,
                   bool use_fused, bool verify, Qwen4ExpReplay* q4_replay) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& c = L.cfg;
    const int H = c.hidden_size;
    const int nq = c.num_attention_heads, nkv = c.num_key_value_heads, hd = c.head_dim;
    const int q_dim = nq * hd, kv_dim = nkv * hd;
    const int rot_dim = c.rotary_dims();
    const float scale = L.attention_scale > 0.0f ? L.attention_scale : 1.0f / std::sqrt(static_cast<float>(hd));

    // 1. Update QSA indexer pooled K cache (if this layer has an indexer)
    const bool has_indexer = q4l.qsa_index >= 0 && q4l.indexer_k_proj.data != nullptr;
    const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
    const int idx_h = q4.indexer_head_count;
    const int idx_d = q4.indexer_key_length;
    if (has_indexer) {
        auto k_idx_raw = cuda_scratch(ctx, {M, idx_d});
        dispatch_linear(ctx, attn_in, q4l.indexer_k_proj, k_idx_raw.ptr<float>(), M, idx_d, H, use_fused, verify);
        if (q4_replay) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                q4_replay->qsa_raw_k[static_cast<size_t>(q4l.qsa_index)].ptr(),
                k_idx_raw.ptr(), static_cast<size_t>(M) * idx_d * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        update_qsa_indexer_cache(ctx, q4_state.qsa[static_cast<size_t>(q4l.qsa_index)],
                                 k_idx_raw.ptr<float>(), q4l.indexer_k_norm, M, start_pos,
                                 block_tokens, idx_d, rot_dim, c.rms_norm_eps, c.rope_theta,
                                 /*update_tail=*/q4_replay == nullptr);
    }

    // 2. Project Q (+gate), K, V
    const int q_proj_rows = c.gated_q_attn ? 2 * q_dim : q_dim;
    const int total_qkv = q_proj_rows + 2 * kv_dim;
    Tensor packed_qkv, q_full_t, k_t, v_t;
    float* q_full_p = nullptr;
    float* k_p = nullptr;
    float* v_p = nullptr;
    int q_stride = q_proj_rows, k_stride = kv_dim, v_stride = kv_dim;
    if (L.projection_packs[0].data && L.projection_packs[0].shape[0] == total_qkv) {
        packed_qkv = cuda_scratch(ctx, {M, total_qkv});
        dispatch_linear(ctx, attn_in, L.projection_packs[0], packed_qkv.ptr<float>(), M, total_qkv, H, use_fused, verify);
        q_full_p = packed_qkv.ptr<float>();
        k_p = q_full_p + q_proj_rows;
        v_p = k_p + kv_dim;
        q_stride = k_stride = v_stride = total_qkv;
    } else {
        q_full_t = cuda_scratch(ctx, {M, q_proj_rows});
        k_t = cuda_scratch(ctx, {M, kv_dim});
        v_t = cuda_scratch(ctx, {M, kv_dim});
        dispatch_linear(ctx, attn_in, L.q_proj, q_full_t.ptr<float>(), M, q_proj_rows, H, use_fused, verify);
        dispatch_linear(ctx, attn_in, L.k_proj, k_t.ptr<float>(), M, kv_dim, H, use_fused, verify);
        dispatch_linear(ctx, attn_in, L.v_proj, v_t.ptr<float>(), M, kv_dim, H, use_fused, verify);
        q_full_p = q_full_t.ptr<float>();
        k_p = k_t.ptr<float>();
        v_p = v_t.ptr<float>();
    }

    float* q_p = q_full_p;
    float* gate_p = nullptr;
    Tensor q_split, gate_split;
    if (c.gated_q_attn) {
        q_split = cuda_scratch(ctx, {M, q_dim});
        gate_split = cuda_scratch(ctx, {M, q_dim});
        cuda_ops::split_q_gate_f32(q_full_p, q_split.ptr<float>(), gate_split.ptr<float>(), M, nq, hd, stream, q_stride);
        q_p = q_split.ptr<float>();
        gate_p = gate_split.ptr<float>();
        q_stride = q_dim;
    }

    const cuda_ops::CudaMultimodalRope mrope{nullptr, 0, c.mrope_sections[0], c.mrope_sections[1], c.mrope_sections[2]};
    cuda_ops::batched_qk_norm_rope_kv_append_f32(
        q_p, k_p, v_p, L.q_norm_w.ptr<float>(), L.k_norm_w.ptr<float>(),
        nullptr, nullptr, M, nq, nkv, hd, rot_dim, start_pos, c.max_seq_len,
        c.rope_theta, c.rms_norm_eps, c.rope_neox, stream, q_stride, k_stride, v_stride,
        L.rope_factors.ptr<float>(), kv_state.dtype, kv_state, L.v_norm, nullptr, mrope, nullptr);

    // 3. Attention: sparse QSA when eligible blocks exceed top_k, otherwise exact dense GQA
    auto attn_raw = cuda_scratch(ctx, {M, q_dim});
    const int max_q_pos = start_pos + M - 1;
    const bool use_sparse = has_indexer && block_tokens > 0 && q4.qsa_top_k > 0 &&
                            (max_q_pos / block_tokens) > q4.qsa_top_k;
    if (use_sparse) {
        auto q_idx = cuda_scratch(ctx, {M, idx_h * idx_d});
        dispatch_linear(ctx, attn_in, q4l.indexer_q_proj, q_idx.ptr<float>(), M, idx_h * idx_d, H, use_fused, verify);
        cuda_ops::qsa_norm_rope_q_f32(q_idx.ptr<float>(), q4l.indexer_q_norm.ptr<float>(),
                                      M, idx_h, idx_d, rot_dim, c.rms_norm_eps, c.rope_theta, start_pos, stream);
        const int total_blocks = (start_pos + M) / block_tokens;
        auto topk_blocks = cuda_scratch(ctx, {M, q4.qsa_top_k}, DType::I32);
        auto score_scratch = cuda_scratch(ctx, {M, std::max(1, total_blocks)});
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(idx_d));
        cuda_ops::qsa_indexer_topk_f32(
            q_idx.ptr<float>(), q4_state.qsa[static_cast<size_t>(q4l.qsa_index)].pooled_k.ptr<float>(),
            topk_blocks.ptr<int32_t>(), M, idx_h, idx_d, total_blocks, start_pos,
            q4.qsa_top_k, idx_scale, stream, /*relu_scores=*/true, score_scratch.ptr<float>());
        cuda_ops::qsa_sparse_gqa_f32(
            q_p, nullptr, nullptr, kv_state, topk_blocks.ptr<int32_t>(),
            attn_raw.ptr<float>(), M, nq, nkv, hd, q4.qsa_top_k, start_pos, scale, stream);
        if (c.gated_q_attn) {
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, M * q_dim, stream);
        }
    } else if (M == 1) {
        const int visible = start_pos + 1;
        const int splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), visible,
            nq, nkv, hd, kv_state.dtype, kMaxDecodeSplits);
        auto part_out = cuda_scratch(ctx, {nq, splits, hd});
        auto part_ml = cuda_scratch(ctx, {nq, splits, 2});
        cuda_ops::gqa_splitk_decode_f32(
            q_p, nullptr, nullptr, attn_raw.ptr<float>(), part_out.ptr<float>(), part_ml.ptr<float>(),
            nq, nkv, hd, nullptr, visible, c.max_seq_len, scale, splits, stream, true,
            kv_state.dtype, nullptr, nullptr, kv_state, 0);
        if (c.gated_q_attn) {
            cuda_ops::apply_sigmoid_gate_f32(attn_raw.ptr<float>(), gate_p, q_dim, stream);
        }
    } else if ((hd == 64 || hd == 128 || hd == 256 || hd == 512) &&
               (kv_state.dtype == DType::F16 || kv_state.dtype == DType::Q8_0 ||
                kv_state.dtype == DType::K8V4 || kv_state.dtype == DType::K4V4 ||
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

    dispatch_linear(ctx, attn_raw.ptr<float>(), L.o_proj, attn_out, M, H, q_dim, use_fused, verify);
}

void project_qwen4_mtp_hc(CudaContext& ctx, const CudaModelWeights& weights,
                          const Tensor& ids, const float* seed_hc, float* res_hc_out,
                          int rows, bool zero_first, bool use_fused) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = weights.config();
    const auto& mtp = weights.mtp();
    const int H = cfg.dense.hidden_size;
    const int hc = cfg.qwen4exp.residual_streams;
    const int hc_dim = hc * H;
    const float eps = cfg.dense.rms_norm_eps;

    auto emb = cuda_scratch(ctx, {rows, H});
    cuda_ops::embed_lookup_f32(mtp.embedding.ptr(), mtp.embedding.dtype, ids.ptr<int32_t>(),
                               emb.ptr<float>(), rows, H, static_cast<int>(mtp.embedding.shape[0]), stream);
    auto e_norm = cuda_scratch(ctx, {rows, H});
    cuda_ops::rmsnorm_f32(emb.ptr<float>(), mtp.enorm.ptr<float>(), e_norm.ptr<float>(), rows, H, eps, stream);

    auto h_norm = cuda_scratch(ctx, {rows, hc_dim});
    const int zero_rows = zero_first ? 1 : 0;
    if (zero_first) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(h_norm.ptr(), 0, static_cast<size_t>(hc_dim) * sizeof(float), stream));
    }
    if (rows > zero_rows) {
        cuda_ops::hc_grouped_rmsnorm_f32(seed_hc, mtp.hnorm.ptr<float>(),
                                         h_norm.ptr<float>() + static_cast<size_t>(zero_rows) * hc_dim,
                                         rows - zero_rows, hc, H, eps, stream);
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
        const int hist = (q4.ple_conv_kernel - 1) * q4.ple_ngram_size;
        advance_ple_conv_state(ctx, state.ple_conv_state, ple_norm_record.ptr<float>(), columns, hc_dim, hist);
        if (!tokens.empty()) {
            const int take = std::min(columns, static_cast<int>(tokens.size()));
            update_ple_prev_tokens(state.ple_prev_tokens, std::span<const int32_t>(tokens.data(), take),
                                   q4.ple_ngram_size - 1);
        }
    }
    const int rot_dim = cfg.dense.rotary_dims();
    for (int il = 0; il < cfg.num_layers; ++il) {
        const auto& q4l = q4w.layers[static_cast<size_t>(il)];
        if (q4l.qsa_index < 0 || static_cast<size_t>(q4l.qsa_index) >= qsa_raw_k.size()) continue;
        const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
        update_qsa_indexer_cache(ctx, state.qsa[static_cast<size_t>(q4l.qsa_index)],
                                 qsa_raw_k[static_cast<size_t>(q4l.qsa_index)].ptr<float>(),
                                 q4l.indexer_k_norm, columns, start_pos, block_tokens,
                                 q4.indexer_key_length, rot_dim, cfg.dense.rms_norm_eps,
                                 cfg.dense.rope_theta, /*update_tail=*/true);
    }
}

void execute_qwen4exp_trunk_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const Tensor& tok_embd_in, std::span<const int32_t> host_tokens, Tensor& logits_buf,
    int M, int start_pos, bool use_fused, bool compute_logits, bool all_logits,
    bool verify, float* nextn_out,
    GdnReplay* gdn_replay, Qwen4ExpReplay* q4_replay,
    LayerTrace* layer_trace, bool use_graph) {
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

    // 1. Lookup PLE n-gram embeddings on CPU/SSD pager and upload [M, ple_in_dim]
    Tensor ple_emb;
    if (q4.has_ple() && q4w.ple_table) {
        if (static_cast<int>(host_tokens.size()) < M) {
            throw std::invalid_argument("Qwen4Exp PLE lookup requires host token IDs");
        }
        const int ple_in_dim = q4w.ple_table->config().output_dim();
        thread_local std::vector<float> ple_host;
        ple_host.resize(static_cast<size_t>(M) * ple_in_dim);
        q4w.ple_table->lookup_tokens(host_tokens.first(static_cast<size_t>(M)),
                                     q4_state.ple_prev_tokens, ple_host.data());
        ple_emb = cuda_scratch(ctx, {M, ple_in_dim});
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ple_emb.ptr(), ple_host.data(), ple_emb.nbytes(),
                                            cudaMemcpyHostToDevice, stream));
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
    auto res_hc = cuda_scratch(ctx, {M, hc_dim});
    auto mixed = cuda_scratch(ctx, {M, H});
    auto block_out = cuda_scratch(ctx, {M, H});
    auto inject = cuda_scratch(ctx, {M, hc});

    const auto& dense_layers = weights.dense_layers();
    const auto& gdn_layers = weights.gdn_layers();
    const auto& moe_layers = weights.moe_layers();

    const bool can_graph = use_graph && M == 1 && !verify && !q4_replay && !gdn_replay &&
                           !layer_trace && !ctx.moe_route_trace;
    Qwen4ExpGraphCache* gc = nullptr;
    if (can_graph) {
        if (!q4_state.graph_cache) {
            q4_state.graph_cache = std::make_shared<Qwen4ExpGraphCache>();
        }
        gc = q4_state.graph_cache.get();
        if (!gc->capture_failed) {
            Qwen4ExpGraphCache::Key key;
            key.tok_embd = tok_embd_in.ptr();
            key.ple_emb = ple_emb.data ? ple_emb.ptr() : nullptr;
            key.res_hc = res_hc.ptr();
            key.mixed = mixed.ptr();
            key.block_out = block_out.ptr();
            key.inject = inject.ptr();
            key.logits = compute_logits ? logits_buf.ptr() : nullptr;
            key.nextn_out = nextn_out;
            key.ple_conv = q4_state.ple_conv_state.data ? q4_state.ple_conv_state.ptr() : nullptr;
            key.gdn_first = gdn_states.empty() ? nullptr : gdn_states[0].recurrence.ptr();
            key.scratch_offset = ctx.scratch_arena().used();
            key.use_fused = use_fused;
            key.compute_logits = compute_logits;
            key.num_layers = cfg.num_layers;
            if (!gc->initialized || !(gc->key == key)) {
                gc->reset();
                gc->key = key;
                gc->pre_attn.resize(static_cast<size_t>(cfg.num_layers));
                gc->qsa_post_attn.resize(static_cast<size_t>(cfg.num_layers));
                gc->initialized = true;
            }
        }
    }

    const bool defer_post_moe = (gc != nullptr && !gc->capture_failed && cfg.num_layers > 0);
    auto run_segment = [&](std::unique_ptr<CudaGraphExec>& slot, auto&& fn) {
        if (!gc || gc->capture_failed) {
            fn();
            return;
        }
        if (!slot) slot = std::make_unique<CudaGraphExec>();
        if (!slot->valid()) {
            try {
                slot->capture(stream, fn);
            } catch (...) {
                gc->capture_failed = true;
                gc->reset();
                fn();
                return;
            }
        }
        slot->launch(stream);
    };

    if (!defer_post_moe) {
        cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
    }

    for (int il = 0; il < cfg.num_layers; ++il) {
        const auto& q4l = q4w.layers[static_cast<size_t>(il)];

        if (defer_post_moe) {
            if (q4l.kind == 1) {
                // GDN layer (30 of 40): fold previous post-MoE inject + PLE + HC attn + GDN + post-attn inject + HC ffn
                // into a single zero-pos-dependence CUDA Graph.
                run_segment(gc->pre_attn[static_cast<size_t>(il)], [&]() {
                    if (il == 0) {
                        cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
                    } else {
                        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    }
                    if (q4l.has_ple && ple_emb.data) {
                        run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                                      M, hc, H, eps, use_fused, verify, nullptr);
                    }
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
                    run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[q4l.sub_index], q4l.sub_index,
                                  mixed.ptr<float>(), block_out.ptr<float>(), M, use_fused, verify, nullptr);
                    cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), block_out.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
                });
            } else {
                // QSA layer (10 of 40): graph-capture pre-attention (prev post-MoE + PLE + HC attn) and
                // post-attention (post-attn inject + HC ffn), keeping pos-dependent QSA attention eager.
                run_segment(gc->pre_attn[static_cast<size_t>(il)], [&]() {
                    if (il == 0) {
                        cuda_ops::gated_residual_expand_f32(tok_embd_in.ptr<float>(), res_hc.ptr<float>(), nullptr, M, hc, H, stream);
                    } else {
                        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    }
                    if (q4l.has_ple && ple_emb.data) {
                        run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                                      M, hc, H, eps, use_fused, verify, nullptr);
                    }
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
                });
                run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[q4l.sub_index], q4_state,
                              mixed.ptr<float>(), block_out.ptr<float>(), M, start_pos, use_fused, verify, nullptr);
                run_segment(gc->qsa_post_attn[static_cast<size_t>(il)], [&]() {
                    cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), block_out.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
                    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                               mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
                });
            }
            {
                auto moe_rewind = ctx.scratch_arena().scoped_rewind();
                Tensor moe_io = mixed.view({H});
                moe_layers[static_cast<size_t>(q4l.moe_index)].forward_prefill_cuda(
                    ctx, moe_io, 1, use_fused, q4l.moe_index, -1, true);
            }
            continue;
        }

        if (q4l.has_ple && ple_emb.data) {
            run_qwen4_ple(ctx, q4l, q4, q4_state, ple_emb, res_hc.ptr<float>(),
                          M, hc, H, eps, use_fused, verify, q4_replay);
        }

        // Attention / GDN sublayer
        run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
                   q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
                   mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
        if (q4l.kind == 1) {
            run_qwen4_gdn(ctx, gdn_layers[q4l.sub_index], gdn_states[q4l.sub_index], q4l.sub_index,
                          mixed.ptr<float>(), block_out.ptr<float>(), M, use_fused, verify, gdn_replay);
        } else {
            run_qwen4_qsa(ctx, dense_layers[q4l.sub_index], q4l, q4, kv_states[q4l.sub_index], q4_state,
                          mixed.ptr<float>(), block_out.ptr<float>(), M, start_pos, use_fused, verify, q4_replay);
        }
        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), block_out.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);

        // MoE FFN sublayer
        run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
                   q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
                   mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, hc_lr, eps, use_fused, verify);
        Tensor moe_io = (M == 1) ? mixed.view({H}) : mixed;
        moe_layers[static_cast<size_t>(q4l.moe_index)].forward_prefill_cuda(
            ctx, moe_io, M, use_fused, M == 1 ? q4l.moe_index : -1, -1, !verify);
        cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);

        if (layer_trace) {
            if (layer_trace->outputs.size() <= static_cast<size_t>(il)) layer_trace->outputs.resize(static_cast<size_t>(il) + 1);
            layer_trace->outputs[static_cast<size_t>(il)].resize(H);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                layer_trace->outputs[static_cast<size_t>(il)].data(),
                res_hc.ptr<float>() + static_cast<size_t>(M - 1) * hc_dim,
                static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
    }

    auto run_tail = [&]() {
        if (defer_post_moe) {
            cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), mixed.ptr<float>(), inject.ptr<float>(), M, hc, H, stream);
        }
        if (nextn_out) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                nextn_out, res_hc.ptr(), static_cast<size_t>(M) * hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (compute_logits) {
            auto tail_rewind = ctx.scratch_arena().scoped_rewind();
            const bool tail_only = !all_logits && M > 1;
            const int logit_rows = tail_only ? 1 : M;
            const float* hc_src = tail_only ? (res_hc.ptr<float>() + static_cast<size_t>(M - 1) * hc_dim)
                                            : res_hc.ptr<float>();
            auto final_h = cuda_scratch(ctx, {logit_rows, H});
            const Tensor empty;
            run_hc_mix(ctx, hc_src, q4w.output_hc_norm, empty, q4w.output_hc_down, q4w.output_hc_up, empty,
                       final_h.ptr<float>(), nullptr, logit_rows, hc, H, hc_lr, eps, use_fused, verify);
            dispatch_linear(ctx, final_h.ptr<float>(), weights.lm_head(), logits_buf.ptr<float>(),
                            logit_rows, cfg.vocab_size, H, use_fused, verify);
        }
    };
    if (defer_post_moe) {
        run_segment(gc->tail, run_tail);
    } else {
        run_tail();
    }
}

void append_qwen4exp_mtp_kv_rows_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& ids, const float* seed,
    int position, int rows, bool zero_first, bool use_fused) {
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

    auto res_hc = cuda_scratch(ctx, {rows, hc_dim});
    project_qwen4_mtp_hc(ctx, weights, ids, seed, res_hc.ptr<float>(), rows, zero_first, use_fused);

    auto mixed = cuda_scratch(ctx, {rows, H});
    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
               mixed.ptr<float>(), nullptr, rows, hc, H, hc_lr, eps, use_fused, false);

    if (q4l.qsa_index >= 0 && q4l.indexer_k_proj.data) {
        const int idx_d = q4.indexer_key_length;
        const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
        auto k_idx_raw = cuda_scratch(ctx, {rows, idx_d});
        dispatch_linear(ctx, mixed.ptr<float>(), q4l.indexer_k_proj, k_idx_raw.ptr<float>(), rows, idx_d, H, use_fused);
        update_qsa_indexer_cache(ctx, q4_state.qsa[static_cast<size_t>(q4l.qsa_index)],
                                 k_idx_raw.ptr<float>(), q4l.indexer_k_norm, rows, position,
                                 block_tokens, idx_d, rot_dim, eps, d.rope_theta, /*update_tail=*/true);
    }

    auto key = cuda_scratch(ctx, {rows, K});
    auto value = cuda_scratch(ctx, {rows, K});
    dispatch_linear(ctx, mixed.ptr<float>(), layer.k_proj, key.ptr<float>(), rows, K, H, use_fused);
    dispatch_linear(ctx, mixed.ptr<float>(), layer.v_proj, value.ptr<float>(), rows, K, H, use_fused);
    const cuda_ops::CudaMultimodalRope mrope{nullptr, 0, d.mrope_sections[0], d.mrope_sections[1], d.mrope_sections[2]};
    cuda_ops::fused_bias_qk_norm_rope_kv_append_f32(
        nullptr, key.ptr<float>(), value.ptr<float>(),
        nullptr, layer.k_norm_w.ptr<float>(), nullptr, layer.k_bias.ptr<float>(), layer.v_bias.ptr<float>(),
        false, nullptr, nullptr, rows, 0, d.num_key_value_heads, d.head_dim, rot_dim, position, nullptr,
        d.rope_theta, d.rms_norm_eps, d.rope_neox, stream, 0, K, K, layer.rope_factors.ptr<float>(),
        cache.dtype, cache, layer.v_norm, mrope);
}

void execute_qwen4exp_mtp_step_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaQwen4ExpState& q4_state,
    const std::vector<CudaKvView>& kv_states, const Tensor& tok_id_dev,
    const float* seed_hc, float* next_hidden_out, Tensor& logits_buf,
    int position, bool use_draft_hidden, bool use_fused) {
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
    project_qwen4_mtp_hc(ctx, weights, tok_id_dev, seed_hc, res_hc.ptr<float>(), 1, false, use_fused);

    auto mixed = cuda_scratch(ctx, {1, H});
    auto block_out = cuda_scratch(ctx, {1, H});
    auto inject = cuda_scratch(ctx, {1, hc});

    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_attn_norm, q4l.hc_attn_down_inject,
               q4l.hc_attn_down, q4l.hc_attn_up, q4l.hc_attn_inject,
               mixed.ptr<float>(), inject.ptr<float>(), 1, hc, H, hc_lr, eps, use_fused, false);
    // Avoid clobbering blk.40 raw_tail_k during speculative chained draft steps (depth > 1).
    CudaQwen4ExpState* qsa_state_ptr = &q4_state;
    CudaQwen4ExpLayer q4l_eff = q4l;
    if (use_draft_hidden && q4l_eff.qsa_index >= 0) {
        const int max_q_pos = position;
        const int block_tokens = q4l.qsa_compress_ratio > 0 ? q4l.qsa_compress_ratio : q4.qsa_block_tokens;
        if (block_tokens <= 0 || q4.qsa_top_k <= 0 || (max_q_pos / block_tokens) <= q4.qsa_top_k) {
            q4l_eff.qsa_index = -1;
        }
    }
    run_qwen4_qsa(ctx, layer, q4l_eff, q4, cache, *qsa_state_ptr,
                  mixed.ptr<float>(), block_out.ptr<float>(), 1, position, use_fused, false, nullptr);
    cuda_ops::hc_post_inject_f32(res_hc.ptr<float>(), block_out.ptr<float>(), inject.ptr<float>(), 1, hc, H, stream);

    run_hc_mix(ctx, res_hc.ptr<float>(), q4l.hc_ffn_norm, q4l.hc_ffn_down_inject,
               q4l.hc_ffn_down, q4l.hc_ffn_up, q4l.hc_ffn_inject,
               mixed.ptr<float>(), inject.ptr<float>(), 1, hc, H, hc_lr, eps, use_fused, false);
    Tensor moe_io = mixed.view({H});
    moe.forward_prefill_cuda(ctx, moe_io, 1, use_fused, q4l.moe_index, -1, true);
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
    dispatch_linear(ctx, final_h.ptr<float>(), head, logits_buf.ptr<float>(), 1, cfg.vocab_size, H, use_fused);
}

}  // namespace fusionrt
#endif
