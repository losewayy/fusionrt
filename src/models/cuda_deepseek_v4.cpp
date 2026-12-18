#include "cuda_deepseek_v4.h"
#include "cuda_dispatch.h"
#include "fusionrt/cuda_ext_kernels.h"
#include "fusionrt/cuda_kernels.h"

#include <cmath>
#include <stdexcept>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

void execute_deepseek_v4_trunk_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaDeepseekV4State& state,
    const Tensor& embeddings, std::span<const int32_t> host_tokens, Tensor& logits,
    int rows, int start_pos, bool fused, bool compute_logits, bool all_logits) {
    const auto& cfg = weights.config();
    const auto& v4c = cfg.deepseek_v4;
    const auto& v4w = weights.deepseek_v4();
    const auto& d = cfg.dense;
    const int H = d.hidden_size;
    const int N = v4c.hc_mult;
    const int nq = d.num_attention_heads;
    const int D = d.head_dim;
    const int rope_dim = v4c.rope_dim;
    const float eps = d.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto& scratch = ctx.scratch_arena();
    auto rewind = scratch.scoped_rewind();
    auto s = ctx.stream();

    // Upload token IDs for Hash-MoE layers if needed.
    Tensor tok_ids_dev;
    if (!host_tokens.empty()) {
        tok_ids_dev = cuda_scratch(ctx, {rows}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(tok_ids_dev.ptr(), host_tokens.data(),
                                            static_cast<size_t>(rows) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, s));
    }

    auto lin = [&](const float* in, const Tensor& w, float* out, int m) {
        dispatch_linear(ctx, in, w, out, m, static_cast<int>(w.shape[0]), static_cast<int>(w.shape[1]),
                        fused, all_logits);
    };

    // Initialize mHC streams: repeat embeddings [rows, H] -> [rows, N, H]
    Tensor streams_a = cuda_scratch(ctx, {rows, N, H});
    Tensor streams_b = cuda_scratch(ctx, {rows, N, H});
    cuda_ops::dsv4_repeat_streams_f32(embeddings.ptr<float>(), streams_a.ptr<float>(), rows, N, H, s);
    Tensor* cur_streams = &streams_a;
    Tensor* nxt_streams = &streams_b;

    auto run_mhc_pre = [&](const Tensor& fn, const Tensor& base, const Tensor& scale,
                           Tensor& collapsed, Tensor& post, Tensor& comb) {
        const auto m0 = scratch.mark();
        auto normed = cuda_scratch(ctx, {rows, N * H});
        auto proj = cuda_scratch(ctx, {rows, (2 + N) * N});
        cuda_ops::dsv4_unweighted_rmsnorm_f32(cur_streams->ptr<float>(), normed.ptr<float>(), rows, N * H, eps, s);
        lin(normed.ptr<float>(), fn, proj.ptr<float>(), rows);
        cuda_ops::dsv4_mhc_pre_f32(proj.ptr<float>(), base.ptr<float>(), scale.ptr<float>(),
                                   cur_streams->ptr<float>(), collapsed.ptr<float>(),
                                   post.ptr<float>(), comb.ptr<float>(),
                                   rows, N, H, v4c.hc_sinkhorn_iters, v4c.hc_eps, s);
        scratch.reset(m0);
    };

    auto run_compressor = [&](const float* x_norm,
                              const Tensor& kv_proj, const Tensor& gate_proj,
                              const Tensor& pos_bias, const Tensor& kv_norm,
                              Tensor& tail_kv, Tensor& tail_gate,
                              Tensor& overlap_kv, Tensor& overlap_gate,
                              Tensor& comp_kv,
                              int ratio, int dim, bool is_csa,
                              int& entry_count, int& tail_count, bool& has_overlap) {
        const int raw_dim = is_csa ? 2 * dim : dim;
        const auto m0 = scratch.mark();
        auto new_kv = cuda_scratch(ctx, {rows, raw_dim});
        auto new_gate = cuda_scratch(ctx, {rows, raw_dim});
        lin(x_norm, kv_proj, new_kv.ptr<float>(), rows);
        lin(x_norm, gate_proj, new_gate.ptr<float>(), rows);

        if (ratio <= 0) throw std::invalid_argument("DeepSeek-V4 compressor requires positive compress_rate");
        const int total_toks = tail_count + rows;
        const int n_windows = total_toks / ratio;
        if (n_windows > 0 && static_cast<int64_t>(entry_count) + n_windows > comp_kv.shape[0])
            throw std::out_of_range("DeepSeek-V4 compressed KV buffer overflow");
        const int usable = n_windows * ratio;
        const int rem = total_toks - usable;
        const int first_win_pos = entry_count * ratio;

        auto combined_kv = cuda_scratch(ctx, {total_toks, raw_dim});
        auto combined_gate = cuda_scratch(ctx, {total_toks, raw_dim});
        if (tail_count > 0) {
            const size_t tb = static_cast<size_t>(tail_count) * raw_dim * sizeof(float);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(combined_kv.ptr(), tail_kv.ptr(), tb, cudaMemcpyDeviceToDevice, s));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(combined_gate.ptr(), tail_gate.ptr(), tb, cudaMemcpyDeviceToDevice, s));
        }
        const size_t nb = static_cast<size_t>(rows) * raw_dim * sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(combined_kv.ptr<float>() + static_cast<size_t>(tail_count) * raw_dim,
                                            new_kv.ptr(), nb, cudaMemcpyDeviceToDevice, s));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(combined_gate.ptr<float>() + static_cast<size_t>(tail_count) * raw_dim,
                                            new_gate.ptr(), nb, cudaMemcpyDeviceToDevice, s));

        if (n_windows > 0) {
            cuda_ops::dsv4_compress_windows_f32(
                combined_kv.ptr<float>(), combined_gate.ptr<float>(),
                is_csa ? overlap_kv.ptr<float>() : nullptr,
                is_csa ? overlap_gate.ptr<float>() : nullptr,
                pos_bias.ptr<float>(), kv_norm.ptr<float>(), v4w.inv_freq_compress.ptr<float>(),
                comp_kv.ptr<float>() + static_cast<size_t>(entry_count) * dim,
                n_windows, ratio, dim, rope_dim, first_win_pos, is_csa, has_overlap, eps, s);
            if (is_csa) {
                cuda_ops::dsv4_save_overlap_f32(
                    combined_kv.ptr<float>(), combined_gate.ptr<float>(), pos_bias.ptr<float>(),
                    overlap_kv.ptr<float>(), overlap_gate.ptr<float>(),
                    n_windows - 1, ratio, dim, s);
                has_overlap = true;
            }
            entry_count += n_windows;
        }
        if (rem > 0) {
            const size_t rb = static_cast<size_t>(rem) * raw_dim * sizeof(float);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(tail_kv.ptr(),
                                                combined_kv.ptr<float>() + static_cast<size_t>(usable) * raw_dim,
                                                rb, cudaMemcpyDeviceToDevice, s));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(tail_gate.ptr(),
                                                combined_gate.ptr<float>() + static_cast<size_t>(usable) * raw_dim,
                                                rb, cudaMemcpyDeviceToDevice, s));
        }
        tail_count = rem;
        scratch.reset(m0);
    };

    for (size_t li = 0; li < v4w.layers.size(); ++li) {
        const auto& L = v4w.layers[li];
        auto& st = state.layers[li];
        if (start_pos < 0 || start_pos + rows > st.main_kv.shape[0])
            throw std::out_of_range("DeepSeek-V4 main KV sequence length exceeded");
        if (start_pos == 0) {
            st.entry_count = 0;
            st.tail_count = 0;
            st.has_overlap = false;
        }

        const auto layer_mark = scratch.mark();
        auto collapsed = cuda_scratch(ctx, {rows, H});
        auto post = cuda_scratch(ctx, {rows, N});
        auto comb = cuda_scratch(ctx, {rows, N, N});

        // --- Attention block with mHC ---
        run_mhc_pre(L.attn_hc_fn, L.attn_hc_base, L.attn_hc_scale, collapsed, post, comb);
        {
            const auto amark = scratch.mark();
            auto x_norm = cuda_scratch(ctx, {rows, H});
            cuda_ops::rmsnorm_f32(collapsed.ptr<float>(), L.attn_norm_w.ptr<float>(), x_norm.ptr<float>(),
                                  rows, H, eps, s);

            const float* inv_freq = (L.attn_kind == 0)
                ? v4w.inv_freq_main.ptr<float>()
                : v4w.inv_freq_compress.ptr<float>();

            // Q: q_a_proj -> q_a_norm -> q_b_proj -> q_b_norm (unweighted) -> trailing RoPE
            auto q_a = cuda_scratch(ctx, {rows, v4c.q_lora_rank});
            auto q_resid = cuda_scratch(ctx, {rows, v4c.q_lora_rank});
            lin(x_norm.ptr<float>(), L.q_a_proj, q_a.ptr<float>(), rows);
            cuda_ops::rmsnorm_f32(q_a.ptr<float>(), L.q_a_norm.ptr<float>(), q_resid.ptr<float>(),
                                  rows, v4c.q_lora_rank, eps, s);
            auto q = cuda_scratch(ctx, {rows, nq, D});
            lin(q_resid.ptr<float>(), L.q_b_proj, q.ptr<float>(), rows);
            cuda_ops::dsv4_unweighted_rmsnorm_f32(q.ptr<float>(), q.ptr<float>(), rows * nq, D, eps, s);
            cuda_ops::dsv4_trailing_rope_f32(q.ptr<float>(), inv_freq, rows, nq, D, rope_dim, start_pos, 1.0f, s);

            // Shared K=V: kv_proj -> kv_norm -> trailing RoPE -> write into main_kv[start_pos..]
            auto kv_raw = cuda_scratch(ctx, {rows, D});
            lin(x_norm.ptr<float>(), L.kv_proj, kv_raw.ptr<float>(), rows);
            float* main_kv_dst = st.main_kv.ptr<float>() + static_cast<size_t>(start_pos) * D;
            cuda_ops::rmsnorm_f32(kv_raw.ptr<float>(), L.kv_norm.ptr<float>(), main_kv_dst, rows, D, eps, s);
            cuda_ops::dsv4_trailing_rope_f32(main_kv_dst, inv_freq, rows, 1, D, rope_dim, start_pos, 1.0f, s);

            // Compressor (HCA or CSA) + CSA Indexer
            Tensor csa_topk;
            int comp_len = 0;
            if (L.attn_kind == 1 || L.attn_kind == 2) {
                const bool is_csa = (L.attn_kind == 2);
                int idx_entry = st.entry_count, idx_tail = st.tail_count;
                bool idx_overlap = st.has_overlap;
                run_compressor(x_norm.ptr<float>(), L.comp_kv_proj, L.comp_gate_proj,
                               L.comp_pos_bias, L.comp_kv_norm,
                               st.comp_tail_kv, st.comp_tail_gate,
                               st.comp_overlap_kv, st.comp_overlap_gate,
                               st.comp_kv, L.compress_rate, D, is_csa,
                               st.entry_count, st.tail_count, st.has_overlap);
                comp_len = st.entry_count;
                if (is_csa) {
                    run_compressor(x_norm.ptr<float>(), L.idx_kv_proj, L.idx_gate_proj,
                                   L.idx_pos_bias, L.idx_kv_norm,
                                   st.idx_tail_kv, st.idx_tail_gate,
                                   st.idx_overlap_kv, st.idx_overlap_gate,
                                   st.idx_comp_kv, L.compress_rate, v4c.index_head_dim, true,
                                   idx_entry, idx_tail, idx_overlap);
                    if (comp_len > 0) {
                        const int k = std::min(v4c.index_topk, comp_len);
                        csa_topk = cuda_scratch(ctx, {rows, k}, DType::I32);
                        auto q_idx = cuda_scratch(ctx, {rows, v4c.index_n_heads, v4c.index_head_dim});
                        auto w_idx = cuda_scratch(ctx, {rows, v4c.index_n_heads});
                        auto sc_idx = cuda_scratch(ctx, {rows, comp_len});
                        lin(q_resid.ptr<float>(), L.idx_q_b_proj, q_idx.ptr<float>(), rows);
                        cuda_ops::dsv4_trailing_rope_f32(q_idx.ptr<float>(), v4w.inv_freq_compress.ptr<float>(),
                                                         rows, v4c.index_n_heads, v4c.index_head_dim, rope_dim,
                                                         start_pos, 1.0f, s);
                        lin(x_norm.ptr<float>(), L.idx_weights_proj, w_idx.ptr<float>(), rows);
                        cuda_ops::dsv4_csa_indexer_topk_f32(
                            q_idx.ptr<float>(), st.idx_comp_kv.ptr<float>(), w_idx.ptr<float>(),
                            sc_idx.ptr<float>(), csa_topk.ptr<int32_t>(),
                            rows, v4c.index_n_heads, v4c.index_head_dim, comp_len,
                            k, L.compress_rate, start_pos, s);
                    }
                }
            }

            // Core Attention (Shared K=V + sinks + compressed entries)
            auto attn_y = cuda_scratch(ctx, {rows, nq, D});
            const int csa_k = csa_topk.data ? static_cast<int>(csa_topk.shape[1]) : 0;
            cuda_ops::dsv4_attention_f32(
                q.ptr<float>(), st.main_kv.ptr<float>(),
                st.comp_kv.data ? st.comp_kv.ptr<float>() : nullptr,
                L.sinks.ptr<float>(), csa_topk.data ? csa_topk.ptr<int32_t>() : nullptr,
                attn_y.ptr<float>(), rows, nq, D, start_pos, v4c.sliding_window,
                L.attn_kind, L.compress_rate, comp_len, csa_k, attn_scale, s);

            // Conjugate RoPE (-sin) on trailing rope slice of attn_y
            cuda_ops::dsv4_trailing_rope_f32(attn_y.ptr<float>(), inv_freq, rows, nq, D, rope_dim, start_pos, -1.0f, s);

            // Grouped output projection: o_a_proj (grouped) -> o_b_proj
            if (v4c.o_groups <= 0 || (nq * D) % v4c.o_groups != 0)
                throw std::invalid_argument("DeepSeek-V4 requires o_groups > 0 dividing num_heads * head_dim");
            auto grouped = cuda_scratch(ctx, {rows, v4c.o_groups * v4c.o_lora_rank});
            const int in_per_grp = (nq * D) / v4c.o_groups;
            cuda_ops::dsv4_grouped_linear_f32(attn_y.ptr<float>(), L.o_a_proj, grouped.ptr<float>(),
                                              rows, v4c.o_groups, in_per_grp, v4c.o_lora_rank, s);
            auto attn_out = cuda_scratch(ctx, {rows, H});
            lin(grouped.ptr<float>(), L.o_b_proj, attn_out.ptr<float>(), rows);

            cuda_ops::dsv4_mhc_post_f32(cur_streams->ptr<float>(), attn_out.ptr<float>(),
                                        post.ptr<float>(), comb.ptr<float>(),
                                        nxt_streams->ptr<float>(), rows, N, H, s);
            std::swap(cur_streams, nxt_streams);
            scratch.reset(amark);
        }

        // --- MoE FFN block with mHC ---
        run_mhc_pre(L.ffn_hc_fn, L.ffn_hc_base, L.ffn_hc_scale, collapsed, post, comb);
        {
            const auto fmark = scratch.mark();
            const auto& moe = weights.moe_layers()[static_cast<size_t>(L.moe_index)];
            const int E = moe.cfg.num_experts;
            const int K = moe.cfg.top_k;
            const int I = moe.cfg.intermediate_size;

            auto x_norm = cuda_scratch(ctx, {rows, H});
            cuda_ops::rmsnorm_f32(collapsed.ptr<float>(), L.mlp_norm_w.ptr<float>(), x_norm.ptr<float>(),
                                  rows, H, eps, s);

            // Router (Hash-MoE or TopK-MoE with sqrtsoftplus/sigmoid/softmax)
            auto router_logits = cuda_scratch(ctx, {rows, E});
            lin(x_norm.ptr<float>(), moe.router_w, router_logits.ptr<float>(), rows);
            auto topk_ids = cuda_scratch(ctx, {rows, K}, DType::I32);
            auto topk_w = cuda_scratch(ctx, {rows, K});
            cuda_ops::dsv4_route_f32(
                router_logits.ptr<float>(),
                (!L.is_hash_moe && moe.router_bias.data) ? moe.router_bias.ptr<float>() : nullptr,
                (L.is_hash_moe && L.tid2eid.data) ? L.tid2eid.ptr<int32_t>() : nullptr,
                tok_ids_dev.data ? tok_ids_dev.ptr<int32_t>() : nullptr,
                topk_ids.ptr<int32_t>(), topk_w.ptr<float>(),
                rows, E, K, v4c.scoring_mode, moe.cfg.expert_weights_scale, s);

            // Routed experts (reuses Wave B swiglu_limit!)
            auto moe_out = cuda_scratch(ctx, {rows, H});
            auto expert_inter = cuda_scratch(ctx, {rows, K, I});
            cuda_ops::MoeExpertOptions eopts;
            eopts.swiglu_limit = moe.cfg.swiglu_limit;
            const void* gu_ptr = moe.gpu_gate_up_w.data ? moe.gpu_gate_up_w.ptr() : nullptr;
            const void* dn_ptr = moe.gpu_down_w.data ? moe.gpu_down_w.ptr() : nullptr;
            const int32_t* slot_map = moe.d_expert_to_slot.data ? moe.d_expert_to_slot.ptr<int32_t>() : nullptr;
            if (!gu_ptr || !dn_ptr) throw std::runtime_error("DeepSeek-V4 requires GPU-resident expert weights");
            cuda_ops::moe_indexed_swiglu_gemv(
                x_norm.ptr<float>(), topk_ids.ptr<int32_t>(),
                gu_ptr, moe.gpu_gate_up_w.dtype,
                nullptr, DType::F32,
                dn_ptr, moe.gpu_down_w.dtype,
                topk_w.ptr<float>(), moe_out.ptr<float>(), expert_inter.ptr<float>(),
                H, I, K, moe.cfg.gpu_resident_experts, s, 0, false,
                nullptr, nullptr, slot_map, rows, &scratch, eopts);

            // Shared expert (DeepseekV4MLP with clamped SwiGLU)
            if (moe.cfg.has_shared_expert && moe.shared_gate_up_w.data && moe.shared_down_w.data) {
                const int sh_I = moe.cfg.shared_intermediate_size;
                auto sh_gu = cuda_scratch(ctx, {rows, 2 * sh_I});
                auto sh_act = cuda_scratch(ctx, {rows, sh_I});
                auto sh_out = cuda_scratch(ctx, {rows, H});
                lin(x_norm.ptr<float>(), moe.shared_gate_up_w, sh_gu.ptr<float>(), rows);
                cuda_ops::dsv4_clamped_swiglu_f32(sh_gu.ptr<float>(), sh_act.ptr<float>(),
                                                  rows, sh_I, moe.cfg.swiglu_limit, s);
                lin(sh_act.ptr<float>(), moe.shared_down_w, sh_out.ptr<float>(), rows);
                cuda_ops::add_residual_f32(moe_out.ptr<float>(), sh_out.ptr<float>(), moe_out.ptr<float>(),
                                           rows * H, s);
            }

            cuda_ops::dsv4_mhc_post_f32(cur_streams->ptr<float>(), moe_out.ptr<float>(),
                                        post.ptr<float>(), comb.ptr<float>(),
                                        nxt_streams->ptr<float>(), rows, N, H, s);
            std::swap(cur_streams, nxt_streams);
            scratch.reset(fmark);
        }

        scratch.reset(layer_mark);
    }

    if (!compute_logits) return;

    // Final mHC collapse (DeepseekV4HyperHead) -> final_norm -> lm_head
    const int out_rows = all_logits ? rows : 1;
    const float* final_streams = cur_streams->ptr<float>() +
        static_cast<size_t>(all_logits ? 0 : (rows - 1)) * N * H;
    auto head_normed = cuda_scratch(ctx, {out_rows, N * H});
    auto head_mixes = cuda_scratch(ctx, {out_rows, N});
    auto head_collapsed = cuda_scratch(ctx, {out_rows, H});
    auto final_normed = cuda_scratch(ctx, {out_rows, H});
    cuda_ops::dsv4_unweighted_rmsnorm_f32(final_streams, head_normed.ptr<float>(), out_rows, N * H, eps, s);
    lin(head_normed.ptr<float>(), v4w.hc_head_fn, head_mixes.ptr<float>(), out_rows);
    cuda_ops::dsv4_mhc_head_f32(head_mixes.ptr<float>(), v4w.hc_head_base.ptr<float>(),
                                v4w.hc_head_scale.ptr<float>(), final_streams,
                                head_collapsed.ptr<float>(), out_rows, N, H, v4c.hc_eps, s);
    cuda_ops::rmsnorm_f32(head_collapsed.ptr<float>(), weights.final_norm().ptr<float>(),
                          final_normed.ptr<float>(), out_rows, H, eps, s);
    lin(final_normed.ptr<float>(), weights.lm_head(), logits.ptr<float>(), out_rows);
}

}  // namespace fusionrt
#endif
