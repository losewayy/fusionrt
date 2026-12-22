#pragma once

#include "test_support.h"
#include "../src/models/gdn_replay_records.h"
#include "../src/models/cuda_draft_commit.h"

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt::test {

inline void test_draft_commit_order(CudaContext& ctx) {
    if (!ctx.aux_stream()) return;
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto src = cuda_scratch(ctx, {16384}, DType::I32);
    auto dst = cuda_scratch(ctx, {16384}, DType::I32);
    auto frame = cuda_scratch(ctx, {1024}, DType::I32);
    const auto used = arena.used();
    const auto base = arena.base();
    CudaGraphExec graph;
    graph.capture(ctx.stream(), [&] {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst.ptr(), src.ptr(), src.nbytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream()));
    });
    int calls = 0;
    DraftCommit commit{frame.nbytes(), [&] {
        ++calls;
        auto* scratch = arena.alloc(frame.nbytes());
        if (scratch != frame.ptr()) throw std::runtime_error("Draft replay scratch aliased graph storage");
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(scratch, 0, frame.nbytes(), ctx.stream()));
    }};
    DraftPhaseProfile phases;
    for (int i = 1; i <= 8; ++i) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(src.ptr(), i, src.nbytes(), ctx.stream()));
        run_draft_graph(ctx, graph, frame, &commit, i % 2 ? nullptr : &phases);
        if (calls != i || arena.used() != used || arena.base() != base ||
            cudaStreamQuery(ctx.aux_stream()) != cudaSuccess)
            throw std::runtime_error("Draft replay did not join or restore scratch");
        const auto copy = ctx.download(dst);
        for (auto byte : copy.bytes())
            if (static_cast<int>(byte) != i) throw std::runtime_error("Stale draft graph input");
    }
    ++commit.scratch_bytes;
    run_draft_graph(ctx, graph, frame, &commit, &phases);
    if (calls != 8) throw std::runtime_error("Draft overlap exceeded retired frame");
    if (phases.graphs != 5 || phases.folds != 4 || phases.sync_host_ms > phases.graph_host_ms)
        throw std::runtime_error("Draft profiling mixed folded and standalone replay");
    struct ReplayError {};
    commit = {frame.nbytes(), [] { throw ReplayError{}; }};
    try {
        run_draft_graph(ctx, graph, frame, &commit);
        throw std::runtime_error("Draft replay failure lost");
    } catch (const ReplayError&) {
        if (arena.used() != used || arena.base() != base || cudaStreamQuery(ctx.aux_stream()) != cudaSuccess)
            throw std::runtime_error("Draft replay failure left live work");
    }
}

inline void test_gdn_replay_bf16(CudaContext& ctx) {
    constexpr int W = 4, nk = 1, nv = 2, dk = 32, dv = 32;
    constexpr int V = nv * dv, C = 2 * nk * dk + V;
    constexpr float eps = 1e-6f;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    std::mt19937_64 rng(20261209);
    const auto rewind = ctx.scratch_arena().scoped_rewind();
    auto initial_conv = rand_f32({C, 3}, rng, 0.2f);
    auto initial_f32 = rand_f32({nv, dk, dv}, rng, 0.3f);
    auto initial_state = HostTensor::create({nv, dk, dv}, DType::BF16);
    convert_f32_to_bf16(initial_f32.data<float>(), initial_state.data<uint16_t>(), nv * dk * dv);
    auto qkv = ctx.upload(rand_f32({W, C}, rng, 0.5f), false);
    auto z = ctx.upload(rand_f32({W, V}, rng, 0.5f), false);
    auto a = ctx.upload(rand_f32({W, nv}, rng, 0.4f), false);
    auto b = ctx.upload(rand_f32({W, nv}, rng, 0.4f), false);

    CudaGatedDeltaNetLayer layer;
    layer.cfg.num_k_heads = nk;
    layer.cfg.num_v_heads = nv;
    layer.cfg.head_k_dim = dk;
    layer.cfg.head_v_dim = dv;
    layer.conv_w = ctx.upload(rand_f32({C, 4}, rng, 0.5f), false);
    layer.A_log = ctx.upload(rand_f32({nv}, rng, 0.4f), false);
    layer.dt_bias = ctx.upload(rand_f32({nv}, rng, 0.3f), false);
    layer.norm_w = ctx.upload(rand_f32({dv}, rng, 0.5f), false);
    const std::vector layers{layer};
    auto make_state = [&] {
        return CudaGdnState{ctx.upload(initial_conv, false), ctx.upload(initial_state, false)};
    };
    auto base = make_state();
    auto verified = make_state();
    auto expected_out = cuda_scratch(ctx, {W, V});
    auto verified_out = cuda_scratch(ctx, {W, V});
    auto scratch_qkv = cuda_scratch(ctx, {C}), scratch_y = cuda_scratch(ctx, {V});
    std::array<HostTensor, W + 1> expected_state, expected_conv;
    expected_state[0] = initial_state;
    expected_conv[0] = initial_conv;
    for (int t = 0; t < W; ++t) {
        cuda_ops::unfused_gated_deltanet_step_f32(
            qkv.ptr<float>() + t * C, z.ptr<float>() + t * V, a.ptr<float>() + t * nv, b.ptr<float>() + t * nv,
            layer.conv_w.ptr<float>(), nullptr, layer.A_log.ptr<float>(), layer.dt_bias.ptr<float>(),
            layer.norm_w.ptr<float>(), base.convolution.ptr<float>(), base.recurrence.ptr<float>(),
            expected_out.ptr<float>() + t * V, scratch_qkv.ptr<float>(), scratch_y.ptr<float>(),
            nk, nv, dk, dv, eps, q_scale, ctx.stream(), false, 4, true);
        expected_state[t + 1] = ctx.download(base.recurrence);
        expected_conv[t + 1] = ctx.download(base.convolution);
    }

    GdnReplay replay(ctx, layers, W);
    replay.record(ctx, 0, layer, verified, W,
        {qkv.ptr<float>(), z.ptr<float>(), a.ptr<float>(), b.ptr<float>()},
        {C, V, nv, nv}, verified_out.ptr<float>(), eps);
    const auto got = ctx.download(verified_out), expected = ctx.download(expected_out);
    expect_close(std::vector<float>(got.data<float>(), got.data<float>() + W * V),
        std::vector<double>(expected.data<float>(), expected.data<float>() + W * V),
        1e-5, 1e-5, "BF16 verification readout for all four rows");
    if (!std::ranges::equal(ctx.download(verified.recurrence).bytes(), initial_state.bytes()) ||
        !std::ranges::equal(ctx.download(verified.convolution).bytes(), initial_conv.bytes()))
        throw std::runtime_error("BF16 verification mutated its input state");

    for (int columns = 0; columns <= W; ++columns) {
        ctx.upload_into(initial_state, verified.recurrence);
        ctx.upload_into(initial_conv, verified.convolution);
        replay.fold(ctx, layers, {verified}, columns);
        if (!std::ranges::equal(ctx.download(verified.recurrence).bytes(), expected_state[columns].bytes()) ||
            !std::ranges::equal(ctx.download(verified.convolution).bytes(), expected_conv[columns].bytes()))
            throw std::runtime_error("BF16 replay fold state differs from scalar decode at column " +
                                     std::to_string(columns));
    }
}

// ReplaySSM differential: read-only width-W verify + ordered fold of a random
// committed prefix m in [0, W] against the production per-token decode baseline.
void test_gdn_replay(CudaContext& ctx) {
    test_draft_commit_order(ctx);
    std::cout << "Testing ReplaySSM verify records and ordered fold...\n";
    std::mt19937_64 rng(20260207);
    struct Cfg { int nk, nv, dk, dv; bool tiled; };
    const Cfg cfgs[] = {{2, 4, 64, 64, true}, {2, 4, 64, 64, false},
                        {1, 2, 128, 128, true}, {3, 3, 32, 48, false}};
    constexpr int W = 4, kRounds = 20;
    for (const auto& cfg : cfgs) {
        const int nk = cfg.nk, nv = cfg.nv, dk = cfg.dk, dv = cfg.dv;
        const int q_dim = nk * dk, v_dim = nv * dv, conv_dim = 2 * q_dim + v_dim;
        const int s_qkv = conv_dim + 5, s_z = v_dim + 2, s_ab = nv + 1;
        const float eps = 1e-6f, q_scale = 1.0f / std::sqrt(static_cast<float>(dk));

        HostTensor h_cw = rand_f32({conv_dim, 4}, rng, 0.2f);
        HostTensor h_cb = rand_f32({conv_dim}, rng, 0.05f);
        HostTensor h_alog = rand_f32({nv}, rng, 0.4f);
        for (int i = 0; i < nv; ++i) h_alog.data<float>()[i] -= 1.2f;
        HostTensor h_dtb = rand_f32({nv}, rng, 0.05f);
        HostTensor h_nw = rand_f32({dv}, rng, 0.5f);
        Tensor d_cw = ctx.upload(h_cw, false), d_cb = ctx.upload(h_cb, false);
        Tensor d_alog = ctx.upload(h_alog, false), d_dtb = ctx.upload(h_dtb, false);
        Tensor d_nw = ctx.upload(h_nw, false);

        CudaGatedDeltaNetLayer layer;
        layer.cfg.num_k_heads = nk;
        layer.cfg.num_v_heads = nv;
        layer.cfg.head_k_dim = dk;
        layer.cfg.head_v_dim = dv;
        layer.cfg.tiled_value_heads = cfg.tiled;
        layer.conv_w = d_cw;
        layer.conv_bias = d_cb;
        layer.A_log = d_alog;
        layer.dt_bias = d_dtb;
        layer.norm_w = d_nw;

        const bool fused_baseline = dv >= 64 && (dk == 64 || dk == 128);
        for (int round = 0; round < kRounds; ++round) {
            const int m = static_cast<int>(rng() % (W + 1));
            auto mark = ctx.scratch_arena().mark();
            HostTensor h_cs0 = rand_f32({conv_dim, 3}, rng, 0.3f);
            HostTensor h_ss0 = rand_f32({nv, dk, dv}, rng, 0.3f);
            HostTensor h_qkv = rand_f32({W, s_qkv}, rng, 0.3f);
            HostTensor h_z = rand_f32({W, s_z}, rng, 0.3f);
            HostTensor h_a = rand_f32({W, s_ab}, rng, 0.2f);
            HostTensor h_b = rand_f32({W, s_ab}, rng, 0.2f);
            Tensor d_cs_rec = ctx.upload(h_cs0, false), d_ss_rec = ctx.upload(h_ss0, false);
            Tensor d_cs_base = ctx.upload(h_cs0, false), d_ss_base = ctx.upload(h_ss0, false);
            Tensor d_qkv = ctx.upload(h_qkv, false), d_z = ctx.upload(h_z, false);
            Tensor d_a = ctx.upload(h_a, false), d_b = ctx.upload(h_b, false);
            Tensor d_out_rec = cuda_scratch(ctx, {W, v_dim});
            Tensor d_out_base = cuda_scratch(ctx, {W, v_dim});
            Tensor base_scratch, base_sqkv, base_sy;
            if (fused_baseline) base_scratch = cuda_scratch(ctx, {conv_dim + v_dim + 2 * nv});
            else {
                base_sqkv = cuda_scratch(ctx, {conv_dim});
                base_sy = cuda_scratch(ctx, {v_dim});
            }
            GdnReplay replay(ctx, {layer}, W);
            CudaGdnState rec_state{d_cs_rec, d_ss_rec}, base_state{d_cs_base, d_ss_base};

            replay.record(ctx, 0, layer, rec_state, W,
                          {d_qkv.ptr<float>(), d_z.ptr<float>(), d_a.ptr<float>(), d_b.ptr<float>()},
                          {s_qkv, s_z, s_ab, s_ab}, d_out_rec.ptr<float>(), eps);

            // Verify must leave S0 and the conv history bit-exact.
            HostTensor h_cs_chk = ctx.download(d_cs_rec), h_ss_chk = ctx.download(d_ss_rec);
            if (std::memcmp(h_cs_chk.data<float>(), h_cs0.data<float>(), h_cs0.desc.numel() * sizeof(float)) != 0 ||
                std::memcmp(h_ss_chk.data<float>(), h_ss0.data<float>(), h_ss0.desc.numel() * sizeof(float)) != 0)
                throw std::runtime_error("ReplaySSM verify mutated the read-only source state");

            // Per-token baseline; snapshot the state after exactly m committed columns.
            std::vector<float> base_cs_at_m, base_ss_at_m;
            if (m == 0) {
                base_cs_at_m.assign(h_cs0.data<float>(), h_cs0.data<float>() + conv_dim * 3);
                base_ss_at_m.assign(h_ss0.data<float>(), h_ss0.data<float>() + nv * dk * dv);
            }
            for (int t = 0; t < W; ++t) {
                const float* q = d_qkv.ptr<float>() + static_cast<size_t>(t) * s_qkv;
                const float* z = d_z.ptr<float>() + static_cast<size_t>(t) * s_z;
                const float* a = d_a.ptr<float>() + static_cast<size_t>(t) * s_ab;
                const float* b = d_b.ptr<float>() + static_cast<size_t>(t) * s_ab;
                float* y = d_out_base.ptr<float>() + static_cast<size_t>(t) * v_dim;
                if (fused_baseline)
                    cuda_ops::fused_gated_deltanet_step_f32(q, z, a, b, d_cw.ptr<float>(),
                        d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(), d_nw.ptr<float>(),
                        d_cs_base.ptr<float>(), d_ss_base.ptr<float>(), y, nk, nv, dk, dv, eps,
                        q_scale, ctx.stream(), base_scratch.ptr<float>(), cfg.tiled);
                else
                    cuda_ops::unfused_gated_deltanet_step_f32(q, z, a, b, d_cw.ptr<float>(),
                        d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(), d_nw.ptr<float>(),
                        d_cs_base.ptr<float>(), d_ss_base.ptr<float>(), y, base_sqkv.ptr<float>(),
                        base_sy.ptr<float>(), nk, nv, dk, dv, eps, q_scale, ctx.stream(), cfg.tiled);
                if (t + 1 == m) {
                    HostTensor hc = ctx.download(d_cs_base), hs = ctx.download(d_ss_base);
                    base_cs_at_m.assign(hc.data<float>(), hc.data<float>() + conv_dim * 3);
                    base_ss_at_m.assign(hs.data<float>(), hs.data<float>() + nv * dk * dv);
                }
            }

            replay.fold(ctx, {layer}, {rec_state}, m);
            HostTensor h_cs_fold = ctx.download(d_cs_rec), h_ss_fold = ctx.download(d_ss_rec);
            const std::string tag = "ReplaySSM nk=" + std::to_string(nk) + " nv=" + std::to_string(nv) +
                " dk=" + std::to_string(dk) + " dv=" + std::to_string(dv) +
                (cfg.tiled ? " tiled" : " grouped") + " round=" + std::to_string(round) +
                " m=" + std::to_string(m);
            if (m == 0) {
                if (std::memcmp(h_cs_fold.data<float>(), h_cs0.data<float>(), h_cs0.desc.numel() * sizeof(float)) != 0 ||
                    std::memcmp(h_ss_fold.data<float>(), h_ss0.data<float>(), h_ss0.desc.numel() * sizeof(float)) != 0)
                    throw std::runtime_error(tag + ": m=0 fold was not a strict no-op");
            } else {
                // Isolate the commit arithmetic from verify's projections and
                // reductions: equal records must produce exactly the ordered update.
                const auto& record = replay.layers.front();
                const auto keys = ctx.download(record.khat);
                const auto deltas = ctx.download(record.delta);
                const auto alphas = ctx.download(record.alpha);
                for (int vh = 0; vh < nv; ++vh) {
                    const int kh = cfg.tiled ? vh % nk : vh / (nv / nk);
                    for (int k = 0; k < dk; ++k) {
                        for (int v = 0; v < dv; ++v) {
                            const int i = (vh * dk + k) * dv + v;
                            float expected = h_ss0.data<float>()[i];
                            for (int t = 0; t < m; ++t) {
                                expected = std::fma(keys.data<float>()[t * q_dim + kh * dk + k],
                                    deltas.data<float>()[t * v_dim + vh * dv + v],
                                    expected * alphas.data<float>()[t * nv + vh]);
                            }
                            if (h_ss_fold.data<float>()[i] != expected)
                                throw std::runtime_error(tag + ": recurrence did not match ordered decode updates");
                        }
                    }
                }
            }
            expect_close(std::vector<float>(h_cs_fold.data<float>(), h_cs_fold.data<float>() + conv_dim * 3),
                         std::vector<double>(base_cs_at_m.begin(), base_cs_at_m.end()), 1e-4, 1e-4, tag + " conv");
            expect_close(std::vector<float>(h_ss_fold.data<float>(), h_ss_fold.data<float>() + nv * dk * dv),
                         std::vector<double>(base_ss_at_m.begin(), base_ss_at_m.end()), 1e-4, 1e-4, tag + " ssm");
            HostTensor h_out_rec = ctx.download(d_out_rec), h_out_base = ctx.download(d_out_base);
            expect_close(std::vector<float>(h_out_rec.data<float>(), h_out_rec.data<float>() + W * v_dim),
                         std::vector<double>(h_out_base.data<float>(), h_out_base.data<float>() + W * v_dim),
                         1e-4, 1e-4, tag + " readout");
            ctx.scratch_arena().reset(mark);
        }
    }
    test_gdn_replay_bf16(ctx);

    // Exact Qwen4 verify shape: W=8, nk=16, nv=32, dk=128, dv=128, grouped, aligned strides.
    // Directly compare split-dv fast path (FP32 and fused Q8_1) against original k_gdn_verify_record.
    {
        constexpr int W8 = 8, nk = 16, nv = 32, dk = 128, dv = 128;
        constexpr int q_dim = nk * dk, v_dim = nv * dv, conv_dim = 2 * q_dim + v_dim;
        constexpr float eps = 1e-6f;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        auto mark = ctx.scratch_arena().mark();
        HostTensor h_cw = rand_f32({conv_dim, 4}, rng, 0.2f);
        HostTensor h_cb = rand_f32({conv_dim}, rng, 0.05f);
        HostTensor h_alog = rand_f32({nv}, rng, 0.4f);
        for (int i = 0; i < nv; ++i) h_alog.data<float>()[i] -= 1.2f;
        HostTensor h_dtb = rand_f32({nv}, rng, 0.05f);
        HostTensor h_nw = rand_f32({dv}, rng, 0.5f);
        HostTensor h_cs0 = rand_f32({conv_dim, 3}, rng, 0.3f);
        HostTensor h_ss0 = rand_f32({nv, dk, dv}, rng, 0.3f);
        HostTensor h_qkv = rand_f32({W8, conv_dim}, rng, 0.3f);
        HostTensor h_z = rand_f32({W8, v_dim}, rng, 0.3f);
        HostTensor h_a = rand_f32({W8, nv}, rng, 0.2f);
        HostTensor h_b = rand_f32({W8, nv}, rng, 0.2f);

        Tensor d_cw = ctx.upload(h_cw, false), d_cb = ctx.upload(h_cb, false);
        Tensor d_alog = ctx.upload(h_alog, false), d_dtb = ctx.upload(h_dtb, false), d_nw = ctx.upload(h_nw, false);
        Tensor d_cs = ctx.upload(h_cs0, false), d_ss = ctx.upload(h_ss0, false);
        Tensor d_qkv = ctx.upload(h_qkv, false), d_z = ctx.upload(h_z, false);
        Tensor d_a = ctx.upload(h_a, false), d_b = ctx.upload(h_b, false);

        CudaGatedDeltaNetLayer layer;
        layer.cfg.num_k_heads = nk; layer.cfg.num_v_heads = nv;
        layer.cfg.head_k_dim = dk; layer.cfg.head_v_dim = dv;
        layer.cfg.tiled_value_heads = false;
        layer.conv_w = d_cw; layer.conv_bias = d_cb; layer.A_log = d_alog; layer.dt_bias = d_dtb; layer.norm_w = d_nw;

        GdnReplay rep_ref(ctx, {layer}, W8), rep_fast(ctx, {layer}, W8);
        Tensor out_ref = cuda_scratch(ctx, {W8, v_dim});
        Tensor out_fast = cuda_scratch(ctx, {W8, v_dim});
        Tensor y_raw = cuda_scratch(ctx, {W8, v_dim});

        cuda_ops::gdn_verify_record_f32(d_qkv.ptr<float>(), conv_dim, d_z.ptr<float>(), v_dim,
            d_a.ptr<float>(), nv, d_b.ptr<float>(), nv,
            d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(), d_nw.ptr<float>(),
            d_cs.ptr<float>(), d_ss.ptr<float>(), out_ref.ptr<float>(), rep_ref.view(0),
            W8, nk, nv, dk, dv, eps, q_scale, false, 4, ctx.stream(), false, false, nullptr, nullptr);
        cuda_ops::gdn_verify_record_f32(d_qkv.ptr<float>(), conv_dim, d_z.ptr<float>(), v_dim,
            d_a.ptr<float>(), nv, d_b.ptr<float>(), nv,
            d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(), d_nw.ptr<float>(),
            d_cs.ptr<float>(), d_ss.ptr<float>(), out_fast.ptr<float>(), rep_fast.view(0),
            W8, nk, nv, dk, dv, eps, q_scale, false, 4, ctx.stream(), false, false, y_raw.ptr<float>(), nullptr);

        auto max_diff = [&](const Tensor& a, const Tensor& b) {
            HostTensor ha = ctx.download(a), hb = ctx.download(b);
            float md = 0.0f;
            for (int64_t i = 0; i < ha.desc.numel(); ++i)
                md = std::max(md, std::fabs(ha.data<float>()[i] - hb.data<float>()[i]));
            return md;
        };
        const float md_out = max_diff(out_ref, out_fast);
        const float md_khat = max_diff(rep_ref.layers[0].khat, rep_fast.layers[0].khat);
        const float md_delta = max_diff(rep_ref.layers[0].delta, rep_fast.layers[0].delta);
        const float md_alpha = max_diff(rep_ref.layers[0].alpha, rep_fast.layers[0].alpha);
        const float md_conv = max_diff(rep_ref.layers[0].conv_record, rep_fast.layers[0].conv_record);
        std::cout << "  split_dv W=8 Qwen4 max_abs: out=" << md_out << " khat=" << md_khat
                  << " delta=" << md_delta << " alpha=" << md_alpha << " conv=" << md_conv << "\n";
        if (md_out > 1e-5f || md_khat > 1e-5f || md_delta > 1e-5f || md_alpha > 0.0f || md_conv > 0.0f) {
            throw std::runtime_error("split_dv W=8 Qwen4 exceeded 1e-5 parity threshold");
        }
        ctx.scratch_arena().reset(mark);
    }
    std::cout << "ReplaySSM fold differential passed (FP32 and BF16).\n";
}

}  // namespace fusionrt::test
#endif
