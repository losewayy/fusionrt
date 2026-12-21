#pragma once

#include "test_support.h"
#include "../src/cuda/epilogue/gated_residual.h"
#include "../src/cuda/matmul/prompt_panels.h"
#include "../src/cuda/sequence/qsa_attention.h"
#include "../src/models/cuda_qsa_indexer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#ifdef FUSIONRT_ENABLE_CUDA
#include "test_qsa_verify.h"

namespace fusionrt::test {

// Differential coverage for the Qwen4Exp primitives:
//   1. Gated Residual 4-stream hyper-connections (expand / pre-mix / combine / final-mix).
//   2. QSA micro-block pooling, shared indexer Top-K and sparse GQA over contiguous and
//      paged KV caches. Attention never folds indexer scores into the logits.
inline void test_qwen4exp_ops() {
    CudaContext ctx(0, 16, 256);
    [[maybe_unused]] const auto context_guard = ctx.activate();
    test_qsa_graph_selection(ctx);
    test_qsa_verify_widths(ctx);
    std::cout << "Testing Qwen4Exp gated residual HC and QSA sparse attention...\n";

    const auto check = [](bool ok, const std::string& message) {
        if (!ok) throw std::runtime_error(message);
    };
    using cuda_ops::kQsaBlockTokens;

    // ---------------------------------------------------------------------
    // Deliverable 1: gated residual 4-stream hyper-connections
    // ---------------------------------------------------------------------
    {
        std::mt19937_64 rng(20261204);
        const int S = 4;
        struct GRCfg { int M, H; bool offset, null_norm, null_final; };
        const GRCfg cfgs[] = {
            {1, 128, true, false, false}, {1, 256, false, false, false},
            {7, 128, true, false, false}, {7, 256, false, false, false},
            {32, 128, false, false, false}, {32, 256, true, false, true},
            {7, 128, true, true, true},
        };
        const double eps = 1e-6;
        for (const auto& c : cfgs) {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            const int M = c.M, H = c.H;
            const std::string tag = "gated M=" + std::to_string(M) + " H=" + std::to_string(H) +
                (c.offset ? " offset" : " plain") + (c.null_norm ? " no-norm" : "") +
                (c.null_final ? " no-final" : "");

            HostTensor h_xin = rand_f32({M, H}, rng, 0.5f);
            HostTensor h_scale = rand_f32({S}, rng, 0.3f);
            HostTensor h_alpha = rand_f32({M, S}, rng, 0.5f);
            HostTensor h_normw = rand_f32({H}, rng, 0.5f);
            HostTensor h_sub = rand_f32({M, H}, rng, 0.5f);
            HostTensor h_hres = rand_f32({M, S, S}, rng, 0.4f);
            HostTensor h_beta = rand_f32({M, S}, rng, 0.5f);
            HostTensor h_finalw = rand_f32({S}, rng, 0.5f);

            Tensor d_xin = ctx.upload(h_xin, false);
            Tensor d_scale = ctx.upload(h_scale, false);
            Tensor d_alpha = ctx.upload(h_alpha, false);
            Tensor d_normw = ctx.upload(h_normw, false);
            Tensor d_sub = ctx.upload(h_sub, false);
            Tensor d_hres = ctx.upload(h_hres, false);
            Tensor d_beta = ctx.upload(h_beta, false);
            Tensor d_finalw = ctx.upload(h_finalw, false);

            Tensor d_xs = arena.alloc_tensor({M, S, H}, DType::F32);
            Tensor d_pre = arena.alloc_tensor({M, H}, DType::F32);
            Tensor d_comb = arena.alloc_tensor({M, S, H}, DType::F32);
            Tensor d_comb_ip = arena.alloc_tensor({M, S, H}, DType::F32);
            Tensor d_final = arena.alloc_tensor({M, H}, DType::F32);

            cuda_ops::gated_residual_expand_f32(d_xin.ptr<float>(), d_xs.ptr<float>(), d_scale.ptr<float>(),
                                                M, S, H, ctx.stream());
            HostTensor h_xs = ctx.download(d_xs);
            const float* xs = h_xs.data<float>();

            const auto xf = [&](int m, int s, int h) -> double {
                return static_cast<double>(xs[(static_cast<size_t>(m) * S + s) * H + h]);
            };

            // expand reference
            std::vector<double> ref_xs(static_cast<size_t>(M) * S * H);
            for (int m = 0; m < M; ++m)
                for (int s = 0; s < S; ++s)
                    for (int h = 0; h < H; ++h)
                        ref_xs[(static_cast<size_t>(m) * S + s) * H + h] =
                            static_cast<double>(h_xin.data<float>()[m * H + h]) *
                            static_cast<double>(h_scale.data<float>()[s]);
            {
                std::vector<float> got(xs, xs + static_cast<size_t>(M) * S * H);
                expect_close(got, ref_xs, 0.0, 1e-6, tag + " expand");
            }

            const float* nw = c.null_norm ? nullptr : d_normw.ptr<float>();
            cuda_ops::gated_residual_pre_mix_f32(d_xs.ptr<float>(), nw, d_alpha.ptr<float>(), d_pre.ptr<float>(),
                                                M, S, H, static_cast<float>(eps), c.offset, ctx.stream());
            {
                std::vector<double> inv(static_cast<size_t>(M) * S);
                for (int m = 0; m < M; ++m)
                    for (int s = 0; s < S; ++s) {
                        double ms = 0.0;
                        for (int h = 0; h < H; ++h) {
                            const double v = xf(m, s, h);
                            ms += v * v;
                        }
                        inv[static_cast<size_t>(m) * S + s] = 1.0 / std::sqrt(ms / H + eps);
                    }
                std::vector<double> ref_pre(static_cast<size_t>(M) * H);
                for (int m = 0; m < M; ++m)
                    for (int h = 0; h < H; ++h) {
                        double acc = 0.0;
                        for (int s = 0; s < S; ++s) {
                            double nx = xf(m, s, h);
                            if (!c.null_norm) {
                                const double w = c.offset
                                    ? 1.0 + static_cast<double>(h_normw.data<float>()[h])
                                    : static_cast<double>(h_normw.data<float>()[h]);
                                nx *= inv[static_cast<size_t>(m) * S + s] * w;
                            }
                            acc += static_cast<double>(h_alpha.data<float>()[m * S + s]) * nx;
                        }
                        ref_pre[static_cast<size_t>(m) * H + h] = acc;
                    }
                HostTensor h_pre = ctx.download(d_pre);
                std::vector<float> got(h_pre.data<float>(), h_pre.data<float>() + static_cast<size_t>(M) * H);
                expect_close(got, ref_pre, 0.0, 1e-5, tag + " pre-mix");
            }

            cuda_ops::gated_residual_combine_f32(d_xs.ptr<float>(), d_sub.ptr<float>(), d_hres.ptr<float>(),
                                                 d_beta.ptr<float>(), d_comb.ptr<float>(), M, S, H, ctx.stream());
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_comb_ip.ptr<float>(), d_xs.ptr<float>(), d_xs.nbytes(),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
            cuda_ops::gated_residual_combine_f32(d_comb_ip.ptr<float>(), d_sub.ptr<float>(), d_hres.ptr<float>(),
                                                 d_beta.ptr<float>(), d_comb_ip.ptr<float>(), M, S, H, ctx.stream());
            {
                std::vector<double> ref_comb(static_cast<size_t>(M) * S * H);
                for (int m = 0; m < M; ++m)
                    for (int s = 0; s < S; ++s)
                        for (int h = 0; h < H; ++h) {
                            double acc = 0.0;
                            for (int j = 0; j < S; ++j)
                                acc += static_cast<double>(h_hres.data<float>()[(m * S + s) * S + j]) * xf(m, j, h);
                            acc += static_cast<double>(h_beta.data<float>()[m * S + s]) *
                                   static_cast<double>(h_sub.data<float>()[m * H + h]);
                            ref_comb[(static_cast<size_t>(m) * S + s) * H + h] = acc;
                        }
                HostTensor h_comb = ctx.download(d_comb);
                HostTensor h_comb_ip = ctx.download(d_comb_ip);
                const size_t n = static_cast<size_t>(M) * S * H;
                std::vector<float> got(h_comb.data<float>(), h_comb.data<float>() + n);
                std::vector<float> got_ip(h_comb_ip.data<float>(), h_comb_ip.data<float>() + n);
                expect_close(got, ref_comb, 0.0, 1e-5, tag + " combine");
                expect_close(got_ip, ref_comb, 0.0, 1e-5, tag + " combine in-place");
            }

            const float* fw = c.null_final ? nullptr : d_finalw.ptr<float>();
            cuda_ops::gated_residual_final_mix_f32(d_xs.ptr<float>(), fw, d_final.ptr<float>(), M, S, H, ctx.stream());
            HostTensor h_xs_after = ctx.download(d_xs);
            check(std::memcmp(xs, h_xs_after.data<float>(), static_cast<size_t>(M) * S * H * sizeof(float)) == 0,
                  tag + ": final_mix (or peers) mutated x_streams");
            {
                const double uni = 1.0 / S;
                std::vector<double> ref_fin(static_cast<size_t>(M) * H);
                for (int m = 0; m < M; ++m)
                    for (int h = 0; h < H; ++h) {
                        double acc = 0.0;
                        for (int s = 0; s < S; ++s) {
                            const double w = c.null_final ? uni : static_cast<double>(h_finalw.data<float>()[s]);
                            acc += w * xf(m, s, h);
                        }
                        ref_fin[static_cast<size_t>(m) * H + h] = acc;
                    }
                HostTensor h_fin = ctx.download(d_final);
                std::vector<float> got(h_fin.data<float>(), h_fin.data<float>() + static_cast<size_t>(M) * H);
                expect_close(got, ref_fin, 0.0, 1e-6, tag + " final-mix");
            }
        }
    }
    std::cout << "  [PASS] gated residual 4-stream hyper-connections (expand/pre/combine in-place/final)\n";

    // ---------------------------------------------------------------------
    // Deliverable 2: QSA pooling + shared indexer Top-K + sparse GQA
    // ---------------------------------------------------------------------
    {
        const int index_heads = 2, index_dim = 32, rope_dim = 16;
        const int q_heads = 4, kv_heads = 2, head_dim = 64;
        const double eps = 1e-6;
        const float theta = 10000.0f;
        const bool offset_norm = true;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        struct QsaCfg { int M, start_pos, top_k; };
        const QsaCfg cfgs[] = {
            {17, 0, 2}, {1, 65, 4}, {1, 67, 4}, {4, 62, 4},
        };

        // FP64 pooling reference: mean -> RMSNorm(offset) -> NeoX RoPE at (block_offset + b*4).
        const auto pool_ref = [](const float* raw, const float* nw, int blocks, int id, int rd,
                                 double re, bool offset, double rope_theta) {
            std::vector<double> out(static_cast<size_t>(blocks) * id, 0.0);
            for (int b = 0; b < blocks; ++b) {
                std::vector<double> v(static_cast<size_t>(id), 0.0);
                for (int i = 0; i < id; ++i) {
                    double s = 0.0;
                    for (int t = 0; t < kQsaBlockTokens; ++t)
                        s += static_cast<double>(raw[(static_cast<size_t>(b) * kQsaBlockTokens + t) * id + i]);
                    v[i] = s / kQsaBlockTokens;
                }
                double ms = 0.0;
                for (int i = 0; i < id; ++i) ms += v[i] * v[i];
                ms /= id;
                const double inv = 1.0 / std::sqrt(ms + re);
                for (int i = 0; i < id; ++i) {
                    const double w = offset ? 1.0 + static_cast<double>(nw[i]) : static_cast<double>(nw[i]);
                    v[i] = v[i] * inv * w;
                }
                const int half = rd >> 1;
                const int pos = b;
                for (int p = 0; p < half; ++p) {
                    const double freq = std::pow(rope_theta, -2.0 * p / rd);
                    const double ang = static_cast<double>(pos) * freq;
                    const double c = std::cos(ang), s = std::sin(ang);
                    const double x0 = v[p], x1 = v[p + half];
                    v[p] = x0 * c - x1 * s;
                    v[p + half] = x0 * s + x1 * c;
                }
                for (int i = 0; i < id; ++i) out[static_cast<size_t>(b) * id + i] = v[i];
            }
            return out;
        };

        // FP32 (fmaf) top-K reference: replicates the device dot bit-for-bit so block IDs match exactly.
        const auto topk_ref = [](const float* idxq, const float* pooled, int M, int ih, int id, int blocks,
                                 int start_pos, int top_k, float scale) {
            std::vector<int32_t> out(static_cast<size_t>(M) * top_k, -1);
            for (int m = 0; m < M; ++m) {
                const int q_pos = start_pos + m;
                int eligible = q_pos / kQsaBlockTokens;
                if (eligible > blocks) eligible = blocks;
                std::vector<std::pair<float, int>> sc;
                sc.reserve(static_cast<size_t>(eligible));
                for (int b = 0; b < eligible; ++b) {
                    float acc = 0.0f;
                    for (int h = 0; h < ih; ++h) {
                        const float* qh = idxq + (static_cast<size_t>(m) * ih + h) * id;
                        const float* kr = pooled + static_cast<size_t>(b) * id;
                        for (int d = 0; d < id; ++d) acc = std::fmaf(qh[d], kr[d], acc);
                    }
                    sc.emplace_back(acc * scale, b);
                }
                std::sort(sc.begin(), sc.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                std::vector<int32_t> sel;
                const int cnt = std::min(top_k, static_cast<int>(sc.size()));
                for (int i = 0; i < cnt; ++i) sel.push_back(sc[static_cast<size_t>(i)].second);
                std::sort(sel.begin(), sel.end());
                for (int i = 0; i < top_k; ++i)
                    out[static_cast<size_t>(m) * top_k + i] = i < static_cast<int>(sel.size()) ? sel[i] : -1;
            }
            return out;
        };

        // FP64 GQA reference over the visible token set (selected complete blocks + query tail).
        const auto gqa_ref = [](const float* q, const std::vector<double>& K, const std::vector<double>& V,
                                const int32_t* topk, int M, int nq, int nkv, int hd, int top_k,
                                int start_pos, double scale) {
            std::vector<double> out(static_cast<size_t>(M) * nq * hd, 0.0);
            const int group = nq / nkv;
            for (int m = 0; m < M; ++m) {
                const int q_pos = start_pos + m;
                const int cur = q_pos / kQsaBlockTokens;
                for (int h = 0; h < nq; ++h) {
                    const int kvh = h / group;
                    std::vector<int> toks;
                    for (int i = 0; i < top_k; ++i) {
                        const int b = topk[static_cast<size_t>(m) * top_k + i];
                        if (b < 0) continue;
                        for (int j = 0; j < kQsaBlockTokens; ++j) {
                            const int t = b * kQsaBlockTokens + j;
                            if (t <= q_pos) toks.push_back(t);
                        }
                    }
                    for (int t = cur * kQsaBlockTokens; t <= q_pos; ++t) toks.push_back(t);
                    std::sort(toks.begin(), toks.end());
                    const float* qr = q + (static_cast<size_t>(m) * nq + h) * hd;
                    double mx = -1e300;
                    for (int t : toks) {
                        double dot = 0.0;
                        const double* kr = K.data() + (static_cast<size_t>(t) * nkv + kvh) * hd;
                        for (int d = 0; d < hd; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                        mx = std::max(mx, dot * scale);
                    }
                    double sum = 0.0;
                    std::vector<double> acc(static_cast<size_t>(hd), 0.0);
                    for (int t : toks) {
                        double dot = 0.0;
                        const double* kr = K.data() + (static_cast<size_t>(t) * nkv + kvh) * hd;
                        for (int d = 0; d < hd; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                        const double p = std::exp(dot * scale - mx);
                        sum += p;
                        const double* vr = V.data() + (static_cast<size_t>(t) * nkv + kvh) * hd;
                        for (int d = 0; d < hd; ++d) acc[d] += p * vr[d];
                    }
                    const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
                    for (int d = 0; d < hd; ++d)
                        out[(static_cast<size_t>(m) * nq + h) * hd + d] = acc[d] * inv;
                }
            }
            return out;
        };

        std::mt19937_64 rng(20261205);
        for (const auto& cfg : cfgs) {
            const int M = cfg.M, start_pos = cfg.start_pos, top_k = cfg.top_k;
            const int kv_len = start_pos + M;
            const int blocks = kv_len / kQsaBlockTokens;
            const std::string tag = "qsa M=" + std::to_string(M) + " s=" + std::to_string(start_pos) +
                " k=" + std::to_string(top_k);

            HostTensor h_raw = rand_f32({kv_len, index_dim}, rng, 0.5f);
            HostTensor h_normidx = rand_f32({index_dim}, rng, 0.5f);
            HostTensor h_idxq = rand_f32({M, index_heads, index_dim}, rng, 0.5f);
            HostTensor h_q = rand_f32({M, q_heads, head_dim}, rng, 0.5f);
            HostTensor h_K = rand_f32({kv_len, kv_heads, head_dim}, rng, 0.5f);
            HostTensor h_V = rand_f32({kv_len, kv_heads, head_dim}, rng, 0.5f);

            for (const bool paged : {false, true}) {
                auto rewind = ctx.scratch_arena().scoped_rewind();
                auto& arena = ctx.scratch_arena();
                const std::string ptag = tag + (paged ? " paged-F16" : " contig-F32");

                Tensor d_raw = ctx.upload(h_raw, false);
                Tensor d_normidx = ctx.upload(h_normidx, false);
                Tensor d_idxq = ctx.upload(h_idxq, false);
                Tensor d_q = ctx.upload(h_q, false);
                Tensor d_pooled = arena.alloc_tensor({blocks, index_dim}, DType::F32);
                Tensor d_topk = arena.alloc_tensor({M, top_k}, DType::I32);
                Tensor d_out = arena.alloc_tensor({M, q_heads, head_dim}, DType::F32);

                // Pooling
                cuda_ops::qsa_pool_index_keys_f32(d_raw.ptr<float>(), d_pooled.ptr<float>(), d_normidx.ptr<float>(),
                                                  blocks, index_dim, rope_dim, static_cast<float>(eps), offset_norm,
                                                  theta, 0, ctx.stream());
                {
                    std::vector<double> ref = pool_ref(h_raw.data<float>(), h_normidx.data<float>(), blocks,
                                                       index_dim, rope_dim, eps, offset_norm, theta);
                    HostTensor h_pooled = ctx.download(d_pooled);
                    std::vector<float> got(h_pooled.data<float>(),
                                           h_pooled.data<float>() + static_cast<size_t>(blocks) * index_dim);
                    expect_close(got, ref, 0.0, 1e-5, ptag + " pool");
                }

                // Indexer Top-K (exact block-ID match against the fmaf-replicating reference).
                cuda_ops::qsa_indexer_topk_f32(d_idxq.ptr<float>(), d_pooled.ptr<float>(), d_topk.ptr<int32_t>(),
                                               M, index_heads, index_dim, blocks, start_pos, top_k, 1.0f, ctx.stream());
                HostTensor h_pooled = ctx.download(d_pooled);
                HostTensor h_topk = ctx.download(d_topk);
                {
                    std::vector<int32_t> ref = topk_ref(h_idxq.data<float>(), h_pooled.data<float>(), M,
                                                        index_heads, index_dim, blocks, start_pos, top_k, 1.0f);
                    for (int i = 0; i < M * top_k; ++i)
                        check(h_topk.data<int32_t>()[i] == ref[static_cast<size_t>(i)],
                              ptag + " topk mismatch at " + std::to_string(i));
                }

                // GQA + reference over the matching stored KV representation.
                std::vector<double> Kd(static_cast<size_t>(kv_len) * kv_heads * head_dim);
                std::vector<double> Vd(static_cast<size_t>(kv_len) * kv_heads * head_dim);
                for (size_t i = 0; i < Kd.size(); ++i) {
                    float k = h_K.data<float>()[i];
                    float v = h_V.data<float>()[i];
                    if (paged) {
                        k = fp16_to_fp32(fp32_to_fp16(k));
                        v = fp16_to_fp32(fp32_to_fp16(v));
                    }
                    Kd[i] = static_cast<double>(k);
                    Vd[i] = static_cast<double>(v);
                }

                if (!paged) {
                    Tensor d_K = ctx.upload(h_K, false);
                    Tensor d_V = ctx.upload(h_V, false);
                    CudaKvView view{};
                    cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), d_K.ptr<float>(), d_V.ptr<float>(), view,
                                                 d_topk.ptr<int32_t>(), d_out.ptr<float>(), M, q_heads, kv_heads,
                                                 head_dim, top_k, start_pos, attn_scale, ctx.stream());
                } else {
                    auto cache = make_cuda_kv_view(arena, DType::F16, kv_len, kv_heads, head_dim);
                    CudaKvPool pool;
                    CudaKvPool::Table table;
                    pool.ensure(ctx, std::span(&cache, 1), table, 0, kv_len);
                    Tensor d_K = ctx.upload(h_K, false);
                    Tensor d_V = ctx.upload(h_V, false);
                    cuda_ops::batched_qk_norm_rope_kv_append_f32(
                        nullptr, d_K.ptr<float>(), d_V.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
                        kv_len, 0, kv_heads, head_dim, 0, 0, kv_len, theta, static_cast<float>(eps), true,
                        ctx.stream(), 0, kv_heads * head_dim, kv_heads * head_dim, nullptr, DType::F16, cache, false);
                    cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), nullptr, nullptr, cache, d_topk.ptr<int32_t>(),
                                                 d_out.ptr<float>(), M, q_heads, kv_heads, head_dim, top_k,
                                                 start_pos, attn_scale, ctx.stream());
                    // The pool frees its cudaMalloc pages on scope exit; drain the async GQA first.
                    ctx.synchronize();
                }

                std::vector<double> ref = gqa_ref(h_q.data<float>(), Kd, Vd, h_topk.data<int32_t>(), M, q_heads,
                                                  kv_heads, head_dim, top_k, start_pos, attn_scale);
                HostTensor h_out = ctx.download(d_out);
                std::vector<float> got(h_out.data<float>(),
                                       h_out.data<float>() + static_cast<size_t>(M) * q_heads * head_dim);
                expect_close(got, ref, 0.0, paged ? 2e-3 : 1e-5, ptag + " gqa");

                // Indexer scores must never enter attention logits: rescaling them (same Top-K set)
                // leaves the sparse GQA output byte-for-byte identical.
                if (!paged && start_pos == 0 && M == 17) {
                    Tensor d_topk2 = arena.alloc_tensor({M, top_k}, DType::I32);
                    Tensor d_out2 = arena.alloc_tensor({M, q_heads, head_dim}, DType::F32);
                    cuda_ops::qsa_indexer_topk_f32(d_idxq.ptr<float>(), d_pooled.ptr<float>(), d_topk2.ptr<int32_t>(),
                                                   M, index_heads, index_dim, blocks, start_pos, top_k, 2.5f, ctx.stream());
                    HostTensor h_topk2 = ctx.download(d_topk2);
                    for (int i = 0; i < M * top_k; ++i)
                        check(h_topk2.data<int32_t>()[i] == h_topk.data<int32_t>()[i],
                              ptag + " scaled score changed the Top-K set");
                    Tensor d_K = ctx.upload(h_K, false);
                    Tensor d_V = ctx.upload(h_V, false);
                    CudaKvView view{};
                    cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), d_K.ptr<float>(), d_V.ptr<float>(), view,
                                                 d_topk2.ptr<int32_t>(), d_out2.ptr<float>(), M, q_heads, kv_heads,
                                                 head_dim, top_k, start_pos, attn_scale, ctx.stream());
                    HostTensor h_out2 = ctx.download(d_out2);
                    check(std::memcmp(h_out.data<float>(), h_out2.data<float>(),
                                      static_cast<size_t>(M) * q_heads * head_dim * sizeof(float)) == 0,
                          ptag + " GQA output depends on indexer scores (logit leak)");
                }
            }
        }
        // Force three-row score tiles, including a tail and causal block boundaries.
        {
            auto& arena = ctx.scratch_arena();
            const auto rewind = arena.scoped_rewind();
            constexpr int rows = 7, heads = 4, dim = 128, blocks = 260, top_k = 96, first = 1031;
            const auto query = ctx.upload(rand_f32({rows, heads, dim}, rng, 0.25f), false);
            const auto keys = ctx.upload(rand_f32({blocks, dim}, rng, 0.25f), false);
            auto reference = arena.alloc_tensor({rows, top_k}, DType::I32);
            auto tiled = arena.alloc_tensor({rows, top_k}, DType::I32);
            auto scores = arena.alloc_tensor({rows, blocks}, DType::F32);
            cuda_ops::qsa_indexer_topk_f32(query.ptr<float>(), keys.ptr<float>(), reference.ptr<int32_t>(),
                rows, heads, dim, blocks, first, top_k, 0.088388f, ctx.stream(), true, scores.ptr<float>());
            const size_t headroom = detail::checked_align_up(3 * blocks * sizeof(float), size_t{256});
            (void)arena.alloc(arena.capacity() - headroom - arena.used(), 1);
            const size_t used = arena.used();
            qsa_indexer_topk_tiled(ctx, query.ptr<float>(), keys.ptr<float>(), tiled.ptr<int32_t>(),
                rows, heads, dim, blocks, first, top_k, 0.088388f, true);
            check(arena.used() == used, "QSA scores remained live after Top-K");
            const auto expected = ctx.download(reference);
            const auto actual = ctx.download(tiled);
            check(std::memcmp(expected.data<int32_t>(), actual.data<int32_t>(), tiled.nbytes()) == 0,
                  "QSA tiled Top-K changed block selection");
        }
        // The split-TF32 dot omits the low-low term. Without FP32 refinement
        // these two keys tie and the lower block ID incorrectly wins.
        {
            auto& arena = ctx.scratch_arena();
            const auto rewind = arena.scoped_rewind();
            constexpr int rows = 16, heads = 4, dim = 128, blocks = 32;
            constexpr int first = blocks * cuda_ops::kQsaBlockTokens;
            constexpr float delta = 0x1.8p-12f;
            auto query = rand_f32({rows, heads, dim}, rng, 0.f);
            auto keys = rand_f32({blocks, dim}, rng, 0.f);
            for (int m = 0; m < rows; ++m) {
                query.data<float>()[m * heads * dim] = 1.5f + delta;
                query.data<float>()[m * heads * dim + 1] = 1.5f - delta;
            }
            keys.data<float>()[0] = keys.data<float>()[1] = 1.5f;
            keys.data<float>()[dim] = 1.5f + delta;
            keys.data<float>()[dim + 1] = 1.5f - delta;

            const auto gpu_query = ctx.upload(query, false);
            const auto gpu_keys = ctx.upload(keys, false);
            auto scalar = arena.alloc_tensor({rows, 1}, DType::I32);
            auto refined = arena.alloc_tensor({rows, 1}, DType::I32);
            auto scores = arena.alloc_tensor({rows, blocks}, DType::F32);
            auto* magnitude = static_cast<unsigned*>(arena.alloc(cuda_ops::kQsaScoreMagnitudeBytes));
            cuda_ops::qsa_indexer_topk_f32(gpu_query.ptr<float>(), gpu_keys.ptr<float>(), scalar.ptr<int32_t>(),
                rows, heads, dim, blocks, first, 1, 1.f, ctx.stream(), true, scores.ptr<float>());
            cuda_ops::qsa_indexer_topk_f32(gpu_query.ptr<float>(), gpu_keys.ptr<float>(), refined.ptr<int32_t>(),
                rows, heads, dim, blocks, first, 1, 1.f, ctx.stream(), true, scores.ptr<float>(), magnitude);
            const auto expected = ctx.download(scalar);
            const auto actual = ctx.download(refined);
            for (int m = 0; m < rows; ++m) {
                check(expected.data<int32_t>()[m] == 1, "QSA near-tie fixture lost its FP32 winner");
                check(actual.data<int32_t>()[m] == 1, "QSA Tensor Core near-tie refinement changed Top-K");
            }
        }
        // Verify BF16 MMA + partitioned 1-pass Top-K across multi-partition depths (2, 5, 16 parts = 256K).
        for (int blocks : {6000, 20000, 65536}) {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            const int rows = 64, heads = 4, dim = 128, top_k = 512;
            const int first = blocks * 4 - rows;
            HostTensor h_q = rand_f32({rows, heads, dim}, rng, 0.25f);
            HostTensor h_k = rand_f32({blocks, dim}, rng, 0.25f);
            Tensor d_q = ctx.upload(h_q, false);
            Tensor d_k = ctx.upload(h_k, false);
            Tensor d_bf16 = arena.alloc_tensor({rows, top_k}, DType::I32);
            qsa_indexer_topk_tiled(ctx, d_q.ptr<float>(), d_k.ptr<float>(), d_bf16.ptr<int32_t>(),
                                   rows, heads, dim, blocks, first, top_k, 0.088388f, true);
            HostTensor got = ctx.download(d_bf16);
            // Reference via exact FP32 warp scorer + radix Top-K on first 8 and last 8 rows.
            auto check_slice = [&](int row_off, int slice_rows) {
                auto sw = arena.scoped_rewind();
                Tensor d_ref = arena.alloc_tensor({slice_rows, top_k}, DType::I32);
                Tensor d_sc = arena.alloc_tensor({slice_rows, blocks}, DType::F32);
                cuda_ops::qsa_indexer_topk_f32(
                    d_q.ptr<float>() + static_cast<size_t>(row_off) * heads * dim, d_k.ptr<float>(),
                    d_ref.ptr<int32_t>(), slice_rows, heads, dim, blocks, first + row_off, top_k,
                    0.088388f, ctx.stream(), true, d_sc.ptr<float>());
                HostTensor ref = ctx.download(d_ref);
                int matched = 0;
                for (int r = 0; r < slice_rows; ++r) {
                    const int elig = std::min((first + row_off + r) / 4, blocks);
                    const int32_t* gr = got.data<int32_t>() + (row_off + r) * top_k;
                    const int32_t* rr = ref.data<int32_t>() + r * top_k;
                    for (int i = 0; i < top_k; ++i) {
                        check(gr[i] >= 0 && gr[i] < elig, "QSA BF16 Top-K block out of causal bounds");
                        if (i > 0) check(gr[i] > gr[i - 1], "QSA BF16 Top-K block IDs not strictly ascending");
                    }
                    int gi = 0, ri = 0;
                    while (gi < top_k && ri < top_k) {
                        if (gr[gi] == rr[ri]) { ++matched; ++gi; ++ri; }
                        else if (gr[gi] < rr[ri]) ++gi;
                        else ++ri;
                    }
                }
                const double recall = static_cast<double>(matched) / static_cast<double>(slice_rows * top_k);
                check(recall >= 0.99, "QSA BF16 Top-K recall below 99%: " + std::to_string(recall));
            };
            check_slice(0, 8);
            check_slice(rows - 8, 8);
        }
        // Verify multi-block warp scoring + radix Top-K + Split-K grouped sparse GQA at Qwen4-like dimensions.
        {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            const int M2 = 2, qh2 = 16, kvh2 = 2, hd2 = 256;
            const int ih2 = 4, id2 = 128, tk2 = 128, blks2 = 260, kvl2 = 1044, sp2 = 1040;
            HostTensor h_idxq = rand_f32({M2, ih2, id2}, rng, 0.25f);
            HostTensor h_pooled = rand_f32({blks2, id2}, rng, 0.25f);
            HostTensor h_q = rand_f32({M2, qh2, hd2}, rng, 0.2f);
            HostTensor h_K = rand_f32({kvl2, kvh2, hd2}, rng, 0.2f);
            HostTensor h_V = rand_f32({kvl2, kvh2, hd2}, rng, 0.2f);
            Tensor d_idxq = ctx.upload(h_idxq, false);
            Tensor d_pooled = ctx.upload(h_pooled, false);
            Tensor d_topk = arena.alloc_tensor({M2, tk2}, DType::I32);
            Tensor d_scores = arena.alloc_tensor({M2, blks2}, DType::F32);
            cuda_ops::qsa_indexer_topk_f32(d_idxq.ptr<float>(), d_pooled.ptr<float>(), d_topk.ptr<int32_t>(),
                                           M2, ih2, id2, blks2, sp2, tk2, 0.088388f,
                                           ctx.stream(), false, d_scores.ptr<float>());
            HostTensor got_topk = ctx.download(d_topk);
            auto ref_topk = topk_ref(h_idxq.data<float>(), h_pooled.data<float>(), M2, ih2, id2,
                                     blks2, sp2, tk2, 0.088388f);
            for (int i = 0; i < M2 * tk2; ++i) {
                check(got_topk.data<int32_t>()[i] == ref_topk[static_cast<size_t>(i)],
                      "QSA radix topk mismatch at " + std::to_string(i));
            }

            auto cache = make_cuda_kv_view(arena, DType::F16, kvl2, kvh2, hd2);
            CudaKvPool pool;
            CudaKvPool::Table table;
            pool.ensure(ctx, std::span(&cache, 1), table, 0, kvl2);
            Tensor d_K = ctx.upload(h_K, false);
            Tensor d_V = ctx.upload(h_V, false);
            Tensor d_q = ctx.upload(h_q, false);
            Tensor d_out = arena.alloc_tensor({M2, qh2, hd2}, DType::F32);
            const size_t split_floats = cuda_ops::qsa_sparse_gqa_split_floats(M2, qh2, kvh2, hd2, tk2);
            check(split_floats > 0, "Expected Split-K scratch for QSA large top_k test");
            Tensor d_split = arena.alloc_tensor({static_cast<int64_t>(split_floats)}, DType::F32);
            cuda_ops::batched_qk_norm_rope_kv_append_f32(
                nullptr, d_K.ptr<float>(), d_V.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
                kvl2, 0, kvh2, hd2, 0, 0, kvl2, 1000000.0f, 1e-6f, true,
                ctx.stream(), 0, kvh2 * hd2, kvh2 * hd2, nullptr, DType::F16, cache, false);
            cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), nullptr, nullptr, cache, d_topk.ptr<int32_t>(),
                                         d_out.ptr<float>(), M2, qh2, kvh2, hd2, tk2, sp2,
                                         1.0f / std::sqrt(static_cast<float>(hd2)), ctx.stream(),
                                         d_split.ptr<float>(), split_floats);
            ctx.synchronize();
            std::vector<double> Kd(static_cast<size_t>(kvl2) * kvh2 * hd2);
            std::vector<double> Vd(static_cast<size_t>(kvl2) * kvh2 * hd2);
            for (size_t i = 0; i < Kd.size(); ++i) {
                Kd[i] = static_cast<double>(fp16_to_fp32(fp32_to_fp16(h_K.data<float>()[i])));
                Vd[i] = static_cast<double>(fp16_to_fp32(fp32_to_fp16(h_V.data<float>()[i])));
            }
            auto gqa_expected = gqa_ref(h_q.data<float>(), Kd, Vd, got_topk.data<int32_t>(), M2, qh2, kvh2,
                                        hd2, tk2, sp2, 1.0f / std::sqrt(static_cast<float>(hd2)));
            HostTensor got_out = ctx.download(d_out);
            std::vector<float> got_vec(got_out.data<float>(),
                                       got_out.data<float>() + static_cast<size_t>(M2) * qh2 * hd2);
            expect_close(got_vec, gqa_expected, 0.0, 2e-3, "QSA Split-K paged F16 GQA");
        }
        // Verify MMA sparse GQA on paged Q8_0 at Qwen4-like prefill scale (M=64, pos>=2048, top_k=512, hd=256)
        // and HD=128 parity.
        for (int hd_case : {128, 256}) {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            const int M3 = (hd_case == 256) ? 32 : 8;
            const int qh3 = (hd_case == 256) ? 32 : 16;
            const int kvh3 = 2;
            const int tk3 = (hd_case == 256) ? 512 : 128;
            const int sp3 = (hd_case == 256) ? 2048 : 512;
            const int kvl3 = sp3 + M3;
            const int blks3 = kvl3 / kQsaBlockTokens;
            HostTensor h_q = rand_f32({M3, qh3, hd_case}, rng, 0.2f);
            HostTensor h_K = rand_f32({kvl3, kvh3, hd_case}, rng, 0.2f);
            HostTensor h_V = rand_f32({kvl3, kvh3, hd_case}, rng, 0.2f);
            HostTensor h_topk({M3, tk3}, DType::I32);
            for (int m = 0; m < M3; ++m) {
                const int elig = (sp3 + m) / kQsaBlockTokens;
                for (int k = 0; k < tk3; ++k) {
                    h_topk.data<int32_t>()[static_cast<size_t>(m) * tk3 + k] =
                        (elig > 0) ? static_cast<int32_t>((static_cast<size_t>(k) * 7 + m * 3) % std::min(elig, blks3)) : -1;
                }
            }
            auto cache = make_cuda_kv_view(arena, DType::Q8_0, kvl3, kvh3, hd_case);
            CudaKvPool pool;
            CudaKvPool::Table table;
            pool.ensure(ctx, std::span(&cache, 1), table, 0, kvl3);
            Tensor d_K = ctx.upload(h_K, false);
            Tensor d_V = ctx.upload(h_V, false);
            Tensor d_q = ctx.upload(h_q, false);
            Tensor d_topk = ctx.upload(h_topk, false);
            Tensor d_out = arena.alloc_tensor({M3, qh3, hd_case}, DType::F32);
            const size_t split_floats = cuda_ops::qsa_sparse_gqa_split_floats(M3, qh3, kvh3, hd_case, tk3);
            Tensor d_split = split_floats ? arena.alloc_tensor({static_cast<int64_t>(split_floats)}, DType::F32) : Tensor{};
            cuda_ops::batched_qk_norm_rope_kv_append_f32(
                nullptr, d_K.ptr<float>(), d_V.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
                kvl3, 0, kvh3, hd_case, 0, 0, kvl3, 1000000.0f, 1e-6f, true,
                ctx.stream(), 0, kvh3 * hd_case, kvh3 * hd_case, nullptr, DType::Q8_0, cache, false);
            cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), nullptr, nullptr, cache, d_topk.ptr<int32_t>(),
                                         d_out.ptr<float>(), M3, qh3, kvh3, hd_case, tk3, sp3,
                                         1.0f / std::sqrt(static_cast<float>(hd_case)), ctx.stream(),
                                         d_split.data ? d_split.ptr<float>() : nullptr, split_floats);
            ctx.synchronize();
            std::vector<double> Kd(static_cast<size_t>(kvl3) * kvh3 * hd_case);
            std::vector<double> Vd(static_cast<size_t>(kvl3) * kvh3 * hd_case);
            for (size_t i = 0; i < Kd.size(); ++i) {
                Kd[i] = static_cast<double>(h_K.data<float>()[i]);
                Vd[i] = static_cast<double>(h_V.data<float>()[i]);
            }
            auto gqa_expected = gqa_ref(h_q.data<float>(), Kd, Vd, h_topk.data<int32_t>(), M3, qh3, kvh3,
                                        hd_case, tk3, sp3, 1.0f / std::sqrt(static_cast<float>(hd_case)));
            HostTensor got_out = ctx.download(d_out);
            std::vector<float> got_vec(got_out.data<float>(),
                                       got_out.data<float>() + static_cast<size_t>(M3) * qh3 * hd_case);
            expect_close(got_vec, gqa_expected, 0.0, 1e-2,
                         "QSA MMA paged Q8_0 GQA hd=" + std::to_string(hd_case));
        }
        // Verify Stage 4 qsa_pool_verify_dev_f32 matches qsa_pool_index_keys_f32 bit-accurately
        // across all tail_len = 0..3 without mutating raw_tail_k.
        for (int tail_len = 0; tail_len < kQsaBlockTokens; ++tail_len) {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            constexpr int M_ver = 8;
            constexpr int idx_d = 128;
            constexpr int rot_d = 64;
            constexpr int base_blk = 1024;
            const int start_pos = base_blk * kQsaBlockTokens + tail_len;
            const int total_raw = tail_len + M_ver;
            const int new_blocks = total_raw / kQsaBlockTokens;
            HostTensor h_tail = rand_f32({kQsaBlockTokens, idx_d}, rng, 0.4f);
            HostTensor h_raw = rand_f32({M_ver, idx_d}, rng, 0.4f);
            HostTensor h_norm = rand_f32({idx_d}, rng, 0.5f);
            for (int i = 0; i < idx_d; ++i) h_norm.data<float>()[i] += 1.0f;
            HostTensor h_assembled({total_raw, idx_d}, DType::F32);
            if (tail_len > 0) {
                std::memcpy(h_assembled.data<float>(), h_tail.data<float>(),
                            static_cast<size_t>(tail_len) * idx_d * sizeof(float));
            }
            std::memcpy(h_assembled.data<float>() + static_cast<size_t>(tail_len) * idx_d,
                        h_raw.data<float>(), static_cast<size_t>(M_ver) * idx_d * sizeof(float));
            HostTensor h_pos({1}, DType::I32);
            h_pos.data<int32_t>()[0] = start_pos;

            Tensor d_tail = ctx.upload(h_tail, false);
            Tensor d_raw = ctx.upload(h_raw, false);
            Tensor d_norm = ctx.upload(h_norm, false);
            Tensor d_assembled = ctx.upload(h_assembled, false);
            Tensor d_pos = ctx.upload(h_pos, false);
            Tensor d_pooled_ref = arena.alloc_tensor({new_blocks, idx_d}, DType::F32);
            Tensor d_pooled_dev = arena.alloc_tensor({base_blk + new_blocks + 2, idx_d}, DType::F32);
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_pooled_dev.ptr(), 0, d_pooled_dev.nbytes(), ctx.stream()));

            cuda_ops::qsa_pool_index_keys_f32(
                d_assembled.ptr<float>(), d_pooled_ref.ptr<float>(), d_norm.ptr<float>(),
                new_blocks, idx_d, rot_d, 1e-6f, false, 1000000.0f, base_blk, ctx.stream());
            cuda_ops::qsa_pool_verify_dev_f32(
                d_raw.ptr<float>(), d_pooled_dev.ptr<float>(), d_tail.ptr<float>(), d_norm.ptr<float>(),
                d_pos.ptr<int32_t>(), M_ver, kQsaBlockTokens, idx_d, rot_d, 1e-6f, false, 1000000.0f, ctx.stream());
            ctx.synchronize();

            HostTensor got_ref = ctx.download(d_pooled_ref);
            HostTensor got_dev = ctx.download(d_pooled_dev.slice_dim0(base_blk, new_blocks));
            HostTensor got_tail = ctx.download(d_tail);
            std::vector<float> ref_vec(got_ref.data<float>(), got_ref.data<float>() + new_blocks * idx_d);
            std::vector<double> ref_d(ref_vec.begin(), ref_vec.end());
            std::vector<float> dev_vec(got_dev.data<float>(), got_dev.data<float>() + new_blocks * idx_d);
            expect_close(dev_vec, ref_d, 0.0, 1e-5,
                         "qsa_pool_verify_dev_f32 tail_len=" + std::to_string(tail_len));
            std::vector<float> tail_got(got_tail.data<float>(), got_tail.data<float>() + kQsaBlockTokens * idx_d);
            std::vector<double> tail_exp(h_tail.data<float>(), h_tail.data<float>() + kQsaBlockTokens * idx_d);
            expect_close(tail_got, tail_exp, 0.0, 0.0,
                         "qsa_pool_verify_dev_f32 preserves raw_tail_k");
        }
        // Verify Stage 4 qsa_dequant_kv_to_f16 (K4V4 and TQ3) matches paged qsa_sparse_gqa_f32.
        const auto check_dequant = [&](DType kv_dt, int M4, int hd4) {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            auto& arena = ctx.scratch_arena();
            constexpr int qh4 = 16, kvh4 = 2, tk4 = 64, sp4 = 320;
            const int kvl4 = sp4 + M4;
            HostTensor h_q = rand_f32({M4, qh4, hd4}, rng, 0.25f);
            HostTensor h_K = rand_f32({kvl4, kvh4, hd4}, rng, 0.25f);
            HostTensor h_V = rand_f32({kvl4, kvh4, hd4}, rng, 0.25f);
            HostTensor h_topk({M4, tk4}, DType::I32);
            for (int m = 0; m < M4; ++m) {
                const int elig = (sp4 + m) / kQsaBlockTokens;
                for (int k = 0; k < tk4; ++k) {
                    h_topk.data<int32_t>()[static_cast<size_t>(m) * tk4 + k] =
                        (k < elig) ? static_cast<int32_t>((k * 5 + m) % elig) : -1;
                }
            }
            if (hd4 == 256) {
                // Empty tile, holes and a future block; all four causal tail lengths.
                for (int i = 0; i < 8; ++i) h_topk.data<int32_t>()[i] = -1;
                h_topk.data<int32_t>()[tk4 + 9] = -1;
                h_topk.data<int32_t>()[2 * tk4 + 17] = kvl4 / 4;
            }
            auto cache = make_cuda_kv_view(arena, kv_dt, kvl4, kvh4, hd4);
            CudaKvPool pool;
            CudaKvPool::Table table;
            pool.ensure(ctx, std::span(&cache, 1), table, 0, kvl4);
            Tensor d_K = ctx.upload(h_K, false);
            Tensor d_V = ctx.upload(h_V, false);
            Tensor d_q = ctx.upload(h_q, false);
            Tensor d_topk = ctx.upload(h_topk, false);
            Tensor d_out_paged = arena.alloc_tensor({M4, qh4, hd4}, DType::F32);
            Tensor d_out_flat = arena.alloc_tensor({M4, qh4, hd4}, DType::F32);
            Tensor d_k_f16 = arena.alloc_tensor({kvl4, kvh4, hd4}, DType::F16);
            Tensor d_v_f16 = arena.alloc_tensor({kvl4, kvh4, hd4}, DType::F16);
            const size_t split_floats4 = cuda_ops::qsa_sparse_gqa_split_floats(M4, qh4, kvh4, hd4, tk4);
            Tensor d_split4 = split_floats4 ? arena.alloc_tensor({static_cast<int64_t>(split_floats4)}, DType::F32) : Tensor{};
            cuda_ops::batched_qk_norm_rope_kv_append_f32(
                nullptr, d_K.ptr<float>(), d_V.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
                kvl4, 0, kvh4, hd4, 0, 0, kvl4, 1000000.0f, 1e-6f, true,
                ctx.stream(), 0, kvh4 * hd4, kvh4 * hd4, nullptr, kv_dt, cache, false);
            cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), nullptr, nullptr, cache, d_topk.ptr<int32_t>(),
                                         d_out_paged.ptr<float>(), M4, qh4, kvh4, hd4, tk4, sp4,
                                         1.0f / std::sqrt(static_cast<float>(hd4)), ctx.stream(),
                                         d_split4.data ? d_split4.ptr<float>() : nullptr, split_floats4);
            cuda_ops::qsa_dequant_kv_to_f16(cache, d_k_f16.ptr(), d_v_f16.ptr(), kvl4, kvh4, hd4, ctx.stream());
            CudaKvView flat_f16{};
            flat_f16.dtype = DType::F16;
            cuda_ops::qsa_sparse_gqa_f32(d_q.ptr<float>(), reinterpret_cast<const float*>(d_k_f16.ptr()),
                                         reinterpret_cast<const float*>(d_v_f16.ptr()), flat_f16, d_topk.ptr<int32_t>(),
                                         d_out_flat.ptr<float>(), M4, qh4, kvh4, hd4, tk4, sp4,
                                         1.0f / std::sqrt(static_cast<float>(hd4)), ctx.stream(),
                                         d_split4.data ? d_split4.ptr<float>() : nullptr, split_floats4);
            ctx.synchronize();
            HostTensor got_paged = ctx.download(d_out_paged);
            HostTensor got_flat = ctx.download(d_out_flat);
            std::vector<double> exp_d(got_paged.data<float>(), got_paged.data<float>() + M4 * qh4 * hd4);
            std::vector<float> got_f(got_flat.data<float>(), got_flat.data<float>() + M4 * qh4 * hd4);
            expect_close(got_f, exp_d, 0.0, 3e-3,
                         std::string("qsa_dequant_kv_to_f16 ") + dtype_name(kv_dt));
            if (hd4 == 256 && (kv_dt == DType::K4V4 || kv_dt == DType::NVFP4)) {
                auto* cells = d_k_f16.ptr<uint8_t>();
                const size_t plane_bytes = static_cast<size_t>(kvl4) * kvh4 * hd4;
                check(cuda_ops::qsa_try_cells(cache, cells, cells + plane_bytes, d_q.ptr<float>(),
                    d_topk.ptr<int32_t>(), d_out_paged.ptr<float>(), M4, qh4, kvh4, hd4, tk4, sp4,
                    0.0625f, qh4 * hd4, ctx.stream()), "Packed QSA path rejected");
                const auto packed = ctx.download(d_out_paged);
                check(std::memcmp(packed.data<float>(), got_flat.data<float>(), got_f.size() * sizeof(float)) == 0,
                      "QSA transposed MMA differs from flat FP16");
                // Verify incremental cell packing produces bit-identical output to full repacking.
                int packed_cells = sp4 / 4;
                check(cuda_ops::qsa_try_cells(cache, cells, cells + plane_bytes, d_q.ptr<float>(),
                    d_topk.ptr<int32_t>(), d_out_paged.ptr<float>(), M4, qh4, kvh4, hd4, tk4, sp4,
                    0.0625f, qh4 * hd4, ctx.stream(), &packed_cells),
                    "Incremental packed QSA path rejected");
                check(packed_cells == kvl4 / 4, "Incremental packed_cells did not advance to kvl4 / 4");
                const auto got_inc = ctx.download(d_out_paged);
                check(std::memcmp(got_inc.data<float>(), got_flat.data<float>(), got_f.size() * sizeof(float)) == 0,
                      "Incremental QSA cell packing differs from full packing");
            }
        };
        check_dequant(DType::K4V4, 16, 128);
        check_dequant(DType::NVFP4, 16, 128);
        check_dequant(DType::TQ3, 16, 128);
        check_dequant(DType::K4V4, 64, 256);
        check_dequant(DType::NVFP4, 64, 256);
        check_dequant(DType::K4V4, 512, 256);
        check_dequant(DType::NVFP4, 512, 256);
    }
    // Verify BF16 HC residual primitives against FP32 reference (including Write=true residual,
    // PLE conv1d add, hc_up_mmq_q8_a both tile paths, and hc_prompt_bulk_bf16 + prepare_hc_down_panel).
    {
        std::mt19937_64 rng(4242);
        auto rewind = ctx.scratch_arena().scoped_rewind();
        auto& arena = ctx.scratch_arena();
        constexpr int M = 1024, hc = 4, H = 2048, hc_dim = hc * H;
        HostTensor h_in = rand_f32({M, H}, rng, 0.5f);
        HostTensor h_blk = rand_f32({M, H}, rng, 0.25f);
        HostTensor h_inj = rand_f32({M, hc}, rng, 0.5f);
        HostTensor h_norm = rand_f32({hc, H}, rng, 0.5f);
        for (int i = 0; i < hc * H; ++i) h_norm.data<float>()[i] += 1.0f;
        Tensor d_in = ctx.upload(h_in, false);
        Tensor d_blk = ctx.upload(h_blk, false);
        Tensor d_inj = ctx.upload(h_inj, false);
        Tensor d_norm = ctx.upload(h_norm, false);
        Tensor d_res_f32 = arena.alloc_tensor({M, hc_dim}, DType::F32);
        Tensor d_res_bf16 = arena.alloc_tensor({M, hc_dim}, DType::BF16);
        cuda_ops::gated_residual_expand_f32(d_in.ptr<float>(), d_res_f32.ptr<float>(), nullptr, M, hc, H, ctx.stream());
        cuda_ops::gated_residual_expand_bf16(d_in.ptr<float>(), d_res_bf16.ptr<uint16_t>(), nullptr, M, hc, H, ctx.stream());
        cuda_ops::hc_post_inject_f32(d_res_f32.ptr<float>(), d_blk.ptr<float>(), d_inj.ptr<float>(), M, hc, H, ctx.stream());
        cuda_ops::hc_post_inject_bf16(d_res_bf16.ptr<uint16_t>(), d_blk.ptr<float>(), d_inj.ptr<float>(), M, hc, H, ctx.stream());
        Tensor d_xn_f32 = arena.alloc_tensor({M, hc_dim}, DType::F32);
        Tensor d_xn_bf16 = arena.alloc_tensor({M, hc_dim}, DType::F32);
        cuda_ops::hc_grouped_rmsnorm_f32(d_res_f32.ptr<float>(), d_norm.ptr<float>(), d_xn_f32.ptr<float>(), M, hc, H, 1e-6f, ctx.stream());
        cuda_ops::hc_grouped_rmsnorm_bf16_to_f32(d_res_bf16.ptr<uint16_t>(), d_norm.ptr<float>(), d_xn_bf16.ptr<float>(), M, hc, H, 1e-6f, ctx.stream());
        // PLE dilated conv1d add check
        constexpr int K = 4, dil = 1;
        HostTensor h_cw = rand_f32({hc_dim, K}, rng, 0.3f);
        HostTensor h_st = rand_f32({(K - 1) * dil, hc_dim}, rng, 0.2f);
        HostTensor h_gt = rand_f32({M, hc_dim}, rng, 0.2f);
        Tensor d_cw = ctx.upload(h_cw, false);
        Tensor d_st1 = ctx.upload(h_st, false);
        Tensor d_st2 = ctx.upload(h_st, false);
        Tensor d_gt = ctx.upload(h_gt, false);
        cuda_ops::ple_dilated_conv1d_silu_add_f32(d_xn_f32.ptr<float>(), d_cw.ptr<float>(), d_st1.ptr<float>(),
                                                  d_gt.ptr<float>(), d_res_f32.ptr<float>(), M, hc_dim, K, dil, true, ctx.stream());
        cuda_ops::ple_dilated_conv1d_silu_add_bf16(d_xn_f32.ptr<float>(), d_cw.ptr<float>(), d_st2.ptr<float>(),
                                                   d_gt.ptr<float>(), d_res_bf16.ptr<uint16_t>(), M, hc_dim, K, dil, true, ctx.stream());
        // hc_norm_pack_q8_1 (Write=true) check on updated residual + inverse_rms + hc_up_mmq_q8_a
        Tensor d_inv_f32 = arena.alloc_tensor({M, hc}, DType::F32);
        Tensor d_inv_bf16 = arena.alloc_tensor({M, hc}, DType::F32);
        void* q8_f32 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, hc_dim));
        void* q8_bf16 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, hc_dim));
        cuda_ops::hc_norm_pack_q8_1(d_res_f32.ptr<float>(), d_norm.ptr<float>(), d_blk.ptr<float>(), d_inj.ptr<float>(),
                                    d_inv_f32.ptr<float>(), q8_f32, M, hc, H, 1e-6f, ctx.stream());
        cuda_ops::hc_norm_pack_q8_1_bf16(d_res_bf16.ptr<uint16_t>(), d_norm.ptr<float>(), d_blk.ptr<float>(), d_inj.ptr<float>(),
                                         d_inv_bf16.ptr<float>(), q8_bf16, M, hc, H, 1e-6f, ctx.stream());
        Tensor d_conv_f32 = arena.alloc_tensor({M, hc_dim}, DType::F32);
        cuda_ops::bf16_to_f32_rows(d_res_bf16.ptr<uint16_t>(), d_conv_f32.ptr<float>(), static_cast<int64_t>(M) * hc_dim, ctx.stream());
        ctx.synchronize();
        HostTensor got_res = ctx.download(d_conv_f32);
        HostTensor ref_res = ctx.download(d_res_f32);
        HostTensor got_xn = ctx.download(d_xn_bf16);
        HostTensor ref_xn = ctx.download(d_xn_f32);
        HostTensor got_inv = ctx.download(d_inv_bf16);
        HostTensor ref_inv = ctx.download(d_inv_f32);
        // Check a 4096-element slice + full residual write correctness (catches any lane swap!)
        std::vector<double> rr(ref_res.data<float>(), ref_res.data<float>() + 64 * hc_dim);
        std::vector<float> gr(got_res.data<float>(), got_res.data<float>() + 64 * hc_dim);
        expect_close(gr, rr, 3e-2, 3e-2, "hc_norm_pack_q8_1_bf16 write residual");
        std::vector<double> rx(ref_xn.data<float>(), ref_xn.data<float>() + 64 * hc_dim);
        std::vector<float> gx(got_xn.data<float>(), got_xn.data<float>() + 64 * hc_dim);
        expect_close(gx, rx, 2e-2, 2e-2, "hc_grouped_rmsnorm_bf16_to_f32");
        std::vector<double> ri(ref_inv.data<float>(), ref_inv.data<float>() + M * hc);
        std::vector<float> gi(got_inv.data<float>(), got_inv.data<float>() + M * hc);
        expect_close(gi, ri, 1e-2, 1e-2, "hc_norm_pack_q8_1_bf16 inverse_rms");
#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
        if (ctx.info().sm_major == 12) {
            // Test hc_prompt_bulk_bf16 + prepare_hc_down_panel against hc_prompt_bulk FP32 at M=1024, H=2048.
            HostTensor h_down({260, hc_dim}, DType::Q8_A);
            HostTensor h_up({hc_dim, 256}, DType::Q8_A);
            std::uniform_int_distribution<int> qdist(-40, 40);
            auto fill_q8a = [&](HostTensor& ht) {
                auto* blks = reinterpret_cast<BlockQ8_A*>(ht.storage.data());
                const size_t nb = ht.storage.size() / sizeof(BlockQ8_A);
                for (size_t i = 0; i < nb; ++i) {
                    for (int g = 0; g < 8; ++g) blks[i].d[g] = fp32_to_fp16(0.01f);
                    for (int j = 0; j < 256; ++j) blks[i].qs[j] = static_cast<int8_t>(qdist(rng));
                }
            };
            fill_q8a(h_down);
            fill_q8a(h_up);
            Tensor d_down = ctx.upload(h_down, false);
            Tensor d_up = ctx.upload(h_up, false);
            Tensor d_mix_f32 = arena.alloc_tensor({M, H}, DType::F32);
            Tensor d_mix_bf16 = arena.alloc_tensor({M, H}, DType::F32);
            Tensor d_inj_f32 = arena.alloc_tensor({M, hc}, DType::F32);
            Tensor d_inj_bf16 = arena.alloc_tensor({M, hc}, DType::F32);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_inj_f32.ptr(), d_inj.ptr(), d_inj.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_inj_bf16.ptr(), d_inj.ptr(), d_inj.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
            Tensor d_raw = arena.alloc_tensor({M, 260}, DType::F32);
            void* d_low = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, 256));
            void* d_ws = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, hc_dim));
            void* d_panel = arena.alloc(cuda_ops::hc_down_panel_bytes());
            cuda_ops::prepare_hc_down_panel(d_down.ptr(), d_panel, ctx.stream());
            cuda_ops::hc_prompt_bulk(d_res_f32.ptr<float>(), d_norm.ptr<float>(), d_blk.ptr<float>(),
                                     d_down.ptr(), d_up.ptr(), d_mix_f32.ptr<float>(), d_inj_f32.ptr<float>(),
                                     1e-6f, d_inv_f32.ptr<float>(), d_raw.ptr<float>(), d_low, d_ws, ctx.stream(), nullptr);
            cuda_ops::hc_prompt_bulk_bf16(d_res_bf16.ptr<uint16_t>(), d_norm.ptr<float>(), d_blk.ptr<float>(),
                                          d_down.ptr(), d_up.ptr(), d_mix_bf16.ptr<float>(), d_inj_bf16.ptr<float>(),
                                          1e-6f, d_inv_bf16.ptr<float>(), d_raw.ptr<float>(), d_low, d_ws, ctx.stream(), d_panel);
            cuda_ops::bf16_to_f32_rows(d_res_bf16.ptr<uint16_t>(), d_conv_f32.ptr<float>(), static_cast<int64_t>(M) * hc_dim, ctx.stream());
            ctx.synchronize();
            HostTensor got_mix = ctx.download(d_mix_bf16);
            HostTensor ref_mix = ctx.download(d_mix_f32);
            HostTensor got_inj2 = ctx.download(d_inj_bf16);
            HostTensor ref_inj2 = ctx.download(d_inj_f32);
            HostTensor got_res2 = ctx.download(d_conv_f32);
            HostTensor ref_res2 = ctx.download(d_res_f32);
            std::vector<double> rm(ref_mix.data<float>(), ref_mix.data<float>() + 64 * H);
            std::vector<float> gm(got_mix.data<float>(), got_mix.data<float>() + 64 * H);
            expect_close(gm, rm, 3e-2, 3e-2, "hc_prompt_bulk_bf16 mixed");
            std::vector<double> rj(ref_inj2.data<float>(), ref_inj2.data<float>() + M * hc);
            std::vector<float> gj(got_inj2.data<float>(), got_inj2.data<float>() + M * hc);
            expect_close(gj, rj, 3e-2, 3e-2, "hc_prompt_bulk_bf16 inject");
            std::vector<double> rr2(ref_res2.data<float>(), ref_res2.data<float>() + 64 * hc_dim);
            std::vector<float> gr2(got_res2.data<float>(), got_res2.data<float>() + 64 * hc_dim);
            expect_close(gr2, rr2, 4e-2, 4e-2, "hc_prompt_bulk_bf16 write residual");
        }
#endif
    }
    // ---------------------------------------------------------------------
    // Deliverable 3: qsa_verify_dense_f32 device kv_len_dev & CUDA Graph replay
    // ---------------------------------------------------------------------
    {
        constexpr int q_heads = 16, kv_heads = 2, head_dim = 256;
        constexpr int q_dim = q_heads * head_dim;
        constexpr int kv_dim = kv_heads * head_dim;
        constexpr int q_stride = q_dim + 2 * kv_dim;
        constexpr int max_rows = cuda_ops::kQsaVerifyMaxRows;
        constexpr int max_seq = 128;
        constexpr int cap = 64;
        constexpr int max_splits = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const auto sample_input = [](int rows, int cols, uint32_t seed) {
            HostTensor data({rows, cols}, DType::F32);
            for (int i = 0; i < rows * cols; ++i) {
                seed = 1664525u * seed + 1013904223u;
                data.data<float>()[i] = static_cast<float>(static_cast<int>(seed >> 16) - 32768) / 65536.0f;
            }
            return data;
        };
        const auto check_match = [&](const HostTensor& got_t, const HostTensor& ref_t, int count, const std::string& label) {
            const float* g = got_t.data<float>();
            const float* r = ref_t.data<float>();
            double max_err = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
            for (int i = 0; i < count; ++i) {
                check(std::isfinite(g[i]) && std::isfinite(r[i]), label + ": non-finite output");
                const double diff = std::abs(static_cast<double>(g[i]) - static_cast<double>(r[i]));
                if (diff > max_err) max_err = diff;
                dot += static_cast<double>(g[i]) * static_cast<double>(r[i]);
                ng += static_cast<double>(g[i]) * static_cast<double>(g[i]);
                nr += static_cast<double>(r[i]) * static_cast<double>(r[i]);
            }
            check(nr > 0.0 && ng > 0.0, label + ": zero norm output");
            const double cosine = dot / (std::sqrt(ng) * std::sqrt(nr));
            check(max_err < 1e-6 && cosine > 1.0 - 1e-6,
                  label + ": max_err=" + std::to_string(max_err) + " cosine=" + std::to_string(cosine));
        };

        for (const DType kv_dtype : {DType::K4V4, DType::F16}) {
            auto& arena = ctx.scratch_arena();
            auto rewind = arena.scoped_rewind();
            const std::string dt_tag = (kv_dtype == DType::K4V4) ? "K4V4" : "F16";
            const auto d_q = ctx.upload(sample_input(max_rows, q_stride, 421), false);
            const auto d_k = ctx.upload(sample_input(max_seq, kv_dim, 619), false);
            const auto d_v = ctx.upload(sample_input(max_seq, kv_dim, 887), false);
            auto kv = make_cuda_kv_view(arena, kv_dtype, max_seq, kv_heads, head_dim);
            CudaKvPool kv_pool;
            CudaKvPool::Table pages;
            kv_pool.ensure(ctx, std::span(&kv, 1), pages, 0, max_seq);
            cuda_ops::batched_qk_norm_rope_kv_append_f32(
                nullptr, d_k.ptr<float>(), d_v.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
                max_seq, 0, kv_heads, head_dim, 0, 0, max_seq, 1000000.0f, 1e-6f, true, ctx.stream(),
                0, kv_dim, kv_dim, nullptr, kv_dtype, kv, false);

            auto kv_len_dev = arena.alloc_tensor({max_rows}, DType::I32);
            auto out_ref16 = arena.alloc_tensor({max_rows, q_dim}, DType::F32);
            auto out_ref40 = arena.alloc_tensor({max_rows, q_dim}, DType::F32);
            auto out_dev = arena.alloc_tensor({max_rows, q_dim}, DType::F32);
            auto out_graph = arena.alloc_tensor({max_rows, q_dim}, DType::F32);

            for (const int M : {2, 4, 8}) {
                const int elems = M * q_dim;
                const std::string tag = "qsa_verify_dense_f32 " + dt_tag + " M=" + std::to_string(M);
                auto set_kv_lens = [&](int start_pos) {
                    int lens[max_rows]{};
                    for (int i = 0; i < M; ++i) lens[i] = start_pos + i + 1;
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                        kv_len_dev.ptr<int>(), lens, static_cast<size_t>(M) * sizeof(int),
                        cudaMemcpyHostToDevice, ctx.stream()));
                };

                // Eager host-length references at start_pos=16 and start_pos=40
                cuda_ops::qsa_verify_dense_f32(ctx, d_q.ptr<float>(), q_stride, kv, out_ref16.ptr<float>(),
                                               M, q_heads, kv_heads, head_dim, 16, cap, max_seq, scale, max_splits, nullptr);
                cuda_ops::qsa_verify_dense_f32(ctx, d_q.ptr<float>(), q_stride, kv, out_ref40.ptr<float>(),
                                               M, q_heads, kv_heads, head_dim, 40, cap, max_seq, scale, max_splits, nullptr);
                const auto h_ref16 = ctx.download(out_ref16.slice_dim0(0, M));
                const auto h_ref40 = ctx.download(out_ref40.slice_dim0(0, M));

                // 1. Eager kv_len_dev vs host path
                for (const int sp : {16, 40}) {
                    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out_dev.ptr(), 0, static_cast<size_t>(elems) * sizeof(float), ctx.stream()));
                    set_kv_lens(sp);
                    cuda_ops::qsa_verify_dense_f32(ctx, d_q.ptr<float>(), q_stride, kv, out_dev.ptr<float>(),
                                                   M, q_heads, kv_heads, head_dim, sp, cap, max_seq, scale, max_splits,
                                                   kv_len_dev.ptr<int>());
                    const auto h_dev = ctx.download(out_dev.slice_dim0(0, M));
                    check_match(h_dev, sp == 16 ? h_ref16 : h_ref40, elems, tag + " eager sp=" + std::to_string(sp));
                }

                // 2. Capture once at start_pos=16, replay at start_pos=16 and after updating kv_len_dev to start_pos=40
                CudaGraphExec graph;
                set_kv_lens(16);
                ctx.synchronize();
                graph.capture(ctx.stream(), [&] {
                    cuda_ops::qsa_verify_dense_f32(ctx, d_q.ptr<float>(), q_stride, kv, out_graph.ptr<float>(),
                                                   M, q_heads, kv_heads, head_dim, 16, cap, max_seq, scale, max_splits,
                                                   kv_len_dev.ptr<int>());
                });

                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out_graph.ptr(), 0, static_cast<size_t>(elems) * sizeof(float), ctx.stream()));
                graph.launch(ctx.stream());
                const auto h_g16 = ctx.download(out_graph.slice_dim0(0, M));
                check_match(h_g16, h_ref16, elems, tag + " graph sp=16");

                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out_graph.ptr(), 0, static_cast<size_t>(elems) * sizeof(float), ctx.stream()));
                set_kv_lens(40);
                graph.launch(ctx.stream());
                const auto h_g40 = ctx.download(out_graph.slice_dim0(0, M));
                check_match(h_g40, h_ref40, elems, tag + " graph replay sp=40");
                check(std::memcmp(h_g40.data<float>(), h_ref16.data<float>(),
                                  static_cast<size_t>(elems) * sizeof(float)) != 0,
                      tag + " graph replay ignored updated kv_len_dev");
            }
        }
    }
    std::cout << "  [PASS] qsa_verify_dense_f32 kv_len_dev & CUDA Graph replay (M=2,4,8; K4V4,F16)\n";
    std::cout << "  [PASS] QSA pooling + shared indexer Top-K + sparse GQA (contiguous F32 and paged F16)\n";
    std::cout << "Qwen4Exp ops differential tests passed.\n";
}

}  // namespace fusionrt::test
#endif
