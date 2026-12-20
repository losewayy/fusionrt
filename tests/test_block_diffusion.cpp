#include "test_support.h"
#include <bit>
#include "../src/core/block_diffusion.h"
#include "../src/core/batch_sampling.h"
#include "../src/core/cpu_moe.h"
#include "../src/models/clover_loader.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/sequence/block_diffusion.h"
#endif

namespace fusionrt::test {
namespace {

using Weights = std::vector<std::pair<std::string, HostTensor>>;

struct FixtureDir {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("fusionrt-clover-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FixtureDir() {
        if (!std::filesystem::create_directory(path)) throw std::runtime_error("Clover test directory already exists");
    }
    ~FixtureDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const char* name) const {
        const auto utf8 = (path / name).u8string();
        return {utf8.begin(), utf8.end()};
    }
};

HostTensor filled(std::initializer_list<int64_t> shape, float value = 0.0f) {
    auto t = HostTensor::create(shape, DType::F32);
    std::fill_n(t.data<float>(), t.desc.numel(), value);
    return t;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void write_clover_fixture(const FixtureDir& dir, bool inline_preview) {
    constexpr int H = 32, vocab = 8, E = 2, K = 2, intermediate = 32;
    constexpr int nk = 2, nv = 4, dk = 2, dv = 3, v = nv * dv, conv = 2 * nk * dk + v;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("clover_moe")},
        {"clover_moe.block_count", uint32_t{2}}, {"clover_moe.context_length", uint32_t{32}},
        {"clover_moe.embedding_length", uint32_t{H}}, {"clover_moe.feed_forward_length", uint32_t{intermediate}},
        {"clover_moe.attention.head_count", uint32_t{2}}, {"clover_moe.attention.head_count_kv", uint32_t{1}},
        {"clover_moe.attention.key_length", uint32_t{16}}, {"clover_moe.attention.value_length", uint32_t{16}},
        {"clover_moe.expert_count", uint32_t{E}}, {"clover_moe.expert_used_count", uint32_t{K}},
        {"clover_moe.ssm.group_count", uint32_t{nk}}, {"clover_moe.ssm.state_size", uint32_t{dk}},
        {"clover_moe.ssm.time_step_rank", uint32_t{nv}}, {"clover_moe.ssm.inner_size", uint32_t{v}},
        {"clover_moe.block_size", uint32_t{4}}, {"clover_moe.denoising_threshold", 1.0f},
        {"clover_moe.moe_block_coreset_enabled", true}, {"clover_moe.moe_block_coreset_top_p", 0.5f},
        {"clover_moe.ssm_a_format", std::string(inline_preview ? "a_log" : "negative_exp")},
        {"tokenizer.ggml.mask_token_id", uint32_t{7}}, {"tokenizer.ggml.eos_token_id", uint32_t{6}}};
    Weights weights{{"token_embd.weight", filled({vocab, H}, 1.f)},
                    {"output_norm.weight", filled({H}, 1.f)}, {"output.weight", filled({vocab, H})}};
    std::fill_n(weights.back().second.data<float>() + 2 * H, H, 2.0f);
    // Runner-up trails token 2 by about one logit after the output norm.
    std::fill_n(weights.back().second.data<float>() + 3 * H, H, 1.97f);
    for (int i = 0; i < 2; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        auto add = [&](const char* name, std::initializer_list<int64_t> shape, float value = 0.f) {
            weights.emplace_back(p + name, filled(shape, value));
        };
        add("attn_norm.weight", {H}, 1.f);
        add("post_attention_norm.weight", {H}, 1.f);
        add("ffn_gate_inp.weight", {E, H});
        add("ffn_gate_up_exps.weight", {E, 2 * intermediate, H});
        add("ffn_down_exps.weight", {E, H, intermediate});
        add("ffn_gate_inp_shexp.weight", {H});
        add("ffn_gate_shexp.weight", {intermediate, H});
        add("ffn_up_shexp.weight", {intermediate, H});
        add("ffn_down_shexp.weight", {H, intermediate});
        if (i == 0) {
            add("attn_q.weight", {2 * H, H});
            add("attn_k.weight", {16, H});
            add("attn_v.weight", {16, H});
            add("attn_output.weight", {H, H});
        } else {
            add("attn_qkv.weight", {conv, H});
            add("attn_gate.weight", {v, H});
            add("ssm_alpha.weight", {nv, H});
            add("ssm_beta.weight", {nv, H});
            add("ssm_conv1d.weight", {conv, 4});
            add("ssm_a", {nv}, inline_preview ? -0.25f : -std::exp(-0.25f));
            add("ssm_dt.bias", {nv});
            add("ssm_norm.weight", {dv}, 1.f);
            add("ssm_out.weight", {H, v});
        }
    }

    auto conv_value = [](int channel, int tap) { return (3 * channel + tap) * 0.015625f; };
    auto scalar_value = [](int head, int scalar) { return (head + scalar * 4) * 0.125f; };
    const std::array<int, 4> from_hf_for_tiled{0, 2, 1, 3};
    const std::array<const char*, 3> gguf_scalars{"ssm_bd_logit_scale.weight", "ssm_bd_history.bias", "ssm_bd_history.weight"};
    const std::array<const char*, 3> hf_scalars{"bd_softmax_logit_scale", "bd_softmax_history_bias", "bd_softmax_history_c"};
    if (inline_preview) {
        auto right = filled({conv, 3});
        for (int c = 0; c < conv; ++c) {
            const int qk = 2 * nk * dk;
            const int hf = c < qk ? c : qk + from_hf_for_tiled[(c - qk) / dv] * dv + (c - qk) % dv;
            for (int t = 0; t < 3; ++t) right.data<float>()[c * 3 + t] = conv_value(hf, t);
        }
        weights.emplace_back("blk.1.ssm_conv1d.weight_right", std::move(right));
        for (int j = 0; j < 3; ++j) {
            auto scalar = filled({nv});
            for (int h = 0; h < nv; ++h) scalar.data<float>()[h] = scalar_value(from_hf_for_tiled[h], j);
            weights.emplace_back("blk.1." + std::string(gguf_scalars[j]), std::move(scalar));
        }
    } else {
        auto right = HostTensor::create({conv, 1, 3}, DType::BF16);
        for (int c = 0; c < conv; ++c)
            for (int t = 0; t < 3; ++t) right.data<uint16_t>()[c * 3 + t] = static_cast<uint16_t>(std::bit_cast<uint32_t>(conv_value(c, t)) >> 16);
        const std::string p = "model.layers.1.linear_attn.";
        std::string error;
        if (!SafetensorsFile::write(dir.file("bd_gdn_conv_right_weight.safetensors"), {},
                {{p + "conv_right_weight", std::move(right)}}, &error))
            throw std::runtime_error(error);
        Weights scalars;
        for (int j = 0; j < 3; ++j) {
            auto scalar = HostTensor::create({nv}, DType::BF16);
            for (int h = 0; h < nv; ++h) scalar.data<uint16_t>()[h] = static_cast<uint16_t>(std::bit_cast<uint32_t>(scalar_value(h, j)) >> 16);
            scalars.emplace_back(p + hf_scalars[j], std::move(scalar));
        }
        if (!SafetensorsFile::write(dir.file("bd_gdn_softmax_scalars.safetensors"), {}, scalars, &error))
            throw std::runtime_error(error);
    }
    std::string error;
    if (!GgufFile::write_v3(dir.file(inline_preview ? "inline.gguf" : "split.gguf"), meta, weights, &error))
        throw std::runtime_error(error);
}

}  // namespace

void test_block_diffusion_cpu() {
    constexpr int mask = 7;
    std::array<int32_t, 4> block{mask, 4, mask, mask};
    const std::array<DiffusionCandidate, 4> first{{{1, .95f}, {}, {2, .97f}, {3, .98f}}};
    const auto initial = transfer_diffusion_candidates(block, mask, first, .95f);
    require(block == std::array<int32_t, 4>{mask, 4, 2, 3} && initial.confident == 2 && !initial.fallback,
            "Diffusion transfers strictly above threshold and keeps filled slots");
    block = {mask, 4, mask, 3};
    const std::array<DiffusionCandidate, 4> tie{{{1, .95f}, {}, {2, .95f}, {}}};
    const auto fallback = transfer_diffusion_candidates(block, mask, tie, .95f);
    require(block == std::array<int32_t, 4>{1, 4, mask, 3} && fallback.fallback && fallback.confident == 0,
            "Diffusion fallback resolves the earliest maximum-confidence slot");
    const std::array<float, 3> logits{0.f, 0.f, -std::numeric_limits<float>::infinity()};
    require(diffusion_candidate_probability(logits, 0, 0.f) == .5f, "Diffusion confidence is unfiltered");

    {
        CpuWorkers workers(2);
        const float masked = -std::numeric_limits<float>::infinity();
        const float one[]{masked, 1.f, masked}, many[]{3.f, 1.f, 3.f};
        const float* rows[]{many, one, logits.data(), many, one};
        for (int k : {0, 1, 2}) {
            SamplingParams params;
            params.temperature = .8f;
            params.top_k = k;
            std::mt19937_64 serial(42), parallel(42);
            for (int round = 0; round < 8; ++round) {
                const auto got = sample_independent_rows(workers, rows, 3, params, parallel);
                for (size_t i = 0; i < got.size(); ++i)
                    require(got[i] == Sampler::sample(rows[i], 3, {}, params, serial), "Parallel sampling changed token ID");
                require(serial == parallel, "Parallel sampling changed RNG consumption");
            }
        }
    }

    const FixtureDir dir;
    write_clover_fixture(dir, true);
    write_clover_fixture(dir, false);
    model_io::LoadedModelRaw from_gguf, from_sidecars;
    std::string error;
    if (!model_io::parse_gguf_model_raw(dir.file("inline.gguf"), 0, from_gguf, &error) ||
        !model_io::parse_gguf_model_raw(dir.file("split.gguf"), 0, from_sidecars, &error))
        throw std::runtime_error(error);
    const auto& a = from_gguf.layers.at(1).preview;
    const auto& b = from_sidecars.layers.at(1).preview;
    const auto equal = [](const HostTensor& x, const HostTensor& y) {
        return x.desc.shape == y.desc.shape && std::ranges::equal(x.bytes(), y.bytes());
    };
    require(equal(a.right_conv, b.right_conv) && equal(a.logit_scale, b.logit_scale) &&
            equal(a.history_bias, b.history_bias) && equal(a.history_length, b.history_length),
            "Clover companions and inline tensors agree in tiled V layout");
    require(from_gguf.cfg.block_diffusion.mask_token == mask && from_sidecars.cfg.block_diffusion.block_size == 4,
            "Clover preview configuration from GGUF metadata");
    require(std::abs(from_sidecars.layers[1].A_log.data<float>()[0] + .25f) < 1e-6f &&
            from_gguf.layers[1].A_log.data<float>()[0] == -.25f, "Clover decay follows converter semantics");
    std::filesystem::remove(dir.path / "bd_gdn_softmax_scalars.safetensors");
    model_io::LoadedModelRaw invalid;
    require(!model_io::parse_gguf_model_raw(dir.file("split.gguf"), 0, invalid, &error) &&
            error.find("bd_gdn_softmax_scalars.safetensors") != std::string::npos,
            "Clover rejects an incomplete companion set");
    std::cout << "  [PASS] Clover weights and low-confidence block transfers\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

void test_block_attention(CudaContext& ctx) {
    constexpr int prefix = kKvPageTokens - 1, rows = 4, total = prefix + rows + 1, hd = 64;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    auto dq = ctx.upload(filled({rows, hd}), false);
    auto dk = ctx.upload(filled({total, hd}), false);
    auto values = filled({total, hd});
    for (int i = 0; i < total; ++i)
        std::fill_n(values.data<float>() + i * hd, hd, i == total - 1 ? 10000.f : float(i));
    auto dv = ctx.upload(values, false);
    constexpr auto dtype = DType::F16;
    auto cache = make_cuda_kv_view(arena, dtype, total, 1, hd);
    CudaKvPool pool;
    CudaKvPool::Table table;
    pool.ensure(ctx, std::span(&cache, 1), table, 0, total);
    cuda_ops::batched_qk_norm_rope_kv_append_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, total, 0, 1, hd, 0, 0, total, 10000.f, 1e-6f, true,
        ctx.stream(), hd, hd, hd, nullptr, dtype, cache);
    const auto out = arena.alloc_tensor({rows, hd}, DType::F32);
    for (const bool causal : {false, true}) {
        cuda_ops::gqa_prefill_causal_f32(dq.ptr<float>(), nullptr, nullptr, out.ptr<float>(), rows,
            1, 1, hd, prefix, total, 1.f, ctx.stream(), hd, dtype, cache, 0, causal);
        auto actual = ctx.download(out);
        for (int i = 0; i < rows; ++i) {
            const auto expected = (prefix + (causal ? i : rows - 1)) * .5f;
            for (int c = 0; c < hd; ++c)
                require(std::abs(actual.data<float>()[i * hd + c] - expected) < 1e-4f,
                        "Paged GQA visibility must end at the block boundary (or causal query)");
        }
    }
}

void test_block_gdn(CudaContext& ctx) {
    constexpr int rows = 4, nk = 2, nv = 4, dk = 2, dv = 3, qk = nk * dk, width = 2 * qk + nv * dv;
    constexpr int q_stride = width + 7, z_stride = nv * dv + 2;
    constexpr double eps = 1e-6;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    std::mt19937_64 rng(415);
    auto qkv = rand_f32({rows + 1, q_stride}, rng);
    const auto z = rand_f32({rows, z_stride}, rng);
    const auto left = rand_f32({width, 4}, rng);
    const auto right = rand_f32({width, 3}, rng);
    const auto norm = rand_f32({dv}, rng, 1.f);
    const auto bias = rand_f32({width}, rng);
    const auto ssm = rand_f32({nv, dk, dv}, rng);
    const auto scale = rand_f32({nv}, rng, 3.f);
    const auto history_bias = rand_f32({nv}, rng);
    const auto history_c = rand_f32({nv}, rng);
    auto tail = rand_f32({width, 3}, rng);
    const auto dqkv = ctx.upload(qkv, false), dz = ctx.upload(z, false), dl = ctx.upload(left, false);
    const auto dr = ctx.upload(right, false), dn = ctx.upload(norm, false), db = ctx.upload(bias, false);
    const auto ds = ctx.upload(ssm, false), dscl = ctx.upload(scale, false);
    const auto dhb = ctx.upload(history_bias, false), dhc = ctx.upload(history_c, false);
    const auto dc = arena.alloc_tensor({rows, width}, DType::F32);
    const auto dy = arena.alloc_tensor({rows, nv, dv}, DType::F32);
    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };

    for (const int prefix : {2, 0}) {
        for (int c = 0; c < width; ++c)
            std::fill_n(tail.data<float>() + c * 3, 3 - prefix, 0.f);
        const auto dt = ctx.upload(tail, false);
        cuda_ops::gdn_preview_f32(dqkv.ptr<float>(), q_stride, dz.ptr<float>(), z_stride, dl.ptr<float>(),
            db.ptr<float>(), dr.ptr<float>(), dn.ptr<float>(), dt.ptr<float>(), ds.ptr<float>(), dscl.ptr<float>(),
            dhb.ptr<float>(), dhc.ptr<float>(), dc.ptr<float>(), dy.ptr<float>(), rows, prefix,
            nk, nv, dk, dv, static_cast<float>(eps), true, ctx.stream());

        std::array<std::array<double, width>, rows> conv{};
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < width; ++c) {
                double x = bias.data<float>()[c];
                for (int delta = -3; delta <= 3; ++delta) {
                    const int j = r + delta;
                    if (j >= rows || j < -prefix) continue;
                    const auto sample = j < 0 ? tail.data<float>()[c * 3 + j + 3] : qkv.data<float>()[j * q_stride + c];
                    const auto tap = delta <= 0 ? left.data<float>()[c * 4 + delta + 3] : right.data<float>()[c * 3 + delta - 1];
                    x += static_cast<double>(sample) * tap;
                }
                conv[r][c] = silu(x);
            }
            for (int h = 0; h < 2 * nk; ++h) {
                const double x = conv[r][h * dk], y = conv[r][h * dk + 1];
                const double denom = std::sqrt(x * x + y * y + eps);
                conv[r][h * dk] /= denom;
                conv[r][h * dk + 1] /= denom;
            }
        }
        std::vector<double> expected;
        for (int i = 0; i < rows; ++i) for (int h = 0; h < nv; ++h) {
            const int kh = h % nk;
            const auto* query = conv[i].data() + kh * dk;
            std::array<double, rows> p{};
            const double hist = std::exp(history_bias.data<float>()[h] +
                history_c.data<float>()[h] * std::log(rows / 32.0));
            double normalizer = hist;
            for (int j = 0; j < rows; ++j) {
                const auto* key = conv[j].data() + qk + kh * dk;
                p[j] = std::exp(scale.data<float>()[h] * std::inner_product(query, query + dk, key, 0.0));
                normalizer += p[j];
            }
            std::array<double, dv> y{};
            for (int c = 0; c < dv; ++c) {
                if (prefix) {
                    const auto* state = ssm.data<float>() + h * dk * dv;
                    y[c] = hist * (query[0] * state[c] + query[1] * state[dv + c]) / std::sqrt(double(dk));
                }
                for (int j = 0; j < rows; ++j) y[c] += p[j] * conv[j][2 * qk + h * dv + c];
                y[c] /= normalizer;
            }
            const double rms = std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.0) / dv + eps);
            for (int c = 0; c < dv; ++c)
                expected.push_back(y[c] / rms * norm.data<float>()[c] * silu(z.data<float>()[i * z_stride + h * dv + c]));
        }
        const auto got = ctx.download(dy);
        expect_close({got.data<float>(), got.data<float>() + expected.size()}, expected, 3e-6, 4e-6,
                     "BD-GDN right convolution, joint softmax, and history layout");
        require(std::ranges::equal(ctx.download(dt).bytes(), tail.bytes()) &&
                std::ranges::equal(ctx.download(ds).bytes(), ssm.bytes()), "Diffusion preview must not mutate GDN state");
    }
}

void test_block_coreset(CudaContext& ctx) {
    constexpr int rows = 2, experts = 4, top_k = 2;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    // For tied rows, the original top two are 0 and 1. With p=0.5, only 0 survives.
    auto logits = ctx.upload(filled({rows, experts}), false);
    auto weights = arena.alloc_tensor({rows, top_k}, DType::F32);
    auto indices = arena.alloc_tensor({rows, top_k}, DType::I32);
    auto route = [&](bool normalize) {
        cuda_ops::moe_topk_router_f32(logits.ptr<float>(), indices.ptr<int32_t>(), weights.ptr<float>(),
            experts, top_k, normalize, ctx.stream(), nullptr, false, 1.0f, 1, 1, rows);
    };
    route(false);
    cuda_ops::moe_coreset_mask_f32(logits.ptr<float>(), indices.ptr<int32_t>(), weights.ptr<float>(),
        rows, experts, top_k, .5f, ctx.stream());
    route(true);
    cuda_ops::moe_skip_zero_routes(indices.ptr<int32_t>(), weights.ptr<float>(), rows * top_k, ctx.stream());
    const auto ids = ctx.download(indices), probs = ctx.download(weights);
    for (int r = 0; r < rows; ++r)
        require(ids.data<int32_t>()[2 * r] == 0 && ids.data<int32_t>()[2 * r + 1] == -1 &&
                probs.data<float>()[2 * r] == 1.f && probs.data<float>()[2 * r + 1] == 0.f,
                "Coreset ties use expert ID and routes outside the nucleus carry no weight");
}

}  // namespace

void test_block_diffusion_cuda(CudaContext& ctx) {
    test_block_attention(ctx);
    test_block_gdn(ctx);
    test_block_coreset(ctx);
    FixtureDir dir;
    write_clover_fixture(dir, true);
    FusionModel model(HybridModelConfig{});
    std::string error;
    if (!model.load_gguf(ctx, dir.file("inline.gguf"), &error, 32, true))
        throw std::runtime_error(error);
    const std::vector<int32_t> prompt{1, 2, 3};
    const auto ar = model.generate_cuda(ctx, prompt, 5);
    GenerationOptions options;
    options.block_diffusion = true;
    std::vector<int32_t> emitted;
    options.on_token = [&](int32_t id) { emitted.push_back(id); return true; };
    GenerationStats stats;
    const auto out = model.generate_cuda(ctx, prompt, 5, true, false, &stats, false, 0, -1, options);
    require(out == std::vector<int32_t>({1, 2, 3, 2, 2, 2, 2, 2}) && emitted == std::vector<int32_t>(5, 2) &&
            stats.diffusion_rounds == 8 && stats.diffusion_fallbacks == 8 && stats.diffusion_replay_rows == 4,
            "Block generation resolves full blocks and replays only when another block needs the state");
    emitted.clear();
    const auto graph = model.generate_cuda(ctx, prompt, 5, true, true, &stats, false, 0, -1, options);
    require(graph == out && emitted == std::vector<int32_t>(5, 2) && stats.used_cuda_graph &&
            stats.diffusion_rounds == 8 && stats.diffusion_replay_rows == 4,
            "Clover graph replays each preview without changing resolved block tokens");
    emitted.clear();
    const auto eos = model.generate_cuda(ctx, prompt, 5, true, false, &stats, false, 0, 2, options);
    require(eos == std::vector<int32_t>({1, 2, 3, 2}) && emitted.empty() &&
            stats.diffusion_rounds == 4 && stats.diffusion_replay_rows == 0, "Diffusion EOS stops after full block resolution");
    options.on_token = {};
    const auto continuation = [&](float presence, float repetition) {
        options.sampling.presence_penalty = presence;
        options.sampling.repeat_penalty = repetition;
        return model.generate_cuda(ctx, prompt, 5, true, false, nullptr, false, 0, -1, options);
    };
    auto penalized = out;
    penalized.back() = 3;
    require(continuation(1.5f, 1.f) == penalized && continuation(0.f, 1.05f) == penalized &&
            continuation(0.f, 1.f) == out, "Diffusion penalties must respect request overrides on the next block");
    require(model.generate_cuda(ctx, prompt, 5) == ar, "Block preview must not change subsequent AR generation");
    std::cout << "  [PASS] CUDA Clover generation, replay, and autoregressive isolation\n";
}
#endif

}  // namespace fusionrt::test
