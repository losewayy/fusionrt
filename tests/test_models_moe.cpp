#include "test_temp_directory.h"
#include "test_support.h"
#include "test_sam_draft_support.h"
#include "fusionrt/weight_codec.h"
#include "test_moe_residency.h"
#include "test_cuda_static_moe_heat.h"
#include "../src/core/unified_cost_planner.h"
#include "../src/models/adaptive_draft.h"
#include "../src/models/cuda_ir.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/models/cuda_elastic_pinned_l2.h"
#include "../src/core/moe_elastic_budget.h"
#include "../src/models/cuda_memory_budget.h"
#include "../src/models/cuda_moe_pool.h"
#include "../src/models/cuda_shared_expert_prefill.h"
#include "../src/models/cuda_resident_upload.h"
#include "../src/cuda/matmul/moe_device_dispatch.cuh"
#include "../src/models/expert_store.h"
#include <chrono>
#include <cstdlib>
#include <new>
#include <thread>
#endif

namespace fusionrt::test {

struct FrontierFixture {
    static constexpr int hidden = 64, vocab = 16, intermediate = 16, shared = 8;
    std::string arch, path;
    int experts, used = 2, trunk;
    bool mtp;
    std::map<std::string, GgufMetaValue> meta;
    std::vector<std::pair<std::string, HostTensor>> tensors;

    FrontierFixture(bool gemma, bool nextn) :
        arch(gemma ? "gemma4" : "qwen35moe"), path("test-" + arch + (nextn ? "-mtp" : "") + ".gguf"),
        experts(gemma ? 5 : 300), trunk(gemma ? 1 : 2), mtp(nextn) {
        meta["general.architecture"] = arch;
        auto hparam = [&](const char* key, int n) { meta[arch + "." + key] = uint32_t(n); };
        hparam("block_count", trunk + mtp);
        hparam("embedding_length", hidden);
        hparam("feed_forward_length", intermediate);
        hparam("attention.head_count", 1);
        hparam("attention.head_count_kv", 1);
        hparam("attention.key_length", hidden);
        hparam("expert_count", experts);
        hparam("expert_used_count", used);
        hparam("expert_feed_forward_length", intermediate);
        hparam("context_length", 64);
        std::mt19937_64 rng(2821);
        auto normal = [&](const std::string& name, int len, float value) {
            auto t = model_io::make_ones_f32({len});
            std::fill_n(t.data<float>(), len, value);
            tensors.emplace_back(name, std::move(t));
        };
        auto w = [&](const std::string& name, std::vector<int64_t> shape, float scale) {
            tensors.emplace_back(name, scale == 0.0f ?
                model_io::make_zeros_f32(shape) : model_io::make_rand_f32(shape, rng, scale));
        };
        w("token_embd.weight", {vocab, hidden}, 0.2f);
        if (mtp) for (int id = 0; id < vocab; ++id) tensors.back().second.data<float>()[id * hidden] += 2.f;
        normal("output_norm.weight", hidden, 1.1f);
        w("output.weight", {vocab, hidden}, mtp ? 0.0f : 0.1f);
        if (mtp) tensors.back().second.data<float>()[0] = 1.f;
        if (gemma) {
            meta[arch + ".attention.sliding_window_pattern"] = std::vector<bool>{false};
            meta[arch + ".final_logit_softcapping"] = 0.5f;
        } else {
            hparam("expert_shared_feed_forward_length", shared);
            hparam("ssm.conv_kernel", 4);
            hparam("ssm.state_size", 16);
            hparam("ssm.group_count", 1);
            hparam("ssm.time_step_rank", 2);
            hparam("ssm.inner_size", 32);
            hparam("nextn_predict_layers", mtp ? 1 : 0);
            meta[arch + ".expert_weights_scale"] = 0.85f;
        }
        for (int i = 0; i < trunk + mtp; ++i) {
            const auto p = "blk." + std::to_string(i) + ".";
            normal(p + "attn_norm.weight", hidden, 0.95f);
            if (i == 0 && !gemma) {
                w(p + "attn_qkv.weight", {64, hidden}, 0.1f);
                w(p + "attn_gate.weight", {32, hidden}, 0.1f);
                w(p + "ssm_alpha.weight", {2, hidden}, 0.1f);
                w(p + "ssm_beta.weight", {2, hidden}, 0.1f);
                w(p + "ssm_conv1d.weight", {64, 4}, 0.1f);
                normal(p + "ssm_a", 2, -0.75f);
                normal(p + "ssm_dt.bias", 2, 0.01f);
                normal(p + "ssm_norm.weight", 16, 1.f);
                w(p + "ssm_out.weight", {hidden, 32}, 0.f);
            } else {
                w(p + "attn_q.weight", {gemma ? hidden : 2 * hidden, hidden}, 0.1f);
                w(p + "attn_k.weight", {hidden, hidden}, 0.1f);
                w(p + "attn_v.weight", {hidden, hidden}, 0.1f);
                w(p + "attn_output.weight", {hidden, hidden}, i == trunk ? 0.05f : 0.f);
                normal(p + "attn_q_norm.weight", hidden, 1.f);
                normal(p + "attn_k_norm.weight", hidden, 1.f);
            }
            if (gemma) {
                normal(p + "post_attention_norm.weight", hidden, 1.05f);
                normal(p + "ffn_norm.weight", hidden, 0.81f);
                normal(p + "post_ffw_norm.weight", hidden, 0.25f);
                normal(p + "post_ffw_norm_1.weight", hidden, 0.75f);
                normal(p + "post_ffw_norm_2.weight", hidden, 0.91f);
                normal(p + "pre_ffw_norm_2.weight", hidden, 1.23f);
                normal(p + "ffn_gate_inp.scale", hidden, 0.68f);
                normal(p + "layer_output_scale.weight", 1, 0.88f);
                w(p + "ffn_gate.weight", {intermediate, hidden}, 0.08f);
                w(p + "ffn_up.weight", {intermediate, hidden}, 0.09f);
                w(p + "ffn_down.weight", {hidden, intermediate}, 0.08f);
            } else {
                normal(p + "post_attention_norm.weight", hidden, 1.15f);
                w(p + "ffn_gate_inp_shexp.weight", {hidden}, 0.15f);
                w(p + "ffn_gate_shexp.weight", {shared, hidden}, 0.08f);
                w(p + "ffn_up_shexp.weight", {shared, hidden}, 0.08f);
                w(p + "ffn_down_shexp.weight", {hidden, shared}, 0.08f);
            }
            w(p + "ffn_gate_inp.weight", {experts, hidden}, 0.15f);
            auto* router = tensors.back().second.data<float>();
            // Two opposite gates above expert 256 must remain eligible.
            router[(experts - 1) * hidden] = 12.f;
            router[(experts - 2) * hidden] = -12.f;
            w(p + "ffn_gate_exps.weight", {experts, intermediate, hidden}, 0.07f);
            w(p + "ffn_up_exps.weight", {experts, intermediate, hidden}, 0.07f);
            w(p + "ffn_down_exps.weight", {experts, hidden, intermediate}, 0.065f);
            normal(p + "ffn_gate_exps.scale", experts, 0.81f);
            normal(p + "ffn_up_exps.scale", experts, 1.05f);
            normal(p + "ffn_down_exps.scale", experts, 1.21f);
            for (size_t j = tensors.size() - 3; j < tensors.size(); ++j) {
                auto* s = tensors[j].second.data<float>();
                for (int e = 0; e < experts; ++e) s[e] += 0.02f * (e % 5);
            }
            if (i == trunk) {
                normal(p + "nextn.enorm.weight", hidden, 1.f);
                normal(p + "nextn.hnorm.weight", hidden, 0.7f);
                w(p + "nextn.eh_proj.weight", {hidden, 2 * hidden}, 0.0f);
                auto* proj = tensors.back().second.data<float>();
                for (int j = 0; j < hidden; ++j) proj[j * (2 * hidden) + hidden + j] = 1.f;
                normal(p + "nextn.eh_proj.scale", 1, 1.25f);
            }
        }
        std::string err;
        if (!GgufFile::write_v3(path, meta, tensors, &err)) throw std::runtime_error(err);
    }

    ~FrontierFixture() { std::error_code ec; std::filesystem::remove(path, ec); }

    const HostTensor& tensor(const std::string& name) const {
        const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const auto& t) { return t.first == name; });
        if (it == tensors.end()) throw std::runtime_error("Missing fixture tensor " + name);
        return it->second;
    }
};

std::vector<float> frontier_reference(const FrontierFixture& f, int32_t token) {
    const bool gemma = f.arch == "gemma4";
    constexpr int H = FrontierFixture::hidden, I = FrontierFixture::intermediate;
    const auto* emb = f.tensor("token_embd.weight").data<float>() + token * H;
    std::vector<float> hidden(emb, emb + H);
    if (gemma) for (auto& x : hidden) x *= std::sqrt(static_cast<float>(H));

    auto rms = [](std::vector<float> in, const HostTensor& w) {
        const auto factor = 1.0 / std::sqrt(codec_reference_dot(in.data(), in.data(), static_cast<int>(in.size())) /
                                           in.size() + 1e-6);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(in[i] * factor * w.data<float>()[i]);
        return in;
    };
    auto activate = [&](double x) {
        return gemma ? x * 0.5 * (1.0 + std::tanh(0.7978845608 * x * (1.0 + 0.044715 * x * x)))
                     : x / (1.0 + std::exp(-x));
    };
    auto branch = [&](const std::vector<float>& input, const std::string& prefix, const char* suffix,
                       int width, int expert, bool scaled) {
        const auto* gate = f.tensor(prefix + "ffn_gate" + suffix + ".weight").data<float>() + expert * width * H;
        const auto* up = f.tensor(prefix + "ffn_up" + suffix + ".weight").data<float>() + expert * width * H;
        const auto* down = f.tensor(prefix + "ffn_down" + suffix + ".weight").data<float>() + expert * width * H;
        const double gs = scaled ? f.tensor(prefix + "ffn_gate_exps.scale").data<float>()[expert] : 1.0;
        const double us = scaled ? f.tensor(prefix + "ffn_up_exps.scale").data<float>()[expert] : 1.0;
        std::vector<float> act(width), output(H);
        for (int i = 0; i < width; ++i)
            act[i] = static_cast<float>(activate(gs * codec_reference_dot(gate + i * H, input.data(), H)) *
                                       us * codec_reference_dot(up + i * H, input.data(), H));
        for (int h = 0; h < H; ++h)
            output[h] = static_cast<float>(codec_reference_dot(down + h * width, act.data(), width));
        return output;
    };

    // Attention output projections on the trunk are zero. This isolates the
    // FFN math while CUDA and Vulkan still execute the underlying blocks.
    for (int layer = 0; layer < f.trunk; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        const auto normalized = rms(hidden, f.tensor(p + (gemma ? "ffn_norm.weight" : "post_attention_norm.weight")));
        const auto x = gemma ? rms(hidden, f.tensor(p + "pre_ffw_norm_2.weight")) : normalized;
        auto route = gemma ? rms(hidden, f.tensor(p + "ffn_gate_inp.scale")) : normalized;
        if (gemma) for (auto& r : route) r /= std::sqrt(static_cast<float>(H));
        const auto* router = f.tensor(p + "ffn_gate_inp.weight").data<float>();
        std::vector<std::pair<double, int>> ranked;
        for (int e = 0; e < f.experts; ++e)
            ranked.emplace_back(codec_reference_dot(router + e * H, route.data(), H), e);
        std::partial_sort(ranked.begin(), ranked.begin() + f.used, ranked.end(), [](const auto& a, const auto& b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        double mass = 0.0;
        for (int k = 0; k < f.used; ++k) mass += std::exp(ranked[k].first - ranked[0].first);
        std::vector<float> routed(H, 0.f);
        for (int k = 0; k < f.used; ++k) {
            const auto [v, e] = ranked[k];
            const double dw = f.tensor(p + "ffn_down_exps.scale").data<float>()[e];
            const double weight = std::exp(v - ranked[0].first) / mass * dw *
                (gemma ? 1.0 : std::get<float>(f.meta.at(f.arch + ".expert_weights_scale")));
            const auto expert = branch(x, p, "_exps", I, e, true);
            for (int h = 0; h < H; ++h) routed[h] += static_cast<float>(weight * expert[h]);
        }
        if (gemma) {
            auto shared = rms(branch(normalized, p, "", I, 0, false), f.tensor(p + "post_ffw_norm_1.weight"));
            routed = rms(std::move(routed), f.tensor(p + "post_ffw_norm_2.weight"));
            for (int h = 0; h < H; ++h) routed[h] += shared[h];
            routed = rms(std::move(routed), f.tensor(p + "post_ffw_norm.weight"));
            for (int h = 0; h < H; ++h) hidden[h] = (hidden[h] + routed[h]) * 0.88f;
        } else {
            const double g = codec_reference_dot(f.tensor(p + "ffn_gate_inp_shexp.weight").data<float>(), x.data(), H);
            const auto shared = branch(x, p, "_shexp", FrontierFixture::shared, 0, false);
            for (int h = 0; h < H; ++h) hidden[h] += routed[h] + static_cast<float>(shared[h] / (1.0 + std::exp(-g)));
        }
    }
    const auto n = rms(hidden, f.tensor("output_norm.weight"));
    std::vector<float> logits(FrontierFixture::vocab);
    for (int id = 0; id < FrontierFixture::vocab; ++id) {
        const auto z = codec_reference_dot(f.tensor("output.weight").data<float>() + id * H, n.data(), H);
        logits[id] = static_cast<float>(gemma ? 0.5 * std::tanh(z / 0.5) : z);
    }
    return logits;
}

void test_frontier_gguf() {
    for (const bool gemma : {false, true}) {
        const FrontierFixture f(gemma, false);
        model_io::LoadedModelRaw raw;
        std::string error;
        if (!model_io::parse_gguf_model_raw(f.path, 64, raw, &error)) throw std::runtime_error(error);
        if (raw.cfg.moe.num_experts != f.experts || raw.cfg.num_layers != f.trunk ||
            (gemma ? raw.layers[0].router_scale.bytes().empty() : raw.layers[0].kind != 1))
            throw std::runtime_error("Frontier GGUF geometry");
        const auto ref = frontier_reference(f, 3);
        if (!std::isfinite(ref[0])) throw std::runtime_error("Frontier CPU reference is finite");
    }
    const FrontierFixture f(false, true);
    model_io::LoadedModelRaw raw;
    std::string error;
    if (!model_io::parse_gguf_model_raw(f.path, 64, raw, &error) || raw.cfg.num_layers != 2 ||
        raw.layers.size() != 3 || raw.mtp_projection.desc.shape[1] != 2 * f.hidden || raw.mtp_projection_scale != 1.25f)
        throw std::runtime_error("Qwen NextN GGUF roundtrip " + error);
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_cuda_multimodal_mtp(CudaContext& ctx) {
    FrontierFixture f(false, true);
    f.meta[f.arch + ".rope.dimension_count"] = uint32_t{32};
    f.meta[f.arch + ".rope.dimension_sections"] = std::vector<int32_t>{6, 5, 5, 0};
    std::mt19937_64 rng(195);
    for (auto& [name, t] : f.tensors) {
        // Exercise real recurrent and M-RoPE attention dependencies in this fixture.
        if (name == "blk.0.ssm_out.weight") t = model_io::make_rand_f32({f.hidden, 32}, rng, 0.05f);
        if (name == "blk.1.attn_output.weight") t = model_io::make_rand_f32({f.hidden, f.hidden}, rng, 0.05f);
        if (name == "blk.2.nextn.eh_proj.weight") t.data<float>()[0] = 0.2f;
    }
    std::string error;
    if (!GgufFile::write_v3(f.path, f.meta, f.tensors, &error)) throw std::runtime_error(error);
    FusionModel warm(HybridModelConfig{}), cold(HybridModelConfig{});
    for (auto* model : {&warm, &cold}) {
        model->enable_native_mtp(true);
        if (!model->load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
    }
    const auto pixels = model_io::make_rand_f32({4, f.hidden}, rng, 0.16f);
    const InputEmbedding a{2, ctx.upload(pixels, false), false, {}, 2, 2};
    const InputEmbedding a_again{2, ctx.upload(pixels, false), false, {}, 2, 2};
    const InputEmbedding b{2, ctx.upload(model_io::make_rand_f32({4, f.hidden}, rng, 0.16f), false), false, {}, 2, 2};
    const std::vector<int32_t> first{1, 3, 2, 2, 2, 2, 4, 5};
    const std::vector<int32_t> followup{1, 3, 2, 2, 2, 2, 4, 5, 8, 9, 10};
    ServeSpeculation spec;
    spec.mtp = true;
    spec.draft_tokens = 3;
    spec.p_min = 0.f;
    auto turn = [&](const std::vector<int32_t>& input, std::span<const InputEmbedding> embeds, int expected_cached) {
        GenerationOptions eager;
        eager.inputs_embeds = embeds;
        const auto reference = cold.generate_cuda(ctx, input, 12, true, false, nullptr, false, 0, -1, eager);
        auto opts = spec.for_inputs(embeds);
        GenerationStats cold_stats;
        if (cold.generate_cuda(ctx, input, 12, true, true, &cold_stats, false, 0, -1, opts) != reference ||
            !cold_stats.speculative_active || !cold_stats.spec_proposed)
            throw std::runtime_error("Cold multimodal native MTP failed to match eager generation");
        opts.reuse_prefix = true;
        opts.prefix_anchor_tokens = 2;
        int cached = -1;
        opts.on_prefill = [&](int, int prefix) { cached = prefix; return true; };
        GenerationStats stats;
        if (warm.generate_cuda(ctx, input, 12, true, true, &stats, false, 0, -1, opts) != reference ||
            !stats.speculative_active || stats.spec_proposed != cold_stats.spec_proposed ||
            stats.spec_accepted != cold_stats.spec_accepted || cached != expected_cached ||
            stats.mtp_prefill_kv_rows != static_cast<int>(input.size()) - expected_cached)
            throw std::runtime_error("Cached multimodal MTP must match cold output, proposals and prefix state");
    };
    turn(first, {&a, 1}, 0);
    turn(first, {&a_again, 1}, static_cast<int>(first.size()));  // Restore both cached logits and the NextN seed.
    turn(followup, {&a_again, 1}, static_cast<int>(first.size()));
    auto changed_tail = followup;
    changed_tail[6] = 7;
    turn(changed_tail, {&a_again, 1}, 6);  // The chat template changed after the image, inside the last page.
    turn(followup, {&b, 1}, b.start);

    // A later image must be rebased relative to the cached prefix while its M-RoPE
    // positions still include the earlier image's offset.
    auto two = followup;
    two.insert(two.end(), {2, 2, 2, 2, 6});
    auto later = a;
    later.start = static_cast<int>(followup.size());
    const std::array spans{b, later};
    cold.reset_kv_and_state(ctx);
    const auto reference = cold.forward_prefill_cuda(ctx, two, 0, true, spans);
    int prefilled = 0;
    const auto actual = warm.prefill_cached_cuda(ctx, two, true, &prefilled, nullptr, nullptr, nullptr, 0, spans);
    require_codec_close(DType::F32, "M-RoPE logits after cached and new image spans", actual, reference);
    if (prefilled != 5) throw std::runtime_error("Earlier M-RoPE image did not survive the new image suffix");
    std::cout << "  [PASS] GDN and native NextN across cold, exact and extended M-RoPE prefixes\n";
}

void test_cuda_frontier(CudaContext& ctx) {
    {
        auto& arena = ctx.scratch_arena();
        const auto mark = arena.mark();
        auto host = model_io::make_zeros_f32({513});
        host.data<float>()[512] = 10.f;
        host.data<float>()[257] = 9.f;
        const auto input = ctx.upload(host, false);
        auto ids = arena.alloc_tensor({2}, DType::I32);
        auto scores = arena.alloc_tensor({2}, DType::F32);
        cuda_ops::moe_topk_router_f32(input.ptr<float>(), ids.ptr<int32_t>(), scores.ptr<float>(), 513, 2, true, ctx.stream());
        const auto routed_ids = ctx.download(ids);
        if (routed_ids.data<int32_t>()[0] != 512 || routed_ids.data<int32_t>()[1] != 257)
            throw std::runtime_error("CUDA preserves expert IDs beyond 256");
        arena.reset(mark);
    }
    const std::vector<int32_t> prompt{1, 3, 2};
    for (const bool gemma : {false, true}) {
        const FrontierFixture f(gemma, false);
        const auto ref = frontier_reference(f, prompt.back());
        std::vector<int32_t> expected;
        double max_error = 0;
        for (const int resident : {f.experts, gemma ? 3 : 270, 0}) {
            FusionModel model(HybridModelConfig{});
            model.set_moe_gpu_experts(resident);
            std::string error;
            if (!model.load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
            if (resident > 0 && resident < f.experts) {
                const auto report = model.cuda_placement();
                if (!report || report->l2_pinned_bytes)
                    throw std::runtime_error("An explicit GGUF layout must not report phantom pinned L2 slabs");
            }
            const auto logits = model.forward_prefill_cuda(ctx, prompt, 0, true);
            max_error = std::max(max_error, codec_rel_l2(logits, ref));
            require_codec_close(DType::F32, "Frontier MoE CPU reference", logits, ref);
            for (const bool graph : {false, true}) {
                const auto ids = model.generate_cuda(ctx, prompt, 8, true, graph);
                if (expected.empty()) expected = ids;
                if (ids != expected) throw std::runtime_error("Frontier MoE greedy ID parity");
            }
        }
        test_static_moe_heat(ctx, f.path, f.trunk, f.experts, prompt, expected);
        const MoeProfileFixture profile;
        {
            std::ofstream out(profile.path);
            for (int l = 0; l < f.trunk; ++l)
                out << "{\"layer\":" << l << ",\"phase\":\"decode\",\"experts\":[" << f.experts - 1 << "]}\n";
        }
        HybridModelConfig ranked;
        ranked.moe.route_profile = profile.path;
        for (const int resident : {2, f.experts}) {
            FusionModel model(ranked);
            model.set_moe_gpu_experts(resident);
            std::string error;
            if (!model.load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
            const auto& layer = model.moe_layers().front();
            if (layer.expert_to_slot.back() != 0 || layer.d_expert_to_slot.nbytes() != f.experts * sizeof(int32_t) ||
                (resident < f.experts && !layer.cpu_gate_up_w.storage.empty()))
                throw std::runtime_error("Route profile must upload ranked slots from mapped weights");
            if (model.generate_cuda(ctx, prompt, 8, true, true) != expected)
                throw std::runtime_error("Ranked MoE GGUF placement must preserve exact greedy IDs");
        }
#ifdef FUSIONRT_ENABLE_VULKAN
        if (!gemma && !VkContext::enumerate_devices().empty()) {
            VkContext vk(0, 2, 8);
            FusionModel model(HybridModelConfig{});
            std::string error;
            if (!model.load_gguf_vulkan(vk, f.path, &error, 64)) throw std::runtime_error(error);
            if (model.generate_vulkan(vk, prompt, 8) != expected)
                throw std::runtime_error("Qwen Vulkan greedy ID parity");
        }
#endif
        std::cout << "  [PASS] " << f.arch << " CPU reference / CUDA eager, graph and tiered exact tokens, max rel_l2="
                  << max_error << '\n';
    }

    FrontierFixture f(false, true);
    FusionModel model(HybridModelConfig{});
    model.enable_native_mtp(true);
    std::string error;
    if (!model.load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
    GenerationOptions mtp;
    mtp.spec_mtp = true;
    mtp.draft_tokens = 3;
    mtp.spec_p_min = 0.f;
    GenerationStats stats;
    const auto normal = model.generate_cuda(ctx, prompt, 16);
    const auto speculative = model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, mtp);
    if (normal != speculative || stats.spec_proposed == 0 || stats.spec_accepted == 0 ||
        !stats.used_cuda_graph || stats.mtp_verify_graph_steps == 0 || stats.mtp_draft_graph_steps == 0 ||
        stats.mtp_reused_kv_rows == 0 || stats.mtp_rewound_kv_rows == 0)
        throw std::runtime_error("Qwen integrated MTP verification or acceptance");
    std::cout << "  [PASS] Qwen native MTP exact greedy IDs, accepted " << stats.spec_accepted
              << '/' << stats.spec_proposed << '\n';
    mtp.spec_p_min = 1.f;
    const auto cut_off = model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, mtp);
    if (cut_off != normal || stats.spec_proposed != 0 || stats.mtp_cutoffs == 0 ||
        stats.mtp_verify_graph_steps == 0 || stats.mtp_draft_graph_steps == 0)
        throw std::runtime_error("Native MTP confidence cutoff must fall back to exact single-row verification");
    std::cout << "  [PASS] Native MTP cutoff, graph verification and KV reuse preserve exact greedy IDs\n";
    mtp.spec_p_min = 0.f;
    auto adaptive = mtp;
    adaptive.draft_tokens = 0;
    if (model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, adaptive) != normal ||
        stats.spec_proposed == 0)
        throw std::runtime_error("Adaptive native MTP must preserve exact greedy IDs and explore a draft");
    {
        auto stoch_mtp = mtp;
        stoch_mtp.sampling.temperature = 1.0f;
        stoch_mtp.sampling.top_k = 20;
        stoch_mtp.sampling.top_p = 0.95f;
        stoch_mtp.sampling.presence_penalty = 1.5f;
        stoch_mtp.sampling.seed = 42;
        GenerationStats st1{}, st2{};
        const auto s1 = model.generate_cuda(ctx, prompt, 16, true, true, &st1, false, 0, -1, stoch_mtp);
        const auto s2 = model.generate_cuda(ctx, prompt, 16, true, true, &st2, false, 0, -1, stoch_mtp);
        if (s1 != s2 || s1.size() != prompt.size() + 16 || st1.spec_proposed == 0 || !st1.used_cuda_graph)
            throw std::runtime_error("Stochastic native MTP block verification must be deterministic and graph-backed");
        std::cout << "  [PASS] Native MTP stochastic Top-K + block verification accepted "
                  << st1.spec_accepted << '/' << st1.spec_proposed << '\n';
    }

    {
        // The first MTP round establishes a baseline. The next suffix matches
        // the corpus with enough room for a full SAM window but no thought room.
        const std::vector<int32_t> prefix{1, 3, 2, 4, 5, 6};
        const auto baseline = model.generate_cuda(ctx, prefix, 16);
        auto limited = mtp;
        limited.draft_tokens = 1;
        limited.open_thought = true;
        limited.thinking_budget = 3;
        const auto generated = std::span(baseline).subspan(prefix.size());
        limited.think_close_id = 0;
        while (std::find(generated.begin(), generated.begin() + 4, limited.think_close_id) != generated.begin() + 4)
            ++limited.think_close_id;
        limited.spec_corpus = sam_fixture(prefix, generated);
        const auto output = model.generate_cuda(ctx, prefix, 16, true, true, nullptr, false, 0, -1, limited);
        if (output.at(prefix.size() + limited.thinking_budget) != limited.think_close_id)
            throw std::runtime_error("Hybrid SAM bypassed the native MTP thinking budget");
    }
    const auto bare_score = model.eval_ppl_cuda(ctx, normal);
    const auto mtp_score = model.eval_ppl_cuda(ctx, normal, true, true, true, 3, 0.0f);
    const auto one_score = model.eval_ppl_cuda(ctx, std::span{normal}.first(2));
    if (bare_score.tokens != static_cast<int>(normal.size()) - 1 || mtp_score.tokens != bare_score.tokens ||
        one_score.tokens != 1 || !std::isfinite(one_score.ppl) || !std::isfinite(bare_score.ppl) ||
        !std::isfinite(mtp_score.ppl) || std::abs(bare_score.mean_nll - mtp_score.mean_nll) > 1e-3)
        throw std::runtime_error("Perplexity must score every target once with or without native MTP");

    ServeSpeculation serve;
    serve.mtp = true;
    serve.draft_tokens = 3;
    serve.p_min = 0.f;
    const auto image = ctx.upload(make_ones_f32({1, f.hidden}), false);
    const InputEmbedding span{0, image};
    const auto image_opts = serve.for_inputs(std::span(&span, 1));
    GenerationOptions image_eager;
    image_eager.inputs_embeds = image_opts.inputs_embeds;
    const auto image_reference = model.generate_cuda(ctx, prompt, 16, true, false, nullptr, false, 0, -1, image_eager);
    if (model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, image_opts) != image_reference ||
        !stats.speculative_active || !stats.spec_proposed)
        throw std::runtime_error("Native MTP must preserve the image-conditioned target output");
    auto text_opts = serve.for_inputs({});
    if (model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, text_opts) != normal ||
        !stats.speculative_active || stats.spec_accepted == 0)
        throw std::runtime_error("Text generation must resume native MTP after a vision request");
    text_opts.sampling.temperature = 0.7f;
    text_opts.sampling.top_k = 4;
    text_opts.sampling.seed = 421;
    const auto sampled = model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, text_opts);
    if (!stats.speculative_active || sampled.size() != prompt.size() + 16 ||
        model.generate_cuda(ctx, prompt, 16, true, true, nullptr, false, 0, -1, text_opts) != sampled)
        throw std::runtime_error("Seeded stochastic native MTP must reproduce its own output");
    std::cout << "  [PASS] Native MTP works with images and text, and seeded sampling is reproducible\n";

    auto conflicting_head = model_io::make_zeros_f32({f.vocab, f.hidden});
    // Rows 1 and 2 have opposite logits. The trunk's greedy choice is 0.
    conflicting_head.data<float>()[f.hidden] = 1.f;
    conflicting_head.data<float>()[2 * f.hidden] = -1.f;
    f.tensors.emplace_back("blk.2.nextn.shared_head_head.weight", std::move(conflicting_head));
    std::filesystem::remove(f.path);
    f.path = "test-qwen35moe-mtp-reject.gguf";
    if (!GgufFile::write_v3(f.path, f.meta, f.tensors, &error) ||
        !model.load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
    const auto rejected = model.generate_cuda(ctx, prompt, 16, true, true, &stats, false, 0, -1, mtp);
    if (rejected != normal || stats.spec_proposed == 0 || stats.spec_accepted == stats.spec_proposed)
        throw std::runtime_error("Native MTP rollback after rejected drafts");
    std::cout << "  [PASS] Qwen native MTP rejected drafts preserve the target IDs, accepted "
              << stats.spec_accepted << '/' << stats.spec_proposed << '\n';

    model.set_num_slots(2);
    // The fixture's context fits one page. Give each branch room for its private COW page.
    model.set_kv_vram_budget_bytes(2 * model.cuda_cache_memory().kv_bytes);
    FusionModel cold(HybridModelConfig{});
    cold.enable_native_mtp(true);
    if (!cold.load_gguf(ctx, f.path, &error, 64, true)) throw std::runtime_error(error);
    auto warm = mtp;
    warm.reuse_prefix = true;
    auto turn = [&](const char* scenario, const std::vector<int32_t>& input, int expected_prefill) {
        const auto expected = cold.generate_cuda(ctx, input, 8, true, true, nullptr, false, 0, -1, mtp);
        const auto result = model.generate_cuda(ctx, input, 8, true, true, &stats, false, 0, -1, warm);
        const std::string label = std::string("Native MTP ") + scenario;
        if (result != expected) throw std::runtime_error(label + " changed the greedy IDs");
        if (stats.prefilled_tokens != expected_prefill)
            throw std::runtime_error(label + " prefilled " + std::to_string(stats.prefilled_tokens) +
                                     " of " + std::to_string(input.size()) + " tokens, expected " +
                                     std::to_string(expected_prefill));
        if (stats.spec_proposed == 0 || stats.spec_accepted == stats.spec_proposed)
            throw std::runtime_error(label + " did not exercise rejection rollback");
        return result;
    };
    auto first = turn("initial fill", prompt, static_cast<int>(prompt.size()));
    auto branch_prompt = prompt;
    branch_prompt.push_back((first[prompt.size()] + 1) % f.vocab);
    auto branch = turn("COW fork", branch_prompt, 1);
    if (model.cuda_cache_memory().kv_pages != 2)
        throw std::runtime_error("Native MTP COW fork must retain the source slot and its private KV page");
    first.push_back(6);
    (void)turn("source slot resume", first, 2);
    branch.push_back(7);
    auto resumed = turn("forked slot resume", branch, 2);
    resumed.pop_back();
    auto text = warm;
    text.spec_mtp = false;
    resumed.push_back(8);
    (void)model.generate_cuda(ctx, resumed, 0, true, false, &stats, false, 0, -1, text);
    if (stats.prefilled_tokens != 1) throw std::runtime_error("Target-only continuation must reuse its live prefix");
    resumed.push_back(9);
    (void)turn("target-only suffix clamp", resumed, 2);

    model.set_num_slots(1);
    model.reset_kv_and_state(ctx);
    (void)model.generate_cuda(ctx, prompt, 0, true, false, nullptr, false, 0, -1, text);
    (void)turn("target-only prefix", branch_prompt, static_cast<int>(branch_prompt.size()));
    const int context = 4 * kKvPageTokens;
    model.set_kv_vram_budget_bytes(0);
    if (!model.load_gguf(ctx, f.path, &error, context, true)) throw std::runtime_error(error);
    std::vector<int32_t> long_prompt(2 * kKvPageTokens + 21, 1);
    auto adaptive_warm = warm;
    adaptive_warm.auto_draft_tokens = true;
    auto run = [&](const auto& ids) {
        return model.generate_cuda(ctx, ids, 8, true, false, &stats, false, 0, -1, adaptive_warm);
    };
    (void)run(long_prompt);
    if (stats.mtp_prefill_kv_rows != static_cast<int>(long_prompt.size()))
        throw std::runtime_error("Cold batched prefill must initialize all verified NextN rows before decode");
    long_prompt.back() = 2;
    const auto branched = run(long_prompt);
    if (stats.prefilled_tokens != 21 || stats.mtp_prefill_kv_rows != 21)
        throw std::runtime_error("Single-slot MTP divergence must restore NextN and prefill only the missing rows");
    model.reset_kv_and_state(ctx);
    if (run(long_prompt) != branched)
        throw std::runtime_error("NextN restored page must preserve cold greedy IDs");

    // Host-spilled GDN + native MTP multi-turn continuation and prompt-boundary fork under tight VRAM.
    model.reset_kv_and_state(ctx);
    CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
    const auto turn1 = run(long_prompt);
    if (model.cuda_cache_memory().host_ssm_bytes == 0) {
        throw std::runtime_error("Native MTP + GDN must spill checkpoints to Host RAM when VRAM is tight");
    }
    auto turn2 = turn1;
    turn2.pop_back();
    turn2.insert(turn2.end(), {3, 4, 5, 6});
    const auto turn2_actual = run(turn2);
    if (stats.prefilled_tokens != 4 || stats.mtp_prefill_kv_rows != 4) {
        throw std::runtime_error("Native MTP Turn 2 continuation must hit host-spilled end-of-turn checkpoint");
    }
    auto diverge_after_prompt = long_prompt;
    diverge_after_prompt.insert(diverge_after_prompt.end(), {5, 6});
    const auto after_prompt_actual = run(diverge_after_prompt);
    if (stats.prefilled_tokens != 2 || stats.mtp_prefill_kv_rows != 2) {
        throw std::runtime_error("Native MTP fork after prompt must hit host-spilled end-of-prefill checkpoint");
    }
    auto diverge_page = long_prompt;
    diverge_page.back() = 4;
    const auto diverged_actual = run(diverge_page);
    if (stats.prefilled_tokens != 21 || stats.mtp_prefill_kv_rows != 21) {
        throw std::runtime_error("Native MTP divergence must hit host-spilled page checkpoint");
    }
    CudaReviewTestAccess::checkpoint_reserve_override(model) = 0;
    model.reset_kv_and_state(ctx);
    const auto cold_turn2 = run(turn2);
    model.reset_kv_and_state(ctx);
    const auto cold_after_prompt = run(diverge_after_prompt);
    model.reset_kv_and_state(ctx);
    const auto cold_diverged = run(diverge_page);
    if (cold_turn2 != turn2_actual || cold_after_prompt != after_prompt_actual || cold_diverged != diverged_actual) {
        throw std::runtime_error("Host-spilled GDN + native MTP prefix reuse must preserve cold greedy IDs");
    }
    std::cout << "  [PASS] Native MTP prefix reuse through a COW fork, slot switching and target-only turns\n";
}
#endif

void test_moe_autofit() {
    // CUDA availability already accounts for external allocations. The DXGI residency cap is independent.
    if (std::min(size_t{600}, wddm_model_available(1000, 100, 0)) != 600 ||
        wddm_model_available(1000, 950, 100) != 25 || wddm_model_available(1000, 950, 0) != 0)
        throw std::runtime_error("WDDM budget must deduct process usage and credit reclaimable bytes once");
    constexpr size_t unit = 1024 * 1024;
    const std::array costs{MoeLayerCost{4, 2, 512, {unit, 0, 0}}, MoeLayerCost{4, 2, 512, {unit, 0, 0}},
                           MoeLayerCost{4, 2, 512, {unit, 0, 0}}};
    CostHardware hw;
    hw.hbm_bw_gbps = 512;
    hw.cpu_q4_gemv_gbps = 30;
    hw.pcie_h2d_gbps = 14;
    hw.pcie_latency_us = 12;
    const auto mixed = select_moe_placement(costs, 7 * unit, hw, 50);
    if (mixed.gpu_experts != std::vector<int>{4, 3, 0} || mixed.choice != 2 ||
        mixed.candidate_us[2] >= mixed.candidate_us[0] || mixed.candidate_us[2] >= mixed.candidate_us[1])
        throw std::runtime_error("MoE placement must score all layouts against the same byte budget");
    if (select_moe_placement(costs, unit - 1, hw, 50).gpu_experts != std::vector<int>{0, 0, 0} ||
        select_moe_placement(costs, 12 * unit, hw, 50).gpu_experts != std::vector<int>{4, 4, 4})
        throw std::runtime_error("MoE placement mishandled unfittable or full residency");
    {
        // Verify unified KV precision selector chooses Q8_0 when shrinking KV frees
        // MoE VRAM for materially better expert residency, and keeps F16 when all fit.
        auto make_cand = [&](DType dt, size_t avail, size_t arena_limit, size_t kv) {
            UnifiedKvCandidate c;
            c.dtype = dt;
            c.kv_bytes = kv;
            c.fits = kv <= avail;
            c.reaches_desired_pages = c.fits;
            if (c.fits) {
                const auto p = select_moe_placement(costs, std::min(avail - kv, arena_limit), hw, 50);
                c.moe_step_us = p.candidate_us[p.choice];
                for (int n : p.gpu_experts) c.moe_resident_experts += n;
            }
            c.moe_total_experts = 12;
            return c;
        };
        const std::array<UnifiedKvCandidate, 2> tight = {
            make_cand(DType::F16, 10 * unit, 12 * unit, 5 * unit),
            make_cand(DType::Q8_0, 10 * unit, 12 * unit, 3 * unit),
        };
        const std::array<UnifiedKvCandidate, 2> roomy = {
            make_cand(DType::F16, 20 * unit, 12 * unit, 5 * unit),
            make_cand(DType::Q8_0, 20 * unit, 12 * unit, 3 * unit),
        };
        if (tight[select_unified_kv_candidate(tight, hw)].dtype != DType::Q8_0 ||
            roomy[select_unified_kv_candidate(roomy, hw)].dtype != DType::F16)
            throw std::runtime_error("Unified KV precision selector must trade KV bits for MoE residency when faster");
        // Verify AdaptiveDraft works for arbitrary capacity in [2, 7], not only capacity == 7.
        AdaptiveDraft draft4(std::nullopt, true, 4);
        AdaptiveDraft draft7(std::nullopt, true, 7);
        if (!draft4.enabled() || !draft7.enabled())
            throw std::runtime_error("AdaptiveDraft must enable for capacities in [2, 7]");
    }
    std::cout << "  [PASS] Per-layer MoE auto-fit budget and candidate scores\n";
    test_decode_heat_placement(hw);
    test_moe_admission();
    test_cpu_moe_slot_parity();
}

void test_gdn_loader_shapes() {
    constexpr int H = 64, D = 16, N = 2, C = 3 * N * D;
    const TestTempDirectory fixture("gdn-shapes");
    const auto gguf = (fixture.dir / "model.gguf").string(), st = (fixture.dir / "model.safetensors").string();
    {
        std::ofstream cfg(fixture.dir / "config.json");
        cfg << R"({"model_type":"qwen3_5","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,
                   "intermediate_size":64,"vocab_size":32,"linear_num_key_heads":2,"linear_num_value_heads":2,
                   "linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4})";
    }
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen35")}, {"qwen35.block_count", uint32_t{1}},
        {"qwen35.embedding_length", uint32_t{H}}, {"qwen35.feed_forward_length", uint32_t{H}},
        {"qwen35.attention.head_count", uint32_t{N}},
        {"qwen35.ssm.group_count", uint32_t{N}}, {"qwen35.ssm.time_step_rank", uint32_t{N}},
        {"qwen35.ssm.state_size", uint32_t{D}}, {"qwen35.ssm.inner_size", uint32_t{N * D}}
    };
    using Weights = std::vector<std::pair<std::string, HostTensor>>;
    Weights gw{{"token_embd.weight", HostTensor({32, H}, DType::F32)},
               {"output_norm.weight", make_ones_f32({H})}};
    Weights sw{{"model.embed_tokens.weight", HostTensor({32, H}, DType::F32)},
               {"model.norm.weight", make_ones_f32({H})}};
    struct TensorSpec { const char* field; const char* gguf; const char* st; std::vector<int64_t> shape; };
    const TensorSpec tensors[]{
        {"conv_w", "ssm_conv1d.weight", "linear_attn.conv1d.weight", {C, 4}},
        {"conv_bias", "ssm_conv1d.bias", "linear_attn.conv1d.bias", {C}},
        {"A_log", "ssm_a", "linear_attn.A_log", {N}},
        {"dt_bias", "ssm_dt.bias", "linear_attn.dt_bias", {N}},
        {"gdn_norm_w", "ssm_norm.weight", "linear_attn.norm.weight", {D}},
        {"qkv_proj", "attn_qkv.weight", "linear_attn.in_proj_qkv.weight", {C, H}},
        {"z_proj", "attn_gate.weight", "linear_attn.in_proj_z.weight", {N * D, H}},
        {"a_proj", "ssm_alpha.weight", "linear_attn.in_proj_a.weight", {N, H}},
        {"b_proj", "ssm_beta.weight", "linear_attn.in_proj_b.weight", {N, H}},
        {"o_proj", "ssm_out.weight", "linear_attn.out_proj.weight", {H, N * D}},
        {"attn_norm", "attn_norm.weight", "input_layernorm.weight", {H}},
        {"mlp_norm", "ffn_norm.weight", "post_attention_layernorm.weight", {H}},
        {"gate", "ffn_gate.weight", "mlp.gate_proj.weight", {H, H}},
        {"up", "ffn_up.weight", "mlp.up_proj.weight", {H, H}},
        {"down", "ffn_down.weight", "mlp.down_proj.weight", {H, H}}
    };
    for (const auto& spec : tensors) {
        gw.emplace_back(std::string("blk.0.") + spec.gguf, HostTensor::create(spec.shape, DType::F32));
        const auto shape = std::string_view(spec.field) == "conv_w" ? std::vector<int64_t>{C, 1, 4} : spec.shape;
        sw.emplace_back(std::string("model.layers.0.") + spec.st, HostTensor::create(shape, DType::F32));
    }
    std::string error;
    auto check = [&](const Weights& gguf_weights, const Weights& st_weights, std::string_view bad_field) {
        model_io::LoadedModelRaw raw, safe;
        if (!GgufFile::write_v3(gguf, meta, gguf_weights, &error)) throw std::runtime_error(error);
        const bool gguf_ok = model_io::parse_gguf_model_raw(gguf, 32, raw, &error);
        if (gguf_ok != bad_field.empty() || (!gguf_ok && error.find(bad_field) == error.npos))
            throw std::runtime_error("GGUF GDN tensor validation: " + error);
        if (!SafetensorsFile::write(st, {}, st_weights, &error)) throw std::runtime_error(error);
        const bool st_ok = model_io::parse_safetensors_model_raw(st, 32, safe, &error);
        if (st_ok != bad_field.empty() || (!st_ok && error.find(bad_field) == error.npos))
            throw std::runtime_error("Safetensors GDN tensor validation: " + error);
    };
    check(gw, sw, {});
    for (size_t i = 0; i < 12; ++i) {
        auto bad_gguf = gw, bad_st = sw;
        bad_gguf[i + 2].second = HostTensor({1}, DType::F32);
        bad_st[i + 2].second = HostTensor({1}, DType::F32);
        check(bad_gguf, bad_st, tensors[i].field);
    }
    std::cout << "  [PASS] GGUF and Safetensors GDN tensor shapes, including convolution bias\n";
}

void test_safetensors_moe_attention() {
    constexpr int H = 64, heads = 2, hd = H / heads, vocab = 32, experts = 2;
    const TestTempDirectory fixture("safetensors-moe");
    const auto path = (fixture.dir / "model.safetensors").string();
    const auto zero_path = (fixture.dir / "no-attention-output.safetensors").string();
    auto write_config = [&](std::string_view model_type, std::string_view extra = {}) {
        std::ofstream config(fixture.dir / "config.json");
        config << R"({"model_type":")" << model_type
               << R"(","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64,)"
                  R"("vocab_size":32,"num_experts":2,"num_experts_per_tok":1,"norm_topk_prob":true)"
               << extra << '}';
    };
    write_config("qwen3_moe");
    std::mt19937_64 rng(1049);
    using Weights = std::vector<std::pair<std::string, HostTensor>>;
    const std::string layer = "model.layers.0.";
    const std::string output = layer + "self_attn.o_proj.weight";
    Weights weights{
        {"model.embed_tokens.weight", rand_f32({vocab, H}, rng, 0.2f)},
        {"model.norm.weight", make_ones_f32({H})},
        {layer + "input_layernorm.weight", make_ones_f32({H})},
        {layer + "post_attention_layernorm.weight", make_ones_f32({H})},
        {layer + "self_attn.q_proj.weight", rand_f32({H, H}, rng, 0.1f)},
        {layer + "self_attn.k_proj.weight", rand_f32({H, H}, rng, 0.1f)},
        {layer + "self_attn.v_proj.weight", rand_f32({H, H}, rng, 0.1f)},
        {layer + "self_attn.q_proj.bias", rand_f32({H}, rng, 0.03f)},
        {layer + "self_attn.q_norm.weight", make_ones_f32({hd})},
        {layer + "self_attn.k_norm.weight", make_ones_f32({hd})},
        {layer + "mlp.gate.weight", rand_f32({experts, H}, rng, 0.1f)},
    };
    for (int i = 0; i < experts; ++i) {
        const auto pfx = layer + "mlp.experts." + std::to_string(i) + ".";
        for (const char* name : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"})
            weights.emplace_back(pfx + name,
                model_io::quantize_host_matrix(rand_f32({H, H}, rng, 0.1f), DType::BF16));
    }
    std::string error;
    auto write = [&](const std::string& file) {
        if (!SafetensorsFile::write(file, {}, weights, &error)) throw std::runtime_error(error);
    };
    auto expect_reject = [&](std::string_view reason) {
        model_io::LoadedModelRaw raw;
        if (model_io::parse_safetensors_model_raw(path, 32, raw, &error) || error.find(reason) == error.npos)
            throw std::runtime_error("Safetensors MoE accepted an unsupported layout: " + error);
    };
    write(path);
    expect_reject("self_attn.o_proj.weight");
    weights.emplace_back(output, rand_f32({H, H}, rng, 0.2f));
    write(path);
    model_io::LoadedModelRaw raw;
    if (!model_io::parse_safetensors_model_raw(path, 32, raw, &error)) throw std::runtime_error(error);
    if (raw.layers.size() != 1 || raw.layers.front().kind != 0 || raw.layers.front().q_bias.bytes().empty() ||
        raw.layers.front().q_norm.bytes().empty() || raw.layers.front().router_w.bytes().empty() ||
        raw.layers.front().o_proj.bytes().empty() || !raw.cfg.moe.norm_topk_prob ||
        !raw.lm_head_w.bytes().empty())
        throw std::runtime_error("Safetensors MoE must retain self-attention and the routed FFN in one layer");
    const auto& separate = raw.layers.front();
    if (separate.experts_gate_up.desc.dtype != DType::BF16 || separate.experts_down.desc.dtype != DType::BF16 ||
        !separate.q_proj.storage.empty())
        throw std::runtime_error("Safetensors must preserve expert dtypes and view aligned weights");
    {
        auto packed_weights = weights;
        std::erase_if(packed_weights, [&](const auto& entry) { return entry.first.starts_with(layer + "mlp.experts."); });
        packed_weights.emplace_back(layer + "mlp.experts.gate_up_proj", separate.experts_gate_up);
        packed_weights.emplace_back(layer + "mlp.experts.down_proj", separate.experts_down);
        const auto packed_path = (fixture.dir / "packed-experts.safetensors").string();
        if (!SafetensorsFile::write(packed_path, {}, packed_weights, &error)) throw std::runtime_error(error);
        model_io::LoadedModelRaw packed;
        if (!model_io::parse_safetensors_model_raw(packed_path, 32, packed, &error)) throw std::runtime_error(error);
        const auto& fused = packed.layers.front();
        if (!fused.experts_gate_up.storage.empty() || !fused.experts_down.storage.empty() ||
            fused.experts_gate_up.desc.dtype != DType::BF16 || fused.experts_down.desc.dtype != DType::BF16 ||
            !std::ranges::equal(fused.experts_gate_up.bytes(), separate.experts_gate_up.bytes()) ||
            !std::ranges::equal(fused.experts_down.bytes(), separate.experts_down.bytes()))
            throw std::runtime_error("Packed Safetensors should view the same typed expert bytes without repacking");
    }

    write_config("unknown_moe");
    {
        model_io::LoadedModelRaw generic_moe;
        if (!model_io::parse_safetensors_model_raw(path, 32, generic_moe, &error) || generic_moe.layers.empty() ||
            generic_moe.layers.front().router_w.bytes().empty())
            throw std::runtime_error("Standard-layout Safetensors MoE should load generically: " + error);
    }
    write_config("qwen3_moe", R"(,"sliding_window":16)");
    {
        model_io::LoadedModelRaw swa;
        if (!model_io::parse_safetensors_model_raw(path, 32, swa, &error) || swa.layers.empty() ||
            swa.layers.front().sliding_window != 16)
            throw std::runtime_error("Safetensors sliding_window should propagate to layers: " + error);
    }
    const auto check_window = [&](std::string_view arch, std::string_view extra, int expected) {
        write_config(arch, extra);
        model_io::LoadedModelRaw raw;
        if (!model_io::parse_safetensors_model_raw(path, 32, raw, &error) || raw.layers.empty() ||
            raw.layers.front().sliding_window != expected)
            throw std::runtime_error("Incorrect Safetensors window schedule for " + std::string(arch) + ": " + error);
    };
    check_window("qwen2", R"(,"sliding_window":16,"max_window_layers":0)", 0);
    check_window("qwen3", R"(,"use_sliding_window":true,"sliding_window":16)", 0);
    check_window("qwen2", R"(,"use_sliding_window":true,"max_window_layers":0)", 4096);
    check_window("qwen2", R"(,"use_sliding_window":false,"sliding_window":16,"max_window_layers":0)", 0);
    check_window("qwen3", R"(,"use_sliding_window":true,"sliding_window":16,"layer_types":["sliding_attention"])", 16);
    check_window("qwen2", R"(,"use_sliding_window":true,"max_window_layers":0,"layer_types":["full_attention"])", 0);
    check_window("smollm3", R"(,"use_sliding_window":true,"sliding_window":8)", 0);
    check_window("smollm3", R"(,"use_sliding_window":true,"sliding_window":8,"no_rope_layer_interval":1)", 8);
    check_window("smollm3", R"(,"sliding_window":8,"no_rope_layers":[0])", 0);
    check_window("smollm3", R"(,"use_sliding_window":true,"sliding_window":8,"no_rope_layers":[false])", 8);
    write_config("smollm3", R"(,"no_rope_layer_interval":0)");
    expect_reject("no_rope_layer_interval");
    write_config("llama4", R"(,"layer_types":[false])");
    expect_reject("layer_types");
    write_config("llama4", R"(,"no_rope_layers":[1,0])");
    expect_reject("no_rope_layers");
    check_window("gemma3_text", "", 4096);
    check_window("gemma3_text", R"(,"sliding_window_pattern":1,"sliding_window":8)", 0);
    check_window("gemma3_text", R"(,"sliding_window_pattern":1,"sliding_window":8,"layer_types":["sliding_attention"])", 8);
    check_window("olmo3", R"(,"sliding_window":null)", 0);
    check_window("gpt_oss", "", 128);
    write_config("gemma3_text", R"(,"sliding_window_pattern":0)");
    expect_reject("sliding_window_pattern");
    write_config("qwen2", R"(,"use_sliding_window":true,"max_window_layers":-1)");
    expect_reject("max_window_layers");
    write_config("qwen3_moe", R"(,"sliding_window":-4)");
    expect_reject("sliding_window");
    write_config("qwen3_moe", R"(,"partial_rotary_factor":2)");
    expect_reject("Invalid attention RoPE geometry");
    write_config("qwen3_moe", R"(,"partial_rotary_factor":0.01)");
    expect_reject("requires at least one pair");
    write_config("qwen3_moe", R"(,"rope_parameters":{"rope_type":"default","rope_theta":12345,"partial_rotary_factor":0})");
    {
        model_io::LoadedModelRaw no_rope;
        if (!model_io::parse_safetensors_model_raw(path, 32, no_rope, &error) ||
            no_rope.cfg.dense.rotary_dims() != 0 || no_rope.cfg.dense.rope_theta != 12345.0f)
            throw std::runtime_error("A zero rotary factor must disable RoPE");
    }
    {
        // Verify e8m0_to_f32 and pack_mxfp4_matrix_host (2D + 3D deinterleave) bit-for-bit against WeightCodec<MXFP4>.
        if (std::abs(e8m0_to_f32(127) - 1.0f) > 0.0f || std::abs(e8m0_to_f32(128) - 2.0f) > 0.0f ||
            std::abs(e8m0_to_f32(126) - 0.5f) > 0.0f || !std::isnan(e8m0_to_f32(255)))
            throw std::runtime_error("e8m0_to_f32 failed exponent boundary check");
        constexpr float fp4_lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        std::vector<uint8_t> blks(4 * 16), scls(4);
        for (size_t r = 0; r < 4; ++r) {
            scls[r] = static_cast<uint8_t>(125 + r);
            for (size_t b = 0; b < 16; ++b)
                blks[r * 16 + b] = static_cast<uint8_t>(((r * 3 + b * 2) & 15u) | ((((r * 5 + b * 2 + 1) & 15u)) << 4));
        }
        const auto packed = pack_mxfp4_matrix_host(blks, scls, {1, 4, 32}, true);
        if (packed.desc.dtype != DType::MXFP4 || packed.storage.size() != 4 * 17)
            throw std::runtime_error("pack_mxfp4_matrix_host unexpected shape or size");
        // Interleaved source rows [0, 1, 2, 3] -> deinterleaved destination rows [0, 2, 1, 3].
        constexpr int src_for_dst[4] = {0, 2, 1, 3};
        for (int dr = 0; dr < 4; ++dr) {
            const int sr = src_for_dst[dr];
            const float expected_scale = e8m0_to_f32(scls[static_cast<size_t>(sr)]);
            const uint8_t* dst_blk = packed.storage.data() + static_cast<size_t>(dr) * 17;
            for (int col = 0; col < 32; ++col) {
                const uint8_t byte = blks[static_cast<size_t>(sr) * 16 + static_cast<size_t>(col / 2)];
                const int nib = (col & 1) ? (byte >> 4) : (byte & 15);
                const float expected = fp4_lut[nib] * expected_scale;
                const float got = WeightCodec<DType::MXFP4>::value(dst_blk, col);
                if (std::abs(got - expected) > 1e-6f)
                    throw std::runtime_error("pack_mxfp4_matrix_host decoded value mismatch");
            }
        }
    }
    write_config("qwen3_moe");
#if defined(FUSIONRT_ENABLE_CUDA) || defined(FUSIONRT_ENABLE_VULKAN)
    weights.back().second = HostTensor({H, H}, DType::F32);
    write(zero_path);
    const std::vector<int32_t> prompt{1, 2, 3};
    auto check = [](const std::vector<float>& baseline, const std::vector<float>& zeroed) {
        if (baseline.size() != vocab || zeroed.size() != vocab)
            throw std::runtime_error("Safetensors MoE logits shape");
        double difference = 0;
        for (size_t i = 0; i < baseline.size(); ++i) {
            if (!std::isfinite(baseline[i]) || !std::isfinite(zeroed[i]))
                throw std::runtime_error("Safetensors MoE produced non-finite logits");
            difference += std::abs(baseline[i] - zeroed[i]);
        }
        if (difference < 1e-3) throw std::runtime_error("Safetensors MoE execution dropped the attention output");
    };
#endif
#ifdef FUSIONRT_ENABLE_CUDA
    {
        CudaContext ctx(0, 0, 32);
        for (bool fit : {false, true}) {
            FusionModel model(HybridModelConfig{});
            model.enable_auto_fit(fit);
            bool charged = false;
            try {
                (void)model.load_safetensors(ctx, path, &error, 32, ctx.info().total_vram_bytes);
            } catch (const std::runtime_error& e) {
                charged = std::string_view(e.what()).find("bytes") != std::string_view::npos;
            }
            if (!charged) throw std::runtime_error("CUDA load must charge attached device bytes");
        }
        {
            const auto original_profile = ctx.device_profile();
            auto capped_profile = original_profile;
            capped_profile.vram_total_mb /= 2;
            FusionModel model(HybridModelConfig{});
            model.set_device_profile(ctx, capped_profile);
            bool charged = false;
            try {
                (void)model.load_safetensors(ctx, path, &error, 32, 0, ctx.info().total_vram_bytes);
            } catch (const std::runtime_error& e) {
                charged = std::string_view(e.what()).find("bytes") != std::string_view::npos;
            }
            if (!charged) throw std::runtime_error("CUDA profile limit must charge resident attachments");
            ctx.set_device_profile(original_profile);
        }
        auto run = [&](const std::string& file) {
            FusionModel model(HybridModelConfig{});
            model.set_moe_gpu_experts(experts);
            if (!model.load_safetensors(ctx, file, &error, 32)) throw std::runtime_error(error);
            return model.forward_prefill_cuda(ctx, prompt, 0);
        };
        check(run(path), run(zero_path));
        FusionModel leased(HybridModelConfig{});
        if (!leased.load_safetensors(ctx, path, &error, 32)) throw std::runtime_error(error);
        GenerationStats stats;
        auto turn = leased.serve_cuda_steps(ctx, prompt, 8, false, stats, {});
        if (turn() != GenerationProgress::more)
            throw std::runtime_error("Expected a suspended CUDA request holding a lease");
        const auto expect_active_lease_rejection = [](const auto& load) {
            try { load(); } catch (const std::logic_error& e) {
                if (std::string_view(e.what()).find("active requests") != std::string_view::npos) return;
                throw;
            }
            throw std::runtime_error("CUDA model replacement must reject active requests");
        };
        expect_active_lease_rejection([&] { leased.init_synthetic(ctx); });
        expect_active_lease_rejection([&] { (void)leased.load_gguf(ctx, path); });
        expect_active_lease_rejection([&] { (void)leased.load_safetensors(ctx, path); });
        while (turn() == GenerationProgress::more) {}
        if (stats.generated_tokens != 8) throw std::runtime_error("Rejected model replacement must leave the turn intact");
    }
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
    {
        VkContext ctx(0, 16, 32);
        auto run = [&](const std::string& file) {
            FusionModel model(HybridModelConfig{});
            model.set_moe_gpu_experts(ctx, experts);
            if (!model.load_safetensors_vulkan(ctx, file, &error, 32)) throw std::runtime_error(error);
            return model.forward_prefill_vulkan(ctx, prompt, 0);
        };
        check(run(path), run(zero_path));
    }
#endif
    std::cout << "  [PASS] Safetensors MoE retains self-attention and rejects unsupported layouts\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
#include "test_cuda_prefill_rows.inc"

void test_cuda_gemma4_gguf() {
    constexpr int layers = 4, hidden = 64, vocab = 64, nq = 4, window = 32, seq = 136, ple = 64;
    constexpr float cap = 0.5f;
    struct Fixture {
        std::filesystem::path path = "test-gemma4.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    const std::vector<bool> swa{true, false, true, false};
    const std::vector<uint32_t> ff{64, 96, 128, 96};
    std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("gemma4")}, {"gemma4.block_count", uint32_t{layers}},
        {"gemma4.embedding_length", uint32_t{hidden}}, {"gemma4.attention.head_count", uint32_t{nq}},
        {"gemma4.attention.head_count_kv", std::vector<uint32_t>{2, 1, 0, 0}},
        {"gemma4.attention.key_length", uint32_t{512}}, {"gemma4.attention.key_length_swa", uint32_t{256}},
        {"gemma4.attention.sliding_window", uint32_t{window}},
        {"gemma4.attention.sliding_window_pattern", swa}, {"gemma4.attention.shared_kv_layers", uint32_t{2}},
        {"gemma4.rope.freq_base", 1000000.0f}, {"gemma4.rope.freq_base_swa", 10000.0f},
        {"gemma4.feed_forward_length", ff}, {"gemma4.final_logit_softcapping", cap},
        {"gemma4.embedding_length_per_layer_input", uint32_t{ple}}
    };

    std::mt19937_64 rng(391);
    auto output_factors = make_ones_f32({256});
    output_factors.data<float>()[255] = 1.0e9f;
    HostTensor ple_tokens({vocab, layers * ple}, DType::Q5_K);
    for (int id = 0; id < vocab; ++id) {
        auto& block = ple_tokens.data<BlockQ5_K>()[id];
        block.d = fp32_to_fp16(0.00004f);
        block.dmin = fp32_to_fp16(0.0003f);
        for (auto& x : block.scales) x = static_cast<uint8_t>(rng());
        for (auto& x : block.qh) x = static_cast<uint8_t>(rng());
        for (auto& x : block.qs) x = static_cast<uint8_t>(rng());
    }
    HostTensor ple_model({layers * ple, hidden}, DType::BF16);
    const auto source = rand_f32({layers * ple, hidden}, rng, 0.035f);
    convert_f32_to_bf16(source.data<float>(), ple_model.data<uint16_t>(), source.desc.numel());
    std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", rand_f32({vocab, hidden}, rng, 0.1f)},
        {"output_norm.weight", make_ones_f32({hidden})},
        {"rope_freqs.weight", std::move(output_factors)},
        {"per_layer_token_embd.weight", std::move(ple_tokens)},
        {"per_layer_model_proj.weight", std::move(ple_model)},
        {"per_layer_proj_norm.weight", make_ones_f32({ple})}
    };
    for (int i = 0; i < layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const int hd = swa[i] ? 256 : 512, kv_heads = swa[i] ? 2 : 1;
        const int width = static_cast<int>(ff[i]);
        auto matrix = [&](const char* name, int r, int c) {
            auto weight = rand_f32({r, c}, rng, 0.035f);
            if (i == 0 && (std::string_view(name) == "inp_gate.weight" || std::string_view(name) == "proj.weight")) {
                std::vector<uint16_t> bf16(r * c);
                convert_f32_to_bf16(weight.data<float>(), bf16.data(), r * c);
                convert_bf16_to_f32(bf16.data(), weight.data<float>(), r * c);
            }
            weights.emplace_back(p + name, std::move(weight));
        };
        auto norm = [&](const char* name, int n, float value = 1.0f) {
            auto weight = make_ones_f32({n});
            for (int j = 0; j < n; ++j) weight.data<float>()[j] = value;
            weights.emplace_back(p + name, std::move(weight));
        };
        norm("attn_norm.weight", hidden);
        norm("attn_q_norm.weight", hd);
        if (i < 2) {
            matrix("attn_k.weight", kv_heads * hd, hidden);
            if (swa[i]) matrix("attn_v.weight", kv_heads * hd, hidden);
            norm("attn_k_norm.weight", hd);
        }
        matrix("attn_q.weight", nq * hd, hidden);
        matrix("attn_output.weight", hidden, nq * hd);
        norm("post_attention_norm.weight", hidden, 0.35f);
        norm("ffn_norm.weight", hidden);
        matrix("ffn_gate.weight", width, hidden);
        matrix("ffn_up.weight", width, hidden);
        matrix("ffn_down.weight", hidden, width);
        norm("post_ffw_norm.weight", hidden, 0.25f);
        matrix("inp_gate.weight", ple, hidden);
        matrix("proj.weight", hidden, ple);
        norm("post_norm.weight", hidden, 0.13f);
        norm("layer_output_scale.weight", 1, 0.9f);
    }
    CudaContext ctx(0, 0, 64);
    FusionModel model(HybridModelConfig{});
    std::string err;
    if (!GgufFile::write_v3(fixture.path.string(), meta, weights, &err) ||
        !model.load_gguf(ctx, fixture.path.string(), &err, 160)) {
        throw std::runtime_error("Gemma 4 GGUF load: " + err);
    }
    const auto& loaded = model.dense_layers();
    if (model.config().embed_scale != 8.0f || model.config().final_logit_softcapping != cap ||
        loaded.size() != layers || loaded[0].cfg.head_dim != 256 ||
        loaded[0].sliding_window != window || loaded[0].rope_factors.data ||
        loaded[1].cfg.head_dim != 512 || loaded[1].v_proj.data || !loaded[1].rope_factors.data ||
        loaded[2].kv_source_layer != 0 || loaded[3].kv_source_layer != 1 ||
        loaded[2].k_proj.data || loaded[3].v_proj.data || !loaded[3].ffn_post_norm_w.data ||
        !loaded[3].ple_gate.data || !loaded[3].ple_post_norm.data || loaded[3].output_scale != 0.9f) {
        throw std::runtime_error("Gemma 4 GGUF layer wiring");
    }

    if (loaded[0].ple_gate.dtype != DType::BF16 || loaded[0].ple_projection.dtype != DType::BF16 ||
        loaded[1].ple_gate.dtype != DType::F32 || loaded[1].ple_projection.dtype != DType::F32)
        throw std::runtime_error("PLE loader must narrow only exactly representable weights");
    std::vector<int32_t> prompt(seq);
    for (auto& token : prompt) token = static_cast<int32_t>(rng() % vocab);
    const int prefill_batch = ctx.prefill_batch();
    ctx.set_prefill_batch(8);
    const auto batched = model.forward_prefill_cuda(ctx, prompt, 0, false);
    ctx.set_prefill_batch(prefill_batch);
    const size_t expected_kv_bytes = 2 * 2 * kKvPageTokens * (2 * 256 + 512) * sizeof(float);
    if (model.cuda_cache_memory().kv_bytes != expected_kv_bytes) {
        throw std::runtime_error("Gemma 4 shared layers allocated their own KV pages");
    }
    model.reset_kv_and_state(ctx);
    std::vector<float> sequential;
    for (int i = 0; i < seq; ++i) sequential = model.forward_token_cuda(ctx, prompt[i], i, false);
    double squared_error = 0.0, squared_ref = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double diff = batched[i] - sequential[i];
        squared_error += diff * diff;
        squared_ref += double(sequential[i]) * sequential[i];
        if (std::abs(batched[i]) > cap) throw std::runtime_error("Gemma 4 logits exceed softcap");
    }
    const double rel_l2 = std::sqrt(squared_error / squared_ref);
    if (!(rel_l2 < 1e-5)) throw std::runtime_error("Gemma 4 batched/sequential rel_l2: " + std::to_string(rel_l2));
    model.reset_kv_and_state(ctx);
    const auto optimized = model.forward_prefill_cuda(ctx, prompt, 0);
    expect_close(optimized, {batched.begin(), batched.end()}, 3e-4, 3e-4, "Gemma 4 optimized prefill");

    const auto eager = model.generate_cuda(ctx, prompt, 16, true, false);
    const auto graph = model.generate_cuda(ctx, prompt, 16, true, true);
    if (eager != graph || graph.size() != seq + 16) {
        throw std::runtime_error("Gemma 4 CUDA Graph/eager tokens differ");
    }
    test_cuda_prefill_rows(model, ctx, prompt);
    std::cout << "  [PASS] Gemma 4 four-layer GGUF, prefill rel_l2=" << rel_l2
              << ", Graph/eager 16/16 tokens, shared KV bytes=" << expected_kv_bytes << "\n";
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
static void test_wave_d_gqa_bias(CudaContext& ctx) {
    constexpr int hd = 64, nq = 2, capacity = 2 * kKvPageTokens;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(604);
    double max_relative = 0;
    for (const bool gated : {false, true}) {
        const int q_cols = nq * hd * (gated ? 2 : 1);
        const int stride = q_cols + 2 * hd + 8;
        const auto data = rand_f32({3, stride}, rng);
        const auto input = arena.alloc_tensor({3, stride}, DType::F32);
        auto output = arena.alloc_tensor({3, nq * hd}, DType::F32);
        auto pos = arena.alloc_tensor({2}, DType::I32);
        std::vector<CudaDenseGQALayer> layers(1);
        auto& layer = layers[0];
        layer.cfg.num_attention_heads = nq;
        layer.cfg.num_key_value_heads = 1;
        layer.cfg.head_dim = hd;
        layer.q_bias = ctx.upload(rand_f32({q_cols}, rng), false);
        layer.k_bias = ctx.upload(rand_f32({hd}, rng), false);
        layer.v_bias = ctx.upload(rand_f32({hd}, rng), false);
        layer.q_norm_w = ctx.upload(make_ones_f32({hd}), false);
        layer.k_norm_w = layer.q_norm_w;
        layer.v_norm = !gated;

        MiniGraph ir;
        ir.hidden_size = stride;
        ir.input_value = ir.new_value(stride, "projections");
        ir.output_value = ir.new_value(nq * hd, "attention");
        IRNode node;
        node.op = OpKind::GQA_ATTN_BLOCK;
        node.inputs = {ir.input_value, ir.input_value, ir.input_value};
        node.input_offsets = {0, q_cols, q_cols + hd};
        node.out = ir.output_value;
        node.output_cols = nq * hd;
        node.layer_index = 0;
        node.attention = {nq, 1, hd, hd / 2, capacity, 10000.f, gated, true,
                          &layer.q_norm_w, &layer.k_norm_w};
        ir.add_node(std::move(node));
        CudaIRWorkspace ws(ir);
        const CudaIRSegment segment{0, 1, ir.input_value, ir.output_value, &output};

        for (const auto dtype : {DType::F32, DType::F16, DType::BF16, DType::F8_E4M3, DType::Q8_0, DType::K8V4, DType::K4V4}) {
            const auto cache_mark = arena.mark();
            std::vector<CudaKvView> eager{make_cuda_kv_view(arena, dtype, capacity, 1, hd)};
            std::vector<CudaKvView> captured{make_cuda_kv_view(arena, dtype, capacity, 1, hd)};
            CudaKvPool pool;
            CudaKvPool::Table eager_pages, graph_pages;
            pool.ensure(ctx, eager, eager_pages, 0, capacity);
            pool.ensure(ctx, captured, graph_pages, 0, capacity);
            const auto reset_input = [&] {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(input.ptr(), data.storage.data(), data.storage.size(),
                                                    cudaMemcpyHostToDevice, ctx.stream()));
            };
            const auto run = [&](const auto& kv, int rows, int position, const int* dev, bool fused) {
                execute_ir_graph_cuda(ir, ws, ctx, input, {}, output, rows, position, position, dev,
                    dev ? dev + 1 : nullptr, layers, {}, kv, {}, {}, fused,
                    nullptr, nullptr, nullptr, false, false, &segment);
            };
            auto compare = [&](const HostTensor& expected, int rows) {
                const auto actual = ctx.download(output);
                const auto n = static_cast<size_t>(rows * nq * hd);
                const double rel = codec_rel_l2({actual.data<float>(), n}, {expected.data<float>(), n});
                if (!(rel < 1e-5)) throw std::runtime_error("Fused GQA bias changed attention output");
                max_relative = std::max(max_relative, rel);
            };
            reset_input();
            run(eager, 3, 0, nullptr, false);
            const auto expected = ctx.download(output);
            reset_input();
            run(captured, 3, 0, nullptr, true);
            compare(expected, 3);

            {
                CudaGraphExec graph;
                graph.capture(ctx.stream(), [&] { run(captured, 1, 3, pos.ptr<int>(), true); });
                for (int step : {3, 4}) {
                    reset_input();
                    run(eager, 1, step, nullptr, false);
                    const auto ref = ctx.download(output);
                    reset_input();
                    const int args[] = {step, step + 1};
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pos.ptr(), args, sizeof(args), cudaMemcpyHostToDevice, ctx.stream()));
                    graph.launch(ctx.stream());
                    compare(ref, 1);
                }
            }
            pool.release();
            arena.reset(cache_mark);
        }
        arena.reset(mark);
    }
    std::cout << "  [PASS] Wave D GQA fused bias, gated Q and Graph replay across 4 KV formats, relative L2="
              << max_relative << '\n';
}

static void test_resident_upload_plan(CudaContext& ctx) {
    const auto rewind = ctx.scratch_arena().scoped_rewind();
    model_io::LoadedModelRaw raw;
    raw.layers.resize(4);
    std::array pools{std::make_shared<CudaMoePool>(), std::make_shared<CudaMoePool>()};
    std::vector<resident_upload::PoolAssign> assignments(raw.layers.size());
    for (auto& pool : pools) {
        pool->layers.resize(2);
        pool->l1_slots = 2;
        pool->unit_gate = pool->unit_down = sizeof(float);
        pool->gpu_gate_up_w = ctx.scratch_arena().alloc_tensor({2}, DType::F32);
        pool->gpu_down_w = ctx.scratch_arena().alloc_tensor({2}, DType::F32);
    }
    for (int i = 0; i < 4; ++i) {
        auto& layer = raw.layers[i];
        layer.router_w = HostTensor({2, 1}, DType::F32);
        HostTensor weights({2, 1, 1}, DType::F32);
        layer.expert_store = std::make_shared<ExpertStore>(weights, HostTensor{}, weights);
        assignments[i].pool = pools[i % 2];
        assignments[i].pool_layer = i / 2;
        assignments[i].slot_assignment = {1 - i / 2};
    }
    const std::vector<std::vector<int32_t>> ranks(4, {1, 0});
    const auto plan = resident_upload::plan_resident_upload(raw, pools, assignments, ranks);
    if (plan.copies.size() != 8) throw std::runtime_error("Resident upload lost a pool or projection");
    for (int i = 0; i < 4; ++i) {
        const auto& pool = *assignments[i].pool;
        const auto* destination = pool.gpu_down_w.ptr<uint8_t>() + (1 - i / 2) * sizeof(float);
        const auto* source = raw.layers[i].expert_store->expert(2, 1).values;
        if (std::ranges::none_of(plan.copies, [&](const auto& copy) {
                return copy.destination == destination && copy.source.values == source;
            })) throw std::runtime_error("Resident upload changed the rank-to-slot map");
    }
    assignments.back().slot_assignment.clear();
    if (!resident_upload::plan_resident_upload(raw, pools, assignments, ranks).copies.empty())
        throw std::runtime_error("Incomplete resident plan must fall back for all pools");
}

static void test_cuda_decode_upload_during_capture(CudaContext& ctx) {
    using Clock = std::chrono::steady_clock;
    const auto device = ctx.activate();
    const auto mark = ctx.scratch_arena().scoped_rewind();
    HostTensor weights({2, 1, 1}, DType::F32);
    weights.data<float>()[0] = 1.f;
    weights.data<float>()[1] = 2.f;
    CudaSparseMoELayer layer;
    layer.expert_store = std::make_shared<ExpertStore>(weights, HostTensor{}, weights);
    CudaMoePool pool;
    FUSIONRT_CUDA_CHECK(cudaGetDevice(&pool.device_id));
    FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&pool.swap_stream, cudaStreamNonBlocking));
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&pool.swap_done_ev, cudaEventDisableTiming));
    pool.readonly_cache = std::make_shared<CudaExpertCache>(ctx);
    pool.l1_slots = 1;
    pool.unit_gate = sizeof(float);
    pool.gpu_gate_up_w = ctx.upload(weights, false);
    pool.layers.resize(1);
    pool.layers.front().layer = &layer;
    pool.pending_commits.resize(1);
    auto& commit = pool.pending_commits.front();
    commit.pool_layer = commit.slot = commit.expert = 0;
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    pool.ensure_prefill_issuer();
    auto submit = [&] {
        {
            std::lock_guard lock(pool.prefill_mu_);
            pool.decode_upload_queued_ = true;
        }
        pool.prefill_cv_.notify_all();
    };
    auto complete = [&] {
        if (!pool.decode_upload_submitted(true)) throw std::runtime_error("Missing decode upload");
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(pool.swap_done_ev));
    };
    // Fill every staging slot. Even completed transfers leave busy=true until
    // acquire queries the slot's event. This forces the original failing call.
    for (size_t i = 0; i < CudaExpertCache::slot_count; ++i) {
        submit();
        complete();
    }
    commit.expert = 1;
    CudaGraphExec graph;
    graph.capture(ctx.stream(), [&] {
        auto* marker = pool.gpu_gate_up_w.ptr<float>() + 1;
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(marker, 0, sizeof(float), ctx.stream()));
        submit();
        // First observe dequeue: a delayed thread must not count as a pass.
        const auto deadline = Clock::now() + std::chrono::seconds(3);
        for (;;) {
            {
                std::lock_guard lock(pool.prefill_mu_);
                if (!pool.decode_upload_queued_) break;
            }
            if (Clock::now() >= deadline) throw std::runtime_error("Decode issuer did not dequeue");
            std::this_thread::yield();
        }
        // Never join the issuer inside the capture. A completed or failed
        // submission here means it entered CUDA without the submission guard.
        std::unique_lock lock(pool.prefill_mu_);
        if (pool.prefill_cv_.wait_for(lock, std::chrono::milliseconds(50),
                                      [&] { return !pool.prefill_issuer_busy_; }))
            throw std::runtime_error("Decode issuer crossed active graph capture: " + pool.prefill_issuer_err_);
    });
    complete();
    graph.launch(ctx.stream());
    const auto output = ctx.download(pool.gpu_gate_up_w);
    if (output.data<float>()[0] != 2.f || output.data<float>()[1] != 0.f)
        throw std::runtime_error("Decode DMA or graph replay lost its write");
}

static void test_moe_residual_order(CudaContext& ctx) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    HostTensor ids({2}, DType::I32), slots({2}, DType::I32), weights({2}, DType::F32);
    ids.data<int32_t>()[0] = slots.data<int32_t>()[0] = 0;
    ids.data<int32_t>()[1] = 1;
    slots.data<int32_t>()[1] = -1;
    std::fill_n(weights.data<float>(), 2, 0.5f);
    const auto routes = ctx.upload(ids, false), map = ctx.upload(slots, false), scores = ctx.upload(weights, false);
    // Two half-ULP contributions survive together but round away separately at 1.
    constexpr float half_ulp = 0x1p-24f;
    for (int width : {4, 5}) { // float4 fast path and scalar fallback
        cuda_ops::MoeAsyncRingState ring;
        if (!ring.init(1, width, 2, ctx.stream())) throw std::runtime_error("MoE test ring allocation failed");
        HostTensor hot({width}, DType::F32);
        std::fill_n(hot.data<float>(), width, half_ulp);
        auto gpu = ctx.upload(hot, false), residual = ctx.upload(make_ones_f32({width}), false);
        ring.launch_dispatch(0, 2, map.ptr<int32_t>(), routes.ptr<int32_t>(), scores.ptr<float>(),
                             gpu.ptr<float>(), 1, 2, ctx.stream());
        ctx.synchronize();
        std::fill_n(ring.host_cpu_out(0), width, half_ulp);
        ring.launch_merge_out(0, gpu.ptr<float>(), residual.ptr<float>(), width, true, true, ctx.stream());
        const auto result = ctx.download(residual);
        if (std::count(result.data<float>(), result.data<float>() + width, 1.f + 2 * half_ulp) != width)
            throw std::runtime_error("MoE residual rounded before cold experts were merged");
    }
}

static void test_elastic_two_tier_l2_and_swap_recycling() {
    auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return;
    }

    constexpr int kLayers = 1;
    constexpr int kCandExperts = 2 * ElasticPinnedL2::kSlabSlots;  // 128 pinned + 128 anon
    constexpr int kTestSpares = 3;
    constexpr int kExperts = kCandExperts + 32;
    // Keep each plane 64-byte aligned even at an odd OS-page split.
    const auto desc = Tensor::make_contiguous({kExperts, 4, 256}, DType::Q4_K, Backend::CPU);
    auto bytes = std::make_shared<std::vector<uint8_t>>(desc.nbytes());
    for (size_t i = 0; i < bytes->size(); ++i) {
        (*bytes)[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xffu);
    }
    auto synth = HostTensor::mapped(desc, {bytes, bytes->data()}, bytes->size());
    const auto store = ExpertStore::from_mapped(synth, {}, synth);
    require(static_cast<bool>(store), "Failed to create synthetic ExpertStore for two-tier L2 test");
    const size_t unit_plane = store->expert_bytes(0);
    const size_t unit = unit_plane * 2;

    std::vector<PinL2Candidate> cands;
    cands.reserve(kCandExperts);
    for (int e = 0; e < kCandExperts; ++e) {
        cands.push_back({0, e, e < ElasticPinnedL2::kSlabSlots ? 0 : 1, -1, static_cast<double>(kCandExperts - e)});
    }

    const size_t pinned_cap = static_cast<size_t>(ElasticPinnedL2::kSlabSlots + kTestSpares) * unit;
    const size_t total_cap = static_cast<size_t>(kCandExperts + kTestSpares) * unit;

    const size_t floor = compute_pin_l2_floor_bytes(0);
    const size_t anon_floor = std::min(floor, compute_pageable_l2_floor_bytes(0));
    const size_t recovered = floor + total_cap + ElasticPinnedL2::kSlabSlots * unit;
    const size_t first_slab = ElasticPinnedL2::kSlabSlots * unit;
    const PinL2Share share{first_slab, total_cap - first_slab, first_slab,
                           total_cap - first_slab, total_cap, kTestSpares};
    std::atomic<size_t> available{recovered};
    auto budget = std::make_shared<PinL2HostBudget>();
    budget->available = [&available] { return available.load(); };
    budget->wddm = true;
    // NON_LOCAL reports remaining capacity, including the separate physical
    // page charge of the swap allocation. A constant sample would grant those
    // same pages again to the next slab after recovery.
    const auto initial_pins = cuda_pinned_host_usage().live_bytes;
    const auto window = cuda_host_page_span(kTestSpares * unit) +
                        cuda_host_page_span(ElasticPinnedL2::kSlabSlots * unit);
    budget->nonlocal_room = [initial_pins, window](int, bool) {
        const auto used = cuda_pinned_host_usage().live_bytes;
        return window - std::min(window, used - std::min(used, initial_pins));
    };

    ElasticPinnedL2 l2;
    // Keep a replica refill pending while the foreground rotates a different
    // expert. Only the worker's destinations must be excluded from swap-back.
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
             pinned_cap, pinned_cap, share, budget);
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.has(0, 0) && !l2.has(0, kCandExperts - 1), "Expected a partial replica set");
    l2.begin_foreground_prefill();
    require(l2.refill(cands) && l2.packing(), "Expected a pending replica refill");
    require(l2.acquire_swap_spare(kCandExperts - 1) < 0 && l2.acquire_swap_spare(0) < 0,
            "Refill destinations and existing replicas must not be overwritten");
    const auto spare = l2.acquire_swap_spare(kCandExperts);
    require(spare >= 0, "Unrelated refill must not disable resident expert exchange");
    for (size_t plane : {0u, 2u}) {
        std::memcpy(l2.writable_ptr(spare, plane), bytes->data() + kCandExperts * unit_plane, unit_plane);
    }
    l2.commit_swap(0, kCandExperts, spare, 0, 0, l2.slot_of(0, 0));
    l2.reclaim_quarantined_spares();
    l2.end_foreground_prefill();
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.has(0, kCandExperts - 1), "Pending replica was lost");
    require(l2.slot_of(0, kCandExperts) == spare && !l2.has(0, 0), "Refill clobbered swap-back");
    l2.release();
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
             pinned_cap, total_cap, share, budget);
    require(l2.enabled(), "Two-tier fixture must start with a usable budget");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts, "Two-tier L2 must populate both pinned and anonymous slabs");

    int pinned_hits = 0;
    int anon_hits = 0;
    int slab_starts_checked = 0;
    int promo_e = -1;
    int32_t promo_slot = -1;
    int anon_e = -1;
    int32_t anon_slot = -1;
    std::vector<int32_t> all_cands(kCandExperts);
    for (int e = 0; e < kCandExperts; ++e) {
        all_cands[static_cast<size_t>(e)] = e;
        const int32_t s = l2.slot_of(0, e);
        require(s >= 0, "Every candidate expert must be mapped in two-tier L2");
        size_t tail = 0;
        const uint8_t* g_ptr = l2.ptr(0, e, 0, &tail, /*require_pinned=*/true);
        if (g_ptr != nullptr) {
            ++pinned_hits;
            if (promo_e < 0) {
                promo_e = e;
                promo_slot = s;
            }
        } else {
            g_ptr = l2.ptr(0, e, 0, &tail, /*require_pinned=*/false);
            require(g_ptr != nullptr,
                    "Anonymous CPU-L2 slot must still be readable without require_pinned");
            ++anon_hits;
            if (anon_e < 0) {
                anon_e = e;
                anon_slot = s;
            }
        }
        if (tail == static_cast<size_t>(ElasticPinnedL2::kSlabSlots - 1)) {
            const uint8_t* d_ptr = l2.ptr(0, e, 2, nullptr, /*require_pinned=*/false);
            require(reinterpret_cast<uintptr_t>(g_ptr) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(d_ptr) % 64 == 0,
                    "Single-alloc slab plane bases must be 64-byte aligned");
            ++slab_starts_checked;
        }
    }
    require(slab_starts_checked == 2,
            "Both pinned and anonymous slabs must publish exact kSlabSlots tail counts");
    require(pinned_hits == ElasticPinnedL2::kSlabSlots && anon_hits == ElasticPinnedL2::kSlabSlots,
            "Two-tier L2 must split candidate slabs cleanly between pinned and anonymous RAM");
    require(promo_e >= 0 && promo_slot >= 0 && l2.is_slot_pinned(promo_slot) &&
            anon_e >= 0 && anon_slot >= 0 && !l2.is_slot_pinned(anon_slot),
            "Two-tier L2 must expose both pinned and anonymous slot classifications");

    std::vector<int32_t> scratch_map;
    CpuMoeL2Slabs slabs{};
    require(l2.fill_cpu_slabs(0, all_cands, nullptr, {}, scratch_map, slabs, /*allow_partial=*/false),
            "fill_cpu_slabs must serve both pinned and anonymous CPU-L2 slots");
    require(slabs.expert_to_l2_slot[promo_e] >= 0 && slabs.expert_to_l2_slot[anon_e] >= 0,
            "fill_cpu_slabs map must include both pinned and anonymous expert slots");

    // Exhaustion, exclusive swap-back commit, quarantine, and quiescent reclaim.
    std::vector<int32_t> spares;
    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(kTestSpares),
            "Two-tier L2 must reserve the configured return wave");
    const int32_t dst_slot = spares.back();
    spares.pop_back();
    for (const int32_t sp : spares) l2.release_unused_swap_spare(sp);
    spares.clear();

    uint8_t* dst_g = l2.writable_ptr(dst_slot, 0);
    uint8_t* dst_d = l2.writable_ptr(dst_slot, 2);
    require(dst_g != nullptr && dst_d != nullptr, "Spare slot must expose writable DMA-pinned pointers");
    std::memset(dst_g, 0x5a, unit_plane);
    std::memset(dst_d, 0xa5, unit_plane);

    constexpr int kVictimE = kCandExperts;
    require(!l2.has(0, kVictimE), "Victim expert must start unmapped in L2");
    const auto* leased_gate = l2.ptr(0, promo_e, 0);
    const auto* leased_down = l2.ptr(0, promo_e, 2);
    l2.commit_swap(0, kVictimE, dst_slot, 0, promo_e, promo_slot);
    require(leased_gate && leased_down && l2.slot_ptr(promo_slot, 0) == leased_gate &&
            l2.slot_ptr(promo_slot, 2) == leased_down,
            "Prefetch must retain both physical planes across a concurrent expert remap");
    require(l2.slot_of(0, kVictimE) == dst_slot, "Victim expert must publish into dst_slot");
    require(!l2.has(0, promo_e), "Promoted expert must be unmapped from L2 on commit_swap");
    const uint8_t* victim_g = l2.ptr(0, kVictimE, 0, nullptr, /*require_pinned=*/true);
    require(victim_g != nullptr && victim_g[0] == 0x5a && victim_g[unit_plane - 1] == 0x5a,
            "Victim expert bytes written via writable_ptr must be visible through ptr()");

    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(kTestSpares - 1),
            "Quarantined src_slot must not be re-acquired before reclaim_quarantined_spares()");
    for (const int32_t sp : spares) l2.release_unused_swap_spare(sp);
    spares.clear();

    l2.reclaim_quarantined_spares(promo_slot);
    const auto other_spare = l2.acquire_swap_spare();
    require(other_spare >= 0 && other_spare != promo_slot, "Prefetch lease must prevent recycling a live H2D source");
    l2.release_unused_swap_spare(other_spare);
    l2.reclaim_quarantined_spares();
    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(kTestSpares),
            "reclaim_quarantined_spares must conserve all swap spare slots");
    bool found_recycled = false;
    for (const int32_t sp : spares) {
        if (sp == promo_slot) found_recycled = true;
        l2.release_unused_swap_spare(sp);
    }
    spares.clear();
    require(found_recycled, "Recycled promo_slot must reappear after reclaim_quarantined_spares()");

    // R247 quarantine_demotions_: promote from anonymous CPU-L2 slot while evicting
    // into a pinned spare; victim stays live in dem_dst until quiescent reclaim copies
    // dem_dst -> anon_slot and returns dem_dst to swap_free_slots_.
    const int32_t dem_dst = l2.acquire_swap_spare();
    require(dem_dst >= 0 && l2.is_slot_pinned(dem_dst),
            "Demotion test must acquire a DMA-pinned swap spare slot");
    uint8_t* dem_dst_g = l2.writable_ptr(dem_dst, 0);
    uint8_t* dem_dst_d = l2.writable_ptr(dem_dst, 2);
    require(dem_dst_g != nullptr && dem_dst_d != nullptr,
            "Demotion spare slot must expose writable DMA-pinned pointers");
    std::memset(dem_dst_g, 0x3c, unit_plane);
    std::memset(dem_dst_d, 0xc3, unit_plane);

    constexpr int kDemVictimE = kCandExperts + 1;
    require(!l2.has(0, kDemVictimE), "Demotion victim expert must start unmapped in L2");
    require(!l2.is_slot_pinned(anon_slot), "Demotion source slot must be anonymous CPU-L2");
    l2.commit_swap(0, kDemVictimE, dem_dst, 0, anon_e, anon_slot);
    require(l2.slot_of(0, kDemVictimE) == dem_dst,
            "Demotion victim must be immediately live in pinned dem_dst");
    require(!l2.has(0, anon_e), "Promoted anonymous expert must be unmapped on commit_swap");
    const uint8_t* dem_live_g = l2.ptr(0, kDemVictimE, 0, nullptr, /*require_pinned=*/true);
    require(dem_live_g != nullptr && dem_live_g[0] == 0x3c && dem_live_g[unit_plane - 1] == 0x3c,
            "Demotion victim bytes must be readable from pinned dem_dst before reclaim");

    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(kTestSpares - 1),
            "Demotion spare dem_dst must remain busy before reclaim_quarantined_spares()");
    for (const int32_t sp : spares) l2.release_unused_swap_spare(sp);
    spares.clear();

    l2.reclaim_quarantined_spares(dem_dst);
    require(l2.slot_of(0, kDemVictimE) == dem_dst,
            "A pending demotion must keep the prefetched victim mapped until H2D retires");
    l2.reclaim_quarantined_spares();
    require(l2.slot_of(0, kDemVictimE) == anon_slot,
            "reclaim_quarantined_spares must move demoted victim into anon_slot");
    require(l2.ptr(0, kDemVictimE, 0, nullptr, /*require_pinned=*/true) == nullptr,
            "Demoted victim must reside in anonymous CPU-L2 after reclaim");
    const uint8_t* dem_g = l2.ptr(0, kDemVictimE, 0, nullptr, /*require_pinned=*/false);
    const uint8_t* dem_d = l2.ptr(0, kDemVictimE, 2, nullptr, /*require_pinned=*/false);
    require(dem_g != nullptr && dem_g[0] == 0x3c && dem_g[unit_plane - 1] == 0x3c &&
            dem_d != nullptr && dem_d[0] == 0xc3 && dem_d[unit_plane - 1] == 0xc3,
            "Demoted victim bytes must match across gate and down planes after reclaim");

    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(kTestSpares),
            "reclaim_quarantined_spares must return dem_dst to swap_free_slots_");
    bool found_dem_dst = false;
    for (const int32_t sp : spares) {
        if (sp == dem_dst) found_dem_dst = true;
        l2.release_unused_swap_spare(sp);
    }
    spares.clear();
    require(found_dem_dst, "Demotion spare dem_dst must return to swap_free_slots_ after reclaim");

    // Anonymous tail slab uses the lower pageable floor; pinned slab and swap_spare_slab_ remain intact
    // until free RAM drops further under the pinned floor.
    if (anon_floor > 0) {
        if (anon_floor < floor) {
            const size_t freed_above_anon = l2.trim_if_pressured(anon_floor + 1, /*force_simulated=*/true);
            require(freed_above_anon == 0 && l2.ready_slots() == kCandExperts,
                    "trim_if_pressured must not trim anonymous tail slabs above anon_floor");
            require(!l2.has(0, anon_e) && l2.slot_of(0, kDemVictimE) == anon_slot,
                    "Anonymous experts must remain mapped when avail is between anon_floor and floor");
        }

        l2.trim_if_pressured(anon_floor - 1, /*force_simulated=*/true);
        require(l2.ready_slots() == ElasticPinnedL2::kSlabSlots,
                "trim_if_pressured must free anonymous tail slab before touching pinned slabs");
        require(!l2.has(0, anon_e) && !l2.has(0, kDemVictimE),
                "Anonymous experts must be unmapped after tail trim");
        require(l2.slot_of(0, kVictimE) == dst_slot, "Victim in swap_spare_slab_ must survive tail trim");

        // Recover with current L1 placement: keep the surviving victim, read
        // only the missing half and never republish either promoted expert.
        auto current = cands;
        current[promo_e].e = kVictimE;
        current[anon_e].e = kDemVictimE;
        require(l2.target_slots() == l2.ready_slots() && l2.maintenance_due() && l2.refill(current),
                "A pressure-trimmed L2 must be able to refill without restarting the model");
        while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(l2.ready_slots() == kCandExperts && !l2.maintenance_due() && !l2.refill(current),
                "A full cache must not requeue reads at every boundary");
        require(l2.ptr(0, kVictimE, 0) == victim_g && victim_g[0] == 0x5a &&
                !l2.has(0, promo_e) && !l2.has(0, anon_e) && l2.has(0, kDemVictimE),
                "Refill lost a surviving victim or reloaded a promoted expert");
        for (const auto& c : current)
            require(l2.has(c.pl, c.e), "Refill must cover all current cold experts");

        // Simulate a checked-out destination in the separate spare slab.
        // Trim must retain it but scrub all recycled ordinary-slab slots.
        int32_t held_spare = -1;
        while (held_spare < 0) {
            const int32_t sp = l2.acquire_swap_spare();
            require(sp >= 0, "A live spare destination must be available");
            if (sp >= kCandExperts) held_spare = sp;
            else spares.push_back(sp);
        }
        for (const auto sp : spares) l2.release_unused_swap_spare(sp);
        spares.clear();
        l2.trim_if_pressured(0, /*force_simulated=*/true);
        require(l2.ready_slots() == 0, "Severe trim must release pinned slab after anonymous slab");
        require(l2.slot_of(0, kVictimE) == dst_slot && l2.writable_ptr(held_spare, 0) &&
                budget->resident.load() == kTestSpares * unit,
                "A checked-out spare must protect the complete DMA allocation");
        l2.release_unused_swap_spare(held_spare);
        int spare_remaining = 0;
        while (true) {
            const int32_t sp = l2.acquire_swap_spare();
            if (sp < 0) break;
            require(sp >= kCandExperts, "Trimmed pinned slab slot must be scrubbed from swap_free_slots_");
            ++spare_remaining;
            spares.push_back(sp);
        }
        require(spare_remaining == kTestSpares - 1,
                "All unallocated swap_spare_slab_ slots must remain valid after trimming slabs_");
        for (const auto sp : spares) l2.release_unused_swap_spare(sp);
        spares.clear();
        available.store(1);
        require(l2.maintenance_due() && l2.trim_if_pressured(0, true) == kTestSpares * unit &&
                !l2.has(0, kVictimE) && !l2.writable_ptr(held_spare, 0) && l2.acquire_swap_spare() < 0 &&
                !budget->resident.load() && !l2.maintenance_due(),
                "Once quiescent under pressure even a spare-only pool must drop all mappings and charges");
        available.store(recovered);
    }
    l2.release();
    require(!budget->resident.load(), "A released swap slab must return its charge");
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands, 0, 0, share, budget);
    require(l2.enabled() && !l2.active() && !l2.packing() && l2.target_slots() == 0,
            "A zero startup share must remain dormant without allocating any slab");
    budget->workers.store(1);
    require(!l2.maintenance_due() && !l2.refill(cands), "Sibling packing must block competing refill");
    budget->workers.store(0);
    require(l2.maintenance_due() && l2.refill(cands), "Dormant startup must recover on a later safe boundary");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts && budget->resident.load() <= total_cap &&
            !l2.maintenance_due(), "Dormant recovery must finish within its share");
    l2.release();
    require(!budget->workers.load() && !budget->resident.load(), "Release must return all shared budget charges");
    // Non-zero caps but real admission logic sees no usable bytes. A later
    // sample must recover the exact pin/pageable split, not just total slots.
    available.store(anon_floor);
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
             pinned_cap, total_cap, share, budget);
    require(l2.enabled() && !l2.active() && !l2.packing() && !l2.ready_slots() &&
            !l2.target_slots() && !budget->resident.load() && l2.acquire_swap_spare() < 0 &&
            !l2.maintenance_due() && !l2.refill(cands), "Pressure must prevent initial allocation and busy retries");
    available.store(recovered);
    require(l2.maintenance_due() && l2.refill(cands), "A recovered memory sample must enable refill");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts && budget->resident.load() == total_cap &&
            !l2.maintenance_due() && !l2.refill(cands), "Recovery must fill exactly one complete two-tier share");
    for (int e = 0; e < kCandExperts; ++e) {
        const int slot = l2.slot_of(0, e);
        const auto* gate = l2.ptr(0, e, 0, nullptr, false);
        const auto* down = l2.ptr(0, e, 2, nullptr, false);
        require(slot >= 0 && l2.is_slot_pinned(slot) == (e < ElasticPinnedL2::kSlabSlots),
                "Recovered expert tier must reflect remaining physical pages after swap allocation");
        require(gate && down &&
                !std::memcmp(gate, bytes->data() + e * unit_plane, unit_plane) &&
                !std::memcmp(down, bytes->data() + e * unit_plane, unit_plane),
                "A recovered expert must retain both original weight planes");
    }
    for (int i = 0; i < kTestSpares; ++i)
        require(l2.acquire_swap_spare() >= kCandExperts, "Recovery must restore the complete DMA spare pool");
    require(l2.acquire_swap_spare() < 0, "Recovery duplicated a DMA spare");
    l2.release();
    require(!budget->workers.load() && !budget->resident.load(), "Recovery left live memory charges");
    // A dormant pool has not evicted a slab. A window smaller than even
    // the trickle size must be usable without paying the idle slab guard.
    constexpr int small = ElasticPinnedL2::kTrickleSlabSlots / 2;
    available.store(anon_floor);
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
             pinned_cap, total_cap, share, budget);
    available.store(anon_floor + small * unit);
    // Another application consumes the grant after the scheduler observed it.
    // The refill worker must leave the active process alone and try again
    // when a slot becomes available.
    const auto scheduler = std::this_thread::get_id();
    const auto reclaims = elastic_host::reclaim_count();
    budget->available = [scheduler, anon_floor, &available] {
        return scheduler == std::this_thread::get_id() ? available.load() : anon_floor;
    };
    require(l2.refill(cands), "Lost grant test did not start");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(!l2.ready_slots() && !budget->resident.load() &&
            elastic_host::reclaim_count() == reclaims,
            "Optional refill must not trim the process working set to obtain a slab");
    budget->available = [&available] { return available.load(); };
    require(l2.maintenance_due() && l2.refill(cands), "A narrow window must wake an empty pool");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == small && budget->resident.load() == small * unit &&
            !budget->pending_pageable, "A narrow refill must take exactly the available cold slots");
    if (anon_floor) {
        require(l2.trim_if_pressured(anon_floor - 1, true) == small * unit, "Small slab must remain trimmable");
        available.store(anon_floor - 1 + small * unit);
        require(!l2.maintenance_due(), "Releasing a small slab cannot fund its own immediate re-read");
        ElasticPinnedL2 other;
        other.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands, 0, 0, share, budget);
        require(!other.maintenance_due(), "A sibling cannot re-spend another pool's trim");
        available.fetch_add(unit);
        require(other.refill(cands), "A real free expert slot must still permit sibling recovery");
        while (other.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        available.fetch_sub(unit);
        require(other.ready_slots() == 1 && !l2.maintenance_due() && !other.maintenance_due(),
                "A partial refill must still leave the observed eviction slack untouched");
        // B4: once independent host RAM recovery clears floor + guard + hysteresis,
        // maintenance_due() must release eviction_slack so sibling pools are not starved.
        require(budget->eviction_slack.load() > 0, "Expected non-zero eviction_slack before host recovery");
        available.store(floor + budget->eviction_slack.load() + ElasticPinnedL2::kSlabSlots * unit);
        require(l2.maintenance_due() && budget->eviction_slack.load() == 0,
                "Independent host RAM recovery must clear PinL2HostBudget::eviction_slack");
    }
    l2.release();
    require(!budget->eviction_slack.load(), "A released pool cannot leave its trim charged");
    // Fail the second pageable slab. A packer, including a helper thread,
    // can detect the missing source; no row from that slab may be published.
    available.store(recovered);
    auto broken = cands;
    broken.back().e = kExperts;
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, std::move(broken),
             0, total_cap, share, budget);
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto* published = l2.ptr(0, 0, 0);
    const auto intact = [&] {
        return published && l2.ptr(0, 0, 0) == published && !l2.has(0, ElasticPinnedL2::kSlabSlots) &&
               l2.ready_slots() == ElasticPinnedL2::kSlabSlots && l2.target_slots() == l2.ready_slots() &&
               !budget->workers.load() && !budget->pending_pageable &&
               budget->resident.load() == ElasticPinnedL2::kSlabSlots * unit;
    };
    require(intact(), "A failed range must leave the prior slab intact and refund its pageable reservation");
    budget->available = [scheduler, &available] {
        if (std::this_thread::get_id() != scheduler) throw std::bad_alloc();
        return available.load();
    };
    require(l2.refill(cands), "Could not exercise worker allocation failure");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(intact(), "Worker allocation failure must return the model-wide admission credit");
    budget->available = [&available] { return available.load(); };
    require(l2.refill(cands), "A failed worker must not prevent a later refill");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts && l2.ptr(0, 0, 0) == published &&
            l2.has(0, kCandExperts - 1) && !budget->workers.load() && !budget->pending_pageable,
            "Retry must publish only the missing slab");
    l2.release();
    // A WDDM budget loss after loader planning must include the spare.
    available.store(recovered);
    budget->nonlocal_room = [](int, bool) { return size_t{0}; };
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
             pinned_cap, total_cap, share, budget);
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts && l2.acquire_swap_spare() < 0 &&
            budget->resident.load() == kCandExperts * unit && !budget->pending_pageable,
            "A stale pin allowance must not allocate even the spare under NON_LOCAL pressure");
    for (int e = 0; e < kCandExperts; ++e)
        require(l2.has(0, e) && !l2.is_slot_pinned(l2.slot_of(0, e)),
                "NON_LOCAL pressure must preserve pageable cold coverage");
    // A full cache has no capacity work. Recover DMA in place without
    // reconstructing candidates or rereading weight data.
    const auto resident = budget->resident.load();
    const auto live_pins = cuda_pinned_host_usage().live_bytes;
    const auto* first = l2.ptr(0, 0, 0);
    require(first && !l2.maintenance_due() && !l2.try_repin(),
            "A full cache must stay pageable while NON_LOCAL is unavailable");
    budget->nonlocal_room = [recovered](int, bool) { return recovered; };
    budget->register_pages = [](void*, size_t, unsigned) { return cudaErrorMemoryAllocation; };
    require(l2.try_repin(), "Recovered NON_LOCAL must schedule an in-place registration");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ptr(0, 0, 0) == first && !l2.is_slot_pinned(l2.slot_of(0, 0)) &&
            l2.ready_slots() == kCandExperts && budget->resident.load() == resident &&
            cuda_pinned_host_usage().live_bytes == live_pins && !l2.try_repin(),
            "Failed registration must keep every CPU hit and back off without leaking pins");
    budget->register_pages = cuda_host_register;
    budget->workers.store(1);
    require(!l2.try_repin(), "Do not compete with a sibling recovery worker");
    budget->workers.store(0);
    require(l2.try_repin(), "A transient registration failure must not permanently disable DMA");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ptr(0, 0, 0, nullptr, true) == first &&
            !l2.is_slot_pinned(l2.slot_of(0, kCandExperts - 1)) &&
            cuda_pinned_host_usage().live_bytes > live_pins && budget->resident.load() == resident,
            "Register one full cold slab per boundary, retaining its address and memory charge");
    require(l2.try_repin(), "A second safe boundary must cover the remaining pageable tail");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(!l2.try_repin() && budget->resident.load() == resident,
            "A fully registered cache must not schedule more work");
    for (const auto& c : cands) {
        const auto* ptr = l2.ptr(c.pl, c.e, 2, nullptr, true);
        require(ptr && !std::memcmp(ptr, bytes->data() + c.e * unit_plane, unit_plane),
                "Registration must retain byte-exact weights");
    }
    // A failed unpin must not leave an address registered after freeing
    // its backing allocation, even on the full-slab eviction path.
    const auto pins_before_trim = cuda_pinned_host_usage().live_bytes;
    int refused = 0;
    budget->unregister_pages = [&](void*) {
        ++refused;
        return cudaErrorUnknown;
    };
    // A live zero means "unavailable reading". Explicit injection must
    // reach the driver path even for a simulated zero available bytes.
    require(!l2.trim_if_pressured(0, true) && refused == 1 && l2.ready_slots() == kCandExperts &&
            budget->resident.load() == resident && cuda_pinned_host_usage().live_bytes == pins_before_trim,
            "A refused unpin must retain the complete allocation and both memory charges");
    for (const auto& c : cands)
        require(l2.ptr(c.pl, c.e, 2, nullptr, true), "A refused unpin must keep DMA lookups valid");
    budget->unregister_pages = cuda_host_unregister;
    if (floor > anon_floor) {
        available.store(floor - 1);
        ElasticPinnedL2::TrimOutcome unpin_outcome = ElasticPinnedL2::TrimOutcome::none;
        require(l2.maintenance_due() && !l2.trim_if_pressured(0, false, &unpin_outcome) &&
                unpin_outcome == ElasticPinnedL2::TrimOutcome::unpinned &&
                l2.has(0, kCandExperts - 1) && !l2.is_slot_pinned(l2.slot_of(0, kCandExperts - 1)) &&
                !l2.try_repin() && budget->resident.load() == resident,
                "Moderate pressure must undo a registration without discarding expert data");
        available.store(recovered);
    }
    ElasticPinnedL2::TrimOutcome evict_outcome = ElasticPinnedL2::TrimOutcome::none;
    require(l2.trim_if_pressured(0, true, &evict_outcome) > 0 &&
            evict_outcome == ElasticPinnedL2::TrimOutcome::evicted &&
            cuda_pinned_host_usage().live_bytes == live_pins,
            "A retry must release the previously refused registrations");
    l2.release();
    require(!budget->workers.load() && !budget->resident.load() &&
            cuda_pinned_host_usage().live_bytes == live_pins, "Pageable recovery leaked its budget");
    // Two startup workers planned a full pin slab apiece. Only one
    // narrow NON_LOCAL window remains by their first live allocation.
    ElasticPinnedL2 sibling;
    const PinL2Share half{total_cap, 0, 2 * total_cap, 0, 2 * total_cap};
    available.store(floor + 2 * total_cap);
    const auto shared_window = cuda_host_page_span(small * unit);
    std::atomic<size_t> remaining_room{2 * shared_window};
    budget->pending_pins = [shared_window] { return shared_window; };
    budget->nonlocal_room = [&remaining_room](int, bool) { return remaining_room.exchange(0); };
    for (auto* pool : {&l2, &sibling}) {
        pool->start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cands,
                    ElasticPinnedL2::kSlabSlots * unit, total_cap, half, budget);
    }
    while (l2.packing() || sibling.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    int pinned = 0;
    for (auto* pool : {&l2, &sibling}) {
        require(pool->ready_slots() == kCandExperts, "Both pools must keep pageable coverage");
        for (const auto& c : cands)
            if (pool->is_slot_pinned(pool->slot_of(c.pl, c.e))) ++pinned;
    }
    require(static_cast<size_t>(pinned) == shared_window / unit && !budget->pending_pageable &&
            budget->resident.load() == 2 * kCandExperts * unit,
            "Mixed pools must share the last narrow pin window without skipping or duplicating slots");
    sibling.release();
    l2.release();
    require(!budget->workers.load() && !budget->resident.load(), "Sibling recovery leaked its budget");
    // Only one pool donated scratch. Report its measured cutoff even if
    // startup packing is still active, then use the ordinary refill path.
    const size_t cold_bytes = small * unit;
    const PinL2Share lean{cold_bytes, 0, 2 * cold_bytes, 0, 4 * cold_bytes};
    std::vector<PinL2Candidate> cold(cands.begin(), cands.begin() + small);
    for (auto* pool : {&l2, &sibling})
        pool->start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cold,
                    0, cold_bytes, lean, budget);
    l2.observe_tail(kExperts - 3 * small);
    sibling.observe_tail(kExperts - small);
    while (l2.packing() || sibling.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(budget->resident.load() == 2 * cold_bytes && budget->observed_tail.load() == 2 * cold_bytes &&
            l2.maintenance_due() && !sibling.maintenance_due(), "Startup must not preallocate a speculative tail");
    for (int e = small; e < 3 * small; ++e) cold.push_back({0, e, 2, kExperts - e - 1, 0.0});
    require(l2.refill(cold), "A measured donor must be able to grow beyond its initial candidate count");
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == 3 * small && sibling.ready_slots() == small &&
            budget->resident.load() == lean.user_cap, "Only the donor may consume the remaining room");
    l2.observe_tail(kExperts - small);
    sibling.observe_tail(kExperts - 3 * small);
    require(!sibling.maintenance_due() && !sibling.refill(cold),
            "Changing donors cannot spend a still-resident replica twice");
    sibling.release();
    l2.release();
    require(!budget->observed_tail.load() && !budget->resident.load(), "Donor recovery leaked a shared charge");
    // No replica candidates: since planning, all remaining RAM has become
    // necessary for this pool's cold rows plus an unstarted sibling's.
    // Later a single extra row becomes affordable, well below a full wave.
    cold.resize(small);
    budget->pending_pins = {};
    budget->nonlocal_room = [recovered](int, bool) { return recovered; };
    available.store(floor + cold_bytes + cuda_host_page_span(cold_bytes));
    const PinL2Share narrow{cold_bytes, kTestSpares * unit, 2 * cold_bytes, kTestSpares * unit,
                            2 * cold_bytes + unit, kTestSpares};
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, cold,
             cold_bytes + unit, cold_bytes + unit, narrow, budget);
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto* cold_start = l2.ptr(0, 0, 0, nullptr, true);
    require(cold_start && l2.ready_slots() == small && l2.acquire_swap_spare() < 0 &&
            budget->resident.load() == cold_bytes, "Exchange staging cannot displace a cold expert");
    available.store(floor);
    require(!l2.maintenance_due(), "Optional staging must stay above the pinned watermark");
    available.store(recovered);
    require(l2.maintenance_due() && l2.refill(cold) && !l2.packing() && !l2.maintenance_due() &&
            l2.ptr(0, 0, 0) == cold_start && budget->resident.load() == cold_bytes + unit,
            "Recover exactly one spare without repacking a full cold cache");
    const auto destination = l2.acquire_swap_spare();
    require(destination >= small && l2.acquire_swap_spare() < 0 && !l2.refill(cold),
            "A single affordable destination must be exclusive across maintenance");
    l2.release_unused_swap_spare(destination);
    l2.release();
    require(!budget->resident.load(), "Releasing a partial wave must refund its charge");
    std::cout << "  [PASS] ElasticPinnedL2 two-tier slabs, swap recycling, trim and recovery\n";
}

static void test_elastic_regrow_policy() {
    auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    constexpr size_t MiB = size_t{1} << 20;
    constexpr size_t GiB = size_t{1} << 30;
    // B1/A3: Planned KV shrink with VMM chunk rounding must not latch regrow_margin_.
    require(ElasticRegrowPolicy::unplanned_pressure_margin(0, 128 * MiB, 64 * MiB, 64 * MiB, 0) == 0,
            "Chunk rounding on planned KV shrink must not latch regrow_margin_");
    // Pressure overrun covered by recoverable KV/QSA backing must not deadlock regrowth.
    require(ElasticRegrowPolicy::unplanned_pressure_margin(0, 2 * GiB, 512 * MiB, 64 * MiB, 6 * GiB) == 0,
            "Overrun covered by recoverable KV/QSA backing must not latch regrow_margin_");
    // Uncovered external overrun without recoverable backing is clamped by released bytes.
    require(ElasticRegrowPolicy::unplanned_pressure_margin(0, 256 * MiB, 600 * MiB, 100 * MiB, 0) == 256 * MiB,
            "External pressure beyond recoverable KV/QSA should latch up to released bytes");
    // Local demotion latches displaced bytes, and freeing KV/QSA backing reduces/clears the margin.
    const size_t latched = ElasticRegrowPolicy::unplanned_pressure_margin(512 * MiB, 512 * MiB, 512 * MiB, 0, 6 * GiB);
    require(latched == 512 * MiB, "Local WDDM demotion must latch displaced bytes");
    require(ElasticRegrowPolicy::reduce_margin_on_reclaim(latched, 200 * MiB) == 312 * MiB &&
            ElasticRegrowPolicy::reduce_margin_on_reclaim(latched, 6 * GiB) == 0,
            "Discarding KV/QSA backing must reduce/clear regrow_margin_ without underflow");
    // Equal-length cache-miss retry (freed_qsa == 0) must still trigger post-prefix regrow.
    require(ElasticRegrowPolicy::should_regrow_after_prefix(true, 0, false, false, 0, 4096),
            "Equal-length cache-miss retry must trigger regrow even when freed_qsa == 0");
    require(ElasticRegrowPolicy::should_regrow_after_prefix(true, 0, true, false, 0, 0),
            "Reclaimable KV slabs must trigger regrow even when freed_qsa == 0");
    require(ElasticRegrowPolicy::should_regrow_after_prefix(true, 0, false, true, 0, 0),
            "Pool below min_l1_slots must trigger regrow even when freed_qsa == 0");
    require(!ElasticRegrowPolicy::should_regrow_after_prefix(true, 0, false, false, 4096, 4096),
            "Full cache hit with no reclaimable backing should not force regrow");
    require(!ElasticRegrowPolicy::should_regrow_after_prefix(false, 64 * MiB, true, true, 0, 4096),
            "Non-elastic pools must not trigger elastic regrow");
    std::cout << "  [PASS] Elastic regrow margin lifecycle and equal-length retry policy\n";
}

static void test_elastic_regrow_three_banks_and_rollback(CudaContext& ctx) {
    if (!sample_cuda_memory(ctx).uses_wddm || !ctx.device_profile().elastic_vram ||
        !VmmElasticKv::is_supported(ctx.info().device_id)) return;
    const auto unit = VmmElasticKv::allocation_granularity(ctx.info().device_id);
    if (!unit || (unit % sizeof(float)) != 0) return;
    const auto first_chunk = static_cast<int>(1 + (detail::kMoeBankChunkBytes - 1) / unit);
    const int slots = first_chunk + 1;
    CudaMoePool pool;
    pool.E = slots;
    pool.layers.resize(1);
    pool.readonly_cache = std::make_shared<CudaExpertCache>(ctx);
    pool.arena = GlobalExpertArena({.num_layers = 1, .experts_per_layer = slots, .l1_slots = slots});
    std::vector<int32_t> ids;
    for (int i = 0; i < slots; ++i) ids.push_back(i);
    if (!pool.arena.set_resident(ids) ||
        !pool.init_vmm_banks(ctx, slots, slots, 0, 1, 1, DType::F32, 1, 1, DType::F32,
                             1, 1, DType::F32, unit, unit, unit) ||
        !pool.has_elastic_vmm() || !pool.vmm_gate || !pool.vmm_up || !pool.vmm_down) {
        throw std::runtime_error("Failed to initialize 3-bank elastic MoE pool");
    }
    const auto full_bytes = pool.elastic_vram_bytes();
    pool.host_copy_begin = first_chunk;
    if (pool.yield_elastic_vram(ctx, full_bytes, true) != 3 * unit)
        throw std::runtime_error("3-bank yield did not release one chunk per bank");
    const auto shrunk_bytes = pool.elastic_vram_bytes();
    const int shrunk_slots = pool.l1_slots;
    if (shrunk_slots != first_chunk || full_bytes - shrunk_bytes != 3 * unit)
        throw std::runtime_error("Unexpected 3-bank shrunk state");

    // B2: exception during upload must roll back all 3 banks' backed_bytes() to old_slots.
    pool.layers[0].layer = nullptr;
    bool threw = false;
    try {
        (void)pool.regrow_elastic_vram(ctx, 0, full_bytes - shrunk_bytes);
    } catch (const std::logic_error&) {
        threw = true;
    }
    if (!threw || pool.l1_slots != shrunk_slots || pool.elastic_vram_bytes() != shrunk_bytes ||
        pool.vmm_gate->backed_bytes() != shrunk_bytes / 3 ||
        pool.vmm_up->backed_bytes() != shrunk_bytes / 3 ||
        pool.vmm_down->backed_bytes() != shrunk_bytes / 3) {
        throw std::runtime_error("regrow_elastic_vram failed to roll back all 3 VMM banks on upload exception");
    }

    // B2: tight-budget regrowth must succeed across all 3 banks without stay_free self-abort.
    const int64_t cols = static_cast<int64_t>(unit / sizeof(float));
    const auto make_plane = [&] {
        return HostTensor({slots, 1, cols}, DType::F32);
    };
    CudaSparseMoELayer layer;
    layer.cfg.num_experts = slots;
    layer.expert_store = std::make_shared<ExpertStore>(make_plane(), make_plane(), make_plane());
    layer.gpu_gate_up_w = pool.gpu_gate_up_w;
    layer.gpu_up_w = pool.gpu_up_w;
    layer.gpu_down_w = pool.gpu_down_w;
    layer.expert_to_slot.resize(static_cast<size_t>(slots), -1);
    pool.layers[0].layer = &layer;
    pool.layers[0].E = slots;

    const size_t regrown = pool.regrow_elastic_vram(ctx, 0, full_bytes - shrunk_bytes);
    if (regrown != 3 * unit || pool.l1_slots != slots || pool.elastic_vram_bytes() != full_bytes) {
        throw std::runtime_error("3-bank regrow_elastic_vram failed under tight budget");
    }
    std::cout << "  [PASS] Elastic 3-bank regrow tight budget and exception rollback\n";
}

static void test_elastic_decode_pool(CudaContext& ctx) {
    if (!sample_cuda_memory(ctx).uses_wddm || !ctx.device_profile().elastic_vram ||
        !VmmElasticKv::is_supported(ctx.info().device_id)) return;
    // No KV loan and no graph or draft. Two allocations per bank, with a
    // deliberately small number of slots, expose a hidden fixed slot floor.
    const auto unit = VmmElasticKv::allocation_granularity(ctx.info().device_id);
    if (!unit) throw std::runtime_error("Missing CUDA VMM geometry");
    const auto first_chunk = static_cast<int>(1 + (detail::kMoeBankChunkBytes - 1) / unit);
    const int slots = first_chunk + 1;
    CudaMoePool pool;
    pool.E = slots;
    pool.layers.resize(1);
    pool.readonly_cache = std::make_shared<CudaExpertCache>(ctx);
    pool.arena = GlobalExpertArena({.num_layers = 1, .experts_per_layer = slots, .l1_slots = slots});
    std::vector<int32_t> ids;
    for (int i = 0; i < slots; ++i) ids.push_back(i);
    if (!pool.arena.set_resident(ids) ||
        !pool.init_vmm_banks(ctx, slots, slots, 0, 1, 1, DType::F32, 0, 0, DType::F32,
                             1, 1, DType::F32, unit, 0, unit) || !pool.has_elastic_vmm())
        throw std::runtime_error("Short placement lost its WDDM pressure band");
    const auto before = pool.elastic_vram_bytes();
    const auto original = pool.vmm_gate->base();
    pool.host_copy_begin = slots;
    if (pool.yield_elastic_vram(ctx, before, true) != 0)
        throw std::runtime_error("Released expert slots without a recoverable host copy");
    pool.host_copy_begin = first_chunk;
    if (pool.yield_elastic_vram(ctx, before, true) != 2 * unit || pool.l1_slots != first_chunk ||
        pool.vmm_gate->base() != original || pool.arena.l1_slot(slots - 1) != -1 ||
        pool.arena.l1_slot(first_chunk - 1) != first_chunk - 1)
        throw std::runtime_error("Eager expert pressure did not release exactly the safe tail");
}

static void test_shared_prefill_finish_and_non_donor_preservation(CudaContext& ctx) {
    auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    const auto rewind = ctx.scratch_arena().scoped_rewind();
    constexpr int kHidden = 256;
    constexpr int kInter = 256;
    constexpr int kExperts = 2;
    constexpr int kPoolALayers = 4;
    constexpr int kPoolBLayers = 3;
    constexpr int kPoolASlots = 6;  // donor: double window (4 slots) + 2 retained
    constexpr int kPoolBSlots = 4;  // non-donor: cannot fit double window (4 slots) with >=1 retained, but enters single-window borrower (2 <= floor(4*0.6))

    auto make_store = [&](DType dt, int seed) {
        HostTensor gu({kExperts, 2 * kInter, kHidden}, dt);
        HostTensor dn({kExperts, kHidden, kInter}, dt);
        std::memset(gu.storage.data(), seed, gu.storage.size());
        std::memset(dn.storage.data(), seed + 1, dn.storage.size());
        return std::make_shared<ExpertStore>(std::move(gu), HostTensor{}, std::move(dn));
    };

    auto cache = std::make_shared<CudaExpertCache>(ctx);
    std::vector<CudaSparseMoELayer> ordered_layers;
    ordered_layers.reserve(kPoolALayers + kPoolBLayers);

    auto pool_a = std::make_shared<CudaMoePool>();
    auto pool_b = std::make_shared<CudaMoePool>();
    std::array<std::shared_ptr<CudaMoePool>, 2> pools{pool_a, pool_b};

    auto init_pool = [&](const std::shared_ptr<CudaMoePool>& pool, DType dt, int num_layers, int slots,
                         int first_model_layer, int seed_base) {
        const auto probe_store = make_store(dt, seed_base);
        pool->E = kExperts;
        pool->l1_slots = slots;
        pool->dtype_gate = dt;
        pool->dtype_down = dt;
        pool->unit_gate = probe_store->expert_bytes(0);
        pool->unit_up = 0;
        pool->unit_down = probe_store->expert_bytes(2);
        pool->readonly_cache = cache;
        pool->fprof_seeded = false;
        pool->has_decoded_ = false;
        pool->gpu_gate_up_w = ctx.scratch_arena().alloc_tensor({slots, 2 * kInter, kHidden}, dt);
        pool->gpu_down_w = ctx.scratch_arena().alloc_tensor({slots, kHidden, kInter}, dt);
        pool->arena = GlobalExpertArena(GlobalExpertArena::Config{
            .num_layers = num_layers,
            .experts_per_layer = kExperts,
            .l1_slots = slots,
        });
        std::vector<int32_t> initial_resident;
        initial_resident.reserve(static_cast<size_t>(slots));
        for (int s = 0; s < slots; ++s) initial_resident.push_back(s);
        require(pool->arena.set_resident(initial_resident), "Failed to seed test pool arena");

        pool->layers.resize(static_cast<size_t>(num_layers));
        for (int pl = 0; pl < num_layers; ++pl) {
            CudaSparseMoELayer layer;
            layer.cfg.hidden_size = kHidden;
            layer.cfg.intermediate_size = kInter;
            layer.cfg.num_experts = kExperts;
            layer.cfg.gpu_resident_experts = slots;
            layer.cfg.top_k = 1;
            layer.model_layer_index = first_model_layer + pl;
            layer.pool_layer_index = pl;
            layer.global_pool = pool;
            layer.expert_store = (pl == 0) ? probe_store : make_store(dt, seed_base + pl * 2);
            layer.gpu_gate_up_w = pool->gpu_gate_up_w;
            layer.gpu_down_w = pool->gpu_down_w;
            layer.expert_to_slot.resize(kExperts, -1);
            for (int e = 0; e < kExperts; ++e) {
                layer.expert_to_slot[static_cast<size_t>(e)] =
                    pool->arena.l1_slot(GlobalExpertArena::global_id(pl, e, kExperts));
            }
            layer.d_expert_to_slot = ctx.scratch_arena().alloc_tensor({kExperts}, DType::I32);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer.d_expert_to_slot.ptr(), layer.expert_to_slot.data(),
                                                kExperts * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
            ordered_layers.push_back(std::move(layer));
            pool->layers[static_cast<size_t>(pl)].layer = &ordered_layers.back();
            pool->layers[static_cast<size_t>(pl)].model_moe_index = first_model_layer + pl;
            pool->layers[static_cast<size_t>(pl)].E = kExperts;
        }
        pool->init_cuda_resources(ctx);
    };

    init_pool(pool_a, DType::Q4_K, kPoolALayers, kPoolASlots, 0, 1);
    init_pool(pool_b, DType::Q4_K, kPoolBLayers, kPoolBSlots, kPoolALayers, 20);
    ctx.synchronize();

    // Make pool_b's unmapped expert (layer=2, expert=1) much hotter than its resident tail slots.
    const std::array<double, kExperts> heat_l0{10.0, 1.0};
    const std::array<double, kExperts> heat_l1{1.0, 1.0};
    const std::array<double, kExperts> heat_l2{1.0, 100.0};
    pool_b->arena.set_heat(0, heat_l0);
    pool_b->arena.set_heat(1, heat_l1);
    pool_b->arena.set_heat(2, heat_l2);
    std::vector<int32_t> expected_b_slots(kPoolBSlots, -1);
    for (int s = 0; s < kPoolBSlots; ++s) expected_b_slots[static_cast<size_t>(s)] = pool_b->arena.slot_expert(s);

    const size_t avail_scratch = ctx.scratch_arena().capacity() > ctx.scratch_arena().used()
        ? ctx.scratch_arena().capacity() - ctx.scratch_arena().used()
        : 0;
    const size_t grouped_ws = std::min<size_t>(16u << 20, avail_scratch / 2);

    {
        CudaExpertPrefillPhase phase(ctx, pools);
        const bool shared = phase.enter(kMoePrefillLayerTileRows, true, ordered_layers, grouped_ws,
                                        /*require_shared=*/true, 0, 0, /*allow_hybrid_share=*/false);
        require(shared, "Shared prefill plan must succeed with donor pool_a and non-donor pool_b");
        require(pool_a->prefill_active && pool_b->prefill_active,
                "Both pools must enter prefill_active under shared phase");
        require(pool_b->shared_prefill != nullptr, "pool_b must attach shared_prefill");
        require(pool_a->shared_prefill->retained_slots(*pool_a) < pool_a->l1_slots,
                "pool_a must be chosen as donor pool");
        require(pool_b->shared_prefill->retained_slots(*pool_b) == pool_b->l1_slots,
                "pool_b must remain an untouched non-donor pool");
        require(pool_b->borrower.active() && pool_b->borrower.plan().borrow_begin < pool_b->l1_slots,
                "Test must exercise pool_b borrower.begin < l1_slots clamping path");
        // Simulate cold-start recorded routes on non-donor pool_b.
        pool_b->prefill_warmed = true;
        phase.finish();
    }

    require(!pool_a->prefill_active && !pool_a->prefill_restore_failed && !pool_a->prefill_warmed,
            "pool_a must be cleanly restored after CudaExpertPrefillPhase::finish()");
    require(!pool_b->prefill_active && !pool_b->prefill_restore_failed && !pool_b->prefill_warmed,
            "pool_b must be cleanly restored after CudaExpertPrefillPhase::finish()");
    for (int s = 0; s < kPoolBSlots; ++s) {
        require(pool_b->arena.slot_expert(s) == expected_b_slots[static_cast<size_t>(s)],
                "Untouched non-donor pool_b must keep every L1 slot intact across shared prefill finish");
    }
    for (int pl = 0; pl < kPoolBLayers; ++pl) {
        const auto& layer = ordered_layers[static_cast<size_t>(kPoolALayers + pl)];
        for (int e = 0; e < kExperts; ++e) {
            require(layer.expert_to_slot[static_cast<size_t>(e)] ==
                        pool_b->arena.l1_slot(GlobalExpertArena::global_id(pl, e, kExperts)),
                    "pool_b layer expert_to_slot must match preserved arena residency");
        }
    }

    // Verify deferred end_prefill(..., true) + finish_prefill_sync() two-phase lifecycle directly.
    pool_b->begin_prefill(ctx, kMoePrefillLayerTileRows, nullptr);
    require(pool_b->prefill_active, "pool_b standalone begin_prefill must activate prefill");
    pool_b->end_prefill(ctx, /*shared_phase_finish=*/true);
    require(pool_b->prefill_active, "end_prefill(..., true) must defer clearing prefill_active until finish_prefill_sync");
    pool_b->finish_prefill_sync(ctx);
    require(!pool_b->prefill_active && !pool_b->prefill_restore_failed && !pool_b->prefill_warmed,
            "finish_prefill_sync must finalize restore flags");
    pool_b->finish_prefill_sync(ctx);  // idempotent no-op

    // Only A has CPU weights. Equal trial times reject the last hybrid pool
    // before chunk two; uploads must still run on the calling thread.
    const char* share = std::getenv("FUSIONRT_PREFILL_CPU_SHARE");
    if (!share || share[0] != '0') {
        for (auto& layer : ordered_layers)
            if (layer.global_pool == pool_a) layer.cpu_down_w = layer.expert_store->plane(2);
        const auto original = ctx.device_profile();
        auto profile = original;
        profile.device = ctx.device_identity();
        profile.cpu_q4_gemv_gbps = profile.pcie_h2d_gbps = 16;
        profile.measured_int8_tc_tflops = 1;
        ctx.set_device_profile(profile);
        CudaExpertPrefillPhase phase(ctx, pools);
        const bool entered = phase.enter(8 * kExperts, true, ordered_layers, grouped_ws, true);
        ctx.set_device_profile(original);
        auto* shared = pool_a->shared_prefill;
        require(entered && shared && shared->hybrid_cpu_share(pool_a.get()), "Hybrid trial did not start");
        const std::array<uint8_t, kExperts> selected{1, 1};
        for (bool first : {true, false}) {
            phase.begin_chunk(first);
            for (auto& layer : ordered_layers) {
                const bool trial = shared->hybrid_cpu_share(layer.global_pool.get());
                const int window = trial ? shared->prepare_selected(layer, ctx.stream(), selected)
                                         : shared->prepare(layer, ctx.stream());
                if (trial) shared->observe_hybrid_layer(layer.global_pool.get(), layer.pool_layer_index,
                                                        0, 1, 0.0, 1.0);
                shared->retire(layer, window, ctx.stream());
            }
            require(!shared->hybrid_cpu_share(), "Equal trial times must disable the last hybrid pool");
        }
        phase.finish();
    }

    ctx.synchronize();
    pool_a->release_cuda_resources();
    pool_b->release_cuda_resources();
    std::cout << "  [PASS] Shared prefill phase finish, deferred sync, and non-donor slot preservation\n";
}

void test_cuda_graph_and_moe_offload(CudaContext& ctx) {
    test_moe_residual_order(ctx);
    test_resident_upload_plan(ctx);
    test_cuda_decode_upload_during_capture(ctx);
    test_wave_d_gqa_bias(ctx);
    std::cout << "[5/7] Testing CUDA Graph full-decode parity & Sparse MoE CPU-offload parity...\n";
    test_cuda_moe_slot_swap(ctx);
    {
        constexpr int width = 256, rows = 38, experts = 3;
        const auto sm = ctx.scratch_arena().mark();
        const auto wm = ctx.weight_arena().mark();
        const int crossover = ctx.mmq_crossover_m();
        ctx.set_mmq_crossover_m(16);
        std::mt19937_64 rng(591);
        auto make_weight = [&](int width_out) {
            HostTensor weight({experts, width_out, width}, DType::Q4_K);
            auto* blocks = weight.data<BlockQ4_K>();
            for (int i = 0; i < experts * width_out; ++i) {
                blocks[i].d = fp32_to_fp16(0.002f);
                blocks[i].dmin = fp32_to_fp16(0.014f);
                std::fill_n(blocks[i].scales, 12, uint8_t{1});
                for (auto& q : blocks[i].qs) q = static_cast<uint8_t>(rng());
            }
            return ctx.upload(weight);
        };
        CudaSparseMoELayer layer;
        layer.cfg.hidden_size = layer.cfg.intermediate_size = width;
        layer.cfg.num_experts = layer.cfg.gpu_resident_experts = experts;
        layer.cfg.top_k = 2;
        layer.cfg.norm_topk_prob = true;
        layer.cfg.has_shared_expert = false;
        layer.norm_w = ctx.upload(make_ones_f32({width}));
        HostTensor router({experts, width}, DType::F32);
        router.data<float>()[width] = 2.f;
        router.data<float>()[2 * width] = -2.f;
        layer.router_w = ctx.upload(router);
        layer.gpu_gate_up_w = make_weight(2 * width);
        layer.gpu_down_w = make_weight(width);
        auto input = rand_f32({rows, width}, rng, 0.3f);
        for (int i = 0; i < rows; ++i) input.data<float>()[i * width] = i == 7 ? -0.2f : 0.2f;
        const auto reference = ctx.upload(input, false);
        const auto batched = ctx.upload(input, false);
        auto indexed = reference, grouped = batched;
        layer.forward_prefill_cuda(ctx, indexed, rows, false);
        MoeTraceWork observation;
        layer.forward_prefill_cuda(ctx, grouped, rows, true, -1, -1, true, &observation);
        if (observation.hot_routes != rows * layer.cfg.top_k || observation.grouped_routes != observation.hot_routes ||
            observation.pcie_d2h_bytes || observation.pcie_h2d_bytes || observation.cpu_bytes != 0)
            throw std::runtime_error("Eager resident MoE must group every route without host staging");
        const auto expected = ctx.download(indexed);
        const auto actual = ctx.download(grouped);
        expect_close({actual.data<float>(), actual.data<float>() + rows * width},
                     {expected.data<float>(), expected.data<float>() + rows * width}, 1e-3, 2e-2,
                     "Grouped Q4_K MoE prefill and indexed GEMV");
        {
            auto captured = ctx.upload(input, false);
            MoeTraceWork graph_observation;
            CudaGraphExec graph;
            graph.capture(ctx.stream(), [&] {
                layer.forward_prefill_cuda(ctx, captured, rows, true, -1, -1, true, &graph_observation);
            });
            graph.launch(ctx.stream());
            const auto replayed = ctx.download(captured);
            if (graph_observation.grouped_routes != 0 || graph_observation.pcie_d2h_bytes != 0)
                throw std::runtime_error("CUDA Graph capture must use indexed MoE without staging");
            expect_close({replayed.data<float>(), replayed.data<float>() + rows * width},
                         {expected.data<float>(), expected.data<float>() + rows * width}, 1e-6, 1e-6,
                         "Grouped-eligible MoE capture and indexed GEMV");
        }
        {
            auto captured = ctx.upload(input, false);
            MoeTraceWork graph_observation;
            CudaGraphExec graph;
            graph.capture(ctx.stream(), [&] {
                layer.forward_prefill_cuda(ctx, captured, rows, true, -1, -1, true, &graph_observation, true);
            });
            graph.launch(ctx.stream());
            const auto replayed = ctx.download(captured);
            if (graph_observation.grouped_routes != rows * layer.cfg.top_k || graph_observation.pcie_d2h_bytes != 0)
                throw std::runtime_error("Grouped MMQ capture must route all rows on the device");
            expect_close({replayed.data<float>(), replayed.data<float>() + rows * width},
                         {expected.data<float>(), expected.data<float>() + rows * width}, 1e-3, 2e-2,
                         "Device grouped MoE graph and indexed GEMV");
        }
        {
            CudaSparseMoELayer mixed = layer;
            mixed.cfg.gpu_resident_experts = 2;
            mixed.gpu_gate_up_w = layer.gpu_gate_up_w.slice_dim0(0, 2);
            mixed.gpu_down_w = layer.gpu_down_w.slice_dim0(0, 2);
            mixed.cpu_gate_up_w = ctx.download(layer.gpu_gate_up_w.slice_dim0(2, 1));
            mixed.cpu_down_w = ctx.download(layer.gpu_down_w.slice_dim0(2, 1));
            auto out = ctx.upload(input, false);
            MoeTraceWork mixed_work;
            mixed.forward_prefill_cuda(ctx, out, rows, true, -1, -1, true, &mixed_work);
            if (!mixed_work.cpu_routes || mixed_work.grouped_routes != mixed_work.hot_routes ||
                mixed_work.hot_routes + mixed_work.cpu_routes != rows * mixed.cfg.top_k ||
                mixed_work.cpu_weight_bytes == 0)
                throw std::runtime_error("Grouped hot routes and CPU cold routes were not partitioned");
            const auto y = ctx.download(out);
            expect_close({y.data<float>(), y.data<float>() + rows * width},
                         {expected.data<float>(), expected.data<float>() + rows * width}, 1e-3, 2e-2,
                         "Mixed grouped GPU and CPU expert parity");
        }
        {
            // Rows=2 uses the reference serial route reduction; M=1 may
            // parallelize the same hot routes even when another route is cold.
            constexpr int top_k = 4;
            auto x = ctx.upload(input.slice_dim0(0, 2), false);
            HostTensor ids({2, top_k}, DType::I32);
            HostTensor weights({2, top_k}, DType::F32);
            HostTensor map({top_k}, DType::I32);
            const int32_t routes[] = {2, 3, 1, 0};
            const int32_t slots[] = {2, 0, -1, 1};
            std::copy_n(slots, top_k, map.data<int32_t>());
            for (int i = 0; i < 2 * top_k; ++i) {
                ids.data<int32_t>()[i] = routes[i % top_k];
                weights.data<float>()[i] = (i + 1) / 32.f;
            }
            auto di = ctx.upload(ids, false), dw = ctx.upload(weights, false), dm = ctx.upload(map, false);
            auto scratch = cuda_scratch(ctx, {2, top_k, width});
            auto y = cuda_scratch(ctx, {2, width});
            auto z = cuda_scratch(ctx, {1, width});
            const auto project = [&](int m, Tensor& out) {
                cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(), layer.gpu_gate_up_w.ptr(),
                    DType::Q4_K, nullptr, DType::F32, layer.gpu_down_w.ptr(), DType::Q4_K, dw.ptr<float>(),
                    out.ptr<float>(), scratch.ptr<float>(), width, width, top_k, experts, ctx.stream(), 0, false,
                    nullptr, nullptr, dm.ptr<int32_t>(), m, &ctx.scratch_arena());
            };
            project(2, y);
            project(1, z);
            const auto serial = ctx.download(y), parallel = ctx.download(z);
            expect_close({parallel.data<float>(), parallel.data<float>() + width},
                         {serial.data<float>(), serial.data<float>() + width}, 2e-6, 2e-6,
                         "Parallel resident decode routes with remap and cold miss");
        }
        ctx.set_mmq_crossover_m(crossover);
        ctx.scratch_arena().reset(sm);
        ctx.weight_arena().reset(wm);
    }
    // 5a. Hybrid 3:1 CUDA Graph vs Eager parity
    {
        HybridModelConfig cfg;
        cfg.arch = "hybrid";
        cfg.vocab_size = 256;
        cfg.num_layers = 4;
        cfg.dense.hidden_size = 256;
        cfg.dense.num_attention_heads = 4;
        cfg.dense.num_key_value_heads = 2;
        cfg.dense.head_dim = 64;
        cfg.dense.intermediate_size = 512;
        cfg.dense.max_seq_len = 256;
        cfg.gdn.hidden_size = 256;
        cfg.gdn.num_k_heads = 4;
        cfg.gdn.num_v_heads = 4;
        cfg.gdn.head_k_dim = 64;
        cfg.gdn.head_v_dim = 64;
        cfg.gdn.intermediate_size = 512;

        FusionModel m(cfg);
        m.init_synthetic(ctx, 505);
        const auto& st = m.fused_ir_graph().stats;
        if (st.sibling_merges < 4 || st.norm_linear_fusions < 8 || st.add_norm_linear_fusions < 4 || st.opt_nodes >= st.raw_nodes) {
            throw std::runtime_error("MiniGraph optimize_graph did not fuse expected ops: " + m.fused_ir_graph().summary());
        }
        std::cout << "  [PASS/CHECK] " << m.fused_ir_graph().summary() << "\n";
        m.reset_kv_and_state(ctx);
        auto logits_fused = m.forward_token_cuda(ctx, 1, 0, true, false);
        m.reset_kv_and_state(ctx);
        auto logits_raw = m.forward_token_cuda(ctx, 1, 0, false, false);
        std::vector<double> ref_l(logits_raw.begin(), logits_raw.end());
        expect_close(logits_fused, ref_l, 1e-4, 1e-4, "MiniGraph fused vs raw IR logits parity");

        m.reset_kv_and_state(ctx);
        auto out_eager = m.generate_cuda(ctx, {1, 10, 20}, 4, true, false);
        GenerationStats graph_stats;
        auto out_graph = m.generate_cuda(ctx, {1, 10, 20}, 4, true, true, &graph_stats);
        if (out_eager != out_graph || !graph_stats.used_cuda_graph) {
            throw std::runtime_error("CUDA Graph token generation diverged from eager!");
        }
        GenerationOptions sampling_options;
        sampling_options.sampling.temperature = 0.7f;
        sampling_options.sampling.top_k = 20;
        sampling_options.sampling.presence_penalty = 1.5f;
        sampling_options.sampling.seed = 123;
        auto stoch_eager = m.generate_cuda(ctx, {1, 10, 20}, 6, true, false, nullptr, false, 0, -1, sampling_options);
        auto stoch_graph = m.generate_cuda(ctx, {1, 10, 20}, 6, true, true, &graph_stats, false, 0, -1, sampling_options);
        if (stoch_eager != stoch_graph || !graph_stats.used_cuda_graph) {
            throw std::runtime_error("Stochastic CUDA Graph decoding diverged from eager or failed to replay graph");
        }
        // Verify batched GPU Top-K with presence_mask + per-row extra_seen_ids matches CPU Sampler::distribution.
        {
            constexpr int kRows = 4, kVocab = 5000, kK = 20;
            std::vector<float> h_logits(static_cast<size_t>(kRows) * kVocab);
            for (int r = 0; r < kRows; ++r) {
                for (int v = 0; v < kVocab; ++v) {
                    h_logits[static_cast<size_t>(r) * kVocab + v] =
                        std::sin(0.13f * (v + 1) + 1.7f * r) * 4.0f + ((v % 97 == r) ? 3.5f : 0.0f);
                }
            }
            std::vector<uint8_t> h_mask(kVocab, 0);
            h_mask[0] = 1; h_mask[97] = 1; h_mask[194] = 1;
            const std::vector<int32_t> h_extra = {1, 98, 195};
            auto& arena = ctx.scratch_arena();
            auto rw = arena.scoped_rewind();
            auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float)));
            auto* d_mask = static_cast<uint8_t*>(arena.alloc(h_mask.size()));
            auto* d_extra = static_cast<int32_t*>(arena.alloc(h_extra.size() * sizeof(int32_t)));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_extra, h_extra.data(), h_extra.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
            auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(kRows) * kK * sizeof(float)));
            auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(kRows) * kK * sizeof(int32_t)));
            void* scratch = arena.alloc(cuda_ops::topk_batch_scratch_bytes(kRows, kK));
            cuda_ops::topk_batch_f32(d_logits, kRows, kVocab, kK, d_vals, d_ids,
                                     ctx.stream(), scratch, d_mask, 1.5f, d_extra);
            std::vector<float> got_vals(static_cast<size_t>(kRows) * kK);
            std::vector<int32_t> got_ids(static_cast<size_t>(kRows) * kK);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(got_vals.data(), d_vals, got_vals.size() * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            SamplingParams sp;
            sp.temperature = 0.8f; sp.top_k = kK; sp.top_p = 0.95f; sp.min_p = 0.0f;
            sp.presence_penalty = 1.5f; sp.prompt_tokens = 1;
            std::vector<int32_t> recent = {999, 0, 97, 194};
            for (int r = 0; r < kRows; ++r) {
                if (r > 0) recent.push_back(h_extra[static_cast<size_t>(r - 1)]);
                const auto ref = Sampler::distribution(h_logits.data() + static_cast<size_t>(r) * kVocab, kVocab, recent, sp);
                const auto got = Sampler::distribution_topk(
                    std::span<const float>(got_vals).subspan(static_cast<size_t>(r) * kK, kK),
                    std::span<const int32_t>(got_ids).subspan(static_cast<size_t>(r) * kK, kK), sp);
                if (ref.size() != got.size()) throw std::runtime_error("Batched GPU Top-K presence_penalty size mismatch");
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (ref[i].second != got[i].second || std::abs(ref[i].first - got[i].first) > 1e-5)
                        throw std::runtime_error("Batched GPU Top-K presence_penalty distribution mismatch");
                }
            }
        }
        std::cout << "  [PASS/CHECK] CUDA Graph 4-layer Hybrid 3:1 + stochastic Top-K/presence_penalty parity exact match\n";
        // Verify JSON grammar GPU Top-K fast-path + CUDA Graph matches eager full-vocab json.mask bit-for-bit.
        {
            BpeTokenizer byte_tok;
            byte_tok.init_byte_fallback(cfg.vocab_size);
            JsonConstraint jc(byte_tok, cfg.vocab_size, true);
            FusionModel draft(cfg);
            draft.init_synthetic(ctx, 505);
            JsonConstraint literal(byte_tok, cfg.vocab_size, JsonRoot::null);
            for (const bool is_stoch : {false, true}) {
                GenerationOptions jopt;
                jopt.json_constraint = &jc;
                jopt.sampling.temperature = is_stoch ? 0.8f : 0.0f;
                jopt.sampling.top_k = is_stoch ? 20 : 1;
                jopt.sampling.presence_penalty = is_stoch ? 1.5f : 0.0f;
                jopt.sampling.seed = 77;
                GenerationStats jg_stats{};
                auto j_eager = m.generate_cuda(ctx, {1, 10, 20}, 8, true, false, nullptr, false, 0, -1, jopt);
                auto j_graph = m.generate_cuda(ctx, {1, 10, 20}, 8, true, true, &jg_stats, false, 0, -1, jopt);
                if (j_eager != j_graph || !jg_stats.used_cuda_graph) {
                    throw std::runtime_error("JSON grammar CUDA Graph + GPU Top-K diverged from eager");
                }
                const std::vector<int32_t> prompt{1, 10, 20};
                jopt.json_constraint = &literal;
                jopt.open_thought = true;
                jopt.think_close_id = 255;
                jopt.thinking_budget = 4;
                jopt.draft_tokens = 2;
                const auto check_thought = [&](bool speculate, size_t prompt_tokens) {
                    jopt.sampling.prompt_tokens = prompt_tokens;
                    jopt.draft_model = speculate ? &draft : nullptr;
                    // An empty repeat window leaves scores unchanged but forces full logits.
                    auto full = jopt;
                    full.sampling.repeat_penalty = 1.1f;
                    full.sampling.repeat_last_n = 0;
                    const auto ref = m.generate_cuda(ctx, prompt, 9, true, false, nullptr, false, 0, -1, full);
                    GenerationStats stats;
                    const auto got = m.generate_cuda(ctx, prompt, 9, true, true, &stats, false, 0, -1, jopt);
                    if (got != ref || got.size() != prompt.size() + 9 ||
                        got[prompt.size() + jopt.thinking_budget] != jopt.think_close_id ||
                        !stats.json_complete || (speculate && !stats.spec_proposed))
                        throw std::runtime_error("CUDA JSON Top-K diverged across the thought boundary");
                };
                for (bool speculate : {true, false}) {
                    check_thought(speculate, prompt.size());
                    if (is_stoch) {
                        check_thought(speculate, 0);
                        check_thought(speculate, 1);
                    }
                }
            }
            std::cout << "  [PASS/CHECK] JSON grammar CUDA Graph + GPU Top-K fast-path exact parity\n";
        }
    }

    // 5a-2. Sparse MoE CUDA Graph vs Eager parity
    ctx.weight_arena().reset();
    ctx.scratch_arena().reset();
    {
        HybridModelConfig cfg;
        cfg.arch = "moe";
        cfg.vocab_size = 256;
        cfg.num_layers = 2;
        cfg.moe.hidden_size = 128;
        cfg.moe.intermediate_size = 128;
        cfg.moe.num_experts = 4;
        cfg.moe.top_k = 2;
        cfg.moe.gpu_resident_experts = 4;
        cfg.moe.shared_intermediate_size = 128;

        FusionModel m(cfg);
        m.init_synthetic(ctx, 506);
        auto out_eager = m.generate_cuda(ctx, {1, 5, 9}, 4, true, false);
        auto out_graph = m.generate_cuda(ctx, {1, 5, 9}, 4, true, true);
        if (out_eager != out_graph) {
            throw std::runtime_error("CUDA Graph MoE token generation diverged from eager!");
        }
        std::cout << "  [PASS/CHECK] CUDA Graph 2-layer Sparse MoE token parity exact match\n";

        cfg.num_layers = 3;
        cfg.gpu_experts = {4, 2, 0};
        FusionModel mixed(cfg);
        mixed.init_synthetic(ctx, 506);
        GenerationOptions options;
        options.warn_on_graph_fallback = true;
        GenerationStats graph_stats;
        const auto eager = mixed.generate_cuda(ctx, {1, 5, 9}, 8, true, false);
        const auto prefix = mixed.generate_cuda(ctx, {1, 5, 9}, 8, true, true, &graph_stats, false, 0, -1, options);
        if (!graph_stats.used_cuda_graph || eager != prefix)
            throw std::runtime_error("CUDA MoE prefix graph must preserve greedy tokens across full, partial and CPU layers");
        mixed.reset_kv_and_state(ctx);
        const auto eager_logits = mixed.forward_token_cuda(ctx, 1, 0, true, false);
        mixed.reset_kv_and_state(ctx);
        if (eager_logits != mixed.forward_token_cuda(ctx, 1, 0, true, true))
            throw std::runtime_error("CUDA MoE prefix graph must preserve logits");
        std::cout << "  [PASS] MoE full/hybrid/CPU prefix Graph logits and 8/8 token parity\n";

        constexpr int prefill_rows = 3;
        OpTrace trace;
        mixed.bench_model_cuda(ctx, prefill_rows, 0, 1, false, &trace);
        size_t traced = 0;
        for (const auto& op : trace.ops) {
            if (!op.moe) continue;
            const auto& layer = mixed.moe_layers().at(traced++);
            const int64_t h = layer.cfg.hidden_size, inter = layer.cfg.intermediate_size;
            const int64_t projections = h * layer.cfg.num_experts +
                3 * h * (inter * layer.cfg.top_k + layer.cfg.shared_intermediate_size);
            if (op.flops != 2 * prefill_rows * projections || op.compute_class != "mixed")
                throw std::runtime_error("CUDA MoE trace must count router and all active expert projections");
        }
        if (traced != mixed.moe_layers().size())
            throw std::runtime_error("CUDA prefill trace must include every MoE layer");
    }

    // 5b. Sparse MoE all-GPU vs partial CPU-offload parity
    ctx.weight_arena().reset();
    ctx.scratch_arena().reset();
    {
        MoEConfig mc;
        mc.hidden_size = 128;
        mc.intermediate_size = 128;
        mc.num_experts = 6;
        mc.top_k = 2;
        mc.has_shared_expert = true;
        mc.shared_intermediate_size = 128;

        std::mt19937_64 rng(606);
        HostTensor h_x = rand_f32({mc.hidden_size}, rng, 0.3f);
        HostTensor h_nw = rand_f32({mc.hidden_size}, rng, 0.5f);
        HostTensor h_rw = rand_f32({mc.num_experts, mc.hidden_size}, rng, 0.2f);
        HostTensor h_gu = rand_f32({mc.num_experts, 2 * mc.intermediate_size, mc.hidden_size}, rng, 0.1f);
        HostTensor h_dn = rand_f32({mc.num_experts, mc.hidden_size, mc.intermediate_size}, rng, 0.1f);
        HostTensor h_sgu = rand_f32({2 * mc.shared_intermediate_size, mc.hidden_size}, rng, 0.1f);
        HostTensor h_sdn = rand_f32({mc.hidden_size, mc.shared_intermediate_size}, rng, 0.1f);

        CudaSparseMoELayer l_gpu;
        l_gpu.cfg = mc;
        l_gpu.cfg.gpu_resident_experts = 6;
        l_gpu.norm_w = ctx.upload(h_nw, true);
        l_gpu.router_w = ctx.upload(h_rw, true);
        l_gpu.gpu_gate_up_w = ctx.upload(h_gu, true);
        l_gpu.gpu_down_w = ctx.upload(h_dn, true);
        l_gpu.shared_gate_up_w = ctx.upload(h_sgu, true);
        l_gpu.shared_down_w = ctx.upload(h_sdn, true);

        CudaSparseMoELayer l_off;
        l_off.cfg = mc;
        l_off.cfg.gpu_resident_experts = 3;  // experts 3..5 offloaded to CPU!
        l_off.norm_w = l_gpu.norm_w;
        l_off.router_w = l_gpu.router_w;
        l_off.gpu_gate_up_w = ctx.upload(HostTensor::create({3, 2 * mc.intermediate_size, mc.hidden_size}, DType::F32), true);
        l_off.gpu_down_w = ctx.upload(HostTensor::create({3, mc.hidden_size, mc.intermediate_size}, DType::F32), true);
        // Copy first 3 experts to GPU, last 3 to CPU
        FUSIONRT_CUDA_CHECK(cudaMemcpy(l_off.gpu_gate_up_w.ptr(), l_gpu.gpu_gate_up_w.ptr(), l_off.gpu_gate_up_w.nbytes(), cudaMemcpyDeviceToDevice));
        FUSIONRT_CUDA_CHECK(cudaMemcpy(l_off.gpu_down_w.ptr(), l_gpu.gpu_down_w.ptr(), l_off.gpu_down_w.nbytes(), cudaMemcpyDeviceToDevice));
        l_off.cpu_gate_up_w = HostTensor::create({3, 2 * mc.intermediate_size, mc.hidden_size}, DType::F32);
        l_off.cpu_down_w = HostTensor::create({3, mc.hidden_size, mc.intermediate_size}, DType::F32);
        std::memcpy(l_off.cpu_gate_up_w.storage.data(), h_gu.storage.data() + l_off.gpu_gate_up_w.nbytes(), l_off.cpu_gate_up_w.storage.size());
        std::memcpy(l_off.cpu_down_w.storage.data(), h_dn.storage.data() + l_off.gpu_down_w.nbytes(), l_off.cpu_down_w.storage.size());
        l_off.shared_gate_up_w = l_gpu.shared_gate_up_w;
        l_off.shared_down_w = l_gpu.shared_down_w;

        Tensor x1 = ctx.upload(h_x, false);
        Tensor x2 = ctx.upload(h_x, false);
        l_gpu.forward_cuda(ctx, x1);
        l_off.forward_cuda(ctx, x2);
        HostTensor h1 = ctx.download(x1);
        HostTensor h2 = ctx.download(x2);
        std::vector<double> ref(h1.data<float>(), h1.data<float>() + mc.hidden_size);
        expect_close(std::vector<float>(h2.data<float>(), h2.data<float>() + mc.hidden_size), ref, 1e-4, 1e-4, "MoE GPU-resident vs CPU-offload parity");
    }
    test_elastic_two_tier_l2_and_swap_recycling();
    test_elastic_regrow_policy();
    test_elastic_decode_pool(ctx);
    test_elastic_regrow_three_banks_and_rollback(ctx);
    test_shared_prefill_finish_and_non_donor_preservation(ctx);
}
#endif

#if defined(FUSIONRT_ENABLE_CUDA) && defined(FUSIONRT_ENABLE_VULKAN)
void test_phase2_loaders_prefill_and_vulkan_e2e(CudaContext& cuda_ctx) {
    std::cout << "[8/8] Testing full GGUF/Safetensors loading, batched prefill, and Vulkan E2E parity...\n";
    std::mt19937_64 rng(909);
    const TestTempDirectory fixture("phase2");
    const auto& tmp_dir = fixture.dir;

    // 8a. Full 2-layer Qwen3/Llama-style GGUF (Q4_0 weights!) + explicit missing-tensor rejection
    {
        int H = 64, nq = 4, nkv = 2, hd = 16, inter = 128, vocab = 64, nlayers = 2;
        int q_dim = nq * hd, kv_dim = nkv * hd;
        auto q4_mat = [&](int rows, int cols) {
            HostTensor f = rand_f32({rows, cols}, rng, 0.1f);
            HostTensor q = HostTensor::create({rows, cols}, DType::Q4_0);
            int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                quantize_row_q4_0(f.data<float>() + r * cols,
                                  reinterpret_cast<BlockQ4_0*>(q.storage.data()) + r * nb, cols);
            }
            return q;
        };

        std::map<std::string, GgufMetaValue> meta;
        meta["general.architecture"] = std::string("llama");
        meta["llama.block_count"] = static_cast<int32_t>(nlayers);
        meta["llama.embedding_length"] = static_cast<int32_t>(H);
        meta["llama.attention.head_count"] = static_cast<int32_t>(nq);
        meta["llama.attention.head_count_kv"] = static_cast<int32_t>(nkv);
        meta["llama.attention.key_length"] = static_cast<int32_t>(hd);
        meta["llama.feed_forward_length"] = static_cast<int32_t>(inter);
        meta["llama.context_length"] = static_cast<int32_t>(256);
        meta["llama.rope.freq_base"] = 10000.0f;
        meta["llama.rope.dimension_count"] = static_cast<int32_t>(hd);
        meta["llama.attention.layer_norm_rms_epsilon"] = 1e-6f;
        std::vector<std::string> toks(static_cast<size_t>(vocab));
        for (int i = 0; i < vocab; ++i) toks[static_cast<size_t>(i)] = "t" + std::to_string(i);
        meta["tokenizer.ggml.tokens"] = toks;

        std::vector<std::pair<std::string, HostTensor>> tensors;
        tensors.emplace_back("token_embd.weight", q4_mat(vocab, H));
        tensors.emplace_back("output_norm.weight", make_ones_f32({H}));
        tensors.emplace_back("output.weight", q4_mat(vocab, H));
        for (int l = 0; l < nlayers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            tensors.emplace_back(p + "attn_norm.weight", make_ones_f32({H}));
            tensors.emplace_back(p + "attn_q.weight", q4_mat(q_dim, H));
            tensors.emplace_back(p + "attn_k.weight", q4_mat(kv_dim, H));
            tensors.emplace_back(p + "attn_v.weight", q4_mat(kv_dim, H));
            tensors.emplace_back(p + "attn_output.weight", q4_mat(H, q_dim));
            tensors.emplace_back(p + "ffn_norm.weight", make_ones_f32({H}));
            tensors.emplace_back(p + "ffn_gate.weight", q4_mat(inter, H));
            tensors.emplace_back(p + "ffn_up.weight", q4_mat(inter, H));
            tensors.emplace_back(p + "ffn_down.weight", q4_mat(H, inter));
        }

        std::string gguf_p = (tmp_dir / "full_q4.gguf").string();
        std::string err;
        if (!GgufFile::write_v3(gguf_p, meta, tensors, &err)) throw std::runtime_error(err);

        cuda_ctx.weight_arena().reset();
        cuda_ctx.scratch_arena().reset();
        FusionModel m_cuda(HybridModelConfig{});
        if (!m_cuda.load_gguf(cuda_ctx, gguf_p, &err)) throw std::runtime_error("Full GGUF CUDA load failed: " + err);
        if (m_cuda.dense_layers().size() != 2 || m_cuda.dense_layers()[0].o_proj.dtype != DType::Q4_0) {
            throw std::runtime_error("GGUF loader failed to preserve Q4_0 weights on GPU!");
        }
        auto cuda_ids = m_cuda.generate_cuda(cuda_ctx, {1, 5, 9}, 4, true, false);

        VkContext vk(0, 64, 64);
        FusionModel m_vk(HybridModelConfig{});
        if (!m_vk.load_gguf_vulkan(vk, gguf_p, &err)) throw std::runtime_error("Full GGUF Vulkan load failed: " + err);
        auto vk_ids = m_vk.generate_vulkan(vk, {1, 5, 9}, 4);
        if (cuda_ids != vk_ids) throw std::runtime_error("Full Q4_0 GGUF CUDA vs Vulkan token mismatch!");
        std::cout << "  [PASS/CHECK] Full 2-layer Q4_0 GGUF CUDA vs Vulkan exact token parity\n";

        // Test explicit missing-tensor rejection (drop last tensor)
        tensors.pop_back();
        std::string bad_gguf = (tmp_dir / "incomplete.gguf").string();
        GgufFile::write_v3(bad_gguf, meta, tensors, &err);
        FusionModel m_bad(HybridModelConfig{});
        if (m_bad.load_gguf(cuda_ctx, bad_gguf, &err)) {
            throw std::runtime_error("Expected load_gguf to fail on incomplete GGUF!");
        }
        std::cout << "  [PASS/CHECK] Incomplete GGUF explicitly rejected: " << err << "\n";
    }

    // 8b. Single-file F16 and mixed-codec sharded Safetensors loading and parity.
    {
        int H = 64, nq = 4, nkv = 2, hd = 16, inter = 128, vocab = 64;
        int q_dim = nq * hd, kv_dim = nkv * hd;
        auto f16_mat = [&](int rows, int cols) {
            HostTensor f = rand_f32({rows, cols}, rng, 0.1f);
            HostTensor h = HostTensor::create({rows, cols}, DType::F16);
            convert_f32_to_f16(f.data<float>(), reinterpret_cast<uint16_t*>(h.storage.data()), rows * cols);
            return h;
        };
        auto ones_f16 = [&](int n) {
            HostTensor f = make_ones_f32({n});
            HostTensor h = HostTensor::create({n}, DType::F16);
            convert_f32_to_f16(f.data<float>(), reinterpret_cast<uint16_t*>(h.storage.data()), n);
            return h;
        };
        std::string st_p = (tmp_dir / "model.safetensors").string();
        std::string cfg_p = (tmp_dir / "config.json").string();
        {
            std::ofstream ofs(cfg_p);
            ofs << "{\"model_type\":\"llama\",\"hidden_size\":64,\"num_hidden_layers\":1,"
                << "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,"
                << "\"intermediate_size\":128,\"vocab_size\":64,\"tie_word_embeddings\":false,"
                << "\"quantization_config\":{\"weight_block_size\":[32,64]}}";
        }
        std::vector<std::pair<std::string, HostTensor>> tensors;
        tensors.emplace_back("model.embed_tokens.weight", f16_mat(vocab, H));
        tensors.emplace_back("model.norm.weight", ones_f16(H));
        tensors.emplace_back("lm_head.weight", f16_mat(vocab, H));
        tensors.emplace_back("model.layers.0.input_layernorm.weight", ones_f16(H));
        tensors.emplace_back("model.layers.0.self_attn.q_proj.weight", f16_mat(q_dim, H));
        tensors.emplace_back("model.layers.0.self_attn.k_proj.weight", f16_mat(kv_dim, H));
        tensors.emplace_back("model.layers.0.self_attn.v_proj.weight", f16_mat(kv_dim, H));
        tensors.emplace_back("model.layers.0.self_attn.o_proj.weight", f16_mat(H, q_dim));
        tensors.emplace_back("model.layers.0.post_attention_layernorm.weight", ones_f16(H));
        tensors.emplace_back("model.layers.0.mlp.gate_proj.weight", f16_mat(inter, H));
        tensors.emplace_back("model.layers.0.mlp.up_proj.weight", f16_mat(inter, H));
        tensors.emplace_back("model.layers.0.mlp.down_proj.weight", f16_mat(H, inter));

        std::string err;
        const std::string o_proj = "model.layers.0.self_attn.o_proj.weight";
        const std::string gate = "model.layers.0.mlp.gate_proj.weight";
        const std::string up = "model.layers.0.mlp.up_proj.weight";
        auto reference = std::move(tensors);
        std::vector<std::pair<std::string, HostTensor>> shard1, shard2;
        const auto scalar = [](float value) {
            auto t = make_ones_f32({1});
            t.data<float>()[0] = value;
            return t;
        };
        for (auto& [name, tensor] : reference) {
            if (name == o_proj) {
                HostTensor fp8({H, q_dim}, DType::F8_E5M2);
                for (int i = 0; i < fp8.desc.numel(); ++i) fp8.storage[i] = (i % 11) + 0x20;
                tensor = model_io::to_f32_host(fp8);
                shard1.emplace_back(name, std::move(fp8));
            } else if (name.ends_with(".down_proj.weight")) {
                auto raw_fp8 = model_io::quantize_host_matrix(model_io::to_f32_host(tensor), DType::F8_E4M3);
                HostTensor scales({H / 32, inter / 64}, DType::F32);
                for (int i = 0; i < 4; ++i) scales.data<float>()[i] = 0.5f + i * 0.25f;
                tensor = model_io::to_f32_host(raw_fp8);
                for (int r = 0; r < H; ++r)
                    for (int c = 0; c < inter; ++c)
                        tensor.data<float>()[r * inter + c] *= scales.data<float>()[r / 32 * (inter / 64) + c / 64];
                shard1.emplace_back(name, std::move(raw_fp8));
                shard2.emplace_back(name + "_scale_inv", std::move(scales));
            } else if (name == gate || name == up) {
                HostTensor packed({inter, H / 2}, DType::U8), scales({inter, H / 16}, DType::F8_E4M3);
                std::fill(scales.storage.begin(), scales.storage.end(), 0x20); // 1/8
                const float global_scale = name == gate ? 0.75f : 0.625f;
                tensor = model_io::make_zeros_f32({inter, H});
                for (int64_t i = 0; i < packed.desc.numel(); ++i) {
                    const int lo = i % 2 + 1, hi = i % 3 + 9;
                    packed.storage[i] = static_cast<uint8_t>(lo | (hi << 4));
                    constexpr float fp4[] = {0.f, 0.5f, 1.f, 1.5f};
                    tensor.data<float>()[2 * i] = fp4[lo] * 0.125f * global_scale;
                    tensor.data<float>()[2 * i + 1] = -fp4[hi - 8] * 0.125f * global_scale;
                }
                shard1.emplace_back(name == gate ? name : name + "_packed", std::move(packed));
                shard2.emplace_back(name + "_scale", std::move(scales));
                shard2.emplace_back(name + (name == gate ? "_scale_2" : "_global_scale"),
                                    scalar(name == gate ? global_scale : 1.f / global_scale));
            } else {
                if (name == "model.embed_tokens.weight")
                    tensor = model_io::quantize_host_matrix(model_io::to_f32_host(tensor), DType::BF16);
                shard2.emplace_back(name, tensor);
            }
        }
        constexpr const char* part1 = "model-00001-of-00002.safetensors";
        constexpr const char* part2 = "model-00002-of-00002.safetensors";
        const auto index = (tmp_dir / "model.safetensors.index.json").string();
        if (!SafetensorsFile::write((tmp_dir / part1).string(), {}, shard1, &err) ||
            !SafetensorsFile::write((tmp_dir / part2).string(), {}, shard2, &err) ||
            !SafetensorsFile::write(st_p, {}, reference, &err)) throw std::runtime_error(err);
        JsonObject weight_map;
        for (const auto& [name, tensor] : shard1) weight_map[name] = part1;
        for (const auto& [name, tensor] : shard2) weight_map[name] = part2;
        const auto write_index = [&](const JsonObject& map) {
            std::ofstream(index) << JsonValue(JsonObject{{"weight_map", map}}).dump();
        };
        auto wrong_map = weight_map;
        wrong_map[o_proj] = part2;
        write_index(wrong_map);
        SafetensorsCheckpoint checkpoint;
        if (checkpoint.load(index, &err)) throw std::runtime_error("Accepted tensor mapped to wrong shard");
        write_index(weight_map);
        model_io::LoadedModelRaw raw;
        if (!model_io::parse_safetensors_model_raw(tmp_dir.string(), 128, raw, &err)) throw std::runtime_error(err);
        auto paths = raw.checkpoint_paths;
        std::vector<std::string> expected_paths{index, (tmp_dir / part1).string(), (tmp_dir / part2).string(),
                                          (tmp_dir / "config.json").string()};
        std::ranges::sort(paths);
        std::ranges::sort(expected_paths);
        if (paths != expected_paths) throw std::runtime_error("Cache identity must include only the loaded HF checkpoint files");
        if (raw.layers[0].o_proj.desc.dtype != DType::F8_E5M2 || raw.layers[0].gate_up.desc.dtype != DType::NVFP4_SCALED)
            throw std::runtime_error("Sharded loader discarded FP8 or NVFP4 packed weights");

        const auto ref_tensor = [&](const std::string& name) -> const HostTensor& {
            return std::ranges::find_if(reference, [&](const auto& item) { return item.first == name; })->second;
        };
        const auto check_weights = [&](const HostTensor& packed, const HostTensor& expanded) {
            const auto actual = model_io::to_f32_host(packed);
            if (!std::ranges::equal(std::span(actual.data<float>(), actual.desc.numel()),
                                    std::span(expanded.data<float>(), expanded.desc.numel())))
                throw std::runtime_error("Safetensors codec or scale sidecar changed expanded weights");
        };
        check_weights(raw.layers[0].o_proj, ref_tensor(o_proj));
        check_weights(raw.layers[0].gate_up, model_io::concat_rows_same_dtype({ref_tensor(gate), ref_tensor(up)}));
        check_weights(raw.layers[0].down, ref_tensor("model.layers.0.mlp.down_proj.weight"));

        const std::vector<int32_t> prompt{1, 3, 7, 5, 4};
        std::vector<float> expected;
        std::vector<int32_t> expected_ids;
        const auto check_logits = [&](const char* backend, const std::vector<float>& logits, const auto& ids) {
            const auto error = codec_rel_l2(logits, expected);
            const auto top = [](const auto& row) { return std::max_element(row.begin(), row.end()) - row.begin(); };
            // Packed and expanded projections can round activations differently in FP16 epilogues.
            if (!(error < 5e-4) || top(logits) != top(expected) || ids != expected_ids)
                throw std::runtime_error(std::string(backend) + " sharded Safetensors logits rel_l2=" + std::to_string(error));
            std::cout << "  [PASS] " << backend << " sharded BF16/FP8/NVFP4 logits rel_l2=" << error << " top-1 match\n";
        };
        for (const bool packed : {false, true}) {
            cuda_ctx.weight_arena().reset();
            cuda_ctx.scratch_arena().reset();
            FusionModel cuda_model(HybridModelConfig{});
            if (!cuda_model.load_safetensors(cuda_ctx, packed ? tmp_dir.string() : st_p, &err, 128))
                throw std::runtime_error(err);
            const auto logits = cuda_model.forward_prefill_cuda(cuda_ctx, prompt, 0);
            const auto ids = cuda_model.generate_cuda(cuda_ctx, prompt, 2, true, false);
            if (packed) check_logits("CUDA", logits, ids);
            else {
                if (cuda_model.dense_layers().front().q_proj.dtype != DType::F16 || ids.size() != prompt.size() + 2)
                    throw std::runtime_error("Single-file Safetensors failed to preserve F16 projections or generate");
                expected = logits;
                expected_ids = ids;
            }
        }
        VkContext vk(0, 64, 64);
        vk.set_kv_dtype(cuda_ctx.kv_dtype());
        FusionModel vk_model(HybridModelConfig{});
        if (!vk_model.load_safetensors_vulkan(vk, index, &err, 128)) throw std::runtime_error(err);
        const auto logits = vk_model.forward_prefill_vulkan(vk, prompt, 0);
        check_logits("Vulkan", logits, vk_model.generate_vulkan(vk, prompt, 2));
        std::cout << "  [PASS] Sharded BF16/FP8/NVFP4 Safetensors matches expanded CUDA and Vulkan inference\n";
    }

    // 8c. Batched Prefill (M=5) vs Token-by-Token + Vulkan E2E parity across architectures
    for (const std::string& arch : {"dense", "hybrid", "moe"}) {
        cuda_ctx.weight_arena().reset();
        cuda_ctx.scratch_arena().reset();
        HybridModelConfig cfg;
        cfg.arch = arch;
        cfg.vocab_size = 128;
        cfg.num_layers = 4;
        cfg.dense.hidden_size = 128;
        cfg.dense.num_attention_heads = 4;
        cfg.dense.num_key_value_heads = 2;
        cfg.dense.head_dim = 32;
        cfg.dense.intermediate_size = 256;
        cfg.dense.max_seq_len = 256;
        cfg.gdn.hidden_size = 128;
        cfg.gdn.num_k_heads = 2;
        cfg.gdn.num_v_heads = 4;
        cfg.gdn.head_k_dim = 32;
        cfg.gdn.head_v_dim = 32;
        cfg.gdn.intermediate_size = 256;
        cfg.moe.hidden_size = 128;
        cfg.moe.intermediate_size = 128;
        cfg.moe.num_experts = 4;
        cfg.moe.top_k = 2;
        cfg.moe.gpu_resident_experts = 4;
        cfg.moe.shared_intermediate_size = 128;

        FusionModel m_cuda(cfg);
        m_cuda.init_synthetic(cuda_ctx, 999);
        std::vector<int32_t> prompt = {1, 11, 22, 33, 44};

        // Token-by-token reference
        m_cuda.reset_kv_and_state(cuda_ctx);
        std::vector<float> ref_logits;
        for (int p = 0; p < static_cast<int>(prompt.size()); ++p) {
            ref_logits = m_cuda.forward_token_cuda(cuda_ctx, prompt[static_cast<size_t>(p)], p, true, false);
        }
        // Batched prefill
        m_cuda.reset_kv_and_state(cuda_ctx);
        auto pf_logits = m_cuda.forward_prefill_cuda(cuda_ctx, prompt, 0, true);
        std::vector<double> ref_d(ref_logits.begin(), ref_logits.end());
        expect_close(pf_logits, ref_d, 1e-4, 1e-4, "Batched prefill M=5 vs sequential (" + arch + ")");

        auto cuda_gen = m_cuda.generate_cuda(cuda_ctx, prompt, 3, true, false);
        auto vk_devs = VkContext::enumerate_devices();
        for (const auto& vd : vk_devs) {
            VkContext vk(vd.device_index, 128, 128);
            FusionModel m_vk(cfg);
            m_vk.init_synthetic_vulkan(vk, 999);
            auto vk_gen = m_vk.generate_vulkan(vk, prompt, 3);
            if (cuda_gen != vk_gen) {
                const auto [expected, actual] = std::mismatch(cuda_gen.begin(), cuda_gen.end(), vk_gen.begin(), vk_gen.end());
                std::cerr << "  Token index " << (expected - cuda_gen.begin())
                          << ", CUDA " << (expected == cuda_gen.end() ? -1 : *expected)
                          << ", Vulkan " << (actual == vk_gen.end() ? -1 : *actual) << '\n';
                throw std::runtime_error("Vulkan E2E generation diverged from CUDA on " + vd.name + " (" + arch + ")");
            }
            std::cout << "  [PASS/CHECK] Vulkan[" << vd.device_index << "] E2E " << arch << " token parity vs CUDA\n";
            if (arch == "dense") {
                m_vk.reset_kv_and_state_vulkan(vk);
                const auto readback = m_vk.forward_prefill_vulkan(vk, prompt, 0);
                expect_close(readback, ref_d, 1e-4, 1e-4,
                             "Vulkan[" + std::to_string(vd.device_index) + "] dense prefill logits readback vs CUDA");
            }
        }
    }

}
#endif

void test_review_gguf_validation() {
    struct Fixture {
        std::string path = "test-review-gguf.gguf";
        ~Fixture() { std::error_code error; std::filesystem::remove(path, error); }
    } fixture;
    std::string error;
    {
        HostTensor weight({6}, DType::F32);
        weight.data<float>()[5] = 23.f;
        weight.storage.push_back(0xff);
        const std::map<std::string, GgufMetaValue> meta{{"general.alignment", uint32_t{64}}};
        GgufFile gguf;
        if (!GgufFile::write_v3(fixture.path, meta, {{"first", weight}, {"second", weight}}, &error) ||
            !gguf.load(fixture.path, &error) || gguf.find_tensor("second")->offset != 64 ||
            gguf.read_tensor("second").data<float>()[5] != 23.f)
            throw std::runtime_error("GGUF writer must use the configured alignment and bounded payload: " + error);
        gguf = {};
        weight.storage.resize(20);
        if (GgufFile::write_v3(fixture.path, meta, {{"truncated", weight}}, &error) ||
            !gguf.load(fixture.path, &error) || !gguf.find_tensor("second"))
            throw std::runtime_error("GGUF writer must validate payloads before replacing the file");
    }
    for (const auto dtype : {DType::F16, DType::BF16, DType::F32, DType::I32, DType::Q6_K}) {
        const int cols = dtype == DType::Q6_K ? 256 : 4;
        const HostTensor weight({cols}, dtype);
        GgufFile gguf;
        if (!GgufFile::write_v3(fixture.path, {}, {{"v", weight}, {"next", weight}}, &error) ||
            !gguf.load(fixture.path, &error)) throw std::runtime_error(error);
        gguf = {};
        constexpr int first_tensor_offset = 24 + 8 + 1 + 4 + 8 + 4;
        {
            std::fstream file(fixture.path, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(first_tensor_offset);
            file.put(dtype == DType::F32 || dtype == DType::I32 ? '\x02' : '\x01');
            if (!file) throw std::runtime_error("Could not construct misaligned GGUF fixture");
        }
        if (gguf.load(fixture.path, &error) || !error.starts_with("Misaligned GGUF tensor offset"))
            throw std::runtime_error("GGUF must reject misaligned data");
    }
    {
        const std::map<std::string, GgufMetaValue> meta{
            {"tokenizer.ggml.model", std::string("gemma4")},
            {"tokenizer.ggml.tokens", std::vector<std::string>{"a", "\xe2\x96\x81", "b"}}
        };
        GgufFile gguf;
        BpeTokenizer tokenizer;
        if (!GgufFile::write_v3(fixture.path, meta, {}, &error) || !gguf.load(fixture.path, &error) ||
            !tokenizer.load_from_gguf(gguf) || tokenizer.encode("a b", false) != std::vector<int32_t>{0,1,2})
            throw std::runtime_error("Gemma 4 must normalize spaces with an empty merge table");
    }
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("moe")}, {"moe.block_count", uint32_t{1}},
        {"moe.embedding_length", uint32_t{8}}, {"moe.attention.head_count", uint32_t{1}},
        {"moe.expert_count", uint32_t{2}}, {"moe.expert_feed_forward_length", uint32_t{4}}
    };
    std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", HostTensor({8,8}, DType::F32)}, {"output_norm.weight", HostTensor({8}, DType::F32)},
        {"blk.0.ffn_norm.weight", HostTensor({8}, DType::F32)}, {"blk.0.ffn_gate_inp.weight", HostTensor({2,8}, DType::F32)}
    };
    for (int e = 0; e < 2; ++e) {
        const auto suffix = std::to_string(e) + ".weight";
        weights.emplace_back("blk.0.ffn_gate." + suffix, HostTensor({4,8}, DType::F32));
        weights.emplace_back("blk.0.ffn_up." + suffix, HostTensor({4,8}, DType::F32));
        weights.emplace_back("blk.0.ffn_down." + suffix, HostTensor({8,4}, DType::F32));
    }
    for (const auto* key : {"moe.block_count", "moe.embedding_length", "moe.attention.head_count",
                            "moe.context_length", "moe.ssm.inner_size", "moe.expert_count"}) {
        auto malformed = meta;
        malformed[key] = INT64_C(0x100000001);
        model_io::LoadedModelRaw raw;
        if (!GgufFile::write_v3(fixture.path, malformed, weights, &error))
            throw std::runtime_error(error);
        if (model_io::parse_gguf_model_raw(fixture.path, 16, raw, &error) || !error.ends_with(key))
            throw std::runtime_error(std::string("GGUF accepted out-of-range metadata: ") + key);
    }
    if (!GgufFile::write_v3(fixture.path, meta, weights, &error)) throw std::runtime_error(error);
    {
        model_io::LoadedModelRaw raw;
        if (!model_io::parse_gguf_model_raw(fixture.path, 16, raw, &error)) throw std::runtime_error(error);
    }
    {
        Fixture first{"review-00001-of-00002.gguf"}, second{"review-00002-of-00002.gguf"};
        auto head = meta;
        head["split.count"] = uint16_t{2};
        head["split.no"] = uint16_t{0};
        head["split.tensors.count"] = static_cast<int32_t>(weights.size());
        auto tail = head;
        tail["split.no"] = uint16_t{1};
        tail["general.alignment"] = uint32_t{64};
        const auto middle = weights.begin() + 5;
        auto write = [&](const auto& part, const auto& fields, auto begin, auto end) {
            if (!GgufFile::write_v3(part.path, fields, decltype(weights)(begin, end), &error))
                throw std::runtime_error(error);
        };
        write(first, head, weights.begin(), middle);
        GgufFile checkpoint;
        auto reject = [&](const auto& part, const std::string& reason) {
            if (checkpoint.load_checkpoint(part.path, &error) || !checkpoint.tensors().empty() ||
                checkpoint.shard_count() || error.find(reason) == std::string::npos)
                throw std::runtime_error("Expected GGUF rejection for " + reason + ", got " + error);
        };
        reject(first, "Cannot load GGUF shard");
        write(second, head, middle, weights.end());
        reject(first, "Inconsistent");
        write(second, tail, middle - 1, weights.end());
        reject(first, "Duplicate");
        write(second, tail, middle + 1, weights.end());
        reject(first, "split.tensors.count");
        middle->second.data<float>()[0] = 7.f;
        write(second, tail, middle, weights.end());
        reject(second, "first GGUF shard");
        model_io::LoadedModelRaw parsed;
        if (!checkpoint.load_checkpoint(first.path, &error) || checkpoint.shard_count() != 2 ||
            checkpoint.shard_path(1) != second.path || checkpoint.tensors().size() != weights.size() ||
            !model_io::parse_gguf_model_raw(first.path, 16, parsed, &error) ||
            parsed.checkpoint_paths != std::vector<std::string>{first.path, second.path})
            throw std::runtime_error("Split GGUF MoE load failed: " + error);
        const auto view = checkpoint.view_tensor(middle->first);
        checkpoint = {};
        if (view.data<float>()[0] != 7.f) throw std::runtime_error("Lost GGUF shard mapping");
    }
    weights[7].second = HostTensor({3,8}, DType::F32);
    weights[8].second = HostTensor({5,8}, DType::F32);
    model_io::LoadedModelRaw raw;
    if (!GgufFile::write_v3(fixture.path, meta, weights, &error) ||
        model_io::parse_gguf_model_raw(fixture.path, 16, raw, &error) ||
        !error.starts_with("Invalid GGUF individual expert FFN shapes"))
        throw std::runtime_error("GGUF loader accepted mismatched per-expert gate/up widths");
    std::cout << "  [PASS] GGUF scalar/block alignment, individual expert shapes and Gemma 4 empty merges\n";
}

}  // namespace fusionrt::test
