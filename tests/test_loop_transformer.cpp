#include "test_support.h"
#include "test_temp_directory.h"
#include "../src/models/loop_plan.h"
#include <bit>
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/epilogue/loop_ops.h"
#include "../src/models/kv_disk_cache.h"
#endif

namespace fusionrt::test {
namespace {

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("loop_transformer: " + msg);
}

template <typename Fn>
void require_invalid_arg(Fn&& fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error("loop_transformer: expected std::invalid_argument for " + label);
    }
}

void test_loop_plan_cpu() {
    // Valid parses
    {
        const auto empty = LoopSpec::parse("");
        require_true(!empty.active() && empty.start == -1 && empty.end == -1 &&
                         empty.repeats == 0 && empty.lambda == 1.0f && !empty.pin_routes,
                     "empty spec parse");
        require_true(empty.to_string().empty(), "empty spec round-trip");

        const auto def_rep = LoopSpec::parse("2:5");
        require_true(def_rep.active() && def_rep.start == 2 && def_rep.end == 5 &&
                         def_rep.repeats == 1 && def_rep.lambda == 1.0f && !def_rep.pin_routes,
                     "2:5 parse");

        const auto r0 = LoopSpec::parse("2:5:0");
        require_true(!r0.active() && r0.start == 2 && r0.end == 5 && r0.repeats == 0,
                     "2:5:0 must be inactive");

        const auto r1 = LoopSpec::parse("2:5:1");
        require_true(r1.active() && r1.repeats == 1 && r1.lambda == 1.0f && !r1.pin_routes,
                     "2:5:1 parse");

        const auto damped = LoopSpec::parse("2:5:2:0.5");
        require_true(damped.active() && damped.repeats == 2 &&
                         std::abs(damped.lambda - 0.5f) < 1e-6f && !damped.pin_routes,
                     "2:5:2:0.5 parse");

        const auto pinned = LoopSpec::parse("2:5:1:1.25:pin");
        require_true(pinned.active() && pinned.repeats == 1 &&
                         std::abs(pinned.lambda - 1.25f) < 1e-6f && pinned.pin_routes,
                     "2:5:1:1.25:pin parse");
        require_true(LoopSpec::parse(pinned.to_string()) == pinned,
                     "pinned spec round-trip");
    }

    // Invalid parses must throw std::invalid_argument
    const std::vector<const char*> bad_specs = {
        "5:2",
        "1:3:-1",
        "1:3:1:0",
        "1:3:1:-0.5",
        "1:3:1:nan",
        "1:3:1:inf",
        "1:3:1:1.0:bogus",
        "1:2:3:4:pin:extra",
    };
    for (const char* bad : bad_specs) {
        require_invalid_arg([&] { (void)LoopSpec::parse(bad); }, std::string("spec '") + bad + "'");
    }

    // Mixed Dense + GDN + QSA + MoE 6-layer descriptor
    std::vector<LoopLayerDesc> layers(6);
    // 0: Dense
    layers[0].has_kv = true;
    layers[0].dense_index = 0;
    // 1: GDN + MoE
    layers[1].has_gdn = true;
    layers[1].gdn_index = 0;
    layers[1].has_moe = true;
    // 2: Dense + QSA + MoE
    layers[2].has_kv = true;
    layers[2].dense_index = 1;
    layers[2].has_qsa = true;
    layers[2].qsa_index = 0;
    layers[2].has_moe = true;
    // 3: GDN
    layers[3].has_gdn = true;
    layers[3].gdn_index = 1;
    // 4: Dense + MoE
    layers[4].has_kv = true;
    layers[4].dense_index = 2;
    layers[4].has_moe = true;
    // 5: Dense
    layers[5].has_kv = true;
    layers[5].dense_index = 3;

    const auto disabled_plan = LoopPlan::build(LoopSpec::parse("1:4:0"), layers);
    require_true(!disabled_plan.enabled(), "R=0 plan must be disabled");
    require_true(disabled_plan.signature() == 0, "R=0 signature must be 0");
    require_true(disabled_plan.kv_slot_to_dense.size() == 4, "disabled KV base slots");
    require_true(disabled_plan.gdn_slot_to_gdn.size() == 2, "disabled GDN base slots");
    require_true(disabled_plan.qsa_slot_to_qsa.size() == 1, "disabled QSA base slots");

    const auto spec_pin = LoopSpec::parse("1:4:2:0.75:pin");
    const auto plan = LoopPlan::build(spec_pin, layers);
    require_true(plan.enabled(), "active plan must be enabled");
    // Expected steps: prefix [0] + 3 passes * [1..4] + suffix [5] = 1 + 12 + 1 = 14
    require_true(plan.steps.size() == 14, "unexpected step count");
    // Base slots unchanged
    for (size_t i = 0; i < disabled_plan.kv_slot_to_dense.size(); ++i) {
        require_true(plan.kv_slot_to_dense[i] == disabled_plan.kv_slot_to_dense[i],
                     "base KV slot mapping altered");
    }
    for (size_t i = 0; i < disabled_plan.gdn_slot_to_gdn.size(); ++i) {
        require_true(plan.gdn_slot_to_gdn[i] == disabled_plan.gdn_slot_to_gdn[i],
                     "base GDN slot mapping altered");
    }
    for (size_t i = 0; i < disabled_plan.qsa_slot_to_qsa.size(); ++i) {
        require_true(plan.qsa_slot_to_qsa[i] == disabled_plan.qsa_slot_to_qsa[i],
                     "base QSA slot mapping altered");
    }

    int next_kv = static_cast<int>(disabled_plan.kv_slot_to_dense.size());
    int next_gdn = static_cast<int>(disabled_plan.gdn_slot_to_gdn.size());
    int next_qsa = static_cast<int>(disabled_plan.qsa_slot_to_qsa.size());
    int moe_writes = 0;
    int moe_reads = 0;
    for (size_t si = 0; si < plan.steps.size(); ++si) {
        const auto& s = plan.steps[si];
        const auto& d = layers[static_cast<size_t>(s.physical_layer)];
        if (s.pass_idx == 0) {
            require_true(s.updates_temporal, "pass 0 must update temporal state");
            if (s.physical_layer >= spec_pin.start && s.physical_layer <= spec_pin.end && d.has_moe) {
                require_true(s.route_pin_write && s.route_pin_slot >= 0 && s.route_pin_from_step == -1,
                             "pass 0 MoE must write route pin");
                ++moe_writes;
            } else {
                require_true(!s.route_pin_write && s.route_pin_slot == -1,
                             "non-loop or non-MoE pass 0 must not write route pin");
            }
        } else {
            require_true(!s.updates_temporal, "pass >= 1 must not update temporal state");
            if (d.has_kv) {
                require_true(s.kv_slot == next_kv, "extra KV slot must be monotonic");
                require_true(plan.kv_slot_to_dense[static_cast<size_t>(s.kv_slot)] == d.dense_index,
                             "extra KV slot dense mapping");
                ++next_kv;
            }
            if (d.has_gdn) {
                require_true(s.gdn_slot == next_gdn, "extra GDN slot must be monotonic");
                require_true(plan.gdn_slot_to_gdn[static_cast<size_t>(s.gdn_slot)] == d.gdn_index,
                             "extra GDN slot mapping");
                ++next_gdn;
            }
            if (d.has_qsa) {
                require_true(s.qsa_slot == next_qsa, "extra QSA slot must be monotonic");
                require_true(plan.qsa_slot_to_qsa[static_cast<size_t>(s.qsa_slot)] == d.qsa_index,
                             "extra QSA slot mapping");
                ++next_qsa;
            }
            if (s.is_loop_block_end) {
                require_true(std::abs(s.blend_lambda - spec_pin.lambda) < 1e-6f,
                             "loop block end blend lambda mismatch");
            } else {
                require_true(std::abs(s.blend_lambda - 1.0f) < 1e-6f,
                             "interior step blend lambda must be 1.0");
            }
            if (d.has_moe) {
                require_true(!s.route_pin_write && s.route_pin_from_step >= 0 &&
                                 static_cast<size_t>(s.route_pin_from_step) < si &&
                                 s.route_pin_slot >= 0 && s.route_pin_slot < plan.num_route_pin_slots,
                             "pass >= 1 MoE must read valid route pin");
                const auto& src = plan.steps[static_cast<size_t>(s.route_pin_from_step)];
                require_true(src.route_pin_write && src.route_pin_slot == s.route_pin_slot &&
                                 src.physical_layer == s.physical_layer,
                             "route pin source step mismatch");
                ++moe_reads;
            }
        }
    }
    require_true(plan.num_route_pin_slots == 3 && moe_writes == 3 && moe_reads == 6,
                 "unexpected MoE route pin counts");

    // Distinct signatures across any single-field change
    const std::vector<const char*> sig_specs = {
        "1:4:1:1.0",
        "2:4:1:1.0",
        "1:3:1:1.0",
        "1:4:2:1.0",
        "1:4:1:0.7",
        "1:4:1:1.0:pin",
    };
    std::vector<uint64_t> sigs;
    for (const char* text : sig_specs) {
        const uint64_t sig = LoopPlan::build(LoopSpec::parse(text), layers).signature();
        require_true(sig != 0, "active signature must be non-zero");
        for (uint64_t prev : sigs) {
            require_true(sig != prev, std::string("signature collision for ") + text);
        }
        sigs.push_back(sig);
    }

    // Shared KV inside [start, end] throws
    {
        auto shared_inside = layers;
        shared_inside[2].has_shared_kv = true;
        shared_inside[2].kv_source_layer = 0;
        require_invalid_arg([&] { (void)LoopPlan::build(LoopSpec::parse("1:4:1"), shared_inside); },
                            "shared KV inside loop range");
    }
    // External layer pointing into [start, end] throws
    {
        auto shared_target = layers;
        shared_target[5].has_shared_kv = true;
        shared_target[5].kv_source_layer = 2;
        require_invalid_arg([&] { (void)LoopPlan::build(LoopSpec::parse("1:4:1"), shared_target); },
                            "shared KV pointing into loop range");
    }

    // Facade validation across platforms
    {
        HybridModelConfig cfg;
        cfg.num_layers = 4;
        FusionModel model(cfg);
        require_invalid_arg([&] { model.set_experimental_loop_layers("3:1"); },
                            "FusionModel invalid loop syntax");
#ifndef FUSIONRT_ENABLE_CUDA
        model.set_experimental_loop_layers("");
        model.set_experimental_loop_layers("1:2:0");
        require_invalid_arg([&] { model.set_experimental_loop_layers("1:2:1"); },
                            "CPU-only FusionModel active loop spec");
#endif
    }

    std::cout << "[PASS] test_loop_plan_cpu\n";
}

#ifdef FUSIONRT_ENABLE_CUDA

void test_loop_kernels_cuda(CudaContext& ctx) {
    using namespace cuda_ops;
    std::mt19937_64 rng(24601);

    // 1) affine_blend_rmsmatch_f32: out-of-place and in-place (h_out == h_cur), non-multiple-of-4 cols
    for (int cols : {37, 128}) {
        constexpr int rows = 5;
        constexpr float eps = 1e-6f;
        const auto h_ref_host = rand_f32({rows, cols}, rng, 0.7f);
        const auto h_cur_host = rand_f32({rows, cols}, rng, 0.9f);
        const float* ref_ptr = h_ref_host.data<float>();
        const float* cur_ptr = h_cur_host.data<float>();

        for (float lambda : {0.5f, 1.0f, 1.4f}) {
            std::vector<double> expected(static_cast<size_t>(rows) * cols);
            for (int r = 0; r < rows; ++r) {
                const size_t base = static_cast<size_t>(r) * cols;
                double cur_sq = 0.0;
                double y_sq = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const double rv = static_cast<double>(ref_ptr[base + c]);
                    const double cv = static_cast<double>(cur_ptr[base + c]);
                    const double y = rv + static_cast<double>(lambda) * (cv - rv);
                    expected[base + c] = y;
                    cur_sq += cv * cv;
                    y_sq += y * y;
                }
                const double rms_cur = std::sqrt(cur_sq / static_cast<double>(cols) + eps);
                const double rms_y = std::sqrt(y_sq / static_cast<double>(cols) + eps);
                const double scale = rms_cur / std::max(rms_y, static_cast<double>(eps));
                for (int c = 0; c < cols; ++c) expected[base + c] *= scale;
            }

            // Out-of-place
            {
                auto d_ref = ctx.upload(h_ref_host, false);
                auto d_cur = ctx.upload(h_cur_host, false);
                auto d_out = ctx.upload(HostTensor::create({rows, cols}, DType::F32), false);
                affine_blend_rmsmatch_f32(d_ref.ptr<float>(), d_cur.ptr<float>(), d_out.ptr<float>(),
                                          rows, cols, lambda, eps, ctx.stream());
                const auto got_h = ctx.download(d_out);
                const std::vector<float> got(got_h.data<float>(), got_h.data<float>() + expected.size());
                expect_close(got, expected, 1e-5, 1e-5,
                             "affine_blend_rmsmatch_f32 oop cols=" + std::to_string(cols) +
                                 " lambda=" + std::to_string(lambda));
            }
            // In-place: h_out == h_cur
            {
                auto d_ref = ctx.upload(h_ref_host, false);
                auto d_cur = ctx.upload(h_cur_host, false);
                affine_blend_rmsmatch_f32(d_ref.ptr<float>(), d_cur.ptr<float>(), d_cur.ptr<float>(),
                                          rows, cols, lambda, eps, ctx.stream());
                const auto got_h = ctx.download(d_cur);
                const std::vector<float> got(got_h.data<float>(), got_h.data<float>() + expected.size());
                expect_close(got, expected, 1e-5, 1e-5,
                             "affine_blend_rmsmatch_f32 inplace cols=" + std::to_string(cols) +
                                 " lambda=" + std::to_string(lambda));
            }
        }
    }

    // 2) moe_pinned_route_weights_f32: softmax & sigmoid, bias, norm_topk_prob, expert_weights_scale, down_scale
    {
        constexpr int rows = 7;
        constexpr int num_experts = 19;
        constexpr int top_k = 4;
        const auto logits_h = rand_f32({rows, num_experts}, rng, 1.3f);
        const auto bias_h = rand_f32({num_experts}, rng, 0.4f);
        const auto down_h = rand_f32({num_experts}, rng, 0.5f);
        auto ids_h = HostTensor::create({rows, top_k}, DType::I32);
        std::uniform_int_distribution<int32_t> pick_e(0, num_experts - 1);
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> chosen;
            while (static_cast<int>(chosen.size()) < top_k) {
                const int32_t e = pick_e(rng);
                if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
            }
            for (int k = 0; k < top_k; ++k) ids_h.data<int32_t>()[r * top_k + k] = chosen[static_cast<size_t>(k)];
        }
        // Exercise out-of-range id handling (must yield 0.0f)
        ids_h.data<int32_t>()[top_k + top_k - 1] = -1;
        ids_h.data<int32_t>()[2 * top_k] = num_experts;

        const auto d_logits = ctx.upload(logits_h, false);
        const auto d_ids = ctx.upload(ids_h, false);
        const auto d_bias = ctx.upload(bias_h, false);
        const auto d_down = ctx.upload(down_h, false);

        for (bool sigmoid : {false, true}) {
            for (bool norm_topk : {false, true}) {
                for (bool use_bias : {false, true}) {
                    for (bool use_down : {false, true}) {
                        const float weight_scale = use_down ? 0.85f : 1.15f;
                        std::vector<double> expected(static_cast<size_t>(rows) * top_k, 0.0);
                        for (int r = 0; r < rows; ++r) {
                            const float* lrow = logits_h.data<float>() + r * num_experts;
                            const int32_t* irow = ids_h.data<int32_t>() + r * top_k;
                            std::vector<double> probs(num_experts, 0.0);
                            if (sigmoid) {
                                for (int e = 0; e < num_experts; ++e) {
                                    double l = lrow[e];
                                    if (use_bias) l += bias_h.data<float>()[e];
                                    probs[static_cast<size_t>(e)] = 1.0 / (1.0 + std::exp(-l));
                                }
                            } else {
                                double mx = -std::numeric_limits<double>::infinity();
                                for (int e = 0; e < num_experts; ++e) {
                                    double l = lrow[e];
                                    if (use_bias) l += bias_h.data<float>()[e];
                                    mx = std::max(mx, l);
                                }
                                double sum = 0.0;
                                for (int e = 0; e < num_experts; ++e) {
                                    double l = lrow[e];
                                    if (use_bias) l += bias_h.data<float>()[e];
                                    const double ex = std::exp(l - mx);
                                    probs[static_cast<size_t>(e)] = ex;
                                    sum += ex;
                                }
                                for (int e = 0; e < num_experts; ++e) probs[static_cast<size_t>(e)] /= sum;
                            }
                            double wsum = 0.0;
                            for (int k = 0; k < top_k; ++k) {
                                const int32_t eid = irow[k];
                                const double w = (eid >= 0 && eid < num_experts) ? probs[static_cast<size_t>(eid)] : 0.0;
                                expected[static_cast<size_t>(r * top_k + k)] = w;
                                wsum += w;
                            }
                            const double denom = norm_topk ? std::max(wsum, std::ldexp(1.0, -14)) : 1.0;
                            for (int k = 0; k < top_k; ++k) {
                                double w = expected[static_cast<size_t>(r * top_k + k)] / denom * weight_scale;
                                const int32_t eid = irow[k];
                                if (use_down && eid >= 0 && eid < num_experts) w *= down_h.data<float>()[eid];
                                expected[static_cast<size_t>(r * top_k + k)] = w;
                            }
                        }

                        auto d_out = ctx.upload(HostTensor::create({rows, top_k}, DType::F32), false);
                        moe_pinned_route_weights_f32(
                            d_logits.ptr<float>(), d_ids.ptr<int32_t>(), d_out.ptr<float>(),
                            rows, num_experts, top_k, norm_topk, sigmoid,
                            use_bias ? d_bias.ptr<float>() : nullptr,
                            weight_scale,
                            use_down ? d_down.ptr<float>() : nullptr,
                            ctx.stream());
                        const auto got_h = ctx.download(d_out);
                        const std::vector<float> got(got_h.data<float>(), got_h.data<float>() + expected.size());
                        expect_close(got, expected, 1e-5, 1e-5,
                                     std::string("moe_pinned_route_weights_f32 ") +
                                         (sigmoid ? "sigmoid" : "softmax") +
                                         " norm=" + std::to_string(norm_topk) +
                                         " bias=" + std::to_string(use_bias) +
                                         " down=" + std::to_string(use_down));
                    }
                }
            }
        }
    }

    std::cout << "[PASS] test_loop_kernels_cuda\n";
}

struct ToyLoopGguf {
    static constexpr int hidden = 64;
    static constexpr int vocab = 16;
    static constexpr int intermediate = 16;
    static constexpr int shared = 8;
    static constexpr int experts = 6;
    static constexpr int used = 2;
    static constexpr int layers = 4;

    std::map<std::string, GgufMetaValue> meta;
    std::vector<std::pair<std::string, HostTensor>> tensors;

    explicit ToyLoopGguf(bool with_gdn) {
        const std::string arch = with_gdn ? "qwen35moe" : "qwen3moe";
        meta["general.architecture"] = arch;
        auto hparam = [&](const char* key, int n) { meta[arch + "." + key] = uint32_t(n); };
        hparam("block_count", layers);
        hparam("embedding_length", hidden);
        hparam("feed_forward_length", intermediate);
        hparam("attention.head_count", 1);
        hparam("attention.head_count_kv", 1);
        hparam("attention.key_length", hidden);
        hparam("expert_count", experts);
        hparam("expert_used_count", used);
        hparam("expert_feed_forward_length", intermediate);
        hparam("context_length", 64);

        std::mt19937_64 rng(with_gdn ? 9137 : 4219);
        auto norm_w = [&](const std::string& name, int len, float value) {
            auto t = model_io::make_ones_f32({len});
            std::fill_n(t.data<float>(), len, value);
            tensors.emplace_back(name, std::move(t));
        };
        auto rand_w = [&](const std::string& name, std::vector<int64_t> shape, float scale) {
            tensors.emplace_back(name, model_io::make_rand_f32(shape, rng, scale));
        };

        rand_w("token_embd.weight", {vocab, hidden}, 0.18f);
        norm_w("output_norm.weight", hidden, 1.0f);
        rand_w("output.weight", {vocab, hidden}, 0.12f);

        if (with_gdn) {
            hparam("expert_shared_feed_forward_length", shared);
            hparam("ssm.conv_kernel", 4);
            hparam("ssm.state_size", 16);
            hparam("ssm.group_count", 1);
            hparam("ssm.time_step_rank", 2);
            hparam("ssm.inner_size", 32);
            meta[arch + ".expert_weights_scale"] = 0.9f;
        }

        for (int i = 0; i < layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            norm_w(p + "attn_norm.weight", hidden, 1.0f);
            norm_w(p + (with_gdn ? "post_attention_norm.weight" : "ffn_norm.weight"), hidden, 1.0f);
            const bool is_gdn = with_gdn && (i < 3);
            if (is_gdn) {
                rand_w(p + "attn_qkv.weight", {64, hidden}, 0.1f);
                rand_w(p + "attn_gate.weight", {32, hidden}, 0.1f);
                rand_w(p + "ssm_alpha.weight", {2, hidden}, 0.1f);
                rand_w(p + "ssm_beta.weight", {2, hidden}, 0.1f);
                rand_w(p + "ssm_conv1d.weight", {64, 4}, 0.12f);
                norm_w(p + "ssm_a", 2, -0.75f);
                norm_w(p + "ssm_dt.bias", 2, 0.02f);
                norm_w(p + "ssm_norm.weight", 16, 1.0f);
                rand_w(p + "ssm_out.weight", {hidden, 32}, 0.08f);
            } else {
                rand_w(p + "attn_q.weight", {with_gdn ? 2 * hidden : hidden, hidden}, 0.1f);
                rand_w(p + "attn_k.weight", {hidden, hidden}, 0.1f);
                rand_w(p + "attn_v.weight", {hidden, hidden}, 0.1f);
                rand_w(p + "attn_output.weight", {hidden, hidden}, 0.08f);
                norm_w(p + "attn_q_norm.weight", hidden, 1.0f);
                norm_w(p + "attn_k_norm.weight", hidden, 1.0f);
            }
            if (with_gdn) {
                rand_w(p + "ffn_gate_inp_shexp.weight", {hidden}, 0.12f);
                rand_w(p + "ffn_gate_shexp.weight", {shared, hidden}, 0.08f);
                rand_w(p + "ffn_up_shexp.weight", {shared, hidden}, 0.08f);
                rand_w(p + "ffn_down_shexp.weight", {hidden, shared}, 0.08f);
            }
            rand_w(p + "ffn_gate_inp.weight", {experts, hidden}, 0.15f);
            rand_w(p + "ffn_gate_exps.weight", {experts, intermediate, hidden}, 0.07f);
            rand_w(p + "ffn_up_exps.weight", {experts, intermediate, hidden}, 0.07f);
            rand_w(p + "ffn_down_exps.weight", {experts, hidden, intermediate}, 0.07f);
        }
    }

    void write(const std::filesystem::path& path) const {
        std::string err;
        if (!GgufFile::write_v3(path.string(), meta, tensors, &err)) {
            throw std::runtime_error("Failed to write toy loop GGUF: " + err);
        }
    }
};

struct LoadedLoopRun {
    std::vector<float> prefill_logits;
    std::vector<float> decode_logits;
    KvDiskCache::Key disk_key;
};

LoadedLoopRun run_loop_parity_case(CudaContext& ctx,
                                   const std::filesystem::path& gguf_path,
                                   const std::filesystem::path& cache_dir,
                                   const std::string& loop_spec,
                                   const std::vector<int32_t>& tokens,
                                   bool with_disk_key = false) {
    HybridModelConfig cfg;
    FusionModel model(cfg);
    model.set_moe_gpu_experts(ToyLoopGguf::experts);
    model.set_experimental_loop_layers(loop_spec);
    if (with_disk_key) {
        std::filesystem::create_directories(cache_dir);
        model.configure_kv_disk_cache(cache_dir, uint64_t{16} << 20, 1u);
    }
    std::string err;
    if (!model.load_gguf(ctx, gguf_path.string(), &err, 64, true)) {
        throw std::runtime_error("load_gguf failed for loop spec '" + loop_spec + "': " + err);
    }

    LoadedLoopRun out;
    model.reset_kv_and_state(ctx);
    out.prefill_logits = model.forward_prefill_cuda(ctx, tokens, 0, true);

    model.reset_kv_and_state(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        out.decode_logits = model.forward_token_cuda(ctx, tokens[i], static_cast<int>(i), true, false);
    }

    if (with_disk_key) {
        model.reset_kv_and_state(ctx);
        (void)model.prefill_cached_cuda(ctx, tokens, true);
        model.flush_kv_disk_cache(ctx);
        KvDiskCache scanner(cache_dir, uint64_t{16} << 20, 1u);
        scanner.scan();
        require_true(scanner.entries().size() == 1,
                     "expected 1 disk cache entry for spec '" + loop_spec + "'");
        out.disk_key = scanner.entries().front().key;
    }
    return out;
}

void require_logits_close(const std::vector<float>& a, const std::vector<float>& b,
                          double max_abs_tol, const std::string& label) {
    require_true(a.size() == b.size() && !a.empty(), label + ": logit size mismatch");
    double max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        require_true(std::isfinite(a[i]) && std::isfinite(b[i]), label + ": non-finite logit");
        max_abs = std::max(max_abs, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    std::cout << "  [CHECK] " << label << " max_abs=" << max_abs << "\n";
    require_true(max_abs < max_abs_tol,
                 label + ": max_abs=" + std::to_string(max_abs) +
                     " >= " + std::to_string(max_abs_tol));
}

void require_logits_bitwise_equal(const std::vector<float>& a, const std::vector<float>& b,
                                  const std::string& label) {
    require_true(a.size() == b.size() && !a.empty(), label + ": size mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        require_true(std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
                     label + ": bitwise mismatch at index " + std::to_string(i));
    }
}

void test_loop_dense_and_gdn_parity_cuda(CudaContext& ctx) {
    TestTempDirectory tmp("loop-transformer");
    const auto dense_gguf = tmp.dir / "dense_moe_l4.gguf";
    const auto gdn_gguf = tmp.dir / "gdn_moe_l4.gguf";
    ToyLoopGguf(false).write(dense_gguf);
    ToyLoopGguf(true).write(gdn_gguf);

    const std::vector<int32_t> tokens = {1, 5, 3, 9, 2, 7};

    // 1) R=0 ("1:2:0") vs "" must be bitwise identical with exact same disk_key;
    //    R=1 must produce a different disk_key and non-zero logit difference.
    const auto base = run_loop_parity_case(ctx, dense_gguf, tmp.dir / "cache_empty", "", tokens, true);
    const auto r0 = run_loop_parity_case(ctx, dense_gguf, tmp.dir / "cache_r0", "1:2:0", tokens, true);
    const auto r1 = run_loop_parity_case(ctx, dense_gguf, tmp.dir / "cache_r1", "1:2:1:1.0", tokens, true);

    require_logits_bitwise_equal(base.prefill_logits, r0.prefill_logits, "R=0 prefill vs empty");
    require_logits_bitwise_equal(base.decode_logits, r0.decode_logits, "R=0 decode vs empty");
    require_true(base.disk_key == r0.disk_key, "R=0 disk_key must match empty spec");
    require_true(base.disk_key != r1.disk_key, "R=1 disk_key must differ from empty spec");

    double r1_diff = 0.0;
    for (size_t i = 0; i < base.prefill_logits.size(); ++i) {
        r1_diff = std::max(r1_diff, std::abs(static_cast<double>(base.prefill_logits[i]) -
                                             static_cast<double>(r1.prefill_logits[i])));
    }
    require_true(r1_diff > 1e-5, "R=1 must change output logits relative to baseline");
    require_logits_close(r1.prefill_logits, r1.decode_logits, 2e-3, "Dense+MoE 1:2:1:1.0");

    // 2) Dense+MoE L=4, loop=1:2 prefill(M=6) == decode(M=1)
    for (const char* spec : {"1:2:1:0.6", "1:2:1:1.35:pin", "1:2:2:0.8:pin"}) {
        const auto res = run_loop_parity_case(ctx, dense_gguf, {}, spec, tokens, false);
        require_logits_close(res.prefill_logits, res.decode_logits, 2e-3,
                             std::string("Dense+MoE ") + spec);
    }

    // 3) GDN+MoE L=4, loop=1:2:1:0.7:pin prefill(M=6) == decode(M=1)
    {
        const auto gdn_base = run_loop_parity_case(ctx, gdn_gguf, {}, "", tokens, false);
        const auto gdn_loop = run_loop_parity_case(ctx, gdn_gguf, {}, "1:2:1:0.7:pin", tokens, false);
        require_logits_close(gdn_loop.prefill_logits, gdn_loop.decode_logits, 2e-3,
                             "GDN+MoE 1:2:1:0.7:pin");
        double gdn_diff = 0.0;
        for (size_t i = 0; i < gdn_base.prefill_logits.size(); ++i) {
            gdn_diff = std::max(gdn_diff, std::abs(static_cast<double>(gdn_base.prefill_logits[i]) -
                                                   static_cast<double>(gdn_loop.prefill_logits[i])));
        }
        require_true(gdn_diff > 1e-5, "GDN+MoE loop must change output logits relative to baseline");
    }

    std::cout << "[PASS] test_loop_dense_and_gdn_parity_cuda\n";
}

#endif  // FUSIONRT_ENABLE_CUDA

}  // namespace

void test_loop_transformer() {
    test_loop_plan_cpu();
#ifdef FUSIONRT_ENABLE_CUDA
    CudaContext ctx(0, 256, 256);
    test_loop_kernels_cuda(ctx);
    test_loop_dense_and_gdn_parity_cuda(ctx);
#endif
}

}  // namespace fusionrt::test
