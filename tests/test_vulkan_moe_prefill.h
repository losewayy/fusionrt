#pragma once

// Note: included from test_wave1.cpp after test_vulkan_moe_store.h (which follows test_vulkan_v3.h / v2.h / v1.h),
// so VulkanV2Model, native_weight_fixture, require_vk_close, and v2_* helpers are available.

namespace fusionrt::test {
namespace vulkan_moe_prefill_detail {

inline model_io::LoadedModelRaw make_prefill_moe_raw(DType gate_dt, DType up_dt, DType down_dt,
                                                    int H, int I, int E, int top_k, int V,
                                                    bool split_gu, bool geglu, bool scales,
                                                    bool has_shared, uint64_t seed) {
    std::mt19937_64 rng(seed);
    model_io::LoadedModelRaw raw;
    raw.cfg.arch = "moe";
    raw.cfg.num_layers = 2;
    raw.cfg.vocab_size = V;
    raw.cfg.dense.hidden_size = H;
    raw.cfg.dense.num_attention_heads = 4;
    raw.cfg.dense.num_key_value_heads = 2;
    raw.cfg.dense.head_dim = H / 4;
    raw.cfg.dense.max_seq_len = 128;
    raw.cfg.dense.rms_norm_eps = 1e-6f;
    raw.cfg.moe.hidden_size = H;
    raw.cfg.moe.intermediate_size = I;
    raw.cfg.moe.num_experts = E;
    raw.cfg.moe.top_k = top_k;
    raw.cfg.moe.has_shared_expert = has_shared;
    raw.cfg.moe.shared_intermediate_size = has_shared ? 64 : 0;
    raw.cfg.moe.rms_norm_eps = 1e-6f;
    raw.cfg.moe.norm_topk_prob = true;
    raw.tok_embeddings = model_io::make_rand_f32({V, H}, rng, 0.25f);
    raw.final_norm_w = model_io::make_ones_f32({H});
    raw.lm_head_w = model_io::make_rand_f32({V, H}, rng, 0.1f);

    const int q_dim = raw.cfg.dense.num_attention_heads * raw.cfg.dense.head_dim;
    const int kv_dim = raw.cfg.dense.num_key_value_heads * raw.cfg.dense.head_dim;
    for (int layer_i = 0; layer_i < raw.cfg.num_layers; ++layer_i) {
        model_io::LoadedLayerRaw l;
        l.kind = 0;
        l.attn_norm = model_io::make_ones_f32({H});
        l.q_proj = model_io::make_rand_f32({q_dim, H}, rng, 0.05f);
        l.k_proj = model_io::make_rand_f32({kv_dim, H}, rng, 0.05f);
        l.v_proj = model_io::make_rand_f32({kv_dim, H}, rng, 0.05f);
        l.o_proj = model_io::make_rand_f32({H, q_dim}, rng, 0.05f);
        l.mlp_norm = model_io::make_ones_f32({H});
        l.router_w = model_io::make_rand_f32({E, H}, rng, 0.15f);
        l.experts_gate_up = native_weight_fixture(gate_dt, E * (split_gu ? I : 2 * I), H);
        l.experts_gate_up.desc = l.experts_gate_up.desc.view({E, split_gu ? I : 2 * I, H});
        if (split_gu) {
            l.experts_up = native_weight_fixture(up_dt, E * I, H);
            l.experts_up.desc = l.experts_up.desc.view({E, I, H});
        }
        l.experts_down = native_weight_fixture(down_dt, E * H, I);
        l.experts_down.desc = l.experts_down.desc.view({E, H, I});
        if (geglu) {
            l.routed_norm = model_io::make_ones_f32({H});
            l.router_scale = model_io::make_ones_f32({H});
        }
        if (scales) {
            l.expert_gate_scale = model_io::make_rand_f32({E}, rng, 0.5f);
            for (int e = 0; e < E; ++e) l.expert_gate_scale.data<float>()[e] += 1.0f;
            l.expert_up_scale = model_io::make_rand_f32({E}, rng, 0.5f);
            for (int e = 0; e < E; ++e) l.expert_up_scale.data<float>()[e] += 1.0f;
        }
        if (has_shared) {
            l.has_shared = true;
            l.shared_gate_up = model_io::make_rand_f32({2 * 64, H}, rng, 0.05f);
            l.shared_down = model_io::make_rand_f32({H, 64}, rng, 0.05f);
            l.shared_gate = model_io::make_rand_f32({1, H}, rng, 0.05f);
        }
        raw.layers.push_back(std::move(l));
    }
    return raw;
}

inline std::vector<float> sequential_token_logits(VkContext& vk, VulkanV2Model& model, std::span<const int32_t> tokens) {
    const int V = model.weights.config().vocab_size;
    std::vector<float> out;
    out.reserve(tokens.size() * V);
    model.sessions.reset_kv_and_state_vulkan(vk);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto row = model.executor.forward_token_vulkan(vk, tokens[i], static_cast<int>(i));
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

inline void assert_op_seen(const OpTrace& trace, std::string_view needle, const char* label) {
    if (trace.ops.empty()) return;
    for (const auto& op : trace.ops) {
        if (op.kind.find(needle) != std::string_view::npos && op.calls > 0) return;
    }
    throw std::runtime_error(std::string(label) + ": expected shader trace entry containing '" + std::string(needle) + "'");
}

}  // namespace vulkan_moe_prefill_detail

void test_vulkan_moe_prefill() {
    using namespace vulkan_moe_prefill_detail;
    if (VkContext::enumerate_devices().empty()) return;

    VkContext vk(0, 64, 64);
    if (!vk.supports_int8_coopmat() || !vk.supports_coopmat()) return;

    // 1. Grouped Q4_K INT8 MoE prefill: unaligned M=37, shared expert + sigmoid gate, all-resident & mapped partial.
    {
        constexpr int V = 48, H = 256, I = 256, E = 8, top_k = 3;
        auto raw = make_prefill_moe_raw(DType::Q4_K, DType::Q4_K, DType::Q4_K, H, I, E, top_k, V,
                                        /*split_gu=*/false, /*geglu=*/false, /*scales=*/false, /*has_shared=*/true, 1101);
        std::vector<int32_t> prompt(37);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 7 + 3) % V);

        VulkanV2Model full(vk, raw);
        const auto seq_full = sequential_token_logits(vk, full, prompt);
        const std::span<const float> seq_ref(seq_full.data() + (prompt.size() - 1) * V, V);

        OpTrace trace;
        auto* prev = vk.op_trace();
        vk.set_op_trace(&trace);
        full.sessions.reset_kv_and_state_vulkan(vk);
        std::vector<float> grouped_logits;
        try {
            grouped_logits = full.executor.forward_batch_vulkan(vk, prompt, 0);
        } catch (...) {
            vk.set_op_trace(prev);
            throw;
        }
        vk.set_op_trace(prev);

        assert_op_seen(trace, "moe_group_bin", "Q4_K grouped prefill");
        assert_op_seen(trace, "moe_grouped_q4k_int8", "Q4_K grouped prefill");
        assert_op_seen(trace, "moe_group_combine", "Q4_K grouped prefill");
        require_vk_close(DType::Q4_K, "grouped Q4_K INT8 M=37 prefill vs sequential", grouped_logits, seq_ref, 1e-2);

        if (Sampler::argmax(grouped_logits.data(), V) != Sampler::argmax(seq_ref.data(), V))
            throw std::runtime_error("Grouped Q4_K M=37 greedy argmax mismatch");
    }

    // 1b. Direct kernel-level parity for moe_grouped_q4k_int8 vs exact CPU quantized-K32 INT8 reference (< 5e-5).
    {
        constexpr int M = 19, H = 256, I = 256, E = 4, top_k = 2;
        std::mt19937_64 rng(777);
        const auto gate_up = native_weight_fixture(DType::Q4_K, E * 2 * I, H);
        const auto down = native_weight_fixture(DType::Q4_K, E * H, I);
        const auto gate_f = model_io::to_f32_host(gate_up);
        const auto down_f = model_io::to_f32_host(down);

        HostTensor x({M, H}, DType::F32);
        HostTensor ids({M, top_k}, DType::I32);
        HostTensor wts({M, top_k}, DType::F32);
        std::vector<float> x_q(M * H);
        for (int r = 0; r < M; ++r) {
            ids.data<int32_t>()[r * top_k + 0] = r % E;
            ids.data<int32_t>()[r * top_k + 1] = (r + 2) % E;
            wts.data<float>()[r * top_k + 0] = 0.65f;
            wts.data<float>()[r * top_k + 1] = 0.35f;
            for (int blk = 0; blk < H / 32; ++blk) {
                float peak = 0.f;
                for (int j = 0; j < 32; ++j) {
                    const float v = ((r + blk + j) % 2 ? -1.f : 1.f) * (0.1f + 0.03f * ((r * 7 + j) % 13));
                    x.data<float>()[r * H + blk * 32 + j] = v;
                    peak = std::max(peak, std::abs(v));
                }
                for (int j = 0; j < 32; ++j) {
                    const int idx = r * H + blk * 32 + j;
                    x_q[idx] = std::nearbyint((x.data<float>()[idx] / peak) * 127.f) * (peak / 127.f);
                }
            }
        }

        std::vector<float> expected(M * H, 0.f);
        for (int r = 0; r < M; ++r) {
            std::copy_n(x.data<float>() + r * H, H, expected.data() + r * H);
            for (int k = 0; k < top_k; ++k) {
                const int e = ids.data<int32_t>()[r * top_k + k];
                const float rw = wts.data<float>()[r * top_k + k];
                std::vector<float> inter(I), inter_q(I);
                for (int i = 0; i < I; ++i) {
                    const float g = static_cast<float>(codec_reference_dot(
                        gate_f.data<float>() + (e * 2 * I + i) * H, x_q.data() + r * H, H));
                    const float u = static_cast<float>(codec_reference_dot(
                        gate_f.data<float>() + (e * 2 * I + I + i) * H, x_q.data() + r * H, H));
                    inter[i] = (g / (1.0f + std::exp(-g))) * u;
                }
                for (int blk = 0; blk < I / 32; ++blk) {
                    float peak = 0.f;
                    for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(inter[blk * 32 + j]));
                    for (int j = 0; j < 32; ++j) {
                        inter_q[blk * 32 + j] = peak == 0.f ? 0.f :
                            std::nearbyint((inter[blk * 32 + j] / peak) * 127.f) * (peak / 127.f);
                    }
                }
                for (int h = 0; h < H; ++h) {
                    const float dval = static_cast<float>(codec_reference_dot(
                        down_f.data<float>() + (e * H + h) * I, inter_q.data(), I));
                    expected[r * H + h] += rw * dval;
                }
            }
        }

        auto& arena = vk.scratch_arena();
        const auto mark = arena.mark();
        VulkanMoeWeights layer;
        layer.cfg.hidden_size = H;
        layer.cfg.intermediate_size = I;
        layer.cfg.num_experts = E;
        layer.cfg.gpu_resident_experts = E;
        layer.cfg.top_k = top_k;
        layer.gpu_gate_up_w = vk.upload(gate_up, false);
        layer.gate_region = layer.gpu_gate_up_w;
        layer.gpu_down_w = vk.upload(down, false);

        VulkanDispatch::MoeScratch scratch;
        scratch.normalized = vk.upload(x, false);
        scratch.indices = vk.upload(ids, false);
        scratch.weights = vk.upload(wts, false);
        scratch.intermediate = arena.alloc_tensor({M * top_k, I}, DType::F32);
        const auto out = arena.alloc_tensor({M, H}, DType::F32);
        const int64_t R = M * top_k;
        scratch.group_sorted_routes = arena.alloc_tensor({R}, DType::I32);
        scratch.group_tiles = arena.alloc_tensor({std::min<int>(R, E + R / 16), 4}, DType::I32);
        scratch.group_counters = arena.alloc_tensor({4}, DType::I32);
        scratch.group_down = arena.alloc_tensor({R, H}, DType::F32);
        scratch.group_packed = arena.alloc_tensor({std::max<int64_t>(int64_t{M} * (H / 32), R * (I / 32)) * 10}, DType::I32);

        VulkanDispatch::Batch batch{vk};
        batch.dummy = arena.alloc_tensor({4}, DType::F32);
        VulkanDispatch::append_moe_experts(batch, layer, scratch, scratch.normalized, out, H, M);
        vk.dispatch_batched(batch.ops, false);
        const auto actual = vk.download(out);
        arena.reset(mark);
        require_vk_close(DType::Q4_K, "moe_grouped_q4k_int8 exact quantized-K32 parity",
                         {actual.data<float>(), static_cast<size_t>(M * H)}, expected, 5e-5);
    }

    // 2. Generalized WeightCodec grouped CoopMat prefill:
    //    (a) Split Q4_K/Q8_0/Q4_0 with GeGLU + gate_scale + up_scale
    //    (b) Extended codec IQ3_S gate + IQ3_XXS up + IQ3_XXS down (split_codecs)
    {
        struct Case { DType g, u, d; bool geglu, scales, split_gu; const char* name; double tol; };
        const std::vector<Case> cases{
            {DType::Q4_K, DType::Q8_0, DType::Q4_0, true,  true,  true,  "split Q4_K/Q8_0/Q4_0 GeGLU scaled", 3e-3},
            {DType::IQ3_S, DType::IQ3_XXS, DType::IQ3_XXS, false, false, true, "split IQ3_S/IQ3_XXS WeightCodec", 3e-3},
            {DType::Q4_0, DType::Q4_0, DType::Q4_0, false, false, false, "fused Q4_0 MoE", 3e-3},
        };
        constexpr int V = 32, H = 256, I = 256, E = 6, top_k = 2;
        std::vector<int32_t> prompt(21);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 5 + 1) % V);

        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& c = cases[ci];
            auto raw = make_prefill_moe_raw(c.g, c.u, c.d, H, I, E, top_k, V, c.split_gu, c.geglu, c.scales, true, 2200 + ci);
            VulkanV2Model model(vk, raw);
            const auto seq_full = sequential_token_logits(vk, model, prompt);
            const std::span<const float> seq_ref(seq_full.data() + (prompt.size() - 1) * V, V);

            OpTrace trace;
            auto* prev = vk.op_trace();
            vk.set_op_trace(&trace);
            model.sessions.reset_kv_and_state_vulkan(vk);
            std::vector<float> grouped_logits;
            try {
                grouped_logits = model.executor.forward_batch_vulkan(vk, prompt, 0);
            } catch (...) {
                vk.set_op_trace(prev);
                throw;
            }
            vk.set_op_trace(prev);

            assert_op_seen(trace, "moe_group_bin", c.name);
            assert_op_seen(trace, "moe_grouped_coopmat", c.name);
            assert_op_seen(trace, "moe_group_combine", c.name);
            require_vk_close(c.g, c.name, grouped_logits, seq_ref, c.tol);
            if (Sampler::argmax(grouped_logits.data(), V) != Sampler::argmax(seq_ref.data(), V))
                throw std::runtime_error(std::string(c.name) + " greedy argmax mismatch");
        }
    }

    // 3. Hybrid CPU-cold + GPU-grouped prefill at M=24: preserves ctx.download(moe.indices) fallback cleanly.
    {
        constexpr int V = 32, H = 256, I = 256, E = 6, top_k = 2;
        auto raw = make_prefill_moe_raw(DType::Q4_K, DType::Q4_K, DType::Q4_K, H, I, E, top_k, V,
                                        false, false, false, false, 3303);
        std::vector<int32_t> prompt(24);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 3 + 2) % V);

        VulkanV2Model full(vk, raw);
        full.sessions.reset_kv_and_state_vulkan(vk);
        const auto full_logits = full.executor.forward_batch_vulkan(vk, prompt, 0);

        VulkanSessionManager hybrid_sessions;
        VulkanModelWeights hybrid_weights(raw.cfg, /*gpu_experts=*/3);
        hybrid_weights.upload(vk, raw, {
            [&](const DenseGQAConfig& d, DType type) { hybrid_sessions.allocate_dense(vk, d, type); },
            [&](const GatedDeltaNetConfig& g, int conv) { hybrid_sessions.allocate_gdn(vk, g, conv); },
            [&](int source) { hybrid_sessions.allocate_dense(vk, {}, DType::F32, source); },
            0, {}
        }, DType::F32);
        VulkanExecutor hybrid_exec(hybrid_weights, hybrid_sessions);
        hybrid_sessions.reset_kv_and_state_vulkan(vk);
        const auto hybrid_logits = hybrid_exec.forward_batch_vulkan(vk, prompt, 0);
        require_vk_close(DType::Q4_K, "hybrid GPU-grouped + CPU-cold M=24 parity", hybrid_logits, full_logits, 1e-2);
        if (Sampler::argmax(hybrid_logits.data(), V) != Sampler::argmax(full_logits.data(), V))
            throw std::runtime_error("Hybrid M=24 prefill changed final greedy token");
    }

    std::cout << "  [PASS] Vulkan device-side grouped MoE prefill (Q4_K INT8, WeightCodec CoopMat, and hybrid fallback)\n";
}

}  // namespace fusionrt::test
