#pragma once

#include "test_support.h"
#include "test_temp_directory.h"

namespace fusionrt::test {

inline void test_qwen4_checkpoints(CudaContext& ctx) {
    const TestTempDirectory fixture("qwen4-checkpoints");
    const auto path = (fixture.dir / "qwen4.gguf").string();
    constexpr int H = 64, head = 32, E = 2, I = 64, ple_dim = 8;
    constexpr int streams = 2, rank = 4, conv = 3, vocab = 64;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen4exp")},
        {"qwen4exp.context_length", int32_t{192}}, {"qwen4exp.block_count", int32_t{1}},
        {"qwen4exp.embedding_length", int32_t{H}}, {"qwen4exp.feed_forward_length", int32_t{I}},
        {"qwen4exp.attention.head_count", int32_t{2}}, {"qwen4exp.attention.head_count_kv", int32_t{1}},
        {"qwen4exp.expert_count", int32_t{E}}, {"qwen4exp.expert_used_count", int32_t{1}},
        {"qwen4exp.hyper_connection.count", int32_t{streams}}, {"qwen4exp.hyper_connection.low_rank", int32_t{rank}},
        {"qwen4exp.attention.indexer.head_count", int32_t{2}}, {"qwen4exp.attention.indexer.key_length", int32_t{head}},
        {"qwen4exp.attention.indexer.top_k", int32_t{4}},
        {"qwen4exp.rope.dimension_sections", std::vector<int32_t>{8, 4, 4, 0}},
        {"qwen4exp.ple.layers", std::vector<int32_t>{0}},
        {"qwen4exp.embedding_length_per_layer_input", int32_t{ple_dim}},
        {"qwen4exp.ple.heads_per_ngram", int32_t{1}}, {"qwen4exp.ple.conv_kernel", int32_t{conv}},
        {"qwen4exp.ple.layer_multipliers", std::vector<uint64_t>{17, 31, 43}},
        {"qwen4exp.ple.head_offsets", std::vector<uint64_t>{0, 32}},
        {"qwen4exp.ple.head_vocab_sizes", std::vector<uint64_t>{31, 29}},
    };
    std::mt19937_64 rng(79);
    const auto weight = [&](std::initializer_list<int64_t> shape) { return rand_f32(shape, rng, 0.08f); };
    std::vector<std::pair<std::string, HostTensor>> tensors{
        {"token_embd.weight", weight({vocab, H})}, {"output.weight", weight({vocab, H})},
        {"output_hc_norm.weight", make_ones_f32({streams * H})},
        {"output_hc_down.weight", weight({rank, streams * H})}, {"output_hc_up.weight", weight({streams * H, rank})},
        {"blk.0.attn_q.weight", weight({H, H})}, {"blk.0.attn_k.weight", weight({head, H})},
        {"blk.0.attn_v.weight", weight({head, H})}, {"blk.0.attn_output.weight", weight({H, H})},
        {"blk.0.attn_q_norm.weight", make_ones_f32({head})}, {"blk.0.attn_k_norm.weight", make_ones_f32({head})},
        {"blk.0.indexer.q_proj.weight", weight({2 * head, H})}, {"blk.0.indexer.k_proj.weight", weight({head, H})},
        {"blk.0.indexer.q_norm.weight", make_ones_f32({head})}, {"blk.0.indexer.k_norm.weight", make_ones_f32({head})},
        {"blk.0.ffn_gate_inp.weight", weight({E, H})}, {"blk.0.ffn_gate_up_exps.weight", weight({E, 2 * I, H})},
        {"blk.0.ffn_down_exps.weight", weight({E, H, I})}, {"blk.0.ffn_gate_inp_shexp.weight", weight({H})},
        {"blk.0.ffn_gate_shexp.weight", weight({I, H})}, {"blk.0.ffn_up_shexp.weight", weight({I, H})},
        {"blk.0.ffn_down_shexp.weight", weight({H, I})},
        {"per_layer_token_embd.weight", weight({64, ple_dim})},
        {"blk.0.ple_key.weight", weight({streams * H, 2 * ple_dim})},
        {"blk.0.ple_value.weight", weight({H, 2 * ple_dim})},
        {"blk.0.ple_norm_key.weight", make_ones_f32({streams * H})},
        {"blk.0.ple_norm_query.weight", make_ones_f32({streams * H})},
        {"blk.0.ple_norm_conv.weight", make_ones_f32({streams * H})}, {"blk.0.ple_conv1d.weight", weight({streams * H, conv})}
    };
    for (const std::string tag : {"blk.0.hc_attn", "blk.0.hc_ffn"}) {
        tensors.emplace_back(tag + "_norm.weight", make_ones_f32({streams * H}));
        tensors.emplace_back(tag + "_up.weight", weight({streams * H, rank}));
        tensors.emplace_back(tag + "_down_inject.weight", weight({rank + streams, streams * H}));
    }
    std::string error;
    if (!GgufFile::write_v3(path, meta, tensors, &error)) throw std::runtime_error(error);
    auto arena = ctx.weight_arena().scoped_rewind();
    HybridModelConfig keep_checkpoint_on_device;
    keep_checkpoint_on_device.moe.ram_reserve_mib = std::numeric_limits<int>::max();
    FusionModel cold(keep_checkpoint_on_device), cached({});
    cold.enable_adaptive_host_cache(true);
    cached.set_num_slots(2);
    for (auto* model : {&cold, &cached}) {
        if (!model->load_gguf(ctx, path, &error) || !model->config().qwen4exp.has_ple())
            throw std::runtime_error("Qwen4Exp QSA/PLE fixture: " + error);
        // Allow KV to spill independently of the recurrent checkpoint budget.
        model->set_kv_host_budget_bytes(2 * 1024 * 1024);
    }

    // Four image rows with a nonzero M-RoPE offset, followed by one incomplete QSA block.
    const std::array embeds{InputEmbedding{.start = 4, .rows = ctx.upload(weight({4, H}), true),
                                           .grid_width = 2, .grid_height = 2}};
    const std::vector<int32_t> prefix{1, 2, 3, 4, 5, 5, 5, 5, 9};
    auto left = prefix, right = prefix;
    left.insert(left.end(), {10, 11, 12, 13});
    right.insert(right.end(), {14, 15, 16});
    const auto prefill = [&](const auto& prompt, int hit) {
        cold.reset_kv_and_state(ctx);
        const auto expected = cold.forward_prefill_cuda(ctx, prompt, 0, true, embeds);
        int prefilled = 0;
        const auto actual = cached.prefill_cached_cuda(ctx, prompt, true, &prefilled, nullptr, nullptr, nullptr, 0, embeds);
        if (prefilled != static_cast<int>(prompt.size()) - hit)
            throw std::runtime_error("Qwen4Exp reused the wrong prefix: expected " + std::to_string(hit) +
                                     ", got " + std::to_string(prompt.size() - prefilled));
        expect_close(actual, {expected.begin(), expected.end()}, 1e-4, 1e-4, "Qwen4Exp cached QSA/PLE logits");
        return actual;
    };
    prefill(prefix, 0);
    prefill(left, static_cast<int>(prefix.size()));

    GenerationOptions opts;
    opts.inputs_embeds = embeds;
    const auto expected = cold.generate_cuda(ctx, right, 4, true, false, nullptr, false, 0, -1, opts);
    opts.reuse_prefix = true;
    std::atomic_bool cancel{false};
    GenerationStats left_stats, right_stats;
    auto left_opts = opts;
    left_opts.cancel = &cancel;
    auto running = cached.serve_cuda_steps(ctx, left, 4, false, left_stats, left_opts);
    if (running() != GenerationProgress::more || running() != GenerationProgress::more)
        throw std::runtime_error("Qwen4Exp left request did not advance into decode");
    auto ids = right;
    opts.on_token = [&](int32_t id) { ids.push_back(id); return true; };
    auto branch = cached.serve_cuda_steps(ctx, right, 4, false, right_stats, opts);
    if (branch() != GenerationProgress::more || right_stats.prefilled_tokens != right.size() - prefix.size())
        throw std::runtime_error("Qwen4Exp fork did not reuse the checkpoint while the source slot was leased");
    cancel = true;
    if (running() != GenerationProgress::done || !left_stats.cancelled)
        throw std::runtime_error("Qwen4Exp in-flight request did not cancel");
    while (branch() == GenerationProgress::more) {}
    if (ids != expected) throw std::runtime_error("Qwen4Exp branch IDs differ from a cold request");

    auto continued = left;
    continued.push_back(21);
    prefill(continued, static_cast<int>(left.size()));
    cached.sleep_cuda(ctx);
    const auto sleeping = cached.cuda_cache_memory();
    if (!cached.wake_cuda(ctx) || !sleeping.host_ssm_bytes)
        throw std::runtime_error("Qwen4Exp sleep must preserve checkpoints in host memory");
    auto final_prompt = continued;
    final_prompt.push_back(22);
    const auto final_logits = prefill(final_prompt, static_cast<int>(continued.size()));

    cold.prefill_cached_cuda(ctx, continued, true, nullptr, nullptr, nullptr, nullptr, 0, embeds);
    cold.sleep_cuda(ctx);
    const auto no_host_room = cold.cuda_cache_memory();
    if (!cold.wake_cuda(ctx) || no_host_room.host_ssm_bytes || !no_host_room.host_kv_pages)
        throw std::runtime_error("Idle Qwen4Exp must honor the checkpoint budget without dropping host KV");
    int prefilled = 0;
    const auto restored = cold.prefill_cached_cuda(ctx, final_prompt, true, &prefilled, nullptr, nullptr, nullptr, 0, embeds);
    if (prefilled != 1) throw std::runtime_error("Idle Qwen4Exp lost its device checkpoint without a host budget");
    expect_close(restored, {final_logits.begin(), final_logits.end()}, 1e-4, 1e-4, "Qwen4Exp checkpoint kept on device");

    // Isolate the malformed checkpoint from valid shorter prefixes in the other model.
    CudaReviewTestAccess::reject_incomplete_qwen4_checkpoint(ctx, cold, left, embeds);
    std::cout << "  [PASS] Loaded Qwen4Exp QSA/PLE append, cross-slot fork, cancellation, sleep and resume\n";
}

}  // namespace fusionrt::test
