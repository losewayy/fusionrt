#pragma once

#include "test_support.h"
#include "test_temp_directory.h"
#include "fusionrt/elastic_host_memory.h"

namespace fusionrt::test {

template<int head>
inline void test_qwen4_checkpoint_layout(CudaContext& ctx) {
    const TestTempDirectory fixture("qwen4-checkpoints");
    const auto path = (fixture.dir / "qwen4.gguf").string();
    constexpr int H = 2 * head, E = 2, I = 64, ple_dim = 8;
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
        {"qwen4exp.rope.dimension_sections", std::vector<int32_t>{head / 4, head / 8, head / 8, 0}},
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
    if constexpr (head == 128) {
        // Force distinct layers through the same staging addresses. The
        // layered executor, unlike the IR path, owns the copy events itself.
        auto multi = meta;
        constexpr int count = 6;
        multi["qwen4exp.block_count"] = int32_t{count};
        auto layers = tensors;
        for (int i = 1; i < count; ++i) {
            for (const auto& [name, tensor] : tensors) {
                if (!name.starts_with("blk.0.") || name.starts_with("blk.0.ple_")) continue;
                const auto key = "blk." + std::to_string(i) + "." + name.substr(6);
                if (name == "blk.0.attn_q.weight") layers.emplace_back(key, weight({H, H}));
                else if (name == "blk.0.indexer.k_norm.weight") layers.emplace_back(key, weight({head}));
                else layers.emplace_back(key, tensor);
            }
        }
        const auto multi_path = (fixture.dir / "streamed.gguf").string();
        if (!GgufFile::write_v3(multi_path, multi, layers, &error)) throw std::runtime_error(error);
        FusionModel resident({}), streamed({});
        const auto load = [&](FusionModel& model, CudaContext& device) {
            model.set_moe_gpu_experts(E);
            model.enable_auto_fit(true);
            if (!model.load_gguf(device, multi_path, &error)) throw std::runtime_error(error);
        };
        load(resident, ctx);
        FusionModel clone({});
        load(clone, ctx);
        HybridModelConfig config;
        config.num_layers = 2;
        config.vocab_size = vocab;
        config.dense.hidden_size = config.gdn.hidden_size = 128;
        config.dense.num_attention_heads = 2;
        config.dense.intermediate_size = config.gdn.intermediate_size = 128;
        config.dense.max_seq_len = 1024;
        FusionModel proposer(config);
        proposer.init_synthetic(ctx, 504);
        // All models must live in the same CUDA context for speculative
        // verification. Leave only 5 MiB of the preallocated test arena.
        auto& weights = ctx.weight_arena();
        constexpr size_t remaining = 5u << 20;
        if (weights.capacity() - weights.used() < remaining + 256)
            throw std::runtime_error("Qwen4 test arena is too small");
        weights.alloc(weights.capacity() - weights.used() - remaining - 255);
        load(streamed, ctx);
        const auto placement = streamed.cuda_placement();
        if (!placement || placement->gpu_resident_layers > count - 3 ||
            resident.cuda_placement().value().gpu_resident_layers != count || streamed.recommended_cuda_graph())
            throw std::runtime_error("Qwen4 staging fixture did not exercise slot reuse");
        const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
        const auto ref = resident.forward_prefill_cuda(ctx, prompt, 0);
        const auto actual = streamed.forward_prefill_cuda(ctx, prompt, 0);
        expect_close(actual, {ref.begin(), ref.end()}, 1e-5, 1e-5, "Qwen4 staged QSA logits");
        GenerationStats staged;
        if (resident.generate_cuda(ctx, prompt, 8, true, false) !=
                streamed.generate_cuda(ctx, prompt, 8, true, true, &staged) || staged.used_cuda_graph)
            throw std::runtime_error("Qwen4 staged eager fallback diverged");
        const std::vector<int32_t> prefix{1, 2, 3, 4, 5, 6, 7};
        const auto expected = resident.generate_cuda(ctx, prefix, 18, true, false);
        const auto same = [&](FusionModel& target, FusionModel& proposal, int width, bool graph) {
            GenerationOptions spec;
            spec.draft_model = &proposal;
            spec.draft_tokens = width;
            GenerationStats info;
            const auto tokens = target.generate_cuda(ctx, prefix, 18, true, graph, &info, false, 0, -1, spec);
            if (info.spec_proposed < std::max(1, width) || info.spec_proposed != info.spec_accepted || tokens != expected ||
                (&target == &streamed && info.used_cuda_graph))
                throw std::runtime_error("Identical Qwen4 draft lost a row at width " + std::to_string(width));
        };
        for (int width : {0, 1, 2, 3, 4, 7}) {
            same(clone, resident, width, false);
            same(streamed, resident, width, true);
            same(resident, streamed, width, false);
        }

        // Force mispredictions on both sides of a QSA block boundary.
        // A discarded row must not affect the next request on either model.
        for (bool reuse : {false, true}) {
            for (int length : {7, 8, 11, 12}) {
                auto input = prefix;
                input.resize(length, 12);
                for (bool reverse : {false, true}) {
                    auto& target = reverse ? proposer : streamed;
                    auto& draft = reverse ? streamed : proposer;
                    target.reset_kv_and_state(ctx);
                    draft.reset_kv_and_state(ctx);
                    const auto plain = target.generate_cuda(ctx, input, 12, true, false);
                    GenerationOptions check;
                    check.reuse_prefix = reuse;
                    check.draft_model = &draft;
                    check.draft_tokens = 4;
                    GenerationStats info;
                    const auto tokens = target.generate_cuda(ctx, input, 12, true, true, &info, false, 0, -1, check);
                    if (info.spec_proposed <= info.spec_accepted || tokens != plain)
                        throw std::runtime_error("Rejected Qwen4 proposal changed the greedy answer");
                    if (!reuse) continue;
                    int loaded = 0;
                    const auto cached = streamed.prefill_cached_cuda(ctx, tokens, true, &loaded);
                    resident.reset_kv_and_state(ctx);
                    const auto direct = resident.forward_prefill_cuda(ctx, tokens, 0);
                    if (loaded < 1 || loaded > 2)
                        throw std::runtime_error("Qwen4 rollback did not preserve the committed prefix");
                    expect_close(cached, {direct.begin(), direct.end()}, 1e-4, 1e-4, "Qwen4 draft rollback");
                }
            }
        }
        std::cout << "  [PASS] Qwen4 streamed layers, graph fallback and verification\n";
        return;
    }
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
    if (left_stats.prefix_reuse.common != static_cast<int>(left.size()) ||
        right_stats.prefix_reuse.common != static_cast<int>(prefix.size()) || right_stats.prefix_reuse.gap() != 0)
        throw std::runtime_error("Qwen4Exp prefix diagnostics crossed slot boundaries");

    auto continued = left;
    continued.push_back(21);
    prefill(continued, static_cast<int>(left.size()));
    auto* index = CudaReviewTestAccess::expand_qsa_for_test(ctx, cached);
    cached.sleep_cuda(ctx);
    if (index && index->backed_bytes() != index->backing_for_cells(0))
        throw std::runtime_error("Sleeping left the old QSA tail mapped");
    const auto sleeping = cached.cuda_cache_memory();
    if (!cached.wake_cuda(ctx) || !sleeping.host_ssm_bytes)
        throw std::runtime_error("Qwen4Exp sleep must preserve checkpoints in host memory");
    auto final_prompt = continued;
    final_prompt.push_back(22);
    if (index) {
        // A dormant index must be restored, never mistaken for live append state.
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(index->base(), 0xff, index->backed_bytes(), ctx.stream()));
    }
    const auto final_logits = prefill(final_prompt, static_cast<int>(continued.size()));

    cold.prefill_cached_cuda(ctx, continued, true, nullptr, nullptr, nullptr, nullptr, 0, embeds);
    // The synthetic INT_MAX reserve forces the planner to keep recurrent state
    // on device. Supply exactly the independent KV allowance above that reserve.
    CudaReviewTestAccess::set_kv_available_bytes(cold,
        (static_cast<size_t>(keep_checkpoint_on_device.moe.ram_reserve_mib) + 2) << 20);
    cold.sleep_cuda(ctx);
    const auto no_host_room = cold.cuda_cache_memory();
    if (!cold.wake_cuda(ctx) || no_host_room.host_ssm_bytes || !no_host_room.host_kv_pages)
        throw std::runtime_error("Idle Qwen4Exp must honor the checkpoint budget without dropping host KV");
    int prefilled = 0;
    const auto restored = cold.prefill_cached_cuda(ctx, final_prompt, true, &prefilled, nullptr, nullptr, nullptr, 0, embeds);
    if (prefilled != 1) throw std::runtime_error("Idle Qwen4Exp lost its device checkpoint without a host budget");
    expect_close(restored, {final_logits.begin(), final_logits.end()}, 1e-4, 1e-4, "Qwen4Exp checkpoint kept on device");

    // Only four of the five samples are committed. Changing the last committed
    // token leaves a shared tail that has no intermediate QSA/PLE checkpoint.
    for (bool rewrite : {false, true}) {
        cold.reset_kv_and_state(ctx);
        GenerationOptions replay;
        replay.reuse_prefix = true;
        const std::vector<int32_t> prompt(12, 7);
        GenerationStats stats;
        auto next = cold.generate_cuda(ctx, prompt, 5, true, false, &stats, false, 0, -1, replay);
        if (next.size() != 17 || stats.prefix_reuse.common != 0)
            throw std::runtime_error("Expected a cold Qwen4Exp prompt");
        if (rewrite) next[15] = (next[15] + 1) % vocab;
        cold.generate_cuda(ctx, next, 1, true, false, &stats, false, 0, -1, replay);
        if (stats.prefix_reuse.common != (rewrite ? 15 : 16) || stats.prefix_reuse.gap() != (rewrite ? 3 : 0) ||
            stats.prefix_reuse.restored != stats.prompt_tokens - stats.prefilled_tokens)
            throw std::runtime_error("Qwen4Exp shared tokens and restored state were conflated");
    }

    // Fit the system anchor and one growing prompt, but never two full prompts.
    FusionModel limited({});
    if (!limited.load_gguf(ctx, path, &error)) throw std::runtime_error(error);
    CudaReviewTestAccess::checkpoint_allocator(limited) = [](void**, size_t) { return cudaErrorMemoryAllocation; };
    auto& budget = CudaReviewTestAccess::checkpoint_host_budget(limited);
    std::vector<int32_t> history(16, 7);
    constexpr int anchor = 4;
    const auto request = [&](int hit) {
        int rows = 0;
        auto logits = limited.prefill_cached_cuda(ctx, history, true, &rows, nullptr, nullptr, nullptr, anchor);
        if (static_cast<int>(history.size()) - rows != hit)
            throw std::runtime_error("Host checkpoint expected " + std::to_string(hit) +
                                     " cached tokens, got " + std::to_string(history.size() - rows));
        cold.reset_kv_and_state(ctx);
        auto reference = cold.forward_prefill_cuda(ctx, history, 0);
        expect_close(logits, {reference.begin(), reference.end()}, 1e-4, 1e-4, "Rolling host checkpoint logits");
    };
    request(0);
    budget = limited.cuda_cache_memory().host_ssm_bytes;
    if (!budget) throw std::runtime_error("Expected host checkpoints");
    history.assign(12, 8);
    std::fill_n(history.begin(), anchor, 7);
    request(anchor);
    // A decode snapshot would also fit by itself. Rewriting the assistant reply
    // must still be able to resume from the prompt, not just the system anchor.
    GenerationOptions continuation;
    continuation.reuse_prefix = true;
    continuation.prefix_anchor_tokens = anchor;
    const auto reply = limited.generate_cuda(ctx, history, 5, true, false, nullptr, false, 0, -1, continuation);
    if (reply.size() != history.size() + 5) throw std::runtime_error("Missing checkpoint test continuation");
    // A server-side retry closes a thought and generates again before the client
    // sends the next turn. Its reconstructed history may differ inside that thought.
    std::vector<int32_t> retry(reply.begin(), reply.begin() + 15);
    retry.push_back((reply[15] + 1) % vocab);
    continuation.internal_continuation = true;
    const auto resumed = limited.generate_cuda(ctx, retry, 2, true, false, nullptr, false, 0, -1, continuation);
    if (resumed.size() != retry.size() + 2) throw std::runtime_error("Missing retry continuation");
    history.resize(16, 9);
    history[12] = (reply[12] + 1) % vocab;
    request(12);
    history.push_back(10); // too large to replace the last prompt
    request(16);
    history.back() = 11;
    request(16);
    if (limited.cuda_cache_memory().host_ssm_bytes > budget) throw std::runtime_error("Host checkpoint exceeded its budget");
    history[anchor] = 12;
    request(anchor);

    // Measure room for the anchor, a prompt and one generated tail. A second
    // tail may replace the first, but must leave the external prompt available.
    limited.reset_kv_and_state(ctx);
    budget = std::numeric_limits<size_t>::max();
    continuation.internal_continuation = false;
    const auto tail = limited.generate_cuda(ctx, history, 5, true, false, nullptr, false, 0, -1, continuation);
    if (tail.size() != history.size() + 5) throw std::runtime_error("Missing generated tail");
    budget = limited.cuda_cache_memory().host_ssm_bytes;
    continuation.internal_continuation = true;
    limited.generate_cuda(ctx, tail, 2, true, false, nullptr, false, 0, -1, continuation);
    const auto boundary = history.size();
    history.push_back((tail[boundary] + 1) % vocab);
    request(static_cast<int>(boundary));
    if (limited.cuda_cache_memory().host_ssm_bytes > budget) throw std::runtime_error("Retry exceeded host budget");

    // Exercise the slot count limit independently of host memory pressure.
    limited.reset_kv_and_state(ctx);
    budget = std::numeric_limits<size_t>::max();
    continuation.internal_continuation = false;
    auto chain = limited.generate_cuda(ctx, history, 2, true, false, nullptr, false, 0, -1, continuation);
    continuation.internal_continuation = true;
    for (int i = 0; i < 12; ++i)
        chain = limited.generate_cuda(ctx, chain, 2, true, false, nullptr, false, 0, -1, continuation);
    const auto original = history.size();
    history.push_back((chain.at(original) + 1) % vocab);
    request(static_cast<int>(original));

    // Reuse the same graph width across two different image offsets and
    // an intervening text request. Include a partial indexer block at decode.
    const std::array wide_image{InputEmbedding{.start = 4, .rows = ctx.upload(weight({6, H}), true),
                                               .grid_width = 3, .grid_height = 2}};
    const auto compare_graph = [&](std::span<const InputEmbedding> images) {
        GenerationOptions options;
        options.inputs_embeds = images;
        GenerationStats stats;
        const auto reference = cold.generate_cuda(ctx, left, 16, true, false, nullptr, false, 0, -1, options);
        const auto actual = limited.generate_cuda(ctx, left, 16, true, true, &stats, false, 0, -1, options);
        if (actual != reference || !stats.used_cuda_graph)
            throw std::runtime_error("Layered graph failed to follow the current image offset");
    };
    compare_graph(embeds);
    compare_graph(wide_image);
    compare_graph({});
    compare_graph(embeds);

    // Force the same failure mode as an oversized pooled QSA prefix without
    // constructing a million-token fixture. Never override live RAM pressure.
    constexpr size_t room = 2 * 1024 * 1024;
    limited.reset_kv_and_state(ctx);
    budget = 1;
    limited.set_kv_host_budget_bytes(room);
    request(0);
    request(0);
    if (limited.cuda_cache_memory().host_ssm_bytes)
        throw std::runtime_error("An explicit Host KV budget was borrowed for QSA");
    limited.enable_adaptive_host_cache(true);
    CudaReviewTestAccess::set_kv_available_bytes(limited, elastic_host::pageable_l2_floor_bytes());
    request(0);
    if (limited.cuda_cache_memory().host_ssm_bytes)
        throw std::runtime_error("QSA borrowed during RAM pressure");
    CudaReviewTestAccess::set_kv_available_bytes(limited, std::numeric_limits<size_t>::max());
    request(0);
    const auto held = limited.cuda_cache_memory().host_ssm_bytes;
    if (held <= budget || held > room + budget)
        throw std::runtime_error("QSA did not borrow within the automatic KV budget");
    request(static_cast<int>(history.size()));

    // O(1) frontier checkpoints: pooled_k (32 blocks * 32 * 4B = 4096B) stays live on GPU
    // rather than being duplicated into every host snapshot.
    {
        FusionModel o1({});
        if (!o1.load_gguf(ctx, path, &error)) throw std::runtime_error(error);
        o1.set_kv_host_budget_bytes(2 * 1024 * 1024);
        CudaReviewTestAccess::checkpoint_allocator(o1) = [](void**, size_t) { return cudaErrorMemoryAllocation; };
        auto& o1_budget = CudaReviewTestAccess::checkpoint_host_budget(o1);
        int rows = 0;
        // Measure single-checkpoint O(1) frontier size on a 17-token prompt (tail=1, no page boundary).
        const std::vector<int32_t> short_prompt(17, 3);
        (void)o1.prefill_cached_cuda(ctx, short_prompt, true, &rows);
        const auto frontier_bytes = o1.cuda_cache_memory().host_ssm_bytes;
        std::vector<int32_t> long_prompt(kKvPageTokens + 1, 3);
        const size_t pooled_bytes = (long_prompt.size() / static_cast<size_t>(o1.config().qwen4exp.qsa_block_tokens)) *
            static_cast<size_t>(head) * sizeof(float);
        if (!frontier_bytes || pooled_bytes <= 512)
            throw std::runtime_error("Unexpected QSA frontier/pooled sizing");
        // Budget holds exactly ONE O(1) frontier checkpoint (far smaller than frontier + pooled_k).
        o1.reset_kv_and_state(ctx);
        o1_budget = frontier_bytes;
        const auto tight_logits = o1.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        cold.reset_kv_and_state(ctx);
        const auto first_logits = cold.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        expect_close(tight_logits, {first_logits.begin(), first_logits.end()}, 1e-4, 1e-4, "O(1) QSA tight budget prefill");
        if (o1.cuda_cache_memory().host_ssm_bytes != frontier_bytes)
            throw std::runtime_error("O(1) QSA prompt checkpoint copied pooled_k or failed tight save: used=" +
                                     std::to_string(o1.cuda_cache_memory().host_ssm_bytes) +
                                     " expected_frontier=" + std::to_string(frontier_bytes));
        const auto retry_logits = o1.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        if (rows != 0) throw std::runtime_error("O(1) QSA exact retry missed cached prompt");
        expect_close(retry_logits, {first_logits.begin(), first_logits.end()}, 1e-4, 1e-4, "O(1) QSA exact retry logits");

        // Tight sleep round-trip: frontier fits in host RAM, pooled_k does not (no NVMe) ->
        // GPU pooled_k must be retained across sleep/wake and restore exact logits.
        o1.sleep_cuda(ctx);
        const auto sleep_mem = o1.cuda_cache_memory();
        if (!o1.wake_cuda(ctx) || sleep_mem.host_ssm_bytes > frontier_bytes)
            throw std::runtime_error("Tight-budget QSA sleep violated host budget or failed wake");
        const auto woke_logits = o1.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        if (rows != 0) throw std::runtime_error("Tight-budget QSA sleep lost live pooled_k checkpoint");
        expect_close(woke_logits, {first_logits.begin(), first_logits.end()}, 1e-4, 1e-4, "Tight-budget QSA woke logits");

        // Decode advances and saves a second checkpoint without duplicating pooled_k.
        o1_budget = std::numeric_limits<size_t>::max();
        GenerationOptions gen_opts;
        gen_opts.reuse_prefix = true;
        const auto o1_gen = o1.generate_cuda(ctx, long_prompt, 5, true, false, nullptr, false, 0, -1, gen_opts);
        cold.reset_kv_and_state(ctx);
        const auto cold_gen = cold.generate_cuda(ctx, long_prompt, 5, true, false);
        if (o1_gen != cold_gen) throw std::runtime_error("O(1) QSA decode output differed from cold run");
        const auto after_gen = o1.cuda_cache_memory().host_ssm_bytes;
        if (after_gen <= frontier_bytes || after_gen - frontier_bytes > frontier_bytes)
            throw std::runtime_error("Second QSA checkpoint duplicated pooled_k bytes");

        // Cross-slot live fork of a qsa_pooled_live checkpoint copies pooled_k D2D.
        cached.reset_kv_and_state(ctx);
        std::vector<int32_t> fork_base(65, 6);
        auto fork_a = fork_base, fork_b = fork_base;
        fork_a.insert(fork_a.end(), {7, 8, 9});
        fork_b.insert(fork_b.end(), {10, 11, 12});
        cached.prefill_cached_cuda(ctx, fork_base, true, &rows);
        cold.reset_kv_and_state(ctx);
        const auto expected_b = cold.generate_cuda(ctx, fork_b, 4, true, false);
        std::atomic_bool cancel_a{false};
        GenerationStats stats_a, stats_b;
        GenerationOptions opts_a, opts_b;
        opts_a.reuse_prefix = true;
        opts_a.cancel = &cancel_a;
        opts_b.reuse_prefix = true;
        auto got_b = fork_b;
        opts_b.on_token = [&](int32_t id) { got_b.push_back(id); return true; };
        auto step_a = cached.serve_cuda_steps(ctx, fork_a, 4, false, stats_a, opts_a);
        if (step_a() != GenerationProgress::more) throw std::runtime_error("Cross-slot fork A did not start");
        auto step_b = cached.serve_cuda_steps(ctx, fork_b, 4, false, stats_b, opts_b);
        if (step_b() != GenerationProgress::more || stats_b.prefilled_tokens != 3)
            throw std::runtime_error("Cross-slot live QSA fork missed prefix");
        cancel_a = true;
        while (step_a() == GenerationProgress::more) {}
        while (step_b() == GenerationProgress::more) {}
        if (got_b != expected_b) throw std::runtime_error("Cross-slot live QSA fork output diverged from cold");

        // Archive + NVMe demotion of both frontier snapshot and shared QsaPooledBackup restores exact logits.
        const TestTempDirectory arch_nvme("qwen4-arch-nvme");
        FusionModel archived_nvme({});
        archived_nvme.enable_secondary_cache_slot(true);
        archived_nvme.set_num_slots(2);
        if (!archived_nvme.load_gguf(ctx, path, &error)) throw std::runtime_error(error);
        archived_nvme.set_kv_host_budget_bytes(2 * 1024 * 1024);
        archived_nvme.configure_nvme_kv(size_t{4} << 20, arch_nvme.dir);
        CudaReviewTestAccess::checkpoint_allocator(archived_nvme) =
            [](void**, size_t) { return cudaErrorMemoryAllocation; };
        std::vector<int32_t> other_prompt(kKvPageTokens + 1, 10);
        std::vector<int32_t> third_prompt(kKvPageTokens + 1, 11);
        archived_nvme.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        archived_nvme.prefill_cached_cuda(ctx, other_prompt, true, &rows);
        archived_nvme.prefill_cached_cuda(ctx, third_prompt, true, &rows);
        if (!CudaReviewTestAccess::has_archive(archived_nvme, long_prompt))
            throw std::runtime_error("Expected Qwen4Exp long_prompt to be archived");
        const auto before_demote_host = archived_nvme.cuda_cache_memory().host_ssm_bytes;
        if (!CudaReviewTestAccess::demote_archive(archived_nvme))
            throw std::runtime_error("Failed to demote archived Qwen4Exp frontier snapshot to NVMe");
        // Second call demotes the shared QsaPooledBackup to NVMe once no unshared frontier remains.
        if (!CudaReviewTestAccess::demote_archive(archived_nvme))
            throw std::runtime_error("Failed to demote archived Qwen4Exp QsaPooledBackup to NVMe");
        const auto after_demote_host = archived_nvme.cuda_cache_memory().host_ssm_bytes;
        if (after_demote_host + pooled_bytes > before_demote_host)
            throw std::runtime_error("NVMe demotion did not free archived QsaPooledBackup host bytes");
        const auto restored_arch = archived_nvme.prefill_cached_cuda(ctx, long_prompt, true, &rows);
        if (rows != 0) throw std::runtime_error("NVMe-demoted Qwen4Exp archive missed exact retry");
        expect_close(restored_arch, {first_logits.begin(), first_logits.end()}, 1e-4, 1e-4,
                     "NVMe-demoted Qwen4Exp archive logits");
    }

    // Isolate the malformed checkpoint from valid shorter prefixes in the other model.
    CudaReviewTestAccess::reject_incomplete_qwen4_checkpoint(ctx, cold, left, embeds);
    std::cout << "  [PASS] Loaded Qwen4Exp QSA/PLE append, cross-slot fork, cancellation, sleep and resume\n";
}

inline void test_qwen4_checkpoints(CudaContext& ctx) {
    test_qwen4_checkpoint_layout<32>(ctx);
    CudaContext verify_ctx(ctx.info().device_id, 48, 64);
    verify_ctx.set_kv_dtype(DType::K4V4);
    verify_ctx.set_prefill_batch(8);
    test_qwen4_checkpoint_layout<128>(verify_ctx);
}

}  // namespace fusionrt::test
