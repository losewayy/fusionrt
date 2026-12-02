static void test_cuda_prefill_rows(FusionModel& model, CudaContext& ctx, const std::vector<int32_t>& prompt) {
    constexpr const char* setting = "FUSIONRT_PREFILL_ROW_PRUNE";
    const auto set_mode = [](const char* key, const char* value) {
#ifdef _WIN32
        return _putenv_s(key, value ? value : "");
#else
        return value ? setenv(key, value, 1) : unsetenv(key);
#endif
    };
    const char* original = std::getenv(setting);
    struct Restore {
        CudaContext& ctx;
        decltype(set_mode) set;
        std::optional<std::string> original;
        int batch;
        ~Restore() {
            ctx.set_prefill_batch(batch);
            set("FUSIONRT_PREFILL_ROW_PRUNE", original ? original->c_str() : nullptr);
        }
    } restore{ctx, set_mode, original ? std::optional<std::string>{original} : std::nullopt, ctx.prefill_batch()};

    const auto& layers = model.dense_layers();
    for (const MiniGraph* ir : {&model.raw_ir_graph(), &model.fused_ir_graph()}) {
        const auto tail = plan_cuda_prefill_tail(*ir, layers);
        if (!tail) throw std::runtime_error("Missing shared-KV prefill tail");
        int shared = 0;
        for (int i = 0; i < static_cast<int>(ir->nodes.size()); ++i) {
            const auto& node = ir->nodes[i];
            if (node.alive && node.op == OpKind::GQA_ATTN_BLOCK) {
                const bool reads = layers[node.layer_index].kv_source_layer >= 0;
                if ((i >= tail->first_node) != reads)
                    throw std::runtime_error("Writable KV and shared KV must be on opposite sides of the cut");
                shared += reads ? 1 : 0;
            }
        }
        if (shared != 2) throw std::runtime_error("Expected two shared-KV layers in the prefill fixture");
        auto nextn = *ir;
        nextn.nextn_hidden = tail->hidden;
        if (plan_cuda_prefill_tail(nextn, layers))
            throw std::runtime_error("A NextN hidden consumer must retain the unpruned prefill");
        auto unproven = layers;
        for (auto& layer : unproven) if (layer.kv_source_layer >= 0)
            layer.kv_source_layer = static_cast<int>(unproven.size()) - 1;
        if (plan_cuda_prefill_tail(*ir, unproven))
            throw std::runtime_error("A cache alias without a preceding writer cannot certify a prefill tail");
    }

    ctx.set_prefill_batch(8);
    if (model.prefill_batch_limit(ctx) != 8) throw std::runtime_error("Expected 8-row prefill chunks");
    constexpr int shared_prefix = 95;  // Fork a partially filled KV page, then cross a page boundary.
    auto branch = prompt;
    branch[shared_prefix] = (branch[shared_prefix] + 1) % model.config().vocab_size;
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto image_tensor = ctx.upload(make_ones_f32({2, model.config().dense.hidden_size}), false);
    const InputEmbedding image{7, image_tensor, true};  // Intentionally crosses an ubatch boundary.
    const auto reset = [&] {
        model.set_num_slots(1);
        model.reset_kv_and_state(ctx);
        model.set_num_slots(2);
    };
    struct Outcome {
        std::vector<float> branch, next, image, short_prefill;
        std::vector<int32_t> generated;
        ModelMemory cache;
    };
    const auto run = [&](const char* mode) {
        if (set_mode(setting, mode) != 0) throw std::runtime_error("Could not set row-prune test mode");
        reset();
        (void)model.prefill_cached_cuda(ctx, prompt);
        Outcome out;
        int prefilled = 0;
        out.branch = model.prefill_cached_cuda(ctx, branch, true, &prefilled);
        if (prefilled != static_cast<int>(branch.size()) - shared_prefix)
            throw std::runtime_error("Expected prefix reuse before multi-chunk continuation");
        out.cache = model.cuda_cache_memory();
        out.next = model.forward_token_cuda(ctx, 7, static_cast<int>(branch.size()));
        out.generated = model.generate_cuda(ctx, prompt, 16, true, true);
        reset();
        out.image = model.forward_prefill_cuda(ctx, prompt, 0, true, {&image, 1});
        reset();
        out.short_prefill = model.forward_prefill_cuda(ctx, {prompt.front()}, 0);
        return out;
    };
    const auto off = run("off");
    const auto skip = run("skip");
    const auto last = run("last");
    const auto defaults = run(nullptr);
    if (defaults.branch != last.branch || defaults.next != last.next ||
        defaults.generated != last.generated || defaults.image != last.image ||
        defaults.short_prefill != last.short_prefill || defaults.cache.kv_pages != last.cache.kv_pages ||
        defaults.cache.kv_bytes != last.cache.kv_bytes)
        throw std::runtime_error("Default prefill row pruning must match explicit last mode");
    if (off.branch != skip.branch || !(codec_rel_l2(last.branch, off.branch) < 1e-4) ||
        off.generated.size() != prompt.size() + 16)
        throw std::runtime_error("Row-pruned prefill changed branch logits or failed to generate the full suffix");
    for (const auto* actual : {&skip, &last}) {
        if (actual->next != off.next || actual->generated != off.generated || actual->image != off.image ||
            actual->short_prefill != off.short_prefill || actual->cache.kv_pages != off.cache.kv_pages ||
            actual->cache.kv_bytes != off.cache.kv_bytes)
            throw std::runtime_error("Row-pruned prefill changed KV continuation, greedy generation or fallback");
    }
    model.set_num_slots(1);
    const auto bench = [&](const char* mode, int rows, bool expected_pruning) {
        if (set_mode(setting, mode) != 0) throw std::runtime_error("Could not set benchmark row-prune mode");
        const auto result = model.bench_model_cuda(ctx, rows, 0, 1, true).front();
        if (result.prompt_tokens != rows || result.prefill_tok_per_s <= 0 ||
            result.prefill_rows_pruned != expected_pruning || (expected_pruning && result.used_cuda_graph))
            throw std::runtime_error("Benchmark prefill did not follow production row-prune eligibility");
    };
    bench("off", 16, false);
    bench("skip", 8, false);
    bench("skip", 16, true);
    bench("last", 8, true);
    bench(nullptr, 16, true);
    bench(nullptr, 1, false);
    model.reset_kv_and_state(ctx);
    std::cout << "  [PASS] Preflighted shared KV tail, CoW continuation, and untouched image/single-token paths\n";
}
