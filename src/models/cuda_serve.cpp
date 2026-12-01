#include "fusionrt/models.h"
#include "cuda_executor.h"
#include "multimodal_positions.h"
#include "fusionrt/cuda_kernels.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <iostream>

namespace fusionrt {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct ServeTurn : GenerationBatchItem {
    ServeTurn(FusionModel& owner_, const std::vector<int32_t>& prompt, int limit, bool graph_,
              GenerationStats& stats_, GenerationOptions opts)
        : owner(owner_), tokens(prompt), max_new_tokens(limit), graph(graph_), stats(stats_), options(std::move(opts)),
          rng(options.sampling.seed), grammar(options.json_constraint ? options.json_constraint->initial_state() : JsonGrammarState{}) {}

    FusionModel& owner;
    std::vector<int32_t> tokens;
    int max_new_tokens;
    bool graph;
    GenerationStats& stats;
    GenerationOptions options;
    std::mt19937_64 rng;
    JsonGrammarState grammar;
    CudaExecutor::Request<CudaExecutor::Decode> decode{nullptr, nullptr};
    std::optional<size_t> slot;
    int pos = 0;
    bool prefilling = true;
    bool done = false;
    bool allow_fusion = true;
    std::optional<int32_t> fused_token;
    std::exception_ptr fused_error;

    bool cancelled() const { return options.cancel && options.cancel->load(std::memory_order_relaxed); }
    bool reuse() const { return options.reuse_prefix && options.inputs_embeds.empty(); }
    bool ready() const {
        return allow_fusion && slot && !prefilling && !done && options.inputs_embeds.empty() &&
               !fused_token && !fused_error && !cancelled();
    }
    bool greedy() const { return options.sampling.greedy() && !options.json_constraint; }
    bool gpu_topk() const {
        const auto& p = options.sampling;
        return !greedy() && !options.json_constraint && p.temperature > 0.0f && p.repeat_penalty == 1.0f &&
               p.top_k > 0 && p.top_k <= cuda_ops::kTopKMax;
    }
    int32_t sample_cpu(float* row, int vocab) {
        if (auto* json = options.json_constraint)
            json->mask({row, static_cast<size_t>(vocab)}, grammar, max_new_tokens - stats.generated_tokens);
        return Sampler::sample(row, vocab, tokens, options.sampling, rng);
    }
};
}  // namespace

GenerationStep FusionModel::serve_cuda_steps(CudaContext& ctx, const std::vector<int32_t>& prompt, int max_new_tokens,
                                             bool graph, GenerationStats& stats, GenerationOptions options) {
    options.sampling.validate();
    if (options.spec_mtp || options.spec_ngram || options.draft_model || options.block_diffusion ||
        options.layer_trace || options.op_trace)
        throw std::logic_error("This CUDA generation mode requires an exclusive turn");
    if (max_new_tokens < 0 || prompt.empty()) throw std::invalid_argument("Invalid generation length or empty prompt");
    if (prompt.size() > static_cast<size_t>(cfg_.dense.max_seq_len))
        throw prompt_context_error(prompt.size(), cfg_.dense.max_seq_len);
    max_new_tokens = std::min(max_new_tokens, cfg_.dense.max_seq_len - static_cast<int>(prompt.size()));
    if (options.json_constraint && (options.json_constraint->vocab_size() != static_cast<size_t>(cfg_.vocab_size) || !max_new_tokens))
        throw std::invalid_argument("JSON generation needs a matching vocabulary and room for output tokens");
    validate_token_ids(prompt, 0, cfg_.vocab_size);
    validate_cuda_kv_capacity(static_cast<int>(prompt.size()) + max_new_tokens);
    stats = {};
    stats.prompt_tokens = static_cast<int>(prompt.size());
    // Destroying a suspended turn (error, shutdown or disconnect) also releases its KV lease.
    auto state = std::shared_ptr<ServeTurn>(new ServeTurn(*this, prompt, max_new_tokens, graph, stats, std::move(options)),
        [this, &ctx](ServeTurn* turn) {
            if (turn->slot) {
                const std::lock_guard lock(cuda_mutex_);
                const auto runtime = ctx.lock_runtime();
                const CudaDeviceGuard device(ctx.driver_context(), std::nothrow);
                (void)cudaStreamSynchronize(ctx.stream());
                sessions_->release_lease(*turn->slot, false);
            }
            delete turn;
        });
    auto advance = [this, &ctx, state] {
        using Progress = GenerationProgress;
        auto& turn = *state;
        if (turn.done) return Progress::done;
        const std::lock_guard lock(cuda_mutex_);
        require_cuda_context(ctx);
        sessions_->require_loaded();
        const auto runtime = ctx.lock_runtime();
        const auto device = ctx.activate();
        auto& stats = turn.stats;
        auto& opts = turn.options;
        bool fused_step = false;
        const auto finish = [&](bool cancelled) {
            stats.cancelled = cancelled;
            stats.json_complete = opts.json_constraint && turn.grammar.complete();
            stats.prefill_tok_per_s = stats.prefill_ms > 0 ? 1000.0 * stats.prefilled_tokens / stats.prefill_ms : 0;
            stats.decode_tok_per_s = stats.decode_ms > 0 && stats.generated_tokens > 1
                ? 1000.0 * (stats.generated_tokens - 1) / stats.decode_ms : 0;
            if (turn.slot) {
                const bool keep = !cancelled && turn.reuse();
                if (keep && turn.pos > stats.prompt_tokens) {
                    // Fused rows have no recurrent/NextN checkpoint. The scalar
                    // workspace logits may belong to an unrelated request.
                    if (!fused_step) executor_->save_prefix_checkpoint(ctx, turn.pos, &executor_->logits());
                    sessions_->retain_tokens(std::span(turn.tokens).first(turn.pos), true);
                }
                ctx.synchronize();
                sessions_->release_lease(*turn.slot, keep);
                turn.slot.reset();
            }
            turn.done = true;
            return Progress::done;
        };
        if (turn.cancelled()) return finish(true);
        if (turn.fused_error) std::rethrow_exception(turn.fused_error);
        const auto* json = opts.json_constraint;
        const bool greedy = turn.greedy();
        const auto emit = [&](int32_t token) {
            if (turn.cancelled()) return finish(true);
            turn.tokens.push_back(token);
            ++stats.generated_tokens;
            if (json && !json->accept(turn.grammar, token))
                throw std::logic_error("Sampled a token outside the JSON grammar");
            if ((opts.on_token && !opts.on_token(token)) || stats.generated_tokens == turn.max_new_tokens ||
                (json && (turn.grammar.sealed() || json->is_end(token))))
                return finish(turn.cancelled());
            return Progress::more;
        };
        const auto start = Clock::now();
        if (!turn.slot) {
            executor_->validate_input_embeddings(opts.inputs_embeds, turn.tokens.size());
            turn.slot = sessions_->try_lease(stats.prompt_tokens + turn.max_new_tokens,
                turn.reuse() ? std::span<const int32_t>(turn.tokens) : std::span<const int32_t>{});
            if (!turn.slot) return Progress::waiting;
            sessions_->adjust_elasticity(ctx);
            sessions_->promote_cuda_expert_slabs(ctx, stats.prompt_tokens + turn.max_new_tokens, weights_->borrowable_experts());
            if (turn.reuse()) {
                turn.pos = sessions_->prepare_prefix(ctx, turn.tokens, true, CudaSessionManager::PrefixOutput::cached_logits,
                                                    executor_->logits(), nullptr, true).length;
            } else sessions_->reset_kv_and_state(ctx);
            stats.prefilled_tokens = stats.prompt_tokens - turn.pos;
            if (turn.graph && (json || opts.sampling.temperature > 0.f || opts.sampling.repeat_penalty != 1.f ||
                               (!executor_->can_use_cuda_graph() && !executor_->has_graph_prefix(true)))) {
                if (opts.warn_on_graph_fallback) std::clog << "--graph requested, using eager decoding for this request\n";
                turn.graph = false;
            }
        } else sessions_->select_slot(*turn.slot);

        if (turn.prefilling) {
            try {
                const int left = stats.prompt_tokens - turn.pos;
                if (left == 0) {
                    // A full GDN checkpoint contains the last logits, including for a forked prefix.
                    executor_->ensure_kv(ctx, turn.pos, turn.pos);
                } else {
                    // Preserve image span/bidirectional prefill semantics. Text prefill yields after one engine chunk.
                    const int rows = opts.inputs_embeds.empty() ? std::min(left, executor_->prefill_batch_limit(ctx)) : left;
                    executor_->execute_prefill_chunks(ctx, turn.tokens.data() + turn.pos, rows, turn.pos, true,
                        nullptr, nullptr, rows == left, turn.reuse() && !sessions_->gdn().empty(), opts.inputs_embeds, opts.cancel);
                    turn.pos += rows;
                    if (turn.reuse()) {
                        executor_->save_prefix_checkpoint(ctx, turn.pos, rows == left ? &executor_->logits() : nullptr);
                        sessions_->retain_tokens(std::span(turn.tokens).first(turn.pos), true);
                    }
                    if (rows < left) {
                        ctx.synchronize();
                        stats.prefill_ms += elapsed_ms(start);
                        return Progress::more;
                    }
                }
                if (turn.reuse()) sessions_->retain_tokens(turn.tokens, true);
                if (turn.cancelled() || (opts.on_prefill && !opts.on_prefill(stats.prompt_tokens,
                                                                           stats.prompt_tokens - stats.prefilled_tokens))) {
                    stats.prefill_ms += elapsed_ms(start);
                    return finish(true);
                }
                turn.prefilling = false;
                if (turn.max_new_tokens == 0) {
                    stats.prefill_ms += elapsed_ms(start);
                    return finish(false);
                }
                const auto next = greedy ? executor_->sample_gpu(ctx) : [&] {
                    auto row = ctx.download(executor_->logits());
                    return turn.sample_cpu(row.data<float>(), cfg_.vocab_size);
                }();
                stats.prefill_ms += elapsed_ms(start);
                return emit(next);
            } catch (const CudaPrefillCancelled&) {
                stats.prefill_ms += elapsed_ms(start);
                return finish(true);
            }
        }

        if (auto next = std::exchange(turn.fused_token, {})) {
            fused_step = true;
            ++turn.pos;
            ++stats.fused_decode_steps;
            return emit(*next);
        }
        if (!turn.decode) turn.decode = executor_->begin_decode(true, nullptr, false, image_rope_offset(opts.inputs_embeds));
        // Restore token and position for each scalar step; do not replay a graph
        // across different KV/recurrent bindings.
        stats.used_cuda_graph = executor_->decode(ctx, *turn.decode, turn.pos, turn.graph && sessions_->num_leases() == 1,
                                                  greedy, true, &turn.tokens.back()) || stats.used_cuda_graph;
        ++turn.pos;
        const auto next = greedy ? executor_->download_argmax(ctx) : turn.gpu_topk()
            ? executor_->sample_topk_gpu(ctx, opts.sampling, turn.rng) : [&] {
                auto row = ctx.download(executor_->logits());
                return turn.sample_cpu(row.data<float>(), cfg_.vocab_size);
            }();
        stats.decode_ms += elapsed_ms(start);
        return emit(next);
    };
    return GenerationStep(std::move(advance), [state = std::move(state)]() -> GenerationBatchItem* {
        return state->ready() ? state.get() : nullptr;
    });
}

bool FusionModel::can_serve_cuda_decode_batch() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->initialized() && executor_->can_decode_batch();
}

void FusionModel::serve_cuda_decode_batch(CudaContext& ctx, std::span<GenerationBatchItem* const> items) {
    if (items.size() < 2 || items.size() > kMaxFusedDecodeRows) return;
    std::array<ServeTurn*, kMaxFusedDecodeRows> turns{};
    std::array<CudaExecutor::DecodeBatchRow, kMaxFusedDecodeRows> request{};
    int count = 0;
    for (auto* item : items) {
        auto* turn = dynamic_cast<ServeTurn*>(item);
        if (!turn || &turn->owner != this || !turn->ready()) continue;
        request[count] = {*turn->slot, turn->pos, turn->tokens.back()};
        turns[count++] = turn;
    }
    if (count < 2) return;
    const auto batch = std::span(turns).first(count);
    try {
        const std::lock_guard lock(cuda_mutex_);
        require_cuda_context(ctx);
        const auto runtime = ctx.lock_runtime();
        const auto device = ctx.activate();
        if (!executor_->can_decode_batch() || ctx.moe_route_trace) return;
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto start = Clock::now();
        Tensor logits;
        try {
            logits = executor_->decode_batch(ctx, std::span(request).first(count));
        } catch (const CudaArenaExhausted&) {
            // No token or recurrent state has advanced. The scalar retry may
            // overwrite this same pending KV position, never any earlier one.
            ctx.synchronize();
            for (auto* turn : batch) turn->allow_fusion = false;
            return;
        }

        // Gather greedy IDs in one readback; do not move B full vocabularies
        // to the CPU when these rows only need argmax.
        std::array<int32_t, kMaxFusedDecodeRows> greedy_ids{};
        const auto greedy_count = static_cast<int>(std::count_if(batch.begin(), batch.end(),
            [](const auto* turn) { return turn->greedy(); }));
        if (greedy_count) {
            auto ids = ctx.scratch_arena().alloc_tensor({greedy_count}, DType::I32);
            int next = 0;
            for (int i = 0; i < count; ++i) {
                if (!turns[i]->greedy()) continue;
                auto id = ids.slice_dim0(next++, 1);
                executor_->enqueue_argmax(ctx, logits.slice_dim0(i, 1), id);
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(greedy_ids.data(), ids.ptr(), greedy_count * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, ctx.stream()));
        }
        ctx.synchronize();
        const double forward_ms = elapsed_ms(start);
        for (int i = 0, next = 0; i < count; ++i) {
            auto& turn = *turns[i];
            const auto sample = Clock::now();
            try {
                const auto row = logits.slice_dim0(i, 1);
                const auto token = turn.greedy() ? greedy_ids[next++] : turn.gpu_topk()
                    ? executor_->sample_topk_gpu(ctx, turn.options.sampling, turn.rng, &row) : [&] {
                        auto host = ctx.download(row);
                        return turn.sample_cpu(host.data<float>(), cfg_.vocab_size);
                    }();
                if (token < 0) throw std::runtime_error("Sampling found no selectable logits");
                turn.fused_token = token;
                turn.stats.decode_ms += forward_ms + elapsed_ms(sample);
            } catch (...) {
                turn.fused_error = std::current_exception();
            }
        }
    } catch (...) {
        // Propagate through each request's normal error/lease cleanup path.
        // Never transparently retry a failed CUDA launch or synchronization.
        const auto error = std::current_exception();
        for (auto* turn : batch) turn->fused_error = error;
    }
}
}  // namespace fusionrt
#endif
