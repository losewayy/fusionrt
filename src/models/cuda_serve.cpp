#include "fusionrt/models.h"
#include "cuda_executor.h"
#include "../core/cpu_moe.h"
#include "cuda_presence_mask.h"
#include "cuda_prefill_progress.h"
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
          rng(options.sampling.seed), grammar(options.json_constraint ? options.json_constraint->initial_state() : JsonGrammarState{}),
          in_thought(options.open_thought && options.think_close_id >= 0 &&
                     (options.json_constraint != nullptr || options.thinking_budget > 0)) {}

    FusionModel& owner;
    std::vector<int32_t> tokens;
    int max_new_tokens;
    bool graph;
    GenerationStats& stats;
    GenerationOptions options;
    CudaPrefillProgress progress{options};
    std::mt19937_64 rng;
    JsonGrammarState grammar;
    CudaExecutor::Request<CudaExecutor::Decode> decode{nullptr, nullptr};
    CudaPresenceMask presence_mask;
    std::optional<size_t> slot;
    std::optional<std::vector<CudaPrefixImage>> images;
    int pos = 0;
    bool prefilling = true;
    bool waiting_for_kv = false;
    bool rebuilding = false;
    bool done = false;
    bool allow_fusion = true;
    bool in_thought = false;
    int thinking_tokens = 0;
    std::optional<int32_t> fused_token;

    bool should_force_think_close() const {
        return in_thought && options.thinking_budget > 0 && thinking_tokens >= options.thinking_budget;
    }

    bool cancelled() const { return options.cancel && options.cancel->load(std::memory_order_relaxed); }
    bool reuse() const { return options.reuse_prefix; }
    bool ready() const {
        return allow_fusion && slot && !prefilling && !waiting_for_kv && !done && options.inputs_embeds.empty() &&
               !fused_token && !fused_error && !cancelled();
    }
    bool json_active() const { return options.json_constraint != nullptr && !in_thought; }
    bool greedy() const { return options.sampling.greedy() && !json_active(); }
    bool gpu_topk() const {
        const auto& p = options.sampling;
        return !greedy() && !json_active() && p.temperature > 0.0f && p.repeat_penalty == 1.0f &&
               p.top_k > 0 && p.top_k <= cuda_ops::kTopKMax;
    }
    bool can_use_json_gpu_topk() const {
        const auto& p = options.sampling;
        return options.json_constraint && p.repeat_penalty == 1.0f &&
               (p.temperature <= 0.0f || (p.top_k > 0 && p.top_k <= cuda_ops::kTopKMax));
    }
    bool json_gpu_topk() const { return !in_thought && can_use_json_gpu_topk(); }
    int32_t sample_cpu(float* row, int vocab) {
        if (json_active())
            options.json_constraint->mask({row, static_cast<size_t>(vocab)}, grammar, max_new_tokens - stats.generated_tokens);
        return Sampler::sample(row, vocab, tokens, options.sampling, rng);
    }
};
}  // namespace

GenerationStep FusionModel::serve_cuda_steps(CudaContext& ctx, const std::vector<int32_t>& prompt, int max_new_tokens,
                                             bool graph, GenerationStats& stats, GenerationOptions options) {
    options.sampling.validate();
    if (options.spec_mtp || options.spec_ngram || options.draft_model || !options.dflash2_checkpoint.empty() ||
        options.block_diffusion || options.layer_trace || options.op_trace)
        throw std::logic_error("This CUDA generation mode requires an exclusive turn");
    if (max_new_tokens < 0 || prompt.empty()) throw std::invalid_argument("Invalid generation length or empty prompt");
    if (prompt.size() > static_cast<size_t>(cfg_.dense.max_seq_len))
        throw prompt_context_error(prompt.size(), cfg_.dense.max_seq_len);
    max_new_tokens = std::min(max_new_tokens, cfg_.dense.max_seq_len - static_cast<int>(prompt.size()));
    if (options.json_constraint && (options.json_constraint->vocab_size() != static_cast<size_t>(cfg_.vocab_size) || !max_new_tokens))
        throw std::invalid_argument("JSON generation needs a matching vocabulary and room for output tokens");
    if (options.think_close_id >= 0) validate_token_id(options.think_close_id, 0, cfg_.vocab_size);
    validate_token_ids(prompt, 0, cfg_.vocab_size);
    validate_cuda_kv_capacity(static_cast<int>(prompt.size()) + max_new_tokens);
    stats = {};
    stats.prompt_tokens = static_cast<int>(prompt.size());
    // Destroying a suspended turn (error, shutdown or disconnect) rolls back reusable prefix and releases its KV lease.
    auto state = std::shared_ptr<ServeTurn>(new ServeTurn(*this, prompt, max_new_tokens, graph, stats, std::move(options)),
        [this, &ctx](ServeTurn* turn) {
            if (turn->slot) {
                const std::lock_guard lock(cuda_mutex_);
                const auto runtime = ctx.lock_runtime();
                const CudaDeviceGuard device(ctx.driver_context(), std::nothrow);
                (void)cudaStreamSynchronize(ctx.stream());
                bool keep = false;
                if (turn->reuse() && !turn->rebuilding && !sessions_->lease_evicted(*turn->slot)) {
                    const int limit = turn->prefilling ? turn->pos : turn->stats.prompt_tokens;
                    if (limit > 0) {
                        try {
                            sessions_->select_slot(*turn->slot);
                            keep = sessions_->rollback_to_prefix(ctx, turn->tokens, limit, true, *turn->images);
                        } catch (...) {
                            keep = false;
                        }
                    }
                }
                sessions_->release_lease(*turn->slot, keep);
                turn->presence_mask.release();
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
        CudaModelWeights::ScopedForeground fg_guard(weights_.get());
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
                bool keep = !cancelled && turn.reuse();
                if (keep && turn.pos > stats.prompt_tokens) {
                    // Fused rows have no recurrent/NextN checkpoint. The scalar
                    // workspace logits may belong to an unrelated request.
                    if (!fused_step) executor_->save_decode_checkpoint(ctx, turn.pos, &executor_->logits());
                    sessions_->retain_tokens(std::span(turn.tokens).first(turn.pos), true, *turn.images);
                } else if (cancelled && turn.reuse() && !turn.rebuilding && !sessions_->lease_evicted(*turn.slot)) {
                    const int limit = turn.prefilling ? turn.pos : stats.prompt_tokens;
                    if (limit > 0) {
                        sessions_->select_slot(*turn.slot);
                        keep = sessions_->rollback_to_prefix(ctx, turn.tokens, limit, true, *turn.images);
                    }
                }
                ctx.synchronize();
                sessions_->release_lease(*turn.slot, keep);
                turn.presence_mask.release();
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
            turn.presence_mask.mark(ctx, token);
            ++stats.generated_tokens;
            const bool was_in_thought = turn.in_thought;
            if (turn.in_thought) {
                if (token == opts.think_close_id) turn.in_thought = false;
                else ++turn.thinking_tokens;
            }
            if (json && !was_in_thought && !json->accept(turn.grammar, token))
                throw std::logic_error("Sampled a token outside the JSON grammar");
            if ((opts.on_token && !opts.on_token(token)) || stats.generated_tokens == turn.max_new_tokens ||
                (json && !was_in_thought && (turn.grammar.sealed() || json->is_end(token))))
                return finish(turn.cancelled());
            return Progress::more;
        };
        const auto start = Clock::now();
        if (!turn.slot) {
            if (!turn.images) {
                executor_->validate_input_embeddings(opts.inputs_embeds, turn.tokens.size());
                turn.images = turn.reuse() ? executor_->prefix_images(ctx, opts.inputs_embeds) : std::vector<CudaPrefixImage>{};
            }
            // The prompt produces the first sample. The final emitted token is
            // never forwarded, so the last possible KV write is one row earlier.
            const int end = stats.prompt_tokens + std::max(0, turn.max_new_tokens - 1);
            turn.slot = sessions_->try_lease(stats.prompt_tokens,
                turn.reuse() ? std::span<const int32_t>(turn.tokens) : std::span<const int32_t>{}, *turn.images,
                end, !opts.inputs_embeds.empty());
            if (!turn.slot) return Progress::waiting;
            // JSON can switch to GPU Top-K after a CPU-sampled thought.
            // Track presence from the first token, before the grammar activates.
            if ((turn.gpu_topk() || turn.can_use_json_gpu_topk()) && opts.sampling.presence_penalty != 0.0f) {
                turn.presence_mask.init(ctx, cfg_.vocab_size, turn.tokens, opts.sampling.prompt_tokens);
            }
            sessions_->adjust_elasticity(ctx);
            if (turn.reuse()) {
                const auto hit = sessions_->prepare_prefix(ctx, turn.tokens, true, CudaSessionManager::PrefixOutput::cached_logits,
                                                           executor_->logits(), nullptr, true, *turn.images);
                turn.pos = hit.length;
                stats.prefix_reuse = {hit.common, turn.pos};
                if (sessions_->needs_checkpoint() && opts.prefix_anchor_tokens > 0 &&
                    opts.prefix_anchor_tokens < stats.prompt_tokens &&
                    turn.pos == opts.prefix_anchor_tokens && !sessions_->pin_checkpoint(opts.prefix_anchor_tokens)) {
                    executor_->save_prefix_checkpoint(ctx, turn.pos, nullptr, true);
                }
            } else sessions_->reset_kv_and_state(ctx, stats.prompt_tokens);
            sessions_->promote_cuda_expert_slabs(
                ctx, sessions_->elastic_kv_lookahead_tokens(
                    turn.pos + sessions_->elastic_prefill_rows(turn.pos, stats.prompt_tokens - turn.pos),
                    stats.prompt_tokens + turn.max_new_tokens),
                weights_->borrowable_experts());
            stats.prefilled_tokens = stats.prompt_tokens - turn.pos;
            if (turn.progress.enabled()) turn.progress.start(turn.pos);
            if (turn.graph && (!executor_->can_use_cuda_graph() && !executor_->supports_split_cuda_graph() &&
                               !executor_->has_graph_prefix(true))) {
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
                    // Yield only at a complete image or text boundary. Future
                    // images must not write positions outside this turn's tile.
                    const ImagePrefillSuffix suffix(opts.inputs_embeds, turn.pos);
                    const bool yield_chunks = sessions_->num_slots() > 1;
                    const int budget = yield_chunks ? executor_->prefill_batch_limit(ctx) : left;
                    const bool has_anchor = yield_chunks && turn.reuse() && sessions_->needs_checkpoint() &&
                        opts.prefix_anchor_tokens > turn.pos && opts.prefix_anchor_tokens < stats.prompt_tokens;
                    const auto phase = image_prefill_phase(suffix.spans, left, budget,
                        has_anchor ? opts.prefix_anchor_tokens - turn.pos : 0);
                    const int rows = phase.rows;
                    executor_->execute_prefill_chunks(ctx, turn.tokens.data() + turn.pos, rows, turn.pos, true,
                        nullptr, nullptr, rows == left, turn.reuse() && sessions_->needs_checkpoint(), phase.spans,
                        opts.cancel, nullptr, false, opts.prefix_anchor_tokens, nullptr, suffix.rope_offset,
                        nullptr, turn.progress.enabled());
                    turn.pos += rows;
                    if (turn.reuse()) {
                        const bool at_anchor = sessions_->needs_checkpoint() && opts.prefix_anchor_tokens > 0 &&
                            opts.prefix_anchor_tokens < stats.prompt_tokens && turn.pos == opts.prefix_anchor_tokens;
                        executor_->save_prefix_checkpoint(ctx, turn.pos, rows == left ? &executor_->logits() : nullptr, at_anchor);
                        sessions_->retain_tokens(std::span(turn.tokens).first(turn.pos), true, *turn.images);
                    }
                    if (rows < left) {
                        ctx.synchronize();
                        weights_->finish_moe_async_step(ctx, false);
                        stats.prefill_ms += elapsed_ms(start);
                        return Progress::more;
                    }
                }
                if (turn.reuse()) sessions_->retain_tokens(turn.tokens, true, *turn.images);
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
        using Lease = CudaSessionManager::LeaseResult;
        const auto lease = sessions_->renew_lease(*turn.slot, turn.pos + 1, true);
        if (lease == Lease::waiting) {
            if (!turn.waiting_for_kv) ctx.synchronize();
            turn.waiting_for_kv = true;
            return Progress::waiting;
        }
        if (!turn.decode) turn.decode = executor_->begin_decode(true, nullptr, false, image_rope_offset(opts.inputs_embeds),
                                                                stats.prompt_tokens + std::max(0, turn.max_new_tokens - 1),
                                                                opts.inputs_embeds.empty() && !opts.layer_trace && !opts.op_trace);
        if (lease == Lease::replay) {
            // Last resort for ordinary KV without backing space. Rebuild only
            // model state. Grammar, RNG, penalties and callbacks already saw
            // every emitted token; never resample or emit one a second time.
            turn.rebuilding = true;
            sessions_->reset_kv_and_state(ctx, turn.pos);
            try {
                executor_->execute_prefill_chunks(ctx, turn.tokens.data(), stats.prompt_tokens, 0,
                    true, nullptr, nullptr, false, false, opts.inputs_embeds, opts.cancel);
                for (int pos = stats.prompt_tokens; pos < turn.pos; ++pos) {
                    if (turn.cancelled()) return finish(true);
                    executor_->decode(ctx, *turn.decode, pos, false, false, true, &turn.tokens[pos]);
                }
                turn.rebuilding = false;
            } catch (const CudaPrefillCancelled&) {
                return finish(true);
            }
        }
        turn.waiting_for_kv = false;
        // Restore token and position for each scalar step; do not replay a graph
        // across different KV/recurrent bindings.
        stats.used_cuda_graph = executor_->decode(ctx, *turn.decode, turn.pos, turn.graph && sessions_->num_leases() == 1,
                                                  greedy, true, &turn.tokens.back()) || stats.used_cuda_graph;
        ++turn.pos;
        int32_t next = -1;
        if (turn.should_force_think_close()) next = opts.think_close_id;
        else if (greedy) next = executor_->download_argmax(ctx);
        else if (turn.gpu_topk()) next = executor_->sample_topk_gpu(ctx, opts.sampling, turn.rng, nullptr, turn.presence_mask.device_ptr());
        else if (turn.json_gpu_topk() &&
                 executor_->try_sample_json_topk_gpu(ctx, opts.sampling, turn.rng, *opts.json_constraint, turn.grammar,
                                                     turn.max_new_tokens - stats.generated_tokens, next, nullptr,
                                                     turn.presence_mask.device_ptr())) {
            // Fast JSON Top-K probe hit.
        } else {
            auto row = ctx.download(executor_->logits());
            next = turn.sample_cpu(row.data<float>(), cfg_.vocab_size);
        }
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
        // No batch row may mutate KV until all rows have space. On pressure,
        // let the scalar scheduler yield the blocked turns in normal order.
        for (const auto* turn : batch)
            if (sessions_->renew_lease(*turn->slot, turn->pos + 1, false) != CudaSessionManager::LeaseResult::ready)
                return;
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

        // Gather greedy IDs AND stochastic Top-K candidates in one single GPU-CPU sync
        // instead of synchronizing once per turn in the continuous-batching loop.
        std::array<int32_t, kMaxFusedDecodeRows> greedy_ids{};
        std::array<std::array<float, cuda_ops::kTopKMax>, kMaxFusedDecodeRows> topk_scores{};
        std::array<std::array<int32_t, cuda_ops::kTopKMax>, kMaxFusedDecodeRows> topk_ids{};
        std::array<int, kMaxFusedDecodeRows> topk_k{};
        std::array<int, kMaxFusedDecodeRows> cpu_rows{};
        int cpu_count = 0;
        bool gpu_sampling = true;
        int greedy_count = 0;
        int max_batch_k = 0;
        {
            auto sample_rewind = ctx.scratch_arena().scoped_rewind();
            try {
                greedy_count = static_cast<int>(std::count_if(batch.begin(), batch.end(),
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
                for (int i = 0; i < count; ++i) {
                    auto& turn = *turns[i];
                    if (turn.should_force_think_close() || turn.greedy()) continue;
                    if (turn.gpu_topk()) {
                        topk_k[i] = std::min(cfg_.vocab_size, turn.options.sampling.top_k);
                        max_batch_k = std::max(max_batch_k, topk_k[i]);
                    } else if (!turn.json_active()) {
                        cpu_rows[cpu_count++] = i;
                    }
                }
                if (max_batch_k > 0) {
                    auto& arena = ctx.scratch_arena();
                    void* scratch = cfg_.vocab_size > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, max_batch_k)) : nullptr;
                    auto* d_vals_all = static_cast<float*>(arena.alloc(static_cast<size_t>(count) * max_batch_k * sizeof(float)));
                    auto* d_ids_all = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(count) * max_batch_k * sizeof(int32_t)));
                    for (int i = 0; i < count; ++i) {
                        if (topk_k[i] <= 0) continue;
                        auto& turn = *turns[i];
                        const int k = topk_k[i];
                        float* dv = d_vals_all + static_cast<size_t>(i) * max_batch_k;
                        int32_t* di = d_ids_all + static_cast<size_t>(i) * max_batch_k;
                        executor_->enqueue_topk_row(ctx, logits.slice_dim0(i, 1), k, dv, di, scratch,
                                                    turn.presence_mask.device_ptr(), turn.options.sampling.presence_penalty);
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(topk_scores[i].data(), dv, static_cast<size_t>(k) * sizeof(float),
                                                           cudaMemcpyDeviceToHost, ctx.stream()));
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(topk_ids[i].data(), di, static_cast<size_t>(k) * sizeof(int32_t),
                                                           cudaMemcpyDeviceToHost, ctx.stream()));
                    }
                }
                ctx.synchronize();
            } catch (const CudaArenaExhausted&) {
                // Drain any already-enqueued sampling work before sample_rewind
                // frees its scratch buffers, then sample all rows on host.
                ctx.synchronize();
                gpu_sampling = false;
                greedy_count = 0;
                topk_k.fill(0);
                cpu_count = 0;
                for (int i = 0; i < count; ++i) {
                    auto& turn = *turns[i];
                    if (turn.should_force_think_close() || turn.json_active()) continue;
                    cpu_rows[cpu_count++] = i;
                }
            }
        }
        // Each turn owns its history and RNG. Keep CUDA calls and grammar probes
        // on the serving thread, and only parallelize independent host samplers.
        if (cpu_count > 1) {
            std::array<HostTensor, kMaxFusedDecodeRows> host;
            for (int j = 0; j < cpu_count; ++j)
                host[j] = ctx.download(logits.slice_dim0(cpu_rows[j], 1));
            ctx.cpu_workers().run(cpu_count, [&](int64_t begin, int64_t end) {
                for (auto j = begin; j < end; ++j) {
                    auto& turn = *turns[cpu_rows[j]];
                    try {
                        turn.fused_token = turn.sample_cpu(host[j].data<float>(), cfg_.vocab_size);
                    } catch (...) {
                        turn.fused_error = std::current_exception();
                    }
                }
            });
        }
        const double forward_ms = elapsed_ms(start);
        for (int i = 0, next = 0; i < count; ++i) {
            auto& turn = *turns[i];
            if (turn.fused_error) continue;
            const auto sample = Clock::now();
            try {
                const auto row = logits.slice_dim0(i, 1);
                const int32_t greedy_tok = (gpu_sampling && turn.greedy()) ? greedy_ids[next++] : -1;
                int32_t token = -1;
                if (turn.fused_token) token = *turn.fused_token;
                else if (turn.should_force_think_close()) token = turn.options.think_close_id;
                else if (gpu_sampling && turn.greedy()) token = greedy_tok;
                else if (topk_k[i] > 0) {
                    token = Sampler::sample_topk({topk_scores[i].data(), static_cast<size_t>(topk_k[i])},
                                                 {topk_ids[i].data(), static_cast<size_t>(topk_k[i])},
                                                 turn.options.sampling, turn.rng);
                } else if (gpu_sampling && turn.json_gpu_topk() &&
                           [&] {
                               try {
                                   return executor_->try_sample_json_topk_gpu(ctx, turn.options.sampling, turn.rng,
                                                                              *turn.options.json_constraint, turn.grammar,
                                                                              turn.max_new_tokens - turn.stats.generated_tokens,
                                                                              token, &row, turn.presence_mask.device_ptr());
                               } catch (const CudaArenaExhausted&) {
                                   ctx.synchronize();
                                   gpu_sampling = false;
                                   return false;
                               }
                           }()) {
                    // Fast JSON Top-K probe hit.
                } else {
                    auto host = ctx.download(row);
                    token = turn.sample_cpu(host.data<float>(), cfg_.vocab_size);
                }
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
