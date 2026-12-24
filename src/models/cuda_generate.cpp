#include "adaptive_draft.h"
#include "fusionrt/models.h"
#include "cuda_dflash2.h"
#include "cuda_draft_commit.h"
#include "cuda_executor.h"
#include "cuda_memory_budget.h"
#include "cuda_presence_mask.h"
#include "cuda_prefill_progress.h"
#include "cuda_moe_pool.h"
#include "cuda_qwen4exp.h"
#include "cuda_trunk_policy.h"
#include "fusionrt/transition_profile.h"
#include "multimodal_positions.h"
#include "cuda_profile.h"
#include "fusionrt/cuda_kernels.h"
#include "../core/moe_route_trace.h"
#include "../core/spec_cost.h"
#include "../core/batch_sampling.h"
#include "../core/spec_verify.h"
#include "sam_draft_runtime.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace fusionrt {
namespace {
// An external proposer writes its own live state on each decode. Rolling
// back recurrent tensors alone loses the unfinished sparse block and PLE IDs.
// Completed pool rows before the speculative span are immutable.
struct DraftTail {
    std::vector<int32_t> previous;
    std::vector<CudaQsaIndexerState::TailRope> rope;
    int committed = 0;

    size_t bytes(const CudaQwen4ExpState& state) const {
        size_t n = 0;
        for (const auto& q : state.qsa) n += q.raw_tail_k.nbytes() + q.tail_positions.nbytes();
        return n;
    }

    void capture(CudaContext& ctx, const CudaQwen4ExpState& state, uint8_t* data) {
        previous = state.ple_prev_tokens;
        committed = state.committed_tokens;
        rope.clear();
        for (const auto& q : state.qsa) {
            rope.push_back(q.tail_rope);
            for (const Tensor* t : {&q.raw_tail_k, &q.tail_positions}) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(data, t->ptr(), t->nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
                data += t->nbytes();
            }
        }
    }

    void restore(CudaContext& ctx, CudaQwen4ExpState& state, const uint8_t* data) const {
        state.ple_prev_tokens = previous;
        state.committed_tokens = committed;
        size_t index = 0;
        for (auto& q : state.qsa) {
            q.tail_rope = rope.at(index++);
            for (Tensor* t : {&q.raw_tail_k, &q.tail_positions}) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(t->ptr(), data, t->nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
                data += t->nbytes();
            }
        }
    }
};
}  // namespace

std::vector<float> FusionModel::prefill_cached_cuda(CudaContext& ctx, const std::vector<int32_t>& prompt,
                                                    bool use_fused, int* prefilled_tokens, LayerTrace* trace,
                                                    OpTrace* op_trace, const std::atomic_bool* cancel,
                                                    int prefix_anchor_tokens, std::span<const InputEmbedding> embeds) {
    const std::lock_guard lock(cuda_mutex_);
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    sessions_->require_loaded();
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    if (prompt.empty()) throw std::invalid_argument("Prompt is empty");
    if (prompt.size() > static_cast<size_t>(cfg_.dense.max_seq_len))
        throw prompt_context_error(prompt.size(), cfg_.dense.max_seq_len);
    validate_token_ids(prompt, 0, cfg_.vocab_size);
    sessions_->adjust_elasticity(ctx);
    executor_->validate_input_embeddings(embeds, prompt.size());
    const auto images = executor_->prefix_images(ctx, embeds);
    return executor_->prefill_cached(ctx, prompt, use_fused, prefilled_tokens, trace, op_trace, cancel,
                                     prefix_anchor_tokens, embeds, images);
}

// verify_sample / verify_block_sample live in ../core/spec_verify.h.

std::vector<int32_t> FusionModel::generate_cuda(CudaContext& ctx, const std::vector<int32_t>& prompt_ids,
                                                int max_new_tokens, bool use_fused, bool use_graph,
                                                GenerationStats* stats, bool keep_state, int start_pos,
                                                int32_t stop_eos_id, const GenerationOptions& options) {
    auto* draft = options.draft_model;
    std::unique_lock lock(cuda_mutex_, std::defer_lock);
    std::unique_lock<std::recursive_mutex> draft_lock;
    if (draft && draft != this) {
        draft_lock = std::unique_lock(draft->cuda_mutex_, std::defer_lock);
        std::lock(lock, draft_lock);
        draft->require_cuda_context(ctx);
    } else {
        lock.lock();
    }
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    sessions_->require_loaded();
    options.sampling.validate();
    const auto cancelled = [&] { return options.cancel && options.cancel->load(std::memory_order_relaxed); };
    if (max_new_tokens < 0 || start_pos < 0) throw std::invalid_argument("Invalid generation length or start position");
    if (options.block_diffusion) {
        if (keep_state || start_pos != 0 || !options.dflash2_checkpoint.empty())
            throw std::invalid_argument("Block diffusion requires a fresh prompt without a draft checkpoint");
        if (stop_eos_id >= 0) validate_token_id(stop_eos_id, 0, cfg_.vocab_size);
        return generate_block_diffusion_cuda(ctx, prompt_ids, max_new_tokens, use_fused, use_graph, stats, stop_eos_id, options);
    }
    const auto* json = options.json_constraint;
    if (json && json->vocab_size() != static_cast<size_t>(cfg_.vocab_size))
        throw std::invalid_argument("JSON constraint vocabulary does not match model");
    if (options.think_close_id >= 0) validate_token_id(options.think_close_id, 0, cfg_.vocab_size);
    const bool native_mtp = options.spec_mtp;
    const bool sam_enabled = options.spec_ngram > 0;
    const bool feature_draft = !options.dflash2_checkpoint.empty();
    if (feature_draft && (keep_state || !cfg_.qwen4exp.enabled()))
        throw std::invalid_argument("DFlash 2 needs a fresh prompt on a target that exports draft features");
    const bool auto_mtp_depth = (native_mtp || draft != nullptr) && (options.auto_draft_tokens || options.draft_tokens == 0);
    if (native_mtp && (!std::isfinite(options.spec_p_min) || options.spec_p_min < 0.f || options.spec_p_min > 1.f))
        throw std::invalid_argument("MTP draft probability cutoff must be in [0, 1]");
    const int modes = (options.spec_ngram > 0) + (draft != nullptr) + native_mtp + feature_draft;
    if (options.spec_ngram < 0 || options.draft_tokens < 0 || (options.draft_tokens == 0 && !native_mtp && !draft) || modes > 1) {
        throw std::invalid_argument("Choose one speculative decoding mode. A zero draft limit selects adaptive draft depth");
    }
    if (draft && (draft == this || !draft->sessions_->initialized() || draft->cfg_.vocab_size != cfg_.vocab_size || keep_state)) {
        throw std::invalid_argument("Draft generation needs a separate CUDA model with matching vocabulary and a fresh prompt");
    }
    if (native_mtp && (!has_native_mtp() || keep_state))
        throw std::invalid_argument("Native MTP needs a loaded NextN block and a fresh prompt");
    if (!keep_state) start_pos = 0;
    std::vector<int32_t> tokens = prompt_ids;
    if (tokens.empty()) tokens.push_back(std::min(1, cfg_.vocab_size - 1));
    validate_token_ids(tokens, start_pos, cfg_.vocab_size);
    const auto embeds = options.inputs_embeds;
    executor_->validate_input_embeddings(embeds, prompt_ids.size());
    if (!embeds.empty() && (keep_state || draft || options.spec_ngram))
        throw std::invalid_argument("Image input requires a fresh prompt with standard, native MTP or DFlash 2 decoding");
    const auto total_tokens = static_cast<size_t>(start_pos) + tokens.size();
    if (total_tokens > static_cast<size_t>(cfg_.dense.max_seq_len)) {
        throw prompt_context_error(total_tokens, cfg_.dense.max_seq_len);
    }
    const int prompt_len = static_cast<int>(tokens.size());
    max_new_tokens = std::min(max_new_tokens, cfg_.dense.max_seq_len - start_pos - prompt_len);
    if (json && max_new_tokens == 0) throw std::invalid_argument("JSON generation needs room for output tokens");
    const int draft_end = draft ? draft->sessions_->cuda_max_active_tokens() : 0;
    const auto draft_limit = draft && draft_end < draft->cfg_.dense.max_seq_len ?
        DraftFallback::kv_capacity : DraftFallback::context_limit;
    const auto room = MtpDepthController::external_room(draft_end - prompt_len, max_new_tokens, auto_mtp_depth);
    auto draft_fallback = draft && !room.context ? draft_limit : DraftFallback::none;
    const bool draft_eligible = !draft || (room.context && room.output);
    DraftProvider* provider = nullptr;
    if (feature_draft && max_new_tokens > 1 && !cancelled()) {
        const auto& path = options.dflash2_checkpoint;
        if (!dflash2_ || dflash2_path_ != path) load_dflash2_cuda(ctx, path);
        provider = dflash2_.get();
        if (options.draft_tokens > provider->proposal_capacity())
            throw std::invalid_argument("--draft-tokens exceeds the DFlash 2 checkpoint block width");
    }
    const int draft_cap = MtpDepthController::proposal_cap(options.draft_tokens, auto_mtp_depth);
    // Reserve recurrent rollback records for the draft's actual verification
    // width, not the target's potentially much larger prefill tile.
    const int verify_width = provider ? options.draft_tokens + 1 :
        (native_mtp ? MtpDepthController::max_depth + 1 :
         (draft ? draft_cap + 1 : cfg_.dense.max_seq_len));
    // Keep speculative target rows out of the live QSA tail and PLE history.
    const bool external_replay = draft && draft_eligible && cfg_.qwen4exp.enabled();
    const int batch_limit = external_replay
        ? executor_->sam_verify_batch_limit(ctx, std::min(draft_cap, max_new_tokens - 1) + 1)
        : sam_enabled && max_new_tokens > 1
        ? executor_->sam_verify_batch_limit(ctx, std::min({options.spec_ngram, SamDraftGate::max_draft, max_new_tokens - 1}) + 1)
        : modes > 0 && draft_eligible && max_new_tokens > 1
        ? std::min(prefill_batch_limit(ctx, true), verify_width) : 1;
    bool speculative = batch_limit >= 2;
    if (speculative && (!sessions_->can_rewind_prefix() || (draft && !draft->sessions_->can_rewind_prefix()))) {
        // Rejected rows must be reversible on both sides of a speculative round.
        speculative = false;
        draft_fallback = DraftFallback::state_not_rewindable;
        std::clog << "Speculative decode disabled: attention state cannot rewind rejected rows\n";
    }
    if (speculative && options.op_trace) {
        throw std::invalid_argument("Operation profiling is unavailable during speculative decoding");
    }
    const bool reuse = options.reuse_prefix && !keep_state;
    const int rope_offset = image_rope_offset(embeds);
    const int requested_tokens = start_pos + prompt_len + max_new_tokens;
    const int kv_end = start_pos + prompt_len + std::max(0, max_new_tokens - 1);
    validate_cuda_kv_capacity(requested_tokens);
    if (!cancelled()) sessions_->adjust_elasticity(ctx);
    if (!cancelled() && speculative && draft)
        draft->sessions_->adjust_elasticity(ctx);
    const auto images = reuse && !cancelled() ? executor_->prefix_images(ctx, embeds) : std::vector<CudaPrefixImage>{};
    struct RestoreHiddenCapture {
        CudaExecutor& executor;
        ~RestoreHiddenCapture() { executor.set_mtp_hidden_capture(false); }
    } restore_capture{*executor_};
    executor_->set_mtp_hidden_capture(native_mtp && speculative);
    // Accumulate real MoE routing outcomes for this request. A separate dense
    // draft model never routes experts, so sharing the sink is safe.
    struct RouteCounterScope {
        CudaContext& ctx;
        CudaMoeRouteCounters* previous;
        CudaMoeRouteCounters counters;
        RouteCounterScope(CudaContext& context, bool enable) : ctx(context), previous(context.moe_route_counters) {
            if (enable) start();
        }
        void start() { ctx.moe_route_counters = &counters; }
        ~RouteCounterScope() { ctx.moe_route_counters = previous; }
    } route_counters{ctx, stats != nullptr};
    struct TurnHistory {
        CudaContext& ctx;
        CudaSessionManager& target;
        CudaSessionManager* draft = nullptr;
        const std::vector<int32_t>& prompt;
        std::span<const CudaPrefixImage> images;
        bool fused = true;
        bool reuse = false;
        bool prefill_done = false;
        bool draft_prefill_done = false;
        bool preserve_on_cancel = false;
        bool saved = false;
        ~TurnHistory() {
            if (saved) return;
            (void)cudaStreamSynchronize(ctx.stream());
            if (reuse && preserve_on_cancel) {
                if (prefill_done) {
                    target.rollback_to_prefix(ctx, prompt, static_cast<int>(prompt.size()), fused, images);
                }
                if (draft) {
                    if (draft_prefill_done) draft->rollback_to_prefix(ctx, prompt, static_cast<int>(prompt.size()), fused);
                    else draft->clear_cuda_history();
                }
                return;
            }
            target.clear_cuda_history();
            if (draft) draft->clear_cuda_history();
        }
    } history{ctx, *sessions_, nullptr, prompt_ids, images, use_fused, reuse};
    const CudaMoeAsyncStepScope target_step(ctx, *weights_);
    std::optional<CudaMoeAsyncStepScope> draft_moe_step;
    if (draft && draft != this) draft_moe_step.emplace(ctx, *draft->weights_);
    if (keep_state) sessions_->clear_cuda_history();
    else if (!reuse) {
        sessions_->reset_kv_and_state(ctx, prompt_len);
        if (provider) (void)provider->rewind_to({});
        for (const auto& p : weights_->moe_pools()) {
            if (p) p->has_decoded_ = false;
        }
    }
    if (!reuse || !sessions_->has_elastic_vmm_pools()) {
        sessions_->promote_cuda_expert_slabs(
            ctx, sessions_->elastic_kv_lookahead_tokens(
                start_pos + sessions_->elastic_prefill_rows(start_pos, prompt_len), requested_tokens),
            weights_->borrowable_experts(), use_graph && max_new_tokens > 1);
    }
    auto* route_trace = ctx.moe_route_trace;
    if (route_trace) {
        route_trace->begin(&weights_->moe_layers());
        for (const auto& layer : weights_->moe_layers())
            route_trace->set_expert_count(layer.model_layer_index, layer.cfg.num_experts);
    }
    const bool greedy = options.sampling.greedy() && !json;
    const bool stochastic = options.sampling.temperature > 0;
    const bool repeat_gpu_ok = options.sampling.repeat_penalty == 1.0f ||
        (options.sampling.repeat_penalty > 1.0f &&
         options.sampling.repeat_last_n <= cuda_ops::kTopKMaxRepeatWindow);
    const bool verify_penalty_gpu_ok = !speculative || batch_limit <= 9 ||
        (options.sampling.presence_penalty == 0.0f && options.sampling.repeat_penalty == 1.0f);
    const bool gpu_topk = !greedy && !json && repeat_gpu_ok && verify_penalty_gpu_ok &&
        (!stochastic || (options.sampling.top_k > 0 && options.sampling.top_k <= cuda_ops::kTopKMax));
    const bool json_gpu_topk = (json != nullptr) && verify_penalty_gpu_ok &&
        options.sampling.repeat_penalty == 1.0f &&
        (options.sampling.temperature <= 0.0f ||
         (options.sampling.top_k > 0 && options.sampling.top_k <= cuda_ops::kTopKMax));
    CudaPresenceMask presence_mask;
    if ((gpu_topk || json_gpu_topk || provider || native_mtp) && options.sampling.presence_penalty != 0.0f) {
        presence_mask.init(ctx, cfg_.vocab_size, tokens, options.sampling.prompt_tokens);
    }
    if (use_graph) {
        const char* fallback = nullptr;
        if (options.op_trace) fallback = "operation tracing is enabled";
        else if (route_trace) fallback = "MoE route tracing is enabled";
        else if (!executor_->can_use_cuda_graph() && !executor_->supports_split_cuda_graph() &&
                 ((!weights_->streams_weights() && !options.warn_on_graph_fallback) ||
                  !executor_->has_graph_prefix(use_fused)))
            fallback = "no eligible resident GPU prefix";
        if (fallback && options.warn_on_graph_fallback)
            std::clog << "--graph requested, using eager decoding because " << fallback << '\n';
        use_graph = fallback == nullptr;
    }
    std::mt19937_64 rng;
    if (!greedy) rng.seed(options.sampling.seed);
    std::mt19937_64 draft_rng(options.sampling.seed ^ UINT64_C(0x9e3779b97f4a7c15));
    auto grammar = json ? json->initial_state() : JsonGrammarState{};
    bool in_thought = options.open_thought && options.think_close_id >= 0 && (json || options.thinking_budget > 0);
    // A structured reply can start with unconstrained reasoning. Recheck
    // after every emitted token, including inside a single verify batch.
    const auto unconstrained_topk = [&] { return gpu_topk || (json_gpu_topk && in_thought); };
    int thinking_tokens = 0;
    const auto should_force_think_close = [&] {
        return in_thought && options.thinking_budget > 0 && thinking_tokens >= options.thinking_budget;
    };
    OpTrace prefill_profile;
    if (options.op_trace) prefill_profile.mode = "prefill";

    auto sample_cpu = [&](float* row, int remaining) {
        if (json && !in_thought) json->mask({row, static_cast<size_t>(cfg_.vocab_size)}, grammar, remaining);
        return Sampler::sample(row, cfg_.vocab_size, tokens, options.sampling, rng);
    };

    CudaModelWeights::ScopedForeground fg_guard(weights_.get());
    sessions_->set_last_prefix_prepare_ms(0.0);
    auto tp0 = std::chrono::high_resolution_clock::now();
    int prefilled = prompt_len;
    // Layered trunks emit decode events only. Passing an unused IR observer
    // into prefill disables ranked prompt execution and changes the KV state.
    OpTrace* prefill_trace = options.op_trace && !CudaTrunkPolicy::from(cfg_).is_layered()
        ? &prefill_profile : nullptr;
    std::vector<float> logits;
    int draft_pos = 0, draft_cached = 0, draft_prefilled = 0, draft_cutoff = 0;
    double draft_prefill_ms = 0.0;
    CudaPrefillProgress progress(options);
    GenerationStats::PrefixReuse prefix_reuse;
    try {
        if (!reuse) TransitionProfiler::instance().reset();
        if (progress.enabled() && !reuse) progress.start(0);
        logits = reuse ? executor_->prefill_cached(ctx, tokens, use_fused, &prefilled, options.layer_trace, prefill_trace,
                                                   options.cancel, options.prefix_anchor_tokens, embeds, images,
                                                   speculative ? provider : nullptr, progress.enabled(), options.internal_continuation,
                                                   &prefix_reuse)
                       : executor_->prefill_cuda_impl(ctx, tokens.data(), prompt_len, start_pos, use_fused,
                                             options.layer_trace, prefill_trace, false, embeds, options.cancel,
                                             !provider, 0, 0, speculative ? provider : nullptr, progress.enabled());
        // A failing callback or CUDA operation must not leave a reusable recurrent state.
        history.prefill_done = true;
        sessions_->forget_tokens();
        if (speculative && draft) {
            if (cancelled()) throw CudaPrefillCancelled{};
            history.draft = draft->sessions_.get();
            const auto start = std::chrono::steady_clock::now();
            try {
                if (reuse) draft_cached = draft->executor_->prefill_draft_cached(ctx, tokens, use_fused, options.cancel);
                else {
                    draft->sessions_->reset_kv_and_state(ctx, prompt_len);
                    draft->executor_->execute_prefill_chunks(ctx, tokens.data(), prompt_len, 0, use_fused,
                                                             nullptr, nullptr, false, false, {}, options.cancel);
                }
                history.draft_prefill_done = true;
                draft->sessions_->forget_tokens();
                draft_pos = prompt_len;
                draft_prefilled = prompt_len - draft_cached;
            } catch (const KvVramExhausted&) {
                draft->sessions_->reset_kv_and_state(ctx);
                history.draft = nullptr;
                draft_fallback = DraftFallback::kv_capacity;
                speculative = false;
            }
            draft_prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        if (cancelled() || (options.on_prefill && !options.on_prefill(prompt_len, prompt_len - prefilled)))
            throw CudaPrefillCancelled{};
    } catch (const CudaPrefillCancelled&) {
        history.preserve_on_cancel = cancelled();
        if (stats) {
            *stats = {};
            stats->prompt_tokens = prompt_len;
            stats->prefix_reuse = prefix_reuse;
            stats->cancelled = true;
        }
        return tokens;
    }
    int32_t next_tok = -1;
    if (max_new_tokens > 0) {
        next_tok = greedy ? executor_->sample_gpu(ctx) : sample_cpu(logits.data(), max_new_tokens);
    }
    auto tp1 = std::chrono::high_resolution_clock::now();
    const double total_prefill_wall_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const double prefix_prepare_ms = reuse ? sessions_->last_prefix_prepare_ms() : 0.0;
    const double prefill_ms = std::max(0.0, total_prefill_wall_ms - std::min(prefix_prepare_ms, total_prefill_wall_ms));
    // Measure VRAM/PCIe/CPU routing hit rates over decode/verify only.
    const char* spec_prof_env = std::getenv("FUSIONRT_SPEC_PROFILE");
    const bool spec_prof = spec_prof_env && spec_prof_env[0] == '1' && spec_prof_env[1] == '\0';
    struct SpecProfileScope {
        CudaContext& ctx;
        bool prev;
        SpecProfileScope(CudaContext& c, bool enable) : ctx(c), prev(c.spec_profile.enabled) {
            ctx.spec_profile.reset(enable);
        }
        ~SpecProfileScope() { ctx.spec_profile.enabled = prev; }
    } spec_profile_scope{ctx, spec_prof};
    std::optional<DraftPhaseProfile> phases;
    if (spec_prof && provider && speculative) phases.emplace();
    if (stats) {
        route_counters.counters.reset();
        // Decode commits advance the ring. Snapshot prompt coverage before the first step.
        stats->draft_window_tokens = speculative && provider ? provider->visible_window_tokens() : 0;
        stats->draft_window_expected_tokens = speculative && provider ? std::min(prompt_len, provider->window_size()) : 0;
    }

    int pos = start_pos + prompt_len;
    if (native_mtp && speculative && sessions_->mtp_kv_valid_len() != pos)
        throw std::logic_error("NextN prefill did not initialize the verified prompt");
    const int mtp_prefilled = native_mtp && speculative ? prefilled : 0;
    int gen_count = 0;
    int spec_proposed = 0, spec_accepted = 0, speculative_verifications = 0;
    int sam_verify_graph_steps = 0;
    GenerationStats mtp_stats;
    auto request = executor_->begin_decode(use_fused, options.op_trace, max_new_tokens > 1, rope_offset, kv_end,
                                            modes == 0 && embeds.empty() && !options.layer_trace);
    if (options.op_trace && max_new_tokens > 1) options.op_trace->mode = "decode";
    bool used_cuda_graph = false;
    bool wrote_history = false;
    std::array<GraphWidthStats, 9> graph_by_width{};
    std::string cuda_graph_fallback_reason;
    const bool is_layered_trunk = CudaTrunkPolicy::from(cfg_).is_layered();
    auto record_graph_step = [&](int width, bool step_used_graph, bool expected_graph = true) {
        if (width < 1 || width > 8) return;
        if (!expected_graph && !step_used_graph) return;
        auto& ws = graph_by_width[static_cast<size_t>(width)];
        if (is_layered_trunk && use_graph) {
            const auto out = layered_trunk_last_step_outcome(*sessions_, width);
            const bool graphed = out.used_graph || step_used_graph;
            if (graphed) ++ws.graph_steps;
            else if (expected_graph) ++ws.eager_steps;
            if (out.captured) ++ws.capture_ok;
            if (out.headroom_denied) ++ws.headroom_denied;
            if (out.capture_failed) ++ws.capture_failed;
            if (out.recovered) ws.recovered = true;
            if (out.last_shortfall_bytes > 0) ws.last_shortfall_bytes = out.last_shortfall_bytes;
            if (!graphed && expected_graph) {
                if (out.headroom_denied || layered_verification_deferred(*sessions_, width)) {
                    cuda_graph_fallback_reason = "headroom_denied";
                } else if (out.capture_failed && cuda_graph_fallback_reason != "headroom_denied") {
                    cuda_graph_fallback_reason = "capture_error";
                } else if (rope_offset != 0 && cuda_graph_fallback_reason.empty()) {
                    cuda_graph_fallback_reason = "eager_positions";
                }
            }
        } else if (use_graph) {
            if (step_used_graph) ++ws.graph_steps;
            else if (expected_graph) ++ws.eager_steps;
        }
    };
    auto decode = [&](bool first_step) {
        const bool replayed = executor_->decode(ctx, *request, pos++, use_graph, greedy, first_step,
                                                nullptr, true, &wrote_history);
        used_cuda_graph |= replayed;
        record_graph_step(1, replayed);
        return replayed;
    };
    auto emit = [&](int32_t token) {
        if (cancelled()) return false;
        tokens.push_back(token);
        presence_mask.mark(ctx, token);
        ++gen_count;
        const bool was_in_thought = in_thought;
        if (in_thought) {
            if (token == options.think_close_id) in_thought = false;
            else ++thinking_tokens;
        }
        if (json && !was_in_thought && !json->accept(grammar, token))
            throw std::logic_error("Sampled a token outside the JSON grammar");
        if (stop_eos_id >= 0 && token == stop_eos_id) return false;
        if (options.on_token) {
            if (stats) {
                // Publish only work the verifier has actually performed.
                stats->spec_proposed = spec_proposed;
                stats->spec_accepted = spec_accepted;
                stats->used_cuda_graph = used_cuda_graph;
            }
            if (!options.on_token(token)) return false;
        }
        return gen_count < max_new_tokens && !(json && !was_in_thought && (grammar.sealed() || json->is_end(token)));
    };
    auto td0 = std::chrono::high_resolution_clock::now();
    const bool device_ar = greedy && use_graph && executor_->can_use_cuda_graph() && !options.on_token && !options.cancel &&
        stop_eos_id < 0 && !in_thought && max_new_tokens > 1 &&
        static_cast<int64_t>(pos) + max_new_tokens <= executor_->token_history_capacity();
    if (!speculative && device_ar) {
        // Graph replay feeds the next greedy step and records IDs on the device.
        executor_->clear_invalid_token(ctx);
        int first_pos = pos;
        const bool dprof = []() {
            const char* e = std::getenv("FUSIONRT_DECODE_PROFILE");
            return e && e[0] == '1';
        }();
        for (int step = 1; step < max_new_tokens; ++step) {
            const auto ts0 = (dprof || spec_prof) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool replayed = decode(step == 1);
            if (!wrote_history) executor_->store_token_history(ctx, pos);
            if (dprof || spec_prof) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                if (spec_prof) {
                    auto& wp = ctx.spec_profile.widths[1];
                    if (step == 1) {
                        ++wp.capture_calls;
                    } else {
                        ++wp.calls;
                        if (replayed) ++wp.graph_calls;
                        wp.verify_ms += ms;
                        ++wp.tokens_emitted;
                    }
                }
                if (dprof && (ms > 40.0 || step <= 3)) {
                    std::cerr << "[DEC_STEP step=" << step << " pos=" << pos << " reuse=" << (reuse ? 1 : 0) << "] " << ms << "ms\n";
                }
            }
        }
        tokens.push_back(next_tok);
        tokens.resize(static_cast<size_t>(prompt_len) + max_new_tokens);
        executor_->download_token_history(ctx, 1 + first_pos,
            {tokens.data() + prompt_len + 1, static_cast<size_t>(max_new_tokens - 1)}, true);
        if (std::find(tokens.begin() + prompt_len, tokens.end(), -1) != tokens.end())
            throw std::runtime_error("Sampling found no selectable logits");
        gen_count = max_new_tokens;
    } else if (!speculative) {
        bool need_set_token = !greedy;
        for (int step = 0; step < max_new_tokens && !cancelled(); ++step) {
            if (!emit(next_tok)) break;
            if (need_set_token) {
                executor_->set_token(ctx, &next_tok);
            }
            const auto ts0 = spec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool replayed = decode(step == 0);
            if (spec_prof) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                auto& wp = ctx.spec_profile.widths[1];
                if (step == 0) {
                    ++wp.capture_calls;
                } else {
                    ++wp.calls;
                    if (replayed) ++wp.graph_calls;
                    wp.verify_ms += ms;
                    ++wp.tokens_emitted;
                }
            }
            if (should_force_think_close()) {
                target_step.finish(true);
                next_tok = options.think_close_id;
                need_set_token = true;
            } else {
                need_set_token = !greedy;
                if (greedy) {
                    next_tok = executor_->download_argmax(ctx);
                } else if (unconstrained_topk()) {
                    next_tok = executor_->sample_topk_gpu(ctx, options.sampling, rng, nullptr, presence_mask.device_ptr(), tokens);
                } else if (json_gpu_topk &&
                           executor_->try_sample_json_topk_gpu(ctx, options.sampling, rng, *json, grammar,
                                                               max_new_tokens - gen_count, next_tok, nullptr,
                                                               presence_mask.device_ptr())) {
                    // Fast path satisfied by GPU Top-K probe without full-vocab D2H or CPU DFA scan.
                } else {
                    HostTensor host_logits = ctx.download(executor_->logits());
                    weights_->finish_moe_async_step(ctx, false);
                    next_tok = sample_cpu(host_logits.data<float>(), max_new_tokens - gen_count);
                }
            }
        }
    } else {
        auto& spec_arena = ctx.scratch_arena();
        auto restore = spec_arena.scoped_rewind();
        CudaExecutor::Request<CudaExecutor::Verify> verify{nullptr, nullptr};
        if (native_mtp || provider) {
            verify = executor_->begin_verify(ctx, native_mtp, use_graph, batch_limit, rope_offset, kv_end,
                                             false, provider != nullptr);
        }
        size_t sam_replay_bytes = 0;
        std::optional<SamDraftRuntime> sam;
        if (sam_enabled) sam.emplace(options.spec_corpus, 0, options.spec_tokenizer, static_cast<size_t>(prompt_len));
        if (sam && device_ar) executor_->clear_invalid_token(ctx);
        // Hybrid neural-draft (DFlash 2 / Native MTP / FastMTP) + SAM skip-draft fast path:
        // when committed history has a strong verbatim suffix match (>=8 tokens) and
        // SamDraftGate predicts higher throughput than the neural drafter's rolling rate,
        // skip neural drafting and verify SAM's exact point-mass proposals while keeping
        // draft KV/taps synchronized via verified trunk states.
        constexpr size_t kHybridSamWindow = 32768;
        constexpr int kHybridSamMinMatch = 8;
        const bool hybrid_sam_enabled = (provider || native_mtp) && !sam_enabled && embeds.empty() && !json;
        std::optional<SamDraftRuntime> hybrid_sam;
        if (hybrid_sam_enabled) {
            hybrid_sam.emplace(options.spec_corpus, kHybridSamWindow, options.spec_tokenizer,
                               static_cast<size_t>(prompt_len));
        }
        int hybrid_sam_rounds = 0;
        const bool profile_verify = (native_mtp && std::getenv("FUSIONRT_MTP_PROFILE")) ||
                                    (provider && std::getenv("FUSIONRT_DFLASH2_PROFILE"));
        const bool time_verify = profile_verify || auto_mtp_depth;
        // A separate draft may change on every request. Its catch-up and
        // verification timings must not leak into the target's native MTP prior.
        std::optional<MtpDepthController> external_costs;
        auto& depth_controller = (draft && auto_mtp_depth) ? external_costs.emplace()
                                                          : executor_->mtp_costs(greedy, use_graph);
        if (auto_mtp_depth) depth_controller.begin_request(!draft);
        double block_rescue_bias = 0.0;
        bool block_rescue_init = false;
        bool draft_graph_warm = false;
        std::array<int, 9> verify_calls{};
        std::array<double, 9> verify_ms{};
        int draft_calls = 0;
        double draft_total_ms = 0.0;
        auto* draft_sessions = history.draft;
        DraftTail draft_tail;
        const bool snapshot_tail = draft_sessions && draft->cfg_.qwen4exp.enabled();
        const size_t draft_state = draft_sessions ? draft_sessions->recurrent_bytes() : 0;
        const size_t draft_ssm = draft_state + (snapshot_tail ? draft_tail.bytes(draft_sessions->qwen4exp_state()) : 0);
        // ReplaySSM verify never mutates the target state, so no snapshot is needed.
        const bool replay_records = (native_mtp || provider) && verify && executor_->replay_records_active(*verify);
        const size_t target_ssm = replay_records || sam || external_replay ? 0 : sessions_->recurrent_bytes();
        CudaArena snapshots;
        void* target_snapshot = nullptr;
        void* draft_snapshot = nullptr;
        if (target_ssm || draft_ssm) {
            snapshots.init(target_ssm + draft_ssm);
            if (target_ssm) target_snapshot = snapshots.alloc(target_ssm);
            if (draft_ssm) draft_snapshot = snapshots.alloc(draft_ssm);
        }
        auto* tail_data = draft_snapshot ? static_cast<uint8_t*>(draft_snapshot) + draft_state : nullptr;
        auto draft_request = (draft ? draft->executor_ : executor_)->begin_decode(use_fused, nullptr, false, 0,
                                                                                  std::min(kv_end, draft_end), false);
        const bool draft_greedy = options.sampling.greedy();
        const bool draft_graph = use_graph && draft && draft->executor_->can_use_cuda_graph();
        auto draft_step = [&](const int32_t* token, bool need_argmax, bool first_step = true) {
            const bool replayed = draft->executor_->decode(ctx, *draft_request, draft_pos++, draft_graph,
                                                           need_argmax, first_step, token);
            draft_moe_step->finish(true);
            return replayed;
        };
        std::vector<int32_t> input, row_ids, draft_history, verify_topk_ids, draft_topk_ids;
        std::vector<float> rows, verify_topk_vals, draft_confs, draft_topk_vals;
        int draft_topk_k = 0;
        std::vector<Sampler::Distribution> draft_probs;
        DraftTemperatureAdapter draft_temp;
        const int mtp_stoch_k = (!greedy && stochastic && !json && repeat_gpu_ok &&
                                 options.sampling.top_k > 0 && options.sampling.top_k <= cuda_ops::kTopKMax)
            ? options.sampling.top_k : 0;
        auto mtp = native_mtp ? executor_->begin_mtp(ctx, options.spec_p_min > 0.f && !mtp_stoch_k, mtp_stoch_k) :
            CudaExecutor::Request<CudaExecutor::MtpDraft>{nullptr, nullptr};
        size_t mtp_shortlist_synced = 0;
        if (mtp) {
            std::array<int32_t, 2> special_ids{options.think_close_id, stop_eos_id};
            executor_->note_mtp_shortlist_tokens(*mtp, special_ids);
            executor_->note_mtp_shortlist_tokens(*mtp, tokens);
            mtp_shortlist_synced = tokens.size();
        }
        const bool partial_offload = std::any_of(weights_->moe_layers().begin(), weights_->moe_layers().end(),
            [](const auto& ml) { return ml.cfg.gpu_resident_experts < ml.cfg.num_experts; });
        AdaptiveDraft window(options.adaptive_draft.value_or(partial_offload) && use_graph &&
                             !weights_->streams_weights(), partial_offload, provider ? batch_limit - 1 : 0);
        const bool started_adaptive = window.enabled();
        DraftRouteHistory recent_routes;
        if (started_adaptive) route_counters.start(); // Also needed when the caller omitted GenerationStats.
        const char* pin_df2_env = std::getenv("FUSIONRT_DFLASH2_PIN_GRAPH");
        const bool pin_df2_env_on = pin_df2_env && pin_df2_env[0] == '1' && pin_df2_env[1] == '\0';
        const bool pin_df2_graph = options.dflash2_pin_graph.value_or(pin_df2_env_on);
        VerificationGraphAdmission admission[9]{};
        bool pending_on_device = greedy, reset_decode_position = true;
        // Draft conditioning is committed immediately. Target recurrence
        // consumes the same live replay records only before the next verify.
        int pending_fold = 0;
        const auto finish_fold = [&] {
            if (!pending_fold) return;
            auto temporary = spec_arena.scoped_rewind();
            executor_->fold_verified_recurrence(ctx, *verify, pending_fold);
            pending_fold = 0;
        };
        DraftCommit commit;
        if (provider && use_graph && ctx.aux_stream() && replay_records &&
            cfg_.qwen4exp.enabled() && !weights_->streams_weights() && !target_snapshot) {
            commit.scratch_bytes = layered_fold_workspace(*weights_, *sessions_, batch_limit);
            commit.submit = finish_fold;
        }
        bool running = max_new_tokens > 0 && emit(next_tok);
        while (running && !cancelled()) {
            const int remaining = max_new_tokens - gen_count;
            const int start = pos;
            // Reserve the bonus row before choosing a drafter. A hybrid SAM
            // window may exceed the neural draft depth, but never a forced close.
            int proposal_room = std::min(remaining, batch_limit) - 1;
            if (in_thought && options.thinking_budget > 0)
                proposal_room = std::min(proposal_room, std::max(0, options.thinking_budget - thinking_tokens - 1));
            const int sam_max = std::min(proposal_room, SamDraftGate::max_draft);
            int limit = std::min(proposal_room, (draft || native_mtp || provider) ? draft_cap :
                                                sam ? options.spec_ngram : 0);
            if (draft_sessions && limit > 0) {
                if (!draft_cutoff && start >= draft_end) {
                    draft_cutoff = draft_end;
                    draft_fallback = draft_limit;
                }
                // Never price an unreachable width or retry a failed KV lease.
                limit = draft_cutoff ? 0 : std::min(limit, draft_end - start);
            }
            if (auto_mtp_depth) limit = draft
                ? depth_controller.choose_external_depth(limit, std::max(0, start - draft_pos))
                : depth_controller.choose_depth(limit);
            input.assign(1, tokens.back());
            draft_probs.clear();
            draft_topk_vals.clear();
            draft_topk_ids.clear();
            draft_topk_k = 0;
            const float cur_draft_temp_scale = stochastic ? draft_temp.scale() : 1.0f;
            std::chrono::steady_clock::time_point proposal_start{};
            bool pending_mtp_kv_written = false;
            bool round_used_hybrid_sam = false;
            if (draft_sessions && limit > 0) {
                try {
                    draft->executor_->ensure_kv(ctx, draft_pos, start + limit);
                } catch (const KvVramExhausted&) {
                    draft_cutoff = start;
                    draft_fallback = DraftFallback::kv_capacity;
                    limit = 0;
                }
            }
            if (draft_sessions && limit > 0) {
                auto draft_start = auto_mtp_depth ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
                const int before_catchup = draft_pos;
                while (draft_pos < start && !cancelled()) draft_step(&tokens[draft_pos], false);
                if (cancelled()) break;
                if (auto_mtp_depth && draft_pos > before_catchup) {
                    // A graph launch only enqueues work. Without a completion
                    // boundary the next proposal gets charged for the replay.
                    ctx.synchronize();
                    const auto now = std::chrono::steady_clock::now();
                    depth_controller.observe_catchup(draft_pos - before_catchup,
                        std::chrono::duration<double, std::milli>(now - draft_start).count());
                    draft_start = now;
                }
                draft_sessions->save_recurrent(ctx, draft_snapshot);
                if (snapshot_tail) draft_tail.capture(ctx, draft_sessions->qwen4exp_state(), tail_data);
                if (draft_greedy) {
                    for (int i = 0; i < limit; ++i) {
                        if (cancelled()) break;
                        if (!draft_step(i == 0 ? input.data() : nullptr, true, i == 0))
                            draft->executor_->store_token_history(ctx, 1 + start + i);
                    }
                    if (cancelled()) break;
                    input.resize(1 + limit);
                    draft->executor_->download_token_history(ctx, 1 + start,
                        {input.data() + 1, static_cast<size_t>(limit)});
                } else {
                    draft_history = tokens;
                    const bool draft_gpu_topk = stochastic && !json && repeat_gpu_ok && verify_penalty_gpu_ok &&
                        options.sampling.top_k > 0 && options.sampling.top_k <= cuda_ops::kTopKMax;
                    for (int i = 0; i < limit && !cancelled(); ++i) {
                        draft->executor_->decode(ctx, *draft_request, draft_pos++, draft_graph, false, true, &input.back());
                        int32_t proposal = -1;
                        if (draft_gpu_topk) {
                            const auto intra_round = std::span<const int32_t>(input).subspan(1);
                            auto sample = draft->executor_->sample_topk_distribution_gpu(
                                ctx, options.sampling, draft_rng, nullptr, presence_mask.device_ptr(),
                                tokens, cur_draft_temp_scale, intra_round);
                            draft_moe_step->finish(false);
                            proposal = sample.token;
                            draft_probs.push_back(std::move(sample.distribution));
                            if (draft_topk_k == 0) draft_topk_k = static_cast<int>(sample.topk_vals.size());
                            if (static_cast<int>(sample.topk_vals.size()) == draft_topk_k) {
                                draft_topk_vals.insert(draft_topk_vals.end(), sample.topk_vals.begin(), sample.topk_vals.end());
                                draft_topk_ids.insert(draft_topk_ids.end(), sample.topk_ids.begin(), sample.topk_ids.end());
                            }
                        } else {
                            auto host = ctx.download(draft->executor_->logits());
                            draft_moe_step->finish(false);
                            SamplingParams eff_sp = options.sampling;
                            if (stochastic && cur_draft_temp_scale > 0.0f && cur_draft_temp_scale != 1.0f)
                                eff_sp.temperature = std::max(1e-4f, eff_sp.temperature * cur_draft_temp_scale);
                            auto q = Sampler::distribution(host.data<float>(), cfg_.vocab_size, draft_history, eff_sp);
                            proposal = stochastic ? Sampler::draw(q, draft_rng) : q.front().second;
                            if (stochastic) {
                                std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                                draft_probs.push_back(std::move(q));
                            }
                        }
                        draft_history.push_back(proposal);
                        input.push_back(proposal);
                    }
                }
                if (auto_mtp_depth && limit > 0) {
                    const double step_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - draft_start).count() / static_cast<double>(limit);
                    if (!draft_graph || draft_graph_warm) depth_controller.observe_draft(step_ms);
                    else draft_graph_warm = true;
                }
            } else if (native_mtp && (limit > 0 || (hybrid_sam && sam_max >= 4 && speculative_verifications > 0))) {
                if (hybrid_sam) proposal_start = std::chrono::steady_clock::now();
                if (hybrid_sam && sam_max >= 4 && (!auto_mtp_depth || speculative_verifications > 0)) {
                    const int sam_w = hybrid_sam->propose(tokens, sam_max, input, options.cancel,
                                                          nullptr, kHybridSamMinMatch, sam_max);
                    if (sam_w > 0) {
                        round_used_hybrid_sam = true;
                        ++hybrid_sam_rounds;
                        executor_->ensure_kv(ctx, start, start + sam_w);
                    }
                }
                if (!round_used_hybrid_sam && limit > 0) {
                    if (mtp_shortlist_synced < tokens.size()) {
                        executor_->note_mtp_shortlist_tokens(
                            *mtp, std::span<const int32_t>(tokens).subspan(mtp_shortlist_synced));
                        mtp_shortlist_synced = tokens.size();
                    }
                    executor_->ensure_kv(ctx, start, start + limit);
                    const bool mtp_stochastic = !greedy && stochastic && !json;
                    const bool use_device_chain = executor_->can_device_chain_mtp() &&
                        (!mtp_stochastic || mtp_stoch_k > 0);
                    if (use_device_chain) {
                        const auto draft_start = (auto_mtp_depth || profile_verify) ? std::chrono::steady_clock::now() :
                                                                 std::chrono::steady_clock::time_point{};
                        const float eff_p_min = (auto_mtp_depth && depth_controller.is_probing(limit))
                            ? 0.0f : options.spec_p_min;
                        auto chain = executor_->mtp_draft_chain(
                            ctx, *mtp, *verify, start, input.back(), limit, use_fused, mtp_stochastic,
                            eff_p_min, options.sampling, draft_rng, tokens, presence_mask.device_ptr(),
                            cur_draft_temp_scale);
                        mtp_stats.mtp_draft_graph_steps += chain.graph_steps;
                        if (chain.steps_executed > 0) {
                            pending_mtp_kv_written = true;
                            ++mtp_stats.mtp_reused_kv_rows;
                            mtp_stats.mtp_rewound_kv_rows += static_cast<size_t>(chain.steps_executed - 1);
                        }
                        if (chain.cutoff) ++mtp_stats.mtp_cutoffs;
                        if ((auto_mtp_depth || profile_verify) && chain.steps_executed > 0) {
                            const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - draft_start).count();
                            const double step_ms = total_ms / static_cast<double>(chain.steps_executed);
                            if (auto_mtp_depth) {
                                if (chain.graph_steps == 0 || draft_graph_warm) {
                                    depth_controller.observe_draft(step_ms);
                                } else {
                                    draft_graph_warm = true;
                                }
                            }
                            if (profile_verify) {
                                draft_calls += chain.steps_executed;
                                draft_total_ms += total_ms;
                            }
                        }
                        draft_topk_k = chain.topk_k;
                        draft_topk_vals = std::move(chain.topk_vals);
                        draft_topk_ids = std::move(chain.topk_ids);
                        for (size_t i = 0; i < chain.tokens.size(); ++i) {
                            input.push_back(chain.tokens[i]);
                            if (i < chain.distributions.size() && !chain.distributions[i].empty())
                                draft_probs.push_back(std::move(chain.distributions[i]));
                            ++mtp_stats.mtp_proposed_by_depth[i];
                        }
                    } else for (int i = 0; i < limit && !cancelled(); ++i) {
                        const auto draft_start = (auto_mtp_depth || profile_verify) ? std::chrono::steady_clock::now() :
                                                                 std::chrono::steady_clock::time_point{};
                        const bool draft_used_graph = executor_->mtp_step(ctx, *mtp, start + i, input.back(), i != 0, use_fused, *verify, mtp_stochastic);
                        if (draft_used_graph) ++mtp_stats.mtp_draft_graph_steps;
                        if (i == 0) {
                            // The pending token was seeded with the verified trunk row.
                            pending_mtp_kv_written = true;
                            ++mtp_stats.mtp_reused_kv_rows;
                        } else {
                            // Later rows used draft hidden states. Refresh them from verified seeds before reuse.
                            ++mtp_stats.mtp_rewound_kv_rows;
                        }
                        int32_t proposal = -1;
                        float confidence = 1.0f;
                        Sampler::Distribution mtp_q;
                        if (mtp_stochastic) {
                            const std::span<const int32_t> intra_round(input.data() + 1, static_cast<size_t>(i));
                            auto sample = executor_->read_mtp_stochastic(ctx, *mtp, options.sampling, draft_rng, tokens,
                                                                         presence_mask.device_ptr(), intra_round);
                            proposal = sample.token;
                            confidence = sample.confidence;
                            mtp_q = std::move(sample.distribution);
                        } else {
                            std::tie(proposal, confidence) = executor_->read_mtp(ctx, *mtp);
                        }
                        if (auto_mtp_depth || profile_verify) {
                            const double draft_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - draft_start).count();
                            if (auto_mtp_depth) {
                                if (!draft_used_graph || draft_graph_warm) depth_controller.observe_draft(draft_ms);
                                else draft_graph_warm = true;
                            }
                            if (profile_verify) {
                                ++draft_calls;
                                draft_total_ms += draft_ms;
                            }
                        }
                        if (confidence < options.spec_p_min) {
                            ++mtp_stats.mtp_cutoffs;
                            break;
                        }
                        input.push_back(proposal);
                        if (!mtp_q.empty()) draft_probs.push_back(std::move(mtp_q));
                        ++mtp_stats.mtp_proposed_by_depth[i];
                    }
                }
            } else if (provider && limit > 0) {
                if (profile_verify || spec_prof || window.enabled() || hybrid_sam) proposal_start = std::chrono::steady_clock::now();
                if (hybrid_sam && limit >= SamDraftGate::max_draft) {
                    const int sam_w = hybrid_sam->propose(tokens, SamDraftGate::max_draft, input, options.cancel,
                                                          nullptr, kHybridSamMinMatch, SamDraftGate::max_draft);
                    if (sam_w > 0) {
                        round_used_hybrid_sam = true;
                        ++hybrid_sam_rounds;
                    }
                }
                if (!round_used_hybrid_sam) {
                    const float df_temp = stochastic
                        ? std::max(1e-4f, options.sampling.temperature * cur_draft_temp_scale)
                        : options.sampling.temperature;
                    std::span<const int32_t> df_repeat;
                    if (stochastic && options.sampling.repeat_penalty > 1.0f && options.sampling.repeat_last_n > 0 && !tokens.empty()) {
                        const size_t n_rep = std::min({tokens.size(), static_cast<size_t>(options.sampling.repeat_last_n),
                                                       static_cast<size_t>(cuda_ops::kTopKMaxRepeatWindow)});
                        df_repeat = std::span<const int32_t>(tokens).last(n_rep);
                    }
                    auto path = provider->propose(ctx, input.front(), start, limit, df_temp,
                                                  draft_rng, pending_fold ? &commit : nullptr,
                                                  options.sampling.top_k, options.sampling.top_p,
                                                  options.sampling.min_p, options.sampling.presence_penalty,
                                                  presence_mask.device_ptr(),
                                                  options.sampling.repeat_penalty, df_repeat,
                                                  phases && ctx.spec_profile.draft_capture_calls ? &*phases : nullptr);
                    path.resize(window.proposals(path, recent_routes.last_hit_rate(), stochastic));
                    draft_confs.clear();
                    for (auto& token : path) {
                        input.push_back(token.id);
                        if (window.enabled()) draft_confs.push_back(token.confidence);
                        if (stochastic) {
                            draft_probs.push_back(std::move(token.probabilities));
                            if (!token.topk_vals.empty() && token.topk_vals.size() == token.topk_ids.size()) {
                                if (draft_topk_k == 0) draft_topk_k = static_cast<int>(token.topk_vals.size());
                                if (static_cast<int>(token.topk_vals.size()) == draft_topk_k) {
                                    draft_topk_vals.insert(draft_topk_vals.end(), token.topk_vals.begin(), token.topk_vals.end());
                                    draft_topk_ids.insert(draft_topk_ids.end(), token.topk_ids.begin(), token.topk_ids.end());
                                }
                            }
                        }
                    }
                    if (profile_verify || spec_prof) {
                        const double dms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - proposal_start).count();
                        if (profile_verify) {
                            ++draft_calls;
                            draft_total_ms += dms;
                        }
                        if (spec_prof) {
                            if (ctx.spec_profile.draft_calls == 0 && ctx.spec_profile.draft_capture_calls == 0) {
                                ++ctx.spec_profile.draft_capture_calls;
                            } else {
                                ++ctx.spec_profile.draft_calls;
                                ctx.spec_profile.draft_ms += dms;
                            }
                        }
                    }
                }
            } else if (sam) {
                sam->propose(tokens, limit, input, options.cancel);
            }
            finish_fold();  // Anchor-only step, eager draft or insufficient private scratch.
            if (cancelled()) break;
            const int proposed = static_cast<int>(input.size()) - 1;
            if (proposed == 0 && !native_mtp && !provider) {
                const auto ar_start = (sam || auto_mtp_depth) ? SamDraftRuntime::Clock::now() : SamDraftRuntime::Clock::time_point{};
                if (!pending_on_device) {
                    executor_->set_token(ctx, input.data());
                }
                if (sam && device_ar) {
                    // Keep the target's GPU-only decode between SAM checks; do not
                    // replace its batched D2H with one synchronization per token.
                    const int steps = std::min(remaining, 8);
                    for (int i = 0; i < steps; ++i) {
                        decode(reset_decode_position);
                        reset_decode_position = false;
                        if (!wrote_history) executor_->store_token_history(ctx, pos);
                    }
                    std::array<int32_t, 8> ids{};
                    const auto produced = std::span(ids).first(steps);
                    executor_->download_token_history(ctx, start + 1, produced, true);
                    if (std::find(produced.begin(), produced.end(), -1) != produced.end())
                        throw std::runtime_error("Sampling found no selectable logits");
                    sam->observe_ar(ar_start, steps);
                    for (auto id : produced) running = emit(id);
                    pending_on_device = true;
                    continue;
                }
                decode(reset_decode_position);
                reset_decode_position = false;
                if (should_force_think_close()) {
                    target_step.finish(true);
                    pending_on_device = false;
                    next_tok = options.think_close_id;
                } else {
                    pending_on_device = greedy;
                    if (greedy) next_tok = executor_->download_argmax(ctx);
                    else if (sam && gpu_topk)
                        next_tok = executor_->sample_topk_gpu(ctx, options.sampling, rng, nullptr, presence_mask.device_ptr(), tokens);
                    else {
                        auto host = ctx.download(executor_->logits());
                        weights_->finish_moe_async_step(ctx, false);
                        next_tok = sample_cpu(host.data<float>(), remaining);
                    }
                }
                if (sam && !should_force_think_close()) sam->observe_ar(ar_start);
                if (auto_mtp_depth && !should_force_think_close())
                    depth_controller.observe_verify(1, std::chrono::duration<double, std::milli>(
                        SamDraftRuntime::Clock::now() - ar_start).count());
                running = emit(next_tok);
                continue;
            }

            spec_proposed += proposed;
            ++speculative_verifications;
            if (proposed > 0 && target_snapshot) sessions_->save_recurrent(ctx, target_snapshot);
            const auto verify_start = time_verify || sam ? std::chrono::steady_clock::now() :
                                                   std::chrono::steady_clock::time_point{};
            if ((sam || external_replay) && !verify) {
                // Replay records are overwritten on every verify, so leave their
                // addresses available to ordinary decode between verify rounds.
                // This preserves the AR graph's scratch layout after rejection.
                const auto offset = spec_arena.used();
                auto reserve = spec_arena.scoped_rewind();
                verify = executor_->begin_verify(ctx, false, use_graph, batch_limit, rope_offset, kv_end, true);
                sam_replay_bytes = spec_arena.used() - offset;
            }
            auto round_scratch = spec_arena.scoped_rewind();
            if (sam_replay_bytes) spec_arena.alloc(sam_replay_bytes, 1);
            const bool retain_rows = (sam || external_replay) && reuse;
            const auto retained_rows = (retain_rows || json_gpu_topk)
                ? executor_->allocate_verify_logits(ctx, proposed + 1) : Tensor{};
            const int width = proposed + 1;
            const bool layered_verify = (provider || native_mtp || sam) && use_graph &&
                                        executor_->supports_split_cuda_graph() &&
                                        (provider ? ((AdaptiveDraft::bucket(width) && (window.enabled() || width == 8)) ||
                                                     (pin_df2_graph && width >= 2 && width <= 8))
                                                  : (width >= 2 && width <= 8));
            const int page = start / kKvPageTokens;
            // KV growth changes the memory budget. After a refusal, probe at
            // most once per new page and only while this width is still denied.
            // Actual capture still checks the full margin including pending KV.
            if (layered_verify && admission[width].prepare(page, [&] {
                    const auto pending_kv = sessions_->pending_graph_kv_bytes(start, kv_end);
                    return layered_verification_deferred(*sessions_, width) &&
                           sample_cuda_memory(ctx).has_graph_headroom(ctx.device_profile().elastic_vram, pending_kv);
                })) {
                prepare_layered_verification(ctx, *sessions_, width, start, kv_end);
            }
            const int json_needed = options.sampling.temperature <= 0.0f ? 1 : std::min(cfg_.vocab_size, options.sampling.top_k);
            const int verify_k = gpu_topk ? (stochastic ? std::min(cfg_.vocab_size, options.sampling.top_k) : 1)
                : (json_gpu_topk ? std::min({cfg_.vocab_size, cuda_ops::kTopKMax, std::max(64, json_needed * 2)}) : 0);
            const CudaExecutor::VerifyTopK verify_topk_req{
                verify_k, options.sampling.presence_penalty, presence_mask.device_ptr(),
                &verify_topk_vals, &verify_topk_ids,
                options.sampling.repeat_penalty, options.sampling.repeat_last_n, tokens};
            bool verify_freshly_captured = false;
            const auto spec_verify_t0 = spec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const bool verify_used_graph = executor_->verify_cuda(ctx, input, start, use_fused, rows, row_ids, greedy,
                            reuse && !native_mtp && target_snapshot,
                             verify.get(), retained_rows.data ? &retained_rows : nullptr, provider, window.enabled(),
                             (gpu_topk || json_gpu_topk) ? &verify_topk_req : nullptr, &verify_freshly_captured,
                             pin_df2_graph);
            if (spec_prof && width >= 1 && width <= 9) {
                const double spec_verify_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - spec_verify_t0).count();
                auto& wp = ctx.spec_profile.widths[static_cast<size_t>(width)];
                if (verify_freshly_captured) {
                    ++wp.capture_calls;
                } else {
                    ++wp.calls;
                    if (verify_used_graph) ++wp.graph_calls;
                    wp.verify_ms += spec_verify_ms;
                }
            }
            // Keep adapting even when image-relative verification falls back to eager.
            const bool eager_positions = !verify_used_graph && provider && rope_offset != 0;
            if (window.enabled()) {
                const auto& hits = route_counters.counters;
                recent_routes.observe(hits.total, hits.vram);
            }
            if (!round_used_hybrid_sam && window.enabled() && (verify_used_graph || eager_positions) &&
                proposal_start != std::chrono::steady_clock::time_point{}) {
                window.observe_window(width, std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - proposal_start).count(), recent_routes.last_hit_rate().value_or(-1.f));
            }
            // Losing one graph to temporary pressure does not make the other
            // widths unusable, nor does it make longer guesses cheaper.
            if (!verify_used_graph && !eager_positions) {
                if (layered_verify && width >= 1 && width <= 8 &&
                    layered_verification_deferred(*sessions_, width)) {
                    admission[width].denied(page);
                } else if (window.enabled() && AdaptiveDraft::bucket(width)) {
                    window.fallback();
                }
            }
            record_graph_step(width, verify_used_graph, layered_verify || (use_graph && width >= 2));
            if (verify_used_graph) {
                used_cuda_graph = true;
                if (native_mtp || provider) ++mtp_stats.mtp_verify_graph_steps;
                else if (sam) ++sam_verify_graph_steps;
            }
            if (time_verify) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - verify_start).count();
                if (auto_mtp_depth) {
                    if (!verify_used_graph || !verify_freshly_captured) {
                        depth_controller.observe_verify(proposed + 1, ms);
                    } else {
                        depth_controller.retry_probe(proposed);
                    }
                }
                if (profile_verify) {
                    ++verify_calls[proposed + 1];
                    verify_ms[proposed + 1] += ms;
                }
            }
            pending_on_device = false;
            reset_decode_position = true;
            int accepted_count = 0, checked_count = 0;
            const bool use_block_verify = !greedy && stochastic && !json &&
                static_cast<int>(draft_probs.size()) == proposed && proposed > 0;
            if (use_block_verify && !cancelled()) {
                const auto proposals = std::span<const int32_t>(input).subspan(1, static_cast<size_t>(proposed));
                const int forced_bonus = in_thought && options.thinking_budget > 0 &&
                                         thinking_tokens + proposed >= options.thinking_budget ? options.think_close_id : -1;
                std::vector<Sampler::Distribution> target_dists;
                if (gpu_topk) {
                    target_dists.reserve(proposals.size() + 1);
                    for (int i = 0; i <= proposed; ++i) {
                        if (i == proposed && forced_bonus >= 0) {
                            target_dists.push_back({{1.0, forced_bonus}});
                        } else {
                            const auto offset = static_cast<size_t>(i) * verify_k;
                            const auto scores = std::span<const float>(verify_topk_vals).subspan(offset, verify_k);
                            const auto cand_ids = std::span<const int32_t>(verify_topk_ids).subspan(offset, verify_k);
                            target_dists.push_back(Sampler::distribution_topk(scores, cand_ids, options.sampling));
                        }
                    }
                } else {
                    target_dists = verification_distributions(ctx.cpu_workers(), rows, cfg_.vocab_size, tokens,
                                                              proposals, options.sampling, forced_bonus);
                }
                const auto bv = verify_block_sample(target_dists, draft_probs, proposals, rng);
                // Update counterfactual draft temperature adapter and compute Rao-Blackwellized
                // control-variate acceptance rates on verified positions (1-round lag -> unbiased).
                const int verified_positions = std::min(proposed, bv.accepted + 1);
                std::array<double, MtpDepthController::max_depth> realized_ov{};
                for (int i = 0; i < verified_positions; ++i) {
                    std::span<const float> dscores;
                    std::span<const int32_t> dids;
                    if (draft_topk_k > 0) {
                        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(draft_topk_k);
                        if (off + static_cast<size_t>(draft_topk_k) <= draft_topk_vals.size() &&
                            off + static_cast<size_t>(draft_topk_k) <= draft_topk_ids.size()) {
                            dscores = std::span<const float>(draft_topk_vals).subspan(off, static_cast<size_t>(draft_topk_k));
                            dids = std::span<const int32_t>(draft_topk_ids).subspan(off, static_cast<size_t>(draft_topk_k));
                        }
                    }
                    const double ov = draft_temp.observe(target_dists[static_cast<size_t>(i)],
                                                         draft_probs[static_cast<size_t>(i)],
                                                         options.sampling, dscores, dids);
                    if (i < MtpDepthController::max_depth) realized_ov[static_cast<size_t>(i)] = ov;
                    const double bin = i < bv.accepted ? 1.0 : 0.0;
                    const double diff = bin - ov;
                    block_rescue_bias = block_rescue_init ? std::lerp(block_rescue_bias, diff, 0.08) : diff;
                    block_rescue_init = true;
                }
                for (int i = 0; i < bv.accepted; ++i) {
                    if (cancelled()) break;
                    const int32_t tok = input[static_cast<size_t>(i) + 1];
                    ++spec_accepted;
                    ++accepted_count;
                    ++checked_count;
                    if (native_mtp) {
                        ++mtp_stats.mtp_checked_by_depth[i];
                        ++mtp_stats.mtp_accepted_by_depth[i];
                    }
                    if (auto_mtp_depth && i < MtpDepthController::max_depth) {
                        const double cv = std::clamp(realized_ov[static_cast<size_t>(i)] + block_rescue_bias, 0.0, 1.0);
                        depth_controller.observe_acceptance(i + 1, cv);
                    }
                    running = emit(tok);
                    if (!running) break;
                }
                if (running && !cancelled()) {
                    if (bv.accepted < proposed) {
                        ++checked_count;
                        if (native_mtp) ++mtp_stats.mtp_checked_by_depth[bv.accepted];
                        if (auto_mtp_depth && bv.accepted < MtpDepthController::max_depth) {
                            const double cv = std::clamp(
                                realized_ov[static_cast<size_t>(bv.accepted)] + block_rescue_bias, 0.0, 1.0);
                            depth_controller.observe_acceptance(bv.accepted + 1, cv);
                        }
                    }
                    next_tok = bv.next_token;
                    if (next_tok < 0 || next_tok >= cfg_.vocab_size)
                        throw std::runtime_error("Block verification produced an invalid token ID");
                    running = emit(next_tok);
                }
            } else for (int i = 0; i <= proposed; ++i) {
                if (cancelled()) break;
                const bool bonus = i == proposed;
                if (bonus && should_force_think_close()) {
                    next_tok = options.think_close_id;
                } else if (greedy) {
                    next_tok = row_ids[i];
                } else if (unconstrained_topk()) {
                    if (!stochastic) {
                        next_tok = verify_topk_ids[static_cast<size_t>(i) * verify_k];
                    } else {
                        const auto scores = std::span<const float>(verify_topk_vals).subspan(
                            static_cast<size_t>(i) * static_cast<size_t>(verify_k), static_cast<size_t>(verify_k));
                        const auto cand_ids = std::span<const int32_t>(verify_topk_ids).subspan(
                            static_cast<size_t>(i) * static_cast<size_t>(verify_k), static_cast<size_t>(verify_k));
                        if (bonus) {
                            next_tok = Sampler::sample_topk(scores, cand_ids, options.sampling, rng);
                        } else {
                            const auto p = Sampler::distribution_topk(scores, cand_ids, options.sampling);
                            const auto proposal = input[i + 1];
                            next_tok = (i < static_cast<int>(draft_probs.size())) ? verify_sample(p, draft_probs[i], proposal, rng) :
                                               verify_sample(p, {{1.0, proposal}}, proposal, rng);
                        }
                    }
                } else if (json_gpu_topk && !in_thought) {
                    const auto scores = std::span<const float>(verify_topk_vals).subspan(
                        static_cast<size_t>(i) * static_cast<size_t>(verify_k), static_cast<size_t>(verify_k));
                    const auto cand_ids = std::span<const int32_t>(verify_topk_ids).subspan(
                        static_cast<size_t>(i) * static_cast<size_t>(verify_k), static_cast<size_t>(verify_k));
                    std::vector<float> valid_scores;
                    std::vector<int32_t> valid_ids;
                    if (json->filter_topk(scores, cand_ids, grammar, max_new_tokens - gen_count, json_needed,
                                          valid_scores, valid_ids)) {
                        if (!stochastic) {
                            next_tok = valid_ids.front();
                        } else if (bonus) {
                            next_tok = Sampler::sample_topk(valid_scores, valid_ids, options.sampling, rng);
                        } else {
                            const auto p = Sampler::distribution_topk(valid_scores, valid_ids, options.sampling);
                            const auto proposal = input[i + 1];
                            next_tok = (i < static_cast<int>(draft_probs.size()))
                                ? verify_sample(p, draft_probs[i], proposal, rng)
                                : verify_sample(p, {{1.0, proposal}}, proposal, rng);
                        }
                    } else {
                        HostTensor host_row = ctx.download(retained_rows.slice_dim0(i, 1));
                        auto* row = host_row.data<float>();
                        if (!stochastic || bonus) {
                            next_tok = sample_cpu(row, max_new_tokens - gen_count);
                        } else {
                            json->mask({row, static_cast<size_t>(cfg_.vocab_size)}, grammar, max_new_tokens - gen_count);
                            const auto p = Sampler::distribution(row, cfg_.vocab_size, tokens, options.sampling);
                            const auto proposal = input[i + 1];
                            next_tok = (i < static_cast<int>(draft_probs.size()))
                                ? verify_sample(p, draft_probs[i], proposal, rng)
                                : verify_sample(p, {{1.0, proposal}}, proposal, rng);
                        }
                    }
                } else {
                    auto* row = rows.data() + static_cast<size_t>(i) * cfg_.vocab_size;
                    if (!stochastic || bonus) next_tok = sample_cpu(row, max_new_tokens - gen_count);
                    else {
                        if (json && !in_thought) json->mask({row, static_cast<size_t>(cfg_.vocab_size)}, grammar, max_new_tokens - gen_count);
                        const auto p = Sampler::distribution(row, cfg_.vocab_size, tokens, options.sampling);
                        const auto proposal = input[i + 1];
                        next_tok = (i < static_cast<int>(draft_probs.size())) ? verify_sample(p, draft_probs[i], proposal, rng) :
                                           verify_sample(p, {{1.0, proposal}}, proposal, rng);
                    }
                }
                if (next_tok < 0 || next_tok >= cfg_.vocab_size)
                    throw std::runtime_error("Sampling found no selectable logits for the consumed verification row");
                const bool accepted = !bonus && next_tok == input[i + 1];
                spec_accepted += accepted;
                accepted_count += accepted;
                checked_count += !bonus;
                if (!round_used_hybrid_sam && !bonus) {
                    if (native_mtp) {
                        ++mtp_stats.mtp_checked_by_depth[i];
                        mtp_stats.mtp_accepted_by_depth[i] += accepted;
                    }
                    if (auto_mtp_depth && i < MtpDepthController::max_depth)
                        depth_controller.observe_acceptance(i + 1, accepted ? 1.0 : 0.0);
                }
                running = emit(next_tok);
                if (!accepted || !running) break;
            }
            if (!round_used_hybrid_sam && window.enabled()) window.observe_round(draft_confs, accepted_count);
            if (spec_prof && !verify_freshly_captured && width >= 1 && width <= 9) {
                auto& wp = ctx.spec_profile.widths[static_cast<size_t>(width)];
                wp.accepted += accepted_count;
                wp.tokens_emitted += 1 + accepted_count;
            }
            // The last emitted token is pending. Only earlier tokens belong to the live KV/SSM prefix.
            const int kept = start_pos + static_cast<int>(tokens.size()) - 1;
            if (retain_rows && retained_rows.data) executor_->retain_verified_logits(ctx, retained_rows, kept - start);
            if ((replay_records || sam || external_replay) && proposed > 0) {
                if (commit.submit && running && kept > start && !cancelled())
                    pending_fold = kept - start;
                else
                    executor_->fold_verified_recurrence(ctx, *verify, kept - start);
            }
            if (cancelled()) break;
            pos = start + proposed + 1;
            if (kept < pos) {
                const auto rewind_start = auto_mtp_depth ? std::chrono::steady_clock::now() :
                                                          std::chrono::steady_clock::time_point{};
                sessions_->truncate(kept);
                if (target_snapshot) {
                    sessions_->restore_recurrent(ctx, target_snapshot);
                    executor_->execute_prefill_chunks(ctx, input.data(), kept - start, start,
                        use_fused, nullptr, nullptr, reuse, false, {}, nullptr, nullptr, false, 0, nullptr, rope_offset);
                }
                // An external draft consumes at most the proposed rows (no
                // bonus). If it overshot, both rewinds belong to this rejection.
                const bool rewind_draft = draft_sessions && draft_pos > kept;
                if (rewind_draft) {
                    draft_sessions->truncate(kept);
                    if (draft_snapshot || snapshot_tail) {
                        draft_sessions->restore_recurrent(ctx, draft_snapshot);
                        if (snapshot_tail) draft_tail.restore(ctx, draft_sessions->qwen4exp_state(), tail_data);
                        draft_pos = start;
                        while (draft_pos < kept && !cancelled()) draft_step(&tokens[draft_pos], false);
                    } else draft_pos = kept;
                }
                if (auto_mtp_depth && !cancelled()) {
                    if (target_snapshot || (rewind_draft && (draft_snapshot || snapshot_tail))) ctx.synchronize();
                    depth_controller.observe_rewind(kept - start, std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - rewind_start).count());
                }
                pos = kept;
            }
            if (native_mtp) {
                executor_->commit_mtp_rows(ctx, *verify, std::span(input).first(pos - start),
                                          start, pending_mtp_kv_written, use_fused);
            }
            // A reusable target saves the final verified prefix even after EOS or a
            // length stop. Keep the draft at the same frontier for the next turn.
            if (provider && (running || reuse) && kept > start) {
                provider->commit(ctx, start, kept - start,
                                 std::span<const int32_t>(input).first(static_cast<size_t>(kept - start)));
            }
            if (sam) {
                sam->observe_verify(verify_start, accepted_count, checked_count);
            } else if (hybrid_sam && proposal_start != std::chrono::steady_clock::time_point{}) {
                if (round_used_hybrid_sam) {
                    hybrid_sam->observe_verify(proposal_start, accepted_count, checked_count);
                } else {
                    const double round_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - proposal_start).count();
                    hybrid_sam->observe_baseline(round_ms / std::max(1, 1 + accepted_count), 1 + accepted_count);
                }
            }
        }
        finish_fold();  // Cancellation between windows.
        ctx.synchronize();
        target_step.finish(false);
        if (draft_moe_step) draft_moe_step->finish(false);
        if (profile_verify) {
            const char* tag = provider ? "DFlash 2" : "MTP";
            if (draft_calls) std::clog << tag << " draft calls=" << draft_calls
                << " mean_ms=" << draft_total_ms / draft_calls
                << (stochastic && draft_temp.observations() > 0
                    ? (" draft_temp_scale=" + std::to_string(draft_temp.scale()) +
                       " overlap=" + std::to_string(draft_temp.expected_overlap()))
                    : std::string())
                << '\n';
            for (size_t m = 1; m < verify_calls.size(); ++m) {
                if (verify_calls[m]) std::clog << tag << " verify M=" << m << " calls=" << verify_calls[m]
                    << " mean_ms=" << verify_ms[m] / verify_calls[m] << '\n';
            }
            if (provider || native_mtp) std::clog << tag << " rounds=" << speculative_verifications
                << " graph_rounds=" << mtp_stats.mtp_verify_graph_steps
                << " hybrid_sam_rounds=" << hybrid_sam_rounds
                << " adaptive=" << started_adaptive << " fallback=" << (started_adaptive && !window.enabled()) << '\n';
        }
    }
    target_step.finish(true);
    if (spec_prof) {
        weights_->finish_moe_async_step(ctx, true);
        const auto& sp = ctx.spec_profile;
        char buf[512];
        const double draft_steady_ms = sp.draft_calls > 0 ? sp.draft_ms / static_cast<double>(sp.draft_calls) : 0.0;
        std::snprintf(buf, sizeof(buf),
                      "[SPEC_PROFILE] draft calls=%d steady_ms=%.3f capture_calls=%d\n",
                      sp.draft_calls, draft_steady_ms, sp.draft_capture_calls);
        std::clog << buf;
        if (phases && sp.draft_calls) {
            const auto& p = *phases;
            std::snprintf(buf, sizeof(buf),
                          "[SPEC_PROFILE] draft_phases anchors=%d graphs=%d folds=%d anchor_host_ms=%.3f "
                          "graph_host_ms=%.3f sync_host_ms=%.3f graph_stream_ms=%.3f fold_stream_ms=%.3f\n",
                          p.anchors, p.graphs, p.folds, p.anchor_host_ms, p.graph_host_ms,
                          p.sync_host_ms, p.graph_stream_ms, p.fold_stream_ms);
            std::clog << buf;
        }
        for (int i = 0; i < sp.num_pools; ++i) {
            const auto& p = sp.pools[static_cast<size_t>(i)];
            const double unit_kib = static_cast<double>(p.slot_weight_bytes) / 1024.0;
            const double vram_pct = p.total_routes > 0 ? 100.0 * static_cast<double>(p.vram_routes) / static_cast<double>(p.total_routes) : 0.0;
            const double cpu_pct = p.total_routes > 0 ? 100.0 * static_cast<double>(p.cpu_routes) / static_cast<double>(p.total_routes) : 0.0;
            const double dedup_hot = p.unique_hot > 0 ? static_cast<double>(p.vram_routes) / static_cast<double>(p.unique_hot) : 0.0;
            const double dedup_cold = p.unique_cold > 0 ? static_cast<double>(p.cpu_routes) / static_cast<double>(p.unique_cold) : 0.0;
            const double cold_l2_pct = p.unique_cold > 0 ? 100.0 * static_cast<double>(p.unique_cold_l2) / static_cast<double>(p.unique_cold) : 0.0;
            const double cold_mmap_pct = p.unique_cold > 0 ? 100.0 * static_cast<double>(p.unique_cold_mmap) / static_cast<double>(p.unique_cold) : 0.0;
            const double wait_ms = static_cast<double>(p.wait_ns) / 1e6;
            const double cpu_uniq_mib = static_cast<double>(p.cpu_unique_bytes) / (1024.0 * 1024.0);
            const double swap_h2d_mib = static_cast<double>(p.swap_h2d_bytes) / (1024.0 * 1024.0);
            std::snprintf(buf, sizeof(buf),
                          "[SPEC_PROFILE] pool=%d dtype=%s layers=%d l1=%d l2=%d unit_kib=%.1f routes=%lld "
                          "vram=%.2f%% cpu=%.2f%% uniq_hot=%lld uniq_cold=%lld dedup_hot=%.2f dedup_cold=%.2f "
                          "cold_l2=%.2f%% cold_mmap=%.2f%% wait_ms=%.3f cpu_uniq_mib=%.2f swap_h2d_mib=%.2f\n",
                          i, dtype_name(p.dtype_gate), p.num_layers, p.l1_slots, p.pinned_l2_slots, unit_kib,
                          static_cast<long long>(p.total_routes), vram_pct, cpu_pct,
                          static_cast<long long>(p.unique_hot), static_cast<long long>(p.unique_cold),
                          dedup_hot, dedup_cold, cold_l2_pct, cold_mmap_pct,
                          wait_ms, cpu_uniq_mib, swap_h2d_mib);
            std::clog << buf;
        }
        for (size_t m = 1; m < sp.widths.size(); ++m) {
            const auto& w = sp.widths[m];
            if (w.calls == 0 && w.capture_calls == 0 && w.total_routes == 0) continue;
            const int tot_steps = w.calls + w.capture_calls;
            const double mean_ms = w.calls > 0 ? w.verify_ms / static_cast<double>(w.calls) : 0.0;
            const double wait_ms_step = tot_steps > 0 ? (static_cast<double>(w.wait_ns) / 1e6) / static_cast<double>(tot_steps) : 0.0;
            const double mean_tok = w.calls > 0 ? static_cast<double>(w.tokens_emitted) / static_cast<double>(w.calls) : 0.0;
            const double ms_per_tok = w.tokens_emitted > 0 ? w.verify_ms / static_cast<double>(w.tokens_emitted) : 0.0;
            const double vram_pct = w.total_routes > 0 ? 100.0 * static_cast<double>(w.vram_routes) / static_cast<double>(w.total_routes) : 0.0;
            const double u_hot_step = tot_steps > 0 ? static_cast<double>(w.unique_hot) / static_cast<double>(tot_steps) : 0.0;
            const double u_cold_step = tot_steps > 0 ? static_cast<double>(w.unique_cold) / static_cast<double>(tot_steps) : 0.0;
            const double u_mmap_step = tot_steps > 0 ? static_cast<double>(w.unique_cold_mmap) / static_cast<double>(tot_steps) : 0.0;
            const double cpu_mib_step = tot_steps > 0 ? (static_cast<double>(w.cpu_unique_bytes) / (1024.0 * 1024.0)) / static_cast<double>(tot_steps) : 0.0;
            std::snprintf(buf, sizeof(buf),
                          "[SPEC_PROFILE] width M=%zu calls=%d cap=%d graph=%d mean_ms=%.3f wait_ms_per_step=%.3f "
                          "mean_tok=%.2f ms_per_tok=%.3f vram=%.2f%% u_hot_per_step=%.1f u_cold_per_step=%.1f "
                          "u_mmap_per_step=%.1f cpu_mib_per_step=%.2f\n",
                          m, w.calls, w.capture_calls, w.graph_calls, mean_ms, wait_ms_step,
                          mean_tok, ms_per_tok, vram_pct, u_hot_step, u_cold_step, u_mmap_step, cpu_mib_step);
            std::clog << buf;
        }
    }
    if (!cancelled()) {
        // The most recently sampled token has not been forwarded into KV/SSM state.
        if (reuse) {
            if (pos > prompt_len) {
                // After speculative rollback, the last verify logit can belong to a discarded row.
                executor_->save_decode_checkpoint(ctx, pos,
                    (native_mtp || provider) && speculative ? nullptr : &executor_->logits());
            }
            sessions_->retain_tokens({tokens.data(), static_cast<size_t>(pos)}, use_fused, images);
            if (history.draft) {
                const int kept = std::min(draft_pos, pos);
                if (kept > prompt_len) draft->executor_->save_prefix_checkpoint(ctx, kept, nullptr);
                history.draft->retain_tokens(std::span(tokens).first(kept), use_fused);
            }
        }
        history.saved = true;
    } else if (reuse) {
        history.preserve_on_cancel = true;
    }
    if (options.op_trace && options.op_trace->ops.empty()) *options.op_trace = std::move(prefill_profile);
    auto td1 = std::chrono::high_resolution_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    if (route_trace) route_trace->finish(start_pos + prompt_len, pos);

    if (stats) {
        stats->prompt_tokens = static_cast<int>(prompt_ids.size());
        stats->prefix_reuse = prefix_reuse;
        stats->generated_tokens = gen_count;
        stats->prefilled_tokens = prefilled;
        stats->spec_proposed = spec_proposed;
        stats->speculative_verifications = speculative_verifications;
        stats->spec_accepted = spec_accepted;
        stats->sam_verify_graph_steps = sam_verify_graph_steps;
        stats->mtp_proposed_by_depth = mtp_stats.mtp_proposed_by_depth;
        stats->mtp_accepted_by_depth = mtp_stats.mtp_accepted_by_depth;
        stats->mtp_checked_by_depth = mtp_stats.mtp_checked_by_depth;
        stats->mtp_cutoffs = mtp_stats.mtp_cutoffs;
        stats->mtp_draft_graph_steps = mtp_stats.mtp_draft_graph_steps;
        stats->mtp_verify_graph_steps = mtp_stats.mtp_verify_graph_steps;
        stats->mtp_reused_kv_rows = mtp_stats.mtp_reused_kv_rows;
        stats->mtp_rewound_kv_rows = mtp_stats.mtp_rewound_kv_rows;
        stats->mtp_prefill_kv_rows = mtp_prefilled;
        stats->draft_cached_tokens = draft_cached;
        stats->draft_prefilled_tokens = draft_prefilled;
        stats->draft_prefill_ms = draft_prefill_ms;
        stats->draft_cutoff_position = draft_cutoff;
        stats->draft_fallback = draft_fallback;
        stats->used_cuda_graph = used_cuda_graph;
        stats->graph_by_width = graph_by_width;
        int eager_fallback_steps = 0;
        for (int w = 1; w <= 8; ++w) {
            eager_fallback_steps += graph_by_width[static_cast<size_t>(w)].eager_steps;
        }
        stats->cuda_graph_eager_fallback_steps = eager_fallback_steps;
        stats->cuda_graph_partial_fallback = use_graph && eager_fallback_steps > 0;
        if (stats->cuda_graph_partial_fallback) {
            if (!cuda_graph_fallback_reason.empty()) {
                stats->cuda_graph_fallback_reason = cuda_graph_fallback_reason;
            } else if (rope_offset != 0) {
                stats->cuda_graph_fallback_reason = "eager_positions";
            }
        }
        stats->transition_profile = TransitionProfiler::instance().snapshot();
        stats->cancelled = cancelled();
        stats->json_complete = json && grammar.complete();
        stats->finish_speculation(speculative, sam_enabled);
        stats->prefix_prepare_ms = prefix_prepare_ms;
        stats->prefill_ms = prefill_ms;
        stats->decode_ms = gen_count > 1 ? decode_ms : 0.0;
        stats->prefill_tok_per_s = (prefill_ms > 0.0) ? (static_cast<double>(prefilled) * 1000.0 / prefill_ms) : 0.0;
        stats->decode_tok_per_s = (stats->decode_ms > 0.0 && gen_count > 1) ? (static_cast<double>(gen_count - 1) * 1000.0 / stats->decode_ms) : 0.0;
        weights_->finish_moe_async_step(ctx, true);
        stats->total_expert_routes = route_counters.counters.total;
        stats->vram_hit_routes = route_counters.counters.vram;
        stats->pcie_hit_routes = route_counters.counters.pcie;
        stats->cpu_fallback_routes = route_counters.counters.cpu;
        stats->decode_windows = static_cast<int>(route_counters.counters.decode_windows);
        stats->mtp_drafted = spec_proposed;
        stats->mtp_accepted = spec_accepted;
    }
    return tokens;
}

std::vector<GenerationStats> FusionModel::bench_model_cuda(CudaContext& ctx, int pp, int tg, int reps, bool use_graph,
                                                           OpTrace* trace, int decode_prefix) {
    const std::lock_guard lock(cuda_mutex_);
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    if (decode_prefix < 0 || tg < 0 || decode_prefix > cfg_.dense.max_seq_len - tg) {
        throw std::invalid_argument("Decode benchmark exceeds model context");
    }
    using Clock = std::chrono::steady_clock;
    auto scratch = ctx.scratch_arena().scoped_rewind();
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> token_id(0, cfg_.vocab_size - 1);
    std::vector<int32_t> prompt(pp), steps(tg), prefix(decode_prefix);
    std::generate(prompt.begin(), prompt.end(), [&] { return token_id(rng); });
    std::generate(steps.begin(), steps.end(), [&] { return token_id(rng); });
    std::generate(prefix.begin(), prefix.end(), [&] { return token_id(rng); });
    std::vector<GenerationStats> results(reps);

    auto bench = executor_->begin_bench(ctx, pp);
    auto* host_args = executor_->bench_args(*bench);
    const bool split_graph = use_graph && executor_->supports_split_cuda_graph();
    const bool graph_prefix = use_graph && !executor_->can_use_cuda_graph() &&
        executor_->has_graph_prefix(true) && !prof_acc().enabled && !ctx.moe_route_trace;
    use_graph = use_graph && executor_->can_use_cuda_graph();
    bool prefix_replayed = false;
    const auto capture = [&](int position, bool prefill) {
        if (!use_graph) return;
        try {
            executor_->capture_bench(ctx, *bench, position, prefill);
        } catch (const std::runtime_error& error) {
            executor_->clear_bench_graph(*bench);
            use_graph = false;
            std::clog << "CUDA Graph benchmark capture failed: " << error.what() << '\n';
        }
    };
    sessions_->reset_kv_and_state(ctx);

    bool prefill_graph = false;
    if (pp > 0) {
        executor_->ensure_kv(ctx, 0, pp);
        std::copy(prompt.begin(), prompt.end(), host_args);
        const bool prefer_eager = (use_graph || graph_prefix) && executor_->bench_prefill_prefers_eager(ctx, pp);
        if (!prefer_eager) {
            capture(pp, true);
            prefill_graph = use_graph;
        }
        for (int rep = -1; rep < reps; ++rep) {
            sessions_->zero_cuda_gdn(ctx);
            ctx.synchronize();
            auto start = Clock::now();
            bool rows_pruned = false;
            if (prefill_graph) executor_->launch_bench(ctx, *bench);
            else {
                const bool replayed = executor_->bench_prefill(ctx, *bench, pp, graph_prefix && !prefer_eager, &rows_pruned);
                if (rep >= 0) prefix_replayed |= replayed;
            }
            ctx.synchronize();
            if (rep >= 0) {
                auto& s = results[rep];
                s.prompt_tokens = pp;
                s.prefill_rows_pruned = rows_pruned;
                s.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                s.prefill_tok_per_s = 1000.0 * pp / s.prefill_ms;
            }
        }
        executor_->clear_bench_graph(*bench);
        scratch.rewind();
    }

    if (tg > 0) {
        executor_->ensure_kv(ctx, 0, decode_prefix + tg);
        executor_->prepare_bench_decode(ctx, *bench, trace == nullptr);
        capture(decode_prefix, false);
        CudaSessionManager::HostRecurrentState recurrent_prefix;
        if (!prefix.empty()) {
            sessions_->zero_cuda_gdn(ctx);
            executor_->execute_prefill_chunks(ctx, prefix.data(), decode_prefix, 0, true, nullptr, nullptr, false);
            sessions_->download_recurrent(ctx, recurrent_prefix);
            ctx.synchronize();
        }
        for (int rep = -1; rep < reps; ++rep) {
            if (prefix.empty()) {
                sessions_->zero_cuda_gdn(ctx);
                ctx.synchronize();
            }
            // Decode only overwrites KV after the prefix. GDN state must be restored in place.
            sessions_->upload_recurrent(ctx, recurrent_prefix);
            if (use_graph && executor_->bench_decode_needs_capture(ctx, *bench, decode_prefix))
                capture(decode_prefix, false);
            auto start = Clock::now();
            for (int pos = 0; pos < tg; ++pos) {
                host_args[0] = steps[pos];
                host_args[1] = decode_prefix + pos;
                host_args[2] = decode_prefix + pos + 1;
                if (use_graph && pos && executor_->bench_decode_needs_capture(ctx, *bench, decode_prefix + pos))
                    capture(decode_prefix + pos, false);
                if (use_graph) executor_->launch_bench(ctx, *bench);
                else if (graph_prefix) {
                    const bool replayed = executor_->bench_decode_prefix(ctx, *bench, decode_prefix + pos);
                    if (rep >= 0) prefix_replayed |= replayed;
                } else executor_->bench_decode(ctx, *bench, decode_prefix + pos, split_graph);
                ctx.synchronize();
            }
            if (rep >= 0) {
                auto& s = results[rep];
                s.generated_tokens = tg;
                s.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                s.decode_tok_per_s = 1000.0 * tg / s.decode_ms;
            }
        }
        executor_->clear_bench_graph(*bench);
    }
    bench.reset();
    scratch.rewind();
    if (trace) {
        sessions_->reset_kv_and_state(ctx);
        if (tg > 0) {
            trace->mode = "decode";
            executor_->ensure_kv(ctx, 0, decode_prefix + tg);
            if (!prefix.empty()) executor_->execute_prefill_chunks(ctx, prefix.data(), decode_prefix, 0, true, nullptr, nullptr, false);
            auto trace_request = executor_->begin_decode(true, trace, true);
            const CudaMoeAsyncStepScope moe_step(ctx, *weights_);
            ctx.synchronize();
            const auto start = Clock::now();
            for (int pos = 0; pos < tg; ++pos) {
                executor_->decode(ctx, *trace_request, decode_prefix + pos, false, false, true, &steps[pos], false);
                moe_step.finish(true);
            }
            ctx.synchronize();
            trace->traced_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        } else {
            trace->mode = "prefill";
            ctx.synchronize();
            const auto start = Clock::now();
            (void)executor_->prefill_cuda_impl(ctx, prompt.data(), pp, 0, true, nullptr, trace);
            trace->traced_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
    }
    const bool split_replayed = split_graph && tg > 0 && layered_trunk_graph_ready(*sessions_, 1);
    for (auto& result : results)
        result.used_cuda_graph = prefill_graph || (tg > 0 && use_graph) || prefix_replayed || split_replayed;
    return results;
}


}  // namespace fusionrt
#endif
