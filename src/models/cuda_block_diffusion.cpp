#include "fusionrt/models.h"
#include "cuda_executor.h"
#include "cuda_prefill_progress.h"
#include "../core/block_diffusion.h"
#include "../core/batch_sampling.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <utility>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {
namespace {

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

float penalty_ramp(int pos, int start, int window, float strength) {
    return std::clamp(static_cast<float>(pos - start) / window, 0.0f, 1.0f) * strength;
}

}  // namespace

std::vector<int32_t> FusionModel::generate_block_diffusion_cuda(CudaContext& ctx, const std::vector<int32_t>& prompt,
    int max_new_tokens, bool fused, bool use_graph, GenerationStats* stats, int32_t stop_eos, const GenerationOptions& options) {
    const auto& bd = cfg_.block_diffusion;
    if (!bd.block_size)
        throw std::invalid_argument("Block diffusion requires Clover preview weights (embedded or both companions)");
    if (options.spec_mtp || options.spec_ngram || options.draft_model || options.json_constraint ||
        !options.inputs_embeds.empty() || options.op_trace || options.layer_trace || ctx.moe_route_trace ||
        options.reuse_prefix)
        throw std::invalid_argument("Block diffusion uses a fresh text prompt without speculation, constraints or tracing");

    auto tokens = prompt;
    if (tokens.empty()) tokens.push_back(std::min(1, cfg_.vocab_size - 1));
    if (tokens.size() > static_cast<size_t>(cfg_.dense.max_seq_len))
        throw prompt_context_error(tokens.size(), cfg_.dense.max_seq_len);
    validate_token_ids(tokens, 0, cfg_.vocab_size);
    if (std::find(tokens.begin(), tokens.end(), bd.mask_token) != tokens.end())
        throw std::invalid_argument("The diffusion mask token cannot be used in the committed prompt");

    const int prompt_len = static_cast<int>(tokens.size()), width = bd.block_size;
    const int64_t rounded = ((int64_t{max_new_tokens} + width - 1) / width) * width;
    if (prompt_len + rounded > cfg_.dense.max_seq_len)
        throw prompt_context_error(static_cast<size_t>(prompt_len + rounded), cfg_.dense.max_seq_len);
    const int end = prompt_len + static_cast<int>(rounded);
    validate_cuda_kv_capacity(end);

    const auto cancelled = [&] { return options.cancel && options.cancel->load(std::memory_order_relaxed); };
    GenerationStats result;
    result.prompt_tokens = prompt_len;
    if (cancelled()) {
        result.cancelled = true;
        if (stats) *stats = result;
        return tokens;
    }

    // KV writes are confined to a private, uncommitted tail (ensure_kv handles COW).
    // Causal replay is the only writer of recurrent state. A failed replay abandons the request.
    struct Tail {
        CudaContext& ctx;
        CudaSessionManager& sessions;
        int committed = 0;
        ~Tail() {
            (void)cudaStreamSynchronize(ctx.stream());
            sessions.truncate(committed);
        }
    } tail{ctx, *sessions_};
    sessions_->adjust_elasticity(ctx);
    sessions_->reset_kv_and_state(ctx);
    sessions_->promote_cuda_expert_slabs(ctx, end, weights_->borrowable_experts());

    const auto begin = Clock::now();
    try {
        CudaPrefillProgress progress(options);
        if (progress.enabled()) progress.start(0);
        executor_->execute_prefill_chunks(ctx, tokens.data(), prompt_len, 0, fused, nullptr, nullptr,
                                          false, false, {}, options.cancel, nullptr, false, 0, nullptr, 0,
                                          nullptr, progress.enabled());
        ctx.synchronize();
        tail.committed = prompt_len;
        result.prefilled_tokens = prompt_len;
    } catch (const CudaPrefillCancelled&) {
        result.cancelled = true;
    }
    result.prefill_ms = elapsed_ms(begin);
    if (result.prefill_ms > 0.0) result.prefill_tok_per_s = result.prefilled_tokens * 1000.0 / result.prefill_ms;
    if (!cancelled() && !result.cancelled && options.on_prefill && !options.on_prefill(prompt_len, 0))
        result.cancelled = true;

    auto sampling = options.sampling;
    // CLI and server resolve model defaults before generation. Zero presence
    // and unit repetition are valid explicit overrides. Apply both once to
    // the logits used for confidence and sampling.
    const float presence = std::exchange(sampling.presence_penalty, 0.0f);
    const float repetition = std::exchange(sampling.repeat_penalty, 1.0f);
    std::mt19937_64 rng(sampling.seed);
    std::vector<DiffusionCandidate> candidates(width);
    std::vector<int32_t> block(width), seen;
    std::vector<bool> has_seen(cfg_.vocab_size, false);
    std::vector<const float*> unresolved;
    std::vector<float> logits;
    if (max_new_tokens && !result.cancelled && !cancelled()) logits.resize(static_cast<size_t>(width) * cfg_.vocab_size);
    const auto is_eos = [=](int32_t id) { return stop_eos >= 0 && (id == stop_eos || id == bd.alternate_eos); };
    const auto decode = Clock::now();
    bool stopped = false;
    while (!stopped && !result.cancelled && !cancelled() && result.generated_tokens < max_new_tokens) {
        const int prefix = tail.committed;
        std::fill(block.begin(), block.end(), bd.mask_token);
        executor_->ensure_kv(ctx, prefix, prefix + width);
        // A graph's captured prefix length and scratch addresses are constant only within this block.
        CudaGraphExec preview_graph;
        int pending = width;
        while (pending && !cancelled()) {
            const auto preview_start = Clock::now();
            const bool graph_used = executor_->preview_block(ctx, block, prefix, fused, logits,
                                                             use_graph ? &preview_graph : nullptr);
            result.used_cuda_graph |= graph_used;
            if (use_graph && !graph_used) {
                if (options.warn_on_graph_fallback)
                    std::clog << "--graph requested, no eligible block preview could be captured\n";
                use_graph = false;
            }
            result.diffusion_preview_ms += elapsed_ms(preview_start);
            const auto sample_start = Clock::now();
            if (cancelled()) break;
            unresolved.clear();
            const int close = bd.think_end_token;
            const bool bias_close = close >= 0 && !has_seen[close] &&
                std::find(block.begin(), block.end(), close) == block.end();
            for (int i = 0; i < width; ++i) {
                if (block[i] != bd.mask_token) continue;
                auto* row = logits.data() + static_cast<size_t>(i) * cfg_.vocab_size;
                row[bd.mask_token] = -std::numeric_limits<float>::infinity();
                for (const int id : seen) {
                    float& logit = row[id];
                    logit -= presence;
                    logit = logit < 0 ? logit * repetition : logit / repetition;
                }
                const int pos = result.generated_tokens + i + 1;
                if (stop_eos >= 0 && close >= 0) {
                    const float ramp = penalty_ramp(pos, 8192, 8192, 10.0f);
                    row[stop_eos] += ramp;
                    if (bd.alternate_eos >= 0 && bd.alternate_eos != stop_eos) row[bd.alternate_eos] += ramp;
                }
                if (bias_close) row[close] += penalty_ramp(pos, 4096, 4096, 10.0f);
                unresolved.push_back(row);
            }
            std::vector<int32_t> sampled;
            if (sampling.temperature > 0)
                sampled = sample_independent_rows(ctx.cpu_workers(), unresolved, cfg_.vocab_size, sampling, rng);
            for (size_t j = 0; j < unresolved.size(); ++j) {
                const auto* row = unresolved[j];
                const auto i = (row - logits.data()) / cfg_.vocab_size;
                const auto max_id = Sampler::argmax(row, cfg_.vocab_size);
                const auto choice = sampled.empty() ? max_id : sampled[j];
                candidates[i] = {choice, diffusion_candidate_probability({row, static_cast<size_t>(cfg_.vocab_size)},
                                                                          choice, row[max_id])};
            }
            const auto transfer = transfer_diffusion_candidates(block, bd.mask_token, candidates, bd.confidence_threshold);
            ++result.diffusion_rounds;
            result.diffusion_confident += transfer.confident;
            result.diffusion_fallbacks += transfer.fallback;
            result.diffusion_sampling_ms += elapsed_ms(sample_start);
            pending -= transfer.confident + transfer.fallback;
        }
        if (cancelled()) break;
        ++result.diffusion_blocks;

        // Only a fully resolved block can become visible, in sequence order, regardless of which slot filled first.
        for (const auto id : block) {
            if (cancelled()) break;
            tokens.push_back(id);
            ++result.generated_tokens;
            if (!has_seen[id]) {
                seen.push_back(id);
                has_seen[id] = true;
            }
            stopped = is_eos(id) || (options.on_token && !options.on_token(id)) ||
                result.generated_tokens == max_new_tokens;
            if (stopped) break;
        }
        if (stopped || cancelled()) break;

        const auto replay_start = Clock::now();
        tail.committed = 0;  // Do not expose a partially updated recurrence on cancellation or failure.
        try {
            executor_->execute_prefill_chunks(ctx, block.data(), width, prefix, fused, nullptr, nullptr,
                                              false, false, {}, options.cancel);
            ctx.synchronize();
        } catch (const CudaPrefillCancelled&) {
            result.cancelled = true;
            break;
        }
        tail.committed = prefix + width;
        result.diffusion_replay_rows += width;
        result.diffusion_replay_ms += elapsed_ms(replay_start);
    }
    result.cancelled |= cancelled();
    result.decode_ms = elapsed_ms(decode);
    if (result.decode_ms > 0.0) result.decode_tok_per_s = result.generated_tokens * 1000.0 / result.decode_ms;
    if (stats) *stats = result;
    return tokens;
}

}  // namespace fusionrt
#endif
