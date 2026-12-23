#include "fusionrt/models.h"

#ifdef FUSIONRT_ENABLE_VULKAN
#include "vulkan_executor.h"
#include "vulkan_session.h"
#include "vulkan_weights.h"
#include "vulkan_spec_moe.h"
#include "vulkan_vision_rows.h"
#include "../core/batch_sampling.h"
#include "../core/spec_verify.h"
#include "sam_draft_runtime.h"

#include <algorithm>
#include <chrono>

namespace fusionrt {

struct VulkanModelRuntime {
    VulkanModelRuntime(VkContext& ctx, const HybridModelConfig& config, int gpu_experts, bool mtp, int slots)
        : context(ctx), slot_count(slots), weights(config, gpu_experts, mtp), executor(weights, sessions) {
        sessions.configure_slots(slots);
    }

    VulkanLoadHooks load_hooks(VkContext& ctx) {
        return {
            [&](const DenseGQAConfig& cfg, DType kv_type) { sessions.allocate_dense(ctx, cfg, kv_type); },
            [&](const GatedDeltaNetConfig& cfg, int conv_dim) { sessions.allocate_gdn(ctx, cfg, conv_dim); },
            [&](int source) { sessions.allocate_dense(ctx, {}, DType::F32, source); },
            slot_count,
            [&](int seq, const Tensor& extra) { sessions.allocate_page_table(ctx, seq, extra); }
        };
    }

    VkContext& context;
    int slot_count;
    GenerationOptions speculation;
    VulkanModelWeights weights;
    VulkanSessionManager sessions;
    VulkanExecutor executor;
};

VulkanCacheInfo FusionModel::vulkan_cache_info() const {
    return vulkan_ ? vulkan_->sessions.cache_info() : VulkanCacheInfo{};
}

void FusionModel::set_num_slots(VkContext&, int count) {
    if (count < 1) throw std::invalid_argument("Expected --slots >= 1");
    if (vulkan_) throw std::logic_error("Configure Vulkan slots before loading the model");
    vulkan_slots_ = count;
}

void FusionModel::set_moe_gpu_experts(VkContext&, int count) {
    if (count < -1) throw std::invalid_argument("Expected --moe-gpu-experts >= -1");
    vulkan_gpu_experts_ = count;
}

void FusionModel::enable_native_mtp(VkContext&, bool enabled) { vulkan_load_mtp_ = enabled; }

bool FusionModel::has_native_mtp(const VkContext& ctx) const {
    return vulkan_ && &vulkan_->context == &ctx && vulkan_->weights.mtp().projection.vk_buffer;
}

void FusionModel::set_vulkan_speculation(int ngram, FusionModel* draft, int depth, bool mtp, float p_min,
                                         std::shared_ptr<const SamDraftIndex> corpus) {
    if (!vulkan_) throw std::logic_error("Vulkan model is not loaded");
    auto& options = vulkan_->speculation;
    options.spec_ngram = ngram;
    options.spec_corpus = ngram > 0 ? std::move(corpus) : nullptr;
    options.draft_model = draft;
    options.draft_tokens = depth;
    options.spec_mtp = mtp;
    options.spec_p_min = p_min;
    options.auto_draft_tokens = depth == 0;
}

void FusionModel::init_synthetic_vulkan(VkContext& ctx, uint64_t seed) {
    auto runtime = std::make_shared<VulkanModelRuntime>(ctx, cfg_, vulkan_gpu_experts_, vulkan_load_mtp_, vulkan_slots_);
    runtime->weights.init_synthetic_vulkan(ctx, seed, runtime->load_hooks(ctx));
    cfg_ = runtime->weights.config();
    vulkan_ = std::move(runtime);
}

bool FusionModel::load_gguf_vulkan(VkContext& ctx, const std::string& path, std::string* err, int max_seq_override) {
    auto runtime = std::make_shared<VulkanModelRuntime>(ctx, cfg_, vulkan_gpu_experts_, vulkan_load_mtp_, vulkan_slots_);
    if (!runtime->weights.load_gguf_vulkan(ctx, path, err, max_seq_override, runtime->load_hooks(ctx))) return false;
    cfg_ = runtime->weights.config();
    vulkan_ = std::move(runtime);
    return true;
}

bool FusionModel::load_safetensors_vulkan(VkContext& ctx, const std::string& path, std::string* err, int max_seq_override) {
    auto runtime = std::make_shared<VulkanModelRuntime>(ctx, cfg_, vulkan_gpu_experts_, vulkan_load_mtp_, vulkan_slots_);
    if (!runtime->weights.load_safetensors_vulkan(ctx, path, err, max_seq_override, runtime->load_hooks(ctx))) return false;
    cfg_ = runtime->weights.config();
    vulkan_ = std::move(runtime);
    return true;
}

void FusionModel::reset_kv_and_state_vulkan(VkContext& ctx) {
    if (!vulkan_) return;
    if (&vulkan_->context != &ctx) throw std::invalid_argument("Vulkan model was loaded on a different context");
    vulkan_->sessions.reset_kv_and_state_vulkan(ctx);
}

std::vector<float> FusionModel::forward_token_vulkan(VkContext& ctx, int32_t token_id, int pos) {
    if (!vulkan_) throw std::logic_error("Vulkan model is not loaded");
    if (&vulkan_->context != &ctx) throw std::invalid_argument("Vulkan model was loaded on a different context");
    vulkan_->sessions.discard_slot_tokens();
    return vulkan_->executor.forward_token_vulkan(ctx, token_id, pos);
}

std::vector<float> FusionModel::forward_prefill_vulkan(VkContext& ctx, std::span<const int32_t> tokens, int start_pos) {
    if (!vulkan_) throw std::logic_error("Vulkan model is not loaded");
    if (&vulkan_->context != &ctx) throw std::invalid_argument("Vulkan model was loaded on a different context");
    vulkan_->sessions.discard_slot_tokens();
    return vulkan_->executor.forward_prefill_vulkan(ctx, tokens, start_pos);
}

std::vector<float> FusionModel::forward_verify_vulkan(VkContext& ctx, std::span<const int32_t> tokens, int pos) {
    if (!vulkan_) throw std::logic_error("Vulkan model is not loaded");
    if (&vulkan_->context != &ctx) throw std::invalid_argument("Vulkan model was loaded on a different context");
    vulkan_->sessions.discard_slot_tokens();
    return vulkan_->executor.forward_verify_vulkan(ctx, tokens, pos);
}

std::vector<int32_t> FusionModel::generate_vulkan(VkContext& ctx, const std::vector<int32_t>& prompt_ids,
                                                  int max_new_tokens, GenerationStats* stats, bool keep_state,
                                                  int start_pos, int32_t stop_eos_id, const GenerationOptions& options) {
    if (!vulkan_) throw std::logic_error("Vulkan model is not loaded");
    if (&vulkan_->context != &ctx) throw std::invalid_argument("Vulkan model was loaded on a different context");
    if (!options.inputs_embeds.empty() && cfg_.dense.mrope_sections != std::array<int, 3>{})
        throw std::invalid_argument("Vulkan supports text only for MRoPE models. Image positions require CUDA");
    if (options.block_diffusion) throw std::invalid_argument("Block diffusion requires CUDA");
    auto generation = options;
    const auto& defaults = vulkan_->speculation;
    if (max_new_tokens > 0 && options.inputs_embeds.empty() && !options.spec_ngram && !options.spec_mtp && !options.draft_model) {
        generation.spec_ngram = defaults.spec_ngram;
        generation.spec_corpus = defaults.spec_corpus;
        generation.spec_mtp = defaults.spec_mtp;
        generation.draft_model = defaults.draft_model;
        if (defaults.spec_ngram || defaults.spec_mtp || defaults.draft_model) {
            generation.draft_tokens = defaults.draft_tokens;
            generation.spec_p_min = defaults.spec_p_min;
            generation.auto_draft_tokens = defaults.auto_draft_tokens;
        }
    }
    auto* draft = generation.draft_model ? generation.draft_model->vulkan_.get() : nullptr;
    return vulkan_->executor.generate_vulkan(ctx, prompt_ids, max_new_tokens, stats, keep_state, start_pos, stop_eos_id,
        generation, draft ? &draft->executor : nullptr, draft ? &draft->context : nullptr);
}

namespace {

int32_t selectable_id(int32_t id) {
    if (id < 0) throw std::invalid_argument("Sampling found no selectable logits");
    return id;
}

}  // namespace

std::vector<float> VulkanExecutor::prefill_vulkan(VkContext& ctx, std::span<const int32_t> tokens, int start_pos,
                                                 const GenerationOptions& options, int& prefilled, bool compute_logits,
                                                 std::span<int32_t> greedy_id, int checkpoint_at, int anchor) {
    const auto& cfg = weights_.config();
    const int hidden = static_cast<int>(weights_.embeddings().shape[1]);
    const auto cancel = [&] { return options.cancel && options.cancel->load(std::memory_order_relaxed); };
    std::vector<std::pair<int, int>> ranges;
    for (const auto& span : options.inputs_embeds) {
        const auto& t = span.host_rows;
        if (span.start < 0 || t.desc.ndim != 2 || t.desc.dtype != DType::F32 || t.desc.shape[0] <= 0 ||
            t.desc.shape[1] != hidden || t.bytes().size() != t.desc.nbytes() ||
            static_cast<size_t>(span.start) > tokens.size() ||
            static_cast<size_t>(t.desc.shape[0]) > tokens.size() - span.start)
            throw std::invalid_argument("Invalid Vulkan input embedding span");
        if (span.bidirectional && cfg.dense.mla.latent_rank > 0)
            throw std::invalid_argument("Vulkan MLA requires causal attention");
        ranges.emplace_back(span.start, span.start + static_cast<int>(t.desc.shape[0]));
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i - 1].second > ranges[i].first)
            throw std::invalid_argument("Vulkan input embedding spans overlap");

    if (cancel()) return {};
    int min_bidir = 0;
    for (const auto& span : options.inputs_embeds)
        if (span.bidirectional) min_bidir = std::max(min_bidir, static_cast<int>(span.host_rows.desc.shape[0]));
    const int wanted = std::min(std::max(ctx.prefill_batch(), min_bidir), static_cast<int>(tokens.size()));
    const int capacity = vk_vision::prefill_rows(std::max(1, wanted), min_bidir, [&](int rows) {
        return ctx.try_reserve_scratch_memory(scratch_bytes(ctx, rows, !ranges.empty()));
    });

    std::vector<float> logits;
    if (options.on_prefill_progress) options.on_prefill_progress(start_pos, 0, 0);
    // Capture only at an existing batch boundary. Splitting a short prompt
    // for an exact system prefix can cost more than recomputing it.
    if (anchor > start_pos) anchor = start_pos + (anchor - start_pos) / capacity * capacity;
    if (checkpoint_at > 0 && checkpoint_at == start_pos) sessions_.checkpoint_slot(ctx, checkpoint_at);
    while (prefilled < static_cast<int>(tokens.size()) && !cancel()) {
        int rows = std::min(capacity, static_cast<int>(tokens.size()) - prefilled);
        for (const auto& span : options.inputs_embeds) {
            if (!span.bidirectional || span.start < prefilled || span.start >= prefilled + rows) continue;
            const int end = span.start + static_cast<int>(span.host_rows.desc.shape[0]);
            if (end > prefilled + rows && span.start != prefilled) rows = span.start - prefilled;
        }
        const int to_checkpoint = checkpoint_at - start_pos - prefilled;
        if (to_checkpoint > 0) rows = std::min(rows, to_checkpoint);
        const bool predict = compute_logits && prefilled + rows == tokens.size();
        logits = forward_impl(ctx, tokens.subspan(prefilled, rows), start_pos + prefilled, predict,
                              options.inputs_embeds, prefilled, ForwardMode::Trunk,
                              predict ? greedy_id : std::span<int32_t>{});
        prefilled += rows;
        if (options.on_prefill_progress) options.on_prefill_progress(start_pos, prefilled, 0);
        if (anchor != checkpoint_at && start_pos + prefilled == anchor) sessions_.checkpoint_anchor(ctx, anchor);
        if (checkpoint_at > 0 && start_pos + prefilled == checkpoint_at)
            sessions_.checkpoint_slot(ctx, checkpoint_at);
    }
    return logits;
}

std::vector<int32_t> VulkanExecutor::generate_vulkan(VkContext& ctx, const std::vector<int32_t>& prompt_ids,
                                                     int max_new_tokens, GenerationStats* stats,
                                                     bool keep_state, int start_pos, int32_t stop_eos_id) {
    return generate_vulkan(ctx, prompt_ids, max_new_tokens, stats, keep_state, start_pos, stop_eos_id, {});
}

std::vector<int32_t> VulkanExecutor::generate_vulkan(VkContext& ctx, const std::vector<int32_t>& prompt_ids,
                                                     int max_new_tokens, GenerationStats* stats,
                                                     bool keep_state, int start_pos, int32_t stop_eos_id,
                                                     const GenerationOptions& options, VulkanExecutor* draft,
                                                     VkContext* draft_ctx) {
    const auto& cfg = weights_.config();
    if (max_new_tokens < 0 || start_pos < 0) throw std::invalid_argument("Invalid generation length or start position");
    if (!keep_state) start_pos = 0;
    std::vector<int32_t> tokens = prompt_ids;
    if (tokens.empty()) tokens.push_back(std::min(1, cfg.vocab_size - 1));
    validate_token_ids(tokens, start_pos, cfg.vocab_size);
    const auto total_tokens = static_cast<size_t>(start_pos) + tokens.size();
    const int context = cfg.dense.max_seq_len;
    if (total_tokens > static_cast<size_t>(context)) throw prompt_context_error(total_tokens, context);
    max_new_tokens = std::min(max_new_tokens, context - static_cast<int>(total_tokens));
    const int prompt_len = static_cast<int>(tokens.size());
    const bool native_mtp = options.spec_mtp;
    const bool sam_enabled = options.spec_ngram > 0;
    const bool stochastic = options.sampling.temperature > 0.f;
    const bool auto_depth = (native_mtp || options.draft_model) && (options.auto_draft_tokens || options.draft_tokens == 0);
    const int modes = (options.spec_ngram > 0) + (options.draft_model != nullptr) + native_mtp;
    if (options.spec_ngram < 0 || modes > 1 || options.draft_tokens < 0 || (!auto_depth && options.draft_tokens == 0))
        throw std::invalid_argument("Choose one speculative decoding mode. Auto depth requires native MTP or a draft model");
    if (native_mtp && (!weights_.mtp().projection.vk_buffer || keep_state))
        throw std::invalid_argument("Vulkan native MTP requires a loaded NextN block and a fresh request");
    if (native_mtp && (!std::isfinite(options.spec_p_min) || options.spec_p_min < 0.f || options.spec_p_min > 1.f))
        throw std::invalid_argument("MTP draft probability cutoff must be in [0, 1]");
    if (options.draft_model && (!draft || !draft_ctx || draft == this || keep_state ||
        draft->weights_.config().vocab_size != cfg.vocab_size))
        throw std::invalid_argument("Vulkan draft model needs a compatible vocabulary and a fresh request");
    if (modes && !options.inputs_embeds.empty())
        throw std::invalid_argument("Vulkan speculative decoding requires a text prompt");
    const int draft_cap = options.spec_ngram > 0 ? options.spec_ngram :
        MtpDepthController::proposal_cap(options.draft_tokens, auto_depth);
    const int draft_context = draft ? draft->weights_.config().dense.max_seq_len : 0;
    const auto room = MtpDepthController::external_room(draft_context - prompt_len, max_new_tokens, auto_depth);
    const bool draft_eligible = !draft || (room.context && room.output);
    int batch_limit = modes && draft_eligible
        ? std::min(max_new_tokens, 1 + std::min(draft_cap, MtpDepthController::max_depth)) : 1;
    const int initial_batch_limit = batch_limit;
    while (!sam_enabled && batch_limit > 1 && !ctx.try_reserve_scratch_memory(scratch_bytes(ctx, batch_limit, false, true)))
        --batch_limit;
    const bool speculative = batch_limit > 1;
    GenerationStats spec_stats;
    if (draft && !room.context) spec_stats.draft_fallback = DraftFallback::context_limit;
    else if (!sam_enabled && initial_batch_limit > 1 && !speculative)
        spec_stats.draft_fallback = DraftFallback::insufficient_scratch;
    options.sampling.validate();
    const auto* json = options.json_constraint;
    const bool greedy = options.sampling.greedy() && !json;
    const bool greedy_mtp = native_mtp && greedy && options.spec_p_min <= 0.f;
    if (json && json->vocab_size() != static_cast<size_t>(cfg.vocab_size))
        throw std::invalid_argument("JSON grammar vocabulary does not match Vulkan model");
    if (json && max_new_tokens == 0) throw std::invalid_argument("JSON generation needs room for output tokens");
    if (options.think_close_id >= 0) validate_token_id(options.think_close_id, 0, cfg.vocab_size);
    auto grammar = json ? json->initial_state() : JsonGrammarState{};
    std::mt19937_64 rng(options.sampling.seed);
    const auto cancel = [&] { return options.cancel && options.cancel->load(std::memory_order_relaxed); };
    const bool reuse = !keep_state && options.reuse_prefix && options.inputs_embeds.empty();
    // Recurrent and NextN models need more than KV pages to resume a prompt.
    const bool cache_output = reuse && sessions_.page_table().vk_buffer && !sessions_.gdn_count() &&
                              !native_mtp && max_new_tokens > 0;
    VulkanPromptOutput output;
    output.tokens = prompt_len;
    const bool started = !cancel();
    int cached = 0;
    if (started) {
        if (keep_state) sessions_.discard_slot_tokens();
        else cached = sessions_.begin_slot(ctx, tokens, reuse, cache_output ? &output : nullptr, greedy);
        sessions_.start_turn(ctx, weights_, !keep_state && !cached);
        // NextN catch-up restarts at token zero even when the trunk resumes.
        if (cached && native_mtp) sessions_.reset_gdn_from(ctx, trunk_gdn_count());
    }

    using Clock = std::chrono::steady_clock;
    const auto tp0 = Clock::now();
    int prefilled = 0;
    int32_t selected_id = -1;
    const auto greedy_id = greedy ? std::span(&selected_id, 1) : std::span<int32_t>{};
    int checkpoint_at = 0;
    if (reuse && sessions_.page_table().vk_buffer && sessions_.gdn_count() && prompt_len > 1) {
        const int boundary = (prompt_len - 1) / VulkanSessionManager::page_tokens * VulkanSessionManager::page_tokens;
        checkpoint_at = std::max(cached, boundary ? boundary : prompt_len - 1);
    }
    const int anchor = checkpoint_at && !speculative && options.prefix_anchor_tokens < prompt_len
        ? options.prefix_anchor_tokens : 0;
    auto logits = prefill_vulkan(ctx, std::span(tokens).subspan(cached), start_pos + cached,
                                 options, prefilled, max_new_tokens > 0, greedy_id, checkpoint_at, anchor);
    if (cached == prompt_len) {
        selected_id = output.greedy_id;
        logits = output.logits;
    } else if (cache_output && cached + prefilled == prompt_len) {
        output.greedy_id = selected_id;
        output.logits = logits;
    }
    const auto tp1 = Clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    int pos = start_pos + cached + prefilled;
    int gen_count = 0;
    int decode_steps = 0;
    bool in_thought = options.open_thought && options.think_close_id >= 0 && (json || options.thinking_budget > 0);
    int thinking_tokens = 0;
    const auto should_force_think_close = [&] {
        return in_thought && options.thinking_budget > 0 && thinking_tokens >= options.thinking_budget;
    };
    bool cancelled = cached + prefilled < prompt_len || cancel();
    if (!cancelled && options.on_prefill) cancelled = !options.on_prefill(prompt_len, cached);
    const auto td0 = Clock::now();
    const auto remaining = [&] { return max_new_tokens - gen_count; };
    const auto emit = [&](int32_t id) {
        cancelled = cancel();
        if (cancelled) return false;
        const bool was_in_thought = in_thought;
        if (json && !was_in_thought && !json->accept(grammar, id))
            throw std::logic_error("Sampled a token outside the JSON grammar");
        tokens.push_back(id);
        ++gen_count;
        if (in_thought) {
            if (id == options.think_close_id) in_thought = false;
            else ++thinking_tokens;
        }
        const bool eos = id == stop_eos_id;
        const bool callback_stop = !eos && options.on_token && !options.on_token(id);
        cancelled = cancel();
        return !eos && !callback_stop && !cancelled && remaining() &&
            (!json || was_in_thought || (!grammar.sealed() && !json->is_end(id)));
    };
    const auto choose = [&](std::span<float> row, const Sampler::Distribution* q, int32_t proposal) {
        if (json && !in_thought) json->mask(row, grammar, remaining());
        if (options.sampling.greedy()) return Sampler::argmax(row.data(), cfg.vocab_size);
        if (!q) return Sampler::sample(row.data(), cfg.vocab_size, tokens, options.sampling, rng);
        const auto p = Sampler::distribution(row.data(), cfg.vocab_size, tokens, options.sampling);
        return verify_sample(p, *q, proposal, rng);
    };
    const auto decode = [&](int32_t token, bool predict = true) {
        const MoeDecodeScope scope(&ctx);
        ++decode_steps;
        logits = forward_impl(ctx, {&token, 1}, pos++, predict, {}, 0, ForwardMode::Trunk,
                              predict ? greedy_id : std::span<int32_t>{});
        if (!predict) return int32_t{-1};
        return greedy ? selectable_id(selected_id) : choose(logits, nullptr, -1);
    };

    bool running = max_new_tokens && !cancelled && emit(greedy ? selectable_id(selected_id) : choose(logits, nullptr, -1));
    int draft_pos = 0, mtp_pos = 0;
    if (speculative && running && draft) {
        const auto begin = Clock::now();
        const auto prompt = std::span(tokens).first(prompt_len);
        draft->sessions_.begin_slot(*draft_ctx, prompt, false);
        draft->sessions_.start_turn(*draft_ctx, draft->weights_, true);
        int prefilled_draft = 0;
        GenerationOptions draft_options;
        draft_options.cancel = options.cancel;
        draft->prefill_vulkan(*draft_ctx, prompt, 0, draft_options, prefilled_draft, false);
        draft_pos = prefilled_draft;
        spec_stats.draft_prefilled_tokens = prefilled_draft;
        spec_stats.draft_prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    MtpDepthController controller;
    std::optional<SamDraftRuntime> sam;
    if (sam_enabled && speculative) sam.emplace(options.spec_corpus);
    std::mt19937_64 draft_rng(options.sampling.seed ^ UINT64_C(0x9e3779b97f4a7c15));
    const size_t trunk_gdn = trunk_gdn_count();
    const auto elapsed_ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    while (running && !cancel()) {
        if (!speculative) {
            if (should_force_think_close()) {
                decode(tokens.back(), false);
                running = emit(options.think_close_id);
            } else {
                running = emit(decode(tokens.back()));
            }
            continue;
        }
        const int start = pos;
        int limit = std::min(remaining() - 1, batch_limit - 1);
        if (in_thought && options.thinking_budget > 0)
            limit = std::min(limit, std::max(0, options.thinking_budget - thinking_tokens - 1));
        if (draft && limit > 0) {
            if (start >= draft_context) {
                spec_stats.draft_cutoff_position = draft_context;
                spec_stats.draft_fallback = DraftFallback::context_limit;
            }
            limit = std::min(limit, std::max(0, draft_context - start));
        }
        if (auto_depth) limit = draft
            ? controller.choose_external_depth(limit, std::max(0, start - draft_pos))
            : controller.choose_depth(limit, std::max(0, start - mtp_pos));
        std::vector<int32_t> input{tokens.back()};
        std::vector<Sampler::Distribution> draft_probs;
        if (limit > 0 && draft) {
            const auto catchup_begin = auto_depth ? Clock::now() : Clock::time_point{};
            const int previous_draft_pos = draft_pos;
            while (draft_pos < start && !cancel()) {
                draft->forward_batch_vulkan(*draft_ctx, {&tokens[draft_pos], 1}, draft_pos, false);
                ++draft_pos;
            }
            if (auto_depth) controller.observe_catchup(draft_pos - previous_draft_pos, elapsed_ms(catchup_begin));
            const auto draft_begin = auto_depth ? Clock::now() : Clock::time_point{};
            const auto gdn = draft->trunk_gdn_count();
            draft->sessions_.snapshot_gdn_state(*draft_ctx, 0, gdn);
            std::vector<int32_t> history;
            if (stochastic) history = tokens;
            for (int i = 0; i < limit && !cancel(); ++i) {
                auto row = draft->forward_batch_vulkan(*draft_ctx, {&input.back(), 1}, draft_pos++);
                if (stochastic) {
                    auto q = Sampler::distribution(row.data(), cfg.vocab_size, history, options.sampling);
                    input.push_back(Sampler::draw(q, draft_rng));
                    history.push_back(input.back());
                    std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                    draft_probs.push_back(std::move(q));
                } else {
                    input.push_back(Sampler::argmax(row.data(), cfg.vocab_size));
                }
            }
            if (auto_depth) controller.observe_draft(elapsed_ms(draft_begin) / limit);
        } else if (limit > 0 && native_mtp) {
            const auto catchup_begin = Clock::now();
            const int previous_mtp_pos = mtp_pos;
            const int crossover = std::max(32, ctx.device_profile().mmq_crossover_m);
            int catchup_rows = std::min(start - mtp_pos, ctx.prefill_batch());
            while (catchup_rows >= crossover && !ctx.try_reserve_scratch_memory(scratch_bytes(ctx, catchup_rows, false, false, true)))
                catchup_rows /= 2;
            while (mtp_pos < start && !cancel()) {
                const int batch_rows = std::min(catchup_rows, start - mtp_pos);
                const int count = batch_rows >= crossover ? batch_rows : 1;
                forward_impl(ctx, std::span(tokens).subspan(mtp_pos, count), mtp_pos, false, {}, 0, ForwardMode::Draft);
                mtp_pos += count;
            }
            if (auto_depth) controller.observe_catchup(mtp_pos - previous_mtp_pos, elapsed_ms(catchup_begin));
            const auto end_gdn = sessions_.gdn_count();
            int tentative = 0;
            double state_ms = 0;
            std::vector<int32_t> mtp_history;
            if (!greedy && stochastic && !json) mtp_history = tokens;
            for (int i = 0; i < limit && !cancel(); ++i) {
                if (i == 1) {
                    const auto snapshot = Clock::now();
                    sessions_.snapshot_gdn_state(ctx, trunk_gdn, end_gdn);
                    if (auto_depth) state_ms = elapsed_ms(snapshot);
                }
                const auto draft_begin = Clock::now();
                int32_t proposal = -1;
                const auto row = forward_mtp_step_vulkan(ctx, input.back(), start + i, i != 0, true,
                    greedy_mtp ? std::span(&proposal, 1) : std::span<int32_t>{});
                double conf = 1.0;
                Sampler::Distribution mtp_q;
                if (!greedy && stochastic && !json) {
                    mtp_q = Sampler::distribution(row.data(), cfg.vocab_size, mtp_history, options.sampling);
                    conf = mtp_q.empty() ? 0.0 : mtp_q.front().first;
                    proposal = Sampler::draw(mtp_q, draft_rng);
                    std::sort(mtp_q.begin(), mtp_q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                    mtp_history.push_back(proposal);
                } else {
                    proposal = greedy_mtp ? selectable_id(proposal) : Sampler::argmax(row.data(), cfg.vocab_size);
                    if (options.spec_p_min > 0.f) conf = vulkan_detail::draft_confidence(row, proposal);
                }
                if (auto_depth) controller.observe_draft(elapsed_ms(draft_begin));
                if (i == 0) {
                    mtp_pos = start + 1;
                    ++spec_stats.mtp_reused_kv_rows;
                } else {
                    ++tentative;
                }
                if (options.spec_p_min > 0.f && conf < options.spec_p_min) {
                    ++spec_stats.mtp_cutoffs;
                    break;
                }
                input.push_back(proposal);
                if (!mtp_q.empty()) draft_probs.push_back(std::move(mtp_q));
                ++spec_stats.mtp_proposed_by_depth[i];
            }
            if (tentative) {
                const auto restore = Clock::now();
                sessions_.restore_gdn_state(ctx, trunk_gdn, end_gdn);
                if (auto_depth) controller.observe_draft_state(state_ms + elapsed_ms(restore));
            }
            spec_stats.mtp_rewound_kv_rows += tentative;
        } else if (sam) {
            // Only grow scratch for an admitted proposal, not for every SAM request.
            sam->propose(tokens, limit, input, options.cancel, [&](int width) {
                if (width >= batch_limit) return false;
                if (ctx.try_reserve_scratch_memory(scratch_bytes(ctx, width + 1, false, true))) return true;
                // A failed growth can discard the previous arena. Don't retry the
                // same allocation on each scalar step in this request.
                batch_limit = width;
                return false;
            });
        }
        if (cancel()) break;

        const int proposed = static_cast<int>(input.size()) - 1;
        const auto begin = Clock::now();
        if (!proposed) {
            if (should_force_think_close()) {
                decode(input.front(), false);
                running = emit(options.think_close_id);
                continue;
            }
            const auto next = decode(input.front());
            if (auto_depth) controller.observe_verify(1, elapsed_ms(begin));
            if (sam) sam->observe_ar(begin);
            running = emit(next);
            continue;
        }

        spec_stats.spec_proposed += proposed;
        const auto checkpoint_bytes = native_mtp ? sessions_.gdn_checkpoint_bytes(ctx, trunk_gdn, proposed) : 0;
        auto& arena = ctx.scratch_arena();
        const bool checkpoint = checkpoint_bytes &&
            ctx.try_reserve_scratch_memory(checkpoint_bytes + scratch_bytes(ctx, proposed + 1, false, true));
        auto checkpoint_scope = arena.scoped_rewind();
        const auto checkpoints = checkpoint ? sessions_.allocate_gdn_checkpoints(ctx, trunk_gdn, proposed) :
                                              std::vector<VulkanGdnCheckpoint>{};
        sessions_.snapshot_gdn_state(ctx, 0, trunk_gdn);
        std::array<int32_t, MtpDepthController::max_depth + 1> verified_ids;
        logits = forward_verify_vulkan(ctx, input, start,
            greedy ? std::span(verified_ids).first(proposed + 1) : std::span<int32_t>{}, checkpoints);
        if (auto_depth) controller.observe_verify(proposed + 1, elapsed_ms(begin));
        pos += proposed + 1;
        int accepted_count = 0, checked_count = 0;
        const bool use_block_verify = !greedy && stochastic && !json &&
            static_cast<int>(draft_probs.size()) == proposed && proposed > 0;
        if (use_block_verify) {
            const auto proposals = std::span<const int32_t>(input).subspan(1, static_cast<size_t>(proposed));
            const int forced_bonus = in_thought && options.thinking_budget > 0 &&
                                     thinking_tokens + proposed >= options.thinking_budget ? options.think_close_id : -1;
            if (!moe_workers_) moe_workers_ = std::make_unique<CpuWorkers>();
            const auto target_dists = verification_distributions(*moe_workers_, logits, cfg.vocab_size, tokens,
                                                                 proposals, options.sampling, forced_bonus);
            const auto bv = verify_block_sample(target_dists, draft_probs, proposals, rng);
            for (int i = 0; i < bv.accepted; ++i) {
                const auto before = gen_count;
                running = emit(input[static_cast<size_t>(i) + 1]);
                if (gen_count == before) break;
                ++spec_stats.spec_accepted;
                ++accepted_count;
                ++checked_count;
                if (native_mtp) {
                    ++spec_stats.mtp_checked_by_depth[i];
                    ++spec_stats.mtp_accepted_by_depth[i];
                }
                if (auto_depth) controller.observe_acceptance(i + 1, true);
                if (!running) break;
            }
            if (running && !cancel()) {
                const auto before = gen_count;
                running = emit(bv.next_token);
                if (gen_count != before && bv.accepted < proposed) {
                    ++checked_count;
                    if (native_mtp) ++spec_stats.mtp_checked_by_depth[bv.accepted];
                    if (auto_depth) controller.observe_acceptance(bv.accepted + 1, false);
                }
            }
        } else for (int i = 0; i <= proposed; ++i) {
            const bool bonus = i == proposed;
            const auto proposal = bonus ? -1 : input[i + 1];
            const Sampler::Distribution point_mass{{1.0, proposal}};
            const auto* q = !bonus && stochastic ? (i < static_cast<int>(draft_probs.size()) ? &draft_probs[i] : &point_mass) : nullptr;
            const auto id = (bonus && should_force_think_close()) ? options.think_close_id :
                greedy ? selectable_id(verified_ids[i]) :
                choose(std::span(logits).subspan(static_cast<size_t>(i) * cfg.vocab_size, cfg.vocab_size), q, proposal);
            const bool accepted = !bonus && id == proposal;
            const auto before = gen_count;
            running = emit(id);
            if (gen_count == before) break;
            spec_stats.spec_accepted += accepted;
            accepted_count += accepted;
            checked_count += !bonus;
            if (native_mtp && !bonus) {
                ++spec_stats.mtp_checked_by_depth[i];
                spec_stats.mtp_accepted_by_depth[i] += accepted;
            }
            if (auto_depth && !bonus) controller.observe_acceptance(i + 1, accepted);
            if (!accepted || !running) break;
        }
        // The last emitted token is pending. Retain only the verified prefix before it.
        const int kept = std::max(start, start_pos + static_cast<int>(tokens.size()) - 1);
        const bool rewound = kept < pos;
        const auto rewind = auto_depth && rewound ? Clock::now() : Clock::time_point{};
        if (rewound) {
            if (kept > start && !checkpoints.empty()) {
                sessions_.restore_gdn_checkpoint(ctx, checkpoints, kept - start);
            } else if (trunk_gdn) {
                sessions_.restore_gdn_state(ctx, 0, trunk_gdn);
                if (kept > start)
                    forward_impl(ctx, std::span(input).first(kept - start), start, false, {}, 0, ForwardMode::Verify);
            }
            pos = kept;
        }
        decode_steps += kept - start;
        if (sam) sam->observe_verify(begin, accepted_count, checked_count);
        if (draft && draft_pos > kept) {
            const auto gdn = draft->trunk_gdn_count();
            draft->sessions_.restore_gdn_state(*draft_ctx, 0, gdn);
            if (gdn)
                for (int i = 0; i < kept - start; ++i)
                    draft->forward_batch_vulkan(*draft_ctx, {&input[i], 1}, start + i, false);
            draft_pos = kept;
        }
        if (auto_depth && rewound) controller.observe_rewind(kept - start, elapsed_ms(rewind));
    }
    if (keep_state && gen_count && pos < start_pos + static_cast<int>(tokens.size())) decode(tokens.back(), false);
    cancelled = cancelled || cancel();
    if (started && reuse && cached + prefilled == prompt_len) {
        const int retained = cancelled ? prompt_len : pos;
        sessions_.save_slot(ctx, std::span(tokens).first(retained), std::move(output), cancelled);
    }
    const auto td1 = Clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    if (stats) {
        spec_stats.finish_speculation(speculative, sam_enabled);
        *stats = spec_stats;
        stats->prompt_tokens = static_cast<int>(prompt_ids.size());
        stats->prefilled_tokens = prefilled;
        stats->generated_tokens = gen_count;
        stats->prefill_ms = prefill_ms;
        stats->decode_ms = decode_steps > 0 ? decode_ms : 0.0;
        stats->prefill_tok_per_s = prefill_ms > 0.0 ? prefilled * 1000.0 / prefill_ms : 0.0;
        stats->decode_tok_per_s = stats->decode_ms > 0.0 ? decode_steps * 1000.0 / stats->decode_ms : 0.0;
        stats->cancelled = cancelled;
        stats->json_complete = json && grammar.complete();
    }
    return tokens;
}

}  // namespace fusionrt
#endif
