#include "fusionrt/models.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_executor.h"
#include "cuda_session.h"
#include "cuda_weights.h"
#include "../core/moe_residency.h"
#include "../core/spec_cost.h"
#include <algorithm>
#include <chrono>
#include <cmath>

namespace fusionrt {

namespace {

double compute_token_nll(const float* logits, int vocab, int32_t target) {
    float max_l = logits[0];
    for (int v = 1; v < vocab; ++v) {
        if (logits[v] > max_l) max_l = logits[v];
    }
    double sum_exp = 0.0;
    for (int v = 0; v < vocab; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
    }
    return -(static_cast<double>(logits[target] - max_l) - std::log(sum_exp));
}

}  // namespace

EvalPplResult FusionModel::eval_ppl_cuda(CudaContext& ctx, std::span<const int32_t> tokens,
                                         bool use_fused, bool use_graph,
                                         bool spec_mtp, int draft_tokens,
                                         float spec_p_min, int prompt_prefix) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    const auto device = ctx.activate();
    if (prompt_prefix < 1 || tokens.size() <= static_cast<size_t>(prompt_prefix))
        throw std::invalid_argument("eval_ppl_cuda requires at least one token after the prompt prefix");
    if (tokens.size() > static_cast<size_t>(cfg_.dense.max_seq_len))
        throw std::invalid_argument("eval_ppl_cuda token sequence exceeds max_seq_len");
    const int n = static_cast<int>(tokens.size());
    for (int i = 0; i < n; ++i) {
        validate_token_id(tokens[static_cast<size_t>(i)], i, cfg_.vocab_size);
    }

    const bool native_mtp = spec_mtp && has_native_mtp();
    if (spec_mtp && !native_mtp)
        throw std::invalid_argument("eval_ppl_cuda spec_mtp requires a model loaded with native MTP");

    sessions_->reset_kv_and_state(ctx);
    struct RestoreHiddenCapture {
        CudaExecutor& executor;
        ~RestoreHiddenCapture() { executor.set_mtp_hidden_capture(false); }
    } restore_capture{*executor_};
    executor_->set_mtp_hidden_capture(native_mtp);
    executor_->ensure_kv(ctx, 0, n);

    const std::vector<float> init_logits = executor_->prefill_cuda_impl(
        ctx, tokens.data(), prompt_prefix, 0, use_fused,
        nullptr, nullptr, native_mtp, {}, nullptr, false);
    weights_->finish_moe_async_step(ctx, true);
    double total_nll = compute_token_nll(
        init_logits.data(), cfg_.vocab_size, tokens[static_cast<size_t>(prompt_prefix)]);
    int scored = 1;
    int decode_steps = 0;

    CudaMoeRouteCounters counters{};
    struct RouteCounterScope {
        CudaContext& ctx;
        CudaMoeRouteCounters* prev;
        ~RouteCounterScope() { ctx.moe_route_counters = prev; }
    } route_scope{ctx, ctx.moe_route_counters};
    ctx.moe_route_counters = &counters;

    const MoeDecodeScope moe_scope(&ctx);
    ctx.synchronize();
    const auto t0 = std::chrono::steady_clock::now();

    int64_t spec_proposed = 0;
    int64_t spec_accepted = 0;
    if (!native_mtp) {
        auto dec = executor_->begin_decode(use_fused, nullptr, false, 0, n);
        for (int pos = prompt_prefix; pos + 1 < n; ++pos) {
            executor_->decode(ctx, *dec, pos, use_graph, false, pos == prompt_prefix,
                              &tokens[static_cast<size_t>(pos)], false);
            HostTensor h_logits = ctx.download(executor_->logits());
            weights_->finish_moe_async_step(ctx, false);
            total_nll += compute_token_nll(
                h_logits.data<float>(), cfg_.vocab_size, tokens[static_cast<size_t>(pos + 1)]);
            ++scored;
            ++decode_steps;
        }
    } else {
        const bool partial_offload = std::any_of(weights_->moe_layers().begin(), weights_->moe_layers().end(),
            [](const auto& ml) { return ml.cfg.gpu_resident_experts < ml.cfg.num_experts; });
        const int auto_cap = partial_offload ? 3 : MtpDepthController::max_depth;
        const int draft_cap = draft_tokens > 0
            ? std::min(draft_tokens, MtpDepthController::max_depth)
            : auto_cap;
        const int batch_limit = std::min(executor_->prefill_batch_limit(ctx, true), 1 + draft_cap);
        auto verify = executor_->begin_verify(ctx, true, use_graph, batch_limit, 0, n);
        auto mtp = executor_->begin_mtp(ctx, spec_p_min > 0.f);
        size_t shortlist_synced = 0;
        const bool replay_records = executor_->replay_records_active(*verify);
        const size_t target_ssm = replay_records ? 0 : sessions_->recurrent_bytes();
        CudaArena snapshots;
        void* target_snapshot = nullptr;
        if (target_ssm) {
            snapshots.init(target_ssm);
            target_snapshot = snapshots.alloc(target_ssm);
        }
        std::vector<int32_t> input, row_ids;
        std::vector<float> rows;
        int start = prompt_prefix;
        while (start + 1 < n) {
            const size_t sync_end = static_cast<size_t>(start + 1);
            if (shortlist_synced < sync_end) {
                executor_->note_mtp_shortlist_tokens(
                    *mtp, std::span<const int32_t>(tokens).subspan(shortlist_synced, sync_end - shortlist_synced));
                shortlist_synced = sync_end;
            }
            const int max_d = std::min(batch_limit - 1, std::max(0, (n - 2) - start));
            input.assign(1, tokens[static_cast<size_t>(start)]);
            bool pending_mtp_kv_written = false;
            for (int i = 0; i < max_d; ++i) {
                (void)executor_->mtp_step(ctx, *mtp, start + i, input.back(), i != 0, use_fused, *verify);
                if (i == 0) pending_mtp_kv_written = true;
                const auto [proposal, confidence] = executor_->read_mtp(ctx, *mtp);
                if (spec_p_min > 0.f && confidence < spec_p_min) break;
                input.push_back(proposal);
            }
            const int proposed = static_cast<int>(input.size()) - 1;
            spec_proposed += proposed;
            if (proposed > 0 && target_snapshot) sessions_->save_recurrent(ctx, target_snapshot);
            executor_->verify_cuda(ctx, input, start, use_fused, rows, row_ids, false, false, verify.get());
            int accepted_count = 0;
            for (int i = 0; i <= proposed; ++i) {
                if (start + 1 + i >= n) break;
                const float* row = rows.data() + static_cast<size_t>(i) * static_cast<size_t>(cfg_.vocab_size);
                const int32_t target_tok = tokens[static_cast<size_t>(start + 1 + i)];
                total_nll += compute_token_nll(row, cfg_.vocab_size, target_tok);
                ++scored;
                ++decode_steps;
                if (i == proposed) break;
                const bool accepted = (input[static_cast<size_t>(i + 1)] == target_tok);
                spec_accepted += accepted ? 1 : 0;
                accepted_count += accepted ? 1 : 0;
                if (!accepted) break;
            }
            const int kept = start + 1 + accepted_count;
            if (replay_records && proposed > 0)
                executor_->fold_verified_recurrence(ctx, *verify, kept - start);
            if (kept < start + proposed + 1) {
                sessions_->truncate(kept);
                if (target_snapshot) {
                    sessions_->restore_recurrent(ctx, target_snapshot);
                    executor_->execute_prefill_chunks(ctx, input.data(), kept - start, start,
                                                      use_fused, nullptr, nullptr, false);
                }
            }
            executor_->commit_mtp_rows(ctx, *verify, std::span(input).first(static_cast<size_t>(kept - start)),
                                      start, pending_mtp_kv_written, use_fused);
            start = kept;
        }
    }

    ctx.synchronize();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EvalPplResult out;
    out.tokens = scored;
    out.mean_nll = scored > 0 ? total_nll / static_cast<double>(scored) : 0.0;
    out.ppl = std::exp(out.mean_nll);
    out.tok_s = secs > 0.0 ? static_cast<double>(decode_steps) / secs : 0.0;
    out.mtp_accept_pct = spec_proposed > 0
        ? 100.0 * static_cast<double>(spec_accepted) / static_cast<double>(spec_proposed)
        : 0.0;
    out.vram_hit_pct = counters.total > 0
        ? 100.0 * static_cast<double>(counters.vram) / static_cast<double>(counters.total)
        : 0.0;
    if (const auto& p = weights_->placement(); p && p->l1_expert_slots > 0) {
        out.l1_slots = p->l1_expert_slots;
    } else {
        for (const auto& ml : weights_->moe_layers()) out.l1_slots += ml.cfg.gpu_resident_experts;
    }
    return out;
}

}  // namespace fusionrt
#endif
