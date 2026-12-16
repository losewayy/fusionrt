#pragma once

#include "cuda_trunk_policy.h"
#include "cuda_weights.h"
#include "draft_provider.h"
#include "gdn_replay_records.h"
#include "../cuda/qwen4_prefill_policy.h"

namespace fusionrt {

// Append known prompt tokens on the verifier path. There is no acceptance
// decision: all rows contribute to recurrent state. A terminal span projects
// just its last row; intermediate spans never project the language head.
template<class Embed>
void append_verified_prompt(CudaContext& ctx, CudaModelWeights& weights, CudaSessionManager& sessions,
                            DraftProvider* draft, Tensor& logits, int pos, std::span<const int32_t> input,
                            Embed&& embed, bool terminal) {
    auto& arena = ctx.scratch_arena();
    auto restore = arena.scoped_rewind();
    const int n = static_cast<int>(input.size());
    const int H = static_cast<int>(weights.embeddings().shape[1]);
    GdnReplay gdn(ctx, weights.gdn_layers(), n);
    auto replay = make_layered_trunk_replay(ctx, weights, n);
    struct Reset {
        CudaContext& ctx;
        int rows;
        ~Reset() { ctx.set_mmq_crossover_m(rows); }
    } reset{ctx, ctx.mmq_crossover_m()};
    ctx.set_mmq_crossover_m(qwen4_prefill::kMixedRows + 1); // same DP4A path as verify_cuda
    {
        auto release_body = arena.scoped_rewind();
        Tensor hidden = cuda_scratch(ctx, {n, H});
        embed(hidden);
        const auto observation = draft ? draft->observe(ctx, pos, n) : DraftObservation{};
        execute_layered_trunk(ctx, weights, sessions, hidden, input, logits, n, pos,
            true, terminal, /*all_logits=*/false, /*verify=*/true, nullptr, &gdn, replay.get(),
            nullptr, false, false, nullptr, nullptr, 0, nullptr, 0, draft ? &observation : nullptr);
        ctx.synchronize();
        weights.finish_moe_async_step(ctx, false);
    }
    gdn.fold(ctx, weights.gdn_layers(), sessions.gdn(), n);
    fold_layered_trunk_replay(ctx, weights, sessions, *replay, n);
    if (draft) draft->commit(ctx, pos, n, input);
}

}  // namespace fusionrt
