#pragma once

#include "fusionrt/sampler.h"
#include <algorithm>
#include <cstdint>
#include <random>
#include <span>

namespace fusionrt {

// Standard token-level lossless speculative rejection sampling.
inline int32_t verify_sample(const Sampler::Distribution& target, const Sampler::Distribution& draft,
                             int32_t proposal, std::mt19937_64& rng) {
    const auto probability = [](const Sampler::Distribution& distribution, int32_t id) {
        const auto it = std::lower_bound(distribution.begin(), distribution.end(), id,
                                         [](const auto& entry, int32_t token) { return entry.second < token; });
        return it == distribution.end() || it->second != id ? 0.0 : it->first;
    };
    const auto candidate = std::find_if(target.begin(), target.end(),
                                        [proposal](const auto& entry) { return entry.second == proposal; });
    if (candidate != target.end() &&
        std::generate_canonical<double, 53>(rng) * probability(draft, proposal) < candidate->first)
        return proposal;

    // A point-mass lookup proposal uses the same residual rule as a draft model.
    Sampler::Distribution residual;
    residual.reserve(target.size());
    for (const auto& [weight, id] : target) {
        const double difference = weight - probability(draft, id);
        if (difference > 0) residual.emplace_back(difference, id);
    }
    if (residual.empty()) return Sampler::draw(target, rng);
    return Sampler::draw(residual, rng);
}

struct BlockVerifyResult {
    int accepted = 0;      // Number of accepted draft tokens in [0, drafts.size()]
    int32_t next_token = -1;  // Replacement token (if accepted < L) or bonus token (if accepted == L)
};

// Lossless Block Verification (Sun et al., ICLR 2025, Algorithm 2).
// Evaluates joint prefix acceptance across `drafts` so a dip at an earlier
// position can be rescued by strong agreement at later positions while keeping
// the joint output distribution mathematically identical to `target_dists`.
// Preconditions:
//   - target_dists.size() == drafts.size() + 1
//   - draft_dists.size() == drafts.size()
//   - each draft_dists[i] is sorted ascending by token ID (second).
inline BlockVerifyResult verify_block_sample(std::span<const Sampler::Distribution> target_dists,
                                             std::span<const Sampler::Distribution> draft_dists,
                                             std::span<const int32_t> drafts,
                                             std::mt19937_64& rng) {
    const size_t L = drafts.size();
    const auto prob_sorted = [](const Sampler::Distribution& d, int32_t id) {
        const auto it = std::lower_bound(d.begin(), d.end(), id,
                                         [](const auto& entry, int32_t token) { return entry.second < token; });
        return it == d.end() || it->second != id ? 0.0 : it->first;
    };
    const auto prob_target = [](const Sampler::Distribution& d, int32_t id) {
        for (const auto& [w, tok] : d) {
            if (tok == id) return w;
        }
        return 0.0;
    };

    double accept_prob = 1.0;
    int best_accepted = 0;
    int32_t best_token = -1;
    bool have_best = false;
    Sampler::Distribution residual;

    for (size_t i = 0; i <= L; ++i) {
        residual.clear();
        const auto& p = target_dists[i];
        residual.reserve(p.size());
        double res_mass = 0.0;
        if (i < L) {
            const auto& q = draft_dists[i];
            for (const auto& [pw, id] : p) {
                const double diff = accept_prob * pw - prob_sorted(q, id);
                if (diff > 0.0) {
                    residual.emplace_back(diff, id);
                    res_mass += diff;
                }
            }
        } else {
            for (const auto& [pw, id] : p) {
                const double diff = accept_prob * pw;
                if (diff > 0.0) {
                    residual.emplace_back(diff, id);
                    res_mass += diff;
                }
            }
        }
        const double keep_prev = have_best ? std::max(0.0, 1.0 - accept_prob) : 0.0;
        const double total_w = res_mass + keep_prev;
        if (res_mass > 0.0 && total_w > 0.0) {
            double u = std::generate_canonical<double, 53>(rng) * total_w;
            if (u < res_mass) {
                int32_t picked = residual.back().second;
                for (const auto& [w, id] : residual) {
                    u -= w;
                    if (u < 0.0) {
                        picked = id;
                        break;
                    }
                }
                best_accepted = static_cast<int>(i);
                best_token = picked;
                have_best = true;
            }
        }
        if (i == L) break;
        const double px = prob_target(p, drafts[i]);
        const double qx = prob_sorted(draft_dists[i], drafts[i]);
        if (qx <= 0.0 || px <= 0.0) {
            accept_prob = 0.0;
            break;
        }
        accept_prob = std::min(1.0, accept_prob * (px / qx));
    }

    if (!have_best) {
        // Guard against floating-point cancellation when p == q everywhere.
        best_accepted = 0;
        best_token = Sampler::draw(target_dists[0], rng);
    }
    return {best_accepted, best_token};
}

}  // namespace fusionrt
