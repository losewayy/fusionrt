#pragma once

#include "../core/spec_cost.h"
#include "draft_provider.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>

namespace fusionrt {

// Request telemetry accumulates over the entire decode. Price the next
// proposal from the most recent completed verification, including SAM rounds,
// without resetting the dashboard counters or inspecting this round's draws.
class DraftRouteHistory {
public:
    std::optional<float> last_hit_rate() const { return hit_rate_; }

    void observe(int64_t total, int64_t vram) {
        hit_rate_.reset();
        if (total < 0 || vram < 0 || vram > total) {
            total_ = vram_ = 0;
            return;
        }
        const auto routes = total - total_;
        const auto hits = vram - vram_;
        total_ = total;
        vram_ = vram;
        if (routes > 0 && hits >= 0 && hits <= routes)
            hit_rate_ = static_cast<float>(hits) / static_cast<float>(routes);
    }

private:
    int64_t total_ = 0, vram_ = 0;
    std::optional<float> hit_rate_;
};

// Per request. Width includes the pending target token, not just proposals.
class AdaptiveDraft {
public:
    AdaptiveDraft(std::optional<bool> requested, bool partial_offload, int capacity)
        : enabled_(requested.value_or(partial_offload) && partial_offload && capacity >= 2 && capacity <= 7),
          next_sample_count_(std::clamp(capacity, 1, 7)) {}

    static constexpr bool bucket(int width) {
        return width >= 2 && width <= 8 && width % 2 == 0;
    }

    bool enabled() const { return enabled_; }
    void fallback() { enabled_ = false; }
    float mean_accepted() const { return accepted_; }

    void observe(int accepted) {
        // EMA span 8, in draft tokens, not the accept/propose ratio.
        accepted_ += (2.f / 9.f) * (static_cast<float>(accepted) - accepted_);
    }

    // Calibrate confidence -> empirical per-position acceptance rate across
    // 8 confidence buckets. In stochastic mode with block verification, raw
    // top-1 confidence underestimates actual acceptance; online Beta-prior
    // EWMA converges smoothly to true per-bucket acceptance while keeping
    // raw confidence as the cold-start prior.
    void observe_round(std::span<const float> confidences, int accepted) {
        observe(accepted);
        const int n = static_cast<int>(confidences.size());
        const int checked = std::min(n, std::max(0, accepted) + 1);
        constexpr float kDecay = 0.98f;
        for (int i = 0; i < checked; ++i) {
            const float c = confidences[static_cast<size_t>(i)];
            if (!(c >= 0.f && c <= 1.f)) continue;
            const int b = conf_bucket(c);
            const float hit = (i < accepted) ? 1.f : 0.f;
            bucket_hits_[b] = bucket_hits_[b] * kDecay + hit;
            bucket_trials_[b] = bucket_trials_[b] * kDecay + 1.f;
        }
    }

    float calibrated_prob(float conf) const {
        const float clamped = std::clamp(conf, 0.f, 1.f);
        const int b = conf_bucket(clamped);
        const float trials = bucket_trials_[b];
        if (trials <= 0.f) return clamped;
        constexpr float kPriorWeight = 4.f;
        return std::clamp((kPriorWeight * clamped + bucket_hits_[b]) / (kPriorWeight + trials), 0.f, 1.f);
    }

    // Time from proposing through the target result, including any overlap.
    // Ignore first use of each shape (capture), then track steady-state latency
    // via SteadyLatencyEstimator so isolated cold-expert swaps cannot poison a
    // bucket and warmer L1 phases snap down cleanly on re-probe.
    void observe_window(int width, double ms, float l1_hit = -1.f) {
        if (!enabled_ || !bucket(width) || !std::isfinite(ms) || ms <= 0) return;
        auto& cost = costs_[width / 2];
        if (!cost.warm) {
            cost.warm = true;
            return;
        }
        cost.est.observe(ms, round_, l1_hit);
    }

    int proposals(std::span<const DraftToken> path, std::optional<float> recent_hit, bool sampling = false) {
        ++round_;
        const int available = static_cast<int>(path.size());
        // No route observation yet: bootstrap with the largest legal graph
        // bucket. Only a measured zero means that every expert was cold.
        if (!recent_hit) {
            const int initial = enabled_ && available > 0 && available % 2 == 0 ? available - 1 : available;
            next_sample_count_ = initial;
            return initial;
        }
        const float l1_hit = *recent_hit;
        int selected = choose(path, l1_hit);
        if (enabled_ && l1_hit < 1.f && available >= 2 && available <= 7) {
            std::array<double, 8> useful{};
            double prefix = 1.0;
            double acc_useful = 1.0;
            bool all_valid = true;
            for (int k = 1; k <= available; ++k) {
                const float raw = path[static_cast<size_t>(k - 1)].confidence;
                if (!(raw >= 0.f && raw <= 1.f)) {
                    all_valid = false;
                    break;
                }
                prefix *= calibrated_prob(raw);
                acc_useful += prefix;
                useful[static_cast<size_t>(k)] = acc_useful;
            }
            if (all_valid) {
                // A high hit rate makes extra CPU transfers cheap, but does not
                // eliminate GPU work. Compare measured throughput across all legal
                // even buckets up to available so a narrow L1 heuristic cannot trap
                // decoding when a wider bucket already measured faster.
                double best_rate = 0.0;
                int best_measured_i = 0;
                for (int i = 1; i <= available; i += 2) {
                    if (!bucket(i + 1)) continue;
                    const double ms = (i == 1)
                        ? pair_ms()
                        : costs_[static_cast<size_t>((i + 1) / 2)].median();
                    if (ms > 0.0) {
                        const double rate = useful[static_cast<size_t>(i)] / ms;
                        if (rate >= best_rate) {
                            best_rate = rate;
                            best_measured_i = i;
                        }
                    }
                }
                if (best_measured_i > 0) {
                    const double sel_ms = bucket(selected + 1)
                        ? (selected == 1 ? pair_ms() : costs_[static_cast<size_t>((selected + 1) / 2)].median())
                        : 0.0;
                    const bool explore_selected =
                        selected != best_measured_i && bucket(selected + 1) && sel_ms <= 0.0;
                    if (!explore_selected) {
                        int timed = best_measured_i;
                        // If timed pricing picked a narrower bucket than available
                        // because a wider bucket was priced during a colder phase
                        // (e.g. initial topic expert swap), schedule a single bounded
                        // re-probe once L1 warms or the stale measurement ages out.
                        if (timed < available && round_ >= last_reprobe_round_ + 4) {
                            for (int i = timed + 2; i <= available; i += 2) {
                                if (!bucket(i + 1)) continue;
                                const size_t idx = static_cast<size_t>((i + 1) / 2);
                                auto& c = costs_[idx];
                                if (c.est.measured &&
                                    c.est.needs_reprobe(round_, l1_hit, /*max_age=*/20) &&
                                    (reprobe_sent_round_[idx] == 0 || round_ >= reprobe_sent_round_[idx] + 16)) {
                                    c.est.mark_stale();
                                    reprobe_sent_round_[idx] = round_;
                                    last_reprobe_round_ = round_;
                                    timed = i;
                                    break;
                                }
                            }
                        }
                        selected = timed;
                    }
                }
            }
        }
        // A sampled path conditions later rows on earlier random draws. Using
        // its confidence to truncate that same path would bias rejection sampling,
        // so apply both heuristic and measured-cost decisions with a 1-round lag.
        if (!sampling || !enabled_ || !(l1_hit < 1.f)) return selected;
        // Parallel, unconditioned block scores can safely price this very window.
        if (std::all_of(path.begin(), path.end(), [](const DraftToken& t) { return t.pre_sample_confidence; }))
            return selected;
        const int previous = next_sample_count_;
        next_sample_count_ = selected;
        return std::min(previous, static_cast<int>(path.size()));
    }

private:
    static int conf_bucket(float conf) {
        return std::clamp(static_cast<int>(conf * 8.f), 0, 7);
    }

    int choose(std::span<const DraftToken> path, float l1_hit) const {
        const int available = static_cast<int>(path.size());
        if (!enabled_ || available < 2 || available > 7 || !(l1_hit < 1.f)) return available;

        // Trade expected committed rows against additional cold expert work.
        // A round always pays for the draft and the anchor; beyond the anchor
        // charge one row per cold fraction, discounted for longer recent runs.
        const float cold = 1.f - std::clamp(l1_hit, 0.f, 1.f);
        const float marginal = cold / (1.f + accepted_);
        float prefix = 1.f, useful = 1.f, best = 0.f;
        int count = 1;
        for (int k = 1; k <= available; ++k) {
            const float raw = path[k - 1].confidence;
            if (!(raw >= 0.f && raw <= 1.f)) return available;
            prefix *= calibrated_prob(raw);
            useful += prefix;
            if (!bucket(k + 1)) continue;
            const float gain = useful / (1.f + marginal * k);
            if (gain >= best) {
                count = k;
                best = gain;
            }
        }
        return count;
    }

    struct WindowCost {
        bool warm = false;
        SteadyLatencyEstimator est;
        double median() const { return est.estimate(); }
    };
    std::array<WindowCost, 5> costs_{};
    std::array<uint64_t, 5> reprobe_sent_round_{};
    uint64_t round_ = 0;
    uint64_t last_reprobe_round_ = 0;
    // A two-row graph normally runs just at the tail and may never see
    // a second use. Bootstrap it from the nearest measured slope, bounding
    // the initial estimate by proportional work. Once replayed, only actual
    // two-row times count. Do not issue any extra window just to probe.
    double pair_ms() const {
        if (const auto ms = costs_[1].median(); ms > 0) return ms;
        const double four = costs_[2].median();
        if (four <= 0) return 0;
        for (int shape = 3; shape <= 4; ++shape) {
            const double high = costs_[static_cast<size_t>(shape)].median();
            if (high > four) {
                // Clamp steep slopes (which imply negative fixed cost) instead of
                // returning 0 so M=2 remains priceable without underpricing fixed
                // draft/dense/attention overhead or breaking existing M=4 preference.
                const double est = four - (high - four) / (shape - 2);
                return std::clamp(est, 0.60 * four, 0.85 * four);
            }
        }
        return 0.60 * four;
    }

    bool enabled_;
    int next_sample_count_ = 7;
    float accepted_ = 3.f;
    std::array<float, 8> bucket_hits_{};
    std::array<float, 8> bucket_trials_{};
};

}  // namespace fusionrt
