#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>

#include "sam_draft.h"
#include "fusionrt/sampler.h"
#include <span>
#include <vector>

namespace fusionrt {

// Exact lossless single-token speculative acceptance probability sum_x min(P(x), Q(x)).
// Precondition: `draft` is sorted ascending by token ID (second).
inline double distribution_overlap(const Sampler::Distribution& target,
                                   const Sampler::Distribution& draft) {
    if (target.empty() || draft.empty()) return 0.0;
    double overlap = 0.0;
    for (const auto& [pw, id] : target) {
        if (!(pw > 0.0)) continue;
        const auto it = std::lower_bound(
            draft.begin(), draft.end(), id,
            [](const auto& entry, int32_t tok) { return entry.second < tok; });
        if (it != draft.end() && it->second == id && it->first > 0.0) {
            overlap += std::min(pw, it->first);
        }
    }
    return std::clamp(overlap, 0.0, 1.0);
}

// Online counterfactual draft temperature adapter for lossless stochastic speculative decoding.
// Evaluates exact overlap sum_x min(P(x), Q_tau(x)) across candidate temperature scales on
// verified target positions (updated after verification -> 1-round lag -> zero bias to P).
class DraftTemperatureAdapter {
public:
    static constexpr size_t kNumScales = 7;
    static constexpr std::array<float, kNumScales> kScales = {
        0.30f, 0.45f, 0.60f, 0.75f, 0.88f, 1.00f, 1.15f
    };
    static constexpr size_t kNeutralIndex = 5;  // 1.00f

    void reset() {
        mean_overlap_.fill(0.0);
        observations_ = 0;
        active_ = kNeutralIndex;
        challenger_ = kNeutralIndex;
    }

    float scale() const { return kScales[active_]; }
    size_t observations() const { return observations_; }
    double expected_overlap() const { return observations_ > 0 ? mean_overlap_[active_] : 0.0; }

    // Observe a verified position using exact pre-softmax top-k draft logits when available,
    // or rescaled post-chain draft probabilities otherwise. Returns realized overlap sum min(P, Q_active).
    double observe(const Sampler::Distribution& target,
                   const Sampler::Distribution& active_draft,
                   const SamplingParams& target_params,
                   std::span<const float> draft_scores = {},
                   std::span<const int32_t> draft_ids = {}) {
        const double realized = distribution_overlap(target, active_draft);
        if (target.empty() || !(target_params.temperature > 0.0f)) return realized;

        const bool have_logits = !draft_scores.empty() && draft_scores.size() == draft_ids.size();
        const float active_scale = kScales[active_];

        auto target_prob = [&](int32_t id) -> double {
            for (const auto& [pw, tid] : target) {
                if (tid == id) return pw;
            }
            return 0.0;
        };

        std::array<double, kNumScales> step_overlap{};
        if (have_logits) {
            const size_t k = std::min(draft_scores.size(), size_t{256});
            std::array<std::pair<double, int32_t>, 256> cand{};
            size_t valid = 0;
            for (size_t i = 0; i < k; ++i) {
                const int32_t id = draft_ids[i];
                const float sc = draft_scores[i];
                if (id >= 0 && std::isfinite(sc)) {
                    cand[valid++] = {static_cast<double>(sc), id};
                }
            }
            if (valid == 0) return realized;
            std::sort(cand.begin(), cand.begin() + valid,
                      [](const auto& a, const auto& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
            if (target_params.top_k > 0)
                valid = std::min(valid, static_cast<size_t>(target_params.top_k));
            const double best = cand[0].first;
            std::array<double, 256> w{};
            for (size_t s = 0; s < kNumScales; ++s) {
                const double eff_t = std::max(1e-4, static_cast<double>(target_params.temperature) * kScales[s]);
                const double inv_t = 1.0 / eff_t;
                double mass = 0.0;
                for (size_t i = 0; i < valid; ++i) {
                    w[i] = (cand[i].first == best) ? 1.0 : std::exp((cand[i].first - best) * inv_t);
                    mass += w[i];
                }
                const double cutoff = mass * static_cast<double>(target_params.top_p);
                size_t kept = 0;
                double retained = 0.0;
                do {
                    retained += w[kept++];
                } while (kept < valid && retained < cutoff && w[kept] >= static_cast<double>(target_params.min_p));
                double ov = 0.0;
                if (retained > 0.0) {
                    const double inv_r = 1.0 / retained;
                    for (size_t i = 0; i < kept; ++i) {
                        const double p = target_prob(cand[i].second);
                        if (p > 0.0) ov += std::min(p, w[i] * inv_r);
                    }
                }
                step_overlap[s] = std::clamp(ov, 0.0, 1.0);
            }
        } else {
            if (active_draft.empty()) return realized;
            const size_t n = std::min(active_draft.size(), size_t{256});
            std::array<std::pair<double, int32_t>, 256> sorted{};
            size_t valid = 0;
            for (size_t i = 0; i < n; ++i) {
                if (active_draft[i].first > 0.0) sorted[valid++] = active_draft[i];
            }
            if (valid == 0) return realized;
            std::sort(sorted.begin(), sorted.begin() + valid,
                      [](const auto& a, const auto& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
            const double q0 = sorted[0].first;
            std::array<double, 256> w{};
            for (size_t s = 0; s < kNumScales; ++s) {
                if (s == active_) {
                    step_overlap[s] = realized;
                    continue;
                }
                const double beta = static_cast<double>(active_scale) / static_cast<double>(kScales[s]);
                double mass = 0.0;
                for (size_t i = 0; i < valid; ++i) {
                    w[i] = std::pow(sorted[i].first / q0, beta);
                    mass += w[i];
                }
                const double cutoff = mass * static_cast<double>(target_params.top_p);
                size_t kept = 0;
                double retained = 0.0;
                do {
                    retained += w[kept++];
                } while (kept < valid && retained < cutoff && w[kept] >= static_cast<double>(target_params.min_p));
                double ov = 0.0;
                if (retained > 0.0) {
                    const double inv_r = 1.0 / retained;
                    for (size_t i = 0; i < kept; ++i) {
                        const double p = target_prob(sorted[i].second);
                        if (p > 0.0) ov += std::min(p, w[i] * inv_r);
                    }
                }
                step_overlap[s] = std::clamp(ov, 0.0, 1.0);
            }
        }

        ++observations_;
        const double alpha = observations_ <= 12 ? (1.0 / static_cast<double>(observations_)) : 0.08;
        for (size_t s = 0; s < kNumScales; ++s) {
            mean_overlap_[s] = observations_ == 1 ? step_overlap[s]
                                                  : std::lerp(mean_overlap_[s], step_overlap[s], alpha);
        }
        if (observations_ >= 3) {
            size_t best_s = active_;
            double best_v = mean_overlap_[active_];
            for (size_t s = 0; s < kNumScales; ++s) {
                if (mean_overlap_[s] > best_v) {
                    best_v = mean_overlap_[s];
                    best_s = s;
                }
            }
            if (best_s != active_ && best_v > mean_overlap_[active_] + 0.004) {
                if (challenger_ == best_s) {
                    active_ = best_s;
                } else {
                    challenger_ = best_s;
                }
            } else {
                challenger_ = active_;
            }
        }
        return realized;
    }

private:
    std::array<double, kNumScales> mean_overlap_{};
    size_t observations_ = 0;
    size_t active_ = kNeutralIndex;
    size_t challenger_ = kNeutralIndex;
};

inline bool prefix_restore_worthwhile(double restore_ms, double recompute_ms) {
    return restore_ms >= 0 && std::isfinite(recompute_ms) && restore_ms < recompute_ms;
}

// Compare only validated donors. Until a cold prefill and the required
// transfer rates are known, use the number of reusable tokens directly.
// Complete cached logits avoid replaying the final row with different math.
inline auto prefix_reuse_rank(int tokens, bool cached_logits, bool append,
                              double restore_ms, double prefill_ms_per_token) {
    const double charge = prefill_ms_per_token > 0 && std::isfinite(restore_ms)
        ? restore_ms / prefill_ms_per_token : 0;
    return std::tuple(cached_logits, tokens - charge, append, tokens);
}

inline double prefix_copy_ms(std::size_t bytes, std::size_t copies, double gbps, double latency_us) {
    if (bytes == 0) return 0;
    if (gbps <= 0) return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / (gbps * 1e6) + copies * latency_us / 1000;
}

// Unified steady-state verification latency estimator shared across MTP, FastMTP,
// DFlash 2, and External Draft. Distinguishes transient resource waits (cold expert
// swaps, SSD page faults, CUDA Graph capture, GPU clock ramp) from steady-state
// compute cost:
//   - Compute latency has a physical lower bound, whereas resource stalls are
//     one-sided upward outliers -> fast downward recovery, Huber-clamped upward
//     spike damping (a single stall shifts steady state by <=4%, while sustained
//     slower timings still converge).
//   - Tracks sample age (round) and optional L1 hit fraction so stale measurements
//     from a colder phase or earlier request automatically rescale / re-probe.
struct SteadyLatencyEstimator {
    double mean = 0.0;
    bool measured = false;
    bool stale = false;
    uint64_t last_round = 0;
    float last_l1_hit = -1.f;
    std::array<double, 3> recent{};
    int recent_count = 0;
    int consecutive_high = 0;

    void reset() noexcept { *this = {}; }

    void mark_stale() noexcept {
        if (measured) stale = true;
    }

    void rescale(double factor) noexcept {
        if (!measured || !(factor > 0.0) || !std::isfinite(factor)) return;
        mean *= factor;
        const int n = std::min(recent_count, 3);
        for (int i = 0; i < n; ++i) recent[static_cast<size_t>(i)] *= factor;
    }

    void observe(double ms, uint64_t round = 0, float l1_hit = -1.f, bool fast_warm_drop = true) noexcept {
        if (!std::isfinite(ms) || ms <= 0.0) return;
        const bool was_stale = stale || (measured && round > last_round + 20);
        const bool l1_warmed = measured && l1_hit >= 0.f && last_l1_hit >= 0.f &&
                               (l1_hit - last_l1_hit >= 0.08f);

        if (!measured || (fast_warm_drop && (was_stale || l1_warmed) && (ms <= mean || l1_warmed))) {
            mean = ms;
            recent = {ms, 0.0, 0.0};
            recent_count = 1;
            consecutive_high = 0;
            measured = true;
            stale = false;
            last_round = round;
            if (l1_hit >= 0.f) last_l1_hit = l1_hit;
            return;
        }

        recent[2] = recent[1];
        recent[1] = recent[0];
        recent[0] = ms;
        recent_count = std::min(recent_count + 1, 3);

        if (was_stale) {
            const double clamped = std::min(ms, 2.0 * mean);
            const double alpha = (ms > 1.8 * mean) ? 0.12 : 0.40;
            mean = std::lerp(mean, clamped, alpha);
            consecutive_high = (ms > 1.5 * mean) ? 1 : 0;
        } else if (fast_warm_drop && ms < mean) {
            consecutive_high = 0;
            if (ms < 0.55 * mean) {
                mean = ms;
            } else {
                const double alpha = (ms < 0.72 * mean) ? 0.75 : 0.45;
                mean = std::lerp(mean, ms, alpha);
            }
        } else if (ms > 1.50 * mean) {
            ++consecutive_high;
            if (consecutive_high == 1) {
                // Isolated transient stall (e.g. cold expert swap or OS hiccup):
                // Huber-clamp influence so one spike cannot blacklist a width.
                const double clamped = std::min(ms, 2.0 * mean);
                mean = std::lerp(mean, clamped, 0.04);
            } else {
                mean = std::lerp(mean, ms, 0.28);
            }
        } else {
            consecutive_high = 0;
            mean = std::lerp(mean, ms, 0.22);
        }
        stale = false;
        last_round = round;
        if (l1_hit >= 0.f) last_l1_hit = l1_hit;
    }

    double estimate() const noexcept {
        if (!measured) return 0.0;
        if (recent_count >= 3) {
            const double med = std::clamp(recent[0], std::min(recent[1], recent[2]),
                                          std::max(recent[1], recent[2]));
            return std::min(mean, med) * 0.5 + mean * 0.5;
        }
        return mean;
    }

    bool needs_reprobe(uint64_t round, float l1_hit = -1.f, uint64_t max_age = 20) const noexcept {
        if (!measured) return false;
        if (stale) return true;
        if (round > last_round + max_age) return true;
        if (l1_hit >= 0.f && last_l1_hit >= 0.f && (l1_hit - last_l1_hit >= 0.08f) &&
            round >= last_round + 4) {
            return true;
        }
        return false;
    }
};

class MtpDepthController {
public:
    static constexpr int max_depth = 7;

    // Resolve the auto sentinel before sizing rollback buffers. Fixed external
    // drafts may support more rows than the adaptive controller can price.
    static constexpr int proposal_cap(int requested, bool adaptive) {
        return requested == 0 ? max_depth : adaptive ? std::min(requested, max_depth) : requested;
    }

    // Separate drafts start cold on each request. The target emits the first
    // token from prompt logits. Auto then times one ordinary decode, whose
    // input the draft must catch up before it can propose. The verifier needs
    // one more output position for the bonus; the draft does not write it.
    struct ExternalRoom { bool context, output; };
    static constexpr ExternalRoom external_room(int rows_left, int outputs, bool adaptive) {
        const int calibration = adaptive ? 1 : 0;
        return {rows_left > calibration, outputs > calibration + 2};
    }

    // Acceptance at depth d is conditional on reaching that proposal.
    void observe_acceptance(int depth, double probability) {
        if (depth >= 1 && depth <= max_depth) acceptance_[depth - 1].observe(probability);
    }
    void observe_verify(int width, double ms) {
        if (width < 1 || width > max_depth + 1 || !std::isfinite(ms) || ms <= 0) return;
        auto& cost = verify_[width - 1];
        // A width switch can include graph preparation. Replace its provisional
        // estimate with the first consecutive replay, then track steady state.
        if (previous_width_ == width && !replayed_[width - 1]) {
            const double old_mean = cost.measured ? cost.mean : 0.0;
            cost.reset();
            cost.observe(ms, rounds_);
            replayed_[width - 1] = true;
            if (old_mean > 0.0) rescale_other_widths(width - 1, ms / old_mean);
        } else if (!replayed_[width - 1] || previous_width_ == width) {
            const double old_mean = (replayed_[width - 1] && previous_width_ == width && cost.measured)
                ? cost.mean : 0.0;
            cost.observe(ms, rounds_);
            if (old_mean > 0.0) rescale_other_widths(width - 1, ms / old_mean);
        }
        previous_width_ = width;
    }
    void observe_draft(double ms) { draft_.add(ms, true); }
    void observe_draft_state(double ms) { draft_state_.add(ms, true); }
    void observe_catchup(int rows, double ms) { if (rows > 0) catchup_.add(ms / rows, true); }
    void observe_rewind(int kept_rows, double ms) {
        if (kept_rows >= 0 && kept_rows <= max_depth) {
            rewind_[kept_rows].add(ms, true);
            typical_rewind_.add(ms, true);
        }
    }

    int best_depth(int cap, int catchup_rows = 0) const {
        return select(cap, catchup_rows, false);
    }

private:
    void rescale_other_widths(int updated_idx, double raw_ratio) noexcept {
        if (!std::isfinite(raw_ratio) || !(raw_ratio > 0.0)) return;
        const double ratio = std::clamp(raw_ratio, 0.55, 1.50);
        if (std::abs(ratio - 1.0) <= 0.03) return;
        const double warm_scale = std::lerp(1.0, std::clamp(ratio, 0.80, 1.25), 0.12);
        const double stale_scale = std::lerp(1.0, ratio, 0.65);
        for (int j = 0; j <= max_depth; ++j) {
            if (j == updated_idx || !verify_[j].measured) continue;
            verify_[j].rescale(verify_[j].stale ? stale_scale : warm_scale);
        }
    }
    int select(int cap, int catchup_rows, bool explore) const {
        cap = std::clamp(cap, 0, max_depth);
        int best = 0;
        double best_rate = 0;
        double survival = 1;
        double conditional = 0.5;
        double accepted = 0;
        double expected_rewind = 0;
        double min_target_ms = std::numeric_limits<double>::infinity();
        for (int k = 0; k <= cap; ++k) {
            if (k > 0) {
                const auto& p = acceptance_[k - 1];
                // Hierarchical Empirical-Bayes shrinkage: depth 1 uses cold prior 0.5
                // (weight 1.0); deeper positions shrink sparse observations toward the
                // shallower conditional rate (weight 1.5) so a single unlucky miss at
                // depth 2 cannot poison depths 2..7.
                const double prior = k == 1 ? 0.5 : std::min(conditional, 0.90);
                if (p.measured) {
                    // Continuous probabilities (e.g. Rao-Blackwellized overlap) already
                    // represent expected rates and do not need cold 0.5 shrinkage; binary
                    // {0, 1} outcomes use hierarchical Beta shrinkage so one miss at depth 2
                    // does not poison deeper widths.
                    const double w_prior = p.has_continuous ? 0.0 : (k == 1 ? 1.0 : 3.0);
                    conditional = (w_prior * prior + p.samples * p.mean) / (w_prior + p.samples);
                } else if (explore && !verify_[k].measured) {
                    conditional = std::min(prior, 0.5 * (prior + 0.5));
                } else {
                    conditional = prior;
                }
                const double next_survival = survival * conditional;
                const auto& rewind = rewind_[k];
                expected_rewind += (survival - next_survival) * (rewind.measured ? rewind.mean : typical_rewind_.mean);
                survival = next_survival;
                accepted += survival;
            }
            if (k && !draft_.measured) break;
            // A shared weight read can cover several proposals, and hardware
            // alignment/vectorization (e.g. 256-bit sector loads at M>=5 or
            // Tensor Core MMA thresholds) can make wider widths faster than
            // narrower cliffs. Price untried widths optimistically at the
            // lowest measured verify latency floor while charging full draft
            // and rewind cost so non-monotonic optima are discovered in 1 probe.
            double target_ms = 0;
            if (verify_[k].measured) {
                target_ms = verify_[k].estimate();
                min_target_ms = std::min(min_target_ms, target_ms);
            } else if (explore && !attempted_[k] && std::isfinite(min_target_ms) && min_target_ms > 0) {
                target_ms = min_target_ms;
            } else {
                continue;
            }
            const double draft_ms = k > 0 ? k * draft_.mean + catchup_rows * catchup_.mean +
                (k > 1 ? draft_state_.mean : 0.0) : 0.0;
            const double ms = draft_ms + target_ms + expected_rewind;
            if (ms <= 0) continue;
            const double rate = (1 + accepted) / ms;
            if (rate > best_rate) {
                best = k;
                best_rate = rate;
            }
        }
        return best;
    }

public:
    // Only numeric device costs survive a request. Acceptance depends on the
    // new prompt; mark cached verify latencies stale so the first warm replay
    // on the new request snaps cleanly and clock shifts rescale stale widths.
    void begin_request(bool predict_widths = false) {
        predict_widths_ = predict_widths;
        acceptance_ = {};
        bool any_replayed = false;
        for (int i = 0; i <= max_depth; ++i) {
            verify_[i].mark_stale();
            any_replayed = any_replayed || replayed_[i];
        }
        previous_width_ = 0;
        incumbent_ = -1;
        pending_ = -1;
        pending_force_ = false;
        attempted_.fill(false);
        refresh_interval_ = any_replayed ? (max_depth + 1) * 2 : (max_depth + 1);
        refresh_at_ = rounds_ + refresh_interval_;
    }

    bool is_probing(int depth) const { return depth >= 0 && pending_ == depth; }

    // If a probe only captured a CUDA graph (discarded by warmup), keep it armed
    // and record previous_width_ so the immediate warm replay updates verify_[depth].
    void retry_probe(int depth) {
        if (depth >= 0 && depth <= max_depth) {
            pending_ = depth;
            pending_force_ = true;
            previous_width_ = depth + 1;
        }
    }

    // The first ordinary step can include pipeline creation. Confirm its
    // price with a consecutive replay when that still leaves a proposal.
    int choose_external_depth(int cap, int catchup_rows) {
        if (cap > 1 && previous_width_ == 1 && !replayed_[0] && !attempted_[1]) return 0;
        return choose_depth(cap, catchup_rows);
    }

    int choose_depth(int cap, int catchup_rows = 0) {
        cap = std::clamp(cap, 0, max_depth);
        if (!cap) return 0;
        ++rounds_;
        // A first call may capture a graph. Retry once, but never spin on
        // unreachable widths when the draft confidence cutoff fires.
        const int retry = pending_;
        const bool force_retry = pending_force_;
        pending_ = -1;
        pending_force_ = false;
        // The draft may capture a graph while the target verifies eagerly.
        // That probe produced acceptance and target timing, but no draft cost.
        // Retry it once before comparing speculation with ordinary decoding.
        if (retry >= 0 && retry <= cap &&
            (force_retry || !verify_[retry].measured ||
             (retry > 0 && acceptance_[0].measured && !draft_.measured))) return retry;
        auto probe = [&](int k, bool force_confirm = false) {
            attempted_[k] = true;
            pending_ = k;
            pending_force_ = force_confirm;
            return k;
        };
        if (!verify_[0].measured && !attempted_[0]) return probe(0);
        if (!acceptance_[0].measured && !attempted_[1]) return probe(1);

        const int best = select(cap, catchup_rows, predict_widths_);
        // A stale draft has to decode its missing prefix before any probe.
        // Even with perfect acceptance and free verification, k proposals
        // yield at most k+1 tokens. If serial draft work alone loses to AR
        // at both endpoints, it loses everywhere (affine difference in k).
        if (best == 0 && catchup_rows > 0 && catchup_.measured && verify_[0].measured) {
            const auto loses = [&](int k) {
                return catchup_rows * catchup_.mean + k * draft_.mean >= (k + 1) * verify_[0].estimate();
            };
            if (loses(1) && loses(cap)) return 0;
        }
        if (!predict_widths_) {
            // Sampled verification also pays for distribution construction
            // and rejection sampling. Retain incremental calibration there.
            if (best > 0 && previous_width_ == best + 1 && !replayed_[best]) return best;
            if (best < cap && !verify_[best + 1].measured && !attempted_[best + 1])
                return probe(best + 1);
        } else {
            if (!verify_[best].measured) return probe(best);
            // A one-step change in the posterior should not cause a round
            // trip through another CUDA graph. Confirm a switch on the next
            // decision; never extend a proposal past the outstanding budget.
            const int current = previous_width_ - 1;
            if (current > 0 && current <= cap && best > 0 && best != current &&
                retry < 0 && incumbent_ == current) {
                incumbent_ = best;
                return current;
            }
            incumbent_ = best;
        }
        // Sparse independent probes can discover a second optimum beyond
        // a latency cliff or refresh widths poisoned by a cold phase.
        if (rounds_ >= refresh_at_) {
            refresh_at_ = rounds_ + refresh_interval_;
            refresh_interval_ = std::min(refresh_interval_ * 2, max_depth * max_depth);
            // Prefer stale/unmeasured widths (especially interior gaps like M=3) first.
            for (int pass = 0; pass < 2; ++pass) {
                for (int offset = 0; offset <= cap; ++offset) {
                    const int k = (next_probe_ + offset) % (cap + 1);
                    if (k == best || (attempted_[k] && !verify_[k].measured)) continue;
                    if (pass == 0 && !verify_[k].needs_reprobe(rounds_, -1.f, 24)) continue;
                    next_probe_ = (k + 1) % (cap + 1);
                    return probe(k, /*force_confirm=*/true);
                }
            }
        }
        return best;
    }

private:
    struct Average {
        double mean = 0;
        bool measured = false;
        void add(double value, bool fast_warm_drop = false) {
            if (!std::isfinite(value) || value < 0) return;
            // Fast-recover when warm steady-state latency drops far below an earlier cold sample,
            // while damping isolated cold-miss spikes so they do not starve speculation.
            if (fast_warm_drop && measured && value < 0.65 * mean) {
                mean = value < 0.50 * mean ? value : std::lerp(mean, value, 0.70);
                return;
            }
            const double alpha = (measured && value > 2.2 * mean) ? 0.04 : 0.22;
            mean = measured ? std::lerp(mean, value, alpha) : value;
            measured = true;
        }
    };
    struct ConditionalRate {
        double mean = 0.5;
        bool measured = false;
        bool has_continuous = false;
        double samples = 0;
        double observations = 0;
        void observe(double value) {
            if (!(value >= 0 && value <= 1)) return;
            // Continuous Rao-Blackwellized probabilities carry much lower variance
            // than binary accept/reject coin flips; give them slightly faster weight.
            const bool is_cont = (value > 0.0 && value < 1.0);
            if (is_cont) has_continuous = true;
            const double w = is_cont ? 1.5 : 1.0;
            observations += w;
            const double next_samples = std::min(samples + w, 1.0 + std::sqrt(1.0 + observations));
            mean = measured ? (mean + (w / next_samples) * (value - mean)) : value;
            samples = next_samples;
            measured = true;
        }
    };
    std::array<ConditionalRate, max_depth> acceptance_{};
    std::array<SteadyLatencyEstimator, max_depth + 1> verify_{};
    Average draft_;
    Average draft_state_;
    Average catchup_;
    std::array<Average, max_depth + 1> rewind_{};
    Average typical_rewind_;
    uint64_t rounds_ = 0;
    int next_probe_ = 2;
    bool predict_widths_ = false;
    int incumbent_ = -1;
    int previous_width_ = 0;
    std::array<bool, max_depth + 1> replayed_{};
    int pending_ = -1;
    bool pending_force_ = false;
    std::array<bool, max_depth + 1> attempted_{};
    uint64_t refresh_at_ = max_depth + 1;
    int refresh_interval_ = max_depth + 1;
};

class SamDraftGate {
public:
    static constexpr int max_draft = 7;
    static constexpr int min_match_dynamic = 4;
    static constexpr int min_match_corpus = 6;

    struct Decision {
        int width = 0;  // Number of proposals, not including the anchor.
        double rate = 0;
        bool probe = false;
    };

    void advance(int steps = 1) {
        if (steps <= 0) return;
        generated_ += static_cast<uint64_t>(steps);
        for (auto& source : sources_) {
            source.cooldown = std::max(0, source.cooldown - steps);
            for (auto& bucket : source.buckets) {
                if (bucket.probes && generated_ >= bucket.refill_at) bucket.probes = 0;
            }
        }
    }
    void observe_ar(double ms) { ar_.add(ms); }
    void observe_lookup(double ms) {
        if (!std::isfinite(ms) || ms < 0) return;
        lookup_.add(ms);
        net_savings_ms_ -= ms;
    }

    Decision choose(SamDraftMatch match, uint64_t suffix, int limit) const {
        if (match.match_len < (match.from_corpus ? min_match_corpus : min_match_dynamic) || ar_.mean <= 0) return {};
        const auto& source = sources_[match.from_corpus];
        if (source.cooldown && (match.match_len < 8 || suffix == source.failed_suffix)) return {};
        if (std::any_of(source.failed_probes.begin(), source.failed_probes.end(), [&](const auto& failed) {
                return failed.suffix == suffix && generated_ < failed.expires;
            })) return {};
        const auto& bucket = source.buckets[bucket_index(match)];
        const auto cap = std::min({match.draft_len, limit, max_draft});
        // Recover request-level lookup/verify losses over a bounded horizon. A
        // poor cold measurement can tighten admission, but not stop exploration.
        const double debt_per_step = std::max(0.0, -net_savings_ms_) / probe_refill_tokens;
        Decision best;
        double survival = 1, accepted = 0;
        for (int k = 1; k <= cap; ++k) {
            survival *= bucket.acceptance[k - 1].mean;
            accepted += survival;
            if (verify_[k - 1].mean <= 0 || !bucket.acceptance[0].measured) continue;
            const double rate = (1 + accepted) / (verify_[k - 1].mean + lookup_.mean + debt_per_step);
            if (rate > minimum_rate() && rate > best.rate) best = {k, rate, false};
        }
        const size_t probe_budget = match.match_len <= 5 ? 1 : bucket.probe_suffixes.size();
        if (cap <= 0 || bucket.probes >= probe_budget ||
            std::find(bucket.probe_suffixes.begin(), bucket.probe_suffixes.begin() + bucket.probes, suffix) !=
                bucket.probe_suffixes.begin() + bucket.probes) return best;

        int probe = match.match_len < 8 ? std::min(3, cap) : cap;
        if (bucket.probes != 0 && probe == bucket.last_probe_width) {
            // Sample a different width directly; there is no sequential ramp.
            // Sample the 4-row graph regime after a wider eager probe.
            if (match.match_len >= 8 && probe > 3) probe = 3;
            else if (match.match_len < 8 && cap > probe && best.width) probe = cap;
            else if (probe > 1) probe = (probe + 1) / 2;
            else return best;
        }
        if (probe != best.width && (!best.width || !verify_[probe - 1].measured))
            return {probe, best.rate, true};
        return best;
    }

    void observe_verify(SamDraftMatch match, uint64_t suffix, Decision decision,
                        int accepted, int checked, double ms) {
        if (decision.width <= 0 || decision.width > max_draft || !(ms > 0) || !std::isfinite(ms)) return;
        auto& source = sources_[match.from_corpus];
        auto& bucket = source.buckets[bucket_index(match)];
        auto& verify = verify_[decision.width - 1];
        // A warm retry should not keep paying the first probe's capture/miss spike.
        if (decision.probe && ms < verify.mean / 2) verify = {};
        verify.add(ms);
        net_savings_ms_ += (1 + accepted) * ar_.mean - ms;
        for (int i = 0; i < std::min(checked, decision.width); ++i)
            bucket.acceptance[i].add(i < accepted ? 1.0 : 0.0);
        if (decision.probe && bucket.probes < bucket.probe_suffixes.size()) {
            if (!bucket.probes) bucket.refill_at = generated_ + probe_refill_tokens;
            bucket.probe_suffixes[bucket.probes++] = suffix;
            bucket.last_probe_width = decision.width;
        }
        if (!accepted || (1 + accepted) / (ms + lookup_.mean) <= minimum_rate()) {
            if (decision.probe) {
                auto entry = std::min_element(source.failed_probes.begin(), source.failed_probes.end(),
                    [](const auto& a, const auto& b) { return a.expires < b.expires; });
                *entry = {suffix, generated_ + failed_probe_ttl};
            }
            source.failed_suffix = suffix;
            source.cooldown = source.next_cooldown;
            source.next_cooldown = std::min(128, source.next_cooldown * 2);
        } else {
            source.cooldown = 0;
            source.next_cooldown = 32;
        }
    }

private:
    struct Average {
        double mean = 0;
        bool measured = false;

        void add(double sample) {
            if (!std::isfinite(sample) || sample < 0) return;
            mean = measured ? std::lerp(mean, sample, 0.22) : sample;
            measured = true;
        }
    };
    struct Bucket {
        std::array<Average, max_draft> acceptance;
        std::array<uint64_t, 2> probe_suffixes{};
        size_t probes = 0;
        int last_probe_width = 0;
        uint64_t refill_at = 0;
    };
    struct FailedProbe { uint64_t suffix = 0, expires = 0; };
    struct Source {
        std::array<Bucket, 3> buckets{};
        std::array<FailedProbe, 5> failed_probes{};
        uint64_t failed_suffix = 0;
        int cooldown = 0;
        int next_cooldown = 32;
    };

    static size_t bucket_index(SamDraftMatch match) {
        return match.match_len >= 8 ? 2 : match.match_len >= 6 ? 1 : 0;
    }
    double minimum_rate() const { return 1.03 / ar_.mean; }

    static constexpr uint64_t failed_probe_ttl = 128;
    static constexpr uint64_t probe_refill_tokens = 128;
    uint64_t generated_ = 0;
    double net_savings_ms_ = 0;
    Average ar_, lookup_;
    std::array<Average, max_draft> verify_{};
    std::array<Source, 2> sources_{};
};

}  // namespace fusionrt
