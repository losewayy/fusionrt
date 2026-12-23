#include "global_expert_arena.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace fusionrt {

GlobalExpertArena::GlobalExpertArena(Config config) : config_(config) {
    if (config_.num_layers < 0 || config_.experts_per_layer < 0 || config_.l1_slots < 0 ||
        config_.swap_scratch_slots < 0)
        throw std::invalid_argument("GlobalExpertArena geometry must be nonnegative");
    if (!(config_.decay > 0.0 && config_.decay <= 1.0))
        throw std::invalid_argument("GlobalExpertArena decay must be in (0, 1]");
    if (!(config_.swap_decay > 0.0 && config_.swap_decay <= 1.0))
        throw std::invalid_argument("GlobalExpertArena swap_decay must be in (0, 1]");
    if (config_.adapt_every < 1) throw std::invalid_argument("GlobalExpertArena adapt_every must be >= 1");
    if (config_.recent_window < 0 || config_.recent_min < 0)
        throw std::invalid_argument("GlobalExpertArena recent window must be nonnegative");
    if (!(config_.swap_margin >= 1.0))
        throw std::invalid_argument("GlobalExpertArena swap_margin must be >= 1");
    const int64_t total = static_cast<int64_t>(config_.num_layers) * config_.experts_per_layer;
    if (total > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("GlobalExpertArena global id space exceeds int32_t");
    if (config_.l1_slots > total)
        throw std::invalid_argument("GlobalExpertArena L1 slots exceed the global expert count");

    total_ = static_cast<int>(total);
    slot_map_.assign(total_, -1);
    slot_to_expert_.assign(config_.l1_slots, -1);
    l2_index_.assign(total_, -1);
    heat_.assign(total_, 0.0);
    placement_heat_.assign(total_, 0.0);
    slow_prob_.assign(total_, 0.0);
    prev_ep_prob_.assign(total_, 0.0);
    has_prev_ep_ = false;
    prior_episodes_ = 0.0;
    prior_episodes_explicit_ = false;
    ep_counts_.assign(total_, 0.0);
    fast_heat_.assign(total_, 0.0);
    layer_ep_counts_sum_.assign(static_cast<size_t>(config_.num_layers), 0.0);
    layer_prior_scale_.assign(static_cast<size_t>(config_.num_layers), 0.0);
    layer_var_sqrt_sum_.assign(static_cast<size_t>(config_.num_layers), 0.0);
    prior_layer_sum_mean_ = 0.0;
    ep_steps_ = 0;
    recent_counts_.assign(total_, 0);
    if (config_.recent_window > 0) ring_.reserve(static_cast<size_t>(config_.recent_window));
    initialized_ = true;
    rebuild_l2_indices();
    seed_uniform();
}

int32_t GlobalExpertArena::global_id(int layer, int expert, int experts_per_layer) {
    return static_cast<int32_t>(static_cast<int64_t>(layer) * experts_per_layer + expert);
}

int GlobalExpertArena::split_id(int32_t gid, int experts_per_layer, int* layer, int* expert) {
    if (experts_per_layer <= 0) return -1;
    const int l = gid / experts_per_layer;
    const int e = gid % experts_per_layer;
    if (layer) *layer = l;
    if (expert) *expert = e;
    return 0;
}

int GlobalExpertArena::resident_count() const {
    return static_cast<int>(std::count_if(slot_to_expert_.begin(), slot_to_expert_.end(),
                                          [](int32_t gid) { return gid >= 0; }));
}

void GlobalExpertArena::observe_step_decay() {
    if (!initialized_) return;
    if (observations_ % config_.adapt_every == 0) {
        for (auto& value : heat_) value *= config_.decay;
    }
    ++observations_;
    for (auto& value : fast_heat_) value *= config_.swap_decay;
    ++ep_steps_;
    refresh_all_placement_heat();
}

void GlobalExpertArena::observe_layer_routes(int layer, std::span<const int32_t> experts) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return;
    const int base = layer * config_.experts_per_layer;
    double added = 0.0;
    for (const int expert : experts) {
        if (expert < 0 || expert >= config_.experts_per_layer) continue;
        const int32_t gid = base + expert;
        heat_[gid] += 1.0;
        fast_heat_[gid] += 1.0;
        ep_counts_[gid] += 1.0;
        added += 1.0;
        push_recent(gid);
    }
    if (added > 0.0) {
        layer_ep_counts_sum_[static_cast<size_t>(layer)] += added;
        refresh_placement_heat_layer(layer);
    }
}

void GlobalExpertArena::warm_prefill_layer(int layer, std::span<const int32_t> experts) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return;
    const int base = layer * config_.experts_per_layer;
    double added = 0.0;
    for (const int expert : experts) {
        if (expert < 0 || expert >= config_.experts_per_layer) continue;
        const int32_t gid = base + expert;
        heat_[gid] += 1.0;
        fast_heat_[gid] += 1.0;
        ep_counts_[gid] += 1.0;
        added += 1.0;
    }
    if (added > 0.0) {
        layer_ep_counts_sum_[static_cast<size_t>(layer)] += added;
        refresh_placement_heat_layer(layer);
    }
}

void GlobalExpertArena::warm_prefill_counts(int layer, std::span<const int32_t> counts) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers ||
        counts.size() != static_cast<size_t>(config_.experts_per_layer)) return;
    const auto base = static_cast<size_t>(layer) * config_.experts_per_layer;
    double added = 0.0;
    for (size_t expert = 0; expert < counts.size(); ++expert) {
        const double c = static_cast<double>(counts[expert]);
        if (!(c > 0.0)) continue;
        heat_[base + expert] += c;
        fast_heat_[base + expert] += c;
        ep_counts_[base + expert] += c;
        added += c;
    }
    if (added > 0.0) {
        layer_ep_counts_sum_[static_cast<size_t>(layer)] += added;
        refresh_placement_heat_layer(layer);
    }
}

void GlobalExpertArena::normalize_prefill_heat(double max_heat) {
    if (!initialized_ || max_heat <= 0.0) return;
    double peak = 0.0;
    for (const double value : placement_heat_) peak = std::max(peak, value);
    if (peak > max_heat) {
        const double scale = max_heat / peak;
        for (double& value : placement_heat_) value *= scale;
        for (double& value : heat_) value *= scale;
        for (double& value : fast_heat_) value *= scale;
    }
    std::fill(recent_counts_.begin(), recent_counts_.end(), 0);
    ring_.clear();
    ring_pos_ = 0;
}

bool GlobalExpertArena::has_active_episode() const {
    if (!initialized_) return false;
    if (ep_steps_ > 0) return true;
    for (const double s : layer_ep_counts_sum_) {
        if (s > 0.0) return true;
    }
    return false;
}

void GlobalExpertArena::finish_episode() {
    if (!initialized_) return;
    const int L = config_.num_layers;
    const int E = config_.experts_per_layer;
    if (L <= 0 || E <= 0) return;

    std::vector<double> ep_sums(static_cast<size_t>(L), 0.0);
    int active_layers = 0;
    for (int l = 0; l < L; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
        double s = 0.0;
        for (int e = 0; e < E; ++e) s += ep_counts_[base + static_cast<size_t>(e)];
        ep_sums[static_cast<size_t>(l)] = s;
        if (s > 0.0) ++active_layers;
    }
    if (ep_steps_ == 0 && active_layers == 0) return;
    if (active_layers == 0) {
        ep_steps_ = 0;
        std::fill(fast_heat_.begin(), fast_heat_.end(), 0.0);
        std::fill(layer_ep_counts_sum_.begin(), layer_ep_counts_sum_.end(), 0.0);
        refresh_all_placement_heat();
        return;
    }

    std::vector<double> q_r(static_cast<size_t>(total_), 0.0);
    for (int l = 0; l < L; ++l) {
        const double s = ep_sums[static_cast<size_t>(l)];
        if (!(s > 0.0)) continue;
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
        const double inv = 1.0 / s;
        for (int e = 0; e < E; ++e) {
            q_r[base + static_cast<size_t>(e)] = ep_counts_[base + static_cast<size_t>(e)] * inv;
        }
    }

    // Effective evidence weight of this episode, naturally saturated in (0, 1]
    // by swap_decay so a single 1M-token prompt contributes at most 1.0 episode.
    double w_r = 1.0;
    if (ep_steps_ > 0 && config_.swap_decay < 1.0) {
        w_r = 1.0 - std::pow(config_.swap_decay, static_cast<double>(ep_steps_));
    }
    if (!(w_r > 0.0)) w_r = 1.0;

    // Triangle-inequality persistent-drift forgetting (zero magic constants):
    //   delta_r = max(0, d_TV(q_r, pi) - d_TV(q_r, q_{r-1})).
    if (prior_episodes_ > 0.0 && has_prev_ep_) {
        double tv_prior_sum = 0.0;
        double tv_prev_sum = 0.0;
        int compared_layers = 0;
        for (int l = 0; l < L; ++l) {
            if (!(ep_sums[static_cast<size_t>(l)] > 0.0)) continue;
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
            double l1_prior = 0.0;
            double l1_prev = 0.0;
            double prior_l_sum = 0.0;
            double prev_l_sum = 0.0;
            for (int e = 0; e < E; ++e) {
                const size_t gid = base + static_cast<size_t>(e);
                prior_l_sum += slow_prob_[gid];
                prev_l_sum += prev_ep_prob_[gid];
                l1_prior += std::abs(q_r[gid] - slow_prob_[gid]);
                l1_prev += std::abs(q_r[gid] - prev_ep_prob_[gid]);
            }
            if (prior_l_sum > 0.0 && prev_l_sum > 0.0) {
                tv_prior_sum += 0.5 * l1_prior;
                tv_prev_sum += 0.5 * l1_prev;
                ++compared_layers;
            }
        }
        if (compared_layers > 0) {
            const double d_prior = tv_prior_sum / static_cast<double>(compared_layers);
            const double d_prev = tv_prev_sum / static_cast<double>(compared_layers);
            const double delta_r = std::max(0.0, d_prior - d_prev);
            prior_episodes_ *= (1.0 - delta_r);
        }
    }

    const double n_old = prior_episodes_;
    const double n_new = n_old + w_r;
    for (int l = 0; l < L; ++l) {
        if (!(ep_sums[static_cast<size_t>(l)] > 0.0)) continue;
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
        double prior_l_sum = 0.0;
        for (int e = 0; e < E; ++e) prior_l_sum += slow_prob_[base + static_cast<size_t>(e)];
        if (n_old > 0.0 && prior_l_sum > 0.0) {
            double row_sum = 0.0;
            for (int e = 0; e < E; ++e) {
                const size_t gid = base + static_cast<size_t>(e);
                slow_prob_[gid] = (n_old * slow_prob_[gid] + w_r * q_r[gid]) / n_new;
                row_sum += slow_prob_[gid];
            }
            if (row_sum > 0.0) {
                const double inv = 1.0 / row_sum;
                for (int e = 0; e < E; ++e) slow_prob_[base + static_cast<size_t>(e)] *= inv;
            }
        } else {
            for (int e = 0; e < E; ++e) {
                slow_prob_[base + static_cast<size_t>(e)] = q_r[base + static_cast<size_t>(e)];
            }
        }
        if (!(layer_prior_scale_[static_cast<size_t>(l)] > 0.0)) {
            layer_prior_scale_[static_cast<size_t>(l)] =
                (prior_layer_sum_mean_ > 0.0) ? prior_layer_sum_mean_ : 1.0;
        }
        for (int e = 0; e < E; ++e) {
            prev_ep_prob_[base + static_cast<size_t>(e)] = q_r[base + static_cast<size_t>(e)];
        }
    }
    prior_episodes_ = n_new;
    has_prev_ep_ = true;
    recompute_prior_layer_sum_mean();

    std::fill(ep_counts_.begin(), ep_counts_.end(), 0.0);
    std::fill(fast_heat_.begin(), fast_heat_.end(), 0.0);
    std::fill(layer_ep_counts_sum_.begin(), layer_ep_counts_sum_.end(), 0.0);
    ep_steps_ = 0;
    refresh_all_placement_heat();
}

std::vector<GlobalExpertArena::SwapOp> GlobalExpertArena::plan_layer_swaps(
    int layer, int max_swaps, std::span<const int32_t> recent_experts, bool force, int active_l1_limit) {
    std::vector<SwapOp> plan;
    if (!initialized_ || layer < 0 || layer >= config_.num_layers || max_swaps <= 0) return plan;
    const int base = layer * config_.experts_per_layer;
    const int min_sightings = (!force && config_.recent_window > 0) ? std::max(1, config_.recent_min) : 0;

    std::vector<int32_t> protected_gids;
    protected_gids.reserve(recent_experts.size());
    std::vector<int32_t> candidates;
    candidates.reserve(recent_experts.size());
    for (const int32_t expert : recent_experts) {
        if (expert < 0 || expert >= config_.experts_per_layer) continue;
        const int32_t gid = base + expert;
        if (std::find(protected_gids.begin(), protected_gids.end(), gid) != protected_gids.end()) continue;
        protected_gids.push_back(gid);
        if (slot_map_[gid] >= 0) continue;
        if (!(placement_heat_[gid] > 0.0) && !force) continue;
        if (recent_sightings(gid) < min_sightings) continue;
        candidates.push_back(gid);
    }
    if (candidates.empty()) return plan;

    std::sort(candidates.begin(), candidates.end(), [&](int32_t lhs, int32_t rhs) {
        if (placement_heat_[lhs] != placement_heat_[rhs]) return placement_heat_[lhs] > placement_heat_[rhs];
        return lhs < rhs;
    });

    const size_t limit = active_l1_limit >= 0
        ? std::min(slot_to_expert_.size(), static_cast<size_t>(active_l1_limit))
        : slot_to_expert_.size();
    std::vector<std::pair<double, int32_t>> victims;
    victims.reserve(limit);
    for (size_t slot = 0; slot < limit; ++slot) {
        const int32_t gid = slot_to_expert_[slot];
        if (gid < 0) continue;
        if (std::find(protected_gids.begin(), protected_gids.end(), gid) != protected_gids.end()) continue;
        victims.emplace_back(placement_heat_[gid], static_cast<int32_t>(slot));
    }
    std::sort(victims.begin(), victims.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) return lhs.first < rhs.first;
        return lhs.second < rhs.second;
    });

    size_t next_victim = 0;
    for (const int32_t candidate : candidates) {
        if (static_cast<int>(plan.size()) >= max_swaps || next_victim >= victims.size()) break;
        if (!force && !(placement_heat_[candidate] > config_.swap_margin * victims[next_victim].first)) break;
        SwapOp op;
        op.evict_slot = victims[next_victim].second;
        op.evict_expert = slot_to_expert_[op.evict_slot];
        op.promote_expert = candidate;
        op.l2_index = l2_index_[candidate];
        plan.push_back(op);
        ++next_victim;
    }
    return plan;
}

std::vector<GlobalExpertArena::SwapOp> GlobalExpertArena::plan_batch_swaps(
    std::span<const std::pair<int, std::span<const int32_t>>> layer_routes,
    int total_budget, int per_layer_cap, size_t& round_robin_cursor,
    bool force, int active_l1_limit, int first_slot, bool staged_copy) {
    std::vector<SwapOp> plan;
    const size_t n_routes = layer_routes.size();
    if (!initialized_ || n_routes == 0 || total_budget <= 0 || per_layer_cap <= 0) return plan;
    const int min_sightings = (!force && config_.recent_window > 0) ? std::max(1, config_.recent_min) : 0;

    std::vector<uint8_t> protected_gid(static_cast<size_t>(total_), 0);
    size_t ranks = 0, groups = 0;
    for (const auto& [layer, ids] : layer_routes) {
        if (layer < 0 || layer >= config_.num_layers) continue;
        const int base = layer * config_.experts_per_layer;
        for (const int32_t expert : ids) {
            if (expert < 0 || expert >= config_.experts_per_layer) continue;
            auto& seen = protected_gid[base + expert];
            ++ranks;
            if (!seen) ++groups;
            seen = 1;
        }
    }
    // The CPU reads a grouped expert once, but heat counts each rank. A staged
    // promotion needs a host read, a staging write and a DMA read. Express
    // that traffic in the same units as the heat difference.
    const double transfer = staged_copy && !force && groups
        ? 3.0 * static_cast<double>(ranks) / static_cast<double>(groups) : 0.0;

    const size_t limit = active_l1_limit >= 0
        ? std::min(slot_to_expert_.size(), static_cast<size_t>(active_l1_limit))
        : slot_to_expert_.size();
    std::vector<std::pair<double, int32_t>> victims;
    const size_t begin = std::min(limit, static_cast<size_t>(std::max(first_slot, 0)));
    victims.reserve(limit - begin);
    for (size_t slot = begin; slot < limit; ++slot) {
        const int32_t gid = slot_to_expert_[slot];
        if (gid < 0) continue;
        if (protected_gid[gid]) continue;
        victims.emplace_back(placement_heat_[gid], static_cast<int32_t>(slot));
    }
    if (victims.empty()) return plan;

    const size_t need_victims = std::min(victims.size(), static_cast<size_t>(total_budget));
    std::partial_sort(victims.begin(), victims.begin() + need_victims, victims.end(),
                      [](const auto& lhs, const auto& rhs) {
                          if (lhs.first != rhs.first) return lhs.first < rhs.first;
                          return lhs.second < rhs.second;
                      });
    const double min_victim_heat = victims[0].first;

    // No member outside a layer's first cap can ever be selected: its
    // predecessors either fill the quota or fail the monotone global margin.
    const auto hotter = [&](int32_t lhs, int32_t rhs) {
        if (placement_heat_[lhs] != placement_heat_[rhs]) return placement_heat_[lhs] > placement_heat_[rhs];
        return lhs < rhs;
    };
    const size_t cap = std::min(need_victims, static_cast<size_t>(per_layer_cap));
    const double min_bar = force ? 0.0 : config_.swap_margin * min_victim_heat + transfer;
    std::vector<int32_t> global_cands;
    global_cands.reserve(std::min(static_cast<size_t>(total_),
        cap * static_cast<size_t>(config_.num_layers) + static_cast<size_t>(config_.experts_per_layer)));
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        const size_t first = global_cands.size();
        const int32_t base = layer * config_.experts_per_layer;
        for (int32_t e = 0; e < config_.experts_per_layer; ++e) {
            const int32_t gid = base + e;
            if (slot_map_[gid] >= 0) continue;
            if (force ? !protected_gid[gid] : !(placement_heat_[gid] > min_bar)) continue;
            if (recent_sightings(gid) >= min_sightings) global_cands.push_back(gid);
        }
        if (global_cands.size() - first > cap) {
            std::partial_sort(global_cands.begin() + first, global_cands.begin() + first + cap,
                              global_cands.end(), hotter);
            global_cands.resize(first + cap);
        }
    }
    if (global_cands.empty()) return plan;
    const size_t take = std::min(global_cands.size(), need_victims);
    std::partial_sort(global_cands.begin(), global_cands.begin() + take, global_cands.end(), hotter);
    global_cands.resize(take);
    plan.reserve(take);
    size_t next_victim = 0;
    for (const int32_t cand : global_cands) {
        if (!force && !(placement_heat_[cand] > config_.swap_margin * victims[next_victim].first + transfer)) {
            break;  // Candidates sorted descending, victims ascending: remaining pairs cannot pass margin.
        }
        SwapOp op;
        op.evict_slot = victims[next_victim].second;
        op.evict_expert = slot_to_expert_[op.evict_slot];
        op.promote_expert = cand;
        op.l2_index = l2_index_[cand];
        plan.push_back(op);
        ++next_victim;
    }
    round_robin_cursor = (round_robin_cursor + 1) % n_routes;
    return plan;
}

bool GlobalExpertArena::release_slot_for_swap(int32_t slot, int32_t expected_expert) {
    if (!initialized_ || slot < 0 || slot >= static_cast<int32_t>(slot_to_expert_.size())) return false;
    if (slot_to_expert_[slot] != expected_expert || !valid_gid(expected_expert)) return false;
    slot_map_[expected_expert] = -1;
    slot_to_expert_[slot] = -1;
    return true;
}

bool GlobalExpertArena::complete_swap(int32_t slot, int32_t promote_expert) {
    const std::pair<int32_t, int32_t> one{slot, promote_expert};
    return complete_swaps({&one, 1});
}

bool GlobalExpertArena::complete_swaps(std::span<const std::pair<int32_t, int32_t>> promotions) {
    if (!initialized_) return false;
    if (promotions.empty()) return true;
    size_t applied = 0;
    for (const auto& [slot, gid] : promotions) {
        if (slot < 0 || static_cast<size_t>(slot) >= slot_to_expert_.size() ||
            slot_to_expert_[slot] >= 0 || !valid_gid(gid) || slot_map_[gid] >= 0) {
            // Includes duplicate slots and gids. L2 still has its entry state.
            for (const auto& [prior_slot, prior_gid] : promotions.first(applied)) {
                slot_to_expert_[prior_slot] = -1;
                slot_map_[prior_gid] = -1;
            }
            return false;
        }
        slot_to_expert_[slot] = gid;
        slot_map_[gid] = slot;
        ++applied;
    }
    rebuild_l2_indices();
    swap_count_ += applied;
    return true;
}

void GlobalExpertArena::observe_routing(int layer, std::span<const int32_t> experts) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return;
    if (observations_ % config_.adapt_every == 0) {
        for (auto& value : heat_) value *= config_.decay;
    }
    ++observations_;
    for (auto& value : fast_heat_) value *= config_.swap_decay;
    ++ep_steps_;
    batch_.clear();
    const int base = layer * config_.experts_per_layer;
    double added = 0.0;
    for (const int expert : experts) {
        if (expert < 0 || expert >= config_.experts_per_layer) continue;
        const int32_t gid = base + expert;
        heat_[gid] += 1.0;
        fast_heat_[gid] += 1.0;
        ep_counts_[gid] += 1.0;
        added += 1.0;
        batch_.push_back(gid);
        push_recent(gid);
    }
    if (added > 0.0) layer_ep_counts_sum_[static_cast<size_t>(layer)] += added;
    refresh_all_placement_heat();
}

void GlobalExpertArena::push_recent(int32_t gid) {
    const size_t window = static_cast<size_t>(config_.recent_window);
    if (!window) return;
    if (ring_.size() < window) {
        ring_.push_back(gid);
        ++recent_counts_[gid];
        return;
    }
    --recent_counts_[ring_[ring_pos_]];
    ring_[ring_pos_] = gid;
    ++recent_counts_[gid];
    ring_pos_ = (ring_pos_ + 1) % window;
}

int GlobalExpertArena::recent_sightings(int32_t gid) const {
    return valid_gid(gid) ? recent_counts_[gid] : 0;
}

std::vector<GlobalExpertArena::SwapOp> GlobalExpertArena::plan_swaps(int max_swaps) {
    std::vector<SwapOp> plan;
    if (!initialized_ || max_swaps <= 0) return plan;
    const int min_sightings = config_.recent_window > 0 ? std::max(1, config_.recent_min) : 0;

    std::vector<int32_t> candidates;
    candidates.reserve(static_cast<size_t>(l2_used()));
    for (int32_t gid = 0; gid < total_; ++gid) {
        if (slot_map_[gid] >= 0) continue;
        if (!(placement_heat_[gid] > 0.0)) continue;
        if (recent_sightings(gid) < min_sightings) continue;
        candidates.push_back(gid);
    }
    std::sort(candidates.begin(), candidates.end(), [&](int32_t lhs, int32_t rhs) {
        if (placement_heat_[lhs] != placement_heat_[rhs]) return placement_heat_[lhs] > placement_heat_[rhs];
        return lhs < rhs;
    });

    // Victims: coldest residents that are not part of the current routing batch.
    std::vector<std::pair<double, int32_t>> victims;  // (placement heat, slot)
    victims.reserve(slot_to_expert_.size());
    for (size_t slot = 0; slot < slot_to_expert_.size(); ++slot) {
        const int32_t gid = slot_to_expert_[slot];
        if (gid < 0) continue;
        if (std::find(batch_.begin(), batch_.end(), gid) != batch_.end()) continue;
        victims.emplace_back(placement_heat_[gid], static_cast<int32_t>(slot));
    }
    std::sort(victims.begin(), victims.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) return lhs.first < rhs.first;
        return lhs.second < rhs.second;
    });

    size_t next_victim = 0;
    for (const int32_t candidate : candidates) {
        if (static_cast<int>(plan.size()) >= max_swaps) break;
        if (next_victim >= victims.size()) break;
        // Victims are sorted by ascending placement heat and candidates by
        // descending placement heat. If the coldest victim is not colder than
        // this candidate, no later candidate can be promoted either.
        if (!(placement_heat_[candidate] > config_.swap_margin * victims[next_victim].first)) break;
        SwapOp op;
        op.evict_slot = victims[next_victim].second;
        op.evict_expert = slot_to_expert_[op.evict_slot];
        op.promote_expert = candidate;
        op.l2_index = l2_index_[candidate];
        plan.push_back(op);
        ++next_victim;
    }
    return plan;
}

bool GlobalExpertArena::commit_swap(const SwapOp& op) {
    if (!initialized_ || !op.valid()) return false;
    if (op.evict_slot < 0 || op.evict_slot >= static_cast<int32_t>(slot_to_expert_.size())) return false;
    if (slot_to_expert_[op.evict_slot] != op.evict_expert) return false;
    if (!valid_gid(op.promote_expert) || slot_map_[op.promote_expert] >= 0) return false;
    if (op.evict_expert == op.promote_expert) return false;
    const int32_t l2 = l2_index_[op.promote_expert];
    if (l2 < 0 || (op.l2_index >= 0 && op.l2_index != l2)) return false;

    slot_map_[op.evict_expert] = -1;
    l2_index_[op.evict_expert] = l2;
    l2_index_[op.promote_expert] = -1;
    slot_map_[op.promote_expert] = op.evict_slot;
    slot_to_expert_[op.evict_slot] = op.promote_expert;
    ++swap_count_;
    return true;
}

bool GlobalExpertArena::set_resident(std::span<const int32_t> gids) {
    if (!initialized_) return false;
    if (gids.size() != static_cast<size_t>(config_.l1_slots)) return false;
    return assign_residents(gids);
}

bool GlobalExpertArena::seed_uniform() {
    if (!initialized_) return false;
    // Round-robin across layers so an early budget covers every layer evenly.
    std::vector<int32_t> gids;
    gids.reserve(static_cast<size_t>(config_.l1_slots));
    for (int expert = 0; expert < config_.experts_per_layer && static_cast<int>(gids.size()) < config_.l1_slots;
         ++expert) {
        for (int layer = 0; layer < config_.num_layers && static_cast<int>(gids.size()) < config_.l1_slots; ++layer)
            gids.push_back(global_id(layer, expert, config_.experts_per_layer));
    }
    return assign_residents(gids);
}

bool GlobalExpertArena::seed_from_heat() {
    if (!initialized_) return false;
    const auto ranked = ranked_heat();
    std::vector<int32_t> gids(ranked.begin(), ranked.begin() + std::min<size_t>(ranked.size(), config_.l1_slots));
    if (static_cast<int>(gids.size()) != config_.l1_slots) return false;
    return assign_residents(gids);
}

bool GlobalExpertArena::shrink_l1_slots(int new_l1_slots) {
    if (!initialized_ || new_l1_slots < 0 || new_l1_slots > config_.l1_slots) return false;
    if (new_l1_slots == config_.l1_slots) return true;
    for (int slot = new_l1_slots; slot < config_.l1_slots; ++slot) {
        const int32_t gid = slot_to_expert_[static_cast<size_t>(slot)];
        if (valid_gid(gid) && slot_map_[gid] == slot) slot_map_[gid] = -1;
    }
    slot_to_expert_.resize(static_cast<size_t>(new_l1_slots));
    config_.l1_slots = new_l1_slots;
    rebuild_l2_indices();
    return true;
}

std::vector<std::pair<int32_t, int32_t>> GlobalExpertArena::grow_l1_slots(int new_l1_slots) {
    std::vector<std::pair<int32_t, int32_t>> added;
    if (!initialized_ || new_l1_slots <= config_.l1_slots || new_l1_slots > total_) return added;
    const int need = new_l1_slots - config_.l1_slots;
    std::vector<int32_t> cold;
    cold.reserve(static_cast<size_t>(total_ - config_.l1_slots));
    for (int32_t gid = 0; gid < total_; ++gid) {
        if (slot_map_[gid] < 0) cold.push_back(gid);
    }
    const size_t take = std::min(cold.size(), static_cast<size_t>(need));
    if (take < static_cast<size_t>(need)) return added;
    std::partial_sort(cold.begin(), cold.begin() + static_cast<std::ptrdiff_t>(take), cold.end(),
                      [&](int32_t lhs, int32_t rhs) {
                          if (placement_heat_[lhs] != placement_heat_[rhs])
                              return placement_heat_[lhs] > placement_heat_[rhs];
                          if (heat_[lhs] != heat_[rhs]) return heat_[lhs] > heat_[rhs];
                          return lhs < rhs;
                      });
    const int old_slots = config_.l1_slots;
    slot_to_expert_.resize(static_cast<size_t>(new_l1_slots), -1);
    added.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        const int32_t slot = old_slots + static_cast<int32_t>(i);
        const int32_t gid = cold[i];
        slot_to_expert_[static_cast<size_t>(slot)] = gid;
        slot_map_[gid] = slot;
        added.emplace_back(slot, gid);
    }
    config_.l1_slots = new_l1_slots;
    rebuild_l2_indices();
    return added;
}

bool GlobalExpertArena::reorder_l1_range(int begin_slot, int end_slot,
                                         std::span<const int32_t> ordered_gids) {
    if (!initialized_ || begin_slot < 0 || begin_slot > end_slot || end_slot > config_.l1_slots)
        return false;
    const size_t count = static_cast<size_t>(end_slot - begin_slot);
    if (ordered_gids.size() != count) return false;
    if (count == 0) return true;
    std::vector<uint8_t> seen(count, 0);
    for (const int32_t gid : ordered_gids) {
        if (!valid_gid(gid)) return false;
        const int32_t cur_slot = slot_map_[gid];
        if (cur_slot < begin_slot || cur_slot >= end_slot) return false;
        if (slot_to_expert_[static_cast<size_t>(cur_slot)] != gid) return false;
        const size_t idx = static_cast<size_t>(cur_slot - begin_slot);
        if (seen[idx]) return false;
        seen[idx] = 1;
    }
    for (size_t i = 0; i < count; ++i) {
        const int32_t slot = begin_slot + static_cast<int32_t>(i);
        const int32_t gid = ordered_gids[i];
        slot_to_expert_[static_cast<size_t>(slot)] = gid;
        slot_map_[gid] = slot;
    }
    return true;
}

bool GlobalExpertArena::assign_residents(std::span<const int32_t> gids) {
    std::vector<int32_t> next(total_, -1);
    std::vector<uint8_t> seen(static_cast<size_t>(total_), 0);
    for (size_t slot = 0; slot < gids.size(); ++slot) {
        const int32_t gid = gids[slot];
        if (!valid_gid(gid) || seen[gid]) return false;
        seen[gid] = 1;
        next[gid] = static_cast<int32_t>(slot);
    }
    slot_map_ = std::move(next);
    slot_to_expert_.assign(gids.begin(), gids.end());
    rebuild_l2_indices();
    return true;
}

void GlobalExpertArena::rebuild_l2_indices() {
    l2_index_.assign(static_cast<size_t>(total_), -1);
    int32_t next = 0;
    for (int32_t gid = 0; gid < total_; ++gid)
        if (slot_map_[gid] < 0) l2_index_[gid] = next++;
}

void GlobalExpertArena::set_heat(int layer, std::span<const double> per_expert) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return;
    if (static_cast<int>(per_expert.size()) != config_.experts_per_layer) return;
    const int base = layer * config_.experts_per_layer;
    double layer_sum = 0.0;
    for (int expert = 0; expert < config_.experts_per_layer; ++expert) {
        const double raw = per_expert[expert];
        const double v = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
        heat_[base + expert] = v;
        placement_heat_[base + expert] = v;
        fast_heat_[base + expert] = 0.0;
        ep_counts_[base + expert] = 0.0;
        layer_sum += v;
    }
    layer_ep_counts_sum_[static_cast<size_t>(layer)] = 0.0;
    layer_prior_scale_[static_cast<size_t>(layer)] = layer_sum;
    if (layer_sum > 0.0) {
        const double inv = 1.0 / layer_sum;
        for (int expert = 0; expert < config_.experts_per_layer; ++expert) {
            const double p = heat_[base + expert] * inv;
            slow_prob_[base + expert] = p;
            prev_ep_prob_[base + expert] = p;
        }
        has_prev_ep_ = true;
        if (!prior_episodes_explicit_ && prior_episodes_ <= 0.0) {
            prior_episodes_ = (config_.decay < 1.0) ? (1.0 / (1.0 - config_.decay)) : 1.0;
        }
    } else {
        for (int expert = 0; expert < config_.experts_per_layer; ++expert) {
            slow_prob_[base + expert] = 0.0;
            prev_ep_prob_[base + expert] = 0.0;
        }
    }
    recompute_prior_layer_sum_mean();
}

void GlobalExpertArena::set_prior_episodes(double episodes) {
    if (!initialized_) return;
    prior_episodes_ = (std::isfinite(episodes) && episodes > 0.0) ? episodes : 0.0;
    prior_episodes_explicit_ = true;
    refresh_all_placement_heat();
}

double GlobalExpertArena::slow_prob(int32_t gid) const {
    return valid_gid(gid) ? slow_prob_[gid] : 0.0;
}

double GlobalExpertArena::layer_scale(int layer) const {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return 1.0;
    const double s = layer_prior_scale_[static_cast<size_t>(layer)];
    if (s > 0.0) return s;
    if (prior_layer_sum_mean_ > 0.0) return prior_layer_sum_mean_;
    return 1.0;
}

void GlobalExpertArena::recompute_prior_layer_sum_mean() {
    double sum = 0.0;
    int count = 0;
    for (const double s : layer_prior_scale_) {
        if (s > 0.0) {
            sum += s;
            ++count;
        }
    }
    prior_layer_sum_mean_ = (count > 0) ? (sum / static_cast<double>(count)) : 0.0;
    const int L = config_.num_layers;
    const int E = config_.experts_per_layer;
    layer_var_sqrt_sum_.assign(static_cast<size_t>(L), 0.0);
    for (int l = 0; l < L; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
        double vs = 0.0;
        for (int e = 0; e < E; ++e) {
            const double p = slow_prob_[base + static_cast<size_t>(e)];
            if (p > 0.0 && p < 1.0) vs += std::sqrt(p * (1.0 - p));
        }
        layer_var_sqrt_sum_[static_cast<size_t>(l)] = vs;
    }
}

void GlobalExpertArena::refresh_placement_heat_layer(int layer) {
    if (!initialized_ || layer < 0 || layer >= config_.num_layers) return;
    const int base = layer * config_.experts_per_layer;
    const int E = config_.experts_per_layer;
    double fast_sum = 0.0;
    double slow_sum = 0.0;
    for (int e = 0; e < E; ++e) {
        fast_sum += fast_heat_[base + e];
        slow_sum += slow_prob_[base + e];
    }
    if (prior_episodes_ > 0.0 && slow_sum > 0.0) {
        const double scale = layer_scale(layer);
        if (fast_sum > 0.0) {
            double w_cur = 1.0;
            if (ep_steps_ > 0 && config_.swap_decay < 1.0) {
                w_cur = 1.0 - std::pow(config_.swap_decay, static_cast<double>(ep_steps_));
            }
            if (!(w_cur > 0.0)) w_cur = 1.0;
            // Measure excess TV divergence of active-episode routing above the exact
            // Binomial sampling-noise bound d_null = 0.5 * sum(sqrt(p*(1-p))) / sqrt(n).
            // Under steady workloads (d_TV <= d_null), the prior keeps full Bayesian weight
            // to suppress swap thrashing. Under an active intra-episode shift (e.g. JSON or
            // code), Pinsker/Sanov attenuation exp(-2 * n * d_excess^2) smoothly hands live
            // L1 control to fast_heat_ in true rank-count units matching transfer cost, while
            // slow_prob_ / prior_episodes_ remain untouched for episode-level protection.
            const double inv_fast = 1.0 / fast_sum;
            double l1_diff = 0.0;
            for (int e = 0; e < E; ++e) {
                l1_diff += std::abs(fast_heat_[base + e] * inv_fast - slow_prob_[base + e]);
            }
            const double d_tv = 0.5 * l1_diff;
            const double d_null = 0.5 * layer_var_sqrt_sum_[static_cast<size_t>(layer)] / std::sqrt(fast_sum);
            const double d_excess = std::max(0.0, d_tv - d_null);
            const double prior_attn = std::exp(-2.0 * fast_sum * d_excess * d_excess);
            const double n_prior_eff = prior_episodes_ * prior_attn;
            const double denom = n_prior_eff + w_cur;
            const double live_scale = (scale * n_prior_eff + fast_sum * w_cur) / denom;
            for (int e = 0; e < E; ++e) {
                const double f_hat = fast_heat_[base + e] * inv_fast;
                const double p_hat = (n_prior_eff * slow_prob_[base + e] + w_cur * f_hat) / denom;
                placement_heat_[base + e] = p_hat * live_scale;
            }
        } else {
            for (int e = 0; e < E; ++e) {
                placement_heat_[base + e] = slow_prob_[base + e] * scale;
            }
        }
        return;
    }
    if (fast_sum > 0.0) {
        if (ep_steps_ > 0 && config_.swap_decay == 1.0) {
            const double inv_fast = 1.0 / fast_sum;
            for (int e = 0; e < E; ++e) {
                placement_heat_[base + e] = fast_heat_[base + e] * inv_fast;
            }
        } else {
            for (int e = 0; e < E; ++e) {
                placement_heat_[base + e] = fast_heat_[base + e];
            }
        }
    } else {
        for (int e = 0; e < E; ++e) placement_heat_[base + e] = 0.0;
    }
}

void GlobalExpertArena::refresh_all_placement_heat() {
    for (int l = 0; l < config_.num_layers; ++l) refresh_placement_heat_layer(l);
}

int32_t GlobalExpertArena::l1_slot(int32_t gid) const {
    return valid_gid(gid) ? slot_map_[gid] : -1;
}

int32_t GlobalExpertArena::slot_expert(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slot_to_expert_.size())) return -1;
    return slot_to_expert_[slot];
}

int32_t GlobalExpertArena::l2_index(int32_t gid) const {
    return valid_gid(gid) ? l2_index_[gid] : -1;
}

double GlobalExpertArena::heat(int32_t gid) const { return valid_gid(gid) ? heat_[gid] : 0.0; }

double GlobalExpertArena::placement_heat(int32_t gid) const {
    return valid_gid(gid) ? placement_heat_[gid] : 0.0;
}

std::vector<int32_t> GlobalExpertArena::ranked_heat() const {
    std::vector<int32_t> order(static_cast<size_t>(total_));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        if (heat_[lhs] != heat_[rhs]) return heat_[lhs] > heat_[rhs];
        return lhs < rhs;
    });
    return order;
}

bool GlobalExpertArena::save_fprof(const std::filesystem::path& path, std::string_view prefetch) const {
    if (!initialized_) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "FUSIONRT-FPROF 1\n";
    out << "layers " << config_.num_layers << '\n';
    out << "experts " << config_.experts_per_layer << '\n';
    out << "l1_slots " << config_.l1_slots << '\n';
    out << "decay " << std::setprecision(10) << config_.decay << '\n';
    out << "observations " << observations_ << '\n';
    if (prior_episodes_ > 0.0) {
        out << "episodes " << std::setprecision(10) << prior_episodes_ << '\n';
    }
    out << prefetch;
    out << "heat\n";
    std::vector<double> export_heat = heat_;
    if (prior_episodes_ > 0.0) {
        const int E = config_.experts_per_layer;
        for (int l = 0; l < config_.num_layers; ++l) {
            const int base = l * E;
            double s = 0.0;
            for (int e = 0; e < E; ++e) s += slow_prob_[base + e];
            if (s > 0.0) {
                const double scale = layer_scale(l);
                for (int e = 0; e < E; ++e) export_heat[base + e] = slow_prob_[base + e] * scale;
            }
        }
    }
    std::vector<int32_t> order(static_cast<size_t>(total_));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t lhs, int32_t rhs) {
        if (export_heat[lhs] != export_heat[rhs]) return export_heat[lhs] > export_heat[rhs];
        return lhs < rhs;
    });
    for (const int32_t gid : order) {
        if (!(export_heat[gid] > 0.0)) continue;
        out << gid << ' ' << std::setprecision(10) << export_heat[gid] << '\n';
    }
    out.flush();
    return static_cast<bool>(out);
}

bool GlobalExpertArena::load_fprof(const std::filesystem::path& path) {
    if (!initialized_ || path.empty()) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line) || line.rfind("FUSIONRT-FPROF", 0) != 0) return false;
    int layers = -1, experts = -1, l1_slots = -1;
    int64_t observations = 0;
    double decay = config_.decay;
    double episodes = 0.0;
    bool has_episodes = false;
    bool heating = false;
    std::vector<std::pair<int32_t, double>> rows;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream stream(line);
        std::string key;
        if (!(stream >> key)) continue;
        if (key == "heat") {
            heating = true;
            continue;
        }
        if (heating) {
            int32_t gid = -1;
            double value = 0.0;
            std::istringstream row(line);
            if (!(row >> gid >> value)) return false;
            if (gid < 0 || gid >= total_ || !std::isfinite(value) || value < 0.0) return false;
            rows.emplace_back(gid, value);
            continue;
        }
        if (key == "layers") stream >> layers;
        else if (key == "experts") stream >> experts;
        else if (key == "l1_slots") stream >> l1_slots;
        else if (key == "decay") stream >> decay;
        else if (key == "observations") stream >> observations;
        else if (key == "episodes") {
            double parsed = 0.0;
            if ((stream >> parsed) && std::isfinite(parsed) && parsed >= 0.0) {
                episodes = parsed;
                has_episodes = true;
            }
        }
    }
    if (!in.eof() && in.bad()) return false;
    if (layers != config_.num_layers || experts != config_.experts_per_layer) return false;
    if (l1_slots < 0) return false;
    (void)decay;
    std::fill(heat_.begin(), heat_.end(), 0.0);
    std::fill(slow_prob_.begin(), slow_prob_.end(), 0.0);
    std::fill(prev_ep_prob_.begin(), prev_ep_prob_.end(), 0.0);
    std::fill(ep_counts_.begin(), ep_counts_.end(), 0.0);
    std::fill(fast_heat_.begin(), fast_heat_.end(), 0.0);
    std::fill(layer_ep_counts_sum_.begin(), layer_ep_counts_sum_.end(), 0.0);
    std::fill(layer_prior_scale_.begin(), layer_prior_scale_.end(), 0.0);
    ep_steps_ = 0;
    for (const auto& [gid, value] : rows) heat_[gid] = value;
    bool any_positive = false;
    for (int l = 0; l < config_.num_layers; ++l) {
        const int base = l * config_.experts_per_layer;
        double layer_sum = 0.0;
        for (int e = 0; e < config_.experts_per_layer; ++e) layer_sum += heat_[base + e];
        layer_prior_scale_[static_cast<size_t>(l)] = layer_sum;
        if (layer_sum > 0.0) {
            any_positive = true;
            const double inv = 1.0 / layer_sum;
            for (int e = 0; e < config_.experts_per_layer; ++e) {
                const double p = heat_[base + e] * inv;
                slow_prob_[base + e] = p;
                prev_ep_prob_[base + e] = p;
            }
        }
    }
    has_prev_ep_ = any_positive;
    recompute_prior_layer_sum_mean();
    if (has_episodes) {
        prior_episodes_ = episodes;
        prior_episodes_explicit_ = true;
    } else if (any_positive) {
        prior_episodes_ = (config_.decay < 1.0) ? (1.0 / (1.0 - config_.decay)) : 1.0;
        prior_episodes_explicit_ = false;
    } else {
        prior_episodes_ = 0.0;
        prior_episodes_explicit_ = false;
    }
    placement_heat_ = heat_;
    observations_ = observations;
    return seed_from_heat();
}

bool GlobalExpertArena::check_invariants(std::string* error) const {
    const auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!initialized_) return fail("arena is not initialized");
    if (static_cast<int>(slot_map_.size()) != total_) return fail("slot_map size");
    if (static_cast<int>(l2_index_.size()) != total_) return fail("l2_index size");
    if (static_cast<int>(slot_to_expert_.size()) != config_.l1_slots) return fail("slot_to_expert size");
    std::vector<uint8_t> used_slots(static_cast<size_t>(config_.l1_slots), 0);
    for (int32_t gid = 0; gid < total_; ++gid) {
        const int32_t slot = slot_map_[gid];
        if (slot < 0) continue;
        if (slot >= config_.l1_slots) return fail("slot out of range");
        if (used_slots[slot]) return fail("duplicate resident slot");
        used_slots[slot] = 1;
        if (slot_to_expert_[slot] != gid) return fail("slot map mismatch");
        if (l2_index_[gid] != -1) return fail("resident expert still owns an L2 index");
    }
    for (int32_t slot = 0; slot < config_.l1_slots; ++slot)
        if (!used_slots[slot]) return fail("empty resident slot");
    std::vector<uint8_t> used_l2(static_cast<size_t>(l2_capacity()), 0);
    int l2_count = 0;
    for (int32_t gid = 0; gid < total_; ++gid) {
        const int32_t index = l2_index_[gid];
        if (index < 0) continue;
        if (index >= l2_capacity()) return fail("L2 index out of capacity");
        if (used_l2[index]) return fail("duplicate L2 index");
        used_l2[index] = 1;
        ++l2_count;
    }
    if (l2_count != l2_slots()) return fail("L2 complement is not exact");
    return true;
}

}  // namespace fusionrt
