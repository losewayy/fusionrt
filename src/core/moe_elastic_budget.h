#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

namespace fusionrt::detail {

inline constexpr int kMoePrefillSweepRows = 24576;

// One driver allocation per expert bank. Keep a complete growth unit
// available for paged KV, independent of the model's KV representation.
inline constexpr size_t kMoeBankChunkBytes = size_t{32} << 20;
constexpr size_t elastic_kv_window_pages(size_t page_bytes) {
    return page_bytes ? 1 + (kMoeBankChunkBytes - 1) / page_bytes : 1;
}

// A partial loan must still leave a partial placement: the full-resident
// layout has no host fallback or elastic banks from which to repay it.
constexpr size_t elastic_kv_loan(size_t kv, size_t page, size_t rounding,
                                 size_t budget, size_t full) {
    if (!page || !kv || full <= budget) return 0;
    const auto floor = elastic_kv_window_pages(page) * page;
    if (kv <= floor || kv - floor <= rounding) return 0;
    return std::min(kv - floor - rounding, full - budget - 1);
}

// A verifier may cross the next page without ever landing on the boundary.
// Rollbacks inside an already sampled page do not imply new demand.
struct DecodeMemoryWindow {
    int page = -1;
    bool advance(int position, int page_tokens) {
        const int current = position / page_tokens;
        if (current <= page) return false;
        page = current;
        return true;
    }
};

// A planning floor protects prefill bandwidth. At decode time the hard
// constraint is the prefix that cannot be recovered from host storage.
constexpr int elastic_expert_floor(int minimum, int planned, int fixed, int host_begin, bool live_pressure,
                                   bool complete_source = false) {
    // The loader's page-retention hint is optional. Under real pressure a
    // complete immutable source can also restore any unhinted slot.
    if (host_begin < 0 && !(live_pressure && complete_source)) return minimum;
    return std::max({host_begin, fixed, live_pressure ? 0 : planned});
}

// Retain the largest complete sweeps that fit before KV starts displacing
// their working set. Once space is tight, replan between individual sweeps.
constexpr int prefill_phase_rows(int start, int count, int sweep, size_t page_tokens,
                                 size_t page_bytes, size_t kv_room) {
    if (sweep <= 0 || count <= sweep || !page_bytes || !page_tokens) return count;
    const size_t end = static_cast<size_t>(start) + count;
    const size_t pages = kv_room / page_bytes;
    if (pages >= (end - 1) / page_tokens + 1) return count;
    const size_t limit = pages * page_tokens;
    const int available = limit > static_cast<size_t>(start) ? static_cast<int>(limit - start) : 0;
    return std::max(sweep, available / sweep * sweep);
}

struct ElasticPoolState {
    size_t capacity_bytes = 0;
    size_t yielded_bytes = 0;
    size_t kv_floor_bytes = 0;
    size_t shrinkable_bytes = 0;
};

// Distribute a byte target proportionally across positive weights, capping
// each entry at its weight so no pool is asked for more than it can provide.
inline std::vector<size_t> distribute_weighted_bytes(size_t total_target, std::span<const size_t> weights) {
    std::vector<size_t> shares(weights.size(), 0);
    if (!total_target || weights.empty()) return shares;
    size_t weight_sum = 0;
    for (size_t w : weights) weight_sum += w;
    if (!weight_sum) return shares;
    if (total_target >= weight_sum) {
        shares.assign(weights.begin(), weights.end());
        return shares;
    }

    size_t assigned = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        if (!weights[i]) continue;
        const double ratio = static_cast<double>(weights[i]) / static_cast<double>(weight_sum);
        const size_t s = std::min(weights[i], static_cast<size_t>(ratio * static_cast<double>(total_target)));
        shares[i] = s;
        assigned += s;
    }
    // Assign rounding remainder to pools that still have headroom, largest first.
    size_t remainder = total_target > assigned ? (total_target - assigned) : 0;
    if (remainder) {
        std::vector<size_t> order(weights.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::stable_sort(order, [&](size_t a, size_t b) {
            return (weights[a] - shares[a]) > (weights[b] - shares[b]);
        });
        for (size_t idx : order) {
            if (!remainder) break;
            const size_t room = weights[idx] - shares[idx];
            const size_t add = std::min(room, remainder);
            shares[idx] += add;
            remainder -= add;
        }
    }
    return shares;
}

// Compute the total additional bytes needed across all elastic pools to cover
// target_kv_bytes above the shared KV floor. Retry the failed allocation
// by its actual size, accounting for slots already yielded across every pool.
inline size_t aggregate_elastic_reclaim_need(std::span<const ElasticPoolState> pools,
                                             size_t target_kv_bytes, size_t retry_bytes,
                                             size_t extra_state_bytes = 0) {
    if (pools.empty()) return 0;
    size_t kv_floor = pools.front().kv_floor_bytes;
    size_t total_yielded = 0;
    for (const auto& p : pools) {
        kv_floor = std::min(kv_floor, p.kv_floor_bytes);
        total_yielded += p.yielded_bytes;
    }
    const size_t kv_over = target_kv_bytes > kv_floor ? (target_kv_bytes - kv_floor) : 0;
    // The fixed KV floor covers KV alone. Dynamically mapped side state
    // shares the same returned pages, even when KV itself fits the floor.
    const size_t required = kv_over + extra_state_bytes;
    size_t need = required - std::min(required, total_yielded);
    if (extra_state_bytes && !retry_bytes) {
        size_t available = 0;
        for (const auto& p : pools) available += p.shrinkable_bytes;
        // Only the extra physical commitment may use pressure-only backing.
        need = std::min(need, available + extra_state_bytes);
    }
    need = std::max(need, retry_bytes);
    return need;
}

struct ElasticRegrowPlan {
    // Per-pool effective kv_reserved_bytes (shared holdback on the pages left unmapped).
    std::vector<size_t> pool_kv_reserved;
    // Per-pool growth budget bounded by both global grow_bytes and global KV holdback.
    std::vector<size_t> pool_grow_bytes;
};

// Plan symmetric elastic regrowth across multiple pools so that the sum of
// KV holdbacks equals 1x kv_over (instead of N x kv_over) and total growth
// respects grow_bytes.
template<class Backing>
inline ElasticRegrowPlan plan_elastic_regrow(std::span<const ElasticPoolState> pools,
                                             size_t kv_reserved_bytes, size_t grow_bytes, Backing affordable) {
    ElasticRegrowPlan plan;
    plan.pool_kv_reserved.assign(pools.size(), 0);
    plan.pool_grow_bytes.assign(pools.size(), 0);
    if (pools.empty() || !grow_bytes) return plan;

    size_t kv_floor = pools.front().kv_floor_bytes;
    size_t total_yielded = 0;
    std::vector<size_t> elastic_cap(pools.size(), 0);
    for (size_t i = 0; i < pools.size(); ++i) {
        const auto& p = pools[i];
        kv_floor = std::min(kv_floor, p.kv_floor_bytes);
        elastic_cap[i] = p.capacity_bytes;
        total_yielded += p.yielded_bytes;
    }

    const size_t kv_over = kv_reserved_bytes > kv_floor ? (kv_reserved_bytes - kv_floor) : 0;
    const auto kv_shares = distribute_weighted_bytes(kv_over, elastic_cap);
    std::vector<size_t> deficits(pools.size(), 0);
    for (size_t i = 0; i < pools.size(); ++i) {
        // Prefer to repay each pool's share, but the KV loan is global.
        if (pools[i].yielded_bytes > kv_shares[i]) deficits[i] = pools[i].yielded_bytes - kv_shares[i];
    }
    if (total_yielded <= kv_over) return plan;
    const size_t total_grow = std::min(grow_bytes, total_yielded - kv_over);
    const auto shares = distribute_weighted_bytes(total_grow, deficits);
    // Quantize the fair shares before any upload. Two half-page grants may
    // buy a whole page in one pool, even when neither can grow on its own.
    auto& grants = plan.pool_grow_bytes;
    size_t left = total_grow;
    for (size_t i = 0; i < pools.size(); ++i) {
        grants[i] = affordable(i, shares[i]);
        left -= grants[i];
    }
    if (left) {
        std::vector<size_t> order(pools.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return shares[a] - grants[a] > shares[b] - grants[b];
        });
        for (auto i : order) {
            if (!left) break;
            const auto extra = std::min(left, pools[i].yielded_bytes - grants[i]);
            const auto rounded = affordable(i, grants[i] + extra);
            left -= rounded - grants[i];
            grants[i] = rounded;
        }
    }
    for (size_t i = 0; i < pools.size(); ++i)
        elastic_cap[i] = pools[i].yielded_bytes - grants[i];
    const auto held = distribute_weighted_bytes(kv_over, elastic_cap);
    for (size_t i = 0; i < pools.size(); ++i)
        plan.pool_kv_reserved[i] = pools[i].kv_floor_bytes + held[i];
    return plan;
}

inline ElasticRegrowPlan plan_elastic_regrow(std::span<const ElasticPoolState> pools,
                                             size_t kv_reserved_bytes, size_t grow_bytes) {
    return plan_elastic_regrow(pools, kv_reserved_bytes, grow_bytes, [](size_t, size_t bytes) { return bytes; });
}

}  // namespace fusionrt::detail
