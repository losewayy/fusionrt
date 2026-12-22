#pragma once

#include "moe_elastic_budget.h"
#include <array>
#include <limits>

namespace fusionrt::detail {

struct ElasticLoanPool {
    std::array<size_t, 3> planes;
    int slots;
    int layers;

    size_t padding(int n, size_t granularity) const {
        size_t pad = 0;
        for (const auto plane : planes) {
            const size_t tail = (plane * n) % granularity;
            if (tail) pad += granularity - tail;
        }
        return pad;
    }
    size_t backing(int n, size_t granularity) const {
        return std::accumulate(planes.begin(), planes.end(), size_t{0}) * n + padding(n, granularity);
    }
};

struct ElasticLoan {
    size_t bytes = 0;
    size_t rounding = 0;
    std::vector<int> minimum;
};

// Only partial trunk layers are mapped into resizable banks. The total charge
// also includes fixed layers, slot maps and any attached non-pool experts.
// Both endpoints are mapping boundaries. Price each plane independently at
// both counts; e.g. dropping a slot can release zero bytes from a plane.
inline ElasticLoan plan_elastic_loan(std::span<const ElasticLoanPool> pools, size_t granularity,
                                     size_t charge, size_t budget, size_t limit) {
    if (!granularity || charge <= budget || charge - budget > limit ||
        granularity > std::numeric_limits<size_t>::max() / 3) return {};
    ElasticLoan plan;
    plan.bytes = charge - budget;
    std::vector<size_t> capacities;
    size_t available = 0;
    for (const auto& pool : pools) {
        if (pool.layers <= 0 || pool.slots < pool.layers) return {};
        size_t raw = 0;
        for (const auto plane : pool.planes) {
            if (plane > (charge - raw) / pool.slots) return {};
            raw += plane * pool.slots;
        }
        const auto pad = pool.padding(pool.slots, granularity);
        if (!raw || pad > limit - plan.bytes || pad > std::numeric_limits<size_t>::max() - raw) return {};
        plan.rounding += pad;
        plan.bytes += pad;
        capacities.push_back(raw + pad - pool.backing(pool.layers, granularity));
        if (capacities.back() > std::numeric_limits<size_t>::max() - available) return {};
        available += capacities.back();
    }
    if (available < plan.bytes) return {};
    const auto shares = distribute_weighted_bytes(plan.bytes, capacities);
    for (size_t i = 0; i < pools.size(); ++i) {
        const auto& pool = pools[i];
        const auto target = pool.backing(pool.slots, granularity) - shares[i];
        int lo = pool.layers, hi = pool.slots;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (pool.backing(mid, granularity) <= target) lo = mid;
            else hi = mid - 1;
        }
        plan.minimum.push_back(lo);
    }
    return plan;
}

}  // namespace fusionrt::detail
