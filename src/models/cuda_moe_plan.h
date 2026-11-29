#pragma once

#include "cuda_dispatch.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <span>

namespace fusionrt {

inline int resident_expert_slot(int expert, int experts, std::span<const int32_t> mapping) {
    if (expert < 0 || expert >= experts) return -1;
    return mapping.empty() ? expert : mapping[expert];
}

struct GroupedMoePlan {
    std::vector<int> offsets;
    std::vector<bool> small_rows;
    int largest = 0;
    bool has_small_routes = false;

    // The final buffer is MMQ activation scratch. Projections use it in turn.
    std::array<Tensor, 7> workspace(int routes, int hidden, int inter) const {
        const auto i32 = [](int rows) { return Tensor::make_contiguous({rows}, DType::I32, Backend::CUDA); };
        const auto f32 = [](int rows, int64_t cols) {
            return Tensor::make_contiguous({rows, cols}, DType::F32, Backend::CUDA);
        };
        return {i32(routes), i32(routes), f32(largest, hidden), f32(largest, 2LL * inter),
                f32(largest, inter), f32(largest, hidden),
                Tensor::make_contiguous({largest, std::max(hidden, inter)}, DType::Q8_1, Backend::CUDA)};
    }

    static std::optional<GroupedMoePlan> build(std::span<const int32_t> ids, int rows, int top_k, int experts,
                                                int base, std::span<const int32_t> remap, int threshold,
                                                int hidden, int inter, const CudaArena& arena,
                                                int32_t* order, int32_t* remaining) {
        if (base <= 0 || threshold <= 0 || ids.size() > INT_MAX || rows <= 0 || top_k <= 0 ||
            ids.size() != static_cast<size_t>(rows) * top_k)
            throw std::invalid_argument("Invalid grouped MoE route geometry");
        std::vector<int> slots(ids.size());
        std::vector<int> counts(base);
        for (size_t route = 0; route < ids.size(); ++route) {
            const int slot = resident_expert_slot(ids[route], experts, remap);
            slots[route] = slot >= 0 && slot < base ? slot : -1;
            if (slots[route] >= 0) ++counts[slots[route]];
        }
        GroupedMoePlan plan;
        plan.largest = *std::max_element(counts.begin(), counts.end());
        if (plan.largest < threshold) return std::nullopt;
        auto cursor = arena.used();
        for (const auto& buffer : plan.workspace(static_cast<int>(ids.size()), hidden, inter)) {
            cursor = detail::checked_align_up(cursor, size_t{256});
            const auto bytes = buffer.nbytes();
            if (cursor > arena.capacity() || bytes > arena.capacity() - cursor) return std::nullopt;
            cursor += bytes;
        }
        plan.offsets.resize(base + 1);
        for (int slot = 0; slot < base; ++slot)
            plan.offsets[slot + 1] = plan.offsets[slot] + (counts[slot] >= threshold ? counts[slot] : 0);
        auto next = plan.offsets;
        plan.small_rows.resize(rows);
        for (size_t route = 0; route < ids.size(); ++route) {
            const int slot = slots[route];
            const bool grouped = slot >= 0 && counts[slot] >= threshold;
            remaining[route] = grouped ? -1 : ids[route];
            if (grouped) order[next[slot]++] = static_cast<int32_t>(route);
            else if (slot >= 0) {
                plan.small_rows[route / top_k] = true;
                plan.has_small_routes = true;
            }
        }
        return plan;
    }
};

}  // namespace fusionrt
#endif
