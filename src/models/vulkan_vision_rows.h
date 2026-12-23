#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace fusionrt::vk_vision {

// A bidirectional span must be evaluated as a unit. A geometric backoff
// can skip the only viable batch, e.g. 1024 -> 512 for a 768-row image.
inline int prefill_rows(int capacity, int image_rows, auto fits) {
    while (capacity > 1 && !fits(capacity)) {
        if (capacity == image_rows)
            throw std::invalid_argument("Vulkan bidirectional span exceeds the available prefill batch");
        capacity = std::max(image_rows, capacity / 2);
    }
    return capacity;
}

// Row slices bind subranges of an F32 tensor. Only the start of each
// descriptor must be aligned; the final slice may be shorter than one step.
struct RowLimits {
    uint64_t alignment, groups_x, binding_bytes;

    uint64_t step(uint64_t width) const {
        return alignment / std::gcd(alignment, width * sizeof(float));
    }
    int block(int rows, uint64_t width, uint64_t limit) const {
        if (uint64_t(rows) <= limit) return rows;
        const auto stride = step(width);
        const auto n = limit / stride * stride;
        if (!n) throw std::invalid_argument("Vision row exceeds Vulkan dispatch or binding limits");
        return static_cast<int>(n);
    }
    int dispatch(int rows, uint64_t width, int lanes) const {
        // Normalization takes one group per row (lanes == 0).
        return block(rows, width, lanes ? groups_x * lanes / width : groups_x);
    }
    int ffn(int rows, uint64_t hidden, uint64_t intermediate, bool packed,
            uint64_t workspace, uint64_t row_floats) const {
        const auto widest = std::max(hidden, (packed ? 2 : 1) * intermediate);
        auto limit = std::min(workspace / row_floats, binding_bytes / sizeof(float) / widest);
        if (packed) limit = std::min(limit, groups_x * 256 / intermediate); // swiglu.comp
        return block(rows, hidden, limit);
    }
};

}  // namespace fusionrt::vk_vision
