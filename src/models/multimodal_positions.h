#pragma once

#include "fusionrt/model_types.h"
#include <algorithm>

namespace fusionrt {

inline int image_rope_delta(const InputEmbedding& span) {
    return span.grid_width ? std::max(span.grid_width, span.grid_height) - static_cast<int>(span.rows.shape[0]) : 0;
}

inline int image_rope_offset(std::span<const InputEmbedding> spans) {
    int offset = 0;
    for (const auto& span : spans) offset += image_rope_delta(span);
    return offset;
}

// Each image consumes its longest grid axis in RoPE, but still occupies one KV row per patch group.
inline std::vector<std::array<int32_t, 4>> image_rope_positions(
    int start, int count, std::span<const InputEmbedding> spans) {
    if (std::none_of(spans.begin(), spans.end(), [](const auto& span) { return span.grid_width > 0; })) return {};
    std::vector<std::array<int32_t, 4>> positions(count);
    int i = 0, offset = 0;
    auto text_until = [&](int end) {
        for (; i < end; ++i) positions[i].fill(start + i + offset);
    };
    for (const auto& span : spans) {
        if (!span.grid_width) continue;
        text_until(span.start);
        const int base = start + span.start + offset;
        for (int y = 0; y < span.grid_height; ++y)
            for (int x = 0; x < span.grid_width; ++x) positions[i++] = {base, base + y, base + x, 0};
        offset += image_rope_delta(span);
    }
    text_until(count);
    return positions;
}

}  // namespace fusionrt
