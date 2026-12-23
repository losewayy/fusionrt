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
    int start, int count, std::span<const InputEmbedding> spans, int offset = 0) {
    if (std::none_of(spans.begin(), spans.end(), [](const auto& span) { return span.grid_width > 0; })) return {};
    std::vector<std::array<int32_t, 4>> positions(count);
    int i = 0;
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

// Coordinates are relative to the uncached suffix. Only split at a causal
// boundary. An explicit cache anchor inside the image pass stays on the
// ordinary checkpoint path. The two optional passes never include the last
// text row, which must still produce logits.
struct ImagePrefillPlan {
    int text = 0;
    int media = 0;
};

inline ImagePrefillPlan image_prefill_plan(std::span<const InputEmbedding> images, int count,
                                          int anchor, int window, int page) {
    if (images.empty()) return {};
    const int first = images.front().start;
    const int head = anchor >= window && anchor <= first ? anchor : first;
    const int text = head >= window ? head : 0;
    const int end = images.back().start + static_cast<int>(images.back().rows.shape[0]);
    const int media = end - text;
    // The workspace planner can tile a single logical pass. A tile boundary
    // inside an image does not require another transfer of the expert bank.
    // Isolate a long causal continuation too: it can borrow the normal text
    // workspace even when the image itself is too short for a window.
    const int tail = count - end;
    const bool whole = tail >= window || (tail > 0 && media >= window / 2 &&
                                          tail < page && (anchor <= text || anchor >= end));
    return {text, whole ? media : 0};
}

// A scheduling boundary must also be a valid cache/rollback boundary.
// Do not expose a partially consumed image even if its attention is causal.
// A leading image wider than the requested quantum is one logical unit;
// the executor still tiles its physical work and validates bidirectional masks.
struct ImagePrefillPhase {
    int rows;
    std::span<const InputEmbedding> spans;
};

inline ImagePrefillPhase image_prefill_phase(std::span<const InputEmbedding> images, int remaining,
                                             int budget, int anchor = 0) {
    int rows = std::min(remaining, std::max(1, budget));
    size_t included = 0;
    for (const auto& image : images) {
        if (anchor > 0 && anchor <= image.start) rows = std::min(rows, anchor);
        if (image.start >= rows) break;
        const int end = image.start + static_cast<int>(image.rows.shape[0]);
        if (anchor > image.start && anchor < end) anchor = 0;
        if (end > rows && image.start > 0) {
            rows = image.start;
            break;
        }
        ++included;
        rows = std::max(rows, end);
    }
    if (anchor > 0) rows = std::min(rows, anchor);
    return {rows, images.first(included)};
}

struct ImagePrefillSuffix {
    std::vector<InputEmbedding> spans;
    int rope_offset = 0;

    ImagePrefillSuffix(std::span<const InputEmbedding> images, int prefix) {
        for (const auto& image : images) {
            if (image.start < prefix) {
                if (image.start + image.rows.shape[0] > prefix)
                    throw std::logic_error("Prefill prefix cuts through an image");
                rope_offset += image_rope_delta(image);
            } else {
                spans.push_back({image.start - prefix, image.rows, image.bidirectional, {},
                                 image.grid_width, image.grid_height, image.deepstack, image.content_hash});
            }
        }
    }
};

}  // namespace fusionrt
