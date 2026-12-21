#pragma once

#include "fusionrt/cuda/kv_view.h"

#include <algorithm>
#include <span>

namespace fusionrt {

// A fork or truncate can leave another turn's suffix in a shared page.
// Sanitize a private copy only. Match kv_row and kv_scales in cuda_common.cuh.
inline void clear_kv_archive_tail(std::span<uint8_t> layer, const CudaKvView& view,
                                  size_t heads, size_t valid_rows) {
    const auto clear_rows = [valid_rows](std::span<uint8_t> data, size_t groups) {
        const size_t stride = data.size() / groups;
        const size_t used = (stride / kKvPageTokens) * valid_rows;
        for (size_t i = 0; i < groups; ++i)
            std::ranges::fill(data.subspan(i * stride + used, stride - used), uint8_t{0});
    };
    const auto clear_plane = [&](std::span<uint8_t> plane) {
        if (!kv_is_block_quantized(view.dtype)) {
            clear_rows(plane, 1);  // All heads of a token are consecutive.
            return;
        }
        // Every packed format uses two scale bytes per 32 elements, including
        // the two FP8 sub-block scales of NVFP4. K8V4 has unequal payloads.
        const size_t scales = static_cast<size_t>(view.elements) / 32 * 2;
        clear_rows(plane.first(plane.size() - scales), heads);
        clear_rows(plane.last(scales), heads);
    };
    clear_plane(layer.first(view.plane_bytes));
    if (!view.latent) clear_plane(layer.subspan(view.plane_bytes));
}

// The last layer may hold a shorter native MTP prefix. Even a full target
// page can then contain uninitialized or inherited draft rows.
inline void clear_kv_archive_page(std::span<uint8_t> page, std::span<const CudaKvView> views,
                                  size_t rows, size_t last_rows, const auto& heads_at) {
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& view = views[i];
        const size_t bytes = view.page_bytes();
        if (!bytes) continue;
        const size_t valid = i + 1 == views.size() ? last_rows : rows;
        if (!valid) std::ranges::fill(page.first(bytes), uint8_t{0});
        else if (valid < kKvPageTokens) clear_kv_archive_tail(page.first(bytes), view, heads_at(i), valid);
        page = page.subspan(bytes);
    }
}

}  // namespace fusionrt
