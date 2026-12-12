#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace fusionrt {

// Sparse identities for all non-token inputs to CUDA prefill. The range is
// atomic for matching: never reuse only part of an image, even with causal attention.
struct CudaPrefixImage {
    int start, end;
    int grid_width, grid_height;
    bool bidirectional;
    uint64_t content;
    bool operator==(const CudaPrefixImage&) const = default;
};

// Single-sweep prefill may discard opportunistic page checkpoints, never an explicit shared prefix.
constexpr int single_sweep_checkpoint(int first, int end, int anchor, bool save) {
    return save && anchor > first && anchor < end ? anchor : end;
}

inline int image_prefix_boundary(std::span<const CudaPrefixImage> images, int n) {
    const auto next = std::lower_bound(images.begin(), images.end(), n,
        [](const auto& image, int pos) { return image.start < pos; });
    if (next != images.begin() && n < (next - 1)->end) return (next - 1)->start;
    return n;
}

inline int matching_cuda_prefix(std::span<const int32_t> a, std::span<const CudaPrefixImage> a_images,
                                std::span<const int32_t> b, std::span<const CudaPrefixImage> b_images) {
    int common = static_cast<int>(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
    const auto [ai, bi] = std::mismatch(a_images.begin(), a_images.end(), b_images.begin(), b_images.end());
    if (ai != a_images.end()) common = std::min(common, ai->start);
    if (bi != b_images.end()) common = std::min(common, bi->start);
    return image_prefix_boundary(a_images, image_prefix_boundary(b_images, common));
}

}  // namespace fusionrt
