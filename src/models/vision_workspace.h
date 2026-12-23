#pragma once

#include "fusionrt/arena_mark.h"
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/types.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace fusionrt::vision_workspace {

inline constexpr int attention_frames = 5;
inline constexpr int gemm_tile = 16;

inline size_t aligned(size_t bytes) { return detail::checked_align_up(bytes, size_t{256}); }
inline size_t matrix(int rows, int cols) { return aligned(size_t(rows) * cols * sizeof(float)); }
inline size_t remaining(const auto& arena) {
    return arena.capacity() - std::min(arena.capacity(), aligned(arena.used()));
}

inline size_t upload(const auto& t) {
    return t.dev.data || !t.present() ? 0 : aligned(t.host.desc.nbytes());
}

inline size_t weights(const auto& a) { return upload(a.weight) + upload(a.bias); }

// Q8_1 dispatch requires packed activations. The FP16/BF16 cuBLAS path
// checks capacity itself: leave room when tiling, but never grow for it.
inline size_t linear(const auto& a, int n, bool prefer_cublas = false) {
    if (!a.weight.present()) return 0;
    const auto& w = a.weight.dev.data ? a.weight.dev : a.weight.host.desc;
    const int k = static_cast<int>(w.shape[1]);
    size_t packed = 0;
    if (dtype_is_quantized(w.dtype) && k % 32 == 0) {
        packed = aligned(std::max(size_t(n) * row_nbytes(DType::Q8_1, k), cuda_ops::codec_verify_scratch_bytes(n, k)));
    } else if (prefer_cublas && (w.dtype == DType::F16 || w.dtype == DType::BF16)) {
        packed = aligned(size_t(n) * k * sizeof(uint16_t));
        if (w.dtype == DType::BF16) packed += aligned(w.nbytes());
    }
    return weights(a) + (a.clamp_input ? matrix(n, k) : 0) + packed;
}

inline size_t ffn(const auto& layer, int n, int hidden, bool prefer_cublas = false) {
    const auto h = matrix(n, hidden);
    const auto up = matrix(n, static_cast<int>(layer.up.weight.dim(0)));
    const auto gate = layer.gate.weight.present() ? up + linear(layer.gate, n, prefer_cublas) : 0;
    const auto post = layer.ffn_post.weight.present() ? h + weights(layer.ffn_post) : 0;
    return h + std::max({weights(layer.ffn_norm), up + linear(layer.up, n, prefer_cublas), up + gate,
                         up + linear(layer.down, n, prefer_cublas), post});
}

inline size_t projection(const auto& up, const auto& down, int n, size_t reusable, bool prefer_cublas = false) {
    const auto first = linear(up, n, prefer_cublas);
    if (!down.weight.present()) return first;
    const auto mid = static_cast<int>(up.weight.dim(0));
    const auto buffer = size_t(n) * mid <= reusable ? 0 : matrix(n, mid);
    return buffer + std::max(first, linear(down, n, prefer_cublas));
}

inline int window_rows(const auto& w, size_t layer, int gx, int gy) {
    if (!w.window_pattern || (layer + 1) % w.window_pattern == 0) return 0;
    if (w.cls.present()) throw std::invalid_argument("Windowed vision attention does not support a class token");
    if (gx <= w.window && gy <= w.window) return 0;
    return std::min(gy, w.window) * std::min(gx, w.window);
}

inline size_t patch(const auto& w, int n, bool prefer_cublas = false) {
    const auto pixels = matrix(n, 3 * w.info.patch_size * w.info.patch_size);
    const auto temporal = w.temporal.weight.present()
        ? matrix(n, w.info.hidden_size) + linear(w.temporal, n, prefer_cublas) : 0;
    return pixels + std::max(linear(w.patch, n, prefer_cublas), temporal);
}

// Split only independent rows. Balance the tiles to avoid a tiny GEMV tail.
inline int tile_rows(int rows, size_t available, const auto& cost) {
    const bool prefer_cublas = cost(std::min(rows, gemm_tile), true) <= available;
    const auto bytes = [&](int n) { return cost(n, prefer_cublas); };
    if (bytes(rows) <= available) return rows;
    int lo = 0, hi = rows;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (bytes(mid) <= available) lo = mid;
        else hi = mid;
    }
    if (!lo) throw std::logic_error("Vision workspace cannot hold one row");
    const int tiles = (rows + lo - 1) / lo;
    return (rows + tiles - 1) / tiles;
}

struct Plan {
    size_t extra_bytes;
    int separate_frames;
    bool redirect_scratch;
};

// The residual and up to four full image matrices (Q/K/V and attention
// input/output) must survive a global attention pass together. Keep as many
// as possible in the caller's arena, without moving its base or live marks.
struct Requirements {
    size_t frame_bytes;
    std::array<size_t, attention_frames + 1> temporary{};
    int frames = 0;

    void stage(int live, size_t bytes) {
        temporary[live] = std::max(temporary[live], bytes);
        frames = std::max(frames, live);
    }

    Plan plan(size_t available) const {
        Plan best{SIZE_MAX, 0, false};
        for (int separate = 0; separate <= frames; ++separate) {
            const auto fixed = separate * frame_bytes;
            size_t scratch = 0;
            for (int live = 1; live <= frames; ++live)
                scratch = std::max(scratch, temporary[live] + std::max(0, live - separate) * frame_bytes);
            if (scratch <= available && fixed < best.extra_bytes) best = {fixed, separate, false};
            if (fixed <= available && scratch < best.extra_bytes) best = {scratch, separate, true};
        }
        return best;
    }

    // A score tile with head_dim queries uses exactly one image frame:
    // head_dim * heads * keys floats. Reuse the same space for projections.
    // Never evict experts or reduce the image budget for this optional tile.
    Plan for_attention(size_t available, size_t budget, Plan minimum) const {
        if (frames < attention_frames || temporary[attention_frames] >= frame_bytes) return minimum;
        auto preferred = *this;
        preferred.stage(attention_frames, frame_bytes);
        const auto tiled = preferred.plan(available);
        return tiled.extra_bytes <= budget ? tiled : minimum;
    }
};

inline Requirements requirements(const auto& w, int gx, int gy) {
    const int h = w.info.hidden_size, patches = gx * gy, rows = patches + w.cls.present();
    const int count = patches / (w.info.spatial_merge * w.info.spatial_merge);
    Requirements need{matrix(rows, h)};
    // Keep a native GEMM tile even when the caller's text scratch is very small.
    const int batch = std::min(rows, gemm_tile), projected = std::min(count, gemm_tile);
    const auto reusable = size_t(w.gemma ? count : patches) * h;
    need.stage(1, std::max(upload(w.cls), patch(w, std::min(patches, batch))));
    need.stage(2, std::max({weights(w.pre_norm), weights(w.post_norm), weights(w.projector_norm),
                            upload(w.std_bias) + upload(w.std_scale), upload(w.soft_norm),
                            w.gemma4 ? matrix(1, h) : 0, projection(w.projector, w.projector_down, projected, reusable)}));
    for (size_t i = 0; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        const auto window = 4 * matrix(window_rows(w, i, gx, gy), h);
        need.stage(attention_frames, std::max({weights(l.attn_norm), linear(l.qkv, rows), linear(l.q, rows),
            linear(l.k, rows), linear(l.v, rows), weights(l.q_norm), weights(l.k_norm), upload(w.v_norm),
            window, linear(l.o, rows), weights(l.attn_post)}));
        need.stage(1, ffn(l, batch, h));
        if (l.deepstack_norm.weight.present())
            need.stage(3, std::max(weights(l.deepstack_norm),
                projection(l.deepstack_up, l.deepstack_down, projected, size_t(patches) * h)));
    }
    return need;
}

}  // namespace fusionrt::vision_workspace
