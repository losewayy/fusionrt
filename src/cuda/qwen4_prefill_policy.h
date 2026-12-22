#pragma once

#include "fusionrt/types.h"
#include "qwen4_prompt_math.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace fusionrt::qwen4_prefill {

// Version the arithmetic used for persisted prompt state. Decode and
// speculative verification keep their own tuned dispatch.
inline constexpr int kCheckpointRows = 16;
// Eight target rows cover a draft of up to seven tokens and its verifier.
// Use the same limit for a mixed-device prompt outside the layer sweep.
inline constexpr int kMixedRows = 8;
inline constexpr uint64_t kRankedRecipe = 0x46525443524b3032ULL;

// Short chunks need a rank workspace in every pool. The wider sweep and
// checkpoint-tail fast paths still require the native NVFP4 layout.
enum class RankedPrompt { Disabled, ChunksOnly, NativeFp4 };

template<class Pools>
RankedPrompt ranked_prompt(const Pools& pools) {
    if (pools.empty()) return RankedPrompt::Disabled;
    auto mode = RankedPrompt::NativeFp4;
    for (const auto& pool : pools) {
        if (!pool || !pool->preserve_ranks || !pool->async_ring || !pool->async_ring->device_ranks())
            return RankedPrompt::Disabled;
        if (pool->dtype_gate != DType::NVFP4) mode = RankedPrompt::ChunksOnly;
    }
    return mode;
}

// Do not cross an explicit checkpoint or consume the final logit row.
// If possible, split a width+1 remainder into two non-scalar groups.
inline constexpr int replay_rows(int remaining, int width, int to_anchor) noexcept {
    if (remaining <= 2 || width < 2) return 0;
    const int available = to_anchor > 0 && to_anchor < remaining ? to_anchor : remaining - 1;
    if (available < 2) return 0;
    if (available == width + 1 && width > 2) return width - 1;
    return available < width ? available : width;
}

// The final incomplete checkpoint must follow the same recurrence as resuming
// the aligned state and appending the remaining generated tokens one by one.
inline constexpr int aligned_prefix(int start, int count) noexcept {
    if (count <= 0) return 0;
    const auto end = static_cast<int64_t>(start) + count;
    if (end <= kCheckpointRows) return count;
    const auto remainder = end % kCheckpointRows;
    return remainder >= count ? 0 : count - static_cast<int>(remainder);
}

// A wider layer sweep may save complete passes over the cold weight bank.
// Increase storage by at most one microbatch. For each possible pass count,
// borrow only the smallest frame that preserves the original compute tiles.
// The caller admits the frame against current scratch and expert residency.
template<class TryFrame>
inline void try_wider_sweep(int rows, int baseline, int extra, int tile, int untiled,
                            int draft_suffix, TryFrame&& admit) {
    if (baseline <= 0 || rows <= baseline || tile <= 0 || extra <= 0 ||
        baseline % tile || draft_suffix < 0) return;
    const auto same_tail = [&](int width) {
        const int tail = (rows - 1) % width + 1;
        return tail > untiled && tail >= draft_suffix;
    };
    if (!same_tail(baseline)) return;
    const int old_passes = (rows - 1) / baseline + 1;
    const int limit = rows - baseline > extra ? baseline + extra : rows;
    const int minimum = (rows - 1) / limit + 1;
    // Do not combine checkpoint-bearing frames into a single sequence.
    for (int passes = minimum < 2 ? 2 : minimum; passes < old_passes; ++passes) {
        const auto size = (static_cast<int64_t>(rows - 1) / passes / tile + 1) * tile;
        if (size <= baseline || size > limit || size >= rows) continue;
        const int width = static_cast<int>(size);
        if (same_tail(width) && (rows - 1) / width + 1 == passes && admit(width)) return;
    }
}

// Transient dequantized KV headroom needed by QSA sparse prefill (`cuda_qwen4exp.cpp`):
// - Non-QSA models or unquantized KV (F16/BF16/FP8/F32) need 0 bytes.
// - K4V4 with QSA packed-cell geometry (nq=16, nkv=2, hd=256, blocks in [8..512] % 8)
//   uses qsa_try_cells(), which packs both K and V into 1x FP16 plane.
// - Other quantized KV dtypes (TQ3/K8V4/Q8_0/general K4V4) dequantize to 2x FP16 planes.
// Callers may drop this optional headroom at extreme context lengths (512K-1M) and
// fall back to zero-scratch paged qsa_sparse_gqa_f32 rather than collapsing wide sweeps.
inline constexpr size_t qsa_dequant_scratch_bytes(
    bool qsa_enabled, int qsa_top_k, DType kv_dtype,
    int total_kv_tokens, int nq, int nkv, int head_dim) noexcept {
    if (!qsa_enabled || qsa_top_k <= 0 || total_kv_tokens <= 0 || nkv <= 0 ||
        (head_dim != 128 && head_dim != 256)) return 0;
    const bool quant_kv = kv_dtype == DType::TQ3 || kv_dtype == DType::NVFP4 ||
                          kv_dtype == DType::K8V4 || kv_dtype == DType::K4V4 || kv_dtype == DType::Q8_0;
    if (!quant_kv) return 0;
    const bool packed_cells = (kv_dtype == DType::K4V4 || kv_dtype == DType::NVFP4) &&
                              nq == 16 && nkv == 2 &&
                              head_dim == 256 && qsa_top_k >= 8 && qsa_top_k <= 512 &&
                              (qsa_top_k % 8 == 0);
    const size_t plane_bytes = static_cast<size_t>(total_kv_tokens) *
                               static_cast<size_t>(nkv) * static_cast<size_t>(head_dim) *
                               sizeof(uint16_t);
    return (packed_cells ? plane_bytes : plane_bytes * 2) + (16ULL << 20);
}

inline constexpr uint64_t kCacheRecipe = 0x4652544350463032ULL;
inline bool enabled() noexcept {
    static const bool value = [] {
        const char* env = std::getenv("FUSIONRT_CANONICAL_PREFILL");
        return env && std::string_view(env) == "1";
    }();
    return value;
}

inline bool short_rows(int rows) noexcept { return active && rows >= 2 && rows < kCheckpointRows; }
inline bool aligned_checkpoint(int tokens) noexcept { return tokens > 0 && tokens % kCheckpointRows == 0; }

}  // namespace fusionrt::qwen4_prefill
