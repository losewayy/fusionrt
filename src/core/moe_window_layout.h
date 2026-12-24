#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace fusionrt::detail {

// Each of the two upload windows has three independent plane pointers.
// Offsets and scratch reservations are counted in physical expert slots.
struct MoeWindowLayout {
    struct Slice {
        size_t bank;
        size_t first;
    };
    std::array<std::array<Slice, 3>, 2> windows{};
    size_t retained = 0;
};

inline std::optional<MoeWindowLayout> plan_moe_windows(
    size_t slots, size_t previous_cutoff, size_t scratch, size_t aux,
    const std::array<size_t, 3>& stride, const std::array<size_t, 3>& plane_bytes,
    size_t alignment) noexcept {
    const size_t unit = stride[0];
    if (!unit || !alignment || unit % alignment || stride[1] != unit || stride[2] != unit ||
        !plane_bytes[0] || plane_bytes[0] % unit || plane_bytes[1] != plane_bytes[0] ||
        plane_bytes[2] != plane_bytes[0] || scratch > slots || aux > slots)
        return std::nullopt;
    const size_t chunk = plane_bytes[0] / unit;
    std::array<size_t, 3> remaining{slots - scratch, slots - aux, slots};
    MoeWindowLayout result;
    // Equal slices: take the largest remaining contiguous tail each time.
    // Work backwards from scratch so a slice cannot overlap its reservation.
    for (auto& window : result.windows) {
        for (auto& slice : window) {
            const auto it = std::max_element(remaining.begin(), remaining.end());
            if (*it < chunk) return std::nullopt;
            *it -= chunk;
            slice = {static_cast<size_t>(it - remaining.begin()), *it};
        }
    }
    result.retained = *std::min_element(remaining.begin(), remaining.end());
    // Moving the cutoff forward can only shrink the cold complement.
    if (result.retained <= previous_cutoff) return std::nullopt;
    return result;
}

// General byte-capacity borrow planner across 1..N pools and 2..3 unequal-stride banks.
struct MoeBorrowPool {
    size_t slots = 0;
    size_t slot_bytes = 0;
    std::array<size_t, 3> stride{};
};

struct MoeBorrowSlice {
    size_t pool = 0;
    size_t bank = 0;
    size_t offset = 0;
    size_t bytes = 0;
    bool valid() const noexcept { return bytes > 0; }
};

struct MoeBorrowLayout {
    MoeBorrowSlice scratch{};
    MoeBorrowSlice aux{};
    std::array<std::array<MoeBorrowSlice, 3>, 2> windows{};
    std::array<size_t, 3> plane_bytes{};
    std::vector<size_t> retained;
    size_t total_borrowed_bytes = 0;
};

// Pack transient prefill buffers (optional scratch, optional aux, and one or two
// 3-plane cold-expert windows) into the tails of one or more resident L1 pools
// by actual byte capacity. Supports unequal per-plane strides and multi-pool
// mixed-quant layouts while keeping at least 1 slot retained in every pool.
template<class ColdBytesFn>
inline std::optional<MoeBorrowLayout> plan_moe_borrow_layout(
    std::span<const MoeBorrowPool> pools, size_t scratch_bytes, size_t aux_bytes,
    size_t alignment, ColdBytesFn&& cold_bytes_fn, size_t windows = 2) {
    if (windows != 1 && windows != 2) return std::nullopt;
    if (pools.empty() || !alignment || (alignment & (alignment - 1)) != 0) return std::nullopt;
    const auto align_up = [alignment](size_t n) noexcept -> size_t {
        if (!n) return 0;
        const size_t mask = alignment - 1;
        return n > std::numeric_limits<size_t>::max() - mask ? 0 : ((n + mask) & ~mask);
    };
    const auto align_down = [alignment](size_t n) noexcept -> size_t {
        return n & ~(alignment - 1);
    };
    if ((scratch_bytes && !align_up(scratch_bytes)) || (aux_bytes && !align_up(aux_bytes))) return std::nullopt;
    scratch_bytes = align_up(scratch_bytes);
    aux_bytes = align_up(aux_bytes);

    for (const auto& p : pools) {
        if (p.slots <= 1 || !p.slot_bytes) return std::nullopt;
    }

    const size_t n_pools = pools.size();
    std::vector<size_t> retained(n_pools);
    for (size_t i = 0; i < n_pools; ++i) retained[i] = pools[i].slots;

    std::array<size_t, 3> need = cold_bytes_fn(std::span<const size_t>(retained));
    for (size_t b = 0; b < 3; ++b) {
        if (need[b]) {
            need[b] = align_up(need[b]);
            if (!need[b]) return std::nullopt;
        }
    }

    struct Item {
        enum class Kind { Scratch, Aux, Window };
        Kind kind;
        size_t window = 0;
        size_t plane = 0;
        size_t bytes = 0;
        int preferred_bank = -1;
        bool slot_align_tail = false;
    };

    bool widest_first = false;
    for (int iter = 0; iter < 32; ++iter) {
        std::vector<Item> items;
        items.reserve(8);
        if (scratch_bytes && aux_bytes && aux_bytes > scratch_bytes) {
            items.push_back({Item::Kind::Aux, 0, 0, aux_bytes, 1, true});
            items.push_back({Item::Kind::Scratch, 0, 0, scratch_bytes, 0, true});
        } else {
            if (scratch_bytes) items.push_back({Item::Kind::Scratch, 0, 0, scratch_bytes, 0, true});
            if (aux_bytes) items.push_back({Item::Kind::Aux, 0, 0, aux_bytes, 1, true});
        }
        std::vector<Item> win_items;
        win_items.reserve(6);
        for (size_t w = 0; w < windows; ++w) {
            for (size_t p = 0; p < 3; ++p) {
                if (need[p]) win_items.push_back({Item::Kind::Window, w, p, need[p], -1, false});
            }
        }
        // Pack largest window planes first so wide down-projections get priority on deep banks.
        items.insert(items.end(), win_items.begin(), win_items.end());
        const auto first = widest_first ? items.begin() : items.end() - win_items.size();
        std::stable_sort(first, items.end(), [](const Item& a, const Item& b) { return a.bytes > b.bytes; });

        std::vector<std::array<size_t, 3>> cursor(n_pools);
        std::vector<size_t> pool_retained(n_pools);
        for (size_t i = 0; i < n_pools; ++i) {
            pool_retained[i] = pools[i].slots;
            for (size_t b = 0; b < 3; ++b) {
                cursor[i][b] = pools[i].stride[b] ? pools[i].slots * pools[i].stride[b] : 0;
            }
        }

        MoeBorrowLayout candidate;
        candidate.plane_bytes = need;
        bool ok = true;

        for (const auto& item : items) {
            bool found = false;
            size_t best_pool = 0;
            size_t best_bank = 0;
            size_t best_offset = 0;
            size_t best_size = 0;
            size_t best_cost = std::numeric_limits<size_t>::max();
            bool best_pref = false;
            size_t best_rem = 0;

            for (size_t i = 0; i < n_pools; ++i) {
                for (size_t b = 0; b < 3; ++b) {
                    const size_t stride = pools[i].stride[b];
                    if (!stride || cursor[i][b] < stride) continue;
                    const size_t bank_cap = pools[i].slots * stride;
                    size_t alloc_size = item.bytes;
                    size_t off = 0;
                    // When placing scratch/aux at the very end of an untouched bank, align
                    // to a slot multiple if it still fits; this preserves incremental tail restore.
                    const bool at_tail = item.slot_align_tail && cursor[i][b] == bank_cap && (stride % alignment == 0);
                    if (at_tail) {
                        const size_t need_slots = 1 + (item.bytes - 1) / stride;
                        if (need_slots < pools[i].slots) {
                            alloc_size = need_slots * stride;
                            off = (pools[i].slots - need_slots) * stride;
                        }
                    }
                    if (!off) {
                        if (cursor[i][b] < item.bytes + stride) continue;
                        off = align_down(cursor[i][b] - item.bytes);
                        if (off < stride) continue;
                        alloc_size = item.bytes;
                    }
                    const size_t bank_ret = off / stride;
                    const size_t extra_slots = bank_ret < pool_retained[i] ? (pool_retained[i] - bank_ret) : 0;
                    const size_t cost = extra_slots * pools[i].slot_bytes;
                    const bool pref = (item.preferred_bank >= 0 && static_cast<size_t>(item.preferred_bank) == b);
                    const size_t rem = off;
                    bool better = false;
                    if (!found || cost < best_cost) {
                        better = true;
                    } else if (cost == best_cost) {
                        if (pref != best_pref) better = pref;
                        else if (rem > best_rem) better = true;
                    }
                    if (better) {
                        found = true;
                        best_pool = i;
                        best_bank = b;
                        best_offset = off;
                        best_size = alloc_size;
                        best_cost = cost;
                        best_pref = pref;
                        best_rem = rem;
                    }
                }
            }
            if (!found) {
                ok = false;
                break;
            }
            cursor[best_pool][best_bank] = best_offset;
            const size_t new_ret = best_offset / pools[best_pool].stride[best_bank];
            if (new_ret < pool_retained[best_pool]) pool_retained[best_pool] = new_ret;

            const MoeBorrowSlice placed{best_pool, best_bank, best_offset, best_size};
            if (item.kind == Item::Kind::Scratch) candidate.scratch = placed;
            else if (item.kind == Item::Kind::Aux) candidate.aux = placed;
            else candidate.windows[item.window][item.plane] = placed;
        }

        if (!ok) {
            // Scratch can steal the only bank wide enough for an upload.
            // Keep successful layouts unchanged; retry with the widest spans first.
            if (widest_first || (!scratch_bytes && !aux_bytes)) return std::nullopt;
            widest_first = true;
            continue;
        }

        auto next_need = cold_bytes_fn(std::span<const size_t>(pool_retained));
        bool converged = true;
        for (size_t b = 0; b < 3; ++b) {
            if (next_need[b]) {
                next_need[b] = align_up(next_need[b]);
                if (!next_need[b]) return std::nullopt;
            }
            if (next_need[b] > need[b]) {
                need[b] = next_need[b];
                converged = false;
            }
        }
        if (converged) {
            size_t total_borrowed = 0;
            for (size_t i = 0; i < n_pools; ++i) {
                total_borrowed += (pools[i].slots - pool_retained[i]) * pools[i].slot_bytes;
            }
            candidate.retained = std::move(pool_retained);
            candidate.total_borrowed_bytes = total_borrowed;
            return candidate;
        }
    }
    return std::nullopt;
}

}  // namespace fusionrt::detail
