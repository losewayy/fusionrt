#include "cuda_elastic_pinned_l2.h"
#include "../io/direct_mapped_reader.h"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <syncstream>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#endif

namespace fusionrt {
namespace {

struct SlabLayout {
    size_t gate_off = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t total_bytes = 0;
    bool valid = false;
};

SlabLayout compute_slab_layout(size_t count,
                               size_t unit_gate,
                               size_t unit_up,
                               size_t unit_down) noexcept {
    constexpr size_t kAlign = 64;
    auto align_up = [](size_t v, size_t& out) noexcept -> bool {
        if (v > std::numeric_limits<size_t>::max() - (kAlign - 1)) return false;
        out = (v + (kAlign - 1)) & ~(kAlign - 1);
        return true;
    };
    auto add_plane = [&](size_t unit_bytes, size_t& cursor, size_t& plane_off) noexcept -> bool {
        plane_off = cursor;
        if (unit_bytes == 0 || count == 0) return true;
        if (count > std::numeric_limits<size_t>::max() / unit_bytes) return false;
        size_t padded = 0;
        if (!align_up(count * unit_bytes, padded)) return false;
        if (cursor > std::numeric_limits<size_t>::max() - padded) return false;
        cursor += padded;
        return true;
    };

    SlabLayout out;
    size_t cursor = 0;
    if (!add_plane(unit_gate, cursor, out.gate_off)) return {};
    if (!add_plane(unit_up, cursor, out.up_off)) return {};
    if (!add_plane(unit_down, cursor, out.down_off)) return {};
    out.total_bytes = cursor;
    out.valid = (cursor > 0);
    return out;
}

bool fill_slab_single_alloc(ElasticPinnedL2::Slab& slab,
                            const SlabLayout& layout,
                            size_t unit_gate,
                            size_t unit_up,
                            size_t unit_down,
                            std::shared_ptr<uint8_t> (*alloc_fn)(size_t)) {
    if (!layout.valid) return false;
    std::shared_ptr<uint8_t> backing = alloc_fn(layout.total_bytes);
    if (!backing) return false;
    uint8_t* const base = backing.get();
    if (unit_gate > 0) slab.gate_host = std::shared_ptr<uint8_t>(backing, base + layout.gate_off);
    if (unit_up > 0) slab.up_host = std::shared_ptr<uint8_t>(backing, base + layout.up_off);
    if (unit_down > 0) slab.down_host = std::shared_ptr<uint8_t>(backing, base + layout.down_off);
    return true;
}

void sort_locality_bands(std::vector<PinL2Candidate>& cands, size_t start_offset = 0) {
    // Preserve heat/tier priority across 256-slot bands while sorting each band
    // by (layer, expert) so NVMe reads become ascending sequential I/O.
    constexpr size_t kLocalityBand = 256;
    for (size_t off = start_offset; off < cands.size(); off += kLocalityBand) {
        const size_t end = std::min(cands.size(), off + kLocalityBand);
        std::sort(cands.begin() + static_cast<std::ptrdiff_t>(off),
                  cands.begin() + static_cast<std::ptrdiff_t>(end),
                  [](const PinL2Candidate& a, const PinL2Candidate& b) {
                      return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
                  });
    }
}

}  // namespace

void ElasticPinnedL2::start(int device_id,
                            int num_layers,
                            int num_experts,
                            size_t unit_gate,
                            size_t unit_up,
                            size_t unit_down,
                            int ram_reserve_mib,
                            std::vector<std::shared_ptr<const ExpertStore>> stores,
                            std::vector<PinL2Candidate> candidates,
                            size_t pinned_budget_cap_bytes,
                            size_t total_budget_cap_bytes) {
    release();
    const size_t unit = unit_gate + unit_up + unit_down;
    if (num_layers <= 0 || num_experts <= 0 || unit == 0 || candidates.empty()) return;

    // Release clean read-only mmap weight-upload pages back to standby so
    // available RAM reflects real headroom rather than just-uploaded L1 pages.
    (void)elastic_host::reclaim_if_pressured(/*force=*/true);
    const size_t avail = query_host_available_memory_bytes();
    floor_bytes_ = compute_pin_l2_floor_bytes(ram_reserve_mib);
    anon_floor_bytes_ = std::min(floor_bytes_, compute_pageable_l2_floor_bytes(ram_reserve_mib));
    const size_t total_cap = total_budget_cap_bytes == 0 ? pinned_budget_cap_bytes : total_budget_cap_bytes;
    const size_t pinned_avail_budget = pin_l2_budget_bytes(avail, floor_bytes_, pinned_budget_cap_bytes);
    const size_t total_avail_budget = pin_l2_budget_bytes(avail, anon_floor_bytes_, total_cap);
    const PinL2TierBudgets tiers{std::min(pinned_avail_budget, total_avail_budget), total_avail_budget};
    if (tiers.total_bytes < unit) {
        std::clog << "MoE elastic pinned L2: skipped (avail_mib=" << (avail >> 20)
                  << " floor_mib=" << (floor_bytes_ >> 20)
                  << " anon_floor_mib=" << (anon_floor_bytes_ >> 20) << ")\n";
        return;
    }

    // Priority order: cold experts (hottest first), then elastic tail,
    // then prefill-borrow tail (highest L1 slot first, matching borrow order).
    std::sort(candidates.begin(), candidates.end(), [](const PinL2Candidate& a, const PinL2Candidate& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.tier > 0 && a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
        if (a.heat != b.heat) return a.heat > b.heat;
        return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
    });

    const size_t pinned_slots_budget = tiers.pinned_bytes / unit;
    const size_t total_slots_budget = tiers.total_bytes / unit;
    size_t pinned_slots_cap = pinned_slots_budget;
    int spare_count = 0;
    Slab spare_slab;
    if (pinned_slots_cap >= static_cast<size_t>(kSwapSpareSlots + kSlabSlots)) {
        const SlabLayout spare_layout = compute_slab_layout(
            static_cast<size_t>(kSwapSpareSlots), unit_gate, unit_up, unit_down);
        spare_slab.count = kSwapSpareSlots;
        spare_slab.pinned = true;
        if (fill_slab_single_alloc(spare_slab, spare_layout, unit_gate, unit_up, unit_down, &alloc_pinned)) {
            spare_count = kSwapSpareSlots;
            pinned_slots_cap -= static_cast<size_t>(kSwapSpareSlots);
        } else {
            spare_slab = {};
        }
    }

    const size_t cand_budget_slots = spare_count > 0
        ? (total_slots_budget > static_cast<size_t>(spare_count) ? total_slots_budget - static_cast<size_t>(spare_count) : 0)
        : total_slots_budget;
    const size_t target = std::min(candidates.size(), cand_budget_slots);
    if (target == 0) return;
    candidates.resize(target);

    sort_locality_bands(candidates);

    device_id_ = device_id;
    num_layers_ = num_layers;
    E_ = num_experts;
    unit_gate_ = unit_gate;
    unit_up_ = unit_up;
    unit_down_ = unit_down;
    target_slots_ = static_cast<int>(target);
    pinned_slots_cap_ = static_cast<int>(std::min(target, pinned_slots_cap));

    const size_t total_gids = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
    map_size_ = total_gids;
    map_ = std::make_unique<std::atomic<int32_t>[]>(total_gids);
    for (size_t i = 0; i < total_gids; ++i) map_[i].store(-1, std::memory_order_relaxed);

    const size_t ptr_count = target + static_cast<size_t>(spare_count);
    gate_ptrs_.assign(ptr_count, nullptr);
    if (unit_up_ > 0) up_ptrs_.assign(ptr_count, nullptr);
    down_ptrs_.assign(ptr_count, nullptr);
    slot_pinned_.assign(ptr_count, 0);
    slab_tail_.assign(ptr_count, 0);
    slot_to_gid_.assign(ptr_count, -1);
    swap_free_slots_.clear();
    quarantine_spares_.clear();
    quarantine_demotions_.clear();
    if (spare_count > 0) {
        spare_slab.slot_begin = static_cast<int>(target);
        for (int i = 0; i < spare_count; ++i) {
            const size_t s = target + static_cast<size_t>(i);
            if (unit_gate_ > 0) gate_ptrs_[s] = spare_slab.gate_host.get() + static_cast<size_t>(i) * unit_gate_;
            if (unit_up_ > 0) up_ptrs_[s] = spare_slab.up_host.get() + static_cast<size_t>(i) * unit_up_;
            if (unit_down_ > 0) down_ptrs_[s] = spare_slab.down_host.get() + static_cast<size_t>(i) * unit_down_;
            slot_pinned_[s] = 1;
            slab_tail_[s] = static_cast<uint8_t>(spare_count - i - 1);
            slot_to_gid_[s] = -1;
        }
        swap_free_slots_.reserve(static_cast<size_t>(spare_count));
        for (int i = spare_count - 1; i >= 0; --i) {
            swap_free_slots_.push_back(static_cast<int32_t>(target + static_cast<size_t>(i)));
        }
        swap_spare_slab_ = std::move(spare_slab);
    }

    ready_slots_.store(0, std::memory_order_relaxed);
    packing_.store(true, std::memory_order_release);
    active_.store(true, std::memory_order_release);

    const size_t planned_pinned_slots = static_cast<size_t>(pinned_slots_cap_) + static_cast<size_t>(spare_count);
    const size_t planned_anon_slots = target - static_cast<size_t>(pinned_slots_cap_);
    std::clog << "MoE elastic pinned L2: async target_slots=" << target
              << " target_mib=" << ((target * unit) >> 20)
              << " pinned_mib=" << ((planned_pinned_slots * unit) >> 20)
              << " cpu_l2_mib=" << ((planned_anon_slots * unit) >> 20)
              << " spare_slots=" << spare_count
              << " avail_mib=" << (avail >> 20)
              << " floor_mib=" << (floor_bytes_ >> 20)
              << " anon_floor_mib=" << (anon_floor_bytes_ >> 20) << '\n';

    // Populate slabs asynchronously on a dedicated low-contention background
    // thread so model load / cold TTFT pay zero stall and inference CPU workers
    // remain 100% uncontended.
    worker_ = std::jthread([this, stores = std::move(stores), cands = std::move(candidates)](std::stop_token stop) {
        populate_loop(stop, stores, cands);
    });
}

void ElasticPinnedL2::release() {
    stop_worker();
    packing_.store(false, std::memory_order_release);
    active_.store(false, std::memory_order_release);
    if (map_) {
        for (size_t i = 0; i < map_size_; ++i) map_[i].store(-1, std::memory_order_relaxed);
    }
    std::lock_guard lock(mu_);
    slabs_.clear();
    swap_spare_slab_ = {};
    swap_free_slots_.clear();
    quarantine_spares_.clear();
    quarantine_demotions_.clear();
    gate_ptrs_.clear();
    up_ptrs_.clear();
    down_ptrs_.clear();
    slot_pinned_.clear();
    slab_tail_.clear();
    slot_to_gid_.clear();
    map_.reset();
    map_size_ = 0;
    ready_slots_.store(0, std::memory_order_relaxed);
    target_slots_ = 0;
    pinned_slots_cap_ = 0;
}

int32_t ElasticPinnedL2::acquire_swap_spare() noexcept {
    if (!enabled() || packing()) return -1;
    std::lock_guard lock(mu_);
    if (swap_free_slots_.empty()) return -1;
    const int32_t slot = swap_free_slots_.back();
    swap_free_slots_.pop_back();
    return slot;
}

void ElasticPinnedL2::release_unused_swap_spare(int32_t slot) noexcept {
    if (slot < 0) return;
    std::lock_guard lock(mu_);
    const size_t s = static_cast<size_t>(slot);
    if (s < slot_pinned_.size() && slot_pinned_[s] != 0) {
        swap_free_slots_.push_back(slot);
    }
}

uint8_t* ElasticPinnedL2::writable_ptr(int32_t slot, size_t plane) noexcept {
    if (slot < 0) return nullptr;
    const size_t s = static_cast<size_t>(slot);
    if (s >= slot_pinned_.size() || slot_pinned_[s] == 0) return nullptr;
    if (plane == 0) return s < gate_ptrs_.size() ? const_cast<uint8_t*>(gate_ptrs_[s]) : nullptr;
    if (plane == 1) return s < up_ptrs_.size() ? const_cast<uint8_t*>(up_ptrs_[s]) : nullptr;
    if (plane == 2) return s < down_ptrs_.size() ? const_cast<uint8_t*>(down_ptrs_[s]) : nullptr;
    return nullptr;
}

void ElasticPinnedL2::commit_swap(int victim_pl, int victim_e, int32_t dst_slot,
                                  int promo_pl, int promo_e, int32_t src_slot) noexcept {
    if (!active_.load(std::memory_order_acquire) || !map_) return;
    std::lock_guard lock(mu_);
    int32_t mapped_v_gid = -1;
    if (victim_pl >= 0 && victim_pl < num_layers_ && victim_e >= 0 && victim_e < E_ && dst_slot >= 0) {
        const size_t v_gid = static_cast<size_t>(victim_pl) * static_cast<size_t>(E_) + static_cast<size_t>(victim_e);
        const size_t d = static_cast<size_t>(dst_slot);
        if (v_gid < map_size_ && d < slot_to_gid_.size()) {
            slot_to_gid_[d] = static_cast<int32_t>(v_gid);
            if (d < slab_tail_.size()) slab_tail_[d] = 0;
            map_[v_gid].store(dst_slot, std::memory_order_release);
            mapped_v_gid = static_cast<int32_t>(v_gid);
        }
    }
    if (promo_pl >= 0 && promo_pl < num_layers_ && promo_e >= 0 && promo_e < E_ && src_slot >= 0) {
        const size_t p_gid = static_cast<size_t>(promo_pl) * static_cast<size_t>(E_) + static_cast<size_t>(promo_e);
        const size_t s = static_cast<size_t>(src_slot);
        if (p_gid < map_size_ && s < slot_to_gid_.size() &&
            map_[p_gid].load(std::memory_order_relaxed) == src_slot) {
            map_[p_gid].store(-1, std::memory_order_release);
            slot_to_gid_[s] = -1;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
            if (s < slot_pinned_.size() && slot_pinned_[s] != 0) {
                quarantine_spares_.push_back(src_slot);
            } else if (mapped_v_gid >= 0 && dst_slot >= 0) {
                // Anonymous CPU-L2 slot: keep victim live in pinned dst_slot until
                // the next quiescent step boundary, then copy dst->src and recycle
                // the DMA-pinned dst_slot back to swap_free_slots_.
                quarantine_demotions_.push_back({dst_slot, src_slot, mapped_v_gid});
            }
        }
    }
}

void ElasticPinnedL2::reclaim_quarantined_spares() noexcept {
    std::lock_guard lock(mu_);
    if (!quarantine_spares_.empty()) {
        swap_free_slots_.insert(swap_free_slots_.end(), quarantine_spares_.begin(), quarantine_spares_.end());
        quarantine_spares_.clear();
    }
    if (!quarantine_demotions_.empty()) {
        for (const auto& dem : quarantine_demotions_) {
            const size_t d = static_cast<size_t>(dem.pinned_slot);
            const size_t s = static_cast<size_t>(dem.anon_slot);
            const size_t gid = static_cast<size_t>(dem.gid);
            if (dem.pinned_slot < 0 || dem.anon_slot < 0 || dem.gid < 0 ||
                gid >= map_size_ || d >= slot_to_gid_.size() || s >= slot_to_gid_.size()) {
                continue;
            }
            if (map_[gid].load(std::memory_order_relaxed) != dem.pinned_slot ||
                slot_to_gid_[d] != dem.gid) {
                continue;
            }
            if ((unit_gate_ > 0 && (!gate_ptrs_[d] || !gate_ptrs_[s])) ||
                (unit_up_ > 0 && (!up_ptrs_[d] || !up_ptrs_[s])) ||
                (unit_down_ > 0 && (!down_ptrs_[d] || !down_ptrs_[s]))) {
                continue;
            }
            if (unit_gate_ > 0) std::memcpy(const_cast<uint8_t*>(gate_ptrs_[s]), gate_ptrs_[d], unit_gate_);
            if (unit_up_ > 0) std::memcpy(const_cast<uint8_t*>(up_ptrs_[s]), up_ptrs_[d], unit_up_);
            if (unit_down_ > 0) std::memcpy(const_cast<uint8_t*>(down_ptrs_[s]), down_ptrs_[d], unit_down_);
            slot_to_gid_[s] = dem.gid;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
            map_[gid].store(dem.anon_slot, std::memory_order_release);
            slot_to_gid_[d] = -1;
            if (d < slot_pinned_.size() && slot_pinned_[d] != 0) {
                swap_free_slots_.push_back(dem.pinned_slot);
            }
        }
        quarantine_demotions_.clear();
    }
}

size_t ElasticPinnedL2::trim_if_pressured(size_t simulated_avail_bytes, bool force_simulated) {
    if (!enabled()) return 0;
    size_t avail = force_simulated ? simulated_avail_bytes : query_host_available_memory_bytes();
    if ((!force_simulated && avail == 0) || avail >= floor_bytes_) return 0;

    // Only stop the background worker and trim when free RAM drops below the
    // current tail slab's floor: pageable anonymous tails use anon_floor_bytes_
    // so steady-state RAM between anon_floor_bytes_ and floor_bytes_ is retained.
    auto needs_trim_for_tail = [this, force_simulated](size_t cur_avail) -> bool {
        if ((!force_simulated && cur_avail == 0) || cur_avail >= floor_bytes_) return false;
        std::lock_guard lock(mu_);
        if (slabs_.empty()) return false;
        const size_t tail_floor = slabs_.back().pinned ? floor_bytes_ : anon_floor_bytes_;
        return cur_avail < tail_floor;
    };
    if (!needs_trim_for_tail(avail)) return 0;

    if (!force_simulated) {
        // Reclaim clean read-only mmap working-set pages (e.g. PLE, embeddings,
        // streamed weights) back to the OS standby list before evicting L2
        // slabs for apparent RAM pressure.
        (void)elastic_host::reclaim_if_pressured(/*force=*/true);
        avail = query_host_available_memory_bytes();
        if (!needs_trim_for_tail(avail)) return 0;
    }

    // Stop background population before mutating slabs_ so no new slabs are pushed.
    stop_worker();
    packing_.store(false, std::memory_order_release);

    std::lock_guard lock(mu_);
    if (slabs_.empty()) return 0;
    const size_t unit = unit_gate_ + unit_up_ + unit_down_;
    // Trim to the active tail tier's floor so a slight dip below
    // anon_floor_bytes_ releases pageable tail slabs without immediately
    // cascading through DMA-pinned slabs up to the higher floor_bytes_.
    // If pressure persists once all anonymous slabs are gone, the next call
    // sees a pinned tail and trims pinned slabs up to floor_bytes_.
    const size_t active_floor = slabs_.back().pinned ? floor_bytes_ : anon_floor_bytes_;
    if (avail >= active_floor) return 0;
    const size_t deficit = active_floor - avail;
    size_t freed_bytes = 0;
    int freed_slabs = 0;
    while (!slabs_.empty() && freed_bytes < deficit) {
        const Slab& tail = slabs_.back();
        const int begin = tail.slot_begin;
        const int end = tail.slot_begin + tail.count;
        const auto in_tail = [begin, end](int32_t slot) { return slot >= begin && slot < end; };
        std::erase_if(swap_free_slots_, in_tail);
        std::erase_if(quarantine_spares_, in_tail);
        std::erase_if(quarantine_demotions_, [&](const PendingDemotion& dem) {
            if (!in_tail(dem.anon_slot) && !in_tail(dem.pinned_slot)) return false;
            if (dem.pinned_slot >= 0 && !in_tail(dem.pinned_slot)) {
                const size_t d = static_cast<size_t>(dem.pinned_slot);
                const size_t gid = static_cast<size_t>(dem.gid);
                if (dem.gid >= 0 && gid < map_size_ && d < slot_to_gid_.size() &&
                    map_[gid].load(std::memory_order_relaxed) == dem.pinned_slot &&
                    slot_to_gid_[d] == dem.gid) {
                    map_[gid].store(-1, std::memory_order_release);
                    slot_to_gid_[d] = -1;
                    if (d < slot_pinned_.size() && slot_pinned_[d] != 0) {
                        swap_free_slots_.push_back(dem.pinned_slot);
                    }
                }
            }
            return true;
        });
        for (int i = 0; i < tail.count; ++i) {
            const size_t s = static_cast<size_t>(begin + i);
            if (s < slot_to_gid_.size() && slot_to_gid_[s] >= 0) {
                const size_t idx = static_cast<size_t>(slot_to_gid_[s]);
                if (idx < map_size_) map_[idx].store(-1, std::memory_order_release);
                slot_to_gid_[s] = -1;
            }
            if (s < gate_ptrs_.size()) gate_ptrs_[s] = nullptr;
            if (s < up_ptrs_.size()) up_ptrs_[s] = nullptr;
            if (s < down_ptrs_.size()) down_ptrs_[s] = nullptr;
            if (s < slot_pinned_.size()) slot_pinned_[s] = 0;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
        }
        const size_t slab_bytes = static_cast<size_t>(tail.count) * unit;
        ready_slots_.fetch_sub(tail.count, std::memory_order_release);
        slabs_.pop_back();
        freed_bytes += slab_bytes;
        ++freed_slabs;
    }
    if (freed_slabs > 0) {
        std::clog << "MoE elastic pinned L2 trim: freed_slabs=" << freed_slabs
                  << " freed_mib=" << (freed_bytes >> 20)
                  << " remaining_slots=" << ready_slots_.load(std::memory_order_relaxed)
                  << " avail_mib=" << (avail >> 20)
                  << " active_floor_mib=" << (active_floor >> 20)
                  << " floor_mib=" << (floor_bytes_ >> 20)
                  << " anon_floor_mib=" << (anon_floor_bytes_ >> 20) << '\n';
    }
    return freed_bytes;
}

void ElasticPinnedL2::stop_worker() {
    if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
    }
}

std::shared_ptr<uint8_t> ElasticPinnedL2::alloc_pinned(size_t bytes) {
    if (bytes == 0) return {};
    void* p = nullptr;
    if (cuda_host_alloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* ptr) {
        if (ptr) (void)cuda_host_free(ptr);
    });
}

std::shared_ptr<uint8_t> ElasticPinnedL2::alloc_pageable(size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - 63u) return {};
#ifdef _WIN32
    void* p = _aligned_malloc(bytes, 64);
    if (!p) return {};
    return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* ptr) {
        if (ptr) _aligned_free(ptr);
    });
#else
    const size_t aligned_bytes = (bytes + 63u) & ~size_t{63u};
    void* p = std::aligned_alloc(64, aligned_bytes);
    if (!p) return {};
    return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* ptr) {
        if (ptr) std::free(ptr);
    });
#endif
}

void ElasticPinnedL2::populate_loop(std::stop_token stop,
                                    const std::vector<std::shared_ptr<const ExpertStore>>& stores,
                                    std::vector<PinL2Candidate> cands) {
    const auto t0 = std::chrono::steady_clock::now();
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (device_id_ >= 0) (void)cudaSetDevice(device_id_);

    const size_t unit = unit_gate_ + unit_up_ + unit_down_;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned pack_threads = std::clamp(hw >= 8 ? hw / 2 : 4u, 2u, 12u);
    DirectMappedReader direct_reader;
    std::vector<DirectMappedReader::ThreadScratch> scratches(pack_threads);
    std::atomic<uint64_t> direct_io_planes{0};
    std::atomic<uint64_t> fallback_planes{0};
    bool low_prio_active = false;
    auto set_worker_low_priority = [&](bool low) {
        if (low == low_prio_active) return;
        low_prio_active = low;
#ifdef _WIN32
        (void)SetThreadPriority(GetCurrentThread(),
                                low ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
#endif
    };

    // Track continuous foreground busy duration so short bursts / cold prefill get
    // 100% uncontended WDDM + NVMe, while long continuous Agent sessions still make
    // steady low-priority trickle progress instead of starving warmup indefinitely.
    constexpr auto kYieldGrace = std::chrono::milliseconds(1500);
    constexpr auto kTrickleCooldown = std::chrono::milliseconds(120);
    auto busy_since = std::chrono::steady_clock::time_point{};
    bool was_busy = false;

    // Persistent helper pool launched once for the entire warmup loop so slabs
    // avoid repeated OS thread spawn/join overhead. Trickle mode leaves all
    // helpers parked and executes exclusively on coordinator thread 0.
    struct PackPoolState {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        uint64_t generation = 0;
        bool shutdown = false;
        unsigned active_threads = 1;
        unsigned remaining_helpers = 0;

        size_t cursor = 0;
        int cap = 0;
        uint8_t* gate_base = nullptr;
        uint8_t* up_base = nullptr;
        uint8_t* down_base = nullptr;
        bool yield_on_fg = false;
        std::atomic<int> next_i{0};
        std::atomic<bool> aborted{false};
    } pool;

    auto run_slab_work = [&](unsigned tid,
                             size_t slab_cursor,
                             int slab_cap,
                             uint8_t* gate_base,
                             uint8_t* up_base,
                             uint8_t* down_base,
                             bool yield_on_fg) {
        auto fg_mid_since = std::chrono::steady_clock::time_point{};
        bool fg_mid_seen = false;
        bool mid_trickle = false;
        while (!pool.aborted.load(std::memory_order_relaxed)) {
            if (stop.stop_requested()) {
                pool.aborted.store(true, std::memory_order_relaxed);
                break;
            }
            // In idle burst mode, if a new foreground request arrives mid-slab,
            // yield for the grace window; if the request continues past grace,
            // drop helper threads (tid > 0) and let tid 0 finish gently at
            // low priority so mid-slab work can never starve indefinitely.
            if (yield_on_fg && foreground_busy_.load(std::memory_order_acquire) > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (!fg_mid_seen) {
                    fg_mid_seen = true;
                    fg_mid_since = now;
                }
                if (now - fg_mid_since < kYieldGrace) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    continue;
                }
                if (tid > 0) break;
                if (!mid_trickle) {
                    mid_trickle = true;
                    set_worker_low_priority(true);
                }
            } else {
                fg_mid_seen = false;
            }
            const int i = pool.next_i.fetch_add(1, std::memory_order_relaxed);
            if (i >= slab_cap) break;
            const auto& c = cands[slab_cursor + static_cast<size_t>(i)];
            if (c.pl < 0 || static_cast<size_t>(c.pl) >= stores.size() || !stores[static_cast<size_t>(c.pl)])
                continue;
            const auto& store = *stores[static_cast<size_t>(c.pl)];
            auto& scratch = scratches[tid];
            auto pack_plane = [&](size_t plane, uint8_t* dst, size_t unit_bytes) {
                if (unit_bytes == 0) return;
                if (direct_reader.pack_expert_plane_or_fallback(store, plane, c.e, dst, unit_bytes, scratch)) {
                    direct_io_planes.fetch_add(1, std::memory_order_relaxed);
                } else {
                    fallback_planes.fetch_add(1, std::memory_order_relaxed);
                }
            };
            if (unit_gate_ > 0)
                pack_plane(0, gate_base + static_cast<size_t>(i) * unit_gate_, unit_gate_);
            if (unit_up_ > 0)
                pack_plane(1, up_base + static_cast<size_t>(i) * unit_up_, unit_up_);
            if (unit_down_ > 0)
                pack_plane(2, down_base + static_cast<size_t>(i) * unit_down_, unit_down_);
            if (mid_trickle) std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
    };

    std::vector<std::thread> helpers;
    struct PoolGuard {
        PackPoolState& pool;
        std::vector<std::thread>& helpers;
        ~PoolGuard() {
            {
                std::lock_guard lock(pool.mu);
                pool.shutdown = true;
                ++pool.generation;
            }
            pool.cv_work.notify_all();
            for (auto& th : helpers) {
                if (th.joinable()) th.join();
            }
        }
    } pool_guard{pool, helpers};

    if (pack_threads > 1) {
        helpers.reserve(pack_threads - 1);
        for (unsigned t = 1; t < pack_threads; ++t) {
            helpers.emplace_back([&, t]() {
                uint64_t seen_gen = 0;
                for (;;) {
                    size_t s_cursor = 0;
                    int s_cap = 0;
                    uint8_t* s_gate = nullptr;
                    uint8_t* s_up = nullptr;
                    uint8_t* s_down = nullptr;
                    bool s_yield = false;
                    {
                        std::unique_lock lock(pool.mu);
                        pool.cv_work.wait(lock, [&]() {
                            return pool.shutdown || (pool.generation != seen_gen && t < pool.active_threads);
                        });
                        if (pool.shutdown) break;
                        seen_gen = pool.generation;
                        s_cursor = pool.cursor;
                        s_cap = pool.cap;
                        s_gate = pool.gate_base;
                        s_up = pool.up_base;
                        s_down = pool.down_base;
                        s_yield = pool.yield_on_fg;
                    }
                    run_slab_work(t, s_cursor, s_cap, s_gate, s_up, s_down, s_yield);
                    {
                        std::lock_guard lock(pool.mu);
                        if (--pool.remaining_helpers == 0) {
                            pool.cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    auto acquire_pack_mode = [&]() -> int {
        // Returns 0 if stopped, 1 for low-priority foreground trickle, 2 for full idle burst.
        while (!stop.stop_requested()) {
            if (foreground_busy_.load(std::memory_order_acquire) <= 0) {
                was_busy = false;
                set_worker_low_priority(false);
                return 2;
            }
            const auto now = std::chrono::steady_clock::now();
            if (!was_busy) {
                was_busy = true;
                busy_since = now;
            }
            if (now - busy_since >= kYieldGrace) {
                set_worker_low_priority(true);
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        return 0;
    };

    size_t cursor = 0;
    size_t pinned_slots_used = 0;
    size_t anon_slots_used = 0;
    bool pinned_exhausted = (pinned_slots_cap_ <= 0);
    while (cursor < cands.size() && !stop.stop_requested()) {
        const int mode = acquire_pack_mode();
        if (mode == 0) break;
        if (heat_dirty_.exchange(false, std::memory_order_acq_rel)) {
            std::vector<double> heat_snap;
            {
                std::lock_guard lock(heat_mu_);
                heat_snap.swap(pending_heat_);
            }
            if (!heat_snap.empty()) {
                for (size_t idx = cursor; idx < cands.size(); ++idx) {
                    auto& c = cands[idx];
                    const size_t gid = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) +
                                       static_cast<size_t>(c.e);
                    if (gid < heat_snap.size() && heat_snap[gid] > c.heat) {
                        c.heat = heat_snap[gid];
                    }
                }
                std::sort(cands.begin() + static_cast<std::ptrdiff_t>(cursor), cands.end(),
                          [](const PinL2Candidate& a, const PinL2Candidate& b) {
                              if (a.tier != b.tier) return a.tier < b.tier;
                              if (a.heat != b.heat) return a.heat > b.heat;
                              if (a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
                              if (a.pl != b.pl) return a.pl < b.pl;
                              return a.e < b.e;
                          });
                sort_locality_bands(cands, cursor);
            }
        }
        const bool trickle = (mode == 1);

        const int slab_limit = trickle ? kTrickleSlabSlots : kSlabSlots;
        const bool want_pinned = !pinned_exhausted && cursor < static_cast<size_t>(pinned_slots_cap_);
        size_t max_cap = std::min<size_t>(static_cast<size_t>(slab_limit), cands.size() - cursor);
        if (want_pinned) {
            max_cap = std::min(max_cap, static_cast<size_t>(pinned_slots_cap_) - cursor);
        }
        const int cap = static_cast<int>(max_cap);
        const SlabLayout slab_layout = compute_slab_layout(
            static_cast<size_t>(cap), unit_gate_, unit_up_, unit_down_);
        if (!slab_layout.valid) break;
        const size_t slab_bytes = slab_layout.total_bytes;
        bool use_pinned = want_pinned;
        size_t slab_floor = use_pinned ? floor_bytes_ : anon_floor_bytes_;
        size_t avail = query_host_available_memory_bytes();
        if (avail > 0 && (avail <= slab_floor || avail - slab_floor < slab_bytes)) {
            if (trickle) {
                // Never force a working-set trim while foreground inference is active;
                // wait briefly for idle headroom or request completion.
                std::this_thread::sleep_for(kTrickleCooldown);
                continue;
            }
            // Reclaim clean read-only mmap pages first so file cache does not
            // masquerade as private desktop RAM pressure.
            (void)elastic_host::reclaim_if_pressured(/*force=*/true);
            avail = query_host_available_memory_bytes();
            if (avail > 0 && (avail <= slab_floor || avail - slab_floor < slab_bytes)) {
                if (use_pinned && avail > anon_floor_bytes_ && avail - anon_floor_bytes_ >= slab_bytes) {
                    pinned_exhausted = true;
                    use_pinned = false;
                    slab_floor = anon_floor_bytes_;
                } else {
                    // Genuine desktop RAM headroom limit: pause growth cleanly.
                    break;
                }
            }
        }

        Slab slab;
        slab.slot_begin = static_cast<int>(cursor);
        slab.count = cap;
        slab.pinned = use_pinned;
        if (use_pinned) {
            if (!fill_slab_single_alloc(slab, slab_layout, unit_gate_, unit_up_, unit_down_,
                                        &alloc_pinned)) {
                pinned_exhausted = true;
                slab.pinned = false;
            }
        }
        if (!slab.pinned) {
            if (avail > 0 && (avail <= anon_floor_bytes_ || avail - anon_floor_bytes_ < slab_bytes)) {
                break;
            }
            if (!fill_slab_single_alloc(slab, slab_layout, unit_gate_, unit_up_, unit_down_,
                                        &alloc_pageable)) {
                break;
            }
        }

        pool.next_i.store(0, std::memory_order_relaxed);
        pool.aborted.store(false, std::memory_order_relaxed);
        const unsigned n_threads = trickle ? 1u : std::min<unsigned>(pack_threads, static_cast<unsigned>(cap));
        if (n_threads <= 1) {
            run_slab_work(0u, cursor, cap, slab.gate_host.get(), slab.up_host.get(),
                          slab.down_host.get(), /*yield_on_fg=*/!trickle);
        } else {
            {
                std::lock_guard lock(pool.mu);
                pool.cursor = cursor;
                pool.cap = cap;
                pool.gate_base = slab.gate_host.get();
                pool.up_base = slab.up_host.get();
                pool.down_base = slab.down_host.get();
                pool.yield_on_fg = true;
                pool.active_threads = n_threads;
                pool.remaining_helpers = n_threads - 1;
                ++pool.generation;
            }
            pool.cv_work.notify_all();
            run_slab_work(0u, cursor, cap, slab.gate_host.get(), slab.up_host.get(),
                          slab.down_host.get(), /*yield_on_fg=*/true);
            std::unique_lock lock(pool.mu);
            pool.cv_done.wait(lock, [&]() { return pool.remaining_helpers == 0; });
        }
        if (pool.aborted.load(std::memory_order_relaxed)) break;

        // Publish slot pointers BEFORE setting atomic map_ entries with release semantics.
        {
            std::lock_guard lock(mu_);
            const uint8_t is_pinned = slab.pinned ? 1 : 0;
            for (int i = 0; i < cap; ++i) {
                const size_t s = cursor + static_cast<size_t>(i);
                const auto& c = cands[s];
                if (unit_gate_ > 0) gate_ptrs_[s] = slab.gate_host.get() + static_cast<size_t>(i) * unit_gate_;
                if (unit_up_ > 0) up_ptrs_[s] = slab.up_host.get() + static_cast<size_t>(i) * unit_up_;
                if (unit_down_ > 0) down_ptrs_[s] = slab.down_host.get() + static_cast<size_t>(i) * unit_down_;
                slot_pinned_[s] = is_pinned;
                const size_t idx = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) + static_cast<size_t>(c.e);
                slab_tail_[s] = static_cast<uint8_t>(cap - i - 1);
                slot_to_gid_[s] = static_cast<int32_t>(idx);
                map_[idx].store(static_cast<int32_t>(s), std::memory_order_release);
            }
            if (slab.pinned) pinned_slots_used += static_cast<size_t>(cap);
            else anon_slots_used += static_cast<size_t>(cap);
            slabs_.push_back(std::move(slab));
        }
        ready_slots_.fetch_add(cap, std::memory_order_release);
        cursor += static_cast<size_t>(cap);

        if (trickle) {
            // Duty-cycle between micro-slabs during continuous foreground decode;
            // wake early if foreground goes idle so burst mode resumes immediately.
            const auto wake_at = std::chrono::steady_clock::now() + kTrickleCooldown;
            while (!stop.stop_requested() &&
                   foreground_busy_.load(std::memory_order_acquire) > 0 &&
                   std::chrono::steady_clock::now() < wake_at) {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        } else if ((cursor / kSlabSlots) % 8 == 0 &&
                   foreground_busy_.load(std::memory_order_acquire) <= 0) {
            // Periodically trim clean mmap source pages read during idle packing so
            // they do not double-count against our newly pinned slabs.
            (void)elastic_host::reclaim_if_pressured(/*force=*/false);
        }
    }
    set_worker_low_priority(false);
    if (foreground_busy_.load(std::memory_order_acquire) <= 0) {
        (void)elastic_host::reclaim_if_pressured(/*force=*/false);
    }
    if (prev >= 0 && prev != device_id_) (void)cudaSetDevice(prev);
    packing_.store(false, std::memory_order_release);

    if (!stop.stop_requested() && cursor > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // Multiple pools can finish together. Keep each worker's counters on one line.
        std::osyncstream(std::clog) << "MoE elastic pinned L2 ready: slots=" << cursor << "/" << cands.size()
                                    << " pinned_mib=" << (((pinned_slots_used + static_cast<size_t>(swap_spare_slab_.count)) * unit) >> 20)
                                    << " cpu_l2_mib=" << ((anon_slots_used * unit) >> 20)
                                    << " spare_slots=" << swap_spare_slab_.count
                                    << " bg_pack_ms=" << ms
                                    << " direct_io_planes=" << direct_io_planes.load(std::memory_order_relaxed)
                                    << " fallback_planes=" << fallback_planes.load(std::memory_order_relaxed) << '\n';
    }
}

}  // namespace fusionrt
