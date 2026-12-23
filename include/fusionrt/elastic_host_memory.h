#pragma once

#include "fusionrt/cost_hardware.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fstream>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace fusionrt::elastic_host {

struct MappingEntry {
    std::weak_ptr<const uint8_t> owner;
    const uint8_t* ptr = nullptr;
    size_t size = 0;
};

struct RegistryState {
    std::mutex mu;
    std::vector<MappingEntry> mappings;
    std::chrono::steady_clock::time_point last_reclaim{};
    std::atomic<uint64_t> reclaim_count{0};
};

inline RegistryState& registry() {
    static RegistryState state;
    return state;
}

// Comfort watermark: keep at least 1/6 of total RAM (clamped to [3 GiB, 6 GiB])
// free for desktop apps and OS caches before actively trimming clean pages.
inline size_t free_watermark_bytes() {
    const size_t total = query_host_total_memory_bytes();
    if (total == 0) return size_t{4} << 30;
    return std::clamp<size_t>(total / 6, size_t{3} << 30, size_t{6} << 30);
}

// Lower floor for pageable anonymous CPU-L2 slabs: keep at least 1/12 of total
// RAM (clamped to [2 GiB, 3 GiB]) free. Unlike non-pageable cudaHostAlloc
// pinned slabs, these pages remain pageable by the OS and tail-trim first.
inline size_t pageable_l2_floor_bytes() {
    const size_t total = query_host_total_memory_bytes();
    if (total == 0) return size_t{2} << 30;
    return std::clamp<size_t>(total / 12, size_t{2} << 30, size_t{3} << 30);
}

inline bool under_pressure(size_t extra_margin_bytes = 0) {
    const size_t avail = query_host_available_memory_bytes();
    if (avail == 0) return false;
    const size_t watermark = free_watermark_bytes();
    const size_t target = (extra_margin_bytes > ~size_t{0} - watermark)
        ? ~size_t{0} : (watermark + extra_margin_bytes);
    return avail < target;
}

inline void register_readonly_mapping(const std::shared_ptr<const uint8_t>& mapping, size_t size) {
    if (!mapping || size == 0) return;
    auto& st = registry();
    std::lock_guard<std::mutex> lk(st.mu);
    st.mappings.erase(
        std::remove_if(st.mappings.begin(), st.mappings.end(),
                       [](const MappingEntry& e) { return e.owner.expired(); }),
        st.mappings.end());
    st.mappings.push_back({mapping, mapping.get(), size});
}

inline size_t process_working_set_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<size_t>(pmc.WorkingSetSize);
    }
    return 0;
#else
    std::ifstream in("/proc/self/statm");
    long total_pages = 0, rss_pages = 0;
    if (in >> total_pages >> rss_pages && rss_pages > 0) {
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0) return static_cast<size_t>(rss_pages) * static_cast<size_t>(ps);
    }
    return 0;
#endif
}

// Trim clean file-backed read-only pages from the process working set / RSS when
// host free RAM dips below the watermark (or immediately when force=true, e.g.
// right after model weight upload or when entering idle). Never unmaps live
// pointers and never loses data: future accesses fault cleanly from standby/NVMe.
inline bool reclaim_if_pressured(bool force = false, size_t extra_margin_bytes = 0) {
    if (!force && !under_pressure(extra_margin_bytes)) return false;
    auto& st = registry();
    const auto now = std::chrono::steady_clock::now();
    std::vector<std::pair<std::shared_ptr<const uint8_t>, size_t>> live;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!force && st.last_reclaim.time_since_epoch().count() != 0 &&
            (now - st.last_reclaim) < std::chrono::milliseconds(1500)) {
            return false;
        }
        st.last_reclaim = now;
#ifndef _WIN32
        live.reserve(st.mappings.size());
#endif
        size_t out = 0;
        for (size_t i = 0; i < st.mappings.size(); ++i) {
            auto pinned = st.mappings[i].owner.lock();
            if (!pinned) continue;
            if (out != i) st.mappings[out] = std::move(st.mappings[i]);
#ifndef _WIN32
            live.emplace_back(std::move(pinned), st.mappings[out].size);
#endif
            ++out;
        }
        st.mappings.resize(out);
    }
#ifdef _WIN32
    // Trims clean read-only file-backed pages from the process working set back
    // to the OS standby list so desktop apps can reclaim RAM with zero data loss.
    const bool ok = SetProcessWorkingSetSize(GetCurrentProcess(),
                                             static_cast<SIZE_T>(-1),
                                             static_cast<SIZE_T>(-1)) != 0;
    if (ok) st.reclaim_count.fetch_add(1, std::memory_order_relaxed);
    return ok;
#else
    const long ps = sysconf(_SC_PAGESIZE);
    const size_t page = ps > 0 ? static_cast<size_t>(ps) : size_t{4096};
    bool advised = false;
    for (const auto& [ptr, sz] : live) {
        const auto addr = reinterpret_cast<uintptr_t>(ptr.get());
        const auto aligned = addr & ~(page - 1);
        const size_t delta = static_cast<size_t>(addr - aligned);
        const size_t len = sz + delta;
        if (posix_madvise(reinterpret_cast<void*>(aligned), len, POSIX_MADV_DONTNEED) == 0) {
            advised = true;
        }
    }
    if (advised || force) st.reclaim_count.fetch_add(1, std::memory_order_relaxed);
    return advised;
#endif
}

inline uint64_t reclaim_count() {
    return registry().reclaim_count.load(std::memory_order_relaxed);
}

}  // namespace fusionrt::elastic_host
