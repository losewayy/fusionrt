#pragma once

#include "fusionrt/elastic_host_memory.h"

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <string_view>
#include <utility>

namespace fusionrt::elastic_host {

inline size_t working_set_limit_bytes(std::string_view mib) noexcept {
    size_t parsed = 0;
    if (mib.empty()) return 0;
    const auto result = std::from_chars(mib.data(), mib.data() + mib.size(), parsed);
    constexpr size_t unit = size_t{1} << 20;
    return result.ec == std::errc{} && result.ptr == mib.data() + mib.size() &&
           parsed <= std::numeric_limits<size_t>::max() / unit ? parsed * unit : 0;
}

struct WorkingSetTrim {
    size_t estimated_resident_bytes = 0;
    size_t advised_address_bytes = 0;
    size_t sampled_windows = 0;
};

// A soft limit for an opt-in adaptive CUDA session. Only registered read-only
// file views are eligible; the owner is held throughout sampling and trimming.
inline WorkingSetTrim trim_registered_working_set(size_t soft_limit,
                                                 size_t max_resident = size_t{256} << 20) {
#ifdef _WIN32
    constexpr size_t window = size_t{2} << 20;
    constexpr size_t batch = 128, samples_per_window = 32, max_windows = 8192;
    constexpr auto time_budget = std::chrono::milliseconds(45);
    if (!soft_limit || !max_resident || process_working_set_bytes() <= soft_limit) return {};
    static std::mutex trim_mu;
    static size_t cursor = 0;
    std::unique_lock trim_lock(trim_mu, std::try_to_lock);
    if (!trim_lock.owns_lock()) return {};
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::pair<std::shared_ptr<const uint8_t>, size_t>> views;
    {
        auto& st = registry();
        std::lock_guard lock(st.mu);
        views.reserve(st.mappings.size());
        for (const auto& entry : st.mappings)
            if (auto owner = entry.owner.lock()) views.emplace_back(std::move(owner), entry.size);
    }
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t page = info.dwPageSize;
    if (!page || window % page) return {};
    struct Window { uintptr_t base; size_t bytes; };
    std::vector<Window> windows;
    for (const auto& [owner, size] : views) {
        const auto base = reinterpret_cast<uintptr_t>(owner.get());
        if (base % page || size > std::numeric_limits<uintptr_t>::max() - base) continue;
        // Registry entries come from map_readonly_file; the strong lease
        // keeps that complete read-only view mapped until this pass ends.
        const size_t complete_pages = size - size % page;
        for (size_t offset = 0; offset < complete_pages;) {
            const auto bytes = std::min(window, complete_pages-offset);
            windows.push_back({base+offset, bytes});
            offset += bytes;
        }
    }
    if (windows.empty()) return {};
    cursor %= windows.size();
    // Reuse heap storage, not a large request-thread stack frame.
    static std::vector<PSAPI_WORKING_SET_EX_INFORMATION> sample(batch * samples_per_window);
    WorkingSetTrim result;
    const auto scan_limit = std::min(max_windows, windows.size());
    const size_t address_limit = size_t{1} << 30;
    const auto expired = [&] { return std::chrono::steady_clock::now() - started >= time_budget; };
    while (result.sampled_windows < scan_limit && result.estimated_resident_bytes < max_resident &&
           result.advised_address_bytes < address_limit && !expired()) {
        const size_t count = std::min(batch, scan_limit - result.sampled_windows);
        for (size_t i = 0; i < count; ++i) {
            const auto [base, bytes] = windows[(cursor+i) % windows.size()];
            for (size_t j = 0; j < samples_per_window; ++j)
                sample[i*samples_per_window+j].VirtualAddress =
                    reinterpret_cast<void*>(base + (bytes*j)/samples_per_window);
        }
        if (!K32QueryWorkingSetEx(GetCurrentProcess(), sample.data(),
                                   static_cast<DWORD>(count*samples_per_window*sizeof(sample[0])))) break;
        size_t visited = 0;
        for (; visited < count && !expired(); ++visited) {
            if (result.estimated_resident_bytes >= max_resident || result.advised_address_bytes >= address_limit) break;
            const auto [base, bytes] = windows[(cursor+visited) % windows.size()];
            size_t present = 0;
            for (size_t j = 0; j < samples_per_window; ++j)
                if (sample[visited*samples_per_window+j].VirtualAttributes.Valid) ++present;
            if (present < samples_per_window/4) continue;
            const size_t estimate = bytes*present/samples_per_window;
            if (estimate > max_resident - result.estimated_resident_bytes ||
                bytes > address_limit - result.advised_address_bytes) continue;
            const bool unlocked = VirtualUnlock(reinterpret_cast<void*>(base), bytes) != 0;
            // Windows returns ERROR_NOT_LOCKED after evicting unlocked pages.
            if (unlocked || GetLastError() == ERROR_NOT_LOCKED)
                result.estimated_resident_bytes += estimate;
            result.advised_address_bytes += bytes;
        }
        cursor = (cursor + visited) % windows.size();
        result.sampled_windows += visited;
        if (!visited) break;
    }
    return result;
#else
    (void)soft_limit;
    (void)max_resident;
    return {};
#endif
}

// A large deficit needs the existing process-wide recovery immediately.
// For smaller deficits, keep recently used weights available for decode.
inline constexpr size_t prefill_trim_target(size_t available, size_t watermark, size_t resident) noexcept {
    if (!available || available >= watermark) return 0;
    const size_t deficit = watermark - available;
    return deficit < resident / 4 ? resident - deficit : 0;
}

// Count full GPU-resident value copies which can make room for an upcoming
// pass over the CPU complement. Reserve elastic slots for immediate KV loans.
// Scale sidecars were validated at parse time and remain common to both tiers.
inline constexpr size_t retired_value_slots(size_t available, size_t watermark, size_t cold_count,
                                            size_t bytes, size_t stable_slots) noexcept {
    if (!bytes || !cold_count || !stable_slots) return 0;
    const size_t room = available > watermark ? available - watermark : 0;
    const size_t fit = room / bytes;
    if (fit >= cold_count) return 0;
    return std::min(stable_slots, cold_count - fit);
}

// Project the bytes touched by the pending transfer windows, without
// budgeting extra desktop space. Return at most one transfer per pass.
inline constexpr size_t prefetch_deficit(size_t available, size_t window, size_t depth) noexcept {
    if (!available || !window || !depth || available / window >= depth) return 0;
    return available / window == depth - 1 ? window - available % window : window;
}

#ifdef _WIN32
// Only whole pages strictly inside a live file-backed, unpinned view are
// eligible. The OS may retain them or fault them back on a future read.
inline size_t retire_mapped_pages(const void* ptr, size_t bytes, size_t page) noexcept {
    if (!ptr || !page || bytes < page) return 0;
    const auto first = reinterpret_cast<uintptr_t>(ptr);
    const auto skip = (page - first % page) % page;
    const size_t span = (bytes - skip) / page * page;
    if (!span) return 0;
    // Windows also removes unlocked pages when reporting ERROR_NOT_LOCKED.
    const bool ok = VirtualUnlock(reinterpret_cast<void*>(first + skip), span) != 0;
    return ok || GetLastError() == ERROR_NOT_LOCKED ? span : 0;
}

inline bool host_memory_healthy() noexcept {
    const HANDLE signal = CreateMemoryResourceNotification(LowMemoryResourceNotification);
    if (!signal) return false;
    BOOL low = TRUE;
    const bool ok = QueryMemoryResourceNotification(signal, &low) != 0 && !low;
    CloseHandle(signal);
    return ok;
}

// Retire clean file-backed pages from registered read-only mappings (e.g.
// 20 GB PLE table or Safetensors mmap views touched during a 1M prefill) back
// to the Windows Standby/Available pool before evicting pinned L2 expert slabs.
// Touches only registered read-only file views; never evicts anonymous heap,
// stack, active KV, or pinned L2 memory.
inline size_t retire_registered_readonly_views() noexcept {
    std::vector<std::pair<std::shared_ptr<const uint8_t>, size_t>> views;
    {
        auto& st = registry();
        std::lock_guard lock(st.mu);
        views.reserve(st.mappings.size());
        for (const auto& entry : st.mappings)
            if (auto owner = entry.owner.lock()) views.emplace_back(std::move(owner), entry.size);
    }
    if (views.empty()) return 0;
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t page = info.dwPageSize;
    if (!page) return 0;
    size_t retired = 0;
    for (const auto& [owner, size] : views) {
        retired += retire_mapped_pages(owner.get(), size, page);
    }
    return retired;
}
#else
inline bool host_memory_healthy() noexcept {
    return !under_pressure();
}
#endif

// A low free-memory watermark includes clean, readily reclaimable mappings.
// Do not evict useful inference state just to repopulate it on the next turn.
inline bool can_cache_transient(size_t bytes) {
    if (!under_pressure(bytes)) return true;
#ifdef _WIN32
    return host_memory_healthy() && query_host_available_memory_bytes() >= bytes;
#else
    return false;
#endif
}

inline void reclaim_after_inference_phase() {
#ifdef _WIN32
    if (!under_pressure()) return;
    // A completed sweep has just touched the CPU expert working set. Normal
    // file-backed residency is already reclaimable. Evicting it here can stop
    // the first reply, then fault the same weights back in during decode.
    // Keep the existing recovery path when Windows signals pressure or when
    // the notification cannot be queried.
    if (host_memory_healthy()) return;
    const size_t target = prefill_trim_target(query_host_available_memory_bytes(),
                                              free_watermark_bytes(), process_working_set_bytes());
    if (target) {
        // Limit time spent scanning sparse mappings. Estimates are not proof of
        // relief: always recheck actual host pressure before returning.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
        try {
            while (under_pressure() && std::chrono::steady_clock::now() < deadline) {
                if (!trim_registered_working_set(target).estimated_resident_bytes) break;
                if (host_memory_healthy()) return;
            }
        } catch (const std::bad_alloc&) {
            // Fall through to the regular pressure handler.
        }
    }
    // The OS signal can clear before the broader working-set watermark.
    // Recheck before evicting the entire process, including active experts.
    if (host_memory_healthy()) return;
#endif
    reclaim_if_pressured();
}

inline void trim_adaptive_working_set() noexcept {
#ifdef _WIN32
    static const size_t limit = [] {
        const char* env = std::getenv("FUSIONRT_HOST_WORKING_SET_MIB");
        return env ? working_set_limit_bytes(env) : size_t{0};
    }();
    if (limit) {
        try {
            const auto start = std::chrono::steady_clock::now();
            const auto result = trim_registered_working_set(limit);
            static const bool trace = [] {
                const char* raw = std::getenv("FUSIONRT_HOST_WORKING_SET_TRACE");
                return raw && std::string_view(raw) == "1";
            }();
            if (trace && (result.sampled_windows || std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(45))) {
                const auto elapsed = std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                std::clog << "Mapped working-set trim: estimate_mib=" << (result.estimated_resident_bytes >> 20)
                          << " span_mib=" << (result.advised_address_bytes >> 20)
                          << " scanned=" << result.sampled_windows << " elapsed_ms=" << elapsed << '\n';
            }
        } catch (const std::bad_alloc&) {
            // Reclamation is best effort; don't fail inference under pressure.
        }
    }
#endif
}

}  // namespace fusionrt::elastic_host
