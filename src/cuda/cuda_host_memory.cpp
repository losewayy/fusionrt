#include "fusionrt/cuda_host_memory.h"
#include "../core/host_pin_budget.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace fusionrt {
namespace {

constexpr size_t MiB = size_t{1} << 20;

size_t host_pin_limit() {
#ifdef _WIN32
    // Derive Windows pinned-RAM safety ceiling dynamically from installed
    // physical memory so 16 GiB laptops stay safe (~10 GiB) while 32-256 GiB
    // workstations scale naturally instead of clipping at a hardcoded MiB cap.
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    size_t total_phys = 0;
    if (GlobalMemoryStatusEx(&status) && status.ullTotalPhys > 0) {
        total_phys = static_cast<size_t>(status.ullTotalPhys);
    }
    const size_t default_limit = total_phys > 0
        ? (total_phys - std::min(total_phys, std::max<size_t>(size_t{6} << 30, (total_phys / 8) * 3)))
        : (size_t{12} << 30);
    const size_t max_override = total_phys > 0 ? (total_phys / 100) * 85 : (size_t{14} << 30);
#else
    constexpr size_t default_limit = std::numeric_limits<size_t>::max();
    constexpr size_t max_override = std::numeric_limits<size_t>::max();
#endif
    if (const char* env = std::getenv("FUSIONRT_HOST_PIN_LIMIT_MIB")) {
        const std::string_view input(env);
        size_t limit = 0;
        const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), limit);
        if (error == std::errc{} && end == input.data() + input.size() && limit <= max_override / MiB)
            return limit * MiB;
    }
    return default_limit;
}

size_t host_page_size() {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    const auto queried = sysconf(_SC_PAGESIZE);
    return queried > 0 ? static_cast<size_t>(queried) : 4096;
#endif
}

size_t charge_bytes(size_t bytes, const void* address = nullptr) {
    static const size_t page_bytes = host_page_size();
    const size_t offset = reinterpret_cast<uintptr_t>(address) % page_bytes;
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - offset - (page_bytes - 1)) return 0;
    return (bytes + offset + page_bytes - 1) / page_bytes * page_bytes;
}

class PinnedAllocations {
public:
    template<typename Allocate, typename Deallocate>
    cudaError_t allocate(void*& address, size_t charge, Allocate&& allocate, Deallocate&& deallocate) {
        if (!charge) return cudaErrorInvalidValue;
        auto reservation = budget_.reserve(charge);
        if (!reservation) {
            std::lock_guard lock(mutex_);
            ++rejected_;
            return cudaErrorMemoryAllocation;
        }
        const auto status = allocate();
        if (status != cudaSuccess) return status;

        try {
            std::lock_guard lock(mutex_);
            allocations_.emplace(address, std::move(reservation));
            live_ += charge;
            peak_ = std::max(peak_, live_);
            return cudaSuccess;
        } catch (const std::bad_alloc&) {
            (void)deallocate(address);
            return cudaErrorMemoryAllocation;
        }
    }

    template<typename Deallocate>
    cudaError_t free(void* address, Deallocate&& deallocate) {
        // Hold the lock through the driver call so an address reused by a
        // concurrent allocation cannot be mistaken for the old allocation.
        std::lock_guard lock(mutex_);
        const auto status = deallocate(address);
        if (status == cudaSuccess) {
            const auto it = allocations_.find(address);
            if (it != allocations_.end()) {
                live_ -= it->second.bytes();
                allocations_.erase(it);
            }
        }
        return status;
    }

    CudaPinnedHostUsage usage() {
        std::lock_guard lock(mutex_);
        return {budget_.limit(), budget_.reserved(), live_, peak_, rejected_};
    }

private:
    HostPinBudget budget_{host_pin_limit()};
    std::mutex mutex_;
    std::unordered_map<void*, HostPinBudget::Reservation> allocations_;
    size_t live_ = 0;
    size_t peak_ = 0;
    size_t rejected_ = 0;
};

PinnedAllocations& pinned_allocations() {
    // Allocations may outlive the creating context or thread. Keep the
    // accounting registry valid for their deleters until process exit.
    static auto* allocations = [] {
        auto* registry = new PinnedAllocations;
        if (const char* report = std::getenv("FUSIONRT_HOST_PIN_REPORT"); report && std::string_view(report) == "1") {
            std::atexit([] {
                const auto usage = cuda_pinned_host_usage();
                std::fprintf(stderr, "Host pins: limit_bytes=%zu reserved_bytes=%zu live_bytes=%zu peak_bytes=%zu "
                             "rejected_allocations=%zu\n", usage.limit_bytes, usage.reserved_bytes, usage.live_bytes,
                             usage.peak_bytes, usage.rejected_allocations);
            });
        }
        return registry;
    }();
    return *allocations;
}

}  // namespace

CudaPinnedHostUsage cuda_pinned_host_usage() {
    return pinned_allocations().usage();
}

size_t cuda_host_page_span(size_t bytes) {
    return charge_bytes(bytes);
}

cudaError_t cuda_host_alloc(void** address, size_t bytes, unsigned int flags) {
    if (!address) return cudaErrorInvalidValue;
    void* data = nullptr;
    const auto status = pinned_allocations().allocate(data, charge_bytes(bytes),
        [&] { return cudaHostAlloc(&data, bytes, flags); }, cudaFreeHost);
    *address = status == cudaSuccess ? data : nullptr;
    return status;
}

cudaError_t cuda_host_free(void* address) {
    return pinned_allocations().free(address, cudaFreeHost);
}

cudaError_t cuda_host_register(void* address, size_t bytes, unsigned int flags) {
    return pinned_allocations().allocate(address, charge_bytes(bytes, address),
        [&] { return cudaHostRegister(address, bytes, flags); }, cudaHostUnregister);
}

cudaError_t cuda_host_unregister(void* address) {
    return pinned_allocations().free(address, cudaHostUnregister);
}

}  // namespace fusionrt
