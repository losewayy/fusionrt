#pragma once

#include "fit_offload.h"
#include "fusionrt/cost_model.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#ifdef _WIN32
#include <bit>
#include <cstdio>
#include <cstring>
#include <dxgi1_4.h>
#include <nvml.h>
#endif
#endif

namespace fusionrt {

// Charge the requested margin once. An oversized request exhausts the
// budget so the usual placement failure path reports the unmet commitments.
constexpr size_t cuda_moe_arena_reserve(size_t available, int requested_mib) noexcept {
    if (requested_mib <= 0) return 0;
    constexpr size_t mib = 1024 * 1024;
    const auto count = static_cast<size_t>(requested_mib);
    return count > available / mib ? available : count * mib;
}

struct CudaMoeDeviceBudget {
    bool fits = false;
    size_t expert_bytes = 0;
    size_t graph_bytes = 0;
    size_t graph_growth_bytes = 0;
};

// Available bytes are net of the static reserve and any already-budgeted
// growth. Mandatory weights, state and active KV must fit even in eager mode.
inline CudaMoeDeviceBudget cuda_moe_device_budget(size_t available, size_t fixed, size_t kv,
                                               size_t graph, size_t unbudgeted_growth) {
    if (fixed > available || kv > available - fixed) return {};
    const auto spare = available - fixed - kv;
    if (graph && graph <= spare) {
        const auto growth = std::min(unbudgeted_growth, spare - graph);
        return {true, spare - graph - growth, graph, growth};
    }
    return {true, spare, 0, 0};
}

struct CudaGraphHeadroomError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CudaMemoryBudget {
    size_t free = 0, total = 0;
    std::optional<fit_offload::WddmMemory> wddm;
    bool uses_wddm = false;
    std::optional<size_t> nvml_free = std::nullopt;

    size_t headroom(size_t reclaimable = 0) const {
        const auto process_headroom = fit_offload::residency_headroom(free, wddm, reclaimable);
        if (!nvml_free) return process_headroom;
        // Do not assume that all releasable allocations are locally resident.
        const auto resident = wddm ? std::min(wddm->usage, total - std::min(total, *nvml_free)) : 0;
        return std::min(process_headroom, fit_offload::add(*nvml_free, std::min(reclaimable, resident)));
    }

    // A dense model can forgo a graph and optional device checkpoints to keep
    // its trunk resident. Never relax the margin without live physical accounting.
    size_t tight_eager_headroom(size_t reclaimable = 0) const {
        if (!nvml_free) return 0;
        const auto bytes = headroom(reclaimable);
        return bytes - std::min(bytes, fit_offload::kRuntimeHeadroom);
    }

    size_t graph_reserve() const { return uses_wddm ? 256 * 1024 * 1024 : 0; }

    size_t capture_reserve(bool elastic) const {
        return fit_offload::add(static_reserve(elastic), graph_reserve());
    }

    bool has_graph_headroom(bool elastic, size_t pending_kv = 0) const {
        if (!uses_wddm) return true;
        const auto reserve = capture_reserve(elastic);
        const auto free_bytes = headroom();
        return free_bytes >= reserve && pending_kv <= free_bytes - reserve;
    }

    size_t budget() const { return wddm ? std::min(wddm->budget, total) : total; }
    struct ExpertRoom {
        size_t yield_bytes;
        size_t grow_bytes;
    };

    // CUDA reports zero free bytes even when the WDDM budget has shrunk
    // below current usage. Repay that debt before recapturing a graph.
    ExpertRoom expert_room(bool elastic, bool graph, size_t pending_kv) const {
        const auto reserve = graph ? capture_reserve(elastic) : static_reserve(elastic);
        return room_for(fit_offload::add(reserve, pending_kv));
    }

    ExpertRoom room_for(size_t needed) const {
        const auto live = headroom();
        if (live >= needed) return {0, live - needed};
        const auto debt = wddm && wddm->usage > wddm->budget ? wddm->usage - wddm->budget : 0;
        return {fit_offload::add(needed - live, debt), 0};
    }

    std::optional<size_t> profile_headroom(double vram_total_mb, size_t reclaimable = 0,
                                           size_t known_resident = 0) const {
        const double bytes = vram_total_mb * 1024.0 * 1024.0;
        if (!(bytes > 0 && bytes < static_cast<double>(total))) return std::nullopt;
        const auto limit = static_cast<size_t>(bytes);
        const auto measured = wddm ? wddm->usage : total - std::min(total, free);
        const auto used = std::max(known_resident, measured - std::min(measured, reclaimable));
        return limit - std::min(limit, used);
    }


    size_t static_reserve(bool elastic) const {
        if (!uses_wddm) return 0;
        constexpr size_t mib = 1024 * 1024;
        // NVML already deducts all desktop clients. Only reserve local growth.
        if (nvml_free) return std::min(budget(), 256 * mib);
        if (!wddm || !elastic) return wddm_residency_reserve(budget());
        // DXGI reports a live process budget, not guaranteed local residency.
        // Leave room for driver allocations and budget changes during inference.
        return std::min(budget(), std::clamp(budget() / 16, 512 * mib, 1024 * mib));
    }
};

struct CudaResourcePlan {
    size_t live_headroom;
    size_t residency_reserve;
    size_t pending_device_bytes;
    std::optional<size_t> profile_headroom;

    size_t available(size_t headroom_without_reserve) const noexcept {
        const size_t capped = std::min(headroom_without_reserve, profile_headroom.value_or(live_headroom));
        return capped - std::min(capped, pending_device_bytes);
    }
};

// Partial MoE uses live physical headroom. A performance estimate carried by
// a saved profile is not an operator-specified cap for this placement.
inline CudaResourcePlan plan_cuda_resources(const CudaMemoryBudget& memory, bool live_expert_budget,
                                            double profile_mib, size_t reclaimable, size_t known_resident,
                                            size_t pending, bool elastic) {
    auto headroom = memory.headroom(reclaimable);
    if (live_expert_budget) {
        // Attachments known to the caller are a lower bound on occupancy when
        // DXGI lags allocation. Do not charge them twice against live free bytes.
        headroom = std::min(headroom, memory.total - std::min(memory.total, known_resident));
    }
    return {headroom, memory.static_reserve(elastic), pending,
            live_expert_budget ? std::nullopt
                               : memory.profile_headroom(profile_mib, reclaimable, known_resident)};
}

#if defined(FUSIONRT_ENABLE_CUDA) && defined(_WIN32)
namespace detail {

// Keep NVML optional, and resolve only the driver DLL installed in System32.
// The CUDA Toolkit header supplies the ABI types; no NVML import library is used.
class NvmlMemoryQuery {
    HMODULE module_ = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    decltype(&nvmlShutdown) shutdown_ = nullptr;
    decltype(&nvmlDeviceGetHandleByPciBusId_v2) device_by_pci_ = nullptr;
    decltype(&nvmlDeviceGetMemoryInfo) memory_info_ = nullptr;

    template<class Fn> Fn resolve(const char* name) const {
        return reinterpret_cast<Fn>(GetProcAddress(module_, name));
    }

public:
    NvmlMemoryQuery() {
        if (!module_) return;
        const auto init = resolve<decltype(&nvmlInit_v2)>("nvmlInit_v2");
        const auto shutdown = resolve<decltype(shutdown_)>("nvmlShutdown");
        const auto by_pci = resolve<decltype(device_by_pci_)>("nvmlDeviceGetHandleByPciBusId_v2");
        const auto memory = resolve<decltype(memory_info_)>("nvmlDeviceGetMemoryInfo");
        if (!init || !shutdown || !by_pci || !memory || init() != NVML_SUCCESS) return;
        shutdown_ = shutdown;
        device_by_pci_ = by_pci;
        memory_info_ = memory;
    }
    NvmlMemoryQuery(const NvmlMemoryQuery&) = delete;
    NvmlMemoryQuery& operator=(const NvmlMemoryQuery&) = delete;
    ~NvmlMemoryQuery() {
        if (shutdown_) shutdown_();
        if (module_) FreeLibrary(module_);
    }

    std::optional<size_t> free_bytes(const cudaDeviceProp& props) const {
        if (!memory_info_) return std::nullopt;
        char pci[] = "00000000:00:00.0";
        std::snprintf(pci, sizeof(pci), "%08x:%02x:%02x.0", static_cast<unsigned>(props.pciDomainID),
                      static_cast<unsigned>(props.pciBusID), static_cast<unsigned>(props.pciDeviceID));
        nvmlDevice_t device{};
        nvmlMemory_t memory{};
        if (device_by_pci_(pci, &device) != NVML_SUCCESS || memory_info_(device, &memory) != NVML_SUCCESS ||
            !memory.total || memory.free > memory.total) return std::nullopt;
        return static_cast<size_t>(memory.free);
    }
};

}  // namespace detail
#endif

#ifdef FUSIONRT_ENABLE_CUDA
inline CudaMemoryBudget sample_cuda_memory(const CudaContext& ctx, bool required = false) {
    CudaMemoryBudget sample;
#ifdef _WIN32
    sample.uses_wddm = true;  // Be conservative if the driver sample fails.
#endif
    const auto status = cudaMemGetInfo(&sample.free, &sample.total);
    if (required) FUSIONRT_CUDA_CHECK(status);
    if (status != cudaSuccess) return sample;
#ifdef _WIN32
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, ctx.info().device_id) != cudaSuccess) return sample;
    sample.uses_wddm = !props.tccDriver;
    if (!sample.uses_wddm) return sample;
    static const detail::NvmlMemoryQuery nvml;
    sample.nvml_free = nvml.free_bytes(props);
    if (!props.luidDeviceNodeMask) return sample;
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(props.luid));
    std::memcpy(&luid, props.luid, sizeof(luid));
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return sample;
    IDXGIAdapter3* adapter = nullptr;
    const auto found = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(found)) return sample;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    const auto queried = adapter->QueryVideoMemoryInfo(std::countr_zero(props.luidDeviceNodeMask),
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory);
    adapter->Release();
    if (SUCCEEDED(queried) && memory.Budget)
        sample.wddm = fit_offload::WddmMemory{static_cast<size_t>(memory.Budget),
                                             static_cast<size_t>(memory.CurrentUsage)};
#else
    (void)ctx;
#endif
    return sample;
}

// Query Windows WDDM shared GPU-mapped system memory (DXGI NON_LOCAL segment),
// which backs cudaHostAlloc pinned buffers. Returns nullopt on Linux/TCC.
inline std::optional<fit_offload::WddmMemory> query_wddm_nonlocal_memory(int device_id) {
#ifdef _WIN32
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device_id) != cudaSuccess || props.tccDriver || !props.luidDeviceNodeMask)
        return std::nullopt;
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(props.luid));
    std::memcpy(&luid, props.luid, sizeof(luid));
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return std::nullopt;
    IDXGIAdapter3* adapter = nullptr;
    const auto found = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(found)) return std::nullopt;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    const auto queried = adapter->QueryVideoMemoryInfo(std::countr_zero(props.luidDeviceNodeMask),
        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &memory);
    adapter->Release();
    // A successful query with a zero budget leaves no room for pinned experts.
    if (SUCCEEDED(queried))
        return fit_offload::WddmMemory{static_cast<size_t>(memory.Budget),
                                       static_cast<size_t>(memory.CurrentUsage)};
#else
    (void)device_id;
#endif
    return std::nullopt;
}

#endif

}  // namespace fusionrt
