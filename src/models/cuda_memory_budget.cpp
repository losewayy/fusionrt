#include "cuda_memory_budget.h"

#include "fusionrt/cuda_backend.h"

#ifdef _WIN32
#include <bit>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <dxgi1_4.h>
#include <nvml.h>
#if __has_include(<d3dkmthk.h>)
#include <winternl.h>
#include <d3dkmthk.h>
#endif
#endif

namespace fusionrt {

#ifdef _WIN32
namespace {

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

    bool available() const noexcept { return memory_info_ != nullptr; }

    nvmlDevice_t get_device(const cudaDeviceProp& props) const noexcept {
        if (!device_by_pci_) return nullptr;
        char pci[] = "00000000:00:00.0";
        std::snprintf(pci, sizeof(pci), "%08x:%02x:%02x.0", static_cast<unsigned>(props.pciDomainID),
                      static_cast<unsigned>(props.pciBusID), static_cast<unsigned>(props.pciDeviceID));
        nvmlDevice_t device{};
        if (device_by_pci_(pci, &device) != NVML_SUCCESS) return nullptr;
        return device;
    }

    std::optional<size_t> query_free(nvmlDevice_t device) const noexcept {
        if (!memory_info_ || !device) return std::nullopt;
        nvmlMemory_t memory{};
        if (memory_info_(device, &memory) != NVML_SUCCESS ||
            !memory.total || memory.free > memory.total) return std::nullopt;
        return static_cast<size_t>(memory.free);
    }
};

class DeviceBudgetCache {
    struct Entry {
        bool props_valid = false;
        cudaDeviceProp props{};
        bool luid_valid = false;
        LUID luid{};
        uint32_t luid_node_index = 0;
        nvmlDevice_t nvml_device = nullptr;
        IDXGIAdapter3* dxgi_adapter = nullptr;
    };

    NvmlMemoryQuery nvml_;
    std::mutex mutex_;
    std::unordered_map<int, Entry> entries_;

    bool ensure_props_locked(int device_id, Entry& entry) noexcept {
        if (entry.props_valid) return true;
        if (cudaGetDeviceProperties(&entry.props, device_id) != cudaSuccess) return false;
        entry.props_valid = true;
        if (entry.props.luidDeviceNodeMask) {
            static_assert(sizeof(entry.luid) == sizeof(entry.props.luid));
            std::memcpy(&entry.luid, entry.props.luid, sizeof(entry.luid));
            entry.luid_node_index = std::countr_zero(entry.props.luidDeviceNodeMask);
            entry.luid_valid = true;
        }
        return true;
    }

    bool ensure_luid_locked(int device_id, Entry& entry) noexcept {
        if (entry.luid_valid) return true;
        if (ensure_props_locked(device_id, entry) && entry.luid_valid) return true;
        unsigned mask = 0;
        if (cuDeviceGetLuid(reinterpret_cast<char*>(&entry.luid), &mask, device_id) != CUDA_SUCCESS || !mask)
            return false;
        entry.luid_node_index = std::countr_zero(mask);
        entry.luid_valid = true;
        return true;
    }

    bool ensure_dxgi_adapter_locked(Entry& entry) noexcept {
        if (entry.dxgi_adapter) return true;
        if (!entry.luid_valid) return false;
        IDXGIFactory4* factory = nullptr;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
        IDXGIAdapter3* adapter = nullptr;
        const auto found = factory->EnumAdapterByLuid(entry.luid, IID_PPV_ARGS(&adapter));
        factory->Release();
        if (FAILED(found) || !adapter) return false;
        entry.dxgi_adapter = adapter;
        return true;
    }

    std::optional<fit_offload::WddmMemory> query_segment_locked(Entry& entry, DXGI_MEMORY_SEGMENT_GROUP segment) noexcept {
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_dxgi_adapter_locked(entry)) return std::nullopt;
            DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
            const auto queried = entry.dxgi_adapter->QueryVideoMemoryInfo(entry.luid_node_index, segment, &memory);
            if (SUCCEEDED(queried)) {
                return fit_offload::WddmMemory{static_cast<size_t>(memory.Budget), static_cast<size_t>(memory.CurrentUsage)};
            }
            entry.dxgi_adapter->Release();
            entry.dxgi_adapter = nullptr;
        }
        return std::nullopt;
    }

    std::optional<size_t> query_nvml_free_locked(Entry& entry) noexcept {
        if (!nvml_.available() || !entry.props_valid) return std::nullopt;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!entry.nvml_device) {
                entry.nvml_device = nvml_.get_device(entry.props);
                if (!entry.nvml_device) return std::nullopt;
            }
            if (auto free = nvml_.query_free(entry.nvml_device)) return free;
            entry.nvml_device = nullptr;
        }
        return std::nullopt;
    }

public:
    DeviceBudgetCache() = default;
    DeviceBudgetCache(const DeviceBudgetCache&) = delete;
    DeviceBudgetCache& operator=(const DeviceBudgetCache&) = delete;
    ~DeviceBudgetCache() {
        for (auto& [id, entry] : entries_) {
            (void)id;
            if (entry.dxgi_adapter) {
                entry.dxgi_adapter->Release();
                entry.dxgi_adapter = nullptr;
            }
        }
    }

    bool sample_wddm(int device_id, bool& uses_wddm, std::optional<size_t>& nvml_free,
                     std::optional<fit_offload::WddmMemory>& wddm) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_[device_id];
        if (!ensure_props_locked(device_id, entry)) return false;
        uses_wddm = !entry.props.tccDriver;
        if (!uses_wddm) return true;
        nvml_free = query_nvml_free_locked(entry);
        if (auto local = query_segment_locked(entry, DXGI_MEMORY_SEGMENT_GROUP_LOCAL); local && local->budget)
            wddm = local;
        return true;
    }

    bool query_luid(int device_id, LUID& out_luid) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_[device_id];
        if (!ensure_luid_locked(device_id, entry)) return false;
        out_luid = entry.luid;
        return true;
    }

    std::optional<fit_offload::WddmMemory> query_nonlocal(int device_id) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_[device_id];
        if (!ensure_props_locked(device_id, entry) || entry.props.tccDriver)
            return std::nullopt;
        // A reported zero budget leaves no room for pinned experts.
        return query_segment_locked(entry, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
    }
};

DeviceBudgetCache& budget_cache() {
    static DeviceBudgetCache cache;
    return cache;
}

}  // namespace
#endif

CudaMemoryBudget sample_cuda_memory(const CudaContext& ctx, bool required) {
    CudaMemoryBudget sample;
#ifdef _WIN32
    sample.uses_wddm = true;  // Be conservative if the driver sample fails.
#endif
    const auto status = cudaMemGetInfo(&sample.free, &sample.total);
    if (required) FUSIONRT_CUDA_CHECK(status);
    if (status != cudaSuccess) return sample;
#ifdef _WIN32
    budget_cache().sample_wddm(ctx.info().device_id, sample.uses_wddm, sample.nvml_free, sample.wddm);
#else
    (void)ctx;
#endif
    return sample;
}

std::optional<size_t> cuda_local_demotion(const CudaContext& ctx) {
#if defined(_WIN32) && defined(DXGKDDI_INTERFACE_VERSION_WDDM2_1) && DXGKDDI_INTERFACE_VERSION >= DXGKDDI_INTERFACE_VERSION_WDDM2_1
    D3DKMT_QUERYSTATISTICS q{};
    if (!budget_cache().query_luid(ctx.info().device_id, q.AdapterLuid)) return std::nullopt;
    q.Type = D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP;
    q.hProcess = GetCurrentProcess();
    q.QueryProcessSegmentGroup = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL;
    if (D3DKMTQueryStatistics(&q) < 0) return std::nullopt;
    size_t total = 0;
    for (const auto bytes : q.QueryResult.ProcessSegmentGroupInformation.Demoted) {
        if (bytes > SIZE_MAX - total) return std::nullopt;
        total += static_cast<size_t>(bytes);
    }
    return total;
#else
    (void)ctx;
    return std::nullopt;
#endif
}

std::optional<fit_offload::WddmMemory> query_wddm_nonlocal_memory(int device_id) {
#ifdef _WIN32
    return budget_cache().query_nonlocal(device_id);
#else
    (void)device_id;
    return std::nullopt;
#endif
}

}  // namespace fusionrt
