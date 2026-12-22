#include "cuda_memory_budget.h"

#include "fusionrt/cuda_backend.h"

#ifdef _WIN32
#include <bit>
#include <cstdio>
#include <cstring>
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

std::optional<fit_offload::WddmMemory> query_segment(const cudaDeviceProp& props, DXGI_MEMORY_SEGMENT_GROUP segment) {
    if (!props.luidDeviceNodeMask) return std::nullopt;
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
    const auto queried = adapter->QueryVideoMemoryInfo(std::countr_zero(props.luidDeviceNodeMask), segment, &memory);
    adapter->Release();
    if (FAILED(queried)) return std::nullopt;
    return fit_offload::WddmMemory{static_cast<size_t>(memory.Budget), static_cast<size_t>(memory.CurrentUsage)};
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
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, ctx.info().device_id) != cudaSuccess) return sample;
    sample.uses_wddm = !props.tccDriver;
    if (!sample.uses_wddm) return sample;
    static const NvmlMemoryQuery nvml;
    sample.nvml_free = nvml.free_bytes(props);
    if (auto local = query_segment(props, DXGI_MEMORY_SEGMENT_GROUP_LOCAL); local && local->budget)
        sample.wddm = local;
#else
    (void)ctx;
#endif
    return sample;
}

std::optional<size_t> cuda_local_demotion(const CudaContext& ctx) {
#if defined(_WIN32) && defined(DXGKDDI_INTERFACE_VERSION_WDDM2_1) && DXGKDDI_INTERFACE_VERSION >= DXGKDDI_INTERFACE_VERSION_WDDM2_1
    D3DKMT_QUERYSTATISTICS q{};
    unsigned mask = 0;
    if (cuDeviceGetLuid(reinterpret_cast<char*>(&q.AdapterLuid), &mask, ctx.info().device_id) != CUDA_SUCCESS ||
        !mask) return std::nullopt;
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
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device_id) != cudaSuccess || props.tccDriver)
        return std::nullopt;
    // A reported zero budget leaves no room for pinned experts.
    return query_segment(props, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
#else
    (void)device_id;
    return std::nullopt;
#endif
}

}  // namespace fusionrt
