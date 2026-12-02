#pragma once

#include "fit_offload.h"
#include "fusionrt/cost_model.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#ifdef _WIN32
#include <bit>
#include <cstring>
#include <dxgi1_4.h>
#endif
#endif

namespace fusionrt {

struct CudaMemoryBudget {
    size_t free = 0, total = 0;
    std::optional<fit_offload::WddmMemory> wddm;
    bool uses_wddm = false;

    size_t headroom(size_t reclaimable = 0) const {
        return fit_offload::residency_headroom(free, wddm, reclaimable);
    }

    size_t budget() const { return wddm ? std::min(wddm->budget, total) : total; }

    size_t static_reserve(bool elastic) const {
        if (!uses_wddm) return 0;
        if (!wddm || !elastic) return wddm_residency_reserve(budget());
        // DXGI reports a live process budget, not guaranteed local residency.
        // Leave room for driver allocations and budget changes during inference.
        constexpr size_t mib = 1024 * 1024;
        return std::min(budget(), std::clamp(budget() / 16, 512 * mib, 1024 * mib));
    }
};

#ifdef FUSIONRT_ENABLE_CUDA
inline CudaMemoryBudget sample_cuda_memory(const CudaContext& ctx, bool required = false) {
    CudaMemoryBudget sample;
    const auto status = cudaMemGetInfo(&sample.free, &sample.total);
    if (required) FUSIONRT_CUDA_CHECK(status);
    if (status != cudaSuccess) return {};
#ifdef _WIN32
    sample.uses_wddm = true;
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, ctx.info().device_id) != cudaSuccess) return sample;
    sample.uses_wddm = !props.tccDriver;
    if (!sample.uses_wddm || !props.luidDeviceNodeMask) return sample;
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

#endif

}  // namespace fusionrt
