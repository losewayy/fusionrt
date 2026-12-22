#include "vmm_elastic_kv.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include <algorithm>
#include <cstdint>

namespace fusionrt {

namespace {

// Restores the previously current CUDA context on scope exit so the pool can be
// driven from any thread that has its own context bound.
class ContextGuard {
public:
    explicit ContextGuard(CUcontext context) {
        if (cuCtxGetCurrent(&previous_) != CUDA_SUCCESS) previous_ = nullptr;
        if (context && previous_ != context && cuCtxSetCurrent(context) == CUDA_SUCCESS) restore_ = true;
    }
    ~ContextGuard() {
        if (restore_) (void)cuCtxSetCurrent(previous_);
    }
    ContextGuard(const ContextGuard&) = delete;
    ContextGuard& operator=(const ContextGuard&) = delete;

private:
    CUcontext previous_ = nullptr;
    bool restore_ = false;
};

size_t align_up(size_t value, size_t alignment) {
    return alignment ? (value + alignment - 1) / alignment * alignment : value;
}

}  // namespace

VmmElasticKv::VmmElasticKv(const Config& config) { (void)init(config); }

VmmElasticKv::~VmmElasticKv() { release(); }

int VmmElasticKv::backed_cells() const {
    return config_.cell_bytes ? static_cast<int>(backed_bytes_ / config_.cell_bytes) : 0;
}

void VmmElasticKv::teardown() {
    if (va_) {
        const ContextGuard guard(context_);
        for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it)
            (void)cuMemUnmap(va_ + it->offset, it->bytes);
        for (auto& handle : handles_) (void)cuMemRelease(handle);
        (void)cuMemAddressFree(va_, reserve_bytes_);
    }
    if (owns_context_ && context_) (void)cuDevicePrimaryCtxRelease(device_);
    chunks_.clear();
    handles_.clear();
    va_ = 0;
    base_ptr_ = nullptr;
    reserve_bytes_ = 0;
    backed_bytes_ = 0;
    granularity_ = 0;
    chunk_bytes_ = 0;
    context_ = nullptr;
    owns_context_ = false;
    device_ = 0;
}

void VmmElasticKv::release() {
    teardown();
    supported_ = false;
    status_ = "released";
}

bool VmmElasticKv::is_supported(int device_ordinal) {
    if (cuInit(0) != CUDA_SUCCESS) return false;
    CUdevice device = 0;
    if (cuDeviceGet(&device, device_ordinal) != CUDA_SUCCESS) return false;
    int vmm = 0;
    return cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) == CUDA_SUCCESS &&
           vmm != 0;
}

size_t VmmElasticKv::allocation_granularity(int device_ordinal) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    if (cuDeviceGet(&prop.location.id, device_ordinal) != CUDA_SUCCESS) return 0;
    size_t granularity = 0;
    return cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS
        ? granularity : 0;
}

bool VmmElasticKv::init(const Config& config) {
    teardown();
    config_ = config;
    supported_ = false;
    status_ = "uninitialized";
    if (config_.cell_bytes == 0 || config_.max_cells <= 0 || config_.initial_cells < 0) {
        status_ = "invalid cell geometry";
        return false;
    }
    if (cuInit(0) != CUDA_SUCCESS) {
        status_ = "cuInit failed";
        return false;
    }
    CUdevice device = 0;
    if (cuDeviceGet(&device, config_.device) != CUDA_SUCCESS) {
        status_ = "invalid CUDA device";
        return false;
    }
    device_ = device;
    int vmm = 0;
    if (cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) != CUDA_SUCCESS ||
        !vmm) {
        status_ = "VMM unsupported by this device or driver";
        return false;
    }
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS) context = nullptr;
    if (!context) {
        if (cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS || !context) {
            status_ = "no CUDA context available";
            return false;
        }
        owns_context_ = true;
    }
    context_ = context;
    if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
        status_ = "cannot activate CUDA context";
        teardown();
        return false;
    }
    prop_ = CUmemAllocationProp{};
    prop_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop_.location.id = device;
    const auto granularity = allocation_granularity(config.device);
    if (!granularity) {
        status_ = "allocation granularity query failed";
        teardown();
        return false;
    }
    granularity_ = granularity;
    chunk_bytes_ = align_up(std::max(config_.chunk_bytes, granularity), granularity);
    const size_t virtual_bytes = align_up(static_cast<size_t>(config_.max_cells) * config_.cell_bytes, granularity);
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, virtual_bytes, 0, 0, 0) != CUDA_SUCCESS || !va) {
        status_ = "virtual address reservation failed";
        teardown();
        return false;
    }
    va_ = va;
    base_ptr_ = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
    reserve_bytes_ = virtual_bytes;
    supported_ = true;
    status_ = "reserved";
    const int initial = std::min(config_.initial_cells, config_.max_cells);
    const int fixed = std::clamp(config_.fixed_cells, 0, initial);
    config_.fixed_cells = fixed;
    if (fixed > 0) {
        const size_t fixed_bytes = std::min(
            align_up(static_cast<size_t>(fixed) * config_.cell_bytes, granularity_), reserve_bytes_);
        if (fixed_bytes > 0) {
            CUmemGenericAllocationHandle handle = 0;
            if (cuMemCreate(&handle, fixed_bytes, &prop_, 0) != CUDA_SUCCESS) {
                status_ = "cuMemCreate failed for fixed base";
                teardown();
                return false;
            }
            if (cuMemMap(va_, fixed_bytes, 0, handle, 0) != CUDA_SUCCESS) {
                (void)cuMemRelease(handle);
                status_ = "cuMemMap failed for fixed base";
                teardown();
                return false;
            }
            CUmemAccessDesc access{};
            access.location = prop_.location;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (cuMemSetAccess(va_, fixed_bytes, &access, 1) != CUDA_SUCCESS) {
                (void)cuMemUnmap(va_, fixed_bytes);
                (void)cuMemRelease(handle);
                status_ = "cuMemSetAccess failed for fixed base";
                teardown();
                return false;
            }
            handles_.push_back(handle);
            chunks_.push_back({0, fixed_bytes});
            backed_bytes_ = fixed_bytes;
        }
    }
    if (initial > 0 && !ensure_cells(initial, 0)) {
        // Partial backing is legal; the pool stays usable at whatever grew.
        status_ = "initial backing partially mapped";
        return true;
    }
    status_ = "ready";
    return true;
}

size_t VmmElasticKv::device_free_bytes() const {
    if (!supported_) return 0;
    const ContextGuard guard(context_);
    size_t free_bytes = 0, total_bytes = 0;
    if (cuMemGetInfo(&free_bytes, &total_bytes) != CUDA_SUCCESS) return 0;
    return free_bytes;
}

size_t VmmElasticKv::backing_for_cells(int cells) const {
    if (!supported_ || !va_) return 0;
    cells = std::clamp(cells, config_.fixed_cells, config_.max_cells);
    const auto target = std::min(
        align_up(static_cast<size_t>(cells) * config_.cell_bytes, granularity_), reserve_bytes_);
    if (target >= backed_bytes_) return target;
    for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it)
        if (it->offset < target) return it->offset + it->bytes;
    return 0;
}

bool VmmElasticKv::ensure_cells(int target_cells, size_t keep_free_bytes) {
    if (!supported_ || !va_) return false;
    target_cells = std::clamp(target_cells, 0, config_.max_cells);
    const size_t target = std::min(
        align_up(static_cast<size_t>(target_cells) * config_.cell_bytes, granularity_), reserve_bytes_);
    const ContextGuard guard(context_);
    while (backed_bytes_ < target) {
        const size_t step = std::min(chunk_bytes_, target - backed_bytes_);
        const size_t free_bytes = device_free_bytes();
        if (free_bytes != 0 && free_bytes < step + keep_free_bytes) {
            status_ = "device memory below keep_free_bytes";
            return false;
        }
        CUmemGenericAllocationHandle handle = 0;
        if (cuMemCreate(&handle, step, &prop_, 0) != CUDA_SUCCESS) {
            status_ = "cuMemCreate failed";
            return false;
        }
        if (cuMemMap(va_ + backed_bytes_, step, 0, handle, 0) != CUDA_SUCCESS) {
            (void)cuMemRelease(handle);
            status_ = "cuMemMap failed";
            return false;
        }
        CUmemAccessDesc access{};
        access.location = prop_.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(va_ + backed_bytes_, step, &access, 1) != CUDA_SUCCESS) {
            (void)cuMemUnmap(va_ + backed_bytes_, step);
            (void)cuMemRelease(handle);
            status_ = "cuMemSetAccess failed";
            return false;
        }
        handles_.push_back(handle);
        chunks_.push_back({backed_bytes_, step});
        backed_bytes_ += step;
    }
    status_ = "ready";
    return true;
}

bool VmmElasticKv::shrink_to_cells(int target_cells) {
    if (!supported_ || !va_) return false;
    target_cells = std::clamp(target_cells, config_.fixed_cells, config_.max_cells);
    const size_t target = std::min(
        align_up(static_cast<size_t>(target_cells) * config_.cell_bytes, granularity_), reserve_bytes_);
    const ContextGuard guard(context_);
    while (backed_bytes_ > target && !chunks_.empty()) {
        const Chunk& last = chunks_.back();
        // Never release a chunk that would drop capacity below the request.
        if (backed_bytes_ - last.bytes < target) break;
        if (cuMemUnmap(va_ + last.offset, last.bytes) != CUDA_SUCCESS) {
            status_ = "cuMemUnmap failed";
            return false;
        }
        (void)cuMemRelease(handles_.back());
        handles_.pop_back();
        backed_bytes_ -= last.bytes;
        chunks_.pop_back();
    }
    const bool fits = backed_bytes_ <= target;
    status_ = fits ? "shrunk" : "shrink blocked by chunk granularity";
    return fits;
}

}  // namespace fusionrt

#endif
