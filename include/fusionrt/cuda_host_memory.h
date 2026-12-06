#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace fusionrt {

struct CudaPinnedHostUsage {
    size_t limit_bytes;
    size_t reserved_bytes;
    size_t live_bytes;
    size_t peak_bytes;
    size_t rejected_allocations;
};

CudaPinnedHostUsage cuda_pinned_host_usage();
cudaError_t cuda_host_alloc(void** address, size_t bytes, unsigned int flags = cudaHostAllocDefault);
template<typename T>
cudaError_t cuda_host_alloc(T** address, size_t bytes, unsigned int flags = cudaHostAllocDefault) {
    if (!address) return cudaErrorInvalidValue;
    void* data = nullptr;
    const auto status = cuda_host_alloc(&data, bytes, flags);
    *address = static_cast<T*>(data);
    return status;
}

cudaError_t cuda_host_free(void* address);
cudaError_t cuda_host_register(void* address, size_t bytes, unsigned int flags);
cudaError_t cuda_host_unregister(void* address);

}  // namespace fusionrt
