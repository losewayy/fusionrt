#pragma once
// Programmatic Dependent Launch (PDL) helpers for Hopper/Blackwell (sm_90+).
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo).

namespace fusionrt::cuda_ops {

struct PdlState {
    bool on = false;
    int plain = 0;  // Remaining launches that stay plain before PDL activates.
};

inline PdlState& pdl_state() {
    thread_local PdlState s;
    return s;
}

class PdlScope {
public:
    explicit PdlScope(bool on, bool first_plain = false) : prev_(pdl_state()) {
        pdl_state().on = on;
        pdl_state().plain = first_plain ? 1 : 0;
    }
    ~PdlScope() { pdl_state() = prev_; }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;

private:
    PdlState prev_;
};

}  // namespace fusionrt::cuda_ops

#if defined(__CUDACC__)
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
#define FUSIONRT_PDL_LAUNCH 1
#include <map>
#include <mutex>
#include <utility>
#endif

namespace fusionrt::cuda_ops {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#if defined(FUSIONRT_PDL_LAUNCH)
inline bool pdl_kernel_ok(const void* func) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, bool> known;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(func, dev);
    if (const auto it = known.find(key); it != known.end()) return it->second;
    int major = 0;
    cudaFuncAttributes fa{};
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
    if (ok) {
        if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        } else {
            ok = fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        }
    }
    known[key] = ok;
    return ok;
}
#endif

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
#if defined(FUSIONRT_PDL_LAUNCH)
    PdlState& ps = pdl_state();
    if (ps.on) {
        if (ps.plain > 0) {
            --ps.plain;
        } else if (pdl_kernel_ok(reinterpret_cast<const void*>(kernel))) {
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = block;
            cfg.dynamicSmemBytes = smem;
            cfg.stream = stream;
            cfg.attrs = at;
            cfg.numAttrs = 1;
            (void)cudaLaunchKernelEx(&cfg, kernel, args...);
            return;
        }
    }
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace fusionrt::cuda_ops
#endif
