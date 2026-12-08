#include "megakernel_jit.h"
#include "nvrtc_jit_cache.h"
#include "fusionrt/cuda_backend.h"

#include <chrono>
#include <iostream>

namespace fusionrt::cuda_jit {

bool megakernel_weight(DType type) {
    return type == DType::Q4_K || type == DType::Q4_KA || type == DType::Q6_K || type == DType::Q6_A;
}

Megakernel prewarm_megakernel(CudaContext& ctx, const MegakernelSpec& spec) {
    const auto guard = ctx.activate();
    const auto& device = ctx.info();
    const auto& p = ctx.device_profile();
    int cooperative = 0;
    if (!p.calibrated || p.sm_count <= 0 || p.sm_count != device.multi_processor_count ||
        device.sm_major < 8 || (spec.threads != 128 && spec.threads != 256) ||
        cuDeviceGetAttribute(&cooperative, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device.device_id) != CUDA_SUCCESS ||
        !cooperative)
        return {};
    if (spec.hidden <= 0 || spec.hidden % 256 || spec.intermediate <= 0 || spec.intermediate % 256 ||
        spec.layers <= 0 || spec.vocab <= 0 || spec.heads <= 0 || spec.heads % 2 ||
        spec.kv_heads <= 0 || spec.kv_heads % 2 || spec.heads % spec.kv_heads ||
        spec.heads / spec.kv_heads > 2 ||
        spec.threads / 32 > 4 * (spec.heads / spec.kv_heads) ||
        !megakernel_weight(spec.embedding) || !megakernel_weight(spec.head) ||
        (spec.kv != DType::F16 && spec.kv != DType::Q8_0))
        return {};
    auto* cache = ctx.nvrtc_jit_cache();
    if (!cache) return {};
    CUstreamCaptureStatus capture{};
    if (cuStreamIsCapturing(ctx.stream(), &capture) != CUDA_SUCCESS || capture != CU_STREAM_CAPTURE_STATUS_NONE)
        return {};

    auto tuned = spec;
    tuned.sm_count = ctx.cost_hardware().sm_count;
    const auto source = megakernel_source(tuned);
    const auto profile = std::to_string(p.sm_count) + ":" + std::to_string(p.empirical_l2_bytes) + ":" +
        std::to_string(p.empirical_l1_kb) + ":" + std::to_string(p.preferred_gemv_warps) + ":" +
        std::to_string(p.preferred_gemv_rows_per_warp);
    const auto before = cache->stats();
    const auto start = std::chrono::steady_clock::now();
    Megakernel kernel;
    kernel.threads = spec.threads;
    kernel.function = cache->prewarm({"persistent-decode-v1", source, "fusionrt_megakernel", profile, true});
    if (!kernel.function) return {};
    if (cuFuncGetAttribute(&kernel.registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel.function) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&kernel.local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel.function) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&kernel.shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel.function) != CUDA_SUCCESS ||
        cuOccupancyMaxActiveBlocksPerMultiprocessor(&kernel.active, kernel.function, kernel.threads, 0) != CUDA_SUCCESS)
        return {};
    kernel.grid = p.sm_count * kernel.active;
    CUmodule module = nullptr;
    if (cuFuncGetModule(&module, kernel.function) != CUDA_SUCCESS ||
        cuModuleGetFunction(&kernel.rope, module, "fusionrt_megakernel_rope") != CUDA_SUCCESS)
        return {};
    const auto& stats = cache->stats();
    std::clog << "Megakernel prewarm: grid=" << kernel.grid << " block=" << kernel.threads
              << " registers=" << kernel.registers << " local_bytes=" << kernel.local << " shared_bytes=" << kernel.shared
              << " active_blocks_per_sm=" << kernel.active << " compiled=" << stats.compiled - before.compiled
              << " compile_ms=" << stats.compile_ms - before.compile_ms
              << " disk_cubin=" << stats.disk_cubin - before.disk_cubin
              << " disk_cubin_ms=" << stats.disk_cubin_ms - before.disk_cubin_ms
              << " prewarm_ms=" << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
              << '\n';
    if (kernel.local || kernel.active < 2 || kernel.shared > device.shared_mem_per_block) return {};
    return kernel;
}

void launch_megakernel(const Megakernel& k, CUstream stream, MegakernelStep step) {
    void* args[]{&step};
    FUSIONRT_CU_CHECK(cuLaunchCooperativeKernel(k.function, k.grid, 1, 1, k.threads, 1, 1, 0, stream, args));
}

void prepare_megakernel_rope(const Megakernel& k, CUstream stream, float* table, int context, float theta) {
    void* args[]{&table, &context, &theta};
    const auto blocks = (static_cast<unsigned>(context) * (mega_head_dim / 2) + 127) / 128;
    FUSIONRT_CU_CHECK(cuLaunchKernel(k.rope, blocks, 1, 1, 128, 1, 1, 0, stream, args, nullptr));
}

} // namespace fusionrt::cuda_jit
