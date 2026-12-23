#include "megakernel_jit.h"
#include "nvrtc_jit_cache.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/cuda_context.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace fusionrt::cuda_jit {

bool megakernel_weight(DType type) {
    return type == DType::Q4_K || type == DType::Q4_KA || type == DType::Q6_K || type == DType::Q6_A;
}

std::optional<MegakernelWorkspace> megakernel_workspace(const MegakernelSpec& spec) {
    if (spec.hidden <= 0 || spec.hidden % 256 || spec.intermediate <= 0 || spec.intermediate % 256 ||
        spec.layers <= 0 || spec.vocab <= 0 || spec.context <= 0 || spec.heads <= 0 || spec.heads % 2 ||
        spec.kv_heads <= 0 || spec.kv_heads % 2 || spec.heads % spec.kv_heads ||
        spec.heads / spec.kv_heads > 2 ||
        (spec.threads != 128 && spec.threads != 256) ||
        spec.threads / 32 > 4 * (spec.heads / spec.kv_heads) ||
        !megakernel_weight(spec.embedding) || !megakernel_weight(spec.head) ||
        (spec.vocab >= 100000 && spec.hidden >= 4096 && spec.head == DType::Q6_K) ||
        (spec.kv != DType::F16 && spec.kv != DType::Q8_0))
        return {};

    // Each factor starts at positive int range, or is a compile-time constant.
    // Keep the activation/workspace layout within the kernel's signed 32-bit index contract.
    constexpr uint64_t limit = std::numeric_limits<int>::max();
    const auto q = uint64_t{mega_head_dim} * spec.heads;
    const auto kv = uint64_t{mega_head_dim} * spec.kv_heads;
    const auto h = static_cast<uint64_t>(spec.hidden);
    const auto inter = static_cast<uint64_t>(spec.intermediate);
    const auto layers = static_cast<uint64_t>(spec.layers) * sizeof(MegakernelLayer);
    const auto projection = std::max(q + 2 * kv, 2 * inter) * sizeof(float);
    const auto activation = std::max({h, q, inter}) / 32 * sizeof(BlockQ8_1);
    const auto partials = static_cast<uint64_t>(spec.heads) * mega_max_splits * (mega_head_dim + 2) * sizeof(float);
    const auto rope = static_cast<uint64_t>(spec.context) * mega_head_dim * sizeof(float);
    const auto page = kv * kKvPageTokens * 2 * sizeof(uint16_t);
    const auto logits = static_cast<uint64_t>(spec.vocab) * sizeof(float);
    // Six allocations, each rounded up to the arena's 256-byte alignment.
    const auto bytes = layers + projection + activation + partials + rope + 6 * 256;
    if (bytes > limit || page > limit || logits > limit) return {};
    return MegakernelWorkspace{static_cast<size_t>(layers), static_cast<size_t>(projection),
        static_cast<size_t>(activation), static_cast<size_t>(partials), static_cast<size_t>(rope),
        static_cast<size_t>(bytes)};
}

Megakernel prewarm_megakernel(CudaContext& ctx, const MegakernelSpec& spec) {
    const auto workspace = megakernel_workspace(spec);
    if (!workspace) return {};
    const auto guard = ctx.activate();
    const auto& device = ctx.info();
    const auto& p = ctx.device_profile();
    int cooperative = 0, watchdog = 0;
    if (!p.calibrated || p.sm_count <= 0 || p.sm_count != device.multi_processor_count || device.sm_major < 8 ||
        cuDeviceGetAttribute(&cooperative, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device.device_id) != CUDA_SUCCESS ||
        !cooperative ||
        cuDeviceGetAttribute(&watchdog, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, device.device_id) != CUDA_SUCCESS)
        return {};
    if (watchdog) {
        constexpr int watchdog_max_context = 8 * kDecodeSplitBucketTokens;
        constexpr int wddm_default_context = 2 * kDecodeSplitBucketTokens;
        const char* override = std::getenv("FUSIONRT_MEGAKERNEL_WATCHDOG");
        if (spec.context > watchdog_max_context ||
            (device.wddm && spec.context > wddm_default_context && (!override || std::string_view(override) != "1")))
            return {};
    }
    auto* cache = ctx.nvrtc_jit_cache();
    if (!cache) return {};
    CUstreamCaptureStatus capture{};
    if (cuStreamIsCapturing(ctx.stream(), &capture) != CUDA_SUCCESS || capture != CU_STREAM_CAPTURE_STATUS_NONE)
        return {};

    auto tuned = spec;
    tuned.sm_count = ctx.cost_hardware().sm_count;
    const auto source = megakernel_source(tuned);
    if (source.empty()) return {};
    const auto profile = std::to_string(p.sm_count) + ":" + std::to_string(p.empirical_l2_bytes) + ":" +
        std::to_string(p.empirical_l1_kb) + ":" + std::to_string(p.preferred_gemv_warps) + ":" +
        std::to_string(p.preferred_gemv_rows_per_warp);
    const auto before = cache->stats();
    const auto start = std::chrono::steady_clock::now();
    Megakernel kernel;
    kernel.threads = spec.threads;
    kernel.function = cache->prewarm({"persistent-decode-v1", source, "fusionrt_megakernel", profile, true}, ctx.stream());
    if (!kernel.function) return {};
    if (cuFuncGetAttribute(&kernel.registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel.function) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&kernel.local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel.function) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&kernel.shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel.function) != CUDA_SUCCESS ||
        cuOccupancyMaxActiveBlocksPerMultiprocessor(&kernel.active, kernel.function, kernel.threads, 0) != CUDA_SUCCESS)
        return {};
    if (kernel.local || kernel.active < 2 || kernel.shared > device.shared_mem_per_block) return {};
    const auto grid = static_cast<uint64_t>(p.sm_count) * kernel.active;
    // One {float, int} greedy candidate per CTA shares the partials buffer.
    if (grid > workspace->partials / (sizeof(float) + sizeof(int)) ||
        grid > static_cast<uint64_t>(std::numeric_limits<int>::max() / spec.threads)) return {};
    kernel.grid = static_cast<int>(grid);
    {
        const std::lock_guard lock(cuda_graph_submission_mutex());
        CUmodule module = nullptr;
        if (cuStreamIsCapturing(ctx.stream(), &capture) != CUDA_SUCCESS || capture != CU_STREAM_CAPTURE_STATUS_NONE ||
            cuFuncGetModule(&module, kernel.function) != CUDA_SUCCESS ||
            cuModuleGetFunction(&kernel.rope, module, "fusionrt_megakernel_rope") != CUDA_SUCCESS)
            return {};
    }
    const auto& stats = cache->stats();
    std::clog << "Megakernel prewarm: grid=" << kernel.grid << " block=" << kernel.threads
              << " registers=" << kernel.registers << " local_bytes=" << kernel.local << " shared_bytes=" << kernel.shared
              << " active_blocks_per_sm=" << kernel.active << " compiled=" << stats.compiled - before.compiled
              << " compile_ms=" << stats.compile_ms - before.compile_ms
              << " disk_cubin=" << stats.disk_cubin - before.disk_cubin
              << " disk_cubin_ms=" << stats.disk_cubin_ms - before.disk_cubin_ms
              << " prewarm_ms=" << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
              << '\n';
    return kernel;
}

CUresult launch_megakernel(const Megakernel& k, CUstream stream, MegakernelStep step) {
    void* args[]{&step};
    return cuLaunchCooperativeKernel(k.function, k.grid, 1, 1, k.threads, 1, 1, 0, stream, args);
}

CUresult prepare_megakernel_rope(const Megakernel& k, CUstream stream, float* table, int context, float theta) {
    if (context <= 0 || static_cast<uint64_t>(context) * mega_head_dim * sizeof(float) >
                            static_cast<uint64_t>(std::numeric_limits<int>::max())) return CUDA_ERROR_INVALID_VALUE;
    void* args[]{&table, &context, &theta};
    const auto blocks = static_cast<unsigned>((static_cast<uint64_t>(context) * (mega_head_dim / 2) + 127) / 128);
    return cuLaunchKernel(k.rope, blocks, 1, 1, 128, 1, 1, 0, stream, args, nullptr);
}

} // namespace fusionrt::cuda_jit
