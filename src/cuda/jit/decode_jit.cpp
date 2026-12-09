#include "decode_jit.h"
#include "nvrtc_jit_cache.h"

#include "fusionrt/cuda_backend.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

namespace fusionrt::cuda_jit {
namespace {

bool fused(DecodeOp op) {
    return op != DecodeOp::gemv && op != DecodeOp::pair;
}

int ceil_div(int n, int d) { return 1 + (n - 1) / d; }

unsigned shared_bytes(DecodeSpec s) {
    return fused(s.op) ? static_cast<unsigned>(s.k / 32) * sizeof(BlockQ8_1) : 0;
}

unsigned grid_size(DecodeSpec s) {
    const int tile = s.warps * s.rows;
    return ceil_div(s.n, tile) + (s.secondary_n ? ceil_div(s.secondary_n, tile) : 0);
}

std::string signature(DecodeSpec s) {
    return "decode:" + std::to_string(static_cast<int>(s.op)) + ":" + std::string(dtype_name(s.dtype)) +
           ":" + std::to_string(s.n) + "x" + std::to_string(s.k) + ":" + std::to_string(s.secondary_n) +
           ":" + std::to_string(s.warps) + "x" + std::to_string(s.rows);
}

std::string profile_key(const CudaContext& ctx) {
    const auto& p = ctx.device_profile();
    const auto& device = ctx.info();
    return std::to_string(p.sm_count) + ":" + std::to_string(p.empirical_l1_kb) + ":" +
           std::to_string(p.empirical_l2_bytes) + ":" + std::to_string(p.reported_l2_bytes) + ":" +
           std::to_string(p.preferred_gemv_warps) + ":" + std::to_string(p.preferred_gemv_rows_per_warp) + ":" +
           std::to_string(device.shared_mem_per_sm) + ":" + std::to_string(device.shared_mem_per_block);
}

DecodeSpec choose_geometry(DecodeSpec s, const CudaContext& ctx) {
    const auto& p = ctx.device_profile();
    const auto& device = ctx.info();
    const auto preferred = select_cuda_gemv(p);
    const auto workset = static_cast<uint64_t>(s.n) * row_nbytes(s.dtype, s.k);
    const bool l2_resident = workset <= ctx.cost_hardware().l2_bytes;
    const unsigned scratch = shared_bytes(s) + (s.op == DecodeOp::norm || s.op == DecodeOp::add_norm
        ? std::min(s.k, 1024) / 32 * sizeof(float) : 0);
    const int sm_count = std::max(1, std::min(p.sm_count, device.multi_processor_count));
    int max_threads = device.max_threads_per_block;
    int max_ctas = 1;
    (void)cuDeviceGetAttribute(&max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device.device_id);
    (void)cuDeviceGetAttribute(&max_ctas, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, device.device_id);
    const auto score = [&](DecodeSpec candidate) {
        const int ctas = static_cast<int>(grid_size(candidate));
        const int by_threads = max_threads / (candidate.warps * 32);
        const int by_shared = fused(s.op) ? device.shared_mem_per_sm / static_cast<int>(scratch) : max_ctas;
        const int wave = sm_count * std::max(1, std::min({by_threads, by_shared, max_ctas}));
        const int waves = ceil_div(ctas, wave);
        const int tail = waves * wave - ctas;
        const int profile_distance = (candidate.warps != (preferred.warps ? preferred.warps : 4)) +
                                    (candidate.rows != (preferred.rows_per_warp ? preferred.rows_per_warp : 2));
        // A/B duplicate activation work per CTA. For streaming C, prefer the
        // measured geometry over a small improvement in the last CTA wave.
        const int amortized_work = fused(s.op) ? ceil_div(ctas, sm_count) : waves;
        return std::tuple{amortized_work, l2_resident ? tail : profile_distance,
                          l2_resident ? profile_distance : tail, ctas};
    };
    if (s.warps && s.rows) return s;
    DecodeSpec best{};
    for (int warps : {4, 8}) {
        for (int rows : {1, 2}) {
            if (warps * 32 > device.max_threads_per_block ||
                (fused(s.op) && scratch > static_cast<unsigned>(device.shared_mem_per_block))) continue;
            DecodeSpec candidate = s;
            candidate.warps = warps;
            candidate.rows = rows;
            if (!best.warps || score(candidate) < score(best)) best = candidate;
        }
    }
    return best;
}

} // namespace

bool supported(DecodeSpec s) {
    if (s.n <= 0 || s.k <= 0 || s.k % 256 || s.secondary_n < 0) return false;
    if ((s.warps != 0 && s.warps != 4 && s.warps != 8) ||
        (s.rows != 0 && s.rows != 1 && s.rows != 2) || (s.warps == 0) != (s.rows == 0)) return false;
    if (s.op < DecodeOp::norm || s.op > DecodeOp::pair) return false;
    const bool k_format = s.dtype == DType::Q4_K || s.dtype == DType::Q4_KA ||
                          s.dtype == DType::Q6_K || s.dtype == DType::Q6_A;
    if (s.op == DecodeOp::swiglu || s.op == DecodeOp::geglu)
        return k_format && s.n <= 16384 && s.k <= 12288 && s.secondary_n == 0;
    if (s.op == DecodeOp::pair) return s.dtype == DType::Q4_A && s.secondary_n > 0 && s.k > 1024;
    if (s.secondary_n || (!k_format && s.dtype != DType::Q4_A && s.dtype != DType::Q8_A)) return false;
    return !fused(s.op) || (s.n <= 16384 && s.k <= 12288);
}

DecodeKernel prewarm_decode(CudaContext& ctx, DecodeSpec s) {
    if (!supported(s)) return {};
    const auto fixed = choose_geometry(s, ctx);
    if (!fixed.warps || !fixed.rows) return {};
    const unsigned scratch = shared_bytes(fixed);
    const bool norm = fixed.op == DecodeOp::norm || fixed.op == DecodeOp::add_norm;
    const unsigned total_shared = scratch + (norm ? std::min(fixed.k, 1024) / 32 * sizeof(float) : 0);
    const int empirical_l1 = ctx.device_profile().empirical_l1_kb;
    if (total_shared > static_cast<unsigned>(ctx.info().shared_mem_per_block) ||
        (empirical_l1 > 0 && total_shared > static_cast<uint64_t>(empirical_l1) * 1024)) return {};
    const unsigned grid = grid_size(fixed);
    auto* cache = ctx.nvrtc_jit_cache();
    if (!cache) return {};
    const auto sig = signature(fixed);
    const auto source = decode_source(fixed);
    const auto profile = profile_key(ctx);
    const auto function = cache->prewarm({sig, source, "fusionrt_decode", profile}, ctx.stream());
    if (!function) return {};
    const auto device = ctx.activate();
    int active = 0;
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, function, fixed.warps * 32, scratch) != CUDA_SUCCESS ||
        active <= 0) return {};
    return {fixed, function, grid, scratch, std::make_shared<DecodeRejection>()};
}

CUresult launch_decode(const DecodeKernel& kernel, CUstream stream, DecodeArguments args) {
    void* argv[]{&args.input, &args.weight, &args.output, &args.residual, &args.norm, &args.residual_out,
                 &args.epsilon, &args.secondary_weight, &args.secondary_out, &args.test_q8};
    return cuLaunchKernel(kernel.function, kernel.grid, 1, 1, kernel.spec.warps * 32, 1, 1,
                          kernel.shared, stream, argv, nullptr);
}

JitDeviceError::JitDeviceError(CUresult status, const char* operation) {
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    message_ = std::string(operation) + ": " + (name ? name : std::to_string(static_cast<int>(status)));
}

bool jit_launch_rejected(CUresult status) {
    switch (status) {
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
    case CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE:
    case CUDA_ERROR_NOT_SUPPORTED:
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
        return true;
    default:
        return false;
    }
}

void require_jit_stream_healthy(CUstream stream, const char* operation) {
    const auto status = cuStreamQuery(stream);
    if (status != CUDA_SUCCESS && status != CUDA_ERROR_NOT_READY) throw JitDeviceError(status, operation);
}

void require_eager_jit_fallback(CUresult rejected, CUstream stream) {
    CUstreamCaptureStatus capture{};
    const auto status = cuStreamIsCapturing(stream, &capture);
    if (status != CUDA_SUCCESS) throw JitDeviceError(status, "query JIT stream capture");
    if (capture != CU_STREAM_CAPTURE_STATUS_NONE) {
        // Unwind to CudaGraphExec; nothing may be retried until it ends capture.
        throw JitCaptureRejected(JitDeviceError(rejected, "CUDA JIT launch rejected during capture").what());
    }
    require_jit_stream_healthy(stream, "CUDA JIT eager fallback");
}

} // namespace fusionrt::cuda_jit
