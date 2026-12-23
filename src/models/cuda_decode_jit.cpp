#include "cuda_executor.h"
#include "cuda_memory_budget.h"
#include "cuda_trunk_policy.h"
#include "../cuda/jit/nvrtc_jit_cache.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <tuple>

namespace fusionrt {
namespace {

using cuda_jit::DecodeOp;
using cuda_jit::DecodeSpec;

bool weight_ready(const Tensor* w, int n, int k) {
    return w && w->data && w->backend == Backend::CUDA && w->ndim == 2 && w->shape[0] == n &&
           w->shape[1] == k && n > 0 && k > 0 && !w->hadamard_block && w->is_contiguous() &&
           reinterpret_cast<uintptr_t>(w->data) % 16 == 0;
}

bool streaming_head(const Tensor& w, int n, int k) {
    return (w.dtype == DType::Q6_K && n >= 100000 && k >= 4096) ||
           (w.dtype == DType::Q8_A && k == 256);
}

unsigned family(DecodeOp op) {
    if (op == DecodeOp::norm || op == DecodeOp::add_norm) return 0;
    if (op == DecodeOp::swiglu || op == DecodeOp::geglu) return 1;
    return 2;
}

bool release_geometry(const CudaContext& ctx, DecodeSpec& spec) {
    const auto& p = ctx.device_profile();
    const auto& d = ctx.info();
    // Qualification is for the measured profile, shape, and launch geometry,
    // not for every GPU that can load an sm_120 CUBIN.
    if (!p.calibrated || d.sm_major != 12 || d.sm_minor != 0 || p.sm_count != 46 ||
        d.multi_processor_count != p.sm_count ||
        p.empirical_l2_bytes < 24u * 1024 * 1024 || p.empirical_l2_bytes > 40u * 1024 * 1024 ||
        p.empirical_l1_kb < 64 || p.empirical_l1_kb > 192 ||
        p.preferred_gemv_warps != 4 || p.preferred_gemv_rows_per_warp != 2)
        return false;
    struct Measurement {
        DType dtype;
        int n, k, warps, rows;
    };
    constexpr Measurement qualified[]{
        {DType::Q4_KA, 1024, 2048, 8, 1},
        {DType::Q4_KA, 1536, 4096, 8, 1},
        {DType::Q4_KA, 3072, 1024, 8, 2},
        {DType::Q6_A, 256, 1536, 8, 1},
        {DType::Q6_A, 512, 1536, 8, 1},
        {DType::Q6_A, 1024, 1024, 8, 1},
    };
    if (spec.op != DecodeOp::gemv) return false;
    for (const auto& row : qualified) {
        if (spec.dtype == row.dtype && spec.n == row.n && spec.k == row.k) {
            spec.warps = row.warps;
            spec.rows = row.rows;
            return true;
        }
    }
    return false;
}

} // namespace

void CudaExecutor::prepare_decode_jit(CudaContext& ctx) {
    decode_jit_.clear();
    try {
        megakernel_ = CudaMegakernel::prepare(ctx, weights_, sessions_);
    } catch (const std::runtime_error& error) {
        megakernel_.reset();
        std::clog << "Megakernel prewarm failed, using static decode: " << error.what() << '\n';
    }
    if (weights_.streams_weights() || CudaTrunkPolicy::from(weights_.config()).is_layered()) return;
    const auto& graph = weights_.fused_ir();
    if (graph.block_preview || !sample_cuda_memory(ctx).has_graph_headroom(ctx.device_profile().elastic_vram)) return;
    auto* cache = ctx.nvrtc_jit_cache();
    if (!cache) return;
    const auto start = std::chrono::steady_clock::now();
    const auto before = cache->stats();
    std::array<unsigned, 3> nodes{};
    const bool trace_shapes = std::getenv("FUSIONRT_JIT_TRACE_SHAPES") != nullptr;
    const auto* trial = std::getenv("FUSIONRT_NVRTC_JIT_EXPERIMENTAL");
    const bool experimental = trial && std::string_view(trial) == "1";
    using Shape = std::tuple<DecodeOp, DType, int, int, int>;
    std::map<Shape, cuda_jit::DecodeKernel> prepared;
    const auto prewarm = [&](DecodeSpec spec) {
        if (!experimental && !release_geometry(ctx, spec)) return cuda_jit::DecodeKernel{};
        const auto [entry, inserted] = prepared.try_emplace(Shape{spec.op, spec.dtype, spec.n, spec.k, spec.secondary_n});
        if (inserted) {
            auto& kernel = entry->second;
            kernel = cuda_jit::prewarm_decode(ctx, spec);
            if (kernel.rejection) kernel.rejection->generation = decode_jit_.generation;
            if (trace_shapes && kernel.function)
                std::clog << "NVRTC JIT shape op=" << static_cast<int>(spec.op) << " dtype=" << dtype_name(spec.dtype)
                          << " N=" << spec.n << " K=" << spec.k << " N2=" << spec.secondary_n
                          << " warps=" << kernel.spec.warps << " rows=" << kernel.spec.rows << '\n';
        }
        return entry->second;
    };
    decode_jit_.nodes.resize(graph.nodes.size());
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        const int n = node.output_cols, k = node.input_cols;
        if (!node.alive || !weight_ready(node.weight, n, k)) continue;
        DecodeSpec spec{DecodeOp::gemv, node.weight->dtype, n, k};
        switch (node.op) {
        case OpKind::FUSED_RMSNORM_LINEAR:
        case OpKind::FUSED_ADD_RMSNORM_LINEAR:
            if (!node.norm_weight || node.norm_weight->dtype != DType::F32) continue;
            if (n <= 16384 && !node.output_logits)
                spec.op = node.op == OpKind::FUSED_RMSNORM_LINEAR ? DecodeOp::norm : DecodeOp::add_norm;
            break;
        case OpKind::SWIGLU_Q8_LINEAR: spec.op = DecodeOp::swiglu; break;
        case OpKind::GEGLU_Q8_LINEAR: spec.op = DecodeOp::geglu; break;
        case OpKind::LINEAR: break;
        case OpKind::SHARED_Q8_PROJECTIONS:
            if (!node.secondary_weight || node.secondary_weight->dtype != DType::Q8_A ||
                node.secondary_weight->shape[0] > std::numeric_limits<int>::max()) continue;
            spec.secondary_n = static_cast<int>(node.secondary_weight->shape[0]);
            if (!weight_ready(node.secondary_weight, spec.secondary_n, k)) continue;
            if (k > 1024) spec.op = DecodeOp::pair;
            else spec.secondary_n = 0;
            break;
        default: continue;
        }
        if (streaming_head(*node.weight, n, k)) continue;
        auto& [primary, secondary] = decode_jit_.nodes[i];
        primary = prewarm(spec);
        if (primary.function) ++nodes[family(spec.op)];
        if (node.op == OpKind::SHARED_Q8_PROJECTIONS && spec.op == DecodeOp::gemv &&
            !streaming_head(*node.secondary_weight, static_cast<int>(node.secondary_weight->shape[0]), k)) {
            secondary = prewarm({DecodeOp::gemv, node.secondary_weight->dtype,
                static_cast<int>(node.secondary_weight->shape[0]), k});
            if (secondary.function) ++nodes[2];
        }
    }
    const auto& stats = cache->stats();
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::clog << "NVRTC JIT prewarm: A=" << nodes[0] << " B=" << nodes[1] << " C=" << nodes[2]
              << " compiled=" << stats.compiled - before.compiled
              << " compile_ms=" << stats.compile_ms - before.compile_ms
              << " disk_cubin=" << stats.disk_cubin - before.disk_cubin
              << " disk_cubin_ms=" << stats.disk_cubin_ms - before.disk_cubin_ms
              << " disk_ptx=" << stats.disk_ptx - before.disk_ptx
              << " failed=" << stats.failed - before.failed << " total_ms=" << ms << '\n';
}

} // namespace fusionrt
