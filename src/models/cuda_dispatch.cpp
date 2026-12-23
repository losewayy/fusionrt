#include "cuda_ir.h"
#include "fusionrt/cost_model.h"
#include "../cuda/qwen4_prefill_policy.h"
#include "cuda_profile.h"
#include "fusionrt/model_types.h"
#include "cuda_moe_pool.h"
#include "cuda_prompt_group.h"
#include "cuda_ranked_moe.h"
#include "cuda_moe_prefetch.h"
#include "cuda_moe_prefill.h"
#include "cuda_shared_expert_prefill.h"
#include "cuda_moe_window.h"
#include "expert_store.h"
#include "../cuda/byte_interval.h"
#include "../cuda/epilogue/elementwise_ops.h"
#include "../cuda/epilogue/loop_ops.h"
#include "../cuda/epilogue/moe_q8_workspace.h"
#include "../cuda/sequence/block_diffusion.h"
#include "../core/cpu_moe.h"
#include "cuda_weights.h"
#include "../core/moe_residency.h"
#include "../core/moe_route_trace.h"
#include "fusionrt/weight_codec.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../cuda/matmul/moe_device_dispatch.cuh"
#include "../cuda/matmul/fp8_moe_tile.cuh"
#include "../cuda/matmul/moe_router_fast.cuh"
#include "../cuda/matmul/nvfp4_verify_tc.cuh"
#ifdef FUSIONRT_NVFP4_SM120
#include "../cuda/matmul/nvfp4_moe_tile.cuh"
#endif

#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>

namespace fusionrt {

ProfAccum& prof_acc() {
    static thread_local ProfAccum p = []() {
        ProfAccum x;
        const char* e = std::getenv("FUSIONRT_PROFILE");
        x.enabled = (e && e[0] == '1');
        return x;
    }();
    return p;
}

static void ensure_prof_event(cudaEvent_t& ev) {
    if (!ev) FUSIONRT_CUDA_CHECK(cudaEventCreate(&ev));
}

static void destroy_prof_event(cudaEvent_t& ev) {
    if (ev) {
        cudaEventDestroy(ev);
        ev = nullptr;
    }
}

static double prof_elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    if (!a || !b) return 0.0;
    float ms = 0.0f;
    FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return static_cast<double>(ms);
}

DecodeStepProf::~DecodeStepProf() {
    destroy_prof_event(ev_step_start);
    destroy_prof_event(ev_embed_done);
    destroy_prof_event(ev_ple_a);
    destroy_prof_event(ev_ple_b);
    destroy_prof_event(ev_tail_a);
    destroy_prof_event(ev_tail_b);
    destroy_prof_event(ev_argmax_a);
    destroy_prof_event(ev_argmax_b);
    for (auto& l : layers) {
        destroy_prof_event(l.pre_a);
        destroy_prof_event(l.pre_b);
        destroy_prof_event(l.qsa_a);
        destroy_prof_event(l.qsa_b);
        destroy_prof_event(l.post_a);
        destroy_prof_event(l.post_b);
        destroy_prof_event(l.moe_start);
        destroy_prof_event(l.moe_router);
        destroy_prof_event(l.moe_hot);
        destroy_prof_event(l.moe_pcie);
        destroy_prof_event(l.moe_merge);
        destroy_prof_event(l.moe_end);
    }
}

DecodeStepProf::LayerEvents& DecodeStepProf::layer(int idx) {
    if (idx < 0) throw std::invalid_argument("Negative decode profile layer");
    const auto index = static_cast<size_t>(idx);
    if (index >= layers.size()) layers.resize(index + 1);
    return layers[index];
}

void DecodeStepProf::begin_step_if_enabled(bool tracing) {
    active = tracing;
    if (!tracing) {
        if (!enabled) return;
        ++step_index;
        active = (printed < 6) &&
            (step_index == target_step || step_index == target_step + 16 ||
             step_index == target_step + 128 || step_index == target_step + 144);
        if (!active) return;
    }
    graph_mode = false;
    gdn_layers = qsa_layers = moe_layers = 0;
    has_ple_h2d = has_tail = has_argmax = false;
    step_wall_ms = ple_lookup_ms = ple_gpu_ms = hc_ms = gdn_ms = 0.0;
    moe_wall_ms = moe_doorbell_wait_ms = moe_pcie_host_ms = moe_cpu_fallback_ms = moe_admit_host_ms = argmax_wall_ms = 0.0;
    moe_vram_hits = moe_pcie_hits = moe_cpu_misses = moe_admit_moves = 0;
    moe_admit_bytes = 0;
    for (auto& l : layers) {
        l.has_pre = l.has_qsa = l.has_post = l.has_moe = l.has_moe_pcie = l.has_moe_admit = l.is_qsa = false;
    }
}

void DecodeStepProf::finish_step(cudaStream_t stream, const char* caller, OpTrace* trace) {
    if (!active) return;
    active = false;
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    const double embed_gpu = prof_elapsed_ms(ev_step_start, ev_embed_done);
    const double ple_h2d = has_ple_h2d ? prof_elapsed_ms(ev_ple_a, ev_ple_b) : 0.0;
    const double tail_gpu = has_tail ? prof_elapsed_ms(ev_tail_a, ev_tail_b) : 0.0;
    const double argmax_gpu = has_argmax ? prof_elapsed_ms(ev_argmax_a, ev_argmax_b) : 0.0;
    double gdn_graph_gpu = 0.0, qsa_hc_gpu = 0.0, qsa_attn_gpu = 0.0;
    double moe_gpu = 0.0, moe_router_gpu = 0.0, moe_hot_gpu = 0.0, moe_pcie_gpu = 0.0, moe_merge_gpu = 0.0, moe_admit_gpu = 0.0;
    for (const auto& l : layers) {
        if (l.has_pre) {
            const double dt = prof_elapsed_ms(l.pre_a, l.pre_b);
            if (l.is_qsa) qsa_hc_gpu += dt;
            else gdn_graph_gpu += dt;
        }
        if (l.has_qsa) qsa_attn_gpu += prof_elapsed_ms(l.qsa_a, l.qsa_b);
        if (l.has_post) qsa_hc_gpu += prof_elapsed_ms(l.post_a, l.post_b);
        if (l.has_moe) {
            moe_gpu += prof_elapsed_ms(l.moe_start, l.moe_end);
            moe_router_gpu += prof_elapsed_ms(l.moe_start, l.moe_router);
            moe_hot_gpu += prof_elapsed_ms(l.moe_router, l.moe_hot);
            if (l.has_moe_pcie) moe_pcie_gpu += prof_elapsed_ms(l.moe_hot, l.moe_pcie);
            moe_merge_gpu += prof_elapsed_ms(l.has_moe_pcie ? l.moe_pcie : l.moe_hot, l.moe_merge);
            if (l.has_moe_admit) moe_admit_gpu += prof_elapsed_ms(l.moe_merge, l.moe_end);
        }
    }
    if (trace) {
        // These are aggregate event spans per token, not IR nodes. Do not
        // double count nested MoE events or invent FLOPs and traffic.
        if (!gdn_layers && !qsa_layers && !moe_layers)
            throw std::runtime_error("Layered decoder does not expose stage timings");
        auto stage = [&](const char* name, const char* kind, double ms) {
            if (ms > 0) trace->add({.name = name, .kind = kind, .calls = 1,
                                    .total_ms = ms, .execution = "layered_decode_stage"});
        };
        stage("embedding", "embedding", embed_gpu);
        stage("ple_upload", "transfer", ple_h2d);
        stage("gdn_block", "gdn", gdn_graph_gpu);
        stage("qsa_residual", "residual", qsa_hc_gpu);
        stage("qsa_attention", "attention", qsa_attn_gpu);
        stage("moe", "moe", moe_gpu);
        stage("output_head", "head", tail_gpu);
        stage("argmax", "sampling", argmax_gpu);
        trace->traced_wall_ms += step_wall_ms;
        return;
    }
    ++printed;
    std::cerr << "[DECODE_PROF " << caller << " step=" << step_index << " graph=" << (graph_mode ? 1 : 0) << "]"
              << " wall=" << step_wall_ms << "ms"
              << " embed=" << embed_gpu << "ms"
              << " ple_lookup=" << ple_lookup_ms << "ms"
              << " ple_h2d=" << ple_h2d << "ms"
              << " gdn_blk(" << gdn_layers << ")=" << gdn_graph_gpu << "ms"
              << " qsa_hc(" << qsa_layers << ")=" << qsa_hc_gpu << "ms"
              << " qsa_attn=" << qsa_attn_gpu << "ms"
              << " moe_wall(" << moe_layers << ")=" << moe_wall_ms << "ms"
              << " moe_gpu=" << moe_gpu << "ms"
              << " [router=" << moe_router_gpu
              << " hot=" << moe_hot_gpu
              << " doorbell_wait=" << moe_doorbell_wait_ms
              << " pcie_h=" << moe_pcie_host_ms << "/g=" << moe_pcie_gpu
              << " cpu=" << moe_cpu_fallback_ms
              << " merge=" << moe_merge_gpu
              << " admit_h=" << moe_admit_host_ms << "/g=" << moe_admit_gpu << "]"
              << " routes(vram/pcie/cpu)=" << moe_vram_hits << "/" << moe_pcie_hits << "/" << moe_cpu_misses
              << " admit=" << moe_admit_moves << "(" << (moe_admit_bytes >> 10) << "KiB)"
              << " lm_head=" << tail_gpu << "ms"
              << " argmax(g/w)=" << argmax_gpu << "/" << argmax_wall_ms << "ms\n";
}

DecodeStepProf& decode_step_prof() {
    static thread_local DecodeStepProf p = []() {
        DecodeStepProf x;
        const char* e = std::getenv("FUSIONRT_DECODE_PROFILE");
        if (e && e[0] != '\0' && e[0] != '0') {
            x.enabled = true;
            const int v = std::atoi(e);
            if (v > 1) x.target_step = v;
        }
        return x;
    }();
    return p;
}
double time_cuda_fn(cudaStream_t s, const std::function<void()>& fn) {
    CudaTimingEvent start, end;
    start.record(s);
    fn();
    end.record(s);
    end.synchronize();
    return end.elapsed_since(start);
}

DecodeGemv decode_gemv(DType dtype) {
    switch (dtype) {
#define FUSIONRT_MMQ_FN(dtype, block, stem, alignment, wide) case DType::dtype: return cuda_ops::gemv_##stem##_q8_1;
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_FN)
#undef FUSIONRT_MMQ_FN
        default: return nullptr;
    }
}
#ifdef FUSIONRT_HAS_NVRTC
bool try_decode_jit(CudaContext& ctx, const cuda_jit::DecodeKernel* kernel,
                    cuda_jit::DecodeArguments args, CudaLinearObservation* observed) {
    if (!kernel || !kernel->function || !args.input || !args.weight || !args.output ||
        reinterpret_cast<uintptr_t>(args.weight) % 16 != 0) return false;
    const auto* rejection = kernel->rejection.get();
    if (rejection && rejection->disabled.load(std::memory_order_relaxed)) return false;
    using cuda_jit::DecodeOp;
    const auto op = kernel->spec.op;
    const bool norm = op == DecodeOp::norm || op == DecodeOp::add_norm;
    const bool gated = op == DecodeOp::swiglu || op == DecodeOp::geglu;
    const auto overlaps = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
        const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
        return x < y + b_bytes && y < x + a_bytes;
    };
    const auto k_bytes = static_cast<size_t>(kernel->spec.k) * sizeof(float);
    const auto y_bytes = static_cast<size_t>(kernel->spec.n) * sizeof(float);
    if (norm && !args.norm) return false;
    if ((norm || gated) && overlaps(args.output, y_bytes, args.input, gated ? 2 * k_bytes : k_bytes)) return false;
    if (norm && overlaps(args.output, y_bytes, args.norm, k_bytes)) return false;
    if (op == DecodeOp::add_norm) {
        if (!args.residual || overlaps(args.output, y_bytes, args.residual, k_bytes)) return false;
        if (args.residual_out) {
            for (const auto* input : {args.input, static_cast<const void*>(args.residual),
                                      static_cast<const void*>(args.norm)}) {
                if (overlaps(args.residual_out, k_bytes, input, k_bytes)) return false;
            }
            if (overlaps(args.residual_out, k_bytes, args.output, y_bytes)) return false;
        }
    }
    if (!norm && !gated && reinterpret_cast<uintptr_t>(args.input) % alignof(BlockQ8_1) != 0) return false;
    if (op == DecodeOp::pair) {
        if (!args.secondary_weight || !args.secondary_out || reinterpret_cast<uintptr_t>(args.secondary_weight) % 16 ||
            (reinterpret_cast<uintptr_t>(args.output) | reinterpret_cast<uintptr_t>(args.secondary_out)) % alignof(float))
            return false;
        // Match the static dual projection's checked buffer intervals before dispatch.
        using cuda_ops::ByteInterval;
        const auto& s = kernel->spec;
        const ByteInterval out4(args.output, s.n, sizeof(float));
        const ByteInterval out8(args.secondary_out, s.secondary_n, sizeof(float));
        if (out4.overlaps(out8)) return false;
        for (const auto input : {ByteInterval(args.input, 1, row_nbytes(DType::Q8_1, s.k)),
                                 ByteInterval(args.weight, s.n, row_nbytes(DType::Q4_A, s.k)),
                                 ByteInterval(args.secondary_weight, s.secondary_n, row_nbytes(DType::Q8_A, s.k))}) {
            if (out4.overlaps(input) || out8.overlaps(input)) return false;
        }
    }
    const auto status = cuda_jit::launch_decode(*kernel, ctx.stream(), args);
    if (status != CUDA_SUCCESS) {
        if (!cuda_jit::jit_launch_rejected(status)) throw cuda_jit::JitDeviceError(status, "NVRTC decode launch");
        if (auto* state = kernel->rejection.get(); state && !state->disabled.exchange(true, std::memory_order_relaxed) &&
            state->generation) state->generation->fetch_add(1, std::memory_order_release);
        cuda_jit::require_eager_jit_fallback(status, ctx.stream());
        return false;
    }
    ctx.record_nvrtc_jit_launch(norm ? 0 : gated ? 1 : 2);
    CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
    return true;
}
#endif

PrefillMmq prefill_mmq(DType dtype) {
    switch (dtype) {
#define FUSIONRT_MMQ_FN(dtype, block, stem, alignment, wide) case DType::dtype: return cuda_ops::mmq_##stem##_q8_1;
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_FN)
#undef FUSIONRT_MMQ_FN
        default: return nullptr;
    }
}

static bool supports_codec_mmq_prefill(DType dtype) {
    // Q2_K uses the same MMQ kernel with a native IntegerWeightBasis.
    return dtype == DType::Q2_K || (is_weight_codec_dtype(dtype) && !dtype_is_fp8(dtype));
}

bool supports_cuda_mmq_prefill(DType dtype) {
    return prefill_mmq(dtype) || supports_codec_mmq_prefill(dtype);
}

bool cuda_moe_device_codec_eligible(DType dtype) {
    return cuda_ops::moe_device_planned_eligible(dtype);
}

void cuda_moe_device_sync_slots(CudaContext& ctx, CudaModelWeights& weights) {
    weights.sync_moe_device_dispatch(ctx);
}

bool cuda_moe_device_plan(CudaContext& ctx, CudaModelWeights& weights, int layer,
                          const int32_t* d_routed_ids, const float* d_routed_weights, int T, int K) {
    return weights.moe_device_dispatch().launch(layer, d_routed_ids, d_routed_weights, T, K, ctx.stream());
}

static std::optional<GemvGeometry> select_packed_q8_1_geometry(
    const CudaContext& ctx, DType dtype, int M, int K, bool prefer_decode_gemv_for_m1) {
    if (M < 1 || M > 8 || K <= 0 || ctx.info().sm_major < 8 ||
        !cuda_ops::supports_packed_gemv_q8_1(dtype) || K % dtype_block_size(dtype) != 0)
        return std::nullopt;
    const bool nibble_grid = dtype == DType::IQ4_NL || dtype == DType::IQ4_XS || dtype == DType::MXFP4;
    if (prefer_decode_gemv_for_m1 && M == 1 &&
        (dtype == DType::Q2_K || dtype == DType::Q3_K || dtype == DType::Q4_1))
        return std::nullopt;
    // Keep PRMT nibble-grid formats on packed_gemv across M=5..8 with Outputs=1 to avoid
    // register spills and eliminate the M>4 fallback cliff into generic scalar LUT verify.
    if (nibble_grid && M > 4) return GemvGeometry{4, 1};
    const bool nvfp4 = dtype == DType::NVFP4 || dtype == DType::NVFP4_SCALED;
    const int output_rows = nibble_grid || dtype == DType::Q4_1 || (nvfp4 && M >= 4) || M >= 6 ? 2 : 1;
    return GemvGeometry{nibble_grid ? 4 : 8, output_rows};
}

void dispatch_q8_1_decode_rows(CudaContext& ctx, const void* q8, const Tensor& w, float* y,
                                int M, int N, int K, CudaLinearObservation* observed) {
    const auto gemv = decode_gemv(w.dtype);
    if (!gemv) {
        if (cuda_ops::supports_packed_gemv_q8_1(w.dtype) && K > 0 && K % dtype_block_size(w.dtype) == 0 &&
            M >= 1 && M <= 8) {
            if (const auto geom = select_packed_q8_1_geometry(ctx, w.dtype, M, K, false)) {
                if (cuda_ops::packed_gemv_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), *geom, true)) {
                    CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
                    if (observed) observed->batched = M > 1;
                    return;
                }
            }
            if (has_weight_codec_int8(w.dtype)) {
                auto& arena = ctx.scratch_arena();
                auto rewind = arena.scoped_rewind();
                const size_t bytes = cuda_ops::codec_verify_scratch_bytes(M, K);
                auto* vscratch = bytes ? static_cast<int*>(arena.alloc(bytes)) : nullptr;
                cuda_ops::codec_gemv_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), vscratch);
                CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
                if (observed) observed->batched = M > 1;
                return;
            }
        }
        throw std::invalid_argument("Weight does not support Q8_1 decode");
    }
    const auto geometry = ctx.preferred_gemv_geometry();
    bool batched = false, used_mma = false;
    if (M > 1) {
        if (w.dtype == DType::Q5_KA) {
            cuda_ops::gemv_batched_q5_ka_q8_1(q8, w.ptr(), y, M, N, K, ctx.stream(), geometry);
            batched = true;
        } else {
            batched = cuda_ops::gemv_batched_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(),
                                                  {geometry.warps, 1}, false, used_mma);
        }
    }
    if (!batched) {
        const auto stride = row_nbytes(DType::Q8_1, K);
        for (int row = 0; row < M; ++row)
            gemv(static_cast<const uint8_t*>(q8) + row * stride, w.ptr(), y + static_cast<size_t>(row) * N,
                 N, K, ctx.stream(), geometry);
    }
    if (observed && batched) observed->batched = true;
    CudaLinearObservation::record(observed, used_mma ? CudaLinearExecution::Int8Tensor : CudaLinearExecution::Dp4a);
}

bool dispatch_shared_q8_1_linears(CudaContext& ctx, const float* x, int M, int K,
                                  std::span<const SharedLinearTarget> targets,
                                  bool use_fused, bool verify) {
    if (targets.empty() || !x || M < 1 || M > 8 || !use_fused || K <= 0 || K % 32 != 0) return false;
    if (M >= 2 && K % 64 == 0 && targets.size() <= 8) {
        bool all_nvfp4 = true;
        size_t total_weight_bytes = 0;
        std::array<cuda_ops::Nvfp4VerifyTarget, 8> fp4_targets{};
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto& t = targets[i];
            if (!t.w || !t.w->data || !t.y || t.w->hadamard_block ||
                (t.w->dtype != DType::NVFP4 && t.w->dtype != DType::NVFP4_SCALED)) {
                all_nvfp4 = false;
                break;
            }
            const int N = static_cast<int>(t.w->shape[0]);
            total_weight_bytes += static_cast<size_t>(N) * row_nbytes(t.w->dtype, K);
            fp4_targets[i] = {t.w->ptr(), t.w->dtype, t.y, N};
        }
        if (all_nvfp4 && total_weight_bytes >= size_t{1u << 15} &&
            cuda_ops::try_nvfp4_verify_tc_shared_f32(x, fp4_targets.data(),
                                                     static_cast<int>(targets.size()), M, K,
                                                     ctx.scratch_arena(), ctx.stream())) {
            return true;
        }
    }
    for (const auto& t : targets) {
        if (!t.w || !t.w->data || !t.y || t.w->hadamard_block) return false;
        const DType dt = t.w->dtype;
        const bool ok_gemv = decode_gemv(dt) != nullptr &&
            (M == 1 || K % 256 == 0 || dt == DType::Q4_0 || dt == DType::Q8_0);
        const bool ok_packed = select_packed_q8_1_geometry(ctx, dt, M, K, true).has_value();
        if (!ok_gemv && !ok_packed) return false;
    }
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    void* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    cuda_ops::quantize_x_q8_1(x, nullptr, nullptr, nullptr, q8, M, K, 0.0f, ctx.stream());
    for (const auto& t : targets) {
        const int N = static_cast<int>(t.w->shape[0]);
        if (const auto geom = select_packed_q8_1_geometry(ctx, t.w->dtype, M, K, true)) {
            if (!cuda_ops::packed_gemv_q8_1(q8, t.w->ptr(), t.w->dtype, t.y, M, N, K, ctx.stream(), *geom, verify)) {
                return false;
            }
        } else {
            dispatch_q8_1_decode_rows(ctx, q8, *t.w, t.y, M, N, K, nullptr);
        }
    }
    return true;
}

static bool try_independent_q8_1(CudaContext& ctx, const float* x, const float* res, const float* norm,
                                  float* res_out, const Tensor& w, float* y, int M, int N, int K,
                                  float eps, CudaLinearObservation* observed) {
    if (w.hadamard_block || !decode_gemv(w.dtype)) return false;
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    cuda_ops::quantize_decode_rows_q8_1(x, res, norm, res_out, q8, M, K, eps, ctx.stream());
    dispatch_q8_1_decode_rows(ctx, q8, w, y, M, N, K, observed);
    return true;
}

bool use_batched_q8_1(const CudaContext& ctx, const Tensor& w, int rows, int cols, bool use_fused, bool verify) {
    return (use_fused || verify) && rows >= 2 && rows <= 8 && rows < ctx.mmq_crossover_m() &&
           cols > 0 && cols % 256 == 0 && supports_q8_1_decode(w.dtype) &&
           w.data && reinterpret_cast<uintptr_t>(w.ptr()) % 16 == 0;
}

static bool try_q8_1_linear(CudaContext& ctx, const float* x, const float* res_b,
                            const float* norm_w, float* res_out, const Tensor& w,
                            float* y, int M, int N, int K, float eps, bool use_fused, bool verify,
                            CudaLinearObservation* observed, const cuda_jit::DecodeKernel* jit = nullptr) {
#ifdef FUSIONRT_HAS_NVRTC
    if (M == 1 && norm_w && jit && jit->function && jit->spec.op != cuda_jit::DecodeOp::gemv &&
        try_decode_jit(ctx, jit, {x, w.ptr(), y, res_b, norm_w, res_out, eps}, observed)) return true;
#else
    (void)jit;
#endif
    auto gemv = M == 1 ? decode_gemv(w.dtype) : nullptr;
    auto mmq = M > 1 && M >= ctx.mmq_crossover_m() && (use_fused || verify) ? prefill_mmq(w.dtype) : nullptr;
    const bool batched = N > 0 && use_batched_q8_1(ctx, w, M, K, use_fused, verify);
    auto row_gemv = (M > 1 && verify && !mmq && !batched) ? decode_gemv(w.dtype) : nullptr;
    if (!gemv && !mmq && !batched && !row_gemv) return false;
    auto& arena = ctx.scratch_arena();
    auto mark = arena.mark();
    void* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    cuda_ops::quantize_x_q8_1(x, res_b, norm_w, res_out, q8, M, K, eps, ctx.stream());
    bool launched = true, used_mma = false;
    if (gemv) {
#ifdef FUSIONRT_HAS_NVRTC
        if (!jit || !jit->function || jit->spec.op != cuda_jit::DecodeOp::gemv ||
            !try_decode_jit(ctx, jit, {q8, w.ptr(), y}, observed))
#endif
            gemv(q8, w.ptr(), y, N, K, ctx.stream(), ctx.preferred_gemv_geometry());
    }
    else if (mmq) cuda_ops::mmq_tuned_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), ctx.cost_hardware(),
                                          verify ? nullptr : &arena);
    else if (batched) {
        if (w.dtype == DType::Q5_KA)
            cuda_ops::gemv_batched_q5_ka_q8_1(q8, w.ptr(), y, M, N, K, ctx.stream(), ctx.preferred_gemv_geometry());
        else launched = cuda_ops::gemv_batched_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(),
                                                    {ctx.preferred_gemv_geometry().warps, 1}, false, used_mma);
    } else {
        dispatch_q8_1_decode_rows(ctx, q8, w, y, M, N, K, observed);
        arena.reset(mark);
        return true;
    }
    if (launched && observed) {
        observed->batched = batched;
        CudaLinearObservation::record(observed, mmq || used_mma ? CudaLinearExecution::Int8Tensor : CudaLinearExecution::Dp4a);
    }
    arena.reset(mark);
    return launched;
}

static bool try_cublas_prefill(CudaContext& ctx, const float* x, const float* norm_w, const Tensor& w,
                               float* y, int M, int N, int K, float eps, CudaLinearObservation* observed) {
    if (M < 4 || ctx.cublas() == nullptr || w.dtype == DType::F32 || w.dtype == DType::Q2_K || prefill_mmq(w.dtype)) return false;
    if (M < 16 && w.dtype != DType::F16 && w.dtype != DType::BF16 && w.dtype != DType::Q4_1) return false;
    size_t x_bytes = static_cast<size_t>(M) * K * sizeof(uint16_t);
    size_t w_bytes = (w.dtype == DType::F16) ? 0 : (static_cast<size_t>(N) * K * sizeof(uint16_t));
    size_t need = x_bytes + w_bytes + 4096;
    if (ctx.scratch_arena().used() + need > ctx.scratch_arena().capacity()) return false;

    CudaLinearObservation::record(observed, CudaLinearExecution::CublasFp16);
    auto mark = ctx.scratch_arena().mark();
    Tensor x_f16 = ctx.scratch_arena().alloc_tensor({M, K}, DType::F16, "cb_x16");
    auto& pa = prof_acc();
    if (pa.enabled) {
        pa.x16_ms += time_cuda_fn(ctx.stream(), [&]() {
            cuda_ops::rmsnorm_or_copy_to_f16(x, norm_w, x_f16.ptr<uint16_t>(), M, K, eps, ctx.stream());
        });
    } else {
        cuda_ops::rmsnorm_or_copy_to_f16(x, norm_w, x_f16.ptr<uint16_t>(), M, K, eps, ctx.stream());
    }
    const uint16_t* w_f16_ptr = nullptr;
    if (w.dtype == DType::F16) {
        w_f16_ptr = w.ptr<uint16_t>();
    } else {
        Tensor w_f16 = ctx.scratch_arena().alloc_tensor({N, K}, DType::F16, "cb_w16");
        if (pa.enabled) {
            pa.w16_ms += time_cuda_fn(ctx.stream(), [&]() {
                cuda_ops::dequantize_to_f16(w.ptr(), w.dtype, w_f16.ptr<uint16_t>(), N, K, ctx.stream());
            });
        } else {
            cuda_ops::dequantize_to_f16(w.ptr(), w.dtype, w_f16.ptr<uint16_t>(), N, K, ctx.stream());
        }
        w_f16_ptr = w_f16.ptr<uint16_t>();
    }
    if (pa.enabled) {
        pa.calls_cublas++;
        pa.cublas_ms += time_cuda_fn(ctx.stream(), [&]() {
            cuda_ops::cublas_linear_f16_f32(ctx.cublas(), x_f16.ptr<uint16_t>(), w_f16_ptr, y, M, N, K);
        });
    } else {
        cuda_ops::cublas_linear_f16_f32(ctx.cublas(), x_f16.ptr<uint16_t>(), w_f16_ptr, y, M, N, K);
    }
    ctx.scratch_arena().reset(mark);
    return true;
}

bool try_dense_ple_prefill(CudaContext& ctx, const float* x, const Tensor& w, float* y, int M, int N, int K,
                           CudaLinearObservation* observed, Bf16PairGate gate) {
    const auto handle = ctx.cublas();
    if (M < 32 || !handle) return false;
    if (w.dtype == DType::BF16) {
        auto& arena = ctx.scratch_arena();
        if (K <= 0 || K % 8 || K > INT_MAX / 2) return false;
        const int pair_k = 2 * K;
        const size_t input_count = static_cast<size_t>(M) * pair_k;
        const size_t weight_count = static_cast<size_t>(N) * pair_k;
        const size_t aligned = detail::checked_align_up(arena.used(), size_t{256});
        if (aligned > arena.capacity() || input_count + weight_count > (arena.capacity() - aligned) / sizeof(uint16_t))
            return false;
        auto rewind = arena.scoped_rewind();
        auto* input = static_cast<uint16_t*>(arena.alloc((input_count + weight_count) * sizeof(uint16_t)));
        auto* weights = input + input_count;
        // [x_hi, x_residual] times [w, w]^T uses one FP32 accumulation,
        // without rounding a full-precision activation to a single BF16.
        if (gate.input) {
            cuda_ops::pack_gated_bf16_gemm_pair(x, w.ptr<uint16_t>(), input, weights, M, N, K,
                                                gate.input, gate.stride, gate.offset, ctx.stream());
        } else {
            cuda_ops::pack_bf16_gemm_pair(x, w.ptr<uint16_t>(), input, weights, M, N, K, ctx.stream());
        }
        const float one = 1.f, zero = 0.f;
        const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, pair_k, &one,
            weights, CUDA_R_16BF, pair_k, input, CUDA_R_16BF, pair_k, &zero,
            y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) return false;
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS BF16 PLE GEMM failed with status " + std::to_string(static_cast<int>(status)));
        CudaLinearObservation::record(observed, CudaLinearExecution::CublasBf16);
        return true;
    }
    if (w.dtype != DType::F32 || gate.input) return false;
    const float one = 1.f, zero = 0.f;
    auto status = CUBLAS_STATUS_NOT_SUPPORTED;
#if CUBLAS_VER_MAJOR >= 13
    // The PLE weights and activations retain their FP32 precision.
    status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one,
                          w.ptr<float>(), CUDA_R_32F, K, x, CUDA_R_32F, K, &zero, y, CUDA_R_32F, N,
                          CUBLAS_COMPUTE_32F_EMULATED_16BFX9, CUBLAS_GEMM_DEFAULT);
#endif
    const bool emulated = status == CUBLAS_STATUS_SUCCESS;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)
        status = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, w.ptr<float>(), K, x, K, &zero, y, N);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS PLE GEMM failed with status " + std::to_string(static_cast<int>(status)));
    CudaLinearObservation::record(observed, emulated ? CudaLinearExecution::CublasBf16x9 : CudaLinearExecution::CublasSgemm);
    return true;
}

int cuda_mmq_prefill_min_rows(const CudaContext& ctx) {
    return std::max(16, ctx.mmq_crossover_m());
}

bool use_codec_mmq(const CudaContext& ctx, int rows, bool allow_prefill) {
    return allow_prefill && rows >= cuda_mmq_prefill_min_rows(ctx);
}

bool use_hadamard_q8_1(const CudaContext& ctx, const Tensor& w, int rows, bool use_fused, bool verify) {
    return w.hadamard_block && use_fused && !verify &&
           (use_codec_mmq(ctx, rows, true) || (rows == 1 && has_weight_codec_int8(w.dtype)));
}

static bool try_fp4_verify_tc_linear(CudaContext& ctx, const float* x, const float* norm, const Tensor& w,
                                     float* y, int M, int N, int K, float eps, bool use_fused,
                                     CudaLinearObservation* observed, const float* residual = nullptr,
                                     float* residual_out = nullptr) {
    if (!use_fused || w.hadamard_block || M < 2 || M > 8 || N <= 0 || K <= 0) return false;
    const bool nvfp4 = w.dtype == DType::NVFP4 || w.dtype == DType::NVFP4_SCALED;
    const bool mxfp4 = w.dtype == DType::MXFP4;
    if (!nvfp4 && !mxfp4) return false;
    const size_t min_bytes = nvfp4 ? size_t{1u << 15} : size_t{1u << 20};
    if (static_cast<size_t>(N) * row_nbytes(w.dtype, K) < min_bytes) return false;
    auto& arena = ctx.scratch_arena();
    if (nvfp4 && cuda_ops::try_nvfp4_verify_tc_f32(x, residual, norm, residual_out, w.ptr(), w.dtype, y,
                                                   M, N, K, eps, arena, ctx.stream())) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Mxfp4Tensor);
        if (observed) observed->batched = true;
        return true;
    }
    // Keep MXFP4 M=2..4 on paired DP4A (bandwidth-bound and tested against packed_gemv);
    // switch M=5..8 to SM120 FP4 Tensor Cores to bypass the Outputs=1 DP4A cliff.
    if (mxfp4 && M >= 5 && cuda_ops::mxfp4_native_enabled() &&
        cuda_ops::try_mxfp4_verify_tc_f32(x, residual, norm, residual_out, w.ptr(), w.mxfp4_panel, y,
                                          M, N, K, eps, arena, ctx.stream())) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Mxfp4Tensor);
        if (observed) observed->batched = true;
        return true;
    }
    return false;
}

static bool try_packed_q8_1_linear(CudaContext& ctx, const float* x, const float* norm, const Tensor& w,
                                    float* y, int M, int N, int K, float eps, bool use_fused, bool verify,
                                    CudaLinearObservation* observed, const float* residual = nullptr,
                                    float* residual_out = nullptr) {
    if (!use_fused || w.hadamard_block || N <= 0) return false;
    const auto geom = select_packed_q8_1_geometry(ctx, w.dtype, M, K, true);
    if (!geom) return false;
    // The separate activation pack pays for itself on large cold projections,
    // and on sub-1MiB NVFP4 projections where generic F32 codebook decode is slow.
    const size_t min_bytes = (w.dtype == DType::NVFP4 || w.dtype == DType::NVFP4_SCALED)
        ? size_t{1u << 15} : size_t{1u << 20};
    if (static_cast<size_t>(N) * row_nbytes(w.dtype, K) < min_bytes) return false;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    auto* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    const auto quantize = verify ? cuda_ops::quantize_decode_rows_q8_1 : cuda_ops::quantize_x_q8_1;
    quantize(x, residual, norm, residual_out, q8, M, K, eps, ctx.stream());
    const bool launched = cuda_ops::packed_gemv_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), *geom, verify);
    if (launched) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
        if (observed) observed->batched = M > 1;
    }
    arena.reset(mark);
    return launched;
}

static void codec_linear(CudaContext& ctx, const float* x, const float* norm, const Tensor& w,
                         float* y, int M, int N, int K, float eps, bool use_fused, bool verify,
                         CudaLinearObservation* observed, bool allow_codebook_mmq = true) {
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    if (use_fused && !verify && M == 1 && w.dtype == DType::PTQ1_0 && w.hadamard_block &&
        ctx.info().sm_major >= 8 && K % 128 == 0) {
        auto* packed = arena.alloc(cuda_ops::ptq_decode_activation_bytes(K));
        cuda_ops::hadamard_pack_ptq_decode(x, norm, w.hadamard_signs, packed, K, w.hadamard_block, eps,
                                           w.hadamard_head_dim, w.hadamard_key_heads, ctx.stream());
        cuda_ops::ptq_gemv_soa(packed, w.ptr(), y, N, K, ctx.stream());
        if (observed) observed->fused_rotation = true;
        CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
        arena.reset(mark);
        return;
    }
    if (use_fused && w.dtype == DType::PTQ1_0 && w.hadamard_block && M >= 2 && M <= 8) {
        constexpr auto layout = Q8Layout::TokenPlanar;
        const Q8ActivationSpec spec{layout, Q8ScaleEncoding::F16RoundedF32, Q8Rounding::NearestEven, 32};
        auto* packed = static_cast<int32_t*>(arena.alloc(cuda_ops::codec_verify_scratch_bytes(M, K)));
        cuda_ops::hadamard_pack_decode_q8(x, norm, w.hadamard_signs, packed, M, K, w.hadamard_block, eps,
                                         w.hadamard_head_dim, w.hadamard_key_heads, spec, ctx.stream());
        if (ctx.info().sm_major >= 8)
            cuda_ops::ptq_gemv_planar_q8(packed, w.ptr(), y, M, N, K, ctx.stream(), {M >= 5 ? 2 : 4, 2});
        else
            cuda_ops::ptq_gemv_packed_decode_q8(packed, w.ptr(), y, M, N, K, ctx.stream());
        if (observed) {
            observed->fused_rotation = true;
            observed->batched = true;
            CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
        }
        arena.reset(mark);
        return;
    }
    const bool allow_prefill = use_fused && !verify;
    const bool codec_int8 = has_weight_codec_int8(w.dtype);
    const bool can_mmq = supports_codec_mmq_prefill(w.dtype) && (allow_codebook_mmq || codec_int8);
    const bool mmq = can_mmq && use_codec_mmq(ctx, M, allow_prefill);
    if (mmq && !w.hadamard_block &&
        (w.dtype == DType::NVFP4 || w.dtype == DType::NVFP4_SCALED) &&
        cuda_ops::nvfp4_native_supported() &&
        cuda_ops::try_nvfp4_native_f32(x, norm, w.ptr(), w.dtype, y, M, N, K, eps, arena, ctx.stream())) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Mxfp4Tensor);
        arena.reset(mark);
        return;
    }
    const bool fused_rotation = can_mmq &&
        use_hadamard_q8_1(ctx, w, M, use_fused, verify);
    if (observed) observed->fused_rotation = fused_rotation;
    if (mmq && fused_rotation && w.dtype == DType::PTQ1_0 && K % 128 == 0 &&
        w.hadamard_block >= 64 && w.hadamard_block <= 1024) {
        auto* packed = static_cast<cuda_ops::BlockQ8MmqD4*>(arena.alloc(
            static_cast<size_t>(M) * (K / 128) * sizeof(cuda_ops::BlockQ8MmqD4)));
        const bool bulk_copy = ctx.info().sm_major >= 9 && M % 128 == 0;
        cuda_ops::hadamard_pack_mmq_q8(x, norm, w.hadamard_signs, packed, M, K, w.hadamard_block, eps,
                                      w.hadamard_head_dim, w.hadamard_key_heads, ctx.stream(), bulk_copy);
        if (bulk_copy)
            cuda_ops::ptq_mmq_d4_k_major(packed, w.ptr(), y, M, N, K, ctx.stream(), ctx.cost_hardware(), &arena);
        else
            cuda_ops::codec_mmq_q8_1(packed, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), ctx.cost_hardware(), Q8Layout::MmqD4);
        CudaLinearObservation::record(observed, CudaLinearExecution::Int8Tensor);
        arena.reset(mark);
        return;
    }
    if (w.hadamard_block && !fused_rotation) {
        auto rotated = cuda_scratch(ctx, {M, K});
        if (norm) {
            cuda_ops::fused_rmsnorm_hadamard_f32(x, norm, w.hadamard_signs, rotated.ptr<float>(),
                                                 M, K, w.hadamard_block, eps, ctx.stream());
            norm = nullptr;
        } else {
            cuda_ops::blockwise_hadamard_f32(x, w.hadamard_signs, rotated.ptr<float>(),
                                             M, K, w.hadamard_block, ctx.stream(), false,
                                             w.hadamard_head_dim, w.hadamard_key_heads);
        }
        x = rotated.ptr<float>();
    }
    if (mmq || codec_int8) {
        const size_t bytes = mmq ? 0 : cuda_ops::codec_verify_scratch_bytes(M, K);
        const auto* quantize_rows = bytes && !norm ? x : nullptr;
        void* q8 = nullptr;
        if (!quantize_rows) {
            q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
            if (!fused_rotation) {
                cuda_ops::quantize_x_q8_1(x, nullptr, norm, nullptr, q8, M, K, eps, ctx.stream());
            } else if (norm) {
                cuda_ops::fused_rmsnorm_hadamard_q8_1(x, norm, w.hadamard_signs, q8, M, K,
                                                       w.hadamard_block, eps, ctx.stream());
            } else {
                cuda_ops::blockwise_hadamard_q8_1(x, w.hadamard_signs, q8, M, K, w.hadamard_block, ctx.stream(),
                                                   false, w.hadamard_head_dim, w.hadamard_key_heads);
            }
        }
        if (mmq) {
            if (w.dtype == DType::MXFP4 && cuda_ops::mxfp4_native_enabled() &&
                cuda_ops::try_mxfp4_native_q8_1(q8, w.ptr(), y, M, N, K, arena, ctx.stream(), w.mxfp4_panel)) {
                CudaLinearObservation::record(observed, CudaLinearExecution::Mxfp4Tensor);
            } else {
                CudaLinearObservation::record(observed, CudaLinearExecution::Int8Tensor);
                cuda_ops::codec_mmq_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), ctx.cost_hardware());
            }
        } else {
            auto* scratch = bytes ? static_cast<int*>(arena.alloc(bytes)) : nullptr;
            CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
            cuda_ops::codec_gemv_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), scratch, quantize_rows,
                                      use_fused && ctx.info().sm_major >= 8);
        }
        arena.reset(mark);
        return;
    }
    const size_t row_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
    const size_t x_bytes = row_bytes * M;
    const size_t available = arena.capacity() - arena.used();
    // For short prompts, rereading packed weights costs less traffic than
    // writing and rereading the expanded FP16 tile.
    const size_t packed_row = row_nbytes(w.dtype, K);
    const int traffic_crossover = 1 + static_cast<int>((2 * row_bytes + packed_row - 1) / packed_row);
    const int crossover = std::max(traffic_crossover, ctx.mmq_crossover_m());
    if (allow_prefill && M >= crossover && ctx.cublas() &&
        available >= x_bytes + row_bytes + 512) {
        const int tile = static_cast<int>(std::min({size_t{128}, static_cast<size_t>(N),
                                                   (available - x_bytes - 512) / row_bytes}));
        CudaLinearObservation::record(observed, CudaLinearExecution::CublasFp16);
        auto* x16 = static_cast<uint16_t*>(arena.alloc(x_bytes));
        auto* w16 = static_cast<uint16_t*>(arena.alloc(row_bytes * tile));
        cuda_ops::rmsnorm_or_copy_to_f16(x, norm, x16, M, K, eps, ctx.stream());
        for (int first = 0; first < N; first += tile) {
            const int count = std::min(tile, N - first);
            cuda_ops::codec_dequant_tile_f16(w.ptr(), w.dtype, w16, first, count, K, ctx.stream(), w.codec_tile_scale);
            cuda_ops::cublas_linear_f16_f32(ctx.cublas(), x16, w16, y + first, M, count, K, N, w.codec_tile_scale);
        }
    } else {
        if (norm) {
            auto* normalized = static_cast<float*>(arena.alloc(static_cast<size_t>(M) * K * sizeof(float)));
            cuda_ops::rmsnorm_f32(x, norm, normalized, M, K, eps, ctx.stream());
            x = normalized;
        }
        CudaLinearObservation::record(observed, CudaLinearExecution::Fp32Simt);
        cuda_ops::codec_gemv_f32(x, w.ptr(), w.dtype, y, M, N, K, ctx.stream());
    }
    arena.reset(mark);
}

void dispatch_linear(CudaContext& ctx, const float* x, const Tensor& w, float* y, int M, int N, int K,
                     bool use_fused, bool verify, CudaLinearObservation* observed, bool independent_decode,
                     const cuda_jit::DecodeKernel* jit) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, x, nullptr, nullptr, nullptr, w, y, M, N, K, 0.0f, observed)) return;
        for (int row = 0; row < M; ++row)
            dispatch_linear(ctx, x + static_cast<size_t>(row) * K, w, y + static_cast<size_t>(row) * N,
                            1, N, K, use_fused, verify, observed);
        return;
    }
    if (try_fp4_verify_tc_linear(ctx, x, nullptr, w, y, M, N, K, 0.0f, use_fused, observed) ||
        try_packed_q8_1_linear(ctx, x, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed)) return;
    if (is_weight_codec_dtype(w.dtype) || (w.dtype == DType::Q2_K && use_codec_mmq(ctx, M, use_fused && !verify))) {
        codec_linear(ctx, x, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed);
        return;
    }
    if (try_q8_1_linear(ctx, x, nullptr, nullptr, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed, jit) ||
        (use_fused && !verify && try_cublas_prefill(ctx, x, nullptr, w, y, M, N, K, 0.0f, observed))) {
        return;
    }
    if (w.dtype == DType::F32) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Fp32Simt);
        cuda_ops::linear_f32(x, w.ptr<float>(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::F16) {
        CudaLinearObservation::record(observed, M >= 16 && K % 32 == 0 ? CudaLinearExecution::Fp16Tensor : CudaLinearExecution::Fp32Simt);
        cuda_ops::linear_w_f16_f32(x, w.ptr<uint16_t>(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::BF16) {
        CudaLinearObservation::record(observed, M >= 16 && K % 32 == 0 ? CudaLinearExecution::Bf16Tensor : CudaLinearExecution::Fp32Simt);
        cuda_ops::linear_w_bf16_f32(x, w.ptr<uint16_t>(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q8_0) {
        if (use_fused) {
            cuda_ops::fused_gemv_q8_0(x, w.ptr(), y, M, N, K, ctx.stream());
        } else {
            Tensor scratch_w = cuda_scratch(ctx, {N, K});
            cuda_ops::linear_q8_0_unfused(x, w.ptr(), y, M, N, K, scratch_w.ptr(), ctx.stream());
        }
    } else if (w.dtype == DType::Q4_0) {
        if (use_fused) {
            cuda_ops::fused_gemv_q4_0(x, w.ptr(), y, M, N, K, ctx.stream());
        } else {
            Tensor scratch_w = cuda_scratch(ctx, {N, K});
            cuda_ops::linear_q4_0_unfused(x, w.ptr(), y, M, N, K, scratch_w.ptr(), ctx.stream());
        }
    } else if (w.dtype == DType::Q4_1) {
        cuda_ops::fused_gemv_q4_1(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q2_K) {
        cuda_ops::linear_q2_k_f32(x, w.ptr(), y, M, N, K, ctx.stream(), use_fused && !verify);
    } else if (w.dtype == DType::Q4_KA || w.dtype == DType::Q6_A) {
        cuda_ops::linear_repacked_k_f32(x, w.ptr(), w.dtype, y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q4_K) {
        cuda_ops::fused_gemv_q4_k(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q5_KA) {
        CudaLinearObservation::record(observed, CudaLinearExecution::Fp32Simt);
        cuda_ops::linear_q5_ka_f32(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q5_K) {
        cuda_ops::fused_gemv_q5_k(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q6_K) {
        cuda_ops::fused_gemv_q6_k(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q4_A) {
        cuda_ops::fused_gemv_q4_a(x, w.ptr(), y, M, N, K, ctx.stream());
    } else if (w.dtype == DType::Q8_A) {
        cuda_ops::fused_gemv_q8_a(x, w.ptr(), y, M, N, K, ctx.stream());
    } else {
        throw std::runtime_error("Unsupported linear weight dtype");
    }
}

void dispatch_rmsnorm_linear(CudaContext& ctx, const float* x, const Tensor& norm_w, const Tensor& w,
                             float* y, int M, int N, int K, float eps, bool use_fused, bool verify,
                             CudaLinearObservation* observed, bool independent_decode, const cuda_jit::DecodeKernel* jit) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, x, nullptr, norm_w.ptr<float>(), nullptr, w, y, M, N, K, eps, observed)) return;
        for (int row = 0; row < M; ++row)
            dispatch_rmsnorm_linear(ctx, x + static_cast<size_t>(row) * K, norm_w, w,
                                    y + static_cast<size_t>(row) * N, 1, N, K, eps, use_fused, verify, observed);
        return;
    }
    if (try_fp4_verify_tc_linear(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, observed) ||
        try_packed_q8_1_linear(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, verify, observed)) return;
    if (is_weight_codec_dtype(w.dtype) || (w.dtype == DType::Q2_K && use_codec_mmq(ctx, M, use_fused && !verify))) {
        codec_linear(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, verify, observed);
        return;
    }
    if (try_q8_1_linear(ctx, x, nullptr, norm_w.ptr<float>(), nullptr, w, y, M, N, K, eps, use_fused, verify, observed, jit) ||
        (use_fused && !verify && try_cublas_prefill(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, observed))) {
        return;
    }
    if (use_fused) {
        if (w.dtype == DType::F32) {
            CudaLinearObservation::record(observed, CudaLinearExecution::Fp32Simt);
            cuda_ops::fused_rmsnorm_linear_f32(x, norm_w.ptr<float>(), w.ptr<float>(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::F16) {
            CudaLinearObservation::record(observed, M >= 16 && K % 32 == 0 ? CudaLinearExecution::Fp16Tensor : CudaLinearExecution::Fp32Simt);
            cuda_ops::fused_rmsnorm_linear_f16(x, norm_w.ptr<float>(), w.ptr<uint16_t>(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::BF16) {
            CudaLinearObservation::record(observed, M >= 16 && K % 32 == 0 ? CudaLinearExecution::Bf16Tensor : CudaLinearExecution::Fp32Simt);
            cuda_ops::fused_rmsnorm_linear_bf16(x, norm_w.ptr<float>(), w.ptr<uint16_t>(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q8_0) {
            cuda_ops::fused_rmsnorm_linear_q8_0(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q4_0) {
            cuda_ops::fused_rmsnorm_linear_q4_0(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q4_1) {
            cuda_ops::fused_rmsnorm_linear_q4_1(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q4_K) {
            cuda_ops::fused_rmsnorm_linear_q4_k(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q6_K) {
            cuda_ops::fused_rmsnorm_linear_q6_k(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q4_A) {
            cuda_ops::fused_rmsnorm_linear_q4_a(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        } else if (w.dtype == DType::Q8_A) {
            cuda_ops::fused_rmsnorm_linear_q8_a(x, norm_w.ptr<float>(), w.ptr(), y, M, N, K, eps, ctx.stream());
            return;
        }
    }
    Tensor x_norm = cuda_scratch(ctx, {M, K});
    cuda_ops::rmsnorm_f32(x, norm_w.ptr<float>(), x_norm.ptr<float>(), M, K, eps, ctx.stream());
    dispatch_linear(ctx, x_norm.ptr<float>(), w, y, M, N, K, use_fused, verify, observed);
}

void dispatch_add_rmsnorm_linear(CudaContext& ctx, const float* a, const float* b,
                                 const Tensor& norm_w, const Tensor& w,
                                 float* res_out, float* y, int M, int N, int K, float eps, bool use_fused,
                                 bool verify, CudaLinearObservation* observed, bool independent_decode,
                                 const cuda_jit::DecodeKernel* jit) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, a, b, norm_w.ptr<float>(), res_out, w, y, M, N, K, eps, observed)) return;
        for (int row = 0; row < M; ++row) {
            const auto offset = static_cast<size_t>(row) * K;
            dispatch_add_rmsnorm_linear(ctx, a + offset, b + offset, norm_w, w, res_out ? res_out + offset : nullptr,
                y + static_cast<size_t>(row) * N, 1, N, K, eps, use_fused, verify, observed);
        }
        return;
    }
    // A streamed layer starts after a standalone residual add. Use the same
    // RMSNorm reduction inside the native FP4 pack on either side of that cut.
    // Materializing normalized F32 here can change FP4 rounding downstream.
    if ((w.dtype == DType::NVFP4 || w.dtype == DType::NVFP4_SCALED) &&
        use_codec_mmq(ctx, M, use_fused && !verify) && !w.hadamard_block && cuda_ops::nvfp4_native_supported()) {
        auto rewind = ctx.scratch_arena().scoped_rewind();
        float* sum = res_out ? res_out : cuda_scratch(ctx, {M, K}).ptr<float>();
        cuda_ops::add_residual_f32(a, b, sum, M * K, ctx.stream());
        dispatch_rmsnorm_linear(ctx, sum, norm_w, w, y, M, N, K, eps, use_fused, verify, observed);
        return;
    }
    if (use_fused && !verify && M == 1 && w.dtype == DType::PTQ1_0 &&
        w.hadamard_block == 1024 && ctx.info().sm_major >= 8) {
        auto& arena = ctx.scratch_arena();
        const auto mark = arena.scoped_rewind();
        auto* packed = arena.alloc(cuda_ops::ptq_decode_activation_bytes(K));
        if (cuda_ops::try_add_rmsnorm_pack_ptq_decode(a, b, norm_w.ptr<float>(), res_out, w.hadamard_signs,
                packed, K, w.hadamard_block, eps, w.hadamard_head_dim, w.hadamard_key_heads, ctx.stream())) {
            cuda_ops::ptq_gemv_soa(packed, w.ptr(), y, N, K, ctx.stream());
            if (observed) observed->fused_rotation = true;
            CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
            return;
        }
    }
    if (try_q8_1_linear(ctx, a, b, norm_w.ptr<float>(), res_out, w, y, M, N, K, eps, use_fused, verify, observed, jit) ||
        try_fp4_verify_tc_linear(ctx, a, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, observed, b, res_out) ||
        try_packed_q8_1_linear(ctx, a, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, verify, observed, b, res_out)) return;
    Tensor x_norm = cuda_scratch(ctx, {M, K});
    cuda_ops::add_rmsnorm_f32(a, b, norm_w.ptr<float>(), res_out, x_norm.ptr<float>(), M, K, eps, ctx.stream());
    dispatch_linear(ctx, x_norm.ptr<float>(), w, y, M, N, K, use_fused, verify, observed);
}

namespace model_io {
void vision_linear_cuda(CudaContext& ctx, const Tensor& input, const Tensor& weight, Tensor& output, int rows) {
    const int N = static_cast<int>(weight.shape[0]), K = static_cast<int>(weight.shape[1]);
    if (is_weight_codec_dtype(weight.dtype)) {
        // Keep the vision projection's existing activation precision for codebook weights.
        codec_linear(ctx, input.ptr<float>(), nullptr, weight, output.ptr<float>(), rows, N, K, 0.f,
                     true, false, nullptr, false);
    } else {
        dispatch_linear(ctx, input.ptr<float>(), weight, output.ptr<float>(), rows, N, K, true);
    }
}

}  // namespace model_io

namespace {

bool supports_grouped_moe(const Tensor& w) {
    return !w.hadamard_block && supports_cuda_mmq_prefill(w.dtype);
}

}  // namespace

namespace moe_detail {

void route_moe(CudaContext& ctx, const CudaSparseMoELayer& layer, const Tensor& input, Tensor& logits,
               Tensor& indices, Tensor& weights, int rows, float coreset_top_p) {
    const auto stream = ctx.stream();
    const auto& cfg = layer.cfg;
    const int E = cfg.num_experts, K = cfg.top_k;
    if (qwen4_prefill::short_rows(rows)) {
        // Short prompt rows use the same tensor router as wider prefill batches.
        constexpr int padded_rows = 16;
        const int H = cfg.hidden_size;
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto pin = cuda_scratch(ctx, {padded_rows, H});
        auto plog = cuda_scratch(ctx, {padded_rows, E});
        auto pidx = cuda_scratch(ctx, {padded_rows, K}, DType::I32);
        auto pw = cuda_scratch(ctx, {padded_rows, K});
        const size_t row_bytes = static_cast<size_t>(H)*sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pin.ptr(), input.ptr(), rows*row_bytes, cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(pin.ptr<float>() + rows*H, 0, (padded_rows-rows)*row_bytes, stream));
        route_moe(ctx, layer, pin, plog, pidx, pw, padded_rows, coreset_top_p);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.ptr(), plog.ptr(), logits.nbytes(), cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(indices.ptr(), pidx.ptr(), indices.nbytes(), cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(weights.ptr(), pw.ptr(), weights.nbytes(), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    auto* ids = indices.ptr<int32_t>();
    auto* probs = weights.ptr<float>();
    if (coreset_top_p == 0.0f && !layer.router_logit_bias.data && cfg.expert_groups_used >= cfg.expert_groups &&
        cuda_ops::try_fast_moe_router_f32(
            input.ptr<float>(), layer.router_w.ptr(), layer.router_w.dtype,
            logits.ptr<float>(), ids, probs, rows, E, cfg.hidden_size, K,
            cfg.norm_topk_prob, layer.router_bias.ptr<float>(), cfg.sigmoid_router,
            cfg.expert_weights_scale, layer.down_scale.ptr<float>(), stream)) {
        return;
    }
    if (layer.router_w.dtype == DType::BF16) {
        cuda_ops::linear_w_bf16_f32(input.ptr<float>(), layer.router_w.ptr<uint16_t>(), logits.ptr<float>(),
                                    rows, E, cfg.hidden_size, stream);
    } else {
        cuda_ops::linear_f32(input.ptr<float>(), layer.router_w.ptr<float>(), logits.ptr<float>(),
                             rows, E, cfg.hidden_size, stream);
    }
    if (layer.router_logit_bias.data) {
        cuda_ops::add_bias_f32(logits.ptr<float>(), layer.router_logit_bias.ptr<float>(), rows, E, E, stream);
    }
    if (coreset_top_p > 0.0f) {
        cuda_ops::moe_topk_router_f32(logits.ptr<float>(), ids, probs, E, K, false, stream,
                                     nullptr, false, 1.0f, 1, 1, rows);
        cuda_ops::moe_coreset_mask_f32(logits.ptr<float>(), ids, probs, rows, E, K, coreset_top_p, stream);
    }
    cuda_ops::moe_topk_router_f32(logits.ptr<float>(), ids, probs,
        E, K, cfg.norm_topk_prob, stream, layer.router_bias.ptr<float>(), cfg.sigmoid_router,
        cfg.expert_weights_scale, cfg.expert_groups, cfg.expert_groups_used, rows);
    if (layer.down_scale.data)
        cuda_ops::scale_moe_routes_f32(probs, ids, layer.down_scale.ptr<float>(), rows * K, stream);
    if (coreset_top_p > 0.0f)
        cuda_ops::moe_skip_zero_routes(ids, probs, rows * K, stream);
}

void route_moe_pinned(CudaContext& ctx, const CudaSparseMoELayer& layer, const Tensor& input,
                      Tensor& logits, const int32_t* pinned_ids, Tensor& indices, Tensor& weights,
                      int rows) {
    const auto stream = ctx.stream();
    const auto& cfg = layer.cfg;
    const int E = cfg.num_experts, K = cfg.top_k;
    if (qwen4_prefill::short_rows(rows)) {
        constexpr int padded_rows = 16;
        const int H = cfg.hidden_size;
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto pin = cuda_scratch(ctx, {padded_rows, H});
        auto plog = cuda_scratch(ctx, {padded_rows, E});
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pin.ptr(), input.ptr(), rows * row_bytes,
                                            cudaMemcpyDeviceToDevice, stream));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(pin.ptr<float>() + rows * H, 0,
                                            (padded_rows - rows) * row_bytes, stream));
        if (layer.router_w.dtype == DType::BF16) {
            cuda_ops::linear_w_bf16_f32(pin.ptr<float>(), layer.router_w.ptr<uint16_t>(),
                                        plog.ptr<float>(), padded_rows, E, H, stream);
        } else {
            cuda_ops::linear_f32(pin.ptr<float>(), layer.router_w.ptr<float>(),
                                 plog.ptr<float>(), padded_rows, E, H, stream);
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.ptr(), plog.ptr(), logits.nbytes(),
                                            cudaMemcpyDeviceToDevice, stream));
    } else if (layer.router_w.dtype == DType::BF16) {
        cuda_ops::linear_w_bf16_f32(input.ptr<float>(), layer.router_w.ptr<uint16_t>(),
                                    logits.ptr<float>(), rows, E, cfg.hidden_size, stream);
    } else {
        cuda_ops::linear_f32(input.ptr<float>(), layer.router_w.ptr<float>(),
                             logits.ptr<float>(), rows, E, cfg.hidden_size, stream);
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(indices.ptr<int32_t>(), pinned_ids,
                                        static_cast<size_t>(rows) * K * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream));
    cuda_ops::moe_pinned_route_weights_f32(
        logits.ptr<float>(), indices.ptr<int32_t>(), weights.ptr<float>(),
        rows, E, K, cfg.norm_topk_prob, cfg.sigmoid_router,
        layer.router_logit_bias.ptr<float>(), cfg.expert_weights_scale,
        layer.down_scale.ptr<float>(), stream);
}

void run_shared_expert(CudaContext& ctx, const CudaSparseMoELayer& layer, const Tensor& input,
                       Tensor& output, int rows, bool use_fused, bool accumulate, const Tensor* staging) {
    auto scratch = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int H = layer.cfg.hidden_size, width = layer.cfg.shared_intermediate_size;
    if (qwen4_prefill::short_rows(rows) && !staging) {
        constexpr int padded_rows = 16;
        const auto pin = cuda_scratch(ctx, {padded_rows, H});
        auto pout = cuda_scratch(ctx, {padded_rows, H});
        const size_t bytes = static_cast<size_t>(rows) * H * sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(pin.ptr(), 0, pin.nbytes(), stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pin.ptr(), input.ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
        if (accumulate) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(pout.ptr(), 0, pout.nbytes(), stream));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pout.ptr(), output.ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
        }
        run_shared_expert(ctx, layer, pin, pout, padded_rows, use_fused, accumulate, nullptr);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(output.ptr(), pout.ptr(), bytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const size_t gate_bytes = static_cast<size_t>(rows) * 2 * width * sizeof(float);
    Tensor sh_gu = staging && staging->data && gate_bytes <= staging->nbytes()
        ? Tensor::make_contiguous({rows, 2 * width}, DType::F32, Backend::CUDA, staging->data)
        : cuda_scratch(ctx, {rows, 2 * width});
    dispatch_linear(ctx, input.ptr<float>(), layer.shared_gate_up_w, sh_gu.ptr<float>(),
                    rows, 2 * width, H, use_fused);
    Tensor sh_act = cuda_scratch(ctx, {rows, width});
    cuda_ops::swiglu_interleaved_f32(sh_gu.ptr<float>(), sh_act.ptr<float>(), rows, width, stream);
    Tensor sh_down = accumulate ? cuda_scratch(ctx, {rows, H}) : output;
    Tensor shared_logits;
    if (layer.shared_gate_w.data) {
        shared_logits = cuda_scratch(ctx, {rows});
        // Read the input before the down projection if the epilogue is in place.
        cuda_ops::linear_f32(input.ptr<float>(), layer.shared_gate_w.ptr<float>(),
                            shared_logits.ptr<float>(), rows, 1, H, stream);
    }
    dispatch_linear(ctx, sh_act.ptr<float>(), layer.shared_down_w, sh_down.ptr<float>(),
                    rows, H, width, use_fused);
    if (shared_logits.data)
        cuda_ops::apply_row_sigmoid_gate_f32(sh_down.ptr<float>(), shared_logits.ptr<float>(), rows, H, stream);
    if (accumulate)
        cuda_ops::add_residual_f32(output.ptr<float>(), sh_down.ptr<float>(), output.ptr<float>(), rows * H, stream);
}

bool launch_shared_expert_async(CudaContext& ctx, const CudaSparseMoELayer& layer, const Tensor& input,
                                Tensor& sh_out_dst, int rows, cudaStream_t main_stream, cudaStream_t aux_stream) {
    if (!aux_stream || rows < 1 || rows > 8) return false;
    const auto& w_gu = layer.shared_gate_up_w;
    const auto& w_dn = layer.shared_down_w;
    if (!w_gu.data || !w_dn.data || w_gu.hadamard_block || w_dn.hadamard_block) return false;
    const auto gemv_gu = decode_gemv(w_gu.dtype);
    const auto gemv_dn = decode_gemv(w_dn.dtype);
    if (!gemv_gu || !gemv_dn) return false;
    const int H = layer.cfg.hidden_size, width = layer.cfg.shared_intermediate_size;
    if (H <= 0 || width <= 0 || H % 32 != 0 || width % 32 != 0) return false;
    if (rows > 1 && (H % 256 != 0 || width % 256 != 0)) return false;

    auto& arena = ctx.scratch_arena();
    const size_t q8_in_bytes = static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, H);
    const size_t q8_act_bytes = static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, width);
    const size_t gu_bytes = static_cast<size_t>(rows) * 2 * width * sizeof(float);
    const size_t act_bytes = static_cast<size_t>(rows) * width * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(rows) * H * sizeof(float);
    const size_t log_bytes = layer.shared_gate_w.data ? static_cast<size_t>(rows) * sizeof(float) : 0;
    const size_t need = q8_in_bytes + q8_act_bytes + gu_bytes + act_bytes + out_bytes + log_bytes + 4096;
    if (arena.used() + need > arena.capacity()) return false;

    void* sh_q8_in = arena.alloc(q8_in_bytes);
    void* sh_q8_act = arena.alloc(q8_act_bytes);
    auto sh_gu = cuda_scratch(ctx, {rows, 2 * width});
    auto sh_act = cuda_scratch(ctx, {rows, width});
    sh_out_dst = cuda_scratch(ctx, {rows, H});
    Tensor sh_logits;
    if (layer.shared_gate_w.data) sh_logits = cuda_scratch(ctx, {rows});

    FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_fork_event(), main_stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ctx.aux_fork_event(), 0));

    const auto geom = ctx.preferred_gemv_geometry();
    auto run_q8_gemv = [&](const void* q8, const Tensor& w, float* y, int N, int K, auto gemv_fn) {
        bool batched = false;
        if (rows > 1) {
            if (w.dtype == DType::Q5_KA) {
                cuda_ops::gemv_batched_q5_ka_q8_1(q8, w.ptr(), y, rows, N, K, aux_stream, geom);
                batched = true;
            } else {
                batched = cuda_ops::gemv_batched_q8_1(q8, w.ptr(), w.dtype, y, rows, N, K, aux_stream,
                                                      {geom.warps, 1}, false);
            }
        }
        if (!batched) {
            const auto stride = row_nbytes(DType::Q8_1, K);
            for (int r = 0; r < rows; ++r) {
                gemv_fn(static_cast<const uint8_t*>(q8) + r * stride, w.ptr(),
                        y + static_cast<size_t>(r) * N, N, K, aux_stream, geom);
            }
        }
    };

    cuda_ops::quantize_x_q8_1(input.ptr<float>(), nullptr, nullptr, nullptr, sh_q8_in, rows, H, 0.0f, aux_stream);
    run_q8_gemv(sh_q8_in, w_gu, sh_gu.ptr<float>(), 2 * width, H, gemv_gu);
    cuda_ops::swiglu_interleaved_f32(sh_gu.ptr<float>(), sh_act.ptr<float>(), rows, width, aux_stream);
    if (layer.shared_gate_w.data) {
        cuda_ops::linear_f32(input.ptr<float>(), layer.shared_gate_w.ptr<float>(),
                             sh_logits.ptr<float>(), rows, 1, H, aux_stream);
    }
    cuda_ops::quantize_x_q8_1(sh_act.ptr<float>(), nullptr, nullptr, nullptr, sh_q8_act, rows, width, 0.0f, aux_stream);
    run_q8_gemv(sh_q8_act, w_dn, sh_out_dst.ptr<float>(), H, width, gemv_dn);
    if (sh_logits.data) {
        cuda_ops::apply_row_sigmoid_gate_f32(sh_out_dst.ptr<float>(), sh_logits.ptr<float>(), rows, H, aux_stream);
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_join_event(), aux_stream));
    return true;
}

}  // namespace moe_detail

using moe_detail::launch_shared_expert_async;
using moe_detail::route_moe;
using moe_detail::route_moe_pinned;
using moe_detail::run_shared_expert;

bool CudaSparseMoELayer::try_prefill_expert_chunk(CudaContext& ctx, Tensor& activations, const Tensor& staging,
                                                 int rows, int row_tile, bool use_fused, int route_pos) const {
    const int H = cfg.hidden_size, I = cfg.intermediate_size, E = cfg.num_experts, K = cfg.top_k;
    auto* pool = global_pool.get();
    const int minimum = cuda_mmq_prefill_min_rows(ctx);
    if (!use_fused || row_tile < minimum || rows <= row_tile ||
        (rows % row_tile && rows % row_tile < minimum) || route_pos >= 0 || ctx.moe_timing ||
        !pool || !pool->shared_prefill || !pool->prefill_covers_layer(pool_layer_index) ||
        pool->prefill_restore_failed || pool->l1_slots <= 0 ||
        (cfg.gpu_resident_experts <= 0 && !pool->has_elastic_vmm()) ||
        norm_w.data || router_scale.data || gate_scale.data || up_scale.data || borrowed_gate_up_w.data ||
        moe_expert_options(*this).active() || cuda_ops::native_fp4_moe(gpu_gate_up_w.dtype) ||
        !supports_grouped_moe(gpu_gate_up_w) || !supports_grouped_moe(gpu_down_w) ||
        (gpu_up_w.data && !supports_grouped_moe(gpu_up_w)))
        return false;

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    Tensor ids = Tensor::make_contiguous({rows, K}, DType::I32, Backend::CUDA);
    Tensor weights = Tensor::make_contiguous({rows, K}, DType::F32, Backend::CUDA);
    for (auto* t : {&ids, &weights}) {
        const auto start = detail::checked_align_up(arena.used(), size_t{256});
        if (start > arena.capacity() || t->nbytes() > arena.capacity() - start) return false;
        t->data = arena.alloc(t->nbytes());
    }
    const auto chunk = cuda_ops::reserve_moe_window_chunk(arena, staging, rows, H, I, K, E, row_tile);
    if (!chunk.capacity) return false;
    // The router and shared expert still use the exact original row tiles.
    // Keep room for the largest projection's activation workspace, too.
    const int64_t width = cfg.has_shared_expert ? cfg.shared_intermediate_size : 0;
    const size_t tile_bytes = static_cast<size_t>(row_tile) * sizeof(float) *
        std::max<int64_t>(E, 3 * width + 1 + std::max<int64_t>(width, H)) + 1024;
    if (tile_bytes > arena.capacity() - arena.used()) return false;

    const auto stream = ctx.stream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    for (int row = 0; row < rows; row += row_tile) {
        const int count = std::min(row_tile, rows - row);
        auto tile_scratch = arena.scoped_rewind();
        auto logits = cuda_scratch(ctx, {count, E});
        auto tile_ids = ids.slice_dim0(row, count);
        auto tile_weights = weights.slice_dim0(row, count);
        route_moe(ctx, *this, activations.slice_dim0(row, count), logits, tile_ids, tile_weights, count, 0.0f);
    }
    const int parity = pool->shared_prefill->prepare(*this, stream);
    pool->record_prefill_routes_async(pool_layer_index, ids.ptr<int32_t>(), rows * K, stream);
    if (pool->prefetch) pool->prefetch->record_sample(pool->layers[pool_layer_index].model_moe_index,
                                                    ids.ptr<int32_t>(), rows, K, stream);
    const auto window = pool->shared_prefill->bank(*this, parity);
    cuda_ops::moe_window_chunk_gate(chunk, activations.ptr<float>(), ids.ptr<int32_t>(),
        gpu_gate_up_w, gpu_up_w, window, rows, H, I, K, E, geglu, arena, stream);
    // The routed experts only need their gated activations from here on.
    // Let the shared expert seed the final output in the original input buffer.
    if (cfg.has_shared_expert) {
        for (int row = 0; row < rows; row += row_tile) {
            const int count = std::min(row_tile, rows - row);
            auto tile = activations.slice_dim0(row, count);
            run_shared_expert(ctx, *this, tile, tile, count, use_fused, false, &staging);
        }
    }
    cuda_ops::moe_window_chunk_down(chunk, ids.ptr<int32_t>(), weights.ptr<float>(), gpu_down_w, window,
        activations.ptr<float>(), rows, H, K, E, cfg.has_shared_expert, arena, stream);
    pool->shared_prefill->retire(*this, parity, stream);
    if (auto* counters = ctx.moe_route_counters) {
        // As with the original zero-D2H window path, individual hits aren't read back.
        counters->total += int64_t{rows} * K;
        counters->pcie += int64_t{rows} * K;
    }
    return true;
}

void CudaSparseMoELayer::forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused,
                                             int moe_index, int route_pos) const {
    forward_prefill_cuda(ctx, x_in_out, M, use_fused, moe_index, route_pos, true);
}

void CudaSparseMoELayer::forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused,
                                             int moe_index, int route_pos, bool allow_grouped, MoeTraceWork* observed,
                                             bool device_routing, float coreset_top_p, CudaMoePrefillTile* tile,
                                             const MoeRoutePin* route_pin) const {
    using Clock = std::chrono::steady_clock;
    static const bool pprof = []() {
        const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
        return e && e[0] == '1';
    }();
    const bool moe_subprof = pprof && M > 64 && pool_layer_index >= 0;
    struct MoeSubProf {
        int cur_M = -1;
        double fn_wall_ms = 0, pre_ms = 0, prep_ms = 0, grp_ms = 0, brw_ms = 0, sh_ms = 0, done_ms = 0, post_ms = 0;
    };
    static MoeSubProf s_msp;
    if (moe_subprof && pool_layer_index == 0) {
        s_msp = MoeSubProf{M, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    const auto t_fn_enter = moe_subprof ? Clock::now() : Clock::time_point{};
    auto& arena = ctx.scratch_arena();
    auto reset = arena.scoped_rewind();
    // Cold-route disposition, needed for the per-request telemetry below.
    bool window_handled = false;
    bool streamed = false;
    const int H = cfg.hidden_size, I = cfg.intermediate_size, E = cfg.num_experts, K = cfg.top_k;
    const int gpu_E = cfg.gpu_resident_experts;
    const int borrowed = borrowed_gate_up_w.data ? static_cast<int>(borrowed_gate_up_w.shape[0]) : 0;
    const int base = gpu_E - borrowed;
    if (M <= 0 || H <= 0 || I <= 0 || E <= 0 || K <= 0 || K > E || base < 0 || gpu_E > E ||
        (!expert_to_slot.empty() && expert_to_slot.size() != static_cast<size_t>(E)) ||
        int64_t{M} * std::max({H, E, K}) > INT_MAX - 255)
        throw std::invalid_argument("Invalid CUDA MoE dimensions");
    const auto stream = ctx.stream();
    auto& dp = decode_step_prof();
    const bool step_prof = dp.active && M == 1;
    const auto step_prof_t0 = step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    DecodeStepProf::LayerEvents* dp_layer = nullptr;
    if (step_prof) {
        dp_layer = &dp.layer(moe_index >= 0 ? moe_index : dp.moe_layers);
        ++dp.moe_layers;
        dp_layer->has_moe = true;
        ensure_prof_event(dp_layer->moe_start);
        ensure_prof_event(dp_layer->moe_router);
        ensure_prof_event(dp_layer->moe_hot);
        ensure_prof_event(dp_layer->moe_pcie);
        ensure_prof_event(dp_layer->moe_merge);
        ensure_prof_event(dp_layer->moe_end);
        FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_start, stream));
    }
    auto* timing = ctx.moe_timing && moe_index >= 0 ? &ctx.moe_timing->layer(moe_index) : nullptr;
    auto* pool = global_pool.get();
    if (pool && pool->prefill_restore_failed)
        throw std::runtime_error("Could not restore CUDA MoE residency; reload the model");
    const int slot_count = pool ? pool->l1_slots : base;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    const bool cold_experts = gpu_E < E;
    const bool packed_decode = cold_experts && M == 1 && MoeDecodeScope::active_for(&ctx);
    const bool decode_admit = cold_experts && M <= 8 && MoeDecodeScope::active_for(&ctx);
    const bool has_gpu_output = gpu_E > 0 || cfg.has_shared_expert;
    const bool pooled_admit = pool && pool_layer_index >= 0 && !pool->prefill_active && decode_admit && !capturing;
    const bool legacy_admit = !pooled_admit && dynamic_cache && decode_admit && base > 0 && !capturing;
    const bool admit = pooled_admit || legacy_admit;
    const bool prenormalized = norm_w.data == nullptr;
    const int batch_min = cuda_mmq_prefill_min_rows(ctx);
    const auto t_moe_enter = t_fn_enter;
    auto msp_time = [&](double& acc, auto&& fn) {
        if (!moe_subprof) { fn(); return; }
        cudaEvent_t a{}, b{};
        FUSIONRT_CUDA_CHECK(cudaEventCreate(&a));
        FUSIONRT_CUDA_CHECK(cudaEventCreate(&b));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(a, stream));
        fn();
        FUSIONRT_CUDA_CHECK(cudaEventRecord(b, stream));
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(b));
        float dt = 0.0f;
        FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&dt, a, b));
        FUSIONRT_CUDA_CHECK(cudaEventDestroy(a));
        FUSIONRT_CUDA_CHECK(cudaEventDestroy(b));
        acc += dt;
    };
    const cuda_ops::MoeProjectionScales projection_scales{gate_scale.ptr<float>(), up_scale.ptr<float>()};
    const bool is_planar_fp8 =
        expert_store && expert_store->mapped_layout() == MappedWeightLayout::ChannelFp8;
    const cuda_ops::MoeExpertStrides planar_strides = is_planar_fp8
        ? cuda_ops::MoeExpertStrides{
              expert_store->expert_bytes(0),
              expert_store->expert_bytes(1),
              expert_store->expert_bytes(2)}
        : cuda_ops::MoeExpertStrides{};
    auto* shared_prefill = pool ? pool->shared_prefill : nullptr;
    const bool native_fp4 = cuda_ops::native_fp4_moe(gpu_gate_up_w.dtype);
    const bool group_hot = allow_grouped && use_fused && (M >= batch_min || qwen4_prefill::short_rows(M) || shared_prefill) &&
        H % 32 == 0 && I % 32 == 0 && ((!projection_scales.gate && !projection_scales.up) ||
            (gpu_gate_up_w.dtype == DType::NVFP4 && native_fp4));
    bool allow_device_grouping = group_hot && (!capturing || device_routing);
    bool grouped_base = false, grouped_borrowed = false;
    const bool elastic_prefill = pool && pool->prefill_covers_layer(pool_layer_index) && !capturing &&
        !admit && route_pos < 0;
    if (shared_prefill && (!elastic_prefill || !allow_grouped || !use_fused))
        throw std::logic_error("Shared MoE prefill cannot use the resident-only dispatch");
    auto* moe_window = ctx.moe_window();
    const bool window_pool = !elastic_prefill && cold_experts && moe_window && moe_window->enabled();
    const size_t cold_stride = (!elastic_prefill && allow_grouped && use_fused)
        ? streamed_expert_stride(*this, ctx, M, batch_min) : 0;
    const bool full_window_stream = window_pool && cold_stride && M >= batch_min && !admit && route_pos < 0 &&
        moe_window->can_stream_full_layer(ctx, *this, M, batch_min, has_gpu_output);
    const bool full_window_decode = !full_window_stream && window_pool && packed_decode && !admit && route_pos < 0 &&
        moe_window->can_decode_full_layer(ctx, *this);
    const bool full_window = full_window_stream || full_window_decode;
    const bool async_ring_eligible = cold_experts && !full_window && !elastic_prefill &&
        pool && pool_layer_index >= 0 && !pool->prefill_active &&
        M >= 1 && M <= cuda_ops::kMoeAsyncMaxM && K <= cuda_ops::kMoeAsyncMaxK &&
        ctx.cpu_moe_q8() && !observed && !timing && !ctx.moe_route_trace &&
        !legacy_admit && route_pos < 0 && pool->ensure_async_ring(ctx);
    if (async_ring_eligible) {
        if (!capturing && !pool->async_step_in_flight) pool->begin_async_step(ctx, stream);
    } else if (pool && pool_layer_index >= 0 && !capturing) {
        pool->on_layer_step_begin(pool_layer_index, stream);
    }
    const size_t weight_bytes = legacy_admit
        ? (gpu_gate_up_w.nbytes() + (gpu_up_w.data ? gpu_up_w.nbytes() : 0) + gpu_down_w.nbytes()) / base
        : (pooled_admit ? pool->slot_weight_bytes() : 0);
    uint8_t* admission_staging = nullptr;
    Tensor x_norm, topk_idx, topk_w;
    if (cold_experts && !async_ring_eligible) {
        // Keep normalized activations and router outputs in one DMA packet
        // for both prefill and decode. No host packing or extra CUDA copy.
        const auto packet = cuda_scratch(ctx, {int64_t{M} * (H + 2LL * K)});
        x_norm = Tensor::make_contiguous({M, H}, DType::F32, Backend::CUDA);
        topk_w = Tensor::make_contiguous({M, K}, DType::F32, Backend::CUDA);
        topk_idx = Tensor::make_contiguous({M, K}, DType::I32, Backend::CUDA);
        x_norm.data = packet.data;
        topk_w.data = packet.ptr<float>() + x_norm.numel();
        topk_idx.data = topk_w.ptr<float>() + topk_w.numel();
        if (prenormalized) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(x_norm.ptr(), x_in_out.ptr(), x_norm.nbytes(),
                                                cudaMemcpyDeviceToDevice, stream));
        } else {
            cuda_ops::rmsnorm_f32(x_in_out.ptr<float>(), norm_w.ptr<float>(), x_norm.ptr<float>(), M, H, cfg.rms_norm_eps, stream);
        }
    } else if (prenormalized) {
        x_norm = x_in_out;
    } else {
        x_norm = cuda_scratch(ctx, {M, H});
        cuda_ops::rmsnorm_f32(x_in_out.ptr<float>(), norm_w.ptr<float>(), x_norm.ptr<float>(), M, H, cfg.rms_norm_eps, stream);
    }
    Tensor router_input = x_norm;
    if (router_scale.data) {
        router_input = cuda_scratch(ctx, {M, H});
        cuda_ops::rmsnorm_f32(x_in_out.ptr<float>(), router_scale.ptr<float>(), router_input.ptr<float>(),
                              M, H, cfg.rms_norm_eps, stream);
    }
    Tensor logits = cuda_scratch(ctx, {M, E});
    if (!cold_experts || async_ring_eligible) {
        topk_idx = cuda_scratch(ctx, {M, K}, DType::I32);
        topk_w = cuda_scratch(ctx, {M, K});
    }
    const int source_rows = tile && tile->source_rows > 0 ? tile->source_rows : M;
    const bool use_pin = route_pin != nullptr && route_pin->ids != nullptr;
    if (use_pin && !route_pin->write) {
        if (source_rows < M) {
            for (int offset = 0; offset < M; offset += source_rows) {
                const int chunk = std::min(source_rows, M - offset);
                auto out = logits.slice_dim0(offset, chunk);
                auto ids = topk_idx.slice_dim0(offset, chunk);
                auto weights = topk_w.slice_dim0(offset, chunk);
                route_moe_pinned(ctx, *this, router_input.slice_dim0(offset, chunk), out,
                                 route_pin->ids + static_cast<size_t>(offset) * K, ids, weights, chunk);
            }
        } else {
            route_moe_pinned(ctx, *this, router_input, logits, route_pin->ids, topk_idx, topk_w, M);
        }
    } else {
        if (source_rows < M) {
            for (int offset = 0; offset < M; offset += source_rows) {
                auto out = logits.slice_dim0(offset, source_rows);
                auto ids = topk_idx.slice_dim0(offset, source_rows);
                auto weights = topk_w.slice_dim0(offset, source_rows);
                route_moe(ctx, *this, router_input.slice_dim0(offset, source_rows), out, ids, weights,
                          source_rows, coreset_top_p);
            }
        } else {
            route_moe(ctx, *this, router_input, logits, topk_idx, topk_w, M, coreset_top_p);
        }
        if (use_pin && route_pin->write) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(route_pin->ids, topk_idx.ptr<int32_t>(),
                                                static_cast<size_t>(M) * K * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (!capturing && pool && pool->prefetch)
        pool->prefetch->record_sample(pool->layers[pool_layer_index].model_moe_index,
                                     topk_idx.ptr<int32_t>(), M, K, stream);

    float* host_x = nullptr;
    float* host_out = nullptr;
    float* host_weights = nullptr;
    int32_t* host_indices = nullptr;
    int32_t* streamed_slots = nullptr;
    uint32_t input_doorbell_seq = 0;
    Tensor moe_out = cuda_scratch(ctx, {M, H});
    // Cross-layer prefill has no elastic window pool (window_pool_bytes == 0), so
    // the legacy 16 MiB scratch cap streams only a couple of cold experts per
    // layer and the rest fall back to CPU. When a long prompt has scratch
    // headroom, raise the streaming budget so cold experts batch onto GPU MMQ in
    // one sweep. stream_expert_groups() re-checks that the enlarged window still
    // fits and cleanly declines, so this can never over-commit the arena.
    size_t stream_budget = kStreamedExpertLegacyBudget;
    if (cold_stride && !window_pool && M >= 64) {
        const size_t used = arena.used();
        const size_t capacity = arena.capacity();
        const size_t output = static_cast<size_t>(M) * H * sizeof(float);
        const size_t reserve = output + static_cast<size_t>(E) * sizeof(int32_t) + (size_t{32} << 20);
        const size_t avail = capacity > used ? capacity - used : 0;
        if (avail > reserve)
            stream_budget = std::min((avail - reserve) / 2, size_t{256} << 20);
    }
    const int cold_cap = streamed_expert_capacity(*this, cold_stride, stream_budget);
    const auto cold_map_bytes = (cold_stride || window_pool) ?
        detail::checked_align_up(static_cast<size_t>(E) * sizeof(int32_t), size_t{256}) : 0;
    const auto cold_staging_bytes = cold_cap ? cold_map_bytes + cold_cap * cold_stride :
        (window_pool ? cold_map_bytes : 0);
    const bool observe_mapped_routes = observed && borrowed > 0;
    // Logits are dead after routing. Reuse their storage for the dispatch's
    // immutable placement snapshot, keeping original expert IDs for scales.
    auto* resolved = async_ring_eligible && pool->prefetch_slots
        ? static_cast<int32_t*>(logits.data) : nullptr;
    const auto* hot_map = resolved ? resolved : d_expert_to_slot.ptr<int32_t>();
    const auto ranked = async_ring_eligible && use_fused && !resolved && coreset_top_p == 0.0f &&
                        ctx.cpu_workers().count() > 1
        ? ranked_moe::plan(*this, *pool, M, topk_idx.ptr<int32_t>(), topk_w.ptr<float>()) : std::nullopt;
    if (async_ring_eligible) {
        pool->async_ring->launch_dispatch(pool_layer_index, E, d_expert_to_slot.ptr<int32_t>(),
            topk_idx.ptr<int32_t>(), topk_w.ptr<float>(), x_norm.ptr<float>(), M, K, stream, resolved, slot_count,
            nullptr, nullptr, 0, ranked.has_value());
    } else if (cold_experts && !full_window && !elastic_prefill) {
        const auto input_bytes = x_norm.nbytes() + topk_w.nbytes() + topk_idx.nbytes();
        const auto packet_bytes = input_bytes + x_norm.nbytes();
        host_x = ctx.moe_transfer_buffer(packet_bytes + cold_staging_bytes +
            (legacy_admit ? weight_bytes + d_expert_to_slot.nbytes() : 0));
        host_weights = host_x + x_norm.numel();
        host_indices = reinterpret_cast<int32_t*>(host_weights + topk_w.numel());
        host_out = reinterpret_cast<float*>(host_indices + topk_idx.numel());
        auto* staging = reinterpret_cast<uint8_t*>(host_x) + packet_bytes;
        if (cold_staging_bytes) streamed_slots = reinterpret_cast<int32_t*>(staging);
        if (legacy_admit) admission_staging = staging + cold_staging_bytes;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_x, x_norm.ptr(), input_bytes, cudaMemcpyDeviceToHost, stream));
        input_doorbell_seq = ctx.publish_moe_input_ready(stream);
        if (observed) observed->pcie_d2h_bytes = input_bytes;
    } else if ((full_window && (observed || ctx.moe_route_counters)) || (elastic_prefill && observed)) {
        host_indices = reinterpret_cast<int32_t*>(ctx.moe_transfer_buffer(topk_idx.nbytes()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_indices, topk_idx.ptr(), topk_idx.nbytes(), cudaMemcpyDeviceToHost, stream));
        input_doorbell_seq = ctx.publish_moe_input_ready(stream);
        if (observed) observed->pcie_d2h_bytes = topk_idx.nbytes();
    } else if (observe_mapped_routes) {
        host_indices = reinterpret_cast<int32_t*>(ctx.moe_transfer_buffer(topk_idx.nbytes()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_indices, topk_idx.ptr(), topk_idx.nbytes(), cudaMemcpyDeviceToHost, stream));
        input_doorbell_seq = ctx.publish_moe_input_ready(stream);
        observed->pcie_d2h_bytes = topk_idx.nbytes();
    } else if (route_pos >= 0) {
        auto* trace = ctx.moe_route_trace;
        auto* ids = trace->staging(static_cast<size_t>(M) * K);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids, topk_idx.ptr(), topk_idx.nbytes(), cudaMemcpyDeviceToHost, stream));
        ctx.synchronize();
        trace->record(model_layer_index, route_pos, M, K, ids);
    }
    if (dp_layer) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_router, stream));
    // Fork shared_expert AFTER route_moe + async_ring doorbell so CPU workers wake immediately.
    Tensor sh_async_out;
    const bool shared_async = !qwen4_prefill::short_rows(M) && cfg.has_shared_expert && gpu_E > 0 && use_fused && !moe_subprof &&
        M >= 1 && M <= 8 && !observed && !timing &&
        launch_shared_expert_async(ctx, *this, x_norm, sh_async_out, M, stream, ctx.aux_stream());
    if (moe_subprof) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        s_msp.pre_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_moe_enter).count();
    }
    int elastic_ring_parity = -1;
    bool elastic_ring_prepared = false;
    bool hybrid_prefill_active = false;
    double hybrid_cpu_ms = 0.0;
    int hybrid_cpu_experts = 0;
    int hybrid_gpu_experts = 0;
    size_t hybrid_layer_idx = 0;
    Clock::time_point hybrid_layer_t0{};
    Tensor hybrid_gpu_ids;
    std::vector<int32_t> hybrid_offloaded;
    float* hybrid_host_x = nullptr;
    float* hybrid_host_w = nullptr;
    int32_t* hybrid_host_ids = nullptr;
    float* hybrid_host_out = nullptr;
    double l_prep_w = 0, l_grp_w = 0, l_done_w = 0, l_sh_w = 0;
    const auto wall_call = [&](double& l_acc, double& g_acc, auto&& fn) {
        if (!moe_subprof) { fn(); return; }
        const auto wt0 = Clock::now();
        fn();
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double wdt = std::chrono::duration<double, std::milli>(Clock::now() - wt0).count();
        l_acc += wdt;
        g_acc += wdt;
    };
    if (elastic_prefill) {
        wall_call(l_prep_w, s_msp.prep_ms, [&]() {
            if (tile && tile->window >= 0) {
                elastic_ring_parity = tile->window;
                elastic_ring_prepared = true;
            } else {
                if (shared_prefill && shared_prefill->hybrid_cpu_share(pool) && !tile && !observed && !timing && !ranked) {
                    hybrid_prefill_active = true;
                    hybrid_layer_idx = static_cast<size_t>(std::max(0, pool_layer_index));
                    const bool measure_layer = (hybrid_layer_idx < 4) || ((hybrid_layer_idx & 3u) == 0);
                    if (measure_layer) hybrid_layer_t0 = Clock::now();
                    const auto locs = shared_prefill->host_locations(*this);
                    const size_t x_bytes = x_norm.nbytes();
                    const size_t w_bytes = topk_w.nbytes();
                    const size_t i_bytes = topk_idx.nbytes();
                    hybrid_host_x = ctx.moe_transfer_buffer(x_bytes + w_bytes + i_bytes + i_bytes + x_bytes);
                    hybrid_host_w = hybrid_host_x + x_norm.numel();
                    hybrid_host_ids = reinterpret_cast<int32_t*>(hybrid_host_w + topk_w.numel());
                    auto* hybrid_masked_ids = hybrid_host_ids + topk_idx.numel();
                    hybrid_host_out = reinterpret_cast<float*>(hybrid_masked_ids + topk_idx.numel());
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hybrid_host_x, x_norm.ptr(), x_bytes, cudaMemcpyDeviceToHost, stream));
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hybrid_host_w, topk_w.ptr(), w_bytes, cudaMemcpyDeviceToHost, stream));
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hybrid_host_ids, topk_idx.ptr(), i_bytes, cudaMemcpyDeviceToHost, stream));
                    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));

                    std::vector<int> counts(static_cast<size_t>(E), 0);
                    const int total_routes = M * K;
                    for (int r = 0; r < total_routes; ++r) {
                        const int id = hybrid_host_ids[r];
                        if (id >= 0 && id < E) ++counts[static_cast<size_t>(id)];
                    }
                    std::vector<std::pair<int, int>> cold_routed;
                    cold_routed.reserve(static_cast<size_t>(E));
                    for (int e = 0; e < E; ++e) {
                        if (locs[static_cast<size_t>(e)] < 0 && counts[static_cast<size_t>(e)] > 0) {
                            cold_routed.emplace_back(counts[static_cast<size_t>(e)], e);
                        }
                    }
                    std::sort(cold_routed.begin(), cold_routed.end());
                    const double share = shared_prefill->next_hybrid_share(pool, hybrid_layer_idx);
                    const int avg_rows = std::max(1, (M * K + E - 1) / std::max(1, E));
                    const int max_cpu_rows = std::max(8, 2 * avg_rows);
                    const int target_cpu = share > 0.0
                        ? static_cast<int>(std::lround(share * static_cast<double>(cold_routed.size()))) : 0;

                    std::vector<uint8_t> gpu_selected(static_cast<size_t>(E), 0);
                    std::vector<uint8_t> cpu_mask(static_cast<size_t>(E), 0);
                    hybrid_offloaded.assign(static_cast<size_t>(E), 0);
                    for (const auto& [cnt, e] : cold_routed) {
                        if (hybrid_cpu_experts < target_cpu && cnt <= max_cpu_rows) {
                            cpu_mask[static_cast<size_t>(e)] = 1;
                            hybrid_offloaded[static_cast<size_t>(e)] = -1;
                            ++hybrid_cpu_experts;
                        } else {
                            gpu_selected[static_cast<size_t>(e)] = 1;
                            ++hybrid_gpu_experts;
                        }
                    }
                    if (hybrid_cpu_experts > 0) {
                        for (int r = 0; r < total_routes; ++r) {
                            const int id = hybrid_host_ids[r];
                            hybrid_masked_ids[r] =
                                (id >= 0 && id < E && cpu_mask[static_cast<size_t>(id)]) ? -1 : id;
                        }
                        hybrid_gpu_ids = cuda_scratch(ctx, {M, K}, DType::I32);
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hybrid_gpu_ids.ptr(), hybrid_masked_ids,
                                                            i_bytes, cudaMemcpyHostToDevice, stream));
                    }
                    elastic_ring_parity = shared_prefill->prepare_selected(*this, stream, gpu_selected);
                    elastic_ring_prepared = true;
                } else if (shared_prefill) {
                    // A multi-tile window must cover routes not computed yet.
                    const auto routes = (!tile || tile->last)
                        ? std::span<const int32_t>(topk_idx.ptr<int32_t>(), static_cast<size_t>(M) * K)
                        : std::span<const int32_t>{};
                    elastic_ring_parity = shared_prefill->prepare(*this, stream, routes);
                    elastic_ring_prepared = true;
                } else {
                    elastic_ring_prepared = pool->prepare_prefill_layer(pool_layer_index, stream, elastic_ring_parity,
                                                                        true, pool->prefill_has_more_chunks);
                }
                if (tile) tile->window = elastic_ring_parity;
            }
            if (elastic_ring_prepared) {
                pool->record_prefill_routes_async(pool_layer_index, topk_idx.ptr<int32_t>(), M * K, stream);
            }
        });
    }
    float* resident_ranks = nullptr;
    if (ranked) {
        resident_ranks = ranked->project(arena, x_norm.ptr<float>(), stream);
    } else if (gpu_E > 0 || elastic_ring_prepared) {
        const auto expert_opts = moe_expert_options(*this);
        auto run_hot = [&](const Tensor& gate, const Tensor& up, const Tensor& down, Tensor& out,
                           int first, int count, const int32_t* indices) {
#ifdef FUSIONRT_NVFP4_SM120
            if (!expert_opts.active() && use_fused && M >= 1 && M <= 8 &&
                cuda_ops::try_nvfp4_moe_tile_decode(
                    x_norm.ptr<float>(), indices, gate.ptr(), gate.dtype,
                    up.data ? up.ptr() : nullptr, up.dtype, down.ptr(), down.dtype,
                    topk_w.ptr<float>(), out.ptr<float>(), H, I, K, E,
                    count, first, geglu, gate_scale.ptr<float>(), up_scale.ptr<float>(),
                    hot_map, M, arena, stream)) {
                return;
            }
#endif
            if (is_planar_fp8) {
                if (expert_opts.active()) {
                    throw std::runtime_error("ChannelFp8 planar MoE does not support custom expert options");
                }
                for (int row = 0; row < M; row += 8) {
                    const int chunk = std::min(8, M - row);
                    const auto hidden_offset = static_cast<size_t>(row) * H;
                    const auto route_offset = static_cast<size_t>(row) * K;
                    if (!cuda_ops::try_fp8_moe_tile_decode(
                            x_norm.ptr<float>() + hidden_offset, indices + route_offset,
                            gate.ptr(), gate.dtype, up.data ? up.ptr() : nullptr, up.dtype,
                            down.ptr(), down.dtype, topk_w.ptr<float>() + route_offset,
                            out.ptr<float>() + hidden_offset, H, I, K, E,
                            count, first, geglu, gate_scale.ptr<float>(), up_scale.ptr<float>(),
                            hot_map, chunk, arena, stream, false, true,
                            planar_strides.gate, planar_strides.up, planar_strides.down)) {
                        throw std::runtime_error("ChannelFp8 planar MoE tile decode failed");
                    }
                }
                return;
            }
            if (!expert_opts.active() && use_fused && M >= 2 && M <= 8 &&
                cuda_ops::try_fp8_moe_tile_decode(
                    x_norm.ptr<float>(), indices, gate.ptr(), gate.dtype,
                    up.data ? up.ptr() : nullptr, up.dtype, down.ptr(), down.dtype,
                    topk_w.ptr<float>(), out.ptr<float>(), H, I, K, E,
                    count, first, geglu, gate_scale.ptr<float>(), up_scale.ptr<float>(),
                    hot_map, M, arena, stream)) {
                return;
            }
            auto batch_scratch = arena.scoped_rewind();
            const auto row_bytes = static_cast<size_t>(K) * I * sizeof(float);
            const auto q8_bytes = ctx.cpu_moe_q8() && !expert_opts.active()
                ? cuda_ops::indexed_moe_q8_row_bytes(gate.dtype, up.data ? up.dtype : gate.dtype, down.dtype, H, I, K) : 0;
            const auto start = detail::checked_align_up(arena.used(), CudaArena::default_alignment);
            const size_t fit = start <= arena.capacity() ? (arena.capacity() - start) / (row_bytes + q8_bytes) : 0;
            const int batch = static_cast<int>(std::max(size_t{1}, std::min({fit, size_t{65535}, static_cast<size_t>(M)})));
            auto* inter = static_cast<float*>(arena.alloc(batch * row_bytes));
            for (int row = 0; row < M; row += batch) {
                const auto hidden_offset = static_cast<size_t>(row) * H;
                const auto route_offset = static_cast<size_t>(row) * K;
                cuda_ops::moe_indexed_swiglu_gemv(
                    x_norm.ptr<float>() + hidden_offset, indices + route_offset, gate.ptr(), gate.dtype,
                    up.data ? up.ptr() : nullptr, up.dtype, down.ptr(), down.dtype, topk_w.ptr<float>() + route_offset,
                    out.ptr<float>() + hidden_offset, inter, H, I, K, count, stream, first,
                    geglu, gate_scale.ptr<float>(), up_scale.ptr<float>(), hot_map,
                    std::min(batch, M - row), ctx.cpu_moe_q8() ? &arena : nullptr, expert_opts);
            }
        };
        int last_grouped_batch = 0;
        const auto run_grouped = [&](const Tensor& gate, const Tensor& up, const Tensor& down, Tensor& out, int first) {
            if (expert_opts.active() || !allow_device_grouping) return false;
            int batch = M;
            const auto launch = [&](int begin, int count) {
                const auto row = static_cast<size_t>(begin);
                if (shared_prefill) {
                    const int32_t* active_ids = hybrid_gpu_ids.data ? hybrid_gpu_ids.ptr<int32_t>()
                                                                    : topk_idx.ptr<int32_t>();
                    auto window_bank = shared_prefill->bank(*this, elastic_ring_parity);
                    if (is_planar_fp8) {
                        window_bank.streamed_layout = MappedWeightLayout::ChannelFp8;
                        window_bank.gate_stride = planar_strides.gate;
                        window_bank.up_stride = planar_strides.up;
                        window_bank.down_stride = planar_strides.down;
                    }
                    return cuda_ops::moe_grouped_window_mmq_f32(x_norm.ptr<float>() + row * H,
                        active_ids + row * K, topk_w.ptr<float>() + row * K, gate, up, down,
                        window_bank, out.ptr<float>() + row * H,
                        count, H, I, K, E, geglu, arena, stream, projection_scales);
                }
                return cuda_ops::moe_grouped_mmq_f32(x_norm.ptr<float>() + row * H, topk_idx.ptr<int32_t>() + row * K,
                    topk_w.ptr<float>() + row * K, hot_map, gate, up, down,
                    out.ptr<float>() + row * H, count, H, I, K, E, geglu, arena, stream, first, projection_scales,
                    is_planar_fp8 ? MappedWeightLayout::ChannelFp8 : MappedWeightLayout::Other,
                    planar_strides);
            };
            // Bound route scratch by the available arena rather than falling back to
            // batch GEMV for the whole prompt when one large allocation does not fit.
            while (!launch(0, batch)) {
                if (batch <= batch_min) return false;
                // The shared-window planner guarantees the minimum tile, not
                // that every larger tile from the halving sequence will fit.
                batch = shared_prefill ? std::max(batch_min, batch / 2) : batch / 2;
                if (batch < batch_min) return false;
            }
            last_grouped_batch = batch;
            for (int begin = batch; begin < M; begin += batch)
                if (!launch(begin, std::min(batch, M - begin)))
                    throw std::logic_error("Grouped MoE tail exceeds its batch scratch");
            return true;
        };
        int base_batch = 0, borrowed_batch = 0;
        if (slot_count > 0) {
            wall_call(l_grp_w, s_msp.grp_ms, [&]() {
                const auto& gate = resolved ? pool->gpu_gate_up_w : gpu_gate_up_w;
                const auto& up = resolved ? pool->gpu_up_w : gpu_up_w;
                const auto& down = resolved ? pool->gpu_down_w : gpu_down_w;
                grouped_base = run_grouped(gate, up, down, moe_out, 0);
                base_batch = grouped_base ? last_grouped_batch : 0;
                if (!grouped_base) {
                    if (shared_prefill) throw std::runtime_error("Shared MoE window has no compatible grouped MMQ tile");
                    run_hot(gate, up, down, moe_out, 0, static_cast<int>(gate.shape[0]), topk_idx.ptr<int32_t>());
                }
            });
        }
        if (borrowed) {
            msp_time(s_msp.brw_ms, [&]() {
                const auto mark = arena.mark();
                Tensor tail = slot_count > 0 ? cuda_scratch(ctx, {M, H}) : moe_out;
                grouped_borrowed = run_grouped(borrowed_gate_up_w, borrowed_up_w, borrowed_down_w, tail, base);
                borrowed_batch = grouped_borrowed ? last_grouped_batch : 0;
                if (!grouped_borrowed)
                    run_hot(borrowed_gate_up_w, borrowed_up_w, borrowed_down_w, tail, base, borrowed, topk_idx.ptr<int32_t>());
                if (slot_count > 0)
                    cuda_ops::add_residual_f32(moe_out.ptr<float>(), tail.ptr<float>(), moe_out.ptr<float>(), M * H, stream);
                arena.reset(mark);
            });
        }
        if (M > 64 && (pool_layer_index == 0 || pool_layer_index == 20) && pprof) {
            std::cerr << "[MOE_PREFILL L" << pool_layer_index << " M=" << M
                      << "] arena=" << (arena.used() >> 20) << "/" << (arena.capacity() >> 20) << "MiB"
                      << " slots=" << slot_count << "(b=" << base_batch << ")"
                      << " borrowed=" << borrowed << "(b=" << borrowed_batch << ")"
                      << " elastic=" << elastic_prefill << "\n";
        }
        if (elastic_ring_prepared && elastic_ring_parity >= 0) {
            wall_call(l_done_w, s_msp.done_ms, [&]() {
                if (tile && !tile->last) return;
                if (shared_prefill) shared_prefill->retire(*this, elastic_ring_parity, stream);
                else pool->record_prefill_layer_done(elastic_ring_parity, stream);
            });
        }
    }

    if (cfg.has_shared_expert && !shared_async) {
        wall_call(l_sh_w, s_msp.sh_ms, [&]() {
            if (source_rows < M) {
                for (int offset = 0; offset < M; offset += source_rows) {
                    auto out = moe_out.slice_dim0(offset, source_rows);
                    run_shared_expert(ctx, *this, x_norm.slice_dim0(offset, source_rows), out,
                                      source_rows, use_fused, gpu_E > 0 && !ranked);
                }
            } else {
                run_shared_expert(ctx, *this, x_norm, moe_out, M, use_fused, gpu_E > 0 && !ranked);
            }
        });
    }
    if (hybrid_prefill_active) {
        if (hybrid_cpu_experts > 0) {
            ctx.submit_moe_gpu_work();
            const auto cpu_t0 = Clock::now();
            const auto cpu_mode = ctx.cpu_moe_q8() ? CpuMoeMode::ParallelQ8_1 : CpuMoeMode::ParallelF32;
            auto& workspace = ctx.cpu_moe_workspace();
            CpuMoeL2Slabs l2s{};
            const CpuMoeL2Slabs* l2_ptr = nullptr;
            CpuMoeMappedNvfp4 mapped;
            CpuMoeMappedFp8 mapped_fp8;
            if (expert_store && expert_store->has_encoded_planes()) {
                mapped = expert_store->cpu_mapped_nvfp4(cpu_mode);
                if (!mapped) mapped_fp8 = expert_store->cpu_mapped_fp8(cpu_mode);
            }
            const std::span<const int32_t> offloaded_span(hybrid_offloaded);
            const bool can_partial_l2 = static_cast<bool>(mapped) || static_cast<bool>(mapped_fp8) || !cpu_gate_up_w.bytes().empty();
            if (pool && pool_layer_index >= 0 &&
                pool->fill_cpu_pinned_l2_slabs(pool_layer_index, {hybrid_host_ids, static_cast<size_t>(M) * K},
                                               nullptr, offloaded_span, l2s, /*allow_partial=*/can_partial_l2)) {
                l2_ptr = &l2s;
            } else if (expert_store && expert_store->has_encoded_planes() && !mapped && !mapped_fp8) {
                expert_store->stage_cold(&ctx.cpu_workers(), workspace,
                    {hybrid_host_ids, static_cast<size_t>(M) * K}, 0, nullptr, offloaded_span, l2s);
                l2_ptr = &l2s;
            } else if (pool && pool->disjoint_l2 && pool_layer_index >= 0) {
                pool->await_inflight_evict_if_needed(pool_layer_index, {hybrid_host_ids, static_cast<size_t>(M) * K});
                if (pool->fill_cpu_l2_slabs(pool_layer_index, l2s)) l2_ptr = &l2s;
            }
            const int cold = cpu_moe_accumulate_layer(&ctx.cpu_workers(), workspace, cpu_gate_up_w,
                cpu_up_w, cpu_down_w, hybrid_host_ids, hybrid_host_w, 0, 0, M, K, hybrid_host_x, hybrid_host_out,
                cpu_mode, geglu,
                cpu_gate_scale.bytes().empty() ? nullptr : cpu_gate_scale.data<float>(),
                cpu_up_scale.bytes().empty() ? nullptr : cpu_up_scale.data<float>(), nullptr,
                cpu_prepared_w.get(), nullptr, offloaded_span, l2_ptr, mapped, {}, mapped_fp8);
            hybrid_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu_t0).count();
            if (cold > 0) {
                shared_prefill->record_cpu_routes(static_cast<size_t>(cold));
                auto cpu_dev = cuda_scratch(ctx, {M, H});
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(cpu_dev.ptr(), hybrid_host_out, cpu_dev.nbytes(),
                                                    cudaMemcpyHostToDevice, stream));
                cuda_ops::add_residual_f32(moe_out.ptr<float>(), cpu_dev.ptr<float>(),
                                           moe_out.ptr<float>(), M * H, stream);
            }
        }
        if (hybrid_layer_t0 != Clock::time_point{}) {
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
            const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - hybrid_layer_t0).count();
            shared_prefill->observe_hybrid_layer(pool, hybrid_layer_idx, hybrid_cpu_experts, hybrid_gpu_experts,
                                                 hybrid_cpu_ms, total_ms);
        }
    }
    const auto t_moe_post = moe_subprof ? Clock::now() : Clock::time_point{};
    if (dp_layer) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_hot, stream));
    if (async_ring_eligible) {
        if (shared_async) {
            FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.aux_join_event(), 0));
        }
        if (dp_layer) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_pcie, stream));
        pool->async_ring->launch_wait_done(pool_layer_index, stream, pool->profile_async_wait || ctx.spec_profile.enabled);
        const bool add_residual = !router_scale.data && !prenormalized;
        if (ranked) {
            const auto* shared = shared_async ? sh_async_out.ptr<float>()
                                              : (cfg.has_shared_expert ? moe_out.ptr<float>() : nullptr);
            ranked->merge(resident_ranks, pool->async_ring->device_ranks(), shared,
                          add_residual, x_in_out.ptr<float>(), stream);
        } else {
            pool->async_ring->launch_merge_out(pool_layer_index, moe_out.ptr<float>(), x_in_out.ptr<float>(),
                                               M * H, has_gpu_output, add_residual, stream,
                                               shared_async ? sh_async_out.ptr<float>() : nullptr,
                                               /*pdl_dependent=*/true);
        }
        if (dp_layer) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_merge, stream));
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_end, stream));
            dp.moe_wall_ms += std::chrono::duration<double, std::milli>(Clock::now() - step_prof_t0).count();
        }
        return;
    }
    if (shared_async) {
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.aux_join_event(), 0));
        if (gpu_E > 0) {
            cuda_ops::add_residual_f32(moe_out.ptr<float>(), sh_async_out.ptr<float>(), moe_out.ptr<float>(), M * H, stream);
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(moe_out.ptr(), sh_async_out.ptr(), moe_out.nbytes(),
                                                cudaMemcpyDeviceToDevice, stream));
        }
    }

    const auto* mapping = expert_to_slot.empty() ? nullptr : expert_to_slot.data();
    int cold_cpu_routes = 0;
    CpuMoeTraffic cpu_work;
    Tensor cold_out;
    if (full_window_stream) {
        const auto stage_start = observed ? Clock::now() : Clock::time_point{};
        const bool ok = moe_window->stream_layer(ctx, *this, M, batch_min, {}, nullptr,
            x_norm.ptr<float>(), topk_idx.ptr<int32_t>(), topk_w.ptr<float>(),
            moe_out.ptr<float>(), has_gpu_output, observed);
        if (!ok) throw std::logic_error("Preflighted full MoE window stream declined");
        if (!observed) ctx.submit_moe_gpu_work();
        if (observed)
            observed->staging_ms += std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        if (timing) timing->hot += M * K;
    } else if (full_window_decode) {
        const auto stage_start = (observed || dp_layer) ? Clock::now() : Clock::time_point{};
        const bool ok = moe_window->decode_full_layer(ctx, *this,
            x_norm.ptr<float>(), topk_idx.ptr<int32_t>(), topk_w.ptr<float>(),
            moe_out.ptr<float>(), has_gpu_output, observed);
        if (!ok) throw std::logic_error("Preflighted full MoE window decode declined");
        if (observed)
            observed->staging_ms += std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        if (dp_layer) {
            dp.moe_pcie_host_ms += std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
            dp_layer->has_moe_pcie = true;
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_pcie, stream));
        }
        if (timing) timing->hot += M * K;
    } else if (host_x) {
        const bool measure = timing || observed || dp_layer;
        const auto wait_start = measure ? Clock::now() : Clock::time_point{};
        // The doorbell covers only the inputs. Hot and shared experts can run while the CPU works.
        ctx.await_moe_input_ready(input_doorbell_seq);
        const auto stage_start = measure ? Clock::now() : Clock::time_point{};
        // Prefill-as-profiler: fold this prompt chunk's routed experts into the
        // resident cache's heat so the first decode tokens can promote the
        // hottest prompt experts into L1 VRAM before token #1.
        if (M >= 32) {
            if (pool && pool_layer_index >= 0 && !pool->prefill_active) {
                pool->arena.warm_prefill_layer(pool_layer_index,
                                               {host_indices, static_cast<size_t>(M) * static_cast<size_t>(K)});
            } else if (dynamic_cache) {
                dynamic_cache->warm({host_indices, static_cast<size_t>(M) * static_cast<size_t>(K)});
            }
        }
        if (route_pos >= 0) ctx.moe_route_trace->record(model_layer_index, route_pos, M, K, host_indices);
        const bool calibrate = admit && ctx.cost_hardware().cpu_q4_gemv_gbps <= 0.0 && measured_cpu_gbps <= 0.0;
        if (window_pool && streamed_slots) {
            if (cold_stride && M >= batch_min)
                window_handled = moe_window->stream_layer(ctx, *this, M, batch_min,
                    {host_indices, static_cast<size_t>(M) * K}, streamed_slots,
                    x_norm.ptr<float>(), topk_idx.ptr<int32_t>(), topk_w.ptr<float>(),
                    moe_out.ptr<float>(), has_gpu_output, observed);
            else if (packed_decode)
                window_handled = moe_window->decode_layer(ctx, *this,
                    {host_indices, static_cast<size_t>(K)}, {host_weights, static_cast<size_t>(K)}, streamed_slots,
                    x_norm.ptr<float>(), topk_idx.ptr<int32_t>(), topk_w.ptr<float>(),
                    moe_out.ptr<float>(), has_gpu_output, observed);
        }
        streamed = !window_handled && streamed_slots && cold_cap && stream_expert_groups(ctx, *this,
            {host_indices, static_cast<size_t>(M) * K}, streamed_slots, cold_stride, cold_cap, base, batch_min,
            x_norm.ptr<float>(), topk_idx.ptr<int32_t>(), topk_w.ptr<float>(), moe_out.ptr<float>(), has_gpu_output, observed);
        const auto pcie_end = measure ? Clock::now() : Clock::time_point{};
        if (dp_layer && (window_handled || streamed)) {
            dp_layer->has_moe_pcie = true;
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_pcie, stream));
        }
        const bool have_gpu = has_gpu_output || streamed || window_handled;
        if (timing) ctx.moe_timing->begin_gap(*timing, stream);
        if (have_gpu) ctx.submit_moe_gpu_work();
        // The GPU owns moe_out; the CPU owns host_out. Join by queuing the CPU
        // upload and merge on the same stream, not by waiting for the GPU here.
        const auto compute_start = measure || calibrate ? Clock::now() : Clock::time_point{};
        const auto cpu_mode = ctx.cpu_moe_q8() ? CpuMoeMode::ParallelQ8_1 : CpuMoeMode::ParallelF32;
        CpuMoeL2Slabs l2s{};
        const CpuMoeL2Slabs* l2_ptr = nullptr;
        const auto offloaded = (streamed || window_handled) ?
            std::span<const int32_t>(streamed_slots, E) : std::span<const int32_t>{};
        auto& workspace = ctx.cpu_moe_workspace();
        CpuMoeMappedNvfp4 mapped;
        CpuMoeMappedFp8 mapped_fp8;
        if (expert_store && expert_store->has_encoded_planes()) {
            mapped = expert_store->cpu_mapped_nvfp4(cpu_mode);
            if (!mapped) mapped_fp8 = expert_store->cpu_mapped_fp8(cpu_mode);
        }
        const bool can_partial_l2 = static_cast<bool>(mapped) || static_cast<bool>(mapped_fp8) || !cpu_gate_up_w.bytes().empty();
        if (pool && pool_layer_index >= 0 &&
            pool->fill_cpu_pinned_l2_slabs(pool_layer_index, {host_indices, static_cast<size_t>(M) * K},
                                           mapping, offloaded, l2s, /*allow_partial=*/can_partial_l2)) {
            l2_ptr = &l2s;
        } else if (expert_store && expert_store->has_encoded_planes() && !mapped && !mapped_fp8) {
            expert_store->stage_cold(&ctx.cpu_workers(), workspace,
                {host_indices, static_cast<size_t>(M) * K}, gpu_E, mapping, offloaded, l2s);
            l2_ptr = &l2s;
        } else if (pool && pool->disjoint_l2 && pool_layer_index >= 0) {
            pool->await_inflight_evict_if_needed(pool_layer_index, {host_indices, static_cast<size_t>(M) * K});
            if (pool->fill_cpu_l2_slabs(pool_layer_index, l2s)) l2_ptr = &l2s;
        }
        const int cold = cpu_moe_accumulate_layer(&ctx.cpu_workers(), workspace, cpu_gate_up_w,
            cpu_up_w, cpu_down_w, host_indices, host_weights, gpu_E, mapping ? 0 : base, M, K, host_x, host_out,
            cpu_mode, geglu,
            cpu_gate_scale.bytes().empty() ? nullptr : cpu_gate_scale.data<float>(),
            cpu_up_scale.bytes().empty() ? nullptr : cpu_up_scale.data<float>(), mapping, cpu_prepared_w.get(),
            observed ? &cpu_work : nullptr, offloaded, l2_ptr, mapped, {}, mapped_fp8);
        cold_cpu_routes = cold;
        const auto compute_end = measure || calibrate ? Clock::now() : Clock::time_point{};
        if (calibrate && cold > 0) {
            const double elapsed_ns = std::chrono::duration<double, std::nano>(compute_end - compute_start).count();
            if (elapsed_ns > 0.0) measured_cpu_gbps = cold * weight_bytes / elapsed_ns;
        }
        if (timing) {
            ctx.moe_timing->end_gap(*timing, stream);
            timing->hot += M * K - cold;
            timing->cold += cold;
            timing->input_wait_ms += std::chrono::duration<double, std::milli>(stage_start - wait_start).count();
            timing->cpu_ms += std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
        }
        if (observed) {
            observed->input_wait_ms += std::chrono::duration<double, std::milli>(stage_start - wait_start).count();
            observed->staging_ms += std::chrono::duration<double, std::milli>(compute_start - stage_start).count();
            observed->cpu_compute_ms += std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
        }
        if (dp_layer) {
            dp.moe_doorbell_wait_ms += std::chrono::duration<double, std::milli>(stage_start - wait_start).count();
            dp.moe_pcie_host_ms += std::chrono::duration<double, std::milli>(pcie_end - stage_start).count();
            dp.moe_cpu_fallback_ms += std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
        }
        if (cold > 0) {
            auto result = have_gpu ? cuda_scratch(ctx, {M, H}) : moe_out;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(result.ptr(), host_out, result.nbytes(), cudaMemcpyHostToDevice, stream));
            if (observed) observed->pcie_h2d_bytes += result.nbytes();
            if (have_gpu) cold_out = result;
        } else if (!have_gpu) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(moe_out.ptr(), 0, moe_out.nbytes(), stream));
        }
    } else if (timing) timing->hot += M * K;
    int telemetry_slots = slot_count;
    if (elastic_ring_prepared)
        telemetry_slots = shared_prefill ? shared_prefill->retained_slots(*pool) : pool->borrower.plan().borrow_begin;
    if (observed) {
        if (host_indices) {
            if (!cold_experts || full_window || elastic_ring_prepared) ctx.await_moe_input_ready(input_doorbell_seq);
            for (int i = 0; i < M * K; ++i) {
                const int slot = resident_expert_slot(host_indices[i], E, expert_to_slot);
                if (slot < 0 || slot >= telemetry_slots) ++observed->cold_routes;
                else if (slot < slot_count) ++observed->hot_routes;
                else ++observed->borrowed_routes;
            }
            if (full_window_stream || elastic_ring_prepared) {
                observed->streamed_routes += observed->cold_routes;
                observed->gpu_bytes += observed->cold_routes *
                    ((7LL * H + 4LL * I) * sizeof(float) +
                     2 * (row_nbytes(DType::Q8_1, H) + row_nbytes(DType::Q8_1, I)));
            } else if (full_window_decode) {
                observed->streamed_routes += observed->cold_routes;
            }
        } else {
            observed->hot_routes = int64_t{M} * K;
        }
        const auto per_expert = [](const Tensor& gate, const Tensor& up, const Tensor& down, int64_t count) -> int64_t {
            return count ? (gate.nbytes() + up.nbytes() + down.nbytes()) / count : 0;
        };
        const auto account_hot = [&](const Tensor& gate, const Tensor& up, const Tensor& down,
                                     int slots, int64_t routes, bool grouped) {
            if (grouped) {
                observed->grouped_routes += routes;
                observed->gpu_bytes += std::min<int64_t>(slots, routes) * per_expert(gate, up, down, slots) +
                    routes * ((7LL * H + 4LL * I) * sizeof(float) + sizeof(int32_t) +
                        2 * (row_nbytes(DType::Q8_1, H) + row_nbytes(DType::Q8_1, I)));
            } else {
                observed->gpu_bytes += routes * (per_expert(gate, up, down, slots) + (H + 2LL * I) * sizeof(float));
            }
        };
        account_hot(gpu_gate_up_w, gpu_up_w, gpu_down_w, slot_count, observed->hot_routes, grouped_base);
        account_hot(borrowed_gate_up_w, borrowed_up_w, borrowed_down_w, borrowed, observed->borrowed_routes, grouped_borrowed);
        observed->gpu_bytes += norm_w.nbytes() + router_w.nbytes() + 4 * x_norm.nbytes() +
            2 * logits.nbytes() + topk_idx.nbytes() + topk_w.nbytes();
        if (borrowed && base) observed->gpu_bytes += 3 * moe_out.nbytes();
        observed->cpu_routes = cold_cpu_routes;
        observed->cpu_tiles = cpu_work.tile_count;
        observed->cpu_weight_bytes = cpu_work.weight_bytes;
        observed->cpu_bytes = cpu_work.weight_bytes + cold_cpu_routes * (H + 2LL * I) * sizeof(float) +
            (cold_cpu_routes ? moe_out.nbytes() : 0);
        if (cfg.has_shared_expert) observed->gpu_bytes += shared_gate_up_w.nbytes() + shared_down_w.nbytes() +
            4 * moe_out.nbytes() + 6LL * M * cfg.shared_intermediate_size * sizeof(float);
    }
    // Real per-request routing outcomes for serving/bench telemetry. This only
    // walks the already-uploaded top-k ids and is skipped without a sink.
    if (auto* counters = ctx.moe_route_counters) {
        if (!observed && host_indices && (!cold_experts || full_window || elastic_ring_prepared))
            ctx.await_moe_input_ready(input_doorbell_seq);
        int64_t vram = 0, pcie = 0, cpu = 0;
        if (!host_indices) {
            // No route packet: either every route is GPU-resident, or a zero-D2H
            // window/ring streamed the layer's whole cold set.
            if (full_window_stream || full_window_decode || elastic_ring_prepared) pcie = int64_t{M} * K;
            else vram = int64_t{M} * K;
        } else {
            for (int i = 0; i < M * K; ++i) {
                const int expert = host_indices[i];
                const int slot = resident_expert_slot(expert, E, expert_to_slot);
                if (slot >= 0 && slot < telemetry_slots) {
                    ++vram;
                } else if (full_window_stream || full_window_decode || elastic_ring_prepared) {
                    ++pcie;
                } else if ((window_handled || streamed) && streamed_slots && expert >= 0 && expert < E &&
                           streamed_slots[expert] >= 0) {
                    ++pcie;
                } else {
                    ++cpu;
                }
            }
        }
        counters->total += int64_t{M} * K;
        counters->vram += vram;
        counters->pcie += pcie;
        counters->cpu += cpu;
        if (M == 1 && (pcie + cpu) > 0) ++counters->decode_windows;
    }
    if (dp_layer) {
        if (!host_indices) {
            if (full_window_decode || elastic_ring_prepared) dp.moe_pcie_hits += K;
            else dp.moe_vram_hits += K;
        } else {
            for (int i = 0; i < K; ++i) {
                const int expert = host_indices[i];
                const int slot = resident_expert_slot(expert, E, expert_to_slot);
                if (slot >= 0 && slot < telemetry_slots) ++dp.moe_vram_hits;
                else if (full_window_decode || elastic_ring_prepared ||
                         ((window_handled || streamed) && streamed_slots && expert >= 0 && expert < E && streamed_slots[expert] >= 0))
                    ++dp.moe_pcie_hits;
                else ++dp.moe_cpu_misses;
            }
        }
    }
    const bool add_residual = !router_scale.data && !prenormalized;
    if (cold_out.data) {
        cuda_ops::moe_merge_residual_f32(moe_out.ptr<float>(), cold_out.ptr<float>(), x_in_out.ptr<float>(),
                                         M * H, add_residual, stream);
        if (observed) observed->gpu_bytes += cold_out.nbytes();
    } else if (!add_residual) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(x_in_out.ptr(), moe_out.ptr(), moe_out.nbytes(),
                                            cudaMemcpyDeviceToDevice, stream));
    } else {
        cuda_ops::add_residual_f32(x_in_out.ptr<float>(), moe_out.ptr<float>(), x_in_out.ptr<float>(), M * H, stream);
    }
    if (dp_layer) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_merge, stream));

    if (pooled_admit) {
        double host_ms = 0.0;
        size_t move_bytes = 0;
        int promoted = 0;
        const bool burst = pool->decode_ticks <= 16;
        pool->schedule_async_swaps(pool_layer_index,
                                   {host_indices, static_cast<size_t>(M) * static_cast<size_t>(K)},
                                   stream, burst, burst ? 4 : 2,
                                   (observed || dp_layer) ? &host_ms : nullptr,
                                   &move_bytes, &promoted);
        if (observed) {
            observed->admission_ms += host_ms;
            observed->pcie_h2d_bytes += static_cast<int64_t>(move_bytes);
        }
        if (dp_layer) {
            dp.moe_admit_host_ms += host_ms;
            if (promoted > 0) {
                dp_layer->has_moe_admit = true;
                dp.moe_admit_moves += promoted;
                dp.moe_admit_bytes += move_bytes;
            }
        }
    } else if (legacy_admit) {
        const auto admission_start = (observed || dp_layer) ? Clock::now() : Clock::time_point{};
        auto hw = ctx.cost_hardware();
        if (hw.pcie_h2d_gbps <= 0.0) hw.pcie_h2d_gbps = measured_h2d_gbps;
        if (hw.cpu_q4_gemv_gbps <= 0.0) hw.cpu_q4_gemv_gbps = measured_cpu_gbps;
        // Zero-copy only when every source plane is already pinned (our L2 pinned
        // RAM complement is): then the copy stream pulls the expert straight from
        // host memory with no synchronous std::memcpy bounce on the CPU.
        const bool zero_copy_host = cpu_gate_up_w.is_pinned() &&
            (cpu_up_w.bytes().empty() || cpu_up_w.is_pinned()) && cpu_down_w.is_pinned();
        // After prefill the heat map is warmed with the prompt's routing; burst
        // the top hot experts into L1 on the first decode tokens (Fix 2C).
        int budget_moves = 1;
        bool force = false;
        if (zero_copy_host && dynamic_cache->consume_prefill_burst()) {
            budget_moves = 8;
            force = true;
        }
        auto upload = [&](const HostTensor& source, const Tensor& dest, const MoeDynamicCache::Admission& move) {
            if (!dest.data) return;
            const auto bytes = source.bytes();
            const size_t unit = bytes.size() / E;
            const void* src = bytes.data() + unit * move.expert;
            if (source.is_pinned()) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest.ptr<uint8_t>() + unit * move.slot,
                    src, unit, cudaMemcpyHostToDevice, stream));
            } else {
                std::memcpy(admission_staging, src, unit);
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest.ptr<uint8_t>() + unit * move.slot,
                    admission_staging, unit, cudaMemcpyHostToDevice, stream));
                admission_staging += unit;
            }
        };
        int promoted = 0;
        const size_t route_count = static_cast<size_t>(M) * static_cast<size_t>(K);
        for (int i = 0; i < budget_moves; ++i) {
            const auto move = dynamic_cache->observe({host_indices, route_count}, expert_to_slot,
                                                      hw, weight_bytes, gpu_up_w.data ? 3 : 2, force);
            if (!move) break;
            // The current token's hot kernels precede the overwrite on this same stream.
            upload(cpu_gate_up_w, gpu_gate_up_w, *move);
            upload(cpu_up_w, gpu_up_w, *move);
            upload(cpu_down_w, gpu_down_w, *move);
            dynamic_cache->commit(*move, expert_to_slot, weight_bytes);
            ++promoted;
        }
        if (promoted) {
            if (observed) observed->pcie_h2d_bytes +=
                static_cast<int64_t>(promoted) * weight_bytes + d_expert_to_slot.nbytes();
            std::memcpy(admission_staging, expert_to_slot.data(), d_expert_to_slot.nbytes());
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_expert_to_slot.ptr(), admission_staging,
                d_expert_to_slot.nbytes(), cudaMemcpyHostToDevice, stream));
        }
        if (observed)
            observed->admission_ms += std::chrono::duration<double, std::milli>(Clock::now() - admission_start).count();
        if (dp_layer) {
            dp.moe_admit_host_ms += std::chrono::duration<double, std::milli>(Clock::now() - admission_start).count();
            if (promoted > 0) {
                dp_layer->has_moe_admit = true;
                dp.moe_admit_moves += promoted;
                dp.moe_admit_bytes += static_cast<size_t>(promoted) * weight_bytes + d_expert_to_slot.nbytes();
            }
        }
    }
    if (moe_subprof) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double post_dt = std::chrono::duration<double, std::milli>(Clock::now() - t_moe_post).count();
        const double layer_wall = std::chrono::duration<double, std::milli>(Clock::now() - t_fn_enter).count();
        s_msp.post_ms += post_dt;
        s_msp.fn_wall_ms += layer_wall;
        if (M >= 3968 && (layer_wall > 20.0 || pool_layer_index == 0 || pool_layer_index == 39)) {
            const size_t nmiss = (pool && pool_layer_index >= 0 &&
                                  static_cast<size_t>(pool_layer_index) < pool->prefill_missing_experts.size())
                ? pool->prefill_missing_experts[static_cast<size_t>(pool_layer_index)].size() : 0;
            std::fprintf(stderr,
                         "[MOE_L%d M=%d] wall=%.2fms (prep=%.2f grp=%.2f done=%.2f sh=%.2f post=%.2f miss=%zu ring_ok=%d)\n",
                         pool_layer_index, M, layer_wall, l_prep_w, l_grp_w, l_done_w, l_sh_w, post_dt,
                         nmiss, elastic_ring_prepared ? 1 : 0);
        }
        if (pool && pool_layer_index == static_cast<int>(pool->layers.size()) - 1) {
            std::cerr << "[MOE_SUBSUM M=" << M << "] fn_wall=" << s_msp.fn_wall_ms
                      << " pre=" << s_msp.pre_ms
                      << " prep=" << s_msp.prep_ms
                      << " grp=" << s_msp.grp_ms << " brw=" << s_msp.brw_ms
                      << " sh=" << s_msp.sh_ms << " done=" << s_msp.done_ms
                      << " post=" << s_msp.post_ms << "ms\n";
        }
    }
    if (dp_layer) {
        FUSIONRT_CUDA_CHECK(cudaEventRecord(dp_layer->moe_end, stream));
        dp.moe_wall_ms += std::chrono::duration<double, std::milli>(Clock::now() - step_prof_t0).count();
    }
}

void CudaModelWeights::finish_moe_async_step(CudaContext& ctx, bool sync_stream) const {
    const auto stream = ctx.stream();
    bool synced = false;
    for (const auto& p : moe_pools_) {
        if (!p) continue;
        const bool need_sync = sync_stream && !synced && p->async_step_in_flight;
        p->finish_async_step(ctx, stream, need_sync);
        if (need_sync) synced = true;
    }
}

}  // namespace fusionrt
#endif
