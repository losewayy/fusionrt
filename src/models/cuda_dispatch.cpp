#include "cuda_ir.h"
#include "cuda_profile.h"
#include "cuda_moe_prefill.h"
#include "../cuda/epilogue/elementwise_ops.h"
#include "../cuda/sequence/block_diffusion.h"
#include "../core/cpu_moe.h"
#include "../core/moe_residency.h"
#include "../core/moe_route_trace.h"
#include "fusionrt/weight_codec.h"

#ifdef FUSIONRT_ENABLE_CUDA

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

void dispatch_q8_1_decode_rows(CudaContext& ctx, const void* q8, const Tensor& w, float* y,
                                int M, int N, int K, CudaLinearObservation* observed) {
    const auto gemv = decode_gemv(w.dtype);
    if (!gemv) throw std::invalid_argument("Weight does not support Q8_1 decode");
    const auto geometry = ctx.preferred_gemv_geometry();
    bool batched = false;
    if (M > 1) {
        if (w.dtype == DType::Q5_KA) {
            cuda_ops::gemv_batched_q5_ka_q8_1(q8, w.ptr(), y, M, N, K, ctx.stream(), geometry);
            batched = true;
        } else if (!(w.dtype == DType::Q6_K && N >= 100000 && K >= 4096)) {
            // Large Q6_K heads can use a different scalar streaming reduction.
            batched = cuda_ops::gemv_batched_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(),
                                                  {geometry.warps, 1}, false);
        }
    }
    if (!batched) {
        const auto stride = row_nbytes(DType::Q8_1, K);
        for (int row = 0; row < M; ++row)
            gemv(static_cast<const uint8_t*>(q8) + row * stride, w.ptr(), y + static_cast<size_t>(row) * N,
                 N, K, ctx.stream(), geometry);
    }
    if (observed && batched) observed->batched = true;
    CudaLinearObservation::record(observed, CudaLinearExecution::Dp4a);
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
    return use_fused && !verify && rows >= 2 && rows <= 8 && rows < ctx.mmq_crossover_m() &&
           cols > 0 && cols % 256 == 0 && supports_q8_1_decode(w.dtype) &&
           w.data && reinterpret_cast<uintptr_t>(w.ptr()) % 16 == 0;
}

static bool try_q8_1_linear(CudaContext& ctx, const float* x, const float* res_b,
                            const float* norm_w, float* res_out, const Tensor& w,
                            float* y, int M, int N, int K, float eps, bool use_fused, bool verify, CudaLinearObservation* observed) {
    auto gemv = M == 1 ? decode_gemv(w.dtype) : nullptr;
    auto mmq = M > 1 && M >= ctx.mmq_crossover_m() && (use_fused || verify) ? prefill_mmq(w.dtype) : nullptr;
    const bool batched = N > 0 && use_batched_q8_1(ctx, w, M, K, use_fused, verify);
    if (!gemv && !mmq && !batched) return false;
    auto& arena = ctx.scratch_arena();
    auto mark = arena.mark();
    void* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    cuda_ops::quantize_x_q8_1(x, res_b, norm_w, res_out, q8, M, K, eps, ctx.stream());
    bool launched = true;
    if (gemv) gemv(q8, w.ptr(), y, N, K, ctx.stream(), ctx.preferred_gemv_geometry());
    else if (mmq) cuda_ops::mmq_tuned_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(), ctx.cost_hardware(),
                                          verify ? nullptr : &arena);
    else if (w.dtype == DType::Q5_KA)
        cuda_ops::gemv_batched_q5_ka_q8_1(q8, w.ptr(), y, M, N, K, ctx.stream(), ctx.preferred_gemv_geometry());
    else launched = cuda_ops::gemv_batched_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(),
                                                {ctx.preferred_gemv_geometry().warps, 1}, false);
    if (launched && observed) {
        observed->batched = !gemv && !mmq;
        CudaLinearObservation::record(observed, mmq ? CudaLinearExecution::Int8Tensor : CudaLinearExecution::Dp4a);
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

static bool try_packed_q8_1_linear(CudaContext& ctx, const float* x, const float* norm, const Tensor& w,
                                    float* y, int M, int N, int K, float eps, bool use_fused, bool verify,
                                    CudaLinearObservation* observed, const float* residual = nullptr,
                                    float* residual_out = nullptr) {
    if (!use_fused || verify || w.hadamard_block || M < 1 || M > 8 || ctx.info().sm_major < 8)
        return false;
    bool nibble_grid = false;
    switch (w.dtype) {
        case DType::IQ4_NL:
        case DType::IQ4_XS:
        case DType::MXFP4:
            if (M > 4) return false;
            nibble_grid = true;
            break;
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::Q4_1:
            if (M == 1) return false;
            break;
        // IQ2_M is a GGUF quantization preset, not a tensor dtype. Its IQ2_S
        // and IQ3_S tensors use the same packed path as the other IQ grids.
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ3_S:
            break;
        default: return false;
    }
    // The separate activation pack pays for itself on large cold projections.
    if (K <= 0 || K % dtype_block_size(w.dtype) || N <= 0 ||
        static_cast<size_t>(N) * row_nbytes(w.dtype, K) < (1u << 20)) return false;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    auto* q8 = arena.alloc(static_cast<size_t>(M) * row_nbytes(DType::Q8_1, K));
    cuda_ops::quantize_x_q8_1(x, residual, norm, residual_out, q8, M, K, eps, ctx.stream());
    const int output_rows = nibble_grid || w.dtype == DType::Q4_1 || M >= 6 ? 2 : 1;
    const bool launched = cuda_ops::packed_gemv_q8_1(q8, w.ptr(), w.dtype, y, M, N, K, ctx.stream(),
                                                       {nibble_grid ? 4 : 8, output_rows});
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
                     bool use_fused, bool verify, CudaLinearObservation* observed, bool independent_decode) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, x, nullptr, nullptr, nullptr, w, y, M, N, K, 0.0f, observed)) return;
        for (int row = 0; row < M; ++row)
            dispatch_linear(ctx, x + static_cast<size_t>(row) * K, w, y + static_cast<size_t>(row) * N,
                            1, N, K, use_fused, verify, observed);
        return;
    }
    if (try_packed_q8_1_linear(ctx, x, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed)) return;
    if (is_weight_codec_dtype(w.dtype) || (w.dtype == DType::Q2_K && use_codec_mmq(ctx, M, use_fused && !verify))) {
        codec_linear(ctx, x, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed);
        return;
    }
    if (try_q8_1_linear(ctx, x, nullptr, nullptr, nullptr, w, y, M, N, K, 0.0f, use_fused, verify, observed) ||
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
                             CudaLinearObservation* observed, bool independent_decode) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, x, nullptr, norm_w.ptr<float>(), nullptr, w, y, M, N, K, eps, observed)) return;
        for (int row = 0; row < M; ++row)
            dispatch_rmsnorm_linear(ctx, x + static_cast<size_t>(row) * K, norm_w, w,
                                    y + static_cast<size_t>(row) * N, 1, N, K, eps, use_fused, verify, observed);
        return;
    }
    if (try_packed_q8_1_linear(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, verify, observed)) return;
    if (is_weight_codec_dtype(w.dtype) || (w.dtype == DType::Q2_K && use_codec_mmq(ctx, M, use_fused && !verify))) {
        codec_linear(ctx, x, norm_w.ptr<float>(), w, y, M, N, K, eps, use_fused, verify, observed);
        return;
    }
    if (try_q8_1_linear(ctx, x, nullptr, norm_w.ptr<float>(), nullptr, w, y, M, N, K, eps, use_fused, verify, observed) ||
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
                                 bool verify, CudaLinearObservation* observed, bool independent_decode) {
    if (independent_decode) {
        if (try_independent_q8_1(ctx, a, b, norm_w.ptr<float>(), res_out, w, y, M, N, K, eps, observed)) return;
        for (int row = 0; row < M; ++row) {
            const auto offset = static_cast<size_t>(row) * K;
            dispatch_add_rmsnorm_linear(ctx, a + offset, b + offset, norm_w, w, res_out ? res_out + offset : nullptr,
                y + static_cast<size_t>(row) * N, 1, N, K, eps, use_fused, verify, observed);
        }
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
    if (try_q8_1_linear(ctx, a, b, norm_w.ptr<float>(), res_out, w, y, M, N, K, eps, use_fused, verify, observed) ||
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

void CudaSparseMoELayer::forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused,
                                             int moe_index, int route_pos) const {
    forward_prefill_cuda(ctx, x_in_out, M, use_fused, moe_index, route_pos, true);
}

void CudaSparseMoELayer::forward_prefill_cuda(CudaContext& ctx, Tensor& x_in_out, int M, bool use_fused,
                                             int moe_index, int route_pos, bool allow_grouped, MoeTraceWork* observed,
                                             bool device_routing, float coreset_top_p) const {
    auto& arena = ctx.scratch_arena();
    auto reset = arena.scoped_rewind();
    const int H = cfg.hidden_size, I = cfg.intermediate_size, E = cfg.num_experts, K = cfg.top_k;
    const int gpu_E = cfg.gpu_resident_experts;
    const int borrowed = borrowed_gate_up_w.data ? static_cast<int>(borrowed_gate_up_w.shape[0]) : 0;
    const int base = gpu_E - borrowed;
    if (M <= 0 || H <= 0 || I <= 0 || E <= 0 || K <= 0 || K > E || base < 0 || gpu_E > E ||
        (!expert_to_slot.empty() && expert_to_slot.size() != static_cast<size_t>(E)) ||
        int64_t{M} * std::max({H, E, K}) > INT_MAX - 255)
        throw std::invalid_argument("Invalid CUDA MoE dimensions");
    const auto stream = ctx.stream();
    auto* timing = ctx.moe_timing && moe_index >= 0 ? &ctx.moe_timing->layer(moe_index) : nullptr;
    const bool cold_experts = gpu_E < E;
    const bool packed_decode = cold_experts && M == 1 && MoeDecodeScope::active_for(&ctx);
    const bool cold_only_decode = packed_decode && gpu_E == 0 && !cfg.has_shared_expert;
    Tensor x_norm, topk_idx, topk_w;
    if (packed_decode) {
        // Write the router outputs next to the normalized input so decode needs only one D2H copy.
        const auto packet = cuda_scratch(ctx, {H + 2LL * K});
        x_norm = Tensor::make_contiguous({1, H}, DType::F32, Backend::CUDA);
        topk_w = Tensor::make_contiguous({1, K}, DType::F32, Backend::CUDA);
        topk_idx = Tensor::make_contiguous({1, K}, DType::I32, Backend::CUDA);
        x_norm.data = packet.data;
        topk_w.data = packet.ptr<float>() + H;
        topk_idx.data = packet.ptr<float>() + H + K;
    } else {
        x_norm = cuda_scratch(ctx, {M, H});
    }
    cuda_ops::rmsnorm_f32(x_in_out.ptr<float>(), norm_w.ptr<float>(), x_norm.ptr<float>(), M, H, cfg.rms_norm_eps, stream);
    Tensor router_input = x_norm;
    if (router_scale.data) {
        router_input = cuda_scratch(ctx, {M, H});
        cuda_ops::rmsnorm_f32(x_in_out.ptr<float>(), router_scale.ptr<float>(), router_input.ptr<float>(),
                              M, H, cfg.rms_norm_eps, stream);
    }
    Tensor logits = cuda_scratch(ctx, {M, E});
    cuda_ops::linear_f32(router_input.ptr<float>(), router_w.ptr<float>(), logits.ptr<float>(), M, E, H, stream);
    if (!packed_decode) {
        topk_idx = cuda_scratch(ctx, {M, K}, DType::I32);
        topk_w = cuda_scratch(ctx, {M, K});
    }
    if (coreset_top_p > 0.0f) {
        cuda_ops::moe_topk_router_f32(logits.ptr<float>(), topk_idx.ptr<int>(), topk_w.ptr<float>(),
            E, K, false, stream, nullptr, false, 1.0f, 1, 1, M);
        cuda_ops::moe_coreset_mask_f32(logits.ptr<float>(), topk_idx.ptr<int>(), topk_w.ptr<float>(),
            M, E, K, coreset_top_p, stream);
    }
    cuda_ops::moe_topk_router_f32(logits.ptr<float>(), topk_idx.ptr<int>(), topk_w.ptr<float>(),
        E, K, cfg.norm_topk_prob, stream, router_bias.ptr<float>(), cfg.sigmoid_router,
        cfg.expert_weights_scale, cfg.expert_groups, cfg.expert_groups_used, M);
    if (down_scale.data)
        cuda_ops::scale_moe_routes_f32(topk_w.ptr<float>(), topk_idx.ptr<int>(),
                                       down_scale.ptr<float>(), M * K, stream);
    if (coreset_top_p > 0.0f)
        cuda_ops::moe_skip_zero_routes(topk_idx.ptr<int32_t>(), topk_w.ptr<float>(), M * K, stream);

    float* host_x = nullptr;
    float* host_out = nullptr;
    float* host_weights = nullptr;
    int32_t* host_indices = nullptr;
    int32_t* cold_order = nullptr;
    Tensor moe_out = cuda_scratch(ctx, {M, H});
    const int batch_min = cuda_mmq_prefill_min_rows(ctx);
    const bool tuned_experts = prefill_mmq(gpu_gate_up_w.dtype) && prefill_mmq(gpu_down_w.dtype) &&
        (!gpu_up_w.data || prefill_mmq(gpu_up_w.dtype));
    const auto supports_group = [](const Tensor& w) {
        return !w.hadamard_block && supports_cuda_mmq_prefill(w.dtype);
    };
    bool group_hot = allow_grouped && use_fused && M >= batch_min && base > 0 && topk_idx.numel() <= INT_MAX &&
        H % 256 == 0 && I % 256 == 0 && !gate_scale.data && !up_scale.data &&
        supports_group(gpu_gate_up_w) && supports_group(gpu_down_w) && (!gpu_up_w.data || supports_group(gpu_up_w));
    bool grouped_device = false;
    if (group_hot) {
        cudaStreamCaptureStatus capture;
        FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (tuned_experts && device_routing && capture != cudaStreamCaptureStatusNone && base == E && E <= 65535) {
            grouped_device = cuda_ops::moe_grouped_mmq_f32(x_norm.ptr<float>(), topk_idx.ptr<int32_t>(),
                topk_w.ptr<float>(), d_expert_to_slot.ptr<int32_t>(), gpu_gate_up_w, gpu_up_w, gpu_down_w,
                moe_out.ptr<float>(), M, H, I, K, E, geglu, arena, stream);
        }
        group_hot = capture == cudaStreamCaptureStatusNone;
    }
    const size_t cold_stride = allow_grouped && use_fused ? streamed_expert_stride(*this, ctx, M, batch_min) : 0;
    const bool observe_mapped_routes = observed && borrowed > 0;
    if (packed_decode) {
        const size_t input_bytes = x_norm.nbytes() + topk_w.nbytes() + topk_idx.nbytes();
        host_x = ctx.moe_transfer_buffer(input_bytes + x_norm.nbytes());
        host_weights = host_x + H;
        host_indices = reinterpret_cast<int32_t*>(host_weights + K);
        host_out = reinterpret_cast<float*>(host_indices + K);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_x, x_norm.ptr(), input_bytes, cudaMemcpyDeviceToHost, stream));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.moe_input_ready(), stream));
        if (observed) observed->pcie_d2h_bytes = input_bytes;
    } else if (cold_experts || group_hot || observe_mapped_routes) {
        const size_t cold_bytes = cold_experts ? 2 * x_norm.nbytes() + topk_w.nbytes() : 0;
        const int route_buffers = 1 + (group_hot ? 2 : 0);
        auto* transfer = ctx.moe_transfer_buffer(cold_bytes +
            (route_buffers + (cold_stride != 0)) * topk_idx.nbytes() + 2 * cold_stride);
        if (cold_experts) {
            host_x = transfer;
            host_out = host_x + static_cast<size_t>(M) * H;
            host_weights = host_out + static_cast<size_t>(M) * H;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_x, x_norm.ptr(), x_norm.nbytes(), cudaMemcpyDeviceToHost, stream));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_weights, topk_w.ptr(), topk_w.nbytes(), cudaMemcpyDeviceToHost, stream));
        }
        host_indices = reinterpret_cast<int32_t*>(reinterpret_cast<std::byte*>(transfer) + cold_bytes);
        if (cold_stride) cold_order = host_indices + route_buffers * topk_idx.numel();
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host_indices, topk_idx.ptr(), topk_idx.nbytes(), cudaMemcpyDeviceToHost, stream));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.moe_input_ready(), stream));
        if (observed) observed->pcie_d2h_bytes = topk_idx.nbytes() +
            (cold_experts ? x_norm.nbytes() + topk_w.nbytes() : 0);
    } else if (route_pos >= 0) {
        auto* trace = ctx.moe_route_trace;
        auto* ids = trace->staging(static_cast<size_t>(M) * K);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids, topk_idx.ptr(), topk_idx.nbytes(), cudaMemcpyDeviceToHost, stream));
        ctx.synchronize();
        trace->record(model_layer_index, route_pos, M, K, ids);
    }

    using Clock = std::chrono::steady_clock;
    double grouping_wait_ms = 0.0;
    if (!grouped_device && gpu_E > 0) {
        Tensor scratch_inter = cuda_scratch(ctx, {K, I});
        auto run_hot = [&](const Tensor& gate, const Tensor& up, const Tensor& down, Tensor& out,
                           int first, int count, const int32_t* indices) {
            auto batch_scratch = arena.scoped_rewind();
            const auto row_bytes = scratch_inter.nbytes();
            const auto start = detail::checked_align_up(arena.used(), size_t{256});
            const size_t fit = start <= arena.capacity() ? (arena.capacity() - start) / row_bytes : 0;
            const int batch = static_cast<int>(std::max(size_t{1}, std::min({fit, size_t{65535}, static_cast<size_t>(M)})));
            float* inter = batch > 1 ? static_cast<float*>(arena.alloc(batch * row_bytes)) : scratch_inter.ptr<float>();
            for (int row = 0; row < M; row += batch) {
                const auto hidden_offset = static_cast<size_t>(row) * H;
                const auto route_offset = static_cast<size_t>(row) * K;
                cuda_ops::moe_indexed_swiglu_gemv(
                    x_norm.ptr<float>() + hidden_offset, indices + route_offset, gate.ptr(), gate.dtype,
                    up.data ? up.ptr() : nullptr, up.dtype, down.ptr(), down.dtype, topk_w.ptr<float>() + route_offset,
                    out.ptr<float>() + hidden_offset, inter, H, I, K, count, stream, first,
                    geglu, gate_scale.ptr<float>(), up_scale.ptr<float>(), d_expert_to_slot.ptr<int32_t>(),
                    std::min(batch, M - row));
            }
        };
        auto try_grouped = [&] {
            const auto wait_start = Clock::now();
            FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ctx.moe_input_ready()));
            grouping_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - wait_start).count();
            if (!cold_experts && route_pos >= 0) ctx.moe_route_trace->record(model_layer_index, route_pos, M, K, host_indices);
            const int routes = static_cast<int>(topk_idx.numel());
            auto* ordered_routes = host_indices + routes;
            auto* small_routes = ordered_routes + routes;
            const auto plan = GroupedMoePlan::build({host_indices, static_cast<size_t>(routes)}, M, K, E, base,
                expert_to_slot, batch_min, H, I, arena, ordered_routes, small_routes);
            if (!plan) return false;
            auto grouped_scratch = arena.scoped_rewind();
            auto workspace = plan->workspace(routes, H, I);
            for (size_t i = 0; i + 1 < workspace.size(); ++i)
                workspace[i].data = arena.alloc(workspace[i].nbytes());
            auto& [reordered, remaining, input, gate_up, activated, projected, mmq_scratch] = workspace;
            const auto& offsets = plan->offsets;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(reordered.ptr(), ordered_routes,
                static_cast<size_t>(offsets.back()) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (plan->has_small_routes) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(remaining.ptr(), small_routes, remaining.nbytes(), cudaMemcpyHostToDevice, stream));
                if (observed) observed->pcie_h2d_bytes += remaining.nbytes();
                run_hot(gpu_gate_up_w, gpu_up_w, gpu_down_w, moe_out, 0, base, remaining.ptr<int32_t>());
            } else {
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(moe_out.ptr(), 0, moe_out.nbytes(), stream));
            }
            if (observed) {
                observed->grouped_routes = offsets.back();
                observed->pcie_h2d_bytes += int64_t{offsets.back()} * sizeof(int32_t);
                observed->gpu_bytes += moe_out.nbytes();
            }
            for (int slot = 0; slot < base; ++slot) {
                const int rows = offsets[slot + 1] - offsets[slot];
                if (!rows) continue;
                const auto* route = reordered.ptr<int32_t>() + offsets[slot];
                if (observed) {
                    const auto weight_bytes = (gpu_gate_up_w.nbytes() + gpu_up_w.nbytes() + gpu_down_w.nbytes()) / base;
                    observed->gpu_bytes += weight_bytes + int64_t{rows} *
                        ((7LL * H + 4LL * I) * sizeof(float) + 3 * sizeof(int32_t) +
                         2 * (row_nbytes(DType::Q8_1, H) + row_nbytes(DType::Q8_1, I)));
                }
                const Tensor up = gpu_up_w.data ? gpu_up_w.slice_dim0(slot, 1) : Tensor{};
                project_moe_group(ctx, gpu_gate_up_w.slice_dim0(slot, 1), up, gpu_down_w.slice_dim0(slot, 1),
                    x_norm.ptr<float>(), route, topk_w.ptr<float>(), moe_out.ptr<float>(), rows, H, I, K, geglu,
                    input.ptr<float>(), gate_up.ptr<float>(), activated.ptr<float>(), projected.ptr<float>());
            }
            return true;
        };
        if (base && (!group_hot || !try_grouped()))
            run_hot(gpu_gate_up_w, gpu_up_w, gpu_down_w, moe_out, 0, base, topk_idx.ptr<int32_t>());
        if (borrowed) {
            const auto mark = arena.mark();
            Tensor tail = base ? cuda_scratch(ctx, {M, H}) : moe_out;
            run_hot(borrowed_gate_up_w, borrowed_up_w, borrowed_down_w, tail, base, borrowed, topk_idx.ptr<int32_t>());
            if (base) cuda_ops::add_residual_f32(moe_out.ptr<float>(), tail.ptr<float>(), moe_out.ptr<float>(), M * H, stream);
            arena.reset(mark);
        }
    } else if (!grouped_device && !cold_only_decode) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(moe_out.ptr(), 0, moe_out.nbytes(), stream));
    }

    if (cfg.has_shared_expert) {
        const int width = cfg.shared_intermediate_size;
        Tensor sh_gu = cuda_scratch(ctx, {M, 2 * width});
        dispatch_linear(ctx, x_norm.ptr<float>(), shared_gate_up_w, sh_gu.ptr<float>(), M, 2 * width, H, use_fused);
        Tensor sh_act = cuda_scratch(ctx, {M, width});
        cuda_ops::swiglu_interleaved_f32(sh_gu.ptr<float>(), sh_act.ptr<float>(), M, width, stream);
        Tensor sh_down = cuda_scratch(ctx, {M, H});
        dispatch_linear(ctx, sh_act.ptr<float>(), shared_down_w, sh_down.ptr<float>(), M, H, width, use_fused);
        if (shared_gate_w.data) {
            Tensor shared_logits = cuda_scratch(ctx, {M});
            cuda_ops::linear_f32(x_norm.ptr<float>(), shared_gate_w.ptr<float>(), shared_logits.ptr<float>(), M, 1, H, stream);
            cuda_ops::apply_row_sigmoid_gate_f32(sh_down.ptr<float>(), shared_logits.ptr<float>(), M, H, stream);
        }
        cuda_ops::add_residual_f32(moe_out.ptr<float>(), sh_down.ptr<float>(), moe_out.ptr<float>(), M * H, stream);
    }

    bool admit = dynamic_cache && packed_decode && base > 0;
    if (admit) {
        cudaStreamCaptureStatus capture;
        FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        admit = capture == cudaStreamCaptureStatusNone;
    }
    const auto* mapping = expert_to_slot.empty() ? nullptr : expert_to_slot.data();
    const auto weight_bytes = admit ? (gpu_gate_up_w.nbytes() + (gpu_up_w.data ? gpu_up_w.nbytes() : 0) +
                                        gpu_down_w.nbytes()) / base : 0;
    int cold_cpu_routes = 0;
    if (host_x) {
        if (timing) ctx.moe_timing->begin_gap(*timing, stream);
        const auto wait_start = timing ? Clock::now() : Clock::time_point{};
        // The event covers only the inputs. Hot and shared experts can run while the CPU works.
        if (!group_hot) FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ctx.moe_input_ready()));
        if (route_pos >= 0) ctx.moe_route_trace->record(model_layer_index, route_pos, M, K, host_indices);
        const bool calibrate = admit && ctx.cost_hardware().cpu_q4_gemv_gbps <= 0.0 && measured_cpu_gbps <= 0.0;
        const auto compute_start = timing || calibrate ? Clock::now() : Clock::time_point{};
        const auto remaining = cold_order ? stream_expert_groups(ctx, *this,
            {host_indices, static_cast<size_t>(M) * K}, cold_order,
            reinterpret_cast<uint8_t*>(cold_order + topk_idx.numel()), cold_stride, base, batch_min,
            x_norm.ptr<float>(), topk_w.ptr<float>(), moe_out.ptr<float>(), observed) : std::vector<int32_t>{};
        const auto* cpu_indices = remaining.empty() ? host_indices : remaining.data();
        const auto cpu_mode = ctx.cpu_moe_q8() ? CpuMoeMode::ParallelQ8 : CpuMoeMode::ParallelF32;
        const int cold = cpu_moe_accumulate_layer(&ctx.cpu_workers(), ctx.cpu_moe_workspace(), cpu_gate_up_w,
            cpu_up_w, cpu_down_w, cpu_indices, host_weights, gpu_E, mapping ? 0 : base, M, K, host_x, host_out,
            cpu_mode, geglu,
            cpu_gate_scale.bytes().empty() ? nullptr : cpu_gate_scale.data<float>(),
            cpu_up_scale.bytes().empty() ? nullptr : cpu_up_scale.data<float>(), mapping, cpu_decode_w.get());
        cold_cpu_routes = cold;
        if (calibrate && cold > 0) {
            const double elapsed_ns = std::chrono::duration<double, std::nano>(Clock::now() - compute_start).count();
            if (elapsed_ns > 0.0) measured_cpu_gbps = cold * weight_bytes / elapsed_ns;
        }
        if (timing) {
            ctx.moe_timing->end_gap(*timing, stream);
            timing->hot += M * K - cold;
            timing->cold += cold;
            timing->input_wait_ms += grouping_wait_ms + std::chrono::duration<double, std::milli>(compute_start - wait_start).count();
            timing->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - compute_start).count();
        }
        if (cold > 0) {
            Tensor cold_out = cold_only_decode ? moe_out : cuda_scratch(ctx, {M, H});
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(cold_out.ptr(), host_out, cold_out.nbytes(), cudaMemcpyHostToDevice, stream));
            if (observed) observed->pcie_h2d_bytes += cold_out.nbytes();
            if (!cold_only_decode) {
                if (observed) observed->gpu_bytes += 3 * cold_out.nbytes();
                cuda_ops::add_residual_f32(moe_out.ptr<float>(), cold_out.ptr<float>(), moe_out.ptr<float>(), M * H, stream);
            }
        } else if (cold_only_decode) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(moe_out.ptr(), 0, moe_out.nbytes(), stream));
        }
    } else if (timing) timing->hot += M * K;
    if (observed) {
        if (grouped_device) observed->grouped_routes = int64_t{M} * K;
        if (host_indices) {
            if (!cold_experts && !group_hot) FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ctx.moe_input_ready()));
            for (int i = 0; i < M * K; ++i) {
                const int slot = resident_expert_slot(host_indices[i], E, expert_to_slot);
                if (slot < 0 || slot >= gpu_E) ++observed->cold_routes;
                else if (slot < base) ++observed->hot_routes;
                else ++observed->borrowed_routes;
            }
        } else {
            observed->hot_routes = int64_t{M} * K;
        }
        const auto per_expert = [](const Tensor& gate, const Tensor& up, const Tensor& down, int64_t count) -> int64_t {
            return count ? (gate.nbytes() + up.nbytes() + down.nbytes()) / count : 0;
        };
        const auto indexed = observed->hot_routes - observed->grouped_routes + observed->borrowed_routes;
        observed->gpu_bytes += (observed->hot_routes - observed->grouped_routes) *
                per_expert(gpu_gate_up_w, gpu_up_w, gpu_down_w, base) +
            observed->borrowed_routes * per_expert(borrowed_gate_up_w, borrowed_up_w, borrowed_down_w, borrowed) +
            indexed * (H + 2LL * I) * sizeof(float);
        observed->gpu_bytes += norm_w.nbytes() + router_w.nbytes() + 4 * x_norm.nbytes() +
            2 * logits.nbytes() + topk_idx.nbytes() + topk_w.nbytes();
        if (borrowed && base) observed->gpu_bytes += 3 * moe_out.nbytes();
        if (cpu_down_w.desc.ndim) {
            const auto per_cold = per_expert(cpu_gate_up_w.desc, cpu_up_w.desc, cpu_down_w.desc, cpu_down_w.desc.shape[0]);
            observed->cpu_bytes = cold_cpu_routes * (per_cold + (H + 2LL * I) * sizeof(float)) +
                (cold_cpu_routes ? moe_out.nbytes() : 0);
        }
        if (cfg.has_shared_expert) observed->gpu_bytes += shared_gate_up_w.nbytes() + shared_down_w.nbytes() +
            4 * moe_out.nbytes() + 6LL * M * cfg.shared_intermediate_size * sizeof(float);
    }
    if (router_scale.data)
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(x_in_out.ptr(), moe_out.ptr(), moe_out.nbytes(),
                                            cudaMemcpyDeviceToDevice, stream));
    else
        cuda_ops::add_residual_f32(x_in_out.ptr<float>(), moe_out.ptr<float>(), x_in_out.ptr<float>(), M * H, stream);

    if (admit) {
        auto hw = ctx.cost_hardware();
        if (hw.pcie_h2d_gbps <= 0.0) hw.pcie_h2d_gbps = measured_h2d_gbps;
        if (hw.cpu_q4_gemv_gbps <= 0.0) hw.cpu_q4_gemv_gbps = measured_cpu_gbps;
        const auto move = dynamic_cache->observe({host_indices, static_cast<size_t>(K)}, expert_to_slot,
                                                  hw, weight_bytes, gpu_up_w.data ? 3 : 2);
        if (move) {
            auto upload = [&](const HostTensor& source, const Tensor& dest) {
                if (!dest.data) return;
                const auto bytes = source.bytes();
                const size_t unit = bytes.size() / E;
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest.ptr<uint8_t>() + unit * move->slot,
                    bytes.data() + unit * move->expert, unit, cudaMemcpyHostToDevice, stream));
            };
            // The current token's hot kernels precede the overwrite on this same stream.
            upload(cpu_gate_up_w, gpu_gate_up_w);
            upload(cpu_up_w, gpu_up_w);
            upload(cpu_down_w, gpu_down_w);
            if (observed) observed->pcie_h2d_bytes += weight_bytes + d_expert_to_slot.nbytes();
            dynamic_cache->commit(*move, expert_to_slot, weight_bytes);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_expert_to_slot.ptr(), expert_to_slot.data(),
                d_expert_to_slot.nbytes(), cudaMemcpyHostToDevice, stream));
        }
    }
}


}  // namespace fusionrt
#endif
