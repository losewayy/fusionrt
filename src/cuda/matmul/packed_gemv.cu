#include "iq_decode_gemv.cuh"
#include "packed_gemv_basis.cuh"

namespace fusionrt::cuda_ops {
namespace {

// A lane owns eight weights within one scale group. Apply the scale once
// after both DP4A terms, and keep those weights live across activation rows.
template<DType Type, int Batch, int Outputs, int Alignment>
__global__ void k_packed_gemv_q8_1(const BlockQ8_1* __restrict__ x, const uint8_t* __restrict__ weight,
                                 float* __restrict__ y, int M, int N, int K) {
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    const int lane = threadIdx.x % 32;
    const int word = (lane % 4) * 2;
    const int n = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Outputs;
    if (n >= N) return;
    const int groups = K / 32;
    const auto stride = int64_t{K / Basis::kBlockSize} * Basis::kBlockBytes;
    const auto* w = weight + n * stride;
    float sum[Outputs][Batch]{};
    for (int g = lane / 4; g < groups; g += 8) {
        const int sub = g % block_groups;
        const auto* block = w + (g / block_groups) * Basis::kBlockBytes;
        PackedGemvBasis weights[Outputs];
        #pragma unroll
        for (int r = 0; r < Outputs; ++r) {
            if (n + r >= N) continue;
            weights[r] = packed_gemv_basis<Type, Alignment>(block + r * stride, sub, word);
        }
        #pragma unroll
        for (int m = 0; m < Batch; ++m) {
            if (m >= M) break;
            const auto* a = x + int64_t{m} * groups + g;
            const int2 aq = __ldg(reinterpret_cast<const int2*>(a->qs + word));
            const float d = __ldg(&a->d);
            float s = 0.f;
            if constexpr (Basis::kAffine) {
                if constexpr (Basis::kMmqScaleSize == 16) {
                    if (word == 0) s = __ldg(&a->s_lo);
                    if (word == 4) s = __ldg(&a->s_hi);
                } else if (word == 0) s = __ldg(&a->s_all);
            }
            #pragma unroll
            for (int r = 0; r < Outputs; ++r) {
                if (n + r >= N) continue;
                const auto& [q, p] = weights[r];
                const int dot = __dp4a(q.y, aq.y, __dp4a(q.x, aq.x, 0));
                sum[r][m] = fmaf(p.scale * d, dot, sum[r][m]);
                if constexpr (Basis::kAffine) {
                    if (word % (Basis::kMmqScaleSize / 4) == 0)
                        sum[r][m] = fmaf(p.offset, s, sum[r][m]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Outputs; ++r) {
        if (n + r >= N) continue;
        #pragma unroll
        for (int m = 0; m < Batch; ++m) {
            if (m >= M) break;
            float f = sum[r][m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) f += __shfl_down_sync(0xffffffffu, f, off);
            if (lane == 0) y[int64_t{m} * N + n + r] = f;
        }
    }
}

template<DType Type>
void launch_packed_gemv(const BlockQ8_1* x, const uint8_t* w, float* y, int M, int N, int K,
            cudaStream_t stream, GemvGeometry geometry, bool decode_order) {
    const int warps = geometry.warps == 8 ? 8 : 4;
    if constexpr (iq_basis::supported<Type>) {
        if (M >= 1 && M <= 8) {
            const int kblocks = K / WeightCodec<Type>::kBlockSize;
            const bool aligned2 = reinterpret_cast<uintptr_t>(w) % 2 == 0;
            // On low-bpw IQ formats (IQ2_*), Tensor Core MMA overtakes SIMT DP4A
            // at M>=3; on higher-bpw IQ3_*, SIMT stays bandwidth-bound up to M=5.
            constexpr int kMmaMinM = (Type == DType::IQ3_S || Type == DType::IQ3_XXS) ? 6 : 3;
            // MMA groups products differently. Even a few ulps can change the
            // next Q8_1 block and eventually the token selected during verification.
            if (decode_order || M < kMmaMinM) {
                auto run_iq = [&]<int Batch>() {
                    constexpr int outputs = Type == DType::IQ2_S && Batch > 1 ? 2 : 1;
                    const int blocks = 1 + (N - 1) / (warps * outputs);
                    if (aligned2)
                        k_iq_stream_gemv<Type, Batch, 2, outputs><<<blocks, warps * 32, 0, stream>>>(
                            x, w, y, N, kblocks);
                    else
                        k_iq_stream_gemv<Type, Batch, 1, outputs><<<blocks, warps * 32, 0, stream>>>(
                            x, w, y, N, kblocks);
                };
                if (M == 1) run_iq.template operator()<1>();
                else if (M == 2) run_iq.template operator()<2>();
                else if (M == 3) run_iq.template operator()<3>();
                else if (M == 4) run_iq.template operator()<4>();
                else if (M == 5) run_iq.template operator()<5>();
                else if (M == 6) run_iq.template operator()<6>();
                else if (M == 7) run_iq.template operator()<7>();
                else run_iq.template operator()<8>();
                return;
            }
            const int blocks = (N + 15) / 16;
            if (aligned2)
                k_iq_mma_verify<Type, 2><<<blocks, 128, 0, stream>>>(x, w, y, M, N, kblocks);
            else
                k_iq_mma_verify<Type, 1><<<blocks, 128, 0, stream>>>(x, w, y, M, N, kblocks);
            return;
        }
    }
    auto batch = [&]<int Batch> {
        auto run = [&]<int Outputs>() {
            const int blocks = 1 + (N - 1) / (Outputs * warps);
            if constexpr (iq_basis::supported<Type>) {
                static_assert(IntegerWeightBasis<Type>::kBlockBytes % 2 == 0);
                if (reinterpret_cast<uintptr_t>(w) % 2 == 0) {
                    k_packed_gemv_q8_1<Type, Batch, Outputs, 2><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
                    return;
                }
            } else if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                                 IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
                if (reinterpret_cast<uintptr_t>(w) % 4 == 0) {
                    k_packed_gemv_q8_1<Type, Batch, Outputs, 4><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
                    return;
                }
            }
            k_packed_gemv_q8_1<Type, Batch, Outputs, 1><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
        };
        if (geometry.rows_per_warp == 2) run.template operator()<2>();
        else run.template operator()<1>();
    };
    switch (M) {
        case 1: batch.template operator()<1>(); break;
        case 2: batch.template operator()<2>(); break;
        case 3: batch.template operator()<3>(); break;
        case 4: batch.template operator()<4>(); break;
        case 5: batch.template operator()<5>(); break;
        case 6: batch.template operator()<6>(); break;
        case 7: batch.template operator()<7>(); break;
        default: batch.template operator()<8>(); break;
    }
}

}  // namespace

bool supports_packed_gemv_q8_1(DType type) {
    switch (type) {
#define FUSIONRT_PACKED_GEMV_CASE(type) case DType::type: return true;
        FUSIONRT_PACKED_GEMV_FORMATS(FUSIONRT_PACKED_GEMV_CASE)
#undef FUSIONRT_PACKED_GEMV_CASE
        default: return false;
    }
}

bool packed_gemv_q8_1(const void* x, const void* w, DType type, float* y,
                      int M, int N, int K, cudaStream_t stream, GemvGeometry geometry, bool decode_order) {
    if (!x || !w || !y || reinterpret_cast<uintptr_t>(x) % alignof(BlockQ8_1) != 0 ||
        M <= 0 || M > 8 || N <= 0 || K <= 0 || K % dtype_block_size(type)) return false;
    auto launch = [&]<DType F> {
        launch_packed_gemv<F>(static_cast<const BlockQ8_1*>(x), static_cast<const uint8_t*>(w), y, M, N, K, stream, geometry, decode_order);
        return true;
    };
    switch (type) {
#define FUSIONRT_PACKED_GEMV_CASE(type) case DType::type: return launch.template operator()<DType::type>();
        FUSIONRT_PACKED_GEMV_FORMATS(FUSIONRT_PACKED_GEMV_CASE)
#undef FUSIONRT_PACKED_GEMV_CASE
        default: return false;
    }
}
#undef FUSIONRT_PACKED_GEMV_FORMATS

}  // namespace fusionrt::cuda_ops
