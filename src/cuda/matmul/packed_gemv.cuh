#pragma once

namespace fusionrt::cuda_ops {
namespace {

template<DType Type>
__device__ unsigned packed_gemv_word(const uint8_t* w, int group, int word) {
    using Basis = IntegerWeightBasis<Type>;
    if constexpr (Type == DType::Q4_0) {
        const auto bytes = codec_detail::le32(w + 2 + 4 * (word % 4));
        const auto q = (bytes >> (4 * (word / 4))) & 0x0f0f0f0fu;
        return (q + 0x78787878u) ^ 0x80808080u;
    } else if constexpr (Type == DType::Q8_0) {
        return codec_detail::le32(w + 2 + 4 * word);
    } else {
        return Basis::decode_word(w, group * 8 + word);
    }
}

// A lane owns eight weights within one scale group. Apply the scale once
// after both DP4A terms, and keep those weights live across activation rows.
template<DType Type, int Batch, int Outputs>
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
        int2 q[Outputs];
        IntegerWeightGroup p[Outputs];
        #pragma unroll
        for (int r = 0; r < Outputs; ++r) {
            if (n + r >= N) continue;
            const auto* src = block + r * stride;
            q[r] = make_int2(static_cast<int>(packed_gemv_word<Type>(src, sub, word)),
                             static_cast<int>(packed_gemv_word<Type>(src, sub, word + 1)));
            p[r] = Basis::group_params(src, 32 * sub + 4 * word);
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
                const int dot = __dp4a(q[r].y, aq.y, __dp4a(q[r].x, aq.x, 0));
                sum[r][m] = fmaf(p[r].scale * d, dot, sum[r][m]);
                if constexpr (Basis::kAffine) {
                    if (word % (Basis::kMmqScaleSize / 4) == 0)
                        sum[r][m] = fmaf(p[r].offset, s, sum[r][m]);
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
            cudaStream_t stream, GemvGeometry geometry) {
    const int warps = geometry.warps == 8 ? 8 : 4;
    auto batch = [&]<int Batch> {
        if (geometry.rows_per_warp == 2)
            k_packed_gemv_q8_1<Type, Batch, 2><<<1 + (N - 1) / (2 * warps), warps * 32, 0, stream>>>(x, w, y, M, N, K);
        else
            k_packed_gemv_q8_1<Type, Batch, 1><<<1 + (N - 1) / warps, warps * 32, 0, stream>>>(x, w, y, M, N, K);
    };
    if (M == 1) batch.template operator()<1>();
    else if (M == 2) batch.template operator()<2>();
    else if (M <= 4) batch.template operator()<4>();
    else batch.template operator()<8>();
}

}  // namespace

#define FUSIONRT_PACKED_GEMV_FORMATS(X) \
    X(Q2_K) X(Q3_K) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) \
    X(IQ4_NL) X(IQ4_XS) X(MXFP4) X(TQ1_0) X(TQ2_0) X(Q4_0) X(Q4_1) X(Q8_0)

bool supports_packed_gemv_q8_1(DType type) {
    switch (type) {
#define FUSIONRT_PACKED_GEMV_CASE(type) case DType::type: return true;
        FUSIONRT_PACKED_GEMV_FORMATS(FUSIONRT_PACKED_GEMV_CASE)
#undef FUSIONRT_PACKED_GEMV_CASE
        default: return false;
    }
}

bool packed_gemv_q8_1(const void* x, const void* w, DType type, float* y,
                      int M, int N, int K, cudaStream_t stream, GemvGeometry geometry) {
    if (!x || !w || !y || reinterpret_cast<uintptr_t>(x) % alignof(BlockQ8_1) != 0 ||
        M <= 0 || M > 8 || N <= 0 || K <= 0 || K % dtype_block_size(type)) return false;
    auto launch = [&]<DType F> {
        launch_packed_gemv<F>(static_cast<const BlockQ8_1*>(x), static_cast<const uint8_t*>(w), y, M, N, K, stream, geometry);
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
