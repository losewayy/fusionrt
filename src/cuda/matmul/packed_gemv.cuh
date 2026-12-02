#pragma once

#include "iq_decode_gemv.cuh"

namespace fusionrt::cuda_ops {
namespace {

// DP4A and PRMT are available on all of the backend's supported architectures.
// Map four nibble indices through two register-resident eight-byte tables.
template<DType Type>
__device__ __forceinline__ unsigned packed_nibble_grid(unsigned q) {
    const unsigned select = (q & 7u) | ((q >> 4) & 0x70u) | ((q >> 8) & 0x700u) | ((q >> 12) & 0x7000u);
    const unsigned mask = ((q & 0x08080808u) >> 3) * 255u;
    unsigned lo, hi;
    if constexpr (Type == DType::MXFP4) {
        lo = __byte_perm(0x03020100u, 0x0c080604u, select);
        hi = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, select);
    } else {
        lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, select);
        hi = __byte_perm(0x26190d01u, 0x71594535u, select);
    }
    return (mask & hi) | (~mask & lo);
}

template<DType Type>
__device__ unsigned packed_gemv_word(const uint8_t* w, int group, int word) {
    using Basis = IntegerWeightBasis<Type>;
    if constexpr (Type == DType::Q4_0) {
        const auto bytes = codec_detail::le32(w + 2 + 4 * (word % 4));
        const auto q = (bytes >> (4 * (word / 4))) & 0x0f0f0f0fu;
        return (q + 0x78787878u) ^ 0x80808080u;
    } else if constexpr (Type == DType::Q8_0) {
        return codec_detail::le32(w + 2 + 4 * word);
    } else if constexpr (Basis::kNibbleGrid) {
        return packed_nibble_grid<Type>(Basis::nibble_word(w, group * 8 + word));
    } else {
        return Basis::decode_word(w, group * 8 + word);
    }
}

struct PackedGemvBasis {
    int2 q;
    IntegerWeightGroup p;
};

template<DType Type, int Alignment>
__device__ __forceinline__ PackedGemvBasis packed_gemv_basis(const uint8_t* src, int sub, int word) {
    using Basis = IntegerWeightBasis<Type>;
    unsigned lo, hi;
    IntegerWeightGroup p;
    if constexpr (iq_basis::supported<Type>) {
        const unsigned aux = iq_basis::load_aux<Type, Alignment>(src, sub, false);
        const auto q = iq_basis::decode_pair<Type, Alignment>(src, sub, word / 2, false, aux);
        lo = q.x;
        hi = q.y;
        const float d = codec_detail::half_bits(iq_basis::load_u16<Alignment>(src, false));
        unsigned bits;
        if constexpr (iq_basis::has_aux<Type>) bits = aux >> 28;
        else bits = iq_basis::scale_bits<Type>(src, sub);
        if constexpr (Basis::kMmqScaleSize == 16) bits >>= 4 * (word / 4);
        p = {iq_basis::scale<Type>(d, bits)};
    } else {
        lo = packed_gemv_word<Type>(src, sub, word);
        hi = packed_gemv_word<Type>(src, sub, word + 1);
        p = Basis::group_params(src, 32 * sub + 4 * word);
    }
    return {make_int2(static_cast<int>(lo), static_cast<int>(hi)), p};
}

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
            cudaStream_t stream, GemvGeometry geometry) {
    const int warps = geometry.warps == 8 ? 8 : 4;
    if constexpr (iq_basis::supported<Type>) {
        // A single-token warp streams one weight row; output pairing is
        // reserved for the generic path that shares weights across tokens.
        if (M == 1 && reinterpret_cast<uintptr_t>(w) % 2 == 0) {
            k_iq_stream_gemv<Type><<<1 + (N - 1) / warps, warps * 32, 0, stream>>>(
                x, w, y, N, K / WeightCodec<Type>::kBlockSize);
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
            }
            k_packed_gemv_q8_1<Type, Batch, Outputs, 1><<<blocks, warps * 32, 0, stream>>>(x, w, y, M, N, K);
        };
        if (geometry.rows_per_warp == 2) run.template operator()<2>();
        else run.template operator()<1>();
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
