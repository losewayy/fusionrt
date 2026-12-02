#pragma once

#include "../cuda_common.cuh"
#include "iq_weight_pair.cuh"

namespace fusionrt::cuda_ops {
namespace {

// Two adjacent codebook pairs are one K16 dot. Load the activation in one
// vector and keep the four DP4A terms in integer registers until scaling.
__device__ __forceinline__ int iq_dot16(uint2 lo, uint2 hi, uint4 a) {
    const auto dot = [](unsigned q, unsigned x, int acc) {
        return __dp4a(static_cast<int>(q), static_cast<int>(x), acc);
    };
    return dot(hi.y, a.w, dot(hi.x, a.z, dot(lo.y, a.y, dot(lo.x, a.x, 0))));
}

template<DType Type>
__device__ __forceinline__ uint2 iq_s_pair(unsigned ids, unsigned high, unsigned signs) {
    using iq_basis::signed_word;
    using namespace codec_detail;
    if constexpr (Type == DType::IQ2_S) {
        const uint64_t grid = __ldg(iq2s_grid + ((ids & 255u) | ((high & 3u) << 8)));
        return {signed_word(static_cast<unsigned>(grid), signs), signed_word(static_cast<unsigned>(grid >> 32), signs >> 4)};
    } else {
        static_assert(Type == DType::IQ3_S);
        const unsigned lo = __ldg(iq3s_grid + ((ids & 255u) | ((high & 1u) << 8)));
        const unsigned hi = __ldg(iq3s_grid + (((ids >> 8) & 255u) | ((high & 2u) << 7)));
        return {signed_word(lo, signs), signed_word(hi, signs >> 4)};
    }
}

template<DType Type>
__device__ __forceinline__ int iq_decode_dot16(const uint8_t* b, int sub, int pair, unsigned aux, uint4 a) {
    using iq_basis::load_u16;
    if constexpr (Type == DType::IQ2_S || Type == DType::IQ3_S) {
        constexpr bool iq2 = Type == DType::IQ2_S;
        unsigned ids;
        if constexpr (iq2) ids = load_u16<2>(b + 2 + 4 * sub + pair, true);
        else {
            // Consecutive K256 blocks alternate between 0- and 2-mod-4 base
            // alignment. Two natural halfword loads cover the four indices.
            const auto* p = b + 2 + 8 * sub + 2 * pair;
            ids = load_u16<2>(p, true) | (load_u16<2>(p + 2, true) << 16);
        }
        const unsigned signs = load_u16<2>(b + (iq2 ? 34 : 74) + 4 * sub + pair, true);
        const unsigned high = b[66 + sub] >> (2 * pair);
        const auto lo = iq_s_pair<Type>(ids, high, signs);
        const auto hi = iq_s_pair<Type>(ids >> (iq2 ? 8 : 16), high >> 2, signs >> 8);
        return iq_dot16(lo, hi, a);
    } else {
        return iq_dot16(iq_basis::decode_pair<Type, 2>(b, sub, pair, true, aux),
                        iq_basis::decode_pair<Type, 2>(b, sub, pair + 1, true, aux), a);
    }
}

template<DType Type>
__global__ void k_iq_stream_gemv(const BlockQ8_1* __restrict__ x, const uint8_t* __restrict__ w,
                                 float* __restrict__ y, int N, int blocks) {
    using Codec = WeightCodec<Type>;
    constexpr int bytes = Codec::kBlockBytes;
    constexpr bool k32 = Type == DType::IQ3_S;
    constexpr int lanes = k32 ? 8 : 16;
    static_assert(Codec::kBlockSize == 256 && bytes % 2 == 0);
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= N) return;
    const int lane = threadIdx.x % 32;
    const int sub = (lane % lanes) / (lanes / 8);
    const int pair = k32 ? 0 : 2 * (lane % 2);
    const auto* weight = w + int64_t{row} * blocks * bytes;
    float sum = 0.0f;
    // Stream two or four K256 blocks per warp iteration, with one warp per
    // output. Unlike the multi-token path, there is no runtime batch or
    // group-to-block division in the inner loop.
    #pragma unroll 1
    for (int k = lane / lanes; k < blocks; k += 32 / lanes) {
        const auto* b = weight + k * bytes;
        const auto* a = x + 8 * k + sub;
        const auto* q = reinterpret_cast<const uint4*>(a->qs);
        const unsigned aux = iq_basis::load_aux<Type, 2>(b, sub, true);
        int dot = iq_decode_dot16<Type>(b, sub, pair, aux, __ldg(q + pair / 2));
        if constexpr (k32) dot += iq_decode_dot16<Type>(b, sub, 2, aux, __ldg(q + 1));
        unsigned sc;
        if constexpr (iq_basis::has_aux<Type>) sc = aux >> 28;
        else sc = iq_basis::scale_bits<Type>(b, sub);
        if constexpr (Codec::kMmqScaleSize == 16) sc >>= 2 * pair;
        const float base = codec_detail::half_bits(iq_basis::load_u16<2>(b, true));
        sum += iq_basis::scale<Type>(base, sc) * (__ldg(&a->d) * dot);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[row] = sum;
}

}  // namespace
}  // namespace fusionrt::cuda_ops
