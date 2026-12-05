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
__device__ __forceinline__ unsigned packed_gemv_word(const uint8_t* w, int group, int word) {
    using Basis = IntegerWeightBasis<Type>;
    if constexpr (Basis::kNibbleGrid) {
        return packed_nibble_grid<Type>(Basis::nibble_word(w, group * 8 + word));
    } else {
        return Basis::decode_word(w, group * 8 + word);
    }
}

struct PackedGemvBasis {
    int2 q;
    IntegerWeightGroup p;
};

__device__ __forceinline__ unsigned nvfp4_decode_word(unsigned bytes, unsigned shift) {
    const unsigned nibs = (bytes >> shift) & 0x0f0f0f0fu;
    const unsigned sel = (nibs & 0x07u) | ((nibs >> 4) & 0x0070u) |
                         ((nibs >> 8) & 0x0700u) | ((nibs >> 12) & 0x7000u);
    const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const unsigned mask = ((nibs >> 3) & 0x01010101u) * 255u;
    return (pos & ~mask) | (neg & mask);
}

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
    } else if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) && Alignment >= 4) {
        const unsigned* qp = reinterpret_cast<const unsigned*>(src + 4 + sub * 16 + (word / 4) * 8);
        const unsigned b0 = __ldg(qp);
        const unsigned b1 = __ldg(qp + 1);
        const unsigned shift = (word / 2 % 2) * 4;
        lo = nvfp4_decode_word(b0, shift);
        hi = nvfp4_decode_word(b1, shift);
        const unsigned scales_u32 = __ldg(reinterpret_cast<const unsigned*>(src));
        const uint8_t s8 = static_cast<uint8_t>((scales_u32 >> (8 * (sub * 2 + (word >> 2)))) & 0xffu);
        float d = codec_detail::nvfp4_scale(s8);
        if constexpr (Type == DType::NVFP4_SCALED) d *= __ldg(reinterpret_cast<const float*>(src + 36));
        p = {d};
    } else {
        lo = packed_gemv_word<Type>(src, sub, word);
        hi = packed_gemv_word<Type>(src, sub, word + 1);
        p = Basis::group_params(src, 32 * sub + 4 * word);
    }
    return {make_int2(static_cast<int>(lo), static_cast<int>(hi)), p};
}

}  // namespace

#define FUSIONRT_PACKED_GEMV_FORMATS(X) \
    X(Q2_K) X(Q3_K) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) \
    X(IQ4_NL) X(IQ4_XS) X(MXFP4) X(TQ1_0) X(TQ2_0) X(Q4_0) X(Q4_1) X(Q8_0) \
    X(NVFP4) X(NVFP4_SCALED)

#define FUSIONRT_MOE_Q8_1_FORMATS(X) \
    FUSIONRT_PACKED_GEMV_FORMATS(X) \
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q4_A) X(Q6_A) X(Q8_A) X(Q4_KA)

}  // namespace fusionrt::cuda_ops
