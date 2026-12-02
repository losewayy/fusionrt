#pragma once

#include "fusionrt/weight_codec.h"

namespace fusionrt::cuda_ops::iq_basis {

template<DType Type>
inline constexpr bool supported = Type == DType::IQ2_XXS || Type == DType::IQ2_XS || Type == DType::IQ2_S ||
                                  Type == DType::IQ3_XXS || Type == DType::IQ3_S;

template<class Codec>
inline constexpr DType format_of = DType::F32;
template<DType Type>
inline constexpr DType format_of<WeightCodec<Type>> = Type;

template<DType Type>
inline constexpr bool has_aux = Type == DType::IQ2_XXS || Type == DType::IQ3_XXS;

// IQ blocks and the multi-byte fields below are even-sized, but packed views
// may start at an odd address. GEMV specializes on base alignment at launch;
// MMQ shares one alignment predicate for all the fields in a tile.
template<int Alignment>
__device__ __forceinline__ unsigned load_u16(const uint8_t* p, bool even) {
    if constexpr (Alignment != 1) {
        if (Alignment == 2 || even) return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return codec_detail::le16(p);
}

template<DType Type>
__device__ __forceinline__ const uint8_t* aux_ptr(const uint8_t* b, int sub) {
    static_assert(has_aux<Type>);
    if constexpr (Type == DType::IQ2_XXS) return b + 6 + 8 * sub;
    else return b + 66 + 4 * sub;
}

__device__ __forceinline__ unsigned signed_word(unsigned grid, unsigned signs) {
    // Replicate four sign bits into four bytes, then negate each signed byte
    // independently. All IQ grid magnitudes are nonzero and below 128.
    const unsigned ones = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return (grid ^ (ones * 255u)) + ones;
}

template<DType Type, int Alignment>
__device__ __forceinline__ uint2 decode_pair(const uint8_t* b, int sub, int pair, bool even, unsigned aux = 0) {
    using namespace codec_detail;
    static_assert(supported<Type>);
    unsigned lo, hi, signs;
    // Use the read-only cache for the divergent grid indices. Constant memory
    // serializes distinct addresses in a warp; a shared LUT would have bank
    // conflicts as well as a per-CTA setup cost. Only the sign parity is computed.
    if constexpr (Type == DType::IQ2_XXS || Type == DType::IQ2_XS || Type == DType::IQ2_S) {
        uint64_t grid;
        if constexpr (Type == DType::IQ2_XXS) {
            grid = __ldg(iq2xxs_grid + b[2 + 8 * sub + pair]);
        } else if constexpr (Type == DType::IQ2_XS) {
            const unsigned code = load_u16<Alignment>(b + 2 + 8 * sub + 2 * pair, even);
            grid = __ldg(iq2xs_grid + (code & 511u));
            signs = code >> 9;
        } else {
            const int i = 4 * sub + pair;
            grid = __ldg(iq2s_grid + (b[2 + i] | (((b[66 + sub] >> (2 * pair)) & 3u) << 8)));
            signs = b[34 + i];
        }
        lo = static_cast<unsigned>(grid);
        hi = static_cast<unsigned>(grid >> 32);
    } else {
        const unsigned ids = load_u16<Alignment>(b + 2 + 8 * sub + 2 * pair, even);
        if constexpr (Type == DType::IQ3_XXS) {
            lo = __ldg(iq3xxs_grid + (ids & 255u));
            hi = __ldg(iq3xxs_grid + (ids >> 8));
        } else {
            const unsigned high = b[66 + sub] >> (2 * pair);
            lo = __ldg(iq3s_grid + ((ids & 255u) | ((high & 1u) << 8)));
            hi = __ldg(iq3s_grid + ((ids >> 8) | ((high & 2u) << 7)));
            signs = b[74 + 4 * sub + pair];
        }
    }
    if constexpr (has_aux<Type>) signs = (aux >> (7 * pair)) & 127u;
    if constexpr (has_aux<Type> || Type == DType::IQ2_XS) signs |= (__popc(signs) & 1u) << 7;
    return make_uint2(signed_word(lo, signs), signed_word(hi, signs >> 4));
}

template<DType Type, int Alignment>
__device__ __forceinline__ unsigned load_aux(const uint8_t* b, int sub, bool even) {
    if constexpr (has_aux<Type>) {
        const auto* p = aux_ptr<Type>(b, sub);
        return load_u16<Alignment>(p, even) | (load_u16<Alignment>(p + 2, even) << 16);
    } else return 0;
}

template<DType Type>
__device__ __forceinline__ unsigned scale_bits(const uint8_t* b, int sub) {
    if constexpr (Type == DType::IQ2_XS) return b[66 + sub];
    else if constexpr (Type == DType::IQ2_S) return b[74 + sub];
    else if constexpr (Type == DType::IQ3_S) return b[106 + sub / 2] >> (4 * (sub % 2));
    else return 0;  // The XXS scale comes from the sign word.
}

template<DType Type>
__device__ __forceinline__ float scale(float d, unsigned bits) {
    const unsigned nibble = bits & 15u;
    if constexpr (Type == DType::IQ3_S) return d * (1 + 2 * nibble);
    else return d * (0.5f + nibble) * (Type == DType::IQ3_XXS ? 0.5f : 0.25f);
}

}  // namespace fusionrt::cuda_ops::iq_basis
