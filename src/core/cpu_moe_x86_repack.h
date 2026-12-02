#pragma once

#include "cpu_moe_x86_k.h"

namespace fusionrt::cpu_moe_repack {
namespace {
using namespace cpu_moe_x86;

template<DType Type>
const int8_t* nibble_grid() {
    if constexpr (Type == DType::IQ4_XS) return WeightCodec<Type>::nibble_grid();
    else return grid<Type>;
}

template<bool High>
__m256i nibbles(__m256i packed) {
    return _mm256_and_si256(High ? _mm256_srli_epi16(packed, 4) : packed, _mm256_set1_epi8(15));
}

inline __m256i load_codes(const uint8_t* w) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(w));
}

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

template<DType Type>
struct RepackedDecode256 {
    static FUSIONRT_MOE_INLINE auto pair(const uint8_t* w) {
        const auto table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(nibble_grid<Type>())));
        const auto p = load_codes(w);
        return std::array{_mm256_shuffle_epi8(table, nibbles<false>(p)),
                          _mm256_shuffle_epi8(table, nibbles<true>(p))};
    }

    template<int First>
    static FUSIONRT_MOE_INLINE auto load(const uint8_t* w) {
        const auto lo = pair(w + First * 16), hi = pair(w + (First + 2) * 16);
        return std::array{lo[0], lo[1], hi[0], hi[1]};
    }

    static __m256i dot(__m256i w, const CpuQ8Small& x) {
        // Even IQ4_XS's largest magnitude is 127: two products fit in int16.
        return dot_three_bit<false>(_mm256_abs_epi8(w), _mm256_sign_epi8(load_bytes(x.values), w));
    }

    static FUSIONRT_MOE_INLINE __m256i dot4(const std::array<__m256i, 4>& w, const CpuQ8Small* x) {
        return reduce_four_groups(dot(w[0], x[0]), dot(w[1], x[1]), dot(w[2], x[2]), dot(w[3], x[3]));
    }

    static std::array<int, 2> dot_pair(const std::array<__m256i, 2>& w, const CpuQ8Small* x) {
        return {horizontal_sum(dot(w[0], x[0])), horizontal_sum(dot(w[1], x[1]))};
    }
};

template<DType Type, class Decode>
struct RepackedSmall {
    using Activation = CpuQ8Small;
    template<int Rows>
    static void run(const uint8_t* w, const CpuQ8Small* const* x, int cols, float* out) {
        if constexpr (Type == DType::IQ4_XS) {
            const auto* meta = w + cols / 2;
            float accum[Rows]{};
            for (int b = 0; b < cols / 256; ++b, w += kCodes, meta += metadata_bytes(Type)) {
                const float d = repacked_half(meta);
                for (int g = 0; g < 8; g += 2) {
                    const auto pair = Decode::pair(w + g * 16);
                    const float lo = d * codec_detail::signed_byte(meta[2 + g]);
                    const float hi = d * codec_detail::signed_byte(meta[3 + g]);
                    for (int r = 0; r < Rows; ++r) {
                        const auto* a = x[r] + 8 * b + g;
                        const auto sums = Decode::dot_pair(pair, a);
                        accum[r] += (lo * a[0].scale) * static_cast<float>(sums[0]);
                        accum[r] += (hi * a[1].scale) * static_cast<float>(sums[1]);
                    }
                }
            }
            std::copy_n(accum, Rows, out);
        } else {
            three_bit_q8_rows<Type, Decode, Rows, true>(w, x, cols, out);
        }
    }
};

struct RepackedQ4Avx2 {
    using Vec = __m256i;
    struct Pair { Vec lo, hi, scale_lo, scale_hi; };
    static int sum(Vec v) { return horizontal_sum(v); }
    static FUSIONRT_MOE_INLINE Pair pair(const uint8_t* w, const uint8_t* scales) {
        const auto p = load_codes(w);
        return {nibbles<false>(p), nibbles<true>(p), _mm256_set1_epi16(scales[0]), _mm256_set1_epi16(scales[1])};
    }
    static FUSIONRT_MOE_INLINE Vec accumulate(Vec sum, const Pair& p, const int8_t* x) {
        const auto lo = _mm256_madd_epi16(_mm256_maddubs_epi16(p.lo, load_bytes(x)), p.scale_lo);
        const auto hi = _mm256_madd_epi16(_mm256_maddubs_epi16(p.hi, load_bytes(x + 32)), p.scale_hi);
        return _mm256_add_epi32(sum, _mm256_add_epi32(lo, hi));
    }
};

template<class Backend>
struct RepackedQ4 {
    using Activation = CpuQ8K;
    template<int Rows>
    static void run(const uint8_t* w, const CpuQ8K* const* x, int cols, float* out) {
        const auto* meta = w + cols / 2;
        float accum[Rows]{};
        for (int b = 0; b < cols / 256; ++b, w += kCodes, meta += metadata_bytes(DType::Q4_K)) {
            typename Backend::Vec sums[Rows]{};
            for (int g = 0; g < 8; g += 2) {
                const auto pair = Backend::pair(w + g * 16, meta + 4 + g);
                for (int r = 0; r < Rows; ++r)
                    sums[r] = Backend::accumulate(sums[r], pair, x[r][b].values + 32 * g);
            }
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(meta + 12));
            const auto mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(bytes, bytes));
            const float d = repacked_half(meta), dmin = repacked_half(meta + 2);
            for (int r = 0; r < Rows; ++r) {
                const auto& a = x[r][b];
                const int bias = horizontal_sum(_mm256_madd_epi16(mins, load_bytes(a.sums)));
                accum[r] += a.scale * (d * Backend::sum(sums[r]) - dmin * bias);
            }
        }
        std::copy_n(accum, Rows, out);
    }
};

template<class Kernel>
float repacked_dot(const uint8_t* w, const typename Kernel::Activation* x, int cols) {
    float out;
    Kernel::template run<1>(w, &x, cols, &out);
    return out;
}

template<class Kernel>
void repacked_rows(const uint8_t* w, const typename Kernel::Activation* const* x, int cols, int rows, float* out) {
    switch (rows) {
        case 1: return Kernel::template run<1>(w, x, cols, out);
        case 2: return Kernel::template run<2>(w, x, cols, out);
        case 3: return Kernel::template run<3>(w, x, cols, out);
        case kTileRows: return Kernel::template run<kTileRows>(w, x, cols, out);
        default: throw std::invalid_argument("Invalid repacked CPU expert microbatch");
    }
}

template<template<DType> class Decode, class Visit>
auto visit_small_repacked(DType type, Visit visit) {
    switch (type) {
        case DType::IQ3_XXS: return visit.template operator()<RepackedSmall<DType::IQ3_XXS, Decode<DType::IQ3_XXS>>>();
        case DType::IQ3_S: return visit.template operator()<RepackedSmall<DType::IQ3_S, Decode<DType::IQ3_S>>>();
        case DType::Q3_K: return visit.template operator()<RepackedSmall<DType::Q3_K, Decode<DType::Q3_K>>>();
        case DType::IQ4_XS: return visit.template operator()<RepackedSmall<DType::IQ4_XS, Decode<DType::IQ4_XS>>>();
        default: return decltype(visit.template operator()<RepackedSmall<DType::Q3_K, Decode<DType::Q3_K>>>()){};
    }
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
}  // namespace
}  // namespace fusionrt::cpu_moe_repack
