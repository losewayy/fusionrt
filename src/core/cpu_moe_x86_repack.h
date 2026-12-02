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

template<DType Type, bool Vnni>
struct RepackedDecode256 {
    template<int First>
    static auto load(const uint8_t* w) {
        const auto table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(nibble_grid<Type>())));
        const auto lo = load_codes(w + First * 16), hi = load_codes(w + (First + 2) * 16);
        return std::array{_mm256_shuffle_epi8(table, nibbles<false>(lo)), _mm256_shuffle_epi8(table, nibbles<true>(lo)),
            _mm256_shuffle_epi8(table, nibbles<false>(hi)), _mm256_shuffle_epi8(table, nibbles<true>(hi))};
    }

    template<class Groups>
    static __m256i dot4(const Groups& w, const CpuQ8Small* x) {
        const auto dot = [&](int g) {
            return dot_three_bit<Vnni>(_mm256_abs_epi8(w[g]), _mm256_sign_epi8(load_bytes(x[g].values), w[g]));
        };
        return reduce_four_groups(dot(0), dot(1), dot(2), dot(3));
    }
};

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

template<DType Type, class Decode>
float repacked_three_bit_dot(const uint8_t* w, const CpuQ8Small* x, int cols) {
    float result;
    three_bit_q8_rows<Type, Decode, 1, true>(w, &x, cols, &result);
    return result;
}

template<bool Vnni>
float repacked_iq4_dot(const uint8_t* w, const CpuQ8Small* x, int cols) {
    const auto table = _mm256_broadcastsi128_si256(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(nibble_grid<DType::IQ4_XS>())));
    const auto* meta = w + cols / 2;
    float result = 0.f;
    for (int b = 0; b < cols / 256; ++b, w += kCodes, meta += metadata_bytes(DType::IQ4_XS), x += 8) {
        const float d = codec_detail::half(meta);
        auto pair = [&]<int G>() {
            const auto packed = load_codes(w + G * 16);
            auto group = [&]<int Half>() {
                const auto q = _mm256_shuffle_epi8(table, nibbles<Half != 0>(packed));
                const int dot = dot_signed_bytes<Vnni>(q, _mm256_abs_epi8(q), x[G + Half].values);
                const float scale = d * codec_detail::signed_byte(meta[2 + G + Half]);
                result += (scale * x[G + Half].scale) * static_cast<float>(dot);
            };
            group.template operator()<0>();
            group.template operator()<1>();
        };
        pair.template operator()<0>();
        pair.template operator()<2>();
        pair.template operator()<4>();
        pair.template operator()<6>();
    }
    return result;
}

inline int q4_bias(const uint8_t* min, const CpuQ8K& x) {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(min));
    const auto mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(bytes, bytes));
    return horizontal_sum(_mm256_madd_epi16(mins, load_bytes(x.sums)));
}

// Same affine finish as the GGUF Q4_K fast paths. No FMA contraction between
// the min subtraction and the dot, or across blocks.
inline float q4_finish(const uint8_t* meta, const CpuQ8K& x, int sum) {
    return x.scale * (codec_detail::half(meta) * sum - codec_detail::half(meta + 2) * q4_bias(meta + 12, x));
}

inline float repacked_q4_avx2_dot(const uint8_t* w, const CpuQ8K* x, int cols) {
    const auto* meta = w + cols / 2;
    float result = 0.f;
    for (int b = 0; b < cols / 256; ++b, w += kCodes, meta += metadata_bytes(DType::Q4_K), ++x) {
        auto sum = _mm256_setzero_si256();
        auto pair = [&]<int G>() {
            const auto packed = load_codes(w + G * 16);
            auto group = [&]<int Half>() {
                const auto q = nibbles<Half != 0>(packed);
                const auto a = load_bytes(x->values + (G + Half) * 32);
                const auto s = _mm256_set1_epi16(meta[4 + G + Half]);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), s));
            };
            group.template operator()<0>();
            group.template operator()<1>();
        };
        pair.template operator()<0>();
        pair.template operator()<2>();
        pair.template operator()<4>();
        pair.template operator()<6>();
        result += q4_finish(meta, *x, horizontal_sum(sum));
    }
    return result;
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
}  // namespace
}  // namespace fusionrt::cpu_moe_repack
