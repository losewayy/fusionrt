#include "cpu_moe_x86_k.h"

namespace fusionrt {
namespace {
using namespace cpu_moe_x86;

inline __m512i join_groups(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m512i shift_groups(__m512i value, int lo, int hi) {
    return _mm512_srlv_epi16(value, join_groups(_mm256_set1_epi16(static_cast<short>(lo)),
                                               _mm256_set1_epi16(static_cast<short>(hi))));
}

struct Iq3Pair {
    __m512i grid;
    __mmask64 signs;
};

template<DType Type>
struct ThreeBitDecode512 {
    template<int G>
    static auto pair(const uint8_t* w, [[maybe_unused]] __mmask64 xxs_signs) {
        if constexpr (Type == DType::Q3_K) {
            const auto low = _mm512_broadcast_i64x4(load_bytes(w + 32 + (G / 4) * 32));
            const auto high = _mm512_broadcast_i64x4(load_bytes(w));
            const auto lo = _mm512_and_si512(shift_groups(low, (G % 4)*2, (G % 4)*2+2), _mm512_set1_epi8(3));
            // Isolate the high bit directly at bit 2. For the first pair shift left instead.
            const auto hi = G == 0 ? _mm512_sllv_epi16(high, join_groups(_mm256_set1_epi16(2), _mm256_set1_epi16(1)))
                                  : shift_groups(high, G-2, G-1);
            const auto codes = _mm512_or_si512(lo, _mm512_and_si512(hi, _mm512_set1_epi8(4)));
            return Iq3Pair{_mm512_permutexvar_epi8(codes, _mm512_set1_epi64(0x0302010001020304LL)),
                _mm512_testn_epi8_mask(codes, _mm512_set1_epi8(4))};
        } else {
            const auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 2 + G * 8));
            auto indices = _mm512_cvtepu8_epi32(codes);
            __mmask64 signs;
            if constexpr (Type == DType::IQ3_S) {
                const auto high = _mm_set_epi64x(w[67 + G], w[66 + G]);
                const auto expanded = _mm_multishift_epi64_epi8(_mm_set1_epi64x(0x0706050403020100LL), high);
                const auto hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_cvtepu8_epi32(expanded), _mm512_set1_epi32(1)), 8);
                indices = _mm512_or_si512(indices, hi);
                std::memcpy(&signs, w + 74 + G * 4, sizeof(signs));
                return Iq3Pair{_mm512_i32gather_epi32(indices, codec_detail::iq3s_grid, 4), signs};
            } else {
                return Iq3Pair{_mm512_i32gather_epi32(indices, codec_detail::iq3xxs_grid, 4), xxs_signs};
            }
        }
    }

    template<int First>
    static auto load(const uint8_t* w) {
        if constexpr (Type == DType::IQ3_XXS) {
            // Expand four packed pairs of 7-bit sign indices per qword. The
            // high bit of each index is immaterial to the 128-byte lookup.
            const auto aux = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 66 + First * 4));
            const auto indices = _mm_multishift_epi64_epi8(_mm_set1_epi64x(0x352e2720150e0700), aux);
            const auto* table = codec_detail::ksigns_iq2xs;
            const auto expanded = _mm512_castsi512_si128(_mm512_permutex2var_epi8(_mm512_loadu_si512(table),
                _mm512_castsi128_si512(indices), _mm512_loadu_si512(table + 64)));
            return std::array{pair<First>(w, static_cast<__mmask64>(_mm_cvtsi128_si64(expanded))),
                pair<First+2>(w, static_cast<__mmask64>(_mm_extract_epi64(expanded, 1)))};
        } else {
            return std::array{pair<First>(w, 0), pair<First+2>(w, 0)};
        }
    }

    static __m256i dot4(const std::array<Iq3Pair, 2>& w, const CpuQ8Small* x) {
        const auto dot = [&](int i) {
            const auto a = join_groups(load_bytes(x[2*i].values), load_bytes(x[2*i+1].values));
            const auto signed_a = _mm512_mask_sub_epi8(a, w[i].signs, _mm512_setzero_si512(), a);
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w[i].grid, signed_a);
        };
        const auto lo = dot(0), hi = dot(1);
        return reduce_four_groups(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1),
            _mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
    }
};

template<DType Type>
float dot(const uint8_t* w, const CpuQ8Small* x, int cols) {
    float result;
    three_bit_q8_rows<Type, ThreeBitDecode512<Type>, 1>(w, &x, cols, &result);
    return result;
}

template<DType Type>
void rows(const uint8_t* w, const CpuQ8Small* const* x, int cols, int count, float* out) {
    switch (count) {
        case 1: return three_bit_q8_rows<Type, ThreeBitDecode512<Type>, 1>(w, x, cols, out);
        case 2: return three_bit_q8_rows<Type, ThreeBitDecode512<Type>, 2>(w, x, cols, out);
        case 3: return three_bit_q8_rows<Type, ThreeBitDecode512<Type>, 3>(w, x, cols, out);
        case 4: return three_bit_q8_rows<Type, ThreeBitDecode512<Type>, 4>(w, x, cols, out);
        default: throw std::invalid_argument("Invalid CPU expert microbatch");
    }
}
}  // namespace

CpuMoeQ8SmallDot cpu_moe_vbmi_small_dot(DType dtype) {
    switch (dtype) {
        case DType::IQ3_S: return dot<DType::IQ3_S>;
        case DType::IQ3_XXS: return dot<DType::IQ3_XXS>;
        case DType::Q3_K: return dot<DType::Q3_K>;
        default: return nullptr;
    }
}

CpuMoeQ8SmallRows cpu_moe_vbmi_basis_q8_rows(DType dtype) {
    switch (dtype) {
        case DType::IQ3_S: return rows<DType::IQ3_S>;
        case DType::IQ3_XXS: return rows<DType::IQ3_XXS>;
        case DType::Q3_K: return rows<DType::Q3_K>;
        default: return nullptr;
    }
}
}  // namespace fusionrt
