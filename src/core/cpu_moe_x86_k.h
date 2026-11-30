#pragma once

#include "cpu_moe.h"
#include "fusionrt/weight_codec.h"
#include <immintrin.h>

namespace fusionrt::cpu_moe_x86 {
namespace {

inline __m256i load_bytes(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline int horizontal_sum(__m256i value) {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
}

struct QuantGroup {
    __m256i values, scales;
    int bias_low, bias_high;

    int bias(const CpuQ8K& x, int part) const {
        return bias_low * x.sums[2 * part] + bias_high * x.sums[2 * part + 1];
    }
};

inline QuantGroup group(const BlockQ4_K& w, int part) {
    const auto packed = load_bytes(w.qs + part / 2 * 32);
    const auto q = _mm256_and_si256(part & 1 ? _mm256_srli_epi16(packed, 4) : packed, _mm256_set1_epi8(15));
    const auto sm = unpack_k_scale_min(w.scales, part);
    return {q, _mm256_set1_epi32(sm & 63), static_cast<int>(sm >> 8), static_cast<int>(sm >> 8)};
}

inline QuantGroup group(const BlockQ5_K& w, int part) {
    const auto packed = load_bytes(w.qs + part / 2 * 32);
    const auto low = _mm256_and_si256(part & 1 ? _mm256_srli_epi16(packed, 4) : packed, _mm256_set1_epi8(15));
    const auto shifted = _mm256_srl_epi16(load_bytes(w.qh), _mm_cvtsi32_si128(part));
    const auto high = _mm256_slli_epi16(_mm256_and_si256(shifted, _mm256_set1_epi8(1)), 4);
    const auto sm = unpack_k_scale_min(w.scales, part);
    return {_mm256_or_si256(low, high), _mm256_set1_epi32(sm & 63),
            static_cast<int>(sm >> 8), static_cast<int>(sm >> 8)};
}

inline QuantGroup group(const BlockQ2_K& w, int part) {
    const auto packed = load_bytes(w.qs + (part / 4) * 32);
    const auto shifted = _mm256_srl_epi16(packed, _mm_cvtsi32_si128((part % 4) * 2));
    const auto q = _mm256_and_si256(shifted, _mm256_set1_epi8(3));
    const int lo = w.scales[2 * part], hi = w.scales[2 * part + 1];
    return {q, _mm256_set_m128i(_mm_set1_epi32(hi & 15), _mm_set1_epi32(lo & 15)), lo >> 4, hi >> 4};
}

inline QuantGroup group(const BlockQ6_K& w, int part) {
    const int half = part / 4;
    const auto packed = load_bytes(w.ql + half * 64 + (part & 1) * 32);
    const auto low = _mm256_and_si256(part & 2 ? _mm256_srli_epi16(packed, 4) : packed, _mm256_set1_epi8(15));
    const auto high = _mm256_srl_epi16(load_bytes(w.qh + half * 32), _mm_cvtsi32_si128((part & 3) * 2));
    const auto q = _mm256_or_si256(low, _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4));
    const int lo = w.scales[2 * part], hi = w.scales[2 * part + 1];
    return {q, _mm256_set_m128i(_mm_set1_epi32(hi), _mm_set1_epi32(lo)), 32 * lo, 32 * hi};
}

template<class Block>
float finish(const Block& w, const CpuQ8K& x, int sum, int bias) {
    if constexpr (!std::is_same_v<Block, BlockQ6_K>)
        return x.scale * (fp16_to_fp32(w.d) * sum - fp16_to_fp32(w.dmin) * bias);
    else
        return (fp16_to_fp32(w.d) * x.scale) * static_cast<float>(sum - bias);
}

template<class Block, bool Vnni, int M>
void dot_k_rows(const uint8_t* row, const CpuQ8K* const* inputs, int cols, float* out) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float totals[M]{};
    for (int i = 0; i < cols / 256; ++i) {
        const auto& w = blocks[i];
        __m256i acc[M]{};
        int bias[M]{};
        for (int part = 0; part < 8; ++part) {
            const auto q = group(w, part);
            for (int m = 0; m < M; ++m) {
                const auto& x = inputs[m][i];
                const auto a = load_bytes(x.values + part * 32);
                __m256i dot;
                if constexpr (Vnni) dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q.values, a);
                else dot = _mm256_madd_epi16(_mm256_maddubs_epi16(q.values, a), _mm256_set1_epi16(1));
                acc[m] = _mm256_add_epi32(acc[m], _mm256_mullo_epi32(dot, q.scales));
                bias[m] += q.bias(x, part);
            }
        }
        for (int m = 0; m < M; ++m)
            totals[m] += finish(w, inputs[m][i], horizontal_sum(acc[m]), bias[m]);
    }
    for (int m = 0; m < M; ++m) out[m] = totals[m];
}

template<class Block, bool Vnni>
void dot_k_dispatch(const uint8_t* row, const CpuQ8K* const* input, int cols, int rows, float* out) {
    switch (rows) {
        case 4: dot_k_rows<Block, Vnni, 4>(row, input, cols, out); break;
        case 3: dot_k_rows<Block, Vnni, 3>(row, input, cols, out); break;
        case 2: dot_k_rows<Block, Vnni, 2>(row, input, cols, out); break;
        case 1: dot_k_rows<Block, Vnni, 1>(row, input, cols, out); break;
    }
}

struct IqGrid8 { uint64_t values; unsigned signs; };

template<DType Type>
IqGrid8 iq_grid8(const uint8_t* w, int part, int slot) {
    using namespace codec_detail;
    if constexpr (Type == DType::IQ2_XXS) {
        const auto* group = w + 2 + part * 8;
        return {iq2xxs_grid[group[slot]], ksigns_iq2xs[(le32(group + 4) >> (7 * slot)) & 127]};
    } else if constexpr (Type == DType::IQ2_XS) {
        const unsigned packed = le16(w + 2 + part * 8 + slot * 2);
        return {iq2xs_grid[packed & 511], ksigns_iq2xs[packed >> 9]};
    } else if constexpr (Type == DType::IQ2_S) {
        const int i = part * 4 + slot;
        const unsigned index = w[2 + i] | (((w[66 + part] >> (2 * slot)) & 3) << 8);
        return {iq2s_grid[index], w[34 + i]};
    } else if constexpr (Type == DType::IQ3_XXS) {
        const auto* codes = w + 2 + part * 8 + slot * 2;
        const auto grid = iq3xxs_grid[codes[0]] | (uint64_t{iq3xxs_grid[codes[1]]} << 32);
        return {grid, ksigns_iq2xs[(le32(w + 66 + part * 4) >> (7 * slot)) & 127]};
    } else {
        static_assert(Type == DType::IQ3_S);
        const auto* codes = w + 2 + part * 8 + slot * 2;
        const unsigned high = w[66 + part] >> (2 * slot);
        const auto grid = iq3s_grid[codes[0] | ((high & 1) << 8)] |
            (uint64_t{iq3s_grid[codes[1] | ((high & 2) << 7)]} << 32);
        return {grid, w[74 + part * 4 + slot]};
    }
}

inline __m128i ternary16(__m128i input, __m256i power) {
    const auto packed = _mm256_cvtepu8_epi16(input);
    const auto wrapped = _mm256_and_si256(_mm256_mullo_epi16(packed, power), _mm256_set1_epi16(255));
    const auto digits = _mm256_srli_epi16(_mm256_mullo_epi16(wrapped, _mm256_set1_epi16(3)), 8);
    return _mm_packus_epi16(_mm256_castsi256_si128(digits), _mm256_extracti128_si256(digits, 1));
}

template<DType Type>
__m128i basis16(const uint8_t* w, int first) {
    using Basis = IntegerWeightBasis<Type>;
    if constexpr (Type == DType::Q3_K) {
        const int part = first / 32, half = first % 32;
        const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32 + part / 4 * 32 + half));
        const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + half));
        const auto lo = _mm_and_si128(_mm_srl_epi16(low, _mm_cvtsi32_si128((part % 4) * 2)), _mm_set1_epi8(3));
        const auto hi = _mm_and_si128(_mm_srl_epi16(high, _mm_cvtsi32_si128(part)), _mm_set1_epi8(1));
        return _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi, 2)), _mm_set1_epi8(4));
    } else if constexpr (Type == DType::IQ2_XXS || Type == DType::IQ2_XS || Type == DType::IQ2_S ||
                         Type == DType::IQ3_XXS || Type == DType::IQ3_S) {
        // One grid lookup per eight weights; apply the sign bits to all sixteen bytes together.
        const int part = first / 32, slot = (first % 32) / 8;
        const auto lo = iq_grid8<Type>(w, part, slot), hi = iq_grid8<Type>(w, part, slot + 1);
        const auto values = _mm_set_epi64x(static_cast<int64_t>(hi.values), static_cast<int64_t>(lo.values));
        constexpr uint64_t broadcast = 0x0101010101010101ULL;
        const auto signs = _mm_set_epi64x(static_cast<int64_t>(broadcast * hi.signs),
                                          static_cast<int64_t>(broadcast * lo.signs));
        const auto bits = _mm_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
        const auto negative = _mm_cmpeq_epi8(_mm_and_si128(signs, bits), bits);
        return _mm_sub_epi8(_mm_xor_si128(values, negative), negative);
    } else if constexpr (Type == DType::Q8_0) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + offsetof(BlockQ8_0, qs) + first));
    } else if constexpr (Type == DType::PTQ1_0) {
        constexpr short powers[] = {1, 3, 9, 27, 81};
        if (first < 80)
            return ternary16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)),
                             _mm256_set1_epi16(powers[first / 16]));
        const auto secondary = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 16));
        if (first < 112) {
            const int digit = (first - 80) / 8;
            return ternary16(_mm_unpacklo_epi64(secondary, secondary),
                _mm256_set_m128i(_mm_set1_epi16(powers[digit + 1]), _mm_set1_epi16(powers[digit])));
        }
        const auto tail = _mm_set1_epi16(static_cast<int16_t>(codec_detail::le16(w + 24)));
        return ternary16(_mm_unpacklo_epi64(secondary, tail),
            _mm256_set_m128i(_mm_setr_epi16(1, 1, 3, 3, 9, 9, 27, 27), _mm_set1_epi16(powers[4])));
    } else if constexpr (Basis::kNibbleGrid) {
        const int offset = Type == DType::IQ4_XS ? 8 + first / 32 * 16 : Type == DType::MXFP4 ? 1 : 2;
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + offset));
        const auto indices = _mm_and_si128(first % 32 ? _mm_srli_epi16(packed, 4) : packed, _mm_set1_epi8(15));
        return _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(Basis::nibble_grid())), indices);
    } else {
        const int word = first / 4;
        return _mm_setr_epi32(static_cast<int32_t>(Basis::decode_word(w, word)),
                            static_cast<int32_t>(Basis::decode_word(w, word + 1)),
                            static_cast<int32_t>(Basis::decode_word(w, word + 2)),
                            static_cast<int32_t>(Basis::decode_word(w, word + 3)));
    }
}

template<bool Vnni>
int dot_signed_bytes(__m128i w, __m128i magnitude, const int8_t* x) {
    const auto a = _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)), w);
    __m128i dot;
    if constexpr (Vnni) dot = _mm_dpbusd_epi32(_mm_setzero_si128(), magnitude, a);
    else dot = _mm_madd_epi16(_mm_maddubs_epi16(magnitude, a), _mm_set1_epi16(1));
    dot = _mm_hadd_epi32(dot, dot);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(dot, dot));
}

template<bool Vnni>
int dot_unsigned_bytes(__m256i magnitude, __m256i a) {
    if constexpr (Vnni) return horizontal_sum(_mm256_dpbusd_epi32(_mm256_setzero_si256(), magnitude, a));
    else return horizontal_sum(_mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, a), _mm256_set1_epi16(1)));
}

template<bool Vnni>
int dot_signed_bytes(__m256i w, __m256i magnitude, const int8_t* x) {
    return dot_unsigned_bytes<Vnni>(magnitude, _mm256_sign_epi8(load_bytes(x), w));
}

template<DType Type, bool Vnni, int Rows>
void basis_q8_rows(const uint8_t* w, const CpuQ8Small* const* input, int cols, float* result) {
    using Basis = IntegerWeightBasis<Type>;
    constexpr int group_size = Basis::kMmqScaleSize;
    float accum[Rows]{};
    for (int block = 0; block < cols; block += Basis::kBlockSize, w += Basis::kBlockBytes) {
        for (int first = 0; first < Basis::kBlockSize; first += group_size) {
            const auto scale = Basis::group_params(w, first);
            const auto bytes = [&] {
                const auto lo = basis16<Type>(w, first);
                if constexpr (group_size == 16) return lo;
                else return _mm256_set_m128i(basis16<Type>(w, first + 16), lo);
            }();
            const auto magnitude = [&] {
                if constexpr (group_size == 16) return _mm_abs_epi8(bytes);
                else if constexpr (Type == DType::PTQ1_0) return bytes;
                else return _mm256_abs_epi8(bytes);
            }();
            const int at = block + first;
            for (int row = 0; row < Rows; ++row) {
                const auto& x = input[row][at / 32];
                // Q8 activations are in [-127,127], so the AVX2 two-product sums fit int16.
                const int dot = [&] {
                    if constexpr (Type == DType::PTQ1_0) {
                        // Keep the ternary digits unsigned and subtract their zero point in the reduction.
                        return dot_unsigned_bytes<Vnni>(magnitude, load_bytes(x.values)) - x.sum;
                    } else return dot_signed_bytes<Vnni>(bytes, magnitude, x.values + at % 32);
                }();
                if constexpr (Basis::kAffine) {
                    static_assert(group_size == 32);
                    accum[row] += x.scale * (scale.scale * dot + scale.offset * x.sum);
                } else accum[row] += (scale.scale * x.scale) * static_cast<float>(dot);
            }
        }
    }
    for (int row = 0; row < Rows; ++row) result[row] = accum[row];
}

template<DType Type, bool Vnni>
float basis_q8_dot(const uint8_t* w, const CpuQ8Small* input, int cols) {
    float result;
    basis_q8_rows<Type, Vnni, 1>(w, &input, cols, &result);
    return result;
}

template<DType Type, bool Vnni>
void basis_q8_dispatch(const uint8_t* w, const CpuQ8Small* const* input, int cols, int rows, float* result) {
    switch (rows) {
        case 1: return basis_q8_rows<Type, Vnni, 1>(w, input, cols, result);
        case 2: return basis_q8_rows<Type, Vnni, 2>(w, input, cols, result);
        case 3: return basis_q8_rows<Type, Vnni, 3>(w, input, cols, result);
        case 4: return basis_q8_rows<Type, Vnni, 4>(w, input, cols, result);
        default: throw std::invalid_argument("Invalid CPU expert microbatch");
    }
}

}  // namespace
}  // namespace fusionrt::cpu_moe_x86
