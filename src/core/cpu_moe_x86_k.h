#pragma once

#include "cpu_moe.h"
#include "fusionrt/weight_codec.h"
#include <array>
#include <immintrin.h>
#include <utility>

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

struct Q4KScales {
    uint32_t scale0, scale1, min0, min1;

    explicit Q4KScales(const BlockQ4_K& w) {
        const uint32_t s0 = codec_detail::le32(w.scales), s1 = codec_detail::le32(w.scales + 4);
        const uint32_t s2 = codec_detail::le32(w.scales + 8);
        constexpr uint32_t lo4 = 0x0f0f0f0f, hi2 = 0x30303030;
        scale0 = s0 & 0x3f3f3f3f;
        scale1 = (s2 & lo4) | ((s0 >> 2) & hi2);
        min0 = s1 & 0x3f3f3f3f;
        min1 = ((s2 >> 4) & lo4) | ((s1 >> 2) & hi2);
    }

    int scale(int part) const { return ((part < 4 ? scale0 : scale1) >> ((part % 4) * 8)) & 63; }
    int min(int part) const { return ((part < 4 ? min0 : min1) >> ((part % 4) * 8)) & 63; }
};

inline QuantGroup group(const BlockQ4_K& w, int part, const Q4KScales& meta) {
    const auto packed = load_bytes(w.qs + part / 2 * 32);
    const auto q = _mm256_and_si256(part & 1 ? _mm256_srli_epi16(packed, 4) : packed, _mm256_set1_epi8(15));
    const auto bias = meta.min(part);
    return {q, _mm256_set1_epi32(meta.scale(part)), bias, bias};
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
auto weight_groups(const Block& block) {
    if constexpr (std::is_same_v<Block, BlockQ4_K>)
        return [&block, meta = Q4KScales(block)](int part) { return group(block, part, meta); };
    else
        return [&block](int part) { return group(block, part); };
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
        const auto groups = weight_groups(w);
        for (int part = 0; part < 8; ++part) {
            const auto q = groups(part);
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

inline __m256i iq_sign_mask(unsigned signs) {
    const auto sources = _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL);
    const auto bits = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    const auto expanded = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(signs)), sources);
    return _mm256_cmpeq_epi8(_mm256_and_si256(expanded, bits), bits);
}

template<DType Type>
auto iq_group(const uint8_t* w, int part) {
    const auto a = iq_grid8<Type>(w, part, 0), b = iq_grid8<Type>(w, part, 1);
    const auto c = iq_grid8<Type>(w, part, 2), d = iq_grid8<Type>(w, part, 3);
    const auto magnitudes = _mm256_setr_epi64x(static_cast<int64_t>(a.values), static_cast<int64_t>(b.values),
                                             static_cast<int64_t>(c.values), static_cast<int64_t>(d.values));
    // A codebook can exceed a shuffle lane. Fetch grids by index, then expand their signs in registers.
    const auto signs = iq_sign_mask(a.signs | (b.signs << 8) | (c.signs << 16) | (d.signs << 24));
    return std::pair{magnitudes, signs};
}

inline __m128i ternary16(__m128i input, __m256i power) {
    const auto packed = _mm256_cvtepu8_epi16(input);
    const auto wrapped = _mm256_and_si256(_mm256_mullo_epi16(packed, power), _mm256_set1_epi16(255));
    const auto digits = _mm256_srli_epi16(_mm256_mullo_epi16(wrapped, _mm256_set1_epi16(3)), 8);
    return _mm_packus_epi16(_mm256_castsi256_si128(digits), _mm256_extracti128_si256(digits, 1));
}

// PTQ1_0 stores base-3 digits, not independent two-bit codes. Shuffle the
// packed source bytes, then extract all digits for this group in parallel.
template<int Group>
__m256i ptq_group(__m128i primary, __m128i secondary) {
    static constexpr auto index = [] {
        std::array<uint8_t, 32> result{};
        for (int i = 0; i < 32; ++i) {
            const int at = Group * 32 + i;
            if (at < 80) result[i] = at % 16;
            else if (at < 120) result[i] = (at - 80) % 8;
            else result[i] = 8 + (at - 120) % 2;
        }
        return result;
    }();
    static constexpr auto powers = [] {
        constexpr uint16_t power[] = {1, 3, 9, 27, 81};
        std::array<uint16_t, 32> result{};
        for (int i = 0; i < 32; ++i) {
            const int at = Group * 32 + i;
            result[i] = power[at < 80 ? at / 16 : at < 120 ? (at - 80) / 8 : (at - 120) / 2];
        }
        return result;
    }();
    const auto packed = _mm256_shuffle_epi8(_mm256_set_m128i(Group < 2 ? primary : secondary,
        Group < 3 ? primary : secondary), load_bytes(index.data()));
    return _mm256_set_m128i(ternary16(_mm256_extracti128_si256(packed, 1), load_bytes(powers.data() + 16)),
                            ternary16(_mm256_castsi256_si128(packed), load_bytes(powers.data())));
}

template<DType Type>
__m128i basis16(const uint8_t* w, int first) {
    using Basis = IntegerWeightBasis<Type>;
    if constexpr (Type == DType::Q8_0) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + offsetof(BlockQ8_0, qs) + first));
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
int dot_unsigned_bytes(__m256i magnitude, __m256i a) {
    if constexpr (Vnni) return horizontal_sum(_mm256_dpbusd_epi32(_mm256_setzero_si256(), magnitude, a));
    else return horizontal_sum(_mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, a), _mm256_set1_epi16(1)));
}

template<bool Vnni>
int dot_signed_bytes(__m256i w, __m256i magnitude, const int8_t* x) {
    return dot_unsigned_bytes<Vnni>(magnitude, _mm256_sign_epi8(load_bytes(x), w));
}

template<bool Vnni>
std::array<int, 2> dot_unsigned_halves(__m256i w, __m256i a) {
    const auto partial = [&] {
        if constexpr (Vnni) return _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, a);
        else return _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), _mm256_set1_epi16(1));
    }();
    const auto sum = _mm256_hadd_epi32(partial, partial);
    const auto halves = _mm256_hadd_epi32(sum, sum);
    return {_mm_cvtsi128_si32(_mm256_castsi256_si128(halves)), _mm_cvtsi128_si32(_mm256_extracti128_si256(halves, 1))};
}

template<bool Vnni, int Rows>
void ptq_q8_rows(const uint8_t* w, const CpuQ8Small* const* input, int cols, float* result) {
    using Basis = IntegerWeightBasis<DType::PTQ1_0>;
    float accum[Rows]{};
    for (int block = 0; block < cols / Basis::kBlockSize; ++block, w += Basis::kBlockBytes) {
        const float scale = Basis::group_params(w, 0).scale;
        const auto primary = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
        const auto tail = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 16)),
                                            _mm_cvtsi32_si128(codec_detail::le16(w + 24)));
        const auto dot_group = [&]<int Group> {
            const auto weights = ptq_group<Group>(primary, tail);
            for (int row = 0; row < Rows; ++row) {
                const auto& x = input[row][block * 4 + Group];
                const int dot = dot_unsigned_bytes<Vnni>(weights, load_bytes(x.values)) - x.sum;
                accum[row] += (scale * x.scale) * static_cast<float>(dot);
            }
        };
        dot_group.template operator()<0>();
        dot_group.template operator()<1>();
        dot_group.template operator()<2>();
        dot_group.template operator()<3>();
    }
    for (int row = 0; row < Rows; ++row) result[row] = accum[row];
}

template<DType Type, bool Vnni, int Rows>
void low_bit_q8_rows(const uint8_t* w, const CpuQ8Small* const* inputs, int cols, float* result) {
    using Basis = IntegerWeightBasis<Type>;
    constexpr bool q3k = Type == DType::Q3_K;
    constexpr bool split = Basis::kMmqScaleSize == 16;
    float accum[Rows]{};
    for (int block = 0; block < cols / Basis::kBlockSize; ++block, w += Basis::kBlockBytes) {
        const float d = codec_detail::half(w + (q3k ? 108 : 0));
        for (int g = 0; g < Basis::kBlockSize / 32; ++g) {
            __m256i values, signs;
            if constexpr (q3k) {
                const auto low = _mm256_srl_epi16(load_bytes(w + 32 + 32 * (g / 4)), _mm_cvtsi32_si128(2 * (g % 4)));
                const auto high = _mm256_srl_epi16(load_bytes(w), _mm_cvtsi32_si128(g));
                const auto codes = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi8(3)),
                    _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(1)), 2));
                const auto sign_lut = _mm256_set1_epi64x(0x01010101ffffffffLL);
                signs = _mm256_shuffle_epi8(sign_lut, codes);
                const auto abs_lut = _mm256_set1_epi64x(0x0302010001020304LL);
                values = _mm256_shuffle_epi8(abs_lut, codes);
                // The same negate-mask operation is used for IQ and K-quants below.
                signs = _mm256_cmpgt_epi8(_mm256_setzero_si256(), signs);
            } else {
                const auto decoded = iq_group<Type>(w, g);
                values = decoded.first;
                signs = decoded.second;
            }
            const auto scale = [&]([[maybe_unused]] int half) {
                if constexpr (q3k) {
                    const int i = 2 * g + half;
                    const int lo = (w[96 + i % 8] >> (4 * (i / 8))) & 15;
                    const int hi = (w[104 + i % 4] >> (2 * (i / 4))) & 3;
                    return d * ((lo | (hi << 4)) - 32);
                } else if constexpr (Type == DType::IQ2_XS || Type == DType::IQ2_S) {
                    constexpr int offset = Type == DType::IQ2_S ? 74 : 66;
                    return d * (0.5f + ((w[offset + g] >> (4 * half)) & 15)) * 0.25f;
                } else if constexpr (Type == DType::IQ3_S) {
                    return d * (1 + 2 * ((w[106 + g / 2] >> (4 * (g % 2))) & 15));
                } else {
                    constexpr bool iq2 = Type == DType::IQ2_XXS;
                    const auto aux = iq2 ? w[9 + g * 8] : w[69 + g * 4];
                    return d * (0.5f + (aux >> 4)) * (iq2 ? 0.25f : 0.5f);
                }
            };
            const float lo = scale(0), hi = split ? scale(1) : 0.f;
            for (int r = 0; r < Rows; ++r) {
                const auto& x = inputs[r][block * (Basis::kBlockSize / 32) + g];
                // Activations exclude -128, so negating them is exact and leaves unsigned grid magnitudes reusable.
                const auto a = _mm256_sub_epi8(_mm256_xor_si256(load_bytes(x.values), signs), signs);
                if constexpr (split) {
                    const auto dot = dot_unsigned_halves<Vnni>(values, a);
                    accum[r] += (lo * x.scale) * static_cast<float>(dot[0]);
                    accum[r] += (hi * x.scale) * static_cast<float>(dot[1]);
                } else {
                    const auto dot = dot_unsigned_bytes<Vnni>(values, a);
                    accum[r] += (lo * x.scale) * static_cast<float>(dot);
                }
            }
        }
    }
    for (int r = 0; r < Rows; ++r) result[r] = accum[r];
}

template<DType Type, bool Vnni, int Rows>
void basis_q8_rows(const uint8_t* w, const CpuQ8Small* const* input, int cols, float* result) {
    if constexpr (Type == DType::PTQ1_0) {
        ptq_q8_rows<Vnni, Rows>(w, input, cols, result);
    } else if constexpr (Type == DType::Q3_K || Type == DType::IQ2_XXS || Type == DType::IQ2_XS ||
                         Type == DType::IQ2_S || Type == DType::IQ3_XXS || Type == DType::IQ3_S) {
        low_bit_q8_rows<Type, Vnni, Rows>(w, input, cols, result);
    } else {
        using Basis = IntegerWeightBasis<Type>;
        static_assert(Basis::kMmqScaleSize == 32 || (Basis::kMmqScaleSize == 16 && !Basis::kAffine));
        float accum[Rows]{};
        for (int block = 0; block < cols; block += Basis::kBlockSize, w += Basis::kBlockBytes) {
            for (int first = 0; first < Basis::kBlockSize; first += 32) {
                const auto lo = Basis::group_params(w, first);
                const float hi_scale = Basis::kMmqScaleSize == 16 ? Basis::group_params(w, first + 16).scale : 0.f;
                const auto bytes = _mm256_set_m128i(basis16<Type>(w, first + 16), basis16<Type>(w, first));
                const auto magnitude = _mm256_abs_epi8(bytes);
                for (int row = 0; row < Rows; ++row) {
                    const auto& x = input[row][(block + first) / 32];
                    if constexpr (Basis::kMmqScaleSize == 16) {
                        const auto dot = dot_unsigned_halves<Vnni>(
                            magnitude, _mm256_sign_epi8(load_bytes(x.values), bytes));
                        accum[row] += (lo.scale * x.scale) * static_cast<float>(dot[0]) +
                                      (hi_scale * x.scale) * static_cast<float>(dot[1]);
                    } else {
                        const int dot = dot_signed_bytes<Vnni>(bytes, magnitude, x.values);
                        if constexpr (Basis::kAffine)
                            accum[row] += x.scale * (lo.scale * dot + lo.offset * x.sum);
                        else accum[row] += (lo.scale * x.scale) * static_cast<float>(dot);
                    }
                }
            }
        }
        for (int row = 0; row < Rows; ++row) result[row] = accum[row];
    }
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
