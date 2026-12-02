#include "cpu_moe_x86_repack.h"

namespace fusionrt {
namespace {

using namespace cpu_moe_x86;

__m512i join(__m256i lo, __m256i hi) {
    return _mm512_maskz_inserti64x4(0xff, _mm512_castsi256_si512(lo), hi, 1);
}

int sum_wide(__m512i value) {
    return horizontal_sum(_mm512_castsi512_si256(value)) +
           horizontal_sum(_mm512_maskz_extracti64x4_epi64(0x0f, value, 1));
}

template<class Block>
float dot_k(const uint8_t* row, const CpuQ8K* input, int cols) {
    float result;
    dot_k_rows<Block, true, 1>(row, &input, cols, &result);
    return result;
}

template<class Block>
float dot_k_wide(const uint8_t* row, const CpuQ8K* input, int cols) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float result = 0.0f;
    for (int i = 0; i < cols / 256; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        int bias = 0;
        auto acc = _mm512_setzero_si512();
        const auto groups = weight_groups(w);
        for (int part = 0; part < 8; part += 2) {
            const auto lo = groups(part);
            const auto hi = groups(part + 1);
            const auto a = _mm512_loadu_si512(x.values + part * 32);
            const auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), join(lo.values, hi.values), a);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot, join(lo.scales, hi.scales)));
            bias += lo.bias(x, part) + hi.bias(x, part + 1);
        }
        result += finish(w, x, sum_wide(acc), bias);
    }
    return result;
}

template<class Block>
float dot_small(const uint8_t* row, const CpuQ8Small* input, int cols) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float result = 0.0f;
    for (int i = 0; i < cols / 32; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        __m256i q;
        int zero_point;
        if constexpr (std::is_same_v<Block, BlockQ4_0>) {
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
            const auto nibble = _mm_set1_epi8(15);
            q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(packed, 4), nibble), _mm_and_si128(packed, nibble));
            zero_point = 8;
        } else {
            q = _mm256_xor_si256(load_bytes(w.qs), _mm256_set1_epi8(-128));
            zero_point = 128;
        }
        const auto dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q, load_bytes(x.values));
        result += (fp16_to_fp32(w.d) * x.scale) * static_cast<float>(horizontal_sum(dot) - zero_point * x.sum);
    }
    return result;
}

}  // namespace

CpuMoeQ8Dot cpu_moe_avx512_q8_dot(DType dtype, bool wide) {
    if (dtype == DType::Q2_K) return wide ? dot_k_wide<BlockQ2_K> : dot_k<BlockQ2_K>;
    if (dtype == DType::Q4_K) return wide ? dot_k_wide<BlockQ4_K> : dot_k<BlockQ4_K>;
    if (dtype == DType::Q5_K) return wide ? dot_k_wide<BlockQ5_K> : dot_k<BlockQ5_K>;
    if (dtype == DType::Q6_K) return wide ? dot_k_wide<BlockQ6_K> : dot_k<BlockQ6_K>;
    return nullptr;
}

CpuMoeQ8Rows cpu_moe_avx512_q8_rows(DType dtype) {
    if (dtype == DType::Q2_K) return dot_k_dispatch<BlockQ2_K, true>;
    if (dtype == DType::Q4_K) return dot_k_dispatch<BlockQ4_K, true>;
    if (dtype == DType::Q5_K) return dot_k_dispatch<BlockQ5_K, true>;
    if (dtype == DType::Q6_K) return dot_k_dispatch<BlockQ6_K, true>;
    return nullptr;
}

CpuMoeQ8SmallDot cpu_moe_avx512_small_dot(DType dtype) {
    if (dtype == DType::Q4_0) return dot_small<BlockQ4_0>;
    if (dtype == DType::Q8_0) return dot_small<BlockQ8_0>;
    switch (dtype) {
#define FUSIONRT_CPU_BASIS_DOT(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return basis_q8_dot<DType::name, true>; else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CPU_BASIS_DOT)
#undef FUSIONRT_CPU_BASIS_DOT
        default: return nullptr;
    }
}

CpuMoeQ8SmallRows cpu_moe_avx512_basis_q8_rows(DType dtype) {
    switch (dtype) {
#define FUSIONRT_CPU_BASIS_ROWS(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return basis_q8_dispatch<DType::name, true>; else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CPU_BASIS_ROWS)
#undef FUSIONRT_CPU_BASIS_ROWS
        default: return nullptr;
    }
}

namespace cpu_moe_repack {
namespace {

__m512i pair_codes(const uint8_t* w) {
    const auto p = _mm512_broadcast_i64x4(load_codes(w));
    return _mm512_and_si512(_mm512_mask_srli_epi16(p, 0xffff0000u, p, 4), _mm512_set1_epi8(15));
}

template<DType Type>
struct RepackedDecode512 {
    template<int First>
    static auto load(const uint8_t* w) {
        const auto table = _mm512_broadcast_i32x4(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(nibble_grid<Type>())));
        return std::array{_mm512_shuffle_epi8(table, pair_codes(w + First * 16)),
                          _mm512_shuffle_epi8(table, pair_codes(w + (First + 2) * 16))};
    }

    static __m256i dot4(const std::array<__m512i, 2>& w, const CpuQ8Small* x) {
        const auto dot = [&](int i) {
            const auto a = join(load_bytes(x[2 * i].values), load_bytes(x[2 * i + 1].values));
            const auto signed_a = _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(w[i]), _mm512_setzero_si512(), a);
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(w[i]), signed_a);
        };
        const auto lo = dot(0), hi = dot(1);
        return reduce_four_groups(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1),
                                  _mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
    }
};

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif
float repacked_q4_vnni_dot(const uint8_t* w, const CpuQ8K* x, int cols) {
    const auto* meta = w + cols / 2;
    float result = 0.f;
    for (int b = 0; b < cols / 256; ++b, w += kCodes, meta += metadata_bytes(DType::Q4_K), ++x) {
        auto sum = _mm512_setzero_si512();
        for (int g = 0; g < 8; g += 2) {
            const auto a = _mm512_loadu_si512(x->values + g * 32);
            const auto q = _mm512_dpbusd_epi32(_mm512_setzero_si512(), pair_codes(w + g * 16), a);
            const auto scales = join(_mm256_set1_epi32(meta[4 + g]), _mm256_set1_epi32(meta[5 + g]));
            sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(q, scales));
        }
        result += q4_finish(meta, *x, sum_wide(sum));
    }
    return result;
}
#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
}  // namespace

CpuMoeQ8SmallDot vnni_small_dot(DType type) {
    switch (type) {
        case DType::IQ3_XXS: return repacked_three_bit_dot<DType::IQ3_XXS, RepackedDecode512<DType::IQ3_XXS>>;
        case DType::IQ3_S: return repacked_three_bit_dot<DType::IQ3_S, RepackedDecode512<DType::IQ3_S>>;
        case DType::Q3_K: return repacked_three_bit_dot<DType::Q3_K, RepackedDecode512<DType::Q3_K>>;
        case DType::IQ4_XS: return repacked_iq4_dot<true>;
        default: return nullptr;
    }
}

CpuMoeQ8Dot vnni_q8_dot(DType type) {
    return type == DType::Q4_K ? repacked_q4_vnni_dot : nullptr;
}
}  // namespace cpu_moe_repack
}  // namespace fusionrt
