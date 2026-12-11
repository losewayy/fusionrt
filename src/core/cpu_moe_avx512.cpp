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

CpuMoeMappedNvfp4::Dot cpu_moe_avx512_mapped_nvfp4_dot() {
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* input, int cols) {
        const auto grid = _mm512_broadcast_i32x4(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
        const auto zero = _mm512_setzero_si512();
        float sum = 0.f;
        for (int block = 0; block < cols / 64; ++block, weight += 32, scales += 4, input += 2) {
            const auto packed = _mm512_cvtepu8_epi16(load_bytes(weight));
            const auto even = _mm512_and_si512(packed, _mm512_set1_epi16(15));
            const auto odd = _mm512_and_si512(_mm512_slli_epi16(packed, 4), _mm512_set1_epi16(0x0f00));
            const auto codes = _mm512_shuffle_epi8(grid, _mm512_or_si512(even, odd));
            const auto x = join(load_bytes(input[0].values), load_bytes(input[1].values));
            const auto signed_x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(codes), zero, x);
            const auto products = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(codes), signed_x);
            const auto halves = _mm256_hadd_epi32(
                _mm512_castsi512_si256(products), _mm512_maskz_extracti64x4_epi64(0xf, products, 1));
            const auto groups = _mm256_hadd_epi32(halves, halves);
            const auto dots = _mm_cvtepi32_ps(_mm_unpacklo_epi32(
                _mm256_castsi256_si128(groups), _mm256_extracti128_si256(groups, 1)));
            const auto w_scale = _mm_setr_ps(codec_detail::nvfp4_scale(scales[0]), codec_detail::nvfp4_scale(scales[1]),
                                             codec_detail::nvfp4_scale(scales[2]), codec_detail::nvfp4_scale(scales[3]));
            const auto a_scale = _mm_setr_ps(input[0].scale, input[0].scale, input[1].scale, input[1].scale);
            const auto terms = _mm_mul_ps(_mm_mul_ps(_mm_mul_ps(w_scale, _mm_set1_ps(global)), a_scale), dots);
            // Match the packed dot's accumulation order: one pair per Q8 group.
            const auto pairs = _mm_hadd_ps(terms, terms);
            sum += _mm_cvtss_f32(pairs);
            sum += _mm_cvtss_f32(_mm_shuffle_ps(pairs, pairs, _MM_SHUFFLE(1, 1, 1, 1)));
        }
        return sum;
    };
}

namespace {
template<int Rows>
void avx512_mapped_nvfp4_rows_impl(const uint8_t* weight, const uint8_t* scales, float global,
                                   const CpuQ8Small* const* inputs, int cols, float* out) {
    const auto grid = _mm512_broadcast_i32x4(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
    const auto zero = _mm512_setzero_si512();
    const auto g_vec = _mm_set1_ps(global);
    float sums[Rows]{};
    for (int block = 0; block < cols / 64; ++block, weight += 32, scales += 4) {
        const auto packed = _mm512_cvtepu8_epi16(load_bytes(weight));
        const auto even = _mm512_and_si512(packed, _mm512_set1_epi16(15));
        const auto odd = _mm512_and_si512(_mm512_slli_epi16(packed, 4), _mm512_set1_epi16(0x0f00));
        const auto codes = _mm512_shuffle_epi8(grid, _mm512_or_si512(even, odd));
        const auto sign_mask = _mm512_movepi8_mask(codes);
        const auto abs_codes = _mm512_abs_epi8(codes);
        const auto w_scale = _mm_mul_ps(
            _mm_setr_ps(codec_detail::nvfp4_scale(scales[0]), codec_detail::nvfp4_scale(scales[1]),
                        codec_detail::nvfp4_scale(scales[2]), codec_detail::nvfp4_scale(scales[3])),
            g_vec);
        const int base = block * 2;
        for (int m = 0; m < Rows; ++m) {
            const CpuQ8Small* in = inputs[m] + base;
            const auto x = join(load_bytes(in[0].values), load_bytes(in[1].values));
            const auto signed_x = _mm512_mask_sub_epi8(x, sign_mask, zero, x);
            const auto products = _mm512_dpbusd_epi32(zero, abs_codes, signed_x);
            const auto halves = _mm256_hadd_epi32(
                _mm512_castsi512_si256(products), _mm512_maskz_extracti64x4_epi64(0xf, products, 1));
            const auto groups = _mm256_hadd_epi32(halves, halves);
            const auto dots = _mm_cvtepi32_ps(_mm_unpacklo_epi32(
                _mm256_castsi256_si128(groups), _mm256_extracti128_si256(groups, 1)));
            const auto a_scale = _mm_setr_ps(in[0].scale, in[0].scale, in[1].scale, in[1].scale);
            const auto terms = _mm_mul_ps(_mm_mul_ps(w_scale, a_scale), dots);
            const auto pairs = _mm_hadd_ps(terms, terms);
            sums[m] += _mm_cvtss_f32(pairs);
            sums[m] += _mm_cvtss_f32(_mm_shuffle_ps(pairs, pairs, _MM_SHUFFLE(1, 1, 1, 1)));
        }
    }
    for (int m = 0; m < Rows; ++m) out[m] = sums[m];
}
}  // namespace

CpuMoeMappedNvfp4::Rows cpu_moe_avx512_mapped_nvfp4_rows() {
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* const* inputs, int cols, int count, float* out) {
        switch (count) {
            case 1: return avx512_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs, cols, out);
            case 2: return avx512_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs, cols, out);
            case 3: return avx512_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs, cols, out);
            case 4: return avx512_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs, cols, out);
            default:
                for (int i = 0; i < count;) {
                    const int n = std::min(4, count - i);
                    switch (n) {
                        case 1: avx512_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 2: avx512_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 3: avx512_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs + i, cols, out + i); break;
                        default: avx512_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs + i, cols, out + i); break;
                    }
                    i += n;
                }
        }
    };
}

CpuMoeQ8SmallDot cpu_moe_avx512_small_dot(DType dtype) {
    if (dtype == DType::Q4_0) return dot_small<BlockQ4_0>;
    if (dtype == DType::Q8_0) return dot_small<BlockQ8_0>;
    if (const auto dot = visit_native_moe_q8_1(dtype, []<DType Type> { return basis_q8_dot<Type, true>; }))
        return dot;
    switch (dtype) {
#define FUSIONRT_CPU_BASIS_DOT(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return basis_q8_dot<DType::name, true>; else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CPU_BASIS_DOT)
#undef FUSIONRT_CPU_BASIS_DOT
        default: return nullptr;
    }
}

CpuMoeQ8SmallRows cpu_moe_avx512_basis_q8_rows(DType dtype) {
    if (const auto rows = visit_native_moe_q8_1(dtype, []<DType Type> { return basis_q8_dispatch<Type, true>; }))
        return rows;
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
    struct SignedPair { __m512i magnitude; __mmask64 signs; };
    static constexpr bool split_scale = Type == DType::Q3_K;
    static constexpr int bias_shift = Type == DType::IQ3_XXS ? 6 : Type == DType::IQ3_S ? 4 : 7;
    using Pair = std::conditional_t<split_scale, SignedPair, __m512i>;

    static FUSIONRT_MOE_INLINE Pair pair(const uint8_t* w) {
        const auto table = _mm512_broadcast_i32x4(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(nibble_grid<Type>())));
        const auto codes = pair_codes(w);
        if constexpr (split_scale) {
            const auto q = _mm512_shuffle_epi8(table, codes);
            return {_mm512_abs_epi8(q), _mm512_movepi8_mask(q)};
        } else {
            // VNNI accepts unsigned weights. For 32-channel scales, the existing
            // activation sum cheaply removes a constant bias (no sign masks).
            const auto shifted = _mm512_add_epi8(table, _mm512_set1_epi8(static_cast<char>(1 << bias_shift)));
            return _mm512_shuffle_epi8(shifted, codes);
        }
    }

    template<int First>
    static FUSIONRT_MOE_INLINE auto load(const uint8_t* w) {
        return std::array{pair(w + First * 16), pair(w + (First + 2) * 16)};
    }

    static FUSIONRT_MOE_INLINE __m512i dot(const Pair& w, const CpuQ8Small* x) {
        const auto a = join(load_bytes(x[0].values), load_bytes(x[1].values));
        if constexpr (split_scale) {
            const auto signed_a = _mm512_mask_sub_epi8(a, w.signs, _mm512_setzero_si512(), a);
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w.magnitude, signed_a);
        } else {
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
        }
    }

    static FUSIONRT_MOE_INLINE __m256i dot4(const std::array<Pair, 2>& w, const CpuQ8Small* x) {
        const auto lo = dot(w[0], x), hi = dot(w[1], x + 2);
        const auto sums = reduce_four_groups(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1),
                                            _mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
        if constexpr (split_scale) return sums;
        else {
            // The finish combines the two halves in integer precision before scaling.
            const auto correction = _mm_slli_epi32(_mm_setr_epi32(x[0].sum, x[1].sum, x[2].sum, x[3].sum), bias_shift);
            return _mm256_inserti128_si256(sums, _mm_sub_epi32(_mm256_castsi256_si128(sums), correction), 0);
        }
    }

    static FUSIONRT_MOE_INLINE std::array<int, 2> dot_pair(const Pair& w, const CpuQ8Small* x) {
        static_assert(!split_scale);
        const auto d = dot(w, x);
        return {horizontal_sum(_mm512_castsi512_si256(d)) - x[0].sum * (1 << bias_shift),
                horizontal_sum(_mm512_extracti64x4_epi64(d, 1)) - x[1].sum * (1 << bias_shift)};
    }
};

struct RepackedQ4Vnni {
    using Vec = __m512i;
    struct Pair { Vec values, scales; };
    static int sum(Vec v) {
        return horizontal_sum(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)));
    }
    static FUSIONRT_MOE_INLINE Pair pair(const uint8_t* w, const uint8_t* scales) {
        return {pair_codes(w), join(_mm256_set1_epi32(scales[0]), _mm256_set1_epi32(scales[1]))};
    }
    static FUSIONRT_MOE_INLINE Vec accumulate(Vec sum, const Pair& p, const int8_t* x) {
        const auto q = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p.values, _mm512_loadu_si512(x));
        return _mm512_add_epi32(sum, _mm512_mullo_epi32(q, p.scales));
    }
};
}  // namespace

CpuMoeQ8SmallDot vnni_small_dot(DType type) {
    return visit_small_repacked<RepackedDecode512>(type, []<class Kernel> { return repacked_dot<Kernel>; });
}

CpuMoeQ8SmallRows vnni_small_rows(DType type) {
    return visit_small_repacked<RepackedDecode512>(type, []<class Kernel> { return repacked_rows<Kernel>; });
}

CpuMoeQ8Dot vnni_q8_dot(DType type) {
    return type == DType::Q4_K ? repacked_dot<RepackedQ4<RepackedQ4Vnni>> : nullptr;
}

CpuMoeQ8Rows vnni_q8_rows(DType type) {
    return type == DType::Q4_K ? repacked_rows<RepackedQ4<RepackedQ4Vnni>> : nullptr;
}
}  // namespace cpu_moe_repack
}  // namespace fusionrt
