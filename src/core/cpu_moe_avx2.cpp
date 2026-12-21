#include "cpu_moe.h"
#include "fusionrt/weight_codec.h"
#include <cmath>

#ifdef __AVX2__
#include "cpu_moe_x86_repack.h"
#endif

namespace fusionrt {

#ifdef __AVX2__
namespace cpu_moe_repack {
CpuMoeQ8SmallDot avx2_small_dot(DType type) {
    return visit_small_repacked<RepackedDecode256>(type, []<class Kernel> { return repacked_dot<Kernel>; });
}

CpuMoeQ8SmallRows avx2_small_rows(DType type) {
    return visit_small_repacked<RepackedDecode256>(type, []<class Kernel> { return repacked_rows<Kernel>; });
}

CpuMoeQ8Dot avx2_q8_dot(DType type) {
    return type == DType::Q4_K ? repacked_dot<RepackedQ4<RepackedQ4Avx2>> : nullptr;
}

CpuMoeQ8Rows avx2_q8_rows(DType type) {
    return type == DType::Q4_K ? repacked_rows<RepackedQ4<RepackedQ4Avx2>> : nullptr;
}
}  // namespace cpu_moe_repack

namespace {

float horizontal_sum(__m256 sum) {
    __m128 lanes = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    lanes = _mm_hadd_ps(lanes, lanes);
    return _mm_cvtss_f32(_mm_hadd_ps(lanes, lanes));
}

__m256 load_nibbles(const uint8_t* data, bool high) {
    auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(data));
    if (high) bytes = _mm_srli_epi16(bytes, 4);
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(bytes, _mm_set1_epi8(15))));
}

float dot_f32(const uint8_t* row, const float* input, int cols) {
    const auto* weights = reinterpret_cast<const float*>(row);
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= cols; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(weights + i), _mm256_loadu_ps(input + i), sum);
    }
    float result = horizontal_sum(sum);
    for (; i < cols; ++i) result += weights[i] * input[i];
    return result;
}

float dot_q4_0(const uint8_t* row, const float* input, int cols) {
    const auto* blocks = reinterpret_cast<const BlockQ4_0*>(row);
    __m256 sum = _mm256_setzero_ps();
    const auto bias = _mm256_set1_ps(8.0f);
    for (int i = 0; i < cols; i += 32) {
        const auto& block = blocks[i / 32];
        const auto scale = _mm256_set1_ps(fp16_to_fp32(block.d));
        for (int j = 0; j < 32; j += 8) {
            const auto quant = load_nibbles(block.qs + (j & 15), j >= 16);
            const auto values = _mm256_mul_ps(_mm256_sub_ps(quant, bias), scale);
            sum = _mm256_fmadd_ps(values, _mm256_loadu_ps(input + i + j), sum);
        }
    }
    return horizontal_sum(sum);
}

float dot_q4_k(const uint8_t* row, const float* input, int cols) {
    const auto* blocks = reinterpret_cast<const BlockQ4_K*>(row);
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < cols; i += 256) {
        const auto& block = blocks[i / 256];
        const float d = fp16_to_fp32(block.d);
        const float dm = fp16_to_fp32(block.dmin);
        for (int sub = 0; sub < 8; ++sub) {
            const unsigned sm = unpack_k_scale_min(block.scales, sub);
            const auto scale = _mm256_set1_ps(d * static_cast<float>(sm & 63));
            const auto min = _mm256_set1_ps(dm * static_cast<float>(sm >> 8));
            const auto* packed = block.qs + sub / 2 * 32;
            const auto* x = input + i + sub * 32;
            for (int j = 0; j < 32; j += 8) {
                const auto quant = load_nibbles(packed + j, (sub & 1) != 0);
                const auto values = _mm256_sub_ps(_mm256_mul_ps(quant, scale), min);
                sum = _mm256_fmadd_ps(values, _mm256_loadu_ps(x + j), sum);
            }
        }
    }
    return horizontal_sum(sum);
}

float dot_q6_k(const uint8_t* row, const float* input, int cols) {
    const auto* blocks = reinterpret_cast<const BlockQ6_K*>(row);
    const auto low_mask = _mm_set1_epi8(15);
    const auto high_mask = _mm_set1_epi8(3);
    const auto bias = _mm_set1_epi8(32);
    __m256 lo_sum = _mm256_setzero_ps(), hi_sum = _mm256_setzero_ps();
    for (int i = 0; i < cols; i += 256) {
        const auto& block = blocks[i / 256];
        const float d = fp16_to_fp32(block.d);
        for (int sub = 0; sub < 16; ++sub) {
            const int half = sub / 8;
            const int part = (sub / 2) % 4;
            const int lane = (sub % 2) * 16;
            const auto* ql = block.ql + half * 64 + (part % 2) * 32 + lane;
            const auto* qh = block.qh + half * 32 + lane;
            auto low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql));
            const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
            if (part >= 2) low = _mm_srli_epi16(low, 4);
            const auto high_bits = _mm_and_si128(_mm_srl_epi16(high, _mm_cvtsi32_si128(part * 2)), high_mask);
            const auto values = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(low, low_mask), _mm_slli_epi16(high_bits, 4)), bias);
            const auto scale = _mm256_set1_ps(d * static_cast<float>(block.scales[sub]));
            const auto lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
            const auto hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(values, 8)));
            const float* x = input + i + sub * 16;
            lo_sum = _mm256_fmadd_ps(_mm256_mul_ps(lo, scale), _mm256_loadu_ps(x), lo_sum);
            hi_sum = _mm256_fmadd_ps(_mm256_mul_ps(hi, scale), _mm256_loadu_ps(x + 8), hi_sum);
        }
    }
    return horizontal_sum(_mm256_add_ps(lo_sum, hi_sum));
}

template<int Rows>
void dot_q8_0_rows(const uint8_t* row, const float* const* input, int cols, float* result) {
    const auto* blocks = reinterpret_cast<const BlockQ8_0*>(row);
    __m256 sums[Rows]{};
    for (int i = 0; i < cols; i += 32) {
        const auto& block = blocks[i / 32];
        const auto scale = _mm256_set1_ps(fp16_to_fp32(block.d));
        for (int j = 0; j < 32; j += 8) {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block.qs + j));
            const auto quant = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            const auto values = _mm256_mul_ps(quant, scale);
            for (int m = 0; m < Rows; ++m)
                sums[m] = _mm256_fmadd_ps(values, _mm256_loadu_ps(input[m] + i + j), sums[m]);
        }
    }
    for (int m = 0; m < Rows; ++m) result[m] = horizontal_sum(sums[m]);
}

float dot_q8_0(const uint8_t* row, const float* input, int cols) {
    float result;
    dot_q8_0_rows<1>(row, &input, cols, &result);
    return result;
}

void dot_q8_0_dispatch(const uint8_t* w, const float* const* x, int cols, int count, float* out) {
    switch (count) {
        case 1: return dot_q8_0_rows<1>(w, x, cols, out);
        case 2: return dot_q8_0_rows<2>(w, x, cols, out);
        case 3: return dot_q8_0_rows<3>(w, x, cols, out);
        case 4: return dot_q8_0_rows<4>(w, x, cols, out);
        default: throw std::invalid_argument("Invalid CPU expert microbatch");
    }
}

int sum_i32(__m256i sum) {
    auto lanes = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    lanes = _mm_hadd_epi32(lanes, lanes);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(lanes, lanes));
}

float dot_q2_k_q8(const uint8_t* row, const CpuQ8K* input, int cols) {
    float value;
    cpu_moe_x86::dot_k_rows<BlockQ2_K, false, 1>(row, &input, cols, &value);
    return value;
}

float dot_q5_k_q8(const uint8_t* row, const CpuQ8K* input, int cols) {
    float value;
    cpu_moe_x86::dot_k_rows<BlockQ5_K, false, 1>(row, &input, cols, &value);
    return value;
}

float dot_q4_k_q8(const uint8_t* row, const CpuQ8K* input, int cols) {
    const auto* blocks = reinterpret_cast<const BlockQ4_K*>(row);
    const auto nibble = _mm256_set1_epi8(15);
    float result = 0;
    for (int i = 0; i < cols / 256; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        const cpu_moe_x86::Q4KScales meta(w);
        const auto min8 = _mm_set_epi32(0, 0, static_cast<int32_t>(meta.min1), static_cast<int32_t>(meta.min0));
        const auto min16 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(min8, min8));
        const auto bias = sum_i32(_mm256_madd_epi16(min16,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.sums))));
        auto sum = _mm256_setzero_si256();
        auto pair = [&]<int Pair>() {
            const auto packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs + Pair * 32));
            auto half = [&]<int J>() {
                constexpr int sub = 2 * Pair + J;
                const auto q = _mm256_and_si256(J ? _mm256_srli_epi16(packed, 4) : packed, nibble);
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.values + sub * 32));
                const auto s = _mm256_set1_epi16(static_cast<int16_t>(meta.scale(sub)));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), s));
            };
            half.template operator()<0>();
            half.template operator()<1>();
        };
        pair.template operator()<0>();
        pair.template operator()<1>();
        pair.template operator()<2>();
        pair.template operator()<3>();
        result += x.scale * (fp16_to_fp32(w.d) * sum_i32(sum) - fp16_to_fp32(w.dmin) * bias);
    }
    return result;
}

float dot_q6_k_q8(const uint8_t* row, const CpuQ8K* input, int cols) {
    const auto* blocks = reinterpret_cast<const BlockQ6_K*>(row);
    const auto nibble = _mm256_set1_epi8(15), two_bits = _mm256_set1_epi8(3);
    float result = 0;
    for (int i = 0; i < cols / 256; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        auto sum = _mm256_setzero_si256();
        int bias = 0;
        for (int half = 0; half < 2; ++half) {
            const auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qh + half * 32));
            for (int part = 0; part < 4; ++part) {
                const auto packed = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w.ql + half * 64 + (part % 2) * 32));
                const auto low = _mm256_and_si256(part < 2 ? packed : _mm256_srli_epi16(packed, 4), nibble);
                const auto bits = _mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(part * 2)), two_bits);
                const auto q = _mm256_or_si256(low, _mm256_slli_epi16(bits, 4));
                const int sub = half * 8 + part * 2;
                const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.values + sub * 16));
                const int lo = w.scales[sub], hi = w.scales[sub + 1];
                const auto scale = _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(hi)), _mm_set1_epi16(static_cast<short>(lo)));
                // The unsigned six-bit codes have a zero point of 32.
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), scale));
                bias += lo * x.sums[sub] + hi * x.sums[sub + 1];
            }
        }
        result += (fp16_to_fp32(w.d) * x.scale) * static_cast<float>(sum_i32(sum) - 32 * bias);
    }
    return result;
}

template<class Basis>
__m128i basis_bytes(const uint8_t* weight, int word) {
    if constexpr (Basis::kNibbleGrid) {
        const uint64_t indices = Basis::nibble_word(weight, word) |
            (uint64_t{Basis::nibble_word(weight, word + 1)} << 32);
        const auto grid = _mm_loadu_si128(reinterpret_cast<const __m128i*>(Basis::nibble_grid()));
        return _mm_shuffle_epi8(grid, _mm_cvtsi64_si128(static_cast<int64_t>(indices)));
    } else {
        const uint64_t packed = Basis::decode_word(weight, word) |
            (uint64_t{Basis::decode_word(weight, word + 1)} << 32);
        return _mm_cvtsi64_si128(static_cast<int64_t>(packed));
    }
}

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
template<DType Type, int Rows>
void basis_f32_rows(const uint8_t* weight, const float* const* input, int cols, float* result) {
    using Basis = IntegerWeightBasis<Type>;
    std::fill_n(result, Rows, 0.f);
    for (int block = 0; block < cols; block += Basis::kBlockSize, weight += Basis::kBlockBytes) {
        float sum[Rows]{};
        if constexpr (!is_weight_codec_dtype(Type)) std::copy_n(result, Rows, sum);
        for (int first = 0; first < Basis::kBlockSize; first += Basis::kMmqScaleSize) {
            const auto group = Basis::group_params(weight, first);
            const auto scale = _mm256_set1_ps(group.scale);
            for (int i = first; i < first + Basis::kMmqScaleSize; i += 8) {
                const auto word = basis_bytes<Basis>(weight, i / 4);
                auto value = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(word)), scale);
                if constexpr (Basis::kAffine)
                    value = _mm256_add_ps(value, _mm256_set1_ps(group.offset));
                for (int m = 0; m < Rows; ++m) {
                    const auto product = _mm256_mul_ps(value, _mm256_loadu_ps(input[m] + block + i));
                    alignas(32) float terms[8];
                    _mm256_store_ps(terms, product);
                    // Match the scalar reference's block or row reduction.
                    for (const float term : terms) sum[m] += term;
                }
            }
        }
        if constexpr (is_weight_codec_dtype(Type)) {
            for (int m = 0; m < Rows; ++m) result[m] += sum[m];
        } else std::copy_n(sum, Rows, result);
    }
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

template<DType Type>
float basis_f32_dot(const uint8_t* w, const float* x, int cols) {
    float out;
    basis_f32_rows<Type, 1>(w, &x, cols, &out);
    return out;
}

template<DType Type>
void basis_f32_dispatch(const uint8_t* w, const float* const* x, int cols, int count, float* out) {
    switch (count) {
        case 1: return basis_f32_rows<Type, 1>(w, x, cols, out);
        case 2: return basis_f32_rows<Type, 2>(w, x, cols, out);
        case 3: return basis_f32_rows<Type, 3>(w, x, cols, out);
        case 4: return basis_f32_rows<Type, 4>(w, x, cols, out);
        default: throw std::invalid_argument("Invalid CPU expert microbatch");
    }
}

template<class Visitor>
auto visit_slow_basis(DType dtype, Visitor visit) -> decltype(visit.template operator()<DType::Q4_1>()) {
    switch (dtype) {
        case DType::Q4_1: return visit.template operator()<DType::Q4_1>();
        case DType::Q5_K: return visit.template operator()<DType::Q5_K>();
#define FUSIONRT_SLOW_BASIS(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return visit.template operator()<DType::name>(); \
    else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_SLOW_BASIS)
#undef FUSIONRT_SLOW_BASIS
        default: return nullptr;
    }
}

}  // namespace
#endif

CpuMoeDot cpu_moe_avx2_dot(DType dtype) {
#ifdef __AVX2__
    switch (dtype) {
        case DType::F32: return dot_f32;
        case DType::Q4_0: return dot_q4_0;
        case DType::Q4_K: return dot_q4_k;
        case DType::Q6_K: return dot_q6_k;
        case DType::Q8_0: return dot_q8_0;
        default: return visit_slow_basis(dtype, []<DType Type> { return basis_f32_dot<Type>; });
    }
#else
    (void)dtype;
    return nullptr;
#endif
}

CpuMoeF32Rows cpu_moe_avx2_f32_rows(DType dtype) {
#ifdef __AVX2__
    if (dtype == DType::Q8_0) return dot_q8_0_dispatch;
    return visit_slow_basis(dtype, []<DType Type> { return basis_f32_dispatch<Type>; });
#else
    (void)dtype;
    return nullptr;
#endif
}

CpuMoeMappedNvfp4::Dot cpu_moe_avx2_mapped_nvfp4_dot() {
#ifdef __AVX2__
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* input, int cols) {
        using namespace cpu_moe_x86;
        const auto grid = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
        float sum = 0.f;
        for (int group = 0; group < cols / 32; ++group, weight += 16, scales += 2) {
            const auto packed = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight)));
            // Each widened word becomes two adjacent 8-bit indices.
            const auto even = _mm256_and_si256(packed, _mm256_set1_epi16(15));
            const auto odd = _mm256_and_si256(_mm256_slli_epi16(packed, 4), _mm256_set1_epi16(0x0f00));
            const auto codes = _mm256_shuffle_epi8(grid, _mm256_or_si256(even, odd));
            const auto& x = input[group];
            const auto dots = dot_unsigned_halves<false>(
                _mm256_abs_epi8(codes), _mm256_sign_epi8(load_bytes(x.values), codes));
            const float lo = codec_detail::nvfp4_scale(scales[0]) * global;
            const float hi = codec_detail::nvfp4_scale(scales[1]) * global;
            sum += (lo * x.scale) * static_cast<float>(dots[0]) +
                   (hi * x.scale) * static_cast<float>(dots[1]);
        }
        return sum;
    };
#else
    return nullptr;
#endif
}

#ifdef __AVX2__
namespace {
template<int Rows>
void avx2_mapped_nvfp4_rows_impl(const uint8_t* weight, const uint8_t* scales, float global,
                                 const CpuQ8Small* const* inputs, int cols, float* out) {
    using namespace cpu_moe_x86;
    const auto grid = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
    float sums[Rows]{};
    for (int group = 0; group < cols / 32; ++group, weight += 16, scales += 2) {
        const auto packed = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight)));
        const auto even = _mm256_and_si256(packed, _mm256_set1_epi16(15));
        const auto odd = _mm256_and_si256(_mm256_slli_epi16(packed, 4), _mm256_set1_epi16(0x0f00));
        const auto codes = _mm256_shuffle_epi8(grid, _mm256_or_si256(even, odd));
        const auto abs_codes = _mm256_abs_epi8(codes);
        const float lo = codec_detail::nvfp4_scale(scales[0]) * global;
        const float hi = codec_detail::nvfp4_scale(scales[1]) * global;
        for (int m = 0; m < Rows; ++m) {
            const auto& x = inputs[m][group];
            const auto dots = dot_unsigned_halves<false>(
                abs_codes, _mm256_sign_epi8(load_bytes(x.values), codes));
            sums[m] += (lo * x.scale) * static_cast<float>(dots[0]) +
                       (hi * x.scale) * static_cast<float>(dots[1]);
        }
    }
    for (int m = 0; m < Rows; ++m) out[m] = sums[m];
}
}  // namespace
#endif

CpuMoeMappedNvfp4::Rows cpu_moe_avx2_mapped_nvfp4_rows() {
#ifdef __AVX2__
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* const* inputs, int cols, int count, float* out) {
        switch (count) {
            case 1: return avx2_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs, cols, out);
            case 2: return avx2_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs, cols, out);
            case 3: return avx2_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs, cols, out);
            case 4: return avx2_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs, cols, out);
            default:
                for (int i = 0; i < count;) {
                    const int n = std::min(4, count - i);
                    switch (n) {
                        case 1: avx2_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 2: avx2_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 3: avx2_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs + i, cols, out + i); break;
                        default: avx2_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs + i, cols, out + i); break;
                    }
                    i += n;
                }
        }
    };
#else
    return nullptr;
#endif
}

#ifdef __AVX2__
namespace {

// Exact branchless bias-add FP8 E4M3 -> F32 conversion without F16C or
// subnormal F32 penalties, matching codec_detail::fp8_value<DType::F8_E4M3>
// across all 256 code points (+0.0, -0.0, subnormals, normals, +-448, +-qNaN).
inline __m256 fp8_e4m3_x8_to_f32(const uint8_t* p) {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m256i u = _mm256_cvtepu8_epi32(raw);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x80)), 24);
    const __m256i mag = _mm256_and_si256(u, _mm256_set1_epi32(0x7f));
    const __m256i norm_bits = _mm256_add_epi32(_mm256_set1_epi32(0x3c000000), _mm256_slli_epi32(mag, 20));
    const __m256i sub_bits = _mm256_or_si256(_mm256_set1_epi32(0x3c800000), _mm256_slli_epi32(mag, 20));
    const __m256 sub_f = _mm256_sub_ps(_mm256_castsi256_ps(sub_bits), _mm256_set1_ps(1.0f / 64.0f));
    const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), mag));
    __m256 val = _mm256_blendv_ps(_mm256_castsi256_ps(norm_bits), sub_f, is_sub);
    const __m256 is_nan = _mm256_castsi256_ps(_mm256_cmpeq_epi32(mag, _mm256_set1_epi32(127)));
    val = _mm256_blendv_ps(val, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fc00000)), is_nan);
    return _mm256_or_ps(val, _mm256_castsi256_ps(sign));
}

inline float load_fp8_scale(const float* p) {
    float s = 0.0f;
    std::memcpy(&s, p, sizeof(float));
    return s;
}

template <bool BlockPacked>
float avx2_mapped_fp8_dot_impl(const uint8_t* w, const float* row_scale_ptr,
                               const float* input, int cols) {
    const int nblocks = cols / 128;
    if (nblocks <= 0) return 0.0f;
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    float row_scale = 0.0f;
    // BlockPacked F8_E4M3_SCALED assumes uniform per-row channel scale
    // (ChannelFp8 invariant from ExpertStore); reading block 0's trailing float suffices.
    if constexpr (BlockPacked) std::memcpy(&row_scale, w + 128, sizeof(float));
    else row_scale = load_fp8_scale(row_scale_ptr);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* wp = w + static_cast<size_t>(b) * kBlockStep;
        const float* xp = input + static_cast<size_t>(b) * 128;
        for (int j = 0; j < 128; j += 16) {
            acc0 = _mm256_fmadd_ps(fp8_e4m3_x8_to_f32(wp + j), _mm256_loadu_ps(xp + j), acc0);
            acc1 = _mm256_fmadd_ps(fp8_e4m3_x8_to_f32(wp + j + 8), _mm256_loadu_ps(xp + j + 8), acc1);
        }
    }
    return horizontal_sum(_mm256_add_ps(acc0, acc1)) * row_scale;
}

template <int Rows, bool BlockPacked>
void avx2_mapped_fp8_rows_impl(const uint8_t* w, const float* row_scale_ptr,
                               const float* const* inputs, int cols, float* out) {
    const int nblocks = cols / 128;
    if (nblocks <= 0) {
        for (int m = 0; m < Rows; ++m) out[m] = 0.0f;
        return;
    }
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    float row_scale = 0.0f;
    // BlockPacked F8_E4M3_SCALED assumes uniform per-row channel scale
    // (ChannelFp8 invariant from ExpertStore); reading block 0's trailing float suffices.
    if constexpr (BlockPacked) std::memcpy(&row_scale, w + 128, sizeof(float));
    else row_scale = load_fp8_scale(row_scale_ptr);
    __m256 acc[Rows];
    for (int m = 0; m < Rows; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* wp = w + static_cast<size_t>(b) * kBlockStep;
        const size_t x_base = static_cast<size_t>(b) * 128;
        for (int j = 0; j < 128; j += 8) {
            const __m256 wv = fp8_e4m3_x8_to_f32(wp + j);
            for (int m = 0; m < Rows; ++m)
                acc[m] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(inputs[m] + x_base + j), acc[m]);
        }
    }
    for (int m = 0; m < Rows; ++m) out[m] = horizontal_sum(acc[m]) * row_scale;
}

template <bool BlockPacked>
void avx2_mapped_fp8_rows_dispatch(const uint8_t* w, const float* row_scale,
                                   const float* const* inputs, int cols, int count, float* out) {
    for (int i = 0; i < count;) {
        const int n = std::min(4, count - i);
        switch (n) {
            case 1: avx2_mapped_fp8_rows_impl<1, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 2: avx2_mapped_fp8_rows_impl<2, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 3: avx2_mapped_fp8_rows_impl<3, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            default: avx2_mapped_fp8_rows_impl<4, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
        }
        i += n;
    }
}

}  // namespace
#endif

CpuMoeMappedFp8::Dot cpu_moe_avx2_mapped_fp8_dot() {
#ifdef __AVX2__
    return [](const uint8_t* w, const float* row_scale, const float* input, int cols, bool block_packed) {
        return block_packed ? avx2_mapped_fp8_dot_impl<true>(w, row_scale, input, cols)
                            : avx2_mapped_fp8_dot_impl<false>(w, row_scale, input, cols);
    };
#else
    return nullptr;
#endif
}

CpuMoeMappedFp8::Rows cpu_moe_avx2_mapped_fp8_rows() {
#ifdef __AVX2__
    return [](const uint8_t* w, const float* row_scale, const float* const* inputs,
              int cols, int count, float* out, bool block_packed) {
        if (block_packed) avx2_mapped_fp8_rows_dispatch<true>(w, row_scale, inputs, cols, count, out);
        else avx2_mapped_fp8_rows_dispatch<false>(w, row_scale, inputs, cols, count, out);
    };
#else
    return nullptr;
#endif
}

CpuMoeQ8SmallDot cpu_moe_avx2_basis_q8_dot(DType dtype) {
#ifdef __AVX2__
    const auto visit = []<DType Type> { return cpu_moe_x86::basis_q8_dot<Type, false>; };
    if (const auto dot = visit_native_moe_q8_1(dtype, visit)) return dot;
    return visit_slow_basis(dtype, visit);
#else
    (void)dtype;
    return nullptr;
#endif
}

CpuMoeQ8SmallRows cpu_moe_avx2_basis_q8_rows(DType dtype) {
#ifdef __AVX2__
    if (dtype == DType::Q8_0) return cpu_moe_x86::basis_q8_dispatch<DType::Q8_0, false>;
    const auto visit = []<DType Type> { return cpu_moe_x86::basis_q8_dispatch<Type, false>; };
    if (const auto rows = visit_native_moe_q8_1(dtype, visit)) return rows;
    return visit_slow_basis(dtype, visit);
#else
    (void)dtype;
    return nullptr;
#endif
}

CpuMoeQ8Dot cpu_moe_avx2_q8_dot(DType dtype) {
#ifdef __AVX2__
    if (dtype == DType::Q2_K) return dot_q2_k_q8;
    if (dtype == DType::Q4_K) return dot_q4_k_q8;
    if (dtype == DType::Q5_K) return dot_q5_k_q8;
    if (dtype == DType::Q6_K) return dot_q6_k_q8;
#else
    (void)dtype;
#endif
    return nullptr;
}

CpuMoeQ8Rows cpu_moe_avx2_q8_rows(DType dtype) {
#ifdef __AVX2__
    if (dtype == DType::Q2_K) return cpu_moe_x86::dot_k_dispatch<BlockQ2_K, false>;
    if (dtype == DType::Q4_K) return cpu_moe_x86::dot_k_dispatch<BlockQ4_K, false>;
    if (dtype == DType::Q5_K) return cpu_moe_x86::dot_k_dispatch<BlockQ5_K, false>;
    if (dtype == DType::Q6_K) return cpu_moe_x86::dot_k_dispatch<BlockQ6_K, false>;
#else
    (void)dtype;
#endif
    return nullptr;
}

#ifdef __AVX2__
// A tiny finite peak can overflow its reciprocal even though x / peak is bounded.
static inline __m256i quantize_activation(__m256 x, float peak, float inv) {
    const auto scaled = std::isfinite(inv) ? _mm256_mul_ps(x, _mm256_set1_ps(inv)) :
        _mm256_mul_ps(_mm256_div_ps(x, _mm256_set1_ps(peak)), _mm256_set1_ps(127.0f));
    return _mm256_cvtps_epi32(scaled);
}
#endif

void cpu_moe_avx2_quantize_q8(const float* input, CpuQ8K* output, int cols) {
#ifdef __AVX2__
    const auto sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const auto bias = _mm_set1_epi8(-128);
    const auto infinity = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
    const auto finite_load = [&](const float* p) {
        const auto x = _mm256_loadu_ps(p);
        const auto finite = _mm256_cmp_ps(_mm256_and_ps(x, sign_clear), infinity, _CMP_LT_OQ);
        return _mm256_and_ps(x, finite);
    };
    for (int i = 0; i < cols; i += 256) {
        auto& block = output[i / 256];
        auto maxima = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8)
            maxima = _mm256_max_ps(maxima, _mm256_and_ps(finite_load(input + i + j), sign_clear));
        auto peak = _mm_max_ps(_mm256_castps256_ps128(maxima), _mm256_extractf128_ps(maxima, 1));
        peak = _mm_max_ps(peak, _mm_movehl_ps(peak, peak));
        peak = _mm_max_ss(peak, _mm_shuffle_ps(peak, peak, _MM_SHUFFLE(0, 0, 0, 1)));
        const float max = _mm_cvtss_f32(peak);
        block.scale = max / 127.0f;
        const float inv = max > 0 ? 127.0f / max : 0.0f;
        for (int sub = 0; sub < 16; ++sub) {
            const float* x = input + i + sub * 16;
            const auto a = quantize_activation(finite_load(x), max, inv);
            const auto b = quantize_activation(finite_load(x + 8), max, inv);
            const auto lo = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            const auto hi = _mm_packs_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            const auto packed = _mm_packs_epi16(lo, hi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(block.values + sub * 16), packed);
            const auto sum = _mm_sad_epu8(_mm_xor_si128(packed, bias), _mm_setzero_si128());
            block.sums[sub] = static_cast<int16_t>(_mm_cvtsi128_si32(sum) + _mm_extract_epi16(sum, 4) - 16 * 128);
        }
    }
#else
    (void)input; (void)output; (void)cols;
#endif
}

void cpu_moe_avx2_quantize_q8_small(const float* input, CpuQ8Small* output, int cols, bool match_q8_1) {
#ifdef __AVX2__
    const auto abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const auto infinity = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
    const auto finite_load = [&](const float* p) {
        const auto x = _mm256_loadu_ps(p);
        return _mm256_and_ps(x, _mm256_cmp_ps(_mm256_and_ps(x, abs_mask), infinity, _CMP_LT_OQ));
    };
    for (int i = 0; i < cols; i += 32) {
        auto& block = output[i / 32];
        const auto a = finite_load(input + i), b = finite_load(input + i + 8);
        const auto c = finite_load(input + i + 16), d = finite_load(input + i + 24);
        const auto abs = [&](auto x) { return _mm256_and_ps(x, abs_mask); };
        const auto maxima = _mm256_max_ps(_mm256_max_ps(abs(a), abs(b)), _mm256_max_ps(abs(c), abs(d)));
        auto peak = _mm_max_ps(_mm256_castps256_ps128(maxima), _mm256_extractf128_ps(maxima, 1));
        peak = _mm_max_ps(peak, _mm_movehl_ps(peak, peak));
        peak = _mm_max_ss(peak, _mm_shuffle_ps(peak, peak, _MM_SHUFFLE(0, 0, 0, 1)));
        const float max = _mm_cvtss_f32(peak);
        const float inv = max > 0.f ? 127.0f / max : 0.f;
        block.scale = match_q8_1 ? max * (1.0f / 127.0f) : max / 127.0f;
        const auto q = [&](auto x) { return quantize_activation(x, max, inv); };
        const auto packed = _mm256_packs_epi16(_mm256_packs_epi32(q(a), q(b)), _mm256_packs_epi32(q(c), q(d)));
        const auto ordered = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        const auto values = _mm256_max_epi8(ordered, _mm256_set1_epi8(-127));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(block.values), values);
        const auto pair = _mm256_maddubs_epi16(_mm256_set1_epi8(1), values);
        block.sum = static_cast<int16_t>(sum_i32(_mm256_madd_epi16(pair, _mm256_set1_epi16(1))));
    }
#else
    (void)input; (void)output; (void)cols; (void)match_q8_1;
#endif
}

}  // namespace fusionrt
