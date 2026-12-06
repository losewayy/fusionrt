#include "fusionrt/packed_weight_source.h"

#include <immintrin.h>

namespace fusionrt {

namespace {

template<DType Format>
void encode_nvfp4_blocks_avx2(const uint8_t* packed, const uint8_t* scales, float global,
                              uint8_t* output, size_t first, size_t count) noexcept {
    constexpr size_t stride = dtype_type_size(Format);
    // Each group of eight source bytes contains two runs of four. Duplicate
    // bytes from each half into the corresponding 16-bit lanes, then transpose
    // their nibbles from adjacent pairs to the layout consumed by WeightCodec.
    const auto first_half = _mm256_setr_epi8(
        0, 0, 1, 1, 2, 2, 3, 3, 8, 8, 9, 9, 10, 10, 11, 11,
        0, 0, 1, 1, 2, 2, 3, 3, 8, 8, 9, 9, 10, 10, 11, 11);
    const auto second_half = _mm256_add_epi8(first_half, _mm256_set1_epi8(4));
    for (size_t b = first; b < first + count; ++b, output += stride) {
        std::memcpy(output, scales + b * 4, 4);
        const auto src = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + b * 32));
        const auto lo = _mm256_shuffle_epi8(src, first_half);
        const auto hi = _mm256_shuffle_epi8(src, second_half);
        const auto low_nibbles = _mm256_or_si256(
            _mm256_and_si256(lo, _mm256_set1_epi16(0x000f)),
            _mm256_and_si256(_mm256_srli_epi16(lo, 4), _mm256_set1_epi16(0x0f00)));
        const auto high_nibbles = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(hi, 4), _mm256_set1_epi16(0x00f0)),
            _mm256_and_si256(hi, _mm256_set1_epi16(static_cast<int16_t>(0xf000))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 4),
                            _mm256_or_si256(low_nibbles, high_nibbles));
        if constexpr (Format == DType::NVFP4_SCALED)
            std::memcpy(output + dtype_type_size(DType::NVFP4), &global, sizeof(global));
    }
}

}  // namespace

PackedWeightSource::Encode nvfp4_encoder_avx2(bool scaled) noexcept {
    return scaled ? encode_nvfp4_blocks_avx2<DType::NVFP4_SCALED>
                  : encode_nvfp4_blocks_avx2<DType::NVFP4>;
}

}  // namespace fusionrt
