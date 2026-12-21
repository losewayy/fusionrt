#include "fusionrt/packed_weight_source.h"

#include <immintrin.h>

namespace fusionrt {

namespace {

// Exchange the upper nibble of byte i with the lower nibble of byte i+4,
// then zip the halves of each 64-bit word. Each lane handles one group.
inline __m256i transpose_codes(const uint8_t* values) noexcept {
    const auto src = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values));
    const auto swap = _mm256_and_si256(_mm256_xor_si256(src, _mm256_srli_epi64(src, 28)),
                                        _mm256_set1_epi64x(0x00000000f0f0f0f0LL));
    const auto codes = _mm256_xor_si256(src, _mm256_xor_si256(swap, _mm256_slli_epi64(swap, 28)));
    return _mm256_shuffle_epi8(codes, _mm256_setr_epi8(
        0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15,
        0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15));
}

// Eight 36-byte blocks fill nine aligned vectors. Output vector I begins
// with I words from the previous rotated block, then scale I, then codes.
// Keeping the 32-byte stores contiguous avoids fetching old staging lines.
template<int I>
inline void stream_blocks(const uint8_t* values, __m256i scales, __m256i previous,
                          __m256i* dst) noexcept {
    const auto codes = transpose_codes(values + I * 32);
    auto rotated = codes;
    if constexpr (I != 7) {
        constexpr int r = 7 - I;
        const auto idx = _mm256_setr_epi32(r, (r+1)%8, (r+2)%8, (r+3)%8,
                                            (r+4)%8, (r+5)%8, (r+6)%8, (r+7)%8);
        rotated = _mm256_permutevar8x32_epi32(codes, idx);
    }
    const auto row = _mm256_blend_epi32(rotated, previous, (1 << I) - 1);
    _mm256_stream_si256(dst + I, _mm256_blend_epi32(row, scales, 1 << I));
    if constexpr (I == 7) {
        _mm256_stream_si256(dst + 8, rotated);
    } else {
        stream_blocks<I + 1>(values, scales, rotated, dst);
    }
}

template<DType Format>
void encode_nvfp4_blocks_avx2(const uint8_t* packed, const uint8_t* scales, float global,
                              uint8_t* output, size_t first, size_t count, size_t) noexcept {
    constexpr size_t stride = dtype_type_size(Format);
    if constexpr (Format == DType::NVFP4) {
        static_assert(stride == 36);
        // Whole cache lines only. Small or unaligned slices keep the original
        // encoder. The 35B projection has 16384 blocks and starts page-aligned
        // in the DMA ring for an unsplit expert upload.
        if (count >= 4096 && (reinterpret_cast<uintptr_t>(output) & 63u) == 0) {
            const size_t bulk = count - count % 16;
            for (size_t b = first; b < first + bulk; b += 8, output += 8 * stride) {
                const auto scale8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scales + b * 4));
                stream_blocks<0>(packed + b * 32, scale8, _mm256_setzero_si256(),
                                 reinterpret_cast<__m256i*>(output));
            }
            _mm_sfence();  // Publish all streaming writes before return to the DMA submitter.
            first += bulk;
            count -= bulk;
            if (!count) return;
        }
    }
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
