#pragma once

#include "fusionrt/quant_basis.h"
#include "fusionrt/types.h"
#include <bit>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define FUSIONRT_CODEC_INLINE __device__ __forceinline__
#define FUSIONRT_CODEBOOK(type, name, count) static __device__ const type name[count] = {
#else
#include <array>
#define FUSIONRT_CODEC_INLINE inline
#define FUSIONRT_CODEBOOK(type, name, count) inline constexpr type name[count] = {
#endif

namespace fusionrt {
namespace codec_detail {

#include "fusionrt/detail/weight_codebooks.inc"
#undef FUSIONRT_CODEBOOK

FUSIONRT_CODEC_INLINE uint16_t le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

FUSIONRT_CODEC_INLINE uint32_t le32(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
#ifdef __CUDA_ARCH__
        return __ldg(reinterpret_cast<const uint32_t*>(p));
#else
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
#endif
    }
    return le16(p) | (static_cast<uint32_t>(le16(p + 2)) << 16);
}

FUSIONRT_CODEC_INLINE float half_bits(uint16_t bits) {
#ifdef __CUDACC__
    return __half2float(__ushort_as_half(bits));
#else
    return fp16_to_fp32(bits);
#endif
}

FUSIONRT_CODEC_INLINE float half(const uint8_t* p) {
    return half_bits(le16(p));
}

#ifdef __CUDACC__
FUSIONRT_CODEC_INLINE float float_bits(uint32_t bits) {
    return __uint_as_float(bits);
}
#else
constexpr float float_bits(uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}
#endif

template<DType Format>
FUSIONRT_CODEC_INLINE float fp8_value(uint8_t encoded) {
    static_assert(Format == DType::F8_E4M3 || Format == DType::F8_E5M2);
    constexpr bool e4m3 = Format == DType::F8_E4M3;
    constexpr unsigned mantissa_bits = e4m3 ? 3 : 2;
    constexpr unsigned bias = e4m3 ? 7 : 15;
    const unsigned magnitude = encoded & 127u, sign = (encoded & 128u) << 24;
    const unsigned exp = magnitude >> mantissa_bits;
    const unsigned mant = magnitude & ((1 << mantissa_bits) - 1);
    if constexpr (e4m3) {
        if (magnitude == 127u) return float_bits(sign | 0x7fc00000u);
    } else {
        if (exp == 31u) return float_bits(sign | (mant ? 0x7fc00000u : 0x7f800000u));
    }
    if (!exp) {
        constexpr float unit = e4m3 ? (1.f / 512) : (1.f / 65536);
        return sign ? -(mant * unit) : mant * unit;
    }
    return float_bits(sign | ((127u + exp - bias) << 23) | (mant << (23 - mantissa_bits)));
}

#ifdef __CUDACC__
FUSIONRT_CODEC_INLINE float nvfp4_scale(uint8_t encoded) {
#else
constexpr float nvfp4_scale(uint8_t encoded) noexcept {
#endif
    // The FP4 grid stores twice the E2M1 value, so halve the scale.
    const unsigned u = encoded & 127u;
    if (encoded == 127u) return 0.f; // Match ggml's unsigned scale decoder.
    const unsigned exp = u >> 3, mant = u & 7;
    return exp ? float_bits(((exp + 119) << 23) | (mant << 20)) : mant * (1.f / 1024);
}

#ifndef __CUDACC__
// 256-entry UE4M3 scale LUT matching nvfp4_scale(uint8_t) bit-for-bit.
inline constexpr std::array<float, 256> kNvfp4ScaleLut = []() constexpr {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < 256u; ++i) table[i] = nvfp4_scale(static_cast<uint8_t>(i));
    return table;
}();
#endif

FUSIONRT_CODEC_INLINE float e8m0_half(uint8_t exponent) {
    const uint32_t bits = exponent < 2 ? 0x00200000u << exponent :
        static_cast<uint32_t>(exponent - 1) << 23;
    return float_bits(bits);
}

FUSIONRT_CODEC_INLINE int signed_byte(unsigned n) {
    return static_cast<int>((n & 255u) ^ 128u) - 128;
}

FUSIONRT_CODEC_INLINE int nibble(const uint8_t* p, int i) {
    return (p[i % 16] >> (4 * (i / 16))) & 15;
}

FUSIONRT_CODEC_INLINE int ternary(uint8_t packed, int digit) {
    constexpr int pow3[] = {1, 3, 9, 27, 81};
    const auto wrapped = static_cast<uint8_t>(packed * pow3[digit]);
    return ((wrapped * 3) >> 8) - 1;
}

FUSIONRT_CODEC_INLINE unsigned signed_two_bit_word(unsigned x) {
    return ((x & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
}

FUSIONRT_CODEC_INLINE unsigned ternary_word(unsigned packed, int digit) {
    constexpr uint64_t powers = 1ull | (3ull << 8) | (9ull << 16) | (27ull << 24) | (81ull << 32);
    const unsigned power = static_cast<unsigned>(powers >> (8 * digit)) & 255;
    // Separate adjacent bytes so the base-3 multiply cannot carry across digits.
    const unsigned even = (packed & 0x00ff00ffu) * power & 0x00ff00ffu;
    const unsigned odd = (packed >> 8 & 0x00ff00ffu) * power & 0x00ff00ffu;
    return signed_two_bit_word(((3 * even) >> 8 & 0x00030003u) | (3 * odd & 0x03000300u));
}

FUSIONRT_CODEC_INLINE unsigned ptq1_tail_word(unsigned pair, int i) {
    const int digit = (i - 120) / 2;
    const unsigned a = ternary_word(pair, digit), b = ternary_word(pair, digit + 1);
    return (a & 0xffffu) | (b << 16);
}

#ifdef __CUDACC__
__device__ __forceinline__ float fp8x4_dot(float4 a, float4 w) {
    return fmaf(a.w, w.w, fmaf(a.z, w.z, fmaf(a.y, w.y, __fmul_rn(a.x, w.x))));
}

template<DType Format>
__device__ __forceinline__ float4 fp8x4_to_float4(uint32_t packed) {
    static_assert(Format == DType::F8_E4M3 || Format == DType::F8_E5M2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr __nv_fp8_interpretation_t interp =
        Format == DType::F8_E4M3 ? __NV_E4M3 : __NV_E5M2;
    const float2 lo = __half22float2(half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), interp)));
    const float2 hi = __half22float2(half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed >> 16), interp)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
#else
    return make_float4(fp8_value<Format>(static_cast<uint8_t>(packed)),
                       fp8_value<Format>(static_cast<uint8_t>(packed >> 8)),
                       fp8_value<Format>(static_cast<uint8_t>(packed >> 16)),
                       fp8_value<Format>(static_cast<uint8_t>(packed >> 24)));
#endif
}

struct Ptq1WarpBlock {
    unsigned primary, secondary, tail;

    __device__ __forceinline__ unsigned word(int sub, int lane) const {
        const int i = sub * 32 + lane * 4;
        if (i < 80) return ternary_word(primary, i / 16);
        if (i < 120) return ternary_word(secondary, (i - 80) / 8);
        return ptq1_tail_word(tail, i);
    }

    __device__ __forceinline__ float scale() const {
        return __half2float(__ushort_as_half(static_cast<uint16_t>(tail >> 16)));
    }
};
#endif

}  // namespace codec_detail

constexpr bool has_weight_codec_int8(DType format) {
    switch (format) {
        case DType::PTQ1_0: case DType::PQ2_0: case DType::Q2_0:
        case DType::TQ1_0: case DType::TQ2_0: case DType::IQ4_NL:
        case DType::IQ4_XS: case DType::MXFP4: case DType::Q8_K: case DType::IQ1_S: return true;
        default: return false;
    }
}

// Block data is always little-endian. Access by byte so mapped and tiled rows
// can be read directly, including the 17-byte MXFP4 blocks.
template<DType Format>
struct WeightCodec {
    static_assert(is_weight_codec_dtype(Format));
    static constexpr DType kFormat = Format;
    static constexpr int kBlockSize = static_cast<int>(dtype_block_size(Format));
    static constexpr int kBlockBytes = static_cast<int>(dtype_type_size(Format));
    static constexpr bool kHasInt8Sub32 = has_weight_codec_int8(Format);
    static constexpr bool kAffine = false;
    static constexpr bool kNibbleGrid = Format == DType::IQ4_NL || Format == DType::IQ4_XS || Format == DType::MXFP4;

    static FUSIONRT_CODEC_INLINE const int8_t* nibble_grid() {
        static_assert(kNibbleGrid);
        if constexpr (Format == DType::MXFP4) return codec_detail::kvalues_fp4;
        else return codec_detail::kvalues_iq4nl;
    }

    static FUSIONRT_CODEC_INLINE unsigned nibble_word(const uint8_t* b, int word) {
        static_assert(kNibbleGrid);
        const int offset = Format == DType::IQ4_XS ? 8 + word / 8 * 16 : Format == DType::MXFP4 ? 1 : 2;
        return (codec_detail::le32(b + offset + word % 4 * 4) >> (4 * (word / 4 % 2))) & 0x0f0f0f0fu;
    }
    static constexpr bool kFloatOnly = dtype_is_fp8(Format);
    static constexpr bool kNvfp4 = Format == DType::NVFP4 || Format == DType::NVFP4_SCALED;
    static constexpr int kMmqScaleSize = Format == DType::Q3_K || Format == DType::IQ2_XS ||
        Format == DType::IQ2_S || Format == DType::IQ1_M || kNvfp4 ? 16 : 32;

    static FUSIONRT_CODEC_INLINE unsigned iq1_word(const uint8_t* b, int sub, int word) {
        using namespace codec_detail;
        const int group = sub * 4 + word / 2;
        unsigned high, low;
        int delta;
        if constexpr (Format == DType::IQ1_S) {
            const unsigned bits = le16(b + 34 + sub * 2);
            high = (bits >> (3 * (word / 2))) & 7;
            low = b[2 + group];
            delta = bits & 0x8000 ? -1 : 1;
        } else {
            const unsigned bits = b[32 + group / 2] >> (4 * (group % 2));
            high = bits & 7;
            low = b[group];
            delta = bits & 8 ? -1 : 1;
        }
        const unsigned index = low | (high << 8);
        const unsigned packed = iq1_grid[index / 2] >> (16 * (index % 2) + 8 * (word % 2));
        unsigned result = 0;
        for (int j = 0; j < 4; ++j) {
            const int q = static_cast<int>((packed >> (2 * j)) & 3) - 1;
            result |= static_cast<unsigned>(static_cast<uint8_t>(8 * q + delta)) << (8 * j);
        }
        return result;
    }

    static FUSIONRT_CODEC_INLINE float codebook_scale(const uint8_t* b, int sub, int half_index) {
        using namespace codec_detail;
        static_assert(!kHasInt8Sub32);
        if constexpr (Format == DType::Q3_K) {
            const int group = 2 * sub + half_index;
            const int low = (b[96 + group % 8] >> (4 * (group / 8))) & 15;
            const int high = (b[104 + group % 4] >> (2 * (group / 4))) & 3;
            return half(b + 108) * ((low | (high << 4)) - 32);
        } else if constexpr (Format == DType::IQ1_M) {
            const auto* sc = b + 48;
            const auto bits = static_cast<uint16_t>((le16(sc) >> 12) | ((le16(sc + 2) >> 8) & 0xf0) |
                ((le16(sc + 4) >> 4) & 0xf00) | (le16(sc + 6) & 0xf000));
            const unsigned local = le16(sc + (sub / 2) * 2) >> (6 * (sub % 2) + 3 * half_index);
            return half_bits(bits) * (1 + 2 * (local & 7)) * 0.125f;
        } else if constexpr (kNvfp4) {
            const float d = nvfp4_scale(b[sub * 2 + half_index]);
            if constexpr (Format == DType::NVFP4_SCALED) return d * float_bits(le32(b + 36));
            else return d;
        } else if constexpr (Format == DType::IQ2_XS || Format == DType::IQ2_S) {
            constexpr int scales = Format == DType::IQ2_S ? 74 : 66;
            return half(b) * (0.5f + ((b[scales + sub] >> (4 * half_index)) & 15)) * 0.25f;
        } else if constexpr (Format == DType::IQ3_S) {
            return half(b) * (1 + 2 * ((b[106 + sub / 2] >> (4 * (sub % 2))) & 15));
        } else {
            constexpr bool iq2 = Format == DType::IQ2_XXS;
            const auto* aux = iq2 ? b + 6 + sub * 8 : b + 66 + sub * 4;
            return half(b) * (0.5f + (aux[3] >> 4)) * (iq2 ? 0.25f : 0.5f);
        }
    }

    static FUSIONRT_CODEC_INLINE unsigned mmq_codebook_word(const uint8_t* b, int sub, int word) {
        using namespace codec_detail;
        static_assert(!kHasInt8Sub32);
        if constexpr (Format == DType::Q3_K) {
            const unsigned low = (le32(b + 32 + (sub / 4) * 32 + word * 4) >> (2 * (sub % 4))) & 0x03030303u;
            const unsigned high = (le32(b + word * 4) >> sub) & 0x01010101u;
            return (low + (high << 2) + 0x7c7c7c7cu) ^ 0x80808080u;
        } else if constexpr (Format == DType::IQ1_M) {
            return iq1_word(b, sub, word);
        } else if constexpr (kNvfp4) {
            const unsigned bytes = le32(b + 4 + sub * 16 + (word / 4) * 8 + (word % 2) * 4);
            const unsigned shift = (word / 2 % 2) * 4;
#ifdef __CUDA_ARCH__
            const unsigned nibs = (bytes >> shift) & 0x0f0f0f0fu;
            const unsigned sel = (nibs & 0x07u) | ((nibs >> 4) & 0x0070u) |
                                 ((nibs >> 8) & 0x0700u) | ((nibs >> 12) & 0x7000u);
            const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
            const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
            const unsigned mask = ((nibs >> 3) & 0x01010101u) * 255u;
            return (pos & ~mask) | (neg & mask);
#else
            unsigned result = 0;
            for (int j = 0; j < 4; ++j) {
                const auto q = kvalues_fp4[(bytes >> (8 * j + shift)) & 15];
                result |= static_cast<unsigned>(static_cast<uint8_t>(q)) << (8 * j);
            }
            return result;
#endif
        } else {
            unsigned grid, signs;
            if constexpr (Format == DType::IQ2_XXS) {
                const auto* group = b + 2 + sub * 8;
                grid = static_cast<unsigned>(iq2xxs_grid[group[word / 2]] >> (32 * (word % 2)));
                signs = ksigns_iq2xs[(le32(group + 4) >> (7 * (word / 2))) & 127];
            } else if constexpr (Format == DType::IQ2_XS) {
                const unsigned packed = le16(b + 2 + sub * 8 + (word / 2) * 2);
                grid = static_cast<unsigned>(iq2xs_grid[packed & 511] >> (32 * (word % 2)));
                signs = ksigns_iq2xs[packed >> 9];
            } else if constexpr (Format == DType::IQ2_S) {
                const int i = 4 * sub + word / 2;
                const unsigned index = b[2 + i] | (((b[66 + sub] >> (2 * (word / 2))) & 3) << 8);
                grid = static_cast<unsigned>(iq2s_grid[index] >> (32 * (word % 2)));
                signs = b[34 + i];
            } else if constexpr (Format == DType::IQ3_XXS) {
                grid = iq3xxs_grid[b[2 + sub * 8 + word]];
                signs = ksigns_iq2xs[(le32(b + 66 + sub * 4) >> (7 * (word / 2))) & 127];
            } else {
                const unsigned index = b[2 + sub * 8 + word] | (((b[66 + sub] >> word) & 1) << 8);
                grid = iq3s_grid[index];
                signs = b[74 + sub * 4 + word / 2];
            }
            const unsigned bits = (signs >> (4 * (word % 2))) & 15;
            const unsigned ones = (bits | (bits << 7) | (bits << 14) | (bits << 21)) & 0x01010101u;
            // These grids contain positive magnitudes, so negating a byte cannot carry.
            return (grid ^ (ones * 255)) + ones;
        }
    }

    // Positions are logical element indices, independent of the packed layout.
    static FUSIONRT_CODEC_INLINE IntegerWeightGroup group_params(const uint8_t* b, int i) {
        using namespace codec_detail;
        if constexpr (!kHasInt8Sub32)
            return {codebook_scale(b, i / 32, kMmqScaleSize == 16 ? i / 16 % 2 : 0)};
        else if constexpr (Format == DType::PTQ1_0) return {half(b + 26)};
        else if constexpr (Format == DType::TQ1_0) return {half(b + 52)};
        else if constexpr (Format == DType::TQ2_0) return {half(b + 64)};
        else if constexpr (Format == DType::MXFP4) return {e8m0_half(b[0])};
        else if constexpr (Format == DType::Q8_K) return {float_bits(le32(b))};
        else if constexpr (Format == DType::IQ1_S) {
            const unsigned scale = le16(b + 34 + (i / 32) * 2) >> 12;
            return {half(b) * (1 + 2 * (scale & 7)) * 0.125f};
        } else if constexpr (Format == DType::IQ4_XS) {
            const int group = i / 32;
            const int low = (b[4 + group / 2] >> (4 * (group % 2))) & 15;
            const int high = (le16(b + 2) >> (2 * group)) & 3;
            return {half(b) * ((low | (high << 4)) - 32)};
        } else return {half(b)};
    }

    static FUSIONRT_CODEC_INLINE int quant(const uint8_t* b, int i) {
        using namespace codec_detail;
        if constexpr (!kHasInt8Sub32) {
            const auto word = mmq_codebook_word(b, i / 32, i / 4 % 8);
            return signed_byte(word >> (8 * (i % 4)));
        } else if constexpr (Format == DType::Q8_K || Format == DType::IQ1_S) {
            return signed_byte(int8_word(b, i / 32, i / 4 % 8) >> (8 * (i % 4)));
        } else if constexpr (Format == DType::IQ4_NL) {
            return kvalues_iq4nl[nibble(b + 2, i)];
        } else if constexpr (Format == DType::IQ4_XS) {
            return kvalues_iq4nl[nibble(b + 8 + i / 32 * 16, i % 32)];
        } else if constexpr (Format == DType::MXFP4) {
            return kvalues_fp4[nibble(b + 1, i)];
        } else if constexpr (Format == DType::TQ1_0) {
            if (i < 160) return ternary(b[i % 32], i / 32);
            if (i < 240) return ternary(b[32 + (i - 160) % 16], (i - 160) / 16);
            return ternary(b[48 + (i - 240) % 4], (i - 240) / 4);
        } else if constexpr (Format == DType::TQ2_0) {
            return ((b[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3) - 1;
        } else if constexpr (Format == DType::PTQ1_0) {
            if (i < 80) return ternary(b[i % 16], i / 16);
            if (i < 120) return ternary(b[16 + (i - 80) % 8], (i - 80) / 8);
            return ternary(b[24 + (i - 120) % 2], (i - 120) / 2);
        } else {
            static_assert(Format == DType::Q2_0 || Format == DType::PQ2_0);
            return ((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1;
        }
    }

    static FUSIONRT_CODEC_INLINE unsigned decode_word(const uint8_t* b, int word) {
        if constexpr (!kHasInt8Sub32) return mmq_codebook_word(b, word / 8, word % 8);
        else return int8_word(b, word / 8, word % 8);
    }

    static FUSIONRT_CODEC_INLINE float value(const uint8_t* b, int i) {
        if constexpr (Format == DType::F8_E4M3_SCALED) {
            return codec_detail::fp8_value<DType::F8_E4M3>(b[i]) *
                   codec_detail::float_bits(codec_detail::le32(b + kBlockSize));
        } else if constexpr (kFloatOnly) return codec_detail::fp8_value<Format>(*b);
        else return group_params(b, i).scale * static_cast<float>(quant(b, i));
    }

#ifdef __CUDACC__
    static constexpr bool kHasWarpInt8Block = Format == DType::PTQ1_0;
    static constexpr int kInt8BlockLanes = kHasWarpInt8Block ? 4 : 8;
    static constexpr bool kFp16ActivationScale = Format == DType::PTQ1_0;

    static __device__ __forceinline__ float activation_scale(float value) {
        // PTQ1_0 uses FP16 Q8 scales with FP32 dot accumulation.
        if constexpr (kFp16ActivationScale) return __half2float(__float2half_rn(value));
        else return value;
    }

    static __device__ __forceinline__ codec_detail::Ptq1WarpBlock load_int8_block(const uint8_t* b, int lane) {
        static_assert(kHasWarpInt8Block);
        // The same primary word provides weights for both halves of a sub-block.
        const auto* words = reinterpret_cast<const unsigned*>(b);
        return {__ldg(words + lane), __ldg(words + 4 + lane % 2), __ldg(words + 6)};
    }

    static __device__ __forceinline__ float int8_scale(const uint8_t* b, int sub) {
        static_assert(kHasInt8Sub32);
        return group_params(b, sub * 32).scale;
    }

#endif

    // Four consecutive signed weights, byte-packed for SIMD, dp4a and INT8 MMA.
    static FUSIONRT_CODEC_INLINE unsigned int8_word(const uint8_t* b, int sub, int word) {
        using namespace codec_detail;
        static_assert(kHasInt8Sub32);
        const int i = sub * 32 + word * 4;
        if constexpr (Format == DType::PTQ1_0) {
            if (i < 80) return ternary_word(le32(b + 4 * (word % 4)), i / 16);
            if (i < 120) return ternary_word(le32(b + 16 + 4 * (word % 2)), (i - 80) / 8);
            return ptq1_tail_word(le16(b + 24), i);
        } else if constexpr (Format == DType::TQ1_0) {
            if (i < 160) return ternary_word(le32(b + word * 4), sub);
            if (i < 240) return ternary_word(le32(b + 32 + (word % 4) * 4), (i - 160) / 16);
            return ternary_word(le32(b + 48), (i - 240) / 4);
        } else if constexpr (Format == DType::TQ2_0) {
            return signed_two_bit_word(le32(b + (sub / 4) * 32 + word * 4) >> (2 * (sub % 4)));
        } else if constexpr (Format == DType::PQ2_0 || Format == DType::Q2_0) {
            const unsigned q = b[2 + sub * 8 + word];
            return signed_two_bit_word(q | (q << 6) | (q << 12) | (q << 18));
        } else if constexpr (Format == DType::Q8_K) {
            return le32(b + 4 + i);
        } else if constexpr (Format == DType::IQ1_S) {
            return iq1_word(b, sub, word);
        } else {
            const auto indices = nibble_word(b, sub * 8 + word);
            const auto* grid = nibble_grid();
            unsigned result = 0;
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int j = 0; j < 4; ++j) {
                const auto q = grid[(indices >> (8 * j)) & 15];
                result |= static_cast<unsigned>(static_cast<uint8_t>(q)) << (8 * j);
            }
            return result;
        }
    }

#ifdef __CUDACC__
    static constexpr int kWarpBlockLanes = kBlockSize == 1 ? 1 : Format == DType::PTQ1_0 ? 8 : 32;

    // Each lane unpacks the weights that share a packed byte or sub-block scale.
    // The caller reduces across the warp after accumulating the row's blocks.
    static __device__ __forceinline__ float warp_dot_block(const uint8_t* b, const float* x, int lane) {
        using namespace codec_detail;
        float sum = 0.0f;
        if constexpr (Format == DType::PTQ1_0) {
            // Eight lanes cover two primary bytes, one secondary byte, and
            // one tail trit each. A warp processes four complete blocks.
            const uint8_t lo = b[lane], hi = b[lane + 8], mid = b[lane + 16];
            float sum_hi = 0.f, sum_mid = 0.f;
#pragma unroll
            for (int digit = 0; digit < 5; ++digit) {
                sum += x[digit * 16 + lane] * ternary(lo, digit);
                sum_hi += x[digit * 16 + lane + 8] * ternary(hi, digit);
                sum_mid += x[80 + digit * 8 + lane] * ternary(mid, digit);
            }
            return half(b + 26) * (sum + sum_hi + sum_mid +
                                  x[120 + lane] * ternary(b[24 + (lane & 1)], lane / 2));
        } else if constexpr (Format == DType::TQ1_0) {
            const auto packed = b[lane];
#pragma unroll
            for (int digit = 0; digit < 5; ++digit) sum += x[digit * 32 + lane] * ternary(packed, digit);
            if (lane < 16) {
                const auto tail = b[32 + lane];
#pragma unroll
                for (int digit = 0; digit < 5; ++digit) sum += x[160 + digit * 16 + lane] * ternary(tail, digit);
                sum += x[240 + lane] * ternary(b[48 + (lane & 3)], lane / 4);
            }
            return half(b + 52) * sum;
        } else if constexpr (Format == DType::Q2_0 || Format == DType::PQ2_0) {
            if (lane < kBlockSize / 4) {
                const auto packed = b[2 + lane];
                const float4 a = reinterpret_cast<const float4*>(x)[lane];
                sum = a.x * (static_cast<int>(packed & 3) - 1) +
                      a.y * (static_cast<int>(packed >> 2 & 3) - 1) +
                      a.z * (static_cast<int>(packed >> 4 & 3) - 1) +
                      a.w * (static_cast<int>(packed >> 6) - 1);
            }
            return half(b) * sum;
        } else if constexpr (Format == DType::TQ2_0) {
#pragma unroll
            for (int group = 0; group < 2; ++group) {
                const auto packed = b[lane + group * 32];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sum += x[lane + group * 128 + i * 32] * (static_cast<int>((packed >> (i * 2)) & 3) - 1);
            }
            return half(b + 64) * sum;
        } else if constexpr (Format == DType::IQ4_NL || Format == DType::MXFP4 || Format == DType::IQ4_XS) {
            if (lane < 16) {
                if constexpr (Format == DType::IQ4_XS) {
                    const unsigned high = le16(b + 2);
#pragma unroll
                    for (int group = 0; group < 8; ++group) {
                        const int low = (b[4 + group / 2] >> (4 * (group % 2))) & 15;
                        const int scale = (low | (static_cast<int>(high >> (2 * group) & 3) << 4)) - 32;
                        const auto packed = b[8 + group * 16 + lane];
                        sum += scale * (x[group * 32 + lane] * kvalues_iq4nl[packed & 15] +
                                        x[group * 32 + lane + 16] * kvalues_iq4nl[packed >> 4]);
                    }
                } else if constexpr (Format == DType::IQ4_NL) {
                    const auto packed = b[2 + lane];
                    sum = x[lane] * kvalues_iq4nl[packed & 15] + x[lane + 16] * kvalues_iq4nl[packed >> 4];
                } else {
                    const auto packed = b[1 + lane];
                    sum = x[lane] * kvalues_fp4[packed & 15] + x[lane + 16] * kvalues_fp4[packed >> 4];
                }
            }
            if constexpr (Format == DType::MXFP4) return e8m0_half(b[0]) * sum;
            else return half(b) * sum;
        } else if constexpr (Format == DType::Q3_K) {
            const int mask = b[lane];
#pragma unroll
            for (int group = 0; group < 8; ++group) {
                const int sub = group * 2 + lane / 16;
                const int low = (b[96 + sub % 8] >> (4 * (sub / 8))) & 15;
                const int high = (b[104 + sub % 4] >> (2 * (sub / 4))) & 3;
                const int quant = ((b[32 + group / 4 * 32 + lane] >> (2 * (group % 4))) & 3)
                    - ((mask >> group & 1) ? 0 : 4);
                sum += x[group * 32 + lane] * (((low | (high << 4)) - 32) * quant);
            }
            return half(b + 108) * sum;
        } else if constexpr (kNvfp4) {
            const int g = lane >> 3;
            const int l = lane & 7;
            const uint8_t packed = b[4 + g * 8 + l];
            const float scale = nvfp4_scale(b[g]);
            float partial = scale * (x[g * 16 + l] * kvalues_fp4[packed & 15] +
                                     x[g * 16 + 8 + l] * kvalues_fp4[packed >> 4]);
            if constexpr (Format == DType::NVFP4_SCALED) partial *= float_bits(le32(b + 36));
            return partial;
        } else if constexpr (Format == DType::F8_E4M3_SCALED) {
            const float4 w = fp8x4_to_float4<DType::F8_E4M3>(le32(b + lane * 4));
            const float scale = float_bits(le32(b + kBlockSize));
            const float4 ws = make_float4(w.x * scale, w.y * scale, w.z * scale, w.w * scale);
            const float* xp = x + lane * 4;
            const float4 a = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                ? __ldg(reinterpret_cast<const float4*>(xp))
                : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            return fp8x4_dot(a, ws);
        } else {
#pragma unroll
            for (int i = 0; i < kBlockSize; i += 32) sum += x[i + lane] * value(b, i + lane);
            return sum;
        }
    }
#endif

    static FUSIONRT_CODEC_INLINE void dequant_block(const uint8_t* b, float* out) {
        for (int i = 0; i < kBlockSize; ++i) out[i] = value(b, i);
    }

    static FUSIONRT_CODEC_INLINE float dot_block(const uint8_t* b, const float* x) {
        float sum = 0.0f;
        for (int i = 0; i < kBlockSize; ++i) sum += value(b, i) * x[i];
        return sum;
    }
};

// The native formats use the same logical group and signed word interface as
// WeightCodec. The existing optimized kernels can lower that basis separately.
template<DType Format, bool Codec = is_weight_codec_dtype(Format)>
struct IntegerWeightBasis : WeightCodec<Format> {};

template<DType Format>
struct IntegerWeightBasis<Format, false> {
    static constexpr int kBlockSize = static_cast<int>(dtype_block_size(Format));
    static constexpr int kBlockBytes = static_cast<int>(dtype_type_size(Format));
    static constexpr bool kK4 = Format == DType::Q4_K || Format == DType::Q5_K || Format == DType::Q4_KA;
    static constexpr bool kK6 = Format == DType::Q6_K || Format == DType::Q6_A;
    static constexpr bool kAffine = kK4 || Format == DType::Q4_1 || Format == DType::Q2_K;
    static constexpr bool kNibbleGrid = false;
    static constexpr bool kHasWarpInt8Block = false;
    static constexpr bool kFp16ActivationScale = false;
    static constexpr int kMmqScaleSize = kK6 || Format == DType::Q2_K ? 16 : 32;
    static_assert(kAffine || kK6 || Format == DType::Q4_0 || Format == DType::Q4_A ||
                  Format == DType::Q8_0 || Format == DType::Q8_A);

    static FUSIONRT_CODEC_INLINE IntegerWeightGroup group_params(const uint8_t* b, int i) {
        using namespace codec_detail;
        if constexpr (Format == DType::Q2_K) {
            const int sm = b[i / 16];
            return {half(b + 80) * static_cast<float>(sm & 15), -half(b + 82) * static_cast<float>(sm >> 4)};
        } else if constexpr (kK6) {
            return {half(b + 208) * static_cast<float>(signed_byte(b[192 + i / 16]))};
        } else if constexpr (kK4) {
            if constexpr (Format == DType::Q4_KA) {
                const int sub = i / 32;
                const unsigned pair = (le16(b + 132 + sub + sub / 2) >> ((sub & 1) * 4)) & 4095;
                return {half(b + 128) * static_cast<float>(pair & 63), -half(b + 130) * static_cast<float>(pair >> 6)};
            } else {
                const unsigned sm = unpack_k_scale_min(b + 4, i / 32);
                return {half(b) * static_cast<float>(sm & 63), -half(b + 2) * static_cast<float>(sm >> 8)};
            }
        } else if constexpr (Format == DType::Q4_1) return {half(b), half(b + 2)};
        else if constexpr (Format == DType::Q4_A || Format == DType::Q8_A) return {half(b + 2 * (i / 32))};
        else return {half(b)};
    }

    static FUSIONRT_CODEC_INLINE int quant(const uint8_t* b, int i) {
        using namespace codec_detail;
        if constexpr (Format == DType::Q2_K) {
            return (b[16 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4))) & 3;
        } else if constexpr (Format == DType::Q6_K) {
            const int low = (b[i / 128 * 64 + i % 64] >> (4 * (i / 64 % 2))) & 15;
            const int high = (b[128 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3;
            return (low | (high << 4)) - 32;
        } else if constexpr (Format == DType::Q6_A) {
            const int low = nibble(b + i / 32 * 16, i % 32);
            const int high = (b[128 + i / 64 * 16 + i % 16] >> (2 * (i / 16 % 4))) & 3;
            return (low | (high << 4)) - 32;
        } else if constexpr (Format == DType::Q4_KA) {
            return nibble(b + i / 32 * 16, i % 32);
        } else if constexpr (Format == DType::Q4_K || Format == DType::Q5_K) {
            constexpr int qs = Format == DType::Q5_K ? 48 : 16;
            const int lo = (b[qs + i / 64 * 32 + i % 32] >> (4 * (i / 32 % 2))) & 15;
            if constexpr (Format == DType::Q5_K) return lo | (((b[16 + i % 32] >> (i / 32)) & 1) << 4);
            else return lo;
        } else if constexpr (Format == DType::Q4_A) return nibble(b + 16 + i / 32 * 16, i % 32) - 8;
        else if constexpr (Format == DType::Q4_0) return nibble(b + 2, i) - 8;
        else if constexpr (Format == DType::Q4_1) return nibble(b + 4, i);
        else if constexpr (Format == DType::Q8_A) return signed_byte(b[16 + i]);
        else return signed_byte(b[2 + i]);
    }

    static FUSIONRT_CODEC_INLINE unsigned decode_word(const uint8_t* b, int word) {
        using namespace codec_detail;
        auto subtract_32 = [](unsigned v) -> unsigned {
            const unsigned s = v & 0x20202020u;
            return (v & 0x1f1f1f1fu) | (((s ^ 0x20202020u) >> 5) * 0xe0u);
        };
        if constexpr (Format == DType::Q2_K) {
            return (le32(b + 16 + word / 32 * 32 + word % 8 * 4) >> (2 * (word / 8 % 4))) & 0x03030303u;
        } else if constexpr (Format == DType::Q4_1) {
            return (le32(b + 4 + word % 4 * 4) >> (4 * (word / 4))) & 0x0f0f0f0fu;
        } else if constexpr (Format == DType::Q4_0) {
            const unsigned q = (le32(b + 2 + 4 * (word % 4)) >> (4 * (word / 4))) & 0x0f0f0f0fu;
            return (q + 0x78787878u) ^ 0x80808080u;
        } else if constexpr (Format == DType::Q8_0) {
            return le32(b + 2 + 4 * word);
        } else if constexpr (Format == DType::Q4_A) {
            const int sub = word / 8, w = word % 8;
            const unsigned q = (le32(b + 16 + sub * 16 + (w % 4) * 4) >> (4 * (w / 4))) & 0x0f0f0f0fu;
            return (q + 0x78787878u) ^ 0x80808080u;
        } else if constexpr (Format == DType::Q8_A) {
            return le32(b + 16 + word * 4);
        } else if constexpr (Format == DType::Q4_K) {
            const int sub = word / 8, w = word % 8;
            return (le32(b + 16 + (sub / 2) * 32 + w * 4) >> (4 * (sub % 2))) & 0x0f0f0f0fu;
        } else if constexpr (Format == DType::Q4_KA) {
            const int sub = word / 8, w = word % 8;
            return (le32(b + sub * 16 + (w % 4) * 4) >> (4 * (w / 4))) & 0x0f0f0f0fu;
        } else if constexpr (Format == DType::Q5_K) {
            const unsigned lo = (le32(b + 48 + word / 16 * 32 + word % 8 * 4) >> (4 * (word / 8 % 2))) & 0x0f0f0f0fu;
            const unsigned hi = (le32(b + 16 + word % 8 * 4) >> (word / 8)) & 0x01010101u;
            return lo | (hi << 4);
        } else if constexpr (Format == DType::Q6_K) {
            const int sub = word / 8, w = word % 8;
            const unsigned lo = (le32(b + (sub / 4) * 64 + (sub % 2) * 32 + w * 4) >> (4 * ((sub / 2) % 2))) & 0x0f0f0f0fu;
            const unsigned hi = (le32(b + 128 + (sub / 4) * 32 + w * 4) >> (2 * (sub % 4))) & 0x03030303u;
            return subtract_32(lo | (hi << 4));
        } else {
            static_assert(Format == DType::Q6_A);
            const int sub = word / 8, w = word % 8;
            const unsigned lo = (le32(b + sub * 16 + (w % 4) * 4) >> (4 * (w / 4))) & 0x0f0f0f0fu;
            const unsigned hi = (le32(b + 128 + (sub / 2) * 16 + (w % 4) * 4) >> (2 * ((sub % 2) * 2 + w / 4))) & 0x03030303u;
            return subtract_32(lo | (hi << 4));
        }
    }

    static FUSIONRT_CODEC_INLINE float value(const uint8_t* b, int i) {
        const auto g = group_params(b, i);
        const float q = static_cast<float>(quant(b, i));
        if constexpr (kAffine) return g.scale * q + g.offset;
        else return g.scale * q;
    }
};

#undef FUSIONRT_CODEC_INLINE

// Dispatch the format once outside the execution loop.
template<class Visitor>
decltype(auto) visit_weight_codec(DType dtype, Visitor&& visitor) {
    switch (dtype) {
#define FUSIONRT_CODEC_CASE(name, id, block, bytes) \
        case DType::name: return visitor.template operator()<WeightCodec<DType::name>>();
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CODEC_CASE)
#undef FUSIONRT_CODEC_CASE
        default: throw std::invalid_argument("Unsupported weight codec");
    }
}

}  // namespace fusionrt
