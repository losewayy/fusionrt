#ifndef FUSIONRT_CODEC_COMMON_GLSL
#define FUSIONRT_CODEC_COMMON_GLSL

// DType from fusionrt/types.h, in runtime enum order.
const int DTYPE_F32 = 0;
const int DTYPE_F16 = 1;
const int DTYPE_BF16 = 2;
const int DTYPE_Q8_0 = 3;
const int DTYPE_Q4_0 = 4;
const int DTYPE_I32 = 5;
const int DTYPE_U8 = 6;
const int DTYPE_Q4_1 = 7;
const int DTYPE_Q4_K = 8;
const int DTYPE_Q6_K = 9;
const int DTYPE_Q5_K = 10;
const int DTYPE_Q4_A = 11;
const int DTYPE_Q8_A = 12;
const int DTYPE_Q8_1 = 13;
const int DTYPE_Q4_KA = 14;
const int DTYPE_Q6_A = 15;
const int DTYPE_Q2_K = 16;
#include "weight_codec_formats.glsl"

// The buffer contains tightly packed little-endian rows. Its last word is
// padded to four bytes; no padding is inserted between rows or blocks.
uint read_u8(uint offset) {
    return bitfieldExtract(w[offset >> 2u], int(offset & 3u) * 8, 8);
}

int read_i8(uint offset) {
    return bitfieldExtract(int(w[offset >> 2u]), int(offset & 3u) * 8, 8);
}

uint read_u16(uint offset) {
    uint word = w[offset >> 2u];
    uint byte_in_word = offset & 3u;
    if (byte_in_word == 3u) {
        return (word >> 24u) | (read_u8(offset + 1u) << 8u);
    }
    return bitfieldExtract(word, int(byte_in_word) * 8, 16);
}

uint read_u32(uint offset) {
    uint word = w[offset >> 2u];
    uint shift = (offset & 3u) * 8u;
    return shift == 0u ? word : (word >> shift) | (w[(offset >> 2u) + 1u] << (32u - shift));
}

float read_f16(uint offset) {
    return unpackHalf2x16(read_u16(offset)).x;
}

float read_bf16(uint offset) {
    return uintBitsToFloat(read_u16(offset) << 16u);
}

// Values and bytes per block, as in dtype_block_size and dtype_type_size.
uvec2 weight_block_layout(int dtype) {
    switch (dtype) {
        case DTYPE_F32:
        case DTYPE_I32:    return uvec2(1, 4);
        case DTYPE_F16:
        case DTYPE_BF16:   return uvec2(1, 2);
        case DTYPE_U8:     return uvec2(1, 1);
        case DTYPE_Q8_0:   return uvec2(32, 34);
        case DTYPE_Q4_0:   return uvec2(32, 18);
        case DTYPE_Q4_1:   return uvec2(32, 20);
        case DTYPE_Q4_K:
        case DTYPE_Q4_A:
        case DTYPE_Q4_KA:  return uvec2(256, 144);
        case DTYPE_Q6_K:   return uvec2(256, 210);
        case DTYPE_Q5_K:   return uvec2(256, 176);
        case DTYPE_Q8_A:   return uvec2(256, 272);
        case DTYPE_Q8_1:   return uvec2(32, 48);
        case DTYPE_Q6_A:   return uvec2(256, 224);
        case DTYPE_Q2_K:   return uvec2(256, 84);
        FUSIONRT_CODEC_LAYOUT_CASES
        case DTYPE_PTQ1_0:
#ifdef FUSIONRT_PTQ_PLANES
            return uvec2(128, 34);
#else
            return PTQ1_0_LAYOUT;
#endif
        default:          return uvec2(1, 0); // Includes the K8V4 KV policy.
    }
}

uint row_bytes_for_dtype(int dtype, int K) {
    uvec2 block = weight_block_layout(dtype);
    // The host rejects invalid shapes in row_nbytes(); zero is the shader sentinel.
    return K >= 0 && uint(K) % block.x == 0u ? (uint(K) / block.x) * block.y : 0u;
}

int read_nibble(uint offset, uint i) {
    return int(bitfieldExtract(read_u8(offset + i % 16u), int(i / 16u) * 4, 4));
}

int read_packed_k2(uint offset, uint i) {
    uint packed = read_u8(offset + (i / 128u) * 32u + i % 32u);
    return int(bitfieldExtract(packed, int(i / 32u % 4u) * 2, 2));
}

uvec2 unpack_k_scale_min(uint offset, uint group) {
    if (group < 4u) {
        return uvec2(read_u8(offset + group), read_u8(offset + group + 4u)) & 63u;
    }
    uint low = read_u8(offset + group + 4u);
    uvec2 high = uvec2(read_u8(offset + group - 4u), read_u8(offset + group));
    return uvec2(low & 15u, low >> 4u) | ((high >> 6u) << 4u);
}

float codec_mul(float a, float b) {
    // Vulkan permits drivers to discard the sign of a floating-point zero.
    // Recover the product sign from the operands for CPU parity.
    uint magnitude = floatBitsToUint(a * b) & 0x7fffffffu;
    uint sign_bit = (floatBitsToUint(a) ^ floatBitsToUint(b)) & 0x80000000u;
    return uintBitsToFloat(magnitude | sign_bit);
}

float dequantize_affine(float scale, int quant, float bias) {
    float product = codec_mul(scale, float(quant));
    precise float value = product + bias;
    uint bits = floatBitsToUint(value);
    if ((bits & 0x7fffffffu) == 0u) {
        bits = (floatBitsToUint(product) & floatBitsToUint(bias)) & 0x80000000u;
    }
    return uintBitsToFloat(bits);
}

// The GLSL lowering of IntegerWeightGroup: quantized weights are scale * q + offset.
struct WeightSample {
    int q;
    float scale;
    float offset;
};

bool weight_has_offset(int dtype) {
    return dtype == DTYPE_Q4_1 || dtype == DTYPE_Q2_K || dtype == DTYPE_Q4_K ||
           dtype == DTYPE_Q5_K || dtype == DTYPE_Q4_KA;
}

vec2 weight_k45_affine(uint b, uint group) {
    uvec2 scale_min = unpack_k_scale_min(b + 4u, group);
    return vec2(codec_mul(read_f16(b), float(scale_min.x)), codec_mul(read_f16(b + 2u), -float(scale_min.y)));
}

WeightSample weight_sample_k45(uint b, uint i, bool has_high_bits) {
    uint group = i / 32u;
    uint low_offset = has_high_bits ? 48u : 16u;
    uint low = read_u8(b + low_offset + (i / 64u) * 32u + i % 32u);
    int quant = int(bitfieldExtract(low, int(group & 1u) * 4, 4));
    if (has_high_bits) {
        quant |= int(bitfieldExtract(read_u8(b + 16u + i % 32u), int(group), 1)) << 4;
    }
    vec2 affine = weight_k45_affine(b, group);
    return WeightSample(quant, affine.x, affine.y);
}

WeightSample weight_sample_mainline(int dtype, uint b, uint i) {
    switch (dtype) {
        case DTYPE_Q8_0: return WeightSample(read_i8(b + 2u + i), read_f16(b), 0.0);
        case DTYPE_Q4_0: return WeightSample(read_nibble(b + 2u, i) - 8, read_f16(b), 0.0);
        case DTYPE_Q4_1: return WeightSample(read_nibble(b + 4u, i),
                                read_f16(b), read_f16(b + 2u));
        case DTYPE_Q2_K: {
            uint sm = read_u8(b + i / 16u);
            return WeightSample(read_packed_k2(b + 16u, i),
                                codec_mul(read_f16(b + 80u), float(sm & 15u)), codec_mul(read_f16(b + 82u), -float(sm >> 4u)));
        }
        case DTYPE_Q4_K: return weight_sample_k45(b, i, false);
        case DTYPE_Q5_K: return weight_sample_k45(b, i, true);
        case DTYPE_Q6_K: {
            uint group = i / 32u;
            uint low = read_u8(b + (i / 128u) * 64u + i % 64u);
            int ql = int(bitfieldExtract(low, int(group / 2u % 2u) * 4, 4));
            uint high = read_u8(b + 128u + (i / 128u) * 32u + i % 32u);
            int qh = int(bitfieldExtract(high, int(group % 4u) * 2, 2));
            float scale = codec_mul(read_f16(b + 208u), float(read_i8(b + 192u + i / 16u)));
            return WeightSample((ql | (qh << 4)) - 32, scale, 0.0);
        }
        case DTYPE_Q4_A: {
            uint group = i / 32u;
            return WeightSample(read_nibble(b + 16u + group * 16u, i % 32u) - 8, read_f16(b + group * 2u), 0.0);
        }
        case DTYPE_Q8_A:
            return WeightSample(read_i8(b + 16u + i), read_f16(b + (i / 32u) * 2u), 0.0);
        case DTYPE_Q8_1:
            return WeightSample(read_i8(b + i), uintBitsToFloat(w[(b + 32u) >> 2u]), 0.0);
        case DTYPE_Q4_KA: {
            uint group = i / 32u;
            uint sm = (read_u16(b + 132u + group + group / 2u) >> ((group & 1u) * 4u)) & 4095u;
            return WeightSample(read_nibble(b + group * 16u, i % 32u),
                                codec_mul(read_f16(b + 128u), float(sm & 63u)), codec_mul(read_f16(b + 130u), -float(sm >> 6u)));
        }
        case DTYPE_Q6_A: {
            uint group = i / 32u;
            int low = read_nibble(b + group * 16u, i % 32u);
            uint packed = read_u8(b + 128u + (group / 2u) * 16u + i % 16u);
            int high = int(bitfieldExtract(packed, int(i / 16u % 4u) * 2, 2));
            float scale = codec_mul(read_f16(b + 208u), float(read_i8(b + 192u + i / 16u)));
            return WeightSample((low | (high << 4)) - 32, scale, 0.0);
        }
        default: return WeightSample(0, 0.0, 0.0);
    }
}

float dequantize_k45(uint b, uint i, bool has_high_bits) {
    const WeightSample v = weight_sample_k45(b, i, has_high_bits);
    return dequantize_affine(v.scale, v.q, v.offset);
}

float dequantize_mainline(int dtype, uint b, uint i) {
    switch (dtype) {
        case DTYPE_F32:  return uintBitsToFloat(w[b >> 2u]);
        case DTYPE_F16:  return read_f16(b);
        case DTYPE_BF16: return read_bf16(b);
        case DTYPE_I32:  return float(int(w[b >> 2u]));
        case DTYPE_U8:   return float(read_u8(b));
        default: {
            const WeightSample v = weight_sample_mainline(dtype, b, i);
            return weight_has_offset(dtype) ? dequantize_affine(v.scale, v.q, v.offset) : codec_mul(v.scale, float(v.q));
        }
    }
}

#if !defined(FUSIONRT_MAINLINE_ONLY)
// CMake translates the shared C++ codebooks into GLSL, splitting each
// 64-bit IQ2 grid word into a pair of 32-bit words for portable indexing.
#include "weight_codebooks.glsl"

// Stage only the active grid. This keeps dynamically indexed constant arrays
// out of the inner loop and bounds shared memory even in the tiled kernels.
shared uvec2 codec_grid[1024];

// Call uniformly across the workgroup before decoding grid-based formats.
void load_codec_grid(int dtype) {
    uint step = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint lane = gl_LocalInvocationIndex;
    switch (dtype) {
        case DTYPE_IQ2_XXS:
            for (uint i = lane; i < iq2xxs_grid.length(); i += step) codec_grid[i] = iq2xxs_grid[i];
            break;
        case DTYPE_IQ2_XS:
            for (uint i = lane; i < iq2xs_grid.length(); i += step) codec_grid[i] = iq2xs_grid[i];
            break;
        case DTYPE_IQ2_S:
            for (uint i = lane; i < iq2s_grid.length(); i += step) codec_grid[i] = iq2s_grid[i];
            break;
        case DTYPE_IQ1_S:
        case DTYPE_IQ1_M:
            for (uint i = lane; i < iq1_grid.length(); i += step) codec_grid[i].x = iq1_grid[i];
            break;
        case DTYPE_IQ3_XXS:
            for (uint i = lane; i < iq3xxs_grid.length(); i += step) codec_grid[i].x = iq3xxs_grid[i];
            break;
        case DTYPE_IQ3_S:
            for (uint i = lane; i < iq3s_grid.length(); i += step) codec_grid[i].x = iq3s_grid[i];
            break;
        default: return;
    }
    barrier();
}

int codec_sign(uint bits, uint i) {
    return ((bits >> i) & 1u) == 0u ? 1 : -1;
}

int codec_grid_byte(uint word, uint i) {
    return int(bitfieldExtract(word, int(i % 4u) * 8, 8));
}

int codec_ternary(uint packed, uint digit) {
    // Keep the small lookup in an immediate instead of a lane-indexed array.
    uint pow3 = digit == 4u ? 81u : bitfieldExtract(0x1b090301u, int(digit & 3u) * 8, 8);
    uint wrapped = (packed * pow3) & 255u;
    return int((wrapped * 3u) >> 8u) - 1;
}

#ifdef FUSIONRT_CODEC_PACKED_DOT
uint packed_ternary_word(uint packed, uint digit) {
    uint power = digit == 4u ? 81u : bitfieldExtract(0x1b090301u, int(digit) * 8, 8);
    // Split even and odd bytes to keep the base-three multiplication lane-local.
    uint even = (packed & 0x00ff00ffu) * power & 0x00ff00ffu;
    uint odd = ((packed >> 8u) & 0x00ff00ffu) * power & 0x00ff00ffu;
    uint codes = ((3u * even) >> 8u & 0x00030003u) | (3u * odd & 0x03000300u);
    return (codes + 0x7f7f7f7fu) ^ 0x80808080u;
}

uvec3 load_ptq_dot_words(uint base, uint word) {
    return uvec3(read_u32(base + word * 4u), read_u32(base + 16u + (word % 2u) * 4u), read_u32(base + 24u));
}

int ptq_dot_word(uvec3 words, uint i) {
    if (i < 80u) return int(packed_ternary_word(words.x, i / 16u));
    if (i < 120u) return int(packed_ternary_word(words.y, (i - 80u) / 8u));
    uint digit = (i - 120u) / 2u;
    return int((packed_ternary_word(words.z, digit) & 65535u) | (packed_ternary_word(words.z, digit + 1u) << 16u));
}
#endif

float dequantize_mxfp4(WeightSample v) {
    const uint scale_bits = floatBitsToUint(v.scale);
    if (scale_bits >= 0x00800000u) return codec_mul(v.scale, float(v.q));

    // E8M0 exponents 0 and 1 use a subnormal FP32 scale. Build the exact
    // product bits even on hardware that flushes FP32 subnormal operands.
    uint magnitude = uint(abs(v.q)) * scale_bits;
    uint bits = magnitude;
    if (magnitude >= 0x00800000u) {
        uint shift = uint(findMSB(magnitude) - 23);
        bits = ((shift + 1u) << 23u) | ((magnitude >> shift) & 0x007fffffu);
    }
    return uintBitsToFloat(bits | (v.q < 0 ? 0x80000000u : 0u));
}

WeightSample weight_sample_iq2_s(uint b, uint i) {
    uint sub = i / 8u;
    uint high = (read_u8(b + 66u + i / 32u) >> (2u * (sub % 4u))) & 3u;
    uvec2 grid = codec_grid[read_u8(b + 2u + sub) | (high << 8u)];
    uint scale = (read_u8(b + 74u + i / 32u) >> (4u * (i / 16u % 2u))) & 15u;
    float factor = codec_mul(read_f16(b), (0.5 + float(scale)) * 0.25);
    return WeightSample(codec_grid_byte(grid[i / 4u % 2u], i) * codec_sign(read_u8(b + 34u + sub), i % 8u), factor, 0.0);
}

WeightSample weight_sample_iq1(int dtype, uint b, uint i) {
    const uint group = i / 8u;
    uint index;
    bool negative;
    float scale;
    if (dtype == DTYPE_IQ1_S) {
        const uint high = read_u16(b + 34u + (i / 32u) * 2u);
        index = read_u8(b + 2u + group) | (((high >> (3u * (group % 4u))) & 7u) << 8u);
        negative = (high & 0x8000u) != 0u;
        scale = codec_mul(read_f16(b), float(1u + 2u * ((high >> 12u) & 7u)) * 0.125);
    } else {
        const uint high = read_u8(b + 32u + group / 2u) >> (4u * (group % 2u));
        index = read_u8(b + group) | ((high & 7u) << 8u);
        negative = (high & 8u) != 0u;
        const uint scales = b + 48u;
        const uint fp16 = (read_u16(scales) >> 12u) | ((read_u16(scales + 2u) >> 8u) & 0xf0u) |
            ((read_u16(scales + 4u) >> 4u) & 0xf00u) | (read_u16(scales + 6u) & 0xf000u);
        const uint s = (read_u16(scales + 2u * (i / 64u)) >> (3u * (i / 16u % 4u))) & 7u;
        scale = codec_mul(unpackHalf2x16(fp16).x, float(1u + 2u * s) * 0.125);
    }
    const uint word = codec_grid[index / 2u].x;
    const int q = int(bitfieldExtract(word, int(16u * (index % 2u) + 2u * (i % 8u)), 2)) - 1;
    return WeightSample(8 * q + (negative ? -1 : 1), scale, 0.0);
}

#include "float8.glsl"

// Mirrors WeightCodec<Format>::value in fusionrt/weight_codec.h.
WeightSample weight_sample_codec(int dtype, uint b, uint i) {
    switch (dtype) {
        case DTYPE_IQ1_S:
        case DTYPE_IQ1_M: return weight_sample_iq1(dtype, b, i);
        case DTYPE_Q8_K: return WeightSample(read_i8(b + 4u + i), uintBitsToFloat(read_u32(b)), 0.0);
        case DTYPE_NVFP4:
        case DTYPE_NVFP4_SCALED: {
            const uint sub = i / 16u;
            const uint s = read_u8(b + sub);
            const uint exp = (s >> 3u) & 15u, mant = s & 7u;
            const float d = s == 127u ? 0.0 : exp == 0u ? float(mant) * (1.0 / 1024.0) :
                uintBitsToFloat(((exp + 119u) << 23u) | (mant << 20u));
            const uint byte = read_u8(b + 4u + sub * 8u + i % 8u);
            return WeightSample(kvalues_fp4[(byte >> (4u * (i / 8u % 2u))) & 15u],
                dtype == DTYPE_NVFP4_SCALED ? d * uintBitsToFloat(read_u32(b + 36u)) : d, 0.0);
        }
        case DTYPE_Q3_K: {
            uint group = i / 16u;
            uint low = (read_u8(b + 96u + group % 8u) >> (4u * (group / 8u))) & 15u;
            uint high = (read_u8(b + 104u + group % 4u) >> (2u * (group / 4u))) & 3u;
            int quant = read_packed_k2(b + 32u, i) -
                        (((read_u8(b + i % 32u) >> (i / 32u)) & 1u) == 0u ? 4 : 0);
            float scale = codec_mul(read_f16(b + 108u), float(int(low | (high << 4u)) - 32));
            return WeightSample(quant, scale, 0.0);
        }
        case DTYPE_IQ2_XXS: {
            uint group = b + 2u + (i / 32u) * 8u;
            uint aux = read_u32(group + 4u);
            uint sub = i / 8u % 4u;
            uvec2 grid = codec_grid[read_u8(group + sub)];
            uint signs = ksigns_iq2xs[(aux >> (7u * sub)) & 127u];
            float scale = codec_mul(read_f16(b), (0.5 + float(aux >> 28u)) * 0.25);
            int quant = codec_grid_byte(grid[i / 4u % 2u], i) * codec_sign(signs, i % 8u);
            return WeightSample(quant, scale, 0.0);
        }
        case DTYPE_IQ2_XS: {
            uint packed = read_u16(b + 2u + (i / 8u) * 2u);
            uvec2 grid = codec_grid[packed & 511u];
            uint scale = (read_u8(b + 66u + i / 32u) >> (4u * (i / 16u % 2u))) & 15u;
            float factor = codec_mul(read_f16(b), (0.5 + float(scale)) * 0.25);
            int quant = codec_grid_byte(grid[i / 4u % 2u], i) * codec_sign(ksigns_iq2xs[packed >> 9u], i % 8u);
            return WeightSample(quant, factor, 0.0);
        }
        case DTYPE_IQ2_S: return weight_sample_iq2_s(b, i);
        case DTYPE_IQ3_XXS: {
            uint aux = read_u32(b + 66u + (i / 32u) * 4u);
            uint grid = codec_grid[read_u8(b + 2u + i / 4u)].x;
            uint signs = ksigns_iq2xs[(aux >> (7u * (i / 8u % 4u))) & 127u];
            float scale = codec_mul(read_f16(b), (0.5 + float(aux >> 28u)) * 0.5);
            return WeightSample(codec_grid_byte(grid, i) * codec_sign(signs, i % 8u), scale, 0.0);
        }
        case DTYPE_IQ3_S: {
            uint group = i / 32u;
            uint high = (read_u8(b + 66u + group) >> (i / 4u % 8u)) & 1u;
            uint index = read_u8(b + 2u + i / 4u) | (high << 8u);
            uint scale = (read_u8(b + 106u + group / 2u) >> (4u * (group % 2u))) & 15u;
            float factor = codec_mul(read_f16(b), float(1u + 2u * scale));
            int quant = codec_grid_byte(codec_grid[index].x, i) * codec_sign(read_u8(b + 74u + i / 8u), i % 8u);
            return WeightSample(quant, factor, 0.0);
        }
        case DTYPE_IQ4_NL:
            return WeightSample(kvalues_iq4nl[read_nibble(b + 2u, i)], read_f16(b), 0.0);
        case DTYPE_IQ4_XS: {
            uint group = i / 32u;
            uint low = (read_u8(b + 4u + group / 2u) >> (4u * (group % 2u))) & 15u;
            uint high = (read_u16(b + 2u) >> (2u * group)) & 3u;
            float scale = codec_mul(read_f16(b), float(int(low | (high << 4u)) - 32));
            return WeightSample(kvalues_iq4nl[read_nibble(b + 8u + group * 16u, i % 32u)], scale, 0.0);
        }
        case DTYPE_MXFP4: {
            const uint e = read_u8(b);
            const uint d = e < 2u ? 0x00200000u << e : (e - 1u) << 23u;
            return WeightSample(kvalues_fp4[read_nibble(b + 1u, i)], uintBitsToFloat(d), 0.0);
        }
        case DTYPE_TQ1_0: {
            float scale = read_f16(b + 52u);
            if (i < 160u) return WeightSample(codec_ternary(read_u8(b + i % 32u), i / 32u), scale, 0.0);
            if (i < 240u) return WeightSample(codec_ternary(read_u8(b + 32u + (i - 160u) % 16u), (i - 160u) / 16u), scale, 0.0);
            return WeightSample(codec_ternary(read_u8(b + 48u + (i - 240u) % 4u), (i - 240u) / 4u), scale, 0.0);
        }
        case DTYPE_TQ2_0:
            return WeightSample(read_packed_k2(b, i) - 1, read_f16(b + 64u), 0.0);
        case DTYPE_Q2_0:
        case DTYPE_PQ2_0: {
            uint quant = (read_u8(b + 2u + i / 4u) >> (2u * (i % 4u))) & 3u;
            return WeightSample(int(quant) - 1, read_f16(b), 0.0);
        }
        case DTYPE_PTQ1_0: {
#ifdef FUSIONRT_PTQ_PLANES
            const uint stripe = (b / 272u) * 68u;
            const uint block = (b % 272u) / 34u;
            const uint packed = w[stripe + block * 4u + (i / 16u % 2u) * 32u + i / 4u % 4u];
            const int code = int((packed >> (8u * (i / 32u) + 2u * (i % 4u))) & 3u) - 1;
            const float d = unpackHalf2x16(w[stripe + 64u + block / 2u])[block % 2u];
            return WeightSample(code, d, 0.0);
#else
            float scale = read_f16(b + 26u);
            if (i < 80u)  return WeightSample(codec_ternary(read_u8(b + i % 16u), i / 16u), scale, 0.0);
            if (i < 120u) return WeightSample(codec_ternary(read_u8(b + 16u + (i - 80u) % 8u), (i - 80u) / 8u), scale, 0.0);
            return WeightSample(codec_ternary(read_u8(b + 24u + (i - 120u) % 2u), (i - 120u) / 2u), scale, 0.0);
#endif
        }
        default: return WeightSample(0, 0.0, 0.0);
    }
}

float dequantize_iq2_s(uint b, uint i) {
    const WeightSample v = weight_sample_iq2_s(b, i);
    return codec_mul(v.scale, float(v.q));
}

float dequantize_weight_codec(int dtype, uint b, uint i) {
    if (dtype == DTYPE_F8_E4M3_SCALED)
        return codec_mul(fp8_value(read_u8(b + i), true), uintBitsToFloat(read_u32(b + 128u)));
    if (dtype == DTYPE_F8_E4M3 || dtype == DTYPE_F8_E5M2) return fp8_value(read_u8(b), dtype == DTYPE_F8_E4M3);
    const WeightSample v = weight_sample_codec(dtype, b, i);
    if (dtype == DTYPE_MXFP4) return dequantize_mxfp4(v);
    return codec_mul(v.scale, float(v.q));
}

float dequantize_weight(int dtype, uint row, uint k, uvec2 block) {
    uint b = row + (k / block.x) * block.y;
    uint i = k % block.x;
    if (dtype >= DTYPE_Q3_K) return dequantize_weight_codec(dtype, b, i);
    return dequantize_mainline(dtype, b, i);
}
#endif

#if defined(FUSIONRT_GEMV_DEQUANTIZE)
shared float subgroup_sums[gl_WorkGroupSize.x];

void run_gemv() {
    uint n = gl_WorkGroupID.x;
    uint m = gl_WorkGroupID.y;
    if (n >= uint(pc.N) || m >= uint(pc.M)) return;

#if !defined(FUSIONRT_MAINLINE_ONLY)
    load_codec_grid(pc.dtype);
#endif
    uint stride = row_bytes_for_dtype(pc.dtype, pc.K);
    uvec2 block = weight_block_layout(pc.dtype);
    uint row = n * stride;
    uint x_row = m * uint(pc.K);
    float sum = 0.0;
    for (uint k = gl_LocalInvocationID.x; stride != 0u && k < uint(pc.K); k += gl_WorkGroupSize.x) {
        uint b = row + (k / block.x) * block.y;
        float weight = FUSIONRT_GEMV_DEQUANTIZE(pc.dtype, b, k % block.x);
        sum = fma(x[x_row + k], weight, sum);
    }

    sum = subgroupAdd(sum);
    if (subgroupElect()) subgroup_sums[gl_SubgroupID] = sum;
    barrier();

    if (gl_SubgroupID == 0u) {
        float partial = 0.0;
        for (uint s = gl_SubgroupInvocationID; s < gl_NumSubgroups; s += gl_SubgroupSize) {
            partial += subgroup_sums[s];
        }
        float result = subgroupAdd(partial);
        if (subgroupElect()) y[m * uint(pc.N) + n] = result;
    }
}
#endif

bool has_kblock_vec4(int dtype) {
    return dtype == DTYPE_Q4_K || dtype == DTYPE_Q5_K || dtype == DTYPE_Q6_K;
}

#ifdef FUSIONRT_KBLOCK_VECTOR_HEADER
uvec2 k45_vector_scales(uvec3 words, uint group) {
    uint shift = (group % 4u) * 8u;
    uvec2 upper = words.xy >> shift;
    if (group < 4u) return upper & 63u;
    uint lower = words.z >> shift;
    return (uvec2(lower, lower >> 4u) & 15u) | ((upper & 192u) >> 2u);
}
#endif

vec4 q4_0_codes4(uint bits, uint half_block) {
    const uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
    const uvec4 codes = (uvec4(bits >> (half_block * 4u)) >> shifts) & 15u;
    return vec4(codes) - 8.0;
}

vec4 q6_k_codes4(uint low, uint high, uint group) {
    low >>= group / 2u * 4u;
    high >>= group * 2u;
    uint bits = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u);
    const uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
    return vec4((uvec4(bits) >> shifts) & 63u) - 32.0;
}

// The affine block's row and the four-lane column are word aligned.
uint weight_k45_shifted_lows4(int dtype, uint b, uint i) {
    const uint group = i / 32u;
    const uint low_offset = dtype == DTYPE_Q5_K ? 48u : 16u;
    const uint bits = w[(b + low_offset + group / 2u * 32u + i % 32u) / 4u];
    return bits >> (group % 2u * 4u);
}

vec4 dequantize_k45_vec4(int dtype, uint b, uint i, vec2 scale_min) {
    const uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
    const uint group = i / 32u;
    uvec4 q = (uvec4(weight_k45_shifted_lows4(dtype, b, i)) >> shifts) & 15u;
    if (dtype == DTYPE_Q5_K) {
        const uint high = w[(b + 16u + i % 32u) / 4u] >> group;
        q |= ((uvec4(high) >> shifts) & 1u) << 4u;
    }
    return fma(vec4(scale_min.x), vec4(q), vec4(-scale_min.y));
}

// Four adjacent columns share one scale and occupy one packed word per plane.
vec4 dequantize_kblock_vec4(int dtype, uint b, uint i) {
    const uint group = i / 32u;
    if (dtype != DTYPE_Q6_K) {
#ifdef FUSIONRT_KBLOCK_VECTOR_HEADER
        // Q4_K and Q5_K have a 16-byte header and a 16-byte-aligned block stride.
        uvec4 meta = weight_words[b / 16u];
        uvec2 sm = k45_vector_scales(meta.yzw, group);
        vec2 dm = unpackHalf2x16(meta.x);
#else
        uvec2 sm = unpack_k_scale_min(b + 4u, group);
        vec2 dm = unpackHalf2x16(read_u32(b));
#endif
        return dequantize_k45_vec4(dtype, b, i, dm * vec2(sm));
    }
    uint half_block = i / 128u;
    uint low = read_u32(b + half_block * 64u + i % 64u);
    uint high = read_u32(b + 128u + half_block * 32u + i % 32u);
    return (read_f16(b + 208u) * float(read_i8(b + 192u + i / 16u))) *
           q6_k_codes4(low, high, group % 4u);
}

vec4 dequantize_adjacent4(int dtype, uint b, uint i) {
    if (has_kblock_vec4(dtype)) return dequantize_kblock_vec4(dtype, b, i);
    if (dtype == DTYPE_Q4_0) {
        return read_f16(b) * q4_0_codes4(read_u32(b + 2u + i % 16u), i / 16u);
    }
    if (dtype == DTYPE_Q8_0) {
        int bits = int(read_u32(b + 2u + i));
        return read_f16(b) * vec4(bitfieldExtract(bits, 0, 8), bitfieldExtract(bits, 8, 8),
                                 bitfieldExtract(bits, 16, 8), bitfieldExtract(bits, 24, 8));
    }
    return vec4(dequantize_mainline(dtype, b, i), dequantize_mainline(dtype, b, i + 1u),
                dequantize_mainline(dtype, b, i + 2u), dequantize_mainline(dtype, b, i + 3u));
}

#if defined(FUSIONRT_BLOCK_GEMV)
// A lane owns i, i + 64, i + 128, and i + 192, in the original FMA order.
// Decode all of those values together so the block header stays in registers.
vec4 dequantize_mainline_block(int dtype, uint b, uint lane) {
    vec4 values;
    if (dtype == DTYPE_Q4_K || dtype == DTYPE_Q5_K) {
        bool has_high_bits = dtype == DTYPE_Q5_K;
        vec2 dm = unpackHalf2x16(read_u32(b));
        uint col = lane % 32u, parity = lane / 32u;
        uint high = has_high_bits ? read_u8(b + 16u + col) : 0u;
        uint lo_base = b + (has_high_bits ? 48u : 16u) + col;
        for (uint j = 0u; j < 4u; ++j) {
            uint group = 2u * j + parity;
            uvec2 sm = unpack_k_scale_min(b + 4u, group);
            int q = int(bitfieldExtract(read_u8(lo_base + j * 32u), int(parity) * 4, 4));
            if (has_high_bits) q |= int(bitfieldExtract(high, int(group), 1)) << 4;
            values[j] = dequantize_affine(codec_mul(dm.x, float(sm.x)), q, codec_mul(dm.y, -float(sm.y)));
        }
    } else if (dtype == DTYPE_Q6_K) {
        float d = read_f16(b + 208u);
        for (uint half_block = 0u; half_block < 2u; ++half_block) {
            uint low = read_u8(b + half_block * 64u + lane);
            uint high = read_u8(b + 128u + half_block * 32u + lane % 32u);
            uint scales = b + 192u + half_block * 8u + lane / 16u;
            int shift = int(lane / 32u) * 2;
            int q0 = int((low & 15u) | (bitfieldExtract(high, shift, 2) << 4u)) - 32;
            int q1 = int((low >> 4u) | (bitfieldExtract(high, shift + 4, 2) << 4u)) - 32;
            values[2u * half_block] = codec_mul(codec_mul(d, float(read_i8(scales))), float(q0));
            values[2u * half_block + 1u] =
                codec_mul(codec_mul(d, float(read_i8(scales + 4u))), float(q1));
        }
    } else if (dtype == DTYPE_Q2_K) {
        vec2 dm = unpackHalf2x16(read_u32(b + 80u));
        for (uint j = 0u; j < 2u; ++j) {
            uint packed = read_u8(b + 16u + j * 32u + lane % 32u);
            for (uint p = 0u; p < 2u; ++p) {
                uint i = j * 128u + p * 64u + lane;
                uint sm = read_u8(b + i / 16u);
                int q = int(bitfieldExtract(packed, int(i / 32u % 4u) * 2, 2));
                values[2u * j + p] =
                    dequantize_affine(codec_mul(dm.x, float(sm & 15u)), q, codec_mul(dm.y, -float(sm >> 4u)));
            }
        }
    } else {
        for (uint j = 0u; j < 4u; ++j) values[j] = dequantize_mainline(dtype, b, lane + j * 64u);
    }
    return values;
}

#if !defined(FUSIONRT_MAINLINE_ONLY)
vec4 dequantize_codec_block(int dtype, uint b, uint lane) {
    vec4 values;
    switch (dtype) {
        case DTYPE_Q3_K: {
            float d = read_f16(b + 108u);
            uint sign_bits = read_u8(b + lane % 32u);
            uint lo = read_u8(b + 96u + lane / 16u);
            uint hi = read_u8(b + 104u + lane / 16u);
            for (uint half_block = 0u; half_block < 2u; ++half_block) {
                uint packed = read_u8(b + 32u + half_block * 32u + lane % 32u);
                for (uint p = 0u; p < 2u; ++p) {
                    uint j = 2u * half_block + p;
                    int shift = int(lane / 32u + p * 2u);
                    int q = int(bitfieldExtract(packed, shift * 2, 2)) -
                            (bitfieldExtract(sign_bits, int(2u * j + lane / 32u), 1) == 0u ? 4 : 0);
                    int scale = int(bitfieldExtract(lo, int(half_block) * 4, 4) |
                                    (bitfieldExtract(hi, int(j) * 2, 2) << 4u)) - 32;
                    // The second scale group uses the upper four bytes of the low table.
                    if (p != 0u) {
                        uint upper = read_u8(b + 100u + lane / 16u);
                        scale = int(bitfieldExtract(upper, int(half_block) * 4, 4) |
                                    (bitfieldExtract(hi, int(j) * 2, 2) << 4u)) - 32;
                    }
                    values[j] = codec_mul(codec_mul(d, float(scale)), float(q));
                }
            }
            break;
        }
        case DTYPE_PTQ1_0: {
            float d = read_f16(b + 26u);
            uint first = read_u8(b + lane % 16u);
            uint pos = lane < 56u ? lane - 16u : lane - 56u;
            uint offset = lane < 56u ? 16u + pos % 8u : 24u + pos % 2u;
            uint second = lane < 16u ? first : read_u8(b + offset);
            uint digit = lane < 16u ? 4u : (lane < 56u ? pos / 8u : pos / 2u);
            return vec4(codec_mul(d, float(codec_ternary(first, lane / 16u))),
                        codec_mul(d, float(codec_ternary(second, digit))), 0.0, 0.0);
        }
        case DTYPE_TQ1_0: {
            float d = read_f16(b + 52u);
            uint first_byte = read_u8(b + lane % 32u);
            uint second_byte = read_u8(b + 32u + lane % 16u);
            for (uint j = 0u; j < 4u; ++j) {
                uint i = lane + 64u * j;
                int q;
                if (i < 160u) q = codec_ternary(first_byte, i / 32u);
                else if (i < 240u) q = codec_ternary(second_byte, (i - 160u) / 16u);
                else {
                    uint code = read_u8(b + 48u + (i - 240u) % 4u);
                    q = codec_ternary(code, (i - 240u) / 4u);
                }
                values[j] = codec_mul(d, float(q));
            }
            break;
        }
        case DTYPE_TQ2_0: {
            float d = read_f16(b + 64u);
            for (uint j = 0u; j < 2u; ++j) {
                uint code = read_u8(b + j * 32u + lane % 32u);
                int shift = int(lane / 32u) * 2;
                values[2u * j] = codec_mul(d, float(int(bitfieldExtract(code, shift, 2)) - 1));
                values[2u * j + 1u] = codec_mul(d, float(int(bitfieldExtract(code, shift + 4, 2)) - 1));
            }
            break;
        }
        case DTYPE_PQ2_0: {
            float d = read_f16(b);
            values = vec4(0.0);
            for (uint j = 0u; j < 2u; ++j) {
                uint code = read_u8(b + 2u + (lane + 64u * j) / 4u);
                values[j] = codec_mul(d, float(int(bitfieldExtract(code, int(lane % 4u) * 2, 2)) - 1));
            }
            break;
        }
        default: {
            float d = read_f16(b);
            uint sub = lane / 8u % 4u;
            for (uint j = 0u; j < 4u; ++j) {
                uint i = lane + 64u * j;
                uint group = i / 32u;
                switch (dtype) {
                    case DTYPE_IQ2_XXS: {
                        uint addr = b + 2u + group * 8u;
                        uint aux = read_u32(addr + 4u);
                        uvec2 grid = codec_grid[read_u8(addr + sub)];
                        uint signs = ksigns_iq2xs[(aux >> (7u * sub)) & 127u];
                        float scale = codec_mul(d, (0.5 + float(aux >> 28u)) * 0.25);
                        int q = codec_grid_byte(grid[i / 4u % 2u], i) * codec_sign(signs, i % 8u);
                        values[j] = codec_mul(scale, float(q));
                        break;
                    }
                    case DTYPE_IQ2_XS: {
                        uint packed = read_u16(b + 2u + (i / 8u) * 2u);
                        uvec2 grid = codec_grid[packed & 511u];
                        uint scale = (read_u8(b + 66u + group) >> (4u * (i / 16u % 2u))) & 15u;
                        float factor = codec_mul(d, (0.5 + float(scale)) * 0.25);
                        int q = codec_grid_byte(grid[i / 4u % 2u], i) * codec_sign(ksigns_iq2xs[packed >> 9u], i % 8u);
                        values[j] = codec_mul(factor, float(q));
                        break;
                    }
                    case DTYPE_IQ2_S: values[j] = dequantize_iq2_s(b, i); break;
                    case DTYPE_IQ3_XXS: {
                        uint aux = read_u32(b + 66u + group * 4u);
                        uint grid = codec_grid[read_u8(b + 2u + i / 4u)].x;
                        uint signs = ksigns_iq2xs[(aux >> (7u * sub)) & 127u];
                        float scale = codec_mul(d, (0.5 + float(aux >> 28u)) * 0.5);
                        values[j] = codec_mul(scale, float(codec_grid_byte(grid, i) * codec_sign(signs, i % 8u)));
                        break;
                    }
                    case DTYPE_IQ3_S: {
                        uint high = (read_u8(b + 66u + group) >> (i / 4u % 8u)) & 1u;
                        uint index = read_u8(b + 2u + i / 4u) | (high << 8u);
                        uint scale = (read_u8(b + 106u + group / 2u) >> (4u * (group % 2u))) & 15u;
                        int q = codec_grid_byte(codec_grid[index].x, i) * codec_sign(read_u8(b + 74u + i / 8u), i % 8u);
                        values[j] = codec_mul(codec_mul(d, float(1u + 2u * scale)), float(q));
                        break;
                    }
                    case DTYPE_IQ4_XS: {
                        uint lo = (read_u8(b + 4u + group / 2u) >> (4u * (group % 2u))) & 15u;
                        uint hi = (read_u16(b + 2u) >> (2u * group)) & 3u;
                        float scale = codec_mul(d, float(int(lo | (hi << 4u)) - 32));
                        values[j] = codec_mul(scale, float(kvalues_iq4nl[read_nibble(b + 8u + group * 16u, i % 32u)]));
                        break;
                    }
                    default: values[j] = dequantize_weight_codec(dtype, b, i); break;
                }
            }
            break;
        }
    }
    return values;
}
#endif

void run_block_gemv() {
    uint n = gl_WorkGroupID.x, m = gl_WorkGroupID.y;
    if (n >= uint(pc.N) || m >= uint(pc.M)) return;
    uvec2 block = weight_block_layout(pc.dtype);
#if !defined(FUSIONRT_MAINLINE_ONLY)
    load_codec_grid(pc.dtype);
#endif
    uint stride = row_bytes_for_dtype(pc.dtype, pc.K);
    uint lane = gl_LocalInvocationID.x;
    uint x_row = m * uint(pc.K);
    uint row = n * stride;
    float sum = 0.0;
    if (stride != 0u && block.x <= 64u) {
        // Each lane visits the same position in successive small blocks.
        uint i = lane % block.x;
        uint step = (64u / block.x) * block.y;
        uint b = row + (lane / block.x) * block.y;
        for (uint k = lane; k < uint(pc.K); k += 64u, b += step)
            sum = fma(x[x_row + k], FUSIONRT_GEMV_DEQUANTIZE(pc.dtype, b, i), sum);
    } else if (stride != 0u) {
        x_row += lane;
        for (uint k = 0u, b = row; k < uint(pc.K); k += block.x, b += block.y) {
            vec4 values = FUSIONRT_BLOCK_GEMV(pc.dtype, b, lane);
            sum = fma(x[x_row + k], values.x, sum);
            sum = fma(x[x_row + k + 64u], values.y, sum);
            if (block.x == 256u) {
                sum = fma(x[x_row + k + 128u], values.z, sum);
                sum = fma(x[x_row + k + 192u], values.w, sum);
            }
        }
    }
    sum = subgroupAdd(sum);
    if (subgroupElect()) subgroup_sums[gl_SubgroupID] = sum;
    barrier();
    if (gl_SubgroupID == 0u) {
        float partial = 0.0;
        for (uint s = gl_SubgroupInvocationID; s < gl_NumSubgroups; s += gl_SubgroupSize) partial += subgroup_sums[s];
        float result = subgroupAdd(partial);
        if (subgroupElect()) y[m * uint(pc.N) + n] = result;
    }
}

const uint GEMV_ROWS = 4u;
// ID 0 encodes (dtype + 1, M - 1) in the upper bits and low three bits.
// Specializing the row count keeps the per-token accumulators in registers.
layout(constant_id = 0) const uint GEMV_CONFIG = 0u;
const int GEMV_DTYPE = int((GEMV_CONFIG & 511u) >> 3u) - 1;
const uint GEMV_TOKENS = (GEMV_CONFIG & 7u) + 1u;
shared vec4 tile_sums[GEMV_TOKENS][gl_WorkGroupSize.x];

#if defined(FUSIONRT_SUBGROUP_GEMV)
#ifdef FUSIONRT_WIDE_Q4_GEMV
shared vec2 q4_partials[4];
#endif

// Two output rows share the activation vectors. Deep dot products can use four subgroups.
void dot_q4_0_rows(uint first_row) {
    if (first_row >= uint(pc.N)) return;
#ifdef FUSIONRT_WIDE_Q4_GEMV
    const uint lane = gl_LocalInvocationIndex;
    const uint lanes = gl_WorkGroupSize.x;
#else
    const uint lane = gl_SubgroupInvocationID;
    const uint lanes = gl_SubgroupSize;
#endif
    const uint slice = lane % 4u;
    const uvec2 block_layout = weight_block_layout(DTYPE_Q4_0);
    const uint blocks = uint(pc.K) / block_layout.x;
    vec2 sum = vec2(0.0);
    for (uint block = lane / 4u; block < blocks; block += lanes / 4u) {
        const uint first = block * 8u + slice;
        const vec4 x0 = x4[first], x1 = x4[first + 4u];
        [[unroll]] for (uint j = 0u; j < 2u; ++j) {
#ifdef FUSIONRT_GATED_GEMV
            const uint row = first_row + j * uint(pc.N);
#else
            const uint row = first_row + j;
            if (row >= uint(pc.N)) continue;
#endif
            const uint base = (row * blocks + block) * block_layout.y;
#ifdef GEMV_STORAGE16
            const uint word = base / 2u + 1u + slice * 2u;
            const uint codes = uint(weight_halves[word]) | (uint(weight_halves[word + 1u]) << 16u);
            const float scale = unpackHalf2x16(uint(weight_halves[base / 2u])).x;
#else
            const uint codes = read_u32(base + 2u + slice * 4u);
            const float scale = read_f16(base);
#endif
            const float partial = dot(x0, q4_0_codes4(codes, 0u)) + dot(x1, q4_0_codes4(codes, 1u));
            sum[j] = fma(partial, scale, sum[j]);
        }
    }
    vec2 result = subgroupAdd(sum);
#ifdef FUSIONRT_WIDE_Q4_GEMV
    if (subgroupElect()) q4_partials[gl_SubgroupID] = result;
    barrier();
    if (gl_SubgroupID != 0u) return;
    const uint index = gl_SubgroupInvocationID;
    result = subgroupAdd(index < gl_NumSubgroups ? q4_partials[index] : vec2(0.0));
#endif
    if (subgroupElect()) {
#ifdef FUSIONRT_GATED_GEMV
        y[first_row] = ((GEMV_CONFIG & 1024u) != 0u ? gelu_tanh(vec4(result.x)).x : silu(result.x)) * result.y;
#else
        y[first_row] = result.x;
        if (first_row + 1u < uint(pc.N)) y[first_row + 1u] = result.y;
#endif
    }
}

float dot_q4_k_row(uint row) {
    const uint lane = gl_SubgroupInvocationID;
    const uint slice = lane % 8u;
    const uvec2 block_layout = weight_block_layout(DTYPE_Q4_K);
    const uint blocks = uint(pc.K) / block_layout.x;
    const uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
    float sum = 0.0;
    // Eight lanes read a complete superblock of weights in aligned 16-byte loads.
    // Factor the common scale and minimum out of each group of activation values.
    for (uint block = lane / 8u; block < blocks; block += 4u) {
        const uint base = (row * blocks + block) * (block_layout.y / 16u);
        const uvec4 header = weight_words[base];
        const vec2 dm = unpackHalf2x16(header.x);
        const uvec4 codes = weight_words[base + 1u + slice];
        [[unroll]] for (uint half_block = 0u; half_block < 2u; ++half_block) {
            const uint group = slice / 2u * 2u + half_block;
            const uint first = (block * 8u + group) * 8u + (slice % 2u) * 4u;
            vec4 products = vec4(0.0), values = vec4(0.0);
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                const uint bits = (codes[i] >> (4u * half_block)) & 0x0f0f0f0fu;
                const vec4 codes4 = vec4((uvec4(bits) >> shifts) & 15u);
                const vec4 x = x4[first + i];
                products = fma(x, codes4, products);
                values += x;
            }
            const uvec2 scales = k45_vector_scales(header.yzw, group);
            sum = fma(dot(products, vec4(1.0)), dm.x * float(scales.x),
                      fma(-dot(values, vec4(1.0)), dm.y * float(scales.y), sum));
        }
    }
    return subgroupAdd(sum);
}

float dot_q6_k_row(uint row) {
    const uint lane = gl_SubgroupInvocationID;
    const uint half_block = lane / 8u % 2u;
    const uint slice = lane % 8u;
    const uvec2 block_layout = weight_block_layout(DTYPE_Q6_K);
    const uint blocks = uint(pc.K) / block_layout.x;
    float sum = 0.0;
    // Two sets of 16 lanes cover two superblocks. Each lane uses both nibbles
    // of its low-plane words and all four pairs of bits from its high plane.
    for (uint block = lane / 16u; block < blocks; block += 2u) {
        const uint base = (row * blocks + block) * block_layout.y;
        const uint low_offset = base + half_block * 64u + slice * 4u;
        const uvec2 low = uvec2(read_u32(low_offset), read_u32(low_offset + 32u));
        const uint high = read_u32(base + 128u + half_block * 32u + slice * 4u);
        const uint scale_offset = base + 192u + half_block * 8u + slice / 4u;
        const uint first = block * 64u + half_block * 32u + slice;
        float partial = 0.0;
        [[unroll]] for (uint group = 0u; group < 4u; ++group) {
            const vec4 q = q6_k_codes4(low[group % 2u], high, group);
            const float scale = float(read_i8(scale_offset + group * 2u));
            partial = fma(dot(x4[first + group * 8u], q), scale, partial);
        }
        sum = fma(partial, read_f16(base + 208u), sum);
    }
    return subgroupAdd(sum);
}

float accumulate_adjacent4(uint k, uint K, uint row, uvec2 block, float sum) {
    if (k >= K) return sum;
    vec4 weights = dequantize_adjacent4(GEMV_DTYPE, row + k / block.x * block.y, k % block.x);
    vec4 activations = x4[k / 4u];
    sum = fma(activations.x, weights.x, sum);
    sum = fma(activations.y, weights.y, sum);
    sum = fma(activations.z, weights.z, sum);
    return fma(activations.w, weights.w, sum);
}

void run_subgroup_gemv() {
#ifdef FUSIONRT_WIDE_Q4_GEMV
    uint n = gl_WorkGroupID.x;
#else
    uint n = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
#endif
    if (GEMV_DTYPE == DTYPE_Q4_0) {
#ifdef FUSIONRT_GATED_GEMV
        dot_q4_0_rows(n);
#else
        dot_q4_0_rows(n * 2u);
#endif
        return;
    }
    if (n >= uint(pc.N)) return;
    float result;
    switch (GEMV_DTYPE) {
        case DTYPE_Q4_K: result = dot_q4_k_row(n); break;
        case DTYPE_Q6_K: result = dot_q6_k_row(n); break;
        default: {
            uvec2 block = weight_block_layout(GEMV_DTYPE);
            uint stride = row_bytes_for_dtype(GEMV_DTYPE, pc.K);
            vec2 sum = vec2(0.0);
            if (stride != 0u) {
                uint row = n * stride;
                // Keep the two 32-lane partial sums in the same order as the
                // 64-lane workgroup reduction.
                for (uint k = gl_SubgroupInvocationID * 4u; k < uint(pc.K); k += 256u) {
                    sum.x = accumulate_adjacent4(k, uint(pc.K), row, block, sum.x);
                    sum.y = accumulate_adjacent4(k + 128u, uint(pc.K), row, block, sum.y);
                }
            }
            vec2 reduced = subgroupAdd(sum);
            result = reduced.x + reduced.y;
            break;
        }
    }
    if (subgroupElect()) y[n] = result;
}
#endif

#if !defined(FUSIONRT_MAINLINE_ONLY)
const uint PTQ_VERIFY_LANES = 16u;
shared float ptq_sums[GEMV_TOKENS][gl_WorkGroupSize.x];

void run_ptq_gemv() {
    uint local = gl_LocalInvocationIndex;
    uint row = gl_WorkGroupID.x * GEMV_ROWS + local / PTQ_VERIFY_LANES;
    uint lane = local % PTQ_VERIFY_LANES;
    uint K = uint(pc.K);
    float sums[GEMV_TOKENS];
    [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) sums[m] = 0.0;
    uint stride = row_bytes_for_dtype(DTYPE_PTQ1_0, pc.K);
    if (row < uint(pc.N) && stride != 0u) {
        for (uint k = lane, b = row * stride; k < K; k += 128u, b += 28u) {
            float scale = read_f16(b + 26u);
            // The first byte supplies five trits in planes of sixteen columns.
            // The remaining planes interleave the two tail groups.
            uint packed = read_u8(b + lane);
            uint tail = read_u8(b + 16u + lane % 8u);
            vec4 low = vec4(codec_ternary(packed, 0u), codec_ternary(packed, 1u),
                            codec_ternary(packed, 2u), codec_ternary(packed, 3u));
            vec4 high = vec4(codec_ternary(packed, 4u), codec_ternary(tail, lane / 8u),
                             codec_ternary(tail, 2u + lane / 8u),
                             lane < 8u ? codec_ternary(tail, 4u)
                                       : codec_ternary(read_u8(b + 24u + lane % 2u), (lane - 8u) / 2u));
            [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) {
                uint x0 = m * K + k;
                float acc = 0.0;
                [[unroll]] for (uint i = 0u; i < 4u; ++i) acc = fma(x[x0 + i * 16u], low[i], acc);
                [[unroll]] for (uint i = 0u; i < 4u; ++i) acc = fma(x[x0 + 64u + i * 16u], high[i], acc);
                sums[m] = fma(acc, scale, sums[m]);
            }
        }
    }
    [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) ptq_sums[m][local] = sums[m];
    barrier();
    if (lane == 0u && row < uint(pc.N)) {
        [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) {
            float sum = 0.0;
            [[unroll]] for (uint i = 0u; i < PTQ_VERIFY_LANES; ++i) sum += ptq_sums[m][local + i];
            y[m * uint(pc.N) + row] = sum;
        }
    }
}
#endif

// A lane keeps its activation scalars and each decoded weight vector in
// registers. The four components of an accumulator address four weight rows.
void run_quant_gemv() {
    // The original dispatch shape is also used by direct shader callers.
    if (GEMV_CONFIG == 0u) {
        run_block_gemv();
        return;
    }
#if defined(FUSIONRT_SUBGROUP_GEMV)
    if ((GEMV_CONFIG & 512u) != 0u) {
        run_subgroup_gemv();
        return;
    }
#endif
#if !defined(FUSIONRT_MAINLINE_ONLY)
    if (GEMV_DTYPE == DTYPE_PTQ1_0) {
        run_ptq_gemv();
        return;
    }
    load_codec_grid(GEMV_DTYPE);
#endif
    uvec2 block = weight_block_layout(GEMV_DTYPE);
    uint stride = row_bytes_for_dtype(GEMV_DTYPE, pc.K);
    uint lane = gl_LocalInvocationID.x;
    uint first = gl_WorkGroupID.x * GEMV_ROWS;
    uint count = min(GEMV_ROWS, uint(pc.N) - first);
    uint K = uint(pc.K);
    // Q6_K's two packed planes add register pressure alongside verification accumulators.
    bool adjacent = GEMV_DTYPE == DTYPE_Q4_0 || GEMV_DTYPE == DTYPE_Q8_0 || GEMV_DTYPE == DTYPE_Q4_K ||
                    (GEMV_DTYPE == DTYPE_Q6_K && GEMV_TOKENS <= 2u);
    vec4 sums[GEMV_TOKENS];
    [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) sums[m] = vec4(0.0);

    if (stride != 0u && block.x <= 64u && !adjacent) {
        uint i = lane % block.x;
        uint step = (64u / block.x) * block.y;
        uint offset = first * stride + (lane / block.x) * block.y;
        for (uint k = lane; k < K; k += 64u, offset += step) {
            vec4 weight = vec4(0.0);
            [[unroll]] for (uint n = 0u; n < GEMV_ROWS; ++n)
                if (n < count) weight[n] = FUSIONRT_GEMV_DEQUANTIZE(GEMV_DTYPE, offset + n * stride, i);
            [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m)
                sums[m] = fma(vec4(x[m * K + k]), weight, sums[m]);
        }
    } else if (stride != 0u) {
        uint first_k = adjacent ? lane * 4u : lane;
        uint step_k = adjacent ? 256u : block.x;
        uint step_x = adjacent ? 1u : 64u;
        uint offset = first * stride + (adjacent ? first_k / block.x * block.y : 0u);
        uint step_w = (step_k / block.x) * block.y;
        for (uint k = first_k; k < K; k += step_k, offset += step_w) {
            mat4 weight = mat4(0.0);
            [[unroll]] for (uint n = 0u; n < GEMV_ROWS; ++n)
                if (n < count) {
                    uint b = offset + n * stride;
                    weight[n] = adjacent ? dequantize_adjacent4(GEMV_DTYPE, b, first_k % block.x)
                                         : FUSIONRT_BLOCK_GEMV(GEMV_DTYPE, b, lane);
                }
            weight = transpose(weight);
            [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) {
                uint a = m * K + k;
                vec4 acc = fma(vec4(x[a]), weight[0], sums[m]);
                acc = fma(vec4(x[a + step_x]), weight[1], acc);
                if (adjacent || block.x == 256u) {
                    acc = fma(vec4(x[a + 2u * step_x]), weight[2], acc);
                    acc = fma(vec4(x[a + 3u * step_x]), weight[3], acc);
                }
                sums[m] = acc;
            }
        }
    }
    [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) {
        vec4 sum = subgroupAdd(sums[m]);
        if (subgroupElect()) tile_sums[m][gl_SubgroupID] = sum;
    }
    barrier();
    if (gl_SubgroupID == 0u) {
        [[unroll]] for (uint m = 0u; m < GEMV_TOKENS; ++m) {
            vec4 partial = vec4(0.0);
            for (uint s = gl_SubgroupInvocationID; s < gl_NumSubgroups; s += gl_SubgroupSize)
                partial += tile_sums[m][s];
            vec4 sum = subgroupAdd(partial);
            if (subgroupElect())
                for (uint n = 0u; n < count; ++n) y[m * uint(pc.N) + first + n] = sum[n];
        }
    }
}
#endif

#if !defined(FUSIONRT_MAINLINE_ONLY)
// Load two adjacent columns from one packed word when the layout allows it.
vec2 dequantize_weight_pair(int dtype, uint row, uint k, uint K, uvec2 block) {
    uint b = row + (k / block.x) * block.y;
    uint i = k % block.x;
    if (k + 1u < K) {
        if (dtype == DTYPE_F16) return unpackHalf2x16(read_u32(b));
        if (dtype == DTYPE_BF16) {
            uint word = read_u32(b);
            return uintBitsToFloat(uvec2(word << 16u, word & 0xffff0000u));
        }
        if (dtype == DTYPE_Q8_0) {
            float d = read_f16(b);
            uint word = read_u16(b + 2u + i);
            return vec2(codec_mul(d, float(bitfieldExtract(int(word), 0, 8))),
                        codec_mul(d, float(bitfieldExtract(int(word), 8, 8))));
        }
        if (dtype == DTYPE_Q4_K || dtype == DTYPE_Q5_K) {
            uint group = i / 32u;
            uvec2 sm = unpack_k_scale_min(b + 4u, group);
            vec2 dm = unpackHalf2x16(read_u32(b));
            float scale = codec_mul(dm.x, float(sm.x));
            float bias = codec_mul(dm.y, -float(sm.y));
            uint lo = read_u16(b + (dtype == DTYPE_Q5_K ? 48u : 16u) + (i / 64u) * 32u + i % 32u);
            int shift = int(group & 1u) * 4;
            ivec2 q = ivec2(bitfieldExtract(lo, shift, 4), bitfieldExtract(lo, shift + 8, 4));
            if (dtype == DTYPE_Q5_K) {
                uint hi = read_u16(b + 16u + i % 32u);
                q |= ivec2(bitfieldExtract(hi, int(group), 1), bitfieldExtract(hi, int(group) + 8, 1)) << 4;
            }
            return vec2(dequantize_affine(scale, q.x, bias), dequantize_affine(scale, q.y, bias));
        }
        if (dtype == DTYPE_Q6_K) {
            uint group = i / 32u;
            uint low = read_u16(b + (i / 128u) * 64u + i % 64u);
            uint high = read_u16(b + 128u + (i / 128u) * 32u + i % 32u);
            int ll = int(group / 2u % 2u) * 4, hh = int(group % 4u) * 2;
            ivec2 lo = ivec2(bitfieldExtract(low, ll, 4), bitfieldExtract(low, ll + 8, 4));
            ivec2 hi = ivec2(bitfieldExtract(high, hh, 2), bitfieldExtract(high, hh + 8, 2));
            ivec2 q = (lo | (hi << 4)) - 32;
            float scale = codec_mul(read_f16(b + 208u), float(read_i8(b + 192u + i / 16u)));
            return vec2(codec_mul(scale, float(q.x)), codec_mul(scale, float(q.y)));
        }
    }
    return vec2(dequantize_weight(dtype, row, k, block),
                k + 1u < K ? dequantize_weight(dtype, row, k + 1u, block) : 0.0);
}
#endif

#endif
