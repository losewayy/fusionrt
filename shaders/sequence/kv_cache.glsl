#include "weight_codec_formats.glsl"
#include "../epilogue/float8.glsl"

const int KV_F32 = 0, KV_F16 = 1, KV_BF16 = 2, KV_Q8 = 3, KV_Q4 = 4;

int kv_format(int policy, bool value) {
    if (policy == DTYPE_K4V4 || (policy == DTYPE_K8V4 && value)) return KV_Q4;
    return policy == DTYPE_K8V4 ? KV_Q8 : policy;
}

uint kv_head_bytes(uint dim, int format) {
    if (format == KV_F32) return 4u * dim;
    if (format == KV_F16 || format == KV_BF16) return 2u * dim;
    if (format == DTYPE_F8_E4M3) return dim;
    return (dim / 32u) * (format == KV_Q4 ? 18u : 34u);
}

#ifndef FUSIONRT_KV_APPEND
uint kv_word(uint i, bool value) {
    return value ? v_cache[i] : k_cache[i];
}

uint kv_byte(uint address, bool value) {
    return bitfieldExtract(kv_word(address >> 2u, value), int(address & 3u) * 8, 8);
}

uint kv_halfword(uint address, bool value) {
    return bitfieldExtract(kv_word(address >> 2u, value), int(address & 2u) * 8, 16);
}

uint kv_quant_block(uint base, uint d, bool q4) {
    return base + (d / 32u) * (q4 ? 18u : 34u);
}

float kv_element(uint base, uint d, bool value, int format) {
    if (format == KV_F32) return uintBitsToFloat(kv_word((base >> 2u) + d, value));
    if (format == KV_F16) return unpackHalf2x16(kv_halfword(base + 2u * d, value)).x;
    if (format == KV_BF16) return uintBitsToFloat(kv_halfword(base + 2u * d, value) << 16u);
    if (format == DTYPE_F8_E4M3) return fp8_value(kv_byte(base + d, value), true);

    const bool q4 = format == KV_Q4;
    const uint block = kv_quant_block(base, d, q4);
    const float scale = unpackHalf2x16(kv_halfword(block, value)).x;
    const uint bits = kv_byte(block + 2u + d % (q4 ? 16u : 32u), value);
    const int q = q4 ? int((bits >> (4u * (d / 16u % 2u))) & 15u) - 8 :
        bitfieldExtract(int(bits << 24u), 24, 8);
    return float(q) * scale;
}
#endif
