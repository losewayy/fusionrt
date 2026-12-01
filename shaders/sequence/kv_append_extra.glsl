#define FUSIONRT_KV_APPEND
#include "kv_cache.glsl"

// Adjacent heads may share a uint at the edge of their byte ranges.
void kv_store_word(uint at, uint bits, uint mask, bool value) {
    if (mask == 0xffffffffu) {
        if (value) v_cache[at] = bits;
        else k_cache[at] = bits;
        return;
    }
    uint expected = 0u;
    for (;;) {
        const uint next = (expected & ~mask) | bits;
        const uint actual = value ? atomicCompSwap(v_cache[at], expected, next) :
            atomicCompSwap(k_cache[at], expected, next);
        if (actual == expected) return;
        expected = actual;
    }
}

uint kv_fp8_e4m3(float x) {
    const uint sign_bit = (floatBitsToUint(x) >> 24u) & 128u;
    const float mag = abs(x);
    if (isnan(x)) return 127u;
    if (mag >= 448.0) return sign_bit | 126u;
    if (mag < 0.015625) return sign_bit | uint(roundEven(mag * 512.0));
    const uint bits = floatBitsToUint(mag);
    const uint rounded = bits + 0x7ffffu + ((bits >> 20u) & 1u);
    return sign_bit | ((rounded >> 20u) - 960u);
}

uint kv_bf16(float x) {
    const uint bits = floatBitsToUint(x);
    return isnan(x) ? (bits >> 16u) | 64u : (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
}

shared float kv_peaks[16];

int kv_q4(float x, float scale) {
    return int(clamp(floor((scale == 0.0 ? 0.0 : x / scale) + 8.5), 0.0, 15.0));
}

uint kv_encode_byte(uint local_byte, int format, bool value, uint src, float v_inv) {
    if (format == KV_BF16)
        return (kv_bf16(kv_source(local_byte / 2u, value, src, v_inv)) >> (8u * (local_byte % 2u))) & 255u;
    if (format == DTYPE_F8_E4M3)
        return kv_fp8_e4m3(kv_source(local_byte, value, src, v_inv));

    const bool q4 = format == KV_Q4;
    const uint block_bytes = q4 ? 18u : 34u;
    const uint block = local_byte / block_bytes, byte = local_byte % block_bytes;
    const float peak = kv_peaks[block];
    const float scale = q4 ? peak * (-1.0 / 8.0) : peak * (1.0 / 127.0);
    if (byte < 2u) return (pack_half_rte(scale) >> (8u * byte)) & 255u;
    const uint i = block * 32u + byte - 2u;
    const float x = kv_source(i, value, src, v_inv);
    if (q4) return uint(kv_q4(x, scale) | (kv_q4(kv_source(i + 16u, value, src, v_inv), scale) << 4));
    return uint(int(clamp(roundEven(x * (peak > 0.0 ? 127.0 / peak : 0.0)), -127.0, 127.0))) & 255u;
}

void kv_append_extra(uint entry, uint dim, uint src, float v_inv) {
    const uint lane = gl_LocalInvocationIndex;
    for (uint plane = 0u; plane < 2u; ++plane) {
        const bool value = plane != 0u;
        const int format = kv_format(pc.kv_dtype, value);
        if (format == KV_BF16 && dim % 2u == 0u) {
            for (uint d = 2u * lane; d < dim; d += 2u * gl_WorkGroupSize.x) {
                uint low = kv_bf16(kv_source(d, value, src, v_inv));
                uint high = kv_bf16(kv_source(d + 1u, value, src, v_inv));
                kv_store_word((entry * dim + d) / 2u, low | (high << 16u), 0xffffffffu, value);
            }
            continue;
        }
        const bool quant = format == KV_Q4 || format == KV_Q8;
        if (quant) {
            if (lane < dim / 32u) {
                float peak = 0.0;
                for (uint j = 0u; j < 32u; ++j) {
                    const float x = kv_source(lane * 32u + j, value, src, v_inv);
                    if (abs(x) > abs(peak)) peak = format == KV_Q4 ? x : abs(x);
                }
                kv_peaks[lane] = peak;
            }
            barrier();
        }

        const uint bytes = kv_head_bytes(dim, format);
        const uint begin = entry * bytes, end = begin + bytes;
        for (uint word = (begin >> 2u) + lane; word < ((end + 3u) >> 2u); word += gl_WorkGroupSize.x) {
            uint bits = 0u, mask = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                const uint at = 4u * word + j;
                if (at >= begin && at < end) {
                    bits |= kv_encode_byte(at - begin, format, value, src, v_inv) << (8u * j);
                    mask |= 255u << (8u * j);
                }
            }
            kv_store_word(word, bits, mask, value);
        }
        if (quant) barrier();
    }
}
