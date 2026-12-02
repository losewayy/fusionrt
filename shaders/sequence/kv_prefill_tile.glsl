#define KV_PAGE_BINDING 4
#include "kv_page.glsl"

#ifdef FUSIONRT_DECODE_KV_TILE
layout(std430, binding = 1) readonly buffer KCache { uint k_cache[]; };
layout(std430, binding = 2) readonly buffer VCache { uint v_cache[]; };
#include "kv_cache.glsl"

// ID 0 packs the storage policy above the head dimension (see fa_prefill_specialization).
layout(constant_id = 0) const uint KV_TILE_CONFIG = PREFILL_HEAD_DIM;
const uint HEAD_DIM = KV_TILE_CONFIG & 0xffffu;
const int KV_TILE_POLICY = int(KV_TILE_CONFIG >> 16u);

uint kv_tile_entry(uint token, uint head, uint heads) {
    return kv_physical_token(token) * heads + head;
}

// All tiled kernels use even d. Wide formats start on word boundaries;
// the quantized blocks and their two-byte payload pairs may start on either halfword.
vec2 kv_tile_pair(uint base, uint d, bool value, int format) {
    if (format == KV_F32) {
        uint i = (base >> 2u) + d;
        return uintBitsToFloat(uvec2(kv_word(i, value), kv_word(i + 1u, value)));
    }
    if (format == KV_F16) return unpackHalf2x16(kv_word((base >> 2u) + d / 2u, value));
    if (format == KV_BF16) {
        uint word = kv_word((base >> 2u) + d / 2u, value);
        return uintBitsToFloat(uvec2(word << 16u, word & 0xffff0000u));
    }
    if (format == DTYPE_F8_E4M3) {
        uint word = kv_word((base + d) >> 2u, value);
        return fp8_unpack4(word >> (8u * (d & 2u)), true).xy;
    }

    const bool q4 = format == KV_Q4;
    const uint block = kv_quant_block(base, d, q4);
    const float scale = unpackHalf2x16(kv_halfword(block, value)).x;
    const uint bits = kv_halfword(block + 2u + d % (q4 ? 16u : 32u), value);
    if (q4) {
        const uint nibbles = bits >> (4u * (d / 16u % 2u));
        return (vec2(uvec2(nibbles, nibbles >> 8u) & 15u) - 8.0) * scale;
    }
    return vec2(bitfieldExtract(ivec2(int(bits << 24u), int(bits << 16u)), 24, 8)) * scale;
}

#ifdef PREFILL_KV_TILE_ROWS
shared float16_t kv_operand[PREFILL_KV_TILE_ROWS * HEAD_DIM];

// The cooperative kernels align the tile to 16 or 32 tokens, so it never crosses
// a 128-token page. Translate its start once, and zero-fill without reading the tail.
// Reuse one operand tile for K and V; callers must finish loading before reusing it.
void kv_stage_tile(uint entry, uint heads, uint valid, bool value) {
    const int format = kv_format(KV_TILE_POLICY, value);
    const uint head_bytes = kv_head_bytes(HEAD_DIM, format);
    for (uint i = 2u * gl_LocalInvocationIndex; i < PREFILL_KV_TILE_ROWS * HEAD_DIM; i += 2u * gl_WorkGroupSize.x) {
        const uint row = i / HEAD_DIM, d = i % HEAD_DIM;
        const vec2 pair = row < valid ? kv_tile_pair((entry + row * heads) * head_bytes, d, value, format) : vec2(0.0);
        kv_operand[i] = float16_t(pair.x);
        kv_operand[i + 1u] = float16_t(pair.y);
    }
    barrier();
}
#endif
#else
layout(constant_id = 0) const uint HEAD_DIM = PREFILL_HEAD_DIM;
#endif
