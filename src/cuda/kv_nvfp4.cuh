#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace fusionrt::cuda_ops {

// Blackwell-native NVFP4 KV block (4.50 bit/elem = 18 B / 32 elems, identical
// page footprint to K4V4/Q4_0, with 2x finer 16-element micro-scaling and
// floating-point E2M1 dynamic range):
//   - Payload: 16 B per 32 elements, adjacent nibble pairs [e_{2j} | e_{2j+1} << 4]
//     so Blackwell sm_120 `cvt.rn.f16x2.e2m1x2` decodes 8 elements in 4 instructions.
//   - Scales:  2 B per 32 elements (packed as uint16_t inside the 16-bit scale slot):
//     low byte = FP8 E4M3 scale for elements [0..15],
//     high byte = FP8 E4M3 scale for elements [16..31].
struct KvNvfp4 {
    uint8_t packed;
};

namespace nvfp4_kv_detail {

// Exact IEEE E2M1 round-to-nearest-even encoding:
// positive magnitudes = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
__device__ __forceinline__ uint32_t encode_nibble(float u) {
    const float a = fabsf(u);
    uint32_t mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return (mag != 0u && u < 0.0f) ? (mag | 8u) : mag;
}

__device__ __forceinline__ float decode_nibble_f32(uint32_t q) {
    const uint32_t mag = q & 7u;
    const float v = (mag == 0u) ? 0.0f :
                    (mag == 1u) ? 0.5f :
                    (mag == 2u) ? 1.0f :
                    (mag == 3u) ? 1.5f :
                    (mag == 4u) ? 2.0f :
                    (mag == 5u) ? 3.0f :
                    (mag == 6u) ? 4.0f : 6.0f;
    return (q & 8u) ? -v : v;
}

__device__ __forceinline__ void e2m1x8_to_half2_unscaled(uint32_t w, uint32_t (&out)[4]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200)
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]) : "r"(w));
#else
    // All 8 E2M1 positive magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} have exact
    // FP16 low byte = 0x00 and high bytes {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}.
    // One __byte_perm (PRMT) selects both FP16 high bytes + 0x00 low bytes, then ORs sign bits.
    constexpr uint32_t kE2m1HiLo = 0x3E3C3800u;  // mag 0..3
    constexpr uint32_t kE2m1HiHi = 0x46444240u;  // mag 4..7
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t byte = (w >> (j * 8)) & 0xffu;
        const uint32_t m0 = byte & 7u;
        const uint32_t m1 = (byte >> 4) & 7u;
        const uint32_t sel = (m0 << 4) | (m1 << 12);
        const uint32_t signs = ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
        out[j] = __byte_perm(kE2m1HiLo, kE2m1HiHi, sel) | signs;
    }
#endif
}

}  // namespace nvfp4_kv_detail

__device__ __forceinline__ half2 kv_nvfp4_unpack_scales(half raw_slot) {
    const uint16_t bits = __half_as_ushort(raw_slot);
    return half2(__nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3));
}

__device__ __forceinline__ void kv_nvfp4_unpack8_half2(uint32_t w, half2 scale2, uint32_t (&out)[4]) {
    uint32_t raw[4];
    nvfp4_kv_detail::e2m1x8_to_half2_unscaled(w, raw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2 h = __hmul2(*reinterpret_cast<const half2*>(&raw[j]), scale2);
        out[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ void kv_nvfp4_unpack8_half2_residual(uint32_t w, half2 scale2, uint32_t (&out)[4]) {
    uint32_t raw[4];
    nvfp4_kv_detail::e2m1x8_to_half2_unscaled(w, raw);
    const float s = __low2float(scale2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2 units = *reinterpret_cast<const half2*>(&raw[j]);
        const half2 rounded = __hmul2(units, scale2);
        const float2 uf = __half22float2(units);
        const float2 rf = __half22float2(rounded);
        const half2 diff = __floats2half2_rn(__fmul_rn(uf.x, s) - rf.x, __fmul_rn(uf.y, s) - rf.y);
        out[j] = *reinterpret_cast<const uint32_t*>(&diff);
    }
}

__device__ __forceinline__ float kv_dequantize_nvfp4_elem(const uint8_t* row_bytes, half raw_scale_slot, int d) {
    const uint8_t byte = row_bytes[d >> 1];
    const uint32_t q = (d & 1) ? static_cast<uint32_t>(byte >> 4) : static_cast<uint32_t>(byte & 0xfu);
    const half2 sc = kv_nvfp4_unpack_scales(raw_scale_slot);
    const float s = (d & 16) ? __high2float(sc) : __low2float(sc);
    return nvfp4_kv_detail::decode_nibble_f32(q) * s;
}

// Warp-level 32-element NVFP4 KV quantization (two independent 16-element FP8 E4M3 sub-blocks).
// All 32 lanes of the warp must participate on a contiguous 32-element group.
__device__ __forceinline__ void kv_quantize_nvfp4(float value, uint8_t* bytes, half* scales, int i) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = i & 31;

    // 16-element half-warp max magnitude reduction.
    float amax = fabsf(value);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    // Quantize scale = amax / 6.0 into FP8 E4M3, keeping min subnormal for tiny non-zero blocks,
    // and decode back before dividing so scale quantization error is absorbed by FP4 rounding.
    const float raw_s = fminf(amax * (1.0f / 6.0f), 448.0f);
    __nv_fp8_storage_t s_fp8 = __nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3);
    if (s_fp8 == 0 && amax > 0.0f) s_fp8 = 1;
    const float s_q = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));

    const float u = s_q > 0.0f ? __fdividef(value, s_q) : 0.0f;
    const uint32_t q = nvfp4_kv_detail::encode_nibble(u);
    const uint32_t q_odd = __shfl_down_sync(mask, q, 1);
    if ((lane & 1) == 0) {
        bytes[i >> 1] = static_cast<uint8_t>(q | (q_odd << 4));
    }

    const uint32_t s_hi = __shfl_down_sync(mask, static_cast<uint32_t>(s_fp8), 16);
    if (lane == 0) {
        const uint16_t packed_scales = static_cast<uint16_t>(static_cast<uint32_t>(s_fp8) | (s_hi << 8));
        reinterpret_cast<uint16_t*>(scales)[i >> 5] = packed_scales;
    }
}

}  // namespace fusionrt::cuda_ops
