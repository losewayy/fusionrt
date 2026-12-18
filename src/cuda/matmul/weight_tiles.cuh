#pragma once

#include "../cuda_common.cuh"
#include "fusionrt/cuda/matmul_kernels.h"
#include "fusionrt/weight_codec.h"
#include "iq_weight_pair.cuh"
#include "ptq_decode_digits.cuh"

#include <cuda_bf16.h>

namespace fusionrt::cuda_ops {

namespace {

template <typename W>
inline constexpr bool TileQ4_144 = std::is_same_v<W, BlockQ4_A> || std::is_same_v<W, BlockQ4_KA>;

template <typename W>
struct TileQ4Trait {
    static_assert(TileQ4_144<W> && sizeof(W) == 9 * 16);
    static_assert(offsetof(BlockQ4_A, qs) % 16 == 0 && offsetof(BlockQ4_KA, q) % 16 == 0);
    static constexpr bool symmetric = std::is_same_v<W, BlockQ4_A>;

    __device__ static __forceinline__ const uint4* nibbles(const W& w, int sub) {
        if constexpr (symmetric) return reinterpret_cast<const uint4*>(w.qs) + sub;
        else return reinterpret_cast<const uint4*>(w.q[sub]);
    }

    __device__ static __forceinline__ uint4 load_nibbles(const W& w, int sub) {
        return __ldg(nibbles(w, sub));
    }

    __device__ static __forceinline__ float2 scales(const W& w, int sub) {
        if constexpr (symmetric) {
            const float d = half_bits_to_f32(__ldg(&w.d[sub]));
            return make_float2(d, 8.0f * d);
        } else {
            const float2 base = __half22float2(*reinterpret_cast<const half2*>(&w.d));
            const unsigned factor = unpack_q4_ka_scales(w, sub);
            return make_float2(base.x * (factor & 63), base.y * (factor >> 6));
        }
    }
};

template <typename W>
    requires TileQ4_144<W>
__device__ __forceinline__ float repacked_k_value(const W& w, int i) {
    using Tile = TileQ4Trait<W>;
    const int sub = i / 32;
    const int q = (reinterpret_cast<const uint8_t*>(Tile::nibbles(w, sub))[i % 16] >> ((i / 16 % 2) * 4)) & 15;
    const float2 sc = Tile::scales(w, sub);
    if constexpr (Tile::symmetric) return sc.x * (q - 8);
    else return sc.x * q - sc.y;
}

__device__ __forceinline__ float repacked_k_value(const BlockQ6_A& b, int i) {
    const int sub = i / 32;
    const int half = i / 16 % 2;
    const int lo = (b.ql[sub][i % 16] >> (half * 4)) & 15;
    const int hi = (b.qh[sub / 2][i % 16] >> (sub % 2 * 4 + half * 2)) & 3;
    return half_bits_to_f32(b.d) * b.scale[i / 16] * ((lo | (hi << 4)) - 32);
}

// Weight kind enum for unified WMMA prefill kernel:
// 0=F16, 1=BF16, 2=Q8_0, 3=Q4_0, 4=Q4_1, 5=Q4_K, 6=Q6_K, 7=Q5_K, 8=Q4_KA, 9=Q6_A, 10=Q2_K
template <int WK>
__device__ __forceinline__ float dequant_weight_elem(const void* w, int n, int k0, int c, int K) {
    if constexpr (WK == 0) {
        return __half2float(__ldg(reinterpret_cast<const half*>(w) + static_cast<int64_t>(n) * K + k0 + c));
    } else if constexpr (WK == 1) {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(w) + static_cast<int64_t>(n) * K + k0 + c));
    } else if constexpr (WK == 2) {
        int nb = K >> 5;
        const BlockQ8_0& blk = reinterpret_cast<const BlockQ8_0*>(w)[static_cast<int64_t>(n) * nb + (k0 >> 5)];
        return half_bits_to_f32(__ldg(&blk.d)) * static_cast<float>(__ldg(&blk.qs[c]));
    } else if constexpr (WK == 3) {
        int nb = K >> 5;
        const BlockQ4_0& blk = reinterpret_cast<const BlockQ4_0*>(w)[static_cast<int64_t>(n) * nb + (k0 >> 5)];
        uint8_t byte = __ldg(&blk.qs[c & 15]);
        int q = (c < 16) ? (static_cast<int>(byte & 0x0Fu) - 8) : (static_cast<int>(byte >> 4) - 8);
        return half_bits_to_f32(__ldg(&blk.d)) * static_cast<float>(q);
    } else if constexpr (WK == 4) {
        int nb = K >> 5;
        const BlockQ4_1& blk = reinterpret_cast<const BlockQ4_1*>(w)[static_cast<int64_t>(n) * nb + (k0 >> 5)];
        uint8_t byte = __ldg(&blk.qs[c & 15]);
        int q = (c < 16) ? static_cast<int>(byte & 0x0Fu) : static_cast<int>(byte >> 4);
        return half_bits_to_f32(__ldg(&blk.d)) * static_cast<float>(q) + half_bits_to_f32(__ldg(&blk.m));
    } else if constexpr (WK == 5 || WK == 7) {
        using W = std::conditional_t<WK == 5, BlockQ4_K, BlockQ5_K>;
        int nb = K >> 8;
        const W& blk = reinterpret_cast<const W*>(w)[static_cast<int64_t>(n) * nb + (k0 >> 8)];
        int sub = k0 & 255;
        int grp = sub >> 6;
        int hi = (sub >> 5) & 1;
        int j = grp * 2 + hi;
        uint8_t sc = (j < 4) ? (blk.scales[j] & 63u) : static_cast<uint8_t>((blk.scales[j + 4] & 0xFu) | ((blk.scales[j - 4] >> 6) << 4));
        uint8_t mn = (j < 4) ? (blk.scales[j + 4] & 63u) : static_cast<uint8_t>((blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4));
        uint8_t qb = __ldg(&blk.qs[grp * 32 + c]);
        int q = hi ? (qb >> 4) : (qb & 0xFu);
        if constexpr (WK == 7) q |= ((__ldg(&blk.qh[c]) >> j) & 1) << 4;
        return half_bits_to_f32(__ldg(&blk.d)) * static_cast<float>(sc) * static_cast<float>(q)
             - half_bits_to_f32(__ldg(&blk.dmin)) * static_cast<float>(mn);
    } else if constexpr (WK == 8 || WK == 9) {
        using W = std::conditional_t<WK == 8, BlockQ4_KA, BlockQ6_A>;
        const int64_t block = static_cast<int64_t>(n) * (K / 256) + k0 / 256;
        return repacked_k_value(static_cast<const W*>(w)[block], (k0 + c) % 256);
    } else if constexpr (WK == 10) {
        const auto& b = reinterpret_cast<const BlockQ2_K*>(w)[static_cast<int64_t>(n) * (K / 256) + k0 / 256];
        const int i = (k0 + c) % 256;
        const int sm = __ldg(&b.scales[i / 16]);
        const int q = (__ldg(&b.qs[(i / 128) * 32 + i % 32]) >> (((i / 32) % 4) * 2)) & 3;
        return (half_bits_to_f32(__ldg(&b.d)) * (sm & 15)) * q - half_bits_to_f32(__ldg(&b.dmin)) * (sm >> 4);
    } else {
        int nb = K >> 8;
        const BlockQ6_K& blk = reinterpret_cast<const BlockQ6_K*>(w)[static_cast<int64_t>(n) * nb + (k0 >> 8)];
        int sub = k0 & 255;
        int half_idx = sub >> 7;
        int q_part = (sub >> 5) & 3;
        const uint8_t* ql = blk.ql + half_idx * 64 + ((q_part & 1) ? 32 : 0);
        const uint8_t* qh = blk.qh + half_idx * 32;
        const int8_t* sc = blk.scales + half_idx * 8;
        uint8_t qlv = __ldg(&ql[c]);
        uint8_t qhv = __ldg(&qh[c]);
        int lo4 = (q_part >= 2) ? (qlv >> 4) : (qlv & 0xFu);
        int hi2 = (qhv >> (q_part * 2)) & 3u;
        int q = (lo4 | (hi2 << 4)) - 32;
        int scv = static_cast<int>(__ldg(&sc[(c >> 4) + q_part * 2]));
        return half_bits_to_f32(__ldg(&blk.d)) * static_cast<float>(scv) * static_cast<float>(q);
    }
}

constexpr unsigned kNibbleMask = 0x0f0f0f0fu;

template <class W>
__device__ __forceinline__ float affine_k_lane_dot(const float* x, const W* weights,
                                                   int row, int cols, int lane) {
    const int blocks = cols / 256;
    const auto* w = weights + static_cast<int64_t>(row) * blocks;
    float total = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        const auto& b = w[block];
        const float d = half_bits_to_f32(__ldg(&b.d));
        const float m = half_bits_to_f32(__ldg(&b.dmin));
        uint8_t high = 0;
        if constexpr (std::is_same_v<W, BlockQ5_K>) high = __ldg(&b.qh[lane]);
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned q = __ldg(&b.qs[pair * 32 + lane]);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int sub = 2 * pair + half;
                const unsigned factor = unpack_k_scale_min(b.scales, sub);
                const unsigned quant = ((q >> (half * 4)) & 15u) | (((high >> sub) & 1u) << 4);
                const float value = d * (factor & 255u) * quant - m * (factor >> 8);
                total += __ldg(x + block * 256 + sub * 32 + lane) * value;
            }
        }
    }
    return total;
}

__device__ __forceinline__ float q6_k_lane_dot(const float* x, const BlockQ6_K* weights,
                                              int row, int cols, int lane) {
    const int blocks = cols / 256;
    const auto* w = weights + static_cast<int64_t>(row) * blocks;
    float total = 0.f;
    for (int block = 0; block < blocks; ++block) {
        const auto& b = w[block];
        const float d = half_bits_to_f32(__ldg(&b.d));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto lo0 = __ldg(&b.ql[half * 64 + lane]);
            const auto lo1 = __ldg(&b.ql[half * 64 + lane + 32]);
            const auto hi = __ldg(&b.qh[half * 32 + lane]);
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int lo = ((sub % 2 ? lo1 : lo0) >> (sub / 2 * 4)) & 15;
                const int quant = (lo | (((hi >> (2 * sub)) & 3) << 4)) - 32;
                const float scale = d * __ldg(&b.scales[half * 8 + sub * 2 + lane / 16]);
                total += __ldg(x + block * 256 + half * 128 + sub * 32 + lane) * (scale * quant);
            }
        }
    }
    return total;
}

__device__ __forceinline__ int dot_q8_words(uint4 w, uint4 x) {
    int dot = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), 0);
    dot = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), dot);
    dot = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), dot);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), dot);
}

__device__ __forceinline__ unsigned unpack_q4_words(unsigned v, int shift) {
    return (v >> shift) & kNibbleMask;
}

__device__ __forceinline__ uint4 unpack_q4_words(uint4 v, int shift) {
    return make_uint4(unpack_q4_words(v.x, shift), unpack_q4_words(v.y, shift),
                      unpack_q4_words(v.z, shift), unpack_q4_words(v.w, shift));
}

__device__ __forceinline__ uint4 load_q6_words(const uint8_t* p) {
    // The 210-byte block stride can leave words two bytes off alignment.
    auto address = reinterpret_cast<uintptr_t>(p);
    auto* aligned = reinterpret_cast<const unsigned*>(address & ~uintptr_t{3});
    unsigned shift = static_cast<unsigned>(address & 2) * 8;
    unsigned a = __ldg(aligned);
    unsigned b = __ldg(aligned + 1);
    unsigned c = __ldg(aligned + 2);
    unsigned d = __ldg(aligned + 3);
    unsigned e = __ldg(aligned + 4);
    return make_uint4(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift),
                      __funnelshift_r(c, d, shift), __funnelshift_r(d, e, shift));
}

__device__ __forceinline__ uint4 unpack_q6_words(const uint8_t* ql, const uint8_t* qh, int part) {
    uint4 lo = unpack_q4_words(load_q6_words(ql), (part >> 1) * 4);
    uint4 hi = load_q6_words(qh);
    int shift = part * 2;
    constexpr unsigned mask = 0x03030303u;
    return make_uint4(lo.x | (((hi.x >> shift) & mask) << 4),
                      lo.y | (((hi.y >> shift) & mask) << 4),
                      lo.z | (((hi.z >> shift) & mask) << 4),
                      lo.w | (((hi.w >> shift) & mask) << 4));
}

__device__ __forceinline__ unsigned unpack_q6_a(unsigned low, unsigned high, int half, int parity) {
    const unsigned lo = (low >> (half * 4)) & kNibbleMask;
    const unsigned hi = (high >> (parity * 4 + half * 2)) & 0x03030303u;
    return lo | (hi << 4);
}

__device__ __forceinline__ uint4 unpack_q6_a(uint4 low, uint4 high, int half, int parity) {
    return make_uint4(unpack_q6_a(low.x, high.x, half, parity), unpack_q6_a(low.y, high.y, half, parity),
                      unpack_q6_a(low.z, high.z, half, parity), unpack_q6_a(low.w, high.w, half, parity));
}

__device__ __forceinline__ unsigned unpack_q5_ka(unsigned low, unsigned high, int sub, int half) {
    return unpack_q4_words(low, half * 4) | (((high >> ((sub % 4) + half * 4)) & 0x01010101u) << 4);
}

template <typename W>
__device__ __forceinline__ float dot_q8_1(const W& w, int sub, uint4 lo, uint4 hi, float4 x) {
    if constexpr (TileQ4_144<W>) {
        using Tile = TileQ4Trait<W>;
        const uint4 qs = Tile::load_nibbles(w, sub);
        const int dot = dot_q8_words(unpack_q4_words(qs, 0), lo) + dot_q8_words(unpack_q4_words(qs, 4), hi);
        const float2 scales = Tile::scales(w, sub);
        if constexpr (Tile::symmetric) return scales.x * (x.x * dot - 8.0f * x.w);
        else return scales.x * x.x * dot - scales.y * x.w;
    } else if constexpr (std::is_same_v<W, BlockQ8_A>) {
        const auto* qs = reinterpret_cast<const uint4*>(&w.qs[8 * sub]);
        int dot = dot_q8_words(__ldg(qs), lo) + dot_q8_words(__ldg(qs + 1), hi);
        return half_bits_to_f32(__ldg(&w.d[sub])) * x.x * dot;
    } else if constexpr (std::is_same_v<W, BlockQ6_A>) {
        const uint4 low = __ldg(reinterpret_cast<const uint4*>(w.ql[sub]));
        const uint4 high = __ldg(reinterpret_cast<const uint4*>(w.qh[sub / 2]));
        int dot_lo = dot_q8_words(unpack_q6_a(low, high, 0, sub % 2), lo);
        int dot_hi = dot_q8_words(unpack_q6_a(low, high, 1, sub % 2), hi);
        return half_bits_to_f32(w.d) *
               (w.scale[2 * sub] * (x.x * dot_lo - 32.0f * x.y) +
                w.scale[2 * sub + 1] * (x.x * dot_hi - 32.0f * x.z));
    } else if constexpr (std::is_same_v<W, BlockQ6_K>) {
        int part = sub & 3;
        const uint8_t* ql = w.ql + (sub >> 2) * 64 + (part & 1) * 32;
        const uint8_t* qh = w.qh + (sub >> 2) * 32;
        int dot_lo = dot_q8_words(unpack_q6_words(ql, qh, part), lo);
        int dot_hi = dot_q8_words(unpack_q6_words(ql + 16, qh + 16, part), hi);
        return half_bits_to_f32(__ldg(&w.d)) *
               (__ldg(&w.scales[2 * sub]) * (x.x * dot_lo - 32.0f * x.y) +
                __ldg(&w.scales[2 * sub + 1]) * (x.x * dot_hi - 32.0f * x.z));
    } else {
        const auto* qs = reinterpret_cast<const uint4*>(w.qs + (sub >> 1) * 32);
        uint4 q_lo = unpack_q4_words(__ldg(qs), (sub & 1) * 4);
        uint4 q_hi = unpack_q4_words(__ldg(qs + 1), (sub & 1) * 4);
        if constexpr (std::is_same_v<W, BlockQ5_K>) {
            uint4 h_lo = __ldg(reinterpret_cast<const uint4*>(w.qh));
            uint4 h_hi = __ldg(reinterpret_cast<const uint4*>(w.qh) + 1);
            constexpr unsigned mask = 0x01010101u;
            q_lo.x |= ((h_lo.x >> sub) & mask) << 4;
            q_lo.y |= ((h_lo.y >> sub) & mask) << 4;
            q_lo.z |= ((h_lo.z >> sub) & mask) << 4;
            q_lo.w |= ((h_lo.w >> sub) & mask) << 4;
            q_hi.x |= ((h_hi.x >> sub) & mask) << 4;
            q_hi.y |= ((h_hi.y >> sub) & mask) << 4;
            q_hi.z |= ((h_hi.z >> sub) & mask) << 4;
            q_hi.w |= ((h_hi.w >> sub) & mask) << 4;
        }
        int dot = dot_q8_words(q_lo, lo) + dot_q8_words(q_hi, hi);
        int sc, mn;
        if (sub < 4) {
            sc = w.scales[sub] & 63;
            mn = w.scales[sub + 4] & 63;
        } else {
            sc = (w.scales[sub + 4] & 15) | ((w.scales[sub - 4] >> 6) << 4);
            mn = (w.scales[sub + 4] >> 4) | ((w.scales[sub] >> 6) << 4);
        }
        return half_bits_to_f32(w.d) * sc * x.x * dot - half_bits_to_f32(w.dmin) * mn * x.w;
    }
}


template <class WC, bool D4 = false>
struct MmqCodecBlock {
    using Codec = WC;
    static constexpr bool packed_d4 = D4;
    uint8_t packed[WC::kBlockBytes];
};

template <int Rows, int Segments>
struct MmqQuants {
    // An odd 16-byte stride sends the eight ldmatrix rows to distinct bank groups.
    alignas(16) unsigned qs[Rows][(Segments + 1) * 4];

    __device__ __forceinline__ unsigned* segment(int row, int index) {
        return qs[row] + 4 * index;
    }

    __device__ __forceinline__ const unsigned* segment(int row, int index) const {
        return qs[row] + 4 * index;
    }
};

template <int Rows, int BK, bool Affine>
struct MmqActivationTile : MmqQuants<Rows, 2 * BK> {
    float scale[BK][Rows];
    float sum[Affine ? BK : 1][Affine ? Rows : 1];
};

template <int Rows, int BK>
struct MmqZeroPointActivationTile : MmqActivationTile<Rows, BK, false> {
    int correction[BK][Rows];
};

template <int Rows, int BK, int Segments, bool ExtraScale>
struct MmqWeightTile : MmqQuants<Rows, BK * Segments> {
    alignas(16) float scale[BK][Rows * (ExtraScale ? 2 : 1)];

    __device__ __forceinline__ void set_scale(int slot, int row, float primary, float extra = 0.0f) {
        const int column = ExtraScale ? row + (row & ~1) : row;
        scale[slot][column] = primary;
        if constexpr (ExtraScale) scale[slot][column + 2] = extra;
    }

    __device__ __forceinline__ float4 scale_pair(int slot, int row) const {
        if constexpr (ExtraScale) return *reinterpret_cast<const float4*>(&scale[slot][2 * row]);
        const auto pair = *reinterpret_cast<const float2*>(&scale[slot][row]);
        return make_float4(pair.x, pair.y, 0.0f, 0.0f);
    }
};

template <int Rows, int BK>
struct MmqSplitAffineActivationTile : MmqActivationTile<Rows, BK, true> {
    float sum_hi[BK][Rows];
};

template <int Rows, int BK>
struct MmqSplitAffineOffsets {
    alignas(16) float offset[BK][2 * Rows];

    __device__ __forceinline__ void set_offset(int slot, int row, float lo, float hi) {
        const int column = row + (row & ~1);
        offset[slot][column] = lo;
        offset[slot][column + 2] = hi;
    }

    __device__ __forceinline__ float4 offset_pair(int slot, int row) const {
        return *reinterpret_cast<const float4*>(&offset[slot][2 * row]);
    }
};

template <int Rows, int BK, int Segments>
struct MmqSplitAffineWeightTile : MmqWeightTile<Rows, BK, Segments, true>, MmqSplitAffineOffsets<Rows, BK> {};

template <int Rows, int BK>
struct MmqQ2WeightTile : MmqQuants<Rows, 2 * BK>, MmqSplitAffineOffsets<Rows, BK> {
    // A K128 stage does not cross a Q2_K block. The K16 scales are
    // already folded into the expanded bytes, leaving one base per row.
    alignas(8) float base[Rows];

    __device__ __forceinline__ float4 scale_pair(int, int row) const {
        const auto pair = *reinterpret_cast<const float2*>(base + row);
        return make_float4(pair.x, pair.y, 0.f, 0.f);
    }
};

template <int Rows, int BK>
struct MmqQ6WeightTile : MmqQuants<Rows, 2 * BK> {
    // A pair of neighboring output columns shares one 32-bit bank word.
    // Interleave slots so staging adjacent K32 groups also uses distinct words.
    alignas(4) uint16_t subgroup[Rows / 2][BK][2];
    alignas(4) uint16_t base[Rows];

    __device__ __forceinline__ void set_subgroups(int slot, int row, uint16_t packed) {
        subgroup[row / 2][slot][row % 2] = packed;
    }

    __device__ __forceinline__ unsigned subgroup_pair(int slot, int row) const {
        return *reinterpret_cast<const unsigned*>(subgroup[row / 2][slot]);
    }

    __device__ __forceinline__ float2 base_pair(int row) const {
        return __half22float2(*reinterpret_cast<const half2*>(base + row));
    }
};

template <int Bytes, bool ZeroFill = false>
__device__ __forceinline__ void mmq_copy_async(void* dst, const void* src, bool valid = true) {
    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (ZeroFill) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                     :: "r"(smem), "l"(src), "n"(Bytes), "r"(valid ? Bytes : 0) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;"
                     :: "r"(smem), "l"(src), "n"(Bytes) : "memory");
    }
}

__device__ __forceinline__ unsigned mmq_signed_q4(unsigned q) {
    return ((q & kNibbleMask) + 0x78787878u) ^ 0x80808080u;
}

__device__ __forceinline__ unsigned mmq_signed_q6(unsigned q) {
    return (q + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint4 mmq_load_a(const unsigned* ptr) {
    uint4 r;
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(shared));
    return r;
}

__device__ __forceinline__ uint2 mmq_load_b(const unsigned* ptr) {
    uint2 r;
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r.x), "=r"(r.y) : "r"(shared));
    return r;
}

__device__ __forceinline__ unsigned mmq_load_packed_q4(const unsigned* ptr) {
    unsigned q;
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(q) : "r"(shared));
    return q;
}

template <class W, bool Gated = false, bool ExpandQ4 = false>
struct WeightTileCodec {
    static_assert(!ExpandQ4 || (std::is_same_v<W, BlockQ4_KA> && !Gated));
    static constexpr bool universal = requires { typename W::Codec; };
    static constexpr DType iq_format = [] {
        if constexpr (universal) return iq_basis::format_of<typename W::Codec>;
        return DType::F32;
    }();
    static constexpr bool folded_q3 = [] {
        if constexpr (universal) return std::is_same_v<typename W::Codec, WeightCodec<DType::Q3_K>>;
        return false;
    }();
    static constexpr bool folded_q2 = [] {
        if constexpr (universal) return std::is_same_v<typename W::Codec, IntegerWeightBasis<DType::Q2_K>>;
        return false;
    }();
    static constexpr bool q4_32 = std::is_same_v<W, BlockQ4_0> || std::is_same_v<W, BlockQ4_1>;
    static constexpr bool q6_k = std::is_same_v<W, BlockQ6_K>;
    static constexpr bool q6_a = std::is_same_v<W, BlockQ6_A>;
    static constexpr bool compact_q6 = !Gated && (q6_a || q6_k);
    static constexpr bool q4_k = std::is_same_v<W, BlockQ4_K>;
    static constexpr bool q5_k = std::is_same_v<W, BlockQ5_K>;
    static constexpr bool q5_ka = std::is_same_v<W, BlockQ5_KA>;
    static constexpr bool q5 = q5_k || q5_ka;
    static constexpr bool affine = [] {
        if constexpr (universal) return W::Codec::kAffine;
        else return q4_k || q5 || std::is_same_v<W, BlockQ4_KA> || std::is_same_v<W, BlockQ4_1>;
    }();
    static constexpr bool split_scale = [] {
        if constexpr (universal) return W::Codec::kMmqScaleSize == 16 && !folded_q3;
        else return q6_k || q6_a;
    }();
    static constexpr int block_size = [] {
        if constexpr (universal) return W::Codec::kBlockSize;
        else if constexpr (q4_32 || std::is_same_v<W, BlockQ8_0>) return 32;
        else return 256;
    }();
    static constexpr bool packed_nibbles = !ExpandQ4 && (TileQ4_144<W> || q4_32);
    static constexpr int segments = packed_nibbles || q4_k ? 1 : 2;
    static constexpr bool expanded = segments == 2;
    static constexpr bool packed_d4 = [] {
        if constexpr (universal) return W::packed_d4;
        else return false;
    }();
    static constexpr bool fp16_activation_scale = [] {
        if constexpr (universal) return W::Codec::kFp16ActivationScale;
        else return false;
    }();

    static constexpr bool split_affine = split_scale && affine;

    template <int Rows, int BK>
    using Tile = std::conditional_t<compact_q6, MmqQ6WeightTile<Rows, BK>,
                 std::conditional_t<folded_q2, MmqQ2WeightTile<Rows, BK>,
                 std::conditional_t<split_affine, MmqSplitAffineWeightTile<Rows, BK, segments>,
                                    MmqWeightTile<Rows, BK, segments, affine || split_scale>>>>;

    template <int Rows, int BK>
    using ActivationTile = std::conditional_t<folded_q3, MmqZeroPointActivationTile<Rows, BK>,
                           std::conditional_t<split_affine, MmqSplitAffineActivationTile<Rows, BK>,
                                              MmqActivationTile<Rows, BK, affine>>>;

    template <int Rows, int BK>
    __device__ __forceinline__ static void stage_q6_a(Tile<Rows, BK>& tile, const W& src, int row,
                                                      int slot, int sub, uint4 high) {
        const auto low = __ldg(reinterpret_cast<const uint4*>(src.ql[sub]));
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint4 q = unpack_q6_a(low, high, half, sub % 2);
            *reinterpret_cast<uint4*>(tile.segment(row, slot * 2 + half)) =
                make_uint4(mmq_signed_q6(q.x), mmq_signed_q6(q.y),
                           mmq_signed_q6(q.z), mmq_signed_q6(q.w));
        }
    }

    template <int Rows, int BK>
    __device__ __forceinline__ static void stage(Tile<Rows, BK>& tile, const W& src, int row, int slot, int sub) {
        auto* dst = tile.segment(row, slot * segments);
        if constexpr (TileQ4_144<W>) {
            using Q4 = TileQ4Trait<W>;
            if constexpr (ExpandQ4) {
                const auto packed = Q4::load_nibbles(src, sub);
                *reinterpret_cast<uint4*>(dst) = unpack_q4_words(packed, 0);
                *reinterpret_cast<uint4*>(tile.segment(row, slot * 2 + 1)) = unpack_q4_words(packed, 4);
            } else {
                mmq_copy_async<16>(dst, Q4::nibbles(src, sub));
            }
            const float2 scales = Q4::scales(src, sub);
            tile.set_scale(slot, row, scales.x, -scales.y);
        } else if constexpr (q4_k) {
            mmq_copy_async<16>(dst, reinterpret_cast<const uint4*>(src.qs) + sub);
            const auto base = __half22float2(*reinterpret_cast<const half2*>(&src.d));
            const unsigned factors = unpack_k_scale_min(src.scales, sub);
            tile.set_scale(slot, row, base.x * (factors & 255), -base.y * (factors >> 8));
        } else if constexpr (q6_a) {
            const auto high = __ldg(reinterpret_cast<const uint4*>(src.qh[sub / 2]));
            stage_q6_a<Rows, BK>(tile, src, row, slot, sub, high);
            const float d = half_bits_to_f32(src.d);
            tile.set_scale(slot, row, d * src.scale[2 * sub], d * src.scale[2 * sub + 1]);
        } else if constexpr (std::is_same_v<W, BlockQ8_A>) {
            const auto* ptr = reinterpret_cast<const uint4*>(src.qs) + 2 * sub;
            mmq_copy_async<16>(dst, ptr);
            mmq_copy_async<16>(tile.segment(row, slot * 2 + 1), ptr + 1);
            tile.set_scale(slot, row, half_bits_to_f32(__ldg(src.d + sub)));
        } else {
            const auto* bytes = reinterpret_cast<const uint8_t*>(src.qs);
            const auto alignment = reinterpret_cast<uintptr_t>(bytes) & 3u;
            #pragma unroll
            for (int part = 0; part < segments; ++part) {
                auto* segment = tile.segment(row, slot * segments + part);
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const auto* p = bytes + part * 16 + word * 4;
                    if constexpr (std::is_same_v<W, BlockQ4_1>) {
                        if (alignment == 0) {
                            segment[word] = __ldg(reinterpret_cast<const unsigned*>(p));
                            continue;
                        }
                        if (alignment == 2) {
                            const auto* h = reinterpret_cast<const uint16_t*>(p);
                            segment[word] = __ldg(h) | (static_cast<unsigned>(__ldg(h + 1)) << 16);
                            continue;
                        }
                    }
                    segment[word] = codec_detail::le32(p);
                }
            }
            float offset = 0.0f;
            if constexpr (affine) offset = half_bits_to_f32(src.m);
            tile.set_scale(slot, row, half_bits_to_f32(src.d), offset);
        }
    }

    template <int Rows, int BK>
    __device__ __forceinline__ static void stage_q5(Tile<Rows, BK>& tile, const W& src, int row, int sub, int word) {
        // Each word of the high plane serves every K32 group in the packed block.
        const auto high = __ldg(reinterpret_cast<const unsigned*>(src.qh) + word);
        #pragma unroll
        for (int slot = 0; slot < BK; slot += 2) {
            const auto low = __ldg(reinterpret_cast<const unsigned*>(src.qs) + (sub + slot) * 4 + word);
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                const auto hi = ((high >> (sub + slot + parity)) & 0x01010101u) << 4;
                tile.segment(row, 2 * (slot + parity) + word / 4)[word % 4] =
                    unpack_q4_words(low, parity * 4) | hi;
            }
        }
        if (word < BK) {
            const auto base = __half22float2(*reinterpret_cast<const half2*>(&src.d));
            const unsigned factors = unpack_k_scale_min(src.scales, sub + word);
            tile.set_scale(word, row, base.x * (factors & 255), -base.y * (factors >> 8));
        }
    }

    template <int Rows, int BK>
    __device__ __forceinline__ static void stage_q5_ka(Tile<Rows, BK>& tile, const W& src, int row, int sub, int word) {
        static_assert(BK % 4 == 0);
        #pragma unroll
        for (int slot_base = 0; slot_base < BK; slot_base += 4) {
            const unsigned high = __ldg(reinterpret_cast<const unsigned*>(src.qh[(sub + slot_base) / 4]) + word);
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const int slot = slot_base + part;
                const unsigned low = __ldg(reinterpret_cast<const unsigned*>(src.ql[sub + slot]) + word);
                tile.segment(row, slot * 2)[word] = unpack_q5_ka(low, high, part, 0);
                tile.segment(row, slot * 2 + 1)[word] = unpack_q5_ka(low, high, part, 1);
            }
            const auto base = __half22float2(*reinterpret_cast<const half2*>(&src.d));
            const unsigned factors = unpack_repacked_k_scales(src.scales, sub + slot_base + word);
            tile.set_scale(slot_base + word, row, base.x * (factors & 63u), -base.y * (factors >> 6));
        }
    }

    template <int Rows, int BK>
    __device__ __forceinline__ static uint2 fragment(const Tile<Rows, BK>& tile, int row, int slot, int lane) {
        const int half = (lane / 8) % 2;
        if constexpr (packed_nibbles) {
            return unpack_nibbles(mmq_load_packed_q4(tile.segment(row, slot)));
        } else if constexpr (q4_k) {
            const uint2 low = mmq_load_b(tile.segment(row, (slot & ~1) + half));
            const int shift = (slot & 1) * 4;
            return make_uint2(unpack_q4_words(low.x, shift), unpack_q4_words(low.y, shift));
        } else {
            return mmq_load_b(tile.segment(row, slot * 2 + half));
        }
    }

    __device__ __forceinline__ static uint2 unpack_nibbles(unsigned packed) {
        if constexpr (affine) return make_uint2(unpack_q4_words(packed, 0), unpack_q4_words(packed, 4));
        else return make_uint2(mmq_signed_q4(packed), mmq_signed_q4(packed >> 4));
    }
};

__device__ __forceinline__ unsigned load_raw_q6_word(const uint8_t* p) {
    // Consecutive 210-byte blocks alternate between 32-bit and 16-bit alignment.
    const auto* halves = reinterpret_cast<const uint16_t*>(p);
    return __ldg(halves) | (static_cast<unsigned>(__ldg(halves + 1)) << 16);
}

template <bool Gated>
__device__ __forceinline__ int64_t mmq_weight_row(int row, int n0, int N) {
    if constexpr (Gated) {
        // Consecutive 32-column gate/up fragments share a warp.
        const int column = row / 64 * 32 + row % 32;
        const int64_t half = (row & 32) ? N : 0;
        return half + n0 + min(column, N - 1 - n0);
    }
    return n0 + min(row, N - 1 - n0);
}

template <int BN, int BK, int Threads, bool Gated>
__device__ __forceinline__ void load_raw_q6_tile(const BlockQ6_K* w,
    typename WeightTileCodec<BlockQ6_K, Gated>::template Tile<BN, BK>& ws, int n0, int N, int K, int kb) {
    static_assert(BK == 4 || BK == 8);
    constexpr int groups = BK / 4;
    // Each word supplies four K32 groups of a 128-value half-block.
    const int lane = threadIdx.x % 8;
    const int half = lane / 4;
    const int word = lane % 4;
    const int group = (threadIdx.x / 8) % groups;
    const int sub = (kb + group * 4) % 8;
    const int stride = K / 256;
    constexpr int rows_per_pass = Threads / (8 * groups);
    for (int n = threadIdx.x / (8 * groups); n < BN; n += rows_per_pass) {
        const auto* src = w + mmq_weight_row<Gated>(n, n0, N) * stride + kb / 8;
        const auto* low = src->ql + sub / 4 * 64 + lane * 4;
        const auto* high = src->qh + sub / 4 * 32 + lane * 4;
        const unsigned ql0 = load_raw_q6_word(low);
        const unsigned ql1 = load_raw_q6_word(low + 32);
        const unsigned qh = load_raw_q6_word(high);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned lo = ((q % 2 ? ql1 : ql0) >> (q / 2 * 4)) & kNibbleMask;
            const unsigned hi = ((qh >> (q * 2)) & 0x03030303u) << 4;
            ws.segment(n, 2 * (group * 4 + q) + half)[word] = mmq_signed_q6(lo | hi);
        }
        if constexpr (Gated) {
            const float d = half_bits_to_f32(__ldg(&src->d));
            const float scale = d * __ldg(src->scales + 2 * (sub + word) + half);
            ws.scale[group * 4 + word][n + (n & ~1) + half * 2] = scale;
        } else {
            if (half == 0) {
                ws.set_subgroups(group * 4 + word, n,
                                 __ldg(reinterpret_cast<const uint16_t*>(src->scales) + sub + word));
            }
            if (lane == 0 && group == 0) ws.base[n] = __ldg(&src->d);
        }
    }
}

__device__ __forceinline__ int q3_mm_tile_scale(const uint8_t* block, int group) {
    const unsigned lo = (block[96 + group % 8] >> (4 * (group / 8))) & 15u;
    const unsigned hi = (block[104 + group % 4] >> (2 * (group / 4))) & 3u;
    return static_cast<int>(lo | (hi << 4)) - 32;
}

template <class W, int BN, int Threads>
__device__ __forceinline__ void load_subbyte_k_tile(const W* w,
    typename WeightTileCodec<W>::template Tile<BN, 4>& ws, int n0, int N, int K, int kb) {
    using Codec = typename W::Codec;
    constexpr bool q3 = std::is_same_v<Codec, WeightCodec<DType::Q3_K>>;
    constexpr int low_offset = q3 ? 32 : 16;
    const int word = threadIdx.x % 8;
    const int sub_base = kb % 8;
    for (int row = threadIdx.x / 8; row < BN; row += Threads / 8) {
        const auto* src = w[mmq_weight_row<false>(row, n0, N) * (K / 256) + kb / 8].packed;
        const unsigned lo = codec_detail::le32(src + low_offset + (sub_base / 4) * 32 + word * 4);
        unsigned hi = 0;
        if constexpr (q3) hi = codec_detail::le32(src + word * 4) >> sub_base;
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            unsigned q = (lo >> (2 * slot)) & 0x03030303u;
            if constexpr (q3) {
                q |= ((hi >> slot) & 0x01010101u) << 2;
                const int scale = q3_mm_tile_scale(src, 2 * (sub_base + slot) + word / 4);
                const unsigned magnitude = abs(scale);
                const unsigned product = q * magnitude;
                // (q - 4) * scale lies in [-124, 128]. Add 127 to fit
                // u8; each byte result stays in [3, 255] without carry.
                const unsigned bias = static_cast<unsigned>(127 - 4 * scale) * 0x01010101u;
                q = scale < 0 ? bias - product : bias + product;
            } else {
                // A 2-bit quant times its 4-bit scale still fits in a signed byte.
                // The packed multiply cannot carry into the neighboring bytes.
                q *= src[2 * (sub_base + slot) + word / 4] & 15u;
            }
            ws.segment(row, slot * 2 + word / 4)[word % 4] = q;
        }
        if (word < 4) {
            if constexpr (q3) {
                ws.set_scale(word, row, codec_detail::half(src + 108));
            } else {
                const auto l = Codec::group_params(src, (sub_base + word) * 32);
                const auto h = Codec::group_params(src, (sub_base + word) * 32 + 16);
                if (word == 0) ws.base[row] = codec_detail::half(src + 80);
                ws.set_offset(word, row, l.offset, h.offset);
            }
        }
    }
}

template <DType Type, class W, int BN, int BK, int Threads>
__device__ __forceinline__ void load_iq_codec_tile(const W* w, typename WeightTileCodec<W>::template Tile<BN, BK>& ws,
                                                  int n0, int N, int K, int kb) {
    using Codec = typename W::Codec;
    constexpr int subs = Codec::kBlockSize / 32;
    static_assert(subs % BK == 0 && Codec::kBlockBytes % 2 == 0 && Threads % 32 == 0);
    const bool even = reinterpret_cast<uintptr_t>(w) % 2 == 0;
    const int pair = threadIdx.x % 4;
    const int row = threadIdx.x / 4;
    // Each 128-byte store wavefront covers four even or four odd rows.
    // Both 16-byte segments of those rows hit distinct bank groups.
    const int first = (row & ~7) + 2 * (row % 4) + (row / 4) % 2;
    for (int n = first; n < BN; n += Threads / 4) {
        const auto* src = w[int64_t{n0 + min(n, N - 1 - n0)} * (K / Codec::kBlockSize) + kb / subs].packed;
        const float d = pair == 0 ? codec_detail::half_bits(iq_basis::load_u16<0>(src, even)) : 0.0f;
        #pragma unroll
        for (int slot = 0; slot < BK; ++slot) {
            const int sub = kb % subs + slot;
            const unsigned aux = iq_basis::load_aux<Type, 0>(src, sub, even);
            *reinterpret_cast<uint2*>(ws.segment(n, slot * 2 + pair / 2) + (pair % 2) * 2) =
                iq_basis::decode_pair<Type, 0>(src, sub, pair, even, aux);
            if (pair == 0) {
                const unsigned bits = iq_basis::has_aux<Type> ? aux >> 28 : iq_basis::scale_bits<Type>(src, sub);
                const float lo = iq_basis::scale<Type>(d, bits);
                if constexpr (Codec::kMmqScaleSize == 16)
                    ws.set_scale(slot, n, lo, iq_basis::scale<Type>(d, bits >> 4));
                else ws.set_scale(slot, n, lo);
            }
        }
    }
}

__device__ __forceinline__ unsigned iq4_lookup_word(unsigned indices) {
    // Four byte indices are packed into the PRMT selector. Its high bit
    // controls sign replication, so the two banks are selected separately.
    const unsigned selector = (indices & 0x0fu) | ((indices >> 4) & 0x00f0u) |
                              ((indices >> 8) & 0x0f00u) | ((indices >> 12) & 0xf000u);
    const unsigned first = __byte_perm(0xbfad9881u, 0xf6eaddcfu, selector & 0x7777u);
    const unsigned second = __byte_perm(0x26190d01u, 0x71594535u, selector & 0x7777u);
    const unsigned mask = ((indices >> 3) & 0x01010101u) * 255u;
    return (first & ~mask) | (second & mask);
}

template <DType Format, class W, int BN, int BK, int Threads>
__device__ __forceinline__ void load_nvfp4_tile(const W* w, typename WeightTileCodec<W>::template Tile<BN, BK>& ws,
                                                int n0, int N, int K, int kb) {
    static_assert(Format == DType::NVFP4 || Format == DType::NVFP4_SCALED);
    static_assert(BK % 2 == 0);
    constexpr int blocks_per_tile = BK / 2;
    const int word = threadIdx.x % 8;
    const int stride = K / 64;
    for (int n = threadIdx.x / 8; n < BN; n += Threads / 8) {
        const auto* row = w + static_cast<int64_t>(n0 + min(n, N - 1 - n0)) * stride + kb / 2;
        #pragma unroll
        for (int blk = 0; blk < blocks_per_tile; ++blk) {
            const auto* src = reinterpret_cast<const unsigned*>(row[blk].packed);
            const unsigned v = __ldg(src + 1 + word);
            auto decode_nibs = [](unsigned nibs) -> unsigned {
                const unsigned sel = (nibs & 0x07u) | ((nibs >> 4) & 0x0070u) |
                                     ((nibs >> 8) & 0x0700u) | ((nibs >> 12) & 0x7000u);
                const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
                const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
                const unsigned mask = ((nibs >> 3) & 0x01010101u) * 255u;
                return (pos & ~mask) | (neg & mask);
            };
            const int seg = (blk * 2 + word / 4) * 2 + (word / 2) % 2;
            ws.segment(n, seg)[word % 2] = decode_nibs(v & 0x0f0f0f0fu);
            ws.segment(n, seg)[word % 2 + 2] = decode_nibs((v >> 4) & 0x0f0f0f0fu);
            if (word < 2) {
                const unsigned sc = __ldg(src);
                const float gs = (Format == DType::NVFP4_SCALED)
                    ? __ldg(reinterpret_cast<const float*>(src + 9)) : 1.0f;
                const float lo = codec_detail::nvfp4_scale(static_cast<uint8_t>(sc >> (16 * word))) * gs;
                const float hi = codec_detail::nvfp4_scale(static_cast<uint8_t>(sc >> (16 * word + 8))) * gs;
                ws.set_scale(blk * 2 + word, n, lo, hi);
            }
        }
    }
}

template <class W, int BN, int BK, int Threads>
__device__ __forceinline__ void load_codec_tile(const W* w, typename WeightTileCodec<W>::template Tile<BN, BK>& ws,
                                               int n0, int N, int K, int kb) {
    using Codec = typename W::Codec;
    constexpr int subs = Codec::kBlockSize / 32;
    constexpr bool iq4 = std::is_same_v<Codec, WeightCodec<DType::IQ4_NL>> || std::is_same_v<Codec, WeightCodec<DType::IQ4_XS>>;
    constexpr int lanes = Codec::kHasWarpInt8Block ? 4 : 8;
    const int word = threadIdx.x % lanes;
    const int last = K / 32 - 1;
    for (int n = threadIdx.x / lanes; n < BN; n += Threads / lanes) {
        const auto* row = w + static_cast<int64_t>(n0 + min(n, N - 1 - n0)) * (K / Codec::kBlockSize);
        if constexpr (Codec::kHasWarpInt8Block && BK == subs) {
            const auto packed = Codec::load_int8_block(row[kb / subs].packed, word);
            const float scale = packed.scale();
            stage_ptq_int8_block(packed, word, [&]<int Slot>(int2 q) {
                ws.segment(n, Slot * 2)[word] = q.x;
                ws.segment(n, Slot * 2 + 1)[word] = q.y;
                if (word == 0) ws.set_scale(Slot, n, scale);
            });
        } else {
            #pragma unroll
            for (int slot = 0; slot < BK; ++slot) {
                const int sub = subs < BK ? min(kb + slot, last) : kb + slot;
                const auto* src = row[sub / subs].packed;
                const int part = sub % subs;
                if constexpr (iq4) {
                    ws.segment(n, slot * 2 + word / 4)[word % 4] = iq4_lookup_word(Codec::nibble_word(src, part * 8 + word));
                } else {
                    ws.segment(n, slot * 2 + word / 4)[word % 4] = Codec::decode_word(src, part * 8 + word);
                    if constexpr (lanes == 4)
                        ws.segment(n, slot * 2 + 1)[word] = Codec::decode_word(src, part * 8 + word + 4);
                }
                if (word == 0) {
                    const auto lo = Codec::group_params(src, part * 32);
                    if constexpr (Codec::kMmqScaleSize == 16) {
                        const auto hi = Codec::group_params(src, part * 32 + 16);
                        ws.set_scale(slot, n, lo.scale, hi.scale);
                        if constexpr (Codec::kAffine) ws.set_offset(slot, n, lo.offset, hi.offset);
                    } else ws.set_scale(slot, n, lo.scale, lo.offset);
                }
            }
        }
    }
}

template <class W, int BM, int BN, int BK, int Stages = 2, bool Gated = false, bool ExpandQ4 = false>
struct MmqBuffers {
    static_assert(Stages == 1 || Stages == 2);
    using Codec = WeightTileCodec<W, Gated, ExpandQ4>;
    typename Codec::template ActivationTile<BM, BK> xs[Stages];
    typename Codec::template Tile<BN, BK> ws[Stages];
};

template <int Segments, int BK>
__device__ __forceinline__ int mmq_copy_row(int row) {
    // Distribute the 16-byte destinations of each eight-lane copy across banks.
    if constexpr (Segments == 1 && BK == 4)
        return (row & ~7) + (row % 2) * 4 + (row / 2) % 4;
    if constexpr (Segments == 1 && BK == 2)
        return (row & ~7) + 2 * (row % 4) + (row / 4) % 2;
    if constexpr (Segments == 2 && BK == 2)
        return (row & ~7) + (row % 2) + 4 * ((row / 2) % 2) + 2 * ((row / 4) % 2);
    return row;
}

template <class W, int BM, int BN, int BK, int Threads, bool Gated = false, bool ExpandQ4 = false,
          int HcStreams = 0>
__device__ __forceinline__ void load_mmq_tile(
    const BlockQ8_1* x, const W* w, typename WeightTileCodec<W, Gated, ExpandQ4>::template ActivationTile<BM, BK>& xs,
    typename WeightTileCodec<W, Gated, ExpandQ4>::template Tile<BN, BK>& ws,
    int m0, int n0, int M, int N, int K, int kb, const int32_t* rows = nullptr, int divisor = 1) {
    using Codec = WeightTileCodec<W, Gated, ExpandQ4>;
    static_assert(HcStreams == 0 || (!Gated && std::is_same_v<W, BlockQ8_A>));
    constexpr int subs = Codec::block_size / 32;
    constexpr bool tail = subs < BK;
    const int slot = threadIdx.x % BK;
    const int xstride = K / 32;
    const int xsub = tail ? min(kb + slot, xstride - 1) : kb + slot;
    const bool valid = !tail || kb + slot < xstride;
    const int first_m = mmq_copy_row<2, BK>(threadIdx.x / BK);
    for (int m = first_m; m < BM; m += Threads / BK) {
        const int row = min(m0 + m, M - 1);
        const int source = rows ? rows[row] / divisor : row;
        const int64_t index = static_cast<int64_t>(source) * xstride + xsub;
        if constexpr (Codec::packed_d4) {
            static_assert(!Codec::affine && Codec::fp16_activation_scale);
            const auto& src = reinterpret_cast<const BlockQ8MmqD4*>(x)[index / 4];
            const int part = xsub % 4;
            mmq_copy_async<16, tail>(xs.segment(m, 2 * slot), src.qs[part], valid);
            mmq_copy_async<16, tail>(xs.segment(m, 2 * slot + 1), src.qs[part] + 4, valid);
            mmq_copy_async<4, tail>(&xs.scale[slot][m], &src.scales[part], valid);
        } else {
            const auto* src = x + index;
            if constexpr (Codec::folded_q3) {
                static_assert(!tail);
                const auto* words = reinterpret_cast<const uint4*>(src->qs);
                const uint4 lo = __ldg(words), hi = __ldg(words + 1);
                *reinterpret_cast<uint4*>(xs.segment(m, 2 * slot)) = lo;
                *reinterpret_cast<uint4*>(xs.segment(m, 2 * slot + 1)) = hi;
                constexpr unsigned ones = 0x01010101u;
                const auto unit = make_uint4(ones, ones, ones, ones);
                xs.correction[slot][m] = -127 * (dot_q8_words(unit, lo) + dot_q8_words(unit, hi));
            } else {
                mmq_copy_async<16, tail>(xs.segment(m, 2 * slot), src->qs, valid);
                mmq_copy_async<16, tail>(xs.segment(m, 2 * slot + 1), src->qs + 4, valid);
            }
            if constexpr (Codec::fp16_activation_scale)
                xs.scale[slot][m] = valid ? W::Codec::activation_scale(src->d) : 0.f;
            else mmq_copy_async<4, tail>(&xs.scale[slot][m], &src->d, valid);
            if constexpr (Codec::split_affine) {
                mmq_copy_async<4, tail>(&xs.sum[slot][m], &src->s_lo, valid);
                mmq_copy_async<4, tail>(&xs.sum_hi[slot][m], &src->s_hi, valid);
            } else if constexpr (Codec::affine) mmq_copy_async<4, tail>(&xs.sum[slot][m], &src->s_all, valid);
        }
    }
    if constexpr (Codec::universal) {
        if constexpr (BK == 4 && (std::is_same_v<typename W::Codec, IntegerWeightBasis<DType::Q2_K>> ||
                                  std::is_same_v<typename W::Codec, WeightCodec<DType::Q3_K>>)) {
            load_subbyte_k_tile<W, BN, Threads>(w, ws, n0, N, K, kb);
        } else if constexpr (BK % 2 == 0 && (std::is_same_v<typename W::Codec, WeightCodec<DType::NVFP4>> ||
                                              std::is_same_v<typename W::Codec, WeightCodec<DType::NVFP4_SCALED>>)) {
            constexpr DType nv_fmt = std::is_same_v<typename W::Codec, WeightCodec<DType::NVFP4_SCALED>>
                ? DType::NVFP4_SCALED : DType::NVFP4;
            load_nvfp4_tile<nv_fmt, W, BN, BK, Threads>(w, ws, n0, N, K, kb);
        } else if constexpr (iq_basis::supported<Codec::iq_format>) {
            load_iq_codec_tile<Codec::iq_format, W, BN, BK, Threads>(w, ws, n0, N, K, kb);
        } else {
            load_codec_tile<W, BN, BK, Threads>(w, ws, n0, N, K, kb);
        }
    } else if constexpr (Codec::q6_k) {
        load_raw_q6_tile<BN, BK, Threads, Gated>(w, ws, n0, N, K, kb);
    } else if constexpr (Codec::q6_a && Codec::compact_q6) {
        static_assert(BK % 2 == 0 && subs % BK == 0);
        // One thread expands both adjacent K32s with the same 16-byte high plane.
        constexpr int pairs = BK / 2;
        const int first_slot = 2 * (threadIdx.x % pairs);
        const int sub = kb % subs + first_slot;
        for (int n = threadIdx.x / pairs; n < BN; n += Threads / pairs) {
            const W& src = w[mmq_weight_row<Gated>(n, n0, N) * (K / Codec::block_size) + kb / subs];
            const auto high = __ldg(reinterpret_cast<const uint4*>(src.qh[sub / 2]));
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                Codec::template stage_q6_a<BN, BK>(ws, src, n, first_slot + parity, sub + parity, high);
                ws.set_subgroups(first_slot + parity, n,
                                 __ldg(reinterpret_cast<const uint16_t*>(src.scale) + sub + parity));
            }
            if (first_slot == 0) ws.base[n] = __ldg(&src.d);
        }
    } else if constexpr (Codec::q5_ka) {
        constexpr int words = 4;
        for (int n = threadIdx.x / words; n < BN; n += Threads / words) {
            const W& src = w[mmq_weight_row<Gated>(n, n0, N) * (K / 256) + kb / 8];
            Codec::template stage_q5_ka<BN, BK>(ws, src, n, kb % 8, threadIdx.x % words);
        }
    } else if constexpr (Codec::q5_k) {
        constexpr int words = 8;
        static_assert(Threads % 64 == 0);
        // A warp stores both halves of four even or four odd rows.
        const int row = threadIdx.x / words;
        const int first = (row & ~7) + 2 * (row % 4) + (row / 4) % 2;
        for (int n = first; n < BN; n += Threads / words) {
            const W& src = w[mmq_weight_row<Gated>(n, n0, N) * (K / 256) + kb / 8];
            Codec::template stage_q5<BN, BK>(ws, src, n, kb % 8, threadIdx.x % words);
        }
    } else {
        const int first = mmq_copy_row<Codec::segments, BK>(threadIdx.x / BK);
        for (int n = first; n < BN; n += Threads / BK) {
            int64_t row = mmq_weight_row<Gated>(n, n0, N);
            if constexpr (HcStreams != 0) {
                // Neighboring logical columns are streams of the same hidden value.
                // The packed weight rows stay in their original stream-major order.
                row = (row % HcStreams) * (N / HcStreams) + row / HcStreams;
            }
            const W& src = w[row * (K / Codec::block_size) + xsub / subs];
            Codec::template stage<BN, BK>(ws, src, n, slot, xsub % subs);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

}  // namespace

namespace matmul {

void launch_gemm_tiled_f32(const float* x, const float* w, float* y,
                           int M, int N, int K, cudaStream_t stream);

template <int WK, bool HAS_NORM>
void launch_wmma(const float* x, const float* norm_w, const void* w, float* y,
                 int M, int N, int K, float eps, cudaStream_t stream);

void launch_mmq_q4_a_and_q8_a(const BlockQ8_1* x, const BlockQ4_A* w4, const BlockQ8_A* w8,
                              float* y4, float* y8, int M, int N4, int N8, int K, cudaStream_t stream);

}  // namespace matmul

}  // namespace fusionrt::cuda_ops
