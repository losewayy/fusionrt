#pragma once

#include "attention_common.cuh"

namespace fusionrt::cuda_ops {
namespace {

struct KvTileSource {
    CudaKvView cache;
    const void* keys = nullptr;
    const void* values = nullptr;
    int64_t contiguous_elements = 0; // Per plane, including unused capacity, excluding scales.
};

__device__ __forceinline__ uint4 load_kv16(const uint8_t* p) {
    uint4 v;
    asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

struct KvHalfPairs { half2 lo, hi; };

template <bool Q4>
__device__ __forceinline__ KvHalfPairs kv_half_pairs(unsigned bytes, half2 scale) {
    if constexpr (!Q4) bytes ^= 0x80808080u;
    // 1024 has unit spacing in FP16. Use the mantissa to unpack four integers.
    const unsigned lo = __byte_perm(bytes, 0x64646464u, 0x5150);
    const unsigned hi = __byte_perm(bytes, 0x64646464u, 0x5352);
    const auto bias = __float2half2_rn(Q4 ? 1032.f : 1152.f);
    return {__hmul2(__hsub2(reinterpret_cast<const half2&>(lo), bias), scale),
            __hmul2(__hsub2(reinterpret_cast<const half2&>(hi), bias), scale)};
}

// The consumer supplies the shared layout and chooses FP16 MMA fragments or
// native/exact decode values. Tiles start on a Rows boundary (and never span
// two pages); invalid rows are zero-filled without reading their payload.
template <int HD, typename Cache, int Rows, int Threads>
struct KvTileLoader {
    static_assert(kKvPageTokens % Rows == 0 && HD % 32 == 0);
    static constexpr bool Quantized = kv_block_packed<Cache>;
    static constexpr int Groups = HD / 32;

    KvTileSource source;
    int base, first, end, head, heads;

    __device__ __forceinline__ const uint8_t* page() const {
        return source.cache.pages ? source.cache.pages[base / kKvPageTokens] : nullptr;
    }

    __device__ __forceinline__ int64_t first_row() const {
        if (source.cache.pages) {
            if constexpr (Quantized) return kv_packed_row(base, head);
            return (base % kKvPageTokens) * heads + head;
        }
        return int64_t{base} * heads + head;
    }

    __device__ __forceinline__ int row_step() const { return Quantized && source.cache.pages ? 1 : heads; }
    __device__ __forceinline__ int64_t elements() const {
        return source.cache.pages ? source.cache.elements : source.contiguous_elements;
    }

    template <bool Value>
    __device__ __forceinline__ const uint8_t* plane(const uint8_t* selected_page) const {
        return source.cache.pages ? selected_page + (Value ? source.cache.plane_bytes : 0)
            : static_cast<const uint8_t*>(Value ? source.values : source.keys);
    }

    template <class Out>
    static constexpr bool Async = std::is_same_v<Out, Cache> && sizeof(Cache) == 2;

    // One lane per quant block. TQ3 reads 12 B bit-planes + 1 scale and applies inverse 32-FWHT;
    // NVFP4 reads 16 B adjacent E2M1 nibbles + 2 FP8 E4M3 sub-block scales (sm_120 hardware decode);
    // Q4 reads both nibbles from the same 128-bit payload; Q8 uses two adjacent 128-bit loads.
    template <bool Q4, bool TQ3, bool Nvfp4, bool Residual, bool FromShared, class Out, class Address>
    __device__ static __forceinline__ void quant_block(const uint8_t* src, int64_t count,
        int64_t block, int r, int d, bool valid, Address addr) {
        if constexpr (Nvfp4) {
            uint4 lo{};
            half raw_scale = __float2half_rn(0.f);
            if (valid) {
                if constexpr (FromShared) lo = *reinterpret_cast<const uint4*>(src + block * 16);
                else lo = load_kv16(src + block * 16);
                raw_scale = reinterpret_cast<const half*>(src + count / 2)[block];
            }
            const half2 sc = kv_nvfp4_unpack_scales(raw_scale);
            const half2 s0 = __low2half2(sc);
            const half2 s1 = __high2half2(sc);
            auto emit8 = [&](uint32_t w, half2 scale2, int offset) {
                uint32_t h[4];
                if constexpr (std::is_same_v<Out, float>) {
                    kv_nvfp4_unpack8_half2(w, scale2, h);
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
                    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h[2]));
                    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h[3]));
                    *reinterpret_cast<float4*>(addr(r, d + offset))     = {f0.x, f0.y, f1.x, f1.y};
                    *reinterpret_cast<float4*>(addr(r, d + offset + 4)) = {f2.x, f2.y, f3.x, f3.y};
                } else {
                    static_assert(std::is_same_v<Out, half>);
                    if constexpr (Residual) kv_nvfp4_unpack8_half2_residual(w, scale2, h);
                    else kv_nvfp4_unpack8_half2(w, scale2, h);
                    *reinterpret_cast<uint4*>(addr(r, d + offset)) = {h[0], h[1], h[2], h[3]};
                }
            };
            emit8(lo.x, s0, 0);
            emit8(lo.y, s0, 8);
            emit8(lo.z, s1, 16);
            emit8(lo.w, s1, 24);
            return;
        }
        if constexpr (TQ3) {
            float v[32];
            if (valid) {
                const half scale = reinterpret_cast<const half*>(src + (count / 32) * 12)[block];
                kv_dequantize_tq3_block(src + block * 12, scale, v, FromShared);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) v[j] = 0.0f;
            }
            if constexpr (std::is_same_v<Out, float>) {
                #pragma unroll
                for (int off = 0; off < 32; off += 4) {
                    *reinterpret_cast<float4*>(addr(r, d + off)) = {v[off], v[off + 1], v[off + 2], v[off + 3]};
                }
            } else {
                static_assert(std::is_same_v<Out, half>);
                #pragma unroll
                for (int off = 0; off < 32; off += 8) {
                    auto pack2 = [&](float a, float b) {
                        const half2 h = __floats2half2_rn(a, b);
                        if constexpr (Residual) {
                            const float2 hf = __half22float2(h);
                            return __floats2half2_rn(a - hf.x, b - hf.y);
                        }
                        return h;
                    };
                    const half2 h0 = pack2(v[off], v[off + 1]);
                    const half2 h1 = pack2(v[off + 2], v[off + 3]);
                    const half2 h2 = pack2(v[off + 4], v[off + 5]);
                    const half2 h3 = pack2(v[off + 6], v[off + 7]);
                    *reinterpret_cast<uint4*>(addr(r, d + off)) = {
                        reinterpret_cast<const unsigned&>(h0), reinterpret_cast<const unsigned&>(h1),
                        reinterpret_cast<const unsigned&>(h2), reinterpret_cast<const unsigned&>(h3)};
                }
            }
            return;
        }
        uint4 lo{}, hi{};
        half scale = __float2half_rn(0.f);
        if (valid) {
            const auto load = [](const uint8_t* p) {
                if constexpr (FromShared) return *reinterpret_cast<const uint4*>(p);
                else return load_kv16(p);
            };
            lo = load(src + block * (Q4 ? 16 : 32));
            if constexpr (!Q4) hi = load(src + block * 32 + 16);
            scale = reinterpret_cast<const half*>(src + count / (Q4 ? 2 : 1))[block];
        }
        const auto scale2 = __halves2half2(scale, scale);
        auto unpack_four = [&](unsigned bits) {
            if constexpr (std::is_same_v<Out, float>) {
                const float s = __half2float(scale);
                auto get = [&](int shift) {
                    if constexpr (Q4) return float(int((bits >> shift) & 15) - 8) * s;
                    else return float(static_cast<int32_t>(bits << (24 - shift)) >> 24) * s;
                };
                return float4{get(0), get(8), get(16), get(24)};
            } else {
                static_assert(std::is_same_v<Out, half>);
                auto v = kv_half_pairs<Q4>(bits, scale2);
                if constexpr (Residual) {
                    const auto q = kv_half_pairs<Q4>(bits, __float2half2_rn(1.f));
                    auto diff = [&](half2 units, half2 rounded) {
                        const auto f = __half22float2(units), h = __half22float2(rounded);
                        const float s = __half2float(scale);
                        return __floats2half2_rn(__fmul_rn(f.x, s) - h.x, __fmul_rn(f.y, s) - h.y);
                    };
                    v = {diff(q.lo, v.lo), diff(q.hi, v.hi)};
                }
                return uint2{reinterpret_cast<const unsigned&>(v.lo), reinterpret_cast<const unsigned&>(v.hi)};
            }
        };
        auto unpack_eight = [&](unsigned x, unsigned y, int offset) {
            const auto a = unpack_four(x), b = unpack_four(y);
            if constexpr (std::is_same_v<Out, float>) {
                *reinterpret_cast<float4*>(addr(r, d + offset)) = a;
                *reinterpret_cast<float4*>(addr(r, d + offset + 4)) = b;
            } else {
                *reinterpret_cast<uint4*>(addr(r, d + offset)) = {a.x, a.y, b.x, b.y};
            }
        };
        if constexpr (Q4) {
            constexpr unsigned nibble = 0x0f0f0f0fu;
            unpack_eight(lo.x & nibble, lo.y & nibble, 0);
            unpack_eight(lo.z & nibble, lo.w & nibble, 8);
            unpack_eight((lo.x >> 4) & nibble, (lo.y >> 4) & nibble, 16);
            unpack_eight((lo.z >> 4) & nibble, (lo.w >> 4) & nibble, 24);
        } else {
            unpack_eight(lo.x, lo.y, 0);
            unpack_eight(lo.z, lo.w, 8);
            unpack_eight(hi.x, hi.y, 16);
            unpack_eight(hi.z, hi.w, 24);
        }
    }

    template <bool Value, class Out, bool Residual = false, bool FromShared = false, class Address>
    __device__ __forceinline__ void stage_plane(const uint8_t* selected_page, Address addr) const {
        const auto* src = plane<Value>(selected_page);
        const int64_t row = first_row();
        const int stride = row_step();
        if constexpr (Quantized) {
            if constexpr (kv_tq3_plane<Cache> && !Residual && (Threads % 32 == 0)) {
                constexpr int Warps = Threads / 32;
                const int warp = threadIdx.x >> 5;
                const int lane = threadIdx.x & 31;
                const int64_t scale_off = (elements() / 32) * 12;
                const auto* scales_base = reinterpret_cast<const half*>(src + scale_off);
                for (int bi = warp; bi < Rows * Groups; bi += Warps) {
                    const int r = bi / Groups;
                    const int g = bi % Groups;
                    const bool valid = base + r >= first && base + r < end;
                    float val = 0.0f;
                    if (valid) {
                        const int64_t blk = (row + r * stride) * Groups + g;
                        const half scale = FromShared ? scales_base[blk] : __ldg(scales_base + blk);
                        val = kv_dequantize_tq3_warp<FromShared>(src + blk * 12, scale, lane);
                    }
                    if constexpr (std::is_same_v<Out, float>) {
                        *addr(r, g * 32 + lane) = val;
                    } else {
                        static_assert(std::is_same_v<Out, half>);
                        const float next_val = __shfl_down_sync(0xffffffffu, val, 1);
                        if ((lane & 1) == 0) {
                            *reinterpret_cast<half2*>(addr(r, g * 32 + lane)) = __floats2half2_rn(val, next_val);
                        }
                    }
                }
            } else {
                for (int i = threadIdx.x; i < Rows * Groups; i += Threads) {
                    const int r = i / Groups, g = i % Groups;
                    quant_block<kv_q4_plane<Value, Cache>, kv_tq3_plane<Cache>, kv_nvfp4_plane<Cache>, Residual, FromShared, Out>(
                        src, elements(), (row + r * stride) * Groups + g,
                        r, g * 32, base + r >= first && base + r < end, addr);
                }
            }
        } else {
            constexpr int Vec = 16 / sizeof(Cache), Cols = HD / Vec;
            for (int i = threadIdx.x; i < Rows * Cols; i += Threads) {
                const int r = i / Cols, d = (i % Cols) * Vec;
                const bool valid = base + r >= first && base + r < end;
                const auto* in = src + ((row + r * stride) * HD + d) * sizeof(Cache);
                if constexpr (Async<Out>) {
                    attention_copy_16(addr(r, d), in, valid ? 16 : 0);
                } else {
                    const auto vec = valid ? load_kv16(in) : uint4{};
                    const auto* x = reinterpret_cast<const Cache*>(&vec);
                    #pragma unroll
                    for (int j = 0; j < Vec; j += 2) {
                        if constexpr (std::is_same_v<Cache, __nv_fp8_e4m3> && std::is_same_v<Out, half>) {
                            const auto bits = reinterpret_cast<const uint16_t*>(&vec)[j / 2];
                            *reinterpret_cast<half2*>(addr(r, d + j)) = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
                        } else {
                            const float a = static_cast<float>(x[j]), b = static_cast<float>(x[j + 1]);
                            if constexpr (std::is_same_v<Out, float>)
                                *reinterpret_cast<float2*>(addr(r, d + j)) = {a, b};
                            else
                                *reinterpret_cast<half2*>(addr(r, d + j)) = __floats2half2_rn(a, b);
                        }
                    }
                }
            }
        }
    }

    template <class Out, bool FromShared = false, class KeyAddress, class ValueAddress>
    __device__ __forceinline__ void stage(KeyAddress k, ValueAddress v) const {
        const auto* p = page();
        stage_plane<false, Out, false, FromShared>(p, k);
        stage_plane<true, Out, false, FromShared>(p, v);
        if constexpr (Async<Out>) attention_commit();
    }
};

// Optional compressed producer: overlap a narrow tile's global read with
// the previous tile's math, then unpack through the same block decoder.
template <int HD, typename Cache, int Rows, int Threads>
struct KvPackedStage {
    using Loader = KvTileLoader<HD, Cache, Rows, Threads>;
    static constexpr int KWidth = kv_tq3_plane<Cache> ? (HD * 3 / 8)
        : ((kv_q4_plane<false, Cache> || kv_nvfp4_plane<Cache>) ? HD / 2 : HD);
    static constexpr int VWidth = kv_tq3_plane<Cache> ? (HD * 3 / 8)
        : ((kv_q4_plane<true, Cache> || kv_nvfp4_plane<Cache>) ? HD / 2 : HD);
    static constexpr int ScaleWidth = HD / 16;
    static constexpr int KeyBytes = Rows * (KWidth + ScaleWidth);
    static constexpr int Bytes = KeyBytes + Rows * (VWidth + ScaleWidth);

    template <int Width>
    __device__ static void copy_plane(uint8_t* dst, const uint8_t* src, const Loader& in) {
        static_assert(ScaleWidth == 8 || ScaleWidth == 16);
        const int64_t row = in.first_row();
        const auto* scales = src + (in.elements() * Width) / HD + row * ScaleWidth;
        src += row * Width;
        auto* out_scales = dst + Rows * Width;
        if (in.source.cache.pages && in.base >= in.first && in.base + Rows <= in.end) {
            // Packed pages have consecutive rows for this KV head.
            for (int i = threadIdx.x; i < Rows * Width / 16; i += Threads)
                attention_copy_16(dst + i * 16, src + i * 16);
            for (int i = threadIdx.x; i < Rows * ScaleWidth / 16; i += Threads)
                attention_copy_16(out_scales + i * 16, scales + i * 16);
        } else {
            const int step = in.row_step();
            for (int i = threadIdx.x; i < Rows * Width / 16; i += Threads) {
                const int r = i / (Width / 16), d = i % (Width / 16) * 16;
                const int size = in.base + r >= in.first && in.base + r < in.end ? 16 : 0;
                attention_copy_16(dst + r * Width + d, src + r * step * Width + d, size);
            }
            for (int r = threadIdx.x; r < Rows; r += Threads) {
                const int size = in.base + r >= in.first && in.base + r < in.end ? ScaleWidth : 0;
                const auto* scale = scales + r * step * ScaleWidth;
                auto* out = out_scales + r * ScaleWidth;
                if constexpr (ScaleWidth == 16) attention_copy_16(out, scale, size);
                else {
                    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(out));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                        :: "r"(addr), "l"(scale), "r"(size) : "memory");
                }
            }
        }
    }

    __device__ static void copy(uint8_t* dst, const Loader& in) {
        const auto* page = in.page();
        copy_plane<KWidth>(dst, in.template plane<false>(page), in);
        copy_plane<VWidth>(dst + KeyBytes, in.template plane<true>(page), in);
        attention_commit();
    }

    template <class KeyAddress, class ValueAddress>
    __device__ static void unpack(const uint8_t* src, KeyAddress k, ValueAddress v) {
        Loader{{{}, src, src + KeyBytes, Rows * HD}, 0, 0, Rows, 0, 1}.template stage<half, true>(k, v);
    }
};

}  // namespace
}  // namespace fusionrt::cuda_ops
