#pragma once

#include "../cuda_common.cuh"
#include "fusionrt/cuda/matmul_kernels.h"
#include "iq_weight_pair.cuh"

namespace fusionrt::cuda_ops {
namespace {

// Two adjacent codebook pairs are one K16 dot. Load the activation in one
// vector and keep the four DP4A terms in integer registers until scaling.
__device__ __forceinline__ int iq_dot16(uint2 lo, uint2 hi, uint4 a) {
    const auto dot = [](unsigned q, unsigned x, int acc) {
        return __dp4a(static_cast<int>(q), static_cast<int>(x), acc);
    };
    return dot(hi.y, a.w, dot(hi.x, a.z, dot(lo.y, a.y, dot(lo.x, a.x, 0))));
}

template<DType Type>
__device__ __forceinline__ uint2 iq_s_pair(unsigned ids, unsigned high, unsigned signs) {
    using iq_basis::signed_word;
    using namespace codec_detail;
    if constexpr (Type == DType::IQ2_S) {
        const uint64_t grid = __ldg(iq2s_grid + ((ids & 255u) | ((high & 3u) << 8)));
        return {signed_word(static_cast<unsigned>(grid), signs), signed_word(static_cast<unsigned>(grid >> 32), signs >> 4)};
    } else {
        static_assert(Type == DType::IQ3_S);
        const unsigned lo = __ldg(iq3s_grid + ((ids & 255u) | ((high & 1u) << 8)));
        const unsigned hi = __ldg(iq3s_grid + (((ids >> 8) & 255u) | ((high & 2u) << 7)));
        return {signed_word(lo, signs), signed_word(hi, signs >> 4)};
    }
}

template<DType Type, int Alignment = 2>
__device__ __forceinline__ void iq_decode_16(const uint8_t* b, int sub, int pair, unsigned aux,
                                             uint2& lo, uint2& hi) {
    using iq_basis::load_u16;
    if constexpr (Type == DType::IQ2_S || Type == DType::IQ3_S) {
        constexpr bool iq2 = Type == DType::IQ2_S;
        unsigned ids;
        if constexpr (iq2) ids = load_u16<Alignment>(b + 2 + 4 * sub + pair, true);
        else {
            // Consecutive K256 blocks alternate between 0- and 2-mod-4 base
            // alignment. Two natural halfword loads cover the four indices.
            const auto* p = b + 2 + 8 * sub + 2 * pair;
            ids = load_u16<Alignment>(p, true) | (load_u16<Alignment>(p + 2, true) << 16);
        }
        const unsigned signs = load_u16<Alignment>(b + (iq2 ? 34 : 74) + 4 * sub + pair, true);
        const unsigned high = b[66 + sub] >> (2 * pair);
        lo = iq_s_pair<Type>(ids, high, signs);
        hi = iq_s_pair<Type>(ids >> (iq2 ? 8 : 16), high >> 2, signs >> 8);
    } else {
        lo = iq_basis::decode_pair<Type, Alignment>(b, sub, pair, true, aux);
        hi = iq_basis::decode_pair<Type, Alignment>(b, sub, pair + 1, true, aux);
    }
}

template<DType Type, int Batch, int Alignment, int Outputs>
__global__ void k_iq_stream_gemv(const BlockQ8_1* __restrict__ x, const uint8_t* __restrict__ w,
                                 float* __restrict__ y, int N, int blocks) {
    using Codec = WeightCodec<Type>;
    constexpr int bytes = Codec::kBlockBytes;
    constexpr bool k32 = Type == DType::IQ3_S;
    constexpr int lanes = k32 ? 8 : 16;
    static_assert(Codec::kBlockSize == 256 && bytes % 2 == 0);
    const int row = Outputs * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (row >= N) return;
    const int lane = threadIdx.x % 32;
    const int sub = (lane % lanes) / (lanes / 8);
    const int pair = k32 ? 0 : 2 * (lane % 2);
    const auto* weight = w + int64_t{row} * blocks * bytes;
    const int64_t x_stride = int64_t{blocks} * 8;
    float sum[Outputs][Batch]{};
    // Stream two or four K256 blocks per warp iteration, decoding weights once
    // and keeping the unpacked codebook values live across all M tokens.
    #pragma unroll 1
    for (int k = lane / lanes; k < blocks; k += 32 / lanes) {
        // Adjacent outputs reuse activation loads while each lane retains
        // the same K iteration and reduction order as single-token decode.
        #pragma unroll
        for (int r = 0; r < Outputs; ++r) {
            if (r && row + r >= N) break;
            const auto* b = weight + (int64_t{r} * blocks + k) * bytes;
            const unsigned aux = iq_basis::load_aux<Type, Alignment>(b, sub, true);
            uint2 lo0, hi0, lo1{}, hi1{};
            iq_decode_16<Type, Alignment>(b, sub, pair, aux, lo0, hi0);
            if constexpr (k32) iq_decode_16<Type, Alignment>(b, sub, 2, aux, lo1, hi1);
            unsigned sc;
            if constexpr (iq_basis::has_aux<Type>) sc = aux >> 28;
            else sc = iq_basis::scale_bits<Type>(b, sub);
            if constexpr (Codec::kMmqScaleSize == 16) sc >>= 2 * pair;
            const float base = codec_detail::half_bits(iq_basis::load_u16<Alignment>(b, true));
            const float w_scale = iq_basis::scale<Type>(base, sc);
            #pragma unroll
            for (int m = 0; m < Batch; ++m) {
                const auto* a = x + int64_t{m} * x_stride + 8 * k + sub;
                const auto* q = reinterpret_cast<const uint4*>(a->qs);
                int dot = iq_dot16(lo0, hi0, __ldg(q + pair / 2));
                if constexpr (k32) dot += iq_dot16(lo1, hi1, __ldg(q + 1));
                sum[r][m] += w_scale * (__ldg(&a->d) * dot);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Outputs; ++r) {
        if (r && row + r >= N) break;
        #pragma unroll
        for (int m = 0; m < Batch; ++m) {
            const float total = warp_reduce_sum(sum[r][m]);
            if (lane == 0) y[int64_t{m} * N + row + r] = total;
        }
    }
}

// Decode an IQ pair from shared memory (no __ldg on shared pointers) using
// SMEM-staged codebooks for IQ2_S / IQ3_S.
template<DType Type>
__device__ __forceinline__ unsigned smem_load_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

template<DType Type>
__device__ __forceinline__ unsigned smem_load_aux(const uint8_t* b, int sub) {
    if constexpr (iq_basis::has_aux<Type>) {
        const auto* p = iq_basis::aux_ptr<Type>(b, sub);
        return smem_load_u16<Type>(p) | (smem_load_u16<Type>(p + 2) << 16);
    } else return 0;
}

template<DType Type>
__device__ __forceinline__ uint2 iq_decode_pair_smem(
    const uint8_t* b, int sub, int pair, unsigned aux,
    const uint64_t* __restrict__ s_lut64, const uint32_t* __restrict__ s_lut32) {
    using iq_basis::signed_word;
    using namespace codec_detail;
    if constexpr (Type == DType::IQ2_S) {
        const int i = 4 * sub + pair;
        const unsigned idx = b[2 + i] | (((b[66 + sub] >> (2 * pair)) & 3u) << 8);
        const uint64_t grid = s_lut64[idx];
        const unsigned signs = b[34 + i];
        return make_uint2(signed_word(static_cast<unsigned>(grid), signs),
                          signed_word(static_cast<unsigned>(grid >> 32), signs >> 4));
    } else if constexpr (Type == DType::IQ3_S) {
        const unsigned ids = smem_load_u16<Type>(b + 2 + 8 * sub + 2 * pair);
        const unsigned high = b[66 + sub] >> (2 * pair);
        const unsigned lo = s_lut32[(ids & 255u) | ((high & 1u) << 8)];
        const unsigned hi = s_lut32[(ids >> 8) | ((high & 2u) << 7)];
        const unsigned signs = b[74 + 4 * sub + pair];
        return make_uint2(signed_word(lo, signs), signed_word(hi, signs >> 4));
    } else {
        unsigned lo, hi, signs;
        if constexpr (Type == DType::IQ2_XXS) {
            const uint64_t grid = s_lut64[b[2 + 8 * sub + pair]];
            lo = static_cast<unsigned>(grid);
            hi = static_cast<unsigned>(grid >> 32);
        } else if constexpr (Type == DType::IQ2_XS) {
            const unsigned code = smem_load_u16<Type>(b + 2 + 8 * sub + 2 * pair);
            const uint64_t grid = s_lut64[code & 511u];
            lo = static_cast<unsigned>(grid);
            hi = static_cast<unsigned>(grid >> 32);
            signs = code >> 9;
        } else {
            static_assert(Type == DType::IQ3_XXS);
            const unsigned ids = smem_load_u16<Type>(b + 2 + 8 * sub + 2 * pair);
            lo = s_lut32[ids & 255u];
            hi = s_lut32[ids >> 8];
        }
        if constexpr (iq_basis::has_aux<Type>) signs = (aux >> (7 * pair)) & 127u;
        signs |= (__popc(signs) & 1u) << 7;
        return make_uint2(signed_word(lo, signs), signed_word(hi, signs >> 4));
    }
}

template<DType Type, int Alignment = 2>
__global__ void k_iq_mma_verify(const BlockQ8_1* __restrict__ x, const uint8_t* __restrict__ w,
                                float* __restrict__ y, int M, int N, int blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Codec = WeightCodec<Type>;
    constexpr int bytes = Codec::kBlockBytes;
    constexpr bool kScale16 = Codec::kMmqScaleSize == 16;
    constexpr int kWarps = 4;
    constexpr int kRowStride = ((kWarps * bytes + 15) / 16) * 16;
    constexpr int kLut64Size = Type == DType::IQ2_S ? 1024 : (Type == DType::IQ2_XS ? 512 : (Type == DType::IQ2_XXS ? 256 : 1));
    constexpr int kLut32Size = Type == DType::IQ3_S ? 512 : (Type == DType::IQ3_XXS ? 256 : 1);
    static_assert(Codec::kBlockSize == 256 && bytes % 2 == 0);

    struct Smem {
        uint64_t lut64[kLut64Size];
        uint32_t lut32[kLut32Size];
        union {
            alignas(16) uint8_t w[2][16][kRowStride];
            float reduce[kWarps][16][8];
        } buf;
    };
    __shared__ Smem smem;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g8 = lane >> 2;    // 0..7
    const int tid4 = lane & 3;   // 0..3

    if constexpr (Type == DType::IQ2_S) {
        for (int i = tid; i < 1024; i += kWarps * 32)
            smem.lut64[i] = __ldg(codec_detail::iq2s_grid + i);
    } else if constexpr (Type == DType::IQ2_XS) {
        for (int i = tid; i < 512; i += kWarps * 32)
            smem.lut64[i] = __ldg(codec_detail::iq2xs_grid + i);
    } else if constexpr (Type == DType::IQ2_XXS) {
        for (int i = tid; i < 256; i += kWarps * 32)
            smem.lut64[i] = __ldg(codec_detail::iq2xxs_grid + i);
    } else if constexpr (Type == DType::IQ3_S) {
        for (int i = tid; i < 512; i += kWarps * 32)
            smem.lut32[i] = __ldg(codec_detail::iq3s_grid + i);
    } else if constexpr (Type == DType::IQ3_XXS) {
        for (int i = tid; i < 256; i += kWarps * 32)
            smem.lut32[i] = __ldg(codec_detail::iq3xxs_grid + i);
    }

    const int base_n = blockIdx.x * 16;
    if (base_n >= N) return;
    const int64_t row_bytes = int64_t{blocks} * bytes;
    const bool aligned8 = (Alignment >= 2) && ((reinterpret_cast<uintptr_t>(w) & 7u) == 0) &&
                          ((row_bytes & 7) == 0);
    const bool aligned4 = (Alignment >= 2) && ((reinterpret_cast<uintptr_t>(w) & 3u) == 0) &&
                          ((row_bytes & 3) == 0);

    const int groups = blocks * 8;
    const int tok_b = min(g8, M - 1);
    const int t0 = min(2 * tid4, M - 1);
    const int t1 = min(2 * tid4 + 1, M - 1);
    const int my_pair = ((tid4 & 1) << 1) | (tid4 >> 1);  // 0->0, 1->2, 2->1, 3->3
    const bool odd = (tid4 & 1) != 0;

    auto issue_stage = [&](int stage, int k_base) {
        const int nb = min(kWarps, blocks - k_base);
        const int nbytes = nb * bytes;
        if (aligned8 && (nbytes & 7) == 0) {
            const int nq = nbytes >> 3;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + (tid >> 4);
                const uint8_t* src = w + int64_t{min(base_n + r, N - 1)} * row_bytes + int64_t{k_base} * bytes;
                uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem.buf.w[stage][r]));
                for (int i = (tid & 15); i < nq; i += 16) {
                    const uint32_t sptr = dst_addr + static_cast<uint32_t>(i * 8);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sptr), "l"(src + i * 8));
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if (aligned4 && (nbytes & 3) == 0) {
            const int nw = nbytes >> 2;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + (tid >> 4);
                const uint8_t* src = w + int64_t{min(base_n + r, N - 1)} * row_bytes + int64_t{k_base} * bytes;
                uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem.buf.w[stage][r]));
                for (int i = (tid & 15); i < nw; i += 16) {
                    const uint32_t sptr = dst_addr + static_cast<uint32_t>(i * 4);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sptr), "l"(src + i * 4));
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else {
            const int nh = nbytes >> 1;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + (tid >> 4);
                const uint8_t* src = w + int64_t{min(base_n + r, N - 1)} * row_bytes + int64_t{k_base} * bytes;
                auto* dst = reinterpret_cast<uint16_t*>(smem.buf.w[stage][r]);
                for (int i = (tid & 15); i < nh; i += 16)
                    dst[i] = static_cast<uint16_t>(iq_basis::load_u16<Alignment>(src + 2 * i, true));
            }
        }
    };

    int stage = 0;
    if (blocks > 0) issue_stage(0, 0);

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k_base = 0; k_base < blocks; k_base += kWarps) {
        const int next_k = k_base + kWarps;
        const bool has_next = next_k < blocks;
        if (has_next && aligned4 && ((min(kWarps, blocks - next_k) * bytes) & 3) == 0) {
            issue_stage(stage ^ 1, next_k);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else if (aligned4) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const int nb = min(kWarps, blocks - k_base);
        if (wid < nb) {
            const uint8_t* b0 = smem.buf.w[stage][g8] + wid * bytes;
            const uint8_t* b1 = smem.buf.w[stage][g8 + 8] + wid * bytes;
            const float base0 = codec_detail::half_bits(smem_load_u16<Type>(b0));
            const float base1 = codec_detail::half_bits(smem_load_u16<Type>(b1));
            const int k = k_base + wid;
            float4 b_acc = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const unsigned aux0 = smem_load_aux<Type>(b0, sub);
                const unsigned aux1 = smem_load_aux<Type>(b1, sub);
                const uint2 p0 = iq_decode_pair_smem<Type>(b0, sub, my_pair, aux0, smem.lut64, smem.lut32);
                const uint2 p1 = iq_decode_pair_smem<Type>(b1, sub, my_pair, aux1, smem.lut64, smem.lut32);
                const unsigned ex0 = __shfl_xor_sync(0xffffffffu, odd ? p0.x : p0.y, 1);
                const unsigned ex1 = __shfl_xor_sync(0xffffffffu, odd ? p1.x : p1.y, 1);
                const unsigned a0 = odd ? ex0 : p0.x;
                const unsigned a2 = odd ? p0.y : ex0;
                const unsigned a1 = odd ? ex1 : p1.x;
                const unsigned a3 = odd ? p1.y : ex1;

                const int g = k * 8 + sub;
                const auto* xb = x + int64_t{tok_b} * groups + g;
                const unsigned bq0 = __ldg(reinterpret_cast<const unsigned*>(xb->qs) + tid4);
                const unsigned bq1 = __ldg(reinterpret_cast<const unsigned*>(xb->qs) + tid4 + 4);
                const float xd0 = __ldg(&x[int64_t{t0} * groups + g].d);
                const float xd1 = __ldg(&x[int64_t{t1} * groups + g].d);

                unsigned sc0, sc1;
                if constexpr (iq_basis::has_aux<Type>) {
                    sc0 = aux0 >> 28;
                    sc1 = aux1 >> 28;
                } else {
                    sc0 = iq_basis::scale_bits<Type>(b0, sub);
                    sc1 = iq_basis::scale_bits<Type>(b1, sub);
                }

                if constexpr (kScale16) {
                    int4 d_lo, d_hi;
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                        : "=r"(d_lo.x), "=r"(d_lo.y), "=r"(d_lo.z), "=r"(d_lo.w)
                        : "r"(a0), "r"(a1), "r"(bq0), "r"(0));
                    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                        : "=r"(d_hi.x), "=r"(d_hi.y), "=r"(d_hi.z), "=r"(d_hi.w)
                        : "r"(a2), "r"(a3), "r"(bq1), "r"(0));
                    const float s0_lo = static_cast<float>(1 + 2 * (sc0 & 15u));
                    const float s0_hi = static_cast<float>(1 + 2 * ((sc0 >> 4) & 15u));
                    const float s1_lo = static_cast<float>(1 + 2 * (sc1 & 15u));
                    const float s1_hi = static_cast<float>(1 + 2 * ((sc1 >> 4) & 15u));
                    b_acc.x = fmaf(xd0, fmaf(s0_lo, static_cast<float>(d_lo.x), s0_hi * static_cast<float>(d_hi.x)), b_acc.x);
                    b_acc.y = fmaf(xd1, fmaf(s0_lo, static_cast<float>(d_lo.y), s0_hi * static_cast<float>(d_hi.y)), b_acc.y);
                    b_acc.z = fmaf(xd0, fmaf(s1_lo, static_cast<float>(d_lo.z), s1_hi * static_cast<float>(d_hi.z)), b_acc.z);
                    b_acc.w = fmaf(xd1, fmaf(s1_lo, static_cast<float>(d_lo.w), s1_hi * static_cast<float>(d_hi.w)), b_acc.w);
                } else {
                    int4 d;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1), "r"(0));
                    const float s0 = static_cast<float>(1 + 2 * (sc0 & 15u));
                    const float s1 = static_cast<float>(1 + 2 * (sc1 & 15u));
                    b_acc.x = fmaf(s0 * xd0, static_cast<float>(d.x), b_acc.x);
                    b_acc.y = fmaf(s0 * xd1, static_cast<float>(d.y), b_acc.y);
                    b_acc.z = fmaf(s1 * xd0, static_cast<float>(d.z), b_acc.z);
                    b_acc.w = fmaf(s1 * xd1, static_cast<float>(d.w), b_acc.w);
                }
            }
            constexpr float kBaseMul = Type == DType::IQ3_S ? 1.0f : (Type == DType::IQ3_XXS ? 0.25f : 0.125f);
            const float c0 = base0 * kBaseMul;
            const float c1 = base1 * kBaseMul;
            acc.x = fmaf(c0, b_acc.x, acc.x);
            acc.y = fmaf(c0, b_acc.y, acc.y);
            acc.z = fmaf(c1, b_acc.z, acc.z);
            acc.w = fmaf(c1, b_acc.w, acc.w);
        }
        if (has_next) {
            __syncthreads();
            if (!(aligned4 && ((min(kWarps, blocks - next_k) * bytes) & 3) == 0))
                issue_stage(stage ^ 1, next_k);
        }
        stage ^= 1;
    }

    __syncthreads();
    smem.buf.reduce[wid][g8][2 * tid4]         = acc.x;
    smem.buf.reduce[wid][g8][2 * tid4 + 1]     = acc.y;
    smem.buf.reduce[wid][g8 + 8][2 * tid4]     = acc.z;
    smem.buf.reduce[wid][g8 + 8][2 * tid4 + 1] = acc.w;
    __syncthreads();

    // 128 threads = 16 rows x 8 tokens directly.
    const int r = tid >> 3;
    const int m = tid & 7;
    if (base_n + r < N && m < M) {
        const float sum01 = smem.buf.reduce[0][r][m] + smem.buf.reduce[1][r][m];
        const float sum23 = smem.buf.reduce[2][r][m] + smem.buf.reduce[3][r][m];
        y[int64_t{m} * N + base_n + r] = sum01 + sum23;
    }
#endif
}

}  // namespace
}  // namespace fusionrt::cuda_ops
