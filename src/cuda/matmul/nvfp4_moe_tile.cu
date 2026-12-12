// SM120 Blackwell NVFP4 grouped MoE Tensor Core tile kernels (M = 1..8).
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo):
//   src/kernels/cuda/fp4_cvt.cuh
//   src/kernels/cuda/expert_tile.cuh
//   src/kernels/cuda/expert_tma.cuh
//   src/kernels/cuda/expert_plan.cu
//   src/kernels/cuda/moe_tile.cu

#include "nvfp4_moe_tile.cuh"
#include "moe_device_dispatch.cuh"
#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_pdl.cuh"
#include "fusionrt/weight_codec.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kHidden = 2048;
constexpr int kFf = 512;
constexpr int kMaxExperts = 256;
constexpr int kMaxPairs = 64;  // M <= 8, K <= 8
constexpr int kTmaGroupF32 = 80;  // 64 B + 16 B padding (bank-conflict free)

__host__ __device__ constexpr int xh_pos(int i) {
    return (i & ~15) | ((i & 7) << 1) | ((i >> 3) & 1);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}

__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                 ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u) : "memory");
}

__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void fence_reads() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mma16816_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
}

__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void decode_nvfp4_row(const uint8_t* row, int h, int c, uint32_t (&p)[8]) {
    const uint8_t* blk = row + h * 36;
    const uint32_t s2 = ue4m3_f16x2(blk[c]);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c);
    uint32_t d0[4], d1[4];
    e2m1x8_f16x2(u0, d0);
    e2m1x8_f16x2(u1, d1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p[j] = hmul2_u(d0[j], s2);
        p[4 + j] = hmul2_u(d1[j], s2);
    }
}

__device__ __forceinline__ float chains(const float (&a)[4][4], int i) {
    return __fadd_rn(__fadd_rn(a[0][i], a[1][i]), __fadd_rn(a[2][i], a[3][i]));
}

__device__ __forceinline__ float gated_act(float g, float u, bool geglu) {
    if (geglu) {
        const float act = (0.5f * g) * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g)));
        return __fmul_rn(act, u);
    }
    return __fmul_rn(g / (1.0f + expf(-g)), u);
}

template <int K, int CW_, int TT_, int NS_, bool F32_, int KS_, int PW_>
struct TmaCfg {
    static constexpr int CW = CW_, TT = TT_, NS = NS_, ROWS = 16 * CW_, PW = PW_, NT = 32 * (CW_ + PW_);
    static constexpr bool F32 = F32_;
    static constexpr int KS = KS_, RS = KS_ / 64 * 36;
    static constexpr int ROWB = K / 64 * 36;
    static constexpr int KC = K / KS_;
    static constexpr int AST = F32 ? (KS_ / 16 * kTmaGroupF32 + 64) : (2 * KS_ + 16);
    static constexpr int W_SLOT = ROWS * RS;
    static constexpr int A_SLOT = TT * AST;
    static constexpr int SLOT = W_SLOT + A_SLOT + 16;  // + item header {group, e0, n}
    static constexpr int SMEM = NS * SLOT + 2 * NS * 8;
    static_assert(K % KS_ == 0 && TT % 8 == 0 && TT <= 32 && ROWS <= 256 && SLOT % 16 == 0, "tile shape");
    static_assert(SMEM <= 100 * 1024, "SMEM budget");
};

using GateUpSmall = TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using DownSmall = TmaCfg<kFf, 4, 8, 2, false, 256, 4>;

struct TilePlan {
    int32_t* group_slot;    // [E] resident L1 slot for group g
    int32_t* group_expert;  // [E] original expert id for group g (for gate_scale/up_scale)
    int32_t* group_start;   // [E + 2] prefix sum of entries
    int32_t* n_groups;      // [1] count of unique resident experts in this window
    int32_t* dst;           // [M * K] flat route index r = tok * K + k_slot
    int32_t* tok;           // [M * K] token index r / K
    uint8_t* is_hot;        // [M * K] 1 if route r is resident in L1, 0 otherwise
};

struct SlabWeights {
    const uint8_t* gate_w;
    const uint8_t* up_w;        // nullptr when packed [slot, 2*I, ROWB]
    const uint8_t* down_w;
    const float* gate_scale;    // [E] or nullptr
    const float* up_scale;      // [E] or nullptr
    size_t gate_slot_bytes;     // 2 * I * gu_rowb (packed) or I * gu_rowb (split)
    size_t up_off_bytes;        // I * gu_rowb (packed) or 0 (split)
    size_t down_slot_bytes;     // H * d_rowb
    bool geglu;
};

// 1-CTA device-side expert grouper for M*K <= 64, E <= 256.
// Adapted from Basalt moe_plan_kernel + plan_entries.
__global__ void __launch_bounds__(256)
k_nvfp4_moe_plan(const int32_t* __restrict__ topk_idx, int n_routes, int top_k, int n_expert,
                 int first_expert, int resident, const int32_t* __restrict__ expert_to_slot,
                 TilePlan P) {
    __shared__ int32_t s_slot[kMaxExperts];
    __shared__ int32_t s_count[kMaxExperts];
    __shared__ int32_t s_first[kMaxExperts];
    __shared__ int32_t s_wcnt[8][kMaxExperts];
    __shared__ int32_t s_sid[kMaxPairs];
    __shared__ int32_t s_wsum[8][2];

    const int e = threadIdx.x;
    const int w = e >> 5;
    const int lane = e & 31;

    if (e < n_expert) {
        const int32_t raw = expert_to_slot ? expert_to_slot[e] : e;
        const int32_t slot = raw - first_expert;
        s_slot[e] = (slot >= 0 && slot < resident) ? slot : -1;
        s_count[e] = 0;
    }
    for (int j = e; j < 8 * n_expert; j += 256) {
        s_wcnt[j / n_expert][j % n_expert] = 0;
    }

    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();

    if (e < n_routes) {
        const int32_t id = topk_idx[e];
        const bool valid = (id >= 0 && id < n_expert && s_slot[id] >= 0);
        s_sid[e] = valid ? id : -1;
        P.is_hot[e] = valid ? 1u : 0u;
        if (valid) atomicAdd(&s_count[id], 1);
    }
    __syncthreads();

    const int c = (e < n_expert) ? s_count[e] : 0;
    int s = c;
    int used = c > 0 ? 1 : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o);
        const int u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        s_wsum[w][0] = s;
        s_wsum[w][1] = used;
    }
    __syncthreads();

    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += s_wsum[j][0];
        g += s_wsum[j][1];
    }
    if (e < n_expert) s_first[e] = at + s - c;
    if (c > 0) {
        const int gi = g + used - 1;
        P.group_slot[gi] = s_slot[e];
        P.group_expert[gi] = e;
        P.group_start[gi] = at + s - c;
    }
    if (e == 255) {
        P.group_start[g + used] = at + s;
        P.group_start[g + used + 1] = at + s;
        *P.n_groups = g + used;
    }
    __syncthreads();

    // Scatter routes into contiguous per-expert groups (n_routes <= 64 < 256 -> 1 pass).
    const int x = (e < n_routes) ? s_sid[e] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, x);
    const int lower = __popc(m & ((1u << lane) - 1u));
    if (x >= 0 && lower == 0) s_wcnt[w][x] = __popc(m);
    __syncthreads();
    if (x >= 0) {
        int pos = s_first[x] + lower;
        for (int v = 0; v < w; ++v) pos += s_wcnt[v][x];
        P.dst[pos] = e;
        P.tok[pos] = e / top_k;
    }
}

template <int TT>
__device__ __forceinline__ void find_tile(const TilePlan& P, int tile, int* s_t) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_t[0] = -1;
    __syncwarp();
    const int ng = *P.n_groups;
    int before = 0;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int gi = g0 + lane;
        const int e0 = (gi < ng) ? P.group_start[gi] : 0;
        const int cnt = (gi < ng) ? (P.group_start[gi + 1] - e0) : 0;
        const int nt = (cnt + TT - 1) / TT;
        int inc = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const int ex = before + inc - nt;
        if (tile >= ex && tile < ex + nt) {
            const int u = tile - ex;
            s_t[0] = gi;
            s_t[1] = e0 + u * TT;
            s_t[2] = min(TT, cnt - u * TT);
        }
        before += __shfl_sync(0xffffffffu, inc, 31);
    }
}

template <class C>
__device__ __forceinline__ void init_bars(uint64_t* full, uint64_t* empty) {
    if (threadIdx.x == 0) {
        for (int s = 0; s < C::NS; ++s) {
            bar_init(full + s, 32 * C::PW + 1);
            bar_init(empty + s, C::CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
}

template <bool GU, class C, int NB>
__device__ __forceinline__ void consume_stages(uint8_t* smem, uint64_t* full, uint64_t* empty,
                                               int& s, uint32_t& ph, float (&acc)[NB][4][4]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? (8 * w + g) : (16 * w + 2 * g);
    const int rb = GU ? (C::ROWS / 2 + 8 * w + g) : (16 * w + 2 * g + 1);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;

#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(full + s, ph);
        const uint8_t* W = smem + s * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
#pragma unroll
        for (int h = 0; h < C::KS / 64; ++h) {
            uint32_t pa[8], pb[8];
            decode_nvfp4_row(W + ra * C::RS, h, c, pa);
            decode_nvfp4_row(W + rb * C::RS, h, c, pb);
            uint4 b[NB][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if constexpr (C::F32) {
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + (4 * h + c) * kTmaGroupF32;
                    const float4 v0 = *reinterpret_cast<const float4*>(ar);
                    const float4 v1 = *reinterpret_cast<const float4*>(ar + 16);
                    const float4 v2 = *reinterpret_cast<const float4*>(ar + 32);
                    const float4 v3 = *reinterpret_cast<const float4*>(ar + 48);
                    const auto pk = [](float lo, float hi) {
                        const __half2 x = __floats2half2_rn(lo, hi);
                        return *reinterpret_cast<const uint32_t*>(&x);
                    };
                    b[nb][0] = make_uint4(pk(v0.x, v2.x), pk(v0.y, v2.y), pk(v0.z, v2.z), pk(v0.w, v2.w));
                    b[nb][1] = make_uint4(pk(v1.x, v3.x), pk(v1.y, v3.y), pk(v1.z, v3.z), pk(v1.w, v3.w));
                } else {
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + 128 * h + 32 * c;
                    b[nb][0] = *reinterpret_cast<const uint4*>(ar);
                    b[nb][1] = *reinterpret_cast<const uint4*>(ar + 16);
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const uint4& bb = b[nb][m >> 1];
                    if (m & 1) mma16816_f16(acc[nb][m], a, bb.z, bb.w);
                    else mma16816_f16(acc[nb][m], a, bb.x, bb.y);
                }
            }
        }
        fence_reads();
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
}

template <bool GU, class C, class BeforeAct>
__device__ __forceinline__ int produce_item(uint8_t* smem, uint64_t* full, uint64_t* empty,
                                            const TilePlan& P, const SlabWeights& SW,
                                            const void* __restrict__ X, int tile, int rblk,
                                            int& s, uint32_t& ph, int* t3, BeforeAct&& before_act) {
    const int lane = threadIdx.x & 31;
    const int pw = static_cast<int>(threadIdx.x >> 5) - C::CW;
    find_tile<C::TT>(P, tile, t3);
    __syncwarp();
    const int gi = t3[0], e0 = t3[1], n = t3[2];
    __syncwarp();
    if (gi < 0) {
        bar_wait(empty + s, ph ^ 1u);
        if (pw == 0 && lane == 0) {
            *reinterpret_cast<int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT) = -1;
            bar_arrive(full + s);
        }
        cp_arrive(full + s);
        return -1;
    }

    const int32_t slot = P.group_slot[gi];
    const uint8_t* g_base = SW.gate_w + static_cast<size_t>(slot) * SW.gate_slot_bytes;
    const uint8_t* u_base = SW.up_w
        ? (SW.up_w + static_cast<size_t>(slot) * SW.gate_slot_bytes)
        : (g_base + SW.up_off_bytes);
    const uint8_t* d_base = SW.down_w + static_cast<size_t>(slot) * SW.down_slot_bytes;

    const auto rowbase = [&](int r) -> const uint8_t* {
        if constexpr (GU) {
            const bool up = r >= C::ROWS / 2;
            const int i = rblk * (C::ROWS / 2) + (up ? (r - C::ROWS / 2) : r);
            return (up ? u_base : g_base) + static_cast<size_t>(i) * C::ROWB;
        } else {
            return d_base + static_cast<size_t>(rblk * C::ROWS + r) * C::ROWB;
        }
    };
    const auto arow_of = [&](int t) { return GU ? P.tok[e0 + t] : (e0 + t); };

    for (int q = 0; q < C::KC; ++q) {
        bar_wait(empty + s, ph ^ 1u);
        uint8_t* W = smem + s * C::SLOT;
        uint8_t* A = W + C::W_SLOT;
        if (pw == 0 && lane == 0) {
            int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
            hd[0] = gi;
            hd[1] = e0;
            hd[2] = n;
            bar_arrive(full + s);
        }
        constexpr int WP = C::RS / 16;
        constexpr int WN = C::ROWS * WP;
#pragma unroll 4
        for (int id = lane + 32 * pw; id < WN; id += 32 * C::PW) {
            const int r = id / WP, pc = id - r * WP;
            cp_async16(W + r * C::RS + 16 * pc, rowbase(r) + q * C::RS + 16 * pc);
        }
        if (q == 0) before_act(gi);
        if constexpr (GU && C::F32) {
            const float* XF = static_cast<const float*>(X);
            constexpr int FPC = C::KS / 4;
            for (int id = lane + 32 * pw; id < n * FPC; id += 32 * C::PW) {
                const int t = id / FPC, pc = id % FPC;
                cp_async16(A + t * C::AST + (pc >> 2) * kTmaGroupF32 + 16 * (pc & 3),
                           XF + static_cast<size_t>(arow_of(t)) * (C::KC * C::KS) + q * C::KS + 4 * pc);
            }
        } else {
            constexpr int APC = C::KS / 8;
            for (int id = lane + 32 * pw; id < n * APC; id += 32 * C::PW) {
                const int t = id / APC, pc = id % APC;
                cp_async16(A + t * C::AST + 16 * pc,
                           static_cast<const uint16_t*>(X) + static_cast<size_t>(arow_of(t)) * (C::KC * C::KS) +
                           q * C::KS + 8 * pc);
            }
        }
        cp_arrive(full + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
    return gi;
}

template <bool GU, class C>
__device__ __forceinline__ int consume_item(uint8_t* smem, uint64_t* full, uint64_t* empty,
                                            const TilePlan& P, const SlabWeights& SW,
                                            int rblk, int& s, uint32_t& ph,
                                            uint16_t* __restrict__ H, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    bar_wait(full + s, ph);
    const int* hd = reinterpret_cast<const int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT);
    const int gi = hd[0], e0 = hd[1], n = hd[2];
    if (gi < 0) return -1;

    float s0 = 1.0f, s1 = 1.0f;
    if constexpr (GU) {
        const int32_t eid = P.group_expert[gi];
        if (SW.gate_scale) s0 = SW.gate_scale[eid];
        if (SW.up_scale) s1 = SW.up_scale[eid];
    }
    const int pos = GU ? xh_pos(rblk * (C::ROWS / 2) + 8 * w + g) : (rblk * C::ROWS + 16 * w + 2 * g);

    float acc[1][4][4];
    consume_stages<GU, C, 1>(smem, full, empty, s, ph, acc);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t = 2 * c + p;
        if (t >= n) continue;
        if constexpr (GU) {
            const float gv = __fmul_rn(chains(acc[0], p), s0);
            const float uv = __fmul_rn(chains(acc[0], 2 + p), s1);
            const float hv = gated_act(gv, uv, SW.geglu);
            H[static_cast<size_t>(e0 + t) * kFf + pos] = __half_as_ushort(__float2half_rn(hv));
        } else {
            const float2 v = make_float2(chains(acc[0], p), chains(acc[0], 2 + p));
            *reinterpret_cast<float2*>(out + static_cast<size_t>(P.dst[e0 + t]) * kHidden + pos) = v;
        }
    }
    return gi;
}

__global__ void __launch_bounds__(GateUpSmall::NT, 1)
k_nvfp4_gate_up_tma(TilePlan P, SlabWeights SW, const float* __restrict__ X, uint16_t* __restrict__ H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + GateUpSmall::NS * GateUpSmall::SLOT);
    uint64_t* empty = full + GateUpSmall::NS;
    constexpr int nblk = (2 * kFf) / GateUpSmall::ROWS;
    init_bars<GateUpSmall>(full, empty);
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();
    if (static_cast<int>(threadIdx.x >> 5) >= GateUpSmall::CW) {
        int s = 0;
        uint32_t ph = 0;
        __shared__ int t3[GateUpSmall::PW][3];
        const int pw = static_cast<int>(threadIdx.x >> 5) - GateUpSmall::CW;
        for (int item = blockIdx.x;; item += gridDim.x) {
            if (produce_item<true, GateUpSmall>(smem, full, empty, P, SW, X, item / nblk, item % nblk,
                                                s, ph, t3[pw], [](int) {}) < 0)
                break;
        }
        return;
    }
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x;; item += gridDim.x) {
        if (consume_item<true, GateUpSmall>(smem, full, empty, P, SW, item % nblk, s, ph, H, nullptr) < 0)
            break;
    }
#else
    (void)P; (void)SW; (void)X; (void)H;
#endif
}

__global__ void __launch_bounds__(DownSmall::NT, 1)
k_nvfp4_down_tma(TilePlan P, SlabWeights SW, const uint16_t* __restrict__ H, float* __restrict__ parts_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + DownSmall::NS * DownSmall::SLOT);
    uint64_t* empty = full + DownSmall::NS;
    constexpr int nblk = kHidden / DownSmall::ROWS;
    init_bars<DownSmall>(full, empty);
    __syncthreads();
    if (static_cast<int>(threadIdx.x >> 5) >= DownSmall::CW) {
        int s = 0;
        uint32_t ph = 0;
        __shared__ int t3[DownSmall::PW][3];
        const int pw = static_cast<int>(threadIdx.x >> 5) - DownSmall::CW;
        bool waited = false;
        for (int item = blockIdx.x;; item += gridDim.x) {
            if (produce_item<false, DownSmall>(smem, full, empty, P, SW, H, item / nblk, item % nblk,
                                               s, ph, t3[pw], [&](int) {
                                                   if (!waited) {
                                                       pdl_wait();
                                                       waited = true;
                                                   }
                                               }) < 0)
                break;
        }
        if (!waited) pdl_wait();
        pdl_launch_dependents();
        return;
    }
    pdl_wait();
    pdl_launch_dependents();
    int s = 0;
    uint32_t ph = 0;
    for (int item = blockIdx.x;; item += gridDim.x) {
        if (consume_item<false, DownSmall>(smem, full, empty, P, SW, item % nblk, s, ph, nullptr, parts_out) < 0)
            break;
    }
#else
    (void)P; (void)SW; (void)H; (void)parts_out;
#endif
}

// Weighted reduction of resident experts into out[M, H] (writes 0 for all-cold tokens).
__global__ void __launch_bounds__(256)
k_nvfp4_moe_combine(const float* __restrict__ parts, const float* __restrict__ topk_weight,
                    const uint8_t* __restrict__ is_hot, float* __restrict__ out,
                    int hidden, int top_k, bool accumulate_out) {
    pdl_launch_dependents();
    pdl_wait();
    const int tok = blockIdx.y;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = hidden >> 2;
    if (col4 >= n4) return;

    const int route_base = tok * top_k;
    float4 acc = accumulate_out
        ? reinterpret_cast<const float4*>(out + static_cast<size_t>(tok) * hidden)[col4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int r = route_base + k;
        if (!is_hot[r]) continue;
        const float w = topk_weight[r];
        const float4 v = reinterpret_cast<const float4*>(parts + static_cast<size_t>(r) * hidden)[col4];
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
        acc.z = fmaf(v.z, w, acc.z);
        acc.w = fmaf(v.w, w, acc.w);
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(tok) * hidden)[col4] = acc;
}

template <class C>
int persistent_grid(const void* kern, int items) {
    static thread_local int cached_dev = -1;
    static thread_local int resident_blocks = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (cached_dev != dev) {
        int sms = 0, per = 0;
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        (void)cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, C::NT, C::SMEM);
        resident_blocks = sms * (per > 0 ? per : 1);
        cached_dev = dev;
    }
    return items < resident_blocks ? items : resident_blocks;
}

constexpr int max_tiles(int pairs, int groups, int tt) {
    return (pairs + tt - 1) / tt + (pairs < groups ? pairs : groups);
}

}  // namespace

bool nvfp4_moe_tile_supported() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return major == 12;
}

bool try_nvfp4_moe_tile_decode(
    const float* x, const int32_t* topk_idx,
    const void* gate_w, DType gate_type,
    const void* up_w, DType up_type,
    const void* down_w, DType down_type,
    const float* topk_weight, float* out,
    int hidden, int inter, int top_k, int num_experts,
    int resident, int first_expert, bool geglu,
    const float* gate_scale, const float* up_scale,
    const int32_t* expert_to_slot, int rows,
    CudaArena& arena, cudaStream_t stream,
    bool accumulate_out)
{
    if (!nvfp4_moe_tile_supported()) return false;
    if (rows < 1 || rows > 8 || top_k < 1 || top_k > 8 || rows * top_k > kMaxPairs) return false;
    if (hidden != kHidden || inter != kFf || num_experts <= 0 || num_experts > kMaxExperts) return false;
    if (gate_type != DType::NVFP4 || down_type != DType::NVFP4) return false;
    if (up_w && up_type != DType::NVFP4) return false;
    if (!x || !topk_idx || !gate_w || !down_w || !topk_weight || !out) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(gate_w) & 15u) != 0 ||
        (up_w && (reinterpret_cast<uintptr_t>(up_w) & 15u) != 0) ||
        (reinterpret_cast<uintptr_t>(down_w) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0) {
        return false;
    }

    const int n_routes = rows * top_k;
    auto align256 = [](size_t v) { return (v + size_t{255}) & ~size_t{255}; };
    const size_t plan_bytes =
        align256(static_cast<size_t>(num_experts) * sizeof(int32_t)) * 2 +
        align256(static_cast<size_t>(num_experts + 2) * sizeof(int32_t)) +
        align256(sizeof(int32_t)) +
        align256(static_cast<size_t>(n_routes) * sizeof(int32_t)) * 2 +
        align256(static_cast<size_t>(n_routes) * sizeof(uint8_t));
    const size_t h_bytes = align256(static_cast<size_t>(n_routes) * kFf * sizeof(uint16_t));
    const size_t parts_bytes = align256(static_cast<size_t>(n_routes) * kHidden * sizeof(float));
    const size_t total_need = plan_bytes + h_bytes + parts_bytes;
    if (align256(arena.used()) + total_need > arena.capacity()) return false;

    auto rewind = arena.scoped_rewind();
    TilePlan P{};
    P.group_slot = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    P.group_expert = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(num_experts) * sizeof(int32_t)));
    P.group_start = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(num_experts + 2) * sizeof(int32_t)));
    P.n_groups = static_cast<int32_t*>(arena.alloc(sizeof(int32_t)));
    P.dst = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(n_routes) * sizeof(int32_t)));
    P.tok = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(n_routes) * sizeof(int32_t)));
    P.is_hot = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(n_routes) * sizeof(uint8_t)));
    auto* H = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(n_routes) * kFf * sizeof(uint16_t)));
    auto* parts = static_cast<float*>(arena.alloc(static_cast<size_t>(n_routes) * kHidden * sizeof(float)));

    constexpr size_t gu_rowb = (kHidden / 64) * 36;
    constexpr size_t d_rowb = (kFf / 64) * 36;
    SlabWeights SW{};
    SW.gate_w = static_cast<const uint8_t*>(gate_w);
    SW.up_w = static_cast<const uint8_t*>(up_w);
    SW.down_w = static_cast<const uint8_t*>(down_w);
    SW.gate_scale = gate_scale;
    SW.up_scale = up_scale;
    SW.up_off_bytes = up_w ? 0 : (static_cast<size_t>(kFf) * gu_rowb);
    SW.gate_slot_bytes = (up_w ? 1 : 2) * static_cast<size_t>(kFf) * gu_rowb;
    SW.down_slot_bytes = static_cast<size_t>(kHidden) * d_rowb;
    SW.geglu = geglu;

    PdlScope pdl(true, /*first_plain=*/true);
    launch_pdl(k_nvfp4_moe_plan, dim3(1), dim3(256), 0, stream,
               topk_idx, n_routes, top_k, num_experts, first_expert, resident, expert_to_slot, P);

    const int gu_items = max_tiles(n_routes, num_experts, GateUpSmall::TT) * ((2 * kFf) / GateUpSmall::ROWS);
    const int gu_grid = persistent_grid<GateUpSmall>(reinterpret_cast<const void*>(k_nvfp4_gate_up_tma), gu_items);
    launch_pdl(k_nvfp4_gate_up_tma, dim3(static_cast<unsigned>(gu_grid)), dim3(GateUpSmall::NT),
               static_cast<size_t>(GateUpSmall::SMEM), stream, P, SW, x, H);

    const int d_items = max_tiles(n_routes, num_experts, DownSmall::TT) * (kHidden / DownSmall::ROWS);
    const int d_grid = persistent_grid<DownSmall>(reinterpret_cast<const void*>(k_nvfp4_down_tma), d_items);
    launch_pdl(k_nvfp4_down_tma, dim3(static_cast<unsigned>(d_grid)), dim3(DownSmall::NT),
               static_cast<size_t>(DownSmall::SMEM), stream, P, SW, H, parts);

    const dim3 comb_grid(static_cast<unsigned>(((kHidden / 4) + 255) / 256), static_cast<unsigned>(rows));
    launch_pdl(k_nvfp4_moe_combine, comb_grid, dim3(256), 0, stream,
               parts, topk_weight, P.is_hot, out, kHidden, top_k, accumulate_out);

    return true;
}

namespace {

__constant__ float kZcFp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ __forceinline__ float zc_dot_block64_regs(const uint32_t b[9], const float* xt) {
    const uint32_t s_word = b[0];
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float s = codec_detail::nvfp4_scale(static_cast<uint8_t>((s_word >> (g * 8)) & 0xffu));
        const uint32_t p0 = b[1 + g * 2];
        const uint32_t p1 = b[2 + g * 2];
        const float4 x0 = reinterpret_cast<const float4*>(xt + g * 16)[0];
        const float4 x1 = reinterpret_cast<const float4*>(xt + g * 16)[1];
        const float4 x2 = reinterpret_cast<const float4*>(xt + g * 16)[2];
        const float4 x3 = reinterpret_cast<const float4*>(xt + g * 16)[3];
        float sum = 0.0f;
        sum = fmaf(kZcFp4[(p0 >> 0) & 15], x0.x, sum);
        sum = fmaf(kZcFp4[(p0 >> 8) & 15], x0.y, sum);
        sum = fmaf(kZcFp4[(p0 >> 16) & 15], x0.z, sum);
        sum = fmaf(kZcFp4[(p0 >> 24) & 15], x0.w, sum);
        sum = fmaf(kZcFp4[(p1 >> 0) & 15], x1.x, sum);
        sum = fmaf(kZcFp4[(p1 >> 8) & 15], x1.y, sum);
        sum = fmaf(kZcFp4[(p1 >> 16) & 15], x1.z, sum);
        sum = fmaf(kZcFp4[(p1 >> 24) & 15], x1.w, sum);
        sum = fmaf(kZcFp4[(p0 >> 4) & 15], x2.x, sum);
        sum = fmaf(kZcFp4[(p0 >> 12) & 15], x2.y, sum);
        sum = fmaf(kZcFp4[(p0 >> 20) & 15], x2.z, sum);
        sum = fmaf(kZcFp4[(p0 >> 28) & 15], x2.w, sum);
        sum = fmaf(kZcFp4[(p1 >> 4) & 15], x3.x, sum);
        sum = fmaf(kZcFp4[(p1 >> 12) & 15], x3.y, sum);
        sum = fmaf(kZcFp4[(p1 >> 20) & 15], x3.z, sum);
        sum = fmaf(kZcFp4[(p1 >> 28) & 15], x3.w, sum);
        acc = fmaf(s, sum, acc);
    }
    return acc;
}

__device__ __forceinline__ float zc_activate(float g, float u, bool geglu, float gs, float us) {
    g *= gs;
    u *= us;
    if (geglu) {
        return (0.5f * g) * (1.0f + tanhf(0.7978845608f * g * (1.0f + 0.044715f * g * g))) * u;
    }
    return (g / (1.0f + __expf(-g))) * u;
}

// Each warp processes 1 output row (1152 bytes = 72 uint4s = 32 BlockNvfp4 blocks)
// of gate and up for all tokens routed to that cold expert, overlapping the Up
// PCIe vector loads with Gate register dot-product computation.
__global__ void __launch_bounds__(256)
k_nvfp4_zc_gate_up(const MoeZcPlan* __restrict__ P,
                   const uint8_t* const* __restrict__ d_pin_gate_ptrs,
                   const uint8_t* const* __restrict__ d_pin_up_ptrs,
                   size_t up_off_bytes,
                   const float* __restrict__ x,
                   const float* __restrict__ gate_scale,
                   const float* __restrict__ up_scale,
                   bool geglu,
                   float* __restrict__ H_out) {
    const int n_groups = P->n_groups;
    if (n_groups <= 0) return;

    __shared__ uint4 s_row[8][72];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * 8;
    const int warp_id = blockIdx.x * 8 + warp_in_cta;
    const int total_items = n_groups * kFf;
    uint4* my_smem = s_row[warp_in_cta];
    const uint32_t* my_blk_u32 = reinterpret_cast<const uint32_t*>(my_smem) + lane * 9;

    for (int item = warp_id; item < total_items; item += total_warps) {
        const int g = item / kFf;
        const int row = item % kFf;
        const int e = P->group_expert[g];
        const int beg = P->group_start[g];
        const int end = P->group_start[g + 1];
        const int cnt = end - beg;
        const int n_t = cnt < 8 ? cnt : 8;
        const uint8_t* g_base = d_pin_gate_ptrs[e];
        const uint8_t* u_base = d_pin_up_ptrs ? d_pin_up_ptrs[e] : (g_base + up_off_bytes);
        const uint4* g_row = reinterpret_cast<const uint4*>(g_base + static_cast<size_t>(row) * 1152);
        const uint4* u_row = reinterpret_cast<const uint4*>(u_base + static_cast<size_t>(row) * 1152);
        const float gs = gate_scale ? gate_scale[e] : 1.0f;
        const float us = up_scale ? up_scale[e] : 1.0f;

        // 1. Coalesced PCIe read of Gate row (72 uint4s = 1152 B).
        my_smem[lane] = __ldg(g_row + lane);
        my_smem[lane + 32] = __ldg(g_row + lane + 32);
        if (lane < 8) my_smem[lane + 64] = __ldg(g_row + lane + 64);
        __syncwarp();

        uint32_t gb[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) gb[k] = my_blk_u32[k];
        __syncwarp();

        // 2. Issue Up row PCIe reads now so they fly in parallel with Gate compute.
        const uint4 u0 = __ldg(u_row + lane);
        const uint4 u1 = __ldg(u_row + lane + 32);
        uint4 u2{};
        if (lane < 8) u2 = __ldg(u_row + lane + 64);

        float g_vals[8];
        for (int t = 0; t < n_t; ++t) {
            const int tok = P->tok[beg + t];
            float v = zc_dot_block64_regs(gb, x + static_cast<size_t>(tok) * kHidden + lane * 64);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            g_vals[t] = v;
        }

        // 3. Land Up row into smem and compute Up + GLU activation.
        my_smem[lane] = u0;
        my_smem[lane + 32] = u1;
        if (lane < 8) my_smem[lane + 64] = u2;
        __syncwarp();

        uint32_t ub[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) ub[k] = my_blk_u32[k];
        __syncwarp();

        for (int t = 0; t < n_t; ++t) {
            const int tok = P->tok[beg + t];
            float v = zc_dot_block64_regs(ub, x + static_cast<size_t>(tok) * kHidden + lane * 64);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                const int r_idx = P->dst[beg + t];
                H_out[static_cast<size_t>(r_idx) * kFf + row] = zc_activate(g_vals[t], v, geglu, gs, us);
            }
        }
    }
}

// Each warp processes 4 consecutive down rows (4 * 288 B = 1152 B = 72 uint4s = 32 BlockNvfp4 blocks)
// with software-pipelined PCIe prefetch of the next quad overlapped with current compute.
__global__ void __launch_bounds__(256)
k_nvfp4_zc_down(const MoeZcPlan* __restrict__ P,
                const uint8_t* const* __restrict__ d_pin_down_ptrs,
                const float* __restrict__ H_in,
                float* __restrict__ parts_out) {
    const int n_groups = P->n_groups;
    if (n_groups <= 0) return;

    __shared__ uint4 s_quad[8][72];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 3;   // 0..3
    const int blk_in_row = lane & 7; // 0..7
    const int total_warps = gridDim.x * 8;
    const int warp_id = blockIdx.x * 8 + warp_in_cta;
    constexpr int kRowQuads = kHidden / 4; // 512
    const int total_items = n_groups * kRowQuads;
    if (warp_id >= total_items) return;
    uint4* my_smem = s_quad[warp_in_cta];
    const uint32_t* my_blk_u32 = reinterpret_cast<const uint32_t*>(my_smem) + lane * 9;

    auto load_quad = [&](int item, uint4& q0, uint4& q1, uint4& q2) {
        const int g = item / kRowQuads;
        const int quad = item % kRowQuads;
        const int e = P->group_expert[g];
        const uint4* d_quad = reinterpret_cast<const uint4*>(
            d_pin_down_ptrs[e] + static_cast<size_t>(quad) * 1152);
        q0 = __ldg(d_quad + lane);
        q1 = __ldg(d_quad + lane + 32);
        if (lane < 8) q2 = __ldg(d_quad + lane + 64);
    };

    uint4 q0{}, q1{}, q2{};
    load_quad(warp_id, q0, q1, q2);

    for (int item = warp_id; item < total_items; item += total_warps) {
        my_smem[lane] = q0;
        my_smem[lane + 32] = q1;
        if (lane < 8) my_smem[lane + 64] = q2;
        __syncwarp();

        uint32_t db[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) db[k] = my_blk_u32[k];
        __syncwarp();

        const int next_item = item + total_warps;
        if (next_item < total_items) load_quad(next_item, q0, q1, q2);

        const int g = item / kRowQuads;
        const int row_base = (item % kRowQuads) * 4;
        const int beg = P->group_start[g];
        const int end = P->group_start[g + 1];
        const int cnt = end - beg;
        const int n_t = cnt < 8 ? cnt : 8;

        for (int t = 0; t < n_t; ++t) {
            const int r_idx = P->dst[beg + t];
            float v = zc_dot_block64_regs(db, H_in + static_cast<size_t>(r_idx) * kFf + blk_in_row * 64);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (blk_in_row == 0) {
                parts_out[static_cast<size_t>(r_idx) * kHidden + row_base + sub_row] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_nvfp4_zc_combine(const MoeZcPlan* __restrict__ P,
                   const float* __restrict__ parts,
                   const float* __restrict__ topk_weight,
                   float* __restrict__ out,
                   int top_k, bool accumulate_out) {
    if (P->n_groups <= 0) return;
    const int tok = blockIdx.y;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int n4 = kHidden >> 2;
    if (col4 >= n4) return;

    const int route_base = tok * top_k;
    float4 acc = accumulate_out
        ? reinterpret_cast<const float4*>(out + static_cast<size_t>(tok) * kHidden)[col4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int r = route_base + k;
        if (!P->is_zc[r]) continue;
        const float w = topk_weight[r];
        const float4 v = reinterpret_cast<const float4*>(parts + static_cast<size_t>(r) * kHidden)[col4];
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
        acc.z = fmaf(v.z, w, acc.z);
        acc.w = fmaf(v.w, w, acc.w);
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(tok) * kHidden)[col4] = acc;
}

}  // namespace

bool launch_nvfp4_moe_zerocopy(
    const float* x, const float* topk_weight,
    const uint8_t* const* d_pin_gate_ptrs,
    const uint8_t* const* d_pin_up_ptrs,
    const uint8_t* const* d_pin_down_ptrs,
    size_t up_off_bytes,
    float* out,
    int hidden, int inter, int top_k, int rows, bool geglu,
    const float* gate_scale, const float* up_scale,
    const MoeZcPlan* d_plan,
    CudaArena& arena, cudaStream_t stream,
    bool accumulate_out)
{
    if (!x || !topk_weight || !d_pin_gate_ptrs || !d_pin_down_ptrs || !out || !d_plan) return false;
    if (hidden != kHidden || inter != kFf || rows < 1 || rows > 8 || top_k < 1 || top_k > 8) return false;
    const int n_routes = rows * top_k;
    if (n_routes > kMoeZcMaxRoutes) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(out) & 15u) != 0) return false;

    auto align256 = [](size_t v) { return (v + size_t{255}) & ~size_t{255}; };
    const size_t h_bytes = align256(static_cast<size_t>(n_routes) * kFf * sizeof(float));
    const size_t parts_bytes = align256(static_cast<size_t>(n_routes) * kHidden * sizeof(float));
    if (align256(arena.used()) + h_bytes + parts_bytes > arena.capacity()) return false;

    auto rewind = arena.scoped_rewind();
    auto* H_buf = static_cast<float*>(arena.alloc(static_cast<size_t>(n_routes) * kFf * sizeof(float)));
    auto* parts = static_cast<float*>(arena.alloc(static_cast<size_t>(n_routes) * kHidden * sizeof(float)));

    static thread_local int cached_dev = -1;
    static thread_local int cached_blocks = 184;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev != cached_dev) {
        int sms = 46;
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cached_blocks = std::max(64, sms * 4);
        cached_dev = dev;
    }

    k_nvfp4_zc_gate_up<<<static_cast<unsigned>(cached_blocks), 256, 0, stream>>>(
        d_plan, d_pin_gate_ptrs, d_pin_up_ptrs, up_off_bytes,
        x, gate_scale, up_scale, geglu, H_buf);
    k_nvfp4_zc_down<<<static_cast<unsigned>(cached_blocks), 256, 0, stream>>>(
        d_plan, d_pin_down_ptrs, H_buf, parts);
    const dim3 comb_grid(static_cast<unsigned>(((kHidden / 4) + 255) / 256), static_cast<unsigned>(rows));
    k_nvfp4_zc_combine<<<comb_grid, 256, 0, stream>>>(
        d_plan, parts, topk_weight, out, top_k, accumulate_out);
    return true;
}

}  // namespace fusionrt::cuda_ops
