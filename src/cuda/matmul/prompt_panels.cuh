#pragma once
#include "prompt_panels.h"
#include "weight_tiles.cuh"

namespace fusionrt::cuda_ops {
namespace {
// One K128 segment per row, in the format consumed by ldmatrix. Quantized
// weights and input rows share this representation. A single bulk copy
// stages both int8 codes and their four independent FP32 scales per row.
template<int Rows, int Groups = 4> struct alignas(16) PromptTile {
    static_assert(Groups == 4);
    unsigned code[Rows][32];
    float scale[Rows][4];

    __device__ __forceinline__ float scale_at(int r, int g) const { return scale[r][g]; }

    __device__ __forceinline__ const unsigned* vec(int row, int segment) const {
        return &code[row][4 * (segment ^ (row & 7))];
    }
};
static_assert(sizeof(PromptTile<64>) == 9216);
// Two K32 dots per stage instead of four. Keeping codes in column
// planes lets each half-warp read adjacent uint4s for ldmatrix.
template<int R> struct alignas(16) PromptTile<R, 2> {
    uint4 code[4][R];
    float scale[2][R];
    __device__ __forceinline__ const unsigned* vec(int row, int segment) const {
        return reinterpret_cast<const unsigned*>(&code[segment][row]);
    }
    __device__ __forceinline__ float scale_at(int r, int g) const { return scale[g][r]; }
};
static_assert(sizeof(PromptTile<64,2>) == 4608);


// Eight lanes quantize 32 floats. Match store_q8_1x4's scale, rounding
// and masking. Both panel formats omit the unused affine correction.
template<int Rows, int G>
__device__ __forceinline__ void write_activation(PromptTile<Rows, G>& panel, int row, float4 v) {
    const int lane = threadIdx.x & 31;
    const unsigned mask = 255u << (lane & ~7);
    const int peak = max(max(__float_as_int(fabsf(v.x)), __float_as_int(fabsf(v.y))),
                         max(__float_as_int(fabsf(v.z)), __float_as_int(fabsf(v.w))));
    const float a = __int_as_float(__reduce_max_sync(mask, peak));
    const float mul = a > 0.f ? __fdividef(127.f, a) : 0.f;
    const auto code = [=](float f){ return static_cast<unsigned>(__float2int_rn(f * mul)) & 255u; };
    const unsigned packed = code(v.x) | (code(v.y)<<8) | (code(v.z)<<16) | (code(v.w)<<24);
    const int column = lane % (8 * G);
    if constexpr (G == 2) {
        reinterpret_cast<unsigned*>(&panel.code[column / 4][row])[column % 4] = packed;
        if (column % 8 == 0) panel.scale[column / 8][row] = a * (1.f / 127.f);
    } else {
        panel.code[row][column ^ ((row & 7) * 4)] = packed;
        if (column % 8 == 0) panel.scale[row][column / 8] = a * (1.f / 127.f);
    }
}

template<int Rows,bool Write>
__global__ void pack_normalized_residual_bf16(uint16_t* __restrict__ res, const float* __restrict__ weight,
                          const float* __restrict__ last, const float* __restrict__ inject,
                          float* __restrict__ inverse, PromptTile<Rows>* __restrict__ panels, float eps) {
    __shared__ float red[32];
    const int group = blockIdx.x, row = group / 4, channel = group % 4;
    const int tid = threadIdx.x;
    auto* dst = reinterpret_cast<uint2*>(res) + group * 512;
    const auto* norm = reinterpret_cast<const float4*>(weight) + channel * 512;
    float square = 0.f;
    float4 saved[2];
    float coeff = 0.f;
    if constexpr(Write) coeff = 2.f / (1.f + expf(-inject[group]));
    #pragma unroll
    for(int i = 0; i < 2; ++i) {
        const int pos = tid + 256*i;
        const uint2 u = dst[pos];
        float4 v = make_float4(
            __uint_as_float((u.x & 0xffffu) << 16),
            __uint_as_float(u.x & 0xffff0000u),
            __uint_as_float((u.y & 0xffffu) << 16),
            __uint_as_float(u.y & 0xffff0000u));
        if constexpr(Write) {
            const auto b = reinterpret_cast<const float4*>(last)[row * 512 + pos];
            v.x = fmaf(b.x,coeff,v.x);
            v.y = fmaf(b.y,coeff,v.y);
            v.z = fmaf(b.z,coeff,v.z);
            v.w = fmaf(b.w,coeff,v.w);
            const uint2 nu = make_uint2(gr_f32x2_to_bf16x2_rn(v.x, v.y), gr_f32x2_to_bf16x2_rn(v.z, v.w));
            dst[pos] = nu;
            v = make_float4(
                __uint_as_float((nu.x & 0xffffu) << 16),
                __uint_as_float(nu.x & 0xffff0000u),
                __uint_as_float((nu.y & 0xffffu) << 16),
                __uint_as_float(nu.y & 0xffff0000u));
        }
        saved[i] = v;
        square += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    const float s = rsqrtf(block_reduce_sum(square, red) / 2048.f + eps);
    if (!tid) inverse[group] = s;
    #pragma unroll
    for(int i = 0; i < 2; ++i) {
        const int pos = tid + 256*i;
        const auto v = saved[i], w = norm[pos];
        auto& panel = panels[(row / Rows) * 64 + channel * 16 + pos / 32];
        write_activation(panel, row % Rows, make_float4(v.x*s*w.x,v.y*s*w.y,v.z*s*w.z,v.w*s*w.w));
    }
}

template<int Rows,bool Write>
__global__ void pack_normalized_residual(float* __restrict__ res, const float* __restrict__ weight,
                          const float* __restrict__ last, const float* __restrict__ inject,
                          float* __restrict__ inverse, PromptTile<Rows>* __restrict__ panels, float eps) {
    __shared__ float red[32];
    const int group = blockIdx.x, row = group / 4, channel = group % 4;
    const int tid = threadIdx.x;
    auto* dst = reinterpret_cast<float4*>(res) + group * 512;
    const auto* norm = reinterpret_cast<const float4*>(weight) + channel * 512;
    float square = 0.f;
    float4 saved[2];
    float coeff = 0.f;
    if constexpr(Write) coeff = 2.f / (1.f + expf(-inject[group]));
    #pragma unroll
    for(int i = 0; i < 2; ++i) {
        const int pos = tid + 256*i;
        float4 v = dst[pos];
        if constexpr(Write) {
            const auto b = reinterpret_cast<const float4*>(last)[row * 512 + pos];
            v.x = fmaf(b.x,coeff,v.x);
            v.y = fmaf(b.y,coeff,v.y);
            v.z = fmaf(b.z,coeff,v.z);
            v.w = fmaf(b.w,coeff,v.w);
            dst[pos] = v;
        }
        saved[i] = v;
        square += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    const float s = rsqrtf(block_reduce_sum(square, red) / 2048.f + eps);
    if (!tid) inverse[group] = s;
    #pragma unroll
    for(int i = 0; i < 2; ++i) {
        const int pos = tid + 256*i;
        const auto v = saved[i], w = norm[pos];
        auto& panel = panels[(row / Rows) * 64 + channel * 16 + pos / 32];
        write_activation(panel, row % Rows, make_float4(v.x*s*w.x,v.y*s*w.y,v.z*s*w.z,v.w*s*w.w));
    }
}

// Expand one signed weight group per thread, keeping its original FP16 scale.
template<int R, class Src, int G>
__global__ void pack_prompt_tiles(const Src* src, PromptTile<R,G>* dst, int n, int panels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int sub = i % (G*panels), r = i / (G*panels);
    if (r >= ((n+R-1)/R)*R) return;
    const int row = r % R;
    auto& tile = dst[(r/R)*panels + sub/G];
    uint4 lo{}, hi{};
    float scale=0.f;
    if (r<n) {
        if constexpr (std::is_same_v<Src, BlockQ8_A>) {
            const auto& w = src[i / 8];
            const auto* v = reinterpret_cast<const uint4*>(w.qs) + (i & 7) * 2;
            lo = v[0];
            hi = v[1];
            scale = half_bits_to_f32(w.d[i & 7]);
        } else {
            const auto& w = src[i/8];
            const auto u = reinterpret_cast<const uint4*>(w.qs)[i&7];
            lo=make_uint4(mmq_signed_q4(u.x),mmq_signed_q4(u.y),mmq_signed_q4(u.z),mmq_signed_q4(u.w));
            hi=make_uint4(mmq_signed_q4(u.x>>4),mmq_signed_q4(u.y>>4),mmq_signed_q4(u.z>>4),mmq_signed_q4(u.w>>4));
            scale=half_bits_to_f32(w.d[i&7]);
        }
    }
    if constexpr (G == 2) {
        tile.code[2 * (sub & 1)][row] = lo;
        tile.code[2 * (sub & 1) + 1][row] = hi;
        tile.scale[sub & 1][row] = scale;
    } else {
        auto* values = reinterpret_cast<uint4*>(tile.code[row]);
        const int at = ((sub&3)*2) ^ (row&7);
        values[at]=lo;
        values[at^1]=hi;
        tile.scale[row][sub&3]=scale;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ int4 prompt_mma_s8(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    int4 c;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    return c;
}

using PromptBarrier = unsigned long long;
__device__ __forceinline__ unsigned smem_address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
template<class R>
__device__ __forceinline__ void copy_tile(R* dst, const R* src, unsigned barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_address(dst)), "l"(src), "r"(static_cast<unsigned>(sizeof(*src))), "r"(barrier) : "memory");
}
template<class M,class N>
__device__ __forceinline__ void fetch_tiles(M* a, N* b,
                                         const M* x, const N* w,
                                         unsigned barrier) {
    const unsigned bytes = sizeof(*x)+sizeof(*w);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(barrier), "r"(bytes) : "memory");
    copy_tile(a,x,barrier);
    copy_tile(b,w,barrier);
}
__device__ __forceinline__ void wait_tiles(unsigned barrier, int parity) {
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                     " selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready) : "r"(barrier), "r"(parity) : "memory");
    } while (!ready);
}

#endif

// On D=8192 hyper-connection projections the narrow N dimension calls
// for 64x64 tiles. The recurrent input uses 64x128 with half the
// depth: three double-buffered blocks now fit per SM on SM120.
template<int M, int N, int RowWarps, int G = 4>
__global__ __launch_bounds__(RowWarps * (N / 32) * 32, G == 2 ? 3 : 1)
void project_tiles(const PromptTile<M,G>* __restrict__ x, const PromptTile<N,G>* __restrict__ w,
               float* __restrict__ y, int n, int panels) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    static_assert(M % (RowWarps * 16) == 0 && N % 32 == 0);
    constexpr int wm = M / (RowWarps * 16), wn = 4;
    extern __shared__ __align__(16) unsigned char ring[];
    auto* a = reinterpret_cast<PromptTile<M,G>*>(ring);
    auto* b = reinterpret_cast<PromptTile<N,G>*>(a+2);
    __shared__ PromptBarrier bar[2];
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int row0=(warp/(N/32))*(M/RowWarps), col0=(warp%(N/32))*32;
    const int group=lane/4, word=lane%4;
    x += blockIdx.y * panels; w += blockIdx.x * panels;
    float4 result[wm][wn] = {};
    if (!threadIdx.x) {
        #pragma unroll
        for(int j=0;j<2;++j)
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(smem_address(bar+j)) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fetch_tiles(a,b,x,w,smem_address(bar));
    }
    #pragma unroll 1
    for(int p=0;p<panels;++p) {
        const int s=p&1;
        if (!threadIdx.x) wait_tiles(smem_address(bar+s),(p/2)&1);
        // Publishes the current stage AND prevents overwriting any live
        // reader of the previous stage before every warp finishes.
        __syncthreads();
        if (!threadIdx.x && p+1<panels) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            fetch_tiles(a+(1-s),b+(1-s),x+p+1,w+p+1,smem_address(bar+(1-s)));
        }
        #pragma unroll
        for (int t=0;t<G;++t) {
            uint2 bv[wn];
            #pragma unroll
            for (int j=0;j<wn;j+=2) {
                const int r = col0 + j*8 + lane%8 + (lane/16)*8;
                const auto q = mmq_load_a(b[s].vec(r,2*t + (lane/8)%2));
                bv[j]=make_uint2(q.x,q.y);
                bv[j+1]=make_uint2(q.z,q.w);
            }
            #pragma unroll
            for(int i=0;i<wm;++i) {
                const int r=row0+16*i;
                const auto av=mmq_load_a(a[s].vec(r+lane%16,2*t+lane/16));
                const float d0=a[s].scale_at(r+group,t),d1=a[s].scale_at(r+group+8,t);
                #pragma unroll
                for(int j=0;j<wn;++j) {
                    const int c=col0+j*8+2*word;
                    const float e0=b[s].scale_at(c,t),e1=b[s].scale_at(c+1,t);
                    const int4 q=prompt_mma_s8(av.x,av.y,av.z,av.w,bv[j].x,bv[j].y);
                    auto& z=result[i][j];
                    z.x=fmaf(d0*e0,q.x,z.x);z.y=fmaf(d0*e1,q.y,z.y);
                    z.z=fmaf(d1*e0,q.z,z.z);z.w=fmaf(d1*e1,q.w,z.w);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<wm;++i) {
        const int row=blockIdx.y*M+row0+16*i+group;
        #pragma unroll
        for(int j=0;j<wn;++j) {
            const int col=blockIdx.x*N+col0+8*j+2*word;
            if(col<n) {
                const auto z=result[i][j];
                *reinterpret_cast<float2*>(y+row*n+col)=make_float2(z.x,z.y);
                *reinterpret_cast<float2*>(y+(row+8)*n+col)=make_float2(z.z,z.w);
            }
        }
    }
#endif
}
using RecurrentInput = PromptTile<64, 2>;
using RecurrentWeight = PromptTile<128, 2>;
constexpr int kInputPanels = 2048 / 64;
static_assert(sizeof(RecurrentWeight) * kInputPanels == q4_panel_bytes(128));
static_assert(sizeof(RecurrentInput) * kInputPanels * 16 == q4_panel_bytes(1024));

__global__ void quantize_recurrent_input(const float4* x, RecurrentInput* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / 512;
    auto& panel = dst[(row / 64) * kInputPanels + (i % 512) / 16];
    write_activation(panel, row % 64, x[i]);
}
}  // namespace

cudaError_t prepare_q4_panel(const BlockQ4_A* weight, void* panel, int n, cudaStream_t stream) {
    if (!weight || !panel || n != 12352) return cudaErrorInvalidValue;
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, project_tiles<64, 128, 1, 2>);
    if (status != cudaSuccess) return status;
    if (attr.binaryVersion < 90) return cudaErrorNotSupported;
    pack_prompt_tiles<<<((n + 127) / 128) * kInputPanels, 256, 0, stream>>>(
        weight, static_cast<RecurrentWeight*>(panel), n, kInputPanels);
    return cudaGetLastError();
}

cudaError_t project_q4_panel(const float* raw, void* activation, const void* panel,
                             float* out, int n, cudaStream_t stream) {
    auto* x = static_cast<RecurrentInput*>(activation);
    quantize_recurrent_input<<<1024 * 512 / 256, 256, 0, stream>>>(reinterpret_cast<const float4*>(raw), x);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    constexpr size_t bytes = 2 * (sizeof(RecurrentInput) + sizeof(RecurrentWeight));
    project_tiles<64, 128, 1, 2><<<dim3((n + 127) / 128, 16), 128, bytes, stream>>>(
        x, static_cast<const RecurrentWeight*>(panel), out, n, kInputPanels);
    return cudaGetLastError();
}

void prepare_hc_down_panel(const void* down, void* panel, cudaStream_t stream) {
    using Tile = PromptTile<64>;
    constexpr int outputs = 260, panels = 8192 / 128, padded = ((outputs + 63) / 64) * 64;
    static_assert((padded / 64) * panels * sizeof(Tile) == hc_down_panel_bytes());
    pack_prompt_tiles<<<padded, 256, 0, stream>>>(
        static_cast<const BlockQ8_A*>(down), static_cast<Tile*>(panel), outputs, panels);
}

void hc_prompt_bulk(float* residual, const float* norm, const float* previous,
                    const void* down, const void* up, float* mixed, float* inject, float eps,
                    float* inverse, float* raw, void* low, void* workspace, cudaStream_t stream,
                    const void* packed_down) {
    using Tile = PromptTile<64>;
    constexpr int rows = 1024, outputs = 260, groups = 4;
    constexpr int panels = 8192 / 128, padded = ((outputs + 63) / 64) * 64;
    constexpr int inputs = rows / 64 * panels;
    static_assert((inputs + padded / 64 * panels) * sizeof(Tile) <= rows * 256 * sizeof(BlockQ8_1));
    auto* activation = static_cast<Tile*>(workspace);
    const Tile* weight = static_cast<const Tile*>(packed_down);
    if (!weight) {
        auto* weight_mut = activation + inputs;
        pack_prompt_tiles<<<padded, 256, 0, stream>>>(static_cast<const BlockQ8_A*>(down), weight_mut, outputs, panels);
        weight = weight_mut;
    }
    if (previous)
        pack_normalized_residual<64, true><<<rows * groups, 256, 0, stream>>>(
            residual, norm, previous, inject, inverse, activation, eps);
    else
        pack_normalized_residual<64, false><<<rows * groups, 256, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse, activation, eps);
    project_tiles<64, 64, 2><<<dim3(padded / 64, rows / 64), 128, 4 * sizeof(Tile), stream>>>(
        activation, weight, raw, outputs, panels);
    hc_scale_silu_pack_q8_1(raw, low, inject, rows, groups, 256, false, stream);
    hc_up_mmq_q8_a(low, up, {residual, norm, inverse, nullptr}, mixed, rows, 2048, stream);
}

void hc_prompt_bulk_bf16(uint16_t* residual, const float* norm, const float* previous,
                         const void* down, const void* up, float* mixed, float* inject, float eps,
                         float* inverse, float* raw, void* low, void* workspace, cudaStream_t stream,
                         const void* packed_down) {
    using Tile = PromptTile<64>;
    constexpr int rows = 1024, outputs = 260, groups = 4;
    constexpr int panels = 8192 / 128, padded = ((outputs + 63) / 64) * 64;
    constexpr int inputs = rows / 64 * panels;
    static_assert((inputs + padded / 64 * panels) * sizeof(Tile) <= rows * 256 * sizeof(BlockQ8_1));
    auto* activation = static_cast<Tile*>(workspace);
    const Tile* weight = static_cast<const Tile*>(packed_down);
    if (!weight) {
        auto* weight_mut = activation + inputs;
        pack_prompt_tiles<<<padded, 256, 0, stream>>>(static_cast<const BlockQ8_A*>(down), weight_mut, outputs, panels);
        weight = weight_mut;
    }
    if (previous)
        pack_normalized_residual_bf16<64, true><<<rows * groups, 256, 0, stream>>>(
            residual, norm, previous, inject, inverse, activation, eps);
    else
        pack_normalized_residual_bf16<64, false><<<rows * groups, 256, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse, activation, eps);
    project_tiles<64, 64, 2><<<dim3(padded / 64, rows / 64), 128, 4 * sizeof(Tile), stream>>>(
        activation, weight, raw, outputs, panels);
    hc_scale_silu_pack_q8_1(raw, low, inject, rows, groups, 256, false, stream);
    hc_up_mmq_q8_a(low, up, {nullptr, norm, inverse, residual}, mixed, rows, 2048, stream);
}

}  // namespace fusionrt::cuda_ops
