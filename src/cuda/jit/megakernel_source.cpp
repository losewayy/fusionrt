#include "megakernel_jit.h"
#include "decode_primitives.h"
#include "../sequence/flash_attention.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/cuda_context.h"

#include <sstream>

namespace fusionrt::cuda_jit {
namespace {

constexpr auto q6_vector_load = R"JIT(    const auto* aligned = reinterpret_cast<const uint2*>(address & ~7ull);
    const auto a = __ldg(aligned), b = __ldg(aligned + 1), c = __ldg(aligned + 2);
    const bool odd_word = (address & 4) != 0;
    const unsigned shift = (address & 2) * 8;
    return {{__funnelshift_r(odd_word ? a.y : a.x, odd_word ? b.x : a.y, shift),
             __funnelshift_r(odd_word ? b.x : a.y, odd_word ? b.y : b.x, shift),
             __funnelshift_r(odd_word ? b.y : b.x, odd_word ? c.x : b.y, shift),
             __funnelshift_r(odd_word ? c.x : b.y, odd_word ? c.y : c.x, shift)}};
)JIT";

constexpr auto kernel_source = R"JIT(
struct Matrix { const U8* data; int type; };
struct Layer {
    Matrix q,k,v,out,gate,up,down;
    const float *attn_norm, *q_norm, *k_norm, *mlp_norm;
    U8** pages;
};
struct Step {
    const Layer* layers;
    const U8 *embedding, *head;
    const float *final_norm, *rope;
    float *hidden, *logits, *projection, *partials;
    Q8* activation;
    unsigned* barrier;
    int *token, *position, *kv_length, *invalid;
    int history_capacity, greedy;
    float eps;
};
static_assert(sizeof(Layer) == LAYER_ABI && sizeof(Step) == STEP_ABI, "megakernel ABI");
constexpr int warps = THREADS / 32;
constexpr int q_width = NQ * HD, kv_width = NKV * HD;
constexpr U64 plane_elements = U64(PAGE) * NKV * HD;
constexpr U64 plane_bytes = KV_Q8 ? plane_elements * 17 / 16 : plane_elements * 2;
constexpr int partial_stride = HD + 2;
__device__ __forceinline__ float negative_inf() { return __int_as_float(0xff800000u); }

__device__ __forceinline__ unsigned acquire(const unsigned* ptr) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(ptr) : "memory");
    return value;
}

__device__ __forceinline__ void sync_grid(unsigned* state) {
    __syncthreads();
    if (threadIdx.x == 0) {
        // One arrival per CTA. CTA 0 supplies the offset that flips the high
        // bit on the last arrival; no separate counter reset or epoch load.
        unsigned previous;
        const unsigned delta = blockIdx.x ? 1 : 0x80000000u - (gridDim.x - 1);
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],%2;" : "=r"(previous) : "l"(state), "r"(delta) : "memory");
        while (((acquire(state) ^ previous) & 0x80000000u) == 0) {}
    }
    __syncthreads();
}

__device__ __forceinline__ float sum_block(float value, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (!lane) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_sum(lane < warps ? scratch[lane] : 0.f);
        if (!lane) scratch[warps] = value;
    }
    __syncthreads();
    return scratch[warps];
}

template<int Type>
constexpr int block_bytes = Type == Q4K ? BYTES_Q4K : Type == Q4KA ? BYTES_Q4KA : Type == Q6K ? BYTES_Q6K : BYTES_Q6A;

template<int Type>
__device__ __forceinline__ float embed_element(const U8* row, int col) {
    const U8* w = row + col / 256 * block_bytes<Type>;
    const int j = col % 256, sub = j / 32, d = j % 32;
    if constexpr (Type == Q6K || Type == Q6A) {
        int ql, qh;
        if constexpr (Type == Q6K) {
            ql = (w[Q6K_ql + (sub / 4) * 64 + (sub % 2) * 32 + d] >> ((sub % 4) / 2 * 4)) & 15;
            qh = (w[Q6K_qh + (sub / 4) * 32 + d] >> (sub % 4 * 2)) & 3;
        } else {
            ql = (w[Q6A_ql + sub * 16 + d % 16] >> (d / 16 * 4)) & 15;
            qh = (w[Q6A_qh + sub / 2 * 16 + d % 16] >> ((sub % 2 * 2 + d / 16) * 2)) & 3;
        }
        const auto* s = reinterpret_cast<const signed char*>(w + (Type == Q6K ? Q6K_scales : Q6A_scale));
        return half(w + (Type == Q6K ? Q6K_d : Q6A_d)) * s[2 * sub + d / 16] * ((ql | (qh << 4)) - 32);
    } else {
        const U8* s = w + (Type == Q4KA ? Q4KA_scales : Q4K_scales);
        int scale, minimum, q;
        if constexpr (Type == Q4KA) {
            const int i = sub + sub / 2;
            const int pair = (s[i] | (int(s[i + 1]) << 8)) >> ((sub & 1) * 4);
            scale = pair & 63;
            minimum = (pair >> 6) & 63;
            q = (w[Q4KA_q + sub * 16 + d % 16] >> (d / 16 * 4)) & 15;
        } else {
            scale = sub < 4 ? s[sub] & 63 : (s[sub + 4] & 15) | ((s[sub - 4] >> 6) << 4);
            minimum = sub < 4 ? s[sub + 4] & 63 : (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
            q = (w[Q4K_qs + sub / 2 * 32 + d] >> ((sub & 1) * 4)) & 15;
        }
        return (half(w + (Type == Q4KA ? Q4KA_d : Q4K_d)) * scale) * q -
            half(w + (Type == Q4KA ? Q4KA_dmin : Q4K_dmin)) * minimum;
    }
}

__device__ __forceinline__ void norm_pack(const float* x, const float* norm, Q8* a, float eps, float* scratch) {
    // Match the reference reduction's logical 1024 threads, but give each
    // lane a float4 and reduce groups of eight lanes before the final warp.
    constexpr int logical_threads = H < 1024 ? H : 1024;
    const int lane = threadIdx.x & 31;
    const unsigned group = 255u << (lane & ~7);
    for (int i = threadIdx.x; i < logical_threads / 4; i += THREADS) {
        float sums[4]{};
        #pragma unroll 1
        for (int offset = 4 * i; offset < H; offset += logical_threads) {
            const auto v = reinterpret_cast<const float4*>(x + offset)[0];
            sums[0] += v.x*v.x;
            sums[1] += v.y*v.y;
            sums[2] += v.z*v.z;
            sums[3] += v.w*v.w;
        }
        #pragma unroll
        for (int step = 4; step > 0; step /= 2)
            for (int j = 0; j < 4; ++j) sums[j] += __shfl_down_sync(group, sums[j], step, 8);
        if ((lane & 7) == 0) scratch[i/8] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float total = warp_sum(lane < logical_threads / 32 ? scratch[lane] : 0.f);
        if (!lane) scratch[32] = rsqrtf(__fdiv_rn(total, float(H)) + eps);
    }
    __syncthreads();
    const float inv = scratch[32];
    for (int i = threadIdx.x; i < H / 4; i += THREADS) {
        const auto v = reinterpret_cast<const float4*>(x)[i], w = reinterpret_cast<const float4*>(norm)[i];
        const float y[]{v.x*inv*w.x, v.y*inv*w.y, v.z*inv*w.z, v.w*inv*w.w};
        pack_four(y, a[i/8]);
    }
    __syncthreads();
}

template<int Type, int K>
__device__ __forceinline__ float row_dot(const U8* w, const Q8* a) {
    float acc = 0.f;
    #pragma unroll 1
    for (int g = threadIdx.x & 31; g < K / 32; g += 32)
        acc += dot<Type>(w + (g / 8) * block_bytes<Type>, g % 8, a[g]);
    return warp_sum(acc);
}

template<int Type, int K, bool Residual, bool Local>
__device__ __forceinline__ void project_rows(const U8* w, const Q8* a, float* output, int n, int offset) {
    const int warp = blockIdx.x * warps + threadIdx.x / 32;
    const int stride = gridDim.x * warps;
    const int lane = threadIdx.x & 31;
    Q8 cached;
    if constexpr (K == 1024 && Local) cached = a[lane];
    for (int row = (warp + stride - offset % stride) % stride; row < n; row += stride) {
        const auto* weights = w + U64(row) * (U64(K / 256) * block_bytes<Type>);
        float value;
        if constexpr (K == 1024 && Local)
            value = warp_sum(dot<Type>(weights + (lane/8) * block_bytes<Type>, lane%8, cached));
        else
            value = row_dot<Type,K>(weights, a);
        if (lane == 0) {
            if constexpr (Residual) output[row] += value;
            else output[row] = value;
        }
    }
}

template<int K, unsigned Types, bool Residual = false, bool Local = false>
__device__ __forceinline__ void project(Matrix weight, const Q8* a, float* output, int n, int offset = 0) {
    if constexpr ((Types & (Types - 1)) == 0 && Types != 0) {
        if constexpr (Types == (1u << Q4KA)) project_rows<Q4KA,K,Residual,Local>(weight.data,a,output,n,offset);
        if constexpr (Types == (1u << Q6A)) project_rows<Q6A,K,Residual,Local>(weight.data,a,output,n,offset);
        if constexpr (Types == (1u << Q4K)) project_rows<Q4K,K,Residual,Local>(weight.data,a,output,n,offset);
        if constexpr (Types == (1u << Q6K)) project_rows<Q6K,K,Residual,Local>(weight.data,a,output,n,offset);
        return;
    }
    switch (weight.type) {
    case Q4KA: if constexpr (Types & (1u << Q4KA)) project_rows<Q4KA,K,Residual,Local>(weight.data,a,output,n,offset); break;
    case Q6A: if constexpr (Types & (1u << Q6A)) project_rows<Q6A,K,Residual,Local>(weight.data,a,output,n,offset); break;
    case Q4K: if constexpr (Types & (1u << Q4K)) project_rows<Q4K,K,Residual,Local>(weight.data,a,output,n,offset); break;
    case Q6K: if constexpr (Types & (1u << Q6K)) project_rows<Q6K,K,Residual,Local>(weight.data,a,output,n,offset); break;
    }
}

__device__ __forceinline__ unsigned short half_from_float(float x) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ U64 kv_index(int pos, int head) {
    return KV_Q8 ? U64(head) * PAGE + pos % PAGE : U64(pos % PAGE) * NKV + head;
}

__device__ __forceinline__ void put_kv(U8* plane, int pos, int head, int col, float value) {
    const U64 row = kv_index(pos, head);
    if constexpr (KV_Q8) {
        const float maxabs = __int_as_float(__reduce_max_sync(mask, __float_as_int(fabsf(value))));
        const int q = __float2int_rn(value * (maxabs > 0.f ? __fdividef(127.f, maxabs) : 0.f));
        reinterpret_cast<signed char*>(plane)[row * HD + col] = q;
        if ((col & 31) == 0)
            reinterpret_cast<U16*>(plane + plane_elements)[row * (HD / 32) + col / 32] =
                half_from_float(maxabs * (1.f / 127.f));
    } else {
        reinterpret_cast<U16*>(plane)[row * HD + col] = half_from_float(value);
    }
}

__device__ __forceinline__ void rope_append(const Layer& l, float* qkv, const float* rope,
                                            int pos, float eps, float* scratch) {
    const int tid = threadIdx.x;
    for (int h = blockIdx.x; h < NQ + NKV; h += gridDim.x) {
        const bool query = h < NQ;
        float* vec = qkv + U64(h) * HD;
        const auto* norm = query ? l.q_norm : l.k_norm;
        const float x = tid < HD ? vec[tid] : 0.f;
        const float inv = rsqrtf(__fdiv_rn(sum_block(x*x, scratch + HD), float(HD)) + eps);
        if (tid < HD) scratch[tid] = x * inv * norm[tid];
        __syncthreads();
        if (tid < HD) {
            const int i = tid % (HD / 2);
            const float x0 = scratch[i], x1 = scratch[i + HD / 2];
            const float c = rope[i], s = rope[i + HD / 2];
            // Contract the first product on both halves, as in the reference
            // RoPE kernel. Reassociation can move a later Q8_1 rounding boundary.
            const float v = tid < HD / 2 ? fmaf(x0,c,-__fmul_rn(x1,s)) : fmaf(x0,s,__fmul_rn(x1,c));
            if (query) vec[tid] = v;
            else {
                auto* page = l.pages[pos / PAGE];
                put_kv(page, pos, h - NQ, tid, v);
                put_kv(page + plane_bytes, pos, h - NQ, tid, vec[kv_width + tid]);
            }
        }
        __syncthreads();
    }
}

// The producers and this merge may run on different SMs. These are
// mutable records, not candidates for the read-only cache across steps.
__device__ __forceinline__ float sum_merge(const volatile float* partial, int splits, int col) {
    const int lane = threadIdx.x & 31;
    float peak = negative_inf();
    for (int s = lane; s < splits; s += 32)
        if (partial[s * partial_stride + HD + 1] > 0.f) peak = fmaxf(peak, partial[s * partial_stride + HD]);
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask,peak,step));
    float mass = 0.f, value = 0.f;
    for (int base = 0; base < splits; base += 32) {
        const int s = base + lane;
        const float local_mass = s < splits ? partial[s * partial_stride + HD + 1] : 0.f;
        const float w = local_mass > 0.f ? expf(partial[s * partial_stride + HD] - peak) : 0.f;
        mass = fmaf(local_mass,w,mass);
        for (int i = 0; i < min(32, splits - base); ++i) {
            const float scale = __shfl_sync(mask,w,i);
            if (scale > 0.f) value = fmaf(scale,partial[(base+i)*partial_stride+col],value);
        }
    }
    mass = __shfl_sync(mask,warp_sum(mass),0);
    return mass > 0.f ? value / mass : 0.f;
}

constexpr int attention_tile = 16, key_chunk = 16;
constexpr int kv_scalar_bytes = KV_Q8 ? 1 : 2;
constexpr int tile_payload = attention_tile * HD * kv_scalar_bytes;
constexpr int tile_plane = tile_payload + (KV_Q8 ? attention_tile * (HD / 32) * 2 : 0);
constexpr int query_group = NQ / NKV;

__device__ __forceinline__ int tile_key(int token, int col) {
    return token * key_chunk + col / key_chunk * attention_tile * key_chunk + col % key_chunk;
}

__device__ __forceinline__ void copy_kv16(U8* dst, const U8* src, bool valid) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"(address), "l"(src),
                 "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ U64 read_kv_scales(const U8* src, bool valid) {
    U64 packed = 0;
    if (valid)
        asm volatile("ld.global.cg.b64 %0,[%1];" : "=l"(packed) : "l"(src) : "memory");
    return packed;
}

__device__ __forceinline__ void stage_kv(const U8* page, int base, int length, int head, U8* keys, U8* values) {
    constexpr int vector = 16 / kv_scalar_bytes, chunks = HD / vector;
    for (int i = threadIdx.x; i < attention_tile * chunks; i += THREADS) {
        const int t = i / chunks, col = i % chunks * vector;
        const U64 offset = (kv_index(base+t,head) * HD + col) * kv_scalar_bytes;
        const bool valid = base+t < length;
        copy_kv16(keys + tile_key(t,col) * kv_scalar_bytes, page + offset, valid);
        copy_kv16(values + i * 16, page + plane_bytes + offset, valid);
    }
    if constexpr (KV_Q8) {
        const int t = threadIdx.x;
        if (t < attention_tile) {
            const U64 sc = plane_elements + kv_index(base+t,head) * (HD / 32) * 2;
            const bool valid = base+t < length;
            reinterpret_cast<U64*>(keys + tile_payload)[t] = read_kv_scales(page + sc,valid);
            reinterpret_cast<U64*>(values + tile_payload)[t] = read_kv_scales(page + plane_bytes + sc,valid);
        }
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ float2 read_key_pair(const U8* tile, int token, int col) {
    const int index = tile_key(token,col);
    if constexpr (KV_Q8) {
        const float scale = half(tile + tile_payload + 2 * (token * (HD / 32) + col / 32));
        const unsigned bytes = *reinterpret_cast<const U16*>(tile + index);
        return {float(int(bytes << 24) >> 24) * scale, float(int(bytes << 16) >> 24) * scale};
    } else {
        const unsigned pair = *reinterpret_cast<const unsigned*>(tile + index * 2);
        float2 result;
        asm("cvt.f32.f16 %0,%2; cvt.f32.f16 %1,%3;" : "=f"(result.x), "=f"(result.y)
            : "h"(U16(pair)), "h"(U16(pair >> 16)));
        return result;
    }
}

__device__ __forceinline__ float warp_max(float v) {
    const int bits = __float_as_int(v);
    const int ordered = __reduce_max_sync(mask,bits < 0 ? bits ^ 0x7fffffff : bits);
    return __int_as_float(ordered < 0 ? ordered ^ 0x7fffffff : ordered);
}

__device__ __forceinline__ float read_value(const U8* tile, int token, int col) {
    const int index = token * HD + col;
    if constexpr (KV_Q8) {
        const float scale = half(tile + tile_payload + 2 * (token * (HD / 32) + col / 32));
        return float(reinterpret_cast<const signed char*>(tile)[index]) * scale;
    } else {
        return half(tile + 2 * index);
    }
}

constexpr int stats_stride = 32 + 1;
constexpr int attention_bytes = 2 * tile_plane + query_group * stats_stride * sizeof(float);

__device__ __forceinline__ void attention(const Layer& l, const float* qkv, float* partials,
                                           int length, int splits, U8* scratch) {
    constexpr int head_warps = warps / query_group;
    constexpr int channels_per_lane = HD / (head_warps * 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int q_index = warp % query_group, work_warp = warp / query_group;
    const int tiles = (length + attention_tile - 1) / attention_tile;
    auto* keys = scratch;
    auto* values = scratch + tile_plane;
    auto* softmax = reinterpret_cast<float*>(scratch + 2 * tile_plane) + q_index * stats_stride;
    for (int job = blockIdx.x; job < NKV * splits; job += gridDim.x) {
        // A CTA stages one KV-head tile once. Its query groups preserve the
        // static kernel's tile boundaries and score-lane permutation.
        const int kvhead = job % NKV, split = job / NKV;
        const int begin = int(attention_tile * (U64(tiles) * split / splits));
        const int end = int(attention_tile * (U64(tiles) * (split + 1) / splits));
        const int head = kvhead * query_group + q_index;
        float2 query[HD/key_chunk];
        float acc[channels_per_lane]{};
        if (begin < end) {
            #pragma unroll
            for (int d = 0; d < HD / key_chunk; ++d) {
                const auto v = *reinterpret_cast<const float2*>(qkv + head*HD + d*key_chunk + 2*(lane%8));
                query[d] = {v.x * (1.f / sqrtf(float(HD))), v.y * (1.f / sqrtf(float(HD)))};
            }
        }
        float peak = negative_inf(), mass = 0.f;
        for (int base = begin; base < end; base += attention_tile) {
            stage_kv(l.pages[base / PAGE],base,length,kvhead,keys,values);
            for (int chunk = work_warp; chunk < attention_tile / 4; chunk += head_warps) {
                const int token = chunk * 4 + lane / 8;
                float x = 0.f, y = 0.f;
                #pragma unroll
                for (int d = 0; d < HD / key_chunk; ++d) {
                    const auto k = read_key_pair(keys,token,d * key_chunk + 2 * (lane % 8));
                    x = fmaf(query[d].x,k.x,x);
                    y = fmaf(query[d].y,k.y,y);
                }
                float sum = x + y;
                #pragma unroll
                for (int off = 4; off > 0; off /= 2) sum += __shfl_xor_sync(mask,sum,off);
                if ((lane & 7) == chunk) softmax[(lane & ~7) + chunk] = base+token < length ? sum : negative_inf();
            }
            __syncthreads();
            if (work_warp == 0) {
                const float score = (lane & 7) < attention_tile/4 ? softmax[lane] : negative_inf();
                const float next = warp_max(fmaxf(score,peak));
                const float keep = peak == next ? 1.f : expf(peak-next);
                const float p = score != negative_inf() ? expf(score-next) : 0.f;
                mass = fmaf(keep,mass,warp_sum(p));
                peak = next;
                softmax[lane] = p;
                if (!lane) softmax[32] = keep;
            }
            __syncthreads();
            const float keep = softmax[32];
            #pragma unroll
            for (int d = 0; d < channels_per_lane; ++d) acc[d] *= keep;
            #pragma unroll
            for (int t = 0; t < attention_tile; ++t) {
                const float w = softmax[8*(t%4)+t/4];
                #pragma unroll
                for (int d = 0; d < channels_per_lane; ++d) {
                    const int col = d * (head_warps * 32) + work_warp * 32 + lane;
                    acc[d] = fmaf(w,read_value(values,t,col),acc[d]);
                }
            }
            if (base+attention_tile < end) __syncthreads();
        }
        auto* partial = partials + (U64(head)*splits+split)*partial_stride;
        if (begin < end) {
            #pragma unroll
            for (int d = 0; d < channels_per_lane; ++d)
                partial[d * (head_warps * 32) + work_warp * 32 + lane] = acc[d];
        }
        if (!work_warp && !lane) { partial[HD] = peak; partial[HD+1] = mass; }
        if (job+gridDim.x < NKV*splits) __syncthreads();
    }
}

struct Best { float value; int id; };
__device__ __forceinline__ void update(Best& best, float value, int id) {
    if (value > best.value || (value == best.value && id < best.id)) best = {value,id};
}
__device__ __forceinline__ Best warp_best(Best best) {
    for (int off = 16; off; off /= 2)
        update(best, __shfl_down_sync(mask,best.value,off), __shfl_down_sync(mask,best.id,off));
    return best;
}

__device__ __forceinline__ Best vocabulary(const Step& s, const Q8* a) {
    Best best{negative_inf(),-1};
    const int lane = threadIdx.x & 31;
    Q8 cached;
    if constexpr (H == 1024) cached = a[lane];
    for (int row = blockIdx.x * warps + threadIdx.x / 32; row < VOCAB; row += gridDim.x * warps) {
        const auto* weights = s.head + U64(row) * (U64(H / 256) * block_bytes<HEAD_TYPE>);
        float value;
        if constexpr (H == 1024)
            value = warp_sum(dot<HEAD_TYPE>(weights + (lane/8) * block_bytes<HEAD_TYPE>, lane%8, cached));
        else
            value = row_dot<HEAD_TYPE,H>(weights, a);
        if (lane == 0) {
            if (s.greedy) update(best, value, row);
            else s.logits[row] = value;
        }
    }
    return best;
}

extern "C" __global__ __launch_bounds__(THREADS, 2) void fusionrt_megakernel(Step s) {
    constexpr int norm_floats = H / 32 * sizeof(Q8) / sizeof(float);
    constexpr int tile_floats = attention_bytes / sizeof(float);
    __shared__ __align__(16) float scratch[tile_floats > norm_floats + 64 ? tile_floats : norm_floats + 64];
    auto* local_activation = reinterpret_cast<Q8*>(scratch);
    auto* norm_reduction = scratch + norm_floats;
    const int tid = threadIdx.x;
    const int pos = *s.position, length = *s.kv_length, token = *s.token;
    const int bucket = (length - 1) / SPLIT_BUCKET;
    const int splits = split_counts[bucket ? 32-__clz(bucket) : 0];
    const float* rope = s.rope + U64(pos) * HD;
    if (blockIdx.x == 0) {
        const bool valid = unsigned(token) < unsigned(VOCAB);
        if (!valid && s.invalid && tid == 0) *s.invalid = 1;
        for (int i = tid; i < H; i += THREADS)
            s.hidden[i] = valid ? embed_element<EMBED_TYPE>(s.embedding + U64(token) * (U64(H / 256) * block_bytes<EMBED_TYPE>), i) : 0.f;
    }
    sync_grid(s.barrier);
    #pragma unroll 1
    for (int i = 0; i < LAYERS; ++i) {
        const Layer& l = s.layers[i];
        auto* p = s.projection;
        auto* a = s.activation;
        norm_pack(s.hidden,l.attn_norm,local_activation,s.eps,norm_reduction);
        project<H,MT_Q,false,true>(l.q,local_activation,p,q_width);
        project<H,MT_K,false,true>(l.k,local_activation,p+q_width,kv_width,q_width);
        project<H,MT_V,false,true>(l.v,local_activation,p+q_width+kv_width,kv_width,q_width+kv_width);
        sync_grid(s.barrier);
        rope_append(l,p,rope,pos,s.eps,scratch);
        sync_grid(s.barrier);
        attention(l,p,s.partials,length,splits,reinterpret_cast<U8*>(scratch));
        sync_grid(s.barrier);
        for (int h = blockIdx.x; h < NQ; h += gridDim.x)
            if (tid < HD) pack_scalar(sum_merge(s.partials + U64(h) * splits * partial_stride,splits,tid),
                                       a[h * (HD / 32) + tid / 32]);
        sync_grid(s.barrier);
        project<q_width,MT_O,true>(l.out,a,s.hidden,H);
        sync_grid(s.barrier);
        norm_pack(s.hidden,l.mlp_norm,local_activation,s.eps,norm_reduction);
        project<H,MT_GATE,false,true>(l.gate,local_activation,p,INTER);
        project<H,MT_UP,false,true>(l.up,local_activation,p+INTER,INTER,INTER);
        sync_grid(s.barrier);
        for (int i = blockIdx.x*THREADS + tid; i < INTER/4; i += gridDim.x*THREADS) {
            const auto g = reinterpret_cast<const float4*>(p)[i];
            const auto u = reinterpret_cast<const float4*>(p+INTER)[i];
            const float y[]{(g.x/(1.f+expf(-g.x)))*u.x, (g.y/(1.f+expf(-g.y)))*u.y,
                            (g.z/(1.f+expf(-g.z)))*u.z, (g.w/(1.f+expf(-g.w)))*u.w};
            pack_four(y,a[i/8]);
        }
        sync_grid(s.barrier);
        project<INTER,MT_DOWN,true>(l.down,a,s.hidden,H);
        sync_grid(s.barrier);
    }

    norm_pack(s.hidden,s.final_norm,local_activation,s.eps,norm_reduction);
    auto best = vocabulary(s,local_activation);
    if (s.greedy) {
        auto* reduction = reinterpret_cast<Best*>(norm_reduction);
        if ((tid & 31) == 0) reduction[tid / 32] = best;
        __syncthreads();
        auto* candidates = reinterpret_cast<Best*>(s.partials);
        if (tid < 32) {
            best = warp_best(tid < warps ? reduction[tid] : Best{negative_inf(),-1});
            if (!tid) candidates[blockIdx.x] = best;
        }
        sync_grid(s.barrier);
        if (blockIdx.x == 0) {
            best = {negative_inf(),-1};
            for (int i = tid; i < gridDim.x; i += THREADS) update(best,candidates[i].value,candidates[i].id);
            best = warp_best(best);
            if ((tid & 31) == 0) reduction[tid / 32] = best;
            __syncthreads();
            if (tid < 32) {
                best = warp_best(tid < warps ? reduction[tid] : Best{negative_inf(),-1});
                if (!tid) {
                    s.token[0] = best.id;
                    if (pos < s.history_capacity) s.token[1+pos] = best.id;
                    if (best.id < 0 && s.invalid) *s.invalid = 1;
                    *s.position = pos + 1;
                    *s.kv_length = length + 1;
                }
            }
        }
    }
}

extern "C" __global__ void fusionrt_megakernel_rope(float* table, int context, float theta) {
    const U64 index = U64(blockIdx.x) * blockDim.x + threadIdx.x;
    const U64 pos = index / (HD / 2);
    if (pos >= U64(context)) return;
    const int i = index % (HD / 2);
    const float angle = float(pos) * powf(theta, -float(2*i) / HD);
    table[pos*HD+i] = cosf(angle);
    table[pos*HD+i+HD/2] = sinf(angle);
}
)JIT";

} // namespace

std::string megakernel_source(const MegakernelSpec& spec) {
    if (!megakernel_workspace(spec)) return {};
    std::ostringstream out;
    const auto define = [&](const char* name, auto value) { out << "#define " << name << ' ' << value << '\n'; };
    emit_decode_codec_defines(define);
    define("ACT_BYTES", sizeof(BlockQ8_1));
    define("BYTES_Q4K", sizeof(BlockQ4_K));
    define("BYTES_Q4KA", sizeof(BlockQ4_KA));
    define("BYTES_Q6K", sizeof(BlockQ6_K));
    define("BYTES_Q6A", sizeof(BlockQ6_A));
    define("LAYER_ABI", sizeof(MegakernelLayer));
    define("STEP_ABI", sizeof(MegakernelStep));
    define("H", spec.hidden);
    define("INTER", spec.intermediate);
    define("HD", mega_head_dim);
    define("NQ", spec.heads);
    define("NKV", spec.kv_heads);
    define("LAYERS", spec.layers);
    define("VOCAB", spec.vocab);
    define("THREADS", spec.threads);
    define("EMBED_TYPE", static_cast<int>(spec.embedding));
    define("HEAD_TYPE", static_cast<int>(spec.head));
    define("KV_Q8", spec.kv == DType::Q8_0 ? 1 : 0);
    define("PAGE", kKvPageTokens);
    define("MAX_SPLITS", mega_max_splits);
    define("SPLIT_BUCKET", kDecodeSplitBucketTokens);
    constexpr const char* names[]{"MT_Q", "MT_K", "MT_V", "MT_O", "MT_GATE", "MT_UP", "MT_DOWN"};
    for (size_t i = 0; i < spec.matrix_types.size(); ++i) define(names[i], spec.matrix_types[i]);
    CostHardware hw{};
    hw.sm_count = spec.sm_count;
    const auto splits = [&](int window) {
        return cuda_ops::gqa_decode_split_capacity(hw, window, spec.heads, spec.kv_heads, mega_head_dim,
                                                   spec.kv, mega_max_splits);
    };
    out << "constexpr int split_counts[]{";
    for (int i = 0; i < 19; ++i) out << splits(i == 0 ? 1 : 1 + (kDecodeSplitBucketTokens << (i-1))) << ',';
    out << "};\n";
    out << decode_types << decode_dot_begin << q6_vector_load << decode_dot_end << decode_packing << kernel_source;
    return out.str();
}

} // namespace fusionrt::cuda_jit
