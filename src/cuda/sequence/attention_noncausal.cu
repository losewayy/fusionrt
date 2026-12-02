#include "attention_noncausal.h"
#include "attention_common.cuh"
#include "attention_mma.cuh"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace fusionrt::cuda_ops {
namespace {

constexpr unsigned kWarp = 0xffffffffu;
constexpr int kThreads = 128;
constexpr int kBlockQ = kThreads / 32 * 16;
constexpr uint64_t kGridLimit = 0x7fffffffu;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ int64_t head_offset(fusionrt_ops_attention_strides_v1 s,
                                               uint64_t head, uint32_t heads) {
    return (head / heads) * s.batch + (head % heads) * s.head;
}

template <bool BF16>
__device__ __forceinline__ unsigned pack_pair(float x, float y) {
    if constexpr (BF16) {
        const __nv_bfloat162_raw pair = __floats2bfloat162_rn(x, y);
        return unsigned{pair.x} | (unsigned{pair.y} << 16);
    } else {
        const __half2_raw pair = __floats2half2_rn(x, y);
        return unsigned{pair.x} | (unsigned{pair.y} << 16);
    }
}

__device__ __forceinline__ void mma_int8(int4& c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

template <int D, bool BF16>
__global__ void quantize_qk(fusionrt_ops_attention_desc_v1 desc, const void* q, const void* k,
                            int8_t* packed, float* scales, AttentionWorkspace layout) {
    using Input = std::conditional_t<BF16, __nv_bfloat16, half>;
    const int lane = threadIdx.x % 32;
    for (uint64_t i = uint64_t{blockIdx.x} * (kThreads / 32) + threadIdx.x / 32;
         i < layout.total_rows; i += uint64_t{gridDim.x} * (kThreads / 32)) {
        const bool is_q = i < layout.q_rows;
        const uint64_t pos = is_q ? i : i - layout.q_rows;
        const uint32_t length = is_q ? desc.query_len : desc.kv_len;
        const auto strides = is_q ? desc.q : desc.k;
        const auto* src = static_cast<const Input*>(is_q ? q : k) +
                          head_offset(strides, pos / length, desc.heads) + (pos % length) * strides.row;
        float x[D / 32];
        float peak = 0.0f;
        #pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            x[j] = static_cast<float>(src[j * 32 + lane]);
            peak = fmaxf(peak, fabsf(x[j]));
        }
        peak = __uint_as_float(__reduce_max_sync(kWarp, __float_as_uint(peak)));
        // Floor the scale for all-zero rows and BF16 denormals, so the
        // reciprocal remains finite. These tiny values quantize to zero.
        const float inv = 127.f / fmaxf(peak, 0x1p-110f);
        #pragma unroll
        for (int j = 0; j < D / 32; ++j)
            packed[i * D + j * 32 + lane] = static_cast<int8_t>(__float2int_rn(x[j] * inv));
        if (!lane) scales[i] = peak * (1.f / 127.f);
    }
}

// Each warp holds 16 query rows, sharing a doubly-buffered K/V tile across
// the CTA. Both GEMMs use register fragments; no Lq*Lkv score matrix exists.
// For INT8 Q/K, ldmatrix still moves 16 bytes per shared row, just with twice
// as many elements in the same registers. P/V always use native 16-bit MMA.
template <int D, int Keys, bool BF16, bool Int8>
__global__ __launch_bounds__(kThreads, 2)
void attention_forward(fusionrt_ops_attention_desc_v1 desc,
                       const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                       const float* q_scales, const float* k_scales, uint64_t blocks) {
    constexpr int QK = D / (Int8 ? 2 : 1);  // Width in uint16_t units.
    constexpr int Stage = Keys * (QK + D);
    static_assert(kBlockQ * QK <= 2 * Stage);
    __shared__ alignas(16) uint16_t shared[2 * Stage];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int quad = lane / 4, col = 2 * (lane % 4);
    const int tiles = (desc.query_len - 1) / kBlockQ + 1;
    const float scale = desc.scale;
    const float log_scale = scale * kLog2E;
    auto exp_delta = [&](float x) {
        // Avoid overflowing the pre-scaled multiplier for an extreme explicit scale.
        return attention_exp2(scale < 0x1p127f ? x * log_scale : (x * scale) * kLog2E);
    };

    for (uint64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint64_t bh = block / tiles, qr = (block % tiles) * kBlockQ;
        const auto* q_head = q + (Int8 ? bh * desc.query_len * QK : head_offset(desc.q, bh, desc.heads));
        const auto* k_head = k + (Int8 ? bh * desc.kv_len * QK : head_offset(desc.k, bh, desc.heads));
        const auto* v_head = v + head_offset(desc.v, bh, desc.heads);
        auto* o_head = out + head_offset(desc.out, bh, desc.heads);
        const int64_t qs = Int8 ? QK : desc.q.row, ks = Int8 ? QK : desc.k.row;

        for (int i = tid; i < kBlockQ * QK / 8; i += kThreads) {
            const uint64_t r = qr + i / (QK / 8);
            const int d = i % (QK / 8) * 8;
            const bool valid = r < desc.query_len;
            attention_copy_16(shared + attention_offset<QK>(i / (QK / 8), d),
                              valid ? q_head + r * qs + d : q_head, valid ? 16 : 0);
        }
        attention_commit();
        attention_wait();
        __syncthreads();
        uint4 query[QK / 16];
        #pragma unroll
        for (int d = 0; d < QK / 16; ++d)
            query[d] = attention_load_x4(shared + attention_offset<QK>(warp * 16 + lane % 16,
                                                                       16 * d + (lane / 16) * 8));
        const uint64_t r0 = qr + warp * 16 + quad, r1 = r0 + 8;
        float q0 = 1.f, q1 = 1.f;
        if constexpr (Int8) {
            const auto* scales = q_scales + bh * desc.query_len;
            q0 = r0 < desc.query_len ? scales[r0] : 0.f;
            q1 = r1 < desc.query_len ? scales[r1] : 0.f;
        }
        __syncthreads();  // Q is now register-backed; shared memory becomes the K/V stage.

        auto stage_kv = [&](uint16_t* dst, uint64_t base) {
            for (int i = tid; i < Keys * QK / 8; i += kThreads) {
                const int r = i / (QK / 8), d = i % (QK / 8) * 8;
                const bool valid = base + r < desc.kv_len;
                attention_copy_16<true>(dst + attention_offset<QK>(r, d),
                                        valid ? k_head + (base + r) * ks + d : k_head, valid ? 16 : 0);
            }
            for (int i = tid; i < Keys * D / 8; i += kThreads) {
                const int r = i / (D / 8), d = i % (D / 8) * 8;
                const bool valid = base + r < desc.kv_len;
                attention_copy_16<true>(dst + Keys * QK + attention_offset<D>(r, d),
                                        valid ? v_head + (base + r) * desc.v.row + d : v_head, valid ? 16 : 0);
            }
            attention_commit();
        };
        auto* tile = shared;
        stage_kv(tile, 0);
        attention_wait();
        __syncthreads();

        float max0 = -INFINITY, max1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;
        float4 acc[D / 8]{};
        for (uint64_t base = 0; base < desc.kv_len; base += Keys) {
            const bool more = base + Keys < desc.kv_len;
            auto* next = tile == shared ? shared + Stage : shared;
            if (more) stage_kv(next, base + Keys);
            std::conditional_t<Int8, int4, float4> dots[Keys / 8]{};
            #pragma unroll
            for (int d = 0; d < QK / 16; ++d) {
                #pragma unroll
                for (int t = 0; t < Keys / 8; t += 2) {
                    const auto b = attention_load_x4(tile + attention_offset<QK>(8 * t + lane % 8 + (lane & 16) / 2,
                                                                                  16 * d + (lane & 8)));
                    if constexpr (Int8) {
                        mma_int8(dots[t], query[d], make_uint2(b.x, b.y));
                        mma_int8(dots[t + 1], query[d], make_uint2(b.z, b.w));
                    } else {
                        attention_mma<BF16>(dots[t], query[d], make_uint2(b.x, b.y));
                        attention_mma<BF16>(dots[t + 1], query[d], make_uint2(b.z, b.w));
                    }
                }
            }

            float4 scores[Keys / 8];
            float next0 = max0, next1 = max1;
            #pragma unroll
            for (int t = 0; t < Keys / 8; ++t) {
                const auto dot = dots[t];
                const uint64_t p = base + 8 * t + col;
                float4 s;
                if constexpr (Int8) {
                    const auto* scale_k = k_scales + bh * desc.kv_len;
                    const float k0 = p < desc.kv_len ? scale_k[p] : 0.f;
                    const float k1 = p + 1 < desc.kv_len ? scale_k[p + 1] : 0.f;
                    s = {dot.x * (q0 * k0), dot.y * (q0 * k1), dot.z * (q1 * k0), dot.w * (q1 * k1)};
                } else {
                    s = dot;
                }
                if (p >= desc.kv_len) s.x = s.z = -INFINITY;
                if (p + 1 >= desc.kv_len) s.y = s.w = -INFINITY;
                scores[t] = s;
                next0 = fmaxf(next0, fmaxf(s.x, s.y));
                next1 = fmaxf(next1, fmaxf(s.z, s.w));
            }
            // Each group of four lanes shares two query rows; its maxima
            // must agree before rescaling the running mass and PV fragments.
            #pragma unroll
            for (int x = 1; x <= 2; x *= 2) {
                next0 = fmaxf(next0, __shfl_xor_sync(kWarp, next0, x));
                next1 = fmaxf(next1, __shfl_xor_sync(kWarp, next1, x));
            }
            const float alpha0 = exp_delta(max0 - next0), alpha1 = exp_delta(max1 - next1);
            max0 = next0;
            max1 = next1;
            sum0 *= alpha0;
            sum1 *= alpha1;
            uint4 p[Keys / 16];
            #pragma unroll
            for (int i = 0; i < Keys / 16; ++i) {
                const auto a = scores[2 * i], b = scores[2 * i + 1];
                const float ax = exp_delta(a.x - max0), ay = exp_delta(a.y - max0);
                const float az = exp_delta(a.z - max1), aw = exp_delta(a.w - max1);
                const float bx = exp_delta(b.x - max0), by = exp_delta(b.y - max0);
                const float bz = exp_delta(b.z - max1), bw = exp_delta(b.w - max1);
                sum0 += (ax + ay) + (bx + by);
                sum1 += (az + aw) + (bz + bw);
                p[i] = {pack_pair<BF16>(ax, ay), pack_pair<BF16>(az, aw),
                        pack_pair<BF16>(bx, by), pack_pair<BF16>(bz, bw)};
            }
            if (__any_sync(kWarp, alpha0 != 1.f || alpha1 != 1.f)) {
                #pragma unroll
                for (auto& a : acc) a = {a.x * alpha0, a.y * alpha0, a.z * alpha1, a.w * alpha1};
            }
            const auto* values = tile + Keys * QK;
            #pragma unroll
            for (int i = 0; i < Keys / 16; ++i) {
                #pragma unroll
                for (int d = 0; d < D / 8; d += 2) {
                    const auto b = attention_load_x4<true>(values + attention_offset<D>(16 * i + lane % 16,
                                                                                        8 * d + (lane / 16) * 8));
                    attention_mma<BF16>(acc[d], p[i], make_uint2(b.x, b.y));
                    attention_mma<BF16>(acc[d + 1], p[i], make_uint2(b.z, b.w));
                }
            }
            if (more) {
                attention_wait();
                __syncthreads();
                tile = next;
            }
        }
        // The mass is linear and uses the same rescaling in each lane,
        // so its cross-lane reduction can wait until the very end.
        #pragma unroll
        for (int x = 1; x <= 2; x *= 2) {
            sum0 += __shfl_xor_sync(kWarp, sum0, x);
            sum1 += __shfl_xor_sync(kWarp, sum1, x);
        }
        const float inv0 = 1.f / sum0, inv1 = 1.f / sum1;
        #pragma unroll
        for (int d = 0; d < D / 8; ++d) {
            const auto a = acc[d];
            const int c = 8 * d + col;
            if (r0 < desc.query_len)
                *reinterpret_cast<unsigned*>(o_head + r0 * desc.out.row + c) = pack_pair<BF16>(a.x * inv0, a.y * inv0);
            if (r1 < desc.query_len)
                *reinterpret_cast<unsigned*>(o_head + r1 * desc.out.row + c) = pack_pair<BF16>(a.z * inv1, a.w * inv1);
        }
        if (blocks > gridDim.x) __syncthreads();
    }
}

int launch_status() {
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return FUSIONRT_OPS_OK;
    if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction)
        return FUSIONRT_OPS_UNSUPPORTED;
    return FUSIONRT_OPS_CUDA_ERROR;
}

template <int D, bool BF16, bool Int8>
int launch(fusionrt_ops_attention_desc_v1 desc, const void* q, const void* k, const void* v, void* out,
           void* workspace, AttentionWorkspace layout, cudaStream_t stream) {
    const float* q_scales = nullptr;
    const float* k_scales = nullptr;
    if constexpr (Int8) {
        auto* packed = static_cast<int8_t*>(workspace);
        auto* scales = reinterpret_cast<float*>(packed + layout.scale_offset);
        const auto blocks = (layout.total_rows - 1) / (kThreads / 32) + 1;
        quantize_qk<D, BF16><<<static_cast<unsigned>(std::min(kGridLimit, blocks)), kThreads, 0, stream>>>(
            desc, q, k, packed, scales, layout);
        const int status = launch_status();
        if (status != FUSIONRT_OPS_OK) return status;
        q = packed;
        k = packed + layout.q_rows * D;
        q_scales = scales;
        k_scales = scales + layout.q_rows;
    }
    constexpr int Keys = D == 64 ? 64 : 32;
    const uint64_t blocks = uint64_t{desc.batch} * desc.heads * ((desc.query_len - 1) / kBlockQ + 1);
    attention_forward<D, Keys, BF16, Int8><<<static_cast<unsigned>(std::min(kGridLimit, blocks)), kThreads, 0, stream>>>(
        desc, static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(k), static_cast<const uint16_t*>(v),
        static_cast<uint16_t*>(out), q_scales, k_scales, blocks);
    return launch_status();
}

}  // namespace

int noncausal_attention_capabilities(int device, uint32_t* capabilities) {
    if (device == -1 && cudaGetDevice(&device) != cudaSuccess) return FUSIONRT_OPS_CUDA_ERROR;
    int major = 0;
    const auto status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status == cudaErrorInvalidDevice) return FUSIONRT_OPS_INVALID_ARGUMENT;
    if (status != cudaSuccess) return FUSIONRT_OPS_CUDA_ERROR;
    if (major >= 8) *capabilities = FUSIONRT_OPS_ATTENTION_CAP_NATIVE | FUSIONRT_OPS_ATTENTION_CAP_INT8_QK;
    return FUSIONRT_OPS_OK;
}

int noncausal_attention(const fusionrt_ops_attention_desc_v1& input, const void* q,
                        const void* k, const void* v, void* out, void* workspace,
                        AttentionWorkspace layout, void* stream) {
    auto desc = input;
    if (desc.scale == 0.f) desc.scale = 1.f / std::sqrt(static_cast<float>(desc.head_dim));
    auto run = [&]<int D, bool BF16>() {
        const auto cu_stream = static_cast<cudaStream_t>(stream);
        if (desc.precision == FUSIONRT_OPS_ATTENTION_INT8_QK)
            return launch<D, BF16, true>(desc, q, k, v, out, workspace, layout, cu_stream);
        return launch<D, BF16, false>(desc, q, k, v, out, workspace, layout, cu_stream);
    };
    const bool bf16 = desc.dtype == FUSIONRT_OPS_BF16;
    if (desc.head_dim == 64) return bf16 ? run.template operator()<64, true>() : run.template operator()<64, false>();
    return bf16 ? run.template operator()<128, true>() : run.template operator()<128, false>();
}

}  // namespace fusionrt::cuda_ops
