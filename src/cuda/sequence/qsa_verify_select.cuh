#pragma once

#include "qsa_attention.h"
#include <cstdint>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kQsaVerifyThreads = 512;
constexpr int kQsaVerifyCapacity = 8192;
static_assert(kQsaVerifyCapacity / 32 == 256);  // one run per prefix lane

__device__ __forceinline__ uint32_t qsa_order_key(float s) {
    if (!(s == s)) return 0u;
    const float v = s + 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// One row of graph verification, up to 8192 visible four-token cells.
// Scan packed (above,equal) counts too: neither half can exceed 8192.
__device__ __forceinline__ unsigned qsa_verify_prefix(unsigned v, unsigned* totals) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    unsigned sum = v;
    // Only whole warps take this branch. Both block barriers are unconditional.
    if (t < 256) {
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += prev;
        }
        if (lane == 31) totals[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned part = lane < 8 ? totals[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d *= 2) {
            const unsigned prev = __shfl_up_sync(0xffffffffu, part, d);
            if (lane >= d) part += prev;
        }
        if (lane < 8) totals[lane] = part;
    }
    __syncthreads();
    return sum - v + (warp > 0 && warp < 8 ? totals[warp - 1] : 0u);
}

__global__ void __launch_bounds__(kQsaVerifyThreads)
k_qsa_verify_select(const float* __restrict__ scores, int32_t* __restrict__ blocks,
                    int cap, int top_k, const int* __restrict__ pos_dev) {
    constexpr int items = kQsaVerifyCapacity / kQsaVerifyThreads;
    __shared__ int bins[16][256];
    __shared__ unsigned totals[8], prefix, above;
    __shared__ unsigned ranks[256];
    const int m = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int eligible = min(cap, (*pos_dev + m) / kQsaBlockTokens);
    auto* dst = blocks + m * top_k;
    if (eligible <= top_k) {
        if (t < top_k) dst[t] = t < eligible ? t : -1;
        return;
    }
    unsigned key[items];
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int b = i * kQsaVerifyThreads + t;
        key[i] = b < eligible ? qsa_order_key(scores[m * cap + b]) : 0;
    }
    // One digit straddles the target rank. Carry the count of strictly
    // greater keys to the next pass, never the number of equal keys.
    unsigned cutoff = 0, skip = 0;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int i = lane; i < 256; i += 32) bins[warp][i] = 0;
        __syncwarp();
        const unsigned mask = ~(0xffffffffu >> (24 - shift));
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            if (i * kQsaVerifyThreads + t < eligible && (key[i] & mask) == cutoff)
                atomicAdd(&bins[warp][(key[i] >> shift) & 255u], 1);
        }
        __syncthreads();
        unsigned n = 0;
        if (t < 256) {
            #pragma unroll
            for (int w = 0; w < 16; ++w) n += bins[w][255 - t];
        }
        const unsigned lo = skip + qsa_verify_prefix(n, totals);
        if (t < 256 && lo < static_cast<unsigned>(top_k) && lo + n >= static_cast<unsigned>(top_k)) {
            prefix = cutoff | (static_cast<unsigned>(255 - t) << shift);
            above = lo;
        }
        __syncthreads();
        cutoff = prefix;
        skip = above;
    }

    // Count the winners and ties for each consecutive 32-cell run. The
    // exclusive rank is #greater + min(#equal, tie quota), in cell order.
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const bool valid = i * kQsaVerifyThreads + t < eligible;
        const unsigned gt = __ballot_sync(0xffffffffu, valid && key[i] > cutoff);
        const unsigned eq = __ballot_sync(0xffffffffu, valid && key[i] == cutoff);
        if (!lane) ranks[i * 16 + warp] = __popc(gt) + (static_cast<unsigned>(__popc(eq)) << 16);
    }
    __syncthreads();
    const unsigned counts = t < 256 ? ranks[t] : 0;
    const unsigned start = qsa_verify_prefix(counts, totals);
    if (t < 256) ranks[t] = start;
    __syncthreads();

    const unsigned before = (1u << lane) - 1u;
    const unsigned quota = static_cast<unsigned>(top_k) - skip;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int b = i * kQsaVerifyThreads + t;
        const bool gt = b < eligible && key[i] > cutoff;
        const bool eq = b < eligible && key[i] == cutoff;
        const unsigned gt_mask = __ballot_sync(0xffffffffu, gt);
        const unsigned eq_mask = __ballot_sync(0xffffffffu, eq);
        if (gt || eq) {
            const unsigned base = ranks[i * 16 + warp];
            const unsigned gt_rank = (base & 65535u) + __popc(gt_mask & before);
            const unsigned eq_rank = (base >> 16) + __popc(eq_mask & before);
            if (gt || eq_rank < quota) dst[gt_rank + min(eq_rank, quota)] = b;
        }
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
