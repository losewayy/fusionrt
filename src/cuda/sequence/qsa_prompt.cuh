#pragma once

// Flat FP16 after whole-prefix dequantization. Each warp owns eight K rows and
// 64 V columns, so neither async stage needs a CTA-wide reuse fence. The only
// cross-warp exchange is scores -> softmax -> probabilities. Keep the 32-cell
// tile and reductions of the general GQA kernel.
namespace {

__device__ __forceinline__ int qsa_prompt_token(const int32_t* rows, int tile, int lane,
                                                int pos, int blocks) {
    const int index = tile * 8 + (lane >> 2);
    int block = -1;
    if (index < blocks) block = rows[index];
    else if (index == blocks) block = pos >> 2;
    if (block < 0 || block > (pos >> 2)) return -1;
    const int token = block * 4 + (lane & 3);
    return token <= pos ? token : -1;
}

template<bool Value>
__device__ __forceinline__ void qsa_prompt_stage(const half* src, half* dst,
                                                 int token, int kvh, int warp, int lane) {
    // K: a whole 256-half row per warp transaction. V: four 64-half rows.
    constexpr int stride = Value ? 64 : 256;
    const int col = Value ? (lane & 7) * 8 : lane * 8;
    const int source_col = Value ? warp * 64 + col : col;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = Value ? 4 * i + (lane >> 3) : i;
        const int cell = Value ? row : 8 * warp + i;
        const int t = __shfl_sync(0xffffffffu, token, cell);
        const auto* ptr = src + (static_cast<int64_t>(t >= 0 ? t : 0) * 2 + kvh) * 256 + source_col;
        attention_copy_16(dst + attention_offset<stride>(row, col), ptr, t >= 0 ? 16 : 0);
    }
    attention_commit();
}

__device__ __forceinline__ unsigned qsa_prompt_pair(const float* q) {
    const auto a = *reinterpret_cast<const float2*>(q);
    const half2 pair = __floats2half2_rn(a.x, a.y);
    unsigned bits;
    std::memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

__global__ void __launch_bounds__(128, 2)
k_qsa_prompt_async_256(const float* __restrict__ q, const half* __restrict__ k,
                       const half* __restrict__ v, const int32_t* __restrict__ ids,
                       float* __restrict__ out, int stride, int start, int blocks, float scale) {
    struct Smem {
        alignas(16) half key[4][8 * 256];
        alignas(16) half value[4][32 * 64];
        alignas(16) float scores[8][32];
        alignas(16) half prob[8][40];
        float keep[8], denom[8];
    };
    __shared__ Smem sm;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = lane >> 2, pair = (lane & 3) * 2;
    const int pos = start + m;
    const int32_t* rows = ids + static_cast<int64_t>(m) * blocks;
    const int tiles = blocks / 8 + 1; // full selected tiles and the causal tail
    int token = qsa_prompt_token(rows, 0, lane, pos, blocks);
    qsa_prompt_stage<false>(k, sm.key[warp], token, kvh, warp, lane);

    // m16n8k16 A registers: the second eight rows are unused. Duplicate the
    // first eight to avoid a padded Q tile and repeated shared Q reads.
    const float* qr = q + static_cast<int64_t>(m) * stride + (kvh * 8 + h) * 256 + pair;
    uint2 qfrag[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        qfrag[i] = make_uint2(qsa_prompt_pair(qr + i * 16), qsa_prompt_pair(qr + i * 16 + 8));
    float2 output[8] = {};
    float peak[2] = {-1e30f, -1e30f};
    float mass[2] = {};
    for (int tile = 0; tile < tiles; ++tile) {
        qsa_prompt_stage<true>(v, sm.value[warp], token, kvh, warp, lane);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        float4 score = {};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 a = qfrag[i];
            const uint2 b = attention_load_b<false>(sm.key[warp] +
                attention_offset<256>(lane & 7, i * 16 + ((lane >> 3) & 1) * 8));
            attention_mma(score, make_uint4(a.x, a.x, a.y, a.y), b);
        }
        sm.scores[h][warp * 8 + pair] = score.x;
        sm.scores[h][warp * 8 + pair + 1] = score.y;
        __syncthreads(); // all score reads of K done; previous V product consumed prob
        const int next = qsa_prompt_token(rows, tile + 1, lane, pos, blocks);
        if (tile + 1 < tiles)
            qsa_prompt_stage<false>(k, sm.key[warp], next, kvh, warp, lane);
        else
            attention_commit(); // empty group after final V
        const bool valid = token >= 0;
        const bool active = __any_sync(0xffffffffu, valid);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int head = warp + 4 * r;
            const float a = valid ? sm.scores[head][lane] * scale : -1e30f;
            const float mt = attention_warp_max(a);
            const float prev = mass[r];
            const float old = peak[r];
            const float updated = active ? (prev > 0.f ? fmaxf(old, mt) : mt) : old;
            const float keep = active && prev > 0.f ? expf(old - updated) : 1.f;
            const float e = valid ? expf(a - updated) : 0.f;
            sm.prob[head][lane] = __float2half(e);
            const float sum = warp_reduce_sum(e);
            // Only lane 0 owns the sum. Broadcast it before the next iteration.
            const float total = __shfl_sync(0xffffffffu, sum, 0);
            peak[r] = updated;
            mass[r] = active ? prev * keep + total : prev;
            if (lane == 0) {
                sm.keep[head] = prev > 0.f ? keep : 0.f;
                sm.denom[head] = mass[r];
            }
        }
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (active) {
            const float factor = sm.keep[h];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                output[i].x *= factor;
                output[i].y *= factor;
            }
            #pragma unroll
            for (int kp = 0; kp < 32; kp += 16) {
                const uint4 a = attention_load_x4(sm.prob[lane & 7] + kp + ((lane >> 4) & 1) * 8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 b = attention_load_b<true>(sm.value[warp] +
                        attention_offset<64>(kp + (lane & 15), i * 8));
                    float4 acc = make_float4(output[i].x, output[i].y, 0.f, 0.f);
                    attention_mma(acc, a, b);
                    output[i] = make_float2(acc.x, acc.y);
                }
            }
        }
        __syncwarp(); // value storage is private to the producing warp
        token = next;
    }
    attention_wait();
    const float inv = sm.denom[h] > 0.f ? 1.f / sm.denom[h] : 0.f;
    auto* dst = out + (static_cast<int64_t>(m) * 16 + kvh * 8 + h) * 256 + warp * 64 + pair;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        *reinterpret_cast<float2*>(dst + 8 * i) = make_float2(output[i].x * inv, output[i].y * inv);
}

}  // namespace
