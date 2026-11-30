#pragma once

// Included in hadamard_ops.cu after the source-index and Q8 store helpers.
// Each thread keeps the same lane in every plane so the low butterflies and
// quantization need only warp shuffles. Exchange across warps through shared memory.
template<int Block>
__global__ void k_ptq_decode_fwht(const float* __restrict__ x, const int8_t* __restrict__ signs,
                                  int4* __restrict__ out, int cols, int head_dim, int key_heads) {
    constexpr int threads = Block >= 256 ? 256 : Block;
    constexpr int planes = Block / threads;
    __shared__ float exchange[Block];
    const int tid = threadIdx.x, start = blockIdx.x * Block;
    float v[planes];
    #pragma unroll
    for (int p = 0; p < planes; ++p) {
        const int col = start + p * threads + tid;
        const float a = x[hadamard_source(col, cols, head_dim, key_heads)];
        v[p] = signs ? a * signs[col] : a;
    }
    #pragma unroll
    for (int span = 1; span < 32; span *= 2) {
        #pragma unroll
        for (int p = 0; p < planes; ++p) {
            const float b = __shfl_xor_sync(0xffffffffu, v[p], span);
            v[p] = tid & span ? b - v[p] : v[p] + b;
        }
    }
    #pragma unroll
    for (int span = 32; span < threads; span *= 2) {
        #pragma unroll
        for (int p = 0; p < planes; ++p) exchange[p * threads + tid] = v[p];
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < planes; ++p) {
            const float b = exchange[p * threads + (tid ^ span)];
            v[p] = tid & span ? b - v[p] : v[p] + b;
        }
        if (span * 2 < threads) __syncthreads();
    }
    #pragma unroll
    for (int span = 1; span < planes; span *= 2) {
        #pragma unroll
        for (int p = 0; p < planes; ++p) if (!(p & span)) {
            const float a = v[p], b = v[p + span];
            v[p] = a + b;
            v[p + span] = a - b;
        }
    }
    const float scale = rsqrtf(static_cast<float>(Block));
    #pragma unroll
    for (int p = 0; p < planes; ++p)
        store_ptq_decode_q8(v[p] * scale, out + (start + p * threads + tid) / 32 * 4);
}
