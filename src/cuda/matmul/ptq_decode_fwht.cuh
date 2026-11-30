#pragma once

// Included in hadamard_ops.cu after the source-index and Q8 store helpers.
// Each thread keeps the same lane in every plane so the low butterflies and
// quantization need only warp shuffles. Exchange across warps through shared memory.
template<int Block, bool AddNorm = false, int Gated = -1>
__global__ __launch_bounds__(AddNorm ? 1024 : Block >= 256 ? 256 : Block)
void k_ptq_decode_fwht(const float* __restrict__ x, const int8_t* __restrict__ signs,
                                  int4* __restrict__ out, int cols, int head_dim, int key_heads,
                                  const float* b = nullptr, const float* norm = nullptr,
                                  float* residual = nullptr, float eps = 0.f) {
    constexpr int threads = AddNorm ? 1024 : Block >= 256 ? 256 : Block;
    static_assert(Block >= threads);
    constexpr int planes = Block / threads;
    __shared__ float exchange[Block];
    const int tid = threadIdx.x, start = blockIdx.x * Block;
    float inv_rms = 1.f;
    if constexpr (AddNorm) {
        // Match the regular RMSNorm reduction. CTAs redundantly compute this
        // small input reduction to avoid serializing FWHT groups in one CTA.
        __shared__ float reduction[32];
        float sum = 0.f;
        for (int col = tid; col < cols; col += threads) {
            const float value = __ldg(x + col) + __ldg(b + col);
            if (residual && col == start + tid) residual[col] = value;
            sum += value * value;
        }
        inv_rms = rsqrtf(block_reduce_sum(sum, reduction) / static_cast<float>(cols) + eps);
    }
    float v[planes];
    #pragma unroll
    for (int p = 0; p < planes; ++p) {
        const int col = start + p * threads + tid;
        const int source = hadamard_source(col, cols, head_dim, key_heads);
        float value = x[source];
        if constexpr (AddNorm) value = (value + __ldg(b + source)) * inv_rms * __ldg(norm + source);
        if constexpr (Gated >= 0) value = gated_activation<Gated == 1>(value, x[cols + source]);
        v[p] = signs ? value * signs[col] : value;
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
