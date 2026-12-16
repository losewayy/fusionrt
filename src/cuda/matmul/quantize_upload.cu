#include "quantize_upload.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {
// BF16 magnitude bits sort monotonically. Break ties toward the first lane,
// as the host signed-peak quantizers do. Signed zeros never win on the host.
template<int Group>
__device__ float peak_value(unsigned bits, float x, int lane) {
    int key = int((bits & 0x7fffu) << 5) | (31 - lane);
    #pragma unroll
    for (int d = Group / 2; d; d >>= 1)
        key = max(key, __shfl_xor_sync(0xffffffffu, key, d, Group));
    const float winner = __shfl_sync(0xffffffffu, x, 31 - (key & 31));
    return key < 32 ? 0.f : winner;
}

__device__ int rounded(float x, float inv, int lo, int hi) {
    return max(lo, min(hi, int(roundf(__fmul_rn(x, inv)))));
}

template<DType Type>
__global__ void compress_dense(const uint16_t* src, void* dst) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned bits = src[blockIdx.x * 256 + t];
    const float x = __uint_as_float(bits << 16);
    const float peak = peak_value<Type == DType::Q6_A ? 16 : 32>(bits, x, lane);
    if constexpr (Type == DType::Q4_A) {
        auto& out = static_cast<BlockQ4_A*>(dst)[blockIdx.x];
        const float d = __fdiv_rn(peak, -8.f);
        const float inv = d != 0.f ? __fdiv_rn(1.f, d) : 0.f;
        const int q = max(0, min(15, __float2int_rz(__fadd_rn(__fmul_rn(x, inv), 8.5f))));
        const int hi = __shfl_xor_sync(0xffffffffu, q, 16);
        if (lane < 16) reinterpret_cast<uint8_t*>(out.qs)[warp * 16 + lane] = q | (hi << 4);
        if (!lane) out.d[warp] = __half_as_ushort(__float2half_rn(d));
    } else if constexpr (Type == DType::Q8_A) {
        auto& out = static_cast<BlockQ8_A*>(dst)[blockIdx.x];
        const float d = __fdiv_rn(fabsf(peak), 127.f);
        const float inv = d != 0.f ? __fdiv_rn(1.f, d) : 0.f;
        reinterpret_cast<int8_t*>(out.qs)[t] = rounded(x, inv, -127, 127);
        if (!lane) out.d[warp] = __half_as_ushort(__float2half_rn(d));
    } else {
        auto& out = static_cast<BlockQ6_A*>(dst)[blockIdx.x];
        __shared__ unsigned maximum;
        __shared__ uint8_t codes[256];
        if (!t) maximum = 0;
        const int i = t & 15;
        const float sc = peak == 0.f ? 0.f : __fdiv_rn(-peak, 32.f);
        __syncthreads();
        if (!i) atomicMax(&maximum, __float_as_uint(fabsf(sc)));
        __syncthreads();
        // Q6 alone uses the *rounded* fp16 scale for quantization.
        const auto h = __float2half_rn(__fdiv_rn(__uint_as_float(maximum), 127.f));
        const float d = __half2float(h);
        if (!t) out.d = __half_as_ushort(h);
        if (t < 14) out.padding[t] = 0;
        const int qs = d == 0.f ? 0 : rounded(sc, __fdiv_rn(1.f, d), -127, 127);
        if (!i) out.scale[t / 16] = qs;
        const float eff = __fmul_rn(d, float(qs));
        // Empty superblocks are all zero. Empty groups in nonempty blocks encode 32.
        codes[t] = d == 0.f ? 0 : eff == 0.f ? 32 : 32 + rounded(x, __fdiv_rn(1.f, eff), -32, 31);
        __syncthreads();
        if (t < 128) {
            const int b = (t / 16) * 32 + i;
            out.ql[t / 16][i] = (codes[b] & 15) | ((codes[b + 16] & 15) << 4);
        }
        if (t < 64) {
            const int b = (t / 16) * 64 + i;
            out.qh[t / 16][i] = (codes[b] >> 4) | ((codes[b + 16] >> 4) << 2)
                              | ((codes[b + 32] >> 4) << 4) | ((codes[b + 48] >> 4) << 6);
        }
    }
}
}  // namespace

void quantize_bf16_upload(const uint16_t* src, void* dst, DType type, int blocks, cudaStream_t stream) {
    if (type == DType::Q4_A) compress_dense<DType::Q4_A><<<blocks, 256, 0, stream>>>(src, dst);
    else if (type == DType::Q6_A) compress_dense<DType::Q6_A><<<blocks, 256, 0, stream>>>(src, dst);
    else if (type == DType::Q8_A) compress_dense<DType::Q8_A><<<blocks, 256, 0, stream>>>(src, dst);
    else throw std::invalid_argument("Unsupported BF16 upload format");
}
}  // namespace fusionrt::cuda_ops
