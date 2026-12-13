#include "ranked_moe.h"
#include "../../core/moe_silu.h"
#include "../epilogue/epilogue_common.cuh"
#include "../epilogue/q8_1_store.cuh"
#include "packed_gemv_basis.cuh"
#include "weight_tiles.cuh"
#include "fusionrt/cuda_backend.h"
#include "fusionrt/weight_codec.h"

#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

using Codec = WeightCodec<DType::NVFP4>;
constexpr int kLanes = 16;
constexpr int kThreads = 128;
constexpr int kRowsPerBlock = kThreads / kLanes;
constexpr int kGroup = 32;
static_assert(Codec::kBlockSize == kLanes * 4 && kRowsPerBlock == kGroup / 4);

__global__ void pack_rows(const float4* x, BlockQ8_1* packed, int size) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < size / 4) store_q8_1x4<true, false, true>(x[v], packed + v / 8);
}

// Same 16 lanes, FMA order, and pairwise reduction as the mapped CPU dot.
// Use the existing packed basis and Q8_1 scale convention on both projections.
__device__ __forceinline__ float ranked_dot(const uint8_t* w, const BlockQ8_1* x, int row, int blocks) {
    const int lane = threadIdx.x % kLanes;
    w += static_cast<size_t>(row) * blocks * Codec::kBlockBytes;
    float total = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < blocks; ++i) {
        const auto* a = x + i * 2 + lane / 8;
        const auto b = packed_gemv_basis<DType::NVFP4, 4>(w + i * Codec::kBlockBytes, lane / 8, lane & 6);
        const int v = __dp4a((lane & 1) ? b.q.y : b.q.x, a->qs[lane & 7], 0);
        total = __fmaf_rn(__fmul_rn(b.p.scale, a->d), static_cast<float>(v), total);
    }
    #pragma unroll
    for (int shift = kLanes / 2; shift; shift /= 2)
        total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, shift, kLanes));
    return total;
}

__global__ void project_gate(RankedMoe p, const BlockQ8_1* x, BlockQ8_1* activation) {
    const int rank = blockIdx.y;
    const int id = p.ids[rank];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    const int blocks = p.hidden / Codec::kBlockSize;
    const size_t offset = static_cast<size_t>(slot) * blocks * Codec::kBlockBytes * p.intermediate;
    const int tile = blockIdx.x * kGroup;
    x += (rank / p.top_k) * (p.hidden / kGroup);
    __shared__ float4 act[kGroup / 4];
    #pragma unroll 1
    for (int i = 0; i < kGroup; i += kRowsPerBlock) {
        const int local = i + threadIdx.x / kLanes;
        const float g = ranked_dot(p.gate + offset, x, tile + local, blocks);
        const float u = ranked_dot(p.up + offset, x, tile + local, blocks);
        if (threadIdx.x % kLanes == 0)
            reinterpret_cast<float*>(act)[local] = moe_math::silu_up(
                __fmul_rn(g, p.gate_scale[id]), __fmul_rn(u, p.up_scale[id]));
    }
    __syncthreads();
    if (threadIdx.x < kGroup / 4)
        store_q8_1x4<true, false, true>(act[threadIdx.x], activation + rank * (p.intermediate / kGroup) + blockIdx.x);
}

__global__ void project_down(RankedMoe p, const BlockQ8_1* act, float* partials) {
    const int rank = blockIdx.y;
    const int id = p.ids[rank];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    const int blocks = p.intermediate / Codec::kBlockSize;
    const size_t offset = static_cast<size_t>(slot) * blocks * Codec::kBlockBytes * p.hidden;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanes;
    const float v = ranked_dot(p.down + offset, act + rank * (p.intermediate / kGroup), row, blocks);
    if (threadIdx.x % kLanes == 0) partials[rank * p.hidden + row] = v;
}

__global__ void reduce_routes(RankedMoe p, const float* hot, const float* cold, const float* shared,
                              bool residual, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.hidden) return;
    const int token = blockIdx.y;
    float sum = 0.0f;
    for (int k = 0; k < p.top_k; ++k) {
        const int rank = token * p.top_k + k;
        const int id = p.ids[rank];
        if (id < 0 || id >= p.experts) continue;
        const auto* src = p.slots[id] < 0 ? cold : hot;
        sum = __fadd_rn(sum, __fmul_rn(p.weights[rank], src[rank * p.hidden + i]));
    }
    const int index = token * p.hidden + i;
    if (shared) sum = __fadd_rn(sum, shared[index]);
    if (residual) sum = __fadd_rn(sum, out[index]);
    out[index] = sum;
}

}  // namespace

bool RankedMoe::supported(size_t gate_bytes, size_t up_bytes, size_t down_bytes) const {
    // These bounds are shared with the mapped AVX-512 chunk and short dot workspace.
    if (rows < 1 || rows > 8 || top_k < 1 || top_k > 64 / rows || top_k > experts ||
        hidden < 1 || hidden > 16384 || hidden % Codec::kBlockSize ||
        intermediate < 1 || intermediate > 16384 || intermediate % Codec::kBlockSize ||
        !gate || !up || !down || !gate_scale || !up_scale || !ids || !weights || !slots) return false;
    const size_t bytes = static_cast<size_t>(hidden / Codec::kBlockSize) * intermediate * Codec::kBlockBytes;
    return gate_bytes == bytes && up_bytes == bytes && down_bytes == bytes;
}

float* RankedMoe::project(CudaArena& scratch, const float* input, cudaStream_t stream) const {
    const int ranks = top_k * rows;
    const int total = hidden * rows;
    auto* partials = static_cast<float*>(scratch.alloc(static_cast<size_t>(ranks) * hidden * sizeof(float)));
    auto workspace = scratch.scoped_rewind();
    const size_t blocks = static_cast<size_t>(total + ranks * intermediate) / kGroup;
    auto* x = static_cast<BlockQ8_1*>(scratch.alloc(blocks * sizeof(BlockQ8_1)));
    auto* act = x + total / kGroup;
    pack_rows<<<(total / 4 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(input), x, total);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project_gate<<<dim3(intermediate / kGroup, ranks), kThreads, 0, stream>>>(*this, x, act);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project_down<<<dim3(hidden / kRowsPerBlock, ranks), kThreads, 0, stream>>>(*this, act, partials);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    return partials;
}

void RankedMoe::merge(const float* resident, const float* host, const float* shared, bool residual,
                      float* output, cudaStream_t stream) const {
    if (!resident || !host || !output) throw std::invalid_argument("Missing MoE route output");
    reduce_routes<<<dim3((hidden + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(
        *this, resident, host, shared, residual, output);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
}

}  // namespace fusionrt::cuda_ops
