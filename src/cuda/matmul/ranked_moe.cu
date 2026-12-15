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
constexpr int kGroup = 32;
static_assert(Codec::kBlockSize == kLanes * 4);

__global__ void pack_rows(const float4* x, BlockQ8_1* packed, int size) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < size / 4) store_q8_1x4<true, false, true>(x[v], packed + v / 8);
}

// A thread owns both nibbles of each byte of one physical word. Their
// logical 16-lane indices are (4*g+t, 4*g+t+2), g=lane/2, t=lane%2.
// Keep both chains until after the original shifts 8 and 4.
constexpr int kOwners = 8;
constexpr int kDownRows = kThreads / kOwners;
static_assert(Codec::kBlockBytes == 9 * sizeof(unsigned));

// Pair consecutive occurrences of the same expert in rank order. Every warp
// sees the same immutable route list, hence the decision is block-uniform.
// supported() bounds the list at 64 ranks, including invalid and host routes.
constexpr int kFollower = -2;
constexpr int kSingle = -1;

__device__ __forceinline__ int paired_rank(const RankedMoe& p, int rank, int id) {
    const int n = p.rows * p.top_k;
    const int lane = threadIdx.x & 31;
    const unsigned low = __ballot_sync(0xffffffffu, lane < n && p.ids[lane] == id);
    unsigned high = 0;
    if (n > 32) high = __ballot_sync(0xffffffffu, lane + 32 < n && p.ids[lane + 32] == id);
    const auto matches = (static_cast<unsigned long long>(high) << 32) | low;
    const auto bit = 1ull << rank;
    if (__popcll(matches & (bit - 1)) & 1) return kFollower;
    const auto later = matches & ~(bit | (bit - 1));
    return __ffsll(static_cast<long long>(later)) - 1;  // zero mask gives kSingle
}

struct Projections {
    float2 first, second;
};

__device__ __forceinline__ void accumulate_word(float scale, int lo, int hi,
                                                const BlockQ8_1& x, int word, float2& acc) {
    const float d = __fmul_rn(scale, x.d);
    acc.x = __fmaf_rn(d, static_cast<float>(__dp4a(lo, x.qs[word], 0)), acc.x);
    acc.y = __fmaf_rn(d, static_cast<float>(__dp4a(hi, x.qs[word + 2], 0)), acc.y);
}

template<bool Pair>
__device__ __forceinline__ void consume_word(const unsigned* w, int lane, int word,
                                             const BlockQ8_1* x, const BlockQ8_1* peer,
                                             int index, Projections& acc) {
    const unsigned packed = __ldg(w + 1 + lane);
    const auto code = static_cast<uint8_t>(__ldg(w) >> ((lane / 2) * 8));
    const float scale = codec_detail::nvfp4_scale(code);
    const int lo = static_cast<int>(nvfp4_decode_word(packed, 0));
    const int hi = static_cast<int>(nvfp4_decode_word(packed, 4));
    accumulate_word(scale, lo, hi, x[index], word, acc.first);
    if constexpr (Pair) accumulate_word(scale, lo, hi, peer[index], word, acc.second);
}

__device__ __forceinline__ float fold_word(float2 v) {
    #pragma unroll
    for (int shift = 4; shift >= 2; shift /= 2) {
        v.x = __fadd_rn(v.x, __shfl_down_sync(0xffffffffu, v.x, shift, kOwners));
        v.y = __fadd_rn(v.y, __shfl_down_sync(0xffffffffu, v.y, shift, kOwners));
    }
    const float sum = __fadd_rn(v.x, v.y);
    return __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, 1, kOwners));
}

// Share coefficient loads and decoding, never sums. Two independent rows
// need twice the live accumulators, so halve the K unroll for that case.
template<bool Gate, bool Pair>
__device__ __forceinline__ Projections project_word(const uint8_t* w, const uint8_t* up,
                                                    const BlockQ8_1* x, const BlockQ8_1* peer,
                                                    size_t offset, int blocks) {
    const int lane = threadIdx.x % kOwners;
    const int word = (lane & 2) * 2 + (lane & 1);
    Projections g = {}, u = {};
    constexpr int unroll_k = Pair ? 2 : 4;
    #pragma unroll unroll_k
    for (int i = 0; i < blocks; ++i) {
        const int index = 2 * i + lane / 4;
        const size_t pos = offset + i * Codec::kBlockBytes;
        consume_word<Pair>(reinterpret_cast<const unsigned*>(w + pos), lane, word, x, peer, index, g);
        if constexpr (Gate)
            consume_word<Pair>(reinterpret_cast<const unsigned*>(up + pos), lane, word, x, peer, index, u);
    }
    Projections sums = {};
    sums.first.x = fold_word(g.first);
    if constexpr (Pair) sums.second.x = fold_word(g.second);
    if constexpr (Gate) {
        sums.first.y = fold_word(u.first);
        if constexpr (Pair) sums.second.y = fold_word(u.second);
    }
    return sums;
}

constexpr int kPromptExperts = 256;

// Pair all occurrences across this prompt group without moving any rank.
// A bucket owns ceil(hits/2) consecutive jobs. Each component has one writer.
// The host enqueues a bounded grid; jobs[0].x is the actual device count.
__global__ void pair_prompt_routes(RankedMoe p, int2* jobs) {
    __shared__ int count[kPromptExperts], base[kPromptExperts], size;
    const int e = threadIdx.x;
    const int n = p.rows * p.top_k;
    if (e == 0) size = 0;
    count[e] = 0;
    __syncthreads();
    for (int r = e; r < n; r += kPromptExperts) {
        const int id = p.ids[r];
        if (id >= 0 && id < kPromptExperts && p.slots[id] >= 0) atomicAdd(count + id, 1);
    }
    __syncthreads();
    const int hits = count[e];
    if (hits) {
        const int start = 1 + atomicAdd(&size, (hits + 1) / 2);
        base[e] = start;
        if (hits & 1) jobs[start + hits / 2].y = kSingle;
    }
    __syncthreads();
    if (e == 0) jobs[0] = make_int2(size, 0);
    for (int r = e; r < n; r += kPromptExperts) {
        const int id = p.ids[r];
        if (id < 0 || id >= kPromptExperts || p.slots[id] < 0) continue;
        const int pos = atomicSub(count + id, 1) - 1;
        int2& job = jobs[base[id] + pos / 2];
        if (pos & 1) job.y = r;
        else job.x = r;
    }
}

template<bool Multi, bool Group = false>
__global__ void project_gate(RankedMoe p, const BlockQ8_1* x, BlockQ8_1* activation, const int2* jobs) {
    if constexpr (Group) {
        if (static_cast<int>(blockIdx.y) >= jobs[0].x) return;
    }
    const int rank = Group ? jobs[blockIdx.y + 1].x : static_cast<int>(blockIdx.y);
    const int id = p.ids[rank];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    const int peer = Group ? jobs[blockIdx.y + 1].y : (Multi ? paired_rank(p, rank, id) : kSingle);
    if (peer == kFollower) return;
    const int blocks = p.hidden / Codec::kBlockSize;
    const int local = threadIdx.x / kOwners;
    const int row = blockIdx.x * kGroup + local;
    const size_t offset = (static_cast<size_t>(slot) * p.intermediate + row) * blocks * Codec::kBlockBytes;
    const int stride = p.hidden / kGroup;
    const auto* first = x + (rank / p.top_k) * stride;
    const auto v = peer < 0
        ? project_word<true, false>(p.gate, p.up, first, nullptr, offset, blocks)
        : project_word<true, true>(p.gate, p.up, first, x + (peer / p.top_k) * stride, offset, blocks);
    __shared__ float4 act[Multi ? 2 : 1][kGroup / 4];
    if (threadIdx.x % kOwners == 0) {
        const float gs = p.gate_scale[id], us = p.up_scale[id];
        reinterpret_cast<float*>(act[0])[local] = moe_math::silu_up(
            __fmul_rn(v.first.x, gs), __fmul_rn(v.first.y, us));
        if constexpr (Multi) {
            if (peer >= 0) reinterpret_cast<float*>(act[1])[local] = moe_math::silu_up(
                __fmul_rn(v.second.x, gs), __fmul_rn(v.second.y, us));
        }
    }
    __syncthreads();
    if (threadIdx.x < kGroup / 4) {
        const int pitch = p.intermediate / kGroup;
        store_q8_1x4<true, false, true>(act[0][threadIdx.x], activation + rank * pitch + blockIdx.x);
        if constexpr (Multi) {
            if (peer >= 0)
                store_q8_1x4<true, false, true>(act[1][threadIdx.x], activation + peer * pitch + blockIdx.x);
        }
    }
}

template<bool Multi, bool Group = false>
__global__ void project_down(RankedMoe p, const BlockQ8_1* act, float* partials, const int2* jobs) {
    if constexpr (Group) {
        if (static_cast<int>(blockIdx.y) >= jobs[0].x) return;
    }
    const int rank = Group ? jobs[blockIdx.y + 1].x : static_cast<int>(blockIdx.y);
    const int id = p.ids[rank];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    const int peer = Group ? jobs[blockIdx.y + 1].y : (Multi ? paired_rank(p, rank, id) : kSingle);
    if (peer == kFollower) return;
    const int blocks = p.intermediate / Codec::kBlockSize;
    const int row = blockIdx.x * kDownRows + threadIdx.x / kOwners;
    const size_t offset = (static_cast<size_t>(slot) * p.hidden + row) * blocks * Codec::kBlockBytes;
    const int stride = p.intermediate / kGroup;
    const auto* first = act + rank * stride;
    const auto v = peer < 0
        ? project_word<false, false>(p.down, nullptr, first, nullptr, offset, blocks)
        : project_word<false, true>(p.down, nullptr, first, act + peer * stride, offset, blocks);
    if (threadIdx.x % kOwners == 0) {
        partials[rank * p.hidden + row] = v.first.x;
        if (peer >= 0) partials[peer * p.hidden + row] = v.second.x;
    }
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
    const dim3 gate_grid(intermediate / kGroup, ranks), down_grid(hidden / kDownRows, ranks);
    const bool multi = rows > 1 && ranks <= 64;
    if (multi) project_gate<true><<<gate_grid, kGroup * kOwners, 0, stream>>>(*this, x, act, nullptr);
    else project_gate<false><<<gate_grid, kGroup * kOwners, 0, stream>>>(*this, x, act, nullptr);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    if (multi) project_down<true><<<down_grid, kThreads, 0, stream>>>(*this, act, partials, nullptr);
    else project_down<false><<<down_grid, kThreads, 0, stream>>>(*this, act, partials, nullptr);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    return partials;
}

float* RankedMoe::project_group(CudaArena& scratch, const float* input, int count, cudaStream_t stream) const {
    // Bound both the device rank workspace and the caller's mapped host workspace.
    constexpr int max_rows = 320;
    if (hidden != 2048 || intermediate != 512 || top_k != 8 || experts != kPromptExperts ||
        rows != 8 || count < rows || count > max_rows || count % rows || !input ||
        reinterpret_cast<uintptr_t>(input) % alignof(float4) != 0 ||
        !slots || !ids || !weights || !gate || !up || !down || !gate_scale || !up_scale) return nullptr;

    const int ranks = count * top_k;
    const int total = count * hidden;
    // Each expert contributes at most one unpaired rank, even in an all-hot group.
    const int capacity = ranks < experts ? ranks : (ranks + experts) / 2;
    const size_t output_bytes = static_cast<size_t>(ranks) * hidden * sizeof(float);
    const size_t job_bytes = static_cast<size_t>(capacity + 1) * sizeof(int2);
    const size_t packed_bytes = static_cast<size_t>(total + ranks * intermediate) / kGroup * sizeof(BlockQ8_1);
    // The output already occupies a whole number of arena alignment units.
    constexpr size_t alignment = 256;
    const auto start = fusionrt::detail::checked_align_up(scratch.used(), alignment);
    const auto needed = output_bytes + fusionrt::detail::checked_align_up(job_bytes, alignment) + packed_bytes;
    if (start > scratch.capacity() || needed > scratch.capacity() - start) return nullptr;

    auto* out = static_cast<float*>(scratch.alloc(output_bytes));
    auto work = scratch.scoped_rewind();
    auto* jobs = static_cast<int2*>(scratch.alloc(job_bytes));
    auto* x = static_cast<BlockQ8_1*>(scratch.alloc(packed_bytes));
    auto* act = x + total / kGroup;
    auto group = *this;
    group.rows = count;
    pair_prompt_routes<<<1, kPromptExperts, 0, stream>>>(group, jobs);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    pack_rows<<<(total / 4 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(input), x, total);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project_gate<true, true><<<dim3(intermediate / kGroup, capacity), kGroup * kOwners, 0, stream>>>(
        group, x, act, jobs);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project_down<true, true><<<dim3(hidden / kDownRows, capacity), kThreads, 0, stream>>>(
        group, act, out, jobs);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    return out;
}

void RankedMoe::merge(const float* resident, const float* host, const float* shared, bool residual,
                      float* output, cudaStream_t stream) const {
    if (!resident || !host || !output) throw std::invalid_argument("Missing MoE route output");
    reduce_routes<<<dim3((hidden + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(
        *this, resident, host, shared, residual, output);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
}

}  // namespace fusionrt::cuda_ops
