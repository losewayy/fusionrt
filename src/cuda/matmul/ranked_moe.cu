#include "ranked_moe.h"
#include "../../core/moe_silu.h"
#include "../epilogue/epilogue_common.cuh"
#include "../epilogue/q8_1_store.cuh"
#include "packed_gemv_basis.cuh"
#include "weight_tiles.cuh"
#include "fusionrt/cuda_context.h"
#include "fusionrt/packed_weight_source.h"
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
    if (v < size / 4) store_q8_1x4<true>(x[v], packed + v / 8);
}

// A thread owns both nibbles of each byte of one physical word. Their
// logical 16-lane indices are (4*g+t, 4*g+t+2), g=lane/2, t=lane%2.
// Keep both chains until after the original shifts 8 and 4.
constexpr int kOwners = 8;
constexpr int kDownRows = kThreads / kOwners;
static_assert(Codec::kBlockBytes == 9 * sizeof(unsigned));

constexpr int kSingle = -1;

// Each warp scans the same immutable route list. A leader owns the next
// Width occurrences, even when they straddle the two halves of the mask.
// Followers return without writing. All threads in a CTA agree on the list.
template<int Width>
__device__ __forceinline__ int collect_ranks(const RankedMoe& p, int id, int (&ranks)[Width]) {
    static_assert(Width == 2 || Width == 4);
    const int n = p.rows * p.top_k;
    const int lane = threadIdx.x & 31;
    const unsigned low = __ballot_sync(0xffffffffu, lane < n && p.ids[lane] == id);
    unsigned high = 0;
    if (n > 32) high = __ballot_sync(0xffffffffu, lane + 32 < n && p.ids[lane + 32] == id);
    const auto matches = (static_cast<unsigned long long>(high) << 32) | low;
    const auto bit = 1ull << ranks[0];
    if (__popcll(matches & (bit - 1)) % Width) return 0;
    auto later = matches & ~(bit | (bit - 1));
    const int count = min(Width, 1 + __popcll(later));
    #pragma unroll
    for (int i = 1; i < Width; ++i) {
        ranks[i] = __ffsll(static_cast<long long>(later)) - 1;
        later &= later - 1;
    }
    return count;
}

__device__ __forceinline__ void accumulate_word(float scale, int lo, int hi,
                                                const BlockQ8_1& x, int word, float2& acc) {
    const float d = __fmul_rn(scale, x.d);
    acc.x = __fmaf_rn(d, static_cast<float>(__dp4a(lo, x.qs[word], 0)), acc.x);
    acc.y = __fmaf_rn(d, static_cast<float>(__dp4a(hi, x.qs[word + 2], 0)), acc.y);
}

// A packed word has interleaved low and high nibbles. Convert both
// groups together, then restore the original dot-product lane order.
__device__ __forceinline__ unsigned decode_nvfp4_half(unsigned code) {
    unsigned positive;
    // Generic PRMT sign-extends bytes selected by a negative FP4 code.
    // The table is nonnegative, so those selectors return zero.
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(positive)
        : "r"(0x03020100u), "r"(0x0c080604u), "r"(code));
    const unsigned base = __byte_perm(0x7d7e7f80u, 0x74787a7cu, code & 0x7777u);
    // Each unsigned byte is 128 - abs(x) + 2*positive in [116,140].
    return (base + 2u * positive) ^ 0x80808080u;
}

// A decoded weight is shared; each token still has its own scale, running
// sums and final reduction. No two ranks accumulate into the same output.
template<int Count>
__device__ __forceinline__ void consume_word(const unsigned* w, int lane, int word,
                                             const BlockQ8_1* const* x, int index, float2 (&sum)[Count]) {
    const unsigned packed = __ldg(w + 1 + lane);
    const auto code = static_cast<uint8_t>(__ldg(w) >> ((lane / 2) * 8));
    const float scale = codec_detail::nvfp4_scale(code);
    const unsigned ab = decode_nvfp4_half(packed);
    const unsigned cd = decode_nvfp4_half(packed >> 16);
    const int lo = static_cast<int>(__byte_perm(ab, cd, 0x6420u));
    const int hi = static_cast<int>(__byte_perm(ab, cd, 0x7531u));
    #pragma unroll
    for (int i = 0; i < Count; ++i) accumulate_word(scale, lo, hi, x[i][index], word, sum[i]);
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

template<bool Gate, int Count, bool Fixed>
__device__ __forceinline__ void project_ranks(const RankedMoe& p, const int* ranks, int id, int slot,
                                              const BlockQ8_1* input, BlockQ8_1* act, float* out) {
    const int hidden = Fixed ? 2048 : p.hidden;
    const int intermediate = Fixed ? 512 : p.intermediate;
    const int top_k = Fixed ? 8 : p.top_k;
    const int blocks = (Gate ? hidden : intermediate) / Codec::kBlockSize;
    const int rows = Gate ? intermediate : hidden;
    const int lane = threadIdx.x % kOwners;
    const int word = (lane & 2) * 2 + (lane & 1);
    const int local = threadIdx.x / kOwners;
    const int row = blockIdx.x * (Gate ? kGroup : kDownRows) + local;
    const size_t offset = (static_cast<size_t>(slot) * rows + row) * blocks * Codec::kBlockBytes;
    const auto* w = reinterpret_cast<const unsigned*>((Gate ? p.gate : p.down) + offset);
    const BlockQ8_1* x[Count];
    #pragma unroll
    for (int i = 0; i < Count; ++i)
        x[i] = input + (Gate ? ranks[i] / top_k : ranks[i]) * (2 * blocks) + lane / 4;

    float2 g[Count] = {}, u[Count] = {};
    constexpr int unroll_k = Count == 1 ? 4 : Count == 2 ? 2 : 1;
    constexpr int stride = Codec::kBlockBytes / sizeof(unsigned);
    #pragma unroll unroll_k
    for (int i = 0; i < blocks; ++i) {
        consume_word(w + i * stride, lane, word, x, i * 2, g);
        if constexpr (Gate) {
            const auto* up = reinterpret_cast<const unsigned*>(p.up + offset);
            consume_word(up + i * stride, lane, word, x, i * 2, u);
        }
    }
    if constexpr (Gate) {
        __shared__ float4 values[Count][kGroup / 4];
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            const float gate = fold_word(g[j]), up = fold_word(u[j]);
            if (!lane) reinterpret_cast<float*>(values[j])[local] = moe_math::silu_up(
                __fmul_rn(gate, p.gate_scale[id]), __fmul_rn(up, p.up_scale[id]));
        }
        __syncthreads();
        if (threadIdx.x < kGroup / 4) {
            #pragma unroll
            for (int j = 0; j < Count; ++j)
                store_q8_1x4<true>(values[j][threadIdx.x],
                    act + ranks[j] * (intermediate / kGroup) + blockIdx.x);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            const float v = fold_word(g[j]);
            if (!lane) out[ranks[j] * hidden + row] = v;
        }
    }
}

// The mapped AVX-512 kernel keeps one FMA chain per column modulo 16.
// Each CUDA thread owns four consecutive chains. Keep the same power-of-two
// scaling even at the edges of the float exponent range.
constexpr int kFp8Owners = kLanes / 4;
constexpr int kFp8Rows = kThreads / kFp8Owners;

__device__ __forceinline__ float4 fp8_weights(const unsigned* w) {
    const float4 v = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(__ldg(w));
    return make_float4(v.x * 0x1p-8f, v.y * 0x1p-8f, v.z * 0x1p-8f, v.w * 0x1p-8f);
}

__device__ __forceinline__ void fp8_accumulate(float4& v, float4 w, float4 x) {
    v.x = __fmaf_rn(w.x, x.x, v.x);
    v.y = __fmaf_rn(w.y, x.y, v.y);
    v.z = __fmaf_rn(w.z, x.z, v.z);
    v.w = __fmaf_rn(w.w, x.w, v.w);
}

__device__ __forceinline__ float fp8_fold(float4 v) {
    // Logical shifts 8,4 cross threads; shifts 2,1 are local.
    #pragma unroll
    for (int shift = 2; shift >= 1; shift /= 2) {
        v.x = __fadd_rn(v.x, __shfl_down_sync(0xffffffffu, v.x, shift, kFp8Owners));
        v.y = __fadd_rn(v.y, __shfl_down_sync(0xffffffffu, v.y, shift, kFp8Owners));
        v.z = __fadd_rn(v.z, __shfl_down_sync(0xffffffffu, v.z, shift, kFp8Owners));
        v.w = __fadd_rn(v.w, __shfl_down_sync(0xffffffffu, v.w, shift, kFp8Owners));
    }
    return __fadd_rn(__fadd_rn(v.x, v.z), __fadd_rn(v.y, v.w));
}

__device__ __forceinline__ float fp8_scale(float sum, float scale) {
    const float eff = __fmul_rn(scale, 256.f);
    return isfinite(eff) ? __fmul_rn(sum, eff) : __fmul_rn(__fmul_rn(sum, scale), 256.f);
}

template<bool Gate, int Width>
__global__ void project_fp8(RankedMoe p, const float* input, float* out) {
    int ranks[Width] = {static_cast<int>(blockIdx.y)};
    const int id = p.ids[ranks[0]];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    int count = 1;
    if constexpr (Width > 1) {
        count = collect_ranks(p, id, ranks);
        if (!count) return;
    }
    const int cols = Gate ? p.hidden : p.intermediate;
    const int rows = Gate ? p.intermediate : p.hidden;
    const int lane = threadIdx.x % kFp8Owners;
    const int row = blockIdx.x * kFp8Rows + threadIdx.x / kFp8Owners;
    const size_t offset = static_cast<size_t>(slot) * channel_fp8_planar_bytes(rows, cols);
    const auto* first = (Gate ? p.gate : p.down) + offset;
    const auto* w = reinterpret_cast<const unsigned*>(first + row * cols);
    const unsigned* up = nullptr;
    if constexpr (Gate) up = reinterpret_cast<const unsigned*>(p.up + offset + row * cols);
    const float4* x[Width];
    #pragma unroll
    for (int i = 0; i < Width; ++i) {
        if (i < count) x[i] = reinterpret_cast<const float4*>(
            input + (Gate ? ranks[i] / p.top_k : ranks[i]) * cols);
    }
    float4 g[Width] = {}, u[Width] = {};
    #pragma unroll 4
    for (int col = lane; col < cols / 4; col += kFp8Owners) {
        const float4 a = fp8_weights(w + col);
        float4 b;
        if constexpr (Gate) b = fp8_weights(up + col);
        #pragma unroll
        for (int i = 0; i < Width; ++i) {
            if (i >= count) continue;
            const float4 v = __ldg(x[i] + col);
            fp8_accumulate(g[i], a, v);
            if constexpr (Gate) fp8_accumulate(u[i], b, v);
        }
    }
    #pragma unroll
    for (int i = 0; i < Width; ++i) {
        if (i >= count) continue;
        const float a = fp8_fold(g[i]);
        float b;
        if constexpr (Gate) b = fp8_fold(u[i]);
        if (!lane) {
            float v = fp8_scale(a, reinterpret_cast<const float*>(first + rows * cols)[row]);
            if constexpr (Gate) {
                const float uv = fp8_scale(b, reinterpret_cast<const float*>(p.up + offset + rows * cols)[row]);
                v = moe_math::silu_up(__fmul_rn(v, p.gate_scale ? p.gate_scale[id] : 1.f),
                                      __fmul_rn(uv, p.up_scale ? p.up_scale[id] : 1.f));
            }
            out[ranks[i] * rows + row] = v;
        }
    }
}

template<int Width>
void launch_fp8(const RankedMoe& p, int ranks, const float* x, float* act, float* out, cudaStream_t stream) {
    project_fp8<true, Width><<<dim3(p.intermediate / kFp8Rows, ranks), kThreads, 0, stream>>>(p, x, act);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project_fp8<false, Width><<<dim3(p.hidden / kFp8Rows, ranks), kThreads, 0, stream>>>(p, act, out);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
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

template<bool Gate, int Width, bool Group = false>
__global__ void project(RankedMoe p, const BlockQ8_1* x, BlockQ8_1* act, float* out, const int2* jobs) {
    int ranks[Width];
    if constexpr (Group) {
        static_assert(Width == 2);
        if (static_cast<int>(blockIdx.y) >= jobs[0].x) return;
        const int2 job = jobs[blockIdx.y + 1];
        ranks[0] = job.x;
        ranks[1] = job.y;
    } else {
        ranks[0] = static_cast<int>(blockIdx.y);
    }
    const int id = p.ids[ranks[0]];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    int count = 1;
    if constexpr (Group) {
        count += ranks[1] != kSingle;
    } else if constexpr (Width > 1) {
        count = collect_ranks(p, id, ranks);
        if (!count) return;
    }
    constexpr bool fixed = Width == 4;
    if (count == 1) project_ranks<Gate, 1, fixed>(p, ranks, id, slot, x, act, out);
    if constexpr (Width >= 2) {
        if (count == 2) project_ranks<Gate, 2, fixed>(p, ranks, id, slot, x, act, out);
    }
    if constexpr (Width == 4) {
        if (count == 3) project_ranks<Gate, 3, fixed>(p, ranks, id, slot, x, act, out);
        if (count == 4) project_ranks<Gate, 4, fixed>(p, ranks, id, slot, x, act, out);
    }
}

// With just one row, serial gate and up dot products leave very few
// active warps per SM. Let two teams consume the same input at once.
// Both use the original lane ownership and reduction order.
__global__ __launch_bounds__(512)
void project_single_gate(RankedMoe p, const BlockQ8_1* input, BlockQ8_1* act) {
    constexpr int columns = 512, blocks = 2048 / Codec::kBlockSize;
    constexpr int stride = Codec::kBlockBytes / sizeof(unsigned);
    constexpr int team_size = kGroup * kOwners;
    static_assert(team_size == 256);
    const int rank = blockIdx.y;
    const int id = p.ids[rank];
    if (id < 0 || id >= p.experts) return;
    const int slot = p.slots[id];
    if (slot < 0) return;
    const int team = threadIdx.x / team_size;
    const int col = (threadIdx.x % team_size) / kOwners;
    const int lane = threadIdx.x % kOwners;
    const int word = (lane & 2) * 2 + (lane & 1);
    const size_t row = static_cast<size_t>(slot) * columns + blockIdx.x * kGroup + col;
    const auto* w = reinterpret_cast<const unsigned*>(team ? p.up : p.gate) + row * blocks * stride;
    const BlockQ8_1* x[] = {input + lane / 4};
    float2 dot[1]{};
    #pragma unroll 4
    for (int i = 0; i < blocks; ++i)
        consume_word(w + i * stride, lane, word, x, i * 2, dot);

    __shared__ float4 plane[2][kGroup / 4];
    const float scale = (team ? p.up_scale : p.gate_scale)[id];
    const float value = fold_word(dot[0]);
    if (!lane) reinterpret_cast<float*>(plane[team])[col] = __fmul_rn(value, scale);
    __syncthreads();
    // One warp combines a complete activation group and packs its eight float4s.
    if (threadIdx.x < kGroup) {
        const int i = threadIdx.x;
        auto* gate = reinterpret_cast<float*>(plane[0]);
        const auto* up = reinterpret_cast<const float*>(plane[1]);
        gate[i] = moe_math::silu_up(gate[i], up[i]);
        __syncwarp();
        if (i < kGroup / 4)
            store_q8_1x4<true>(plane[0][i], act + rank * (columns / kGroup) + blockIdx.x);
    }
}

template<int Width, bool Group = false>
void launch_projections(const RankedMoe& p, int ranks, BlockQ8_1* x, BlockQ8_1* act, float* out,
                  const int2* jobs, cudaStream_t stream) {
    const dim3 grid(p.intermediate / kGroup, ranks);
    if (Width == 1 && !Group && p.rows == 1 && p.hidden == 2048 && p.intermediate == 512 && p.top_k == 8)
        project_single_gate<<<grid, 512, 0, stream>>>(p, x, act);
    else
        project<true, Width, Group><<<grid, kGroup * kOwners, 0, stream>>>(p, x, act, nullptr, jobs);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    project<false, Width, Group><<<dim3(p.hidden / kDownRows, ranks), kThreads, 0, stream>>>(
        p, act, nullptr, out, jobs);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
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
        !gate || !up || !down || !ids || !weights || !slots) return false;
    if (channel_fp8) {
        constexpr int block = WeightCodec<DType::F8_E4M3_SCALED>::kBlockSize;
        static_assert(block % kFp8Rows == 0);
        return hidden % block == 0 && intermediate % block == 0 &&
            gate_bytes == channel_fp8_planar_bytes(intermediate, hidden) && up_bytes == gate_bytes &&
            down_bytes == channel_fp8_planar_bytes(hidden, intermediate);
    }
    if (!gate_scale || !up_scale) return false;
    const size_t bytes = static_cast<size_t>(hidden / Codec::kBlockSize) * intermediate * Codec::kBlockBytes;
    return gate_bytes == bytes && up_bytes == bytes && down_bytes == bytes;
}

float* RankedMoe::project(CudaArena& scratch, const float* input, cudaStream_t stream) const {
    const int ranks = top_k * rows;
    const int total = hidden * rows;
    auto* partials = static_cast<float*>(scratch.alloc(static_cast<size_t>(ranks) * hidden * sizeof(float)));
    auto workspace = scratch.scoped_rewind();
    if (channel_fp8) {
        auto* activations = static_cast<float*>(scratch.alloc(static_cast<size_t>(ranks) * intermediate * sizeof(float)));
        if (rows == 1) launch_fp8<1>(*this, ranks, input, activations, partials, stream);
        else launch_fp8<2>(*this, ranks, input, activations, partials, stream);
        return partials;
    }
    const size_t blocks = static_cast<size_t>(total + ranks * intermediate) / kGroup;
    auto* x = static_cast<BlockQ8_1*>(scratch.alloc(blocks * sizeof(BlockQ8_1)));
    auto* act = x + total / kGroup;
    pack_rows<<<(total / 4 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(input), x, total);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    // Repeated hits are common during verification. Fixed projection strides
    // keep the extra accumulators in registers for this geometry.
    if (rows == 1 || ranks > 64)
        launch_projections<1>(*this, ranks, x, act, partials, nullptr, stream);
    else if (hidden == 2048 && intermediate == 512 && top_k == 8)
        launch_projections<4>(*this, ranks, x, act, partials, nullptr, stream);
    else
        launch_projections<2>(*this, ranks, x, act, partials, nullptr, stream);
    return partials;
}

float* RankedMoe::project_group(CudaArena& scratch, const float* input, int count, cudaStream_t stream) const {
    // Bound both the device rank workspace and the caller's mapped host workspace.
    constexpr int max_rows = 320;
    if (channel_fp8 || hidden != 2048 || intermediate != 512 || top_k != 8 || experts != kPromptExperts ||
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
    launch_projections<2, true>(group, capacity, x, act, out, jobs, stream);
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
