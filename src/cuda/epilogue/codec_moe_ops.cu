#include "epilogue_common.cuh"
#include "fusionrt/cuda/epilogue_kernels.h"
#include "q8_1_store.cuh"
#include "moe_q8_workspace.h"
#include "../matmul/packed_gemv_basis.cuh"
#include "../matmul/weight_tiles.cuh"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <climits>

namespace fusionrt::cuda_ops {

namespace {

struct RouterChoice {
    int index = INT_MAX;
    float score = -INFINITY;

    __device__ void consider(int i, float s) {
        if (!isnan(s) && (s > score || (s == score && i < index))) {
            index = i;
            score = s;
        }
    }

    __device__ int select(int first, bool first_nan) {
        constexpr unsigned warp = 0xffffffffu;
        // The original ordered scan keeps a NaN only if it is the first eligible entry.
        const int earliest = __reduce_min_sync(warp, first);
        if (__any_sync(warp, first == earliest && first_nan)) return earliest;
        for (int off = 16; off > 0; off /= 2) {
            const int other = __shfl_down_sync(warp, index, off);
            const float value = __shfl_down_sync(warp, score, off);
            consider(other, value);
        }
        return __shfl_sync(warp, index, 0);
    }
};

__device__ void filter_router_groups(float* probs, const float* bias, int ne, int groups, int groups_used) {
    const int lane = threadIdx.x;
    constexpr int slots = 4;
    constexpr unsigned warp = 0xffffffffu;
    const int width = ne / groups;
    float scores[slots];
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int g = slot * 32 + lane;
        float first = -INFINITY, second = -INFINITY;
        if (g < groups) {
            for (int e = g * width; e < (g + 1) * width; ++e) {
                const float score = load_with_bias<true>(probs, bias, e);
                second = fmaxf(second, fminf(first, score));
                first = fmaxf(first, score);
            }
        }
        scores[slot] = first + second;
    }
    unsigned picked = 0;
    for (int rank = 0; rank < groups_used; ++rank) {
        RouterChoice best;
        int first = INT_MAX;
        bool first_nan = false;
        #pragma unroll
        for (int slot = 0; slot < slots; ++slot) {
            const int g = slot * 32 + lane;
            if (g < groups && !(picked & (1u << slot))) {
                if (first == INT_MAX) {
                    first = g;
                    first_nan = isnan(scores[slot]);
                }
                best.consider(g, scores[slot]);
            }
        }
        const int g = best.select(first, first_nan);
        if (lane == g % 32) picked |= 1u << (g / 32);
    }
    const unsigned g0 = __ballot_sync(warp, picked & 1u);
    const unsigned g1 = __ballot_sync(warp, picked & 2u);
    const unsigned g2 = __ballot_sync(warp, picked & 4u);
    const unsigned g3 = __ballot_sync(warp, picked & 8u);
    for (int e = lane; e < ne; e += 32) {
        const int g = e / width;
        const unsigned mask = g < 64 ? (g < 32 ? g0 : g1) : (g < 96 ? g2 : g3);
        if (!(mask & (1u << (g % 32)))) probs[e] = -1.0f;
    }
    __syncwarp();
}

__global__ void k_moe_topk_router(const float* __restrict__ logits, int* __restrict__ topk_idx,
                                  float* __restrict__ topk_weight, int ne, int top_k, bool norm_topk,
                                  const float* selection_bias, bool sigmoid, float scale,
                                  int groups, int groups_used) {
    logits += static_cast<size_t>(blockIdx.x) * ne;
    topk_idx += static_cast<size_t>(blockIdx.x) * top_k;
    topk_weight += static_cast<size_t>(blockIdx.x) * top_k;
    extern __shared__ float probs[];
    const int lane = threadIdx.x;
    if (sigmoid) {
        for (int e = lane; e < ne; e += 32) probs[e] = 1.0f / (1.0f + expf(-logits[e]));
    } else {
        for (int e = lane; e < ne; e += 32) probs[e] = logits[e];
        __syncwarp();
        float max_l = -INFINITY;
        if (lane == 0) {
            for (int e = 0; e < ne; ++e) max_l = fmaxf(max_l, probs[e]);
        }
        max_l = __shfl_sync(0xffffffffu, max_l, 0);
        for (int e = lane; e < ne; e += 32) probs[e] = expf(probs[e] - max_l);
        __syncwarp();
        // Preserve the original FP32 summation order.
        float sum = 0.0f;
        if (lane == 0) {
            for (int e = 0; e < ne; ++e) sum += probs[e];
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        for (int e = lane; e < ne; e += 32) probs[e] /= sum;
    }
    __syncwarp();
    if (groups_used < groups) filter_router_groups(probs, selection_bias, ne, groups, groups_used);

    float weight_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        RouterChoice best;
        int first = INT_MAX;
        bool first_nan = false;
        for (int e = lane; e < ne; e += 32) {
            const float p = probs[e];
            if (p == -1.0f) continue;
            const float score = selection_bias ? p + selection_bias[e] : p;
            if (first == INT_MAX) {
                first = e;
                first_nan = isnan(score);
            }
            best.consider(e, score);
        }
        const int e = best.select(first, first_nan);
        if (lane == 0) {
            topk_idx[k] = e;
            topk_weight[k] = probs[e];
            weight_sum += probs[e];
            probs[e] = -1.0f;
        }
        __syncwarp();
    }
    if (lane == 0) {
        if (norm_topk) {
            weight_sum = fmaxf(weight_sum, 0x1p-14f);
            for (int k = 0; k < top_k; ++k) topk_weight[k] /= weight_sum;
        }
        if (scale != 1.0f) {
            for (int k = 0; k < top_k; ++k) topk_weight[k] *= scale;
        }
    }
}

template <int Format>
__device__ float moe_warp_dot(const float* x, const void* weights, int row, int cols) {
    const int lane = threadIdx.x & 31;
    if constexpr (Format == 5 || Format == 7) {
        using W = std::conditional_t<Format == 5, BlockQ4_K, BlockQ5_K>;
        return warp_reduce_sum(affine_k_lane_dot(x, static_cast<const W*>(weights), row, cols, lane));
    } else if constexpr (Format == 6) {
        return warp_reduce_sum(q6_k_lane_dot(x, static_cast<const BlockQ6_K*>(weights), row, cols, lane));
    }
    float acc = 0.0f;
    for (int base = 0; base + lane < cols; base += 32) {
        float w;
        if constexpr (Format == -1) w = __ldg(static_cast<const float*>(weights) + static_cast<int64_t>(row) * cols + base + lane);
        else w = dequant_weight_elem<Format>(weights, row, base, lane, cols);
        acc += __ldg(x + base + lane) * w;
    }
    return warp_reduce_sum(acc);
}

template<class Codec>
__device__ float codec_warp_dot(const float* x, const uint8_t* weight, int row, int cols) {
    const int lane = threadIdx.x & 31;
    const int blocks = cols / Codec::kBlockSize;
    const auto* b = weight + static_cast<size_t>(row) * blocks * Codec::kBlockBytes;
    float sum = 0.0f;
    constexpr int lanes = Codec::kWarpBlockLanes;
    constexpr int step = 32 / lanes;
    const int lane_block = lane / lanes;
    for (int block = lane_block; block < blocks; block += step)
        sum += Codec::warp_dot_block(b + block * Codec::kBlockBytes,
                                     x + block * Codec::kBlockSize, lane % lanes);
    return warp_reduce_sum(sum);
}

template<class Codec>
__global__ void k_codec_gemv(const float* x, const uint8_t* w, float* out, int rows, int n, int k) {
    const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (col >= n) return;
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const float sum = codec_warp_dot<Codec>(x + static_cast<int64_t>(row) * k, w, col, k);
        if ((threadIdx.x & 31) == 0) out[static_cast<int64_t>(row) * n + col] = sum;
    }
}

template<class Codec, int WeightRows = 1>
__global__ void k_codec_gemv_q8_1(const BlockQ8_1* __restrict__ x, const uint8_t* __restrict__ w,
                                  float* __restrict__ out, int n, int k) {
    constexpr int groups = Codec::kBlockSize / 32;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * WeightRows;
    if (col >= n) return;
    const int lane = threadIdx.x & 31;
    constexpr int block_lanes = Codec::kInt8BlockLanes;
    const int word = lane % block_lanes;
    const int blocks = k / Codec::kBlockSize;
    const auto* qx = x + static_cast<int64_t>(blockIdx.y) * (k / 32);
    const auto* b = w + static_cast<int64_t>(col) * blocks * Codec::kBlockBytes;
    float sum[WeightRows]{};
    for (int block = lane / block_lanes; block < blocks; block += 32 / block_lanes) {
        const auto* packed = b + block * Codec::kBlockBytes;
        if constexpr (Codec::kHasWarpInt8Block) {
            codec_detail::Ptq1WarpBlock basis[WeightRows];
            #pragma unroll
            for (int r = 0; r < WeightRows; ++r)
                basis[r] = Codec::load_int8_block(packed + static_cast<int64_t>(r) * blocks * Codec::kBlockBytes, word);
            float inner[WeightRows]{};
            #pragma unroll
            for (int sub = 0; sub < groups; ++sub) {
                const auto& a = qx[block * groups + sub];
                const int a0 = a.qs[word], a1 = a.qs[word + 4];
                const float d = Codec::activation_scale(a.d);
                #pragma unroll
                for (int r = 0; r < WeightRows; ++r) {
                    const int lo = __dp4a(static_cast<int>(basis[r].word(sub, word)), a0, 0);
                    const int dot = __dp4a(static_cast<int>(basis[r].word(sub, word + 4)), a1, lo);
                    inner[r] = fmaf(d, dot, inner[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < WeightRows; ++r) sum[r] = fmaf(basis[r].scale(), inner[r], sum[r]);
        } else {
            #pragma unroll
            for (int sub = 0; sub < groups; ++sub) {
                const auto& a = qx[block * groups + sub];
                const int dot = __dp4a(static_cast<int>(Codec::int8_word(packed, sub, word)), a.qs[word], 0);
                sum[0] = fmaf(Codec::int8_scale(packed, sub) * a.d, dot, sum[0]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < WeightRows; ++r) {
        const float result = warp_reduce_sum(sum[r]);
        if (lane == 0) out[static_cast<int64_t>(blockIdx.y) * n + col + r] = result;
    }
}

// Interleave matching Q8 words from the same group so GEMV can load all
// activation rows for one packed weight with a vector read.
template<class Codec, int Rows>
__global__ void k_pack_verify_activations(const BlockQ8_1* x, int* y, int m, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * 9 * Rows) return;
    const int row = i % Rows, word = i / Rows % 9, group = i / (Rows * 9);
    if (row >= m) {
        y[i] = 0;
    } else {
        const auto& src = x[static_cast<int64_t>(row) * groups + group];
        y[i] = word < 8 ? src.qs[word] : __float_as_int(Codec::activation_scale(src.d));
    }
}

template<class Codec, int Rows>
__global__ void k_quantize_verify_activations(const float* x, int* y, int m, int k) {
    __shared__ BlockQ8_1 blocks[Rows];
    const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
    const int group = blockIdx.x;
    const float value = row < m ? x[static_cast<int64_t>(row) * k + group * 32 + lane] : 0.f;
    store_q8_1(value, &blocks[row]);
    __syncthreads();
    const int i = threadIdx.x;
    if (i < 9 * Rows) {
        const int word = i / Rows;
        const auto& source = blocks[i % Rows];
        y[group * 9 * Rows + i] = word < 8 ? source.qs[word] : __float_as_int(Codec::activation_scale(source.d));
    }
}

#if __CUDACC_VER_MAJOR__ >= 13 && __CUDA_ARCH__ >= 1000
struct CodecVerifySector { int v[8]; };

__device__ __forceinline__ CodecVerifySector load_codec_sector(const int* p) {
    CodecVerifySector r;
    asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" :
        "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) : "l"(p));
    return r;
}
#endif

template<int Pitch, int Tokens, bool Sector32 = true>
__device__ __forceinline__ void load_verify_words(const int* p, int (&values)[Tokens]) {
    if constexpr (Pitch == 2) {
        const auto v = __ldg(reinterpret_cast<const int2*>(p));
        values[0] = v.x;
        if constexpr (Tokens > 1) values[1] = v.y;
    } else if constexpr (Pitch == 8) {
#if __CUDACC_VER_MAJOR__ >= 13 && __CUDA_ARCH__ >= 1000
        if constexpr (Sector32) {
            const auto s = load_codec_sector(p);
            #pragma unroll
            for (int i = 0; i < Tokens; ++i) values[i] = s.v[i];
            return;
        }
#endif
        const auto v0 = __ldg(reinterpret_cast<const int4*>(p));
        values[0] = v0.x; values[1] = v0.y; values[2] = v0.z; values[3] = v0.w;
        const auto v1 = __ldg(reinterpret_cast<const int4*>(p + 4));
        if constexpr (Tokens > 4) values[4] = v1.x;
        if constexpr (Tokens > 5) values[5] = v1.y;
        if constexpr (Tokens > 6) values[6] = v1.z;
        if constexpr (Tokens > 7) values[7] = v1.w;
    } else {
        const auto v = __ldg(reinterpret_cast<const int4*>(p));
        values[0] = v.x;
        if constexpr (Tokens > 1) values[1] = v.y;
        if constexpr (Tokens > 2) values[2] = v.z;
        if constexpr (Tokens > 3) values[3] = v.w;
    }
}

template<class Codec, int Tokens, int Outputs = 2, bool Sector32 = true>
__global__ void k_codec_verify_q8_1(const int* __restrict__ x, const uint8_t* __restrict__ w,
                                   float* __restrict__ out, int n, int k) {
    constexpr int Pitch = Tokens <= 2 ? 2 : (Tokens <= 4 ? 4 : 8);
    constexpr int groups = Codec::kBlockSize / 32;
    constexpr int lanes = Codec::kInt8BlockLanes;
    const int col0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Outputs;
    if (col0 >= n) return;
    const int lane = threadIdx.x % 32, word = lane % lanes;
    const int blocks = k / Codec::kBlockSize;
    const int64_t row_bytes = static_cast<int64_t>(blocks) * Codec::kBlockBytes;
    const auto* b0 = w + static_cast<int64_t>(col0) * row_bytes;
    float sums[Outputs][Tokens] = {};
    for (int block = lane / lanes; block < blocks; block += 32 / lanes) {
        if constexpr (Codec::kHasWarpInt8Block) {
            decltype(Codec::load_int8_block(b0, word)) basis[Outputs];
            #pragma unroll
            for (int r = 0; r < Outputs; ++r) {
                if (col0 + r < n) basis[r] = Codec::load_int8_block(b0 + r * row_bytes + block * Codec::kBlockBytes, word);
            }
            float inner[Outputs][Tokens] = {};
            #pragma unroll
            for (int sub = 0; sub < groups; ++sub) {
                const int* a = x + (block * groups + sub) * 9 * Pitch;
                int alo[Tokens], ahi[Tokens], scale[Tokens];
                load_verify_words<Pitch, Tokens, Sector32>(a + word * Pitch, alo);
                load_verify_words<Pitch, Tokens, Sector32>(a + (word + 4) * Pitch, ahi);
                load_verify_words<Pitch, Tokens, Sector32>(a + 8 * Pitch, scale);
                #pragma unroll
                for (int r = 0; r < Outputs; ++r) {
                    if (col0 + r >= n) continue;
                    const int lo = static_cast<int>(basis[r].word(sub, word));
                    const int hi = static_cast<int>(basis[r].word(sub, word + 4));
                    #pragma unroll
                    for (int row = 0; row < Tokens; ++row) {
                        const int dot = __dp4a(hi, ahi[row], __dp4a(lo, alo[row], 0));
                        inner[r][row] = fmaf(__int_as_float(scale[row]), dot, inner[r][row]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < Outputs; ++r) {
                if (col0 + r >= n) continue;
                const float scale = basis[r].scale();
                #pragma unroll
                for (int row = 0; row < Tokens; ++row) sums[r][row] = fmaf(scale, inner[r][row], sums[r][row]);
            }
        } else {
            #pragma unroll
            for (int sub = 0; sub < groups; ++sub) {
                const int* a = x + (block * groups + sub) * 9 * Pitch;
                int aq[Tokens], ascale[Tokens];
                load_verify_words<Pitch, Tokens, Sector32>(a + word * Pitch, aq);
                load_verify_words<Pitch, Tokens, Sector32>(a + 8 * Pitch, ascale);
                #pragma unroll
                for (int r = 0; r < Outputs; ++r) {
                    if (col0 + r >= n) continue;
                    const auto* packed = b0 + r * row_bytes + block * Codec::kBlockBytes;
                    const int q = static_cast<int>(Codec::int8_word(packed, sub, word));
                    const float scale = Codec::int8_scale(packed, sub);
                    #pragma unroll
                    for (int row = 0; row < Tokens; ++row)
                        sums[r][row] = fmaf(scale * __int_as_float(ascale[row]), __dp4a(q, aq[row], 0), sums[r][row]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Outputs; ++r) {
        if (col0 + r >= n) continue;
        #pragma unroll
        for (int row = 0; row < Tokens; ++row) {
            const float value = warp_reduce_sum(sums[r][row]);
            if (lane == 0) out[static_cast<int64_t>(row) * n + col0 + r] = value;
        }
    }
}

template<class Codec>
constexpr int codec_unpack_groups = 256 / std::min(32, Codec::kBlockSize);

template<class Codec, bool Embedding>
__global__ void k_codec_unpack(const uint8_t* w, const int32_t* ids,
                               void* out, int rows, int cols, int first, int vocab_size, int* invalid_token, float inverse_scale) {
    constexpr int lanes = 256 / codec_unpack_groups<Codec>;
    const int lane = threadIdx.x % lanes;
    const int block = blockIdx.x * codec_unpack_groups<Codec> + threadIdx.x / lanes;
    const int row_blocks = cols / Codec::kBlockSize;
    if (block >= row_blocks) return;
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t src_row = Embedding ? ids[row] : static_cast<int64_t>(row) + first;
        const int64_t pos = static_cast<int64_t>(row) * cols + block * Codec::kBlockSize;
        if constexpr (Embedding) {
            if (src_row < 0 || src_row >= vocab_size) {
                if (invalid_token && block == 0 && threadIdx.x == 0) atomicExch(invalid_token, 1);
                for (int i = lane; i < Codec::kBlockSize; i += lanes)
                    static_cast<float*>(out)[pos + i] = 0.0f;
                continue;
            }
        }
        const auto* b = w + (src_row * row_blocks + block) * Codec::kBlockBytes;
#pragma unroll
        for (int offset = 0; offset < Codec::kBlockSize; offset += lanes) {
            const int i = offset + lane;
            const float v = Codec::value(b, i);
            if constexpr (Embedding) static_cast<float*>(out)[pos + i] = v;
            else {
                const float scaled = v * inverse_scale;
                static_cast<half*>(out)[pos + i] = __float2half_rn(
                    isfinite(scaled) ? fminf(65504.f, fmaxf(-65504.f, scaled)) : scaled);
            }
        }
    }
}

template<bool CodecWeights>
__device__ float moe_warp_dot(const float* x, const void* w, DType type, int row, int cols) {
    if constexpr (CodecWeights) {
        switch (type) {
#define FUSIONRT_CODEC_CASE(name, id, block, bytes) case DType::name: \
    return codec_warp_dot<WeightCodec<DType::name>>(x, static_cast<const uint8_t*>(w), row, cols);
            FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CODEC_CASE)
#undef FUSIONRT_CODEC_CASE
            default: break;
        }
    }
    switch (type) {
        case DType::F32: return moe_warp_dot<-1>(x, w, row, cols);
        case DType::F16: return moe_warp_dot<0>(x, w, row, cols);
        case DType::BF16: return moe_warp_dot<1>(x, w, row, cols);
        case DType::Q8_0: return moe_warp_dot<2>(x, w, row, cols);
        case DType::Q4_0: return moe_warp_dot<3>(x, w, row, cols);
        case DType::Q4_1: return moe_warp_dot<4>(x, w, row, cols);
        case DType::Q2_K: return moe_warp_dot<10>(x, w, row, cols);
        case DType::Q4_K: return moe_warp_dot<5>(x, w, row, cols);
        case DType::Q6_K: return moe_warp_dot<6>(x, w, row, cols);
        case DType::Q5_K: return moe_warp_dot<7>(x, w, row, cols);
        default: return 0.0f;
    }
}

template<bool CodecWeights, bool ExpertOps, bool MappedSlots>
__global__ void k_moe_indexed_gate_up_swiglu(
    const float* __restrict__ x,
    const int* __restrict__ topk_idx,
    const void* gate_w, DType gate_type,
    const void* up_w, DType up_type,
    float* __restrict__ scratch_inter,
    int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    const float* topk_weight, MoeExpertOptions opts)
{
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_rows = top_k * inter;
    if (wid >= total_rows) return;

    const auto token = static_cast<int64_t>(blockIdx.y);
    x += token * hidden;
    topk_idx += token * top_k;
    if (topk_weight) topk_weight += token * top_k;
    scratch_inter += token * total_rows;
    int k_slot = wid / inter;
    int c = wid % inter;
    const int eid = topk_idx[k_slot];
    if constexpr (MappedSlots) { if (eid < 0) return; }
    const int e = (MappedSlots ? expert_to_slot[eid] : eid) - first_expert;
    if (e < 0 || e >= resident) return;
    const int gate_row = (up_w ? e : 2 * e) * inter + c;
    const float g_acc = moe_warp_dot<CodecWeights>(x, gate_w, gate_type, gate_row, hidden);
    const float u_acc = moe_warp_dot<CodecWeights>(x, up_w ? up_w : gate_w, up_w ? up_type : gate_type,
                                                  up_w ? gate_row : gate_row + inter, hidden);
    if (lane == 0) {
        float gate = g_acc, up = u_acc;
        if constexpr (ExpertOps) {
            if (opts.scale_input && topk_weight) {
                const float rw = topk_weight[k_slot];
                gate *= rw;
                up *= rw;
            }
            if (gate_scale) gate *= gate_scale[eid];
            if (up_scale) up *= up_scale[eid];
            if (opts.gate_up_bias) {
                gate += opts.gate_up_bias[static_cast<int64_t>(eid) * (2 * inter) + c];
                up += opts.gate_up_bias[static_cast<int64_t>(eid) * (2 * inter) + inter + c];
            }
            if (opts.swiglu_limit > 0.0f) {
                gate = fminf(gate, opts.swiglu_limit);
                up = fminf(fmaxf(up, -opts.swiglu_limit), opts.swiglu_limit);
            }
            if (opts.swiglu_limit > 0.0f || opts.swiglu_alpha != 1.0f || opts.swiglu_up_bias != 0.0f) {
                const float glu = gate / (1.0f + expf(-opts.swiglu_alpha * gate));
                scratch_inter[k_slot * inter + c] = glu * (up + opts.swiglu_up_bias);
                return;
            }
        }
        scratch_inter[k_slot * inter + c] = ExpertOps && geglu ?
            gated_activation<true>(gate, up) : gated_activation<false>(gate, up);
    }
}

template<bool CodecWeights, bool MappedSlots>
__global__ void k_moe_indexed_down_combine(
    const float* __restrict__ scratch_inter,
    const int* __restrict__ topk_idx,
    const void* __restrict__ down_w, DType down_type,
    const float* __restrict__ topk_weight,
    float* __restrict__ out,
    int hidden, int inter, int top_k, int resident, int first_expert, const int32_t* expert_to_slot,
    MoeExpertOptions opts)
{
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid >= hidden) return;

    const auto token = static_cast<int64_t>(blockIdx.y);
    topk_idx += token * top_k;
    topk_weight += token * top_k;
    scratch_inter += token * top_k * inter;
    out += token * hidden;
    float total = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int eid = topk_idx[k_slot];
        if constexpr (MappedSlots) { if (eid < 0) continue; }
        const int e = (MappedSlots ? expert_to_slot[eid] : eid) - first_expert;
        if (e < 0 || e >= resident) continue;
        float d = moe_warp_dot<CodecWeights>(scratch_inter + k_slot * inter, down_w, down_type,
                              e * hidden + wid, inter);
        if (opts.down_bias) d += opts.down_bias[static_cast<int64_t>(eid) * hidden + wid];
        total += opts.scale_input ? d : (d * topk_weight[k_slot]);
    }
    if (lane == 0) out[wid] = total;
}

// Decode has only one row of work. Use four warps per output channel so
// resident routes do not serialize all their codec decoding in one warp.
template<bool CodecWeights, bool MappedSlots>
__global__ void k_moe_decode_down_parallel(const float* scratch_inter, const int* ids,
    const void* down_w, DType down_type, const float* weights, float* out, int hidden, int inter,
    int top_k, int resident, int first, const int32_t* map) {
    constexpr int routes_per_channel = 4, channels = 2, max_k = 32;
    __shared__ float dots[channels][max_k];
    __shared__ int slots[max_k];
    if (threadIdx.x < top_k) {
        const int id = ids[threadIdx.x];
        slots[threadIdx.x] = id < 0 ? -1 : (MappedSlots ? map[id] : id) - first;
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c = warp / routes_per_channel, column = blockIdx.x * channels + c;
    if (column < hidden) {
        for (int route = warp % routes_per_channel; route < top_k; route += routes_per_channel) {
            const int slot = slots[route];
            if (slot < 0 || slot >= resident) continue;
            const auto value = moe_warp_dot<CodecWeights>(scratch_inter + route * inter, down_w, down_type,
                                                          slot * hidden + column, inter);
            if (lane == 0) dots[c][route] = value;
        }
    }
    __syncthreads();
    if (warp % routes_per_channel == 0 && lane == 0 && column < hidden) {
        float sum = 0.f;
        for (int route = 0; route < top_k; ++route)
            if (slots[route] >= 0 && slots[route] < resident) sum = fmaf(dots[c][route], weights[route], sum);
        out[column] = sum;
    }
}

template<bool Scatter>
__global__ void k_moe_batch_rows(const float* x, const int32_t* routes, const float* weights, float* y,
                                 int64_t elements, int width, int top_k) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += step) {
        const int route = routes[i / width];
        const auto offset = static_cast<int64_t>(route / top_k) * width + i % width;
        if constexpr (Scatter) y[offset] = fmaf(x[i], weights[route], y[offset]);
        else y[i] = x[offset];
    }
}

__global__ void k_embed_lookup_f32(const uint8_t* __restrict__ table, int dtype,
                                   const int32_t* __restrict__ token_ids,
                                   float* __restrict__ out, int M, int hidden, int vocab_size, int* invalid_token) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hidden;
    if (idx >= total) return;
    int m = idx / hidden;
    int c = idx % hidden;
    int tid = token_ids[m];
    if (tid < 0 || tid >= vocab_size) {
        if (invalid_token && c == 0) atomicExch(invalid_token, 1);
        out[idx] = 0.0f;
        return;
    }

    float val = 0.0f;
    if (dtype == static_cast<int>(DType::F32)) {
        val = reinterpret_cast<const float*>(table)[static_cast<int64_t>(tid) * hidden + c];
    } else if (dtype == static_cast<int>(DType::F16)) {
        val = __half2float(reinterpret_cast<const half*>(table)[static_cast<int64_t>(tid) * hidden + c]);
    } else if (dtype == static_cast<int>(DType::BF16)) {
        val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(table)[static_cast<int64_t>(tid) * hidden + c]);
    } else if (dtype == static_cast<int>(DType::Q8_0)) {
        int nb = hidden >> 5;
        int blk = c >> 5;
        int i = c & 31;
        const BlockQ8_0& b = reinterpret_cast<const BlockQ8_0*>(table)[static_cast<int64_t>(tid) * nb + blk];
        val = __half2float(*reinterpret_cast<const half*>(&b.d)) * static_cast<float>(b.qs[i]);
    } else if (dtype == static_cast<int>(DType::Q4_0)) {
        int nb = hidden >> 5;
        int blk = c >> 5;
        int i = c & 31;
        const BlockQ4_0& b = reinterpret_cast<const BlockQ4_0*>(table)[static_cast<int64_t>(tid) * nb + blk];
        float d = __half2float(*reinterpret_cast<const half*>(&b.d));
        uint8_t byte_v = b.qs[i & 15];
        int q = (i < 16) ? (static_cast<int>(byte_v & 0x0Fu) - 8) : (static_cast<int>(byte_v >> 4) - 8);
        val = d * static_cast<float>(q);
    } else if (dtype == static_cast<int>(DType::Q4_1)) {
        int nb = hidden >> 5;
        int blk = c >> 5;
        int i = c & 31;
        const BlockQ4_1& b = reinterpret_cast<const BlockQ4_1*>(table)[static_cast<int64_t>(tid) * nb + blk];
        float d = __half2float(*reinterpret_cast<const half*>(&b.d));
        float mb = __half2float(*reinterpret_cast<const half*>(&b.m));
        uint8_t byte_v = b.qs[i & 15];
        int q = (i < 16) ? static_cast<int>(byte_v & 0x0Fu) : static_cast<int>(byte_v >> 4);
        val = d * static_cast<float>(q) + mb;
    } else if (dtype == static_cast<int>(DType::Q2_K)) {
        val = dequant_weight_elem<10>(table, tid, c & ~31, c & 31, hidden);
    } else if (dtype == static_cast<int>(DType::Q4_K)) {
        val = dequant_weight_elem<5>(table, tid, c & ~31, c & 31, hidden);
    } else if (dtype == static_cast<int>(DType::Q5_K)) {
        val = dequant_weight_elem<7>(table, tid, c & ~31, c & 31, hidden);
    } else if (dtype == static_cast<int>(DType::Q6_K)) {
        int nb = hidden >> 8;
        int blk = c >> 8;
        int sc_c = c & 255;
        const BlockQ6_K& b = reinterpret_cast<const BlockQ6_K*>(table)[static_cast<int64_t>(tid) * nb + blk];
        int half_idx = sc_c >> 7;
        int q_part = (sc_c >> 5) & 3;
        int l = sc_c & 31;
        const uint8_t* ql = b.ql + half_idx * 64 + ((q_part & 1) ? 32 : 0);
        const uint8_t* qh = b.qh + half_idx * 32;
        const int8_t* sc = b.scales + half_idx * 8;
        uint8_t qlv = ql[l];
        uint8_t qhv = qh[l];
        int lo4 = (q_part >= 2) ? (qlv >> 4) : (qlv & 0xFu);
        int hi2 = (qhv >> (q_part * 2)) & 3u;
        int q = (lo4 | (hi2 << 4)) - 32;
        int scv = static_cast<int>(sc[(l >> 4) + q_part * 2]);
        val = __half2float(*reinterpret_cast<const half*>(&b.d)) * static_cast<float>(scv) * static_cast<float>(q);
    }
    out[idx] = val;
}

template<class Block>
__global__ void k_embed_lookup_repacked_f32(const Block* __restrict__ table,
                                            const int32_t* __restrict__ token_ids,
                                            float* __restrict__ out, int blocks_per_row, int vocab_size, int* invalid_token) {
    const int row = blockIdx.y;
    const int col = blockIdx.x;
    const int lane = threadIdx.x;
    const auto index = (static_cast<int64_t>(row) * blocks_per_row + col) * 256 + lane;
    const int token = token_ids[row];
    if (token < 0 || token >= vocab_size) {
        if (invalid_token && col == 0 && lane == 0) atomicExch(invalid_token, 1);
        out[index] = 0.0f;
        return;
    }
    const auto& b = table[static_cast<int64_t>(token) * blocks_per_row + col];
    float val;
    if constexpr (std::is_same_v<Block, BlockQ8_A>) {
        val = half_bits_to_f32(b.d[lane >> 5]) * reinterpret_cast<const int8_t*>(b.qs)[lane];
    } else {
        val = repacked_k_value(b, lane);
    }
    out[index] = val;
}

constexpr int kQuantThreads = 256;
constexpr int kQuantTile = 4 * kQuantThreads;

template<bool Aligned>
__device__ __forceinline__ float4 load_quant_input(const float* x, int i) {
    if constexpr (Aligned) return reinterpret_cast<const float4*>(x)[i];
    else return make_float4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
}

template<bool Aligned>
__device__ __forceinline__ float4 quant_residual(const float* x, const float* res, int i, bool add_zero) {
    float4 v = load_quant_input<Aligned>(x, i);
    if (res || add_zero) {
        const float4 r = res ? load_quant_input<Aligned>(res, i) : make_float4(0.f, 0.f, 0.f, 0.f);
        v = make_float4(v.x + r.x, v.y + r.y, v.z + r.z, v.w + r.w);
    }
    return v;
}

template<bool Aligned, bool Normalize, bool ExactReciprocal = false>
__device__ __forceinline__ void emit_quant_x(float4 v, const float* norm, float* res_out,
                                             BlockQ8_1* out, int i, float inv) {
    if (res_out) {
        if constexpr (Aligned) reinterpret_cast<float4*>(res_out)[i] = v;
        else {
            res_out[4 * i] = v.x;
            res_out[4 * i + 1] = v.y;
            res_out[4 * i + 2] = v.z;
            res_out[4 * i + 3] = v.w;
        }
    }
    if constexpr (Normalize) {
        const float4 w = load_quant_input<Aligned>(norm, i);
        v = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
    store_q8_1x4<ExactReciprocal>(v, out + i / 8);
}

// Keep the 256-thread RMS reduction and the order within each float4.
template<int Vectors, bool Aligned, int StaticK = 0>
__global__ void k_quantize_x_q8_1_norm(const float* x, const float* res, const float* norm,
                                       float* res_out, BlockQ8_1* out, int K, float eps) {
    __shared__ float reduce[32];
    if constexpr (StaticK != 0) K = StaticK;
    const int64_t row = int64_t{blockIdx.x} * K;
    x += row;
    if (res) res += row;
    if (res_out) res_out += row;
    out += row / 32;
    float4 held[Vectors > 0 ? Vectors : 1];
    float squares = 0.0f;
    const auto accumulate = [&](float4 v) {
        squares += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    };
    if constexpr (Vectors > 0) {
        #pragma unroll
        for (int t = 0; t < Vectors; ++t) {
            const int i = threadIdx.x + t * kQuantThreads;
            if (i < K / 4) {
                const float4 v = quant_residual<Aligned>(x, res, i, false);
                held[t] = v;
                accumulate(v);
            }
        }
    } else {
        for (int i = threadIdx.x; i < K / 4; i += kQuantThreads)
            accumulate(quant_residual<Aligned>(x, res, i, false));
    }
    const float inv = rsqrtf(block_reduce_sum(squares, reduce) / K + eps);
    if constexpr (Vectors > 0) {
        #pragma unroll
        for (int t = 0; t < Vectors; ++t) {
            const int i = threadIdx.x + t * kQuantThreads;
            if (i < K / 4) {
                float4 v = held[t];
                // With no residual, RMS saw x directly but the emitted activation used x + 0.
                if (!res) v = make_float4(v.x + 0.f, v.y + 0.f, v.z + 0.f, v.w + 0.f);
                emit_quant_x<Aligned, true>(v, norm, res_out, out, i, inv);
            }
        }
    } else {
        for (int i = threadIdx.x; i < K / 4; i += kQuantThreads)
            emit_quant_x<Aligned, true>(quant_residual<Aligned>(x, res, i, true), norm, res_out, out, i, inv);
    }
}

// Match the scalar RMSNorm accumulation in elementwise_ops.cu for each row.
__global__ void k_quantize_x_q8_1_decode_norm(const float* x, const float* res_b, const float* norm_w,
                                              float* res_out, BlockQ8_1* out, int K, float eps) {
    __shared__ float reduce[32];
    const int64_t row = int64_t{blockIdx.x} * K;
    x += row;
    if (res_b) res_b += row;
    if (res_out) res_out += row;
    out += row / 32;
    const int tid = threadIdx.x;
    float sum_sq = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        float v = __ldg(&x[c]);
        if (res_b) v += __ldg(&res_b[c]);
        if (res_out) res_out[c] = v;
        sum_sq += v * v;
    }
    const float total_sq = block_reduce_sum(sum_sq, reduce);
    const float inv = rsqrtf(total_sq / static_cast<float>(K) + eps);
    for (int c = tid; c < K; c += blockDim.x) {
        const float v = res_out ? res_out[c] : (res_b ? __ldg(&x[c]) + __ldg(&res_b[c]) : __ldg(&x[c]));
        store_q8_1(v * inv * __ldg(&norm_w[c]), out + c / 32);
    }
}

template<bool Aligned, bool ExactReciprocal>
__global__ void k_quantize_x_q8_1_pointwise(const float* x, const float* res, float* res_out,
                                            BlockQ8_1* out, int K, bool add_zero) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K / 4) return;
    const auto row = static_cast<int64_t>(blockIdx.y) * K;
    const float4 v = quant_residual<Aligned>(x + row, res ? res + row : nullptr, i, add_zero);
    emit_quant_x<Aligned, false, ExactReciprocal>(
        v, nullptr, res_out ? res_out + row : nullptr, out + row / 32, i, 1.f);
}

template<bool Aligned>
__global__ void k_ple_gate_q8_1(const float* gate, const float* inputs, BlockQ8_1* out, int width, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width / 4) return;
    const int64_t row = blockIdx.y;
    const auto g = load_quant_input<Aligned>(gate + row * width, i);
    const auto u = load_quant_input<Aligned>(inputs + row * stride, i);
    store_q8_1x4(make_float4(gated_activation<true>(g.x, u.x), gated_activation<true>(g.y, u.y),
                             gated_activation<true>(g.z, u.z), gated_activation<true>(g.w, u.w)),
                 out + row * (width / 32) + i / 8);
}

template <bool Gelu, bool Aligned>
__global__ void k_gated_interleaved_q8_1(const float* gate_up, BlockQ8_1* out, int inter_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter_dim / 4) return;
    const int row = blockIdx.y;
    const float* gate = gate_up + static_cast<int64_t>(row) * 2 * inter_dim;
    const auto g = load_quant_input<Aligned>(gate, i);
    const auto u = load_quant_input<Aligned>(gate + inter_dim, i);
    store_q8_1x4(make_float4(gated_activation<Gelu>(g.x, u.x), gated_activation<Gelu>(g.y, u.y),
                             gated_activation<Gelu>(g.z, u.z), gated_activation<Gelu>(g.w, u.w)),
                 out + static_cast<int64_t>(row) * (inter_dim / 32) + i / 8);
}

template<bool Gelu>
void launch_gated_q8_1(const float* gate_up, void* q8_out, int M, int inter_dim, cudaStream_t stream) {
    constexpr int threads = 128;
    const dim3 grid((inter_dim + 4 * threads - 1) / (4 * threads), M);
    auto* out = static_cast<BlockQ8_1*>(q8_out);
    if ((reinterpret_cast<uintptr_t>(gate_up) & 15) == 0)
        k_gated_interleaved_q8_1<Gelu, true><<<grid, threads, 0, stream>>>(gate_up, out, inter_dim);
    else
        k_gated_interleaved_q8_1<Gelu, false><<<grid, threads, 0, stream>>>(gate_up, out, inter_dim);
}

}  // namespace

void geglu_interleaved_q8_1(const float* gate_up, void* q8_out, int M, int inter_dim, cudaStream_t stream) {
    launch_gated_q8_1<true>(gate_up, q8_out, M, inter_dim, stream);
}

void gemma_ple_gate_q8_1(const float* gate, const float* inputs, void* out,
                        int rows, int width, int input_stride, int input_offset, cudaStream_t stream) {
    if (rows == 0) return;
    if (rows < 0 || rows > 65535 || width <= 0 || width % 32 ||
        input_offset < 0 || int64_t{input_offset} + width > input_stride)
        throw std::invalid_argument("Invalid Gemma PLE quantization geometry");
    inputs += input_offset;
    constexpr int threads = 128;
    const dim3 grid((width - 1) / (4 * threads) + 1, rows);
    const auto alignment = reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(inputs);
    if (alignment % 16 == 0 && input_stride % 4 == 0)
        k_ple_gate_q8_1<true><<<grid, threads, 0, stream>>>(gate, inputs, static_cast<BlockQ8_1*>(out), width, input_stride);
    else
        k_ple_gate_q8_1<false><<<grid, threads, 0, stream>>>(gate, inputs, static_cast<BlockQ8_1*>(out), width, input_stride);
}

template<bool ExactReciprocal = false>
static void quantize_x_q8_1_impl(const float* x, const float* res_b, const float* norm_w, float* res_out,
                                 void* q8_out, int M, int K, float eps, cudaStream_t stream, bool decode_rows) {
    auto* out = static_cast<BlockQ8_1*>(q8_out);
    if (M <= 0) return;
    if (norm_w && (decode_rows || M < 4 || K % 32 != 0)) {
        const int threads = std::min(1024, std::max(32, K));
        for (int first = 0; first < M;) {
            const int rows = std::min(65535, M - first);
            const auto offset = static_cast<int64_t>(first) * K;
            k_quantize_x_q8_1_decode_norm<<<rows, threads, 0, stream>>>(
                x + offset, res_b ? res_b + offset : nullptr, norm_w,
                res_out ? res_out + offset : nullptr, out + offset / 32, K, eps);
            first += rows;
        }
        return;
    }
    const auto alignment = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(res_b) |
                           reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(res_out);
    const auto dispatch = [&]<bool Aligned>() {
        if (!norm_w) {
            const int threads = M == 1 ? 32 : 128;
            const int tiles = (K - 1) / (4 * threads) + 1;
            const bool add_zero = res_out || (!decode_rows && M != 1) || K < 1024;
            for (int first = 0; first < M;) {
                const int rows = std::min(65535, M - first);
                const auto offset = static_cast<int64_t>(first) * K;
                k_quantize_x_q8_1_pointwise<Aligned, ExactReciprocal><<<dim3(tiles, rows), threads, 0, stream>>>(
                    x + offset, res_b ? res_b + offset : nullptr, res_out ? res_out + offset : nullptr,
                    out + offset / 32, K, add_zero);
                first += rows;
            }
            return;
        }
        // Preserve constant bounds for the established 4096-column fast path.
        if constexpr (Aligned) {
            if (K == 4096) {
                k_quantize_x_q8_1_norm<4, true, 4096><<<M, kQuantThreads, 0, stream>>>(
                    x, res_b, norm_w, res_out, out, K, eps);
                return;
            }
        }
        const auto launch = [&]<int Vectors>() {
            k_quantize_x_q8_1_norm<Vectors, Aligned><<<M, kQuantThreads, 0, stream>>>(
                x, res_b, norm_w, res_out, out, K, eps);
        };
        const int tiles = (K - 1) / kQuantTile + 1;
        switch (tiles) {
            case 1: launch.template operator()<1>(); break;
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
            case 7: case 8: launch.template operator()<8>(); break;
            case 9: launch.template operator()<9>(); break;
            case 10: case 11: case 12: launch.template operator()<12>(); break;
            default:
                if (tiles <= 16) launch.template operator()<16>();
                else launch.template operator()<0>();
        }
    };
    if ((alignment & 15) == 0) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
}

void quantize_x_q8_1(const float* x, const float* res, const float* norm, float* res_out,
                     void* q8_out, int M, int K, float eps, cudaStream_t stream) {
    quantize_x_q8_1_impl(x, res, norm, res_out, q8_out, M, K, eps, stream, false);
}

void quantize_decode_rows_q8_1(const float* x, const float* res, const float* norm, float* res_out,
                                void* q8_out, int M, int K, float eps, cudaStream_t stream) {
    quantize_x_q8_1_impl(x, res, norm, res_out, q8_out, M, K, eps, stream, true);
}

void swiglu_interleaved_q8_1(const float* gate_up, void* q8_out, int M, int inter_dim, cudaStream_t stream) {
    launch_gated_q8_1<false>(gate_up, q8_out, M, inter_dim, stream);
}

void moe_topk_router_f32(const float* logits, int* topk_idx, float* topk_weight,
                         int num_experts, int top_k, bool norm_topk, cudaStream_t stream,
                         const float* selection_bias, bool sigmoid, float scale, int groups, int groups_used, int rows) {
    if (rows <= 0 || num_experts <= 0 || static_cast<size_t>(num_experts) * sizeof(float) > 48 * 1024 || top_k <= 0 || groups <= 0 || groups > 128 ||
        groups_used <= 0 || groups_used > groups || num_experts % groups != 0 ||
        groups_used * (num_experts / groups) < top_k) {
        throw std::invalid_argument("Invalid CUDA MoE router dimensions");
    }
    k_moe_topk_router<<<rows, 32, num_experts * sizeof(float), stream>>>(
        logits, topk_idx, topk_weight, num_experts, top_k, norm_topk, selection_bias,
        sigmoid, scale, groups, groups_used);
}

template<DType Type, int Warps, int ChannelsPerWarp, int Alignment = 1>
__global__ void k_moe_indexed_gate_up_swiglu_q8_1(
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    float* __restrict__ scratch_inter,
    int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
    const int32_t* __restrict__ expert_to_slot, bool cache_x)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    const int token = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int c_base = (blockIdx.x * Warps + (threadIdx.x >> 5)) * ChannelsPerWarp;
    const int eid = topk_idx[static_cast<int64_t>(token) * top_k + k_slot];
    if (expert_to_slot && eid < 0) return;
    const int slot = (expert_to_slot ? expert_to_slot[eid] : eid) - first_expert;
    if (slot < 0 || slot >= resident) return;

    const int groups = hidden / 32;
    const BlockQ8_1* x_row = x_q8 + static_cast<int64_t>(token) * groups;
    extern __shared__ __align__(16) unsigned char moe_smem_up[];
    auto* sx = reinterpret_cast<BlockQ8_1*>(moe_smem_up);
    if (cache_x) {
        const auto* src_i4 = reinterpret_cast<const int4*>(x_row);
        auto* dst_i4 = reinterpret_cast<int4*>(sx);
        const int vecs = groups * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int4));
        for (int idx = threadIdx.x; idx < vecs; idx += Warps * 32) dst_i4[idx] = __ldg(src_i4 + idx);
        __syncthreads();
    }
    if (c_base >= inter) return;

    const int lane = threadIdx.x & 31;
    const int word = (lane % 4) * 2;
    const int64_t stride = static_cast<int64_t>(hidden / Basis::kBlockSize) * Basis::kBlockBytes;
    const uint8_t* g_base = gate_w + static_cast<int64_t>(up_w ? slot : 2 * slot) * inter * stride;
    const uint8_t* u_base = (up_w ? up_w : gate_w) +
        static_cast<int64_t>(up_w ? slot : (2 * slot + 1)) * inter * stride;

    float g_acc[ChannelsPerWarp]{};
    float u_acc[ChannelsPerWarp]{};
    for (int g = lane / 4; g < groups; g += 8) {
        const BlockQ8_1* a = cache_x ? (sx + g) : (x_row + g);
        const int2 aq = *reinterpret_cast<const int2*>(a->qs + word);
        const float d = a->d;
        float s = 0.f;
        if constexpr (Basis::kAffine) {
            if constexpr (Basis::kMmqScaleSize == 16) {
                if (word == 0) s = a->s_lo;
                if (word == 4) s = a->s_hi;
            } else if (word == 0) s = a->s_all;
        }
        const int sub = g % block_groups;
        const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
        #pragma unroll
        for (int r = 0; r < ChannelsPerWarp; ++r) {
            const int c = c_base + r;
            if (c >= inter) break;
            const auto g_b = packed_gemv_basis<Type, Alignment>(g_base + c * stride + blk_off, sub, word);
            const auto u_b = packed_gemv_basis<Type, Alignment>(u_base + c * stride + blk_off, sub, word);
            const int g_dot = __dp4a(g_b.q.y, aq.y, __dp4a(g_b.q.x, aq.x, 0));
            const int u_dot = __dp4a(u_b.q.y, aq.y, __dp4a(u_b.q.x, aq.x, 0));
            g_acc[r] = fmaf(g_b.p.scale * d, g_dot, g_acc[r]);
            u_acc[r] = fmaf(u_b.p.scale * d, u_dot, u_acc[r]);
            if constexpr (Basis::kAffine) {
                if (word % (Basis::kMmqScaleSize / 4) == 0) {
                    g_acc[r] = fmaf(g_b.p.offset, s, g_acc[r]);
                    u_acc[r] = fmaf(u_b.p.offset, s, u_acc[r]);
                }
            }
        }
    }
    const float g_scale_v = gate_scale ? gate_scale[eid] : 1.0f;
    const float u_scale_v = up_scale ? up_scale[eid] : 1.0f;
    #pragma unroll
    for (int r = 0; r < ChannelsPerWarp; ++r) {
        const int c = c_base + r;
        if (c >= inter) break;
        const float g_sum = warp_reduce_sum(g_acc[r]);
        const float u_sum = warp_reduce_sum(u_acc[r]);
        if (lane == 0) {
            const float gv = g_sum * g_scale_v;
            const float uv = u_sum * u_scale_v;
            scratch_inter[(static_cast<int64_t>(token) * top_k + k_slot) * inter + c] =
                geglu ? gated_activation<true>(gv, uv) : gated_activation<false>(gv, uv);
        }
    }
}

template<DType Type, int Warps, int ColsPerWarp, int Alignment = 1>
__global__ void k_moe_indexed_down_q8_1(
    const BlockQ8_1* __restrict__ inter_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ topk_weight,
    float* __restrict__ out,
    int hidden, int inter, int top_k, int resident, int first_expert,
    const int32_t* __restrict__ expert_to_slot, bool cache_inter)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    constexpr int ColsPerBlock = Warps * ColsPerWarp;
    const int token = blockIdx.y;
    const int col0 = blockIdx.x * ColsPerBlock;
    if (col0 >= hidden) return;

    __shared__ int s_slots[32];
    __shared__ int s_routes[32];
    __shared__ float s_weights[32];
    __shared__ int s_hits;
    extern __shared__ __align__(16) unsigned char moe_smem_down[];
    auto* s_inter = reinterpret_cast<BlockQ8_1*>(moe_smem_down);

    const int* token_ids = topk_idx + static_cast<int64_t>(token) * top_k;
    const float* token_w = topk_weight + static_cast<int64_t>(token) * top_k;
    if (threadIdx.x == 0) {
        int hits = 0;
        for (int k = 0; k < top_k; ++k) {
            const int eid = token_ids[k];
            const int slot = (eid < 0) ? -1 : ((expert_to_slot ? expert_to_slot[eid] : eid) - first_expert);
            if (slot >= 0 && slot < resident) {
                s_slots[hits] = slot;
                s_routes[hits] = k;
                s_weights[hits] = token_w[k];
                ++hits;
            }
        }
        s_hits = hits;
    }
    __syncthreads();

    const int n_hits = s_hits;
    if (n_hits == 0) {
        for (int c = threadIdx.x; c < ColsPerBlock; c += Warps * 32) {
            if (col0 + c < hidden) out[static_cast<int64_t>(token) * hidden + col0 + c] = 0.0f;
        }
        return;
    }

    const int groups = inter / 32;
    const BlockQ8_1* token_inter = inter_q8 + static_cast<int64_t>(token) * top_k * groups;
    if (cache_inter) {
        constexpr int i4_per_blk = static_cast<int>(sizeof(BlockQ8_1) / sizeof(int4));
        const int route_i4 = groups * i4_per_blk;
        const int total_i4 = n_hits * route_i4;
        auto* dst_i4 = reinterpret_cast<int4*>(s_inter);
        for (int idx = threadIdx.x; idx < total_i4; idx += Warps * 32) {
            const int h = idx / route_i4;
            const int rem = idx - h * route_i4;
            const auto* src_i4 = reinterpret_cast<const int4*>(token_inter + s_routes[h] * groups);
            dst_i4[idx] = __ldg(src_i4 + rem);
        }
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_base = col0 + warp * ColsPerWarp;
    if (c_base >= hidden) return;
    const int valid_cols = min(ColsPerWarp, hidden - c_base);
    const int word = (lane % 4) * 2;
    const int64_t stride = static_cast<int64_t>(inter / Basis::kBlockSize) * Basis::kBlockBytes;
    float total[ColsPerWarp]{};

    for (int h = 0; h < n_hits; ++h) {
        const int slot = s_slots[h];
        const float rw = s_weights[h];
        const BlockQ8_1* r_inter = cache_inter ? (s_inter + h * groups) : (token_inter + s_routes[h] * groups);
        const uint8_t* w_slot = down_w + (static_cast<int64_t>(slot) * hidden + c_base) * stride;
        for (int g = lane / 4; g < groups; g += 8) {
            const BlockQ8_1* a = r_inter + g;
            const int2 aq = *reinterpret_cast<const int2*>(a->qs + word);
            const float d = a->d * rw;
            float s = 0.f;
            if constexpr (Basis::kAffine) {
                if constexpr (Basis::kMmqScaleSize == 16) {
                    if (word == 0) s = a->s_lo * rw;
                    if (word == 4) s = a->s_hi * rw;
                } else if (word == 0) s = a->s_all * rw;
            }
            const int sub = g % block_groups;
            const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
            #pragma unroll
            for (int c = 0; c < ColsPerWarp; ++c) {
                if (c >= valid_cols) break;
                const auto b = packed_gemv_basis<Type, Alignment>(w_slot + c * stride + blk_off, sub, word);
                const int dot = __dp4a(b.q.y, aq.y, __dp4a(b.q.x, aq.x, 0));
                total[c] = fmaf(b.p.scale * d, dot, total[c]);
                if constexpr (Basis::kAffine) {
                    if (word % (Basis::kMmqScaleSize / 4) == 0) total[c] = fmaf(b.p.offset, s, total[c]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < ColsPerWarp; ++c) {
        if (c >= valid_cols) break;
        const float sum = warp_reduce_sum(total[c]);
        if (lane == 0) out[static_cast<int64_t>(token) * hidden + c_base + c] = sum;
    }
}

bool supports_moe_q8_1(DType type) {
    switch (type) {
#define FUSIONRT_MOE_Q8_CASE(type) case DType::type: return true;
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_CASE)
#undef FUSIONRT_MOE_Q8_CASE
        default: return false;
    }
}

// Multi-token hot MoE gate/up verify kernel with zero-workspace cross-token expert deduplication.
// The first (token, k_slot) hitting a given expert acts as leader and reuses each weight block
// across all tokens in the verify batch that selected the same expert; duplicate blocks exit immediately.
template<DType Type, int Warps, int Alignment = 1>
__global__ void k_moe_indexed_gate_up_swiglu_q8_1_grouped(
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    float* __restrict__ scratch_inter,
    int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
    const int32_t* __restrict__ expert_to_slot, int rows)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    const int token = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int c = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int my_route = token * top_k + k_slot;
    const int eid = topk_idx[my_route];
    if (eid < 0) return;
    const int slot = (expert_to_slot ? expert_to_slot[eid] : eid) - first_expert;
    if (slot < 0 || slot >= resident) return;

    __shared__ int s_tok[8];
    __shared__ int s_k[8];
    __shared__ int s_cnt;
    if (threadIdx.x == 0) {
        bool is_leader = true;
        for (int r = 0; r < my_route; ++r) {
            if (topk_idx[r] == eid) { is_leader = false; break; }
        }
        int cnt = 0;
        if (is_leader) {
            const int total_routes = rows * top_k;
            for (int r = my_route; r < total_routes; ++r) {
                if (topk_idx[r] == eid) {
                    if (cnt < 8) {
                        s_tok[cnt] = r / top_k;
                        s_k[cnt] = r % top_k;
                    }
                    ++cnt;
                }
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int total_matches = s_cnt;
    if (total_matches == 0 || c >= inter) return;

    const int lane = threadIdx.x & 31;
    const int word = (lane % 4) * 2;
    const int groups = hidden / 32;
    const int64_t stride = static_cast<int64_t>(hidden / Basis::kBlockSize) * Basis::kBlockBytes;
    const uint8_t* g_row = gate_w + (static_cast<int64_t>(up_w ? slot : 2 * slot) * inter + c) * stride;
    const uint8_t* u_row = (up_w ? up_w : gate_w) +
        (static_cast<int64_t>(up_w ? slot : (2 * slot + 1)) * inter + c) * stride;
    const float g_scale_v = gate_scale ? gate_scale[eid] : 1.0f;
    const float u_scale_v = up_scale ? up_scale[eid] : 1.0f;

    const int chunk = total_matches <= 8 ? total_matches : 8;
    float g_acc[8]{};
    float u_acc[8]{};
    for (int g = lane / 4; g < groups; g += 8) {
        const int sub = g % block_groups;
        const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
        const auto g_b = packed_gemv_basis<Type, Alignment>(g_row + blk_off, sub, word);
        const auto u_b = packed_gemv_basis<Type, Alignment>(u_row + blk_off, sub, word);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= chunk) break;
            const BlockQ8_1* a = x_q8 + static_cast<int64_t>(s_tok[m]) * groups + g;
            const int2 aq = __ldg(reinterpret_cast<const int2*>(a->qs + word));
            const float d = __ldg(&a->d);
            const int g_dot = __dp4a(g_b.q.y, aq.y, __dp4a(g_b.q.x, aq.x, 0));
            const int u_dot = __dp4a(u_b.q.y, aq.y, __dp4a(u_b.q.x, aq.x, 0));
            g_acc[m] = fmaf(g_b.p.scale * d, g_dot, g_acc[m]);
            u_acc[m] = fmaf(u_b.p.scale * d, u_dot, u_acc[m]);
            if constexpr (Basis::kAffine) {
                if (word % (Basis::kMmqScaleSize / 4) == 0) {
                    float s = 0.f;
                    if constexpr (Basis::kMmqScaleSize == 16) {
                        s = (word == 0) ? __ldg(&a->s_lo) : __ldg(&a->s_hi);
                    } else {
                        s = __ldg(&a->s_all);
                    }
                    g_acc[m] = fmaf(g_b.p.offset, s, g_acc[m]);
                    u_acc[m] = fmaf(u_b.p.offset, s, u_acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= chunk) break;
        const float g_sum = warp_reduce_sum(g_acc[m]);
        const float u_sum = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
            const float gv = g_sum * g_scale_v;
            const float uv = u_sum * u_scale_v;
            scratch_inter[(static_cast<int64_t>(s_tok[m]) * top_k + s_k[m]) * inter + c] =
                geglu ? gated_activation<true>(gv, uv) : gated_activation<false>(gv, uv);
        }
    }
}

template<DType Type>
void launch_moe_gate_up_q8_1_typed(
    const BlockQ8_1* x_q8, const int* topk_idx, const uint8_t* gate_w, const uint8_t* up_w,
    float* scratch_inter, int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    int rows, cudaStream_t stream)
{
    if (rows >= 2 && rows <= 8) {
        constexpr int UpWarps = 4;
        const dim3 up_grid((inter + UpWarps - 1) / UpWarps, top_k, rows);
        if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                      IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
            if (reinterpret_cast<uintptr_t>(gate_w) % 4 == 0 &&
                (!up_w || reinterpret_cast<uintptr_t>(up_w) % 4 == 0)) {
                k_moe_indexed_gate_up_swiglu_q8_1_grouped<Type, UpWarps, 4>
                    <<<up_grid, UpWarps * 32, 0, stream>>>(
                        x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                        first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows);
                return;
            }
        }
        k_moe_indexed_gate_up_swiglu_q8_1_grouped<Type, UpWarps, 1>
            <<<up_grid, UpWarps * 32, 0, stream>>>(
                x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows);
        return;
    }
    constexpr int UpWarps = 4, ChannelsPerWarp = 2;
    const dim3 up_grid((inter + UpWarps * ChannelsPerWarp - 1) / (UpWarps * ChannelsPerWarp), top_k, rows);
    const bool cache_x = (hidden / 32) <= 256;
    const size_t smem = cache_x ? static_cast<size_t>(hidden / 32) * sizeof(BlockQ8_1) : 0;
    if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                  IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
        if (reinterpret_cast<uintptr_t>(gate_w) % 4 == 0 &&
            (!up_w || reinterpret_cast<uintptr_t>(up_w) % 4 == 0)) {
            k_moe_indexed_gate_up_swiglu_q8_1<Type, UpWarps, ChannelsPerWarp, 4>
                <<<up_grid, UpWarps * 32, smem, stream>>>(
                    x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                    first_expert, geglu, gate_scale, up_scale, expert_to_slot, cache_x);
            return;
        }
    }
    k_moe_indexed_gate_up_swiglu_q8_1<Type, UpWarps, ChannelsPerWarp, 1>
        <<<up_grid, UpWarps * 32, smem, stream>>>(
            x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
            first_expert, geglu, gate_scale, up_scale, expert_to_slot, cache_x);
}

template<DType Type>
void launch_moe_down_q8_1_typed(
    const BlockQ8_1* inter_q8, const int* topk_idx, const uint8_t* down_w,
    const float* topk_weight, float* out, int hidden, int inter, int top_k,
    int resident, int first_expert, const int32_t* expert_to_slot, int rows, cudaStream_t stream)
{
    constexpr int DownWarps = 4, ColsPerWarp = 2;
    constexpr int ColsPerBlock = DownWarps * ColsPerWarp;
    const dim3 down_grid((hidden + ColsPerBlock - 1) / ColsPerBlock, rows);
    const bool cache_inter = (top_k * (inter / 32)) <= 256;
    const size_t smem = cache_inter ? static_cast<size_t>(top_k) * (inter / 32) * sizeof(BlockQ8_1) : 0;
    if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                  IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
        if (reinterpret_cast<uintptr_t>(down_w) % 4 == 0) {
            k_moe_indexed_down_q8_1<Type, DownWarps, ColsPerWarp, 4>
                <<<down_grid, DownWarps * 32, smem, stream>>>(
                    inter_q8, topk_idx, down_w, topk_weight, out, hidden, inter, top_k,
                    resident, first_expert, expert_to_slot, cache_inter);
            return;
        }
    }
    k_moe_indexed_down_q8_1<Type, DownWarps, ColsPerWarp, 1>
        <<<down_grid, DownWarps * 32, smem, stream>>>(
            inter_q8, topk_idx, down_w, topk_weight, out, hidden, inter, top_k,
            resident, first_expert, expert_to_slot, cache_inter);
}

void dispatch_moe_gate_up_q8_1(
    DType type, const BlockQ8_1* x_q8, const int* topk_idx, const uint8_t* gate_w, const uint8_t* up_w,
    float* scratch_inter, int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    int rows, cudaStream_t stream)
{
    switch (type) {
#define FUSIONRT_MOE_Q8_UP_CASE(t) case DType::t: \
    return launch_moe_gate_up_q8_1_typed<DType::t>(x_q8, topk_idx, gate_w, up_w, scratch_inter, \
        hidden, inter, top_k, resident, first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows, stream);
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_UP_CASE)
#undef FUSIONRT_MOE_Q8_UP_CASE
        default: throw std::invalid_argument("Unsupported MoE Q8_1 gate/up dtype");
    }
}

void dispatch_moe_down_q8_1(
    DType type, const BlockQ8_1* inter_q8, const int* topk_idx, const uint8_t* down_w,
    const float* topk_weight, float* out, int hidden, int inter, int top_k,
    int resident, int first_expert, const int32_t* expert_to_slot, int rows, cudaStream_t stream)
{
    switch (type) {
#define FUSIONRT_MOE_Q8_DOWN_CASE(t) case DType::t: \
    return launch_moe_down_q8_1_typed<DType::t>(inter_q8, topk_idx, down_w, topk_weight, out, \
        hidden, inter, top_k, resident, first_expert, expert_to_slot, rows, stream);
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_DOWN_CASE)
#undef FUSIONRT_MOE_Q8_DOWN_CASE
        default: throw std::invalid_argument("Unsupported MoE Q8_1 down dtype");
    }
}

size_t indexed_moe_q8_row_bytes(DType gate, DType up, DType down, int hidden, int inter, int top_k) {
    if (top_k <= 0 || top_k > 32 || gate != up || !supports_moe_q8_1(gate) || !supports_moe_q8_1(down) ||
        hidden <= 0 || hidden % dtype_block_size(gate) || hidden % 32 ||
        inter <= 0 || inter % dtype_block_size(down) || inter % 32) return 0;
    return (hidden / 32 + static_cast<size_t>(top_k) * (inter / 32)) * sizeof(BlockQ8_1);
}

void moe_indexed_swiglu_gemv(
    const float* x, const int* topk_idx, const void* gate_w, DType gate_type,
    const void* up_w, DType up_type, const void* down_w, DType down_type,
    const float* topk_weight, float* out, float* scratch_inter,
    int hidden, int inter, int top_k, int resident, cudaStream_t stream, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot, int rows,
    CudaArena* arena, MoeExpertOptions expert_opts)
{
    if (rows <= 0 || rows > 65535) throw std::invalid_argument("Invalid indexed MoE batch size");
    const bool custom_ops = expert_opts.active();
    const auto row_bytes = !custom_ops && arena
        ? indexed_moe_q8_row_bytes(gate_type, up_w ? up_type : gate_type, down_type, hidden, inter, top_k) : 0;
    if (row_bytes) {
        const auto start = detail::checked_align_up(arena->used(), alignof(BlockQ8_1));
        const size_t fit = start <= arena->capacity() ? (arena->capacity() - start) / row_bytes : 0;
        if (fit) {
            auto rewind = arena->scoped_rewind();
            const int batch = static_cast<int>(std::min<size_t>(fit, rows));
            // One allocation keeps both arrays naturally aligned without padding
            // between them. Reuse it on the same stream for partial batches.
            auto* x_q8 = static_cast<BlockQ8_1*>(arena->alloc(batch * row_bytes, alignof(BlockQ8_1)));
            auto* inter_q8 = x_q8 + static_cast<size_t>(batch) * (hidden / 32);
            for (int first = 0; first < rows; first += batch) {
                const int count = std::min(batch, rows - first);
                const auto h = static_cast<size_t>(first) * hidden;
                const auto r = static_cast<size_t>(first) * top_k;
                float* act = scratch_inter + r * inter;
                // Use the CPU expert's reciprocal rounding on both projections.
                quantize_x_q8_1_impl<true>(x + h, nullptr, nullptr, nullptr, x_q8, count, hidden, 0.0f, stream, false);
                dispatch_moe_gate_up_q8_1(gate_type, x_q8, topk_idx + r,
                    static_cast<const uint8_t*>(gate_w), static_cast<const uint8_t*>(up_w), act,
                    hidden, inter, top_k, resident, first_expert, geglu, gate_scale, up_scale,
                    expert_to_slot, count, stream);
                quantize_x_q8_1_impl<true>(act, nullptr, nullptr, nullptr, inter_q8, count * top_k, inter, 0.0f, stream, false);
                dispatch_moe_down_q8_1(down_type, inter_q8, topk_idx + r,
                    static_cast<const uint8_t*>(down_w), topk_weight + r, out + h,
                    hidden, inter, top_k, resident, first_expert, expert_to_slot, count, stream);
            }
            return;
        }
    }
    constexpr int WARPS = 8;
    int total_up_rows = top_k * inter;
    const dim3 up_blocks((total_up_rows + WARPS - 1) / WARPS, rows);
    auto run = [&]<bool MappedSlots>() {
        auto gate_up = [&]<bool CodecWeights, bool ExpertOps>() {
            k_moe_indexed_gate_up_swiglu<CodecWeights, ExpertOps, MappedSlots><<<up_blocks, WARPS * 32, 0, stream>>>(
                x, topk_idx, gate_w, gate_type, up_w, up_type, scratch_inter, hidden, inter, top_k, resident,
                first_expert, geglu, gate_scale, up_scale, expert_to_slot, topk_weight, expert_opts);
        };
        const bool codec = is_weight_codec_dtype(gate_type) || (up_w && is_weight_codec_dtype(up_type));
        const bool transforms = geglu || gate_scale || up_scale || custom_ops;
        if (codec) {
            if (transforms) gate_up.template operator()<true, true>();
            else gate_up.template operator()<true, false>();
        } else {
            if (transforms) gate_up.template operator()<false, true>();
            else gate_up.template operator()<false, false>();
        }
        const dim3 down_blocks((hidden + WARPS - 1) / WARPS, rows);
        auto down = [&]<bool CodecWeights>() {
            if (!custom_ops && rows == 1 && top_k >= 4 && top_k <= 32 && resident > 1) {
                k_moe_decode_down_parallel<CodecWeights, MappedSlots><<<(hidden + 1) / 2, 256, 0, stream>>>(
                    scratch_inter, topk_idx, down_w, down_type, topk_weight, out, hidden, inter, top_k, resident,
                    first_expert, expert_to_slot);
            } else {
                k_moe_indexed_down_combine<CodecWeights, MappedSlots><<<down_blocks, WARPS * 32, 0, stream>>>(
                    scratch_inter, topk_idx, down_w, down_type, topk_weight, out, hidden, inter, top_k, resident,
                    first_expert, expert_to_slot, expert_opts);
            }
        };
        if (is_weight_codec_dtype(down_type)) down.template operator()<true>();
        else down.template operator()<false>();
    };
    if (expert_to_slot) run.template operator()<true>();
    else run.template operator()<false>();
}

void moe_gather_rows(const float* x, const int32_t* routes, float* gathered,
                     int rows, int width, int top_k, cudaStream_t stream) {
    const int64_t elements = static_cast<int64_t>(rows) * width;
    const auto blocks = static_cast<int>(std::min<int64_t>((elements + 255) / 256, 65535));
    k_moe_batch_rows<false><<<blocks, 256, 0, stream>>>(x, routes, nullptr, gathered, elements, width, top_k);
}

__global__ void k_moe_merge_residual(const float* gpu, const float* cpu, float* residual, int n, bool add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float projected = gpu[i] + cpu[i];
        residual[i] = add ? residual[i] + projected : projected;
    }
}

void moe_merge_residual_f32(const float* gpu, const float* cpu, float* residual, int n,
                            bool add_residual, cudaStream_t stream) {
    k_moe_merge_residual<<<(n + 255) / 256, 256, 0, stream>>>(gpu, cpu, residual, n, add_residual);
}

void moe_scatter_add(const float* projected, const int32_t* routes, const float* weights, float* out,
                     int rows, int width, int top_k, cudaStream_t stream) {
    const int64_t elements = static_cast<int64_t>(rows) * width;
    const auto blocks = static_cast<int>(std::min<int64_t>((elements + 255) / 256, 65535));
    k_moe_batch_rows<true><<<blocks, 256, 0, stream>>>(projected, routes, weights, out, elements, width, top_k);
}

bool try_codebook_gemv(const float* x, const uint8_t* w, DType type, float* y,
                        int M, int N, int K, cudaStream_t stream);

void codec_gemv_f32(const float* x, const void* weight, DType dtype, float* out,
                     int rows, int out_cols, int in_cols, cudaStream_t stream) {
    if (rows <= 0 || out_cols <= 0) return;
    (void)row_nbytes(dtype, in_cols);
    if (try_codebook_gemv(x, static_cast<const uint8_t*>(weight), dtype, out, rows, out_cols, in_cols, stream)) return;
    constexpr int warps = 4;
    const dim3 blocks((out_cols - 1) / warps + 1, std::min(rows, 65535));
    visit_weight_codec(dtype, [&]<class Codec>() {
        k_codec_gemv<Codec><<<blocks, warps * 32, 0, stream>>>(
            x, static_cast<const uint8_t*>(weight), out, rows, out_cols, in_cols);
    });
}

void codec_dequant_tile_f16(const void* weight, DType dtype, uint16_t* out,
                             int first_row, int rows, int cols, cudaStream_t stream, float weight_scale) {
    if (rows <= 0 || cols <= 0) return;
    (void)row_nbytes(dtype, cols);
    visit_weight_codec(dtype, [&]<class Codec>() {
        constexpr int groups = codec_unpack_groups<Codec>;
        const dim3 blocks((cols / Codec::kBlockSize + groups - 1) / groups, std::min(rows, 65535));
        k_codec_unpack<Codec, false><<<blocks, 256, 0, stream>>>(
            static_cast<const uint8_t*>(weight), nullptr, out, rows, cols, first_row, 0, nullptr, 1.f / weight_scale);
    });
}

bool try_ptq_gemv_cached(const BlockQ8_1* x, const uint8_t* w, float* y, int N, int K, cudaStream_t stream);

void codec_gemv_q8_1(const void* x, const void* weight, DType dtype, float* out,
                      int M, int N, int K, cudaStream_t stream, int* verification_scratch,
                      const float* quantize_rows, bool reuse_activation) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    visit_weight_codec(dtype, [&]<class Codec>() {
        if constexpr (Codec::kHasInt8Sub32) {
            if (K % Codec::kBlockSize) throw std::invalid_argument("Invalid WeightCodec GEMV column count");
            constexpr int warps = 4;
            const auto* qx = static_cast<const BlockQ8_1*>(x);
            const auto* w = static_cast<const uint8_t*>(weight);
            const int blocks = (N + warps - 1) / warps;
            if (M >= 2 && M <= 8) {
                if (!verification_scratch) throw std::invalid_argument("Multi-row WeightCodec GEMV requires scratch");
                auto launch = [&]<int Tokens>() {
                    constexpr int Pitch = Tokens <= 2 ? 2 : (Tokens <= 4 ? 4 : 8);
                    constexpr int threads = 128;
                    const int elements = K / 32 * 9 * Pitch;
                    if (quantize_rows) {
                        k_quantize_verify_activations<Codec, Pitch><<<K / 32, Pitch * 32, 0, stream>>>(
                            quantize_rows, verification_scratch, M, K);
                    } else {
                        k_pack_verify_activations<Codec, Pitch><<<(elements + threads - 1) / threads, threads, 0, stream>>>(
                            qx, verification_scratch, M, K / 32);
                    }
                    constexpr int w_cta = Tokens >= 5 ? 2 : 4;
                    constexpr int out_rows = 2;
                    const int vblocks = (N + w_cta * out_rows - 1) / (w_cta * out_rows);
                    if (Tokens <= 4 || (reinterpret_cast<uintptr_t>(verification_scratch) & 31u) == 0) {
                        k_codec_verify_q8_1<Codec, Tokens, out_rows, true><<<vblocks, w_cta * 32, 0, stream>>>(
                            verification_scratch, w, out, N, K);
                    } else {
                        k_codec_verify_q8_1<Codec, Tokens, out_rows, false><<<vblocks, w_cta * 32, 0, stream>>>(
                            verification_scratch, w, out, N, K);
                    }
                };
                switch (M) {
                    case 2: launch.template operator()<2>(); return;
                    case 3: launch.template operator()<3>(); return;
                    case 4: launch.template operator()<4>(); return;
                    case 5: launch.template operator()<5>(); return;
                    case 6: launch.template operator()<6>(); return;
                    case 7: launch.template operator()<7>(); return;
                    default: launch.template operator()<8>(); return;
                }
            }
            if constexpr (Codec::kHasWarpInt8Block) {
                if (reuse_activation && M == 1 && try_ptq_gemv_cached(qx, w, out, N, K, stream)) return;
                if (reuse_activation && M == 1 && N >= 4096 && N % 2 == 0) {
                    k_codec_gemv_q8_1<Codec, 2><<<(N / 2 + warps - 1) / warps, warps * 32, 0, stream>>>(qx, w, out, N, K);
                    return;
                }
            }
            const dim3 grid(blocks, M);
            k_codec_gemv_q8_1<Codec><<<grid, warps * 32, 0, stream>>>(qx, w, out, N, K);
        } else throw std::invalid_argument("WeightCodec has no INT8 GEMV basis");
    });
}

void ptq_gemv_packed_decode_q8(const int32_t* packed, const void* weights, float* out,
                              int M, int N, int K, cudaStream_t stream) {
    using Codec = WeightCodec<DType::PTQ1_0>;
    if (M < 2 || M > 8 || N <= 0 || K <= 0 || K % Codec::kBlockSize)
        throw std::invalid_argument("Invalid packed PTQ GEMV shape");
    const auto* w = static_cast<const uint8_t*>(weights);
    auto launch = [&]<int Tokens>() {
        constexpr int w_cta = Tokens >= 5 ? 2 : 4;
        constexpr int out_rows = 2;
        const int blocks = (N + w_cta * out_rows - 1) / (w_cta * out_rows);
        if (Tokens <= 4 || (reinterpret_cast<uintptr_t>(packed) & 31u) == 0) {
            k_codec_verify_q8_1<Codec, Tokens, out_rows, true><<<blocks, w_cta * 32, 0, stream>>>(packed, w, out, N, K);
        } else {
            k_codec_verify_q8_1<Codec, Tokens, out_rows, false><<<blocks, w_cta * 32, 0, stream>>>(packed, w, out, N, K);
        }
    };
    switch (M) {
        case 2: launch.template operator()<2>(); return;
        case 3: launch.template operator()<3>(); return;
        case 4: launch.template operator()<4>(); return;
        case 5: launch.template operator()<5>(); return;
        case 6: launch.template operator()<6>(); return;
        case 7: launch.template operator()<7>(); return;
        default: launch.template operator()<8>(); return;
    }
}

void embed_lookup_f32(const void* emb_table, DType table_dtype,
                      const int32_t* token_ids_dev, float* out,
                      int M, int hidden, int vocab_size, cudaStream_t stream, int* invalid_token) {
    if (M <= 0 || hidden <= 0) return;
    if (is_weight_codec_dtype(table_dtype)) {
        (void)row_nbytes(table_dtype, hidden);
        visit_weight_codec(table_dtype, [&]<class Codec>() {
            constexpr int groups = codec_unpack_groups<Codec>;
            const dim3 blocks((hidden / Codec::kBlockSize + groups - 1) / groups, std::min(M, 65535));
            k_codec_unpack<Codec, true><<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t*>(emb_table), token_ids_dev, out, M, hidden, 0, vocab_size, invalid_token, 1.f);
        });
        return;
    }
    if (table_dtype == DType::Q4_A) {
        k_embed_lookup_repacked_f32<<<dim3(hidden / 256, M), 256, 0, stream>>>(
            static_cast<const BlockQ4_A*>(emb_table), token_ids_dev, out, hidden / 256, vocab_size, invalid_token);
        return;
    }
    if (table_dtype == DType::Q8_A) {
        k_embed_lookup_repacked_f32<<<dim3(hidden / 256, M), 256, 0, stream>>>(
            static_cast<const BlockQ8_A*>(emb_table), token_ids_dev, out, hidden / 256, vocab_size, invalid_token);
        return;
    }
    if (table_dtype == DType::Q4_KA) {
        k_embed_lookup_repacked_f32<<<dim3(hidden / 256, M), 256, 0, stream>>>(
            static_cast<const BlockQ4_KA*>(emb_table), token_ids_dev, out, hidden / 256, vocab_size, invalid_token);
        return;
    }
    if (table_dtype == DType::Q6_A) {
        k_embed_lookup_repacked_f32<<<dim3(hidden / 256, M), 256, 0, stream>>>(
            static_cast<const BlockQ6_A*>(emb_table), token_ids_dev, out, hidden / 256, vocab_size, invalid_token);
        return;
    }
    int total = M * hidden;
    k_embed_lookup_f32<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(emb_table), static_cast<int>(table_dtype),
        token_ids_dev, out, M, hidden, vocab_size, invalid_token);
}

__global__ void k_scale_moe_routes(float* weights, const int* indices, const float* scales, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) weights[i] *= scales[indices[i]];
}

void scale_moe_routes_f32(float* weights, const int* indices, const float* scales, int n, cudaStream_t stream) {
    k_scale_moe_routes<<<(n + 255) / 256, 256, 0, stream>>>(weights, indices, scales, n);
}

cudaError_t load_q8_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_quantize_x_q8_1_pointwise<true, false>);
}

}  // namespace fusionrt::cuda_ops
