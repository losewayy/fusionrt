#include "epilogue_common.cuh"
#include "fusionrt/cuda/epilogue_kernels.h"
#include "fusionrt/cuda/matmul_kernels.h"
#include "fusionrt/hadamard.h"

namespace fusionrt::cuda_ops {

namespace {

__device__ int hadamard_source(int col, int cols, int head_dim, int key_heads) {
    if (!key_heads) return col;
    // The recurrent state is tiled by repeat; the folded projection groups by key head.
    const int repeats = cols / head_dim / key_heads, head = col / head_dim;
    return (head % repeats * key_heads + head / repeats) * head_dim + col % head_dim;
}

__device__ void store_decode_q8(float v, int32_t* dst, int row, int group, int padded_rows, int rows) {
    const int lane = threadIdx.x % 32;
    float scale;
    const unsigned word = pack_q8_1_word(quantize_q8_1_lane(v, scale));
    const auto offset = [&](int q) { return (group * 9 + q) * padded_rows + row; };
    if (lane % 4 == 0) dst[offset(lane / 4)] = static_cast<int32_t>(word);
    if (lane == 0) dst[offset(8)] = __float_as_int(__half2float(__float2half_rn(scale)));
    if (row == rows - 1) {
        if (lane % 4 == 0) for (int p = rows; p < padded_rows; ++p) dst[offset(lane / 4) + p - row] = 0;
        if (lane == 0) for (int p = rows; p < padded_rows; ++p) dst[offset(8) + p - row] = 0;
    }
}

__device__ void store_ptq_decode_q8(float v, int4* out) {
    const int lane = threadIdx.x % 32;
    float scale;
    const int lo = static_cast<int>(pack_q8_1_word(quantize_q8_1_lane(v, scale)));
    const int hi = __shfl_xor_sync(0xffffffffu, lo, 16);
    if (lane < 16 && lane % 4 == 0) {
        const int bias = -__dp4a(0x01010101, lo, __dp4a(0x01010101, hi, 0));
        out[lane / 4] = make_int4(lo, hi, bias, __float_as_int(__half2float(__float2half_rn(scale))));
    }
}

#include "../matmul/ptq_decode_fwht.cuh"

template<bool Normalize, bool Quantize = false, Q8Layout Layout = Q8Layout::LegacyAoS>
__global__ void k_hadamard(const float* x, const float* weight, const int8_t* signs,
                           void* out, int cols, int block, float eps, bool inverse,
                           int head_dim, int key_heads, bool add_zero = false, int padded_rows = 0, int rows = 0) {
    __shared__ float values[1024];
    __shared__ float reduction[32];
    const int groups = cols / block;
    const int row = Normalize ? blockIdx.x : blockIdx.x / groups;
    const int first = Normalize ? 0 : blockIdx.x % groups;
    const int last = Normalize ? groups : first + 1;
    x += static_cast<int64_t>(row) * cols;
    float inv_rms = 1.0f;
    if constexpr (Normalize) {
        float sum = 0;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += x[i] * x[i];
        inv_rms = rsqrtf(block_reduce_sum(sum, reduction) / cols + eps);
        __syncthreads();
    }
    const float scale = rsqrtf(static_cast<float>(block));
    for (int group = first; group < last; ++group) {
        const int start = group * block;
        for (int i = threadIdx.x; i < block; i += blockDim.x) {
            const int col = start + i;
            float v = x[hadamard_source(col, cols, head_dim, key_heads)];
            if constexpr (Normalize) v *= inv_rms * weight[col];
            values[i] = signs && !inverse ? v * signs[col] : v;
        }
        __syncthreads();
        for (int span = 1; span < block; span *= 2) {
            for (int pair = threadIdx.x; pair < block / 2; pair += blockDim.x) {
                const int lo = 2 * (pair / span) * span + pair % span;
                const float a = values[lo], b = values[lo + span];
                values[lo] = a + b;
                values[lo + span] = a - b;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < block; i += blockDim.x) {
            const float v = values[i] * scale * (signs && inverse ? signs[start + i] : 1);
            const int64_t index = static_cast<int64_t>(row) * cols + start + i;
            if constexpr (Quantize) {
                // The generic standalone quantizer adds +0 before quantizing.
                if constexpr (Layout == Q8Layout::LegacyAoS) {
                    store_q8_1(add_zero ? v + 0.0f : v, static_cast<BlockQ8_1*>(out) + index / 32);
                } else if constexpr (Layout == Q8Layout::WarpSoA) {
                    store_ptq_decode_q8(v, static_cast<int4*>(out) + index / 32 * 4);
                } else {
                    store_decode_q8(add_zero ? v + 0.0f : v, static_cast<int32_t*>(out),
                                             row, (start + i) / 32, padded_rows, rows);
                }
            } else {
                static_cast<float*>(out)[index] = v;
            }
        }
        __syncthreads();
    }
}

template <int Block, bool Normalize, Q8Layout Layout>
__global__ void k_hadamard_warp_q8(const float* x, const float* weight, const int8_t* signs, void* out,
                                   int cols, int total_groups, float scale_arg, float eps, bool inverse,
                                   int head_dim, int key_heads, int rows, bool k_major) {
    constexpr int values_per_lane = Block / 32;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int groups = cols / Block;
    const int index = blockIdx.x * (blockDim.x / 32) + warp;
    if constexpr (!Normalize) if (index >= total_groups) return;
    const int row = Normalize ? blockIdx.x : index / groups;
    x += static_cast<int64_t>(row) * cols;
    const int64_t base = static_cast<int64_t>(row) * (cols / 32);
    float inv_rms = 1.f;
    if constexpr (Normalize) {
        __shared__ float reduction[32];
        float sum = 0.f;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += x[i] * x[i];
        inv_rms = rsqrtf(block_reduce_sum(sum, reduction) / cols + eps);
    }
    const int first = Normalize ? warp : index % groups;
    const int last = Normalize ? groups : first + 1;
    const float scale = rsqrtf(scale_arg);
    for (int group = first; group < last; group += blockDim.x / 32) {
        float values[values_per_lane];
        #pragma unroll
        for (int i = 0; i < values_per_lane; ++i) {
            const int col = group * Block + i * 32 + lane;
            float v = x[hadamard_source(col, cols, head_dim, key_heads)];
            if constexpr (Normalize) v *= inv_rms * weight[col];
            values[i] = signs && !inverse ? v * signs[col] : v;
        }
        #pragma unroll
        for (int span = 1; span < 32; span *= 2) {
            #pragma unroll
            for (int i = 0; i < values_per_lane; ++i) {
                const float other = __shfl_xor_sync(0xffffffffu, values[i], span);
                const bool upper = (lane & span) != 0;
                values[i] = upper ? other - values[i] : values[i] + other;
            }
        }
        #pragma unroll
        for (int span = 1; span < values_per_lane; span *= 2) {
            #pragma unroll
            for (int i = 0; i < values_per_lane; ++i) if (!(i & span)) {
                const float a = values[i], b = values[i + span];
                values[i] = a + b;
                values[i + span] = a - b;
            }
        }
        #pragma unroll
        for (int i = 0; i < values_per_lane; ++i) {
            const int col = group * Block + i * 32 + lane;
            const float v = values[i] * scale * (signs && inverse ? signs[col] : 1);
            if constexpr (Layout == Q8Layout::MmqD4) {
                const int64_t group = base + col / 32;
                const int64_t record = k_major ? int64_t{col / 128} * rows + row : group / 4;
                auto& dst = static_cast<BlockQ8MmqD4*>(out)[record];
                float d;
                const auto word = pack_q8_1_word(quantize_q8_1_lane(v + 0.f, d));
                if (lane % 4 == 0) dst.qs[group % 4][lane / 4] = static_cast<int32_t>(word);
                if (lane == 0) dst.scales[group % 4] = __half2float(__float2half_rn(d));
            } else if constexpr (Layout == Q8Layout::WarpSoA) {
                store_ptq_decode_q8(v, static_cast<int4*>(out) + (base + col / 32) * 4);
            } else store_q8_1(v + 0.f, static_cast<BlockQ8_1*>(out) + base + col / 32);
        }
    }
}

template <bool Normalize, Q8Layout Layout = Q8Layout::LegacyAoS>
bool launch_hadamard_warp_q8(const float* x, const float* weight, const int8_t* signs, void* out,
                             int rows, int cols, int block, int groups, float eps, bool inverse,
                             int head_dim, int key_heads, cudaStream_t stream, bool k_major = false) {
    // For one normalized row, shared-memory butterflies would serialize all
    // Hadamard groups in one CTA. Let the warps work independently instead.
    if (rows < 16 && !(Normalize && rows == 1)) return false;
    auto launch = [&]<int Block>() {
        // Keep the RMS reduction order of the original kernel.
        constexpr int threads = Normalize ? std::min(256, Block / 2) : 128;
        const int grid = Normalize ? rows : 1 + (groups - 1) / (threads / 32);
        k_hadamard_warp_q8<Block, Normalize, Layout><<<grid, threads, 0, stream>>>(x, weight, signs,
            out, cols, groups, static_cast<float>(block), eps, inverse, head_dim, key_heads, rows, k_major);
        return true;
    };
    switch (block) {
        case 64: return launch.template operator()<64>();
        case 128: return launch.template operator()<128>();
        case 256: return launch.template operator()<256>();
        case 512: return launch.template operator()<512>();
        case 1024: return launch.template operator()<1024>();
        default: return false;
    }
}

int hadamard_groups(int rows, int cols, int block, bool inverse, bool in_place, int head_dim, int key_heads) {
    validate_hadamard_shape(rows, cols, block);
    const auto groups = static_cast<int64_t>(rows) * (cols / block);
    if (groups > 0x7fffffff) throw std::invalid_argument("Too many CUDA Hadamard groups");
    if (key_heads && (inverse || in_place || head_dim <= 0 || key_heads < 0 ||
                      cols % (static_cast<int64_t>(head_dim) * key_heads) != 0))
        throw std::invalid_argument("Invalid Hadamard value head permutation");
    return static_cast<int>(groups);
}

}  // namespace

void blockwise_hadamard_f32(const float* x, const int8_t* signs, float* out, int rows, int cols,
                            int block, cudaStream_t stream, bool inverse,
                            int head_dim, int key_heads) {
    const int groups = hadamard_groups(rows, cols, block, inverse, x == out, head_dim, key_heads);
    k_hadamard<false><<<groups, std::min(256, block / 2), 0, stream>>>(
        x, nullptr, signs, out, cols, block, 0.0f, inverse, head_dim, key_heads);
}

void fused_rmsnorm_hadamard_f32(const float* x, const float* weight, const int8_t* signs, float* out,
                               int rows, int cols, int block, float eps, cudaStream_t stream) {
    validate_hadamard_shape(rows, cols, block);
    k_hadamard<true><<<rows, std::min(256, block / 2), 0, stream>>>(
        x, weight, signs, out, cols, block, eps, false, 0, 0);
}

void blockwise_hadamard_q8_1(const float* x, const int8_t* signs, void* q8_out, int rows, int cols,
                             int block, cudaStream_t stream, bool inverse, int head_dim, int key_heads) {
    if (x == q8_out) throw std::invalid_argument("CUDA Hadamard Q8_1 output must be separate");
    const int groups = hadamard_groups(rows, cols, block, inverse, false, head_dim, key_heads);
    if (launch_hadamard_warp_q8<false>(x, nullptr, signs, q8_out, rows, cols, block, groups, 0.f,
                                      inverse, head_dim, key_heads, stream)) return;
    k_hadamard<false, true><<<groups, std::min(256, block / 2), 0, stream>>>(
        x, nullptr, signs, q8_out, cols, block, 0.0f, inverse, head_dim, key_heads, rows != 1 || cols < 1024);
}

void fused_rmsnorm_hadamard_q8_1(const float* x, const float* weight, const int8_t* signs, void* q8_out,
                                 int rows, int cols, int block, float eps, cudaStream_t stream) {
    validate_hadamard_shape(rows, cols, block);
    if (x == q8_out) throw std::invalid_argument("CUDA Hadamard Q8_1 output must be separate");
    if (launch_hadamard_warp_q8<true>(x, weight, signs, q8_out, rows, cols, block, 0, eps,
                                     false, 0, 0, stream)) return;
    k_hadamard<true, true><<<rows, std::min(256, block / 2), 0, stream>>>(
        x, weight, signs, q8_out, cols, block, eps, false, 0, 0, rows != 1 || cols < 1024);
}

void hadamard_pack_mmq_q8(const float* x, const float* norm, const int8_t* signs, BlockQ8MmqD4* out,
                          int rows, int cols, int block, float eps, int head_dim, int key_heads,
                          cudaStream_t stream, bool k_major) {
    const int groups = hadamard_groups(rows, cols, block, false, false, head_dim, key_heads);
    if (cols % 128) throw std::invalid_argument("MMQ D4 row must be divisible by 128");
    const auto ok = norm ? launch_hadamard_warp_q8<true, Q8Layout::MmqD4>(x, norm, signs, out,
        rows, cols, block, groups, eps, false, 0, 0, stream, k_major) :
        launch_hadamard_warp_q8<false, Q8Layout::MmqD4>(x, nullptr, signs, out,
        rows, cols, block, groups, 0.f, false, head_dim, key_heads, stream, k_major);
    if (!ok) throw std::invalid_argument("Unsupported MMQ D4 Hadamard shape");
}

void hadamard_pack_ptq_decode(const float* x, const float* norm, const int8_t* signs, void* out,
                              int K, int block, float eps, int head_dim, int key_heads, cudaStream_t stream) {
    const int groups = hadamard_groups(1, K, block, false, false, head_dim, key_heads);
    const int threads = std::min(256, block / 2);
    if (norm) {
        if (launch_hadamard_warp_q8<true, Q8Layout::WarpSoA>(x, norm, signs, out,
            1, K, block, groups, eps, false, head_dim, key_heads, stream)) return;
        k_hadamard<true, true, Q8Layout::WarpSoA><<<1, threads, 0, stream>>>(
            x, norm, signs, out, K, block, eps, false, head_dim, key_heads);
    } else {
        auto launch = [&]<int Block> {
            k_ptq_decode_fwht<Block><<<groups, std::min(256, Block), 0, stream>>>(
                x, signs, static_cast<int4*>(out), K, head_dim, key_heads);
        };
        switch (block) {
            case 128: launch.template operator()<128>(); break;
            case 256: launch.template operator()<256>(); break;
            case 512: launch.template operator()<512>(); break;
            case 1024: launch.template operator()<1024>(); break;
            default:
                k_hadamard<false, true, Q8Layout::WarpSoA><<<groups, threads, 0, stream>>>(
                    x, nullptr, signs, out, K, block, eps, false, head_dim, key_heads);
                break;
        }
    }
}

bool try_gated_pack_ptq_decode(const float* gate_up, const int8_t* signs, void* out, int K, int block,
                                int head_dim, int key_heads, bool gelu, cudaStream_t stream) {
    if (!gate_up || !out || block != 1024 || K < block || K % block) return false;
    const int groups = hadamard_groups(1, K, block, false, false, head_dim, key_heads);
    auto launch = [&]<bool Gelu> {
        k_ptq_decode_fwht<1024, false, Gelu ? 1 : 0><<<groups, 256, 0, stream>>>(
            gate_up, signs, static_cast<int4*>(out), K, head_dim, key_heads);
    };
    if (gelu) launch.template operator()<true>();
    else launch.template operator()<false>();
    return true;
}

bool try_add_rmsnorm_pack_ptq_decode(const float* a, const float* b, const float* norm, float* residual,
                                     const int8_t* signs, void* out, int K, int block, float eps,
                                     int head_dim, int key_heads, cudaStream_t stream) {
    if (!a || !b || !norm || !out || block != 1024 || K < block || K % block) return false;
    const auto overlaps = [&](const void* p) {
        const auto x = reinterpret_cast<uintptr_t>(p), y = reinterpret_cast<uintptr_t>(residual);
        return residual && (x > y ? x - y : y - x) < static_cast<size_t>(K) * sizeof(float);
    };
    if (overlaps(a) || overlaps(b) || overlaps(norm)) return false;
    const int groups = hadamard_groups(1, K, block, false, false, head_dim, key_heads);
    k_ptq_decode_fwht<1024, true><<<groups, 1024, 0, stream>>>(
        a, signs, static_cast<int4*>(out), K, head_dim, key_heads, b, norm, residual, eps);
    return true;
}

void hadamard_pack_decode_q8(const float* x, const float* norm, const int8_t* signs, int32_t* packed,
                             int rows, int cols, int block, float eps, int head_dim, int key_heads,
                             const Q8ActivationSpec& spec, cudaStream_t stream) {
    if (rows < 2 || rows > 8 || spec.scale != Q8ScaleEncoding::F16RoundedF32 || spec.quant_group != 32 ||
        spec.rounding != Q8Rounding::NearestEven || spec.layout != Q8Layout::TokenPlanar ||
        spec.sum16 != Q8SumEncoding::None || spec.sum32 != Q8SumEncoding::None)
        throw std::invalid_argument("Unsupported packed Hadamard activation layout");
    const int groups = hadamard_groups(rows, cols, block, false, false, head_dim, key_heads);
    // The batch dot reads padding rows as part of vector loads.
    const int padded = rows == 2 ? 2 : rows <= 4 ? 4 : 8;
    const int threads = std::min(256, block / 2);
    if (norm) k_hadamard<true, true, Q8Layout::TokenPlanar><<<rows, threads, 0, stream>>>(
        x, norm, signs, packed, cols, block, eps, false, 0, 0, false, padded, rows);
    else k_hadamard<false, true, Q8Layout::TokenPlanar><<<groups, threads, 0, stream>>>(
        x, nullptr, signs, packed, cols, block, 0.f, false, head_dim, key_heads, false, padded, rows);
}

}  // namespace fusionrt::cuda_ops
