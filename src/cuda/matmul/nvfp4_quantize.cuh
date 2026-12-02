#pragma once

#include "fusionrt/nvfp4_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kScaleBlock = 16;
constexpr int kTileRows = 128;
constexpr int kTileCols = 4;
constexpr int kThreads = 256;
constexpr int kQuantLanes = 4;
constexpr float kE2M1Max = 6.0f;
constexpr float kE4M3Max = 448.0f;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

__host__ __device__ bool aligned(const void* ptr, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

template<class Fn>
void visit_float_dtype(DType dtype, Fn&& fn) {
    switch (dtype) {
        case DType::F32: return fn.template operator()<DType::F32>();
        case DType::F16: return fn.template operator()<DType::F16>();
        case DType::BF16: return fn.template operator()<DType::BF16>();
        default: throw std::invalid_argument("Unsupported NVFP4 floating-point dtype");
    }
}

template<DType Type>
using Element = std::conditional_t<Type == DType::F32, float, uint16_t>;

template<DType Type>
__device__ float to_float(Element<Type> value) {
    if constexpr (Type == DType::F32) return value;
    if constexpr (Type == DType::F16) return __half2float(__ushort_as_half(value));
    if constexpr (Type == DType::BF16) return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

template<DType Type>
__device__ void load_four(const Element<Type>* src, float (&v)[4]) {
    if (aligned(src, 4 * sizeof(*src))) {
        if constexpr (Type == DType::F32) {
            const float4 data = *reinterpret_cast<const float4*>(src);
            v[0] = data.x;
            v[1] = data.y;
            v[2] = data.z;
            v[3] = data.w;
        } else {
            const uint2 data = *reinterpret_cast<const uint2*>(src);
            v[0] = to_float<Type>(static_cast<uint16_t>(data.x));
            v[1] = to_float<Type>(static_cast<uint16_t>(data.x >> 16));
            v[2] = to_float<Type>(static_cast<uint16_t>(data.y));
            v[3] = to_float<Type>(static_cast<uint16_t>(data.y >> 16));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = to_float<Type>(src[i]);
    }
}

size_t round_up(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

unsigned launch_blocks(size_t items, size_t items_per_cta, unsigned limit = 65535) {
    return static_cast<unsigned>(std::min((items - 1) / items_per_cta + 1, size_t{limit}));
}

struct ScaleLayout {
    size_t padded_rows;
    int padded_cols;

    size_t bytes() const { return padded_rows * padded_cols; }
};

ScaleLayout scale_layout(int rows, int cols) {
    if (rows < 0 || cols < 0 || cols % kScaleBlock)
        throw std::invalid_argument("NVFP4 requires nonnegative dimensions and complete 16-element blocks");
    return {round_up(rows, kTileRows), static_cast<int>(round_up(cols / kScaleBlock, kTileCols))};
}

__device__ size_t scale_offset(size_t row, int block, int padded_cols) {
    const size_t tile = row / kTileRows * (padded_cols / kTileCols) + block / kTileCols;
    return tile * (kTileRows * kTileCols) + row % 32 * 16
           + row % kTileRows / 32 * kTileCols + block % kTileCols;
}

__device__ float decode_scale(uint8_t value) {
    __nv_fp8_e4m3 scale;
    scale.__x = value & 0x7fu;
    return static_cast<float>(scale);
}

__device__ float finite_or_zero(float value) {
    return isfinite(value) ? value : 0.0f;
}

__device__ uint8_t pack_pair(float first, float second) {
    return __nv_fp4x2_e2m1(make_float2(second, first)).__x;
}

template<DType Type>
__global__ void quantize(const Element<Type>* x, float global_scale, const float* dynamic_scale,
                         uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                         ScaleLayout layout) {
    const float tensor_scale = dynamic_scale ? *dynamic_scale : global_scale;
    const size_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t threads = gridDim.x * blockDim.x;
    const int packed_blocks = packed_stride / (kScaleBlock / 2);
    const size_t count = static_cast<size_t>(rows) * packed_blocks;
    const int lane = threadIdx.x % kQuantLanes;
    const unsigned mask = 0xfu << ((threadIdx.x & 31) - lane);
    const int num_blocks = cols / kScaleBlock;
    for (size_t i = thread / kQuantLanes; i < count; i += threads / kQuantLanes) {
        const size_t row = i / packed_blocks;
        const int block = static_cast<int>(i % packed_blocks);
        const size_t packed_offset = i * (kScaleBlock / 2) + lane * 2;
        uint8_t scale = 0;
        if (block < num_blocks) {
            float values[4];
            load_four<Type>(x + row * cols + block * kScaleBlock + lane * 4, values);
            if (isinf(tensor_scale)) {
                // With an infinite global scale, Kitchen saturates Inf/Inf to +6.
                // Finite elements divided by Inf contribute zero to the dot product.
                bool has_inf = false;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool inf = isinf(values[j]);
                    has_inf |= inf;
                    values[j] = inf ? kE2M1Max : 0.0f;
                }
                if (__any_sync(mask, has_inf)) scale = __nv_fp8_e4m3(kE4M3Max).__x;
            } else {
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    values[j] = finite_or_zero(values[j]);
                    amax = fmaxf(amax, fabsf(values[j]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, kQuantLanes));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, kQuantLanes));
                scale = __nv_fp8_e4m3(fminf((amax / kE2M1Max) / tensor_scale, kE4M3Max)).__x;
                const float total_scale = decode_scale(scale) * tensor_scale;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    values[j] = total_scale > 0.0f ? values[j] / total_scale : 0.0f;
            }
            qdata[packed_offset] = pack_pair(values[0], values[1]);
            qdata[packed_offset + 1] = pack_pair(values[2], values[3]);
        } else {
            qdata[packed_offset] = 0;
            qdata[packed_offset + 1] = 0;
        }
        if (lane == 0) scales[scale_offset(row, block, layout.padded_cols)] = scale;
    }

    // Clear scale-only padding with one thread per byte. Active four-lane
    // groups only visit blocks that also have packed output.
    const int extra_cols = layout.padded_cols - packed_blocks;
    if (extra_cols) {
        for (size_t i = thread; i < static_cast<size_t>(rows) * extra_cols; i += threads) {
            const int col = packed_blocks + static_cast<int>(i % extra_cols);
            scales[scale_offset(i / extra_cols, col, layout.padded_cols)] = 0;
        }
    }
    for (size_t i = thread; i < (layout.padded_rows - rows) * layout.padded_cols; i += threads) {
        const size_t row = rows + i / layout.padded_cols;
        const int col = static_cast<int>(i % layout.padded_cols);
        scales[scale_offset(row, col, layout.padded_cols)] = 0;
    }
}

void launch_quantize_kernel(const void* x, DType dtype, float global, const float* dynamic_scale,
                     uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                     ScaleLayout layout, cudaStream_t stream) {
    const size_t packed_blocks = static_cast<size_t>(rows) * (packed_stride / (kScaleBlock / 2));
    const unsigned blocks = launch_blocks(packed_blocks * kQuantLanes + layout.bytes() - packed_blocks, kThreads);
    visit_float_dtype(dtype, [&]<DType Type> {
        quantize<Type><<<blocks, kThreads, 0, stream>>>(
            static_cast<const Element<Type>*>(x), global, dynamic_scale, qdata, scales,
            rows, cols, packed_stride, layout);
    });
    check_cuda(cudaGetLastError(), "NVFP4 quantize launch");
}

}  // namespace

#ifdef FUSIONRT_NVFP4_SM120_QUANT
void launch_sm120_nvfp4_quantize(const void* x, DType dtype, float global, const float* dynamic_scale,
                               uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                               cudaStream_t stream);
#endif

}  // namespace fusionrt::cuda_ops
