#include "fusionrt/nvfp4_ops.h"

#include <stdexcept>

#if !defined(FUSIONRT_HAS_NVFP4) || FUSIONRT_HAS_NVFP4

#include "../context_id.h"
#include "nvfp4_quantize.cuh"

#include <cublasLt.h>
#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kReduceBlocks = 512;
constexpr int kOutputTileRows = 1024;
constexpr int kPackedActivationTileRows = 4096;
constexpr size_t kWorkspaceAlignment = 256;
constexpr size_t kLtWorkspaceBytes = 16 * 1024 * 1024;

void check_lt(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasLtGetStatusName(status));
}

void require_buffer(const void* ptr, size_t alignment, const char* name) {
    if (!ptr || !aligned(ptr, alignment))
        throw std::invalid_argument(std::string("Missing or misaligned NVFP4 ") + name);
}

void require_scale(float scale) {
    if (!(scale > 0.0f) || !std::isfinite(scale))
        throw std::invalid_argument("NVFP4 global scale must be positive and finite");
}

size_t float_bytes(DType dtype) {
    switch (dtype) {
        case DType::F32: return sizeof(float);
        case DType::F16:
        case DType::BF16: return sizeof(uint16_t);
        default: throw std::invalid_argument("Unsupported NVFP4 floating-point dtype");
    }
}

template<DType Type>
__device__ Element<Type> from_float(float value) {
    if constexpr (Type == DType::F32) return value;
    if constexpr (Type == DType::F16) return __half_as_ushort(__float2half_rn(value));
    if constexpr (Type == DType::BF16) return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__global__ void swizzle_scales(const uint8_t* in, uint8_t* out, int rows, int cols,
                               ScaleLayout layout) {
    const size_t stride = gridDim.x * blockDim.x;
    const size_t count = layout.padded_rows * layout.padded_cols;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const size_t row = i / layout.padded_cols;
        const int col = static_cast<int>(i % layout.padded_cols);
        out[scale_offset(row, col, layout.padded_cols)] =
            row < static_cast<size_t>(rows) && col < cols ? in[row * cols + col] : 0;
    }
}

void launch_quantize(const void* x, DType dtype, float global, const float* dynamic_scale,
                     uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                     ScaleLayout layout, int device, cudaStream_t stream) {
#ifdef FUSIONRT_NVFP4_SM120_QUANT
    if (device < 0) check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    static thread_local int previous_device = -1;
    static thread_local bool native = false;
    if (device != previous_device) {
        int major = 0, minor = 0;
        check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "NVFP4 major");
        check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "NVFP4 minor");
        native = major == 12 && minor == 0;
        previous_device = device;
    }
    if (native) {
        launch_sm120_nvfp4_quantize(x, dtype, global, dynamic_scale, qdata, scales, rows, cols, packed_stride, stream);
        return;
    }
#else
    (void)device;
#endif
    launch_quantize_kernel(x, dtype, global, dynamic_scale, qdata, scales, rows, cols, packed_stride, layout, stream);
}

template<DType Type>
__global__ void dequantize(const uint8_t* qdata, const uint8_t* scales, float global,
                           Element<Type>* out, int rows, int cols, int padded_cols) {
    const int packed_cols = cols / 2;
    const size_t count = static_cast<size_t>(rows) * packed_cols;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const size_t row = i / packed_cols;
        const int block = static_cast<int>(i % packed_cols) / (kScaleBlock / 2);
        const float scale = decode_scale(scales[scale_offset(row, block, padded_cols)]);
        __nv_fp4x2_e2m1 pair;
        pair.__x = qdata[i];
        const float2 values = static_cast<float2>(pair);
        out[2 * i] = from_float<Type>((values.y * scale) * global);
        out[2 * i + 1] = from_float<Type>((values.x * scale) * global);
    }
}

__device__ unsigned warp_max(unsigned amax) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, amax);
#else
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2)
        amax = max(amax, __shfl_down_sync(0xffffffffu, amax, delta));
    return amax;
#endif
}

__device__ unsigned block_max(unsigned amax) {
    __shared__ unsigned warps[kThreads / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    amax = warp_max(amax);
    if (lane == 0) warps[warp] = amax;
    __syncthreads();
    if (warp == 0) amax = warp_max(lane < kThreads / 32 ? warps[lane] : 0u);
    return amax;
}

struct Scalars {
    float global_scale;
    float alpha;
    float beta;
};

template<DType Type>
__device__ void write_scale(float amax, float weight_scale, Scalars* out, bool round_scale) {
    float scale = amax / (kE2M1Max * kE4M3Max);
    if (round_scale) scale = to_float<Type>(from_float<Type>(scale));
    const float global = scale == 0.0f ? 1.0f : scale;
    *out = {global, global * weight_scale, 0.0f};
}

template<DType Type>
__global__ void reduce_amax(const Element<Type>* x, size_t count, unsigned* partial, float weight_scale, Scalars* out,
                            bool round_scale) {
    const size_t stride = gridDim.x * blockDim.x;
    unsigned amax = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count / 4; i += stride) {
        float v[4];
        load_four<Type>(x + i * 4, v);
#pragma unroll
        // Positive IEEE encodings are ordered by magnitude, with all NaNs above infinity.
        for (int j = 0; j < 4; ++j) amax = max(amax, __float_as_uint(v[j]) & 0x7fffffffu);
    }
    amax = block_max(amax);
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) write_scale<Type>(__uint_as_float(amax), weight_scale, out, round_scale);
        else partial[blockIdx.x] = amax;
    }
}

template<DType Type>
__global__ void finish_amax(const unsigned* partial, unsigned count, float weight_scale, Scalars* out, bool round_scale) {
    unsigned amax = 0;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) amax = max(amax, partial[i]);
    amax = block_max(amax);
    if (threadIdx.x == 0) write_scale<Type>(__uint_as_float(amax), weight_scale, out, round_scale);
}

// Each chunk contains one complete block of 16 FP4 weights.
__global__ void pad_weights(const uint2* weights, uint2* padded, int rows, int cols,
                            int padded_rows, int padded_cols) {
    const size_t count = static_cast<size_t>(padded_rows) * padded_cols;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const size_t row = i / padded_cols;
        const int col = static_cast<int>(i % padded_cols);
        padded[i] = row < static_cast<size_t>(rows) && col < cols ? weights[row * cols + col] : uint2{};
    }
}

template<DType Type>
__global__ void store_output(const float* src, const void* bias, DType bias_dtype,
                            Element<Type>* dst, size_t count, int cols, int ld) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const int col = static_cast<int>(i % cols);
        float value = src[(i / cols) * ld + col];
        if (bias) {
            switch (bias_dtype) {
                case DType::F32: value += static_cast<const float*>(bias)[col]; break;
                case DType::F16: value += to_float<DType::F16>(static_cast<const uint16_t*>(bias)[col]); break;
                case DType::BF16: value += to_float<DType::BF16>(static_cast<const uint16_t*>(bias)[col]); break;
                default: break;
            }
        }
        dst[i] = from_float<Type>(value);
    }
}

struct Workspace {
    size_t bytes = 0;
    size_t qx, x_scales, padded_w, partial, scalars, output, lt;
    int padded_n = 0, padded_k = 0, tile_rows = 0;

    size_t reserve(size_t size) {
        constexpr size_t max = std::numeric_limits<size_t>::max();
        if (size > max - bytes - (kWorkspaceAlignment - 1))
            throw std::overflow_error("NVFP4 workspace size overflow");
        const size_t offset = bytes;
        bytes += round_up(size, kWorkspaceAlignment);
        return offset;
    }
};

bool needs_output_staging(int n, DType dtype, bool bias) {
    return n % 8 != 0 || (bias && dtype != DType::F32);
}

Workspace workspace_layout(int m, int n, int k, bool stage) {
    if (m < 0 || n < 0 || k < 0 || (m && n && k == 0))
        throw std::invalid_argument("Invalid NVFP4 linear dimensions");
    if (!m || !n) return {};
    const int tile_rows = std::min(m, stage ? kOutputTileRows : kPackedActivationTileRows);
    const auto x_layout = scale_layout(tile_rows, k);
    const size_t padded_n = round_up(n, 8);
    const size_t padded_k = round_up(k, 32);
    if (std::max(padded_n, padded_k) > std::numeric_limits<int>::max())
        throw std::overflow_error("NVFP4 padded dimension overflow");

    Workspace ws{};
    ws.padded_n = static_cast<int>(padded_n);
    ws.padded_k = static_cast<int>(padded_k);
    ws.tile_rows = tile_rows;
    ws.qx = ws.reserve(tile_rows * padded_k / 2);
    ws.x_scales = ws.reserve(x_layout.bytes());
    ws.padded_w = ws.reserve(padded_n != n || padded_k != k ? padded_n * padded_k / 2 : 0);
    ws.partial = ws.reserve(kReduceBlocks * sizeof(unsigned));
    ws.scalars = ws.reserve(sizeof(Scalars));
    ws.output = ws.reserve(stage ? tile_rows * padded_n * sizeof(float) : 0);
    ws.lt = ws.reserve(kLtWorkspaceBytes);
    return ws;
}

class LtHandle {
public:
    LtHandle() { check_lt(cublasLtCreate(&handle), "cublasLtCreate"); }
    ~LtHandle() { cublasLtDestroy(handle); }
    LtHandle(const LtHandle&) = delete;
    LtHandle& operator=(const LtHandle&) = delete;

    cublasLtHandle_t handle{};
};

struct LtCache {
    std::mutex mutex;
    std::unordered_map<unsigned long long, std::shared_ptr<LtHandle>> handles;
};

LtCache& lt_cache() {
    static LtCache cache;
    return cache;
}

std::shared_ptr<LtHandle> lt_handle_for(cudaStream_t stream) {
    const auto id = cuda_context_id();
    static thread_local unsigned long long previous = 0;
    static thread_local std::weak_ptr<LtHandle> cached;
    if (previous == id)
        if (auto handle = cached.lock()) return handle;

    auto& cache = lt_cache();
    const std::lock_guard lock(cache.mutex);
    auto it = cache.handles.find(id);
    if (it == cache.handles.end()) {
        cudaStreamCaptureStatus status;
        check_cuda(cudaStreamIsCapturing(stream, &status), "cudaStreamIsCapturing (NVFP4)");
        if (status != cudaStreamCaptureStatusNone)
            throw std::runtime_error("Run nvfp4_linear once before CUDA Graph capture to initialize cuBLASLt");
        it = cache.handles.emplace(id, std::make_shared<LtHandle>()).first;
    }
    previous = id;
    cached = it->second;
    return it->second;
}

template<class T>
void set_attribute(cublasLtMatmulDesc_t op, cublasLtMatmulDescAttributes_t attr, const T& value) {
    check_lt(cublasLtMatmulDescSetAttribute(op, attr, &value, sizeof(value)),
             "cublasLtMatmulDescSetAttribute (NVFP4)");
}

void fp4_matmul(cublasLtHandle_t handle, const uint8_t* w, const uint8_t* w_scales,
                const uint8_t* x, const uint8_t* x_scales, const Scalars* scalars, float host_alpha,
                void* y, cudaDataType_t type, int m, int n, int k, void* workspace, cudaStream_t stream) {
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatrixLayoutOpaque_t a, b, d;
    check_lt(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescInit (NVFP4)");
    set_attribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    set_attribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    set_attribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    set_attribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, w_scales);
    set_attribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x_scales);
    if (scalars) set_attribute(&op, CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE);

    // Col-major [N, M] aliases row-major [M, N]. Swap operands for the native TN path.
    check_lt(cublasLtMatrixLayoutInit(&a, CUDA_R_4F_E2M1, k, n, k), "cublasLtMatrixLayoutInit (NVFP4 weights)");
    check_lt(cublasLtMatrixLayoutInit(&b, CUDA_R_4F_E2M1, k, m, k), "cublasLtMatrixLayoutInit (NVFP4 activations)");
    check_lt(cublasLtMatrixLayoutInit(&d, type, n, m, n), "cublasLtMatrixLayoutInit (NVFP4 output)");
    const float zero = 0.0f;
    const float* alpha = scalars ? &scalars->alpha : &host_alpha;
    const float* beta = scalars ? &scalars->beta : &zero;
    check_lt(cublasLtMatmul(handle, &op, alpha, w, &a, x, &b, beta, y, &d, y, &d, nullptr,
                           workspace, kLtWorkspaceBytes, stream),
             "cublasLtMatmul (NVFP4, sm_120+)");
}

}  // namespace

void release_nvfp4_context() noexcept {
    try {
        const auto id = cuda_context_id();
        auto& cache = lt_cache();
        const std::lock_guard lock(cache.mutex);
        cache.handles.erase(id);
    } catch (...) {
        // Cleanup is best effort if the driver context has already been lost.
    }
}

bool nvfp4_device_supported(int device) {
    int count = 0, major = 0, runtime = 0, driver = 0;
    return device >= 0 && cudaGetDeviceCount(&count) == cudaSuccess && device < count
        && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess
        && major >= 12 && cudaRuntimeGetVersion(&runtime) == cudaSuccess && runtime >= 12080
        && cudaDriverGetVersion(&driver) == cudaSuccess && driver >= 12080
        && cublasLtGetVersion() >= 120804;
}

size_t nvfp4_swizzled_scale_bytes(int rows, int cols) {
    return scale_layout(rows, cols).bytes();
}

void nvfp4_quantize_2d(const void* x, DType x_dtype, float global_scale, uint8_t* qdata_out,
                      uint8_t* block_scales_swizzled_out, int M, int K, cudaStream_t stream) {
    const auto layout = scale_layout(M, K);
    if (!layout.bytes()) return;
    require_scale(global_scale);
    require_buffer(x, float_bytes(x_dtype), "activation");
    require_buffer(qdata_out, 1, "packed output");
    require_buffer(block_scales_swizzled_out, 1, "scale output");
    launch_quantize(x, x_dtype, global_scale, nullptr, qdata_out, block_scales_swizzled_out,
                    M, K, K / 2, layout, -1, stream);
}

void nvfp4_swizzle_scales(const uint8_t* linear_scales, uint8_t* swizzled_scales,
                         int rows, int cols, cudaStream_t stream) {
    const auto layout = scale_layout(rows, cols);
    if (!layout.bytes()) return;
    require_buffer(linear_scales, 1, "scale input");
    require_buffer(swizzled_scales, 1, "scale output");
    swizzle_scales<<<launch_blocks(layout.bytes(), kThreads), kThreads, 0, stream>>>(
        linear_scales, swizzled_scales, rows, cols / kScaleBlock, layout);
    check_cuda(cudaGetLastError(), "NVFP4 scale swizzle launch");
}

void nvfp4_dequantize_2d(const uint8_t* qdata, const uint8_t* block_scales_swizzled,
                        float global_scale, void* out, DType out_dtype, int rows, int cols,
                        cudaStream_t stream) {
    const auto layout = scale_layout(rows, cols);
    if (!layout.bytes()) return;
    require_scale(global_scale);
    require_buffer(qdata, 1, "packed input");
    require_buffer(block_scales_swizzled, 1, "scale input");
    require_buffer(out, float_bytes(out_dtype), "dequantized output");
    const unsigned blocks = launch_blocks(static_cast<size_t>(rows) * cols / 2, kThreads);
    visit_float_dtype(out_dtype, [&]<DType Type> {
        dequantize<Type><<<blocks, kThreads, 0, stream>>>(
            qdata, block_scales_swizzled, global_scale, static_cast<Element<Type>*>(out),
            rows, cols, layout.padded_cols);
    });
    check_cuda(cudaGetLastError(), "NVFP4 dequantize launch");
}

size_t nvfp4_linear_workspace_bytes(int M, int N, int K) {
    return std::max(workspace_layout(M, N, K, true).bytes, workspace_layout(M, N, K, false).bytes);
}

size_t nvfp4_linear_workspace_bytes(int M, int N, int K, DType y_dtype, bool has_bias) {
    return workspace_layout(M, N, K, needs_output_staging(N, y_dtype, has_bias)).bytes;
}

void nvfp4_linear(const void* x, DType x_dtype, const uint8_t* w_qdata,
                  const uint8_t* w_scales_swizzled, float w_global_scale, float x_global_scale,
                  const void* bias, DType bias_dtype, void* y, DType y_dtype,
                  int M, int N, int K, void* workspace, size_t workspace_bytes,
                  cudaStream_t stream) {
    nvfp4_linear(x, x_dtype, w_qdata, w_scales_swizzled, w_global_scale, x_global_scale, bias, bias_dtype,
                  y, y_dtype, M, N, K, workspace, workspace_bytes, stream, Nvfp4ScaleRounding::FullPrecision);
}

void nvfp4_linear(const void* x, DType x_dtype, const uint8_t* w_qdata,
                  const uint8_t* w_scales_swizzled, float w_global_scale, float x_global_scale,
                  const void* bias, DType bias_dtype, void* y, DType y_dtype,
                  int M, int N, int K, void* workspace, size_t workspace_bytes,
                  cudaStream_t stream, Nvfp4ScaleRounding rounding) {
    const bool stage = needs_output_staging(N, y_dtype, bias != nullptr) || !aligned(y, 16);
    const auto ws = workspace_layout(M, N, K, stage);
    if (!ws.bytes) return;
    if (x_dtype != DType::F16 && x_dtype != DType::BF16)
        throw std::invalid_argument("NVFP4 linear requires F16 or BF16 input");
    require_scale(w_global_scale);
    if (!std::isfinite(x_global_scale)) throw std::invalid_argument("Invalid NVFP4 activation scale");
    require_buffer(x, float_bytes(x_dtype), "activation");
    require_buffer(w_qdata, 16, "packed weights");
    require_buffer(w_scales_swizzled, 16, "weight scales");
    const size_t output_bytes = float_bytes(y_dtype);
    require_buffer(y, output_bytes, "output");
    if (bias) require_buffer(bias, float_bytes(bias_dtype), "bias");
    require_buffer(workspace, kWorkspaceAlignment, "workspace");
    if (workspace_bytes < ws.bytes) throw std::invalid_argument("Insufficient NVFP4 workspace");

    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    if (!nvfp4_device_supported(device))
        throw std::runtime_error("NVFP4 linear requires an sm_120+ GPU and FP4-capable cuBLASLt");
    const auto handle = lt_handle_for(stream);

    auto* buf = static_cast<uint8_t*>(workspace);
    Scalars* scalars = nullptr;
    if (x_global_scale <= 0.0f) {
        scalars = reinterpret_cast<Scalars*>(buf + ws.scalars);
        auto* partial = reinterpret_cast<unsigned*>(buf + ws.partial);
        const size_t count = static_cast<size_t>(M) * K;
        const unsigned blocks = launch_blocks(count / 4, kThreads, kReduceBlocks);
        const bool round_scale = rounding == Nvfp4ScaleRounding::InputDType;
        visit_float_dtype(x_dtype, [&]<DType Type> {
            reduce_amax<Type><<<blocks, kThreads, 0, stream>>>(
                static_cast<const Element<Type>*>(x), count, partial, w_global_scale, scalars, round_scale);
            check_cuda(cudaGetLastError(), "NVFP4 amax reduction launch");
            if (blocks > 1) {
                finish_amax<Type><<<1, kThreads, 0, stream>>>(partial, blocks, w_global_scale, scalars, round_scale);
                check_cuda(cudaGetLastError(), "NVFP4 amax finalize launch");
            }
        });
    }

    auto* qx = buf + ws.qx;
    auto* x_scales = buf + ws.x_scales;
    if (ws.padded_n != N || ws.padded_k != K) {
        const int padded_blocks = ws.padded_k / kScaleBlock;
        const unsigned blocks = launch_blocks(static_cast<size_t>(ws.padded_n) * padded_blocks, kThreads);
        pad_weights<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint2*>(w_qdata), reinterpret_cast<uint2*>(buf + ws.padded_w),
            N, K / kScaleBlock, ws.padded_n, padded_blocks);
        check_cuda(cudaGetLastError(), "NVFP4 weight padding launch");
        w_qdata = buf + ws.padded_w;
    }

    const bool f32_output = y_dtype == DType::F32;
    const auto type = stage || f32_output ? CUDA_R_32F : (y_dtype == DType::F16 ? CUDA_R_16F : CUDA_R_16BF);
    const auto input_bytes = float_bytes(x_dtype);
    for (size_t row = 0; row < static_cast<size_t>(M);) {
        const int remaining = M - static_cast<int>(row);
        const int rows = std::min(remaining, ws.tile_rows);
        const auto* input = static_cast<const uint8_t*>(x) + row * K * input_bytes;
        const auto x_layout = scale_layout(rows, K);
        launch_quantize(input, x_dtype, x_global_scale, scalars ? &scalars->global_scale : nullptr,
                        qx, x_scales, rows, K, ws.padded_k / 2, x_layout, device, stream);
        void* out = static_cast<uint8_t*>(y) + row * N * output_bytes;
        void* dst = stage ? buf + ws.output : out;
        fp4_matmul(handle->handle, w_qdata, w_scales_swizzled, qx,
                   x_scales, scalars, w_global_scale * x_global_scale,
                   dst, type, rows, ws.padded_n, ws.padded_k, buf + ws.lt, stream);
        if (stage || bias) {
            const size_t count = static_cast<size_t>(rows) * N;
            visit_float_dtype(y_dtype, [&]<DType Type> {
                store_output<Type><<<launch_blocks(count, kThreads), kThreads, 0, stream>>>(
                    static_cast<const float*>(dst), bias, bias_dtype, static_cast<Element<Type>*>(out),
                    count, N, ws.padded_n);
            });
            check_cuda(cudaGetLastError(), "NVFP4 output epilogue launch");
        }
        row += rows;
    }
}

}  // namespace fusionrt::cuda_ops

#else

namespace fusionrt::cuda_ops {

void release_nvfp4_context() noexcept {}
namespace {

[[noreturn]] void nvfp4_unavailable() {
    throw std::runtime_error("NVFP4 was built without FP4 support; CUDA Toolkit 12.8+ with FP4-capable cuBLASLt is required");
}

}  // namespace

bool nvfp4_device_supported(int) { return false; }

size_t nvfp4_swizzled_scale_bytes(int, int) { nvfp4_unavailable(); }

void nvfp4_quantize_2d(const void*, DType, float, uint8_t*, uint8_t*, int, int, cudaStream_t) {
    nvfp4_unavailable();
}

void nvfp4_swizzle_scales(const uint8_t*, uint8_t*, int, int, cudaStream_t) { nvfp4_unavailable(); }

void nvfp4_dequantize_2d(const uint8_t*, const uint8_t*, float, void*, DType, int, int, cudaStream_t) {
    nvfp4_unavailable();
}

size_t nvfp4_linear_workspace_bytes(int, int, int) { nvfp4_unavailable(); }
size_t nvfp4_linear_workspace_bytes(int, int, int, DType, bool) { nvfp4_unavailable(); }

void nvfp4_linear(const void*, DType, const uint8_t*, const uint8_t*, float, float, const void*, DType,
                  void*, DType, int, int, int, void*, size_t, cudaStream_t) {
    nvfp4_unavailable();
}

void nvfp4_linear(const void*, DType, const uint8_t*, const uint8_t*, float, float, const void*, DType,
                  void*, DType, int, int, int, void*, size_t, cudaStream_t, Nvfp4ScaleRounding) {
    nvfp4_unavailable();
}

}  // namespace fusionrt::cuda_ops

#endif
