#ifdef FUSIONRT_ENABLE_CUDA

#include "fusionrt/nvfp4_ops.h"

#include "fusionrt/dit_ops.h"
#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/tensor.h"
#include "../src/cuda/matmul/moe_router_fast.cuh"
#include "../src/cuda/sequence/dflash2_kernels.cuh"
#ifdef FUSIONRT_NVFP4_SM120
#include "../src/cuda/matmul/moe_device_dispatch.cuh"
#include "../src/cuda/matmul/nvfp4_moe_tile.cuh"
#endif

#include <cublas_v2.h>
#include <bit>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace fusionrt;
using namespace fusionrt::cuda_ops;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusName(status));
}

struct Stream {
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    cudaStream_t value{};
};

struct Blas {
    explicit Blas(cudaStream_t stream) {
        check(cublasCreate(&handle));
        const auto status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check(status);
        }
    }
    ~Blas() { cublasDestroy(handle); }
    cublasHandle_t handle{};
};

template<class T = uint8_t>
class Buffer {
public:
    explicit Buffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const std::vector<T>& data, cudaStream_t stream) const {
        check(cudaMemcpyAsync(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }

    std::vector<T> download(size_t count, cudaStream_t stream, size_t offset = 0) const {
        std::vector<T> data(count);
        check(cudaMemcpyAsync(data.data(), ptr + offset, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return data;
    }

    T* ptr{};
};

uint16_t encode(float value, DType dtype) {
    return dtype == DType::BF16 ? fp32_to_bf16(value) : fp32_to_fp16(value);
}

float decode(uint16_t value, DType dtype) {
    return dtype == DType::BF16 ? bf16_to_fp32(value) : fp16_to_fp32(value);
}

std::vector<uint16_t> narrow(const std::vector<float>& data, DType dtype) {
    std::vector<uint16_t> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) result[i] = encode(data[i], dtype);
    return result;
}

std::vector<float> normal_values(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(count);
    for (auto& value : values) value = normal(rng);
    return values;
}

float tensor_scale(const std::vector<uint16_t>& data, DType dtype) {
    float amax = 0.0f;
    for (const uint16_t value : data) amax = std::max(amax, std::abs(decode(value, dtype)));
    return amax / (6.0f * 448.0f);
}

float e4m3(uint8_t bits) {
    const int exponent = bits >> 3;
    const float mantissa = (bits & 7) / 8.0f;
    return exponent ? std::ldexp(1.0f + mantissa, exponent - 7) : std::ldexp(mantissa, -6);
}

constexpr std::array<float, 16> kFp4{
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Mirrors to_blocked's reshape/transpose order by traversing physical tiles.
std::vector<uint8_t> blocked(const std::vector<uint8_t>& linear, int rows, int cols) {
    std::vector<uint8_t> result;
    for (int tile_row = 0; tile_row < rows; tile_row += 128) {
        for (int tile_col = 0; tile_col < cols; tile_col += 4) {
            for (int inner_row = 0; inner_row < 32; ++inner_row) {
                for (int group = 0; group < 4; ++group) {
                    for (int inner_col = 0; inner_col < 4; ++inner_col) {
                        const int row = tile_row + group * 32 + inner_row;
                        const int col = tile_col + inner_col;
                        result.push_back(row < rows && col < cols ? linear[row * cols + col] : 0);
                    }
                }
            }
        }
    }
    return result;
}

void test_format(cudaStream_t stream) {
    constexpr int rows = 129, cols = 80;
    constexpr float global = 0.25f;
    const size_t count = rows * cols;
    std::vector<float> values(count);
    std::vector<uint8_t> packed(count / 2), linear(count / 16);

    for (size_t block = 0; block < linear.size(); ++block) {
        const auto scale = static_cast<uint8_t>(32 + block % 38);
        linear[block] = scale;
        for (size_t j = 0; j < 16; j += 2) {
            const unsigned first = static_cast<unsigned>((block + j) % 16);
            const unsigned second = (first + 1) % 16;
            values[block * 16 + j] = (kFp4[first] * e4m3(scale)) * global;
            values[block * 16 + j + 1] = (kFp4[second] * e4m3(scale)) * global;
            packed[block * 8 + j / 2] = static_cast<uint8_t>((first << 4) | second);
        }
    }

    const auto scales = blocked(linear, rows, cols / 16);
    require(scales.size() == 2048 && scales.size() == nvfp4_swizzled_scale_bytes(rows, cols),
            "NVFP4 scale size differs from comfy-kitchen");
    Buffer<float> x(count), output(count);
    Buffer<uint16_t> x16(count), output16(count);
    Buffer<> qdata(packed.size()), scale_out(scales.size()), scale_in(linear.size());
    scale_in.upload(linear, stream);
    nvfp4_swizzle_scales(scale_in.ptr, scale_out.ptr, rows, cols, stream);
    require(scale_out.download(scales.size(), stream) == scales, "NVFP4 scale swizzle or padding mismatch");

    for (const auto dtype : {DType::F32, DType::BF16, DType::F16}) {
        if (dtype == DType::F32) x.upload(values, stream);
        else x16.upload(narrow(values, dtype), stream);
        const void* input = dtype == DType::F32 ? static_cast<void*>(x.ptr) : x16.ptr;
        void* out = dtype == DType::F32 ? static_cast<void*>(output.ptr) : output16.ptr;
        nvfp4_quantize_2d(input, dtype, global, qdata.ptr, scale_out.ptr, rows, cols, stream);
        require(qdata.download(packed.size(), stream) == packed, "NVFP4 nibble packing mismatch");
        require(scale_out.download(scales.size(), stream) == scales, "NVFP4 fused scale swizzle mismatch");
        nvfp4_dequantize_2d(qdata.ptr, scale_out.ptr, global, out, dtype, rows, cols, stream);
        if (dtype == DType::F32) {
            const auto actual = output.download(count, stream);
            for (size_t i = 0; i < count; ++i) {
                require(actual[i] == values[i] && std::signbit(actual[i]) == std::signbit(values[i]),
                        "NVFP4 F32 roundtrip mismatch");
            }
        } else {
            require(output16.download(count, stream) == narrow(values, dtype), "NVFP4 narrow roundtrip mismatch");
        }
    }

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> edges{
        0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f,
        -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f, -6.0f,
    };
    edges.resize(64, 0.0f);
    edges[16] = 4096.0f;
    edges[17] = -4096.0f;
    edges[18] = inf;
    edges[19] = nan;
    edges[32] = -0.001f;
    edges[48] = 6.0f / 512.0f;
    x.upload(edges, stream);
    nvfp4_quantize_2d(x.ptr, DType::F32, 1.0f, qdata.ptr, scale_out.ptr, 1, 64, stream);
    std::vector<uint8_t> expected{
        0x02, 0x24, 0x46, 0x67, 0x8a, 0xac, 0xce, 0xef, 0x7f, 0x00, 0, 0, 0, 0, 0, 0,
    };
    expected.resize(32, 0);
    expected[24] = 0x70;
    require(qdata.download(expected.size(), stream) == expected, "NVFP4 E2M1 ties, zeros or saturation mismatch");
    require(scale_out.download(4, stream) == std::vector<uint8_t>{0x38, 0x7e, 0, 1},
            "NVFP4 E4M3 subnormal scale or saturation mismatch");
    std::cout << "  [FORMAT] exact E2M1, UE4M3, nibble order and 128x4 scale bytes\n";
}

struct Shape {
    int m, n, k;
};

void dense_gemm(cublasHandle_t handle, Shape shape, DType dtype, const void* x, const void* w,
                void* y, cudaDataType_t output) {
    const auto type = dtype == DType::BF16 ? CUDA_R_16BF : CUDA_R_16F;
    const float one = 1.0f, zero = 0.0f;
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, shape.n, shape.m, shape.k,
                       &one, w, type, shape.k, x, type, shape.k, &zero, y, output, shape.n,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void test_small_linear(cudaStream_t stream) {
    constexpr Shape s{3, 5, 48};
    constexpr float x_global = 0.25f, w_global = 0.25f;
    const size_t x_count = s.m * s.k, y_count = s.m * s.n;
    std::vector<float> x(x_count), w(s.n * s.k);
    std::vector<uint8_t> raw_weights(w.size() / 2), linear_scales(s.n * s.k / 16);
    std::vector<float> bias{0.125f, -0.25f, 0.125f, 1.0f, -0.5f};
    for (size_t block = 0; block < x.size() / 16; ++block) {
        const float scale = (block + 1) * x_global;
        for (size_t i = 0; i < 16; ++i) x[block * 16 + i] = kFp4[(i + block) % 16] * scale;
    }
    for (size_t block = 0; block < linear_scales.size(); ++block) {
        const auto scale = static_cast<uint8_t>(0x30 + block);
        linear_scales[block] = scale | (block % 2 ? 0x80u : 0u);
        for (size_t i = 0; i < 16; i += 2) {
            const size_t first = (i + block * 3) % 16, second = (first + 7) % 16;
            raw_weights[block * 8 + i / 2] = static_cast<uint8_t>((first << 4) | second);
            w[block * 16 + i] = kFp4[first] * e4m3(scale) * w_global;
            w[block * 16 + i + 1] = kFp4[second] * e4m3(scale) * w_global;
        }
    }

    Buffer<uint16_t> dx(x_count);
    Buffer<uint16_t> db16(s.n);
    Buffer<float> dy(y_count + 1), db(s.n), dw(w.size());
    Buffer<> qw(raw_weights.size()), scales(nvfp4_swizzled_scale_bytes(s.n, s.k));
    Buffer<> scales_linear(linear_scales.size());
    const size_t workspace_bytes = nvfp4_linear_workspace_bytes(s.m, s.n, s.k);
    Buffer<> workspace(workspace_bytes);
    dx.upload(narrow(x, DType::BF16), stream);
    db.upload(bias, stream);
    qw.upload(raw_weights, stream);
    scales_linear.upload(linear_scales, stream);
    nvfp4_swizzle_scales(scales_linear.ptr, scales.ptr, s.n, s.k, stream);
    nvfp4_dequantize_2d(qw.ptr, scales.ptr, w_global, dw.ptr, DType::F32, s.n, s.k, stream);
    const auto dequantized = dw.download(w.size(), stream);
    require(dequantized == w, "NVFP4 dequantization must ignore UE4M3 bit 7");

    auto run = [&](float global, size_t bytes) {
        nvfp4_linear(dx.ptr, DType::BF16, qw.ptr, scales.ptr, w_global, global, db.ptr, DType::F32,
                     dy.ptr + 1, DType::F32, s.m, s.n, s.k, workspace.ptr, bytes, stream);
    };
    bool rejected = false;
    try {
        run(x_global, workspace_bytes - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "NVFP4 accepted undersized workspace");
    cudaGraph_t cold_graph = nullptr;
    bool needs_warmup = false;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        run(x_global, workspace_bytes);
    } catch (const std::runtime_error& e) {
        needs_warmup = std::string_view(e.what()).find("before CUDA Graph capture") != std::string_view::npos;
    }
    check(cudaStreamEndCapture(stream, &cold_graph));
    check(cudaGraphDestroy(cold_graph));
    require(needs_warmup, "Cold NVFP4 CUDA Graph capture must ask for warmup");

    run(x_global, workspace_bytes);
    const auto actual = dy.download(y_count, stream, 1);
    for (int row = 0; row < s.m; ++row) {
        for (int col = 0; col < s.n; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < s.k; ++k) sum += x[row * s.k + k] * dequantized[col * s.k + k];
            require(actual[row * s.n + col] == sum + bias[col], "NVFP4 UE4M3 bit-7 native GEMM parity mismatch");
        }
    }

    struct Graph {
        ~Graph() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
    } graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        run(0.0f, workspace_bytes);
    } catch (...) {
        cudaStreamEndCapture(stream, &graph.graph);
        throw;
    }
    check(cudaStreamEndCapture(stream, &graph.graph));
    check(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
    check(cudaGraphLaunch(graph.exec, stream));
    const auto captured = dy.download(y_count, stream, 1);
    run(0.0f, workspace_bytes);
    require(dy.download(y_count, stream, 1) == captured, "NVFP4 graph and eager output differ");
    check(cudaMemsetAsync(dx.ptr, 0, x_count * sizeof(uint16_t), stream));
    check(cudaGraphLaunch(graph.exec, stream));
    const auto zero = dy.download(y_count, stream, 1);
    for (size_t i = 0; i < y_count; ++i) require(zero[i] == bias[i % s.n], "NVFP4 zero activation mismatch");
    for (const auto dtype : {DType::BF16, DType::F16}) {
        db16.upload(narrow(bias, dtype), stream);
        nvfp4_linear(dx.ptr, DType::BF16, qw.ptr, scales.ptr, w_global, 0.0f, db16.ptr, dtype,
                     dy.ptr, DType::F32, s.m, s.n, s.k, workspace.ptr, workspace_bytes, stream);
        require(dy.download(y_count, stream) == zero, "NVFP4 narrow bias mismatch");
    }
    require(nvfp4_linear_workspace_bytes(0, 5, 0) == 0, "NVFP4 empty output requires workspace");
    std::cout << "  [PASS] NVFP4 UE4M3 bit-7 GEMM parity, cold capture rejection and warm graph replay\n";
}

void test_output_tile_tail(cudaStream_t stream) {
    constexpr Shape s{1025, 9, 48};
    constexpr float global = 0.25f;
    const auto x_value = [](int row) { return 1.5f * (1 << ((row + row / 128) % 4)); };
    const auto w_value = [](int col) { return 1.5f * (1 << (col % 3)); };
    std::vector<float> x(s.m * s.k), w(s.n * s.k);
    for (int row = 0; row < s.m; ++row) std::fill_n(x.data() + row * s.k, s.k, x_value(row));
    for (int col = 0; col < s.n; ++col) std::fill_n(w.data() + col * s.k, s.k, w_value(col));

    Buffer<uint16_t> dx(x.size());
    Buffer<float> dw(w.size()), dy(s.m * s.n + 2);
    Buffer<> qw(w.size() / 2), scales(nvfp4_swizzled_scale_bytes(s.n, s.k));
    const size_t bytes = nvfp4_linear_workspace_bytes(s.m, s.n, s.k);
    Buffer<> work(bytes);
    dx.upload(narrow(x, DType::F16), stream);
    dw.upload(w, stream);
    constexpr float guard = -123.0f;
    dy.upload(std::vector<float>(s.m * s.n + 2, guard), stream);
    nvfp4_quantize_2d(dw.ptr, DType::F32, global, qw.ptr, scales.ptr, s.n, s.k, stream);
    nvfp4_linear(dx.ptr, DType::F16, qw.ptr, scales.ptr, global, global, nullptr, DType::F32,
                 dy.ptr + 1, DType::F32, s.m, s.n, s.k, work.ptr, bytes, stream);
    const auto output = dy.download(s.m * s.n + 2, stream);
    require(output.front() == guard && output.back() == guard, "NVFP4 padded output overwrote its guards");
    for (int row = 0; row < s.m; ++row)
        for (int col = 0; col < s.n; ++col)
            require(output[1 + row * s.n + col] == s.k * x_value(row) * w_value(col),
                    "NVFP4 padded output tile mismatch");

    bool rejected = false;
    try {
        nvfp4_linear_workspace_bytes(s.m, s.n, s.k - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "NVFP4 accepted an incomplete 16-value weight block");
}

void test_accuracy(cudaStream_t stream) {
    const Blas blas(stream);
    constexpr std::array shapes{
        Shape{16, 3072, 12288}, Shape{128, 5376, 3072}, Shape{1024, 4096, 5376},
        Shape{4096, 4096, 4096}, Shape{4096, 12288, 4096},
    };
    for (const auto s : shapes) {
        const size_t xc = static_cast<size_t>(s.m) * s.k;
        const size_t wc = static_cast<size_t>(s.n) * s.k;
        const size_t yc = static_cast<size_t>(s.m) * s.n;
        const auto x = normal_values(xc, 927), w = normal_values(wc, 981);
        const auto bias = normal_values(s.n, 249);
        const size_t bytes = nvfp4_linear_workspace_bytes(s.m, s.n, s.k);
        Buffer<uint16_t> dx(xc), dw(wc), dy(yc);
        Buffer<float> reference(yc), db(s.n);
        Buffer<> qweight(wc / 2), scales(nvfp4_swizzled_scale_bytes(s.n, s.k)), work(bytes);
        db.upload(bias, stream);
        for (const auto dtype : {DType::BF16, DType::F16}) {
            const auto weights = narrow(w, dtype);
            const auto inputs = narrow(x, dtype);
            const float g_w = tensor_scale(weights, dtype);
            dw.upload(weights, stream);
            dx.upload(inputs, stream);
            nvfp4_quantize_2d(dw.ptr, dtype, g_w, qweight.ptr, scales.ptr, s.n, s.k, stream);
            dense_gemm(blas.handle, s, dtype, dx.ptr, dw.ptr, reference.ptr, CUDA_R_32F);
            const auto ref = reference.download(yc, stream);
            for (const bool with_bias : {false, true}) {
                nvfp4_linear(dx.ptr, dtype, qweight.ptr, scales.ptr, g_w, 0.0f,
                             with_bias ? db.ptr : nullptr, DType::F32, dy.ptr, dtype,
                             s.m, s.n, s.k, work.ptr, bytes, stream);
                const auto actual = dy.download(yc, stream);
                double dot = 0.0, aa = 0.0, rr = 0.0, error = 0.0;
                for (size_t i = 0; i < yc; ++i) {
                    const double a = decode(actual[i], dtype);
                    const double r = ref[i] + (with_bias ? bias[i % s.n] : 0.0f);
                    dot += a * r;
                    aa += a * a;
                    rr += r * r;
                    error += (a - r) * (a - r);
                }
                const double rel_l2 = std::sqrt(error / rr), cosine = dot / std::sqrt(aa * rr);
                std::cout << std::fixed << std::setprecision(6) << "  [ACCURACY] "
                          << s.m << 'x' << s.n << 'x' << s.k
                          << (dtype == DType::BF16 ? " BF16" : " FP16")
                          << (with_bias ? " +bias" : " no-bias")
                          << " rel_l2=" << rel_l2 << " cos=" << cosine << std::endl;
                require(rel_l2 < 0.145 && cosine > 0.99, "NVFP4 accuracy outside tolerance");
            }
        }
    }
}


void test_nvfp4_moe_tile_and_router(cudaStream_t stream) {
    // 1. Fast router (BF16 + F32) parity against reference linear + moe_topk_router_f32.
    {
        constexpr int H = 2048, E = 256, K = 8;
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> h_w_f32(static_cast<size_t>(E) * H);
        std::vector<uint16_t> h_w_bf16(static_cast<size_t>(E) * H);
        for (size_t i = 0; i < h_w_f32.size(); ++i) h_w_f32[i] = dist(rng);
        convert_f32_to_bf16(h_w_f32.data(), h_w_bf16.data(), static_cast<int64_t>(h_w_f32.size()));
        std::vector<float> h_down_scale(E);
        for (int e = 0; e < E; ++e) h_down_scale[e] = 0.5f + 0.004f * static_cast<float>(e);

        Buffer<uint16_t> d_w_bf16(h_w_bf16.size());
        Buffer<float> d_down_scale(E);
        d_w_bf16.upload(h_w_bf16, stream);
        d_down_scale.upload(h_down_scale, stream);

        // One extra row takes the generic WMMA path. All complete rows
        // must produce the identical router logits, before top-k reduction.
        for (int rows : {128, 1024}) {
            auto panel_rng = rng;
            std::vector<float> x(static_cast<size_t>(rows + 1) * H);
            for (auto& v : x) v = dist(panel_rng);
            const size_t count = static_cast<size_t>(rows) * E;
            Buffer<float> input(x.size()), ref(count + E), out(count);
            input.upload(x, stream);
            linear_w_bf16_f32(input.ptr, d_w_bf16.ptr, ref.ptr, rows + 1, E, H, stream);
            linear_w_bf16_f32(input.ptr, d_w_bf16.ptr, out.ptr, rows, E, H, stream);
            require(ref.download(count, stream) == out.download(count, stream), "BF16 router panel logits differ");
        }

        for (int M : {1, 8}) {
            std::vector<float> h_x(static_cast<size_t>(M) * H);
            for (auto& v : h_x) v = dist(rng);
            Buffer<float> d_x(h_x.size()), d_log_ref(static_cast<size_t>(M) * E), d_log_fast(static_cast<size_t>(M) * E);
            Buffer<int32_t> d_id_ref(static_cast<size_t>(M) * K), d_id_fast(static_cast<size_t>(M) * K);
            Buffer<float> d_pr_ref(static_cast<size_t>(M) * K), d_pr_fast(static_cast<size_t>(M) * K);
            d_x.upload(h_x, stream);

            linear_w_bf16_f32(d_x.ptr, d_w_bf16.ptr, d_log_ref.ptr, M, E, H, stream);
            moe_topk_router_f32(d_log_ref.ptr, d_id_ref.ptr, d_pr_ref.ptr, E, K, true, stream, nullptr, false, 1.0f, 1, 1, M);
            scale_moe_routes_f32(d_pr_ref.ptr, d_id_ref.ptr, d_down_scale.ptr, M * K, stream);

            const bool ok = try_fast_moe_router_f32(
                d_x.ptr, d_w_bf16.ptr, DType::BF16, d_log_fast.ptr, d_id_fast.ptr, d_pr_fast.ptr,
                M, E, H, K, true, nullptr, false, 1.0f, d_down_scale.ptr, stream);
            require(ok, "try_fast_moe_router_f32 declined valid BF16 geometry");

            const auto id_ref = d_id_ref.download(static_cast<size_t>(M) * K, stream);
            const auto id_fast = d_id_fast.download(static_cast<size_t>(M) * K, stream);
            const auto pr_ref = d_pr_ref.download(static_cast<size_t>(M) * K, stream);
            const auto pr_fast = d_pr_fast.download(static_cast<size_t>(M) * K, stream);
            require(id_ref == id_fast, "Fast BF16 router top-k IDs mismatch");
            float max_diff = 0.0f;
            for (size_t i = 0; i < pr_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(pr_ref[i] - pr_fast[i]));
            require(max_diff < 1e-5f, "Fast BF16 router weights mismatch");
        }
        std::cout << "  [PASS] Fast BF16 router GEMV + warp top-k parity (M=1, M=8)\n";
    }

#ifdef FUSIONRT_NVFP4_SM120
    if (nvfp4_moe_tile_supported()) {
        constexpr int H = 2048, I = 512, E = 256, K = 8, RES = 16;
        constexpr size_t gu_rowb = (H / 64) * 36;
        constexpr size_t d_rowb = (I / 64) * 36;
        constexpr size_t gu_slot_bytes = static_cast<size_t>(2 * I) * gu_rowb;
        constexpr size_t d_slot_bytes = static_cast<size_t>(H) * d_rowb;

        std::mt19937 rng(123);
        std::vector<uint8_t> h_gu(static_cast<size_t>(RES) * gu_slot_bytes);
        std::vector<uint8_t> h_dn(static_cast<size_t>(RES) * d_slot_bytes);
        auto fill_nvfp4 = [&](std::vector<uint8_t>& buf) {
            for (size_t blk = 0; blk < buf.size(); blk += 36) {
                for (int s = 0; s < 4; ++s) {
                    buf[blk + s] = static_cast<uint8_t>(0x24 + (rng() % 20));
                }
                for (int j = 4; j < 36; ++j) buf[blk + j] = static_cast<uint8_t>(rng() & 0xffu);
            }
        };
        fill_nvfp4(h_gu);
        fill_nvfp4(h_dn);

        std::vector<int32_t> h_slot_map(E, -1);
        for (int s = 0; s < RES; ++s) h_slot_map[s * 13 % E] = s;

        std::vector<float> h_gscale(E, 1.0f), h_uscale(E, 1.0f);
        for (int e = 0; e < E; ++e) {
            h_gscale[e] = 0.08f + 0.0005f * static_cast<float>(e);
            h_uscale[e] = 0.09f + 0.0004f * static_cast<float>(e);
        }

        Buffer<uint8_t> d_gu(h_gu.size()), d_dn(h_dn.size());
        Buffer<int32_t> d_slot_map(E);
        Buffer<float> d_gscale(E), d_uscale(E);
        d_gu.upload(h_gu, stream);
        d_dn.upload(h_dn, stream);
        d_slot_map.upload(h_slot_map, stream);
        d_gscale.upload(h_gscale, stream);
        d_uscale.upload(h_uscale, stream);

        CudaArena arena;
        arena.init(16ULL << 20);

        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        for (int M : {1, 8}) {
            std::vector<float> h_x(static_cast<size_t>(M) * H);
            for (auto& v : h_x) v = xdist(rng);
            std::vector<int32_t> h_ids(static_cast<size_t>(M) * K);
            std::vector<float> h_w(static_cast<size_t>(M) * K);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    if (k < 6) h_ids[static_cast<size_t>(m) * K + k] = ((m + k) % 8) * 13 % E;
                    else h_ids[static_cast<size_t>(m) * K + k] = (k == 6) ? 1 : 2;
                    h_w[static_cast<size_t>(m) * K + k] = 1.0f / static_cast<float>(K);
                }
            }
            Buffer<float> d_x(h_x.size()), d_w(h_w.size());
            Buffer<int32_t> d_ids(h_ids.size());
            Buffer<float> d_out_ref(static_cast<size_t>(M) * H), d_out_tile(static_cast<size_t>(M) * H);
            Buffer<float> d_inter(static_cast<size_t>(M) * K * I);
            d_x.upload(h_x, stream);
            d_ids.upload(h_ids, stream);
            d_w.upload(h_w, stream);

            moe_indexed_swiglu_gemv(
                d_x.ptr, d_ids.ptr, d_gu.ptr, DType::NVFP4, nullptr, DType::NVFP4,
                d_dn.ptr, DType::NVFP4, d_w.ptr, d_out_ref.ptr, d_inter.ptr,
                H, I, K, RES, stream, 0, false, d_gscale.ptr, d_uscale.ptr, d_slot_map.ptr, M, nullptr);

            const bool ok = try_nvfp4_moe_tile_decode(
                d_x.ptr, d_ids.ptr, d_gu.ptr, DType::NVFP4, nullptr, DType::NVFP4,
                d_dn.ptr, DType::NVFP4, d_w.ptr, d_out_tile.ptr,
                H, I, K, E, RES, 0, false, d_gscale.ptr, d_uscale.ptr, d_slot_map.ptr, M, arena, stream);
            require(ok, "try_nvfp4_moe_tile_decode declined valid SM120 NVFP4 MoE geometry");

            const auto ref = d_out_ref.download(static_cast<size_t>(M) * H, stream);
            const auto got = d_out_tile.download(static_cast<size_t>(M) * H, stream);
            double dot = 0.0, aa = 0.0, rr = 0.0, err = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
                aa += static_cast<double>(got[i]) * static_cast<double>(got[i]);
                rr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                err += d * d;
            }
            const double rel_l2 = std::sqrt(err / std::max(rr, 1e-12));
            const double cos_sim = dot / std::sqrt(std::max(aa * rr, 1e-12));
            std::cout << "  [PASS] SM120 NVFP4 MoE tile M=" << M
                      << " rel_l2=" << rel_l2 << " cos=" << cos_sim << '\n';
            require(rel_l2 < 0.005 && cos_sim > 0.9999, "SM120 NVFP4 MoE tile parity mismatch");

            // Verify accumulate_out=true adds onto existing out without overwriting.
            std::vector<float> h_bias(static_cast<size_t>(M) * H, 0.25f);
            d_out_tile.upload(h_bias, stream);
            const bool acc_ok = try_nvfp4_moe_tile_decode(
                d_x.ptr, d_ids.ptr, d_gu.ptr, DType::NVFP4, nullptr, DType::NVFP4,
                d_dn.ptr, DType::NVFP4, d_w.ptr, d_out_tile.ptr,
                H, I, K, E, RES, 0, false, d_gscale.ptr, d_uscale.ptr, d_slot_map.ptr, M, arena, stream,
                /*accumulate_out=*/true);
            require(acc_ok, "try_nvfp4_moe_tile_decode(accumulate_out=true) declined");
            const auto got_acc = d_out_tile.download(static_cast<size_t>(M) * H, stream);
            double acc_err = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = static_cast<double>(got_acc[i]) - (0.25 + static_cast<double>(got[i]));
                acc_err += d * d;
            }
            require(std::sqrt(acc_err / std::max(rr, 1e-12)) < 1e-5,
                    "SM120 NVFP4 MoE tile accumulate_out=true mismatch");

            // Verify zero-copy PCIe NVFP4 MoE kernel matches exact reference via cudaHostAllocMapped.
            void *h_gu_pin = nullptr, *h_dn_pin = nullptr, *d_gu_map = nullptr, *d_dn_map = nullptr;
            check(cudaHostAlloc(&h_gu_pin, h_gu.size(), cudaHostAllocPortable | cudaHostAllocMapped));
            check(cudaHostAlloc(&h_dn_pin, h_dn.size(), cudaHostAllocPortable | cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(&d_gu_map, h_gu_pin, 0));
            check(cudaHostGetDevicePointer(&d_dn_map, h_dn_pin, 0));
            std::memcpy(h_gu_pin, h_gu.data(), h_gu.size());
            std::memcpy(h_dn_pin, h_dn.data(), h_dn.size());
            const size_t gu_unit = h_gu.size() / static_cast<size_t>(RES);
            const size_t dn_unit = h_dn.size() / static_cast<size_t>(RES);
            std::vector<const uint8_t*> h_gu_ptrs(E, nullptr), h_dn_ptrs(E, nullptr);
            for (int e = 0; e < E; ++e) {
                if (h_slot_map[e] >= 0) {
                    h_gu_ptrs[e] = static_cast<const uint8_t*>(d_gu_map) + static_cast<size_t>(h_slot_map[e]) * gu_unit;
                    h_dn_ptrs[e] = static_cast<const uint8_t*>(d_dn_map) + static_cast<size_t>(h_slot_map[e]) * dn_unit;
                }
            }
            Buffer<const uint8_t*> d_gu_ptrs(E), d_dn_ptrs(E);
            d_gu_ptrs.upload(h_gu_ptrs, stream);
            d_dn_ptrs.upload(h_dn_ptrs, stream);
            MoeZcPlan h_plan{};
            for (int r = 0; r < M * K; ++r) h_plan.is_zc[r] = 0;
            int n_grp = 0, pos = 0;
            for (int e = 0; e < E && n_grp < kMoeZcMaxExperts; ++e) {
                if (h_slot_map[e] < 0) continue;
                int start = pos;
                for (int r = 0; r < M * K; ++r) {
                    if (h_ids[r] == e) {
                        h_plan.dst[pos] = r;
                        h_plan.tok[pos] = r / K;
                        h_plan.is_zc[r] = 1;
                        ++pos;
                    }
                }
                if (pos > start) {
                    h_plan.group_expert[n_grp] = e;
                    h_plan.group_start[n_grp] = start;
                    ++n_grp;
                }
            }
            h_plan.group_start[n_grp] = pos;
            h_plan.n_groups = n_grp;
            Buffer<MoeZcPlan> d_plan(1);
            d_plan.upload(std::vector<MoeZcPlan>{h_plan}, stream);
            d_out_tile.upload(h_bias, stream);
            const size_t up_off = static_cast<size_t>(I) * static_cast<size_t>(H / 64) * 36;
            const bool zc_ok = launch_nvfp4_moe_zerocopy(
                d_x.ptr, d_w.ptr, d_gu_ptrs.ptr, nullptr, d_dn_ptrs.ptr, up_off, d_out_tile.ptr,
                H, I, K, M, false, d_gscale.ptr, d_uscale.ptr, d_plan.ptr, arena, stream, /*accumulate_out=*/true);
            require(zc_ok, "launch_nvfp4_moe_zerocopy declined");
            const auto got_zc = d_out_tile.download(static_cast<size_t>(M) * H, stream);
            check(cudaFreeHost(h_gu_pin));
            check(cudaFreeHost(h_dn_pin));
            double zc_err = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = static_cast<double>(got_zc[i]) - (0.25 + static_cast<double>(ref[i]));
                zc_err += d * d;
            }
            const double zc_rel = std::sqrt(zc_err / std::max(rr, 1e-12));
            std::cout << "  [PASS] SM120 NVFP4 MoE zero-copy M=" << M << " rel_l2=" << zc_rel << '\n';
            require(zc_rel < 0.005, "SM120 NVFP4 MoE zero-copy parity mismatch");
        }
        arena.release();
    }
#endif
}

void test_dflash2_gpu_kernels(cudaStream_t stream) {
    // 1. Ring-native Split-K BF16 attention parity (wrapped around cap, both causal & non-causal).
    for (int nkv : {4, 2}) {
        constexpr int B = 8, nq = 16, hd = 128, window = 64, cap = 128;
        constexpr int pos = 124;  // wraps across ring boundary [124..131] -> slots 124..127, 0..3
        constexpr int min_pos = 70;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<float> h_q(static_cast<size_t>(B) * nq * hd);
        std::vector<float> h_k_ring_f32(static_cast<size_t>(cap) * nkv * hd);
        std::vector<float> h_v_ring_f32(static_cast<size_t>(cap) * nkv * hd);
        for (auto& v : h_q) v = dist(rng);
        for (auto& v : h_k_ring_f32) v = dist(rng);
        for (auto& v : h_v_ring_f32) v = dist(rng);
        std::vector<uint16_t> h_k_ring_bf16(h_k_ring_f32.size()), h_v_ring_bf16(h_v_ring_f32.size());
        convert_f32_to_bf16(h_k_ring_f32.data(), h_k_ring_bf16.data(), static_cast<int64_t>(h_k_ring_f32.size()));
        convert_f32_to_bf16(h_v_ring_f32.data(), h_v_ring_bf16.data(), static_cast<int64_t>(h_v_ring_f32.size()));
        convert_bf16_to_f32(h_k_ring_bf16.data(), h_k_ring_f32.data(), static_cast<int64_t>(h_k_ring_f32.size()));
        convert_bf16_to_f32(h_v_ring_bf16.data(), h_v_ring_f32.data(), static_cast<int64_t>(h_v_ring_f32.size()));

        Buffer<float> d_q(h_q.size()), d_out(h_q.size());
        Buffer<uint16_t> d_kr(h_k_ring_bf16.size()), d_vr(h_v_ring_bf16.size());
        Buffer<float> d_part(dflash2_ring_attn_scratch_floats(B, nq, hd));
        Buffer<int32_t> d_meta(3);
        d_q.upload(h_q, stream);
        d_kr.upload(h_k_ring_bf16, stream);
        d_vr.upload(h_v_ring_bf16, stream);
        d_meta.upload(std::vector<int32_t>{0, pos, min_pos}, stream);

        for (bool causal : {false, true}) {
            dflash2_ring_attn_splitk_f32(d_q.ptr, d_kr.ptr, d_vr.ptr, d_out.ptr, d_part.ptr,
                                         B, nq, nkv, hd, cap, window, causal, scale, d_meta.ptr, stream);
            const auto got = d_out.download(h_q.size(), stream);
            const int lo = std::max(min_pos, std::max(0, pos - window));
            const int hi = pos + B;
            const int G = nq / nkv;
            double max_err = 0.0;
            for (int r = 0; r < B; ++r) {
                for (int qh = 0; qh < nq; ++qh) {
                    const int kvh = qh / G;
                    const float* qp = h_q.data() + (static_cast<size_t>(r) * nq + qh) * hd;
                    const int p_hi = causal ? (pos + r + 1) : hi;
                    std::vector<float> scores;
                    scores.reserve(static_cast<size_t>(p_hi - lo));
                    float mmax = -std::numeric_limits<float>::infinity();
                    for (int p = lo; p < p_hi; ++p) {
                        const float* kp = h_k_ring_f32.data() + (static_cast<size_t>(p % cap) * nkv + kvh) * hd;
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                        dot *= scale;
                        mmax = std::max(mmax, dot);
                        scores.push_back(dot);
                    }
                    float lsum = 0.0f;
                    for (auto& s : scores) { s = std::exp(s - mmax); lsum += s; }
                    for (int d = 0; d < hd; ++d) {
                        float acc = 0.0f;
                        for (int p = lo; p < p_hi; ++p) {
                            const float* vp = h_v_ring_f32.data() + (static_cast<size_t>(p % cap) * nkv + kvh) * hd;
                            acc += scores[static_cast<size_t>(p - lo)] * vp[d];
                        }
                        const float ref = acc / lsum;
                        const float actual = got[(static_cast<size_t>(r) * nq + qh) * hd + d];
                        max_err = std::max(max_err, static_cast<double>(std::fabs(ref - actual)));
                    }
                }
            }
            require(max_err < 1e-4, "dflash2_ring_attn_splitk_f32 parity mismatch");
        }
    }
    std::cout << "  [PASS] DFlash 2 ring-native Split-K attention parity (wrapped causal & non-causal)\n";

    // 2. Batched top-K with row_map + GPU greedy candidate path parity.
    {
        constexpr int limit = 7, vocab = 8192, top_k = 16, rank = 64, full_vocab = 20000;
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> h_logits(static_cast<size_t>(limit) * vocab);
        for (auto& v : h_logits) v = dist(rng);
        std::vector<int32_t> h_map(vocab);
        for (int i = 0; i < vocab; ++i) h_map[i] = i * 2 + 1;

        Buffer<float> d_logits(h_logits.size()), d_top_v(limit * top_k), d_part_v(limit * kDFlash2TopKParts * top_k);
        Buffer<int32_t> d_map(vocab), d_top_i(limit * top_k), d_part_i(limit * kDFlash2TopKParts * top_k);
        d_logits.upload(h_logits, stream);
        d_map.upload(h_map, stream);
        dflash2_topk_batch_f32(d_logits.ptr, limit, vocab, top_k, d_top_v.ptr, d_top_i.ptr,
                               d_part_v.ptr, d_part_i.ptr, stream, d_map.ptr);
        const auto got_v = d_top_v.download(limit * top_k, stream);
        const auto got_i = d_top_i.download(limit * top_k, stream);
        for (int r = 0; r < limit; ++r) {
            std::vector<std::pair<float, int32_t>> pairs(vocab);
            for (int c = 0; c < vocab; ++c) pairs[c] = {h_logits[static_cast<size_t>(r) * vocab + c], h_map[c]};
            std::partial_sort(pairs.begin(), pairs.begin() + top_k, pairs.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < top_k; ++k) {
                require(got_i[r * top_k + k] == pairs[k].second, "dflash2_topk_batch_f32 mapped ID mismatch");
                require(std::fabs(got_v[r * top_k + k] - pairs[k].first) < 1e-6f, "dflash2_topk_batch_f32 value mismatch");
            }
        }

        // Candidate path parity vs CPU exact formula.
        std::vector<float> h_proj(limit * rank), h_pred_f(full_vocab * rank), h_succ_f(full_vocab * rank);
        for (auto& v : h_proj) v = dist(rng) * 0.2f;
        for (auto& v : h_pred_f) v = dist(rng) * 0.2f;
        for (auto& v : h_succ_f) v = dist(rng) * 0.2f;
        std::vector<uint16_t> h_pred(h_pred_f.size()), h_succ(h_succ_f.size());
        convert_f32_to_bf16(h_pred_f.data(), h_pred.data(), static_cast<int64_t>(h_pred_f.size()));
        convert_f32_to_bf16(h_succ_f.data(), h_succ.data(), static_cast<int64_t>(h_succ_f.size()));
        convert_bf16_to_f32(h_pred.data(), h_pred_f.data(), static_cast<int64_t>(h_pred_f.size()));
        convert_bf16_to_f32(h_succ.data(), h_succ_f.data(), static_cast<int64_t>(h_succ_f.size()));

        const int32_t anchor = 17;
        Buffer<float> d_proj(h_proj.size());
        Buffer<uint16_t> d_pred(h_pred.size()), d_succ(h_succ.size());
        Buffer<int32_t> d_meta(3);
        Buffer<DFlash2Pick> d_picks(limit);
        d_proj.upload(h_proj, stream);
        d_pred.upload(h_pred, stream);
        d_succ.upload(h_succ, stream);
        d_meta.upload(std::vector<int32_t>{anchor, 0, 0}, stream);
        dflash2_candidate_path_greedy_f32(d_top_i.ptr, d_top_v.ptr, d_proj.ptr, d_pred.ptr, d_succ.ptr,
                                          d_meta.ptr, limit, top_k, rank, d_picks.ptr, stream);
        const auto gpu_path = d_picks.download(limit, stream);

        Buffer<uint16_t> cached_pred(vocab * rank), cached_succ(vocab * rank);
        Buffer<int32_t> column(full_vocab);
        DFlash2ShortlistCache cache{cached_pred.ptr, cached_succ.ptr, column.ptr};
        // Start with the anchor and one candidate in each other's column.
        // Restore both through separate dirty spans; IDs and confidence must
        // match direct lookups even when a stale reverse entry was replaced.
        const int a = (anchor - 1) / 2;
        const int b = (got_i[0] - 1) / 2;
        std::swap(h_map[a], h_map[b]);
        d_map.upload(h_map, stream);
        dflash2_refresh_shortlist(cache, d_map.ptr, 0, vocab, rank, d_pred.ptr, d_succ.ptr, stream);
        std::swap(h_map[a], h_map[b]);
        d_map.upload(h_map, stream);
        for (int col : {a, b})
            dflash2_refresh_shortlist(cache, d_map.ptr, col, 1, rank, d_pred.ptr, d_succ.ptr, stream);
        dflash2_candidate_path_greedy_f32(d_top_i.ptr, d_top_v.ptr, d_proj.ptr, d_pred.ptr, d_succ.ptr,
                                         d_meta.ptr, limit, top_k, rank, d_picks.ptr, stream, cache);
        const auto cached = d_picks.download(limit, stream);
        for (int p = 0; p < limit; ++p)
            require(cached[p].id == gpu_path[p].id && cached[p].confidence == gpu_path[p].confidence,
                    "DFlash 2 cached selector diverged from direct lookup");
        int32_t prev = anchor;
        for (int p = 0; p < limit; ++p) {
            int best = 0;
            float best_s = -std::numeric_limits<float>::infinity();
            std::vector<float> scores;
            for (int k = 0; k < top_k; ++k) {
                const int32_t cand = got_i[p * top_k + k];
                float dot = 0.0f;
                for (int i = 0; i < rank; ++i) {
                    dot += (h_pred_f[static_cast<size_t>(prev) * rank + i] * h_proj[p * rank + i]) *
                           h_succ_f[static_cast<size_t>(cand) * rank + i];
                }
                const float s = dot + got_v[p * top_k + k];
                scores.push_back(s);
                if (s > best_s) { best_s = s; best = k; }
            }
            const int32_t ref_id = got_i[p * top_k + best];
            require(gpu_path[p].id == ref_id, "dflash2_candidate_path_greedy_f32 token mismatch");
            double mass = 0.0;
            for (float score : scores) mass += std::exp(score - best_s);
            require(std::abs(gpu_path[p].confidence - 1.0 / mass) < 1e-5, "DFlash 2 shortlist posterior mismatch");
            prev = ref_id;
        }
        Buffer<int32_t> sample_meta(10);
        Buffer<float> probs(limit * top_k);
        for (int seed : {17, 29}) {
            sample_meta.upload(std::vector<int32_t>{anchor, 0, 0, std::bit_cast<int32_t>(0.7f),
                std::bit_cast<int32_t>(0.95f), top_k, seed, 0, std::bit_cast<int32_t>(1.f), 0}, stream);
            dflash2_candidate_path_f32(d_top_i.ptr, d_top_v.ptr, d_proj.ptr, d_pred.ptr, d_succ.ptr,
                                       sample_meta.ptr, limit, top_k, rank, d_picks.ptr, probs.ptr, stream);
            const auto sampled = d_picks.download(limit, stream);
            const auto q = probs.download(limit * top_k, stream);
            for (int p = 0; p < limit; ++p) {
                double mass = 0, total = 0;
                bool supported = false;
                for (int k = 0; k < top_k; ++k) {
                    const int idx = p * top_k + k;
                    mass += std::exp(got_v[idx] - got_v[p * top_k]);
                    total += q[idx];
                    supported |= got_i[idx] == sampled[p].id && q[idx] > 0;
                }
                require(std::abs(sampled[p].confidence - 1.0 / mass) < 1e-5,
                        "DFlash 2 width confidence must be independent of sampled predecessors");
                require(supported && std::abs(total - 1.0) < 1e-5, "Invalid sampled DFlash 2 proposal");
            }
        }
        std::cout << "  [PASS] DFlash 2 batched mapped top-K + greedy and stochastic candidate paths\n";
    }
}

}  // namespace

void run_nvfp4_ops_tests() {
    int device = 0;
    check(cudaGetDevice(&device));
    if (!nvfp4_device_supported(device)) {
        std::cout << "  [SKIP] NVFP4 requires sm_120+ and FP4-capable cuBLASLt\n";
        return;
    }
    const Stream stream;
    test_format(stream.value);
    test_small_linear(stream.value);
    test_output_tile_tail(stream.value);
    test_accuracy(stream.value);
    test_nvfp4_moe_tile_and_router(stream.value);
    test_dflash2_gpu_kernels(stream.value);
}


#endif
