// Build the fusionrt_bench_cuda_iq target explicitly; not timed by CTest.
#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_kernels.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace fusionrt;

namespace {
struct Buffer {
    void* ptr = nullptr;
    explicit Buffer(size_t bytes) { FUSIONRT_CUDA_CHECK(cudaMalloc(&ptr, bytes)); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template<class F>
void measure(cudaStream_t stream, int matrices, int replays, double bytes, const char* label, F run) {
    for (int i = 0; i < matrices; ++i) run(i);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    CudaGraphExec graph;
    graph.capture(stream, [&] { for (int i = 0; i < matrices; ++i) run(i); });
    // Bring the GPU to an operating clock for each case, not just the first
    // case in the process. Each replay still rotates through all matrices.
    for (int i = 0; i < replays; ++i) graph.launch(stream);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t a, b;
    FUSIONRT_CUDA_CHECK(cudaEventCreate(&a));
    FUSIONRT_CUDA_CHECK(cudaEventCreate(&b));
    std::array<float, 3> samples;
    for (auto& sample : samples) {
        FUSIONRT_CUDA_CHECK(cudaEventRecord(a, stream));
        for (int i = 0; i < replays; ++i) graph.launch(stream);
        FUSIONRT_CUDA_CHECK(cudaEventRecord(b, stream));
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(b));
        FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&sample, a, b));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(samples.begin(), samples.end());
    const double ms = samples[1] / (matrices * replays);
    std::printf("  %-18s %8.3f us  %7.1f GB/s\n", label, ms * 1e3, bytes / (ms * 1e6));
}

void bench(DType type, bool only_prefill, bool only_single, const CostHardware& hw) {
    constexpr int K = 5120, M = 512;
    const bool head = type == DType::Q6_K;
    const int N = head ? 131072 : 17408;
    const size_t bytes = N * row_nbytes(type, K);
    const int matrices = head ? 2 : 8; // Rotate far more weight data than the RTX 5070 Ti Laptop's L2.
    const int rows = head || only_single ? 1 : M;
    Buffer w(matrices * bytes), x(rows * K * sizeof(float)), q(rows * row_nbytes(DType::Q8_1, K)),
           y(static_cast<size_t>(rows) * N * sizeof(float));
    std::vector<uint8_t> data(bytes);
    uint32_t seed = 514229;
    const size_t block = dtype_type_size(type);
    for (size_t i = 0; i < bytes; i += block) {
        for (size_t j = 0; j < block; ++j) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            data[i + j] = static_cast<uint8_t>(seed);
        }
        const size_t off = i + (head ? 208 : 0);
        data[off] = 0;
        data[off + 1] = 0x20;
        if (type == DType::Q4_K) { // Finite affine minimum scale, too.
            data[off + 2] = 0;
            data[off + 3] = 0x20;
        }
    }
    std::vector<float> vals(rows * K);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = (static_cast<int>(i * 19 % 31) - 15) * 0.0625f;
    cudaStream_t stream;
    FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int i = 0; i < matrices; ++i)
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(w.ptr) + i * bytes, data.data(), bytes, cudaMemcpyHostToDevice, stream));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(x.ptr, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    cuda_ops::quantize_x_q8_1(static_cast<float*>(x.ptr), nullptr, nullptr, nullptr, q.ptr, rows, K, 0.0f, stream);
    auto weight = [&](int i) { return static_cast<uint8_t*>(w.ptr) + i * bytes; };
    auto* out = static_cast<float*>(y.ptr);
    std::printf("%s, N=%d K=%d; %zu MiB across %d matrices\n", dtype_name(type), N, K, (bytes * matrices) >> 20, matrices);
    if (head) {
        measure(stream, matrices, 32, double(bytes), "Q6_K streamed", [&](int i) {
            cuda_ops::gemv_q6_k_q8_1(q.ptr, weight(i), out, N, K, stream, {4, 1});
        });
    } else {
        if (!only_prefill) {
            measure(stream, matrices, 48, double(bytes), "FP32", [&](int i) {
                cuda_ops::codec_gemv_f32(static_cast<float*>(x.ptr), weight(i), type, out, 1, N, K, stream);
            });
            auto decode = [&](int i) {
                if (!cuda_ops::packed_gemv_q8_1(q.ptr, weight(i), type, out, 1, N, K, stream, {8, 1}))
                    throw std::runtime_error("Packed GEMV not available");
            };
            measure(stream, matrices, 48, double(bytes), "DP4A", decode);
            measure(stream, matrices, 48, double(bytes), "pack + DP4A", [&](int i) {
                cuda_ops::quantize_x_q8_1(static_cast<float*>(x.ptr), nullptr, nullptr, nullptr, q.ptr, 1, K, 0.0f, stream);
                decode(i);
            });
            for (int vm : {2, 3, 4, 5, 8}) {
                char lbl[32];
                std::snprintf(lbl, sizeof(lbl), "DP4A M=%d", vm);
                measure(stream, matrices, 24, double(bytes), lbl, [&](int i) {
                    if (!cuda_ops::packed_gemv_q8_1(q.ptr, weight(i), type, out, vm, N, K, stream, {8, 1}))
                        throw std::runtime_error("Packed GEMV not available");
                });
                std::snprintf(lbl, sizeof(lbl), "MMQ M=%d", vm);
                measure(stream, matrices, 24, double(bytes), lbl, [&](int i) {
                    cuda_ops::codec_mmq_q8_1(q.ptr, weight(i), type, out, vm, N, K, stream, hw);
                });
            }
        }
        if (!only_single)
            measure(stream, matrices, 4, double(bytes), "MMQ M=512", [&](int i) {
                if (type == DType::Q4_K) cuda_ops::mmq_q4_k_q8_1(q.ptr, weight(i), out, M, N, K, stream, hw);
                else cuda_ops::codec_mmq_q8_1(q.ptr, weight(i), type, out, M, N, K, stream, hw);
            });
    }
    FUSIONRT_CUDA_CHECK(cudaStreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string_view mode = argc > 1 ? argv[1] : "";
        cudaDeviceProp device{};
        FUSIONRT_CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
        std::printf("%s, L2 %d KiB; CUDA event median of three batches; GB/s is weight bytes / elapsed time\n",
                device.name, device.l2CacheSize >> 10);
        CudaContext ctx(0, 0, 0);
        const auto& hw = ctx.cost_hardware();
        if (mode == "q6") bench(DType::Q6_K, false, false, hw);
        else {
            for (auto type : {DType::IQ2_S, DType::IQ3_S}) bench(type, mode == "prefill", mode == "decode", hw);
            if (mode == "prefill") bench(DType::Q4_K, true, false, hw);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
