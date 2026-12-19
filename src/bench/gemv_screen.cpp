#include "cuda/jit/decode_jit.h"
#include "fusionrt/cuda_backend.h"
#include "models/cuda_dispatch.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

using namespace fusionrt;
using namespace fusionrt::cuda_jit;

namespace {
int positive(std::string_view text) {
    int n = 0;
    auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (err != std::errc{} || end != text.data() + text.size() || n <= 0)
        throw std::invalid_argument("Expected a positive integer");
    return n;
}

DType format(std::string_view name) {
    for (auto t : {DType::Q4_K, DType::Q4_KA, DType::Q6_K, DType::Q6_A, DType::Q4_A, DType::Q8_A})
        if (name == dtype_name(t)) return t;
    throw std::invalid_argument("Unsupported GEMV weight format");
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(size_t bytes) { FUSIONRT_CUDA_CHECK(cudaMalloc(&data, bytes)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { (void)cudaFree(data); }
    void load(const char* path, size_t bytes) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() != static_cast<std::streamoff>(bytes))
            throw std::invalid_argument(std::string("Unexpected file size: ") + path);
        file.seekg(0);
        std::vector<char> host(bytes);
        if (!file.read(host.data(), bytes)) throw std::runtime_error("Short input read");
        FUSIONRT_CUDA_CHECK(cudaMemcpy(data, host.data(), bytes, cudaMemcpyHostToDevice));
    }
};

double measure(CudaGraphExec& graph, cudaStream_t stream, int count) {
    CudaTimingEvent start, stop;
    start.record(stream);
    for (int i = 0; i < count; ++i) graph.launch(stream);
    stop.record(stream);
    stop.synchronize();
    return stop.elapsed_since(start) * 1000 / count;
}

bool exact(const std::vector<float>& a, const std::vector<float>& b) {
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 9 && argc != 10) {
        std::cerr << "usage: fusionrt_gemv_screen PROFILE TYPE N K W.bin X.f32 PASSES REPLAYS [--negative-control]\n";
        return 2;
    }
    const bool negative = argc == 10;
    if (negative && std::string_view(argv[9]) != "--negative-control") throw std::invalid_argument("Unknown flag");
    const int n = positive(argv[3]), k = positive(argv[4]);
    const int passes = positive(argv[7]), replays = positive(argv[8]);
    DecodeSpec spec{DecodeOp::gemv, format(argv[2]), n, k};
    const auto gemv = decode_gemv(spec.dtype);
    if (!gemv || !supported(spec)) throw std::invalid_argument("Unsupported GEMV shape");
    CudaContext ctx(0, 0, 0);
    const auto device = ctx.activate();
    ctx.set_device_profile(DeviceProfile::load(argv[1], ctx.device_identity()));
    const auto stream = ctx.stream();
    const size_t wbytes = static_cast<size_t>(n) * row_nbytes(spec.dtype, k);
    const size_t xbytes = sizeof(float) * k, ybytes = sizeof(float) * n;
    Buffer w(wbytes), x(xbytes), q(row_nbytes(DType::Q8_1, k)), a(ybytes), b(ybytes);
    w.load(argv[5], wbytes);
    x.load(argv[6], xbytes);
    cuda_ops::quantize_x_q8_1(static_cast<float*>(x.data), nullptr, nullptr, nullptr, q.data, 1, k, 0.f, stream);
    const auto geometry = ctx.preferred_gemv_geometry();
    CudaGraphExec baseline;
    baseline.capture(stream, [&] {
        gemv(q.data, w.data, static_cast<float*>(a.data), n, k, stream, geometry);
    });
    baseline.launch(stream);
    std::vector<float> expected(n), actual(n);
    auto read = [&](std::vector<float>& out, Buffer& src) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(out.data(), src.data, ybytes, cudaMemcpyDeviceToHost, stream));
        ctx.synchronize();
    };
    read(expected, a);
    if (!std::all_of(expected.begin(), expected.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Nonfinite baseline");
    std::cout << "type,n,k,kind,warps,rows,prepare_ms,exact,pass,a1_us,b1_us,b2_us,a2_us\n";
    int eligible = 0;
    for (bool jit : {false, true}) for (int warps : {4, 8}) for (int rows : {1, 2}) {
        spec.warps = warps;
        spec.rows = rows;
        const auto start = std::chrono::steady_clock::now();
        const auto kernel = jit ? prewarm_decode(ctx, spec) : DecodeKernel{};
        if (jit && !kernel.function) throw std::runtime_error("NVRTC prewarm failed");
        CudaGraphExec candidate;
        candidate.capture(stream, [&] {
            if (jit) {
                FUSIONRT_CU_CHECK(launch_decode(kernel, stream, {q.data, w.data, static_cast<float*>(b.data)}));
            } else {
                gemv(q.data, w.data, static_cast<float*>(b.data), n, k, stream, {warps, rows});
            }
        });
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(b.data, 0xff, ybytes, stream));
        candidate.launch(stream);
        read(actual, b);
        if (negative) reinterpret_cast<unsigned char*>(actual.data())[0] ^= 1;
        const auto prefix = [&] {
            std::cout << dtype_name(spec.dtype) << ',' << n << ',' << k << (jit ? ",jit," : ",static,")
                      << warps << ',' << rows << ',' << ms;
        };
        if (!exact(expected, actual)) {
            prefix();
            std::cout << ",0,,,,,\n";
            continue;
        }
        ++eligible;
        for (int pass = 0; pass < passes; ++pass) {
            const double a1 = measure(baseline, stream, replays);
            const double b1 = measure(candidate, stream, replays);
            const double b2 = measure(candidate, stream, replays);
            const double a2 = measure(baseline, stream, replays);
            prefix();
            std::cout << ",1," << pass << ',' << a1 << ',' << b1 << ',' << b2 << ',' << a2 << '\n';
        }
    }
    return eligible ? 0 : 3;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
