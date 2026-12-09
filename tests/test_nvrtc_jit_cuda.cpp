#include "cuda/jit/decode_jit.h"
#include "cuda/jit/nvrtc_jit_cache.h"
#include "fusionrt/cuda_backend.h"
#include "models/cuda_dispatch.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace fusionrt;
using namespace fusionrt::cuda_jit;

namespace {

void require(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t n) : n_(n) { FUSIONRT_CUDA_CHECK(cudaMalloc(&ptr_, n_ * sizeof(T))); }
    ~DeviceBuffer() { (void)cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const { return ptr_; }
    void put(const std::vector<T>& values) {
        require(values.size() == n_, "test upload size");
        FUSIONRT_CUDA_CHECK(cudaMemcpy(ptr_, values.data(), n_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(cudaStream_t stream) const {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<T> result(n_);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(result.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
private:
    T* ptr_ = nullptr;
    size_t n_;
};

void verify_cache(CudaContext& ctx, const std::filesystem::path& root) {
    require(hex(sha256("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "SHA-256 known vector");
    const int arch = ctx.info().sm_major * 10 + ctx.info().sm_minor;
    constexpr std::string_view code = R"(extern "C" __global__ void probe(int* out) { *out = 42; })";
    const Program program{"probe:1", code, "probe", "profile-a"};
    const auto stream = ctx.stream();
    Digest original{};
    {
        NvrtcJitCache cold(ctx.driver_context(), arch, root / "probe");
        original = cold.key(program);
        auto first = std::async(std::launch::async, [&] { return cold.prewarm(program, stream); });
        auto second = std::async(std::launch::async, [&] { return cold.prewarm(program, stream); });
        const auto fn = first.get();
        require(fn && second.get() == fn, "concurrent prewarm did not share a module");
        require(cold.stats().compiled == 1 && cold.stats().disk_cubin == 0, "expected cold CUBIN compilation");
        std::cout << "cold NVRTC compile_ms=" << cold.stats().compile_ms << '\n';
    }
    {
        NvrtcJitCache warm(ctx.driver_context(), arch, root / "probe");
        const auto fn = warm.prewarm(program, stream);
        require(fn && warm.stats().compiled == 0 && warm.stats().disk_cubin == 1, "expected new cache instance CUBIN hit");
        std::cout << "warm CUBIN load_ms=" << warm.stats().disk_cubin_ms << '\n';
        require(warm.prewarm(program, stream) == fn && warm.stats().disk_cubin == 1, "memory hit reloaded CUBIN");
        DeviceBuffer<int> output(1);
        auto* destination = output.data();
        CudaGraphExec graph;
        graph.capture(stream, [&] {
            require(!warm.prewarm(program, stream), "prewarm should refuse even memory hits inside capture");
            void* argv[]{&destination};
            FUSIONRT_CU_CHECK(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, stream, argv, nullptr));
        });
        for (int replay = 0; replay < 2; ++replay) {
            output.put({-1});
            graph.launch(stream);
            require(output.get(stream)[0] == 42, "prewarmed cache probe failed to replay");
        }
        const Program new_profile{"probe:1", code, "probe", "profile-b"};
        const Program new_source{"probe:1", R"(extern "C" __global__ void probe(int* out) { *out = 43; })", "probe", "profile-a"};
        const Program new_shape{"probe:2", code, "probe", "profile-a"};
        require(warm.key(new_profile) != original && warm.key(new_source) != original &&
                warm.key(new_shape) != original, "cache key invalidation");
        require(warm.prewarm(new_profile, stream) && warm.stats().compiled == 1, "changed profile unexpectedly hit disk");
        std::cout << "cache key invalidation: profile, source, shape\n";
    }
    {
        const auto file = root / "probe" / (hex(original) + ".cubin");
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << "interrupted artifact";
        out.close();
        NvrtcJitCache repaired(ctx.driver_context(), arch, root / "probe");
        require(repaired.prewarm(program, stream) && repaired.stats().compiled == 1, "truncated artifact not rebuilt");
        require(read_artifact(root / "probe", original, ImageKind::cubin).has_value(), "repaired cache unreadable");

        const auto special = root / "special";
        std::filesystem::create_directories(special);
        const auto entry = special / file.filename();
        std::filesystem::create_directory(entry);
        require(!read_artifact(special, original, ImageKind::cubin), "cache accepted a directory");
        std::filesystem::remove(entry);
        std::error_code symlink_error;
        std::filesystem::create_symlink(std::filesystem::absolute(file), entry, symlink_error);
        if (!symlink_error) {
            require(!read_artifact(special, original, ImageKind::cubin), "cache followed an artifact symlink");
            std::filesystem::remove(entry);
        }
#ifndef _WIN32
        require(!symlink_error, "could not create test symlink");
        require(mkfifo(entry.c_str(), 0600) == 0, "could not create test FIFO");
        require(!read_artifact(special, original, ImageKind::cubin), "cache accepted a FIFO");
#endif
    }
}

std::vector<unsigned char> weights(DecodeSpec spec) {
    const size_t bytes = row_nbytes(spec.dtype, 256);
    std::vector<unsigned char> result(static_cast<size_t>(spec.n) * (spec.k / 256) * bytes);
    std::mt19937 gen(42);
    for (size_t offset = 0; offset < result.size(); offset += bytes) {
        auto* block = result.data() + offset;
        for (size_t i = 0; i < bytes; ++i) block[i] = static_cast<unsigned char>(gen());
        const auto half_scale = [&](size_t i) {
            block[i] = static_cast<unsigned char>(gen());
            block[i + 1] = 0x1c;
        };
        switch (spec.dtype) {
        case DType::Q4_K: half_scale(0); half_scale(2); break;
        case DType::Q4_KA: half_scale(128); half_scale(130); break;
        case DType::Q6_K: half_scale(208); break;
        case DType::Q6_A: half_scale(208); break;
        case DType::Q4_A:
        case DType::Q8_A:
            for (size_t i = 0; i < 16; i += 2) half_scale(i);
            break;
        default: throw std::runtime_error("unsupported synthetic weight type");
        }
    }
    return result;
}

// Observe packed activations through ordinary logits. Each probe reads one
// lane and the affine correction of only one Q8 group.
void set_q8_probe_rows(std::vector<unsigned char>& weights, DecodeSpec spec) {
    const size_t stride = row_nbytes(spec.dtype, spec.k);
    const size_t block_bytes = dtype_type_size(spec.dtype);
    for (int group = 0; group < spec.k / 32; ++group) {
        auto* row = weights.data() + group * stride;
        std::fill_n(row, stride, 0);
        auto* dst = row + (group / 8) * block_bytes;
        const int sub = group % 8;
        BlockQ4_K block{};
        block.d = block.dmin = fp32_to_fp16(1.f);
        if (sub < 4) {
            block.scales[sub] = 1;
            block.scales[sub + 4] = 1;
        } else {
            block.scales[sub + 4] = 0x11;
        }
        const int lane = (group * 7) % 32;
        block.qs[(sub / 2) * 32 + lane] = static_cast<uint8_t>(2 << (4 * (sub % 2)));
        if (spec.dtype == DType::Q4_K) {
            std::memcpy(dst, &block, sizeof(block));
        } else {
            BlockQ4_KA repacked{};
            repack_q4_k_to_q4_ka(&block, &repacked, 256);
            std::memcpy(dst, &repacked, sizeof(repacked));
        }
    }
}

void verify_decode(CudaContext& ctx, DecodeSpec spec, bool measure = false) {
    const bool probe_groups = !measure && spec.op != DecodeOp::gemv &&
                              (spec.dtype == DType::Q4_K || spec.dtype == DType::Q4_KA);
    if (probe_groups) spec.n += spec.k / 32;
    const auto kernel = prewarm_decode(ctx, spec);
    require(kernel.function, "decode prewarm failed");
    auto host_weights = weights(spec);
    if (probe_groups) set_q8_probe_rows(host_weights, spec);
    DeviceBuffer<unsigned char> w(host_weights.size());
    w.put(host_weights);
    const auto stream = ctx.stream();
    const bool pair = spec.op == DecodeOp::pair;
    const bool residual = spec.op == DecodeOp::add_norm;
    const bool normed = spec.op == DecodeOp::norm || residual;
    const bool gated = spec.op == DecodeOp::swiglu || spec.op == DecodeOp::geglu;
    DeviceBuffer<float> x(spec.k * (gated ? 2 : 1)), norm(spec.k), res(spec.k);
    DeviceBuffer<float> ref_res(spec.k), actual_res(spec.k);
    DeviceBuffer<BlockQ8_1> ref_q8(spec.k / 32);
    DeviceBuffer<float> ref(spec.n), actual(spec.n);
    DeviceBuffer<float> ref_secondary(std::max(1, spec.secondary_n)), actual_secondary(std::max(1, spec.secondary_n));
    DeviceBuffer<unsigned char> second(pair ? row_nbytes(DType::Q8_A, spec.k) * spec.secondary_n : 1);
    if (pair) second.put(weights({DecodeOp::gemv, DType::Q8_A, spec.secondary_n, spec.k}));
    std::vector<float> input(spec.k * (gated ? 2 : 1)), norms(spec.k), res_data(spec.k);
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> random(-0.25f, 0.25f);
    for (auto& v : input) v = random(gen);
    for (auto& v : norms) v = 1.f + random(gen);
    for (auto& v : res_data) v = random(gen);
    // Include an all-zero activation group and signed zero cases without
    // making the rest of the dot product trivial.
    std::fill_n(input.begin(), 32, 0.f);
    std::fill_n(res_data.begin(), 32, -0.f);
    x.put(input);
    norm.put(norms);
    res.put(res_data);

    constexpr float eps = 1e-5f;
    const auto quantize = [&] {
        if (gated) {
            const auto gate = spec.op == DecodeOp::geglu ? cuda_ops::geglu_interleaved_q8_1 : cuda_ops::swiglu_interleaved_q8_1;
            gate(x.data(), ref_q8.data(), 1, spec.k, stream);
        } else {
            cuda_ops::quantize_x_q8_1(x.data(), residual ? res.data() : nullptr, normed ? norm.data() : nullptr,
                                     residual ? ref_res.data() : nullptr, ref_q8.data(), 1, spec.k, eps, stream);
        }
    };
    const auto gemv = decode_gemv(spec.dtype);
    require(gemv, "missing static reference");
    const auto reference = [&] {
        if (normed || gated) quantize();
        if (pair) {
            require(cuda_ops::project_q4_a_and_q8_a(ref_q8.data(), w.data(), second.data(), ref.data(),
                ref_secondary.data(), 1, spec.n, spec.secondary_n, spec.k, stream, ctx.preferred_gemv_geometry()),
                "static projections not fused");
        } else {
            gemv(ref_q8.data(), w.data(), ref.data(), spec.n, spec.k, stream, ctx.preferred_gemv_geometry());
        }
    };
    if (!gated && !normed) quantize();
    reference();
    const auto expected = ref.get(stream);
    const auto args = DecodeArguments{normed || gated ? static_cast<const void*>(x.data()) : ref_q8.data(),
        w.data(), actual.data(), residual ? res.data() : nullptr, normed ? norm.data() : nullptr,
        residual ? actual_res.data() : nullptr, eps, pair ? second.data() : nullptr,
        pair ? actual_secondary.data() : nullptr};
    const auto eager = [&] { FUSIONRT_CU_CHECK(launch_decode(kernel, stream, args)); };
    if (measure) {
        CudaGraphExec baseline, experiment;
        constexpr int repeats = 64;
        baseline.capture(stream, [&] { for (int i = 0; i < repeats; ++i) reference(); });
        experiment.capture(stream, [&] {
            for (int i = 0; i < repeats; ++i) FUSIONRT_CU_CHECK(launch_decode(kernel, stream, args));
        });
        const auto sample = [&](CudaGraphExec& graph) {
            graph.launch(stream);
            CudaTimingEvent start, stop;
            start.record(stream);
            for (int i = 0; i < 10; ++i) graph.launch(stream);
            stop.record(stream);
            stop.synchronize();
            return stop.elapsed_since(start) * 1000 / (10 * repeats);
        };
        const double a1 = sample(baseline), b1 = sample(experiment), b2 = sample(experiment), a2 = sample(baseline);
        std::cout << "shape ABBA op=" << static_cast<int>(spec.op) << " dtype=" << dtype_name(spec.dtype)
                  << " n=" << spec.n << " k=" << spec.k << " n2=" << spec.secondary_n
                  << " warps=" << kernel.spec.warps << " rows=" << kernel.spec.rows
                  << " static_us=" << (a1 + a2) / 2 << " jit_us=" << (b1 + b2) / 2
                  << " speedup=" << (a1 + a2) / (b1 + b2) << '\n';
        return;
    }
    eager();
    const auto result = actual.get(stream);
    const auto second_result = pair ? actual_secondary.get(stream) : std::vector<float>{};
    if (residual) require(ref_res.get(stream) == actual_res.get(stream), "residual writeback mismatch");
    if (probe_groups) {
        require(result.front() == 0.f, "Fused decode produced a nonzero logit for the zero activation group");
        require(std::equal(result.begin(), result.begin() + spec.k / 32, expected.begin()),
                "Fused decode changed an isolated Q8 group or its affine correction");
    }
    const auto compare = [&](const auto& a, const auto& b) {
        double inner = 0, aa = 0, bb = 0, max_abs = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i], y = b[i];
            require(std::isfinite(x) && std::isfinite(y), "non-finite GEMV output");
            inner += x * y;
            aa += x * x;
            bb += y * y;
            max_abs = std::max(max_abs, std::abs(x - y));
        }
        const double cosine = aa && bb ? inner / std::sqrt(aa * bb) : (aa == bb ? 1 : 0);
        std::cout << "decode op=" << static_cast<int>(spec.op) << " dtype=" << dtype_name(spec.dtype)
                  << " n=" << spec.n << " k=" << spec.k << " max_abs=" << max_abs << " cos=" << cosine << '\n';
        require(max_abs <= 1e-4 && cosine >= 0.999999, "static vs JIT GEMV parity");
    };
    compare(expected, result);
    if (pair) compare(ref_secondary.get(stream), second_result);
    for (auto& value : input) value += 0.125f;
    DeviceBuffer<float> other_input(input.size()), other_output(spec.n);
    DeviceBuffer<float> other_secondary(std::max(1, spec.secondary_n));
    DeviceBuffer<BlockQ8_1> other_q8(spec.k / 32);
    other_input.put(input);
    if (!gated && !normed)
        cuda_ops::quantize_x_q8_1(other_input.data(), nullptr, nullptr, nullptr, other_q8.data(), 1, spec.k, eps, stream);
    auto other_args = args;
    other_args.input = normed || gated ? static_cast<const void*>(other_input.data()) : other_q8.data();
    other_args.output = other_output.data();
    other_args.secondary_out = pair ? other_secondary.data() : nullptr;
    FUSIONRT_CU_CHECK(launch_decode(kernel, stream, other_args));
    const auto other_expected = other_output.get(stream);
    const auto other_secondary_expected = pair ? other_secondary.get(stream) : std::vector<float>{};
    require(result != other_expected, "replay test inputs produced identical logits");

    const auto before = ctx.nvrtc_jit_cache()->stats();
    CudaGraphExec graph;
    const std::vector<float> sentinel(spec.n, 12345.f);
    const std::vector<float> second_sentinel(std::max(1, spec.secondary_n), 12345.f);
    const auto replay = [&](const DecodeArguments& launch, DeviceBuffer<float>& output, DeviceBuffer<float>& untouched,
                            DeviceBuffer<float>& secondary, DeviceBuffer<float>& untouched_secondary,
                            const auto& wanted, const auto& wanted_secondary) {
        graph.capture(stream, [&] { FUSIONRT_CU_CHECK(launch_decode(kernel, stream, launch)); });
        for (int step = 0; step < 2; ++step) {
            output.put(sentinel);
            untouched.put(sentinel);
            if (pair) {
                secondary.put(second_sentinel);
                untouched_secondary.put(second_sentinel);
            }
            graph.launch(stream);
            require(output.get(stream) == wanted && untouched.get(stream) == sentinel,
                    "Graph replay used the wrong input or output");
            require(!pair || (secondary.get(stream) == wanted_secondary &&
                             untouched_secondary.get(stream) == second_sentinel), "wrong Graph secondary output");
        }
    };
    replay(args, actual, other_output, actual_secondary, other_secondary, result, second_result);
    replay(other_args, other_output, actual, other_secondary, actual_secondary, other_expected, other_secondary_expected);
    if (pair) {
        auto overlapping = args;
        overlapping.secondary_out = args.output;
        require(!try_decode_jit(ctx, &kernel, overlapping, nullptr), "JIT pair accepted overlapping outputs");
        auto bad = kernel;
        bad.grid = 0;
        bad.rejection = std::make_shared<DecodeRejection>();
        bad.rejection->generation = std::make_shared<std::atomic_uint64_t>(0);
        bool rejected = false;
        try {
            graph.capture(stream, [&] { (void)try_decode_jit(ctx, &bad, args, nullptr); });
        } catch (const JitCaptureRejected&) {
            rejected = true;
        }
        CUstreamCaptureStatus capture{};
        FUSIONRT_CU_CHECK(cuStreamIsCapturing(stream, &capture));
        require(rejected && capture == CU_STREAM_CAPTURE_STATUS_NONE && bad.rejection->generation->load() == 1,
                "rejected JIT launch left capture active or did not invalidate its candidate");
        require(!try_decode_jit(ctx, &bad, args, nullptr), "rejected candidate was not disabled");
        replay(args, actual, other_output, actual_secondary, other_secondary, result, second_result);
    }
    const auto after = ctx.nvrtc_jit_cache()->stats();
    require(before.compiled == after.compiled && before.disk_cubin == after.disk_cubin &&
            before.disk_ptx == after.disk_ptx && before.failed == after.failed, "cache touched during capture");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 4, "usage: fusionrt_nvrtc_jit_tests <log directory> [<profile> <shape list>]");
        const auto root = std::filesystem::absolute(argv[1]) /
            ("jit-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(root);
#ifdef _WIN32
        _wputenv_s(L"FUSIONRT_JIT_CACHE_DIR", root.c_str());
        _putenv_s("FUSIONRT_NVRTC_JIT", "1");
#else
        setenv("FUSIONRT_JIT_CACHE_DIR", root.c_str(), 1);
        setenv("FUSIONRT_NVRTC_JIT", "1", 1);
#endif
        CudaContext ctx(0, 0, 0);
        const auto device = ctx.activate();
        if (argc == 4) {
            ctx.set_device_profile(DeviceProfile::load(argv[2], ctx.device_identity()));
            std::ifstream shapes(argv[3]);
            require(shapes.good(), "shape list unavailable");
            int op, dtype, n, k, secondary, warps, rows;
            while (shapes >> op >> dtype >> n >> k >> secondary >> warps >> rows)
                verify_decode(ctx, {static_cast<DecodeOp>(op), static_cast<DType>(dtype), n, k, secondary, warps, rows}, true);
            require(shapes.eof(), "invalid shape list");
            return 0;
        }
        verify_cache(ctx, root);
        constexpr std::array all{DType::Q4_KA, DType::Q4_K, DType::Q6_A, DType::Q6_K, DType::Q4_A, DType::Q8_A};
        for (const auto type : all) {
            verify_decode(ctx, {DecodeOp::gemv, type, 37, 512});
            verify_decode(ctx, {DecodeOp::norm, type, 37, 1536});
            verify_decode(ctx, {DecodeOp::add_norm, type, 37, 1536});
            if (type != DType::Q4_A && type != DType::Q8_A) {
                verify_decode(ctx, {DecodeOp::swiglu, type, 37, 3072});
                verify_decode(ctx, {DecodeOp::geglu, type, 37, 6144});
            }
        }
        verify_decode(ctx, {DecodeOp::pair, DType::Q4_A, 73, 1536, 17});
        require(!supported({DecodeOp::norm, DType::Q4_K, 16385, 512}) &&
                !supported({DecodeOp::swiglu, DType::Q4_K, 37, 12544}), "large N or K fused gate failed");
        std::cout << "all JIT families: Graph replay equals eager\nALL TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "NVRTC JIT test failed: " << error.what() << '\n';
        return 1;
    }
}
