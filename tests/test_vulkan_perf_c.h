#pragma once

#include "test_vulkan_v1.h"

#include <limits>

namespace fusionrt::test {
namespace {

constexpr DType perf_c_formats[] = {
    DType::F32, DType::F16, DType::BF16, DType::Q4_0, DType::Q8_0, DType::Q4_1,
    DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q2_K,
#define FUSIONRT_PERF_C_TEST_TYPE(name, id, block, bytes) DType::name,
    FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_PERF_C_TEST_TYPE)
#undef FUSIONRT_PERF_C_TEST_TYPE
};

void test_perf_c_verify(VkContext& vk) {
    constexpr int tokens = 8, n = 19;
    const auto original_profile = vk.device_profile();
    auto profile = original_profile;
    profile.preferred_vk_gemv_rows = 1;
    vk.set_device_profile(profile);
    auto& arena = vk.scratch_arena();
    for (const auto type : perf_c_formats) {
        const auto mark = arena.mark();
        const int block = static_cast<int>(dtype_block_size(type));
        const int k = block == 1 ? 135 : 3 * block;
        const auto packed = native_weight_fixture(type, n, k);
        const auto weight = model_io::to_f32_host(packed);
        const auto values = codec_input(tokens, k);
        HostTensor input({tokens, k}, DType::F32);
        std::copy(values.begin(), values.end(), input.data<float>());
        const auto x = vk.upload(input, false), w = vk.upload(packed, false);
        std::vector<float> reference(tokens * n);
        for (int m = 0; m < tokens; ++m)
            for (int col = 0; col < n; ++col)
                reference[m * n + col] = static_cast<float>(codec_reference_dot(
                    weight.data<float>() + col * k, values.data() + m * k, k));
        for (int m = 1; m <= tokens; ++m) {
            auto y = arena.alloc_tensor({m, n}, DType::F32);
            std::vector<VkBatchDispatch> ops;
            std::vector<std::vector<uint8_t>> pushes;
            vk_ops::append_linear_dispatch(ops, x, w, y, m, n, k, pushes, &vk);
            if (m == 1 && (type == DType::Q4_0 || type == DType::Q4_K) &&
                ops.front().gx != static_cast<uint32_t>(type == DType::Q4_0 ? n : (n + 3) / 4))
                throw std::runtime_error("The Q4_0 profile must only tune Q4_0 decode");
            if (m > 1 && (ops.size() != 1 || ops.front().gx != static_cast<uint32_t>((n + 3) / 4) || ops.front().gy != 1))
                throw std::runtime_error("Vulkan verification must share weight rows in one dispatch");
            vk.dispatch_batched(ops, false);
            const auto actual = vk.download(y);
            const auto expected = std::span(reference).first(m * n);
            require_vk_close(type, "Vulkan M=1..8 GEMV", {actual.data<float>(), expected.size()}, expected, 2e-5);
        }
        arena.reset(mark);
    }
    vk.set_device_profile(original_profile);
}

void bench_perf_c_verify(VkContext& vk) {
    constexpr int n = 8192, k = 4096, rows = 4;
    auto& arena = vk.scratch_arena();
    for (const auto type : {DType::Q4_0, DType::Q8_0, DType::Q4_K, DType::Q6_K, DType::PTQ1_0}) {
        const auto mark = arena.mark();
        const auto w = vk.upload(native_weight_fixture(type, n, k), false);
        auto h = HostTensor({rows, k}, DType::F32);
        const auto values = codec_input(rows, k);
        std::copy(values.begin(), values.end(), h.data<float>());
        const auto x = vk.upload(h, false);
        auto y = arena.alloc_tensor({rows, n}, DType::F32);
        std::vector<std::vector<uint8_t>> pushes;
        std::array<std::vector<VkBatchDispatch>, 2> eager, verify;
        const std::array simple_pushes{vk_ops::PushGemm{1, n, k}, vk_ops::PushGemm{rows, n, k}};
        for (const int m : {1, rows}) {
            const auto i = m == 1 ? 0 : 1;
            vk_ops::append_linear_dispatch(verify[i], x, w, y, m, n, k, pushes, &vk);
            eager[i] = verify[i];
            eager[i].front().gx = n;
            eager[i].front().gy = m;
            eager[i].front().specialization.reset();
            if (type == DType::Q4_0 || type == DType::Q8_0) {
                const char* shader = type == DType::Q4_0 ? "gemv_q4_0.comp" : "gemv_q8_0.comp";
                eager[i].front() = {shader, n, 1, 1, {x, w, y}, &simple_pushes[i], sizeof(vk_ops::PushGemm), {}};
            }
            vk.dispatch_batched(eager[i], false);
            vk.dispatch_batched(verify[i], false);
        }
        const auto median = [&](const auto& ops) {
            std::array<double, 5> times{};
            for (auto& ms : times) {
                vk.flush_l2();
                ms = vk.dispatch_batched(ops, true);
            }
            std::sort(times.begin(), times.end());
            return times[2];
        };
        const auto before1 = median(eager[0]), before4 = median(eager[1]);
        const auto after1 = median(verify[0]), after4 = median(verify[1]);
        if (before1 > 0 && after1 > 0)
            std::cout << "  [BENCH] " << dtype_name(type) << " " << n << "x" << k
                      << " M=1 " << before1 << " -> " << after1 << " ms, M=4 "
                      << before4 << " -> " << after4 << " ms, M=4/M=1 "
                      << before4 / before1 << " -> " << after4 / after1 << '\n';
        arena.reset(mark);
    }
}

void test_perf_c_vision(VkContext& vk) {
    constexpr int m = 3, c = 64;
    constexpr float inf = std::numeric_limits<float>::infinity();
    HostTensor input({m, c}, DType::F32), scale({c}, DType::F32), bias({c}, DType::F32);
    auto* data = input.data<float>();
    const std::array edge{-inf, -2.f, -0.5f, 0.f, 0.5f, 2.f, inf, std::numeric_limits<float>::quiet_NaN()};
    for (int i = 0; i < m * c; ++i) data[i] = edge[(i + i / c) % edge.size()];
    for (int i = 0; i < c; ++i) {
        scale.data<float>()[i] = (i + 1) * 0.125f;
        bias.data<float>()[i] = (i % 5 - 2) * 0.25f;
    }
    auto& arena = vk.scratch_arena();
    const auto mark = arena.mark();
    const auto x = vk.upload(input, false), s = vk.upload(scale, false), b = vk.upload(bias, false);
    const auto y = arena.alloc_tensor({m, c}, DType::F32);
    const vk_ops::PushVision clip{.mode = 5, .M = m, .C = c, .eps = -0.75f, .theta = 1.25f};
    const vk_ops::PushVision standardize{.mode = 6, .M = m, .C = c};
    const vk_ops::PushVision clip_again{.mode = 5, .M = m, .C = c, .eps = -1.f, .theta = inf};
    constexpr auto shader = "epilogue/vision_ops.spv";
    const std::vector<VkBatchDispatch> ops{
        {shader, m, 1, 1, {x, x, x, y}, &clip, sizeof(clip), {}},
        {shader, m, 1, 1, {y, s, b, y}, &standardize, sizeof(standardize), {}},
        {shader, m, 1, 1, {y, y, y, y}, &clip_again, sizeof(clip_again), {}},
    };
    vk.dispatch_batched(ops, false);
    const auto batch = vk.download(y);
    vk.dispatch_unbatched(ops, false);
    const auto serial = vk.download(y);
    for (int i = 0; i < m * c; ++i) {
        const float clamped = std::fmin(clip.theta, std::fmax(clip.eps, data[i]));
        const float centered = (clamped - bias.data<float>()[i % c]) * scale.data<float>()[i % c];
        const float expected = std::fmax(clip_again.eps, centered);
        if (batch.data<float>()[i] != expected || serial.data<float>()[i] != expected)
            throw std::runtime_error("Vulkan vision clamp or standardization differs from the scalar reference");
    }
    arena.reset(mark);
}

void test_perf_c_f16_projection(VkContext& vk) {
    constexpr int m = 17, n = 48, k = 48;
    auto& arena = vk.scratch_arena();
    const auto mark = arena.mark();
    HostTensor input({m, k}, DType::F32);
    const auto values = codec_input(m, k);
    std::copy(values.begin(), values.end(), input.data<float>());
    const auto packed = native_weight_fixture(DType::F16, n, k);
    const auto weight = model_io::to_f32_host(packed);
    const auto x = vk.upload(input, false), w = vk.upload(packed, false);
    auto y = arena.alloc_tensor({m, n}, DType::F32);
    vk_ops::linear_auto(vk, x, w, y, m, n, k);
    const auto out = vk.download(y);
    std::vector<float> reference(m * n);
    for (int row = 0; row < m; ++row)
        for (int col = 0; col < n; ++col)
            reference[row * n + col] = static_cast<float>(codec_reference_dot(
                weight.data<float>() + col * k, values.data() + row * k, k));
    require_vk_close(DType::F16, "Vulkan vision projection", {out.data<float>(), reference.size()}, reference, 2e-5);
    arena.reset(mark);
}

}  // namespace

inline void test_vulkan_perf_c() {
    for (const auto& device : VkContext::enumerate_devices()) {
        VkContext vk(device.device_index, 0, 48);
        test_perf_c_verify(vk);
        test_perf_c_vision(vk);
        test_perf_c_f16_projection(vk);
        std::cout << "  [PASS] Vulkan M=1..8 verification and batched vision on " << device.name
                  << " (integer dot " << (vk.supports_int_dot() ? "available" : "unavailable") << ")\n";
        bench_perf_c_verify(vk);
    }
}

}  // namespace fusionrt::test
