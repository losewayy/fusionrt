#pragma once

#include "test_vulkan_v1.h"
#include "fusionrt/vulkan_dispatch.h"

#include <limits>
#include <unordered_map>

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
        const bool packed_ptq = type == DType::PTQ1_0 && vk.supports_packed_dot();
        const int k = block == 1 ? 135 : (packed_ptq ? 8 : 3) * block;
        const auto packed = native_weight_fixture(type, n, k);
        const auto weight = model_io::to_f32_host(packed);
        const auto values = codec_input(tokens, k);
        HostTensor input({tokens, k}, DType::F32);
        std::copy(values.begin(), values.end(), input.data<float>());
        const auto x = vk.upload(input, false), w = vk.upload(packed, false);
        std::unordered_map<uint64_t, Tensor> ptq_planes;
        if (packed_ptq) {
            const auto blocks = static_cast<uint32_t>(n * k / block);
            const auto encoded = arena.alloc_tensor({int64_t{blocks} / 8 * 68}, DType::I32);
            vk.dispatch_single({"matmul/repack_ptq_planes.spv", (blocks + 31u) / 32u, 1, 1,
                                {w, encoded}, &blocks, sizeof(blocks)}, false);
            ptq_planes.emplace(w.vk_offset, encoded);
        }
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
            if (m == 1 && type == DType::Q4_0 && ops.front().gx != n)
                throw std::runtime_error("The Q4_0 profile must select one output per workgroup");
            if (m == 1 && type == DType::Q4_K) {
                std::vector<VkBatchDispatch> untuned;
                vk.set_device_profile(original_profile);
                vk_ops::append_linear_dispatch(untuned, x, w, y, m, n, k, pushes, &vk);
                vk.set_device_profile(profile);
                if (ops.front().gx != untuned.front().gx ||
                    ops.front().specialization != untuned.front().specialization)
                    throw std::runtime_error("The Q4_0 profile must only tune Q4_0 decode");
            }
            if (m > 1 && type != DType::F32 &&
                (ops.size() != 1 || ops.front().gx != static_cast<uint32_t>((n + 3) / 4) || ops.front().gy != 1))
                throw std::runtime_error("Vulkan verification must share weight rows in one dispatch");
            vk.dispatch_batched(ops, false);
            const auto actual = vk.download(y);
            const auto expected = std::span(reference).first(m * n);
            require_vk_close(type, "Vulkan M=1..8 GEMV", {actual.data<float>(), expected.size()}, expected, 2e-5);
            if (packed_ptq) {
                VulkanDispatch::Batch batch{vk};
                const int words = m * k / vk_ops::dot_activation_block * vk_ops::dot_activation_words;
                batch.dot_input = arena.alloc_tensor({words}, DType::I32);
                VulkanDispatch::append_linear(batch, x, w, y, m, n, k);
                vk.dispatch_batched(batch.ops, false);
                const auto reduced = vk.download(y);
                require_vk_close(type, "Vulkan packed PTQ dot", {reduced.data<float>(), expected.size()}, expected, 1.5e-4);
                batch.ops.clear();
                batch.push.clear();
                batch.ptq_planes = &ptq_planes;
                VulkanDispatch::append_linear(batch, x, w, y, m, n, k);
                vk.dispatch_batched(batch.ops, false);
                const auto striped = vk.download(y);
                if (striped.storage != reduced.storage)
                    throw std::runtime_error("Vulkan PTQ weight repacking changed the packed dot result");
            }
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
            const bool compare_classic = m == 1 && type == DType::Q4_0;
            const auto reference = compare_classic ? vk.download(y) : HostTensor{};
            vk.dispatch_batched(verify[i], false);
            if (compare_classic) {
                const auto actual = vk.download(y);
                require_vk_close(type, "Vulkan Q4_0 decode dot", {actual.data<float>(), n},
                                 {reference.data<float>(), n}, 2e-5);
            }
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

void test_perf_c_dense_projection(VkContext& vk, DType type, int k) {
    constexpr int m = 17, n = 48;
    auto& arena = vk.scratch_arena();
    const auto mark = arena.mark();
    HostTensor input({m, k}, DType::F32);
    auto values = codec_input(m, k);
    if (type == DType::BF16) {
        for (auto& value : values) value = bf16_to_fp32(fp32_to_bf16(value));
    }
    std::copy(values.begin(), values.end(), input.data<float>());
    const auto packed = native_weight_fixture(type, n, k);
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
    require_vk_close(type, "Vulkan dense projection tails", {out.data<float>(), reference.size()}, reference, 2e-5);
    if (type == DType::BF16) {
        const auto fp32 = vk.upload(weight, false);
        auto row = y.slice_dim0(0, 1);
        vk_ops::linear_auto(vk, x, fp32, row, 1, n, k);
        const auto full = vk.download(row);
        vk_ops::linear_auto(vk, x, w, row, 1, n, k);
        const auto packed_result = vk.download(row);
        require_vk_close(type, "Vulkan packed BF16 decode", {packed_result.data<float>(), n},
                         {full.data<float>(), n}, 1e-7);
    }
    arena.reset(mark);
}

void test_perf_c_tensor_glu(VkContext& vk) {
    if (!vk.info().has_tensor_matmul || !vk.info().tensor_matmul_sms) return;
    constexpr int m = 128, k = 256;
    const int n = 64 * static_cast<int>(vk.info().tensor_matmul_sms);
    auto& arena = vk.scratch_arena();
    auto rewind = arena.scoped_rewind();
    HostTensor input({m, k}, DType::F32);
    const auto values = codec_input(m, k);
    std::copy(values.begin(), values.end(), input.data<float>());
    const auto x = vk.upload(input, false);
    auto linear = arena.alloc_tensor({m, 2 * n}, DType::F32);
    auto output = arena.alloc_tensor({m, n}, DType::F32);
    for (const auto type : {DType::Q4_0, DType::Q4_K}) {
        auto weight_scope = arena.scoped_rewind();
        const auto w = vk.upload(native_weight_fixture(type, 2 * n, k), false);
        if (!vk_ops::can_fuse_tensor_glu(vk, w, m, n, k))
            throw std::runtime_error("Vulkan fused GLU rejected a complete tensor tile");
        vk_ops::linear_auto(vk, x, w, linear, m, 2 * n, k);
        const auto base = vk.download(linear);
        for (const bool geglu : {false, true}) {
            std::vector<VkBatchDispatch> ops;
            std::vector<std::vector<uint8_t>> push;
            vk_ops::append_tensor_glu(ops, x, w, output, m, n, k, geglu, push, &vk);
            vk.dispatch_batched(ops, false);
            const auto* projections = base.data<float>();
            std::vector<float> reference(m * n);
            for (int row = 0; row < m; ++row) {
                for (int col = 0; col < n; ++col) {
                    const float gate = projections[row * 2 * n + col];
                    const float up = projections[row * 2 * n + n + col];
                    const float arg = 0.7978845608028654f * gate * (1.f + 0.044715f * gate * gate);
                    const float value = geglu ? (0.5f * gate) * (1.f + std::tanh(std::clamp(arg, -10.f, 10.f))) :
                                                gate / (1.f + std::exp(-gate));
                    reference[row * n + col] = value * up;
                }
            }
            const auto actual = vk.download(output);
            require_vk_close(type, "Vulkan fused tensor GLU", {actual.data<float>(), reference.size()}, reference, 2e-5);
        }
    }
}

void test_perf_c_tensor_overflow(VkContext& vk) {
    if (!vk.info().has_tensor_matmul || !vk.info().has_tensor_fp16_acc) return;
    constexpr int m = 128, n = 64, k = 256;
    constexpr float dot = 100.f * 7.f * k;
    auto& arena = vk.scratch_arena();
    auto rewind = arena.scoped_rewind();
    HostTensor input({m, k}, DType::F32), weights({2 * n, k}, DType::Q4_0);
    std::fill_n(input.data<float>(), m * k, 100.f);
    for (size_t offset = 0; offset < weights.storage.size(); offset += 18) {
        weights.storage[offset] = 0;
        weights.storage[offset + 1] = 0x3c; // Scale 1, with every quant equal to 7.
        std::fill_n(weights.storage.data() + offset + 2, 16, uint8_t{255});
    }
    const auto x = vk.upload(input, false), w = vk.upload(weights, false);
    auto projected = arena.alloc_tensor({m, 2 * n}, DType::F32);
    auto activated = arena.alloc_tensor({m, n}, DType::F32);
    vk_ops::linear_auto(vk, x, w, projected, m, 2 * n, k);
    std::vector<VkBatchDispatch> ops;
    std::vector<std::vector<uint8_t>> push;
    vk_ops::append_tensor_glu(ops, x, w, activated, m, n, k, false, push, &vk);
    vk.dispatch_batched(ops, false);
    const auto linear = vk.download(projected), fused = vk.download(activated);
    const auto* a = linear.data<float>();
    const auto* b = fused.data<float>();
    if (!std::all_of(a, a + m * 2 * n, [](float value) { return value == dot; }) ||
        !std::all_of(b, b + m * n, [](float value) { return value == dot * dot; }))
        throw std::runtime_error("Vulkan tensor matmul must preserve the FP32 output range");

    if (!vk.info().has_wide_tensor_matmul || !vk.info().has_wide_tensor_fp16_acc) return;
    constexpr int panel_rows = 256, panel_cols = 128;
    HostTensor panel_input({panel_rows, k}, DType::F16);
    std::fill_n(panel_input.data<uint16_t>(), panel_rows * k, fp32_to_fp16(100.f));
    const auto prepared = vk.upload(panel_input, false);
    auto panel_output = arena.alloc_tensor({panel_rows, panel_cols}, DType::F32);
    for (const auto type : {DType::Q4_K, DType::Q6_K}) {
        HostTensor panel_weights({panel_cols, k}, type);
        for (int i = 0; i < panel_cols; ++i) {
            if (type == DType::Q4_K) {
                auto& block = panel_weights.data<BlockQ4_K>()[i];
                block.d = fp32_to_fp16(1.f);
                block.dmin = 0;
                std::fill_n(block.scales, 4, uint8_t{1});
                std::fill_n(block.scales + 4, 4, uint8_t{0});
                std::fill_n(block.scales + 8, 4, uint8_t{1});
                std::fill_n(block.qs, 128, uint8_t{0x77});
            } else {
                auto& block = panel_weights.data<BlockQ6_K>()[i];
                block.d = fp32_to_fp16(1.f);
                std::fill_n(block.scales, 16, int8_t{1});
                std::fill_n(block.ql, 128, uint8_t{0x77});
                std::fill_n(block.qh, 64, uint8_t{0xaa});
            }
        }
        const auto panel_weight = vk.upload(panel_weights, false);
        ops.clear();
        push.clear();
        vk_ops::append_tensor_panel(ops, prepared, panel_weight, panel_output, panel_rows, panel_cols, k, push);
        vk.dispatch_batched(ops, false);
        const auto output = vk.download(panel_output);
        if (!std::all_of(output.data<float>(), output.data<float>() + panel_rows * panel_cols,
                         [](float value) { return value == dot; }))
            throw std::runtime_error("Vulkan packed tensor matmul must preserve the FP32 output range");
    }

    auto stream_scope = arena.scoped_rewind();
    constexpr int stream_k = 4096, stream_cols = 2 * panel_cols;
    constexpr int partial_elements = 3 * panel_rows * panel_cols;
    HostTensor stream_weights({stream_cols, stream_k}, DType::Q4_K);
    for (int i = 0; i < stream_cols * stream_k / k; ++i) {
        auto& block = stream_weights.data<BlockQ4_K>()[i];
        block.d = fp32_to_fp16(1.f);
        block.dmin = 0;
        std::fill_n(block.scales, 4, uint8_t{1});
        std::fill_n(block.scales + 8, 4, uint8_t{1});
        std::fill_n(block.qs, 128, uint8_t{0x77});
    }
    const auto stream_weight = vk.upload(stream_weights, false);
    HostTensor activations({panel_rows, stream_k}, DType::F16);
    std::fill_n(activations.data<uint16_t>(), panel_rows * stream_k, fp32_to_fp16(100.f));
    const auto stream_input = vk.upload(activations, false);
    const auto partial = arena.alloc_tensor({partial_elements}, DType::F32);
    const auto output = arena.alloc_tensor({panel_rows, stream_cols}, DType::F32);
    ops.clear();
    push.clear();
    vk_ops::append_tensor_panel_stream(ops, stream_input, stream_weight, output, partial, panel_rows, stream_cols, stream_k, push);
    vk.dispatch_batched(ops, false);
    const auto host = vk.download(output);
    const auto* values = host.data<float>();
    if (!std::all_of(values, values + panel_rows * stream_cols, [](float value) { return value == 100.f * 7.f * stream_k; }))
        throw std::runtime_error("Vulkan streamed tensor matmul must sum every split tile without FP16 overflow");
}

}  // namespace

inline void test_vulkan_perf_c() {
    for (const auto& device : VkContext::enumerate_devices()) {
        VkContext vk(device.device_index, 0, 48);
        test_perf_c_verify(vk);
        test_perf_c_vision(vk);
        test_perf_c_dense_projection(vk, DType::F16, 48);
        if (vk.info().has_bf16_tensor_matmul) test_perf_c_dense_projection(vk, DType::BF16, 64);
        test_perf_c_tensor_glu(vk);
        test_perf_c_tensor_overflow(vk);
        std::cout << "  [PASS] Vulkan M=1..8 verification and batched vision on " << device.name
                  << " (integer dot " << (vk.supports_int_dot() ? "available" : "unavailable") << ")\n";
        bench_perf_c_verify(vk);
    }
}

}  // namespace fusionrt::test
