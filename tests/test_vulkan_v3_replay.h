#pragma once

#include "test_vulkan_v1.h"

namespace fusionrt::test {
namespace {

void test_vk_v3_batch(VkContext& vk) {
    const auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    auto& arena = vk.scratch_arena();
    constexpr int width = 320;
    auto input = vk.upload(make_ones_f32({width}), false);
    auto a = arena.alloc_tensor({width}, DType::F32);
    auto b = arena.alloc_tensor({width}, DType::F32);
    auto out = arena.alloc_tensor({width}, DType::F32);
    int count = width;
    const auto add = [&](const Tensor& x, const Tensor& y, const Tensor& z) {
        return VkBatchDispatch{"add_residual.comp", 1, 1, 1, {x, y, z}, &count, sizeof(count), {}};
    };
    const auto copy = [](const Tensor& x, const Tensor& y, VkDeviceSize offset = 0) {
        VkBatchDispatch op;
        op.buffers = {x, y};
        op.copies = {{offset, offset, 64}};
        return op;
    };
    const auto expect = [&](const Tensor& tensor, size_t index, float value) {
        check(vk.download(tensor).data<float>()[index] == value, "Vulkan replay produced stale data");
    };
    const auto run = [&](const std::vector<VkBatchDispatch>& ops) { vk.dispatch_batched(ops, false); };
    std::vector ops{add(input, input, a), add(input, input, b), copy(a, out), add(b, input, a), copy(a, out, 64)};
    run(ops);
    expect(out, 0, 2.f);
    expect(out, 16, 3.f);
    run(ops);
    check(vk.last_batch_replay_hit(), "Identical batch missed replay");
    expect(out, 16, 3.f);

    run({copy(input, out), copy(a, out)});
    expect(out, 0, 3.f);  // Last overlapping write wins.
    run({copy(input, out), copy(a, out, 64)});
    expect(out, 0, 1.f);
    expect(out, 16, 3.f);

    vk.zero_buffers(std::span(&b, 1));
    auto changed = add(input, input, b);
    count = 32;
    run({changed});
    expect(b, 16, 2.f);
    expect(b, 32, 0.f);
    count = width;
    run({changed});
    expect(b, 64, 2.f);
    expect(b, 300, 0.f);
    changed.gx = 2;
    run({changed});
    expect(b, 300, 2.f);

    auto copy_region = copy(a, out, 64);
    run({copy_region});
    vk.zero_buffers(std::span(&out, 1));
    copy_region.copies[0].dstOffset = 128;
    run({copy_region});
    expect(out, 16, 0.f);
    expect(out, 32, 3.f);

    count = 32;
    changed = add(input, input, out);
    run({changed});
    auto& binding = changed.buffers[0];
    binding.shape[0] = count;
    run({changed});
    check(!vk.last_batch_replay_hit(), "Descriptor range change reused a stale command");
    expect(out, 0, 2.f);
    binding.vk_offset = b.vk_offset;
    run({changed});
    expect(out, 0, 3.f);
    vk.set_replay_enabled(false);
    run({changed});
    expect(out, 0, 3.f);
    vk.set_replay_enabled(true);
    vk.invalidate_replay();
    run({changed});
    expect(out, 0, 3.f);

    ops.clear();
    for (int i = 0; i < 1100; ++i) ops.push_back(add(input, b, arena.alloc_tensor({32}, DType::F32)));
    run(ops);
    run(ops);
    check(vk.last_batch_replay_hit(), "Replay failed after growing the descriptor pool");
    expect(ops.front().buffers[2], 0, 3.f);
    expect(ops.back().buffers[2], 0, 3.f);
    ops.clear();

    for (const bool grow : {false, true}) {
        if (grow) {
            arena.reset();
            check(vk.try_reserve_scratch_memory(8 * 1024 * 1024), "Test scratch arena could not grow");
        } else {
            vk.reset_arenas();
        }
        input = vk.upload(make_ones_f32({32}), false);
        a = arena.alloc_tensor({32}, DType::F32);
        run({add(input, input, a)});
        check(!vk.last_batch_replay_hit(), "Arena change reused stale descriptors");
        expect(a, 0, 2.f);
    }

    HostTensor embeddings({2, 4}, DType::F32);
    std::fill_n(embeddings.data<float>(), 4, 1.f);
    std::fill_n(embeddings.data<float>() + 4, 4, 2.f);
    const auto weights = vk.upload(embeddings, false);
    const auto args = vk.update_decode_args(0, 0);
    auto row = arena.alloc_tensor({1, 4}, DType::F32);
    const vk_ops::PushEmbed shape{1, 4, int(DType::F32), -1};
    std::vector<VkBatchDispatch> embed{{"embed_lookup.comp", 1, 1, 1, {weights, args, row}, &shape, sizeof(shape)}};
    VkContext::ReadbackReplay readback{arena.used()};
    auto result = vk.dispatch_readback(embed, row, &readback);
    check(result[0] == 1.f && readback.available(), "Vulkan decode readback was not recorded");
    const auto bytes = std::as_writable_bytes(std::span(result));
    {
        auto frame = arena.scoped_rewind();
        (void)arena.alloc(16);
        check(!vk.replay_readback(readback, 1, 1, bytes), "Decode replay ignored the scratch arena boundary");
    }
    check(vk.replay_readback(readback, 1, 1, bytes) && result[0] == 2.f, "Decode replay used the previous token");
    expect(row, 0, 2.f);
    check(!vk.replay_readback(readback, 0, 2, bytes), "An intervening transfer retained decode replay");
}

void test_vk_v3_quant_gemv(VkContext& vk) {
    constexpr DType types[] = {
        DType::F32, DType::F16, DType::BF16, DType::Q4_0, DType::Q8_0, DType::Q4_1,
        DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q2_K,
#define VULKAN_V3_CODEC_TYPE(name, id, block, bytes) DType::name,
        FUSIONRT_WEIGHT_CODEC_FORMATS(VULKAN_V3_CODEC_TYPE)
#undef VULKAN_V3_CODEC_TYPE
    };
    constexpr int n = 17, rows = 8;
    auto& arena = vk.scratch_arena();
    for (const auto type : types) {
        const auto mark = arena.mark();
        const auto block = static_cast<int>(dtype_block_size(type));
        const int k = block == 1 ? 135 : 3 * block;
        const auto packed = native_weight_fixture(type, n, k);
        const auto decoded = model_io::to_f32_host(packed);
        const auto values = codec_input(rows, k);
        HostTensor x({rows, k}, DType::F32);
        std::copy(values.begin(), values.end(), x.data<float>());
        const auto w = vk.upload(packed, false), input = vk.upload(x, false);
        for (const int m : {1, rows}) {
            const auto out = arena.alloc_tensor({m, n}, DType::F32);
            const vk_ops::PushQuantMatmul pc{m, n, k, static_cast<int>(type)};
            const char* shader = is_weight_codec_dtype(type) ? "matmul/gemv_weight_codec.spv" : "matmul/gemv_quant_k.spv";
            vk.dispatch_single({shader, n, static_cast<uint32_t>(m), 1, {input, w, out}, &pc, sizeof(pc), {}});
            const auto actual = vk.download(out);
            std::vector<float> expected(m * n);
            for (int row = 0; row < m; ++row)
                for (int col = 0; col < n; ++col)
                    expected[row * n + col] = static_cast<float>(codec_reference_dot(
                        decoded.data<float>() + col * k, values.data() + row * k, k));
            require_vk_close(type, shader, {actual.data<float>(), expected.size()}, expected, 2e-5);
        }
        arena.reset(mark);
    }
}

}  // namespace

inline void test_vulkan_v3_replay() {
    for (const auto& device : VkContext::enumerate_devices()) {
        VkContext vk(device.device_index, 0, 4);
        test_vk_v3_batch(vk);
        test_vk_v3_quant_gemv(vk);
        std::cout << "  [PASS] Vulkan V3 replay, barriers, and 23 GEMV formats on " << device.name << '\n';
    }
}

}  // namespace fusionrt::test
