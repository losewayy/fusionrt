#pragma once

#include "test_vulkan_v3.h"

namespace fusionrt::test {
namespace {

void test_vk_page_pool(VkContext& vk) {
    constexpr int page = VulkanSessionManager::page_tokens;
    VulkanSessionManager sessions;
    sessions.configure_slots(3);
    auto cfg = v3_config(false).dense;
    cfg.max_seq_len = page * 4 - 1;
    cfg.head_dim = 32;
    sessions.allocate_dense(vk, cfg, DType::K8V4);
    sessions.allocate_page_table(vk, cfg.max_seq_len, {});
    std::vector<int32_t> a(page + 7, 1), b = a, unrelated(page + 9, 3);
    b.back() = 2;
    sessions.begin_slot(vk, a, true);
    sessions.prepare_pages(vk, 0, static_cast<int>(a.size()));
    sessions.save_slot(vk, a);
    const auto table = [&] {
        const auto host = vk.download(sessions.page_table());
        return std::array<uint32_t, 2>{static_cast<uint32_t>(host.data<int32_t>()[0]),
                                      static_cast<uint32_t>(host.data<int32_t>()[1])};
    };
    const auto parent = table();
    auto key = sessions.dense(0).key;
    auto val = sessions.dense(0).value;
    // Check both physical formats independently: K is Q8_0 and V is Q4_0.
    auto fill = [&](const Tensor& t, std::byte pattern) {
        const auto view = t.slice_dim0(parent[1] * page, page);
        vk.write_buffer(view, std::vector<std::byte>(view.nbytes(), pattern));
    };
    fill(key, std::byte{0x35});
    fill(val, std::byte{0x53});
    if (sessions.begin_slot(vk, b, true) != page + 6 || sessions.page_refcount(parent[0]) != 2 ||
        sessions.page_refcount(parent[1]) != 2)
        throw std::runtime_error("Vulkan fork did not initially share both prefix pages");
    sessions.prepare_pages(vk, page + 6, page + 7);
    const auto child = table();
    if (child[0] != parent[0] || child[1] == parent[1] || sessions.page_refcount(parent[1]) != 1)
        throw std::runtime_error("Vulkan COW did not keep the full page shared and detach the partial page");
    for (const auto& t : {key, val}) {
        if (vk.download(t.slice_dim0(parent[1] * page, page)).storage !=
            vk.download(t.slice_dim0(child[1] * page, page)).storage)
            throw std::runtime_error("Vulkan COW did not preserve packed page data");
    }
    sessions.save_slot(vk, b);
    sessions.begin_slot(vk, unrelated, true);
    sessions.prepare_pages(vk, 0, static_cast<int>(unrelated.size()));
    sessions.save_slot(vk, unrelated);
    auto continuation = b;
    continuation.push_back(4);
    if (sessions.begin_slot(vk, continuation, true) != static_cast<int>(b.size()) ||
        sessions.page_refcount(parent[0]) != 1)
        throw std::runtime_error("Vulkan page pressure failed to evict the oldest inactive slot");
}

void test_vk_slot_model(VkContext& vk, DType type, bool hybrid) {
    constexpr int page = VulkanSessionManager::page_tokens;
    auto cfg = v3_config(hybrid);
    cfg.dense.max_seq_len = 4 * page - 5;
    cfg.dense.head_dim = 32;
    cfg.dense.hidden_size = cfg.gdn.hidden_size = 128;
    vk.set_kv_dtype(type);
    auto rewind = vk.weight_arena().scoped_rewind();
    FusionModel dense(cfg), paged(cfg);
    paged.set_num_slots(vk, 2);
    dense.init_synthetic_vulkan(vk, 813u);
    paged.init_synthetic_vulkan(vk, 813u);
    std::vector<int32_t> a(page + 9);
    for (int i = 0; i < static_cast<int>(a.size()); ++i) a[i] = (i * 13 + 9) % cfg.vocab_size;
    auto b = a;
    b[page + 5] = (b[page + 5] + 1) % cfg.vocab_size;
    constexpr int generated = 5;
    const auto cold_a = dense.generate_vulkan(vk, a, generated);
    const auto cold_b = dense.generate_vulkan(vk, b, generated);
    GenerationOptions reuse;
    reuse.reuse_prefix = true;
    paged.generate_vulkan(vk, a, 0, nullptr, false, 0, -1, reuse);
    const auto check = [&](const auto& prompt, const auto& cold, int expected_cached) {
        GenerationStats stats;
        int hook_cached = -1;
        reuse.on_prefill = [&](int in, int cached) { hook_cached = cached; return in == prompt.size(); };
        const auto out = paged.generate_vulkan(vk, prompt, generated, &stats, false, 0, -1, reuse);
        if (out != cold || hook_cached != expected_cached || stats.prefilled_tokens != prompt.size() - expected_cached)
            throw std::runtime_error(std::string(dtype_name(type)) + " Vulkan paged slot reuse/parity failed");
    };
    check(b, cold_b, hybrid ? page : page + 5);
    check(a, cold_a, hybrid ? page : page + 8);
    vk.set_kv_dtype(std::nullopt);
}

void test_vk_tiled_attention(VkContext& vk) {
    constexpr int page = VulkanSessionManager::page_tokens;
    constexpr int nq = 4, nk = 2, hd = 128, begin = page - 5, rows = 35, length = begin + rows;
    std::mt19937_64 rng(85);
    auto scope = vk.scratch_arena().scoped_rewind();
    auto& arena = vk.scratch_arena();
    const auto q = vk.upload(rand_f32({rows, nq, hd}, rng, .4f), false);
    HostTensor mapping({2}, DType::I32);
    mapping.data<int32_t>()[0] = 2;
    mapping.data<int32_t>()[1] = 0;
    const auto map = vk.upload(mapping, false);
    const auto cache = [&](DType format) {
        const auto original = model_io::quantize_host_matrix(rand_f32({length, nk, hd}, rng, .3f), format);
        HostTensor shuffled({page * 3, nk, hd}, format);
        const auto row_bytes = nk * row_nbytes(format, hd);
        for (int i = 0; i < length; ++i) {
            int target = mapping.data<int32_t>()[i / page] * page + i % page;
            std::memcpy(shuffled.storage.data() + target * row_bytes, original.bytes().data() + i * row_bytes, row_bytes);
        }
        return std::pair{vk.upload(original, false), vk.upload(shuffled, false)};
    };
    const auto out = arena.alloc_tensor({rows, nq, hd}, DType::F32);
    const auto size = static_cast<size_t>(out.numel());
    for (DType type : {DType::F16, DType::BF16, DType::F8_E4M3, DType::Q8_0, DType::K8V4, DType::K4V4, DType::F32}) {
        const auto rewind = arena.scoped_rewind();
        const auto [linear_k, paged_k] = cache(kv_key_dtype(type));
        const auto [linear_v, paged_v] = cache(kv_value_dtype(type));
        for (int window : {0, 13}) {
            for (int causal : {0, 1}) {
                const vk_ops::PushFaPrefill push{rows, nq, nk, hd, begin, length, static_cast<int>(type), window, causal, .12f};
                vk.dispatch_single({"sequence/flash_attention_prefill.spv", nq, rows, 1, {q, linear_k, linear_v, out}, &push, sizeof(push)});
                const auto reference = vk.download(out);
                const auto check = [&](std::string kernel, uint32_t tile, bool paged, double tol) {
                    if (tile > 1 && type != DType::F16) kernel += "_decoded";
                    if (paged) kernel += "_paged";
                    kernel += ".spv";
                    VkBatchDispatch dispatch{kernel, nq, (rows + tile - 1) / tile, 1,
                        {q, paged ? paged_k : linear_k, paged ? paged_v : linear_v, out}, &push, sizeof(push)};
                    if (paged) dispatch.buffers.push_back(map);
                    if (tile > 1) dispatch.specialization = vk_ops::fa_prefill_specialization(hd, type);
                    vk.dispatch_single(dispatch);
                    const auto actual = vk.download(out);
                    require_vk_close(type, kernel.c_str(), {actual.data<float>(), size}, {reference.data<float>(), size}, tol);
                };
                check("sequence/flash_attention_prefill", 1, true, 2e-5);
                for (bool paged : {false, true}) {
                    if (vk.info().can_require_subgroup32 && vk.info().has_subgroup_arithmetic)
                        check("sequence/flash_attention_prefill_f16", 4, paged, 2e-5);
                    if (vk.supports_coopmat() && vk.info().has_16bit_storage)
                        check("sequence/flash_attention_prefill_khr", 16, paged, 1e-3);
                    if (vk.info().has_tensor_matmul && vk_ops::fa_prefill_tensor_fits_shared(vk.info(), hd, type))
                        check("sequence/flash_attention_prefill_tensor", 32, paged, 1e-3);
                }
            }
        }
    }
}

void test_vulkan_p04() {
    VkContext vk(0, 32, 32);
    {
        auto rewind = vk.weight_arena().scoped_rewind();
        test_vk_page_pool(vk);
    }
    for (DType type : {DType::F32, DType::F16, DType::Q8_0, DType::K8V4, DType::BF16, DType::K4V4, DType::F8_E4M3})
        test_vk_slot_model(vk, type, false);
    test_vk_slot_model(vk, DType::BF16, true);
    test_vk_tiled_attention(vk);
    std::cout << "  [PASS] Vulkan paged KV COW/LRU, branch/resume, and tiled prefill parity for all KV types\n";
}

}  // namespace
}  // namespace fusionrt::test
