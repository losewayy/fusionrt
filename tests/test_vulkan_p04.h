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
    const auto reserved = vk.weight_arena().used();
    const auto row = [&](const Tensor& tensor, int token) {
        const size_t stride = tensor.nbytes() / tensor.shape[0];
        const auto region = sessions.page_regions(token, 1, stride, true).front();
        return tensor.slice_dim0(region.dstOffset / stride, 1);
    };
    const std::array planes{sessions.dense(0).key, sessions.dense(0).value};
    const auto write = [&](int token, std::byte pattern) {
        for (const auto& plane : planes) {
            const auto view = row(plane, token);
            vk.write_buffer(view, std::vector<std::byte>(view.nbytes(), pattern));
        }
    };
    const auto check = [&](int token, std::byte pattern) {
        for (const auto& plane : planes) {
            const auto bytes = vk.download(row(plane, token));
            if (!std::ranges::all_of(bytes.storage, [&](uint8_t byte) { return std::byte(byte) == pattern; }))
                throw std::runtime_error("Vulkan KV fork changed a prefix or overwrote its parent");
        }
    };

    write(0, std::byte{0x12});
    write(page + 5, std::byte{0x35});
    write(page + 6, std::byte{0x53});
    if (sessions.begin_slot(vk, b, true) != page + 6)
        throw std::runtime_error("Vulkan fork missed the reusable prefix");
    sessions.prepare_pages(vk, page + 6, page + 7);
    check(0, std::byte{0x12});
    check(page + 5, std::byte{0x35});
    write(page + 6, std::byte{0x78});
    sessions.save_slot(vk, b);

    a.push_back(4);
    if (sessions.begin_slot(vk, a, true) != page + 7)
        throw std::runtime_error("Vulkan parent missed after a child write");
    check(page + 6, std::byte{0x53});
    sessions.save_slot(vk, std::span(a).first(a.size() - 1));

    sessions.begin_slot(vk, unrelated, true);
    sessions.prepare_pages(vk, 0, static_cast<int>(unrelated.size()));
    write(page + 6, std::byte{0x29});
    sessions.save_slot(vk, unrelated);
    unrelated.push_back(4);
    if (sessions.begin_slot(vk, unrelated, true) != page + 9 || vk.weight_arena().used() != reserved)
        throw std::runtime_error("Vulkan KV pressure prevented reuse within the original pool");
    check(page + 6, std::byte{0x29});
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
    const auto dense_pool = dense.vulkan_cache_info().memory;
    const auto paged_pool = paged.vulkan_cache_info().memory;
    const auto check_layout = [type](const FusionModel& model, const ModelMemory& expected) {
        const auto info = model.vulkan_cache_info();
        if (info.dtype != type || !expected.kv_bytes || info.memory.kv_bytes != expected.kv_bytes ||
            info.memory.kv_reserved_bytes != expected.kv_bytes || info.memory.kv_pages != expected.kv_pages)
            throw std::runtime_error(std::string(dtype_name(type)) + " Vulkan KV layout changed after loading");
    };
    // The next load may choose a different precision. A fresh turn or full reset
    // must keep existing models' page strides and their explicit KV format.
    vk.set_kv_dtype(type == DType::F16 ? DType::Q8_0 : DType::F16);
    dense.reset_kv_and_state_vulkan(vk);
    paged.reset_kv_and_state_vulkan(vk);
    std::vector<int32_t> a(page + 9);
    for (int i = 0; i < static_cast<int>(a.size()); ++i) a[i] = (i * 13 + 9) % cfg.vocab_size;
    auto b = a;
    b[page + 5] = (b[page + 5] + 1) % cfg.vocab_size;
    constexpr int generated = 5;
    const int batch = vk.prefill_batch();
    if (hybrid) vk.set_prefill_batch(page / 2);
    const auto cold_a = dense.generate_vulkan(vk, a, generated);
    check_layout(dense, dense_pool);
    const auto cold_b = dense.generate_vulkan(vk, b, generated);
    GenerationOptions reuse;
    reuse.reuse_prefix = true;
    if (hybrid) reuse.prefix_anchor_tokens = page / 2;
    paged.generate_vulkan(vk, a, 0, nullptr, false, 0, -1, reuse);
    check_layout(paged, paged_pool);
    const auto check = [&](const auto& prompt, const auto& cold, int expected_cached) {
        GenerationStats stats;
        int hook_cached = -1;
        reuse.on_prefill = [&](int in, int cached) { hook_cached = cached; return in == prompt.size(); };
        const auto out = paged.generate_vulkan(vk, prompt, generated, &stats, false, 0, -1, reuse);
        if (out != cold || hook_cached != expected_cached || stats.prefilled_tokens != prompt.size() - expected_cached)
            throw std::runtime_error(std::string(dtype_name(type)) + " Vulkan paged slot reuse/parity failed");
    };
    check(b, cold_b, hybrid ? page : page + 5);
    // Retrying B after generation must leave A in its own slot.
    check(b, cold_b, hybrid ? page : static_cast<int>(b.size()));
    check(a, cold_a, hybrid ? page : page + 8);
    if (!hybrid) {
        const int length = static_cast<int>(a.size());
        check(a, cold_a, length);
        // A saved greedy ID cannot serve a sampled request. Once unmasked
        // logits are saved, a different seed must sample that row afresh.
        reuse.sampling.temperature = .8f;
        reuse.sampling.top_k = 8;
        reuse.sampling.seed = 17;
        auto fresh = reuse;
        fresh.reuse_prefix = false;
        fresh.on_prefill = {};
        check(a, dense.generate_vulkan(vk, a, generated, nullptr, false, 0, -1, fresh), length - 1);
        fresh.sampling.seed = reuse.sampling.seed = 53;
        check(a, dense.generate_vulkan(vk, a, generated, nullptr, false, 0, -1, fresh), length);
        auto changed = a;
        changed.back() = (changed.back() + 1) % cfg.vocab_size;
        check(changed, dense.generate_vulkan(vk, changed, generated, nullptr, false, 0, -1, fresh), length - 1);
    }
    if (hybrid) {
        auto branch = a;
        auto& first = branch[reuse.prefix_anchor_tokens];
        first = (first + 1) % cfg.vocab_size;
        check(branch, dense.generate_vulkan(vk, branch, generated), reuse.prefix_anchor_tokens);
        check(a, cold_a, page);
        branch.front() = (branch.front() + 1) % cfg.vocab_size;
        check(branch, dense.generate_vulkan(vk, branch, generated), 0);
    }
    // A disconnect after decode has advanced must retain only the prompt
    // (or a recurrent checkpoint), never the abandoned answer's state.
    auto interrupted = a;
    interrupted.front() = (interrupted.front() + 2) % cfg.vocab_size;
    reuse.sampling = {};
    auto retry = dense.generate_vulkan(vk, interrupted, generated);
    std::atomic_bool cancel{false};
    auto abort = reuse;
    abort.on_prefill = {};
    abort.cancel = &cancel;
    int seen = 0;
    abort.on_token = [&](int32_t) {
        if (++seen == 3) cancel = true;
        return true;
    };
    const int retained = hybrid ? page : static_cast<int>(interrupted.size());
    for (int attempt = 0; attempt < 2; ++attempt) {
        GenerationStats stats;
        cancel = false;
        seen = 0;
        const auto partial = paged.generate_vulkan(vk, interrupted, generated, &stats, false, 0, -1, abort);
        if (!stats.cancelled || partial.size() != interrupted.size() + 3 ||
            stats.prefilled_tokens != static_cast<int>(interrupted.size()) - (attempt ? retained : 0) ||
            !std::equal(partial.begin(), partial.end(), retry.begin()))
            throw std::runtime_error("Vulkan cancelled retry lost the prompt or restored stale decode state");
        if (attempt) check(partial, dense.generate_vulkan(vk, partial, generated), retained);
    }
    check_layout(dense, dense_pool);
    check_layout(paged, paged_pool);
    vk.set_prefill_batch(batch);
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
