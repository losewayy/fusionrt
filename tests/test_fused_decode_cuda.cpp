#include "fusionrt/models.h"
#include "fusionrt/cuda_kernels.h"
#include "cuda_executor.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>

namespace fusionrt {
struct CudaReviewTestAccess {
    static CudaExecutor& executor(FusionModel& model) { return *model.executor_; }
    static CudaSessionManager& sessions(FusionModel& model) { return *model.sessions_; }
};
}  // namespace fusionrt

namespace {
using namespace fusionrt;
using namespace fusionrt::cuda_ops;

void require(bool good, const std::string& message) {
    if (!good) throw std::runtime_error(message);
}

HostTensor input(int rows, int cols, int seed) {
    HostTensor result({rows, cols}, DType::F32);
    for (int j = 0; j < rows * cols; ++j)
        result.data<float>()[j] = 0.25f * std::sin(static_cast<float>(j + 13 * seed) * 0.031f);
    return result;
}

void test_paged_attention(CudaContext& ctx, DType dtype, int hd, int window) {
    constexpr int B = 3, nq = 4, nkv = 1, context = 4352;
    const std::array positions{3, kKvPageTokens, 4109};
    const std::array capacities{1, 4, 32};
    const int qs = nq * hd, stride = qs + 16;
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    CudaKvPool pool;
    std::array<CudaKvPool::Table, B> fused_pages, solo_pages;
    std::array<CudaKvView, B> fused, solo;
    std::array<CudaPagedDecodeRow, B> bindings;
    int max_splits = 1;
    for (int m = 0; m < B; ++m) {
        fused[m] = make_cuda_kv_view(arena, dtype, context, nkv, hd);
        solo[m] = make_cuda_kv_view(arena, dtype, context, nkv, hd);
        auto prefix = arena.scoped_rewind();
        auto keys = ctx.upload(input(positions[m], hd, m + 1), false);
        auto vals = ctx.upload(input(positions[m], hd, 3 * m + 7), false);
        // Fork an actual shared prefix; the pending token is written into each
        // row's private page. At the page boundary neither slot may write the previous page.
        pool.ensure(ctx, std::span(&solo[m], 1), solo_pages[m], 0, positions[m]);
        batched_qk_norm_rope_kv_append_f32(nullptr, keys.ptr<float>(), vals.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, positions[m], 0, nkv, hd, 0, 0, context,
            10000.f, 1e-6f, true, ctx.stream(), 0, hd, hd, nullptr, dtype, solo[m]);
        pool.fork(fused_pages[m], solo_pages[m], positions[m]);
        pool.ensure(ctx, std::span(&fused[m], 1), fused_pages[m], positions[m], positions[m] + 1);
        pool.ensure(ctx, std::span(&solo[m], 1), solo_pages[m], positions[m], positions[m] + 1);
        const int splits = gqa_paged_decode_row_splits(nq, nkv, hd, positions[m] + 1, capacities[m], fused[m], window);
        bindings[m] = {fused[m].pages, positions[m], positions[m] + 1, splits};
        max_splits = std::max(max_splits, splits);
        ctx.synchronize();
    }

    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    const auto query = input(B, stride, 27), keys = input(B, hd, 31), values = input(B, hd, 35);
    auto fq = ctx.upload(query, false), fk = ctx.upload(keys, false), fv = ctx.upload(values, false);
    auto sq = ctx.upload(query, false), sk = ctx.upload(keys, false), sv = ctx.upload(values, false);
    auto* device_bindings = static_cast<CudaPagedDecodeRow*>(arena.alloc(sizeof(bindings)));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device_bindings, bindings.data(), sizeof(bindings),
                                       cudaMemcpyHostToDevice, ctx.stream()));
    auto actual = arena.alloc_tensor({B, qs}, DType::F32);
    auto expected = arena.alloc_tensor({B, qs}, DType::F32);
    auto part = arena.alloc_tensor({B, nq, max_splits, hd}, DType::F32);
    auto ml = arena.alloc_tensor({B, nq, max_splits, 2}, DType::F32);
    batched_qk_norm_rope_kv_append_f32(fq.ptr<float>(), fk.ptr<float>(), fv.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, B, nq, nkv, hd, hd, 0, context, 10000.f, 1e-6f, true,
        ctx.stream(), stride, hd, hd, nullptr, dtype, fused.front(), false, nullptr, {}, device_bindings);
    gqa_splitk_decode_f32(fq.ptr<float>(), nullptr, nullptr, actual.ptr<float>(), part.ptr<float>(), ml.ptr<float>(),
        nq, nkv, hd, nullptr, positions.back() + 1, context, scale, max_splits, ctx.stream(), true, dtype,
        nullptr, nullptr, fused.front(), window, {device_bindings, B, stride});
    for (int m = 0; m < B; ++m) {
        auto* q = sq.ptr<float>() + m * stride;
        fused_qk_norm_rope_kv_append_f32(q, sk.ptr<float>() + m * hd, sv.ptr<float>() + m * hd,
            nullptr, nullptr, nullptr, nullptr, nq, nkv, hd, hd, nullptr, positions[m], context,
            10000.f, 1e-6f, true, ctx.stream(), nullptr, dtype, solo[m]);
        gqa_splitk_decode_f32(q, nullptr, nullptr, expected.ptr<float>() + m * qs, part.ptr<float>(), ml.ptr<float>(),
            nq, nkv, hd, nullptr, positions[m] + 1, context, scale, capacities[m], ctx.stream(), true, dtype,
            nullptr, nullptr, solo[m], window);
    }
    const auto a = ctx.download(actual), e = ctx.download(expected);
    for (int j = 0; j < B * qs; ++j) {
        const auto diff = a.data<float>()[j] - e.data<float>()[j];
        require(std::abs(diff) < 5e-5f, "Independent paged attention mismatch: " + std::string(dtype_name(dtype)) +
            " hd=" + std::to_string(hd) + " window=" + std::to_string(window) + " row=" + std::to_string(j / qs));
    }
}

// Compare only initialized bytes: F16 K and V have separate planes per page.
std::vector<uint8_t> download_live_kv(CudaContext& ctx, const CudaSessionManager& sessions, int tokens) {
    std::vector<uint8_t> result;
    for (const auto& view : sessions.kv()) {
        require(view.dtype == DType::F16 && view.pages, "Expected a paged F16 cache");
        for (int begin = 0; begin < tokens; begin += kKvPageTokens) {
            uint8_t* page = nullptr;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&page, view.pages + begin / kKvPageTokens, sizeof(page),
                                               cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            require(page != nullptr, "Missing live KV page");
            const size_t bytes = std::min(tokens - begin, kKvPageTokens) * (view.plane_bytes / kKvPageTokens);
            const auto offset = result.size();
            result.resize(offset + 2 * bytes);
            for (int plane = 0; plane < 2; ++plane) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(result.data() + offset + plane * bytes, page + plane * view.plane_bytes,
                                                   bytes, cudaMemcpyDeviceToHost, ctx.stream()));
            }
            ctx.synchronize();
        }
    }
    return result;
}

void test_executor(CudaContext& ctx, DType weights_dtype, int width) {
    HybridModelConfig cfg;
    cfg.num_layers = 2;
    cfg.vocab_size = 128;
    cfg.dense.hidden_size = 256;
    cfg.dense.intermediate_size = 512;
    cfg.dense.num_attention_heads = 4;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 64;
    cfg.dense.max_seq_len = 3 * kKvPageTokens;
    cfg.dense.weight_dtype = weights_dtype;
    ctx.set_kv_dtype(DType::F16);
    FusionModel model(cfg);
    model.set_num_slots(width);
    model.set_kv_vram_budget_bytes(width * 3 * cfg.num_layers * 2 * kKvPageTokens * 64 * sizeof(uint16_t));
    model.init_synthetic(ctx, 307);
    ctx.set_mmq_crossover_m(4);  // M=4 must not select prefill arithmetic.
    auto& executor = CudaReviewTestAccess::executor(model);
    auto& sessions = CudaReviewTestAccess::sessions(model);
    require(executor.can_decode_batch(), "Dense synthetic graph was not eligible");
    constexpr int steps = 5;
    const std::array lengths{kKvPageTokens, 2 * kKvPageTokens + 5, 37, kKvPageTokens - 2};
    std::vector<CudaExecutor::DecodeBatchRow> requests(width);
    std::vector<std::array<HostTensor, steps>> reference(width);
    std::vector<std::array<std::vector<uint8_t>, steps>> reference_kv(width);
    auto prepare = [&](int row) {
        const int len = lengths[row % lengths.size()];
        std::vector<int32_t> prompt(len);
        for (int i = 0; i < len; ++i) prompt[i] = (i * (3 + row) + 11 * row) % cfg.vocab_size;
        auto slot = sessions.try_lease(len + steps, {});
        require(slot.has_value(), "Could not acquire test lease");
        sessions.reset_kv_and_state(ctx);
        executor.execute_prefill_chunks(ctx, prompt.data(), len, 0, true, nullptr, nullptr, false);
        ctx.synchronize();
        return CudaExecutor::DecodeBatchRow{*slot, len, 17 + 7 * row};
    };
    auto decode = executor.begin_decode(true);
    for (int row = 0; row < width; ++row) {
        auto scalar = prepare(row);
        for (int step = 0; step < steps; ++step) {
            executor.decode(ctx, *decode, scalar.position, false, false, true, &scalar.token);
            reference[row][step] = ctx.download(executor.logits());
            reference_kv[row][step] = download_live_kv(ctx, sessions, ++scalar.position);
            ++scalar.token;  // Teacher force identical inputs even if logits differ.
        }
        sessions.release_lease(scalar.slot, false);
    }
    for (int row = 0; row < width; ++row) requests[row] = prepare(row);
    for (int step = 0; step < steps; ++step) {
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto actual = ctx.download(executor.decode_batch(ctx, requests));
        for (int row = 0; row < width; ++row) {
            const auto label = std::string(dtype_name(weights_dtype)) + " M=" + std::to_string(width) +
                " row=" + std::to_string(row) + " step=" + std::to_string(step);
            require(std::memcmp(actual.data<float>() + row * cfg.vocab_size, reference[row][step].data<float>(),
                                cfg.vocab_size * sizeof(float)) == 0, "Independent decode logits mismatch: " + label);
            sessions.select_slot(requests[row].slot);
            require(download_live_kv(ctx, sessions, ++requests[row].position) == reference_kv[row][step],
                    "Independent decode KV mismatch: " + label);
            ++requests[row].token;
        }
    }
    require(ctx.mmq_crossover_m() == 4, "Independent decode changed the prefill crossover");
    for (auto row : requests) sessions.release_lease(row.slot, false);
}
}  // namespace

int main() {
    try {
        CudaContext ctx(0, 64, 128);
        const auto device = ctx.activate();
        for (auto dtype : {DType::F16, DType::Q8_0, DType::K8V4, DType::BF16, DType::F8_E4M3, DType::K4V4, DType::F32}) {
            for (int hd : {64, 128, 256, 512}) {
                test_paged_attention(ctx, dtype, hd, 0);
                test_paged_attention(ctx, dtype, hd, 97);
            }
        }
        test_executor(ctx, DType::F32, 2);
        test_executor(ctx, DType::Q4_0, 4);
        for (int width = 2; width <= 8; ++width) test_executor(ctx, DType::Q4_A, width);
        test_executor(ctx, DType::Q8_A, 4);
        std::cout << "[PASS] Fused CUDA decode: scalar-identical logits and live F16 KV (M=2..8); "
                     "paged append/CoW and attention across seven KV types\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
