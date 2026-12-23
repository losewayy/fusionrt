#include "fusionrt/cuda_backend.h"
#include "fusionrt/models.h"
#include "fusionrt/cuda_kernels.h"
#include "cuda_executor.h"
#include "cuda_weights.h"
#include "../src/cuda/sequence/flash_attention.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>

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

// Build planes independently of the CUDA writer. Compare attention with a
// double-precision reference on their decoded values, not on pre-quantization inputs.
void test_attention_tile_parity(CudaContext& ctx, DType dtype, int hd, int nq) {
    constexpr int nkv = 2, start = 2 * kKvPageTokens - 5, rows = 26, len = start + rows;
    constexpr int capacity = len + 13, split_capacity = 32;
    const int stride = nq * hd + 7;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto cache = make_cuda_kv_view(arena, dtype, capacity, nkv, hd);
    CudaKvPool pool;
    CudaKvPool::Table table;
    pool.ensure(ctx, std::span(&cache, 1), table, 0, len);
    std::vector<uint8_t*> page_ptrs((len + kKvPageTokens - 1) / kKvPageTokens);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(page_ptrs.data(), cache.pages, page_ptrs.size() * sizeof(uint8_t*),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    std::array<Tensor, 2> planes;
    std::array<std::vector<float>, 2> decoded;
    for (int p = 0; p < 2; ++p) {
        const auto dt = p == 0 ? kv_key_dtype(dtype) : kv_value_dtype(dtype);
        const bool quantized = dt == DType::Q8_0 || dt == DType::Q4_0;
        const int payload = dt == DType::Q4_0 ? hd / 2 : dt == DType::F16 || dt == DType::BF16 ? 2 * hd : hd;
        const int scale_bytes = quantized ? hd / 16 : 0;
        const size_t plane_bytes = row_nbytes(dt, capacity * nkv * hd);
        HostTensor host({static_cast<int>(plane_bytes)}, DType::U8);
        auto* data = host.data<uint8_t>();
        decoded[p].resize(len * nkv * hd);
        for (int r = 0; r < len * nkv; ++r) {
            auto* row = data + r * payload;
            auto* scales = data + capacity * nkv * payload + r * scale_bytes;
            for (int d = 0; d < hd; ++d) {
                const unsigned z = static_cast<unsigned>(r * hd + d + p * 35023) * 2654435761u;
                float f;
                if (quantized) {
                    const auto half_scale = fp32_to_fp16((1 + (5 * r + 3 * (d / 32)) % 11) *
                                                        (dt == DType::Q4_0 ? .0107f : .0013f));
                    if (d % 32 == 0) std::memcpy(scales + 2 * (d / 32), &half_scale, 2);
                    if (dt == DType::Q4_0) {
                        const int q = (z >> 22) & 15;
                        auto& dest = row[d / 32 * 16 + d % 16];
                        if (d & 16) dest |= static_cast<uint8_t>(q << 4);
                        else dest = static_cast<uint8_t>(q);
                        f = (q - 8) * fp16_to_fp32(half_scale);
                    } else {
                        const int q = static_cast<int>(z >> 24) - 128;
                        row[d] = static_cast<uint8_t>(q);
                        f = q * fp16_to_fp32(half_scale);
                    }
                } else if (dt == DType::F8_E4M3) {
                    const int sign = z & 128, exp = 2 + (z >> 9) % 6, mant = (z >> 17) & 7;
                    row[d] = static_cast<uint8_t>(sign | (exp << 3) | mant);
                    f = std::ldexp((1.f + mant / 8.f) * (sign ? -1.f : 1.f), exp - 7);
                } else {
                    const float input = std::sin((z >> 16) * .017f) * .83f;
                    const uint16_t bits = dt == DType::F16 ? fp32_to_fp16(input)
                        : static_cast<uint16_t>(std::bit_cast<uint32_t>(input) >> 16);
                    std::memcpy(row + 2 * d, &bits, 2);
                    f = dt == DType::F16 ? fp16_to_fp32(bits) : bf16_to_fp32(bits);
                }
                decoded[p][r * hd + d] = f;
            }
        }
        planes[p] = ctx.upload(host, false);
        const int page_rows = kKvPageTokens * nkv;
        for (int page_id = 0; page_id < static_cast<int>(page_ptrs.size()); ++page_id) {
            std::vector<uint8_t> page(page_rows * (payload + scale_bytes));
            const int first = page_id * kKvPageTokens;
            for (int t = 0; t < std::min(len - first, kKvPageTokens); ++t) {
                for (int h = 0; h < nkv; ++h) {
                    const int src = (first + t) * nkv + h;
                    const int dst = quantized ? h * kKvPageTokens + t : t * nkv + h;
                    std::memcpy(page.data() + dst * payload, data + src * payload, payload);
                    if (quantized)
                        std::memcpy(page.data() + page_rows * payload + dst * scale_bytes,
                                    data + capacity * nkv * payload + src * scale_bytes, scale_bytes);
                }
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(page_ptrs[page_id] + (p ? cache.plane_bytes : 0),
                page.data(), page.size(), cudaMemcpyHostToDevice, ctx.stream()));
            ctx.synchronize();
        }
    }

    const auto host_q = input(rows, stride, 51);
    const auto q = ctx.upload(host_q, false);
    auto out = arena.alloc_tensor({rows, nq, hd}, DType::F32);
    auto part = arena.alloc_tensor({nq, split_capacity, hd}, DType::F32);
    auto stats = arena.alloc_tensor({nq, split_capacity, 2}, DType::F32);
    constexpr int query_row = rows - 7, live = start + query_row + 1;
    HostTensor host_len({1}, DType::I32);
    host_len.data<int>()[0] = live;
    const auto dev_len = ctx.upload(host_len, false);
    auto check = [&](const HostTensor& actual, int n, int begin, int window, bool causal, float atol,
                     const std::string& path) {
        std::vector<double> sum(hd);
        std::vector<double> logits(len);
        for (int m = 0; m < n; ++m) for (int h = 0; h < nq; ++h) {
            const int kh = h / (nq / nkv), end = causal ? start + begin + m + 1 : len;
            const int first = window ? std::max(0, end - window) : 0;
            const auto* qr = host_q.data<float>() + (begin + m) * stride + h * hd;
            double peak = -INFINITY, mass = 0.0;
            for (int t = first; t < end; ++t) {
                const auto* kr = decoded[0].data() + (t * nkv + kh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += double(qr[d]) * kr[d];
                logits[t] = dot * scale;
                peak = std::max(peak, logits[t]);
            }
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int t = first; t < end; ++t) {
                const auto* vr = decoded[1].data() + (t * nkv + kh) * hd;
                const double weight = std::exp(logits[t] - peak);
                mass += weight;
                for (int d = 0; d < hd; ++d) sum[d] += weight * vr[d];
            }
            const auto* r = actual.data<float>() + (m * nq + h) * hd;
            for (int d = 0; d < hd; ++d) {
                const auto expected = sum[d] / mass;
                if (!(std::abs(r[d] - expected) <= atol + std::abs(expected) * 0.001))
                    throw std::runtime_error(path + " " + dtype_name(dtype) + " HD" + std::to_string(hd) +
                       " row=" + std::to_string(m) + " head=" + std::to_string(h) +
                       " channel=" + std::to_string(d) + " got=" + std::to_string(r[d]) +
                       " expected=" + std::to_string(expected));
            }
        }
    };
    for (bool paged : {false, true}) {
        const CudaKvView view = paged ? cache : CudaKvView{.dtype = dtype};
        const auto* k = paged ? nullptr : planes[0].ptr();
        const auto* v = paged ? nullptr : planes[1].ptr();
        const std::string layout = paged ? "paged" : "contiguous";
        for (int mode : {0, 1, 2}) {
            const int window = mode == 1 ? 37 : 0;
            const bool causal = mode != 2;
            gqa_prefill_online_f32(q.ptr<float>(), stride, view, out.ptr<float>(), rows, nq, nkv, hd,
                start, scale, ctx.stream(), window, nullptr, k, v, capacity, causal);
            check(ctx.download(out), rows, 0, window, causal, 2e-4f, layout + " prefill");
        }
        for (int window : {0, 37}) for (int splits : {1, split_capacity}) {
            const auto launch = gqa_splitk_decode_f32(q.ptr<float>() + query_row * stride, k, v, out.ptr<float>(),
                splits > 1 ? part.ptr<float>() : nullptr, splits > 1 ? stats.ptr<float>() : nullptr,
                nq, nkv, hd, dev_len.ptr<int>(), len, capacity, scale, splits, ctx.stream(), true,
                dtype, nullptr, nullptr, view, window);
            require(launch.grouped && launch.splits == splits && launch.keys_per_tile > 1,
                layout + " did not launch the tiled decode path");
            check(ctx.download(out), 1, query_row, window, true, 2e-6f, layout + " decode");
        }
    }
}

HybridModelConfig decode_config(DType weights_dtype) {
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
    return cfg;
}

// The model exposes sampled IDs, not teacher-forced batch logits.
struct DecodeFixture {
    HybridModelConfig cfg;
    CudaModelWeights weights{cfg};
    CudaSessionManager sessions{weights, [this] { executor.invalidate_graph(); }};
    CudaExecutor executor{weights, sessions};

    DecodeFixture(CudaContext& ctx, DType dtype, int slots) : cfg(decode_config(dtype)) {
        sessions.set_num_slots(slots);
        weights.init_synthetic(ctx, 307, {
            [&] { sessions.release_cuda_sessions(); },
            [&](DType kv, CudaPlacementCommitment budget) { sessions.configure_placement(kv, budget); },
            [&](CudaArena& arena, int hidden, int vocab, int context) {
                executor.allocate_workspace(arena, hidden, vocab, context);
            },
            [&](DType kv, size_t slabs) { sessions.start_sessions(kv, slabs); },
            {}
        });
    }
};

void test_decode_logits(CudaContext& ctx, DType dtype) {
    auto rewind = ctx.weight_arena().scoped_rewind();
    constexpr std::array lengths{kKvPageTokens, 2 * kKvPageTokens + 5, 37, kKvPageTokens - 2};
    DecodeFixture fixture(ctx, dtype, static_cast<int>(lengths.size()));
    auto& [cfg, weights, sessions, executor] = fixture;
    std::array<CudaExecutor::DecodeBatchRow, lengths.size()> requests;
    std::array<HostTensor, lengths.size()> reference;
    const auto prepare = [&](int row) {
        const int len = lengths[row];
        std::vector<int32_t> prompt(len);
        for (int i = 0; i < len; ++i) prompt[i] = (i * (3 + row) + 11 * row) % cfg.vocab_size;
        const auto slot = sessions.try_lease(len + 1, {});
        require(slot.has_value(), "Could not acquire test lease");
        sessions.reset_kv_and_state(ctx);
        executor.execute_prefill_chunks(ctx, prompt.data(), len, 0, true, nullptr, nullptr, false);
        return CudaExecutor::DecodeBatchRow{*slot, len, 17 + 7 * row};
    };
    auto decode = executor.begin_decode(true);
    for (int row = 0; row < lengths.size(); ++row) {
        const auto scalar = prepare(row);
        executor.decode(ctx, *decode, scalar.position, false, false, true, &scalar.token);
        reference[row] = ctx.download(executor.logits());
        sessions.release_lease(scalar.slot, false);
    }
    for (int row = 0; row < lengths.size(); ++row) requests[row] = prepare(row);
    const auto actual = ctx.download(executor.decode_batch(ctx, requests));
    for (int row = 0; row < lengths.size(); ++row) {
        require(std::memcmp(actual.data<float>() + row * cfg.vocab_size, reference[row].data<float>(),
                            reference[row].bytes().size()) == 0,
                "Batch logits differ from scalar for " + std::string(dtype_name(dtype)) + ", row " + std::to_string(row));
        sessions.release_lease(requests[row].slot, false);
    }
}

void test_prompt_retries(CudaContext& ctx) {
    auto rewind = ctx.weight_arena().scoped_rewind();
    FusionModel model(decode_config(DType::Q4_A));
    model.set_num_slots(2);
    model.init_synthetic(ctx, 307);
    const auto run = [&](int32_t id) {
        const std::vector<int32_t> prompt{11, 12, id, 14, 15};
        GenerationStats stats;
        GenerationOptions options;
        options.reuse_prefix = true;
        options.on_token = [](int32_t) { return true; };
        auto turn = model.serve_cuda_steps(ctx, prompt, 3, false, stats, options);
        for (auto progress = turn(); progress != GenerationProgress::done; progress = turn())
            require(progress == GenerationProgress::more, "Unexpected wait for an idle slot");
        return stats.prefilled_tokens;
    };
    run(1);
    run(2);
    // Both slots include generated tokens. Retrying the newer prompt must not
    // evict the older one to make a second copy of the same prompt.
    require(run(2) == 0 && run(1) == 0, "Retry evicted an unrelated cached prompt");
}

void test_served_batch(CudaContext& ctx, DType dtype, int width, bool mixed = false) {
    auto rewind = ctx.weight_arena().scoped_rewind();
    const auto cfg = decode_config(dtype);
    FusionModel model(cfg);
    model.set_num_slots(width);
    model.set_kv_vram_budget_bytes(width * 3 * cfg.num_layers * 2 * kKvPageTokens * 64 * sizeof(uint16_t));
    model.init_synthetic(ctx, 307);
    require(model.can_serve_cuda_decode_batch(), "Dense model must support fused serving");
    constexpr int steps = 6;
    const std::array lengths{kKvPageTokens, 2 * kKvPageTokens + 5, 37, kKvPageTokens - 2};
    std::vector<std::vector<int32_t>> prompts(width), outputs(width), expected(width), followups(width), cold(width);
    std::vector<GenerationStats> stats(width);
    std::vector<GenerationStep> turns;
    for (int row = 0; row < width; ++row) {
        auto& prompt = prompts[row];
        prompt.resize(lengths[row % lengths.size()]);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * (3 + row) + 11 * row) % cfg.vocab_size;
        GenerationOptions options;
        if (mixed && row != 0) {
            auto& sampling = options.sampling;
            sampling.temperature = 0.7f;
            sampling.top_k = row == 1 ? 20 : 0;
            sampling.repeat_penalty = row == 1 ? 1.0f : 1.1f;
            sampling.presence_penalty = 0.5f;
            sampling.prompt_tokens = prompt.size();
            sampling.seed = 42 + row;
        }
        expected[row] = model.generate_cuda(ctx, prompt, steps, true, false, nullptr, false, 0, -1, options);
        followups[row] = expected[row];
        followups[row].push_back((row + 59) % cfg.vocab_size);
        cold[row] = model.generate_cuda(ctx, followups[row], 2, true, false);
        outputs[row] = prompt;
        options.reuse_prefix = true;
        options.on_token = [&, row](int32_t token) {
            outputs[row].push_back(token);
            return true;
        };
        turns.push_back(model.serve_cuda_steps(ctx, prompt, steps, false, stats[row], options));
    }
    for (const auto& turn : turns)
        for (size_t i = 0; !turn.ready_batch_item(); ++i)
            require(i < static_cast<size_t>(cfg.dense.max_seq_len) && turn() == GenerationProgress::more,
                    "Serving turn did not reach decode");

    // Run fused rounds across a page boundary, then finish on the ordinary path.
    for (int step = 1; step < steps; ++step) {
        if (step < steps - 1) {
            std::vector<GenerationBatchItem*> items;
            for (const auto& turn : turns) items.push_back(turn.ready_batch_item());
            std::reverse(items.begin(), items.end());
            model.serve_cuda_decode_batch(ctx, items);
        }
        for (const auto& turn : turns)
            require(turn() == (step == steps - 1 ? GenerationProgress::done : GenerationProgress::more),
                    "Serving turn did not emit exactly one token per round");
    }
    for (int row = 0; row < width; ++row) {
        require(outputs[row] == expected[row] && stats[row].fused_decode_steps > 0,
                "Fused serving must preserve the scalar token IDs for every request");
        GenerationOptions reuse;
        reuse.reuse_prefix = true;
        GenerationStats resume;
        const auto warm = model.generate_cuda(ctx, followups[row], 2, true, false, &resume, false, 0, -1, reuse);
        require(warm == cold[row] && resume.prefilled_tokens <= 2,
                "Scalar continuation must reuse the KV written by fused serving");
    }
}

void test_sam_verify_decode_math(CudaContext& ctx) {
    auto rewind = ctx.weight_arena().scoped_rewind();
    DecodeFixture fixture(ctx, DType::Q4_0, 1);
    auto& [cfg, weights, sessions, executor] = fixture;
    constexpr int prefix = kKvPageTokens - 2, rows = 4, kept = 2;
    const std::vector<int32_t> proposals{17, 31, 19, 22};
    std::vector<int32_t> prompt(prefix);
    for (int i = 0; i < prefix; ++i) prompt[i] = (3 * i + 11) % cfg.vocab_size;
    const auto prepare = [&] {
        sessions.reset_kv_and_state(ctx);
        executor.execute_prefill_chunks(ctx, prompt.data(), prefix, 0, true, nullptr, nullptr, false);
    };
    prepare();
    auto decode = executor.begin_decode(true);
    std::array<HostTensor, rows> reference;
    for (int i = 0; i < rows; ++i) {
        executor.decode(ctx, *decode, prefix + i, false, false, true, &proposals[i]);
        reference[i] = ctx.download(executor.logits());
    }
    const int32_t next = 23;
    executor.decode(ctx, *decode, prefix + rows, false, false, true, &next);
    const auto continuation = ctx.download(executor.logits());
    for (bool graph : {false, true}) {
        prepare();
        auto scope = ctx.scratch_arena().scoped_rewind();
        auto verify = executor.begin_verify(ctx, false, graph, rows, 0, prefix + rows, true);
        std::vector<float> logits;
        std::vector<int32_t> argmax;
        executor.verify_cuda(ctx, proposals, prefix, true, logits, argmax, false, false, verify.get());
        for (int i = 0; i < rows; ++i) {
            require(std::memcmp(logits.data() + i * cfg.vocab_size, reference[i].data<float>(),
                                cfg.vocab_size * sizeof(float)) == 0, "SAM verification changed scalar logits");
        }
        executor.decode(ctx, *decode, prefix + rows, graph, false, true, &next);
        require(ctx.download(executor.logits()).storage == continuation.storage,
                "Appending after all verified rows read different KV");
        sessions.truncate(prefix + kept);
        executor.decode(ctx, *decode, prefix + kept, graph, false, true, &proposals[kept]);
        const auto resumed = ctx.download(executor.logits());
        require(std::memcmp(resumed.data<float>(), reference[kept].data<float>(), resumed.bytes().size()) == 0,
                "Scalar decode diverged after rejecting the verification tail");
    }
}

void test_served_batch_sampling_arena_fallback(CudaContext& ctx) {
    auto w_rewind = ctx.weight_arena().scoped_rewind();
    auto cfg = decode_config(DType::Q4_A);
    cfg.num_layers = 1;
    cfg.vocab_size = 8192;
    cfg.dense.max_seq_len = 64;
    FusionModel model(cfg);
    model.set_num_slots(2);
    model.init_synthetic(ctx, 401);
    require(model.can_serve_cuda_decode_batch(), "Wide-vocab model must support fused serving");

    constexpr int steps = 4;
    std::array<std::vector<int32_t>, 2> prompts;
    for (int r = 0; r < 2; ++r) {
        prompts[r].resize(16);
        for (size_t i = 0; i < prompts[r].size(); ++i)
            prompts[r][i] = static_cast<int32_t>((i * (3 + r) + 17 * r) % cfg.vocab_size);
    }

    // Measure peak scratch for a greedy-only fused decode step so the tight arena
    // lets decode_batch + enqueue_argmax succeed while topk_batch_scratch_bytes throws.
    auto& arena = ctx.scratch_arena();
    size_t greedy_bytes = 0;
    {
        std::array<GenerationStats, 2> g_stats;
        std::vector<GenerationStep> g_turns;
        for (int r = 0; r < 2; ++r) {
            GenerationOptions opts;
            g_turns.push_back(model.serve_cuda_steps(ctx, prompts[r], steps, false, g_stats[r], opts));
        }
        for (const auto& turn : g_turns)
            for (size_t i = 0; !turn.ready_batch_item(); ++i)
                require(i < static_cast<size_t>(cfg.dense.max_seq_len) && turn() == GenerationProgress::more,
                        "Greedy probe turn did not reach decode");
        std::array<GenerationBatchItem*, 2> g_items{g_turns[0].ready_batch_item(), g_turns[1].ready_batch_item()};
        const size_t base = arena.used();
        arena.track_peak(true);
        model.serve_cuda_decode_batch(ctx, g_items);
        greedy_bytes = arena.peak() - base;
        arena.track_peak(false);
        for (const auto& turn : g_turns) {
            GenerationProgress p;
            do { p = turn(); } while (p != GenerationProgress::done);
        }
    }

    std::array<std::vector<int32_t>, 2> expected, outputs;
    std::array<GenerationStats, 2> stats;
    std::vector<GenerationStep> turns;
    for (int r = 0; r < 2; ++r) {
        GenerationOptions opts;
        if (r == 1) {
            opts.sampling.temperature = 0.7f;
            opts.sampling.top_k = cuda_ops::kTopKMax;
            opts.sampling.presence_penalty = 0.5f;
            opts.sampling.prompt_tokens = prompts[r].size();
            opts.sampling.seed = 77;
        }
        expected[r] = model.generate_cuda(ctx, prompts[r], steps, true, false, nullptr, false, 0, -1, opts);
        outputs[r] = prompts[r];
        opts.on_token = [&, r](int32_t tok) {
            outputs[r].push_back(tok);
            return true;
        };
        turns.push_back(model.serve_cuda_steps(ctx, prompts[r], steps, false, stats[r], opts));
    }
    for (const auto& turn : turns)
        for (size_t i = 0; !turn.ready_batch_item(); ++i)
            require(i < static_cast<size_t>(cfg.dense.max_seq_len) && turn() == GenerationProgress::more,
                    "D2 test turn did not reach decode");

    const size_t headroom = greedy_bytes + cuda_ops::kTopKScratchBytes / 2;
    require(arena.capacity() - arena.used() > headroom, "Insufficient scratch arena for D2 test");
    for (int step = 1; step < steps; ++step) {
        std::array<GenerationBatchItem*, 2> items{turns[0].ready_batch_item(), turns[1].ready_batch_item()};
        if (step == 1) {
            auto tight = arena.scoped_rewind();
            arena.alloc(arena.capacity() - arena.used() - headroom);
            model.serve_cuda_decode_batch(ctx, items);
        } else {
            model.serve_cuda_decode_batch(ctx, items);
        }
        for (const auto& turn : turns)
            require(turn() == (step == steps - 1 ? GenerationProgress::done : GenerationProgress::more),
                    "D2 fallback turn did not emit exactly one token per round");
    }
    for (int r = 0; r < 2; ++r) {
        require(outputs[r] == expected[r] && stats[r].fused_decode_steps > 0,
                "D2 sampling arena exhaustion fallback must preserve exact tokens without failing turns");
    }
}
}  // namespace

int main() {
    try {
        CudaContext ctx(0, 64, 128);
        const auto device = ctx.activate();
        // One wide KV head and eight query heads launch two four-warp CTAs
        // per split, not a single register-limited eight-warp CTA.
        constexpr int sms = 46, cap = 128;
        const int wide_splits = gqa_decode_split_capacity(CostHardware{.sm_count = sms}, 31800,
            8, 1, 512, DType::K8V4, cap);
        require(2 * wide_splits >= 3 * sms && wide_splits <= cap, "Wide decode split planning underfills the GPU");
        test_attention_tile_parity(ctx, DType::K8V4, 512, 16);
        for (auto dtype : {DType::F16, DType::Q8_0, DType::K8V4, DType::BF16, DType::F8_E4M3, DType::K4V4, DType::F32}) {
            for (int hd : {64, 128, 256, 512}) {
                test_paged_attention(ctx, dtype, hd, 0);
                test_paged_attention(ctx, dtype, hd, 97);
                if (dtype != DType::F32) {
                    test_attention_tile_parity(ctx, dtype, hd, 6);
                    if (hd == 512) test_attention_tile_parity(ctx, dtype, hd, 4);
                }
            }
        }
        ctx.set_kv_dtype(DType::F16);
        ctx.set_mmq_crossover_m(4);
        for (const auto dtype : {DType::F32, DType::Q4_0, DType::Q4_A, DType::Q8_A})
            test_decode_logits(ctx, dtype);
        test_sam_verify_decode_math(ctx);
        for (int width = 2; width <= 8; ++width) test_served_batch(ctx, DType::Q4_A, width);
        test_served_batch(ctx, DType::Q4_A, 4, true);
        test_served_batch_sampling_arena_fallback(ctx);
        test_prompt_retries(ctx);
        std::cout << "[PASS] Fused CUDA decode through serving (M=2..8), exact component logits, "
                     "SAM rollback, paged append/CoW and prefill/attention parity\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
