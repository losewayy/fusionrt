#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_kernels.h"
#include "../src/cuda/sequence/flash_attention.h"
#include "../src/cuda/sequence/qsa_attention.h"
#include "../src/cuda/sequence/qsa_verify.h"
#include "../src/cuda/qwen4_prefill_policy.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace fusionrt::test {

// Reuse one captured graph across dense/sparse transitions and shrinking positions.
// Host positions take the original FP32 score + generic radix path.
inline void test_qsa_graph_selection(CudaContext& ctx) {
    constexpr int heads = 4, dim = 128, cells = 8192, tokens = cuda_ops::kQsaBlockTokens;
    const auto run = [&](int rows, int cap, int k, bool ties) {
        auto& arena = ctx.scratch_arena();
        const auto rewind = arena.scoped_rewind();
        HostTensor query({rows, heads, dim}, DType::F32), keys({cells + 1, dim}, DType::F32);
        uint32_t seed = 713;
        const auto sample = [&] {
            seed = seed * 1664525u + 1013904223u;
            return static_cast<float>(static_cast<int>(seed >> 8) - 8388608) / 8388608.f;
        };
        for (int i = 0; i < rows * heads * dim; ++i)
            query.data<float>()[i] = ties ? 1.f : sample();
        for (int b = 0; b <= cells; ++b) {
            for (int d = 0; d < dim; ++d)
                keys.data<float>()[b * dim + d] = ties ? (d == 0 && b % 31 == 0 ? 1.f : 0.f) : sample();
        }
        const auto q = ctx.upload(query, false);
        const auto p = ctx.upload(keys, false);
        auto ref = arena.alloc_tensor({rows, k}, DType::I32);
        auto out = arena.alloc_tensor({rows, k}, DType::I32);
        auto scratch = arena.alloc_tensor({rows, std::max(1, cap)}, DType::F32);
        auto scores = arena.alloc_tensor({rows, std::max(1, cap)}, DType::F32);
        auto* position = static_cast<int*>(arena.alloc(sizeof(int)));
        const auto select = [&](int pos, const int* device, Tensor& dst, Tensor& tmp) {
            cuda_ops::qsa_indexer_topk_f32(q.ptr<float>(), p.ptr<float>(), dst.ptr<int32_t>(),
                rows, heads, dim, cap, pos, k, 0.088388f, ctx.stream(), ties, tmp.ptr<float>(), nullptr, device);
        };
        struct Graph {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            ~Graph() {
                if (exec) cudaGraphExecDestroy(exec);
                if (graph) cudaGraphDestroy(graph);
            }
        } graph;
        ctx.synchronize();
        FUSIONRT_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
        select(0, position, out, scores);
        FUSIONRT_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph.graph));
        FUSIONRT_CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
        for (const int pos : {0, k * tokens - 1, cap * tokens, 17624, 3}) {
            select(pos, nullptr, ref, scratch);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(position, &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaGraphLaunch(graph.exec, ctx.stream()));
            const auto actual = ctx.download(out);
            const auto expected = ctx.download(ref);
            if (std::memcmp(actual.data<int32_t>(), expected.data<int32_t>(), rows * k * sizeof(int32_t)))
                throw std::runtime_error("QSA graph selection differs at position " + std::to_string(pos));
            if (cap > k && pos == cap * tokens) {
                const auto computed = ctx.download(scores);
                const auto original = ctx.download(scratch);
                if (std::memcmp(computed.data<float>(), original.data<float>(), rows * cap * sizeof(float)))
                    throw std::runtime_error("QSA graph scores differ from generic FP32 scores");
            }
        }
    };
    run(8, cells, 512, true);   // late winners interleaved with more ties than the quota
    run(4, cells, 512, false);
    run(2, 513, 1, false);
    run(2, cells + 1, 37, false);  // generic selector above the graph bucket
    run(2, 0, 512, true);
}

// Attention for a prefix must not depend on how many draft rows follow it.
// Compare raw results before low-precision output projection can hide drift.
inline void test_qsa_verify_widths(CudaContext& ctx) {
    constexpr int queries = 16, kv_heads = 2, head_dim = 256;
    constexpr int selected = 512, rows = 8, stride = queries * head_dim;
    constexpr int start = (selected + 1) * cuda_ops::kQsaBlockTokens;
    constexpr int context = start + rows;
    constexpr float scale = 1.0f / 16.0f;
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();

    auto input = [](int count, int cols, uint32_t seed) {
        HostTensor data({count, cols}, DType::F32);
        for (int i = 0; i < count * cols; ++i) {
            seed = 1664525u * seed + 1013904223u;
            data.data<float>()[i] = static_cast<float>(static_cast<int>(seed >> 16) - 32768) / 65536.0f;
        }
        return data;
    };
    const auto q = ctx.upload(input(rows, stride, 73), false);
    const auto k = ctx.upload(input(context, kv_heads * head_dim, 317), false);
    const auto v = ctx.upload(input(context, kv_heads * head_dim, 117), false);
    HostTensor blocks({rows, selected}, DType::I32);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < selected; ++i)
            blocks.data<int32_t>()[r * selected + i] = (i + r) % (selected + 1);
    }
    const auto indices = ctx.upload(blocks, false);
    auto cache = make_cuda_kv_view(arena, DType::K4V4, context, kv_heads, head_dim);
    CudaKvPool pool;
    CudaKvPool::Table pages;
    pool.ensure(ctx, std::span(&cache, 1), pages, 0, context);
    cuda_ops::batched_qk_norm_rope_kv_append_f32(
        nullptr, k.ptr<float>(), v.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
        context, 0, kv_heads, head_dim, 0, 0, context, 1000000.0f, 1e-6f, true, ctx.stream(),
        0, kv_heads * head_dim, kv_heads * head_dim, nullptr, DType::K4V4, cache, false);

    auto reference = arena.alloc_tensor({rows, stride}, DType::F32);
    auto batch = arena.alloc_tensor({rows, stride}, DType::F32);
    constexpr int packed_stride = stride + 2 * kv_heads * head_dim;
    const auto packed = ctx.upload(input(rows, packed_stride, 919), false);
    FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(packed.ptr(), packed_stride * sizeof(float),
        q.ptr(), stride * sizeof(float), stride * sizeof(float), rows, cudaMemcpyDeviceToDevice, ctx.stream()));
    const auto attention = [&](int first, int width, float* dst, int pitch = 0) {
        auto scoped = arena.scoped_rewind();
        const auto slots = cuda_ops::qsa_sparse_gqa_split_floats(width, queries, kv_heads, head_dim, selected);
        auto* partials = slots ? static_cast<float*>(arena.alloc(slots * sizeof(float))) : nullptr;
        const auto* query = pitch ? packed.ptr<float>() + first * pitch : q.ptr<float>() + first * stride;
        cuda_ops::qsa_sparse_gqa_f32(query, nullptr, nullptr, cache,
            indices.ptr<int32_t>() + first * selected, dst, width, queries, kv_heads, head_dim,
            selected, start + first, scale, ctx.stream(), partials, slots, nullptr, pitch);
    };
    for (int r = 0; r < rows; ++r)
        attention(r, 1, reference.ptr<float>() + r * stride);
    const auto expected = ctx.download(reference);
    const auto* ref = expected.data<float>();
    if (!std::all_of(ref, ref + rows * stride, [](float value) { return std::isfinite(value); }) ||
        std::all_of(ref, ref + rows * stride, [](float value) { return value == 0.0f; }))
        throw std::runtime_error("Invalid single-row QSA reference");
    for (int width = 2; width <= rows; ++width) {
        attention(0, width, batch.ptr<float>());
        const auto actual = ctx.download(batch.slice_dim0(0, width));
        if (std::memcmp(ref, actual.data<float>(), sizeof(float) * width * stride) != 0)
            throw std::runtime_error("Sparse attention differs from decode at width " + std::to_string(width));
    }
    for (int first = 0; first < rows - 1; ++first) {
        const int width = rows - first;
        attention(first, width, batch.ptr<float>(), packed_stride);
        const auto actual = ctx.download(batch.slice_dim0(0, width));
        if (std::memcmp(ref + first * stride, actual.data<float>(), sizeof(float) * width * stride) != 0)
            throw std::runtime_error("Sparse attention read K/V as a query");
    }
    bool rejected = false;
    try {
        attention(0, rows, batch.ptr<float>(), stride - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("Accepted overlapping Q rows");

    // A window may begin one to seven rows before the sparse cutoff.
    static_assert(cuda_ops::qsa_dense_prefix(start, rows, 4, selected) == 0);
    static_assert(cuda_ops::qsa_dense_prefix(start - rows, rows, 4, selected) == rows);
    static_assert(cuda_ops::qsa_dense_prefix(start - 1, rows, 4, selected) == 1);
    static_assert(cuda_ops::qsa_dense_prefix(0, rows, 0, selected) == rows);
    static_assert(cuda_ops::qsa_dense_prefix(0, rows, 4, 0) == rows);
    static_assert(cuda_ops::qsa_dense_capacity(context, 4, selected) == start);
    static_assert(cuda_ops::qsa_dense_capacity(1024, 4, selected) == 1024);
    static_assert(cuda_ops::qsa_dense_capacity(context, 4, INT32_MAX) == context);
    static_assert(qwen4_prefill::replay_rows(2, 8, 0) == 0);
    static_assert(qwen4_prefill::replay_rows(3, 8, 0) == 2);
    static_assert(qwen4_prefill::replay_rows(10, 8, 0) == 7);
    static_assert(qwen4_prefill::replay_rows(15, 8, 0) == 8);
    static_assert(qwen4_prefill::replay_rows(15, 8, 1) == 0);
    static_assert(qwen4_prefill::replay_rows(15, 8, 5) == 5);
    static_assert(qwen4_prefill::replay_rows(5, 3, 0) == 2);
    static_assert(qwen4_prefill::aligned_prefix(0, 16) == 16);
    static_assert(qwen4_prefill::aligned_prefix(0, 17604) == 17600);
    static_assert(qwen4_prefill::aligned_prefix(17600, 4) == 0);
    static_assert(qwen4_prefill::aligned_prefix(17603, 1) == 0);
    static_assert(qwen4_prefill::aligned_prefix(15, 18) == 17);

    // Compare all legal prefix lengths against independent single-row launches.
    constexpr int split_limit = 128;
    const int splits = cuda_ops::gqa_decode_split_capacity(
        ctx.cost_hardware(), start, queries, kv_heads, head_dim, cache.dtype, split_limit);
    auto partial = arena.alloc_tensor({queries, splits, head_dim}, DType::F32);
    auto stats = arena.alloc_tensor({queries, splits, 2}, DType::F32);
    for (int width = 1; width <= rows; ++width) {
        const int first = start - width;
        if (cuda_ops::qsa_dense_prefix(first, rows, 4, selected) != width)
            throw std::runtime_error("Wrong number of dense QSA rows");
        for (int i = 0; i < width; ++i) {
            cuda_ops::gqa_splitk_decode_f32(
                q.ptr<float>() + i * stride, nullptr, nullptr, reference.ptr<float>() + i * stride,
                partial.ptr<float>(), stats.ptr<float>(), queries, kv_heads, head_dim, nullptr, first + i + 1,
                context, scale, splits, ctx.stream(), true, cache.dtype, nullptr, nullptr, cache, 0);
        }
        cuda_ops::qsa_verify_dense_f32(ctx, q.ptr<float>(), stride, cache, batch.ptr<float>(),
                                       width, queries, kv_heads, head_dim, first, start, context, scale, split_limit);
        const auto want = ctx.download(reference.slice_dim0(0, width));
        const auto got = ctx.download(batch.slice_dim0(0, width));
        if (std::memcmp(want.data<float>(), got.data<float>(), sizeof(float) * width * stride) != 0)
            throw std::runtime_error("Dense attention differs from decode at width " + std::to_string(width));
    }

    // A shared gate with one output must not depend on the verification width.
    const auto gate = ctx.upload(input(1, stride, 991), false);
    for (int row = 0; row < rows; ++row)
        cuda_ops::linear_f32(q.ptr<float>() + row * stride, gate.ptr<float>(), reference.ptr<float>() + row,
                             1, 1, stride, ctx.stream());
    const auto scalar = ctx.download(reference.slice_dim0(0, 1));
    for (int width = 2; width <= rows; ++width) {
        cuda_ops::linear_f32(q.ptr<float>(), gate.ptr<float>(), batch.ptr<float>(), width, 1, stride, ctx.stream());
        const auto multi = ctx.download(batch.slice_dim0(0, 1));
        if (std::memcmp(scalar.data<float>(), multi.data<float>(), sizeof(float) * width) != 0)
            throw std::runtime_error("Shared gate differs from decode at width " + std::to_string(width));
    }
}

}  // namespace fusionrt::test
