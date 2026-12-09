#pragma once

#include "test_support.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/matmul/moe_device_dispatch.cuh"
#include "../src/cuda/epilogue/gated_residual.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <tuple>
#include <vector>

namespace fusionrt::test {

namespace moe_dispatch_test_detail {

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

using HitEntry = std::tuple<int, int, float>;   // token, slot, weight
using MissEntry = std::tuple<int, int, float>;  // token, expert, weight

inline std::vector<HitEntry> read_hits(const cuda_ops::MoeDeviceDispatchState& state, int T, int count) {
    std::vector<int32_t> tokens(count), slots(count);
    std::vector<float> weights(count);
    if (count > 0) {
        cudaMemcpy(tokens.data(), state.hit_tokens(T), count * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(slots.data(), state.hit_slots(T), count * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(weights.data(), state.hit_weights(T), count * sizeof(float), cudaMemcpyDeviceToHost);
    }
    std::vector<HitEntry> hits;
    hits.reserve(count);
    for (int i = 0; i < count; ++i) hits.emplace_back(tokens[i], slots[i], weights[i]);
    std::sort(hits.begin(), hits.end());
    return hits;
}

inline std::vector<MissEntry> read_misses(const cuda_ops::MoeDeviceDispatchState& state, int T, int count) {
    std::vector<int32_t> tokens(count), experts(count);
    std::vector<float> weights(count);
    if (count > 0) {
        cudaMemcpy(tokens.data(), state.miss_tokens(T), count * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(experts.data(), state.miss_experts(T), count * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(weights.data(), state.miss_weights(T), count * sizeof(float), cudaMemcpyDeviceToHost);
    }
    std::vector<MissEntry> misses;
    misses.reserve(count);
    for (int i = 0; i < count; ++i) misses.emplace_back(tokens[i], experts[i], weights[i]);
    std::sort(misses.begin(), misses.end());
    return misses;
}

template <class Entry>
inline bool entries_equal(std::vector<Entry> a, std::vector<Entry> b) {
    if (a.size() != b.size()) return false;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::get<0>(a[i]) != std::get<0>(b[i]) || std::get<1>(a[i]) != std::get<1>(b[i]) ||
            std::fabs(std::get<2>(a[i]) - std::get<2>(b[i])) > 1e-6f)
            return false;
    }
    return true;
}

}  // namespace moe_dispatch_test_detail

// Synthetic device-planned MoE coverage: all-hit and partial-miss partitions
// for T=1 and T=4, plus the format-polymorphic eligibility gate.
inline void test_moe_device_dispatch(CudaContext& ctx) {
    using namespace moe_dispatch_test_detail;
    [[maybe_unused]] const auto guard = ctx.activate();
    std::cout << "Testing device-planned zero-doorbell MoE dispatch...\n";

    constexpr int layers = 2, experts_per_layer = 4;
    // Layer 0: every expert resident. Layer 1: experts 2 and 3 miss.
    const int32_t slot_map[layers * experts_per_layer] = {0, 1, 2, 3, 0, 1, -1, -1};

    cuda_ops::MoeDeviceDispatchState state;
    require(state.init(layers * experts_per_layer, experts_per_layer, 4, ctx.stream()),
            "device dispatch init failed");
    require(state.sync_slot_map(slot_map, ctx.stream()), "device dispatch slot map sync failed");
    ctx.synchronize();

    const auto upload_routes = [&](int T, int K, const std::vector<int32_t>& ids,
                                   const std::vector<float>& weights,
                                   Tensor& d_ids, Tensor& d_weights) {
        HostTensor h_ids = HostTensor::create({T * K}, DType::I32);
        HostTensor h_w = HostTensor::create({T * K}, DType::F32);
        std::memcpy(h_ids.storage.data(), ids.data(), ids.size() * sizeof(int32_t));
        std::memcpy(h_w.storage.data(), weights.data(), weights.size() * sizeof(float));
        d_ids = ctx.upload(h_ids, false);
        d_weights = ctx.upload(h_w, false);
    };

    {
        // Replay the same graph with late/stale publication, then both ping-pong slots.
        cuda_ops::MoeAsyncRingState ring;
        require(ring.init(2, 4, 2, ctx.stream()), "prefetch test ring");
        Tensor ids, weights;
        upload_routes(2, 2, {2, 0, 2, 1}, {0.5f, 0.5f, 0.5f, 0.5f}, ids, weights);
        const auto input = ctx.upload(HostTensor::create({2, 4}, DType::F32), false);
        auto resolved = ctx.upload(HostTensor::create({4}, DType::I32), false);
        const auto stream = ctx.stream();
        CudaGraphExec graph;
        graph.capture(stream, [&] {
            ring.launch_dispatch(0, 4, state.d_slot_map() + 4, ids.ptr<int32_t>(), weights.ptr<float>(),
                                 input.ptr<float>(), 2, 2, stream, resolved.ptr<int32_t>(), 2);
        });
        auto* meta = ring.host_meta(0);
        const auto publication = cuda_ops::moe_prefetch_route(2, 1);
        cudaStream_t copy = nullptr;
        FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
            copy_guard(copy, cudaStreamDestroy);
        const auto begin = [&](uint32_t generation) {
            std::atomic_ref(meta->prefetch_generation).store(generation, std::memory_order_release);
        };
        begin(1);
        graph.launch(stream);
        ctx.synchronize();
        ring.publish_prefetch(0, 1, publication, copy);
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(copy));
        require(meta->miss_count == 2 && meta->miss_mask[0] && meta->miss_mask[2] &&
                !meta->miss_mask[1] && !meta->prefetch_hit_slots, "late copy changed CPU ownership");
        begin(2);
        graph.launch(stream);
        ctx.synchronize();
        require(meta->miss_count == 2, "stale prefetch used after graph replay");
        static_assert(cuda_ops::kMoePrefetchSlots == 2);
        for (int slot = 0; slot < cuda_ops::kMoePrefetchSlots; ++slot) {
            const uint32_t generation = 3 + slot;
            begin(generation);
            ring.publish_prefetch(0, generation, cuda_ops::moe_prefetch_route(2, slot), copy);
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(copy));
            graph.launch(stream);
            ctx.synchronize();
            const auto snapshot = ctx.download(resolved);
            require(meta->miss_count == 0 && !meta->miss_mask[0] && !meta->miss_mask[2] &&
                    meta->prefetch_hit_slots == (1u << slot) && snapshot.data<int32_t>()[2] == 2 + slot,
                    "early prefetch did not claim both references to the same expert");
        }

        // Ring layers 0 and 1 stand for L2 and L5 in the same pool. L5 reuses
        // the same physical slot after L2 has consumed it in the first forward.
        constexpr uint32_t reused_generation = 5;
        const auto route = cuda_ops::moe_prefetch_route(2, 0);
        auto* later = ring.host_meta(1);
        begin(reused_generation);
        std::atomic_ref(later->prefetch_generation).store(reused_generation, std::memory_order_release);
        ring.publish_prefetch(0, reused_generation, route, copy);
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(copy));
        graph.launch(stream);
        ctx.synchronize();
        require(meta->prefetch_hit_slots == 1, "L2 did not consume the first publication");

        ring.revoke_prefetch(0, reused_generation, route, copy);
        ring.publish_prefetch(1, reused_generation, route, copy);
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(copy));
        ring.launch_dispatch(1, 4, state.d_slot_map() + 4, ids.ptr<int32_t>(), weights.ptr<float>(),
                             input.ptr<float>(), 2, 2, stream, resolved.ptr<int32_t>(), 2);
        ctx.synchronize();
        require(later->prefetch_hit_slots == 1, "L5 did not reuse the physical slot");

        // Even an interrupted step that left L2's generation unchanged must
        // miss rather than consume the now-overwritten physical slot.
        graph.launch(stream);
        ctx.synchronize();
        require(meta->miss_count == 2 && !meta->prefetch_hit_slots && ctx.download(resolved).data<int32_t>()[2] == -1,
                "Second forward of L2 used a publication for a slot overwritten by L5");
    }

    // ------------------------------------------------------------------
    // T=1, 100% VRAM hit.
    // ------------------------------------------------------------------
    {
        const int T = 1, K = 2;
        const std::vector<int32_t> ids{2, 0};
        const std::vector<float> weights{0.25f, 0.75f};
        Tensor d_ids, d_w;
        upload_routes(T, K, ids, weights, d_ids, d_w);
        require(state.launch(0, d_ids.ptr<int32_t>(), d_w.ptr<float>(), T, K, ctx.stream()),
                "T=1 plan launch failed");
        require(state.zero_doorbell_fast_path(T, ctx.stream()), "T=1 all-hit doorbell rang");
        require(state.fetch_counts(T, ctx.stream()), "T=1 count fetch failed");
        require(state.host_hit_count(T) == T * K, "T=1 hit_count mismatch");
        require(state.host_miss_count(T) == 0, "T=1 miss_count mismatch");
        int32_t has_miss = -1;
        cudaMemcpy(&has_miss, state.d_has_miss(), sizeof(int32_t), cudaMemcpyDeviceToHost);
        require(has_miss == 0, "T=1 d_has_miss must be 0");
        require(!state.doorbell_ringing(), "T=1 has_miss set on all-hit plan");
        const std::vector<HitEntry> expect{{0, 2, 0.25f}, {0, 0, 0.75f}};
        require(entries_equal(read_hits(state, T, T * K), expect), "T=1 hit slot mapping mismatch");
    }

    // ------------------------------------------------------------------
    // T=4, partial miss with exact hit/miss partition and preserved weights.
    // ------------------------------------------------------------------
    {
        const int T = 4, K = 2;
        const std::vector<int32_t> ids{0, 3, 1, 2, 0, 1, 2, 3};
        const std::vector<float> weights{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
        Tensor d_ids, d_w;
        upload_routes(T, K, ids, weights, d_ids, d_w);
        require(state.launch(1, d_ids.ptr<int32_t>(), d_w.ptr<float>(), T, K, ctx.stream()),
                "T=4 plan launch failed");
        require(!state.zero_doorbell_fast_path(T, ctx.stream()), "T=4 partial-miss doorbell stayed silent");
        require(state.fetch_counts(T, ctx.stream()), "T=4 count fetch failed");
        require(state.host_hit_count(T) == 4, "T=4 hit_count mismatch");
        require(state.host_miss_count(T) == 4, "T=4 miss_count mismatch");
        int32_t has_miss = 0;
        cudaMemcpy(&has_miss, state.d_has_miss(), sizeof(int32_t), cudaMemcpyDeviceToHost);
        require(has_miss == 1, "T=4 d_has_miss must be 1");
        require(state.doorbell_ringing(), "T=4 has_miss not set");

        const std::vector<HitEntry> expect_hits{
            {0, 0, 0.1f}, {1, 1, 0.3f}, {2, 0, 0.5f}, {2, 1, 0.6f}};
        const std::vector<MissEntry> expect_misses{
            {0, 3, 0.2f}, {1, 2, 0.4f}, {3, 2, 0.7f}, {3, 3, 0.8f}};
        require(entries_equal(read_hits(state, T, 4), expect_hits), "T=4 hit partition mismatch");
        require(entries_equal(read_misses(state, T, 4), expect_misses), "T=4 miss partition mismatch");
    }

    // ------------------------------------------------------------------
    // Codec polymorphism: NVFP4 must never be excluded from the device plan.
    // ------------------------------------------------------------------
    {
        for (const DType dtype : {DType::Q4_K, DType::Q4_0, DType::IQ4_XS, DType::MXFP4, DType::NVFP4,
                                  DType::NVFP4_SCALED}) {
            require(cuda_ops::moe_device_planned_eligible(dtype),
                    std::string("codec not device-planned eligible: ") + dtype_name(dtype));
            require(cuda_ops::moe_device_codec(dtype) != cuda_ops::MoeDeviceCodec::None,
                    std::string("codec mapped to None: ") + dtype_name(dtype));
        }
        require(!cuda_ops::moe_device_planned_eligible(DType::Q6_K), "Q6_K must stay outside the device plan");
        require(std::string(cuda_ops::moe_device_codec_name(cuda_ops::MoeDeviceCodec::NVFP4)) == "nvfp4",
                "NVFP4 codec name mismatch");
    }
}

// hc8 int8 Hyper-Connection combine parity against the exact FP32 reference.
inline void test_hc8_gated_residual(CudaContext& ctx) {
    using namespace moe_dispatch_test_detail;
    [[maybe_unused]] const auto guard = ctx.activate();
    std::cout << "Testing hc8 gated-residual quantize + fused combine parity...\n";

    std::mt19937_64 rng(20261204);
    const int M = 2, S = 4, H = 64;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();

    HostTensor h_xin = rand_f32({M, S, H}, rng, 0.5f);
    HostTensor h_sub = rand_f32({M, H}, rng, 0.5f);
    HostTensor h_hres = rand_f32({M, S, S}, rng, 0.6f);
    HostTensor h_beta = rand_f32({M, S}, rng, 0.5f);

    const int rows = M * S;
    const cuda_ops::Hc8Rows hc8 = cuda_ops::hc8_quantize_rows(h_hres.data<float>(), rows, S);
    require(hc8.rows == rows && hc8.cols == S, "hc8 geometry mismatch");

    HostTensor h_q = HostTensor::create({rows, S}, DType::I8);
    HostTensor h_scale = HostTensor::create({rows}, DType::F16);
    std::memcpy(h_q.storage.data(), hc8.q.data(), hc8.q.size());
    std::memcpy(h_scale.storage.data(), hc8.scale.data(), hc8.scale.size() * sizeof(uint16_t));

    Tensor d_xin = ctx.upload(h_xin, false);
    Tensor d_sub = ctx.upload(h_sub, false);
    Tensor d_q = ctx.upload(h_q, false);
    Tensor d_scale = ctx.upload(h_scale, false);
    Tensor d_beta = ctx.upload(h_beta, false);
    Tensor d_out = arena.alloc_tensor({M, S, H}, DType::F32);

    cuda_ops::gated_residual_combine_hc8_f32(d_xin.ptr<float>(), d_sub.ptr<float>(), d_q.ptr<int8_t>(),
                                             d_scale.ptr<uint16_t>(), d_beta.ptr<float>(),
                                             d_out.ptr<float>(), M, S, H, ctx.stream());
    HostTensor h_out = ctx.download(d_out);

    double err2 = 0.0, ref2 = 0.0, dot = 0.0, got2 = 0.0, ref_norm = 0.0;
    const float* xin = h_xin.data<float>();
    const float* sub = h_sub.data<float>();
    const float* hres = h_hres.data<float>();
    const float* beta = h_beta.data<float>();
    const float* got = h_out.data<float>();
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < S; ++s) {
            for (int h = 0; h < H; ++h) {
                float ref = 0.0f;
                for (int j = 0; j < S; ++j)
                    ref += hres[(m * S + s) * S + j] * xin[(m * S + j) * H + h];
                ref += beta[m * S + s] * sub[m * H + h];
                const double value = got[(m * S + s) * H + h];
                err2 += (value - ref) * (value - ref);
                ref2 += static_cast<double>(ref) * ref;
                dot += value * ref;
                got2 += value * value;
                ref_norm += static_cast<double>(ref) * ref;
            }
        }
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    const double cos = dot / std::max(std::sqrt(got2 * ref_norm), 1e-30);
    std::cout << "  hc8 combine rel_l2=" << rel_l2 << " cos=" << cos << "\n";
    require(cos >= 0.999, "hc8 combine cosine below 0.999");
    require(rel_l2 < 0.02, "hc8 combine relative L2 above 0.02");

    // Host dequantize primitive reads the same rows back.
    std::vector<float> row(S);
    cuda_ops::hc8_dequantize_row(hc8, 0, row.data());
    for (int j = 0; j < S; ++j) {
        const float expect = cuda_ops::hc8_value(hc8.q[j], hc8.scale[0]);
        require(std::fabs(row[j] - expect) < 1e-6f, "hc8 row read mismatch");
    }
}

}  // namespace fusionrt::test
#endif
