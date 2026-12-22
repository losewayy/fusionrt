#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/packed_weight_source.h"
#include "../src/core/cpu_moe.h"
#include "../src/core/moe_silu.h"
#include "../src/cuda/matmul/moe_device_dispatch.cuh"
#include "../src/cuda/matmul/ranked_moe.h"
#include "../src/cuda/qwen4_prefill_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fusionrt::test::ranked_detail {

inline void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

inline void quantize(const float* x, int width, CpuQ8Small* q) {
    for (int i = 0; i < width; i += 32, ++q) {
        float peak = 0.0f;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(x[i + j]));
        const float mul = peak > 0 ? 127.0f / peak : 0.0f;
        q->scale = peak * (1.0f / 127.0f);
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const float scaled = std::isfinite(mul) ? x[i + j] * mul : (x[i + j] / peak) * 127.0f;
            q->values[j] = static_cast<int8_t>(std::nearbyint(scaled));
            sum += q->values[j];
        }
        q->sum = static_cast<int16_t>(sum);
    }
}

// Independent views of the same coefficients, one with adjacent nibbles for
// mapped host execution and the other with the resident half-block pairing.
struct Plane {
    std::vector<uint8_t> values, scales;
    Tensor gpu;
    int blocks;
    Plane(CudaContext& ctx, int n, int rows, int cols, uint32_t seed) : blocks(rows * cols / 64) {
        HostTensor data({n, rows, cols}, DType::NVFP4);
        auto* runtime = data.storage.data();
        values.resize(static_cast<size_t>(n) * blocks * 32);
        scales.resize(static_cast<size_t>(n) * blocks * 4);
        const auto next = [&seed]() {
            seed = 1664525u * seed + 1013904223u;
            return seed >> 24;
        };
        for (int b = 0; b < n * blocks; ++b) {
            auto* block = runtime + b * 36;
            for (int g = 0; g < 4; ++g) {
                block[g] = scales[b * 4 + g] = static_cast<uint8_t>(0x18 + next() % 24);
                std::array<uint8_t, 16> v{};
                for (auto& e : v) e = static_cast<uint8_t>(next() & 15);
                for (int i = 0; i < 8; ++i) {
                    values[b * 32 + 8 * g + i] = static_cast<uint8_t>(v[2 * i] | (v[2 * i + 1] << 4));
                    block[4 + 8 * g + i] = static_cast<uint8_t>(v[i] | (v[i + 8] << 4));
                }
            }
        }
        gpu = ctx.upload(data, false);
    }
    const uint8_t* val(int slot) const { return values.data() + slot * blocks * 32; }
    const uint8_t* scl(int slot) const { return scales.data() + slot * blocks * 4; }
};

inline void geometry(CudaContext& ctx, int h, int mid, int k, int count, bool sparse = false) {
    auto& arena = ctx.scratch_arena();
    auto workspace = arena.scoped_rewind();
    const int experts = k + 2;
    Plane g(ctx, experts, mid, h, 316), u(ctx, experts, mid, h, 51), w(ctx, experts, h, mid, 997);
    HostTensor x({count, h}, DType::F32), gs({experts}, DType::F32), us({experts}, DType::F32);
    HostTensor ids({count, k}, DType::I32), weights({count, k}, DType::F32), slots({experts}, DType::I32);
    for (int i = 0; i < experts; ++i) {
        gs.data<float>()[i] = (i + 3) * 0.0625f;
        us.data<float>()[i] = (i + 1) * 0.125f;
        slots.data<int32_t>()[i] = experts - 1 - i;
    }
    for (int i = 0; i < count * h; ++i) x.data<float>()[i] = ((i * 17 + 19) % 113 - 55) / 128.0f;
    for (int i = 0; i < count * k; ++i) {
        ids.data<int32_t>()[i] = (i + i / k) % experts;
        weights.data<float>()[i] = (i % k + 1) / 19.0f;
    }
    if (sparse) {
        // Expert j occurs j+1 times. Expert 1 straddles ranks 31/32,
        // and the last pair of expert 7 includes rank 63.
        check(k == 8 && count == 8, "Invalid sparse fixture");
        constexpr int order[] = {2, 3, 4, 0, 1, 5, 6, 7};
        for (int t = 0; t < count; ++t) {
            const int rotation = t == 7 ? 0 : t + 3;
            for (int j = 0; j < k; ++j)
                ids.data<int32_t>()[t * k + (j + rotation) % k] =
                    j >= order[t] ? j : (j % 2 ? -1 : experts);
        }
    }
    const auto dx = ctx.upload(x, false);
    const auto dg = ctx.upload(gs, false), du = ctx.upload(us, false);
    const auto di = ctx.upload(ids, false), dw = ctx.upload(weights, false);
    auto map = ctx.upload(slots, false);
    cuda_ops::RankedMoe op{h, mid, experts, k, count, map.ptr<int32_t>(), di.ptr<int32_t>(), dw.ptr<float>(),
        g.gpu.ptr<uint8_t>(), u.gpu.ptr<uint8_t>(), w.gpu.ptr<uint8_t>(), dg.ptr<float>(), du.ptr<float>()};
    const size_t bytes = static_cast<size_t>(g.blocks) * 36;
    check(op.supported(bytes, bytes, bytes), "Ranked shape rejected");
    check(!op.supported(bytes - 1, bytes, bytes), "Bad weight stride accepted");
    auto invalid = op;
    invalid.rows = 9;
    check(!invalid.supported(bytes, bytes, bytes), "Unsupported verification window accepted");
    // A separate launch per token never uses pairing. Compare each rank
    // directly, even on machines without the mapped CPU kernels.
    std::vector<float> reference(static_cast<size_t>(count) * k * h);
    auto single = op;
    single.rows = 1;
    for (int t = 0; t < count; ++t) {
        auto token = arena.scoped_rewind();
        single.ids = op.ids + t * k;
        single.weights = op.weights + t * k;
        auto* row = single.project(arena, dx.ptr<float>() + t * h, ctx.stream());
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(reference.data() + t * k * h, row, k * h * sizeof(float),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
    }
    ctx.synchronize();
    const auto valid = [&](int r) {
        const int id = ids.data<int32_t>()[r];
        return id >= 0 && id < experts;
    };
    for (int r = 0; r < count * k; ++r)
        if (!valid(r)) std::fill_n(reference.data() + r * h, h, 0.0f);
    check(std::all_of(reference.begin(), reference.end(), [](float v){ return std::isfinite(v); }) &&
          std::any_of(reference.begin(), reference.end(), [](float v){ return v != 0.0f; }), "Invalid expert output");

    auto* all = op.project(arena, dx.ptr<float>(), ctx.stream());
    std::vector<float> actual(reference.size());
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(actual.data(), all, actual.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (int r = 0; r < count * k; ++r)
        if (valid(r)) check(std::memcmp(reference.data() + r * h, actual.data() + r * h, h * sizeof(float)) == 0,
                            "Batched expert projection differs from single row");

    const auto gate = cpu_moe_ranked_gate_up(CpuMoeMode::ParallelQ8_1);
    const auto down = cpu_moe_mapped_nvfp4_down_chunk(CpuMoeMode::ParallelQ8_1);
    if (gate && down) {
        std::vector<CpuQ8Small> packed_x(h / 32), packed_y(mid / 32);
        std::vector<float> y(mid), z(h);
        for (int r = 0; r < k * count; ++r) {
            if (!valid(r)) continue;
            const int expert = ids.data<int32_t>()[r];
            const int slot = slots.data<int32_t>()[expert];
            quantize(x.data<float>() + r / k * h, h, packed_x.data());
            const auto* px = packed_x.data();
            auto* py = y.data();
            gate(g.val(slot), g.scl(slot), 1.0f, u.val(slot), u.scl(slot), 1.0f,
                 &px, h, 1, 0, mid, 0, false, gs.data<float>()[expert], us.data<float>()[expert], &py);
            quantize(y.data(), mid, packed_y.data());
            const auto* pa = packed_y.data();
            auto* pz = z.data();
            down(w.val(slot), w.scl(slot), 1.0f, &pa, mid, 1, 0, h, &pz);
            check(std::memcmp(z.data(), reference.data() + r * h, h * sizeof(float)) == 0,
                  "CPU and GPU disagree on a ranked projection");
        }
    }

    cuda_ops::MoeAsyncRingState ring;
    check(ring.init(3, h, k, ctx.stream(), true), "Ranked ring allocation");
    check(ring.host_ranks() && ring.device_ranks() &&
          ring.host_ranks() >= ring.host_cpu_out(2) + cuda_ops::kMoeAsyncMaxM * h, "Aliased rank storage");
    std::copy(reference.begin(), reference.end(), ring.host_ranks());
    auto dst = ctx.upload(x, false);
    op.merge(all, ring.device_ranks(), dx.ptr<float>(), true, dst.ptr<float>(), ctx.stream());
    const auto expected = ctx.download(dst);
    for (int parity : {0, 1, 2}) {
        for (int j = 0; j < experts; ++j)
            slots.data<int32_t>()[j] = (parity == 2 || j % 2 == parity) ? -1 : experts - 1 - j;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(map.ptr(), slots.storage.data(), map.nbytes(),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst.ptr(), dx.ptr(), dx.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
        auto* resident = op.project(arena, dx.ptr<float>(), ctx.stream());
        op.merge(resident, ring.device_ranks(), dx.ptr<float>(), true, dst.ptr<float>(), ctx.stream());
        const auto got = ctx.download(dst);
        check(std::memcmp(expected.data<float>(), got.data<float>(), dx.nbytes()) == 0,
              "Expert placement changed the ranked sum");
    }
    ring.abort_worker();
    bool failed = false;
    try { ring.check_worker(); } catch (const std::runtime_error&) { failed = true; }
    check(failed, "Aborted CPU worker not reported");
    check(ring.init(3, h, k, ctx.stream()) && !ring.device_ranks() && !ring.host_ranks(), "Rank storage retained");
    ctx.synchronize();
    ring.check_worker();
}

inline void prompt_groups(CudaContext& ctx) {
    constexpr int h = 2048, mid = 512, experts = 256, k = 8, tile = 8, limit = 320;
    auto& arena = ctx.scratch_arena();
    auto workspace = arena.scoped_rewind();
    Plane gate(ctx, 2, mid, h, 316), up(ctx, 2, mid, h, 51), down(ctx, 2, h, mid, 997);
    HostTensor x({limit, h}, DType::F32), scales({experts}, DType::F32), slots({experts}, DType::I32);
    HostTensor ids({limit, k}, DType::I32), weights({limit, k}, DType::F32);
    std::fill_n(slots.data<int32_t>(), experts, -1);
    std::fill_n(scales.data<float>(), experts, 0.125f);
    for (int i = 0; i < limit * h; ++i) x.data<float>()[i] = ((i * 17 + 19) % 113 - 55) / 128.0f;
    for (int i = 0; i < limit * k; ++i) {
        ids.data<int32_t>()[i] = i % k;
        weights.data<float>()[i] = (i % k + 1) / 19.0f;
    }
    // The final expert occurs across the 7/8 tile boundary and has an odd
    // tail at row 319. Exercise both invalid ID directions and repeated IDs.
    auto* id = ids.data<int32_t>();
    id[1] = 0;
    id[2] = -1;
    id[3] = experts;
    for (int r : {7, 8, 319}) id[r * k + 7] = experts - 1;
    const auto dx = ctx.upload(x, false), ds = ctx.upload(scales, false);
    const auto di = ctx.upload(ids, false), dw = ctx.upload(weights, false);
    const auto cold = arena.alloc_tensor({tile * k, h}, DType::F32);
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(cold.ptr(), 0x3c, cold.nbytes(), ctx.stream()));
    for (int count : {tile, 16, 40, limit}) {
        auto group = arena.scoped_rewind();
        const bool all_cold = count == 40;
        slots.data<int32_t>()[0] = all_cold ? -1 : 1;
        slots.data<int32_t>()[experts - 1] = all_cold ? -1 : 0;
        const auto map = ctx.upload(slots, false);
        cuda_ops::RankedMoe plan{h, mid, experts, k, tile, map.ptr<int32_t>(), di.ptr<int32_t>(), dw.ptr<float>(),
            gate.gpu.ptr<uint8_t>(), up.gpu.ptr<uint8_t>(), down.gpu.ptr<uint8_t>(), ds.ptr<float>(), ds.ptr<float>()};
        const auto mark = arena.used();
        for (int invalid : {0, tile - 1, tile + 1, limit + tile})
            check(!plan.project_group(arena, dx.ptr<float>(), invalid, ctx.stream()) && arena.used() == mark,
                  "Invalid prompt group changed the arena");
        CudaArena empty;
        check(!plan.project_group(empty, dx.ptr<float>(), count, ctx.stream()), "Group ignored workspace capacity");
        const auto* hot = plan.project_group(arena, dx.ptr<float>(), count, ctx.stream());
        check(hot != nullptr, "Supported prompt group rejected");
        auto expected = arena.alloc_tensor({count, h}, DType::F32);
        auto actual = arena.alloc_tensor({count, h}, DType::F32);
        for (int row = 0; row < count; row += tile) {
            auto block = arena.scoped_rewind();
            auto part = plan;
            part.ids += row * k;
            part.weights += row * k;
            const auto* ref = part.project(arena, dx.ptr<float>() + row * h, ctx.stream());
            part.merge(ref, cold.ptr<float>(), nullptr, false, expected.ptr<float>() + row * h, ctx.stream());
            part.merge(hot + row * k * h, cold.ptr<float>(), nullptr, false, actual.ptr<float>() + row * h, ctx.stream());
        }
        const auto a = ctx.download(expected), b = ctx.download(actual);
        check(std::memcmp(a.data<float>(), b.data<float>(), expected.nbytes()) == 0, "Grouped ranks changed the sum");
    }
}

// Exercise the actual CPU chunks and GPU projection, including repeated IDs,
// different slot/expert order and non-square per-channel scale planes.
inline void channel_fp8(CudaContext& ctx) {
    const auto gate = cpu_moe_ranked_fp8_gate_up(CpuMoeMode::ParallelQ8_1);
    const auto down = cpu_moe_mapped_fp8_down_chunk(CpuMoeMode::ParallelQ8_1);
    if (!gate || !down) return;
    constexpr int h = 256, mid = 128, k = 2, rows = 8;
    constexpr auto gu = channel_fp8_planar_bytes(mid, h), dn = channel_fp8_planar_bytes(h, mid);
    HostTensor planes({static_cast<int64_t>(k * (gu * 2 + dn) / sizeof(float))}, DType::F32);
    auto* base = planes.storage.data();
    uint32_t seed = 13;
    for (int i = 0; i < 3 * k; ++i) {
        auto* w = base + (i < 2*k ? i * gu : 2*k * gu + (i - 2*k) * dn);
        for (int j = 0; j < h * mid; ++j) {
            seed = seed * 1664525u + 1013904223u;
            w[j] = static_cast<uint8_t>(((seed >> 24) & 128) | ((seed >> 16) % 127));
        }
        auto* scales = reinterpret_cast<float*>(w + h * mid);
        for (int j = 0; j < (i < 2*k ? mid : h); ++j) scales[j] = (1 + (i + j) % 7) * 0.00031f;
    }
    constexpr int batch = 2 * rows;
    HostTensor x({batch, h}, DType::F32), ids({batch, k}, DType::I32), slots({k}, DType::I32);
    HostTensor scales({k}, DType::F32), weights({batch, k}, DType::F32);
    for (int i = 0; i < batch * h; ++i) x.data<float>()[i] = (i % 43 - 21) * 0.0367f;
    for (int i = 0; i < batch * k; ++i) {
        ids.data<int32_t>()[i] = (i + i / (rows * k)) % k;
        weights.data<float>()[i] = i % k ? 0.25f : 0.75f;
    }
    for (int i = 0; i < k; ++i) {
        slots.data<int32_t>()[i] = k - i - 1;
        scales.data<float>()[i] = 0.73f + i;
    }
    const auto data = ctx.upload(planes, false), dx = ctx.upload(x, false), di = ctx.upload(ids, false);
    const auto map = ctx.upload(slots, false), ds = ctx.upload(scales, false), dw = ctx.upload(weights, false);
    const auto* g = data.ptr<uint8_t>();
    for (int n : {1, 2, 5, rows}) {
        auto& arena = ctx.scratch_arena();
        auto scope = arena.scoped_rewind();
        cuda_ops::RankedMoe op{h, mid, k, k, n, map.ptr<int32_t>(), di.ptr<int32_t>(), dw.ptr<float>(),
            g, g + k * gu, g + 2*k * gu, ds.ptr<float>(), nullptr, true};
        check(op.supported(gu, gu, dn) && !op.supported(gu, gu, gu), "Channel FP8 stride check");
        auto* projected = op.project(arena, dx.ptr<float>(), ctx.stream());
        std::vector<float> gpu(n * k * h), cpu(gpu.size()), hidden(n * mid);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu.data(), projected, gpu.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        for (int e = 0; e < k; ++e) {
            const int s = slots.data<int32_t>()[e];
            const auto* a = base + s * gu;
            const auto* b = a + k * gu;
            const auto* c = base + 2*k * gu + s * dn;
            const auto scale = [](const uint8_t* w) { return reinterpret_cast<const float*>(w + h * mid); };
            const float* inputs[rows], *acts[rows];
            float* temp[rows], *out[rows];
            for (int t = 0; t < n; ++t) {
                inputs[t] = x.data<float>() + t * h;
                acts[t] = temp[t] = hidden.data() + t * mid;
                out[t] = cpu.data() + (t * k + e) * h;
            }
            gate(a, scale(a), b, scale(b), inputs, h, n, 0, mid, 0, false, scales.data<float>()[e], 1.f, temp, false);
            down(c, scale(c), acts, mid, n, 0, h, out, false);
        }
        check(std::memcmp(cpu.data(), gpu.data(), cpu.size() * sizeof(float)) == 0,
              "Channel FP8 CPU/GPU projection mismatch");
    }

    // Cross a prompt tile with repeated experts at different rank positions.
    // FP8 may have no external scales. Compare one mapped CPU batch against
    // both the split CPU jobs and the original eight-row GPU projections.
    const auto matrix = [](const uint8_t* src, int r, int c) {
        MappedQuantizedMatrix m;
        m.layout = MappedWeightLayout::ChannelFp8;
        m.values = HostTensor({r, c}, DType::F8_E4M3);
        m.block_scales = HostTensor({r}, DType::F32);
        std::memcpy(m.values.storage.data(), src, r * c);
        std::memcpy(m.block_scales.storage.data(), src + r * c, r * sizeof(float));
        return m;
    };
    std::array<MappedQuantizedMatrix, k> gates, ups, downs;
    for (int e = 0; e < k; ++e) {
        const int slot = slots.data<int32_t>()[e];
        gates[e] = matrix(base + slot * gu, mid, h);
        ups[e] = matrix(base + (slot + k) * gu, mid, h);
        downs[e] = matrix(base + 2 * k * gu + slot * dn, h, mid);
    }
    constexpr auto mode = CpuMoeMode::ParallelQ8_1;
    const CpuMoeMappedFp8 mapped{gates, ups, downs, cpu_moe_mapped_fp8_dot(mode),
                                cpu_moe_mapped_fp8_rows(mode), gate, down};
    HostTensor gu_desc({k, mid, h}, DType::F8_E4M3_SCALED), dn_desc({k, h, mid}, DType::F8_E4M3_SCALED);
    CpuWorkers workers(2);
    CpuMoeWorkspace workspace;
    std::array<int32_t, k> placement{};
    placement.fill(-1);
    auto cpu_batch = [&](int width) {
        std::vector<float> projections(batch * k * h);
        for (int row = 0; row < batch; row += width) {
            auto* dst = projections.data() + row * k * h;
            const int cold = cpu_moe_accumulate_layer(&workers, workspace, gu_desc, gu_desc, dn_desc,
                ids.data<int32_t>() + row * k, weights.data<float>() + row * k, 0, 0, width, k,
                x.data<float>() + row * h, dst, mode, false, nullptr, nullptr, placement.data(), nullptr,
                nullptr, {}, nullptr, {}, std::span<float>(dst, width * k * h), mapped);
            check(cold == width * k, "Grouped FP8 lost cold ranks");
        }
        return projections;
    };
    const auto full = cpu_batch(batch), tiled = cpu_batch(rows);
    check(std::memcmp(full.data(), tiled.data(), full.size() * sizeof(float)) == 0,
          "Grouping changed CPU FP8 ranks");
    for (int row = 0; row < batch; row += rows) {
        auto& arena = ctx.scratch_arena();
        auto scope = arena.scoped_rewind();
        cuda_ops::RankedMoe op{h, mid, k, k, rows, map.ptr<int32_t>(), di.ptr<int32_t>() + row * k,
            dw.ptr<float>() + row * k, g, g + k * gu, g + 2 * k * gu, nullptr, nullptr, true};
        check(op.supported(gu, gu, dn), "Planar FP8 requires no external scale");
        auto* hot = op.project(arena, dx.ptr<float>() + row * h, ctx.stream());
        std::vector<float> actual(rows * k * h);
        const auto bytes = actual.size() * sizeof(float);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(actual.data(), hot, bytes, cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        check(std::memcmp(full.data() + row * k * h, actual.data(), bytes) == 0,
              "Grouped CPU FP8 differs from tiled GPU ranks");
    }
}

inline void check_prompt_pools() {
    using qwen4_prefill::RankedPrompt;
    using qwen4_prefill::ranked_prompt;
    struct Ring {
        bool ready = true;
        bool device_ranks() const { return ready; }
    } first, second;
    struct Pool { DType dtype_gate; bool preserve_ranks; Ring* async_ring; };
    Pool native{DType::NVFP4, true, &first}, channel{DType::F8_E4M3_SCALED, true, &second};
    std::vector<Pool*> pools;
    check(ranked_prompt(pools) == RankedPrompt::Disabled, "Empty prompt pools");
    pools.push_back(&native);
    check(ranked_prompt(pools) == RankedPrompt::NativeFp4, "Native prompt sweep");
    pools.push_back(&channel);
    check(ranked_prompt(pools) == RankedPrompt::ChunksOnly, "Mixed prompt must retain router ranks");
    first.ready = false;
    check(ranked_prompt(pools) == RankedPrompt::Disabled, "Missing rank storage");
    first.ready = true;
    channel.preserve_ranks = false;
    check(ranked_prompt(pools) == RankedPrompt::Disabled, "Unranked expert pool");
}

inline void run(CudaContext& ctx) {
    check_prompt_pools();
    channel_fp8(ctx);
    check(cpu_moe_ranked_gate_up(CpuMoeMode::ParallelF32) == nullptr, "Incompatible CPU arithmetic");
    for (float v : {-100.f, -90.f, -88.75f, -80.f, -78.f, -9.f, -2.f, -0.125f, 0.f, 1.f, 7.f, 23.f}) {
        const double expected = 0.75 * v / (1.0 + std::exp(-static_cast<double>(v)));
        check(std::abs(moe_math::silu_up(v, 0.75f) - expected) <= 2.e-7 * std::abs(expected) + 1.e-42,
              "Mixed-device SiLU reference");
    }
    for (float v : {-205.f, -181.f, -165.f, -158.f, -113.f, -84.f}) {
        constexpr float scale = 0x1p+119f;
        const double expected = static_cast<double>(v) * scale / (1.0 + std::exp(-static_cast<double>(v)));
        check(std::abs(moe_math::silu_up(v, scale) - expected) <= 2.e-7 * std::abs(expected) + 1.e-44,
              "Scaled SiLU reference");
    }
    geometry(ctx, 192, 64, 3, 1);
    geometry(ctx, 256, 192, 3, 5);
    geometry(ctx, 512, 256, 8, 8);
    geometry(ctx, 320, 192, 8, 8, true);
    geometry(ctx, 2048, 512, 8, 8, true);
    prompt_groups(ctx);
}

}  // namespace fusionrt::test::ranked_detail
