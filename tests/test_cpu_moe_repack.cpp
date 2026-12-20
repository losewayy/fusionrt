#include "../src/core/cpu_moe_repack.h"
#include "test_moe_window_layout.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/weight_codec.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

using namespace fusionrt;

namespace {
constexpr std::array formats{DType::IQ3_XXS, DType::IQ3_S, DType::IQ4_XS, DType::Q3_K, DType::Q4_K};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equal(float got, float expected) {
    if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(expected)) {
        std::cerr << "got " << got << ", expected " << expected << '\n';
        throw std::runtime_error("repacked result differs from GGUF path");
    }
}

HostTensor fixture(std::initializer_list<int64_t> shape, DType type, std::mt19937& rng) {
    HostTensor weights(shape, type);
    const size_t block = dtype_type_size(type);
    for (size_t i = 0; i < weights.storage.size(); i += block) {
        auto* raw = weights.storage.data() + i;
        for (size_t j = 0; j < block; ++j) raw[j] = static_cast<uint8_t>(rng());
        auto half = [&](int offset) {
            // Vary sign, subnormals, and mantissa; avoid NaN and excessive magnitudes.
            const auto bits = (rng() & 0x87ffu) | ((rng() % 6) << 10);
            raw[offset] = static_cast<uint8_t>(bits);
            raw[offset + 1] = static_cast<uint8_t>(bits >> 8);
        };
        half(type == DType::Q3_K ? 108 : 0);
        if (type == DType::Q4_K || type == DType::Q5_K) half(2);
    }
    return weights;
}

void test_dots(CpuWorkers& workers, std::mt19937& rng, DType type, int cols) {
    constexpr int count = 19;
    auto weights = fixture({count, cols}, type, rng);
    const auto raw_stride = row_nbytes(type, cols);
    const auto packed = cpu_moe_prepare_weight(workers, weights);
    const auto mixed = cpu_moe_prepare_weight(workers, weights, CpuMoeRepackPolicy::Always, CpuMoeMode::ParallelQ8_1);
    if (type == DType::Q4_K)
        require(!mixed.data && !mixed.has_prefill_cost(), "Q8_1 cannot use Q8K weights or their timing");
    else
        require(mixed.bytes == packed.bytes, "Q8_1-compatible repack lost");
    const auto k = cpu_moe_repacked_q8_dot(type);
    const auto small = cpu_moe_repacked_small_dot(type);
    if (!k && !small) {
        require(!packed.data, "unexpected repack on a CPU without the matching SIMD kernel");
        return;
    }
    require(packed.data && packed.stride % 64 == 0 && packed.bytes == count * packed.stride, "invalid repacked layout");
    const size_t used = (cols / 256) * (128 + cpu_moe_repack::metadata_bytes(type));
    require(packed.stride >= used && packed.stride - used < 64, "repacked layout exceeds one row of padding");
    std::vector<float> x(cols);
    std::vector<CpuQ8Small> sx(cols / 32);
    std::vector<CpuQ8K> kx(cols / 256);
    for (int i = 0; i < count; ++i) {
        for (auto& a : x) a = static_cast<float>(static_cast<int>(rng() % 2049) - 1024) / (937.f + i);
        // Include all-zero groups and negative activation codes at full scale.
        if (i % 3 == 0) std::fill_n(x.begin(), 32, 0.f);
        const auto* raw = weights.bytes().data() + i * raw_stride;
        const auto* row = packed.row(i);
        require(reinterpret_cast<uintptr_t>(row) % 64 == 0, "misaligned code plane");
        if (k) {
            cpu_moe_quantize_q8(x.data(), kx.data(), cols);
            const auto expected = cpu_moe_q8_dot(type)(raw, kx.data(), cols);
            for (auto isa : {CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni}) {
                if (const auto dot = cpu_moe_repacked_q8_dot(type, isa)) equal(dot(row, kx.data(), cols), expected);
            }
            if (const auto dot = cpu_moe_vnni_dot(type, true)) equal(dot(raw, kx.data(), cols), expected);
            if (const auto dot = cpu_moe_avx2_integer_dot(type)) equal(dot(raw, kx.data(), cols), expected);
        } else {
            cpu_moe_quantize_q8_small(x.data(), sx.data(), cols);
            const float expected = cpu_moe_basis_q8_dot(type)(raw, sx.data(), cols);
            for (auto isa : {CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni}) {
                if (const auto dot = cpu_moe_repacked_small_dot(type, isa)) equal(dot(row, sx.data(), cols), expected);
            }
            if (auto raw_avx2 = cpu_moe_basis_q8_rows(type)) {
                const CpuQ8Small* in = sx.data();
                float out;
                raw_avx2(raw, &in, cols, 1, &out);
                equal(out, expected);
            }
        }
    }
}

constexpr int tile_rows = cpu_moe_repack::kTileRows;
constexpr std::array isas{CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni};

template<class Q>
struct Projection {
    using Dot = float (*)(const uint8_t*, const Q*, int);
    using Rows = void (*)(const uint8_t*, const Q* const*, int, int, float*);
    Dot raw_dot;
    Rows raw_rows;
    Dot (*dot)(DType, CpuMoeRepackIsa);
    Rows (*rows)(DType, CpuMoeRepackIsa);
    void (*quantize)(const float*, Q*, int);
    int blocks;
};

template<class Run>
void with_projection(DType type, int cols, Run run) {
    if (type == DType::Q4_K) {
        run(Projection<CpuQ8K>{cpu_moe_q8_dot(type), cpu_moe_q8_rows(type), cpu_moe_repacked_q8_dot,
            cpu_moe_repacked_q8_rows, cpu_moe_quantize_q8, cols / 256});
    } else {
        auto raw = cpu_moe_vnni_basis_q8_rows(type);
        if (!raw) raw = cpu_moe_basis_q8_rows(type);
        run(Projection<CpuQ8Small>{cpu_moe_basis_q8_dot(type), raw, cpu_moe_repacked_small_dot,
            cpu_moe_repacked_small_rows, cpu_moe_quantize_q8_small, cols / 32});
    }
}

template<class Q>
void project(CpuWorkers& workers, const uint8_t* w, size_t stride, const std::vector<const Q*>& x,
             int m, int n, int k, typename Projection<Q>::Dot dot, typename Projection<Q>::Rows tile, float* y) {
    workers.run(n, [&](int64_t begin, int64_t end) {
        const int step = tile ? tile_rows : 1;
        for (int r = 0; r < m; r += step) {
            const int count = std::min(step, m - r);
            for (auto c = begin; c < end; ++c) {
                const auto* codes = w + c * stride;
                if (count == 1) y[static_cast<size_t>(r) * n + c] = dot(codes, x[r], k);
                else {
                    float out[tile_rows];
                    tile(codes, x.data() + r, k, count, out);
                    for (int i = 0; i < count; ++i) y[static_cast<size_t>(r + i) * n + c] = out[i];
                }
            }
        }
    });
}

void fill_activations(std::vector<float>& x, std::mt19937& rng) {
    for (auto& a : x) a = static_cast<float>(static_cast<int>(rng() % 2049) - 1024) / 937.f;
}

template<DType Type>
void dequantize(const HostTensor& raw, float* out, int n, int k) {
    const auto* p = raw.bytes().data();
    for (int i = 0; i < n * k; i += 256, p += dtype_type_size(Type)) {
        for (int j = 0; j < 256; ++j) out[i + j] = IntegerWeightBasis<Type>::value(p, j);
    }
}

void test_gemm(CpuWorkers& workers, std::mt19937& rng, DType type) {
    constexpr int n = 37, k = 768, max_m = 64;
    const auto raw = fixture({n, k}, type, rng);
    const auto stride = row_nbytes(type, k);
    const auto packed = cpu_moe_prepare_weight(workers, raw);
    if (!packed.data) return;
    std::vector<float> x(max_m * k), w(n * k), y(max_m * n), exact(max_m * n);
    fill_activations(x, rng);
    std::fill_n(x.data(), k, 0.f);
    std::fill_n(x.data() + 2 * k + 32, 256, 0.f);
    switch (type) {
        case DType::IQ3_XXS: dequantize<DType::IQ3_XXS>(raw, w.data(), n, k); break;
        case DType::IQ3_S: dequantize<DType::IQ3_S>(raw, w.data(), n, k); break;
        case DType::IQ4_XS: dequantize<DType::IQ4_XS>(raw, w.data(), n, k); break;
        case DType::Q3_K: dequantize<DType::Q3_K>(raw, w.data(), n, k); break;
        case DType::Q4_K: dequantize<DType::Q4_K>(raw, w.data(), n, k); break;
        default: throw std::logic_error("Unexpected GEMM test codec");
    }
    with_projection(type, k, [&]<class Q>(Projection<Q> p) {
        std::vector<Q> q(max_m * p.blocks);
        std::vector<const Q*> inputs(max_m);
        for (int r = 0; r < max_m; ++r) {
            auto* dst = q.data() + r * p.blocks;
            p.quantize(x.data() + r * k, dst, k);
            inputs[r] = dst;
        }
        project(workers, raw.bytes().data(), stride, inputs, max_m, n, k, p.raw_dot, nullptr, exact.data());
        for (auto isa : isas) {
            const auto dot = p.dot(type, isa);
            if (!dot) continue;
            const auto rows = p.rows(type, isa);
            require(rows != nullptr, "missing repacked tile kernel");
            project(workers, packed.data.get(), packed.stride, inputs, max_m, n, k, dot, nullptr, y.data());
            for (int i = 0; i < max_m * n; ++i) equal(y[i], exact[i]);
            for (int m : {1, 2, 3, 4, 5, 7, 16, 32, 64}) {
                project(workers, packed.data.get(), packed.stride, inputs, m, n, k, dot, rows, y.data());
                for (int i = 0; i < m * n; ++i) equal(y[i], exact[i]);
            }
        }
        double squared_error = 0., squared_ref = 0.;
        for (int r = 0; r < max_m; ++r) for (int c = 0; c < n; ++c) {
            double ref = 0.;
            for (int j = 0; j < k; ++j) ref += double(w[c * k + j]) * x[r * k + j];
            const double err = y[r * n + c] - ref;
            squared_error += err * err;
            squared_ref += ref * ref;
        }
        // A raw GGUF/FP32 dot uses unquantized activations; Q8 rounding is lossy.
        require(std::sqrt(squared_error / squared_ref) < 0.012, "repacked GEMM exceeds FP32 error budget");
    });
}

void test_layer(CpuWorkers& workers, std::mt19937& rng, bool fused, bool mapped_slots,
                DType gate_type, DType up_type, DType down_type) {
    constexpr int hidden = 512, inter = 256, experts = 4, top_k = 3;
    const int host_first = mapped_slots ? 0 : 1;
    auto gate = fixture({experts - host_first, fused ? 2 * inter : inter, hidden}, gate_type, rng);
    auto up = fused ? HostTensor{} : fixture({experts - host_first, inter, hidden}, up_type, rng);
    auto down = fixture({experts - host_first, hidden, inter}, down_type, rng);
    constexpr int max_m = 64;
    constexpr int32_t mapping[] = {-1, -1, 0, -1};
    std::array<int32_t, max_m * top_k> ids{};
    std::array<float, max_m * top_k> routes{};
    for (int r = 0; r < max_m; ++r) {
        ids[r * top_k] = r % 2 == 0 ? 2 : 1;
        ids[r * top_k + 1] = 0;
        ids[r * top_k + 2] = 3;
        for (int j = 0; j < top_k; ++j) routes[r * top_k + j] = (3 + (r + j) % 11) / 32.f;
        // Some tokens have no cold entries after staging/remapping.
        if (r % 7 == 6) std::fill_n(ids.data() + r * top_k, top_k, -1);
    }
    std::vector<float> x(max_m * hidden), out(x.size()), reference(x.size());
    fill_activations(x, rng);
    CpuMoeWorkspace work;
    for (auto mode : {CpuMoeMode::ParallelQ8, CpuMoeMode::ParallelF32, CpuMoeMode::ParallelQ8_1}) {
        // Also offer prepared Q8 weights to the FP32 fallback to exercise its bypass.
        const auto layout = mode == CpuMoeMode::ParallelF32 ? CpuMoeMode::ParallelQ8 : mode;
        const auto prepare = [&](CpuMoeRepackPolicy policy) {
            return CpuMoePreparedWeights{cpu_moe_prepare_weight(workers, gate, policy, layout),
                                         cpu_moe_prepare_weight(workers, up, policy, layout),
                                         cpu_moe_prepare_weight(workers, down, policy, layout)};
        };
        auto packed = prepare(CpuMoeRepackPolicy::Always);
        auto tuned = prepare(CpuMoeRepackPolicy::IfFaster);
        auto mixed = packed;
        mixed.gate.pack_prefill = false;
        mixed.down.pack_decode = false;
        for (int rows : {1, 2, 4, 16, 64}) {
            const auto run = [&](const CpuMoePreparedWeights* repacked, float* y) {
                std::fill_n(y, rows * hidden, std::numeric_limits<float>::quiet_NaN());
                return cpu_moe_accumulate_layer(&workers, work, gate, up, down, ids.data(), routes.data(), 1, host_first,
                    rows, top_k, x.data(), y, mode, false, nullptr, nullptr, mapped_slots ? mapping : nullptr, repacked);
            };
            const int expected_count = run(nullptr, reference.data());
            require(expected_count >= 2, "missing cold routes in fixture");
            for (const auto* prepared : {&packed, &mixed, &tuned}) {
                require(run(prepared, out.data()) == expected_count, "repacked routing differs");
                // The first cold job uses expert zero in the mapped fixture.
                if (mapped_slots && mode == CpuMoeMode::ParallelQ8_1) {
                    require(!work.jobs.empty(), "missing Q8_1 projection jobs");
                    const auto& job = work.jobs.front();
                    const auto first = [&](const auto& plane, const HostTensor& raw) {
                        return plane.use_packed(rows == 1) ? plane.row(0) : raw.bytes().data();
                    };
                    require(job.gate == first(prepared->gate, gate) && job.up == first(prepared->up, up) &&
                            job.down == first(prepared->down, down), "incorrect Q8_1 projection layout");
                }
                for (int i = 0; i < rows * hidden; ++i) {
                    require(std::isfinite(reference[i]), "non-finite GGUF reference");
                    equal(out[i], reference[i]);
                }
            }
        }
    }
}
void test_decode_pipeline(std::mt19937& rng) {
    constexpr int hidden = 768, inter = 256, experts = 8, top_k = 8;
    CpuWorkers workers(12);
    const auto gate = fixture({experts, 2 * inter, hidden}, DType::IQ3_XXS, rng);
    const auto down = fixture({experts, hidden, inter}, DType::Q4_K, rng);
    const CpuMoePreparedWeights prepared{cpu_moe_prepare_weight(workers, gate), {},
                                        cpu_moe_prepare_weight(workers, down)};
    std::array<int32_t, top_k> ids{};
    std::array<float, top_k> weights{};
    std::vector<float> input(hidden), serial(hidden), parallel(hidden);
    fill_activations(input, rng);
    CpuMoeWorkspace scratch;
    for (int routes : {1, 2, 5, 8, 0, 1}) {
        for (int k = 0; k < top_k; ++k) {
            ids[k] = k < routes ? (k + 3) % experts : -1;
            weights[k] = (k + 1) / 64.f;
        }
        const auto run = [&](CpuWorkers* pool, float* y, CpuMoeTraffic* traffic) {
            return cpu_moe_accumulate_layer(pool, scratch, gate, {}, down, ids.data(), weights.data(), 0,
                0, 1, top_k, input.data(), y, CpuMoeMode::ParallelQ8, false, nullptr, nullptr,
                nullptr, &prepared, traffic);
        };
        CpuMoeTraffic traffic;
        require(run(nullptr, serial.data(), nullptr) == routes, "incorrect serial decode route count");
        require(run(&workers, parallel.data(), &traffic) == routes, "incorrect pipelined decode route count");
        const auto gate_stride = prepared.gate.data ? prepared.gate.stride : row_nbytes(gate.desc.dtype, hidden);
        const auto down_stride = prepared.down.data ? prepared.down.stride : row_nbytes(down.desc.dtype, inter);
        require(traffic.tile_count == routes && traffic.weight_bytes ==
            int64_t{routes} * static_cast<int64_t>(2 * inter * gate_stride + hidden * down_stride), "incorrect decode weight scans");
        if (routes) for (int c = 0; c < hidden; ++c) equal(parallel[c], serial[c]);
    }
}

void test_native_q8_1_moe(CpuWorkers& workers) {
    constexpr int width = 256;
    HostTensor gate({1, width, width}, DType::Q4_K);
    HostTensor down({1, width, width}, DType::Q4_K);
    auto select_group = [](HostTensor& plane, int row, bool second_group) {
        BlockQ4_K block{};
        block.d = fp32_to_fp16(1.f);
        block.scales[second_group ? 1 : 0] = 1;
        block.qs[0] = second_group ? 16 : 1;
        std::memcpy(plane.storage.data() + row * sizeof(block), &block, sizeof(block));
    };
    select_group(gate, 0, false);
    select_group(gate, 32, true);
    select_group(down, 0, true);

    std::array<float, 2 * width> input{}, output{};
    std::array<int32_t, 2> ids{};
    std::array<float, 2> route_weights{1.f, 1.f};
    for (int r = 0; r < 2; ++r) {
        // The outlier is in another group, for both the input and the SwiGLU output.
        input[r * width] = 128.f;
        input[r * width + 32] = (r + 1) * 0.125f;
    }
    CpuMoeWorkspace scratch;
    for (int rows : {1, 2}) {
        const int count = cpu_moe_accumulate_layer(&workers, scratch, gate, gate, down, ids.data(),
            route_weights.data(), 0, 0, rows, 1, input.data(), output.data(), CpuMoeMode::ParallelQ8_1);
        require(count == rows, "missing native K cold expert");
        for (int r = 0; r < rows; ++r) {
            const float x = input[r * width + 32];
            const float ref = x * x / (1.f + std::exp(-x));
            require(std::abs(output[r * width] - ref) < 1e-6f,
                    "native K mixed MoE must quantize each 32-value input and SwiGLU group independently");
        }
    }
}

void test_repacked_prefill_cost() {
    CpuMoeRepackedMatrix plane;
    plane.prefill_ns = {6., 8., 11., 13.};
    require(plane.prefill_time_ns(7, 1024) == 24 * 1024., "wrong CPU full/tail cost");
}

void test_workers_dynamic(CpuWorkers& workers) {
    // Rapid back-to-back epochs verify completion-driven gate transitions
    // without stale workers racing into the next epoch.
    for (int round = 0; round < 64; ++round) {
        constexpr int n = 97;
        std::vector<int> hits(n, 0);
        workers.run(n, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) hits[static_cast<size_t>(i)] += 1;
        });
        for (int h : hits) require(h == 1, "CpuWorkers::run must visit every index exactly once");

        std::atomic<int> cursor{0};
        std::vector<int> dyn_hits(n, 0);
        workers.run_dynamic([&](int64_t worker_id, int64_t total_workers) {
            require(worker_id >= 0 && worker_id < total_workers, "invalid dynamic worker id");
            for (;;) {
                const int i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                dyn_hits[static_cast<size_t>(i)] += 1;
            }
        });
        for (int h : dyn_hits) require(h == 1, "CpuWorkers::run_dynamic must cover every task exactly once");
    }
    bool caught = false;
    try {
        workers.run(8, [](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i)
                if (i == 5) throw std::runtime_error("boom");
        });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    require(caught, "CpuWorkers::run must propagate worker exceptions");
    // Pool must remain healthy after an exception.
    std::atomic<int64_t> acc{0};
    workers.run(16, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) acc.fetch_add(i, std::memory_order_relaxed);
    });
    require(acc.load() == 120, "CpuWorkers must stay usable after exception");
}

void test_mapped_nvfp4_chunks(std::mt19937& rng) {
    const auto dot = cpu_moe_mapped_nvfp4_dot(CpuMoeMode::ParallelQ8_1);
    const auto gate_up = cpu_moe_mapped_nvfp4_gate_up_chunk(CpuMoeMode::ParallelQ8_1);
    const auto down = cpu_moe_mapped_nvfp4_down_chunk(CpuMoeMode::ParallelQ8_1);
    if (!dot || !gate_up || !down) return;

    constexpr int rows = 16;
    constexpr int cols = 256;
    constexpr int small_blocks = cols / 32;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0x28, 0x48);
    std::uniform_real_distribution<float> act_dist(-1.5f, 1.5f);

    std::vector<uint8_t> g_val(rows * (cols / 2)), u_val(rows * (cols / 2)), d_val(rows * (cols / 2));
    std::vector<uint8_t> g_scl(rows * (cols / 16)), u_scl(rows * (cols / 16)), d_scl(rows * (cols / 16));
    for (auto& b : g_val) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : u_val) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : d_val) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : g_scl) b = static_cast<uint8_t>(scale_dist(rng));
    for (auto& b : u_scl) b = static_cast<uint8_t>(scale_dist(rng));
    for (auto& b : d_scl) b = static_cast<uint8_t>(scale_dist(rng));

    std::vector<CpuQ8Small> q_in(8 * small_blocks);
    std::vector<float> f_in(cols);
    for (int t = 0; t < 8; ++t) {
        for (float& v : f_in) v = act_dist(rng);
        cpu_moe_quantize_q8_small(f_in.data(), q_in.data() + static_cast<size_t>(t) * small_blocks, cols);
    }

    const float g_glob = 0.75f, u_glob = 1.25f, d_glob = 0.9f;
    for (int nt : {1, 2, 4, 5, 8}) {
        std::vector<const CpuQ8Small*> in_ptrs(static_cast<size_t>(nt));
        std::vector<std::vector<float>> got_gu(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<std::vector<float>> got_dn(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<float*> gu_ptrs(static_cast<size_t>(nt)), dn_ptrs(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            in_ptrs[static_cast<size_t>(t)] = q_in.data() + static_cast<size_t>(t) * small_blocks;
            gu_ptrs[static_cast<size_t>(t)] = got_gu[static_cast<size_t>(t)].data();
            dn_ptrs[static_cast<size_t>(t)] = got_dn[static_cast<size_t>(t)].data();
        }
        for (bool geglu : {false, true}) {
            gate_up(g_val.data(), g_scl.data(), g_glob, u_val.data(), u_scl.data(), u_glob,
                    in_ptrs.data(), cols, nt, 0, rows, 0, geglu, 1.0f, 1.0f, gu_ptrs.data());
            for (int r = 0; r < rows; ++r) {
                for (int t = 0; t < nt; ++t) {
                    const float gv = dot(g_val.data() + static_cast<size_t>(r) * (cols / 2),
                                         g_scl.data() + static_cast<size_t>(r) * (cols / 16), g_glob, in_ptrs[t], cols);
                    const float uv = dot(u_val.data() + static_cast<size_t>(r) * (cols / 2),
                                         u_scl.data() + static_cast<size_t>(r) * (cols / 16), u_glob, in_ptrs[t], cols);
                    const float exp = geglu
                        ? (0.5f * gv) * (1.0f + std::tanh(0.7978845608f * gv * (1.0f + 0.044715f * gv * gv))) * uv
                        : (gv / (1.0f + std::exp(-gv))) * uv;
                    const float diff = std::abs(got_gu[t][r] - exp);
                    if (diff > 1e-3f * (1.0f + std::abs(exp))) {
                        throw std::runtime_error("mapped_nvfp4_gate_up_chunk mismatch vs scalar dot");
                    }
                }
            }
        }
        down(d_val.data(), d_scl.data(), d_glob, in_ptrs.data(), cols, nt, 0, rows, dn_ptrs.data());
        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < nt; ++t) {
                const float exp = dot(d_val.data() + static_cast<size_t>(r) * (cols / 2),
                                      d_scl.data() + static_cast<size_t>(r) * (cols / 16), d_glob, in_ptrs[t], cols);
                const float diff = std::abs(got_dn[t][r] - exp);
                if (diff > 1e-3f * (1.0f + std::abs(exp))) {
                    throw std::runtime_error("mapped_nvfp4_down_chunk mismatch vs scalar dot");
                }
            }
        }
    }
}

void test_block_nvfp4_chunks(std::mt19937& rng) {
    const auto dot = cpu_moe_basis_q8_dot(DType::NVFP4);
    const auto gate_up = cpu_moe_block_nvfp4_gate_up_chunk(CpuMoeMode::ParallelQ8_1);
    const auto ranked_gate_up = cpu_moe_block_nvfp4_ranked_gate_up(CpuMoeMode::ParallelQ8_1);
    const auto mapped_ranked = cpu_moe_ranked_gate_up(CpuMoeMode::ParallelQ8_1);
    const auto down = cpu_moe_block_nvfp4_down_chunk(CpuMoeMode::ParallelQ8_1);
    if (!dot || !gate_up || !ranked_gate_up || !mapped_ranked || !down) return;

    constexpr int rows = 16;
    constexpr int cols = 256;
    constexpr int nb = cols / 64;
    constexpr size_t row_bytes = static_cast<size_t>(nb) * 36;
    constexpr int small_blocks = cols / 32;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0x28, 0x48);
    std::uniform_real_distribution<float> act_dist(-1.5f, 1.5f);

    auto make_blocks = [&]() {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * row_bytes);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = buf.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 36;
                for (int g = 0; g < 4; ++g) blk[g] = static_cast<uint8_t>(scale_dist(rng));
                for (int i = 4; i < 36; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
        return buf;
    };
    auto unpack_to_mapped = [&](const std::vector<uint8_t>& blk_buf,
                                std::vector<uint8_t>& vals, std::vector<uint8_t>& scales) {
        vals.assign(static_cast<size_t>(rows) * (cols / 2), 0);
        scales.assign(static_cast<size_t>(rows) * (cols / 16), 0);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = blk_buf.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 36;
                uint8_t* sv = scales.data() + static_cast<size_t>(r) * (cols / 16) + static_cast<size_t>(b) * 4;
                uint8_t* vv = vals.data() + static_cast<size_t>(r) * (cols / 2) + static_cast<size_t>(b) * 32;
                for (int g = 0; g < 4; ++g) {
                    sv[g] = blk[g];
                    const uint8_t* gb = blk + 4 + g * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t lo0 = gb[j] & 0x0Fu;
                        const uint8_t hi0 = (gb[j] >> 4) & 0x0Fu;
                        // BlockNvfp4 stores elements 0..7 in low nibbles and 8..15 in high nibbles.
                        const int elem_lo = j;
                        const int elem_hi = j + 8;
                        auto set_nib = [&](int e, uint8_t nib) {
                            uint8_t& dst = vv[g * 8 + (e >> 1)];
                            if ((e & 1) == 0) dst = static_cast<uint8_t>((dst & 0xF0u) | nib);
                            else dst = static_cast<uint8_t>((dst & 0x0Fu) | (nib << 4));
                        };
                        set_nib(elem_lo, lo0);
                        set_nib(elem_hi, hi0);
                    }
                }
            }
        }
    };
    const auto g_blk = make_blocks();
    const auto u_blk = make_blocks();
    const auto d_blk = make_blocks();
    std::vector<uint8_t> g_vals, g_scales, u_vals, u_scales;
    unpack_to_mapped(g_blk, g_vals, g_scales);
    unpack_to_mapped(u_blk, u_vals, u_scales);

    std::vector<CpuQ8Small> q_in(8 * small_blocks);
    std::vector<float> f_in(cols);
    for (int t = 0; t < 8; ++t) {
        for (float& v : f_in) v = act_dist(rng);
        cpu_moe_quantize_q8_small(f_in.data(), q_in.data() + static_cast<size_t>(t) * small_blocks, cols);
    }

    for (int nt : {1, 2, 4, 5, 8}) {
        std::vector<const CpuQ8Small*> in_ptrs(static_cast<size_t>(nt));
        std::vector<std::vector<float>> got_gu(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<std::vector<float>> got_rk(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<std::vector<float>> exp_rk(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<std::vector<float>> got_dn(static_cast<size_t>(nt), std::vector<float>(rows, 0.f));
        std::vector<float*> gu_ptrs(static_cast<size_t>(nt)), rk_ptrs(static_cast<size_t>(nt)),
                            exp_rk_ptrs(static_cast<size_t>(nt)), dn_ptrs(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            in_ptrs[static_cast<size_t>(t)] = q_in.data() + static_cast<size_t>(t) * small_blocks;
            gu_ptrs[static_cast<size_t>(t)] = got_gu[static_cast<size_t>(t)].data();
            rk_ptrs[static_cast<size_t>(t)] = got_rk[static_cast<size_t>(t)].data();
            exp_rk_ptrs[static_cast<size_t>(t)] = exp_rk[static_cast<size_t>(t)].data();
            dn_ptrs[static_cast<size_t>(t)] = got_dn[static_cast<size_t>(t)].data();
        }
        for (bool geglu : {false, true}) {
            gate_up(g_blk.data(), u_blk.data(), in_ptrs.data(), cols, nt, 0, rows,
                    geglu, 0.85f, 1.15f, gu_ptrs.data());
            ranked_gate_up(g_blk.data(), u_blk.data(), in_ptrs.data(), cols, nt, 0, rows,
                           geglu, 0.85f, 1.15f, rk_ptrs.data());
            mapped_ranked(g_vals.data(), g_scales.data(), 1.0f,
                          u_vals.data(), u_scales.data(), 1.0f,
                          in_ptrs.data(), cols, nt, 0, rows, 0,
                          geglu, 0.85f, 1.15f, exp_rk_ptrs.data());
            for (int r = 0; r < rows; ++r) {
                for (int t = 0; t < nt; ++t) {
                    if (got_rk[t][r] != exp_rk[t][r]) {
                        throw std::runtime_error("block_nvfp4_ranked_gate_up mismatch vs mapped_ranked_gate_up");
                    }
                    const float gv = 0.85f * dot(g_blk.data() + static_cast<size_t>(r) * row_bytes, in_ptrs[t], cols);
                    const float uv = 1.15f * dot(u_blk.data() + static_cast<size_t>(r) * row_bytes, in_ptrs[t], cols);
                    const float exp = geglu
                        ? (0.5f * gv) * (1.0f + std::tanh(0.7978845608f * gv * (1.0f + 0.044715f * gv * gv))) * uv
                        : (gv / (1.0f + std::exp(-gv))) * uv;
                    const float diff = std::abs(got_gu[t][r] - exp);
                    if (diff > 1e-3f * (1.0f + std::abs(exp))) {
                        throw std::runtime_error("block_nvfp4_gate_up_chunk mismatch vs scalar dot");
                    }
                }
            }
        }
        down(d_blk.data(), in_ptrs.data(), cols, nt, 0, rows, dn_ptrs.data());
        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < nt; ++t) {
                const float exp = dot(d_blk.data() + static_cast<size_t>(r) * row_bytes, in_ptrs[t], cols);
                const float diff = std::abs(got_dn[t][r] - exp);
                if (diff > 1e-3f * (1.0f + std::abs(exp))) {
                    throw std::runtime_error("block_nvfp4_down_chunk mismatch vs scalar dot");
                }
            }
        }
    }
}

void benchmark(int threads) {
    CpuWorkers workers(threads, true);
    constexpr int n = 8192, k = 4096, max_m = 32;
    std::mt19937 rng(4217);
    std::vector<float> x(max_m * k), output(max_m * n);
    fill_activations(x, rng);
    std::cout << "CPU projection benchmark: workers=" << workers.count() << " N=" << n << " K=" << k
              << " (median of 7, activation quantization excluded)\n"
              << "dtype M path ms weight-GB/s GFLOP/s vs-repacked-GEMV\n";
    for (auto type : {DType::IQ3_XXS, DType::Q3_K, DType::Q4_K}) {
        const auto raw = fixture({n, k}, type, rng);
        const auto packed = cpu_moe_prepare_weight(workers, raw);
        require(packed.data != nullptr, "No SIMD repack support on benchmark host");
        with_projection(type, k, [&]<class Q>(Projection<Q> p) {
            const auto packed_dot = p.dot(type, CpuMoeRepackIsa::Auto);
            const auto packed_rows = p.rows(type, CpuMoeRepackIsa::Auto);
            std::vector<Q> q(max_m * p.blocks);
            std::vector<const Q*> inputs(max_m);
            for (int r = 0; r < max_m; ++r) {
                auto* dst = q.data() + r * p.blocks;
                p.quantize(x.data() + r * k, dst, k);
                inputs[r] = dst;
            }
            for (int m : {16, 32}) {
                using Clock = std::chrono::steady_clock;
                const auto raw_stride = row_nbytes(type, k);
                const auto run = [&](int path) {
                    if (path == 0) project(workers, packed.data.get(), packed.stride, inputs, m, n, k, packed_dot, nullptr, output.data());
                    else if (path == 1) project(workers, packed.data.get(), packed.stride, inputs, m, n, k, packed_dot, packed_rows, output.data());
                    else project(workers, raw.bytes().data(), raw_stride, inputs, m, n, k, p.raw_dot, p.raw_rows, output.data());
                };
                constexpr std::array paths{"repacked-GEMV", "repacked-GEMM", "raw-GEMM"};
                std::array<std::array<double, 7>, paths.size()> times{};
                for (int path = 0; path < 3; ++path) run(path);
                for (int pass = 0; pass < 7; ++pass) for (int j = 0; j < 3; ++j) {
                    const int path = (pass + j) % 3;
                    const auto start = Clock::now();
                    run(path);
                    times[path][pass] = std::chrono::duration<double>(Clock::now() - start).count();
                }
                for (auto& samples : times) std::sort(samples.begin(), samples.end());
                for (int path = 0; path < 3; ++path) {
                    const double seconds = times[path][3];
                    // Logical bytes of weights scanned per tile, not DDR bus traffic.
                    const auto bytes = n * (path == 2 ? raw_stride : packed.stride) * (path == 0 ? m : m / tile_rows);
                    std::cout << dtype_name(type) << ' ' << m << ' ' << paths[path] << ' '
                              << std::fixed << std::setprecision(2) << seconds * 1000 << ' ' << bytes / seconds / 1e9 << ' '
                              << 2.0 * m * n * k / seconds / 1e9 << ' ' << times[0][3] / seconds << "x\n";
                }
            }
        });
    }
}
void test_partial_l2_gguf_fallback(CpuWorkers& workers, std::mt19937& rng) {
    constexpr int E = 4, hidden = 256, inter = 256, rows = 2, top_k = 2;
    auto gate = fixture({E, inter, hidden}, DType::Q4_K, rng);
    auto up = fixture({E, inter, hidden}, DType::Q4_K, rng);
    auto down = fixture({E, hidden, inter}, DType::Q4_K, rng);
    const size_t unit_g = gate.bytes().size() / static_cast<size_t>(E);
    const size_t unit_u = up.bytes().size() / static_cast<size_t>(E);
    const size_t unit_d = down.bytes().size() / static_cast<size_t>(E);

    std::vector<float> x(rows * hidden), out_ref(rows * hidden, 0.f), out_partial(rows * hidden, 0.f);
    fill_activations(x, rng);
    const std::array<int32_t, rows * top_k> routes{0, 2, 1, 3};
    const std::array<float, rows * top_k> weights{0.6f, 0.4f, 0.7f, 0.3f};
    const std::array<int32_t, E> mapping{-1, -1, -1, -1};

    CpuMoeWorkspace ws;
    const int ref_cold = cpu_moe_accumulate_layer(
        &workers, ws, gate, up, down, routes.data(), weights.data(), 0, 0, rows, top_k,
        x.data(), out_ref.data(), CpuMoeMode::ParallelQ8_1, false, nullptr, nullptr, mapping.data());

    // Pin ONLY experts 0 and 3 in L2 slabs; experts 1 and 2 must fall back cleanly to raw HostTensor.
    std::vector<uint8_t> g_slab(2 * unit_g), u_slab(2 * unit_u), d_slab(2 * unit_d);
    std::memcpy(g_slab.data(), gate.bytes().data() + 0 * unit_g, unit_g);
    std::memcpy(u_slab.data(), up.bytes().data() + 0 * unit_u, unit_u);
    std::memcpy(d_slab.data(), down.bytes().data() + 0 * unit_d, unit_d);
    std::memcpy(g_slab.data() + unit_g, gate.bytes().data() + 3 * unit_g, unit_g);
    std::memcpy(u_slab.data() + unit_u, up.bytes().data() + 3 * unit_u, unit_u);
    std::memcpy(d_slab.data() + unit_d, down.bytes().data() + 3 * unit_d, unit_d);

    std::array<const uint8_t*, 2> g_ptrs{g_slab.data(), g_slab.data() + unit_g};
    std::array<const uint8_t*, 2> u_ptrs{u_slab.data(), u_slab.data() + unit_u};
    std::array<const uint8_t*, 2> d_ptrs{d_slab.data(), d_slab.data() + unit_d};
    std::array<int32_t, E> e2l2{0, -1, -1, 1};
    CpuMoeL2Slabs l2s{};
    l2s.slab_slots = 1;
    l2s.unit_gate = unit_g;
    l2s.unit_up = unit_u;
    l2s.unit_down = unit_d;
    l2s.gate_slabs = g_ptrs;
    l2s.up_slabs = u_ptrs;
    l2s.down_slabs = d_ptrs;
    l2s.expert_to_l2_slot = e2l2.data();
    l2s.num_experts = E;

    const int partial_cold = cpu_moe_accumulate_layer(
        &workers, ws, gate, up, down, routes.data(), weights.data(), 0, 0, rows, top_k,
        x.data(), out_partial.data(), CpuMoeMode::ParallelQ8_1, false, nullptr, nullptr, mapping.data(),
        nullptr, nullptr, {}, &l2s);
    if (partial_cold != ref_cold || partial_cold != rows * top_k)
        throw std::runtime_error("Partial GGUF L2 fallback dropped unpinned experts");
    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (std::abs(out_partial[i] - out_ref[i]) > 1e-5f * (1.0f + std::abs(out_ref[i])))
            throw std::runtime_error("Partial GGUF L2 fallback numerical mismatch");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "--bench") {
            benchmark(argc > 2 ? std::stoi(argv[2]) : 0);
            return 0;
        }
        fusionrt::test::check_moe_window_layout();
        CpuWorkers workers(3);
        std::mt19937 rng(601);
        for (auto type : formats) {
            for (int cols : {256, 768, 2048}) test_dots(workers, rng, type, cols);
            test_gemm(workers, rng, type);
        }
        test_native_q8_1_moe(workers);
        test_repacked_prefill_cost();
        test_workers_dynamic(workers);
        test_mapped_nvfp4_chunks(rng);
        test_block_nvfp4_chunks(rng);
        test_decode_pipeline(rng);
        test_layer(workers, rng, true, false, DType::IQ3_XXS, DType::IQ3_XXS, DType::IQ4_XS);
        test_layer(workers, rng, false, true, DType::IQ3_XXS, DType::Q4_K, DType::IQ4_XS);
        test_layer(workers, rng, false, true, DType::IQ3_XXS, DType::IQ3_XXS, DType::IQ3_S);
        test_layer(workers, rng, false, true, DType::IQ4_XS, DType::IQ4_XS, DType::Q5_K);
        test_partial_l2_gguf_fallback(workers, rng);
        std::cout << "CPU repack parity: AVX2=" << (cpu_moe_repacked_q8_dot(DType::Q4_K, CpuMoeRepackIsa::Avx2) != nullptr)
                  << " VNNI=" << (cpu_moe_repacked_q8_dot(DType::Q4_K, CpuMoeRepackIsa::Vnni) != nullptr)
                  << "\nALL TESTS PASSED!\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
