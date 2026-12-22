#include "../src/models/cuda_memory_budget.h"
#include "../src/core/host_pin_budget.h"
#include "../src/core/unified_cost_planner.h"
#include "../src/io/direct_mapped_reader.h"
#include "../src/models/cuda_dma_coalesce.h"
#include "../src/models/cuda_elastic_pinned_l2.h"
#include "../src/models/expert_store.h"
#include "../src/cuda/qwen4_prefill_policy.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using fusionrt::DType;
using namespace fusionrt::fit_offload;

namespace {
constexpr size_t MiB = 1024 * 1024;
constexpr auto unlimited = std::numeric_limits<size_t>::max();

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void cold_expert_sweeps() {
    const auto choose = [](int rows, int suffix, int room, int baseline = 24576) {
        int selected = baseline;
        fusionrt::qwen4_prefill::try_wider_sweep(rows, baseline, 8192, 1024, 2048, suffix,
            [&](int width) {
                if (width > room) return false;
                selected = width;
                return true;
            });
        return selected;
    };
    require(choose(65536, 0, 32768) == 32768 && choose(130048, 4096, 32768) == 32768,
            "Avoid extra cold-bank scans for long prompts");
    require(choose(130048, 4096, 30000) == 26624,
            "On a smaller pool retry only a frame that saves a full pass");
    require(choose(65536, 0, 32767) == 24576 && choose(65536, 0, 65536, 24575) == 24575,
            "Insufficient headroom or a partial baseline tile must preserve the old schedule");
    require(choose(50176, 0, 32768) == 24576 && choose(65536, 16385, 32768) == 24576 &&
            choose(65536, -1, 32768) == 24576 && choose(49152, 0, 32768) == 24576,
            "Preserve untiled tails, draft observations and existing two-pass plans");
}

void fully_resident_and_boundaries() {
    constexpr std::array<size_t, 4> layers{30, 40, 20, 50};
    Budget b{200, unlimited, 20, 10, 30, true};
    auto p = plan(b, layers);
    require(p.fits && p.resident_layers == 4 && p.resident_weights == 160 && p.window_bytes == 0 &&
            p.device_bytes == 200, "Exact budget should keep every layer on the GPU");
    --b.device_bytes;
    p = plan(b, layers);
    require(p.fits && p.resident_layers == 1 && p.slots == std::array<size_t, 2>{50, 20} && p.device_bytes == 160,
            "Pipeline must budget the largest payload in each alternating slot");
    const auto ordered = plan(b, layers, false);
    require(ordered.resident_layers == 2 && ordered.slots == std::array<size_t, 2>{50, 0} &&
            ordered.device_bytes == 180, "A device without overlap gets one window and the largest feasible prefix");
    for (size_t i = p.resident_layers; i < layers.size(); ++i)
        require(layers[i] <= p.slots[slot_for(i, p.resident_layers, true)], "Layer must fit its assigned slot");
    require(slot_for(1, 1, true) == 0 && slot_for(2, 1, true) == 1 && slot_for(3, 1, true) == 0 &&
            slot_for(2, 1, false) == 0, "Alternate slots relative to the resident prefix, not the model layer number");
    b.device_bytes = 110;
    p = plan(b, layers);
    require(p.fits && p.resident_layers == 0 && p.slots == std::array<size_t, 2>{50, 0} &&
            p.window_bytes == 50 && p.minimum_device_bytes == 110,
            "Zero resident trunk layers still require one reusable window");
    --b.device_bytes;
    p = plan(b, layers);
    require(!p.fits && p.minimum_device_bytes == 110, "One byte below the minimum must reject");
    const auto message = failure_message(b, p);
    require(message.find("110 device bytes") != std::string::npos &&
            message.find("109 available") != std::string::npos && message.find("reduce context") != std::string::npos,
            "Low-VRAM error should report both byte counts and remediation");
}

void live_residency_headroom() {
    constexpr auto GiB = size_t{1} << 30;
    constexpr WddmMemory wddm{12 * GiB, 768 * MiB};
    constexpr auto cuda_free = 11 * GiB;
    require(residency_headroom(cuda_free, wddm, 0) == cuda_free,
            "Honor CUDA free when it is below DXGI headroom");
    require(residency_headroom(12 * GiB, wddm, 0) == 12 * GiB - 768 * MiB,
            "Raw DXGI headroom excludes usage but does not include the residency cushion");
    require(residency_headroom(12 * GiB, {WddmMemory{12 * GiB, 13 * GiB}}, GiB / 2) == 0,
            "Reclaim first reduces existing over-budget usage");
    require(residency_headroom(cuda_free, wddm, 256 * MiB) == cuda_free + 256 * MiB,
            "Reclaimable allocations must be credited exactly once per measurement");
    const fusionrt::CudaMemoryBudget measured{cuda_free, 12 * GiB, wddm, true};
    require(measured.profile_headroom(3100, 128 * MiB, 256 * MiB) == 2460 * MiB,
            "A low profile cap must include WDDM process usage net of releasable allocations");
    require(measured.profile_headroom(3100, 640 * MiB, 512 * MiB) == 2588 * MiB,
            "Known resident allocations set a floor when WDDM residency lags");
    require(measured.static_reserve(true) > 0 && measured.static_reserve(true) <= measured.static_reserve(false),
            "Measured elastic WDDM must keep a positive cushion without exceeding static reserve");
    const fusionrt::CudaMemoryBudget tiny{64 * MiB, 64 * MiB, WddmMemory{GiB, 0}, true};
    require(tiny.static_reserve(true) <= tiny.budget(), "Reserve must fit within the physical cap");
    const fusionrt::CudaMemoryBudget no_dxgi{cuda_free, 12 * GiB, std::nullopt, true};
    require(no_dxgi.headroom() == cuda_free && no_dxgi.static_reserve(true) > 0,
            "WDDM must remain conservative when DXGI is unavailable");
    const fusionrt::CudaMemoryBudget native{cuda_free, 12 * GiB, std::nullopt, false};
    require(native.static_reserve(true) == 0 && native.headroom() == cuda_free,
            "Non-WDDM devices use physical CUDA headroom");

    auto physical = measured;
    physical.nvml_free = 10 * GiB;
    require(physical.headroom() == 10 * GiB && physical.headroom(256 * MiB) == 10 * GiB + 256 * MiB,
            "Honor the physical free limit and credit reclaimed resident memory just once");
    require(physical.headroom(GiB) == 10 * GiB + wddm.usage,
            "Do not credit physical reclaim beyond the measured process usage");

    physical.nvml_free = 12 * GiB;
    require(physical.headroom() == cuda_free, "NVML must not override a tighter CUDA limit");
    physical.free = 12 * GiB;
    require(physical.headroom() == wddm.budget - wddm.usage, "Honor a tighter per-process DXGI limit");
    physical.nvml_free = 0;
    require(physical.headroom() == 0, "Zero physical free is not an unavailable sample");

    constexpr size_t pending_kv = 100 * MiB;
    auto scoped = physical;
    scoped.nvml_free = 3 * GiB;
    const auto needed = scoped.static_reserve(true) + scoped.graph_reserve() + pending_kv;
    scoped.wddm->usage = scoped.wddm->budget + 35 * MiB;
    const auto transient = scoped.room_for(8 * MiB + scoped.graph_reserve() + kRuntimeHeadroom);
    require(transient.yield_bytes == 43 * MiB + scoped.graph_reserve() + kRuntimeHeadroom &&
            !transient.grow_bytes, "An image must also make room for outstanding WDDM debt and live reservations");
    auto room = scoped.expert_room(true, true, pending_kv);
    require(room.yield_bytes == needed + 35 * MiB && !room.grow_bytes,
            "Return the live budget overage as well as the upcoming graph and KV bytes");
    scoped.wddm->usage = scoped.wddm->budget - needed - 7 * MiB;
    room = scoped.expert_room(true, true, pending_kv);
    require(!room.yield_bytes && room.grow_bytes == 7 * MiB,
            "Only grow complete expert slots from available space");
    room = scoped.expert_room(true, false, pending_kv);
    require(!room.yield_bytes && room.grow_bytes == 7 * MiB + scoped.graph_reserve(),
            "Eager requests need no graph workspace");
    physical.nvml_free = physical.static_reserve(true) + physical.graph_reserve() + pending_kv;
    require(physical.has_graph_headroom(true, pending_kv) &&
            physical.expert_room(true, true, pending_kv).yield_bytes == 0,
            "Allow capture at the exact reserve boundary");
    --*physical.nvml_free;
    require(physical.expert_room(true, true, pending_kv).yield_bytes == 1 &&
            !physical.has_graph_headroom(true, pending_kv) && physical.has_graph_headroom(true, pending_kv - 1),
            "Count committed KV growth before allowing capture");
    require(!tiny.has_graph_headroom(true) && native.has_graph_headroom(true),
            "WDDM fallback still guards capture; native CUDA is unaffected");

    physical.nvml_free = 640 * MiB;
    constexpr std::array<size_t, 3> layers{150 * MiB, 180 * MiB, 120 * MiB};
    Budget dense{physical.headroom() - physical.static_reserve(true), unlimited, 32 * MiB, 28 * MiB, 2 * MiB, true};
    require(plan(dense, layers).resident_layers < layers.size(), "The usual cushion would force streaming");
    dense.device_bytes = physical.tight_eager_headroom();
    const auto eager = plan(dense, layers);
    require(eager.fits && eager.resident_layers == layers.size() && eager.device_bytes == dense.device_bytes,
            "Keep the entire trunk resident when it fits with the tight eager runtime margin");
    physical.nvml_free = *physical.nvml_free - eager.device_bytes;
    require(!physical.has_graph_headroom(true), "The tight eager fit must not permit capture");
    require(no_dxgi.tight_eager_headroom() == 0 && measured.tight_eager_headroom() == 0,
            "Do not relax placement without a system-wide physical sample");
}

void moe_long_kv_and_graph_budget() {
    using namespace fusionrt;
    constexpr size_t GiB = 1024 * MiB;
    constexpr size_t fixed = 2 * GiB;
    const auto page = 12 * kv_page_bytes(DType::K8V4, 128, 4, 256, false);
    const auto kv = kv_commitment(page, 0, 1 + (31800 - 1) / 128);
    const auto short_kv = kv_commitment(page, 0, 1);
    std::array<MoeLayerCost, 4> layers;
    for (auto& layer : layers) {
        layer.experts = 16;
        layer.hidden = 2048;
        layer.top_k = 4;
        layer.expert_tensor_bytes = {8 * MiB, 8 * MiB, 8 * MiB};
    }
    const auto expected = 2 * layers[0].gpu_bytes(16) + layers[0].gpu_bytes(8);
    CudaMemoryBudget memory{12 * GiB, 12 * GiB, WddmMemory{12 * GiB, 0}, true};
    const auto graph = memory.graph_reserve();
    const auto capacity = fixed + kv + expected + graph + kRuntimeHeadroom;
    memory.nvml_free = capacity;
    *memory.nvml_free += memory.static_reserve(true);
    const auto available = memory.headroom() - memory.static_reserve(true);
    const CostHardware hw{.hbm_bw_gbps = 1000., .cpu_q4_gemv_gbps = 20., .pcie_h2d_gbps = 32.,
                          .pcie_latency_us = 2.};
    const auto placed = [&](size_t active_kv, size_t capture) {
        const auto budget = cuda_moe_device_budget(available, fixed, active_kv, capture, kRuntimeHeadroom);
        require(budget.fits && budget.graph_bytes == capture, "Mandatory placement and requested graph reserve fit");
        return select_moe_placement(layers, budget.expert_bytes, hw, 200.);
    };
    const auto long_context = placed(kv, graph);
    size_t placed_bytes = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        const int experts = long_context.gpu_experts.at(i);
        require(experts >= 0 && experts <= layers[i].experts, "Placed an impossible expert count");
        placed_bytes += layers[i].gpu_bytes(experts);
    }
    require(placed_bytes > 0 && placed_bytes <= expected, "Long KV and capture must leave only the remaining expert budget");
    const auto count = [](const MoePlacement& plan) {
        return std::accumulate(plan.gpu_experts.begin(), plan.gpu_experts.end(), 0);
    };
    require(count(placed(short_kv, graph)) > count(long_context) && count(placed(kv, 0)) > count(long_context),
            "Removing either reservation must allow more experts");

    // An in-flight graph can be recaptured both before and after the committed
    // KV pages become resident, even after spending the runtime growth margin.
    *memory.nvml_free -= fixed + placed_bytes + kRuntimeHeadroom;
    require(memory.has_graph_headroom(true, kv), "Capture guard must agree with placement before KV growth");
    *memory.nvml_free -= kv;
    require(memory.has_graph_headroom(true), "Capture guard must agree with placement at full active KV");
    const auto tight = cuda_moe_device_budget(fixed + kv + graph - 1, fixed, kv, graph, kRuntimeHeadroom);
    require(tight.fits && !tight.graph_bytes && tight.expert_bytes == graph - 1,
            "Only the optional graph can be dropped when mandatory placement still fits");
    const auto no_experts = cuda_moe_device_budget(fixed + kv + graph + 1, fixed, kv, graph, kRuntimeHeadroom);
    require(no_experts.fits && no_experts.graph_bytes == graph && no_experts.graph_growth_bytes == 1 &&
            !no_experts.expert_bytes, "Prioritize capture over optional experts when the growth cushion is small");
    require(!cuda_moe_device_budget(fixed + kv - 1, fixed, kv, graph, kRuntimeHeadroom).fits,
            "Do not size experts if mandatory long KV cannot fit");
}

void heterogeneous_moe_placement() {
    using namespace fusionrt;
    // Representative mixed-quantization MoE pair: 1.69 MiB (NVFP4) vs 3.09 MiB (FP8).
    const size_t small_gate = 1126 * 1024, small_down = 605 * 1024;  // 1731 KiB ~ 1.69 MiB
    const size_t large_gate = 2109 * 1024, large_down = 1055 * 1024;  // 3164 KiB ~ 3.09 MiB
    const std::array<MoeLayerCost, 2> base_layers{{
        {16, 2, 2048, {small_gate, 0, small_down}, true, 0.0},
        {16, 2, 2048, {large_gate, 0, large_down}, true, 0.0},
    }};
    const CostHardware hw{.hbm_bw_gbps = 1000., .cpu_q4_gemv_gbps = 33., .pcie_h2d_gbps = 25.,
                          .pcie_latency_us = 2.};
    constexpr double dispatch_us = 50.0;

    const std::array<double, 16> steep_freq{100., 50., 25., 12., 6., 3., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.};
    const std::array<double, 16> flat_freq{1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.};
    const std::array<double, 16> zipf_freq{16., 8., 5.3, 4., 3.2, 2.7, 2.3, 2., 1.8, 1.6, 1.5, 1.3, 1.2, 1.1, 1.05, 1.};

    const auto total_bytes = [](std::span<const MoeLayerCost> layers, const MoePlacement& p) {
        size_t sum = 0;
        for (size_t i = 0; i < layers.size(); ++i) sum += layers[i].gpu_bytes(p.gpu_experts[i]);
        return sum;
    };

    // (a) Strictly stays within budget across heterogeneous sizes and both balanced modes.
    for (const bool balanced : {false, true}) {
        const std::array<MoeLayerHeat, 2> heat{MoeLayerHeat{steep_freq}, MoeLayerHeat{flat_freq}};
        for (const size_t avail : {size_t{0}, base_layers[0].gpu_bytes(1) - 1,
                                   base_layers[0].gpu_bytes(3) + base_layers[1].gpu_bytes(1) + 777,
                                   base_layers[0].gpu_bytes(6) + base_layers[1].gpu_bytes(3) + 13}) {
            const auto p = select_moe_placement(base_layers, avail, hw, dispatch_us, heat, balanced);
            require(total_bytes(base_layers, p) <= avail,
                    "Heterogeneous MoE placement must strictly stay within VRAM budget");
        }
    }

    // (b) Steeper-heat / higher-marginal-us-per-byte layer receives more slots in both directions.
    const size_t mid_budget = base_layers[0].gpu_bytes(2) + base_layers[1].gpu_bytes(3);
    const std::array<MoeLayerHeat, 2> small_steep{MoeLayerHeat{steep_freq}, MoeLayerHeat{flat_freq}};
    const std::array<MoeLayerHeat, 2> large_steep{MoeLayerHeat{flat_freq}, MoeLayerHeat{steep_freq}};
    const auto p_small = select_moe_placement(base_layers, mid_budget, hw, dispatch_us, small_steep, false);
    const auto p_large = select_moe_placement(base_layers, mid_budget, hw, dispatch_us, large_steep, false);
    require(total_bytes(base_layers, p_small) <= mid_budget &&
            total_bytes(base_layers, p_large) <= mid_budget,
            "Heat-skewed heterogeneous placements must fit within budget");
    require(p_small.gpu_experts[0] > p_small.gpu_experts[1],
            "Small steep-heat layer must receive more slots than large flat-heat layer");
    require(p_large.gpu_experts[1] > p_large.gpu_experts[0],
            "Large steep-heat layer must receive more slots than small flat-heat layer");

    // (c) Per-layer cpu_gbps: 0.0 matches hw.cpu_q4_gemv_gbps, and slower CPU draws more VRAM slots.
    const std::array<MoeLayerHeat, 2> equal_heat{MoeLayerHeat{zipf_freq}, MoeLayerHeat{zipf_freq}};
    auto explicit_bw = base_layers;
    explicit_bw[0].cpu_gbps = hw.cpu_q4_gemv_gbps;
    explicit_bw[1].cpu_gbps = hw.cpu_q4_gemv_gbps;
    const auto p_def = select_moe_placement(base_layers, mid_budget, hw, dispatch_us, equal_heat, false);
    const auto p_exp = select_moe_placement(explicit_bw, mid_budget, hw, dispatch_us, equal_heat, false);
    require(p_def.gpu_experts == p_exp.gpu_experts && p_def.choice == p_exp.choice &&
            p_def.candidate_us == p_exp.candidate_us,
            "Default cpu_gbps=0 must match explicit hw.cpu_q4_gemv_gbps");

    auto slow_small = base_layers;
    slow_small[0].cpu_gbps = 8.0;
    slow_small[1].cpu_gbps = 33.0;
    auto slow_large = base_layers;
    slow_large[0].cpu_gbps = 33.0;
    slow_large[1].cpu_gbps = 8.0;
    const size_t bw_budget = base_layers[0].gpu_bytes(2) + base_layers[1].gpu_bytes(4);
    const auto p_slow_small = select_moe_placement(slow_small, bw_budget, hw, dispatch_us, equal_heat, false);
    const auto p_slow_large = select_moe_placement(slow_large, bw_budget, hw, dispatch_us, equal_heat, false);
    require(total_bytes(slow_small, p_slow_small) <= bw_budget &&
            total_bytes(slow_large, p_slow_large) <= bw_budget,
            "Per-layer cpu_gbps placements must fit within budget");
    require(p_slow_small.gpu_experts[0] > p_slow_large.gpu_experts[0] &&
            p_slow_large.gpu_experts[1] > p_slow_small.gpu_experts[1],
            "Slower per-layer cpu_gbps must shift VRAM slots toward the slower-CPU layer");
}

void mixed_27b_like_window() {
    // Synthetic 64-layer hybrid layout with a measured WDDM-like effective budget.
    // The per-layer costs are deliberately heterogeneous, not copied from a model.
    std::array<size_t, 64> layers{};
    for (size_t i = 0; i < layers.size(); ++i) layers[i] = (126 + (i % 4 == 3 ? 22 : 0) + i % 3) * MiB;
    const auto total = std::accumulate(layers.begin(), layers.end(), size_t{0});
    constexpr size_t ssm = 130 * MiB;
    const auto reserve = kRuntimeHeadroom + ssm;
    const auto available = [&](size_t usage) {
        const fusionrt::CudaMemoryBudget memory{11'650'000'000ULL, 12'800'000'000ULL,
            WddmMemory{12'200'000'000ULL, usage}, true};
        return memory.headroom() - memory.static_reserve(true) - reserve;
    };
    Budget b{available(530 * MiB), unlimited, 9'671'149'824ULL - total - ssm, ssm,
             kv_commitment(16 * kv_page_bytes(DType::K8V4, 128, 4, 256, false), 0, 250), true};
    require(plan(b, layers).resident_layers == layers.size(),
            "Keep all layers resident when weights, KV, and both reserves fit");
    b.device_bytes = available(1040 * MiB);
    const auto p = plan(b, layers);
    require(p.fits && p.resident_layers > 0 && p.resident_layers < layers.size() && p.slots[1],
            "A shrinking DXGI budget must produce a mixed plan");
    std::array<size_t, 2> slots{};
    for (size_t i = p.resident_layers; i < layers.size(); ++i) {
        auto& slot = slots[slot_for(i, p.resident_layers, true)];
        slot = std::max(slot, layers[i]);
    }
    require(p.slots == slots && p.device_bytes == p.resident_weights + p.window_bytes + b.session_bytes + b.kv_bytes &&
            p.device_bytes <= b.device_bytes, "Mixed plan must charge both windows and the full state commitment");
    require(plan(b, layers, false).resident_layers >= p.resident_layers,
            "Overlapping transfers may require trading a layer of residency for staging space");
    b.kv_bytes = kv_commitment(16 * kv_page_bytes(DType::F16, 128, 4, 256, false), 0, 250);
    require(plan(b, layers).resident_layers < p.resident_layers, "Larger KV should leave space for fewer resident layers");
    b.kv_bytes = kv_commitment(17 * kv_page_bytes(DType::Q8_0, 128, 4, 256, false), 0, 1);
    const auto before_mtp = plan(b, layers);
    require(before_mtp.resident_layers == layers.size(), "Short active KV should leave room for the full trunk");
    b.shared_weights += b.device_bytes - before_mtp.device_bytes + 1;  // Pinned NextN block and head.
    const auto mtp = plan(b, layers);
    require(mtp.fits && mtp.window_bytes > 0 && mtp.resident_weights == b.shared_weights +
            std::accumulate(layers.begin(), layers.begin() + mtp.resident_layers, size_t{0}),
            "Integrated NextN is charged outside the streamed trunk");
}

void kv_types_and_rounding() {
    constexpr int tokens = 128, heads = 4, dim = 256;
    for (const auto [type, bytes_per_32] : std::array<std::pair<DType, int>, 7>{{
             {DType::F32, 256}, {DType::F16, 128}, {DType::BF16, 128}, {DType::F8_E4M3, 64},
             {DType::Q8_0, 68}, {DType::K8V4, 52}, {DType::K4V4, 36}}}) {
        require(kv_page_bytes(type, tokens, heads, dim, false) == tokens * heads * dim / 32 * bytes_per_32,
                "KV page must include both keys and values in the selected dtype");
    }
    constexpr int latent_dim = 576;
    require(kv_page_bytes(DType::Q8_0, tokens, 1, latent_dim, true) == tokens * latent_dim / 32 * 34,
            "MLA pays for one latent, not two projected K/V matrices");
    const auto page = kv_page_bytes(DType::K8V4, tokens, heads, dim, false);
    require(kv_commitment(page, 0, 250) == 250 * page && kv_commitment(page, 2 * page - 1, 250) == page &&
            kv_commitment(page, page - 1, 250) == 0 && kv_commitment(0, 0, 250) == 0,
            "KV commitment must round explicit caps down to whole pages");
    require(extra_slot_kv_bytes(page, 3 * page, 4, unlimited) == 9 * page &&
            extra_slot_kv_bytes(page, 3 * page, 4, 5 * page - 1) == 4 * page &&
            extra_slot_kv_bytes(page, 3 * page, 4, page - 1) == 0 &&
            extra_slot_kv_bytes(page, 3 * page, 1, unlimited) == 0 &&
            extra_slot_kv_bytes(0, 0, 4, unlimited) == 0,
            "Extra slot capacity must fit spare whole pages and stop at one context per slot");
}

void live_moe_and_pinned_admission() {
    fusionrt::CudaMemoryBudget memory;
    memory.free = 10578 * MiB;
    memory.total = 12200 * MiB;
    memory.wddm = WddmMemory{11176 * MiB, 598 * MiB};
    memory.uses_wddm = true;
    memory.nvml_free = 9620 * MiB;
    const auto legacy = fusionrt::plan_cuda_resources(memory, false, 8014.29, 0, 384 * MiB, 0, true);
    const auto moe = fusionrt::plan_cuda_resources(memory, true, 8014.29, 0, 384 * MiB, 0, true);
    require(legacy.available(legacy.live_headroom) / MiB == 7416,
            "Fixture must reproduce the old profile cap");
    require(moe.available(moe.live_headroom - moe.residency_reserve) == 9364 * MiB,
            "MoE must use live NVML/DXGI headroom and still pay its residency reserve");
    const auto attached = fusionrt::plan_cuda_resources(memory, true, 8014.29, 0, memory.total, 0, true);
    require(attached.live_headroom == 0, "Known resident attachments must bound live free space");

    using fusionrt::cuda_moe_arena_reserve;
    constexpr size_t arena = 8400 * MiB;
    require(cuda_moe_arena_reserve(arena, 0) == 0 &&
            cuda_moe_arena_reserve(arena, 400) == 400 * MiB &&
            cuda_moe_arena_reserve(arena, 2048) == 2048 * MiB &&
            cuda_moe_arena_reserve(arena, 6000) == 6000 * MiB,
            "Only explicit extra reserves reduce the MoE budget, including the old default");
    require(cuda_moe_arena_reserve(400 * MiB - 1, 400) == 400 * MiB - 1 &&
            cuda_moe_arena_reserve(0, 400) == 0,
            "A request larger than the remaining budget must not wrap or silently shrink to half");

    fusionrt::HostPinBudget quota(11706 * MiB);
    auto pool = quota.reserve(9000 * MiB);
    require(pool && quota.reserved() == 9000 * MiB,
            "Reserve pool memory before calling the pin allocator");
    require(!quota.reserve(5622 * MiB) && quota.reserved() == 9000 * MiB,
            "Reject the old 14628 MiB overcommit before the allocator runs");
    {
        auto trial = quota.reserve(2706 * MiB);
        require(trial && quota.available() == 0, "Charge pending allocations too");
    }
    require(quota.available() == 2706 * MiB, "A failed allocation must return all pending capacity");
    pool = {};
    require(quota.reserved() == 0, "Unload must return the pool capacity");
}

void moe_prefill_and_pcie_limits() {
    using namespace fusionrt;
    constexpr size_t cold_bytes = 64 * MiB, tight = 64 * MiB;
    CostHardware hw{.hbm_bw_gbps = 256., .cpu_q4_gemv_gbps = 8., .pcie_h2d_gbps = 32., .pcie_latency_us = 0.1};
    auto measured = hw;
    measured.int8_tc_tflops = 64.;
    const int moves = moe_rotation_budget(measured, cold_bytes, MiB, 256);
    require(moves > 0 && moves < 64 && moe_rotation_budget(measured, cold_bytes, MiB, 1) == 1 &&
            moe_rotation_budget(measured, cold_bytes, MiB, 0) == 0,
            "rotation must share the upload slot with host packing and respect the restored range");
    measured.pcie_h2d_gbps = 0.;
    require(moe_rotation_budget(measured, cold_bytes, MiB, 256) == 0,
            "a missing link measurement must retain sparse admission");
    const auto roomy = cuda_prefill_scratch_budget(kMoePrefillUbatchMax);
    const auto rows = [&](size_t missing, size_t scratch, int context) {
        return select_moe_prefill_ubatch(hw, missing, scratch, context);
    };
    const int small = rows(cold_bytes, tight, kMoePrefillUbatchMax);
    const int large = rows(cold_bytes, roomy, kMoePrefillUbatchMax);
    require(small > 0 && static_cast<size_t>(small) * kMoePrefillResidentScratchPerToken <= tight,
            "MoE prefill must fit the scratch budget");
    require(small < large && large <= kMoePrefillUbatchMax && rows(0, roomy, kMoePrefillUbatchMax) < large &&
            rows(cold_bytes, roomy, 300) <= 300, "MoE prefill must respect the context and use the larger budget");

    const auto split = [&](int experts, double requested) {
        return select_moe_pcie_frac(hw, experts, cold_bytes, requested);
    };
    require(split(8, 0.) == 0. && split(1, -1.) == 0. && split(2, -1.) > 0. &&
            split(8, -1.) > 0. && split(8, -1.) < 1. && split(8, 0.9) <= 0.9,
            "PCIe split must honor opt-out, ignore single-expert routes and keep a valid fraction");
    hw.pcie_h2d_gbps = 0;
    require(split(8, -1.) == 0., "Auto split must not stream without a measured link");
}

void mapped_expert_backing() {
    auto desc = fusionrt::Tensor::make_contiguous({2, 1, 256}, DType::Q4_K, fusionrt::Backend::CPU);
    auto bytes = std::make_shared<std::vector<uint8_t>>(desc.nbytes());
    (*bytes)[desc.nbytes() / 2] = 73;
    auto weight = fusionrt::HostTensor::mapped(desc, {bytes, bytes->data()}, bytes->size());
    const auto store = fusionrt::ExpertStore::from_mapped(weight, {}, weight);
    require(static_cast<bool>(store), "Keep the mapped expert source");
    weight = {};
    bytes.reset();
    const auto source = store->expert(0, 1);
    require(source.size() == desc.nbytes() / 2 && store->expert(1, 1).empty(),
            "Mapped source preserves split-plane indexing");
    uint8_t first = 0;
    source.pack(&first, 0, sizeof(first));
    require(first == 73, "Mapped source survives loader teardown");
}

void preallocated_arena() {
    constexpr std::array<size_t, 3> layers{30, 25, 20};
    Budget b{35, 70, 20, 5, 5, false};
    auto p = plan(b, layers);
    require(p.fits && p.resident_layers == 1 && p.device_bytes == 35 && p.window_bytes == 25,
            "Existing arena is not charged twice but its remaining capacity must limit placement");
    b.arena_bytes = 19;
    p = plan(b, layers);
    require(!p.fits && failure_message(b, p).find("limit 19") != std::string::npos,
            "A fixed arena too small for shared weights must reject even if a window fits");
    b = {10, 95, 20, 5, 5, false};
    require(plan(b, layers).resident_layers == 3, "Full external arena can fit without a new window");
}

void unified_cost_planner_tests() {
    using namespace fusionrt;
    constexpr size_t mib = size_t{1} << 20;
    constexpr size_t gib = size_t{1} << 30;
    CostHardware hw{};
    hw.hbm_bw_gbps = 550.0;
    hw.pcie_h2d_gbps = 14.0;
    hw.pcie_latency_us = 10.0;
    hw.cpu_q4_gemv_gbps = 50.0;
    hw.int8_tc_tflops = 200.0;

    // 1. Small full-resident dense model (2B at 4K): F16 fits all layers and KV scan is tiny -> stays F16.
    {
        const std::array<UnifiedKvCandidate, 4> small_2b{{
            {.dtype = DType::F16,  .kv_bytes = 64 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 24, .total_layers = 24, .resident_weight_bytes = 1500 * mib},
            {.dtype = DType::Q8_0, .kv_bytes = 34 * mib, .kv_page_bytes = 1 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 24, .total_layers = 24, .resident_weight_bytes = 1500 * mib},
            {.dtype = DType::K4V4, .kv_bytes = 18 * mib, .kv_page_bytes = 1 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 24, .total_layers = 24, .resident_weight_bytes = 1500 * mib},
            {.dtype = DType::TQ3,  .kv_bytes = 14 * mib, .kv_page_bytes = 1 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 24, .total_layers = 24, .resident_weight_bytes = 1500 * mib},
        }};
        const size_t pick = select_unified_kv_candidate(small_2b, hw);
        require(small_2b[pick].dtype == DType::F16,
                "Small resident dense model at short context must stay F16");
    }

    // 2. Tight 27B dense model: F16/Q8/K8V4 spill layers to PCIe while K4V4 keeps all 64 layers resident.
    {
        const std::array<UnifiedKvCandidate, 4> tight_27b{{
            {.dtype = DType::F16,  .kv_bytes = 1024 * mib, .kv_page_bytes = 4 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 60, .total_layers = 64, .resident_weight_bytes = 9600 * mib,  .offloaded_trunk_bytes = 640 * mib, .has_double_buffer = true},
            {.dtype = DType::Q8_0, .kv_bytes =  544 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 62, .total_layers = 64, .resident_weight_bytes = 9920 * mib,  .offloaded_trunk_bytes = 320 * mib, .has_double_buffer = true},
            {.dtype = DType::K8V4, .kv_bytes =  416 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 63, .total_layers = 64, .resident_weight_bytes = 10080 * mib, .offloaded_trunk_bytes = 160 * mib, .has_double_buffer = true},
            {.dtype = DType::K4V4, .kv_bytes =  288 * mib, .kv_page_bytes = 1 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10240 * mib},
        }};
        const size_t pick = select_unified_kv_candidate(tight_27b, hw);
        require(tight_27b[pick].dtype == DType::K4V4,
                "Unified planner must choose K4V4 when it eliminates PCIe trunk layer offloading");
    }

    // 2b. Working-context VRAM spill avoidance: F16 fits lazy load but spills at 32K; Q8_0 fits cleanly in VRAM.
    {
        const std::array<UnifiedKvCandidate, 3> spill_27b{{
            {.dtype = DType::F16,  .kv_bytes = 2048 * mib, .kv_page_bytes = 8 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 800 * mib},
            {.dtype = DType::Q8_0, .kv_bytes = 1088 * mib, .kv_page_bytes = 4 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 0},
            {.dtype = DType::K4V4, .kv_bytes =  576 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 0},
        }};
        const size_t pick = select_unified_kv_candidate(spill_27b, hw);
        require(spill_27b[pick].dtype == DType::Q8_0,
                "Unified planner must choose Q8_0 to eliminate working-context host KV spill without over-quantizing");
    }

    // 3. MoE model where tighter KV frees VRAM for L1 slots and cuts end-to-end step latency >14%.
    {
        const std::array<UnifiedKvCandidate, 3> moe_cands{{
            {.dtype = DType::F16,  .kv_bytes = 2048 * mib, .kv_page_bytes = 8 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 40, .total_layers = 40, .resident_weight_bytes = 2000 * mib, .moe_step_us = 7000.0, .moe_resident_experts = 3500, .moe_total_experts = 10240},
            {.dtype = DType::Q8_0, .kv_bytes = 1088 * mib, .kv_page_bytes = 4 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 40, .total_layers = 40, .resident_weight_bytes = 2000 * mib, .moe_step_us = 6000.0, .moe_resident_experts = 4000, .moe_total_experts = 10240},
            {.dtype = DType::K4V4, .kv_bytes =  576 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 40, .total_layers = 40, .resident_weight_bytes = 2000 * mib, .moe_step_us = 4200.0, .moe_resident_experts = 4400, .moe_total_experts = 10240},
        }};
        const size_t pick = select_unified_kv_candidate(moe_cands, hw);
        require(moe_cands[pick].dtype == DType::K4V4,
                "Unified planner must select K4V4 for MoE when freed VRAM cuts step latency materially");
    }

    // 4. PCIe 5.0 x16 host must exceed the legacy hardcoded 0.15 decode split cap.
    {
        CostHardware pcie5 = hw;
        pcie5.pcie_h2d_gbps = 56.0;
        pcie5.cpu_q4_gemv_gbps = 40.0;
        const double frac = select_moe_pcie_frac(pcie5, 8, 16 * mib, -1.0);
        require(frac > 0.50 && frac <= 0.85,
                "PCIe 5.0 host must exceed legacy 0.15/0.50 decode split caps");
    }

    // 5. Dimensionally-consistent prefill CPU share lowers monotonically on faster PCIe links.
    {
        const double s4 = select_moe_prefill_cpu_share(hw, true, 32);
        CostHardware fast_pcie = hw;
        fast_pcie.pcie_h2d_gbps = 56.0;
        const double s5 = select_moe_prefill_cpu_share(fast_pcie, true, 32);
        require(s4 > 0.0 && s4 <= 0.85 && s5 > 0.0 && s5 < s4,
                "Faster PCIe link must lower CPU prefill share monotonically");
    }

    // 6. Workload-aware host cache: pure GQA allocates 0 checkpoint bytes; large RAM not clipped at 12 GiB.
    {
        const auto gqa = plan_workload_host_cache_budget(
            64 * gib, 128 * gib, 4 * gib, 4 * gib, 32 * gib, false, 0, 20 * gib);
        require(gqa.checkpoint_bytes == 0 && gqa.kv_bytes > 12 * gib && gqa.kv_bytes <= 20 * gib,
                "Pure GQA host cache must not waste RAM on checkpoints or clip at 12 GiB");
        const auto rec = plan_workload_host_cache_budget(
            24 * gib, 32 * gib, 4 * gib, 4 * gib, 8 * gib, true, 64 * mib, 4 * gib);
        require(rec.checkpoint_bytes == 512 * mib && rec.kv_bytes == 4 * gib,
                "Recurrent host cache must size checkpoints from snapshot size and honor max_kv_bytes");
    }

    // Adjacent virtual ranges can belong to independent CUDA registrations.
    {
        uint8_t src[4]{}, dst[4]{};
        PinnedL2Run run{dst, src, 1, 1};
        require(run.can_extend(dst + 1, src + 1), "Adjacent slots in one slab should coalesce");
        require(!run.can_extend(dst + 2, src + 1) && !run.can_extend(dst + 1, src + 2),
                "Both planes must be contiguous");
        run = {dst, src, 2, 0};
        require(!run.can_extend(dst + 2, src + 2), "DMA must stop at a pinned allocation boundary");
    }

    // DMA CopyOp coalescing must respect dst_id, src_id, and src_dev continuity.
    {
        uint8_t src[8]{}, src_dev[8]{}, dst[8]{};
        std::vector<fusionrt::CopyOp> ops;

        // Contiguous dst/src/src_dev with identical dst_id & src_id MUST coalesce.
        fusionrt::append_coalesced(ops, dst, src, src_dev, 2, 0, 3);
        fusionrt::append_coalesced(ops, dst + 2, src + 2, src_dev + 2, 2, 0, 3);
        require(ops.size() == 1 && ops[0].bytes == 4 && ops[0].dst_id == 0 && ops[0].src_id == 3,
                "Contiguous DMA spans with identical allocation IDs must coalesce");

        // Different src_id (e.g. slab 0 vs slab 1) MUST NOT coalesce even if addresses are contiguous.
        fusionrt::append_coalesced(ops, dst + 4, src + 4, src_dev + 4, 1, 0, 6);
        require(ops.size() == 2 && ops[1].src_id == 6,
                "Contiguous DMA spans across different slabs must not coalesce");

        // Backup vs slab (negative vs non-negative src_id) MUST NOT coalesce.
        fusionrt::append_coalesced(ops, dst + 5, src + 5, src_dev + 5, 1, 0, -1);
        require(ops.size() == 3 && ops[2].src_id == -1,
                "Contiguous DMA spans across backup and slab must not coalesce");

        // Different dst_id (plane 0 vs plane 1) MUST NOT coalesce even with identical src_id.
        fusionrt::append_coalesced(ops, dst + 6, src + 6, src_dev + 6, 1, 1, -1);
        require(ops.size() == 4 && ops[3].dst_id == 1,
                "Contiguous DMA spans across different destination planes must not coalesce");

        // src_dev mismatch / presence mismatch MUST NOT coalesce.
        fusionrt::append_coalesced(ops, dst + 7, src + 7, nullptr, 1, 1, -1);
        require(ops.size() == 5 && ops[4].src_dev == nullptr,
                "DMA coalescing must preserve src_dev nullness matching");

        ops.clear();
        fusionrt::append_coalesced(ops, dst, src, src_dev, 2, 1, 2);
        fusionrt::append_coalesced(ops, dst + 2, src + 2, src_dev + 3, 2, 1, 2);
        require(ops.size() == 2,
                "DMA coalescing must reject non-contiguous src_dev aliases");

        ops.clear();
        fusionrt::append_coalesced(ops, dst, src, nullptr, 2, 2, 2);
        fusionrt::append_coalesced(ops, dst + 2, src + 2, nullptr, 2, 2, 2);
        require(ops.size() == 1 && ops[0].bytes == 4 && ops[0].src_dev == nullptr,
                "Contiguous DMA spans with both src_dev null and matching IDs must coalesce");
    }

    // 7. Elastic pinned L2 physical floor and borrow-cover width (no hardcoded 5632 MiB or 1500 slots).
    {
        require(compute_pin_l2_floor_bytes(0, 4 * gib) == 4 * gib,
                "Pinned L2 floor must track OS comfort watermark when ram_reserve_mib is 0");
        require(compute_pin_l2_floor_bytes(8192, 4 * gib) == 8 * gib,
                "Pinned L2 floor must honor larger explicit --ram-reserve-mib");
        require(pin_l2_budget_bytes(8 * gib, 4 * gib, 0) == 0 &&
                pin_l2_budget_bytes(8 * gib, 4 * gib, gib) == gib &&
                pin_l2_budget_bytes(5 * gib, 4 * gib, 2 * gib) == gib &&
                pin_l2_budget_bytes(0, 4 * gib, gib) == 0,
                "Pinned L2 must respect a zero shared cap and recheck current host headroom");
        require(fits_prefetched_window(5 * gib, 4 * gib, gib) &&
                !fits_prefetched_window(5 * gib, 4 * gib, gib + 1) &&
                !fits_prefetched_window(0, 4 * gib, gib) &&
                !fits_prefetched_window(5 * gib, 8 * gib, gib),
                "Mapped prefill must preserve the RAM floor and fall back when headroom is unknown");
        require(compute_pin_l2_borrow_cover(5000, 256) == 5000 - 512,
                "Pinned L2 borrow cover must derive from 2*E rather than hardcoded 1500");
        require(compute_pin_l2_borrow_cover(5000, 256, 2 * mib, 512 * mib) == 5000 - (512 + 256),
                "Pinned L2 borrow cover must account for extra single-sweep scratch borrow bytes");
        require(compute_pin_l2_borrow_cover(300, 256) == 0,
                "Pinned L2 borrow cover must clamp cleanly to 0 for small pools");
        const auto t1 = pin_l2_tier_budgets(16 * gib, 4 * gib, 5 * gib, 10 * gib);
        require(t1.pinned_bytes == 5 * gib && t1.total_bytes == 10 * gib,
                "Two-tier budget must allow anonymous CPU-L2 headroom beyond pinned cap");
        const auto t2 = pin_l2_tier_budgets(10 * gib, 4 * gib, 5 * gib, 10 * gib);
        require(t2.pinned_bytes == 5 * gib && t2.total_bytes == 6 * gib,
                "Two-tier budget must clamp total to avail - floor while preserving pinned cap");
        const auto t3 = pin_l2_tier_budgets(8 * gib, 4 * gib, 5 * gib, 10 * gib);
        require(t3.pinned_bytes == 4 * gib && t3.total_bytes == 4 * gib,
                "Two-tier budget must clamp both tiers when host RAM headroom binds");
        const auto t4 = pin_l2_tier_budgets(12 * gib, 4 * gib, 6 * gib, 6 * gib);
        require(t4.pinned_bytes == 6 * gib && t4.total_bytes == 6 * gib,
                "Two-tier budget must match single-tier behavior when pinned_cap == total_cap");
        const auto t5 = pin_l2_tier_budgets(12 * gib, 4 * gib, 8 * gib, 6 * gib);
        require(t5.pinned_bytes == 6 * gib && t5.total_bytes == 6 * gib,
                "Two-tier budget must never let pinned_bytes exceed total_bytes");
        const auto t6 = pin_l2_tier_budgets(4 * gib, 4 * gib, 5 * gib, 10 * gib);
        require(t6.pinned_bytes == 0 && t6.total_bytes == 0,
                "Two-tier budget must return zero for both tiers at or under floor");
        const auto t7 = pin_l2_tier_budgets(12 * gib, 4 * gib, 0, 6 * gib);
        require(t7.pinned_bytes == 0 && t7.total_bytes == 6 * gib,
                "Two-tier budget must still allow CPU-L2 when pinned_cap is zero");
    }

    // 8. Blackwell primary compressed KV: NVFP4 strictly beats K8V4 and K4V4 when VRAM is tight,
    //    while still preserving lossless F16 on small/short-context models.
    {
        const std::array<UnifiedKvCandidate, 4> bw_cands{{
            {.dtype = DType::F16,   .kv_bytes = 2048 * mib, .kv_page_bytes = 8 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 900 * mib},
            {.dtype = DType::Q8_0,  .kv_bytes = 1088 * mib, .kv_page_bytes = 4 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 120 * mib},
            {.dtype = DType::K8V4,  .kv_bytes =  832 * mib, .kv_page_bytes = 4 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 0},
            {.dtype = DType::NVFP4, .kv_bytes =  576 * mib, .kv_page_bytes = 2 * mib, .fits = true, .reaches_desired_pages = true, .resident_layers = 64, .total_layers = 64, .resident_weight_bytes = 10000 * mib, .host_spill_kv_bytes = 0},
        }};
        const size_t pick = select_unified_kv_candidate(bw_cands, hw, 0.5, /*prefer_nvfp4_kv=*/true);
        require(bw_cands[pick].dtype == DType::NVFP4,
                "Blackwell planner must prefer NVFP4 over K8V4 when F16/Q8_0 spill");
    }
}

struct TempMappedFile {
    std::filesystem::path path;
    std::shared_ptr<const uint8_t> mapping;
    size_t size = 0;

    static TempMappedFile create(const std::string& tag, const std::vector<uint8_t>& content) {
        TempMappedFile out;
        static std::atomic<uint64_t> seq{0};
        const auto id = seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        const auto pid = static_cast<uint64_t>(GetCurrentProcessId());
#else
        const auto pid = static_cast<uint64_t>(getpid());
#endif
        out.path = std::filesystem::temp_directory_path() /
            ("fusionrt_l2_direct_io_" + tag + "_" + std::to_string(pid) + "_" + std::to_string(id) + ".bin");
        {
            std::ofstream ofs(out.path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(ofs), "Failed to create temporary direct-IO test file");
            ofs.write(reinterpret_cast<const char*>(content.data()),
                      static_cast<std::streamsize>(content.size()));
            require(static_cast<bool>(ofs), "Failed to write temporary direct-IO test file");
        }
        out.size = content.size();
#ifdef _WIN32
        HANDLE fh = CreateFileW(out.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(fh != INVALID_HANDLE_VALUE, "Failed to open temporary file for mapping");
        HANDLE fm = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(fh);
        require(fm != nullptr, "Failed to create file mapping for direct-IO test");
        const auto* view = static_cast<const uint8_t*>(MapViewOfFile(fm, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(fm);
        require(view != nullptr, "Failed to map temporary file for direct-IO test");
        out.mapping = std::shared_ptr<const uint8_t>(view, [](const uint8_t* p) { UnmapViewOfFile(p); });
#else
        const int fd = ::open(out.path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "Failed to open temporary file for mmap");
        void* view = ::mmap(nullptr, out.size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        require(view != MAP_FAILED, "Failed to mmap temporary file for direct-IO test");
        const size_t sz = out.size;
        out.mapping = std::shared_ptr<const uint8_t>(static_cast<const uint8_t*>(view),
                                                     [sz](const uint8_t* p) { ::munmap(const_cast<uint8_t*>(p), sz); });
#endif
        return out;
    }

    ~TempMappedFile() {
        mapping.reset();
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    TempMappedFile() = default;
    TempMappedFile(const TempMappedFile&) = delete;
    TempMappedFile& operator=(const TempMappedFile&) = delete;
    TempMappedFile(TempMappedFile&&) noexcept = default;
    TempMappedFile& operator=(TempMappedFile&&) noexcept = default;
};

template <DType Format>
void test_encode_nvfp4_blocks(const uint8_t* packed, const uint8_t* scales, float global,
                              uint8_t* output, size_t first, size_t count, size_t) noexcept {
    constexpr size_t stride = fusionrt::dtype_type_size(Format);
    for (size_t b = first; b < first + count; ++b, output += stride) {
        std::memcpy(output, scales + b * 4, 4);
        for (int group = 0; group < 4; ++group) {
            const uint8_t* src = packed + b * 32 + group * 8;
            auto* dst = output + 4 + group * 8;
            for (int i = 0; i < 4; ++i) {
                dst[2 * i] = static_cast<uint8_t>((src[i] & 15u) | ((src[4 + i] & 15u) << 4));
                dst[2 * i + 1] = static_cast<uint8_t>((src[i] >> 4) | (src[4 + i] & 0xf0u));
            }
        }
        if constexpr (Format == DType::NVFP4_SCALED) {
            std::memcpy(output + fusionrt::dtype_type_size(DType::NVFP4), &global, sizeof(global));
        }
    }
}

void direct_io_l2_reader_and_parity() {
    using namespace fusionrt;

    // 1. Sector-aligned / unaligned / non-sector-EOF direct reads + zero mmap working-set faults.
    {
        constexpr size_t kFileSize = 1048576 + 137;  // >1 MiB, intentionally non-sector-multiple EOF
        std::vector<uint8_t> expected(kFileSize);
        for (size_t i = 0; i < kFileSize; ++i) {
            expected[i] = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u + 0x5au) & 0xffu);
        }
        auto tmp = TempMappedFile::create("aligned", expected);

        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        const std::array<std::pair<size_t, size_t>, 6> slices{{
            {0, 17},
            {13, 4096},
            {4096, 8192},
            {kFileSize - 5000, 5000},
            {kFileSize - 1, 1},
            {37, kFileSize - 37},
        }};
        for (const auto [off, len] : slices) {
            const uint8_t* got = reader.read_view({tmp.mapping.get() + off, len}, scratch.values_buf, scratch);
            require(got != nullptr, "DirectMappedReader must read whole-file mapped spans via direct I/O");
            require(std::memcmp(got, expected.data() + off, len) == 0,
                    "DirectMappedReader bytes must match file contents bit-for-bit");
        }
        require(reader.cached_file_count() == 1, "DirectMappedReader must cache and reuse the open handle per mapping");

#ifdef _WIN32
        // Verify direct reads never faulted the untouched mmap view into our process working set.
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const size_t page = si.dwPageSize ? static_cast<size_t>(si.dwPageSize) : size_t{4096};
        const size_t num_pages = kFileSize / page;
        std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(num_pages);
        for (size_t p = 0; p < num_pages; ++p) {
            ws[p].VirtualAddress = const_cast<uint8_t*>(tmp.mapping.get() + p * page);
        }
        if (K32QueryWorkingSetEx(GetCurrentProcess(), ws.data(),
                                 static_cast<DWORD>(ws.size() * sizeof(ws[0])))) {
            size_t resident_pages = 0;
            for (const auto& entry : ws) {
                if (entry.VirtualAttributes.Valid) ++resident_pages;
            }
            require(resident_pages == 0,
                    "Direct-IO reads must not fault untouched mmap pages into the process working set");
        }
        const PackedWeightSource raw({tmp.mapping.get(), kFileSize}, true);
        std::vector<uint8_t> restored(kFileSize);
        const auto read = [&](size_t start, size_t length, bool reuse) {
            const bool direct = reader.pack_source_or_fallback(raw, restored.data(), start, length, scratch, reuse);
            require(std::memcmp(restored.data(), expected.data() + start, length) == 0,
                    "Restored mapped bytes must match the requested slice");
            return direct;
        };
        require(read(page - 1, 2, true), "Cold unaligned restore needs direct I/O");
        // Touch both pages of an unaligned slice, leaving the last page cold.
        volatile auto first = tmp.mapping.get()[page - 1];
        volatile auto second = tmp.mapping.get()[page];
        (void)first;
        (void)second;
        require(!read(page - 1, 2, true), "Restore should reuse resident raw pages");
        require(read(page - 1, 2, false), "Normal direct uploads must still bypass resident pages");
        require(read(page - 1, kFileSize - page + 1, true), "A cold final page requires direct I/O");
#endif
    }

    // 2. Concurrent multi-thread raw GGUF-like ExpertStore direct packing parity.
    {
        constexpr int kExperts = 16;
        constexpr size_t kHeaderPad = 96;  // Unaligned GGUF-style data offset
        const auto desc = Tensor::make_contiguous({kExperts, 4, 256}, DType::Q4_K, Backend::CPU);
        const size_t plane_bytes = desc.nbytes();
        const size_t unit = plane_bytes / static_cast<size_t>(kExperts);
        const size_t total_size = kHeaderPad + plane_bytes * 2 + 113;

        std::vector<uint8_t> raw(total_size);
        for (size_t i = 0; i < total_size; ++i) {
            raw[i] = static_cast<uint8_t>((i * 73u + (i >> 5) * 29u + 7u) & 0xffu);
        }
        auto tmp = TempMappedFile::create("gguf_store", raw);

        auto gate = HostTensor::mapped(desc, {tmp.mapping, tmp.mapping.get() + kHeaderPad}, plane_bytes);
        auto down = HostTensor::mapped(desc, {tmp.mapping, tmp.mapping.get() + kHeaderPad + plane_bytes}, plane_bytes);
        const auto store = ExpertStore::from_mapped(gate, {}, down);
        require(static_cast<bool>(store), "File-backed GGUF-like ExpertStore must construct cleanly");

        DirectMappedReader reader;
        constexpr unsigned kThreads = 4;
        std::vector<DirectMappedReader::ThreadScratch> scratches(kThreads);
        std::vector<uint8_t> gate_slab(plane_bytes, 0);
        std::vector<uint8_t> down_slab(plane_bytes, 0);
        std::atomic<int> next_e{0};
        std::atomic<int> direct_hits{0};

        std::vector<std::thread> workers;
        for (unsigned t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                while (true) {
                    const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= kExperts) break;
                    if (reader.pack_expert_plane_or_fallback(*store, 0, e, gate_slab.data() + static_cast<size_t>(e) * unit,
                                                             unit, scratches[t])) {
                        direct_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (reader.pack_expert_plane_or_fallback(*store, 2, e, down_slab.data() + static_cast<size_t>(e) * unit,
                                                             unit, scratches[t])) {
                        direct_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        require(direct_hits.load() == kExperts * 2,
                "All file-backed GGUF ExpertStore planes must pack via direct I/O");
        require(reader.cached_file_count() == 1,
                "Concurrent worker threads must share one cached file handle per mapped shard");

        std::vector<uint8_t> ref(unit);
        for (int e = 0; e < kExperts; ++e) {
            store->expert(0, e).pack(ref.data(), 0, unit);
            require(std::memcmp(gate_slab.data() + static_cast<size_t>(e) * unit, ref.data(), unit) == 0,
                    "Direct-IO packed gate plane must match ExpertStore::pack() bit-for-bit");
            store->expert(2, e).pack(ref.data(), 0, unit);
            require(std::memcmp(down_slab.data() + static_cast<size_t>(e) * unit, ref.data(), unit) == 0,
                    "Direct-IO packed down plane must match ExpertStore::pack() bit-for-bit");
        }
    }

    // 3. Safetensors NVFP4 / NVFP4_SCALED encoded triplet DirectBacking parity.
    {
        constexpr int64_t kRows = 16;
        constexpr int64_t kCols = 256;
        constexpr size_t kNumel = static_cast<size_t>(kRows * kCols);
        constexpr size_t kValBytes = kNumel / 2;
        constexpr size_t kScaleBytes = kNumel / 16;
        constexpr size_t kValOff = 131;  // Intentionally unaligned Safetensors data offset
        constexpr size_t kScaleOff = kValOff + kValBytes + 57;
        const size_t file_bytes = kScaleOff + kScaleBytes + 91;

        std::vector<uint8_t> raw(file_bytes);
        for (size_t i = 0; i < file_bytes; ++i) {
            raw[i] = static_cast<uint8_t>((i * 37u + 19u) & 0x7eu);  // Valid E4M3 scales (<127) & nibbles
        }
        auto tmp = TempMappedFile::create("nvfp4_triplet", raw);

        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        const std::span<const uint8_t> vals{tmp.mapping.get() + kValOff, kValBytes};
        const std::span<const uint8_t> scales{tmp.mapping.get() + kScaleOff, kScaleBytes};

        auto check_format = [&](DType fmt, float global, PackedWeightSource::Encode enc) {
            const auto out_desc = Tensor::make_contiguous({kRows, kCols}, fmt, Backend::CPU);
            const size_t out_bytes = out_desc.nbytes();
            const size_t block_bytes = dtype_type_size(fmt);

            PackedWeightSource src{vals.data(), scales.data(), out_bytes, block_bytes, global, enc,
                                   vals.size(), scales.size(), /*file_backed=*/true};
            std::vector<uint8_t> direct_out(out_bytes, 0);
            const bool used_direct = reader.pack_source(src, direct_out.data(), 0, out_bytes, scratch);
            require(used_direct, "File-backed NVFP4 PackedWeightSource must pack via direct I/O");

            std::vector<uint8_t> ref_out(out_bytes, 0);
            src.pack(ref_out.data(), 0, out_bytes);
            require(direct_out == ref_out,
                    "Direct-IO NVFP4 encoded output must match PackedWeightSource::pack() bit-for-bit");

            // Also verify sliced block-boundary packing (used by CudaExpertCache staging slots).
            const size_t split_blocks = (out_bytes / block_bytes) / 3;
            const size_t split_off = split_blocks * block_bytes;
            std::vector<uint8_t> sliced_out(out_bytes, 0);
            require(reader.pack_source(src, sliced_out.data(), 0, split_off, scratch) &&
                    reader.pack_source(src, sliced_out.data() + split_off, split_off, out_bytes - split_off, scratch),
                    "Sliced Direct-IO NVFP4 pack_source must succeed across block boundaries");
            require(sliced_out == ref_out,
                    "Sliced Direct-IO NVFP4 output must match full PackedWeightSource::pack() bit-for-bit");
        };

        check_format(DType::NVFP4, 1.0f, test_encode_nvfp4_blocks<DType::NVFP4>);
        check_format(DType::NVFP4_SCALED, 0.375f, test_encode_nvfp4_blocks<DType::NVFP4_SCALED>);
    }

    // 3b. Cross-file & multi-plane overlapped dual-span ReadFile / pread parity.
    {
        constexpr int kPlanes = 4;
        constexpr int64_t kRows = 16;
        constexpr int64_t kCols = 256;
        constexpr size_t kNumel = static_cast<size_t>(kRows * kCols);
        constexpr size_t kValBytes = kNumel / 2;
        constexpr size_t kScaleBytes = kNumel / 16;
        constexpr size_t kValStridePad = 73;
        constexpr size_t kScaleStridePad = 41;
        const size_t vals_file_bytes = 97 + kPlanes * (kValBytes + kValStridePad);
        const size_t scales_file_bytes = 63 + kPlanes * (kScaleBytes + kScaleStridePad);

        std::vector<uint8_t> val_raw(vals_file_bytes);
        for (size_t i = 0; i < vals_file_bytes; ++i) {
            val_raw[i] = static_cast<uint8_t>((i * 59u + 23u) & 0xffu);
        }
        std::vector<uint8_t> scale_raw(scales_file_bytes);
        for (size_t i = 0; i < scales_file_bytes; ++i) {
            scale_raw[i] = static_cast<uint8_t>((i * 43u + 11u) & 0x7eu);
        }
        auto tmp_vals = TempMappedFile::create("dual_vals", val_raw);
        auto tmp_scales = TempMappedFile::create("dual_scales", scale_raw);

        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        for (int p = 0; p < kPlanes; ++p) {
            const size_t v_off = 97 + static_cast<size_t>(p) * (kValBytes + kValStridePad);
            const size_t s_off = 63 + static_cast<size_t>(p) * (kScaleBytes + kScaleStridePad);
            const DType fmt = (p % 2 == 0) ? DType::NVFP4 : DType::NVFP4_SCALED;
            const auto enc = (p % 2 == 0) ? test_encode_nvfp4_blocks<DType::NVFP4>
                                          : test_encode_nvfp4_blocks<DType::NVFP4_SCALED>;
            const float global = (p % 2 == 0) ? 1.0f : (0.25f + 0.125f * static_cast<float>(p));
            const auto out_desc = Tensor::make_contiguous({kRows, kCols}, fmt, Backend::CPU);
            const size_t out_bytes = out_desc.nbytes();
            const size_t block_bytes = dtype_type_size(fmt);

            PackedWeightSource src{tmp_vals.mapping.get() + v_off, tmp_scales.mapping.get() + s_off,
                                   out_bytes, block_bytes, global, enc,
                                   kValBytes, kScaleBytes, /*file_backed=*/true};
            std::vector<uint8_t> direct_out(out_bytes, 0);
            require(reader.pack_source(src, direct_out.data(), 0, out_bytes, scratch),
                    "Cross-file dual-span pack_source must succeed via direct I/O");

            std::vector<uint8_t> ref_out(out_bytes, 0);
            src.pack(ref_out.data(), 0, out_bytes);
            require(direct_out == ref_out,
                    "Cross-file dual-span pack_source must match PackedWeightSource::pack() bit-for-bit");
        }
        require(reader.cached_file_count() == 2,
                "Cross-file dual-span reader must cache both backing file handles");

        // Mixed valid-file + synthetic-heap span must decline cleanly without corrupting outputs or handle state.
        std::vector<uint8_t> heap_buf(64, 0x11);
        const uint8_t* out_a = heap_buf.data();
        const uint8_t* out_b = heap_buf.data();
        require(!reader.read_two_views({tmp_vals.mapping.get() + 97, kValBytes}, scratch.values_buf,
                                       heap_buf, scratch.scales_buf, scratch, out_a, out_b),
                "read_two_views must decline when either span is non-file-backed");
        require(out_a == nullptr && out_b == nullptr,
                "read_two_views must null both output pointers on failure");
        require(reader.cached_file_count() == 2,
                "Declined mixed read_two_views must leave valid cached file handles healthy");
    }

    // 4. Synthetic in-memory ExpertStore automatic fallback parity.
    {
        const auto desc = Tensor::make_contiguous({4, 2, 256}, DType::Q4_K, Backend::CPU);
        auto bytes = std::make_shared<std::vector<uint8_t>>(desc.nbytes());
        for (size_t i = 0; i < bytes->size(); ++i) {
            (*bytes)[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xffu);
        }
        auto synth = HostTensor::mapped(desc, {bytes, bytes->data()}, bytes->size());
        const auto store = ExpertStore::from_mapped(synth, {}, synth);
        require(static_cast<bool>(store), "Synthetic mapped ExpertStore must construct cleanly");

        const size_t unit = store->expert_bytes(0);
        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        std::vector<uint8_t> out(unit, 0);
        std::vector<uint8_t> ref(unit, 0);

        for (int e = 0; e < 4; ++e) {
            const bool used_direct = reader.pack_expert_plane_or_fallback(*store, 0, e, out.data(), unit, scratch);
            require(!used_direct, "Synthetic heap-backed views must cleanly fall back to mapped pack()");
            store->expert(0, e).pack(ref.data(), 0, unit);
            require(out == ref, "Fallback pack output must match ExpertStore::pack() bit-for-bit");
        }
        require(reader.cached_file_count() == 0, "Synthetic heap-backed views must open zero file handles");
    }

#ifdef _WIN32
    // 5. Partial non-zero-offset MapViewOfFile must safely decline direct I/O and fall back.
    {
        constexpr size_t kPartialFileSize = 256 * 1024;
        std::vector<uint8_t> raw(kPartialFileSize, 0x3cu);
        auto tmp = TempMappedFile::create("partial_view", raw);
        HANDLE fh = CreateFileW(tmp.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(fh != INVALID_HANDLE_VALUE, "Failed to reopen file for partial view test");
        HANDLE fm = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(fh);
        require(fm != nullptr, "Failed to create mapping for partial view test");
        const auto* partial = static_cast<const uint8_t*>(MapViewOfFile(fm, FILE_MAP_READ, 0, 65536, 65536));
        CloseHandle(fm);
        require(partial != nullptr, "Failed to map partial view at offset 65536");

        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        const uint8_t* got = reader.read_view({partial, 4096}, scratch.values_buf, scratch);
        UnmapViewOfFile(partial);
        require(got == nullptr, "Partial non-zero-offset mapping must safely decline direct I/O");
    }
#endif
}
#ifdef FUSIONRT_ENABLE_CUDA
void elastic_two_tier_l2_and_swap_recycling() {
    using namespace fusionrt;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return;
    }

    constexpr int kLayers = 1;
    constexpr int kCandExperts = 2 * ElasticPinnedL2::kSlabSlots;  // 128 pinned + 128 anon
    constexpr int kExperts = kCandExperts + 32;
    const auto desc = Tensor::make_contiguous({kExperts, 2, 256}, DType::Q4_K, Backend::CPU);
    auto bytes = std::make_shared<std::vector<uint8_t>>(desc.nbytes());
    for (size_t i = 0; i < bytes->size(); ++i) {
        (*bytes)[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xffu);
    }
    auto synth = HostTensor::mapped(desc, {bytes, bytes->data()}, bytes->size());
    const auto store = ExpertStore::from_mapped(synth, {}, synth);
    require(static_cast<bool>(store), "Failed to create synthetic ExpertStore for two-tier L2 test");
    const size_t unit_plane = store->expert_bytes(0);
    const size_t unit = unit_plane * 2;

    std::vector<PinL2Candidate> cands;
    cands.reserve(kCandExperts);
    for (int e = 0; e < kCandExperts; ++e) {
        cands.push_back({0, e, 0, -1, static_cast<double>(kCandExperts - e)});
    }

    const size_t pinned_cap = static_cast<size_t>(ElasticPinnedL2::kSlabSlots + ElasticPinnedL2::kSwapSpareSlots) * unit;
    const size_t total_cap = static_cast<size_t>(kCandExperts + ElasticPinnedL2::kSwapSpareSlots) * unit;

    ElasticPinnedL2 l2;
    l2.start(0, kLayers, kExperts, unit_plane, 0, unit_plane, 0, {store}, std::move(cands), pinned_cap, total_cap);
    if (!l2.enabled()) return;
    while (l2.packing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(l2.ready_slots() == kCandExperts, "Two-tier L2 must populate both pinned and anonymous slabs");

    int pinned_hits = 0;
    int anon_hits = 0;
    int slab_starts_checked = 0;
    int promo_e = -1;
    int32_t promo_slot = -1;
    int anon_e = -1;
    std::vector<int32_t> all_cands(kCandExperts);
    for (int e = 0; e < kCandExperts; ++e) {
        all_cands[static_cast<size_t>(e)] = e;
        const int32_t s = l2.slot_of(0, e);
        require(s >= 0, "Every candidate expert must be mapped in two-tier L2");
        size_t tail = 0;
        const uint8_t* g_ptr = l2.ptr(0, e, 0, &tail, /*require_pinned=*/true);
        if (g_ptr != nullptr) {
            ++pinned_hits;
            if (promo_e < 0) {
                promo_e = e;
                promo_slot = s;
            }
        } else {
            g_ptr = l2.ptr(0, e, 0, &tail, /*require_pinned=*/false);
            require(g_ptr != nullptr,
                    "Anonymous CPU-L2 slot must still be readable without require_pinned");
            ++anon_hits;
            if (anon_e < 0) anon_e = e;
        }
        if (tail == static_cast<size_t>(ElasticPinnedL2::kSlabSlots - 1)) {
            const uint8_t* d_ptr = l2.ptr(0, e, 2, nullptr, /*require_pinned=*/false);
            require(reinterpret_cast<uintptr_t>(g_ptr) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(d_ptr) % 64 == 0,
                    "Single-alloc slab plane bases must be 64-byte aligned");
            ++slab_starts_checked;
        }
    }
    require(slab_starts_checked == 2,
            "Both pinned and anonymous slabs must publish exact kSlabSlots tail counts");
    require(pinned_hits == ElasticPinnedL2::kSlabSlots && anon_hits == ElasticPinnedL2::kSlabSlots,
            "Two-tier L2 must split candidate slabs cleanly between pinned and anonymous RAM");

    std::vector<int32_t> scratch_map;
    CpuMoeL2Slabs slabs{};
    require(l2.fill_cpu_slabs(0, all_cands, nullptr, {}, scratch_map, slabs, /*allow_partial=*/false),
            "fill_cpu_slabs must serve both pinned and anonymous CPU-L2 slots");
    require(slabs.expert_to_l2_slot[promo_e] >= 0 && slabs.expert_to_l2_slot[anon_e] >= 0,
            "fill_cpu_slabs map must include both pinned and anonymous expert slots");

    // Exhaustion, exclusive swap-back commit, quarantine, and quiescent reclaim.
    std::vector<int32_t> spares;
    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(ElasticPinnedL2::kSwapSpareSlots),
            "Two-tier L2 must reserve kSwapSpareSlots DMA-pinned spare slots");
    const int32_t dst_slot = spares.back();
    spares.pop_back();
    for (const int32_t sp : spares) l2.release_unused_swap_spare(sp);
    spares.clear();

    uint8_t* dst_g = l2.writable_ptr(dst_slot, 0);
    uint8_t* dst_d = l2.writable_ptr(dst_slot, 2);
    require(dst_g != nullptr && dst_d != nullptr, "Spare slot must expose writable DMA-pinned pointers");
    std::memset(dst_g, 0x5a, unit_plane);
    std::memset(dst_d, 0xa5, unit_plane);

    constexpr int kVictimE = kCandExperts;
    require(!l2.has(0, kVictimE), "Victim expert must start unmapped in L2");
    l2.commit_swap(0, kVictimE, dst_slot, 0, promo_e, promo_slot);
    require(l2.slot_of(0, kVictimE) == dst_slot, "Victim expert must publish into dst_slot");
    require(!l2.has(0, promo_e), "Promoted expert must be unmapped from L2 on commit_swap");
    const uint8_t* victim_g = l2.ptr(0, kVictimE, 0, nullptr, /*require_pinned=*/true);
    require(victim_g != nullptr && victim_g[0] == 0x5a && victim_g[unit_plane - 1] == 0x5a,
            "Victim expert bytes written via writable_ptr must be visible through ptr()");

    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(ElasticPinnedL2::kSwapSpareSlots - 1),
            "Quarantined src_slot must not be re-acquired before reclaim_quarantined_spares()");
    for (const int32_t sp : spares) l2.release_unused_swap_spare(sp);
    spares.clear();

    l2.reclaim_quarantined_spares();
    while (true) {
        const int32_t sp = l2.acquire_swap_spare();
        if (sp < 0) break;
        spares.push_back(sp);
    }
    require(spares.size() == static_cast<size_t>(ElasticPinnedL2::kSwapSpareSlots),
            "reclaim_quarantined_spares must conserve all swap spare slots");
    bool found_recycled = false;
    for (const int32_t sp : spares) {
        if (sp == promo_slot) found_recycled = true;
        l2.release_unused_swap_spare(sp);
    }
    require(found_recycled, "Recycled promo_slot must reappear after reclaim_quarantined_spares()");

    // Anonymous tail slab must be trimmed first; pinned slab and swap_spare_slab_ remain intact.
    const size_t floor = compute_pin_l2_floor_bytes(0);
    if (floor > 0) {
        l2.trim_if_pressured(floor - 1, /*force_simulated=*/true);
        require(l2.ready_slots() == ElasticPinnedL2::kSlabSlots,
                "trim_if_pressured must free anonymous tail slab before touching pinned slabs");
        require(!l2.has(0, anon_e), "Anonymous expert must be unmapped after tail trim");
        require(l2.slot_of(0, kVictimE) == dst_slot, "Victim in swap_spare_slab_ must survive tail trim");

        // Trimming the pinned slab must also scrub any recycled slots from swap_free_slots_.
        const size_t big_deficit = static_cast<size_t>(ElasticPinnedL2::kSlabSlots) * unit;
        l2.trim_if_pressured(floor > big_deficit ? floor - big_deficit : 0, /*force_simulated=*/true);
        require(l2.ready_slots() == 0, "Severe trim must release pinned slab after anonymous slab");
        require(l2.slot_of(0, kVictimE) == dst_slot, "swap_spare_slab_ must remain live until release()");
        int spare_remaining = 0;
        while (true) {
            const int32_t sp = l2.acquire_swap_spare();
            if (sp < 0) break;
            require(sp >= kCandExperts, "Trimmed pinned slab slot must be scrubbed from swap_free_slots_");
            ++spare_remaining;
        }
        require(spare_remaining == ElasticPinnedL2::kSwapSpareSlots - 1,
                "All unallocated swap_spare_slab_ slots must remain valid after trimming slabs_");
    }
}
#endif
}  // namespace

int main() {
    try {
        fully_resident_and_boundaries();
        live_residency_headroom();
        moe_long_kv_and_graph_budget();
        heterogeneous_moe_placement();
        mixed_27b_like_window();
        kv_types_and_rounding();
        preallocated_arena();
        live_moe_and_pinned_admission();
        moe_prefill_and_pcie_limits();
        cold_expert_sweeps();
        mapped_expert_backing();
        unified_cost_planner_tests();
        direct_io_l2_reader_and_parity();
#ifdef FUSIONRT_ENABLE_CUDA
        elastic_two_tier_l2_and_swap_recycling();
#endif
        std::cout << "Fit planner: 10 CPU test groups passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fit planner test failed: " << e.what() << '\n';
        return 1;
    }
}
