#pragma once

#include "test_support.h"
#include "../src/core/global_expert_arena.h"
#include "../src/models/cuda_moe_window.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/vmm_elastic_kv.h"
#endif

#include <algorithm>
#include <vector>

namespace fusionrt::test {

// Phase 3: elastic slot borrowing invariants, dynamic prefill split and the
// VMM elastic KV pool.
inline void test_elastic_slot_borrower() {
    std::cout << "Testing elastic slot borrower for large-T prefill...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    GlobalExpertArena::Config config{};
    config.num_layers = 10;
    config.experts_per_layer = 10;
    config.l1_slots = 100;  // full residency
    GlobalExpertArena arena(config);
    require(arena.check_invariants(nullptr), "borrower arena seed");
    for (int layer = 0; layer < config.num_layers; ++layer) {
        std::vector<double> heat(static_cast<size_t>(config.experts_per_layer));
        for (int expert = 0; expert < config.experts_per_layer; ++expert)
            heat[static_cast<size_t>(expert)] = 1000.0 * layer + expert;
        arena.set_heat(layer, heat);
    }

    // An unbound borrower and short prompts must never borrow.
    ElasticSlotBorrower unbound;
    require(!unbound.active() && !unbound.enter_prefill(4096), "unbound borrower must stay idle");
    require(!unbound.leave_prefill().released, "unbound leave must be rejected");

    ElasticSlotBorrower borrower(arena);
    require(!borrower.enter_prefill(255), "prompts below 256 tokens must skip borrowing");
    require(!borrower.active(), "skipped borrow must leave no state");
    require(!borrower.leave_prefill().released, "leave without enter must be rejected");

    // 60% of 100 slots: split into two non-overlapping rings over the coldest tail.
    require(borrower.enter_prefill(4096, 0.6), "enter prefill with 60% borrow");
    require(borrower.active(), "borrower must activate");
    const auto plan = borrower.plan();
    require(plan.active && plan.l1_slots == 100, "plan must record the L1 geometry");
    require(plan.window_count() == 2, "default prefill borrow uses two windows");
    require(plan.borrow_begin == 40 && plan.borrowed_slots() == 60, "borrow 60 coldest tail slots");
    require(plan.rings[0].begin == 40 && plan.rings[0].end == 70, "ring[0] geometry");
    require(plan.rings[1].begin == 70 && plan.rings[1].end == 100, "ring[1] geometry");
    require(plan.rings[0].slots() == 30 && plan.rings[1].slots() == 30, "rings must cover 60 slots");
    require(!plan.rings[0].overlaps(plan.rings[1]), "rings must not overlap");
    require(plan.rings[0].begin >= plan.borrow_begin && plan.rings[1].begin >= plan.borrow_begin,
            "borrowed slots must never overlap the hot prefix");
    require(plan.borrowed().begin == 40 && plan.borrowed().end == 100, "exact borrowed slot range");

    // Double enter must be rejected without disturbing the live plan.
    require(!borrower.enter_prefill(8192), "double enter must be rejected");
    require(borrower.plan().borrow_begin == 40 && borrower.plan().borrowed_slots() == 60,
            "rejected enter must preserve the plan");

    // The displaced hot gids come back hottest-first and exact.
    auto left = borrower.leave_prefill();
    require(left.released && !borrower.active(), "leave must release the borrow");
    require(left.restored.begin == 40 && left.restored.end == 100, "leave must report the restored range");
    require(left.refill_list.size() == 60, "refill list must contain every displaced gid");
    std::vector<int32_t> sorted = left.refill_list;
    std::sort(sorted.begin(), sorted.end());
    require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "refill gids must be unique");
    require(sorted.front() == 4 && sorted.back() == 99, "refill gids must be the coldest tail experts");
    require(left.refill_list.front() == 99, "hottest displaced gid must be first");
    require(left.refill_list.back() == 4, "coldest displaced gid must be last");
    for (size_t i = 1; i < left.refill_list.size(); ++i) {
        const int32_t prev = left.refill_list[i - 1], cur = left.refill_list[i];
        require(arena.placement_heat(prev) >= arena.placement_heat(cur), "refill list must be heat-ordered");
        require(static_cast<int>(cur % config.experts_per_layer) >= plan.borrow_begin / 10,
                "refill gid outside the borrowed tail");
    }
    require(!borrower.leave_prefill().released, "double leave must be rejected");

    // Fraction clamps to the sanctioned 50%-70% band.
    require(borrower.enter_prefill(1000, 0.95), "over-fraction enter");
    require(borrower.plan().borrowed_slots() == 70 && borrower.plan().borrow_begin == 30,
            "borrow fraction must clamp to 70%");
    require(borrower.leave_prefill().refill_list.size() == 70, "70% refill list");
    require(borrower.enter_prefill(1000, 0.1), "under-fraction enter");
    require(borrower.plan().borrowed_slots() == 50 && borrower.plan().borrow_begin == 50,
            "borrow fraction must clamp to 50%");
    require(borrower.leave_prefill().refill_list.size() == 50, "50% refill list");

    // A whole layer may fit one window but not two. Its tail remains reversible.
    require(!borrower.enter_prefill_slots(4096, 1, 2), "undersized double window must be rejected");
    require(borrower.enter_prefill_slots(4096, 35, 1), "enter single-window prefill");
    const auto single = borrower.plan();
    require(single.window_count() == 1 && single.rings[1].empty(), "single window has no alternate slot");
    require(single.rings[0].begin == 65 && single.rings[0].end == 100, "single window uses the entire tail");
    require(borrower.leave_prefill().refill_list.size() == 35, "single window must restore all borrowed slots");

    std::cout << "  [PASS] Elastic slot borrower rings, hot prefix and refill ordering\n";
}

inline void test_moe_prefill_cpu_share() {
    std::cout << "Testing dynamic MoE prefill CPU share...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    // Blackwell-like sm_120 profile: measured int8 tensor cores, 14.25 GB/s PCIe
    // H2D and 51.4 GB/s CPU Q4 GEMV.
    CostHardware hw;
    hw.sm_count = 46;
    hw.hbm_bw_gbps = 549.0;
    hw.int8_tc_tflops = 162.625;
    hw.fp16_tc_tflops = 50.125;
    hw.cpu_q4_gemv_gbps = 51.375;
    hw.pcie_h2d_gbps = 14.25;
    hw.pcie_latency_us = 12.0;
    const double share = select_moe_prefill_cpu_share(hw, false);
    require(share >= 0.10 && share <= 0.30, "Blackwell prefill CPU share out of band");
    require(share >= 0.15 && share <= 0.25, "expected ~0.15-0.25 on the Blackwell profile");
    require(share < 0.60, "dynamic split must beat the static 0.60 prefill share");
    const double native = select_moe_prefill_cpu_share(hw, true);
    require(native > 0.0 && native <= share, "NVFP4 native must keep more prefill work on the GPU");

    auto faster_cpu = hw;
    faster_cpu.cpu_q4_gemv_gbps *= 2.0;
    require(select_moe_prefill_cpu_share(faster_cpu, false) > share, "a faster CPU must take more work");

    auto faster_link = hw;
    faster_link.pcie_h2d_gbps *= 2.0;
    require(select_moe_prefill_cpu_share(faster_link, false) < share, "a faster link must reduce the CPU share");

    auto faster_cores = hw;
    faster_cores.int8_tc_tflops *= 2.0;
    require(select_moe_prefill_cpu_share(faster_cores, false) < share,
            "faster tensor cores must reduce the CPU share");

    const CostHardware unknown{};
    require(select_moe_prefill_cpu_share(unknown, false) == 0.0,
            "missing measurements must disable the split");

    std::cout << "  [PASS] select_moe_prefill_cpu_share (" << share << " on the Blackwell profile)\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
inline void test_vmm_elastic_kv(CudaContext& ctx) {
    std::cout << "Testing CUDA VMM elastic KV pool...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    constexpr size_t mib = 1024 * 1024;

    VmmElasticKv::Config config;
    config.cell_bytes = 64 * 1024;  // 64 KiB cells
    config.max_cells = 512;         // 32 MiB virtual reservation
    config.initial_cells = 32;      // 2 MiB physical backing at startup
    config.chunk_bytes = 2 * mib;   // 2 MiB chunks
    config.device = ctx.info().device_id;

    VmmElasticKv pool;
    if (!pool.init(config)) {
        if (!pool.vmm_supported()) {
            std::cout << "  [SKIP] CUDA VMM unsupported: " << pool.status() << "\n";
            return;
        }
        throw std::runtime_error(std::string("VMM init failed: ") + pool.status());
    }
    require(pool.vmm_supported() && pool.initialized(), "VMM reservation must be active");
    require(pool.base() != nullptr, "VMM base pointer");
    require(pool.reserved_bytes() >= 32 * mib, "virtual reservation must cover the full context");
    if (pool.backed_bytes() < 2 * mib) {
        // e.g. WDDM refused the physical backing even though VMM is advertised.
        std::cout << "  [SKIP] VMM physical backing unavailable: " << pool.status() << "\n";
        pool.release();
        return;
    }
    const size_t initial = pool.backed_bytes();
    require(pool.backed_cells() >= config.initial_cells, "initial physical window must back the startup cells");

    // Grow on demand to 6 MiB (96 cells); widen the target if the device's
    // allocation granularity is coarser than the startup window.
    const int grown_cells = std::max(
        96, static_cast<int>((initial + 4 * mib + config.cell_bytes - 1) / config.cell_bytes));
    require(pool.ensure_cells(grown_cells), "ensure_cells must grow the physical backing");
    require(pool.backed_cells() >= grown_cells, "grown backing must cover the requested cells");
    const size_t grown = pool.backed_bytes();
    require(grown >= initial, "growth must not reduce the backing");
    if (pool.chunk_allocation_bytes() <= 2 * mib)
        require(grown >= initial + 4 * mib, "growth must add physical pages");

    const size_t verify_bytes =
        std::min(static_cast<size_t>(grown_cells) * config.cell_bytes, pool.backed_bytes());
    std::vector<uint8_t> pattern(verify_bytes), readback(verify_bytes);
    for (size_t i = 0; i < verify_bytes; ++i)
        pattern[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    require(cudaMemcpyAsync(pool.base(), pattern.data(), verify_bytes, cudaMemcpyHostToDevice, ctx.stream()) ==
                cudaSuccess, "VMM H2D copy into the mapped window");
    require(cudaMemcpyAsync(readback.data(), pool.base(), verify_bytes, cudaMemcpyDeviceToHost, ctx.stream()) ==
                cudaSuccess, "VMM D2H copy out of the mapped window");
    ctx.synchronize();
    require(readback == pattern, "VMM physical pages must hold the written bytes");

    // A request below the current backing must not reallocate.
    require(pool.ensure_cells(64), "ensure below capacity");
    require(pool.backed_bytes() == grown, "ensure below capacity must not remap pages");

    // Shrink back to the startup window; whole chunks only.
    require(pool.shrink_to_cells(config.initial_cells), "shrink_to_cells must reclaim tail chunks");
    require(pool.backed_bytes() <= initial, "shrink must not grow the backing");
    require(pool.backed_bytes() + pool.chunk_allocation_bytes() > 2 * mib,
            "shrink must retain the 2 MiB window");
    if (pool.granularity_bytes() <= 2 * mib && pool.chunk_allocation_bytes() == 2 * mib)
        require(pool.backed_cells() == config.initial_cells, "shrink must restore the startup cell count");

    pool.release();
    require(!pool.initialized() && pool.base() == nullptr && pool.backed_bytes() == 0,
            "VMM release must clear the mapping and physical pages");
    require(pool.init(config) && pool.ensure_cells(config.initial_cells), "VMM must re-init after a clean release");
    pool.release();

    // Invalid geometry must be rejected without crashing or leaking.
    VmmElasticKv broken;
    VmmElasticKv::Config invalid;
    invalid.cell_bytes = 0;
    invalid.max_cells = 0;
    require(!broken.init(invalid), "invalid VMM geometry must be rejected");
    require(!broken.vmm_supported() && broken.base() == nullptr, "invalid VMM must leave an inert pool");

    std::cout << "  [PASS] VMM elastic KV grow/verify/shrink/release\n";
}
#endif

}  // namespace fusionrt::test
