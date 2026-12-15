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

    ElasticSlotBorrower unbound;
    require(!unbound.enter_prefill(4096) && !unbound.leave_prefill().released,
            "Unbound borrower must stay idle");

    ElasticSlotBorrower borrower(arena);
    const auto& limits = borrower.config();
    const int tokens = limits.min_prefill_tokens;
    require(!borrower.enter_prefill(tokens - 1) && !borrower.active(), "Short prompts must not borrow");
    require(!borrower.enter_prefill_slots(tokens, 1, 2), "Each window must have room for a slot");

    const auto verify_borrow = [&](int windows) {
        const auto plan = borrower.plan();
        require(plan.active && plan.window_count() == windows && plan.borrow_begin > 0,
                "Borrow must leave a hot prefix");
        int next = plan.borrowed().begin;
        for (int window = 0; window < windows; ++window) {
            const auto ring = plan.rings[window];
            require(!ring.empty() && ring.begin == next, "Rings must cover the tail without overlap");
            next = ring.end;
        }
        require(next == arena.l1_slots(), "Borrowed tail exceeds or misses resident slots");
        require(!borrower.enter_prefill(tokens) && borrower.plan().borrow_begin == plan.borrow_begin,
                "Double enter changed an active plan");

        std::vector<int32_t> displaced;
        for (int slot = plan.borrowed().begin; slot < plan.borrowed().end; ++slot)
            displaced.push_back(arena.slot_expert(slot));
        const auto restored = borrower.leave_prefill();
        require(restored.released && !borrower.active() && restored.restored.begin == plan.borrowed().begin &&
                restored.restored.end == plan.borrowed().end, "Leave did not release the borrowed range");
        require(std::ranges::is_permutation(restored.refill_list, displaced),
                "Refill must contain every displaced expert exactly once");
        require(std::ranges::is_sorted(restored.refill_list, std::greater{}, [&](int32_t expert) {
            return arena.placement_heat(expert);
        }), "Refill must be hottest first");
        require(!borrower.leave_prefill().released, "An inactive borrower cannot release twice");
    };
    for (const auto& [fraction, bound] : {std::pair{0., limits.min_fraction}, std::pair{1., limits.max_fraction}}) {
        require(borrower.enter_prefill(tokens, fraction), "A clamped borrow must fit");
        require(borrower.plan().borrowed_slots() == std::lround(bound * arena.l1_slots()),
                "Borrow did not respect its configured bound");
        verify_borrow(ElasticSlotPlan::kRingCount);
    }
    require(borrower.enter_prefill_slots(tokens, 1, 1), "One slot must fit a single window");
    verify_borrow(1);

    std::cout << "  [PASS] Elastic slot borrower rings, hot prefix and refill ordering\n";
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
    require(VmmElasticKv::is_supported(ctx.info().device_id), "static VMM probe must agree with init");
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
    const auto projected = pool.backing_for_cells(grown_cells);
    require(pool.backed_bytes() == initial, "Predicting expert capacity must not change physical residency");
    require(pool.ensure_cells(grown_cells), "ensure_cells must grow the physical backing");
    require(pool.backed_bytes() == projected, "Physical growth includes VMM alignment for every plane");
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
    const auto retained = pool.backing_for_cells(config.initial_cells);
    require(pool.backing_for_cells(0) == 0 && retained == initial,
            "Only complete chunks may be released from an elastic bank");
    require(pool.shrink_to_cells(config.initial_cells), "shrink_to_cells must reclaim tail chunks");
    require(pool.backed_bytes() == retained, "VMM release must match the predicted commitment");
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
