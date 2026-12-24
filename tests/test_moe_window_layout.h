#pragma once

#include "../src/core/moe_elastic_budget.h"
#include "../src/core/moe_loan.h"
#include "../src/core/moe_window_layout.h"
#include "../src/cuda/qwen4_prefill_policy.h"
#include "../src/models/cuda_prefill_rows.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/cuda/kv_view.h"

#include <stdexcept>
#include <vector>

namespace fusionrt::test {

inline void check_moe_window_layout() {
    {
        using detail::ElasticLoanPool;
        using detail::plan_elastic_loan;
        // A heat profile packs 4 x 256 experts into [256, 256, 256, 255].
        // The three full layers are not in the loader's VMM bucket.
        const ElasticLoanPool tail[] = {{{1, 0, 0}, 255, 1}};
        if (plan_elastic_loan(tail, 1, 1023, 700, 400).bytes)
            throw std::runtime_error("Loan charged fully resident experts as reclaimable");
        const auto fit = plan_elastic_loan(tail, 1, 1023 + 20, 900, 400);
        if (fit.bytes != 143 || fit.minimum != std::vector<int>{112})
            throw std::runtime_error("Loan failed to deduct fixed layers and an unpooled 20-byte head");

        // Capacity is 64 + 48 bytes, not 8 + 24 interchangeable slots.
        const ElasticLoanPool mixed[] = {{{4, 2, 2}, 11, 3}, {{1, 0, 1}, 25, 1}};
        const auto split = plan_elastic_loan(mixed, 1, 138, 82, 56);
        if (split.bytes != 56 || split.minimum != std::vector<int>{7, 13} ||
            plan_elastic_loan(mixed, 1, 138, 25, 113).bytes)
            throw std::runtime_error("Loan ignored codec bytes or one-slot-per-layer floor");

        // Two physical buckets can have equal strides but distinct codecs.
        // Each pool starts at 36 + 24 bytes. Five slots would still need
        // 28 + 16 bytes, so the 40-byte floor fits only four slots.
        const ElasticLoanPool aligned[] = {{{5, 0, 3}, 7, 1}, {{5, 0, 3}, 7, 1}};
        const auto rounded = plan_elastic_loan(aligned, 4, 112, 80, 40);
        if (rounded.rounding != 8 || rounded.bytes != 40 || rounded.minimum != std::vector<int>{4, 4} ||
            plan_elastic_loan(aligned, 4, 112, 80, 39).bytes)
            throw std::runtime_error("VMM bank rounding exceeded the available KV window");
        const ElasticLoanPool pinned[] = {{{1, 0, 1}, 4, 1}};
        if (plan_elastic_loan(pinned, 4, 8, 7, 1).bytes)
            throw std::runtime_error("Removing three slots cannot yield either plane's last mapping");
    }
    {
        constexpr size_t chunk = detail::kMoeBankChunkBytes;
        static_assert(detail::elastic_kv_window_pages(chunk * 2) == 1);
        static_assert(detail::elastic_kv_window_pages(chunk / 128) == 128);
        static_assert(detail::elastic_kv_window_pages(chunk / 3) == 4);
        static_assert(detail::elastic_kv_loan(chunk + 3, chunk, 3, 0, 10) == 0);
        static_assert(detail::elastic_kv_loan(chunk + 4, chunk, 3, 0, 10) == 1);
        static_assert(detail::elastic_kv_loan(chunk * 2, chunk, 3, 4, 10) == 5);
        static_assert(detail::elastic_kv_loan(chunk * 2, chunk, 3, 4, 4) == 0);
        detail::DecodeMemoryWindow samples;
        if (!samples.advance(123, 128) || samples.advance(127, 128) || !samples.advance(134, 128) ||
            samples.advance(125, 128) || samples.advance(128, 128) || !samples.advance(387, 128))
            throw std::runtime_error("Decode residency sampling missed a strided page crossing or repeated after rollback");
    }
    static_assert(detail::elastic_expert_floor(1024, 850, 0, -1, true) == 1024);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, -1, false, true) == 1024);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, -1, true, true) == 0);
    static_assert(detail::elastic_expert_floor(1024, 850, 128, -1, true, true) == 128);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, 70, true, true) == 70);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, 70, false) == 850);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, 70, true) == 70);
    static_assert(detail::elastic_expert_floor(1024, 850, 128, 70, true) == 128);
    static_assert(detail::elastic_expert_floor(1024, 850, 0, 900, true) == 900);
#ifdef FUSIONRT_ENABLE_CUDA
    static_assert(prefill_residual_column_bytes(1024, true) == 1023 * sizeof(float));
    static_assert(prefill_residual_column_bytes(2048, true) == 2048 * sizeof(uint16_t));
    static_assert(prefill_residual_column_bytes(8192, false) == 8192 * sizeof(float));
#endif
    static_assert(detail::prefill_phase_rows(0, 1024, 256, 64, 10, 160) == 1024);
    static_assert(detail::prefill_phase_rows(0, 1025, 256, 64, 10, 159) == 768);
    static_assert(detail::prefill_phase_rows(511, 600, 256, 64, 10, 160) == 512);
    static_assert(detail::prefill_phase_rows(1024, 400, 256, 64, 10, 160) == 256);
    static_assert(detail::prefill_phase_rows(1024, 33, 256, 64, 10, 0) == 33);
    static_assert(detail::prefill_phase_rows(0, 1024, 256, 64, 0, 0) == 1024);

    // Sweep every end position, including unaligned cached prefixes. Losing
    // even the last byte of a KV page must not cause a stall or an overrun.
    constexpr int sweep = detail::kMoePrefillSweepRows + kMoePrefillUbatchMax;
    constexpr size_t page_bytes = 4096;
    for (int end = 0; end <= (1 << 20); ++end) {
        const int start = (end / kKvPageTokens) % kKvPageTokens;
        const int count = end - start;
        const size_t full = ((end + kKvPageTokens - 1) / kKvPageTokens) * page_bytes;
        const auto phase = [&](size_t room) {
            return detail::prefill_phase_rows(start, count, sweep, kKvPageTokens, page_bytes, room);
        };
        const int minimum = std::min(sweep, count);
        const int partial = phase(full ? full - 1 : 0);
        if (phase(full) != count || phase(0) != minimum || partial < minimum || partial > count ||
            (count > sweep && (partial == count || partial % sweep != 0)))
            throw std::runtime_error("Elastic prefill lost progress or crossed a KV page boundary");
    }
    constexpr size_t unit = 589824;
    using Triple = std::array<size_t, 3>;
    constexpr Triple stride{unit, unit, unit};
    const auto check = [&](size_t slots, size_t a, size_t b, size_t chunk) {
        const size_t old = std::max(a, b) + 2 * chunk;
        const Triple bytes{chunk * unit, chunk * unit, chunk * unit};
        const auto plan = detail::plan_moe_windows(slots, slots - old, a, b, stride, bytes, 256);
        size_t optimum = old;
        for (size_t i = 0; i <= 6; ++i)
            for (size_t j = 0; j <= 6 - i; ++j)
                optimum = std::min(optimum, std::max({a + i * chunk, b + j * chunk, (6 - i - j) * chunk}));
        if (optimum == old) {
            if (plan) throw std::runtime_error("Unnecessary MoE window remap");
            return;
        }
        if (!plan || plan->retained != slots - optimum)
            throw std::runtime_error("Incorrect retained MoE slot count");
        Triple end{slots - a, slots - b, slots};
        for (const auto& window : plan->windows) {
            for (const auto& slice : window) {
                if (slice.first < plan->retained || slice.first + chunk != end.at(slice.bank))
                    throw std::runtime_error("MoE window overlaps weights or scratch");
                end.at(slice.bank) = slice.first;
            }
        }
    };
    check(2240, 915, 979, 237);
    check(3164, 915, 979, 215);
    for (size_t a = 0; a < 16; ++a)
        for (size_t b = 0; b < 16; ++b)
            for (size_t n = 1; n <= 8; ++n) check(32, a, b, n);
    constexpr Triple bytes{unit, unit, unit};
    if (detail::plan_moe_windows(10, 1, 5, 5, {unit, 0, unit}, bytes, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, {unit, unit, unit + 1}, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, bytes, 0) ||
        detail::plan_moe_windows(10, 1, 11, 5, stride, bytes, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, {unit + 1, unit + 1, unit + 1}, 256) ||
        detail::plan_moe_windows(2, 0, 1, 1, stride, bytes, 256))
        throw std::runtime_error("Invalid MoE window plan accepted");

    auto verify_borrow_layout = [](std::span<const detail::MoeBorrowPool> pools,
                                   const detail::MoeBorrowLayout& layout,
                                   size_t alignment, const std::array<size_t, 3>& expected_min_need, size_t windows = 2) {
        if (layout.retained.size() != pools.size())
            throw std::runtime_error("Borrow layout retained size mismatch");
        std::vector<detail::MoeBorrowSlice> all;
        if (layout.scratch.valid()) all.push_back(layout.scratch);
        if (layout.aux.valid()) all.push_back(layout.aux);
        for (size_t w = 0; w < windows; ++w)
            for (size_t p = 0; p < 3; ++p) {
                if (expected_min_need[p] && (!layout.windows[w][p].valid() ||
                    layout.windows[w][p].bytes < expected_min_need[p]))
                    throw std::runtime_error("Borrow layout missing window plane");
                if (layout.windows[w][p].valid()) all.push_back(layout.windows[w][p]);
            }
        for (size_t i = 0; i < all.size(); ++i) {
            const auto& s = all[i];
            if (s.pool >= pools.size() || s.bank >= 3 || !pools[s.pool].stride[s.bank])
                throw std::runtime_error("Borrow slice references invalid bank");
            const size_t cap = pools[s.pool].slots * pools[s.pool].stride[s.bank];
            if (s.offset % alignment != 0 || s.offset + s.bytes > cap ||
                s.offset < layout.retained[s.pool] * pools[s.pool].stride[s.bank] ||
                layout.retained[s.pool] == 0)
                throw std::runtime_error("Borrow slice violates alignment, bounds, or retention");
            for (size_t j = i + 1; j < all.size(); ++j) {
                const auto& t = all[j];
                if (s.pool == t.pool && s.bank == t.bank &&
                    s.offset < t.offset + t.bytes && t.offset < s.offset + s.bytes)
                    throw std::runtime_error("Borrow slices overlap");
            }
        }
    };

    // 1. Single-pool equal-stride (NVFP4 shape): scratch in bank 0, aux in bank 1, matches optimal retention.
    {
        const std::array<detail::MoeBorrowPool, 1> nv{{{3779, 3 * unit, {unit, unit, unit}}}};
        const size_t sc = size_t{1132} << 20;
        const size_t ax = size_t{1024} << 20;
        const auto cold = [&](std::span<const size_t> ret) -> Triple {
            const size_t c = ret[0] < 2000 ? 220 : 190;
            return {c * unit, c * unit, c * unit};
        };
        const auto layout = detail::plan_moe_borrow_layout(nv, sc, ax, 256, cold);
        if (!layout || layout->scratch.bank != 0 || layout->aux.bank != 1)
            throw std::runtime_error("NVFP4 borrow layout did not preserve bank 0/1 preference");
        verify_borrow_layout(nv, *layout, 256, cold(layout->retained));
    }

    {
        const std::array<detail::MoeBorrowPool, 1> tight{{{10, 3 * unit, stride}}};
        const auto cold = [&](std::span<const size_t>) -> Triple { return {6 * unit, 6 * unit, 6 * unit}; };
        if (detail::plan_moe_borrow_layout(tight, unit, unit, 256, cold))
            throw std::runtime_error("Double window overcommitted the expert banks");
        const auto plan = detail::plan_moe_borrow_layout(tight, unit, unit, 256, cold, 1);
        if (!plan || plan->windows[1][0].valid())
            throw std::runtime_error("Compact window unavailable or allocated a second upload");
        verify_borrow_layout(tight, *plan, 256, cold(plan->retained), 1);
    }

    {
        // Both pools can hold scratch. Only the second can hold a full plane.
        const std::array<detail::MoeBorrowPool, 2> mixed{{
            {8, 3 * unit, stride}, {7, 6 * unit, {2 * unit, 2 * unit, 2 * unit}}}};
        const auto cold = [&](std::span<const size_t>) -> Triple { return {10 * unit, 10 * unit, 10 * unit}; };
        const auto plan = detail::plan_moe_borrow_layout(mixed, 6 * unit, 2 * unit, 256, cold, 1);
        if (!plan || plan->scratch.pool != 0)
            throw std::runtime_error("Narrow scratch stranded the only wide upload bank");
        verify_borrow_layout(mixed, *plan, 256, cold(plan->retained), 1);
    }

    // 2. Single-pool unequal-stride (Clover IQ3_XXS/IQ3_XXS/IQ3_S): succeeds where plan_moe_windows rejects.
    {
        constexpr size_t g = 401408, u = 401408, d = 450560;
        const std::array<detail::MoeBorrowPool, 1> clover{{{6229, g + u + d, {g, u, d}}}};
        const auto cold = [&](std::span<const size_t> ret) -> Triple {
            const size_t c = ret[0] < 3000 ? 220 : 160;
            return {c * g, c * u, c * d};
        };
        const auto layout = detail::plan_moe_borrow_layout(clover, size_t{512} << 20, 0, 256, cold);
        if (!layout) throw std::runtime_error("Unequal-stride Clover borrow layout failed");
        verify_borrow_layout(clover, *layout, 256, cold(layout->retained));
    }

    // 3. Multi-pool mixed-quant (Qwen4 UD-Q4_K_M at 128K/256K): 3 pools together fit 24K and 32K sweeps.
    {
        const std::array<detail::MoeBorrowPool, 3> gguf{{
            {609, 557056 + 557056 + 720896, {557056, 557056, 720896}},
            {1665, 589824 + 589824 + 720896, {589824, 589824, 720896}},
            {668, 720896 + 720896 + 860160, {720896, 720896, 860160}},
        }};
        const auto cold = [&](std::span<const size_t> ret) -> Triple {
            const size_t c0 = ret[0] < 400 ? 256 : 200;
            const size_t c1 = ret[1] < 400 ? 256 : 200;
            const size_t c2 = ret[2] < 400 ? 256 : 200;
            return {
                std::max({c0 * 557056, c1 * 589824, c2 * 720896}),
                std::max({c0 * 557056, c1 * 589824, c2 * 720896}),
                std::max({c0 * 720896, c1 * 720896, c2 * 860160}),
            };
        };
        // 24K sweep at 256K: scratch ~880 MiB, aux 768 MiB. Single pool 1 alone cannot fit all 8 buffers cleanly,
        // while 3 pools together succeed with high retention.
        const auto layout = detail::plan_moe_borrow_layout(gguf, size_t{880} << 20, size_t{768} << 20, 256, cold);
        if (!layout) throw std::runtime_error("Multi-pool Qwen4 GGUF 24K borrow layout failed");
        verify_borrow_layout(gguf, *layout, 256, cold(layout->retained));
    }

    // 4. Multi-pool elastic shrink/regrow budget symmetry: 3 pools yield 1x kv_over, not 3x.
    {
        constexpr size_t mib = size_t{1} << 20;
        constexpr size_t floor = size_t{24} << 20;
        const std::array<detail::ElasticPoolState, 3> initial{{
            {280*mib, 0, floor, 280*mib},
            {800*mib, 0, floor, 800*mib},
            {380*mib, 0, floor, 380*mib},
        }};
        const size_t target_kv = size_t{324} << 20;  // 300 MiB above floor
        const size_t need = detail::aggregate_elastic_reclaim_need(initial, target_kv, false);
        if (detail::aggregate_elastic_reclaim_need(initial, floor, 3 * mib) != 3 * mib ||
            detail::aggregate_elastic_reclaim_need(initial, floor, 127 * mib) != 127 * mib)
            throw std::runtime_error("Elastic retry must use the failed allocation size");
        if (need != (size_t{300} << 20))
            throw std::runtime_error("Aggregate elastic reclaim need mismatch");
        const std::array<size_t, 3> weights{initial[0].shrinkable_bytes, initial[1].shrinkable_bytes,
                                            initial[2].shrinkable_bytes};
        const auto shares = detail::distribute_weighted_bytes(need, weights);
        if (shares[0] + shares[1] + shares[2] != need)
            throw std::runtime_error("Weighted elastic shrink shares do not sum to target");

        // After shrinking ~300 MiB total across 3 pools, asking for the same 324 MiB must need 0 more.
        std::array<detail::ElasticPoolState, 3> shrunk = initial;
        for (size_t i = 0; i < 3; ++i) shrunk[i].yielded_bytes = shares[i];
        if (detail::aggregate_elastic_reclaim_need(shrunk, target_kv, false) != 0)
            throw std::runtime_error("Shrunk multi-pool elastic state still requests extra reclaim");

        // One release cannot independently pay for both KV and its index.
        const std::array<detail::ElasticPoolState, 1> charged{{{300*mib, 300*mib, floor, 0}}};
        if (detail::aggregate_elastic_reclaim_need(charged, target_kv, false, 20 * mib) != 20 * mib ||
            detail::aggregate_elastic_reclaim_need(charged, target_kv - 20 * mib, false, 20 * mib) != 0 ||
            detail::aggregate_elastic_reclaim_need(charged, target_kv + mib, false, 20 * mib) != 20 * mib ||
            detail::aggregate_elastic_reclaim_need(initial, floor, false, 20 * mib) != 20 * mib)
            throw std::runtime_error("Elastic side-state commitment charged incorrectly");

        // Independent driver mappings returned 16 bytes. Only those bytes
        // count against the outstanding commitment, regardless of slot count.
        const std::array<detail::ElasticPoolState, 1> partial{{{28, 16, 0, 12}}};
        if (detail::aggregate_elastic_reclaim_need(partial, 20, 0) != 4 ||
            detail::plan_elastic_regrow(partial, 20, 100).pool_grow_bytes[0] != 0 ||
            detail::plan_elastic_regrow(partial, 4, 100).pool_grow_bytes[0] != 12)
            throw std::runtime_error("Loan repayment must use physical bytes returned by the driver");

        // When KV shrinks back to 124 MiB (100 MiB above floor), pools regrow ~200 MiB total (holding 1x 100 MiB).
        const auto regrow = detail::plan_elastic_regrow(shrunk, size_t{124} << 20, size_t{512} << 20);
        const size_t held = (regrow.pool_kv_reserved[0] - floor) + (regrow.pool_kv_reserved[1] - floor) +
                            (regrow.pool_kv_reserved[2] - floor);
        if (held != (size_t{100} << 20))
            throw std::runtime_error("Multi-pool regrow KV holdback does not equal 1x kv_over");
        const size_t total_grow = regrow.pool_grow_bytes[0] + regrow.pool_grow_bytes[1] + regrow.pool_grow_bytes[2];
        if (total_grow != 200*mib)
            throw std::runtime_error("Multi-pool regrow total budget mismatch");
        const std::array<detail::ElasticPoolState, 2> equal{{
            {8*mib, 8*mib, floor, 0}, {8*mib, 8*mib, floor, 0}
        }};
        const auto round = [](size_t, size_t grant) { return grant - grant % (2*mib); };
        for (size_t excess = 0; excess <= 16; ++excess) {
            for (size_t available = 1; available <= 16; ++available) {
                const auto plan = detail::plan_elastic_regrow(equal, floor + excess*mib, available*mib, round);
                if (plan.pool_grow_bytes[0] + plan.pool_grow_bytes[1] !=
                    round(0, std::min(available, 16 - excess)*mib))
                    throw std::runtime_error("Multi-pool fractional budgets must buy whole mappings where possible");
                for (size_t i = 0; i < equal.size(); ++i) {
                    if (plan.pool_grow_bytes[i] && plan.pool_grow_bytes[i] + plan.pool_kv_reserved[i] >
                        floor + equal[i].yielded_bytes)
                        throw std::runtime_error("Elastic holdback must fit each pool's remaining unmapped bytes");
                }
            }
        }
        const auto mixed = detail::plan_elastic_regrow(equal, floor + 13*mib, 8*mib,
            [](size_t i, size_t room) { const size_t page = (i ? 2 : 4)*mib; return room - room % page; });
        if (mixed.pool_grow_bytes[0] || mixed.pool_grow_bytes[1] != 2*mib)
            throw std::runtime_error("A larger bank must not strand a smaller pool's affordable page");
    }

    // 5. QSA transient dequant headroom: 0 for non-QSA or F16 KV, 1x plane for K4V4 cells, 2x for TQ3/Q8_0.
    {
        if (qwen4_prefill::qsa_dequant_scratch_bytes(false, 32, DType::K4V4, 262144, 16, 2, 256) != 0)
            throw std::runtime_error("Non-QSA model must request 0 QSA dequant headroom");
        if (qwen4_prefill::qsa_dequant_scratch_bytes(true, 32, DType::F16, 262144, 16, 2, 256) != 0)
            throw std::runtime_error("Unquantized F16 KV must request 0 QSA dequant headroom");
        const size_t k4v4_256k  = qwen4_prefill::qsa_dequant_scratch_bytes(true, 32, DType::K4V4,  262144, 16, 2, 256);
        const size_t nvfp4_256k = qwen4_prefill::qsa_dequant_scratch_bytes(true, 32, DType::NVFP4, 262144, 16, 2, 256);
        const size_t tq3_256k   = qwen4_prefill::qsa_dequant_scratch_bytes(true, 32, DType::TQ3,   262144, 16, 2, 256);
        if (k4v4_256k != (size_t{272} << 20))
            throw std::runtime_error("K4V4 packed-cell QSA headroom at 256K must be 272 MiB");
        if (nvfp4_256k != (size_t{272} << 20))
            throw std::runtime_error("NVFP4 packed-cell QSA headroom at 256K must be 272 MiB");
        if (tq3_256k != (size_t{528} << 20))
            throw std::runtime_error("TQ3 2-plane QSA headroom at 256K must be 528 MiB");
    }
}

}  // namespace fusionrt::test
