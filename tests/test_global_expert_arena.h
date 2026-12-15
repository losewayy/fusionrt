#pragma once

#include "test_support.h"
#include "../src/core/global_expert_arena.h"
#include "../src/core/moe_prefetch.h"
#include "../src/bench/real_bench.h"

#include <array>
#include <cmath>

namespace fusionrt::test {

inline void test_real_bench_fixtures() {
    std::cout << "Testing real-text benchmark fixtures and report formatting...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    using Fixture = bench::RealFixture;
    require(bench::parse_real_fixtures("all").size() == 3, "all expands to the default suite");
    require(bench::parse_real_fixtures("conv,conv,code,struct") ==
            std::vector{Fixture::conv, Fixture::code, Fixture::struct_json}, "fixture aliases and deduplication");
    const auto reject = [&](auto parse) {
        try { parse(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid benchmark argument accepted");
    };
    reject([] { (void)bench::parse_real_fixtures("conv,nope"); });
    reject([] { (void)bench::parse_prefill_lengths("4096,-1"); });
    require(bench::parse_prefill_lengths("0,4096,16384") == std::vector{0, 4096, 16384}, "prefill limits");

    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback(1024);
    for (const auto fixture : {Fixture::prose, Fixture::conv})
        require(bench::build_real_prompt(fixture, 2048, tokenizer).size() == 2048, "exact prompt token budget");

    bench::RealBenchReport report;
    report.runs.push_back({.fixture = "conv", .prompt_kind = "ctx4096", .prompt_tokens = 4096,
                           .vram_hit_pct = 93.5, .tokens_per_window = 18.5});
    const auto markdown = report.markdown();
    require(markdown.find("| conv | ctx4096 |") != std::string::npos, "markdown row must render");
    require(markdown.find("tok/window") != std::string::npos, "markdown must expose tokens/window");
    const auto json = JsonValue(report.json()).dump();
    require(json.find("fusionrt.real_bench.v1") != std::string::npos, "json schema");
    require(json.find("\"vram_hit_pct\"") != std::string::npos, "json hit rate field");
    require(json.find("\"tokens_per_window\"") != std::string::npos, "json window field");
    std::cout << "  [PASS] bench-real fixtures, prompt generation and Markdown/JSON reports\n";
}

inline void test_global_expert_arena() {
    std::cout << "Testing unified global expert arena...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    require(GlobalExpertArena::global_id(3, 17, 128) == 3 * 128 + 17, "uniform global addressing");
    int layer = -1, expert = -1;
    GlobalExpertArena::split_id(GlobalExpertArena::global_id(5, 9, 32), 32, &layer, &expert);
    require(layer == 5 && expert == 9, "global id split round-trip");

    // L1/L2 exact complement through promotion and eviction.
    {
        GlobalExpertArena::Config config{};
        config.num_layers = 2;
        config.experts_per_layer = 8;
        config.l1_slots = 4;
        config.recent_window = 8;
        config.recent_min = 1;
        config.swap_decay = 1.0;
        config.swap_margin = 1.0;
        GlobalExpertArena arena(config);
        require(arena.total_experts() == 16 && arena.l1_slots() == 4 && arena.l2_slots() == 12,
                "arena geometry");
        require(arena.check_invariants(), "initial complement invariant");
        // seed_uniform assigns slots round-robin: 0, 8, 1, 9.
        require(arena.l1_slot(0) >= 0 && arena.l1_slot(8) >= 0, "uniform seed round-robin");

        const std::array<int32_t, 4> hot_layer1{0, 1, 2, 3};
        for (int tick = 0; tick < 4; ++tick) arena.observe_routing(1, hot_layer1);
        auto plan = arena.plan_swaps(4);
        require(!plan.empty(), "planning must promote observed cold experts");
        size_t committed = 0;
        for (const auto& op : plan) committed += arena.commit_swap(op) ? 1 : 0;
        require(committed == plan.size(), "every planned swap must commit");
        require(arena.check_invariants(), "complement invariant after swaps");
        require(arena.swap_count() == plan.size(), "swap counter");
        require(arena.l1_slot(GlobalExpertArena::global_id(1, 0, 8)) >= 0, "hot expert must be resident");

        std::vector<int> seen(static_cast<size_t>(arena.total_experts()), 0);
        for (int32_t gid = 0; gid < arena.total_experts(); ++gid) {
            if (arena.l1_slot(gid) >= 0) {
                require(arena.l2_index(gid) == -1, "resident experts own no L2 index");
                continue;
            }
            const int index = arena.l2_index(gid);
            require(index >= 0 && index < arena.l2_slots() && !seen[static_cast<size_t>(index)],
                    "host experts must own unique dense L2 indices");
            seen[static_cast<size_t>(index)] = 1;
        }

        // The current routing batch is protected from eviction.
        const std::array<int32_t, 1> cold4{4};
        for (int tick = 0; tick < 6; ++tick) arena.observe_routing(0, cold4);
        const std::array<int32_t, 1> protected_expert{0};
        arena.observe_routing(1, protected_expert);  // gid 8 is now the current batch
        plan = arena.plan_swaps(1);
        require(!plan.empty(), "a hotter cold expert must be promotable");
        require(plan.front().promote_expert == GlobalExpertArena::global_id(0, 4, 8), "expected promotion");
        require(plan.front().evict_expert != GlobalExpertArena::global_id(1, 0, 8),
                "observed experts are never evicted");
        require(arena.commit_swap(plan.front()), "commit planned promotion");

        // A swap planned against stale state must be rejected, not corrupt the table.
        require(!arena.commit_swap(plan.front()), "stale swaps must be rejected");
        require(arena.check_invariants(), "complement invariant after a rejected swap");
        for (int step = 0; step < 64; ++step) {
            const std::array<int32_t, 1> routes{step / 16};
            arena.observe_routing(step % 2, routes);
            for (const auto& swap : arena.plan_swaps(2)) (void)arena.commit_swap(swap);
        }
        require(arena.check_invariants(), "Complement invariant after repeated adaptations");
    }

    {
        GlobalExpertArena::Config cfg;
        cfg.num_layers = 1;
        cfg.experts_per_layer = 4;
        cfg.l1_slots = 1;
        cfg.recent_min = 1;
        GlobalExpertArena arena(cfg);
        const std::array<int32_t, 4> repeated{3, 3, 3, 3};
        const std::array<std::pair<int, std::span<const int32_t>>, 1> routes{{{0, repeated}}};
        size_t cursor = 0;
        arena.observe_layer_routes(0, repeated);
        require(!arena.plan_batch_swaps(routes, 1, 1, cursor).empty(), "Ordinary placement follows heat");
        require(arena.plan_batch_swaps(routes, 1, 1, cursor, false, -1, 0, true).empty(),
                "Repeated ranks do not pay for a staged expert copy in one window");
        require(!arena.plan_batch_swaps(routes, 1, 1, cursor, true, -1, 0, true).empty(),
                "Forced placement must ignore the transfer estimate");
        for (int i = 0; i < 4; ++i) arena.observe_layer_routes(0, repeated);
        require(!arena.plan_batch_swaps(routes, 1, 1, cursor, false, -1, 0, true).empty(),
                "Sustained demand pays for the copy");
    }

    {
        GlobalExpertArena::Config cfg;
        cfg.num_layers = 2;
        cfg.experts_per_layer = 8;
        cfg.l1_slots = 6;
        cfg.recent_min = 1;
        GlobalExpertArena arena(cfg);
        const std::array<int32_t, 2> ids{6, 7};
        const std::array<std::pair<int, std::span<const int32_t>>, 2> routes{{{0, ids}, {1, ids}}};
        size_t cursor = 0;
        require(arena.plan_batch_swaps(routes, 4, 1, cursor, true, 4, 4).empty(),
                "an empty rotation range cannot evict core slots");
        const auto plan = arena.plan_batch_swaps(routes, 4, 1, cursor, true, 5, 3);
        require(plan.size() == 2 && plan[0].evict_slot == 3 && plan[1].evict_slot == 4 &&
                plan[0].promote_expert == 6 && plan[1].promote_expert == 14,
                "bounded victims and independent per-layer ranking");
        std::vector<std::pair<int32_t, int32_t>> batch;
        for (const auto& op : plan) {
            require(arena.release_slot_for_swap(op.evict_slot, op.evict_expert), "reserve a victim");
            batch.emplace_back(op.evict_slot, op.promote_expert);
        }
        auto invalid = batch;
        invalid.back().second = invalid.front().second;
        require(!arena.complete_swaps(invalid) && arena.swap_count() == 0,
                "duplicate donors cannot be published");
        invalid = batch;
        invalid.back().first = invalid.front().first;
        require(!arena.complete_swaps(invalid) && arena.l1_slot(batch[0].second) < 0,
                "invalid batch must restore every reservation");
        require(arena.complete_swaps(batch) && arena.check_invariants() && arena.swap_count() == batch.size(),
                "publish the valid batch exactly once");
        require(!arena.complete_swaps(batch) && arena.check_invariants(), "reject a stale publication");
    }

    {
        struct FprofFixture {
            std::string path = "test-global-arena.fprof";
            ~FprofFixture() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } fixture;
        GlobalExpertArena::Config config{};
        config.num_layers = 2;
        config.experts_per_layer = 4;
        config.l1_slots = 3;
        config.recent_window = 8;
        GlobalExpertArena arena(config);
        const std::array<int32_t, 2> hot{0, 1};
        for (int tick = 0; tick < 10; ++tick) arena.observe_routing(0, hot);
        const std::array<int32_t, 1> tail{3};
        for (int tick = 0; tick < 3; ++tick) arena.observe_routing(1, tail);
        require(arena.save_fprof(fixture.path), "save .fprof");
        constexpr std::array expert_counts{4, 4, 4};
        fusionrt::MoePrefetchPredictor transitions(expert_counts, 42);
        require(!transitions.load(fixture.path), "old .fprof must not seed transitions");
        const std::array<int32_t, 2> from{0, 1}, to{2, 3};
        for (int tick = 0; tick < 8; ++tick) transitions.observe(2, 2, from, to, 2, 1, 1);
        require(arena.save_fprof(fixture.path, transitions.fprof_section()), "save transitions");
        GlobalExpertArena loaded(config);
        require(loaded.load_fprof(fixture.path), "load .fprof");
        fusionrt::MoePrefetchPredictor restored(expert_counts, 42), mismatch(expert_counts, 43);
        require(restored.load(fixture.path) && !mismatch.load(fixture.path), "transition model signature");
        const std::array<int32_t, 4> slots{-1, -1, -1, 0};
        std::array<fusionrt::MoePrefetchPredictor::Candidate, 2> picks;
        require(restored.predict(0, 2, from, slots, picks) == 1 && picks.front().expert == 2,
                "same-token co-occurrence and resident filter");
        require(loaded.check_invariants(), "fprof seeded invariants");
        for (int32_t gid = 0; gid < arena.total_experts(); ++gid) {
            const double expected = arena.heat(gid);
            const double actual = loaded.heat(gid);
            require(std::abs(actual - expected) <= 1e-9 * std::max(1.0, expected), ".fprof heat round-trip");
        }
        const auto ranked = loaded.ranked_heat();
        require(!ranked.empty() && loaded.l1_slot(ranked.front()) >= 0, "fprof must seed the hottest expert");
        GlobalExpertArena missing(config);
        require(!missing.load_fprof("test-global-arena-missing.fprof"), "absent .fprof must fall back gracefully");
    }

    // Dynamic L1 shrink & regrow for VMM elastic KV<->MoE frame sharing.
    {
        GlobalExpertArena::Config config{};
        config.num_layers = 2;
        config.experts_per_layer = 6;
        config.l1_slots = 6;
        config.recent_window = 16;
        GlobalExpertArena arena(config);
        const std::array<double, 6> h0{10.0, 8.0, 6.0, 5.0, 2.0, 1.0};
        const std::array<double, 6> h1{9.0, 7.0, 4.0, 3.0, 1.5, 0.5};
        arena.set_heat(0, h0);
        arena.set_heat(1, h1);
        require(arena.seed_from_heat(), "seed_from_heat before shrink");
        require(arena.check_invariants(), "invariants before shrink");
        const int32_t evicted_tail = arena.slot_expert(5);
        require(arena.shrink_l1_slots(4), "shrink L1 from 6 to 4");
        require(arena.l1_slots() == 4 && arena.resident_count() == 4, "shrunk L1 slot count");
        require(arena.l1_slot(evicted_tail) < 0 && arena.l2_index(evicted_tail) >= 0, "tail expert moved to L2");
        require(arena.check_invariants(), "invariants after shrink");
        const auto added = arena.grow_l1_slots(6);
        require(added.size() == 2 && arena.l1_slots() == 6 && arena.resident_count() == 6, "regrown L1 slot count");
        require(arena.check_invariants(), "invariants after regrow");
        require(!arena.shrink_l1_slots(7) && !arena.shrink_l1_slots(-1), "invalid shrink bounds rejected");
    }

    std::cout << "  [PASS] GlobalExpertArena addressing, L1/L2 complement, resize and .fprof\n";
}

}  // namespace fusionrt::test
