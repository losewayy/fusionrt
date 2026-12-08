#pragma once

#include "test_support.h"
#include "../src/core/global_expert_arena.h"
#include "../src/core/moe_prefetch.h"
#include "../src/bench/real_bench.h"

#include <array>
#include <cmath>

namespace fusionrt::test {

namespace arena_detail {

// Deterministic low-discrepancy draw over a normalized cumulative table. Integer
// scrambling keeps the sequence identical on MSVC and GCC (no RNG library drift).
inline int zipf_pick(const std::vector<double>& cumulative, uint64_t tick, int layer) {
    uint64_t h = tick * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(layer + 1) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), u);
    return static_cast<int>(std::min<size_t>(static_cast<size_t>(it - cumulative.begin()), cumulative.size() - 1));
}

}  // namespace arena_detail

inline void test_real_bench_fixtures() {
    std::cout << "Testing real-text benchmark fixtures and report formatting...\n";
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    const auto all = bench::parse_real_fixtures("all");
    require(all.size() == 3, "parse_real_fixtures(all) must return all three fixtures");
    require(bench::parse_real_fixtures("code") == std::vector{bench::RealFixture::code} &&
            bench::real_fixture_text(bench::RealFixture::code).find("write_file") != std::string::npos,
            "code fixture must be an explicit Coding Agent edit workload");
    require(bench::parse_real_fixtures("conv,prose").size() == 2, "comma separated fixture subset");
    require(bench::parse_real_fixtures("conv,conv").size() == 1, "duplicate fixtures must be collapsed");
    require(bench::real_fixture_from_name("struct").has_value(), "struct fixture alias");
    require(!bench::real_fixture_from_name("bogus").has_value(), "unknown fixture must be rejected");
    bool threw = false;
    try {
        (void)bench::parse_real_fixtures("conv,nope");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "unknown fixture names must throw");

    const auto lengths = bench::parse_prefill_lengths("0,4096,16384");
    require(lengths == std::vector<int>({0, 4096, 16384}), "prefill length parsing");
    threw = false;
    try {
        (void)bench::parse_prefill_lengths("4096,-1");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "negative prefill lengths must throw");

    const auto prose = bench::real_fixture_text(bench::RealFixture::prose);
    require(prose.size() > 600 && prose.find("memory") != std::string::npos, "prose fixture body");
    const auto structured = bench::real_fixture_text(bench::RealFixture::struct_json);
    require(structured.find("\"schema\"") != std::string::npos, "structured fixture must contain JSON");
    const auto expanded = bench::expand_real_prompt(bench::RealFixture::prose, 12000);
    require(expanded.size() >= 12000, "expanded prose must reach the requested size");

    // Prompt generation is exercised through the byte fallback vocabulary
    // (one token per byte), so no model checkpoint is required.
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback(1024);
    for (const int target : {256, 2048}) {
        const auto ids = bench::build_real_prompt(bench::RealFixture::prose, target, tokenizer);
        require(ids.size() == static_cast<size_t>(target), "prompt builder must hit the target token length");
    }
    const auto conv_ids = bench::build_real_prompt(bench::RealFixture::conv, 512, tokenizer);
    require(conv_ids.size() == 512u, "conversation prompt builder length");

    bench::RealBenchReport report;
    report.model = "model.gguf";
    report.backend = "cuda";
    report.kv_dtype = "q8_0";
    report.graph = "true";
    report.load_ms = 123.5;
    bench::RealBenchStats stats;
    stats.fixture = "conv";
    stats.prompt_kind = "ctx4096";
    stats.prompt_tokens = 4096;
    stats.generated_tokens = 128;
    stats.cold_tok_s = 41.5;
    stats.warm_tok_s = 57.25;
    stats.prefill_tok_s = 1200.0;
    stats.vram_hit_pct = 93.5;
    stats.pcie_hit_pct = 5.0;
    stats.cpu_fallback_pct = 1.5;
    stats.mtp_accept_pct = 72.0;
    stats.tokens_per_window = 18.5;
    report.runs.push_back(stats);

    const auto markdown = report.markdown();
    require(markdown.find("| conv | ctx4096 |") != std::string::npos, "markdown row must render");
    require(markdown.find("41.50") != std::string::npos, "markdown cold rate precision");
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
    }

    // Decayed heat convergence: 38% L1 capacity must cover >=90% of Zipf traffic.
    {
        constexpr int layers = 4, experts = 64;
        const int l1_slots = static_cast<int>(std::lround(0.38 * layers * experts));
        GlobalExpertArena::Config config{};
        config.num_layers = layers;
        config.experts_per_layer = experts;
        config.l1_slots = l1_slots;
        config.decay = 0.85;
        config.adapt_every = 1;
        config.recent_window = 64;
        config.recent_min = 2;
        GlobalExpertArena arena(config);

        std::vector<double> cumulative(static_cast<size_t>(experts));
        double total = 0.0;
        for (int k = 0; k < experts; ++k) total += std::pow(static_cast<double>(k) + 1.0, -1.6);
        double accumulated = 0.0;
        for (int k = 0; k < experts; ++k) {
            accumulated += std::pow(static_cast<double>(k) + 1.0, -1.6) / total;
            cumulative[static_cast<size_t>(k)] = accumulated;
        }
        cumulative.back() = 1.0;

        constexpr int warmup = 3000, measured = 9000;
        int64_t hits = 0, samples = 0;
        for (int tick = 0; tick < warmup + measured; ++tick) {
            for (int layer_index = 0; layer_index < layers; ++layer_index) {
                const int picked = arena_detail::zipf_pick(cumulative, static_cast<uint64_t>(tick), layer_index);
                const int32_t gid = GlobalExpertArena::global_id(layer_index, picked, experts);
                const bool resident = arena.l1_slot(gid) >= 0;
                const std::array<int32_t, 1> routes{picked};
                arena.observe_routing(layer_index, routes);
                if (tick >= warmup) {
                    ++samples;
                    hits += resident ? 1 : 0;
                }
            }
            for (const auto& op : arena.plan_swaps(8)) (void)arena.commit_swap(op);
        }
        const double hit_rate = samples ? static_cast<double>(hits) / static_cast<double>(samples) : 0.0;
        std::cout << "  [CHECK] Zipf L1 hit rate=" << (100.0 * hit_rate) << "% with " << l1_slots << "/"
                  << layers * experts << " slots\n";
        require(hit_rate >= 0.90, "global arena must reach >=90% hit rate with 38% L1 capacity");
        require(arena.check_invariants(), "complement invariant after adaptive traffic");
    }

    // .fprof round-trip and graceful fallback.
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

    std::cout << "  [PASS] GlobalExpertArena addressing, L1/L2 complement, Zipf convergence and .fprof\n";
}

}  // namespace fusionrt::test
