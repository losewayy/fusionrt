#include "real_bench.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef FUSIONRT_ENABLE_CUDA
#include <cstdint>
#endif

namespace fusionrt::bench {
namespace {

constexpr std::string_view kConvBody = R"(We are serving a 35B-parameter mixture-of-experts model on a single consumer GPU. The router sends every token to eight of 128 experts per layer. Decode is bandwidth bound, prefill is compute bound, and the KV cache competes with resident experts for the same VRAM budget.

The first question is how to keep multi-turn prefix reuse cheap. If the chat template re-renders the trailing assistant message, the cached prefix silently breaks and every turn recomputes the whole transcript. We pin the tokenizer output and replay reasoning blocks byte for byte.

The second question is how to split experts between VRAM and pinned host memory. A global arena assigns one uniform id per (layer, expert) pair, keeps a slot table mapping ids to VRAM slots, and keeps an exact complement on the host. Swaps are planned from decayed routing heat, so the coldest resident expert is evicted only when a hotter cold expert has been seen recently.

The third question is calibration. Throughput numbers collected with greedy decoding overstate route recurrence, so the offline heat profile is collected with temperature one and then replayed through the same admission logic that runs during serving.)";

constexpr std::string_view kStructBody = R"({
  "schema": "fusionrt.serving.plan.v1",
  "model": {
    "path": "models/qwen4-35b-a3b-q4_k_m.gguf",
    "architecture": "qwen4exp",
    "num_layers": 48,
    "moe": { "num_experts": 128, "top_k": 8, "shared_expert": true }
  },
  "placement": {
    "kv_dtype": "q8_0",
    "fit": true,
    "elastic_vram": true,
    "moe_global_arena": true,
    "vram_reserve_mib": 400,
    "ram_reserve_mib": 2048
  },
  "budget": {
    "l1_vram_experts": 4096,
    "l2_pinned_experts": 2048,
    "cpu_pageable_experts": 504,
    "ssd_spill_bytes": 0
  },
  "schedule": [
    { "layer": 0, "kind": "attention", "resident": true },
    { "layer": 1, "kind": "gdn", "resident": true },
    { "layer": 2, "kind": "moe", "experts_vram": 96, "experts_host": 32 }
  ]
})";

constexpr std::string_view kProseBody = R"(Modern inference engines are memory systems first and compute engines second. A single decode step reads every active weight exactly once, so the achievable token rate is the ratio of useful bytes to the bandwidth of whichever tier actually serves them. The hierarchy is unforgiving: HBM delivers roughly an order of magnitude more bandwidth than PCIe, and pinned host memory is several times faster than pageable memory for streaming reads.

That gap is why expert parallelism exists in the first place. A sparse model activates a small fraction of its parameters per token, which means most weights can live outside VRAM as long as the working set stays inside. The hard part is not sizing the working set; it is keeping the scheduler honest about where every expert currently lives, how hot it is, and what it costs to move it back.

The design that emerges is a single global address space with a small resident table and an exact host complement. Every promotion has a matching eviction, every eviction hands its host slot directly to the promoted expert, and the accounting never drifts. When the host budget is sufficient the storage tier is never touched; when it is not, the shortfall is known precisely before the first token is generated rather than discovered as a latency spike under load.

Benchmarks have to reflect this structure. A realistic suite exercises conversational turns that reuse long prefixes, structured generation that keeps the router concentrated on a few experts, and narrative analysis that spreads activations across the tail. Reporting cold and warm token rates, expert hit rates, and speculative acceptance together exposes regressions that a single average throughput number would hide.)";

std::vector<ChatMessage> fixture_messages(RealFixture fixture, size_t approx_chars) {
    std::vector<ChatMessage> messages;
    if (fixture == RealFixture::conv) {
        messages.push_back({"system",
            "You are a senior inference engineer reviewing a CUDA engine. Answer precisely and cite measured numbers."});
        const std::pair<std::string_view, std::string_view> turns[] = {
            {"Why does a 35B MoE decode faster than a 7B dense model on the same card?",
             "Because only the routed experts and the shared attention weights are read per token. The dense model streams every "
             "parameter for every token, so its rate is bound by total weight bytes divided by HBM bandwidth, while the MoE reads a "
             "much smaller working set."},
            {"How do you keep the prefix cache hot across agent tool loops?",
             "Render the transcript once, cache the token ids, and only prefill the new suffix. Any re-render of earlier assistant "
             "messages, including reasoning blocks, invalidates the KV prefix and forces a full recompute."},
            {"What breaks when cold experts live in pinned host memory?",
             "Admission churn. If the swap policy reacts to single observations, tail experts evict hot residents and every swap "
             "costs PCIe bandwidth without recovering hits. Requiring repeated sightings inside a short ring fixes that."},
            {"How should the benchmark suite be structured?",
             "Separate conversational, structured and prose workloads, report cold and warm decode rates, and include expert hit "
             "rates and speculative acceptance so regressions in any one tier are visible."},
        };
        size_t chars = 0;
        for (size_t i = 0; chars < approx_chars; ++i) {
            const auto& turn = turns[i % (sizeof(turns) / sizeof(turns[0]))];
            messages.push_back({"user", std::string(turn.first)});
            messages.push_back({"assistant", std::string(turn.second)});
            chars += turn.first.size() + turn.second.size();
            if (i > 4096) break;
        }
        messages.push_back({"user",
            "Summarize the tradeoffs and give the exact flags I should pass to keep the global expert arena enabled."});
        return messages;
    }
    const auto body = expand_real_prompt(fixture, approx_chars);
    const std::string instruction = fixture == RealFixture::struct_json
        ? "Emit a serving plan that matches this schema exactly. Keep the JSON valid and do not add prose."
        : "Write a long-form technical analysis of the memory hierarchy implications described below. "
          "Stay concrete and reference bandwidth tiers.";
    messages.push_back({"user", instruction + "\n\n" + body});
    return messages;
}

}  // namespace

std::optional<RealFixture> real_fixture_from_name(std::string_view name) {
    if (name == "conv") return RealFixture::conv;
    if (name == "struct" || name == "struct_json") return RealFixture::struct_json;
    if (name == "prose") return RealFixture::prose;
    return std::nullopt;
}

std::string_view real_fixture_name(RealFixture fixture) {
    switch (fixture) {
        case RealFixture::conv: return "conv";
        case RealFixture::struct_json: return "struct";
        case RealFixture::prose: return "prose";
    }
    return "conv";
}

std::vector<RealFixture> parse_real_fixtures(std::string_view list) {
    std::vector<RealFixture> fixtures;
    if (list == "all") return {RealFixture::conv, RealFixture::struct_json, RealFixture::prose};
    size_t begin = 0;
    while (begin <= list.size()) {
        const auto comma = list.find(',', begin);
        auto token = list.substr(begin, comma == std::string_view::npos ? std::string_view::npos : comma - begin);
        while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.remove_prefix(1);
        while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.remove_suffix(1);
        if (!token.empty()) {
            const auto fixture = real_fixture_from_name(token);
            if (!fixture)
                throw std::invalid_argument("Unknown bench-real fixture '" + std::string(token) +
                                            "' (expected conv, struct or prose)");
            if (std::find(fixtures.begin(), fixtures.end(), *fixture) == fixtures.end()) fixtures.push_back(*fixture);
        }
        if (comma == std::string_view::npos) break;
        begin = comma + 1;
    }
    if (fixtures.empty()) throw std::invalid_argument("bench-real needs at least one fixture");
    return fixtures;
}

std::vector<int> parse_prefill_lengths(std::string_view list) {
    std::vector<int> lengths;
    size_t begin = 0;
    while (begin <= list.size()) {
        const auto comma = list.find(',', begin);
        auto token = list.substr(begin, comma == std::string_view::npos ? std::string_view::npos : comma - begin);
        if (token.empty()) throw std::invalid_argument("Invalid --prefill list");
        int value = 0;
        const auto* end = token.data() + token.size();
        const auto result = std::from_chars(token.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end || value < 0)
            throw std::invalid_argument("--prefill lengths must be nonnegative integers");
        if (std::find(lengths.begin(), lengths.end(), value) == lengths.end()) lengths.push_back(value);
        if (comma == std::string_view::npos) break;
        begin = comma + 1;
    }
    return lengths;
}

std::string real_fixture_text(RealFixture fixture) {
    switch (fixture) {
        case RealFixture::conv: return std::string(kConvBody);
        case RealFixture::struct_json: return std::string(kStructBody);
        case RealFixture::prose: return std::string(kProseBody);
    }
    return {};
}

std::string expand_real_prompt(RealFixture fixture, size_t approx_chars) {
    const auto body = real_fixture_text(fixture);
    if (body.empty()) return {};
    std::string out = body;
    while (out.size() < approx_chars) {
        out += "\n\n";
        out += body;
    }
    return out;
}

size_t estimate_tokens(std::string_view text) {
    // Four characters per token is the usual English/code order of magnitude.
    return text.size() / 4;
}

std::vector<int32_t> build_real_prompt(RealFixture fixture, int target_tokens, const BpeTokenizer& tokenizer) {
    const size_t target_chars = target_tokens > 0
        ? std::max<size_t>(static_cast<size_t>(target_tokens) * 4, real_fixture_text(fixture).size())
        : real_fixture_text(fixture).size();
    size_t chars = target_chars;
    std::vector<int32_t> ids;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const auto messages = fixture_messages(fixture, chars);
        ids = tokenizer.encode(tokenizer.format_chat_messages(messages));
        if (target_tokens <= 0 || static_cast<int>(ids.size()) >= target_tokens) break;
        chars *= 2;
    }
    if (target_tokens > 0 && static_cast<int>(ids.size()) > target_tokens)
        ids.resize(static_cast<size_t>(target_tokens));
    if (ids.empty()) ids.push_back(1);
    return ids;
}

std::string RealBenchReport::markdown() const {
    std::ostringstream out;
    out << "# fusionrt bench-real\n\n";
    out << "- model: `" << model << "`\n";
    out << "- backend: " << backend << "\n";
    out << "- kv_dtype: " << kv_dtype << "\n";
    out << "- cuda_graph: " << graph << "\n";
    out << "- load_ms: " << std::fixed << std::setprecision(1) << load_ms << "\n\n";
    out << "| fixture | prompt | tokens | prefill tok/s | cold tok/s | warm tok/s | 2nd prefill ms | "
           "VRAM hit % | PCIe hit % | CPU fallback % | MTP accept % | tok/window |\n";
    out << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& run : runs) {
        out << "| " << run.fixture << " | " << run.prompt_kind << " | " << run.prompt_tokens
            << " | " << std::setprecision(2) << run.prefill_tok_s
            << " | " << run.cold_tok_s
            << " | " << run.warm_tok_s
            << " | " << run.second_prefill_ms
            << " | " << run.vram_hit_pct
            << " | " << run.pcie_hit_pct
            << " | " << run.cpu_fallback_pct
            << " | " << run.mtp_accept_pct
            << " | " << run.tokens_per_window << " |\n";
    }
    return out.str();
}

JsonObject RealBenchReport::json() const {
    JsonObject root{
        {"schema", "fusionrt.real_bench.v1"},
        {"model", model},
        {"backend", backend},
        {"kv_dtype", kv_dtype},
        {"cuda_graph", graph},
        {"load_ms", load_ms},
    };
    JsonArray rows;
    for (const auto& run : runs) {
        rows.emplace_back(JsonObject{
            {"fixture", run.fixture},
            {"prompt", run.prompt_kind},
            {"prompt_tokens", run.prompt_tokens},
            {"generated_tokens", run.generated_tokens},
            {"cached_tokens", run.cached_tokens},
            {"repeats", run.repeats},
            {"cold_tok_s", run.cold_tok_s},
            {"warm_tok_s", run.warm_tok_s},
            {"prefill_tok_s", run.prefill_tok_s},
            {"second_prefill_ms", run.second_prefill_ms},
            {"vram_hit_pct", run.vram_hit_pct},
            {"pcie_hit_pct", run.pcie_hit_pct},
            {"cpu_fallback_pct", run.cpu_fallback_pct},
            {"mtp_accept_pct", run.mtp_accept_pct},
            {"tokens_per_window", run.tokens_per_window},
            {"cuda_graph", run.graph},
        });
    }
    root["fixtures"] = std::move(rows);
    return root;
}

bool real_bench_available() {
#ifdef FUSIONRT_ENABLE_CUDA
    return true;
#else
    return false;
#endif
}

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    if (values.size() % 2) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

}  // namespace

RealBenchStats measure_real_fixture(CudaContext& ctx, FusionModel& model, const std::vector<int32_t>& prompt,
                                    RealBenchStats base, const RealBenchMeasureOptions& options) {
    RealBenchStats stats = std::move(base);
    stats.repeats = std::max(1, options.reps);
    const int decode_tokens = std::max(1, options.decode_tokens);

    GenerationOptions gen;
    gen.sampling.temperature = 0.0f;
    gen.sampling.top_k = 1;
    gen.sampling.repeat_penalty = 1.0f;
    gen.spec_ngram = options.spec_ngram;
    gen.spec_mtp = options.spec_mtp;
    gen.draft_model = options.draft_model;
    gen.draft_tokens = options.draft_tokens;
    gen.spec_p_min = options.spec_p_min;
    gen.auto_draft_tokens = options.auto_draft_tokens;

    std::vector<double> cold, warm, second_prefill;
    GenerationStats cold_stats{}, warm_stats{};
    for (int rep = 0; rep < stats.repeats; ++rep) {
        model.reset_kv_and_state(ctx);
        GenerationStats cold_run;
        gen.reuse_prefix = false;
        gen.op_trace = nullptr;
        (void)model.generate_cuda(ctx, prompt, decode_tokens, options.use_fused, options.graph, &cold_run, false, 0,
                                  -1, gen);
        cold.push_back(cold_run.decode_tok_per_s);
        cold_stats = cold_run;

        GenerationStats warm_run;
        gen.reuse_prefix = true;
        (void)model.generate_cuda(ctx, prompt, decode_tokens, options.use_fused, options.graph, &warm_run, false, 0,
                                  -1, gen);
        warm.push_back(warm_run.decode_tok_per_s);
        second_prefill.push_back(warm_run.prefill_ms);
        warm_stats = warm_run;
    }

    stats.cold_tok_s = median_of(cold);
    stats.warm_tok_s = median_of(warm);
    stats.second_prefill_ms = median_of(second_prefill);
    stats.prefill_tok_s = cold_stats.prefill_tok_per_s;
    stats.prompt_tokens = static_cast<int>(std::min<size_t>(prompt.size(), std::numeric_limits<int>::max()));
    stats.generated_tokens = cold_stats.generated_tokens;
    stats.cached_tokens = std::max(0, stats.prompt_tokens - warm_stats.prefilled_tokens);
    stats.graph = cold_stats.used_cuda_graph;
    if (cold_stats.spec_proposed > 0)
        stats.mtp_accept_pct = 100.0 * cold_stats.spec_accepted / cold_stats.spec_proposed;

    if (!model.moe_layers().empty()) {
        OpTrace trace;
        GenerationStats traced;
        gen.reuse_prefix = false;
        gen.op_trace = &trace;
        model.reset_kv_and_state(ctx);
        (void)model.generate_cuda(ctx, prompt, decode_tokens, options.use_fused, options.graph, &traced, false, 0,
                                  -1, gen);
        gen.op_trace = nullptr;
        int64_t hot = 0, borrowed = 0, cold_routes = 0, streamed = 0, cpu = 0;
        for (const auto& op : trace.ops) {
            if (!op.moe) continue;
            hot += op.moe->hot_routes;
            borrowed += op.moe->borrowed_routes;
            cold_routes += op.moe->cold_routes;
            streamed += op.moe->streamed_routes;
            cpu += op.moe->cpu_routes;
        }
        const int64_t total = hot + borrowed + cold_routes;
        if (total > 0) {
            const auto pct = [](int64_t part, int64_t whole) {
                return std::clamp(100.0 * static_cast<double>(part) / static_cast<double>(whole), 0.0, 100.0);
            };
            stats.vram_hit_pct = pct(hot + borrowed, total);
            stats.pcie_hit_pct = pct(streamed, total);
            stats.cpu_fallback_pct = pct(cpu, total);
        }
        const int top_k = std::max(1, model.config().moe.top_k);
        const double tokens_with_cold = static_cast<double>(cold_routes) / top_k;
        if (tokens_with_cold > 0.0 && traced.generated_tokens > 0)
            stats.tokens_per_window = static_cast<double>(traced.generated_tokens) / tokens_with_cold;
    }
    return stats;
}
#endif

}  // namespace fusionrt::bench
