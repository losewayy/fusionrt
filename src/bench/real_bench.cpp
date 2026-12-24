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

constexpr std::string_view kCodeBody = R"CODE(You have finished reviewing a CLI edit. Now emit the write_file tool call with the entire updated src/cli/bench_args.cpp. The response has already started with the tool name, path and opening content quote. Continue the JSON string directly; no reasoning, Markdown or summary.

The approved change is to accept --cache-dir and assign its required value to options.cache_dir alongside --model. BenchArgs already defines cache_dir. Copy all unchanged source, comments, indentation and line breaks exactly. Do not modify any other file.

Existing read_file result (JSON, before the edit):
{"path":"src/cli/bench_args.cpp","content":"#include \"bench_args.h\"\n#include \"cli_args.h\"\n\n#include <stdexcept>\n#include <string>\n#include <string_view>\n\nnamespace engine::cli {\n\nBenchArgs parse_bench_args(std::span<const std::string_view> args) {\n    BenchArgs options;\n    for (size_t i = 0; i < args.size(); ++i) {\n        const auto option = args[i];\n        if (option == \"--model\") {\n            options.model = require_value(args, i, option);\n        } else if (option == \"--reps\") {\n            options.reps = parse_integer(option, require_value(args, i, option));\n        } else if (option == \"--tokens\") {\n            options.tokens = parse_integer(option, require_value(args, i, option));\n        } else if (option == \"--output\") {\n            options.output = require_value(args, i, option);\n        } else if (option == \"--quiet\") {\n            options.quiet = true;\n        } else {\n            throw std::invalid_argument(\"Unknown bench option: \" + std::string(option));\n        }\n    }\n    if (options.model.empty()) {\n        throw std::invalid_argument(\"Missing --model\");\n    }\n    return options;\n}\n\n}  // namespace engine::cli\n"})CODE";
constexpr std::string_view kCodeToolPrefix = R"CODE({"name":"write_file","arguments":{"path":"src/cli/bench_args.cpp","content":")CODE";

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
        }
        messages.push_back({"user",
            "Summarize the tradeoffs and give the exact flags I should pass to keep the global expert arena enabled."});
        return messages;
    }
    const auto body = expand_real_prompt(fixture, approx_chars);
    if (fixture == RealFixture::code) return {{"user", body}};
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
    if (name == "code") return RealFixture::code;
    return std::nullopt;
}

std::string_view real_fixture_name(RealFixture fixture) {
    switch (fixture) {
        case RealFixture::conv: return "conv";
        case RealFixture::struct_json: return "struct";
        case RealFixture::prose: return "prose";
        case RealFixture::code: return "code";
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
                                            "' (expected conv, struct, prose or code)");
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
        case RealFixture::code: return std::string(kCodeBody);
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
        auto rendered = tokenizer.format_chat_messages(messages);
        if (fixture == RealFixture::code) {
            if (tokenizer.token_id("<think>") >= 0 && tokenizer.token_id("</think>") >= 0) {
                // Some templates open the reasoning block; Qwen4's renderer only opens the assistant turn.
                if (!rendered.ends_with("<think>\n")) rendered += "<think>\n";
                rendered += "\n</think>\n\n";
            }
            rendered += kCodeToolPrefix;
        }
        ids = tokenizer.encode(rendered);
        if (target_tokens <= 0 || static_cast<int>(ids.size()) >= target_tokens) break;
        const size_t got = std::max<size_t>(1, ids.size());
        const size_t scaled = static_cast<size_t>(
            static_cast<double>(chars) * (static_cast<double>(target_tokens) / static_cast<double>(got)) * 1.15);
        chars = std::max(chars * 2, scaled);
    }
    if (fixture == RealFixture::code && target_tokens > 0 && static_cast<int>(ids.size()) > target_tokens) {
        // Keep the user terminator and assistant prefix when trimming a padded ChatML fixture.
        const auto end_id = tokenizer.token_id("<|im_end|>");
        const auto tail = end_id < 0 ? ids.rend() : std::find(ids.rbegin(), ids.rend(), end_id);
        if (tail != ids.rend()) {
            const auto keep = std::distance(ids.rbegin(), tail) + 1;
            if (keep < target_tokens) ids.erase(ids.begin() + (target_tokens - keep), ids.end() - keep);
        }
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
           "VRAM hit % | PCIe hit % | CPU fallback % | draft accept % | tok/window | cold accepted/proposed | warm accepted/proposed |\n";
    out << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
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
            << " | " << run.tokens_per_window
            << " | " << run.cold_spec_accepted << '/' << run.cold_spec_proposed
            << " | " << run.warm_spec_accepted << '/' << run.warm_spec_proposed << " |\n";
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
        JsonObject row{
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
            {"speculative_acceptance_length", run.speculative_acceptance_length},
            {"cuda_graph", run.graph},
            {"cold_spec_proposed", run.cold_spec_proposed}, {"cold_spec_accepted", run.cold_spec_accepted},
            {"warm_spec_proposed", run.warm_spec_proposed}, {"warm_spec_accepted", run.warm_spec_accepted},
            {"sam_verify_graph_steps", run.sam_verify_graph_steps},
        };
        if (!run.cold_token_ids.empty()) {
            row["cold_token_ids"] = JsonArray(run.cold_token_ids.begin(), run.cold_token_ids.end());
            row["warm_token_ids"] = JsonArray(run.warm_token_ids.begin(), run.warm_token_ids.end());
        }
        rows.emplace_back(std::move(row));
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
    gen.sampling = options.sampling;
    gen.sampling.prompt_tokens = prompt.size();
    gen.sampling.validate();
    gen.spec_ngram = options.spec_ngram;
    gen.spec_corpus = options.spec_corpus;
    gen.spec_tokenizer = options.spec_tokenizer;
    gen.spec_mtp = options.spec_mtp;
    gen.draft_model = options.draft_model;
    gen.dflash2_checkpoint = options.dflash2_checkpoint;
    gen.adaptive_draft = options.adaptive_draft;
    gen.dflash2_pin_graph = options.dflash2_pin_graph;
    gen.draft_tokens = options.draft_tokens;
    gen.spec_p_min = options.spec_p_min;
    gen.auto_draft_tokens = options.auto_draft_tokens;
    // An explicit reset makes the first prefill cold. Keep its checkpoint so
    // the second pass measures a real prefix hit rather than another prefill.
    gen.reuse_prefix = true;

    std::vector<double> cold, warm, second_prefill;
    GenerationStats cold_stats{}, warm_stats{};
    const auto save_ids = [&](const std::vector<int32_t>& ids, std::vector<int32_t>& output) {
        if (!options.report_token_ids) return;
        const auto generated = std::span(ids).subspan(prompt.size());
        if (!output.empty() && !std::ranges::equal(output, generated))
            throw std::runtime_error("Greedy token IDs changed between benchmark repetitions");
        output.assign(generated.begin(), generated.end());
    };
    for (int rep = 0; rep < stats.repeats; ++rep) {
        model.reset_kv_and_state(ctx);
        GenerationStats cold_run;
        gen.op_trace = nullptr;
        const auto cold_ids = model.generate_cuda(ctx, prompt, decode_tokens, options.use_fused, options.graph,
                                                  &cold_run, false, 0, -1, gen);
        save_ids(cold_ids, stats.cold_token_ids);
        cold.push_back(cold_run.decode_tok_per_s);
        cold_stats = cold_run;

        GenerationStats warm_run;
        const auto warm_ids = model.generate_cuda(ctx, prompt, decode_tokens, options.use_fused, options.graph,
                                                  &warm_run, false, 0, -1, gen);
        save_ids(warm_ids, stats.warm_token_ids);
        warm.push_back(warm_run.decode_tok_per_s);
        second_prefill.push_back(warm_run.prefill_ms);
        warm_stats = warm_run;
        stats.cold_spec_proposed += cold_run.spec_proposed;
        stats.cold_spec_accepted += cold_run.spec_accepted;
        stats.warm_spec_proposed += warm_run.spec_proposed;
        stats.warm_spec_accepted += warm_run.spec_accepted;
        stats.sam_verify_graph_steps += cold_run.sam_verify_graph_steps + warm_run.sam_verify_graph_steps;
    }

    stats.cold_tok_s = median_of(cold);
    stats.warm_tok_s = median_of(warm);
    stats.second_prefill_ms = median_of(second_prefill);
    stats.prefill_tok_s = cold_stats.prefill_tok_per_s;
    stats.prompt_tokens = static_cast<int>(std::min<size_t>(prompt.size(), std::numeric_limits<int>::max()));
    stats.generated_tokens = cold_stats.generated_tokens;
    stats.cached_tokens = std::max(0, stats.prompt_tokens - warm_stats.prefilled_tokens);
    stats.graph = cold_stats.used_cuda_graph;
    if (cold_stats.mtp_drafted > 0)
        stats.mtp_accept_pct = 100.0 * cold_stats.mtp_accepted / cold_stats.mtp_drafted;
    else if (cold_stats.spec_proposed > 0)
        stats.mtp_accept_pct = 100.0 * cold_stats.spec_accepted / cold_stats.spec_proposed;
    if (warm_stats.speculative_verifications > 0)
        stats.speculative_acceptance_length = static_cast<double>(std::max(0, warm_stats.generated_tokens - 1)) /
            warm_stats.speculative_verifications;

    // Routing percentages come from the per-request counters the MoE dispatch
    // updates, so no extra traced pass (and no extra generation) is needed.
    const auto& routing = warm_stats.total_expert_routes > 0 ? warm_stats : cold_stats;
    if (routing.total_expert_routes > 0) {
        const auto pct = [](int64_t part, int64_t whole) {
            return std::clamp(100.0 * static_cast<double>(part) / static_cast<double>(whole), 0.0, 100.0);
        };
        stats.vram_hit_pct = pct(routing.vram_hit_routes, routing.total_expert_routes);
        stats.pcie_hit_pct = pct(routing.pcie_hit_routes, routing.total_expert_routes);
        stats.cpu_fallback_pct = pct(routing.cpu_fallback_routes, routing.total_expert_routes);
        if (routing.decode_windows > 0)
            stats.tokens_per_window = static_cast<double>(routing.generated_tokens) / routing.decode_windows;
    }
    return stats;
}
#endif

}  // namespace fusionrt::bench
