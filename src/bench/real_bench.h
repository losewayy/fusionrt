#pragma once

#include "fusionrt/json.h"
#include "fusionrt/tokenizer.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/models.h"
#endif

namespace fusionrt::bench {

// Built-in realistic prompt fixtures. They target the three decode regimes a
// serving deployment actually sees: multi-turn technical dialogue, structured
// JSON/code emission, and long-form narrative analysis.
enum class RealFixture { conv, struct_json, prose, code };

std::optional<RealFixture> real_fixture_from_name(std::string_view name);
std::string_view real_fixture_name(RealFixture fixture);
// "all" preserves conv, struct and prose. Select code explicitly.
std::vector<RealFixture> parse_real_fixtures(std::string_view list);
// Accepts "0" (natural length) or a comma separated token length list.
std::vector<int> parse_prefill_lengths(std::string_view list);

// Deterministic fixture body text (no tokenizer required).
std::string real_fixture_text(RealFixture fixture);
// Repeats the fixture body until it reaches roughly `approx_chars` characters.
std::string expand_real_prompt(RealFixture fixture, size_t approx_chars);
// Rough token estimate used for sizing (about four characters per token).
size_t estimate_tokens(std::string_view text);

// Tokenizes a fixture (chat templated when the vocabulary provides one) and
// pads/truncates it to exactly `target_tokens` when target_tokens > 0.
std::vector<int32_t> build_real_prompt(RealFixture fixture, int target_tokens, const BpeTokenizer& tokenizer);

struct RealBenchStats {
    std::string fixture = "conv";
    std::string prompt_kind = "natural";  // "natural" or "ctx<token>"
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int cached_tokens = 0;       // second-turn prefix hits
    int repeats = 1;
    double cold_tok_s = 0.0;     // first turn decode
    double warm_tok_s = 0.0;     // second turn decode (prefix cache warm)
    double prefill_tok_s = 0.0;  // cold prefill throughput
    double second_prefill_ms = 0.0;
    double vram_hit_pct = 0.0;   // hot + borrowed expert routes
    double pcie_hit_pct = 0.0;   // cold routes streamed over PCIe
    double cpu_fallback_pct = 0.0;
    double mtp_accept_pct = 0.0;
    double speculative_acceptance_length = 0.0;
    double tokens_per_window = 0.0;  // decode tokens between MoE window spills
    bool graph = false;
    int64_t cold_spec_proposed = 0, cold_spec_accepted = 0;
    int64_t warm_spec_proposed = 0, warm_spec_accepted = 0;
    int64_t sam_verify_graph_steps = 0;
    std::vector<int32_t> cold_token_ids, warm_token_ids;
};

struct RealBenchReport {
    std::string model = "synthetic";
    std::string backend = "cuda";
    std::string kv_dtype = "auto";
    std::string graph = "auto";
    double load_ms = 0.0;
    std::vector<RealBenchStats> runs;

    std::string markdown() const;
    JsonObject json() const;
};

bool real_bench_available();

#ifdef FUSIONRT_ENABLE_CUDA
struct RealBenchMeasureOptions {
    int decode_tokens = 128;
    int reps = 1;
    bool use_fused = true;
    bool graph = false;
    bool spec_mtp = false;
    bool auto_draft_tokens = false;
    int spec_ngram = 0;
    int draft_tokens = 4;
    float spec_p_min = 0.1f;
    FusionModel* draft_model = nullptr;
    std::shared_ptr<const SamDraftIndex> spec_corpus;
    const BpeTokenizer* spec_tokenizer = nullptr;
    bool report_token_ids = false;
    std::string dflash2_checkpoint;
    std::optional<bool> adaptive_draft = std::nullopt;
    std::optional<bool> dflash2_pin_graph = std::nullopt;
    SamplingParams sampling = [] {
        SamplingParams p;
        p.temperature = 0.0f;
        p.top_k = 1;
        p.repeat_penalty = 1.0f;
        return p;
    }();
};

// Runs cold and warm passes for one fixture prompt. `base` carries the
// fixture/prompt labels; the function fills in measurements. Expert hit rates
// come from GenerationStats' real routing counters, not a traced replay.
RealBenchStats measure_real_fixture(CudaContext& ctx, FusionModel& model, const std::vector<int32_t>& prompt,
                                    RealBenchStats base, const RealBenchMeasureOptions& options);
#endif

}  // namespace fusionrt::bench
