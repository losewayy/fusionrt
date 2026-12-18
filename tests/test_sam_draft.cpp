#include "../src/core/sam_draft.h"
#include "../src/core/spec_cost.h"
#include "../src/io/spec_corpus.h"
#include "../src/models/sam_draft_runtime.h"
#include "fusionrt/tokenizer.h"

#include <array>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace fusionrt::test {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_index() {
    SamDraftIndex index;
    const std::array<int32_t, 13> self{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4};
    index.append(self);
    std::array<int32_t, 7> out{};
    const auto match = index.lookup_self(7, 4, out);
    require(match.match_len == 4 && match.draft_len == 7 && out.front() == 5 && out.back() == 2 && !match.from_corpus,
            "SAM repeated suffix did not return its earlier continuation");
    std::atomic_bool cancel{true};
    require(index.lookup_self(7, 4, out, &cancel).draft_len == 0, "Cancelled SAM self lookup emitted a proposal");
    index.reset();
    const std::array<int32_t, 5> a{10, 11, 12, 13, 14}, b{15, 16, 17, 18, 19};
    index.append(a);
    index.append_separator();
    index.append(b);
    const std::array<int32_t, 4> cross{12, 13, 14, 15};
    require(index.lookup_query(cross, 7, 4, out).draft_len == 0, "SAM matched across a corpus separator");
    require(index.lookup_query(a, 7, 4, out).draft_len == 0, "SAM proposed across a corpus separator");
    const auto corpus = index.lookup_query(std::span(b).first(4), 7, 4, out);
    require(corpus.from_corpus && corpus.match_len == 4 && corpus.draft_len == 1 && out[0] == 19,
            "SAM corpus lookup lost a valid continuation");
    const std::array<int32_t, 5> interior{15, 16, 17, 18, 20};
    require(index.lookup_query(interior, 7, 4, out).draft_len == 0, "SAM used a match not ending at the query suffix");
    require(index.lookup_query(std::span(b).first(4), 7, 4, out, &cancel).draft_len == 0,
            "Cancelled SAM corpus lookup emitted a proposal");

    // Exercise clones and the flat transition table against exact suffix lengths.
    std::mt19937 rng(812);
    index.reset();
    std::vector<int32_t> history;
    for (int i = 0; i < 1200; ++i) {
        const auto token = static_cast<int32_t>(rng() % 12);
        history.push_back(token);
        index.append(token);
        const auto got = index.lookup_self(7, 1, out);
        int longest = 0;
        for (int end = 1; end + 1 < static_cast<int>(history.size()); ++end) {
            int len = 0;
            while (len < end && history[end - 1 - len] == history[history.size() - 1 - len]) ++len;
            longest = std::max(longest, len);
        }
        require(got.match_len == longest, "SAM self suffix length differs from brute force");
    }
}

void test_gate() {
    constexpr int cap = SamDraftGate::max_draft;
    const SamDraftMatch short_match{SamDraftGate::min_match_dynamic - 1, cap};
    const SamDraftMatch dynamic{SamDraftGate::min_match_dynamic, cap};
    const SamDraftMatch corpus{SamDraftGate::min_match_corpus, cap, true};
    SamDraftGate gate;
    require(!gate.choose(dynamic, 1, cap).width, "SAM probed before measuring AR");
    gate.observe_ar(10);
    require(!gate.choose(short_match, 1, cap).width, "SAM admitted a short match");
    require(!gate.choose({corpus.match_len - 1, cap, true}, 1, cap).width, "SAM admitted a short corpus match");
    const auto probe = gate.choose(dynamic, 1, 1);
    require(probe.probe && probe.width == 1, "SAM did not probe within the request limit");
    gate.observe_verify(dynamic, 1, probe, 0, 1, 30);
    require(!gate.choose(dynamic, 1, cap).width && !gate.choose(dynamic, 2, cap).width,
            "SAM kept probing after an unprofitable rejection");
    require(gate.choose(corpus, 1, cap).probe, "Dynamic backoff muted the independent corpus source");

    const auto wait_for_probe = [&] {
        for (int generated = 0; generated < 4096; ++generated) {
            gate.advance();
            if (const auto decision = gate.choose(dynamic, 1, 1); decision.probe) return decision;
        }
        throw std::runtime_error("A failed suffix did not recover after sustained generation");
    };
    const auto retry = wait_for_probe();
    gate.observe_verify(dynamic, 1, retry, 1, 1, 1);
    require(gate.choose(dynamic, 1, 1).width == 1 && !gate.choose(dynamic, 1, 1).probe,
            "SAM discarded profitable measured verification");

    SamDraftGate debt;
    debt.observe_ar(10);
    for (int i = 0; i < 64; ++i) debt.observe_lookup(1000);
    const auto debt_probe = debt.choose(dynamic, 1, 1);
    require(debt_probe.probe, "Lookup losses stopped all exploration");
    debt.observe_verify(dynamic, 1, debt_probe, 1, 1, 1);
    require(!debt.choose(dynamic, 1, 1).width, "SAM exploited a probe despite request-level losses");
}

void test_corpus() {
    struct Fixture {
        std::filesystem::path dir;
        Fixture() {
            const auto parent = std::filesystem::temp_directory_path();
            std::random_device rng;
            for (int attempt = 0; attempt < 16; ++attempt) {
                auto candidate = parent / ("fusionrt-spec-corpus-" + std::to_string(rng()) + "-" + std::to_string(rng()));
                if (std::filesystem::create_directory(candidate)) {
                    dir = std::move(candidate);
                    return;
                }
            }
            throw std::runtime_error("Could not create a unique SAM test directory");
        }
        ~Fixture() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } fixture;
    const auto& dir = fixture.dir;
    std::filesystem::create_directories(dir / "build");
    std::ofstream(dir / "b.txt") << "LEFTboundary";
    std::ofstream(dir / "a.cpp") << "alpha omega";
    std::ofstream(dir / "build" / "ignore.txt") << "mustnotappear";
    std::ofstream binary(dir / "binary.dat", std::ios::binary);
    binary.write("binary\0hidden", 13);
    binary.close();
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback(1024);
    const std::array roots{dir / "b.txt", dir, dir / "a.cpp", dir / "build" / "", dir / "build" / "ignore.txt"};
    const auto corpus = load_spec_corpus(roots, tokenizer, tokenizer.vocab_size());
    std::array<int32_t, 7> out{};
    const auto a = tokenizer.encode("alpha ", false);
    const auto b = tokenizer.encode("LEFT", false);
    require(corpus->size() == 24 && corpus->lookup_query(a, 7, 4, out).draft_len == 5 &&
            corpus->lookup_query(b, 7, 4, out).draft_len == 7, "SAM corpus did not index the sorted unique text files");
    for (const char* invalid : {"omegaLEFT", "mustnot", "binary"}) {
        const auto ids = tokenizer.encode(invalid, false);
        require(!corpus->lookup_query(ids, 7, static_cast<int>(ids.size()), out).draft_len,
                "SAM corpus indexed ignored, binary or cross-file text");
    }
    const auto repeat_root = dir / "repeat";
    std::filesystem::create_directory(repeat_root);
    for (int file = 0; file < 4; ++file) {
        std::ofstream sample(repeat_root / (std::to_string(file) + ".txt"));
        sample << (file == 1 ? "abcdefX" : "abcdef");
    }
    std::ofstream(repeat_root / "oversize.txt") << std::string(70 << 10, 'z');
    const std::array repeat_roots{repeat_root};
    const auto repeated = load_spec_corpus(repeat_roots, tokenizer, tokenizer.vocab_size());
    const auto suffix = tokenizer.encode("abcdef", false);
    const auto matched = repeated->lookup_query(suffix, 7, 6, out);
    require(matched.match_len == 6 && matched.draft_len == 1 && out[0] == tokenizer.encode("X", false).front(),
            "SAM lost the only in-file continuation behind repeated file endings");
    require(repeated->size() == 28, "SAM indexed a file beyond the per-file token limit");

    std::filesystem::create_directory(dir / "private");
    std::ofstream(dir / "private" / "text.txt") << "outside corpus";
    const auto scan_root = dir / "scan";
    std::filesystem::create_directory(scan_root);
    std::error_code link_error;
    std::filesystem::create_directory_symlink(dir / "private", scan_root / "link", link_error);
    if (!link_error) {
        const std::array link_roots{scan_root, scan_root / "link" / "text.txt",
                                    scan_root / "link" / ".." / "private" / "text.txt"};
        require(load_spec_corpus(link_roots, tokenizer, tokenizer.vocab_size())->size() == 0,
                "SAM traversed a symlink or normalized it away before checking ancestors");
    }
}

void test_shadow_sam() {
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback(1024);
    const std::string prompt_text =
        "int compute_tile(int x) {\n"
        "    const char* tag = \"hello_world\";\n"
        "    return x + 42;\n"
        "}\n";
    auto history = tokenizer.encode(prompt_text, false);
    const size_t prompt_len = history.size();
    SamDraftRuntime runtime(nullptr, 0, &tokenizer, prompt_len);
    runtime.observe_baseline(10.0, 1);

    // Ordinary prose must NOT materialize any shadow index.
    const auto prose = tokenizer.encode("Here is an explanation.", false);
    history.insert(history.end(), prose.begin(), prose.end());
    std::vector<int32_t> input{history.back()};
    (void)runtime.propose(history, 7, input, nullptr, nullptr, 8, 7);
    require(!runtime.has_json_shadow() && !runtime.has_diff_shadow(),
            "ShadowSam must stay lazy before JSON/diff cues appear");

    // Trigger JSON-escaped tool argument cue (\\n / \\") and verify match recovery.
    const auto json_prefix = tokenizer.encode(
        R"({"content":"int compute_tile(int x) {\n    const char* tag = \"hello)", false);
    history.insert(history.end(), json_prefix.begin(), json_prefix.end());
    input.assign(1, history.back());
    const int json_w = runtime.propose(history, 7, input, nullptr, nullptr, 8, 7);
    require(runtime.has_json_shadow() && json_w == 7,
            "JSON ShadowSam did not materialize or recover escaped continuation");
    std::string decoded_json;
    for (int i = 1; i <= json_w; ++i) decoded_json += tokenizer.decode_token(input[static_cast<size_t>(i)]);
    require(decoded_json == R"(_world\)", "JSON ShadowSam predicted wrong escaped continuation");

    // Trigger unified-diff cue (\n@@ ) and verify +line match recovery.
    const auto diff_prefix = tokenizer.encode("\n@@ -1,4 +1,4 @@\n+int compute_tile(int x) {\n+    const char* tag = ", false);
    history.insert(history.end(), diff_prefix.begin(), diff_prefix.end());
    input.assign(1, history.back());
    const int diff_w = runtime.propose(history, 7, input, nullptr, nullptr, 8, 7);
    require(runtime.has_diff_shadow() && diff_w == 7,
            "Diff ShadowSam did not materialize or recover diff continuation");
    std::string decoded_diff;
    for (int i = 1; i <= diff_w; ++i) decoded_diff += tokenizer.decode_token(input[static_cast<size_t>(i)]);
    require(decoded_diff == "\"hello_", "Diff ShadowSam predicted wrong continuation");
}

}  // namespace

void test_sam_draft() {
    test_index();
    test_gate();
    test_corpus();
    test_shadow_sam();
    std::cout << "  [PASS] SAM suffix matching, corpus boundaries, lazy JSON/diff shadow SAM and measured verification gate\n";
}

void micro_sam_draft() {
    using Clock = std::chrono::steady_clock;
    for (const int tokens : {16384, 65536, 262144}) {
        std::mt19937 rng(161);
        std::vector<int32_t> history(tokens);
        std::generate(history.begin(), history.end(), [&] { return rng() % 512; });
        std::copy_n(history.begin() + 128, 64, history.end() - 64);
        const auto start = Clock::now();
        SamDraftIndex index;
        index.reserve(history.size());
        index.append(history);
        const auto built = Clock::now();
        std::array<int32_t, 7> out{};
        constexpr int runs = 100000;
        int checksum = 0;
        const auto tail = std::span(history).last(64);
        for (int i = 0; i < runs; ++i) checksum += index.lookup_self(7, 4, out).draft_len;
        const auto self_done = Clock::now();
        for (int i = 0; i < runs; ++i) checksum += index.lookup_query(tail, 7, 4, out).draft_len;
        const auto query_done = Clock::now();
        require(checksum == 14 * runs, "SAM microbenchmark failed to find the seeded continuation");
        std::cout << "SAM tokens=" << tokens << " build_ms=" << std::chrono::duration<double, std::milli>(built - start).count()
                  << " self_us=" << std::chrono::duration<double, std::micro>(self_done - built).count() / runs
                  << " query_us=" << std::chrono::duration<double, std::micro>(query_done - self_done).count() / runs
                  << " bytes=" << index.memory_bytes() << '\n';
    }
}

}  // namespace fusionrt::test
