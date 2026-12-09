#include "../src/core/sam_draft.h"
#include "../src/core/spec_cost.h"
#include "../src/io/spec_corpus.h"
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
    SamDraftGate gate;
    const SamDraftMatch short_match{3, 7}, medium{6, 7}, strong{9, 7};
    require(!gate.choose(medium, 1, 7).width, "SAM probed before measuring AR");
    gate.observe_ar(10);
    require(!gate.choose(short_match, 1, 7).width, "SAM admitted a short match");
    const auto first = gate.choose(medium, 1, 7);
    require(first.width == 3 && first.probe, "SAM failed to probe a medium match conservatively");
    gate.observe_verify(medium, 1, first, 0, 1, 14);
    require(!gate.choose(medium, 2, 7).width, "SAM ignored unprofitable-probe cooldown");
    const auto fresh = gate.choose(strong, 2, 7);
    require(fresh.width == 7 && fresh.probe, "New strong match did not jump to full width");
    gate.observe_verify(strong, 2, fresh, 0, 1, 25);
    require(!gate.choose(strong, 2, 7).width, "SAM repeated a failed suffix during cooldown");
    const auto second = gate.choose(strong, 3, 7);
    require(second.width == 3 && second.probe, "SAM did not sample the graph-compatible width");
    gate.observe_verify(strong, 3, second, 3, 3, 12);
    const auto decision = gate.choose(strong, 4, 7);
    require(decision.width == 3 && !decision.probe, "SAM did not select the best measured width directly");

    SamDraftGate strict;
    strict.observe_ar(10);
    const auto probe = strict.choose(medium, 1, 1);
    strict.observe_verify(medium, 1, probe, 1, 1, 19.7);
    strict.advance(127);
    require(!strict.choose(medium, 1, 1).width && !strict.choose(medium, 2, 1).width,
            "SAM ignored its measured 3% margin or retried before its suffix TTL");
    strict.advance();
    const auto retry_cold = strict.choose(medium, 1, 1);
    require(retry_cold.probe, "SAM did not refill exploration after the failed-suffix TTL");
    strict.observe_verify(medium, 1, retry_cold, 1, 1, 8);
    require(strict.choose(medium, 1, 1).width == 1 && !strict.choose(medium, 1, 1).probe,
            "A warm verification did not recover a cold bucket");

    SamDraftGate debt;
    debt.observe_ar(10);
    debt.observe_lookup(250);
    for (int i = 0; i < 64; ++i) debt.observe_lookup(0);
    const auto debt_probe = debt.choose(medium, 1, 1);
    debt.observe_verify(medium, 1, debt_probe, 1, 1, 18);
    require(!debt.choose(medium, 2, 1).width, "SAM ignored request-level lookup losses");

    SamDraftGate cooled;
    cooled.observe_ar(10);
    const SamDraftMatch short_dynamic{5, 7}, short_corpus{5, 7, true}, medium_corpus{6, 7, true};
    require(!cooled.choose(short_corpus, 1, 7).width, "SAM admitted a corpus match below six tokens");
    const auto low = cooled.choose(short_dynamic, 1, 7);
    require(low.width == 3 && low.probe, "SAM did not admit its one short dynamic probe");
    cooled.observe_verify(short_dynamic, 1, low, 0, 1, 14);
    require(cooled.choose(medium_corpus, 1, 7).probe, "Dynamic cooldown muted the independent corpus source");
    cooled.advance(31);
    require(!cooled.choose(medium, 2, 7).width, "SAM first cooldown ended before 32 steps");
    cooled.advance();
    require(!cooled.choose(short_dynamic, 3, 7).width, "SAM refilled a short-match bucket too early");
    const auto medium_probe = cooled.choose(medium, 2, 7);
    require(medium_probe.probe, "SAM first cooldown did not expire at 32 steps");
    cooled.observe_verify(medium, 2, medium_probe, 0, 1, 20);
    cooled.advance(63);
    require(!cooled.choose(medium, 4, 7).width, "SAM second cooldown ended before 64 steps");
    cooled.advance();
    const auto retry = cooled.choose(medium, 4, 7);
    require(retry.probe, "SAM second cooldown did not expire at 64 steps");
    cooled.observe_verify(medium, 4, retry, 1, 2, 40);
    require(!cooled.choose(strong, 4, 7).width && cooled.choose(strong, 5, 7).probe,
            "Only a genuinely new strong suffix can break cooldown");
    cooled.advance(127);
    require(!cooled.choose(medium, 4, 7).width, "SAM persistent rejection did not back off to 128 steps");
    cooled.advance();
    require(cooled.choose(medium, 4, 7).probe && cooled.choose(short_dynamic, 1, 7).probe,
            "SAM did not refill the medium and short buckets after backoff");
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

}  // namespace

void test_sam_draft() {
    test_index();
    test_gate();
    test_corpus();
    std::cout << "  [PASS] SAM suffix matching, corpus boundaries and measured verification gate\n";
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
