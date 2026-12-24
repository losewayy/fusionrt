#include "test_temp_directory.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/device_profile.h"
#include "../src/server/http_transport.h"
#include "../src/server/agent.h"
#include "../src/server/inference_queue.h"
#include "../src/core/spec_verify.h"
#include "../src/core/batch_sampling.h"
#include "../src/core/cpu_moe.h"
#include "../src/models/vulkan_vision_rows.h"
#include "../src/server/http_server.h"
#include "../src/server/http_request.h"
#include "../src/server/stall_watchdog.h"
#include "../src/server/telemetry.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/models/cuda_dispatch.h"
#include "../src/models/cuda_prefill_progress.h"
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
#include "test_vulkan_p04.h"
#include "test_vulkan_v3_replay.h"
#include "test_vulkan_perf_c.h"
#include "test_vulkan_moe_store.h"
#include "test_vulkan_moe_prefill.h"
#endif
#include "test_support.h"
#include "test_adaptive_tier23.h"
#include "../src/cli/auto_defaults.h"
#include "../src/cli/presets.h"
#include <future>
#include <tuple>

namespace fusionrt::test {
namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TestFile {
    std::string path;
    ~TestFile() { std::filesystem::remove(path); }
};

struct TokenizerFixture {
    TestTempDirectory storage{"tokenizer"};
    const std::filesystem::path& dir = storage.dir;

    void write(const std::filesystem::path& name, const JsonValue& value) const {
        std::ofstream(dir / name, std::ios::binary) << value.dump(0);
    }
    BpeTokenizer load(JsonObject json, const std::filesystem::path& name = "tokenizer.json") const {
        write(name, std::move(json));
        BpeTokenizer result;
        std::string error;
        if (!result.load_from_json((dir / name).string(), &error)) throw std::runtime_error(error);
        return result;
    }
};

JsonObject hf_fixture(std::initializer_list<const char*> tokens, JsonArray merges, JsonValue pre, JsonArray added = {}) {
    JsonObject vocab;
    for (const auto* token : tokens) vocab.emplace(token, static_cast<int>(vocab.size()));
    return {{"model", JsonObject{{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", std::move(merges)}}},
            {"pre_tokenizer", std::move(pre)}, {"added_tokens", std::move(added)}};
}

JsonObject added_token(int id, const char* content, bool special = false) {
    return {{"id", id}, {"content", content}, {"special", special}, {"normalized", !special}};
}

JsonObject regex_split(const char* regex) {
    return {{"type", "Split"}, {"pattern", JsonObject{{"Regex", regex}}}, {"behavior", "Isolated"}};
}

bool ids_are(const BpeTokenizer& tokenizer, const std::string& text,
             std::initializer_list<const char*> tokens, bool bos = false) {
    std::vector<int32_t> expected;
    for (const auto* token : tokens) {
        const auto id = tokenizer.token_id(token);
        if (id < 0) return false;
        expected.push_back(id);
    }
    return tokenizer.encode(text, bos) == expected;
}

void test_vision_row_limits() {
    // No driver required: exercise the same device limits as the Vulkan encoder.
    const vk_vision::RowLimits limits{256, 65536, 128u << 20};
    require(limits.dispatch(1, 65536 * 64, 64) == 1,
            "A merge stripe one group beyond the Vulkan minimum must fit on a larger device");
    require(limits.dispatch(65537, 64, 0) == 65536, "Normalization requires one workgroup per row");
    constexpr int hidden = 96, intermediate = 512, packed_row = hidden + 4 * intermediate;
    const vk_vision::RowLimits small{256, 65535, 13 * 2 * intermediate * sizeof(float)};
    require(small.ffn(30, hidden, intermediate, true, 30 * packed_row, packed_row) == 12 &&
            small.ffn(13, hidden, intermediate, true, 13 * packed_row, packed_row) == 13,
            "Respect packed descriptor size and align only non-final FFN slices");
    require(limits.ffn(4096, hidden, intermediate, true, 7 * packed_row, packed_row) == 6 &&
            limits.ffn(4096, hidden, intermediate, true, 4096 * packed_row, packed_row) == 4096,
            "Vision FFN tiles must follow actual reusable scratch");
    bool rejected = false;
    try { (void)small.ffn(2, hidden, intermediate, true, packed_row, packed_row); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "An undersized FFN tile must not create an unaligned next binding");
    const auto fits = [](int rows) { return rows <= 768; };
    require(vk_vision::prefill_rows(1024, 768, fits) == 768 && vk_vision::prefill_rows(1024, 0, fits) == 512,
            "Vulkan prefill must try the exact image size before rejecting a bidirectional span");
    rejected = false;
    try { (void)vk_vision::prefill_rows(1024, 769, fits); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Vulkan prefill must not split an oversized bidirectional span");
}

void test_vision_prompt_count() {
    TokenizerFixture fixture;
    const auto tokenizer = fixture.load(hf_fixture(
        {"x", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"}, {},
        JsonObject{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}));
    VisionInfo info;
    info.projector = "qwen3vl_merger";
    info.patch_size = 16;
    info.spatial_merge = 2;
    info.min_pixels = 8 * 32 * 32;
    info.max_pixels = 1024 * 32 * 32;
    // Half-cell ties round to even, so 2.5 by 3.5 cells give eight rows.
    const Image image{80, 112, std::vector<uint8_t>(80 * 112 * 3)};
    const Image* images[]{&image, &image};
    const size_t offsets[]{1, 9};
    const auto ids = vision_prompt_tokens(info, tokenizer, "x<image>x<image>x", images, offsets);
    require(ids == std::vector<int32_t>{0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 0},
            "Vision counting must include both image grids, delimiters and intervening text");
    require(vision_prompt_token_count(info, tokenizer, "x<image>x<image>x", images, offsets) == ids.size(),
            "Metadata-only counting must match the full prompt");
    int launched = 0;
    auto embed = [&](size_t, int, int) -> size_t { ++launched; return 8; };
    bool rejected = false;
    try {
        (void)vision_prompt_tokens(info, tokenizer, "x<image>x<image>x", images, offsets,
                                   static_cast<int>(ids.size()), embed);
    } catch (const PromptContextError&) { rejected = true; }
    require(rejected && !launched, "The final text suffix must fit before launching the first vision encode");
    const Image invalid{image.width, image.height, {}};
    const Image* bad_pair[]{&image, &invalid};
    rejected = false;
    try {
        (void)vision_prompt_tokens(info, tokenizer, "x<image>x<image>x", bad_pair, offsets,
                                   static_cast<int>(ids.size()) + 1, embed);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && !launched, "An invalid second image must fail before invoking the first encoder");
    rejected = false;
    try {
        (void)vision_prompt_tokens(info, tokenizer, "x<image>x<image>x", images, offsets,
                                   static_cast<int>(ids.size()) + 1, [&](size_t, int, int) { ++launched; return 7; });
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected && launched == 1, "A row mismatch must stop before launching any later image");
    launched = 0;
    require(vision_prompt_tokens(info, tokenizer, "x<image>x<image>x", images, offsets,
                                 static_cast<int>(ids.size()) + 1, embed) == ids && launched == 2,
            "A prompt with room for one reply token must retain its original geometry");

    const Image display{1920, 1080, std::vector<uint8_t>(1920 * 1080 * 3)};
    info.max_pixels = 16777216;
    require(info.patch_grid(display) == std::pair{120, 68},
            "A model permitting the original screenshot must exceed 4096 patches without clipping");
    info.max_pixels = 1024 * 32 * 32;
    const auto [gx, gy] = info.patch_grid(display);
    require(gx * gy <= 4096 && gx % 2 == 0 && gy % 2 == 0,
            "The same screenshot must honor an explicit smaller model area");
    const std::string header = "P5\n16384 1\n255\n";
    std::vector<uint8_t> raster(header.begin(), header.end());
    raster.resize(header.size() + 16384);
    raster.back() = 91;
    const auto panoramic = decode_image(raster);
    require(panoramic.width == 16384 && panoramic.height == 1 && panoramic.rgb.back() == 91,
            "Image decoding must retain the full supported raster until model preprocessing");
    info.max_pixels = 32 * 32 * 32;
    require(info.patch_grid(panoramic) == std::pair{64, 2},
            "A single-cell short side must not cause a panorama to exceed the model area");
    info.min_pixels = 0x7fffffffffffffffLL;
    rejected = false;
    try { (void)info.patch_grid(image); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Untrusted upscaling metadata must fail before grid arithmetic or allocation");

    info.projector = "gemma4";
    info.spatial_merge = 3;
    const Image wide{504, 432, std::vector<uint8_t>(504 * 432 * 3)};
    require(info.patch_grid(wide) == std::pair{33, 27}, "Gemma 4 half-cell ties round up before pooling");
}

void test_hf_qwen_tokenizer() {
    TokenizerFixture fixture;
    const JsonObject byte_level{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    {
        const auto overlapping = fixture.load(hf_fixture({"a", "b", "c", "aa", "ab", "bc", "abc", "aab"},
            {"a a", "b c", "a b", "a bc", "aa b"}, byte_level));
        require(ids_are(overlapping, "aaabc", {"aa", "abc"}) &&
                ids_are(overlapping, "aabc", {"aa", "bc"}) &&
                ids_are(overlapping, "aaa", {"aa", "a"}),
                "BPE must rescore adjacent pairs and discard stale overlapping merges");
    }
    {
        auto regex = byte_level;
        regex["use_regex"] = true;
        const auto bpe = fixture.load(hf_fixture({"a", "b", "aa", "ab", "!", "1", "2"},
            {"a a", "a b"}, regex));
        std::string input;
        std::vector<int32_t> expected;
        for (int i = 0; i < 160; ++i) {
            input += "aab!ab12";
            expected.insert(expected.end(), {2, 1, 4, 3, 5, 6});
        }
        require(bpe.encode(input, false) == expected, "Repeated BPE chunks changed multi-token merges");
    }
    {
        // Raw markers split the input before NFC, even inside a longer normalized token.
        auto chat = hf_fixture({"x", "<t>", "<turn>", "x<t>", "\xc3\xa9", "\xc3\xb3"}, {}, byte_level,
            JsonArray{added_token(1, "<t>", true), added_token(2, "<turn>", true),
                      added_token(3, "x<t>"), added_token(4, "\xc3\xa9"), added_token(5, "\xc3\xb3")});
        chat["normalizer"] = JsonObject{{"type", "NFC"}};
        const auto tokenizer = fixture.load(chat);
        std::string history;
        std::vector<int32_t> expected;
        for (int turn = 0; turn < 160; ++turn) {
            history += "x<t>e\xcc\x81<turn>o\xcc\x81";
            expected.insert(expected.end(), {0, 1, 4, 2, 5});
        }
        require(tokenizer.encode(history, false) == expected,
                "Repeated raw and NFC markers sharing leading bytes must preserve phase and order");
    }
    const auto regex = regex_split(
        R"rx((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)rx");
    auto word = added_token(9, "cat");
    word["single_word"] = true;
    auto strip = added_token(10, "<tool>");
    strip["lstrip"] = strip["rstrip"] = true;
    auto base = hf_fixture(
        {"<unk>", "<think>", "</think>", "<|im_start|>", "<|im_end|>", "<stop>", "<tool",
         "A", "B", "cat", "<tool>", "x", "y"},
        {}, JsonObject{{"type", "Sequence"}, {"pretokenizers", JsonArray{regex, byte_level}}},
        JsonArray{added_token(1, "<think>"), added_token(2, "</think>"), added_token(3, "<|im_start|>", true),
                  added_token(4, "<|im_end|>", true), added_token(6, "<tool")});
    auto& extra = std::get<JsonArray>(base.at("added_tokens").val);
    extra.emplace_back(word);
    extra.emplace_back(strip);
    auto qwen3 = fixture.load(base);
    require(ids_are(qwen3, "<think></think>", {"<think>", "</think>"}) &&
            qwen3.decode(qwen3.encode("<think></think>", false)) == "<think></think>" &&
            qwen3.decode(qwen3.encode("<|im_start|><think>", false)) == "<think>",
            "HF must match non-special added tokens without hiding them at decode");
    require(ids_are(qwen3, "x \xC2\xA0<tool>\n\ty", {"x", "<tool>", "y"}) &&
            ids_are(qwen3, "cat", {"cat"}), "HF added-token stripping or longest match failed");
    const auto not_word = qwen3.encode("\xF0\xA0\x80\x80" "cat", false);
    require(std::find(not_word.begin(), not_word.end(), qwen3.token_id("cat")) == not_word.end(),
            "A supplementary-plane letter must block single_word added-token matching");
    const auto after_superscript = qwen3.encode("\xC2\xB2" "cat", false);
    require(!after_superscript.empty() && after_superscript.back() == qwen3.token_id("cat"),
            "A non-decimal number is not a word character for added-token matching");

    fixture.write("tokenizer_config.json", JsonObject{{"tokenizer_class", "Qwen3_5Tokenizer"},
        {"chat_template", R"({{ '<|im_start|>' }}{{ history.split('<think>') }}{{ '<think>\n' }})"}});
    const auto qwen35 = fixture.load(base);
    require(qwen35.chat_template_kind() == ChatTemplateKind::qwen35 &&
            ids_are(qwen35, "<think></think>", {"<think>", "</think>"}),
            "Qwen3.5's split('<think>') must not select Qwen4");
    auto nfc = hf_fixture({"<unk>"}, {}, byte_level, JsonArray{
        added_token(1, "<\xC3\xA9>"), JsonObject{{"id", 2}, {"content", "<\xC3\xB3>"}, {"normalized", false}}});
    nfc["normalizer"] = JsonObject{{"type", "NFC"}};
    auto normalized = fixture.load(nfc);
    require(ids_are(normalized, "<e\xCC\x81>", {"<\xC3\xA9>"}) &&
            ids_are(normalized, "<\xC3\xB3>", {"<\xC3\xB3>"}) &&
            !ids_are(normalized, "<o\xCC\x81>", {"<\xC3\xB3>"}),
            "HF normalized added-token matching must respect Qwen3.5's NFC phase");
    const auto request = [] {
        agent::AgentRequest result;
        result.messages.push_back({agent::Role::user, {std::string("x")}});
        return result;
    }();
    require(agent::render_prompt(request, qwen35).text.ends_with("<|im_start|>assistant\n<think>\n"),
            "Qwen3.5 must keep the newline after its generation tag");

    std::filesystem::create_directory(fixture.dir / "tokenizer-compat");
    fixture.write("tokenizer-compat/tokenizer_config.json",
                  JsonObject{{"tokenizer_class", "TokenizersBackend"}, {"eos_token", "<|im_end|>"}});
    fixture.write("tokenizer_config.json", JsonObject{{"tokenizer_class", "Qwen4Tokenizer"},
        {"add_bos_token", true}, {"chat_template", "{{ '<|im_start|>assistant\n<think>' }}"}});
    fixture.write("tokenizer-compat/generation_config.json", JsonObject{{"bos_token_id", 0}, {"eos_token_id", 4}});
    fixture.write("generation_config.json", JsonObject{{"eos_token_id", JsonArray{5, 13}}});
    auto& model = std::get<JsonObject>(base.at("model").val);
    model["ignore_merges"] = true;
    auto& vocab = std::get<JsonObject>(model.at("vocab").val);
    // Reduced vocabulary with the pieces returned by the Qwen4-35B TokenizersBackend.
    int id = 14;  // 13 is deliberately unassigned.
    for (const auto* token : {"index", ".html", "j", "e", "l", "y", "el", "ell", "elly",
                              "-", "i", "s", "-i", "-is", "a", "n", "d", "la", "lan", "land",
                              ".module", ".js", "three", "There", "'s",
                              "A\xC3\xB0\xC5\x82\xC4\xA2\xC4\xA2" "B",
                              "x\xC3\xA1\xC2\xAA\xC2\xB0" "y"}) {
        vocab.emplace(token, id++);
    }
    model["merges"] = JsonArray{"e l", "el l", "ell y", "- i", "-i s", "l a", "la n", "lan d"};
    auto qwen4 = fixture.load(base, "tokenizer-compat/tokenizer.json");
    require(qwen4.chat_template_kind() == ChatTemplateKind::qwen4 &&
            !qwen4.chat_template().empty() && qwen4.bos_id() == 0 && qwen4.eos_id() == 5 &&
            !qwen4.is_end_of_generation(4) && !qwen4.is_end_of_generation(13),
            "Tokenizer metadata must merge per field and reject unassigned EOS IDs");
    fixture.write("tokenizer-compat/generation_config.json", JsonObject{{"bos_token_id", 13}});
    require(fixture.load(base, "tokenizer-compat/tokenizer.json").bos_id() == -1,
            "An unassigned BOS ID must not be accepted");
    require(ids_are(qwen4, "index.html", {"index", ".html"}) &&
            ids_are(qwen4, "jelly-island", {"j", "elly", "-is", "land"}) &&
            ids_are(qwen4, "three.module.js", {"three", ".module", ".js"}) &&
            ids_are(qwen4, "There's", {"There", "'s"}),
            "Qwen4 filenames or contractions no longer match TokenizersBackend");
    for (const auto* text : {"index.html", "jelly-island", "three.module.js", "There's"}) {
        require(qwen4.decode(qwen4.encode(text, false)) == text, "Qwen4 inserted a spurious space");
    }
    require(ids_are(qwen4, "A\xF0\xA0\x80\x80" "B", {"A\xC3\xB0\xC5\x82\xC4\xA2\xC4\xA2" "B"}) &&
            ids_are(qwen4, "x\xE1\xAA\xB0" "y", {"x\xC3\xA1\xC2\xAA\xC2\xB0" "y"}),
            "Supplementary-plane letters or combining marks were split");
    for (const auto choice : {agent::Choice::automatic, agent::Choice::required}) {
        auto first = request;
        first.choice = choice;
        if (choice != agent::Choice::required) first.generation.thinking_mode = agent::ThinkingMode::disabled;
        const auto first_prompt = agent::render_prompt(first, qwen4);
        auto next = first;
        auto assistant = agent::Message{agent::Role::assistant, {}};
        if (choice == agent::Choice::required) assistant.content.emplace_back(agent::ToolCall{"", "tool", {}});
        else assistant.content.emplace_back(std::string("y"));
        next.messages.push_back(std::move(assistant));
        next.messages.push_back({agent::Role::user, {std::string("x")}});
        const auto next_prompt = agent::render_prompt(next, qwen4);
        const auto prefix = qwen4.encode(first_prompt.text +
            (choice == agent::Choice::required ? std::string{} : std::string("y")), false);
        const auto next_ids = qwen4.encode(next_prompt.text, false);
        require(!first_prompt.open_thought && first_prompt.text.find("<think></think>") != std::string::npos &&
                next_prompt.text.starts_with(first_prompt.text) &&
                prefix.size() <= next_ids.size() && std::equal(prefix.begin(), prefix.end(), next_ids.begin()),
                "Qwen4 closed thinking prefill must be reproduced in the next turn");
    }
}

void test_hf_tokenizer_pipelines() {
    TokenizerFixture fixture;
    constexpr auto space = "\xE2\x96\x81";
    constexpr auto space_a = "\xE2\x96\x81" "a";
    const JsonObject metasp{{"type", "Metaspace"}, {"prepend_scheme", "never"}};
    auto gemma = hf_fixture({"<unk>", "a", "\xC4\x8A", space, space_a, "<0xC3>", "<0xA9>", "<|turn>", "<turn|>"},
                           JsonArray{std::string(space) + " a"}, metasp);
    std::get<JsonObject>(gemma.at("model").val)["byte_fallback"] = true;
    auto gemma4 = fixture.load(gemma);
    require(gemma4.chat_template_kind() == ChatTemplateKind::gemma4 && gemma4.chat_format() == ChatFormat::turn &&
            ids_are(gemma4, " a\xC4\x8A\xC3\xA9", {space_a, "\xC4\x8A", "<0xC3>", "<0xA9>"}) &&
            gemma4.decode(gemma4.encode(" a\xC4\x8A\xC3\xA9", false)) == " a\xC4\x8A\xC3\xA9",
            "Gemma 4 uses Metaspace and byte fallback, not a ByteLevel newline token");
    gemma["normalizer"] = JsonObject{{"type", "Replace"}, {"pattern", JsonObject{{"String", " "}}}, {"content", space}};
    gemma["pre_tokenizer"] = JsonObject{{"type", "Split"}, {"pattern", JsonObject{{"String", " "}}},
                                       {"behavior", "MergedWithPrevious"}};
    const auto gemma_replace = fixture.load(gemma);
    require(ids_are(gemma_replace, " a", {space_a}), "Gemma 4's Replace normalizer must preserve spaces as BPE pieces");

    auto mistral = hf_fixture({"<unk>", "<s>", "a", space, space_a},
                              JsonArray{std::string(space) + " a"},
                              JsonObject{{"type", "Metaspace"}, {"prepend_scheme", "first"}, {"split", false}});
    mistral["decoder"] = JsonObject{{"type", "Sequence"}, {"decoders", JsonArray{
        JsonObject{{"type", "ByteFallback"}}, JsonObject{{"type", "Strip"}, {"content", " "}, {"start", 1}}}}};
    mistral["post_processor"] = JsonValue::parse(R"({
        "type":"TemplateProcessing", "single":[{"SpecialToken":{"id":"<s>"}},{"Sequence":{"id":"A"}}],
        "special_tokens":{"<s>":{"ids":[1]}}
    })");
    auto mistral_v3 = fixture.load(mistral);
    require(ids_are(mistral_v3, "a", {"<s>", space_a}, true) &&
            ids_are(mistral_v3, "a", {space_a}) && mistral_v3.decode(mistral_v3.encode("a")) == "a",
            "Mistral v0.3 must honor TemplateProcessing BOS and Metaspace prepend/strip");

    const JsonObject byte_level{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}};
    constexpr auto han = "\xC3\xA4\xC2\xB8\xC5\x83";
    auto deepseek = hf_fixture({"a", "b", "!", "!a", "!ab", "1", "2", "3", "4", "12", "123", "1234",
                                "\xC3\xA4", "\xC2\xB8", "\xC5\x83", "\xC3\xA4\xC2\xB8", han,
                                "a\xC3\xA4\xC2\xB8\xC5\x83"},
        JsonArray{"! a", "!a b", "1 2", "12 3", "123 4", "\xC3\xA4 \xC2\xB8",
                  "\xC3\xA4\xC2\xB8 \xC5\x83", std::string("a ") + han},
        JsonObject{{"type", "Sequence"}, {"pretokenizers", JsonArray{
            regex_split(R"(\p{N}{1,3})"), regex_split(R"([\u4e00-\u9fa5]+)"),
            regex_split(R"([^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+)"), byte_level}}});
    const auto deepseek_v3 = fixture.load(deepseek);
    require(ids_are(deepseek_v3, "!ab1234", {"!ab", "123", "4"}) &&
            ids_are(deepseek_v3, "a\xE4\xB8\xAD", {"a", han}),
            "DeepSeek-V3 Split sequence was not preserved");

    auto smol_byte = byte_level;
    smol_byte["use_regex"] = true;
    auto smol = hf_fixture({"a", ".", ".a", "1", "2", "\xC4\xA0", "\xC4\xA0" "1", "\xC4\xA0" "12"},
        JsonArray{". a", "\xC4\xA0" " 1", "\xC4\xA0" "1 2"},
        JsonObject{{"type", "Sequence"}, {"pretokenizers", JsonArray{
            JsonObject{{"type", "Digits"}, {"individual_digits", true}}, smol_byte}}});
    auto smollm = fixture.load(smol);
    require(ids_are(smollm, ".a 12", {".", "a", "\xC4\xA0", "1", "2"}),
            "SmolLM2 ByteLevel(use_regex=true) must run after individual digit splitting");

    auto tekken = hf_fixture({"Camel", "Case", "CamelCase"}, {},
        JsonObject{{"type", "Sequence"}, {"pretokenizers", JsonArray{
            regex_split(R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"),
            byte_level}}});
    std::get<JsonObject>(tekken.at("model").val)["ignore_merges"] = true;
    const auto nemo = fixture.load(tekken);
    require(ids_are(nemo, "CamelCase", {"Camel", "Case"}) && nemo.chat_template_kind() == ChatTemplateKind::generic,
            "Mistral Tekken case boundaries must not be treated as Qwen4");

    auto o200k = hf_fixture({"User", "User'S", "123", "4", "1234"}, {},
        JsonObject{{"type", "Sequence"}, {"pretokenizers", JsonArray{
            regex_split(R"([\p{Lu}]*[\p{Ll}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3})"),
            byte_level}}});
    std::get<JsonObject>(o200k.at("model").val)["ignore_merges"] = true;
    require(ids_are(fixture.load(o200k), "User'S1234", {"User'S", "123", "4"}),
            "o200k joins contractions and splits numbers into groups of three");
}

void test_http_response_pipe_budget() {
    using http::ResponsePipe;
    const std::string half(ResponsePipe::max_buffered / 2, 'x');
    ResponsePipe overflow;
    require(overflow.write(half) && overflow.write(half), "Response pipe must accept exactly its buffer limit");
    overflow.flush([&](std::string_view) {
        require(!overflow.write("x"), "A batch being flushed must still count against the buffer limit");
        return true;
    }, {});
    require(overflow.cancelled, "Exhausting the response cap must cancel the pipe");

    ResponsePipe pipe;
    require(pipe.write(half) && pipe.write(half), "Response pipe budget setup failed");
    int sends = 0;
    pipe.flush([&](std::string_view bytes) {
        require(bytes.size() == half.size(), "Unexpected response chunk");
        if (++sends == 2) {
            require(pipe.write(half), "A fully sent chunk must release its charge");
            pipe.finish();
        }
        return true;
    }, {});
    require(sends == 3 && !pipe.cancelled, "Response pipe did not send the admitted chunks");

    // The peer can leave after receiving the final bytes, before the worker
    // retires its coroutine. Stop at the next connection check to force that order.
    for (bool terminal : {false, true}) {
        ResponsePipe closing;
        std::stop_source stop;
        require(closing.write("response", terminal), "Response not admitted");
        bool sent = false;
        closing.flush([&](std::string_view) {
            sent = true;
            stop.request_stop();
            return true;
        }, stop.get_token());
        require(sent && closing.cancelled.load() == !terminal,
                "Leaving after a complete response must not cancel the turn");
    }
    ResponsePipe failed_send;
    require(failed_send.write("last", true), "Terminal write not admitted");
    failed_send.flush([](std::string_view) { return false; }, {});
    require(failed_send.cancelled, "A failed final send must cancel the pipe");

    // Loopback stream test: healthy streaming past the write-stall window must
    // keep running, while a genuinely stalled peer must cancel promptly.
    using namespace std::chrono_literals;
    [[maybe_unused]] http::SocketRuntime sockets;
    auto make_pair = []() -> std::pair<http::Socket, http::Socket> {
        http::Socket listener(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        require(bind(listener.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Bind loopback test socket");
        require(listen(listener.get(), 1) == 0, "Listen loopback test socket");
        socklen_t len = sizeof(addr);
        require(getsockname(listener.get(), reinterpret_cast<sockaddr*>(&addr), &len) == 0, "Getsockname loopback");
        http::Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        require(connect(client.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Connect loopback pair");
        http::Socket server(accept(listener.get(), nullptr, nullptr));
        require(server.get() != http::invalid_socket, "Accept loopback pair");
        require(http::set_nonblocking(client.get()) && http::set_nonblocking(server.get()), "Nonblocking loopback pair");
        return {std::move(server), std::move(client)};
    };
    {
        auto [server, client] = make_pair();
        ResponsePipe stream_pipe;
        constexpr auto stall_window = 60ms;
        std::jthread producer([&] {
            for (int i = 0; i < 4; ++i) {
                if (i > 0) std::this_thread::sleep_for(45ms);  // Total ~135ms > 2x stall_window
                require(stream_pipe.write("chunk\n"), "Healthy long stream write must succeed");
            }
            stream_pipe.finish();
        });
        std::string received;
        std::jthread reader([&] {
            char buf[256];
            while (received.size() < 24) {
                const int n = http::receive(client.get(), buf, sizeof(buf), http::Clock::now() + 2s, {});
                if (n <= 0) break;
                received.append(buf, static_cast<size_t>(n));
            }
        });
        stream_pipe.flush(server.get(), {}, stall_window);
        producer.join();
        reader.join();
        require(!stream_pipe.cancelled && received == "chunk\nchunk\nchunk\nchunk\n",
                "Healthy long stream must not be terminated after stall_window total elapsed time");
    }
    {
        auto [server, client] = make_pair();
        int small_buf = 4096;
        (void)setsockopt(server.get(), SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
        (void)setsockopt(client.get(), SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
        ResponsePipe stalled;
        const std::string payload(2 * 1024 * 1024, 'z');
        require(stalled.write(payload), "Queue payload for write-stall test");
        stalled.finish();
        const auto t0 = http::Clock::now();
        stalled.flush(server.get(), {}, 80ms);
        const auto elapsed = http::Clock::now() - t0;
        require(stalled.cancelled && elapsed < 10s,
                "Genuinely stalled socket write must trigger cancellation via write_stall_timeout");
    }
    // Single finalized non-streaming HTTP reply larger than max_buffered must not be dropped.
    {
        ResponsePipe large_reply;
        std::string big = "HTTP/1.1 200 OK\r\nContent-Length: ";
        big += std::to_string(ResponsePipe::max_buffered + 1024);
        big += "\r\n\r\n";
        big.append(ResponsePipe::max_buffered + 1024, 'a');
        require(large_reply.write(big), "Finalized non-streaming HTTP reply > max_buffered must be admitted");
        large_reply.finish();
        size_t sent_bytes = 0;
        large_reply.flush([&](std::string_view chunk) {
            sent_bytes += chunk.size();
            return true;
        }, {});
        require(!large_reply.cancelled && sent_bytes == big.size(),
                "Finalized large HTTP reply must flush completely without cancellation");
    }
    // Verify >4 stop sequences (Anthropic / agent workflows) and fresh default seeds.
    {
        JsonArray stops;
        for (int i = 0; i < 12; ++i) stops.push_back(JsonValue("STOP_" + std::to_string(i)));
        JsonObject req_obj{
            {"messages", JsonArray{JsonObject{{"role", "user"}, {"content", "hi"}}}},
            {"temperature", 0.7},
            {"stop_sequences", stops}
        };
        const auto parsed1 = agent::parse_request(req_obj, agent::Protocol::messages, false);
        const auto parsed2 = agent::parse_request(req_obj, agent::Protocol::messages, false);
        require(parsed1.generation.stops.size() == 12, "Must accept >4 stop sequences");
        require(parsed1.generation.sampling.seed != parsed2.generation.sampling.seed,
                "Omitted HTTP seed must generate distinct per-request seeds");
    }
    // Verify InferenceQueue scales beyond 8 pending items and batches >8 active slots in chunks.
    {
        http::InferenceQueue q(16);
        require(q.max_pending() == 16, "InferenceQueue must honor configured max_pending");
    }

    {
        CpuWorkers workers(2);
        const float logits[] = {3, 3, -1, 2, 3, 1, 1, -2, 1};
        const int32_t proposals[] = {1, 2};
        const std::vector<int32_t> history{1, 0};
        SamplingParams p;
        p.temperature = .7f;
        p.prompt_tokens = 1;
        p.repeat_last_n = 2;
        for (int k : {0, 2}) {
            p.top_k = k;
            p.repeat_penalty = k ? 1.f : 1.2f;
            p.presence_penalty = k ? 0.f : .5f;
            auto expected_history = history;
            const auto rows = verification_distributions(workers, logits, 3, history, proposals, p);
            for (int i = 0; i < 3; ++i) {
                require(rows[i] == Sampler::distribution(logits + 3 * i, 3, expected_history, p),
                      "Parallel verification changed a conditional distribution");
                if (i < 2) expected_history.push_back(proposals[i]);
            }
            const auto forced = verification_distributions(workers, std::span(logits).first(6), 3, history, proposals, p, 0);
            require(forced[0] == rows[0] && forced[1] == rows[1] && forced[2] == Sampler::Distribution{{1., 0}},
                  "Forced thinking close must replace only the bonus distribution");
        }
    }
    {
        // Compare bounded selection with the full list of adjusted scores.
        // A late negative presence penalty can promote a score below the heap root.
        const float raw[] = {1, 1, 2, -2, 0, 0.5f, -1, -1};
        const int32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<int32_t> history{2, 5, 3, 3};
        std::mt19937_64 a(42), b(42);
        SamplingParams p;
        p.prompt_tokens = 1;
        p.repeat_last_n = 2;
        p.repeat_penalty = 2;
        for (float penalty : {-1.f, 0.f, 1.f}) {
            p.presence_penalty = penalty;
            const float adjusted[] = {1, 1, 2, (-2 - penalty) * 2, 0, .5f - penalty, -1, -1};
            for (int k = 1; k <= 8; ++k) {
                p.temperature = .7f;
                p.top_k = k;
                require(Sampler::distribution(raw, 8, history, p) == Sampler::distribution_topk(adjusted, ids, p),
                        "Bounded selection changed penalized scores or ties");
                require(Sampler::sample(raw, 8, history, p, a) == Sampler::sample_topk(adjusted, ids, p, b) && a == b,
                        "Bounded selection changed seeded draw or RNG state");
            }
        }
    }
    {
        // An explicit top-k covering the vocabulary uses the comparison sort.
        // Its probabilities and seeded draws must also match unbounded top-p.
        constexpr int vocab = 8193;
        std::vector<float> scores(vocab);
        const std::vector<int32_t> history{5, 9, 9, 37, 111, 250};
        std::mt19937_64 gen(19), a(42), b(42);
        SamplingParams p;
        p.temperature = .7f;
        p.repeat_penalty = 1.13f;
        p.presence_penalty = .5f;
        p.prompt_tokens = 2;
        for (int trial = 0; trial < 30; ++trial) {
            for (auto& score : scores) score = (static_cast<int>(gen() % 1024) - 512) / 64.f;
            scores[0] = -0.f;
            scores[1] = 0.f;
            scores[2] = std::numeric_limits<float>::quiet_NaN();
            scores[3] = -std::numeric_limits<float>::infinity();
            if (trial == 3) scores[4] = std::numeric_limits<float>::infinity();
            if (trial == 4) scores[6] = std::numeric_limits<float>::lowest();
            if (trial == 5) std::fill(scores.begin(), scores.end(), 1.f);
            p.top_k = 0;
            p.top_p = trial == 1 ? .95f : 1.f;
            p.min_p = trial == 2 ? .05f : 0.f;
            if (trial >= 6) {
                p.top_p = .95f;
                p.temperature = trial % 2 ? .3f : 1.25f;
                p.min_p = trial % 3 ? 0.f : .05f;
            }
            if (trial >= 6 && trial <= 8) {
                // The first cumulative weight is exactly the top-p cutoff.
                // Both adjacent float cutoffs are checked below as well.
                std::fill(scores.begin(), scores.end(), -1e6f);
                scores[0] = scores[1] = 1.f;
                p.top_p = trial == 6 ? .5f : std::nextafter(.5f, trial == 7 ? 0.f : 1.f);
            }
            auto reference = p;
            reference.top_k = vocab;
            require(Sampler::distribution(scores.data(), vocab, history, p) ==
                    Sampler::distribution(scores.data(), vocab, history, reference),
                    "Full vocabulary sampling changed probability or tie order");
            require(Sampler::sample(scores.data(), vocab, history, p, a) ==
                    Sampler::sample(scores.data(), vocab, history, reference, b) && a == b,
                    "Full vocabulary sampling changed the draw or RNG state");
        }
    }
    // Verify lossless Block Verification (Sun et al., ICLR 2025) preserves the exact
    // target joint distribution and strictly improves expected acceptance length.
    {
        const Sampler::Distribution p0 = {{0.35, 0}, {0.40, 1}, {0.20, 2}, {0.05, 3}};
        const Sampler::Distribution p1 = {{0.25, 0}, {0.20, 1}, {0.45, 2}, {0.10, 3}};
        const Sampler::Distribution p2 = {{0.50, 0}, {0.30, 1}, {0.15, 2}, {0.05, 3}};
        // Asymmetric draft distribution that under-weights some tokens and over-weights others.
        Sampler::Distribution q0 = {{0.60, 0}, {0.20, 1}, {0.15, 2}, {0.05, 3}};
        Sampler::Distribution q1 = {{0.10, 0}, {0.50, 1}, {0.20, 2}, {0.20, 3}};
        std::sort(q0.begin(), q0.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        std::sort(q1.begin(), q1.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        const std::array<Sampler::Distribution, 3> targets = {p0, p1, p2};
        const std::array<Sampler::Distribution, 2> drafts_q = {q0, q1};

        std::mt19937_64 rng(20261218ULL);
        constexpr int kTrials = 120000;
        std::array<int64_t, 4> tok0_counts{};
        std::array<std::array<int64_t, 4>, 4> pair_counts{};
        int64_t block_acc = 0, token_acc = 0;
        for (int t = 0; t < kTrials; ++t) {
            const int32_t d0 = Sampler::draw(q0, rng);
            const int32_t d1 = Sampler::draw(q1, rng);
            const std::array<int32_t, 2> d = {d0, d1};
            const auto bv = verify_block_sample(targets, drafts_q, d, rng);
            block_acc += bv.accepted;
            const int32_t out0 = bv.accepted >= 1 ? d0 : bv.next_token;
            const int32_t out1 = bv.accepted >= 2 ? d1 : (bv.accepted == 1 ? bv.next_token : Sampler::draw(p1, rng));
            ++tok0_counts[out0];
            ++pair_counts[out0][out1];

            // Compare acceptance against token-level verify on same draft draw.
            const int32_t tv0 = verify_sample(p0, q0, d0, rng);
            if (tv0 == d0) {
                ++token_acc;
                if (verify_sample(p1, q1, d1, rng) == d1) ++token_acc;
            }
        }
        const double p0_arr[4] = {0.35, 0.40, 0.20, 0.05};
        const double p1_arr[4] = {0.25, 0.20, 0.45, 0.10};
        for (int a = 0; a < 4; ++a) {
            const double emp = static_cast<double>(tok0_counts[a]) / kTrials;
            require(std::abs(emp - p0_arr[a]) < 0.008, "Block verification biased marginal token-0 distribution");
            for (int b = 0; b < 4; ++b) {
                const double emp2 = static_cast<double>(pair_counts[a][b]) / kTrials;
                require(std::abs(emp2 - p0_arr[a] * p1_arr[b]) < 0.008,
                        "Block verification biased joint (token-0, token-1) distribution");
            }
        }
        require(block_acc > token_acc, "Block verification must improve expected acceptance over token verification");
    }
}

void test_profile_discovery() {
    const test::TestTempDirectory tmp("profile-search");
    const auto local = tmp.dir / "local";
    std::filesystem::create_directory(local);
    const auto cuda = tmp.dir / "device_profile.cuda.json";
    const auto vk = tmp.dir / "device_profile.vulkan.json";
    const auto legacy = local / "device_profile.json";
    std::ofstream(cuda) << "{}";
    require(cli::find_device_profile({tmp.dir}, Backend::Vulkan).empty(), "Never use a CUDA file for Vulkan");
    std::ofstream(vk) << "{}";
    std::ofstream(tmp.dir / "device_profile.json") << "{}";
    std::ofstream(legacy) << "{}";
    require(cli::find_device_profile({local, tmp.dir}, Backend::CUDA) == cli::fs_path_to_utf8(legacy),
            "Directory precedence must survive backend discovery");
    require(cli::find_device_profile({tmp.dir}, Backend::CUDA) == cli::fs_path_to_utf8(cuda), "Prefer CUDA");
    require(cli::find_device_profile({tmp.dir}, Backend::Vulkan) == cli::fs_path_to_utf8(vk), "Prefer Vulkan");
}

void test_auto_mmproj_identity() {
    const auto dir = std::filesystem::path("test-auto-mmproj-identity");
    std::filesystem::create_directory(dir);
    struct Files {
        std::vector<std::string> paths;
        std::filesystem::path directory;
        ~Files() {
            std::error_code ec;
            for (const auto& path : paths) std::filesystem::remove(path, ec);
            std::filesystem::remove(directory, ec);
        }
    } files{{}, dir};
    using Metadata = std::map<std::string, GgufMetaValue>;
    using Weights = std::vector<std::pair<std::string, HostTensor>>;
    auto write = [&](const char* name, const Metadata& metadata, const Weights& weights) {
        const auto path = (dir / name).string();
        files.paths.push_back(path);
        std::string error;
        if (!GgufFile::write_v3(path, metadata, weights, &error)) throw std::runtime_error(error);
        return path;
    };
    const auto model = write("model.gguf", {
        {"general.architecture", std::string("qwen35")}, {"general.name", std::string("Test Model A")},
        {"qwen35.embedding_length", uint32_t{64}}},
        {{"token_embd.weight", HostTensor({2, 64}, DType::F32)}});
    auto projector = [&](const char* filename, std::string name, int width) {
        return write(filename, {{"general.architecture", std::string("clip")}, {"general.name", std::move(name)},
            {"clip.projector_type", std::string("qwen3vl_merger")}, {"clip.vision.patch_size", uint32_t{2}}},
            {{"v.patch_embd.weight", HostTensor({32, 12}, DType::F32)},
             {"mm.0.weight", HostTensor({width, 32}, DType::F32)}});
    };
    projector("mmproj-F16.gguf", "Test Model B", 64);
    projector("mmproj-BF16.gguf", "Test Model A", 32);
    const auto expected = projector("mmproj-F32.gguf", "Test Model A", 64);
    require(cli::discover_auto_mmproj(model) == expected, "mmproj selection must match model identity and output width");
#ifdef FUSIONRT_ENABLE_CUDA
    require(VisionEncoder::planned_weight_bytes(expected) == 256 + (32 * 12 + 64 * 32) * sizeof(float),
            "mmproj placement must charge the vision arena allocation");
#endif
    projector("mmproj-copy-F32.gguf", "Test Model A", 64);
    require(cli::discover_auto_mmproj(model).empty(), "Ambiguous mmproj selection requires an explicit path");
}

#ifdef FUSIONRT_ENABLE_VULKAN
void test_vulkan_dense_kv_reset() {
    VkContext vk(0, 32, 32);
    HybridModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.num_layers = 2;
    cfg.dense.hidden_size = cfg.dense.intermediate_size = 64;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 32;
    cfg.dense.max_seq_len = 16;

    VulkanSessionManager sessions;
    const std::vector<int64_t> shape{cfg.dense.max_seq_len, cfg.dense.num_key_value_heads, cfg.dense.head_dim};
    const Tensor ones = vk.upload(make_ones_f32(shape), false);
    const vk_ops::PushResidual fill{static_cast<int>(ones.numel())};
    const auto groups = static_cast<uint32_t>((fill.n + 255) / 256);
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        sessions.allocate_dense(vk, cfg.dense);
        const auto& kv = sessions.dense(layer);
        for (const auto* cache : {&kv.key, &kv.value}) {
            vk.dispatch_single({"add_residual.comp", groups, 1, 1, {ones, ones, *cache}, &fill, sizeof(fill)});
        }
    }
    sessions.reset_kv_and_state_vulkan(vk);
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const auto& kv = sessions.dense(layer);
        for (const auto* cache : {&kv.key, &kv.value}) {
            const auto cleared = vk.download(*cache);
            require(std::all_of(cleared.data<float>(), cleared.data<float>() + fill.n,
                                [](float value) { return value == 0.0f; }),
                    "Vulkan reset must zero every element of both Dense KV caches");
        }
    }

    FusionModel model(cfg);
    model.init_synthetic_vulkan(vk, 781);
    {
        VulkanSessionManager paged;
        paged.configure_slots(3);
        paged.allocate_dense(vk, cfg.dense, DType::K8V4);
        paged.allocate_dense(vk, {}, DType::F32, 0);
        paged.allocate_page_table(vk, cfg.dense.max_seq_len, {});
        GatedDeltaNetConfig gdn;
        gdn.conv_kernel_size = 4;
        gdn.num_v_heads = 2;
        gdn.head_k_dim = gdn.head_v_dim = 32;
        paged.allocate_gdn(vk, gdn, 128);
        const auto info = paged.cache_info();
        const auto expected = VulkanSessionManager::page_tokens * kv_row_nbytes(DType::K8V4, cfg.dense.head_dim);
        require(info.slots == 3 && info.memory.kv_pages == 1 && info.dtype == DType::K8V4 &&
                info.memory.kv_bytes == expected && info.memory.kv_reserved_bytes == expected,
                "Vulkan KV stats must count the shared, page-rounded K/V allocation only once");
        const auto state_bytes = (128 * 3 + 2 * 32 * 32) * sizeof(float);
        require(info.memory.ssm_bytes == (2 + 2 * info.slots) * state_bytes,
                "Vulkan state includes live and rollback buffers plus two checkpoints per slot");
    }
    const auto after_reset = [&](int32_t old_token) {
        for (int pos = 0; pos < 3; ++pos) {
            (void)model.forward_token_vulkan(vk, old_token + pos, pos);
        }
        model.reset_kv_and_state_vulkan(vk);
        // Probe without overwriting the prior slots, so any stale KV can affect the logits.
        const auto probe = model.forward_token_vulkan(vk, 9, 3);
        const auto first = model.generate_vulkan(vk, {1, 5}, 2, nullptr, true);
        const auto second = model.generate_vulkan(vk, {7}, 2, nullptr, true, static_cast<int>(first.size()));
        return std::tuple{probe, first, second};
    };
    const auto first_run = after_reset(2);
    const auto second_run = after_reset(17);
    require(first_run == second_run, "Vulkan Dense KV reset must isolate repeat turns from old histories");

    const std::array<int32_t, 4> text{1, 5, 7, 9};
    model.reset_kv_and_state_vulkan(vk);
    const auto plain = model.forward_prefill_vulkan(vk, text, 0);
    cfg.dense.mrope_sections = {4, 6, 6};
    FusionModel mrope(cfg);
    mrope.init_synthetic_vulkan(vk, 781);
    require(mrope.forward_prefill_vulkan(vk, text, 0) == plain,
            "Vulkan text positions must be invariant to MRoPE section boundaries");
    GenerationOptions options;
    const InputEmbedding image{};
    options.inputs_embeds = std::span<const InputEmbedding>(&image, 1);
    bool rejected = false;
    try {
        mrope.generate_vulkan(vk, {1}, 1, nullptr, false, 0, -1, options);
    } catch (const std::invalid_argument& e) {
        rejected = std::string_view(e.what()).find("MRoPE") != std::string_view::npos;
    }
    require(rejected, "Vulkan MRoPE must reject image positions before generation");
    std::cout << "  [PASS] Vulkan Dense KV reset clears K and V and isolates repeat turns\n";
}
#endif

void test_wave2_rc4_server_contracts() {
    using namespace std::chrono_literals;
    using namespace fusionrt::http;
    [[maybe_unused]] SocketRuntime sockets;

    // D3: Expect: 100-continue header parsing (case-insensitive, HTTP/1.1 only).
    {
        std::optional<agent::Protocol> proto;
        const auto h11 = parse_request_head(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\nExpect: 100-Continue", proto);
        require(h11.expect_continue && h11.content_length == 10 && h11.path == "/v1/completions",
                "HTTP/1.1 Expect: 100-Continue must set expect_continue");
        const auto h10 = parse_request_head(
            "POST /v1/completions HTTP/1.0\r\nHost: localhost\r\nContent-Length: 10\r\nExpect: 100-continue", proto);
        require(!h10.expect_continue, "HTTP/1.0 must not advertise 100-continue");
        const auto plain = parse_request_head(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10", proto);
        require(!plain.expect_continue, "Request without Expect header must not set expect_continue");
    }

    // D4: Telemetry::Turn::discard() must not record fake cancelled/finished rows.
    // D9: 1-token completions with stats.decode_ms == 0 must omit stale decode_ms.
    {
        Telemetry tel;
        {
            auto rejected = tel.enqueue();
            rejected->discard();
            rejected->discard();
        }
        auto snap = tel.snapshot();
        auto totals = snap.at("totals").as_object();
        require(snap.at("active").as_array().empty() &&
                snap.at("recent").as_array().empty() &&
                totals.at("finished").as_int() == 0 &&
                totals.at("completed").as_int() == 0,
                "discard() must omit unadmitted turns from recent and totals");

        auto single = tel.enqueue();
        single->prepare();
        single->prefill(16);
        single->prefilled(16, 0, -1);
        GenerationStats stats;
        stats.prompt_tokens = 16;
        stats.prefilled_tokens = 16;
        stats.prefill_ms = 5.0;
        stats.prefill_tok_per_s = 3200.0;
        stats.generated_tokens = 1;
        stats.decode_ms = 0.0;
        single->token(stats);
        std::this_thread::sleep_for(5ms);
        single->result(stats, 0);
        single->finish("completed");
        snap = tel.snapshot();
        const auto& ended = snap.at("recent").as_array().front().as_object();
        require(!ended.contains("decode_ms") && !ended.contains("decode_tok_s"),
                "1-token completion with zero decode_ms must not emit stale wall-time decode_ms");

        auto single_eps = tel.enqueue();
        single_eps->prepare();
        single_eps->prefill(16);
        single_eps->prefilled(16, 0, -1);
        stats.decode_ms = 0.01;
        single_eps->token(stats);
        single_eps->result(stats, 0);
        single_eps->finish("completed");
        snap = tel.snapshot();
        const auto& ended_eps = snap.at("recent").as_array().front().as_object();
        require(!ended_eps.contains("decode_ms") && !ended_eps.contains("decode_tok_s"),
                "1-token completion with zero decode steps must omit decode_ms and decode_tok_s");

        // P1 telemetry parity: prefix_prepare_ms, speculative_disabled_reason, draft_* fields,
        // and omitting prefill_tok_s when prefilled_tokens == 0.
        auto full_hit = tel.enqueue();
        full_hit->configure("draft");
        full_hit->prepare();
        full_hit->prefill(32);
        full_hit->prefilled(32, 32, -1);
        GenerationStats draft_stats;
        draft_stats.prompt_tokens = 32;
        draft_stats.prefilled_tokens = 0;
        draft_stats.prefill_ms = 2.0;
        draft_stats.prefill_tok_per_s = 0.0;
        draft_stats.prefix_prepare_ms = 1.5;
        draft_stats.generated_tokens = 4;
        draft_stats.decode_ms = 20.0;
        draft_stats.decode_tok_per_s = 150.0;
        draft_stats.speculative_active = false;
        draft_stats.draft_fallback = DraftFallback::insufficient_scratch;
        draft_stats.draft_cached_tokens = 16;
        draft_stats.draft_prefilled_tokens = 16;
        draft_stats.draft_prefill_ms = 3.25;
        draft_stats.draft_cutoff_position = 12;
        full_hit->result(draft_stats, 0);
        full_hit->finish("completed");
        snap = tel.snapshot();
        const auto& draft_row = snap.at("recent").as_array().front().as_object();
        require(!draft_row.contains("prefill_tok_s"),
                "Telemetry must omit prefill_tok_s when prefilled_tokens == 0");
        require(draft_row.at("prefix_prepare_ms").as_double() == 1.5 &&
                draft_row.at("speculative_disabled_reason").as_string() == "insufficient_scratch" &&
                draft_row.at("draft_cached_tokens").as_int() == 16 &&
                draft_row.at("draft_prefilled_tokens").as_int() == 16 &&
                draft_row.at("draft_prefill_ms").as_double() == 3.25 &&
                draft_row.at("draft_cutoff_position").as_int() == 12 &&
                draft_row.at("draft_cutoff_reason").as_string() == "insufficient_scratch",
                "Telemetry must forward prefix_prepare_ms, speculative_disabled_reason, and draft fields");

        auto plain_turn = tel.enqueue();
        plain_turn->configure("none");
        plain_turn->prepare();
        GenerationStats plain_stats;
        plain_stats.prompt_tokens = 8;
        plain_stats.prefilled_tokens = 8;
        plain_stats.prefill_ms = 1.0;
        plain_stats.prefill_tok_per_s = 8000.0;
        plain_stats.generated_tokens = 3;
        plain_stats.decode_ms = 10.0;
        plain_stats.decode_tok_per_s = 200.0;
        plain_turn->result(plain_stats, 0);
        plain_turn->finish("completed");
        snap = tel.snapshot();
        const auto& plain_row = snap.at("recent").as_array().front().as_object();
        require(!plain_row.contains("prefix_prepare_ms") &&
                plain_row.at("speculative_disabled_reason").as_string() == "disabled" &&
                !plain_row.contains("draft_cached_tokens") &&
                !plain_row.contains("draft_cutoff_position"),
                "Telemetry must omit zero prefix_prepare_ms and draft fields when unused");

        auto inactive_ngram = tel.enqueue();
        inactive_ngram->configure("ngram");
        inactive_ngram->prepare();
        GenerationStats ngram_stats = plain_stats;
        ngram_stats.speculative_active = false;
        ngram_stats.draft_fallback = DraftFallback::none;
        inactive_ngram->result(ngram_stats, 0);
        inactive_ngram->finish("completed");
        snap = tel.snapshot();
        const auto& ngram_row = snap.at("recent").as_array().front().as_object();
        require(ngram_row.at("speculative_disabled_reason").as_string() == "not_activated",
                "Telemetry must report not_activated for multi-token inactive speculation with no fallback");

        auto single_ngram = tel.enqueue();
        single_ngram->configure("ngram");
        single_ngram->prepare();
        ngram_stats.generated_tokens = 1;
        ngram_stats.decode_ms = 0.0;
        single_ngram->result(ngram_stats, 0);
        single_ngram->finish("completed");
        snap = tel.snapshot();
        const auto& single_ngram_row = snap.at("recent").as_array().front().as_object();
        require(single_ngram_row.at("speculative_disabled_reason").as_string() == "single_token" &&
                !single_ngram_row.contains("decode_ms") &&
                !single_ngram_row.contains("decode_tok_s"),
                "Telemetry must report single_token and omit decode timing for 1-token speculative turn");
    }

    // D5: Per-turn StallWatchdog tracking — busy turn B must not mask hung turn A.
    {
        StallWatchdog dog(1);
        dog.begin(10, "prefill");
        std::this_thread::sleep_for(120ms);
        dog.begin(20, "decode");
        const auto deadline = Clock::now() + 3s;
        while (Clock::now() < deadline) {
            dog.beat(20, "decode", 99);
            if (dog.status().stalled) break;
            std::this_thread::sleep_for(100ms);
        }
        auto st = dog.status();
        require(st.stalled && st.turn_id == 10 && std::string_view(st.phase) == "prefill",
                "Busy turn B must not mask stalled turn A");
        dog.end(20);
        st = dog.status();
        require(st.stalled && st.turn_id == 10 && std::string_view(st.phase) == "prefill",
                "Ending turn B must preserve stalled turn A");
        dog.end(10);
        st = dog.status();
        require(!st.stalled && st.turn_id == 0 && std::string_view(st.phase) == "idle",
                "Ending last turn must reset watchdog to idle");
    }

    // D1, D3 (loopback), D6, D7, D9 (CORS on /v1/telemetry/stream).
    struct EnvGuard {
        std::optional<std::string> prev;
        EnvGuard(const char* name, const char* value) {
            if (const char* old = std::getenv(name)) prev = old;
#ifdef _WIN32
            (void)_putenv_s(name, value);
#else
            (void)setenv(name, value, 1);
#endif
        }
        ~EnvGuard() {
#ifdef _WIN32
            (void)_putenv_s("FUSIONRT_WATCHDOG_S", prev ? prev->c_str() : "");
#else
            if (prev) (void)setenv("FUSIONRT_WATCHDOG_S", prev->c_str(), 1);
            else (void)unsetenv("FUSIONRT_WATCHDOG_S");
#endif
        }
    } watchdog_env("FUSIONRT_WATCHDOG_S", "1");

    auto run_mock = [&](ServeSpeculation spec, auto&& test_fn) {
        BpeTokenizer tokenizer;
        tokenizer.init_byte_fallback();
        HybridModelConfig cfg;
        cfg.dense.max_seq_len = 256;
        cfg.vocab_size = tokenizer.vocab_size();
        std::atomic_bool release_hang{false};
        ServeBackend backend{};
        backend.backend_name = "mock";
        backend.max_context = cfg.dense.max_seq_len;
        backend.slots = 1;  // Effective scheduler slots = 1 while health reports configured = 4.
        backend.health = [&] {
            auto h = http::health_body("rc4", cfg, 4, cfg.dense.max_seq_len, {});
            h["kv_dtype"] = "mock";
            return h;
        };
        backend.generate = [&](const std::vector<int32_t>& prompt, int limit, GenerationStats& stats,
                               const GenerationOptions& opts) {
            const auto text = tokenizer.decode(prompt);
            stats.prompt_tokens = static_cast<int>(prompt.size());
            if (opts.on_prefill && !opts.on_prefill(stats.prompt_tokens, 0)) {
                stats.cancelled = true;
                return;
            }
            if (text.find("hang") != std::string::npos) {
                while (!release_hang.load(std::memory_order_acquire) &&
                       !(opts.cancel && opts.cancel->load(std::memory_order_relaxed))) {
                    std::this_thread::sleep_for(20ms);
                }
            }
            if (text.find("scratch") != std::string::npos) {
                stats.draft_fallback = DraftFallback::insufficient_scratch;
            }
            const int target = std::min(limit, 2);
            for (int i = 0; i < target; ++i) {
                ++stats.generated_tokens;
                if (opts.on_token && !opts.on_token(static_cast<int32_t>('a'))) break;
            }
        };
        std::promise<int> listening;
        auto ready = listening.get_future();
        std::promise<void> exit;
        auto outcome = exit.get_future();
        std::jthread server([&](std::stop_token stop) {
            try {
                serve_backend_http(backend, cfg, tokenizer, "rc4", "127.0.0.1", 0, {}, spec, stop,
                                   [&](int port) { listening.set_value(port); });
                exit.set_value();
            } catch (...) { exit.set_exception(std::current_exception()); }
        });
        require(ready.wait_for(5s) == std::future_status::ready, "RC4 mock HTTP server failed to listen");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<unsigned short>(ready.get()));
        auto open = [&] {
            Socket s(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
            require(connect(s.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Connect RC4 mock");
            require(set_nonblocking(s.get()), "Nonblocking RC4 mock");
            return s;
        };
        auto read_until = [&](Socket& s, std::chrono::milliseconds timeout, std::string_view marker = {}) {
            std::string out;
            char buf[4096];
            const auto dl = Clock::now() + timeout;
            while (true) {
                const int n = receive(s.get(), buf, sizeof(buf), dl, {});
                require(n >= 0, "RC4 mock read timed out");
                if (n == 0) break;
                out.append(buf, static_cast<size_t>(n));
                if (!marker.empty() && out.find(marker) != std::string::npos) break;
            }
            return out;
        };
        auto http_get = [&](std::string_view path) {
            auto s = open();
            const std::string req = "GET " + std::string(path) + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
            require(send_all(s.get(), req, Clock::now() + 5s, {}), "Send GET");
            return read_until(s, 5s);
        };
        auto http_post = [&](std::string_view path, const std::string& body) {
            auto s = open();
            const std::string req = "POST " + std::string(path) +
                " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
            require(send_all(s.get(), req, Clock::now() + 5s, {}), "Send POST");
            return read_until(s, 5s);
        };
        test_fn(open, read_until, http_get, http_post, release_hang);
        release_hang.store(true, std::memory_order_release);
        server.request_stop();
        server.join();
        outcome.get();
    };

    ServeSpeculation ngram_spec{};
    ngram_spec.ngram = 7;
    run_mock(ngram_spec, [&](auto& open, auto& read_until, auto& http_get, auto& http_post, auto& release_hang) {
        // D6: slots matches scheduler_slots while configured_slots preserves requested count.
        const auto health = http_get("/health");
        require(health.starts_with("HTTP/1.1 200") &&
                health.find("\"slots\":1") != std::string::npos &&
                health.find("\"scheduler_slots\":1") != std::string::npos &&
                health.find("\"configured_slots\":4") != std::string::npos &&
                health.find("\"continuous_batching\":false") != std::string::npos,
                "D6: /health slots must match scheduler_slots and expose configured_slots");

        // D9: CORS header on /v1/telemetry/stream.
        {
            auto feed = open();
            const std::string req = "GET /v1/telemetry/stream HTTP/1.1\r\nHost: localhost\r\n\r\n";
            require(send_all(feed.get(), req, Clock::now() + 5s, {}), "Send SSE request");
            const auto hdr = read_until(feed, 5s, "\r\n\r\n");
            require(hdr.find("Access-Control-Allow-Origin: *") != std::string::npos,
                    "D9: /v1/telemetry/stream must include Access-Control-Allow-Origin: *");
        }

        // D3: Expect: 100-continue returns 100 Continue before reading the body.
        {
            const std::string body = R"({"prompt":"ok","max_tokens":1})";
            auto s = open();
            const std::string hdr = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                    "Expect: 100-continue\r\nContent-Length: " +
                                    std::to_string(body.size()) + "\r\n\r\n";
            require(send_all(s.get(), hdr, Clock::now() + 5s, {}), "Send 100-continue headers");
            const auto cont = read_until(s, 5s, "\r\n\r\n");
            require(cont.starts_with("HTTP/1.1 100 Continue"),
                    "D3: server must send HTTP/1.1 100 Continue before body");
            require(send_all(s.get(), body, Clock::now() + 5s, {}), "Send body after 100 Continue");
            const auto resp = read_until(s, 5s);
            require(resp.starts_with("HTTP/1.1 200") &&
                    resp.find("\"speculative_disabled_reason\":\"single_token\"") != std::string::npos,
                    "D3/D7: 100-continue body must complete with single_token reason");
        }

        // D3: 5 slow oversized headers (> 256 MiB declared) must not block tiny requests.
        {
            std::vector<Socket> slow;
            const std::string huge_hdr = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                         "Content-Length: 67108864\r\n\r\n";
            for (int i = 0; i < 5; ++i) {
                auto s = open();
                require(send_all(s.get(), huge_hdr, Clock::now() + 5s, {}), "Send huge slow header");
                slow.push_back(std::move(s));
            }
            require(http_get("/health").starts_with("HTTP/1.1 200"),
                    "D3: slow oversized headers must not block /health");
            require(http_post("/v1/completions", R"({"prompt":"ok","max_tokens":1})").starts_with("HTTP/1.1 200"),
                    "D3: slow oversized headers must not block small POST requests");
        }

        // R315 #7: Expect: 100-continue must reject with 503 BEFORE sending 100 Continue
        // when declared Content-Length exceeds remaining in-flight body budget.
        {
            std::vector<Socket> holders;
            const std::string hdr = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                    "Content-Length: 67108864\r\n\r\n";
            const std::string chunk(1024 * 1024, 'x');
            for (int i = 0; i < 4; ++i) {
                auto s = open();
                require(send_all(s.get(), hdr, Clock::now() + 5s, {}), "Send holder header");
                for (int m = 0; m < 55; ++m) {
                    require(send_all(s.get(), chunk, Clock::now() + 5s, {}), "Send holder body chunk");
                }
                holders.push_back(std::move(s));
            }
            // Wait briefly for server reader threads to reserve the streamed chunks (~220 MiB > 192 MiB).
            bool rejected_early = false;
            const auto dl = Clock::now() + 3s;
            while (Clock::now() < dl) {
                auto probe = open();
                const std::string probe_hdr = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                              "Expect: 100-continue\r\nContent-Length: 67108864\r\n\r\n";
                require(send_all(probe.get(), probe_hdr, Clock::now() + 5s, {}), "Send 100-continue probe");
                const auto first = read_until(probe, 5s, "\r\n\r\n");
                if (first.starts_with("HTTP/1.1 503")) {
                    require(first.find("100 Continue") == std::string::npos,
                            "R315 #7: must reject with 503 before sending 100 Continue");
                    rejected_early = true;
                    break;
                }
                std::this_thread::sleep_for(25ms);
            }
            require(rejected_early,
                    "R315 #7: Expect: 100-continue must reject oversized body when remaining budget is insufficient");
            // Bypassed small POST still succeeds while 220 MiB is reserved.
            require(http_post("/v1/completions", R"({"prompt":"ok","max_tokens":1})").starts_with("HTTP/1.1 200"),
                    "R315 #7: small bypassed POST must succeed under partial body budget pressure");
            holders.clear();
        }

        // D7: specific fallback reasons when speculation is enabled.
        const auto scratch_resp = http_post("/v1/completions", R"({"prompt":"scratch","max_tokens":4})");
        require(scratch_resp.find("\"speculative_disabled_reason\":\"insufficient_scratch\"") != std::string::npos,
                "D7: insufficient_scratch must propagate to diagnostics");
        const auto skip_resp = http_post("/v1/completions", R"({"prompt":"skip","max_tokens":4})");
        require(skip_resp.find("\"speculative_disabled_reason\":\"not_activated\"") != std::string::npos,
                "D7: enabled-but-inactive speculation must not report disabled");

        // D1: /health returns HTTP 503 with status=stalled when watchdog trips.
        auto hung = open();
        const std::string hang_body = R"({"prompt":"hang","max_tokens":2})";
        const std::string hang_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                     std::to_string(hang_body.size()) + "\r\n\r\n" + hang_body;
        require(send_all(hung.get(), hang_req, Clock::now() + 5s, {}), "Send hang request");
        bool saw_503_stalled = false;
        const auto dl = Clock::now() + 12s;
        while (Clock::now() < dl) {
            const auto h = http_get("/health");
            if (h.starts_with("HTTP/1.1 503") &&
                h.find("\"status\":\"stalled\"") != std::string::npos &&
                h.find("\"service_ready\":false") != std::string::npos &&
                h.find("\"stall_turn_id\"") != std::string::npos) {
                saw_503_stalled = true;
                break;
            }
            std::this_thread::sleep_for(250ms);
        }
        release_hang.store(true, std::memory_order_release);
        require(saw_503_stalled, "D1: /health must return 503 status=stalled when a turn stalls");
        (void)read_until(hung, 5s);
    });

    // D7: when speculation is truly disabled, diagnostics still reports "disabled".
    run_mock(ServeSpeculation{}, [&](auto&, auto&, auto&, auto& http_post, auto&) {
        const auto resp = http_post("/v1/completions", R"({"prompt":"ok","max_tokens":4})");
        require(resp.find("\"speculative_disabled_reason\":\"disabled\"") != std::string::npos,
                "D7: unconfigured speculation must report disabled");
    });

    std::cout << "  [PASS] Wave 2 RC-4 server reliability (D1/D3/D4/D5/D6/D7/D9)\n";
}

void test_wave3_rc5_device_profile() {
    TestTempDirectory storage{"wave3_profile"};
    const auto write_and_load = [&](std::string_view name, std::string_view json) {
        const auto path = storage.dir / name;
        std::ofstream(path, std::ios::binary) << json;
        return DeviceProfile::load(path.string());
    };

    // F4: inferpeak @ ad90c69 device_profile.v1 with null optional ceilings,
    // heuristic_l2_bytes, pcie_d2h_latency_us, and pcie_latency_source.
    {
        const auto p = write_and_load("ad90c69.json", R"({
            "schema_version": "device_profile.v1",
            "measured_dp4a_tops": null,
            "measured_fp16_tc_tflops": null,
            "measured_int8_tc_tflops": null,
            "measured_dp4a_gemv_gbps": null,
            "empirical_l1_kb": null,
            "reported_l2_bytes": null,
            "heuristic_l2_bytes": 50331648,
            "l2_size_bytes": 33554432,
            "pcie_h2d_latency_us": 6.5,
            "pcie_d2h_latency_us": 7.25,
            "pcie_latency_source": "measured_directional"
        })");
        require(p.loaded_from_file && p.measured_fp16_tc_tflops == 0.0 &&
                p.measured_int8_tc_tflops == 0.0 && p.measured_dp4a_gemv_gbps == 0.0 &&
                p.empirical_l1_kb == 0 && p.reported_l2_bytes == 0 &&
                p.heuristic_l2_bytes == 50331648ULL &&
                p.pcie_h2d_latency_us == 6.5 && p.pcie_d2h_latency_us == 7.25 &&
                p.pcie_latency_source == "measured_directional",
                "F4: device_profile.v1 must tolerate null ceilings and parse heuristic L2 & PCIe metadata");
    }

    // F4: fallback to l2_size_bytes when both reported_l2_bytes and heuristic_l2_bytes are 0.
    {
        const auto reported = write_and_load("fallback_reported.json", R"({
            "schema_version": "device_profile.v1",
            "l2_size_bytes": 67108864
        })");
        require(reported.reported_l2_bytes == 67108864ULL && reported.heuristic_l2_bytes == 0,
                "F4: l2_size_bytes must populate reported_l2_bytes when l2_size_heuristic is absent/false");

        const auto heuristic = write_and_load("fallback_heuristic.json", R"({
            "schema_version": "device_profile.v1",
            "l2_size_bytes": 50331648,
            "l2_size_heuristic": true,
            "pcie_latency_source": null
        })");
        require(heuristic.heuristic_l2_bytes == 50331648ULL && heuristic.reported_l2_bytes == 0 &&
                heuristic.pcie_latency_source.empty(),
                "F4: l2_size_bytes with l2_size_heuristic=true must populate heuristic_l2_bytes");
    }

    // F4: invalid non-string pcie_latency_source must still throw.
    {
        bool threw = false;
        try {
            (void)write_and_load("bad_source.json", R"({
                "schema_version": "device_profile.v1",
                "pcie_latency_source": 123
            })");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "F4: non-string pcie_latency_source must be rejected");
    }

    std::cout << "  [PASS] Wave 3 RC-5 device_profile.v1 loader (F4)\n";
}

}  // namespace

#ifdef FUSIONRT_ENABLE_VULKAN
void test_vulkan_q4k_int8() {
    VkContext vk(0, 0, 4);
    if (!test_vk_q4k_int8_prefill(vk))
        throw std::runtime_error("Selected Vulkan device cannot run the Q4_K INT8 fixture");
}
#endif

void test_cli_presets() {
    TestTempDirectory root("presets_test");
    const auto presets_path = root.dir / "presets.json";
    {
        std::ofstream out(presets_path, std::ios::binary);
        out << R"({
  "qwen4": {
    "command": "serve",
    "description": "Qwen4 daily server",
    "args": ["--model", "/models/qwen4", "--kv-dtype", "nvfp4", "--max-seq", "262144", "--port", "21493"]
  },
  "quick": ["--model", "/models/tiny.gguf", "--steps", "32"]
})";
    }
    const auto catalog = cli::load_presets_file(cli::fs_path_to_utf8(presets_path));
    require(catalog.entries.size() == 2 && catalog.entries[0].name == "quick" && catalog.entries[1].name == "qwen4",
            "Preset catalog must load and sort array and object definitions");

    // Expansion prepends preset args so trailing CLI flags override them.
    std::string log_msg;
    const std::vector<std::string> raw_override = {
        "fusionrt", "serve", "--preset", "qwen4", "--preset-file", cli::fs_path_to_utf8(presets_path),
        "--port", "21494", "--no-dflash2-pin-graph"
    };
    const auto expanded = cli::expand_preset_args(raw_override, &log_msg);
    require(expanded.has_value() && expanded->size() == 13 &&
            (*expanded)[0] == "fusionrt" && (*expanded)[1] == "serve" &&
            (*expanded)[2] == "--model" && (*expanded)[9] == "21493" &&
            (*expanded)[10] == "--port" && (*expanded)[11] == "21494" &&
            (*expanded)[12] == "--no-dflash2-pin-graph" &&
            log_msg.find("qwen4") != std::string::npos,
            "Preset expansion must place preset args before CLI overrides");

    // Discovery precedence: first matching directory wins.
    const auto dir_a = root.dir / "dir_a";
    const auto dir_b = root.dir / "dir_b";
    std::filesystem::create_directories(dir_a);
    std::filesystem::create_directories(dir_b);
    {
        std::ofstream out(dir_b / "presets.json", std::ios::binary);
        out << R"({"only_b": ["--model", "/b"]})";
    }
    const std::vector<std::filesystem::path> dirs = {dir_a, dir_b};
    const auto from_b = cli::expand_preset_args({"fusionrt", "run", "--preset", "only_b"}, nullptr, &dirs);
    require(from_b.has_value() && from_b->size() == 4 && (*from_b)[3] == "/b",
            "Preset discovery must fall through to later directories");
    {
        std::ofstream out(dir_a / "presets.json", std::ios::binary);
        out << R"({"only_b": ["--model", "/a"]})";
    }
    const auto from_a = cli::expand_preset_args({"fusionrt", "run", "--preset", "only_b"}, nullptr, &dirs);
    require(from_a.has_value() && from_a->size() == 4 && (*from_a)[3] == "/a",
            "Earlier preset directory must take precedence");

    // Command restriction enforcement and generate->run alias normalization.
    bool rejected_cmd = false;
    try {
        (void)cli::expand_preset_args({"fusionrt", "run", "--preset", "qwen4", "--preset-file", cli::fs_path_to_utf8(presets_path)});
    } catch (const std::invalid_argument&) {
        rejected_cmd = true;
    }
    require(rejected_cmd, "Serve-restricted preset must reject run command");

    // Nested --preset and unknown preset must fail loudly.
    const auto nested_path = root.dir / "nested.json";
    {
        std::ofstream out(nested_path, std::ios::binary);
        out << R"({"bad": ["--preset", "other"]})";
    }
    bool rejected_nested = false;
    try {
        (void)cli::load_presets_file(cli::fs_path_to_utf8(nested_path));
    } catch (const std::invalid_argument&) {
        rejected_nested = true;
    }
    require(rejected_nested, "Nested --preset inside preset args must be rejected");

    bool rejected_unknown = false;
    try {
        (void)cli::expand_preset_args({"fusionrt", "serve", "--preset", "missing", "--preset-file", cli::fs_path_to_utf8(presets_path)});
    } catch (const std::invalid_argument&) {
        rejected_unknown = true;
    }
    require(rejected_unknown, "Unknown preset name must throw invalid_argument");

    bool rejected_orphan_file = false;
    try {
        (void)cli::expand_preset_args({"fusionrt", "serve", "--preset-file", cli::fs_path_to_utf8(presets_path)});
    } catch (const std::invalid_argument&) {
        rejected_orphan_file = true;
    }
    require(rejected_orphan_file, "--preset-file without --preset must be rejected");

    // No --preset leaves argv untouched.
    require(!cli::expand_preset_args({"fusionrt", "serve", "--model", "/m"}).has_value(),
            "Command without --preset must not expand");
    std::cout << "  [PASS] CLI presets discovery, expansion, override ordering, and validation\n";
}

void test_wave1_inputs() {
    test_vision_row_limits();
    test_vision_prompt_count();
    test_hf_qwen_tokenizer();
    test_hf_tokenizer_pipelines();
    test_http_response_pipe_budget();
    test_profile_discovery();
    test_cli_presets();
    test_auto_mmproj_identity();
    test_wave2_rc4_server_contracts();
    test_wave3_rc5_device_profile();
    const CostHardware hw{.sm_count = 46, .hbm_bw_gbps = 600, .int8_tc_tflops = 30,
                          .l2_bytes = 32 * 1024 * 1024};
    cost_detail::MmqResidency residency{65536, 48, 16, 1024};
    residency.registers_per_thread.fill(64);
    constexpr auto small_tile = MmqTileConfig::M128N64;
    constexpr auto large_tile = MmqTileConfig::M128N128;
    constexpr unsigned menu = (1u << static_cast<unsigned>(small_tile)) | (1u << static_cast<unsigned>(large_tile));
    // The large tile launches only 32 CTAs across 46 SMs.
    require(select_mmq_tile(hw, 128, 4096, 4096, sizeof(BlockQ4_KA), true, true,
                            menu, nullptr, DType::Q4_KA, &residency) == small_tile,
            "MMQ residency overestimated active warps for an underfilled grid");

    test_adaptive_tier23();
    require(fp32_to_fp16(1.f + std::ldexp(1.f, -11)) == 0x3c00 &&
            fp32_to_fp16(1.f + 3 * std::ldexp(1.f, -11)) == 0x3c02 &&
            fp32_to_fp16(std::ldexp(1.f, -25)) == 0 &&
            fp32_to_fp16(-3 * std::ldexp(1.f, -25)) == 0x8002,
            "FP16 conversion must round normal and subnormal ties to even");

    const auto up = make_ones_f32({1, 2, 2});
    float input[] = {1, 1}, output[] = {0, 0};
    cpu_moe_accumulate(up, up, up, 0, input, 1, output, CpuMoeMode::Scalar);
    const float contribution = output[0];
    require(contribution > 0, "MoE fixture did not contribute");
    for (int id : {-1, 1, INT32_MAX})
        cpu_moe_accumulate(up, up, up, id, input, 1, output, CpuMoeMode::Scalar);
    require(output[0] == contribution && output[1] == contribution, "Invalid CPU MoE route changed the output");

    std::array<float, 256> activation{};
    activation[0] = std::numeric_limits<float>::infinity();
    activation[1] = -activation[0];
    activation[2] = std::numeric_limits<float>::quiet_NaN();
    activation[3] = 1.f;
    CpuQ8K large{};
    CpuQ8Small small[8]{};
    cpu_moe_quantize_q8(activation.data(), &large, 256);
    cpu_moe_quantize_q8_small(activation.data(), small, 256);
    for (const auto* packed : {large.values, small[0].values})
        require(packed[0] == 0 && packed[1] == 0 && packed[2] == 0 && packed[3] == 127,
                "CPU activation quantizer must zero non-finite values before scaling");

    // 127 / peak is finite at 2^-121 and overflows at 2^-123.
    for (float peak : {0x1p-121f, 0x1p-123f}) {
        activation.fill(0.f);
        activation[0] = peak;
        activation[15] = -peak / 2;
        activation[16] = std::numeric_limits<float>::infinity();
        activation[255] = -peak;
        cpu_moe_quantize_q8(activation.data(), &large, 256);
        require(large.scale == peak / 127.f, "Q8_K changed the activation scale");
        for (int i = 0; i < 256; ++i) {
            const int expected = i == 0 ? 127 : i == 15 ? -64 : i == 255 ? -127 : 0;
            require(large.values[i] == expected, "Q8_K lost a finite activation at a tiny peak");
        }
        for (int i = 0; i < 16; ++i)
            require(large.sums[i] == (i == 0 ? 63 : i == 15 ? -127 : 0),
                    "Q8_K stored a wrong 16-value activation sum");
    }

    TestFile tokenizer_json{"wave1-tokenizer.json"};
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    const auto vocab_count = tokenizer.vocab_size();
    for (const auto* body : {
            R"({"model":{"vocab":{"a":-1}}})",
            R"({"model":{"vocab":{"a":0.5}}})",
            R"({"model":{"vocab":{"a":2147483647}}})",
            R"({"model":{"vocab":{"a":0}},"added_tokens":[{"id":-1,"content":"x"}]})"}) {
        std::ofstream(tokenizer_json.path) << body;
        require(!tokenizer.load_from_json(tokenizer_json.path) && tokenizer.vocab_size() == vocab_count,
                "Malformed tokenizer ID was accepted or published");
    }
    {
        TestFile valid_tok{"wave1-hf-tokenizer.json"};
        std::ofstream(valid_tok.path)
            << "{\"model\":{\"vocab\":{\"!\":0,\"\\\"\":1,\"#\":2,\"\xC4\xA0the\":3,"
               "\"index\":6,\".\":7,\"html\":8,\".html\":9,\"There\":10,\"'\":11,\"s\":12,\"'s\":13},"
               "\"ignore_merges\":true,\"merges\":[\"h t\"]},"
               "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":"
               "{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}\"}}]},"
               "\"added_tokens\":[{\"id\":4,\"content\":\"<|endoftext|>\",\"special\":true},"
               "{\"id\":5,\"content\":\"<|im_end|>\",\"special\":true}]}";
        BpeTokenizer hf_tok;
        require(hf_tok.load_from_json(valid_tok.path), "Valid HF tokenizer.json failed to load");
        require(hf_tok.bos_id() == -1 && hf_tok.decode_token(1) == "\"",
                "HF GPT-2 tokenizer must not treat token 1 as BOS");
        require(!hf_tok.is_end_of_generation(2) && hf_tok.decode_token(2) == "#",
                "HF GPT-2 tokenizer must not treat token 2 as EOS");
        require(hf_tok.is_end_of_generation(4) && hf_tok.is_end_of_generation(5),
                "HF tokenizer must mark <|im_end|> and <|endoftext|> as end-of-generation");
        const auto enc_file = hf_tok.encode("index.html", false);
        const auto enc_apos = hf_tok.encode("There's", false);
        require(enc_file == std::vector<int32_t>({6, 9}) && enc_apos == std::vector<int32_t>({10, 13}),
                "HF tokenizer.json pre_tokenizer regex must keep .html and 's intact instead of splitting on punctuation");
    }

    TestFile tensor_file{"wave1.safetensors"};
    SafetensorsFile tensors;
    for (const std::string_view header : {
            R"({"w":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[2147483648,2147483648,16],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})",
            R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})"}) {
        const uint64_t size = header.size();
        {
            std::ofstream file(tensor_file.path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(&size), sizeof(size));
            file << header;
            const uint32_t payload = 0;
            file.write(reinterpret_cast<const char*>(&payload), sizeof(payload));
        }
        require(!tensors.load(tensor_file.path), "Malformed Safetensors header accepted");
    }

    TestFile shard_a{"wave1-a.safetensors"}, shard_b{"wave1-b.safetensors"}, index{"wave1.safetensors.index.json"};
    auto a = HostTensor::create({2}, DType::BF16), b = HostTensor::create({3}, DType::F16);
    std::fill_n(a.data<uint16_t>(), 2, uint16_t{0x3f80});
    std::fill_n(b.data<uint16_t>(), 3, uint16_t{0x4000});
    require(SafetensorsFile::write(shard_a.path, {}, {{"a", a}}) &&
            SafetensorsFile::write(shard_b.path, {}, {{"b", b}}), "Cannot create Safetensors shard fixtures");
    std::ofstream(index.path) << R"({"weight_map":{"a":"wave1-a.safetensors","b":"wave1-b.safetensors"}})";
    SafetensorsCheckpoint archive;
    require(archive.load(index.path) && archive.tensors().size() == 2 &&
            std::ranges::equal(archive.read_tensor("a").bytes(), a.bytes()) &&
            std::ranges::equal(archive.read_tensor("b").bytes(), b.bytes()), "Safetensors index must locate tensor payloads across shards");
    std::ofstream(index.path) << R"({"weight_map":{"a":"wave1-b.safetensors"}})";
    require(!archive.load(index.path) && archive.find_tensor("b"), "Reject broken Safetensors indexes without losing the open archive");
    std::ofstream(index.path) << R"({"weight_map":{"a":"../wave1-a.safetensors"}})";
    require(!archive.load(index.path), "Safetensors shard names cannot escape the index directory");

    for (const auto& body : {JsonObject{{"repeat_penalty", 0.99}}, JsonObject{{"repetition_penalty", 0.99}},
                             JsonObject{{"temperature", -0.5}}, JsonObject{{"presence_penalty", -2.1}}}) {
        bool rejected = false;
        try {
            (void)agent::parse_generation(body, "max_tokens");
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "HTTP accepted unsupported sampling parameters");
    }
    SamplingParams neutral;
    neutral.validate();
    for (auto invalid : {SamplingParams{.temperature = -0.5f}, SamplingParams{.repeat_penalty = 0.99f}}) {
        bool rejected = false;
        try { invalid.validate(); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Shared validation accepted silent greedy or neutral fallback");
    }

    std::vector<std::string> frames;
    agent::AgentResponse messages(agent::Protocol::messages, "test", "model", 0, false,
        [&](std::string_view event, std::string_view value) {
            if (event == "message_delta") frames.emplace_back(value);
            return true;
        });
    messages.finish(agent::Finish::stop_sequence, 3, "END");
    require(frames.size() == 1, "Anthropic stop_sequence terminal event missing");
    const auto delta = JsonValue::parse(frames[0]).as_object().at("delta").as_object();
    const auto body = messages.body().as_object();
    require(delta.at("stop_reason").as_string() == "stop_sequence" && delta.at("stop_sequence").as_string() == "END" &&
            body.at("stop_reason").as_string() == "stop_sequence" && body.at("stop_sequence").as_string() == "END",
            "Anthropic stop_sequence must be present in JSON and streaming");

    std::string finish_event;
    agent::AgentResponse cancelled(agent::Protocol::responses, "test", "model", 0, false,
        [&](std::string_view event, std::string_view) { finish_event = event; return true; });
    cancelled.finish(agent::Finish::cancelled, 1);
    require(finish_event == "response.incomplete" &&
            cancelled.body().as_object().at("status").as_string() == "incomplete",
            "A cancelled response was reported as completed");
    std::cout << "  [PASS] Wave 1 CPU quantization, metadata validation and terminal protocol contracts\n";
#ifdef FUSIONRT_ENABLE_VULKAN
    test_vulkan_dense_kv_reset();
    test_vulkan_v2();
    test_vulkan_v3();
    test_vulkan_v3_replay();
    test_vulkan_p04();
    test_vulkan_perf_c();
#ifndef FUSIONRT_ENABLE_CUDA
    test_vulkan_v1();
#endif
#endif
}

#ifdef FUSIONRT_ENABLE_CUDA
static void test_wave_d_codec_prefill(CudaContext& ctx) {
    constexpr int max_rows = 65, N = 19, K = 768;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(733);
    const auto hx = rand_f32({max_rows, K}, rng);
    const auto x = ctx.upload(hx, false);
    const auto q = arena.alloc_tensor({max_rows, K}, DType::Q8_1);
    const auto out = arena.alloc_tensor({max_rows, N}, DType::F32);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), max_rows, K, 0, ctx.stream());
    const auto hq = ctx.download(q);
    std::vector<float> rounded(max_rows * K);
    for (size_t i = 0; i < rounded.size(); ++i) {
        const auto& b = hq.data<BlockQ8_1>()[i / 32];
        rounded[i] = b.d * reinterpret_cast<const int8_t*>(b.qs)[i % 32];
    }
    double max_mmq = 0, max_fp32 = 0, max_verify = 0;
    for (const auto type : {DType::Q3_K, DType::IQ2_XXS, DType::IQ2_XS, DType::IQ3_XXS, DType::IQ3_S}) {
        HostTensor packed({N, K}, type);
        const auto block_bytes = dtype_type_size(type);
        for (auto& b : packed.storage) b = static_cast<uint8_t>(rng());
        for (size_t off = 0; off < packed.storage.size(); off += block_bytes) {
            const auto scale = fp32_to_fp16(0.001f + 0.0002f * static_cast<float>(off / block_bytes % 7));
            std::memcpy(packed.storage.data() + off + (type == DType::Q3_K ? 108 : 0), &scale, sizeof(scale));
        }
        const auto expanded = model_io::to_f32_host(packed);
        const auto weight = ctx.upload(packed, false);
        auto dispatch = [&](int rows, bool verify) {
            dispatch_linear(ctx, x.ptr<float>(), weight, out.ptr<float>(), rows, N, K, true, verify);
        };
        for (const int rows : {1, 8, 16, 23, max_rows}) {
            const bool verify = rows <= 8;
            CudaGraphExec graph;
            graph.capture(ctx.stream(), [&] { dispatch(rows, verify); });
            graph.launch(ctx.stream());
            const auto actual = ctx.download(out);
            std::vector<float> ref(rows * N), fp32(rows * N);
            for (int m = 0; m < rows; ++m) for (int n = 0; n < N; ++n) {
                const float* wf = expanded.data<float>() + n * K;
                fp32[m * N + n] = static_cast<float>(codec_reference_dot(wf, hx.data<float>() + m * K, K));
                ref[m * N + n] = verify ? fp32[m * N + n] :
                    static_cast<float>(codec_reference_dot(wf, rounded.data() + m * K, K));
            }
            const std::span<const float> got(actual.data<float>(), ref.size());
            require_codec_close(type, "production MMQ or verify vs FP64", got, ref);
            if (verify) max_verify = std::max(max_verify, codec_rel_l2(got, fp32));
            else {
                max_mmq = std::max(max_mmq, codec_rel_l2(got, ref));
                max_fp32 = std::max(max_fp32, codec_rel_l2(got, fp32));
            }
        }
    }
    require(max_fp32 < 0.012, "Codec MMQ activation quantization exceeded the FP32 error budget");
    arena.reset(mark);
    std::cout << "  [PASS] Wave D five codec prefill/verify Graph cases, relative L2 MMQ/Q8_1=" << max_mmq
              << " MMQ/FP32=" << max_fp32 << " verify/FP32=" << max_verify << '\n';
}

void test_wave1_cuda(CudaContext& ctx) {
    test_wave_d_codec_prefill(ctx);
#ifdef FUSIONRT_ENABLE_VULKAN
    test_vulkan_v1(ctx);
#endif
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto rejects = [](auto&& op) {
        try {
            op();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    {
        const auto foreign = ctx.weight_arena().mark();
        require(rejects([&] { arena.reset(foreign); }), "CUDA arena accepted a foreign mark");
        require(rejects([&] { arena.alloc(1, 0); }) && rejects([&] { arena.alloc(1, 3); }),
                "CUDA arena accepted invalid alignment");
        arena.alloc(1);
        const auto discarded = arena.mark();
        require(rejects([&] { arena.alloc(std::numeric_limits<size_t>::max()); }),
                "CUDA arena accepted an overflowing allocation");
        arena.reset(mark);
        arena.alloc(1);
        require(rejects([&] { arena.reset(discarded); }), "CUDA arena accepted a discarded mark after address reuse");
        arena.reset(mark);
    }

    const auto ids = [&] {
        HostTensor tokens({3}, DType::I32);
        const int32_t values[] = {-1, 1, 2};
        std::copy(std::begin(values), std::end(values), tokens.data<int32_t>());
        return ctx.upload(tokens, false);
    }();

    constexpr int width = 256;
    HostTensor quant({2, width}, DType::IQ3_S);
    const auto iq3 = fp32_to_fp16(65504.f);
    for (size_t offset = 0; offset < quant.storage.size(); offset += dtype_type_size(quant.desc.dtype)) {
        std::memcpy(quant.storage.data() + offset, &iq3, sizeof(iq3));
        std::fill_n(quant.storage.data() + offset + 106, 4, uint8_t{0x11});
    }
    const auto packed = ctx.upload(quant, false);
    for (const auto& table : {ctx.upload(make_ones_f32({2, width}), false), packed}) {
        auto out = arena.alloc_tensor({3, width}, DType::F32);
        auto invalid = arena.alloc_tensor({1}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(invalid.ptr(), 0, sizeof(int32_t), ctx.stream()));
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] {
            cuda_ops::embed_lookup_f32(table.ptr(), table.dtype, ids.ptr<int32_t>(), out.ptr<float>(),
                                       3, width, 2, ctx.stream(), invalid.ptr<int>());
        });
        graph.launch(ctx.stream());
        const auto read = ctx.download(out);
        const auto* values = read.data<float>();
        require(std::all_of(values, values + width, [](float v) { return v == 0; }) &&
                std::all_of(values + width * 2, values + width * 3, [](float v) { return v == 0; }) &&
                values[width] > 0 && ctx.download(invalid).data<int>()[0] == 1,
                "CUDA Graph embedding must flag and zero invalid token rows");
    }
    const auto x = ctx.upload(make_ones_f32({32, width}), false);
    auto y = arena.alloc_tensor({32, 2}, DType::F32);
    model_io::vision_linear_cuda(ctx, x, packed, y, 32);
    const auto actual = ctx.download(y);
    const auto expanded = model_io::to_f32_host(quant);
    const float reference = std::accumulate(expanded.data<float>(), expanded.data<float>() + width, 0.f);
    require(std::abs(actual.data<float>()[0] / reference - 1.f) < 1e-3f,
            "Extreme finite IQ3_S weight was distorted or overflowed in tiled FP16 GEMM");
    cuda_ops::codec_gemv_f32(nullptr, nullptr, DType::IQ3_S, nullptr, 0, 2, width, ctx.stream());
    cuda_ops::codec_dequant_tile_f16(nullptr, DType::IQ3_S, nullptr, 0, 0, width, ctx.stream());

    for (const int cols : {7, 8}) {
        const auto unaligned = ctx.upload(make_ones_f32({1 + 2 * cols}), false);
        auto result = arena.alloc_tensor({2, 2}, DType::F32);
        cuda_ops::linear_f32(unaligned.ptr<float>() + 1, unaligned.ptr<float>() + 1,
                             result.ptr<float>(), 2, 2, cols, ctx.stream());
        const auto read = ctx.download(result);
        require(std::all_of(read.data<float>(), read.data<float>() + 4, [cols](float v) { return v == cols; }),
                "Unaligned F32 matrix rows must use safe loads");
        for (const auto type : {DType::F16, DType::BF16}) {
            HostTensor low({2 * cols}, type);
            std::fill_n(low.data<uint16_t>(), 2 * cols, type == DType::F16 ? 0x3c00 : 0x3f80);
            const auto weight = ctx.upload(low, false);
            auto fused = type == DType::F16 ? cuda_ops::fused_rmsnorm_linear_f16 : cuda_ops::fused_rmsnorm_linear_bf16;
            fused(unaligned.ptr<float>() + 1, unaligned.ptr<float>() + 1, weight.ptr<uint16_t>(),
                  result.ptr<float>(), 2, 2, cols, 1e-6f, ctx.stream());
            const auto normalized = ctx.download(result);
            require(std::all_of(normalized.data<float>(), normalized.data<float>() + 4,
                                [cols](float v) { return std::abs(v - cols) < 1e-5f; }),
                    "Unaligned F16/BF16 normalization must use safe loads");
        }
    }

    constexpr int length = 512;
    CudaKvPool pool;
    CudaKvPool::Table pages;
    const auto cache = make_cuda_kv_view(arena, DType::F16, length, 1, width);
    pool.ensure(ctx, std::span(&cache, 1), pages, 0, length);
    const auto q = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    auto values = make_ones_f32({length, width});
    std::fill_n(values.data<float>(), length * width, 256.f);
    auto v = ctx.upload(values, false);
    auto out = arena.alloc_tensor({length, width}, DType::F32);
    auto queries = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    auto keys = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    cuda_ops::batched_qk_norm_rope_kv_append_f32(queries.ptr<float>(), keys.ptr<float>(), v.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, length, 1, 1, width, width, 0, length, 10000.f, 1e-6f,
        true, ctx.stream(), width, width, width, nullptr, DType::F16, cache);
    cuda_ops::gqa_prefill_online_f32(q.ptr<float>(), width, cache, out.ptr<float>(), length, 1, 1, width, 0,
                                     1.f, ctx.stream());
    require(ctx.download(out).data<float>()[(length - 1) * width] == 256.f,
            "FP16 V values overflowed the running online numerator");

    constexpr int rows = 4, head = 64;
    auto iq = ctx.upload(model_io::make_zeros_f32({rows, head}), false);
    auto ivals = make_ones_f32({rows, head});
    for (int row = 0; row < rows; ++row) std::fill_n(ivals.data<float>() + row * head, head, 1.f + row * 2.f);
    const auto iv = ctx.upload(ivals, false);
    auto image_out = arena.alloc_tensor({rows, head}, DType::F32);
    HostTensor bounds({rows, 2}, DType::I32);
    const int mask[] = {-1,-1, 1,3, 1,3, -1,-1};
    std::copy(std::begin(mask), std::end(mask), bounds.data<int>());
    const auto masked = ctx.upload(bounds, false);
    cuda_ops::gqa_prefill_causal_f32(iq.ptr<float>(), iq.ptr<float>(), iv.ptr<float>(), image_out.ptr<float>(),
        rows, 1, 1, head, 0, rows, 1.f, ctx.stream(), head, DType::F32, {}, 0, true, masked.ptr<int>());
    const auto image = ctx.download(image_out);
    const float expected[] = {1, 3, 3, 4};
    for (int row = 0; row < rows; ++row)
        require(std::abs(image.data<float>()[row * head] - expected[row]) < 1e-5f,
                "Image attention must extend visibility only within its span");
    arena.reset(mark);

    ctx.weight_arena().reset();
    HybridModelConfig config;
    config.num_layers = 1;
    FusionModel model(config);
    model.init_synthetic(ctx);
    const std::vector<int32_t> prompt{5,6,7};
    const auto reference_ids = model.generate_cuda(ctx, prompt, 8);
    {
        CudaContext foreign(ctx.info().device_id, 0, 0);
        require(rejects([&] { model.forward_token_cuda(foreign, prompt.front(), 0); }),
                "CUDA model accepted a different runtime context on the same device");
        auto result = std::async(std::launch::async, [&] {
            CUcontext before = nullptr, after = nullptr;
            FUSIONRT_CU_CHECK(cuCtxGetCurrent(&before));
            auto tokens = model.generate_cuda(ctx, prompt, 8);
            FUSIONRT_CU_CHECK(cuCtxGetCurrent(&after));
            require(before == after, "CUDA execution did not restore the worker thread context");
            return tokens;
        });
        require(result.get() == reference_ids, "Moving CUDA execution to a worker thread changed token IDs");
    }

    auto& instantiate = CudaReviewTestAccess::instantiate(CudaReviewTestAccess::graph(model));
    const auto original = instantiate;
    instantiate = [](cudaGraphExec_t*, cudaGraph_t) { return cudaErrorMemoryAllocation; };
    GenerationStats stats;
    const auto fallback = model.generate_cuda(ctx, prompt, 8, true, true, &stats);
    instantiate = original;
    require(fallback == reference_ids && !stats.used_cuda_graph && arena.mark() == mark,
            "CUDA capture fallback must preserve IDs and restore the IR scratch watermark");
    std::atomic_bool cancel{true};
    GenerationOptions opts;
    opts.cancel = &cancel;
    const auto aborted = model.generate_cuda(ctx, prompt, 8, true, true, &stats, false, 0, -1, opts);
    require(stats.cancelled && aborted == prompt, "CUDA prefill ignored cancellation");

    // Cancellation must interrupt a sweep even when no progress callback is installed.
    cancel = false;
    CudaPrefillProgress sweep(opts);
    require(sweep.enabled(), "Layer cancellation requires no telemetry subscriber");
    sweep.start(0);
    sweep.layer(ctx.stream(), 8, 1, 3);
    sweep.complete(8);
    cancel = true;
    bool interrupted = false;
    try {
        sweep.layer(ctx.stream(), 8, 1, 3);
    } catch (const CudaPrefillCancelled&) {
        interrupted = true;
    }
    require(interrupted, "CUDA prefill kept submitting layers after cancellation");

    auto& allocator = CudaReviewTestAccess::allocator(model);
    const auto normal_allocate = allocator;
    allocator = [](void**, size_t) { return cudaErrorMemoryAllocation; };
    const auto cache_before = model.cuda_cache_memory();
    const auto memory = model.inspect_cuda(ctx);
    allocator = normal_allocate;
    require(memory.static_scratch_bytes > 0 && model.cuda_cache_memory().kv_bytes == cache_before.kv_bytes &&
            model.generate_cuda(ctx, prompt, 8) == reference_ids, "Inspect probe reused live KV allocation state");
    std::cout << "  [PASS] Wave 1 CUDA embedding, attention, finite GEMM, cancellation and probe isolation\n";
}

void test_wave1_http(CudaContext& ctx) {
    using namespace std::chrono_literals;
    using namespace fusionrt::http;
    [[maybe_unused]] SocketRuntime sockets;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    HybridModelConfig cfg;
    cfg.dense.max_seq_len = 2048;
    cfg.vocab_size = tokenizer.vocab_size();
    ctx.weight_arena().reset();
    FusionModel model(cfg);
    model.init_synthetic(ctx);

    std::promise<int> listening;
    auto ready = listening.get_future();
    std::promise<void> exit;
    auto outcome = exit.get_future();
    std::jthread server([&](std::stop_token stop) {
        try {
            serve_cuda_http(ctx, model, tokenizer, "fixture", "127.0.0.1", 0, true,
                            nullptr, {}, {}, stop, false, {}, [&](int port) { listening.set_value(port); });
            exit.set_value();
        } catch (...) { exit.set_exception(std::current_exception()); }
    });
    if (ready.wait_for(5s) != std::future_status::ready) {
        if (outcome.wait_for(0s) == std::future_status::ready) outcome.get();
        throw std::runtime_error("Loopback HTTP server failed to listen");
    }
    address.sin_port = htons(static_cast<unsigned short>(ready.get()));
    auto open = [&] {
        Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        require(connect(client.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "Connect loopback");
        require(set_nonblocking(client.get()), "Set client nonblocking");
        return client;
    };
    const auto send_request = [&](Socket& s, std::string_view route, std::string body = {}) {
        std::string req = body.empty() ? "GET " : "POST ";
        req += std::string(route) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body;
        require(send_all(s.get(), req, Clock::now() + 10s, {}), "Send loopback HTTP request");
    };
    const auto read = [&](Socket& socket, std::chrono::milliseconds time, bool header_only = false) {
        std::string result;
        char block[4096];
        const auto deadline = Clock::now() + time;
        while (true) {
            const int count = receive(socket.get(), block, sizeof(block), deadline, {});
            require(count >= 0, "Loopback HTTP response timed out");
            if (count == 0) break;
            result.append(block, count);
            if (header_only && result.find("\r\n\r\n") != std::string::npos) break;
        }
        return result;
    };
    for (const char* stream : {"true", "false"}) {
        {
            auto active = open();
            send_request(active, "/v1/completions",
                std::string(R"({"prompt":"hello world","stream":)") + stream + R"(,"max_tokens":1800})");
            if (std::string_view(stream) == "true")
                require(read(active, 10s, true).starts_with("HTTP/1.1 200"), "Streaming request did not start");
            auto health = open();
            send_request(health, "/health");
            const auto status = read(health, 10s);
            require(status.starts_with("HTTP/1.1 200") && status.find("\"max_active_tokens\"") != std::string::npos &&
                    status.find("\"speculative_mode\":\"none\"") != std::string::npos,
                    "Health stalled or missed the concurrent snapshot");
        }  // The client disconnects while its generation may still be running.
        auto next = open();
        send_request(next, "/v1/completions", R"({"prompt":"reply","max_tokens":2})");
        const auto reply = read(next, 10s);
        require(reply.starts_with("HTTP/1.1 200") && reply.find("\"fusionrt_diagnostics\"") != std::string::npos,
                "Inference worker did not recover after disconnect");
    }
    auto context = open();
    send_request(context, "/v1/completions", JsonValue(JsonObject{{"prompt", std::string(2048, 'a')}}).dump(0));
    const auto bad = read(context, 10s);
    require(bad.starts_with("HTTP/1.1 400") && bad.find("context_length_exceeded") != std::string::npos,
            "Overflow response lacks its context error code");
    server.request_stop();
    server.join();
    outcome.get();
    std::cout << "  [PASS] Loopback concurrent health, streaming/non-streaming disconnects, and context diagnostics\n";
}
#endif

}  // namespace fusionrt::test
