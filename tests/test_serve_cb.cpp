#include "http_transport.h"
#include "http_server.h"

#include <array>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <thread>

namespace {
using namespace fusionrt;
using namespace fusionrt::http;
using namespace std::chrono_literals;

void check(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

struct Script {
    std::string text;
    bool gated = false;
    bool needs_idle = false;
    uint64_t seed = 0;
    bool fusible = true;
    Script(std::string value, bool gate = false, bool exclusive_capacity = false, uint64_t expected_seed = 0,
           bool compatible = true)
        : text(std::move(value)), gated(gate), needs_idle(exclusive_capacity), seed(expected_seed), fusible(compatible) {}
};

class Fixture {
public:
    Fixture(int slots, std::map<std::string, Script> scripts, bool legacy = false, bool fused = false)
        : scripts_(std::move(scripts)) {
        tokenizer_.init_byte_fallback();
        cfg_.dense.max_seq_len = 512;
        cfg_.vocab_size = tokenizer_.vocab_size();
        backend_.backend_name = "mock";
        backend_.max_context = cfg_.dense.max_seq_len;
        backend_.slots = slots;
        backend_.health = [] { return JsonObject{{"kv_dtype", "mock"}}; };
        auto begin = [this](const std::vector<int32_t>& input, int limit, GenerationStats& stats, GenerationOptions opts) {
            const auto prompt = tokenizer_.decode(input);
            const auto found = std::find_if(scripts_.begin(), scripts_.end(), [&](const auto& pair) {
                return prompt.find(pair.first) != std::string::npos;
            });
            if (found == scripts_.end()) throw std::runtime_error("Unknown fixture prompt");
            const auto& [name, script] = *found;
            if (script.seed) {
                check(opts.sampling.seed == script.seed && opts.sampling.top_k == 7 && opts.sampling.top_p == 0.75f &&
                      opts.sampling.temperature == 0.5f, "HTTP sampling params crossed requests");
            }
            auto turn = std::make_shared<Turn>(*this, name, tokenizer_.encode(script.text, false), std::move(opts));
            record("prepare:" + name);
            stats.prompt_tokens = static_cast<int>(input.size());
            return GenerationStep([this, turn, &stats, limit, script] {
                using P = GenerationProgress;
                if (turn->opts.cancel->load()) return P::done;
                const auto batched = std::exchange(turn->batch_token, {});
                if (!turn->admitted) {
                    if (script.needs_idle && active_ != 0) return P::waiting;
                    turn->admitted = true;
                    peak_ = std::max(peak_, ++active_);
                    record("start:" + turn->name);
                    if (!turn->opts.on_prefill(stats.prompt_tokens, 0)) return P::done;
                }
                if (script.gated && turn->pos > 0) {
                    {
                        const std::lock_guard lock(mutex_);
                        if (released_.contains(turn->name)) turn->open = true;
                    }
                    if (!turn->open) {
                        // A bounded mock engine step; keep the test responsive without spinning a core.
                        std::this_thread::sleep_for(1ms);
                        return P::more;
                    }
                }
                if (turn->pos >= turn->tokens.size() || stats.generated_tokens >= limit) return P::done;
                int32_t token = turn->tokens[turn->pos++];
                if (batched) {
                    check(*batched == token, "Fused row was consumed by the wrong turn or at the wrong position");
                    token = *batched;
                }
                if (const auto* json = turn->opts.json_constraint) {
                    std::vector<float> row(tokenizer_.vocab_size(), -std::numeric_limits<float>::infinity());
                    row[token] = 10.f;
                    if (turn->pos == 1) row[tokenizer_.encode("!", false).front()] = 100.f;
                    json->mask(row, turn->grammar, limit - stats.generated_tokens);
                    token = Sampler::sample(row.data(), tokenizer_.vocab_size(), {}, turn->opts.sampling, turn->rng);
                    check(json->accept(turn->grammar, token), "mock sampled invalid grammar token");
                    stats.json_complete = turn->grammar.complete();
                }
                ++stats.generated_tokens;
                if (!turn->opts.on_token(token) || turn->pos == turn->tokens.size() || stats.generated_tokens == limit) return P::done;
                return P::more;
            }, [turn, compatible = script.fusible]() -> GenerationBatchItem* {
                return compatible && turn->admitted && turn->pos && turn->pos < turn->tokens.size() ? turn.get() : nullptr;
            });
        };
        if (fused) backend_.decode_round = [this](std::span<GenerationBatchItem* const> items) {
            check(items.size() >= 2 && items.size() <= kMaxFusedDecodeRows, "Invalid fused row count");
            for (auto* item : items) {
                auto& row = *static_cast<Turn*>(item);
                check(!row.batch_token && row.pos > 0 && row.pos < row.tokens.size() && scripts_.at(row.name).fusible,
                      "An incompatible or twice-scheduled row reached fused decode");
                row.batch_token = row.tokens[row.pos];
                record("fuse:" + row.name);
            }
        };
        if (legacy) backend_.generate = [begin](const auto& input, int limit, auto& stats, const auto& opts) {
            auto step = begin(input, limit, stats, opts);
            while (step() != GenerationProgress::done) {}
            stats.cancelled = opts.cancel->load();
        };
        else backend_.begin = std::move(begin);
        auto ready = listening_.get_future();
        outcome_ = exit_.get_future();
        server_ = std::jthread([this](std::stop_token stop) {
            try {
                serve_backend_http(backend_, cfg_, tokenizer_, "mock", "127.0.0.1", 0, {}, {}, stop,
                                   [&](int port) { listening_.set_value(port); });
                exit_.set_value();
            } catch (...) { exit_.set_exception(std::current_exception()); }
        });
        if (ready.wait_for(3s) != std::future_status::ready) {
            if (outcome_.wait_for(0s) == std::future_status::ready) outcome_.get();
            throw std::runtime_error("Server did not start");
        }
        port_ = ready.get();
    }

    Socket send_request(std::string_view route, std::string body) const {
        Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<unsigned short>(port_));
        check(connect(client.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Cannot connect loopback");
        check(set_nonblocking(client.get()), "Cannot set client nonblocking");
        auto req = "POST " + std::string(route) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        check(send_all(client.get(), req, Clock::now() + 2s, {}), "Cannot send mock HTTP request");
        return client;
    }
    void release(std::string name) {
        const std::lock_guard lock(mutex_);
        released_.emplace(std::move(name), true);
    }
    void await(std::string_view event) {
        std::unique_lock lock(mutex_);
        check(ready_.wait_for(lock, 4s, [&] { return find(event) != events_.end(); }), "Missing event: " + std::string(event));
    }
    void absent(std::string_view event) {
        const std::lock_guard lock(mutex_);
        check(find(event) == events_.end(), "Unexpected event: " + std::string(event));
    }
    void precedes(std::string_view a, std::string_view b) {
        const std::lock_guard lock(mutex_);
        check(find(b) != events_.end() && find(a) < find(b), std::string(a) + " must precede " + std::string(b));
    }
    void finish(int expected_peak) {
        server_.request_stop();
        server_.join();
        outcome_.get();
        check(peak_ == expected_peak && active_ == 0, "Mock request/lease lifetime mismatch");
    }

private:
    struct Turn : GenerationBatchItem {
        Fixture& fixture;
        std::string name;
        std::vector<int32_t> tokens;
        GenerationOptions opts;
        std::mt19937_64 rng;
        JsonGrammarState grammar;
        size_t pos = 0;
        std::optional<int32_t> batch_token;
        bool admitted = false, open = false;
        Turn(Fixture& f, std::string n, std::vector<int32_t> ids, GenerationOptions options)
            : fixture(f), name(std::move(n)), tokens(std::move(ids)), opts(std::move(options)), rng(opts.sampling.seed),
              grammar(opts.json_constraint ? opts.json_constraint->initial_state() : JsonGrammarState{}) {}
        ~Turn() {
            if (admitted) --fixture.active_;
            fixture.record("retire:" + name);
        }
    };
    void record(std::string event) {
        const std::lock_guard lock(mutex_);
        events_.push_back(std::move(event));
        ready_.notify_all();
    }
    std::vector<std::string>::const_iterator find(std::string_view event) const {
        return std::find(events_.begin(), events_.end(), event);
    }
    std::map<std::string, Script> scripts_;
    BpeTokenizer tokenizer_;
    HybridModelConfig cfg_;
    ServeBackend backend_{};
    std::mutex mutex_;
    std::condition_variable ready_;
    std::vector<std::string> events_;
    std::map<std::string, bool> released_;
    int active_ = 0, peak_ = 0, port_ = 0;
    std::promise<int> listening_;
    std::promise<void> exit_;
    std::future<void> outcome_;
    std::jthread server_; // Joins before captured test state is destroyed, even on failure.
};

std::string read(Socket& socket, std::string_view until = {}) {
    char bytes[4096];
    std::string result;
    const auto deadline = Clock::now() + 4s;
    while (true) {
        const int n = receive(socket.get(), bytes, sizeof(bytes), deadline, {});
        check(n >= 0, "HTTP response timed out; received: " + result);
        if (n == 0) return result;
        result.append(bytes, n);
        if (!until.empty() && result.find(until) != std::string::npos) return result;
    }
}

constexpr auto text_route = "/v1/completions";
constexpr auto chat_route = "/v1/chat/completions";
std::string text_body(std::string_view name, bool stream) {
    return JsonValue(JsonObject{{"prompt", std::string(name)}, {"stream", stream}, {"max_tokens", 64}}).dump(0);
}

void test_interleaving() {
    Fixture fixture(2, {{"LONG-A", {"aaaa", true}}, {"LONG-B", {"bbbb", true}},
                        {"SHORT-C", {"cc", false, false, 0, false}},
                        {"LONG-D", {"dddd", true}}, {"SHORT-E", {"ee"}}}, false, true);
    Socket a = fixture.send_request(text_route, text_body("LONG-A", true));
    const auto first_a = read(a, "\"text\":\"a\"");
    check(first_a.starts_with("HTTP/1.1 200") && first_a.find("\"text\":\"a\"") != std::string::npos, "No text SSE token");
    auto b = fixture.send_request(chat_route, R"({"messages":[{"role":"user","content":"LONG-B"}],"stream":true,"max_tokens":10})");
    const auto first_b = read(b, "\"content\":\"b\"");
    check(first_b.starts_with("HTTP/1.1 200") && first_b.find("\"content\":\"b\"") != std::string::npos, "No chat SSE token while A was active");
    fixture.await("fuse:LONG-B");
    auto c = fixture.send_request(text_route, text_body("SHORT-C", false));
    check(socket_ready(c.get(), false, 75) == 0, "Full slots must queue C");
    fixture.release("LONG-B");
    check(read(b).find("data: [DONE]") != std::string::npos, "Missing chat SSE final event");
    check(read(c).find("\"text\":\"cc\"") != std::string::npos, "Short C blocked behind long A");
    fixture.precedes("retire:LONG-B", "start:SHORT-C");
    auto d = fixture.send_request(text_route, text_body("LONG-D", false));
    fixture.await("start:LONG-D");
    auto e = fixture.send_request(text_route, text_body("SHORT-E", false));
    check(socket_ready(e.get(), false, 75) == 0, "Full slots must queue E");
    close_socket(a.release());
    check(read(e).find("\"text\":\"ee\"") != std::string::npos, "Disconnect did not admit queued E");
    fixture.precedes("retire:LONG-A", "start:SHORT-E");
    fixture.release("LONG-D");
    check(read(d).find("\"text\":\"dddd\"") != std::string::npos, "Disconnect disturbed parallel D");
    fixture.finish(2);
}

void test_grammar_stop() {
    Fixture fixture(2, {{"JSON-A", {R"({"v":1})", true, false, 123}},
                        {"STOP-B", {"okENDleak", false, false, 456}}}, false, true);
    auto a = fixture.send_request(chat_route, R"({"messages":[{"role":"user","content":"JSON-A"}],"response_format":{"type":"json_object"},"max_tokens":32,"temperature":0.5,"top_k":7,"top_p":0.75,"seed":123})");
    fixture.await("start:JSON-A");
    auto b = fixture.send_request(text_route, R"({"prompt":"STOP-B","stop":"END","max_tokens":32,"temperature":0.5,"top_k":7,"top_p":0.75,"seed":456})");
    const auto terminated = read(b);
    fixture.await("fuse:STOP-B");
    check(terminated.starts_with("HTTP/1.1 200") && terminated.find("\"text\":\"ok\"") != std::string::npos &&
          terminated.find("\"finish_reason\":\"stop\"") != std::string::npos, "Split stop token leaked or did not stop");
    fixture.release("JSON-A");
    const auto json = read(a);
    check(json.starts_with("HTTP/1.1 200"), "JSON request failed: " + json);
    const auto body = JsonValue::parse(json.substr(json.find("\r\n\r\n") + 4));
    const auto& choice = body.as_object().at("choices").as_array().front().as_object();
    check(choice.at("finish_reason").as_string() == "stop" &&
          choice.at("message").as_object().at("content").as_string() == R"({"v":1})", "Wrong constrained JSON output");
    fixture.precedes("retire:STOP-B", "retire:JSON-A");
    fixture.finish(2);
}

void test_capacity_wait() {
    Fixture fixture(3, {{"HELD-A", {"aa", true}}, {"WAIT-B", {"bb", true, true}}, {"NEXT-C", {"cc"}}});
    auto a = fixture.send_request(text_route, text_body("HELD-A", false));
    fixture.await("start:HELD-A");
    auto b = fixture.send_request(text_route, text_body("WAIT-B", false));
    fixture.await("prepare:WAIT-B");
    auto c = fixture.send_request(text_route, text_body("NEXT-C", false));
    check(socket_ready(c.get(), false, 75) == 0, "Younger request bypassed FIFO capacity wait");
    close_socket(a.release()); // Non-streaming disconnect frees the capacity at the next boundary.
    check(read(c).find("\"text\":\"cc\"") != std::string::npos, "Waiting head did not resume safely");
    fixture.precedes("retire:HELD-A", "start:WAIT-B");
    fixture.precedes("start:WAIT-B", "start:NEXT-C");
    // Shutdown must destroy a suspended inference turn even with a live connection.
    fixture.finish(2);
}

void test_fused_row_cap() {
    std::map<std::string, Script> scripts;
    for (int i = 0; i <= kMaxFusedDecodeRows; ++i)
        scripts.emplace("CAP-" + std::to_string(i), Script("xyz", true));
    Fixture fixture(kMaxFusedDecodeRows + 1, std::move(scripts), false, true);
    std::vector<Socket> clients;
    for (int i = 0; i <= kMaxFusedDecodeRows; ++i) {
        const auto name = "CAP-" + std::to_string(i);
        clients.push_back(fixture.send_request(text_route, text_body(name, false)));
        fixture.await("start:" + name);
    }
    fixture.await("fuse:CAP-" + std::to_string(kMaxFusedDecodeRows - 1));
    const auto extra = "CAP-" + std::to_string(kMaxFusedDecodeRows);
    fixture.release(extra);
    check(read(clients.back()).find("\"text\":\"xyz\"") != std::string::npos, "Row beyond the fusion cap stalled");
    fixture.absent("fuse:" + extra);
    fixture.finish(kMaxFusedDecodeRows + 1);
}

void test_legacy() {
    Fixture fixture(1, {{"SERIAL-A", {"ok"}}}, true);
    auto a = fixture.send_request(text_route, text_body("SERIAL-A", false));
    check(read(a).find("\"text\":\"ok\"") != std::string::npos, "Single-slot legacy backend regressed");
    fixture.finish(1);
}

void test_thinking_and_prefix_anchor() {
    std::vector<std::string> vocab{"<pad>", "<bos>", "<|im_end|>", "<|im_start|>", "<think>", "</think>"};
    for (int b = 33; b <= 126; ++b) vocab.emplace_back(1, static_cast<char>(b));
    vocab.push_back("\xC4\xA0");
    vocab.push_back("\xC4\x8A");
    vocab.push_back("\xC4\x8A\xC4\x8A");
    const std::string tmpl = "{{ '<|im_start|><|im_end|>' }}{% if enable_thinking is true %}{{- '<think>\\n' }}{% endif %}";
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen35")},
        {"tokenizer.ggml.model", std::string("gpt2")},
        {"tokenizer.ggml.pre", std::string("qwen35")},
        {"tokenizer.ggml.tokens", vocab},
        {"tokenizer.ggml.bos_token_id", uint32_t{1}},
        {"tokenizer.ggml.eos_token_id", uint32_t{2}},
        {"tokenizer.chat_template", tmpl}
    };
    struct GgufFixture {
        std::string path = "test-serve-cb-qwen35.gguf";
        ~GgufFixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } gguf_fixture;
    std::string err;
    GgufFile gguf;
    BpeTokenizer qwen_tok;
    check(GgufFile::write_v3(gguf_fixture.path, meta, {}, &err) &&
          gguf.load(gguf_fixture.path, &err) && qwen_tok.load_from_gguf(gguf), "Thinking serve tokenizer fixture failed");
    const int32_t close_id = qwen_tok.token_id("</think>");
    check(close_id >= 0, "Missing </think> token ID");

    HybridModelConfig cfg;
    cfg.dense.max_seq_len = 512;
    cfg.vocab_size = qwen_tok.vocab_size();
    std::vector<GenerationOptions> captured;
    std::mutex mu;
    ServeBackend backend{};
    backend.backend_name = "mock";
    backend.max_context = cfg.dense.max_seq_len;
    backend.slots = 1;
    backend.health = [] { return JsonObject{{"kv_dtype", "mock"}}; };
    backend.generate = [&](const std::vector<int32_t>& prompt, int limit, GenerationStats& stats, const GenerationOptions& opts) {
        {
            const std::lock_guard lock(mu);
            captured.push_back(opts);
        }
        stats.prompt_tokens = static_cast<int>(prompt.size());
        check(opts.on_prefill(stats.prompt_tokens, std::min(12, stats.prompt_tokens)), "on_prefill failed");
        const auto think_tokens = qwen_tok.encode("step1step2", false);
        const auto answer_tokens = qwen_tok.encode("final", false);
        int em = 0;
        auto emit_seq = [&](const std::vector<int32_t>& ids) {
            for (int32_t id : ids) {
                if (em >= limit) return;
                ++em;
                ++stats.generated_tokens;
                if (!opts.on_token(id)) return;
            }
        };
        if (opts.open_thought && opts.thinking_budget > 0) {
            emit_seq(think_tokens);
            emit_seq({opts.think_close_id});
        }
        emit_seq(answer_tokens);
        ++stats.generated_tokens;
        (void)opts.on_token(qwen_tok.eos_id());
    };
    const int expected_think_tokens = static_cast<int>(qwen_tok.encode("step1step2", false).size());

    std::promise<int> listening;
    std::promise<void> exit_outcome;
    auto ready = listening.get_future();
    auto outcome = exit_outcome.get_future();
    std::jthread server([&](std::stop_token stop) {
        try {
            serve_backend_http(backend, cfg, qwen_tok, "mock", "127.0.0.1", 0, {}, {}, stop,
                               [&](int port) { listening.set_value(port); });
            exit_outcome.set_value();
        } catch (...) { exit_outcome.set_exception(std::current_exception()); }
    });
    check(ready.wait_for(3s) == std::future_status::ready, "Thinking mock server did not start");
    const int port = ready.get();

    auto post = [&](std::string_view route, const std::string& body) {
        Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<unsigned short>(port));
        check(connect(client.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Connect failed");
        check(set_nonblocking(client.get()), "Nonblocking failed");
        auto req = "POST " + std::string(route) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        check(send_all(client.get(), req, Clock::now() + 2s, {}), "Send failed");
        return read(client);
    };

    const auto chat_off = post(chat_route, R"({"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Q"}],"reasoning_effort":"none","max_tokens":32})");
    const auto chat_min = post(chat_route, R"({"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Q"}],"reasoning_effort":"minimal","max_tokens":32})");
    const auto chat_min_sse = post(chat_route, R"({"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Q"}],"reasoning_effort":"minimal","max_tokens":32,"stream":true,"stream_options":{"include_usage":true}})");
    const auto resp_low = post("/v1/responses", R"({"instructions":"Sys","input":"Q","reasoning":{"effort":"low"},"max_output_tokens":32})");
    const auto resp_low_sse = post("/v1/responses", R"({"instructions":"Sys","input":"Q","reasoning":{"effort":"low"},"max_output_tokens":32,"stream":true})");
    const auto msg_budget = post("/v1/messages", R"({"system":"Sys","messages":[{"role":"user","content":"Q"}],"thinking":{"type":"enabled","budget_tokens":333},"max_tokens":32})");

    server.request_stop();
    server.join();
    outcome.get();

    check(captured.size() == 6, "Expected 6 HTTP requests");
    check(!captured[0].open_thought && captured[0].thinking_budget == 0 && captured[0].prefix_anchor_tokens > 0 &&
          captured[0].think_close_id == close_id, "Chat reasoning_effort=none options mismatch");
    check(captured[1].open_thought && captured[1].thinking_budget == 256 && captured[1].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
          "Chat reasoning_effort=minimal options mismatch");
    check(captured[3].open_thought && captured[3].thinking_budget == 1024 && captured[3].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
          "Responses reasoning.effort=low options mismatch");
    check(captured[5].open_thought && captured[5].thinking_budget == 333 && captured[5].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
          "Messages thinking budget options mismatch");

    auto parse_http_json = [&](const std::string& raw) {
        check(raw.starts_with("HTTP/1.1 200"), "Expected HTTP 200: " + raw);
        return JsonValue::parse(raw.substr(raw.find("\r\n\r\n") + 4)).as_object();
    };
    const auto off_body = parse_http_json(chat_off);
    const auto& off_msg = off_body.at("choices").as_array()[0].as_object().at("message").as_object();
    const auto& off_usage = off_body.at("usage").as_object();
    check(!off_msg.contains("reasoning_content") && off_msg.at("content").as_string() == "final" &&
          off_usage.at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 12 &&
          off_usage.at("completion_tokens_details").as_object().at("reasoning_tokens").as_int() == 0,
          "Chat reasoning_effort=none must leave reasoning_content empty, report cached_tokens=12 and reasoning_tokens=0");

    const auto min_body = parse_http_json(chat_min);
    const auto& min_choice = min_body.at("choices").as_array()[0].as_object();
    const auto& min_msg = min_choice.at("message").as_object();
    const auto& min_usage = min_body.at("usage").as_object();
    check(min_choice.at("finish_reason").as_string() == "stop" &&
          min_msg.at("reasoning_content").as_string() == "step1step2" &&
          min_msg.at("content").as_string() == "final" &&
          min_usage.at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 12 &&
          min_usage.at("completion_tokens_details").as_object().at("reasoning_tokens").as_int() == expected_think_tokens,
          "Chat thinking budget must close reasoning_content and report real cached_tokens + reasoning_tokens");

    // Verify Chat SSE final usage frame contains real cached_tokens and reasoning_tokens.
    std::vector<JsonObject> chat_sse_frames;
    for (size_t pos = chat_min_sse.find("data: "); pos != std::string::npos; pos = chat_min_sse.find("data: ", pos + 6)) {
        const auto end = chat_min_sse.find('\n', pos);
        const auto payload = chat_min_sse.substr(pos + 6, end == std::string::npos ? std::string::npos : end - pos - 6);
        if (payload == "[DONE]" || payload == "[DONE]\r") break;
        chat_sse_frames.push_back(JsonValue::parse(payload).as_object());
    }
    check(!chat_sse_frames.empty() && chat_sse_frames.back().contains("usage") &&
          !chat_sse_frames.back().at("usage").is_null(), "Expected terminal Chat SSE usage chunk");
    const auto& sse_chat_usage = chat_sse_frames.back().at("usage").as_object();
    check(sse_chat_usage.at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 12 &&
          sse_chat_usage.at("completion_tokens_details").as_object().at("reasoning_tokens").as_int() == expected_think_tokens,
          "Chat SSE terminal usage must report real cached_tokens and reasoning_tokens");

    const auto resp_obj = parse_http_json(resp_low);
    const auto& resp_usage = resp_obj.at("usage").as_object();
    check(resp_obj.at("status").as_string() == "completed" &&
          resp_usage.at("input_tokens_details").as_object().at("cached_tokens").as_int() == 12 &&
          resp_usage.at("output_tokens_details").as_object().at("reasoning_tokens").as_int() == expected_think_tokens,
          "Responses HTTP usage must report cached_tokens and real reasoning_tokens");
    check(resp_low_sse.find("response.completed") != std::string::npos &&
          resp_low_sse.find("\"reasoning_tokens\":" + std::to_string(expected_think_tokens)) != std::string::npos &&
          resp_low_sse.find("\"cached_tokens\":12") != std::string::npos,
          "Responses SSE terminal usage must report cached_tokens and real reasoning_tokens");

    const auto msg_obj = parse_http_json(msg_budget);
    const auto& msg_usage = msg_obj.at("usage").as_object();
    check(msg_obj.at("stop_reason").as_string() == "end_turn" &&
          msg_usage.at("cache_read_input_tokens").as_int() == 12 &&
          msg_usage.at("input_tokens").as_int() > 0,
          "Messages HTTP usage must report cache_read_input_tokens");
}

void test_idle_lifecycle() {
    BpeTokenizer tok;
    tok.init_byte_fallback();
    HybridModelConfig cfg;
    cfg.dense.max_seq_len = 256;
    cfg.vocab_size = tok.vocab_size();

    ServeLifecycleState state = ServeLifecycleState::Unloaded;
    int load_count = 0, wake_count = 0, sleep_count = 0, unload_count = 0;

    ServeBackend backend{};
    backend.backend_name = "mock";
    backend.max_context = cfg.dense.max_seq_len;
    backend.slots = 1;
    backend.lifecycle_state = [&] { return state; };
    backend.ensure_loaded = [&]() -> bool {
        if (state == ServeLifecycleState::Ready) return false;
        if (state == ServeLifecycleState::Unloaded) ++load_count;
        else ++wake_count;
        state = ServeLifecycleState::Ready;
        return true;
    };
    backend.sleep_idle = [&]() -> bool {
        if (state != ServeLifecycleState::Ready) return false;
        state = ServeLifecycleState::Sleeping;
        ++sleep_count;
        return true;
    };
    backend.unload_idle = [&]() -> bool {
        if (state == ServeLifecycleState::Unloaded) return false;
        state = ServeLifecycleState::Unloaded;
        ++unload_count;
        return true;
    };
    backend.health = [&] {
        return JsonObject{{"loaded", state != ServeLifecycleState::Unloaded},
                          {"sleeping", state == ServeLifecycleState::Sleeping},
                          {"kv_dtype", "mock"}};
    };
    backend.generate = [&](const std::vector<int32_t>& input, int limit, GenerationStats& stats,
                           const GenerationOptions& opts) {
        check(state == ServeLifecycleState::Ready, "Backend generate called while not Ready");
        stats.prompt_tokens = static_cast<int>(input.size());
        if (opts.on_prefill && !opts.on_prefill(stats.prompt_tokens, 0)) return;
        const auto tokens = tok.encode("ok", false);
        for (int32_t id : tokens) {
            if (stats.generated_tokens >= limit) break;
            ++stats.generated_tokens;
            if (!opts.on_token(id)) break;
        }
    };

    std::promise<int> listening;
    std::promise<void> exit_outcome;
    auto ready = listening.get_future();
    auto outcome = exit_outcome.get_future();
    std::jthread server([&](std::stop_token stop) {
        try {
            serve_backend_http(backend, cfg, tok, "mock-lazy", "127.0.0.1", 0, {}, {}, stop,
                               [&](int port) { listening.set_value(port); }, ServeIdlePolicy{0.08, 0.25});
            exit_outcome.set_value();
        } catch (...) { exit_outcome.set_exception(std::current_exception()); }
    });
    check(ready.wait_for(3s) == std::future_status::ready, "Lifecycle mock server did not start");
    const int port = ready.get();

    auto http_call = [&](std::string_view method, std::string_view route, const std::string& body) {
        Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<unsigned short>(port));
        check(connect(client.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Connect failed");
        check(set_nonblocking(client.get()), "Nonblocking failed");
        std::string req = std::string(method) + " " + std::string(route) + " HTTP/1.1\r\nHost: localhost\r\n";
        if (!body.empty()) req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
        req += "\r\n" + body;
        check(send_all(client.get(), req, Clock::now() + 2s, {}), "Send failed");
        return read(client);
    };
    auto get_health = [&] {
        const auto raw = http_call("GET", "/health", "");
        check(raw.starts_with("HTTP/1.1 200"), "Expected /health 200: " + raw);
        return JsonValue::parse(raw.substr(raw.find("\r\n\r\n") + 4)).as_object();
    };
    auto wait_lifecycle = [&](std::string_view target) {
        const auto deadline = Clock::now() + 3s;
        while (Clock::now() < deadline) {
            auto h = get_health();
            if (h.at("lifecycle").as_string() == target) return h;
            std::this_thread::sleep_for(15ms);
        }
        throw std::runtime_error("Timed out waiting for lifecycle=" + std::string(target));
    };

    auto get_bool = [](const JsonValue& v) {
        check(v.is_bool(), "Expected boolean JSON field");
        return std::get<bool>(v.val);
    };

    // 1. Lazy startup must report unloaded without touching weights.
    const auto h0 = get_health();
    check(h0.at("lifecycle").as_string() == "unloaded" && !get_bool(h0.at("loaded")) && load_count == 0,
          "Lazy startup must start unloaded");

    // 2. First request loads weights on demand and returns 200 OK.
    const auto r1 = http_call("POST", text_route, text_body("hi", false));
    check(r1.starts_with("HTTP/1.1 200") && load_count == 1 && wake_count == 0,
          "First request must lazy-load model");

    // 3. After idle sleep window, server enters sleeping without unloading.
    const auto h_sleep = wait_lifecycle("sleeping");
    check(get_bool(h_sleep.at("loaded")) && get_bool(h_sleep.at("sleeping")) &&
          sleep_count == 1 && unload_count == 0, "Idle timer must transition to sleeping");

    // 4. Request while sleeping wakes cleanly without full reload.
    const auto r2 = http_call("POST", text_route, text_body("hi", false));
    check(r2.starts_with("HTTP/1.1 200") && wake_count == 1 && load_count == 1,
          "Wake from sleeping must not reload from scratch");

    // 5. After idle unload window, server unloads completely.
    const auto h_unload = wait_lifecycle("unloaded");
    check(!get_bool(h_unload.at("loaded")) && unload_count == 1,
          "Idle unload timer must transition from sleeping to unloaded");

    // 6. Request while unloaded reloads on demand.
    const auto r3 = http_call("POST", text_route, text_body("hi", false));
    check(r3.starts_with("HTTP/1.1 200") && load_count == 2,
          "Request after idle unload must reload transparently");

    server.request_stop();
    server.join();
    outcome.get();
}
} // namespace

int main() {
    try {
        [[maybe_unused]] SocketRuntime sockets;
        test_interleaving();
        test_grammar_stop();
        test_capacity_wait();
        test_fused_row_cap();
        test_legacy();
        test_thinking_and_prefix_anchor();
        test_idle_lifecycle();
        std::cout << "[PASS] CPU HTTP continuous batching & idle lifecycle: fused row routing, fallback, SSE, disconnect, capacity, grammar/stop, legacy, lazy/sleep/unload\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
