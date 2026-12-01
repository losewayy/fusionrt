#include "http_transport.h"
#include "http_server.h"

#include <array>
#include <future>
#include <iostream>
#include <limits>
#include <map>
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
} // namespace

int main() {
    try {
        [[maybe_unused]] SocketRuntime sockets;
        test_interleaving();
        test_grammar_stop();
        test_capacity_wait();
        test_fused_row_cap();
        test_legacy();
        std::cout << "[PASS] CPU HTTP continuous batching: fused row routing, fallback, SSE, disconnect, capacity, grammar/stop, legacy\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
