#include "http_transport.h"
#include "http_server.h"
#include "inference_queue.h"
#include "stall_watchdog.h"
#include "telemetry.h"

#include <array>
#include <filesystem>
#include <functional>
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
    Fixture(int slots, std::map<std::string, Script> scripts, bool legacy = false, bool fused = false,
            std::function<void(ServeBackend&)> configure = {}, ServeIdlePolicy idle = {})
        : scripts_(std::move(scripts)) {
        tokenizer_.init_byte_fallback();
        cfg_.dense.max_seq_len = 1024; // Byte tokenizer includes the full tool template.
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
                if (fault_injected_) record("step-after-fault");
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
                if (turn->pos == 1 && turn->name == "GPU-FAULT") {
                    fault_injected_ = true;
                    throw std::runtime_error("CUDA error: an illegal memory access was encountered");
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
            if (fault_injected_) record("fuse-after-fault");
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
        if (configure) configure(backend_);
        auto ready = listening_.get_future();
        outcome_ = exit_.get_future();
        server_ = std::jthread([this, idle](std::stop_token stop) {
            try {
                serve_backend_http(backend_, cfg_, tokenizer_, "mock", "127.0.0.1", 0, {}, {}, stop,
                                   [&](int port) { listening_.set_value(port); }, idle);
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
        const std::string_view method = body.empty() ? "GET " : "POST ";
        auto req = std::string(method) + std::string(route) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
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
    bool fault_injected_ = false;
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

void test_telemetry() {
    Telemetry counters;
    auto turn = counters.enqueue();
    turn->prepare();
    turn->prefill(150);
    turn->progress(100, 10, 15);
    auto frame = counters.snapshot();
    const auto& partial = frame.at("active").as_array().front().as_object();
    check(partial.at("prefilled_tokens").as_int() == 10 &&
          partial.at("prefill_progress").as_double() == 0.5 &&
          std::get<bool>(partial.at("prefill_partial").val), "Partial sweep inflated completed rows or counted cached tokens");
    turn->prefilled(150, 100, 12);
    GenerationStats stats;
    turn->token(stats);
    stats.spec_proposed = 7;
    stats.spec_accepted = 1;
    stats.speculative_active = true;
    stats.used_cuda_graph = true;
    turn->token(stats, 9);
    frame = counters.snapshot();
    const auto& decoding = frame.at("active").as_array().front().as_object();
    check(decoding.at("generated_tokens").as_int() == 2 && decoding.at("spec_proposed").as_int() == 7 &&
          decoding.at("spec_accepted").as_int() == 1 && std::get<bool>(decoding.at("cuda_graph").val) &&
          decoding.at("gpu_resident_experts").as_int() == 9,
          "Live telemetry counted unverified tokens, dropped acceleration state, or kept stale expert residency");
    JsonObject draft_info;
    append_draft_window(draft_info, stats);
    check(draft_info.empty(), "Do not report a draft window for other speculation modes");
    stats.draft_window_tokens = 0;
    stats.draft_window_expected_tokens = 120;
    append_draft_window(draft_info, stats);
    check(draft_info.at("draft_window_tokens").as_int() == 0, "An empty window differs from no draft");
    stats.draft_window_tokens = 50;
    stats.prompt_tokens = 150;
    stats.prefix_reuse = {100, 100};
    stats.prefilled_tokens = 50;
    stats.generated_tokens = 2;
    stats.decode_ms = 10;
    stats.decode_tok_per_s = 100;
    stats.fused_decode_steps = 1;
    stats.prefill_ms = 20;
    stats.prefill_tok_per_s = 2500;
    turn->result(stats, 1);
    turn->finish("completed");
    frame = counters.snapshot();
    const auto& ended = frame.at("recent").as_array().front().as_object();
    check(frame.at("active").as_array().empty() && ended.at("prefill_tok_s").as_double() == 2500 &&
          ended.at("decode_tok_s").as_double() == 100 && ended.at("gpu_resident_experts").as_int() == 9 &&
          !ended.contains("prefill_partial"), "Final telemetry must use measured backend timings");
    check(ended.at("prefix_common_tokens").as_int() == 100 &&
          ended.at("prefix_restore_gap_tokens").as_int() == 0, "A full restore must report a measured zero gap");
    check(ended.at("fused_decode_steps").as_int() == 1, "History must report the actual number of fused steps");
    check(ended.at("draft_window_tokens").as_int() == 50 &&
          ended.at("draft_window_expected_tokens").as_int() == 120,
          "Draft coverage must remain independent of the target prefix hit");
    auto interrupted = counters.enqueue();
    interrupted->prefilled(80, 60, 12);
    interrupted->finish("cancelled");
    auto miss = counters.enqueue();
    miss->prefilled(50, 0, 12);
    miss->finish("completed");
    miss->finish("completed");
    for (int i = 0; i < 55; ++i) counters.enqueue().reset();
    const auto totals = counters.snapshot().at("totals").as_object();
    check(totals.at("completed").as_int() == 2 && totals.at("finished").as_int() == 58 &&
          totals.at("generated").as_int() == 2 && totals.at("decode").as_double() == 100 &&
          totals.at("prefill").as_double() == 2500, "Startup totals must survive history eviction");
    check(totals.at("prompt").as_int() == 200 && totals.at("cached").as_int() == 100,
          "Cache totals must survive eviction and count each successful request once");
    frame = counters.snapshot();
    check(frame.at("active").as_array().empty() && frame.at("recent").as_array().size() == 50 &&
          frame.at("recent").as_array().front().as_object().at("phase").as_string() == "cancelled",
          "Telemetry retained unbounded history or a discarded queue item");

    Fixture fixture(1, {{"private-test-content", {"xyz", true}}});
    auto feed = fixture.send_request("/v1/telemetry/stream", {});
    const auto initial = read(feed, "\"recent\":[]");
    check(initial.find("text/event-stream") != std::string::npos, "Telemetry stream did not open");
    auto a = fixture.send_request(text_route, text_body("private-test-content", false));
    const auto live = read(feed, "\"generated_tokens\":1");
    check(live.find("private-test-content") == std::string::npos && live.find("\"phase\":\"decode\"") != std::string::npos,
          "Telemetry must update before a nonstreaming request finishes, without prompt data");
    auto snap = fixture.send_request("/v1/telemetry", {});
    const auto current = read(snap);
    check(current.find("\"generated_tokens\":1") != std::string::npos && current.find("\"recent\":[]") != std::string::npos,
          "Snapshot blocked on active generation");
    // Keep the only slot occupied. Neither a new admission nor a free slot should
    // be needed to retire a queued request after its client goes away.
    auto pending = fixture.send_request(text_route, text_body("abandoned", false));
    check(read(feed, "\"phase\":\"queued\"").find("\"phase\":\"queued\"") != std::string::npos,
          "Second request did not enter the queue");
    close_socket(pending.release());
    check(read(feed, "\"phase\":\"cancelled\"").find("\"phase\":\"cancelled\"") != std::string::npos,
          "Disconnected request stayed queued behind a busy slot");
    fixture.release("private-test-content");
    check(read(a).find("\"text\":\"xyz\"") != std::string::npos, "Observer disturbed output");
    const auto done = read(feed, "\"phase\":\"completed\"");
    check(done.find("\"generated_tokens\":3") != std::string::npos && done.find("xyz") == std::string::npos,
          "Missing telemetry completion or leaked response");
    auto bad = fixture.send_request(text_route, "{}");
    check(read(bad).starts_with("HTTP/1.1 400"), "Expected rejected prompt");
    const auto failed = read(feed, "\"phase\":\"failed\"");
    check(failed.find("\"phase\":\"failed\"") != std::string::npos &&
          failed.find("\"failure_phase\":\"preparing\"") != std::string::npos &&
          failed.find("\"error_category\":\"invalid_request\"") != std::string::npos,
          "Rejected prompts must retain the failure stage and category");
    fixture.finish(1); // Shutdown must interrupt the still-connected SSE client.
}

void test_stream_device_fault() {
    for (const auto route : {text_route, chat_route}) {
        Fixture fixture(1, {{"GPU-FAULT", {"xy", true}}, {"pending", {"ok"}}});
        auto ordinary = fixture.send_request(route, route == text_route ? text_body("unknown", true) :
            R"({"messages":[{"role":"user","content":"unknown"}],"stream":true,"max_tokens":16})");
        check(read(ordinary).find("Unknown fixture prompt") != std::string::npos, "Missing recoverable stream error");
        auto fault = fixture.send_request(route, route == text_route ? text_body("GPU-FAULT", true) :
            R"({"messages":[{"role":"user","content":"GPU-FAULT"}],"stream":true,"max_tokens":16})");
        fixture.await("start:GPU-FAULT");
        auto feed = fixture.send_request("/v1/telemetry/stream", {});
        read(feed, "\"generated_tokens\":1");
        auto queued = fixture.send_request(text_route, text_body("pending", false));
        check(read(feed, "\"phase\":\"queued\"").find("\"phase\":\"queued\"") != std::string::npos,
              "Request did not queue before GPU fault");
        fixture.release("GPU-FAULT");
        const auto stream = read(fault);
        check(stream.find("illegal memory access") != std::string::npos && stream.rfind("HTTP/1.1") == 0,
              "Stream must report the device failure without a second HTTP response");
        auto health = fixture.send_request("/health", {});
        const auto snapshot = read(health);
        check(snapshot.starts_with("HTTP/1.1 503") &&
              snapshot.find("\"lifecycle\":\"fatal_gpu_error\"") != std::string::npos &&
              snapshot.find("\"service_ready\":false") != std::string::npos, "Stream device fault left service ready");
        auto next = fixture.send_request(text_route, text_body("pending", false));
        check(read(queued).starts_with("HTTP/1.1 503") && read(next).starts_with("HTTP/1.1 503"),
              "Fatal device failure must reject queued and new requests");
        const auto failures = read(feed, "\"error_category\":\"device_fault\"");
        check(failures.find("\"failure_phase\":\"decode\"") != std::string::npos &&
              failures.find("\"error_category\":\"device_fault\"") != std::string::npos &&
              failures.find("illegal memory access") == std::string::npos,
              "Decode fault telemetry must identify the stage without leaking the exception");
        fixture.absent("prepare:pending");
        fixture.finish(1);
    }
}

void test_idle_device_fault() {
    std::atomic_int attempts{0};
    Fixture fixture(1, {{"pending", {"ok"}}}, false, false, [&](ServeBackend& backend) {
        backend.sleep_idle = [&]() -> bool {
            ++attempts;
            throw std::runtime_error("CUDA error: an illegal memory access was encountered");
        };
    }, ServeIdlePolicy{0.01, 0});
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!attempts && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
    check(attempts > 0, "Idle action did not run");
    auto next = fixture.send_request(text_route, text_body("pending", false));
    check(read(next).starts_with("HTTP/1.1 503"), "Idle fault did not stop admission");
    auto health = fixture.send_request("/health", {});
    check(read(health).find("fatal_gpu_error") != std::string::npos, "Idle fault was not latched");
    fixture.absent("prepare:pending");
    fixture.finish(0);
}

void test_fused_device_fault() {
    Fixture fixture(2, {{"ONE", {"ab", true}}, {"TWO", {"cd"}}}, false, true, [](ServeBackend& backend) {
        backend.decode_round = [](auto rows) {
            // No step needs to consume this row for the worker to detect a fatal error.
            rows.back()->fused_error = std::make_exception_ptr(
                std::runtime_error("CUDA error: an illegal memory access was encountered"));
        };
    });
    auto peer = fixture.send_request(text_route, text_body("ONE", false));
    fixture.await("start:ONE");
    auto failed = fixture.send_request(text_route, text_body("TWO", false));
    const auto body = read(failed);
    fixture.release("ONE");
    check(read(peer).starts_with("HTTP/1.1 503"), "Peer advanced after fused device fault");
    check(body.find("illegal memory access") != std::string::npos, "Missing fused error detail");
    fixture.finish(2);
}

void test_recoverable_fused_error() {
    Fixture fixture(2, {{"ONE", {"ab", true}}, {"TWO", {"cd"}}, {"NEXT", {"ok"}}},
                    false, true, [](ServeBackend& backend) {
        backend.decode_round = [](auto) { throw std::runtime_error("Mock batch failure"); };
    });
    auto a = fixture.send_request(text_route, text_body("ONE", false));
    fixture.await("start:ONE");
    auto b = fixture.send_request(text_route, text_body("TWO", false));
    check(read(a).find("Mock batch failure") != std::string::npos &&
          read(b).find("Mock batch failure") != std::string::npos, "Lost batch failure");
    auto next = fixture.send_request(text_route, text_body("NEXT", false));
    check(read(next).starts_with("HTTP/1.1 200"), "Recoverable error poisoned the worker");
    fixture.finish(2);
}

void test_active_device_fault() {
    Fixture fixture(3, {{"PEER-JSON", {"abc", true}}, {"PEER-SSE", {"xyz", true}},
                        {"GPU-FAULT", {"xy", true}}}, false, true);
    auto json = fixture.send_request(text_route, text_body("PEER-JSON", false));
    fixture.await("start:PEER-JSON");
    auto stream = fixture.send_request("/v1/responses",
        R"({"input":"PEER-SSE","stream":true,"max_output_tokens":16})");
    fixture.await("fuse:PEER-SSE");
    auto fault = fixture.send_request(text_route, text_body("GPU-FAULT", false));
    fixture.await("start:GPU-FAULT");
    fixture.release("GPU-FAULT");
    check(read(fault).find("illegal memory access") != std::string::npos, "Missing originating fault");
    fixture.release("PEER-JSON");
    fixture.release("PEER-SSE");
    const auto body = read(json);
    const auto events = read(stream);
    check(body.starts_with("HTTP/1.1 503"), "Active peer continued after fatal GPU fault: " + body);
    check(events.starts_with("HTTP/1.1 200") && events.rfind("HTTP/1.1") == 0 &&
          events.find("event: error") != std::string::npos && events.find("restart required") != std::string::npos &&
          events.find("response.completed") == std::string::npos, "Active stream reported success: " + events);
    fixture.absent("fuse-after-fault");
    fixture.absent("step-after-fault");
    fixture.await("retire:PEER-SSE");
    fixture.await("retire:PEER-JSON");
    fixture.finish(3);
}

void test_single_tool_request() {
    const std::string first = R"(<tool_call>{"name":"alpha","arguments":{}}</tool_call>)";
    Fixture fixture(1, {{"TWO-CALLS", {first + R"(<tool_call>{"name":"beta","arguments":{}}</tool_call>)"}}});
    const auto post = [&](std::string_view route, std::string body) {
        auto sock = fixture.send_request(route, std::move(body));
        return read(sock);
    };
    const std::string chat = R"({"messages":[{"role":"user","content":"TWO-CALLS"}],"max_tokens":128,)"
                             R"("tools":[{"type":"function","function":{"name":"alpha"}},{"type":"function","function":{"name":"beta"}}])";
    const auto both = post(chat_route, chat + "}");
    check(both.find(R"("name":"alpha")") != std::string::npos && both.find(R"("name":"beta")") != std::string::npos,
          "Default parallel tool calls missing: " + both);
    const auto one = post(chat_route, chat + R"(,"parallel_tool_calls":false})");
    check(one.find(R"("name":"alpha")") != std::string::npos && one.find(R"("name":"beta")") == std::string::npos &&
          one.find(R"("finish_reason":"tool_calls")") != std::string::npos,
          "Chat must stop on the first call: " + one);
    const auto json = JsonValue::parse(one.substr(one.find("\r\n\r\n") + 4));
    check(json.as_object().at("usage").as_object().at("completion_tokens").as_int() == static_cast<int64_t>(first.size()),
          "Stop the backend at the first closing tag");
    check(post(chat_route, chat + R"(,"parallel_tool_calls":"false"})").starts_with("HTTP/1.1 400"),
          "A string is not a parallel tool flag");
    const auto responses = post("/v1/responses",
        R"({"input":"TWO-CALLS","max_output_tokens":128,"parallel_tool_calls":false,"stream":true,)"
        R"("tools":[{"type":"function","name":"alpha"},{"type":"function","name":"beta"}]})");
    check(responses.find("response.completed") != std::string::npos && responses.find(R"("name":"alpha")") != std::string::npos &&
          responses.find(R"("name":"beta")") == std::string::npos, "Responses SSE leaked a second call: " + responses);
    const auto messages = post("/v1/messages",
        R"({"messages":[{"role":"user","content":"TWO-CALLS"}],"max_tokens":128,"stream":true,)"
        R"("tool_choice":{"type":"auto","disable_parallel_tool_use":true},"tools":[{"name":"alpha"},{"name":"beta"}]})");
    check(messages.find("message_stop") != std::string::npos && messages.find(R"("name":"alpha")") != std::string::npos &&
          messages.find(R"("name":"beta")") == std::string::npos, "Messages SSE leaked a second call: " + messages);
    fixture.finish(1);
}

void test_required_tool_stop() {
    Fixture fixture(1, {{"TOOL-STOP", {R"({"id":1}}</tool_call>END)"}}});
    const auto post = [&](std::string_view route, std::string body) {
        auto sock = fixture.send_request(route, std::move(body));
        return read(sock);
    };
    const std::string chat = R"({"messages":[{"role":"user","content":"TOOL-STOP"}],)"
                             R"("tools":[{"type":"function","function":{"name":"alpha"}}],)"
                             R"("tool_choice":{"type":"function","function":{"name":"alpha"}},)";
    const auto missing = post(chat_route, chat + R"("max_tokens":64,"stop":"id"})");
    check(missing.starts_with("HTTP/1.1 500") && missing.find("without producing the requested tool call") != std::string::npos,
          "Stop inside mandatory arguments reported success: " + missing);
    const auto complete = post(chat_route, chat + R"("max_tokens":64,"stop":"END"})");
    check(complete.find(R"("finish_reason":"tool_calls")") != std::string::npos, "Lost completed call: " + complete);
    const auto short_call = post(chat_route, chat + R"("max_tokens":2})");
    check(short_call.find(R"("finish_reason":"length")") != std::string::npos, "Lost token limit: " + short_call);
    const auto stream = post("/v1/messages",
        R"({"messages":[{"role":"user","content":"TOOL-STOP"}],"max_tokens":64,"stream":true,)"
        R"("tool_choice":{"type":"any"},"tools":[{"name":"alpha"}],"stop_sequences":["id"]})");
    check(stream.find("without producing the requested tool call") != std::string::npos &&
          stream.find("message_stop") == std::string::npos, "Mandatory tool SSE reported success: " + stream);
    const auto responses = post("/v1/responses",
        R"({"input":"TOOL-STOP","max_output_tokens":64,"stream":true,"tool_choice":"required",)"
        R"("tools":[{"type":"function","name":"alpha"}],"stop":"id"})");
    check(responses.find("without producing the requested tool call") != std::string::npos &&
          responses.find("response.completed") == std::string::npos, "Mandatory Responses call reported success: " + responses);
    const auto optional = post("/v1/messages",
        R"({"messages":[{"role":"user","content":"TOOL-STOP"}],"max_tokens":64,)"
        R"("tools":[{"name":"alpha"}],"stop_sequences":["id"]})");
    check(optional.find(R"("stop_reason":"stop_sequence")") != std::string::npos,
          "Optional tools must preserve stop sequences: " + optional);
    fixture.finish(1);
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
    auto health = fixture.send_request("/health", {});
    check(read(health).starts_with("HTTP/1.1 200"), "Health must respond while both generation slots are held");
    auto c = fixture.send_request(text_route, text_body("SHORT-C", false));
    fixture.release("LONG-B");
    check(read(b).find("data: [DONE]") != std::string::npos, "Missing chat SSE final event");
    check(read(c).find("\"text\":\"cc\"") != std::string::npos, "Short C blocked behind long A");
    fixture.precedes("retire:LONG-B", "start:SHORT-C");
    auto d = fixture.send_request(text_route, text_body("LONG-D", false));
    fixture.await("start:LONG-D");
    auto e = fixture.send_request(text_route, text_body("SHORT-E", false));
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

void test_disconnect_during_preparation() {
    enum class Stage { text_load, image_load, vision };
    for (const auto stage : {Stage::text_load, Stage::image_load, Stage::vision}) {
        std::promise<void> entered, resume;
        auto release = resume.get_future();
        const auto pause = [&] {
            entered.set_value();
            check(release.wait_for(6s) == std::future_status::ready, "Preparation barrier timed out");
        };
        int loads = 0, encodes = 0;
        BpeTokenizer tok;
        tok.init_byte_fallback();
        Fixture fixture(1, {{"ABANDON", {"no"}}, {"RETRY", {"ok"}}}, false, false, [&](ServeBackend& backend) {
            backend.ensure_loaded = [&] {
                if (++loads == 1 && stage != Stage::vision) pause();
                return loads == 1;
            };
            backend.encode_vision = [&](auto&&...) {
                ++encodes;
                if (stage == Stage::vision) pause();
                ServePrompt prompt;
                prompt.tokens = tok.encode("ABANDON", false);
                return prompt;
            };
        });
        auto client = stage == Stage::text_load ? fixture.send_request(text_route, text_body("ABANDON", false)) :
            fixture.send_request("/v1/messages",
                R"({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64",)"
                R"("media_type":"image/x-portable-pixmap","data":"UDYKMSAxCjI1NQoAAAA="}},{"type":"text","text":"ABANDON"}]}]})");
        check(entered.get_future().wait_for(3s) == std::future_status::ready, "Preparation never started");
        // Wait for the HTTP worker to observe EOF and cancel the pipe before resuming inference.
#ifdef _WIN32
        shutdown(client.get(), SD_SEND);
#else
        shutdown(client.get(), SHUT_WR);
#endif
        check(read(client).empty(), "Disconnected request received a response");
        resume.set_value();
        auto retry = fixture.send_request(text_route, text_body("RETRY", false));
        check(read(retry).find(R"("text":"ok")") != std::string::npos, "Retry failed after disconnect");
        fixture.finish(1);
        check(encodes == (stage == Stage::vision ? 1 : 0), "Cancelled load still launched vision encoding");
        fixture.absent("prepare:ABANDON");
    }
}

void test_capacity_wait() {
    Fixture fixture(3, {{"HELD-A", {"aa", true}}, {"WAIT-B", {"bb", true, true}}, {"NEXT-C", {"cc"}}});
    auto a = fixture.send_request(text_route, text_body("HELD-A", false));
    fixture.await("start:HELD-A");
    auto b = fixture.send_request(text_route, text_body("WAIT-B", false));
    fixture.await("prepare:WAIT-B");
    auto c = fixture.send_request(text_route, text_body("NEXT-C", false));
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
    backend.request_warmup = [] { return JsonObject{{"pinned_l2_slots", 17}}; };
    backend.health = [] { return JsonObject{{"kv_dtype", "mock"}}; };
    backend.generate = [&](const std::vector<int32_t>& prompt, int limit, GenerationStats& stats, const GenerationOptions& opts) {
        {
            const std::lock_guard lock(mu);
            captured.push_back(opts);
        }
        stats.prompt_tokens = static_cast<int>(prompt.size());
        if (captured.size() == 5) stats.prefix_reuse = {15, 12};
        if (opts.internal_continuation) stats.prefix_reuse = {12, 12};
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
        if (captured.size() == 5 || captured.size() == 6) {
            stats.decode_ms = captured.size() == 5 ? 20 : 30;
            stats.total_expert_routes = 10;
            stats.vram_hit_routes = 10;
            stats.spec_proposed = captured.size() == 5 ? 0 : 3;
            stats.spec_accepted = captured.size() == 5 ? 0 : 2;
            stats.finish_speculation(true, true);
        }
        stats.used_cuda_graph = captured.size() == 6;  // Only the continuation replays a graph.
        if (opts.open_thought) {
            emit_seq(think_tokens);
            if (captured.size() == 5) {
                // Simulate EOS inside unclosed <think> on the 5th request to verify reasoning_close_retry.
                ++stats.generated_tokens;
                (void)opts.on_token(qwen_tok.eos_id());
                return;
            }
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

    const auto get = [&](std::string_view route) {
        Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<unsigned short>(port));
        check(connect(client.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "Connect failed");
        check(set_nonblocking(client.get()), "Nonblocking failed");
        auto req = "GET " + std::string(route) + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
        check(send_all(client.get(), req, Clock::now() + 2s, {}), "Send failed");
        return read(client);
    };
    const auto health_raw = get("/health");
    const auto models_raw = get("/v1/models");

    const auto chat_off = post(chat_route, R"({"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Q"}],"reasoning_effort":"none","max_tokens":32})");
    const auto chat_min_sse = post(chat_route, R"({"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Q"}],"reasoning_effort":"minimal","max_tokens":32,"stream":true,"stream_options":{"include_usage":true}})");
    const std::string resp_low_body = R"({"instructions":"Sys","input":"Q","reasoning":{"effort":"low"},"max_output_tokens":32})";
    const auto resp_low_count = post("/v1/responses/input_tokens", resp_low_body);
    const auto resp_low = post("/v1/responses", resp_low_body);
    const std::string msg_budget_body = R"({"system":"Sys","messages":[{"role":"user","content":"Q"}],"thinking":{"type":"enabled","budget_tokens":333},"max_tokens":32})";
    const auto msg_budget_count = post("/v1/messages/count_tokens", msg_budget_body);
    const auto msg_budget = post("/v1/messages", msg_budget_body);
    const auto close_retry = post(chat_route, R"({"messages":[{"role":"user","content":"Q"}],"reasoning_effort":"low","max_tokens":64})");
    const auto telemetry_raw = get("/v1/telemetry");
    const auto plain = post(text_route, R"({"prompt":"A repeated prefix for usage","max_tokens":32})");
    const auto plain_stream = post(text_route, R"({"prompt":"A repeated prefix for usage","max_tokens":32,"stream":true,"stream_options":{"include_usage":true}})");

    server.request_stop();
    server.join();
    outcome.get();

    {
        const auto h_json = JsonValue::parse(health_raw.substr(health_raw.find("\r\n\r\n") + 4)).as_object();
        check(h_json.at("service_ready").is_bool() && std::get<bool>(h_json.at("service_ready").val) &&
              h_json.at("warmup_state").as_string() == "complete",
              "/health distinguishes service_ready from warmup_state");
        const auto& hb = h_json.at("behavior").as_object();
        check(hb.at("chat_format").as_string() == "chatml" && hb.contains("sampling_defaults") &&
              hb.contains("tool_syntax") && hb.contains("template_source"),
              "/health exposes behavior transparency summary");
        const auto m_json = JsonValue::parse(models_raw.substr(models_raw.find("\r\n\r\n") + 4)).as_object();
        const auto& m0 = m_json.at("data").as_array().front().as_object();
        check(m0.contains("behavior") && m0.at("behavior").as_object().contains("sampling_defaults"),
              "/v1/models exposes behavior summary");
        const auto t_json = JsonValue::parse(telemetry_raw.substr(telemetry_raw.find("\r\n\r\n") + 4)).as_object();
        const auto& recent0 = t_json.at("recent").as_array().front().as_object();
        check(recent0.contains("sampling") && recent0.at("sampling").as_object().contains("source"),
              "/v1/telemetry exposes effective per-request sampling and source");
        const auto off_json = JsonValue::parse(chat_off.substr(chat_off.find("\r\n\r\n") + 4)).as_object();
        const auto& diag = off_json.at("fusionrt_diagnostics").as_object();
        check(!diag.contains("prefix_common_tokens") && !diag.contains("prefix_restore_gap_tokens"),
              "Unmeasured prefix reuse must stay absent");
        check(diag.at("warmup_at_start").as_object().at("pinned_l2_slots").as_int() == 17 &&
              recent0.at("warmup_at_start").as_object().at("pinned_l2_slots").as_int() == 17,
              "Report start-of-turn warmup in response diagnostics and history");
        check(diag.at("fused_decode_steps").as_int() == 0, "Scalar decode must report zero fused steps");
        check(diag.contains("cuda_graph") && !std::get<bool>(diag.at("cuda_graph").val),
              "Eager requests must report graph use independently of speculation");
        check(diag.contains("sampling") && diag.contains("template") &&
              diag.at("template").as_object().at("format").as_string() == "chatml",
              "fusionrt_diagnostics exposes effective sampling and template");
    }

    check(captured.size() == 8, "Expected 4 baseline calls, 2 reasoning retry calls and 2 text completions");
    for (size_t i = 0; i < captured.size(); ++i)
        check(captured[i].internal_continuation == (i == 5), "Only the reasoning retry is an internal continuation");
    const auto text_json = JsonValue::parse(plain.substr(plain.find("\r\n\r\n") + 4)).as_object();
    const auto& text_usage = text_json.at("usage").as_object();
    check(text_usage.at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 12,
          "Text completions must include cached prompt tokens");
    bool saw_usage = false, saw_finish = false;
    for (size_t pos = plain_stream.find("data: "); pos != std::string::npos; pos = plain_stream.find("data: ", pos + 6)) {
        const auto payload = plain_stream.substr(pos + 6, plain_stream.find('\n', pos) - pos - 6);
        if (payload.starts_with("[DONE]")) break;
        const auto chunk = JsonValue::parse(payload).as_object();
        const auto& choices = chunk.at("choices").as_array();
        check(!saw_usage, "Text usage must be the last JSON chunk");
        if (choices.empty()) {
            check(saw_finish && chunk.at("usage").dump(0) == text_json.at("usage").dump(0),
                  "Text SSE usage must match non-streaming usage after the finish event");
            saw_usage = true;
        } else {
            check(chunk.at("usage").is_null(), "Text SSE content and finish usage must be null");
            saw_finish = !choices.front().as_object().at("finish_reason").is_null();
            if (saw_finish) check(!std::get<bool>(chunk.at("fusionrt_diagnostics").as_object().at("cuda_graph").val),
                                  "Text SSE terminal event must report actual graph use");
        }
    }
    check(saw_usage && plain_stream.find("[DONE]") != std::string::npos, "Missing final text usage or DONE");
    {
        const auto cr_json = JsonValue::parse(close_retry.substr(close_retry.find("\r\n\r\n") + 4)).as_object();
        const auto snapshot = JsonValue::parse(telemetry_raw.substr(telemetry_raw.find("\r\n\r\n") + 4));
        const auto& row = snapshot.as_object().at("recent").as_array().front().as_object();
        const auto& usage = cr_json.at("usage").as_object();
        check(row.at("prompt_tokens").as_int() == usage.at("prompt_tokens").as_int() &&
              row.at("generated_tokens").as_int() == usage.at("completion_tokens").as_int() &&
              row.at("reasoning_tokens").as_int() == expected_think_tokens,
              "Reasoning continuation must keep original input and combined output usage");
        check(row.at("decode_ms").as_double() == 50 && row.at("total_expert_routes").as_int() == 20 &&
              row.at("vram_hit_routes").as_int() == 20, "Reasoning continuation lost first-pass work");
        const auto& diag = cr_json.at("fusionrt_diagnostics").as_object();
        for (const auto* report : {&diag, &row})
            check(report->at("prefix_common_tokens").as_int() == 15 &&
                  report->at("prefix_restore_gap_tokens").as_int() == 3,
                  "Internal retries must preserve the external prompt's prefix comparison");
        check(std::get<bool>(diag.at("speculative_active").val) && diag.at("spec_proposed").as_int() == 3 &&
              diag.at("speculative_disabled_reason").as_string().empty(), "Retry proposals supersede no_proposals");
        check(std::get<bool>(cr_json.at("fusionrt_diagnostics").as_object().at("cuda_graph").val),
              "Reasoning retry must preserve graph use across both passes");
        const auto& cr_msg = cr_json.at("choices").as_array().front().as_object().at("message").as_object();
        check(cr_msg.at("reasoning_content").as_string() == "step1step2" && cr_msg.at("content").as_string() == "final",
              "reasoning_close_retry did not recover final answer after unclosed <think> EOS");
    }
    check(!captured[0].open_thought && captured[0].thinking_budget == 0 && captured[0].prefix_anchor_tokens > 0 &&
          captured[0].think_close_id == close_id, "Chat reasoning_effort=none options mismatch");
    check(captured[1].open_thought && captured[1].thinking_budget == 0 && captured[1].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
          "Chat reasoning_effort=minimal options mismatch");
    check(captured[2].open_thought && captured[2].thinking_budget == 0 && captured[2].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
          "Responses reasoning.effort=low options mismatch");
    check(captured[3].open_thought && captured[3].thinking_budget == 333 && captured[3].prefix_anchor_tokens == captured[0].prefix_anchor_tokens,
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

    // Verify Chat SSE final usage frame contains reported cached_tokens and reasoning_tokens.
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
          "Chat SSE terminal usage must report reported cached_tokens and reasoning_tokens");

    const auto resp_obj = parse_http_json(resp_low);
    const auto& resp_usage = resp_obj.at("usage").as_object();
    check(resp_obj.at("status").as_string() == "completed" &&
          resp_usage.at("input_tokens_details").as_object().at("cached_tokens").as_int() == 12 &&
          resp_usage.at("output_tokens_details").as_object().at("reasoning_tokens").as_int() == expected_think_tokens,
          "Responses HTTP usage must report cached_tokens and real reasoning_tokens");
    const auto msg_obj = parse_http_json(msg_budget);
    const auto& msg_usage = msg_obj.at("usage").as_object();
    check(parse_http_json(msg_budget_count).at("input_tokens").as_int() ==
              msg_usage.at("input_tokens").as_int() + msg_usage.at("cache_read_input_tokens").as_int() &&
          parse_http_json(resp_low_count).at("input_tokens").as_int() == resp_usage.at("input_tokens").as_int(),
          "Token counts must match rendered generation prompts including cached input");
    check(msg_obj.at("stop_reason").as_string() == "end_turn" &&
          msg_usage.at("cache_read_input_tokens").as_int() == 12 &&
          msg_usage.at("input_tokens").as_int() > 0,
          "Messages HTTP usage must report cache_read_input_tokens");
}

void test_idle_deadlines() {
    using Timers = InferenceQueue::IdleTimers;
    using Action = Timers::Action;
    const auto start = Timers::Clock::time_point{1s};
    Timers timers{start};
    InferenceQueue::IdleHooks hooks;
    hooks.sleep_seconds = 2;
    hooks.unload_seconds = 5;
    hooks.sleep_idle = hooks.unload_idle = [] { return true; };
    const auto expect = [&](bool sleeping, Action action, auto at) {
        const auto deadline = timers.next(hooks, sleeping, false);
        check(deadline && deadline->action == action && deadline->at == at, "Incorrect idle deadline");
    };
    expect(false, Action::sleep, start + 2s);
    expect(true, Action::unload, start + 5s);
    timers.attempted(Action::sleep, start + 4s);
    expect(false, Action::unload, start + 5s);
    timers.attempted(Action::unload, start + 5s);
    expect(true, Action::unload, start + 10s);
    check(!timers.next(hooks, false, true), "An unloaded backend has no idle actions");
    timers.idle_since = start + 12s; // A new request woke the model and completed.
    expect(false, Action::sleep, start + 14s);
}

void test_idle_lifecycle() {
    BpeTokenizer tok;
    tok.init_byte_fallback();
    HybridModelConfig cfg;
    cfg.dense.max_seq_len = 256;
    cfg.vocab_size = tok.vocab_size();

    ServeLifecycleState state = ServeLifecycleState::Unloaded;
    std::atomic_int load_count{0}, wake_count{0};
    std::promise<void> slept;
    auto asleep = slept.get_future();
    bool reported_sleep = false;

    ServeBackend backend{};
    backend.backend_name = "mock";
    backend.max_context = cfg.dense.max_seq_len;
    backend.slots = 1;
    backend.vision_info.emplace();
    backend.vision_info->projector = "qwen2vl_merger";
    backend.vision_info->patch_size = 14;
    backend.vision_info->spatial_merge = 2;
    backend.vision_info->image_size = 448;
    backend.encode_vision = [](auto&&...) -> ServePrompt {
        throw std::runtime_error("Counting must not run the vision encoder");
    };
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
        if (!std::exchange(reported_sleep, true)) slept.set_value();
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
                               [&](int port) { listening.set_value(port); }, ServeIdlePolicy{0.01, 0});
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
    auto telemetry_state = [&] {
        const auto raw = http_call("GET", "/v1/telemetry", "");
        return JsonValue::parse(raw.substr(raw.find("\r\n\r\n") + 4)).as_object().at("lifecycle").as_string();
    };
    check(telemetry_state() == "unloaded", "Lazy telemetry must report unloaded without waking the model");
    const auto initial = get_health();
    check(initial.at("lifecycle").as_string() == "unloaded" &&
          !std::get<bool>(initial.at("loaded").val) && load_count == 0, "Server must start unloaded");

    check(http_call("POST", text_route, "{").starts_with("HTTP/1.1 400") &&
          http_call("POST", text_route, R"({"prompt":3})").starts_with("HTTP/1.1 400") &&
          http_call("POST", chat_route, R"({"messages":[]})").starts_with("HTTP/1.1 400"),
          "Invalid requests must be rejected before loading");
    check(load_count == 0 && get_health().at("lifecycle").as_string() == "unloaded",
          "Invalid requests must leave a lazy model unloaded");

    const auto count = [&](std::string_view route, const std::string& body) {
        const auto raw = http_call("POST", route, body);
        check(raw.starts_with("HTTP/1.1 200"), "Expected prompt count without loading: " + raw);
        return JsonValue::parse(raw.substr(raw.find("\r\n\r\n") + 4)).as_object();
    };
    // The local cache can reuse supplied tokens, but cannot resolve hosted context.
    for (const auto route : {"/v1/responses/input_tokens", "/v1/responses"}) {
        for (const auto& [key, value] : JsonObject{
                 {"conversation", "conv_1"}, {"previous_response_id", "resp_1"},
                 {"prompt", JsonObject{{"id", "pmpt_1"}}}}) {
            const auto body = JsonValue(JsonObject{{key, value}, {"input", "continue"}, {"stream", true}}).dump(0);
            const auto raw = http_call("POST", route, body);
            check(raw.starts_with("HTTP/1.1 400") && raw.find(key) != std::string::npos && load_count == 0,
                  "Unresolved Responses context was silently discarded: " + raw);
        }
    }
    check(http_call("POST", "/v1/responses",
                    R"({"conversation":{"id":"conv_1"},"input":"continue"})").starts_with("HTTP/1.1 400") &&
              load_count == 0, "Object-form conversation must also fail before loading");
    const auto null_context = count("/v1/responses/input_tokens",
        R"({"conversation":null,"previous_response_id":null,"prompt":null,"input":"continue"})");
    check(null_context.at("input_tokens").as_int() ==
              count("/v1/responses/input_tokens", R"({"input":"continue"})").at("input_tokens").as_int(),
          "Null context references must preserve stateless input");
    const std::string long_input(cfg.dense.max_seq_len + 1, 'x');
    const auto counted = count("/v1/responses/input_tokens", R"({"input":")" + long_input + R"("})");
    check(counted.at("object").as_string() == "response.input_tokens" &&
          counted.at("input_tokens").as_int() > cfg.dense.max_seq_len,
          "Clients must be able to size an over-context prompt before truncating");
    const std::string messages = R"({"system":"Sys","messages":[{"role":"user","content":"Hi"}]})";
    // Same prompt with 1x1 and 2x1 PPMs. The long edge spans 16 merge cells.
    const auto image_count = [&](const std::string& data) {
        const auto body = R"({"messages":[{"role":"user","content":[{"type":"image","source":{)"
                          R"("type":"base64","media_type":"image/x-portable-pixmap","data":")" + data +
                          R"("}},{"type":"text","text":"Hi"}]}]})";
        return count("/v1/messages/count_tokens", body).at("input_tokens").as_int();
    };
    check(image_count("UDYKMSAxCjI1NQoAAAA=") - image_count("UDYKMiAxCjI1NQoAAAAAAAA=") == 16 * (16 - 8)
          && load_count == 0, "Counting must size image grids without waking the model");
    const auto msg_count = count("/v1/messages/count_tokens?beta=true", messages);
    const auto bad_count = http_call("POST", "/v1/messages/count_tokens", R"({"messages":[]})");
    check(msg_count.at("input_tokens").as_int() > 2 && bad_count.starts_with("HTTP/1.1 400") &&
          bad_count.find(R"("type":"error")") != std::string::npos && load_count == 0,
          "Messages count must render the template, preserve protocol errors and avoid lazy loading");

    const auto first = http_call("POST", text_route, text_body("hi", false));
    check(first.starts_with("HTTP/1.1 200") && load_count == 1, "First request must lazy-load model");
    check(asleep.wait_for(3s) == std::future_status::ready, "Idle server never called the sleep hook");
    check(count("/v1/messages/count_tokens", messages).at("input_tokens").as_int() ==
              msg_count.at("input_tokens").as_int() && wake_count == 0,
          "Counting must leave a sleeping model asleep");
    check(http_call("POST", text_route, R"({"prompt":"hi","n":2})").starts_with("HTTP/1.1 400") &&
          wake_count == 0, "Invalid generation options must leave a sleeping model asleep");
    check(telemetry_state() == "sleeping", "Telemetry must observe idle sleep");
    const auto resumed = http_call("POST", text_route, text_body("hi", false));
    check(resumed.starts_with("HTTP/1.1 200") && wake_count == 1 && load_count == 1,
          "A request to the sleeping backend must wake it without reloading");
    check(telemetry_state() == "ready", "Telemetry must reflect the resumed model");

    server.request_stop();
    server.join();
    outcome.get();
}

void test_stall_watchdog() {
    StallWatchdog dog(1);
    dog.begin(7, "prefill");
    check(!dog.status().stalled, "Fresh turn must not be marked stalled");
    const auto deadline = Clock::now() + 3s;
    while (!dog.status().stalled && Clock::now() < deadline) {
        std::this_thread::sleep_for(50ms);
    }
    const auto st = dog.status();
    check(st.stalled && std::string_view(st.phase) == "prefill" && st.idle_seconds >= 1,
          "StallWatchdog must flag an idle active turn");
    dog.beat("decode", 42);
    check(!dog.status().stalled && std::string_view(dog.status().phase) == "decode",
          "StallWatchdog must clear stall immediately on progress beat");
    dog.end();
    check(StallWatchdog::is_fatal_device_error("CUDA error: an illegal memory access was encountered") &&
          !StallWatchdog::is_fatal_device_error("Invalid sampling parameters"),
          "Fatal device error classification mismatch");
}
} // namespace

int main() {
    try {
        [[maybe_unused]] SocketRuntime sockets;
        test_telemetry();
        test_stream_device_fault();
        test_active_device_fault();
        test_idle_device_fault();
        test_fused_device_fault();
        test_recoverable_fused_error();
        test_stall_watchdog();
        test_single_tool_request();
        test_required_tool_stop();
        test_interleaving();
        test_grammar_stop();
        test_disconnect_during_preparation();
        test_capacity_wait();
        test_fused_row_cap();
        test_legacy();
        test_thinking_and_prefix_anchor();
        test_idle_deadlines();
        test_idle_lifecycle();
        std::cout << "[PASS] CPU HTTP continuous batching & idle lifecycle: fused row routing, fallback, SSE, disconnect, capacity, grammar/stop, legacy, lazy/sleep/unload\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
