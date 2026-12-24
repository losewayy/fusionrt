#include "http_transport.h"
#include "http_server.h"
#include "fusionrt/elastic_host_memory.h"
#include "inference_queue.h"
#include "agent.h"
#include "http_request.h"
#include "telemetry.h"
#include "stall_watchdog.h"
#include "dashboard.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../models/cuda_placement.h"
#include "../models/cuda_qwen4exp.h"
#include "../models/vision_cache.h"
#endif

#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <future>
#include <iostream>
#include <thread>
#include <optional>
#include <stdexcept>
#include <utility>

namespace fusionrt {
namespace {

using namespace http;
using namespace std::chrono_literals;

class StopHandler {
public:
    StopHandler() {
        stopping = 0;
        old_int_ = std::signal(SIGINT, stop);
        old_term_ = std::signal(SIGTERM, stop);
#ifdef _WIN32
        old_break_ = std::signal(SIGBREAK, stop);
#else
        old_pipe_ = std::signal(SIGPIPE, SIG_IGN);
#endif
    }
    ~StopHandler() {
        std::signal(SIGINT, old_int_);
        std::signal(SIGTERM, old_term_);
#ifdef _WIN32
        std::signal(SIGBREAK, old_break_);
#else
        std::signal(SIGPIPE, old_pipe_);
#endif
    }
    static_assert(std::atomic_bool::is_always_lock_free);
    static std::atomic_bool stopping;
private:
    static void stop(int) { stopping = 1; }
    using Handler = void (*)(int);
    Handler old_int_, old_term_;
#ifdef _WIN32
    Handler old_break_;
#else
    Handler old_pipe_;
#endif
};

std::atomic_bool StopHandler::stopping{false};

constexpr const char* cors =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";

std::string request_headers(uint64_t id) {
    if (!id) return {};
    return "X-FusionRT-Request-ID: " + std::to_string(id) + "\r\n"
           "Access-Control-Expose-Headers: X-FusionRT-Request-ID\r\n";
}

void reply(const Write& write, const char* status, const JsonValue& body, uint64_t request_id = 0) {
    std::string text = body.dump(0);
    write(std::string("HTTP/1.1 ") + status + "\r\nConnection: close\r\n" + cors +
                 request_headers(request_id) + "Content-Type: application/json\r\nContent-Length: " +
                 std::to_string(text.size()) +
                 "\r\n\r\n" + text);
}

void error(const Write& write, const char* status, const std::string& message,
           std::optional<agent::Protocol> protocol = {}, std::string_view code = {}) {
    reply(write, status, http::error_body(status, message, protocol, code));
}

class RequestBodyReservation {
public:
    RequestBodyReservation() = default;
    explicit RequestBodyReservation(size_t bytes, bool bypass = false) : bypass_(bypass) {
        if (!bypass_ && bytes > 0) reserve(bytes);
    }

    RequestBodyReservation(const RequestBodyReservation&) = delete;
    RequestBodyReservation(RequestBodyReservation&& other) noexcept
        : bytes_(std::exchange(other.bytes_, 0)), bypass_(other.bypass_) {}
    void set_bypass(bool bypass) noexcept { bypass_ = bypass; }
    void reserve(size_t extra) {
        if (bypass_ || extra == 0) return;
        auto used = in_flight_.load(std::memory_order_relaxed);
        do {
            if (extra > limit_ - used) throw RequestBodyBusy{};
        } while (!in_flight_.compare_exchange_weak(used, used + extra, std::memory_order_relaxed));
        bytes_ += extra;
    }
    void release() noexcept {
        if (const size_t b = std::exchange(bytes_, 0))
            in_flight_.fetch_sub(b, std::memory_order_relaxed);
    }
    ~RequestBodyReservation() { release(); }

    static constexpr size_t limit_bytes() noexcept { return limit_; }
    static constexpr size_t small_bypass_bytes() noexcept { return small_bypass_; }
    static size_t in_flight_bytes() noexcept { return in_flight_.load(std::memory_order_relaxed); }

private:
    static constexpr size_t limit_ = 256 * 1024 * 1024;
    static constexpr size_t small_bypass_ = 64 * 1024;
    static inline std::atomic<size_t> in_flight_{0};
    size_t bytes_ = 0;
    bool bypass_ = false;
};

struct Request {
    RequestBodyReservation reservation;
    std::string method;
    std::string path;
    std::string body;
};

std::optional<Request> read_request(SocketHandle fd, std::optional<agent::Protocol>& protocol,
                                    std::stop_token stop) {
    // Cap total header arrival at 5s (anti-slowloris), then switch to a
    // per-read stall timeout for the body so large multi-turn/multimodal
    // payloads never fail while bytes are actively arriving.
    const auto header_deadline = Clock::now() + 5s;
    constexpr auto body_stall_timeout = 30s;
    constexpr size_t max_headers = 16 * 1024;
    constexpr size_t read_chunk = 16 * 1024;
    std::string data;
    auto receive_head = [&] {
        char buf[4096];
        const int n = http::receive(fd, buf, sizeof(buf), header_deadline, stop);
        if (n <= 0) return false;
        data.append(buf, n);
        return true;
    };
    size_t end;
    while ((end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() >= max_headers) throw std::invalid_argument("HTTP headers are too large");
        if (!receive_head()) return std::nullopt;
    }
    if (end > max_headers) throw std::invalid_argument("HTTP headers are too large");
    auto head = http::parse_request_head(std::string_view(data).substr(0, end), protocol);
    const bool bypass = head.content_length <= RequestBodyReservation::small_bypass_bytes();
    RequestBodyReservation reservation;
    reservation.set_bypass(bypass);
    data.erase(0, end + 4);
    if (data.size() > head.content_length) data.resize(head.content_length);
    if (head.expect_continue && head.content_length > 0 && data.empty()) {
        const size_t limit = RequestBodyReservation::limit_bytes();
        const size_t used = std::min(limit, RequestBodyReservation::in_flight_bytes());
        if (!bypass && head.content_length > limit - used)
            throw RequestBodyBusy{};
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", Clock::now() + 2s, stop))
            return std::nullopt;
    }
    if (!data.empty()) reservation.reserve(data.size());
    if (head.content_length > data.size()) {
        data.reserve(std::min(head.content_length, std::max(data.size() + read_chunk, read_chunk)));
    }
    char chunk[read_chunk];
    while (data.size() < head.content_length) {
        const int want = static_cast<int>(std::min(head.content_length - data.size(), sizeof(chunk)));
        const int n = http::receive(fd, chunk, want, Clock::now() + body_stall_timeout, stop);
        if (n <= 0) throw std::invalid_argument("Incomplete HTTP request body");
        reservation.reserve(static_cast<size_t>(n));
        data.append(chunk, static_cast<size_t>(n));
    }
    return Request{std::move(reservation), std::move(head.method), std::move(head.path), std::move(data)};
}

bool start_stream(const Write& write, uint64_t request_id) {
    return write(std::string("HTTP/1.1 200 OK\r\nConnection: close\r\n") + cors +
                    request_headers(request_id) +
                    "Cache-Control: no-cache\r\nContent-Type: text/event-stream\r\n\r\n");
}

bool send_event(const Write& write, std::string_view event, std::string_view data) {
    std::string frame;
    if (!event.empty()) frame = "event: " + std::string(event) + "\n";
    frame += "data: ";
    frame += data;
    frame += "\n\n";
    return write(frame);
}

// Hold only the suffix that could become a stop sequence on a later token.
struct StopBuffer {
    const std::vector<std::string>& stops;
    std::string pending;
    const std::string* matched = nullptr;

    std::string push(std::string text) {
        pending += text;
        size_t match = std::string::npos;
        for (const auto& stop : stops) {
            const auto position = pending.find(stop);
            if (position < match) {
                match = position;
                matched = &stop;
            }
        }
        if (matched) {
            std::string out = pending.substr(0, match);
            pending.clear();
            return out;
        }
        size_t hold = 0;
        for (const auto& stop : stops) {
            for (size_t n = std::min(stop.size() - 1, pending.size()); n > hold; --n) {
                if (std::string_view(pending).ends_with(std::string_view(stop).substr(0, n))) {
                    hold = n;
                    break;
                }
            }
        }
        std::string out = pending.substr(0, pending.size() - hold);
        pending.erase(0, out.size());
        return out;
    }
};

struct Completion {
    GenerationStats stats;
    int cached_tokens = 0;
    int reasoning_tokens = 0;
    agent::Finish finish = agent::Finish::length;
    std::string stop_sequence;
    std::string aborted_reason;
    std::vector<int32_t> emitted_tokens;

    void append_reasoning_retry(const Completion& retry) {
        const auto& next = retry.stats;
        // Each pass gets its first token from prefill. The injected closing
        // token counts towards the output budget but took no decode step.
        const int steps = std::max(0, stats.generated_tokens - 1) + std::max(0, next.generated_tokens - 1);
        stats.generated_tokens += 1 + next.generated_tokens;
        stats.prefill_ms += next.prefill_ms;
        stats.prefilled_tokens += next.prefilled_tokens;
        stats.prefill_tok_per_s = stats.prefill_ms > 0 ? stats.prefilled_tokens * 1000.0 / stats.prefill_ms : 0;
        stats.decode_ms += next.decode_ms;
        stats.decode_tok_per_s = stats.decode_ms > 0 ? steps * 1000.0 / stats.decode_ms : 0;
        stats.used_cuda_graph |= next.used_cuda_graph;
        for (int w = 1; w <= 8; ++w) {
            auto& dst = stats.graph_by_width[static_cast<size_t>(w)];
            const auto& src = next.graph_by_width[static_cast<size_t>(w)];
            dst.graph_steps += src.graph_steps;
            dst.eager_steps += src.eager_steps;
            dst.capture_ok += src.capture_ok;
            dst.headroom_denied += src.headroom_denied;
            dst.capture_failed += src.capture_failed;
            dst.recovered |= src.recovered;
            if (src.last_shortfall_bytes > 0) dst.last_shortfall_bytes = src.last_shortfall_bytes;
        }
        stats.cuda_graph_eager_fallback_steps += next.cuda_graph_eager_fallback_steps;
        stats.cuda_graph_partial_fallback |= next.cuda_graph_partial_fallback;
        if (!next.cuda_graph_fallback_reason.empty() && stats.cuda_graph_fallback_reason.empty()) {
            stats.cuda_graph_fallback_reason = next.cuda_graph_fallback_reason;
        }
        stats.spec_proposed += next.spec_proposed;
        stats.spec_accepted += next.spec_accepted;
        stats.fused_decode_steps += next.fused_decode_steps;
        stats.speculative_active |= next.speculative_active;
        stats.draft_cached_tokens += next.draft_cached_tokens;
        stats.draft_prefilled_tokens += next.draft_prefilled_tokens;
        stats.draft_prefill_ms += next.draft_prefill_ms;
        if (stats.draft_fallback == DraftFallback::no_proposals && stats.spec_proposed)
            stats.draft_fallback = DraftFallback::none;
        stats.total_expert_routes += next.total_expert_routes;
        stats.vram_hit_routes += next.vram_hit_routes;
        stats.pcie_hit_routes += next.pcie_hit_routes;
        stats.cpu_fallback_routes += next.cpu_fallback_routes;
        reasoning_tokens += retry.reasoning_tokens;
        finish = retry.finish;
        stop_sequence = retry.stop_sequence;
        if (!retry.aborted_reason.empty()) aborted_reason = retry.aborted_reason;
    }
};

int validate_output_budget(const ServeBackend& backend, const agent::GenerationParams& params, int context, size_t prompt) {
    const int limit = agent::generation_limit(params, context, prompt);
    int reserved = limit;
    if (const int width = backend.diffusion_block) {
        const int available = context - static_cast<int>(prompt);
        const int aligned = available - available % width;
        if (limit > 0 && aligned == 0)
            throw prompt_context_error(prompt + width, context);
        // A partial final block still needs its entire preview in the KV cache.
        const int output = std::min(limit, aligned);
        reserved = output + (width - output % width) % width;
        if (backend.validate_capacity) backend.validate_capacity(static_cast<int>(prompt) + reserved);
        return output;
    }
    if (backend.validate_capacity) backend.validate_capacity(static_cast<int>(prompt) + reserved);
    return limit;
}

const char* draft_fallback(DraftFallback reason) {
    switch (reason) {
        case DraftFallback::state_not_rewindable: return "state_not_rewindable";
        case DraftFallback::no_proposals: return "no_proposals";
        case DraftFallback::context_limit: return "draft_context_limit";
        case DraftFallback::kv_capacity: return "draft_kv_capacity";
        case DraftFallback::insufficient_scratch: return "insufficient_scratch";
        default: return "";
    }
}

JsonObject diagnostics(const Completion& result, const ServeSpeculation& speculation, bool image, const Telemetry::Turn& turn) {
    const auto& stats = result.stats;
    const char* reason = draft_fallback(stats.draft_fallback);
    const bool active = stats.speculative_active;
    const char* disabled_reason = "";
    if (!active) {
        if (*reason) disabled_reason = reason;
        else if (!speculation.enabled()) disabled_reason = "disabled";
        else if (image && !speculation.supports_images()) disabled_reason = "vision";
        else if (stats.generated_tokens <= 1) disabled_reason = "single_token";
        else disabled_reason = "not_activated";
    }
    JsonObject data{{"speculative_mode", speculation.mode()}, {"speculative_active", active},
                    {"spec_proposed", stats.spec_proposed}, {"spec_accepted", stats.spec_accepted},
                    {"speculative_disabled_reason", disabled_reason}};
    http::append_prefix_reuse(data, stats.prefix_reuse);
    http::append_draft_window(data, stats);
    turn.append_warmup(data);
    if (!result.aborted_reason.empty()) {
        data["aborted_reason"] = result.aborted_reason;
    }
    data["cuda_graph"] = stats.used_cuda_graph;
    data["cuda_graph_partial_fallback"] = stats.cuda_graph_partial_fallback;
    data["cuda_graph_eager_fallback_steps"] = stats.cuda_graph_eager_fallback_steps;
    if (!stats.cuda_graph_fallback_reason.empty()) {
        data["cuda_graph_fallback_reason"] = stats.cuda_graph_fallback_reason;
    }
    JsonObject widths;
    for (int w = 1; w <= 8; ++w) {
        const auto& gw = stats.graph_by_width[static_cast<size_t>(w)];
        if (gw.graph_steps + gw.eager_steps + gw.headroom_denied + gw.capture_failed <= 0) continue;
        widths[std::to_string(w)] = JsonObject{
            {"graph_steps", gw.graph_steps},
            {"eager_steps", gw.eager_steps},
            {"capture_ok", gw.capture_ok},
            {"headroom_denied", gw.headroom_denied},
            {"capture_failed", gw.capture_failed},
            {"recovered", gw.recovered},
            {"last_shortfall_bytes", gw.last_shortfall_bytes},
        };
    }
    if (!widths.empty()) {
        data["cuda_graph_widths"] = std::move(widths);
    }
    const auto& tp = stats.transition_profile;
    if (tp.has_activity()) {
        const auto ns_to_ms = [](uint64_t ns) { return static_cast<double>(ns) / 1e6; };
        data["transition_profile"] = JsonObject{
            {"qsa_d2h_ms", ns_to_ms(tp.qsa_d2h_ns)},
            {"qsa_d2h_bytes", static_cast<int64_t>(tp.qsa_d2h_bytes)},
            {"qsa_nvme_write_ms", ns_to_ms(tp.qsa_nvme_write_ns)},
            {"qsa_nvme_write_bytes", static_cast<int64_t>(tp.qsa_nvme_write_bytes)},
            {"qsa_trim_ms", ns_to_ms(tp.qsa_trim_ns)},
            {"kv_ram_alloc_ms", ns_to_ms(tp.kv_ram_alloc_ns)},
            {"kv_ram_d2h_ms", ns_to_ms(tp.kv_ram_d2h_ns)},
            {"kv_ram_bytes", static_cast<int64_t>(tp.kv_ram_bytes)},
            {"kv_nvme_d2h_wait_ms", ns_to_ms(tp.kv_nvme_d2h_wait_ns)},
            {"kv_nvme_write_ms", ns_to_ms(tp.kv_nvme_write_ns)},
            {"kv_nvme_write_bytes", static_cast<int64_t>(tp.kv_nvme_write_bytes)},
            {"kv_nvme_write_batches", static_cast<int64_t>(tp.kv_nvme_write_batches)},
            {"kv_host_demote_ms", ns_to_ms(tp.kv_host_demote_ns)},
            {"kv_host_demote_bytes", static_cast<int64_t>(tp.kv_host_demote_bytes)},
            {"kv_nvme_read_ms", ns_to_ms(tp.kv_nvme_read_ns)},
            {"kv_nvme_read_bytes", static_cast<int64_t>(tp.kv_nvme_read_bytes)},
            {"vmm_regrow_ms", ns_to_ms(tp.vmm_regrow_ns)},
            {"vmm_regrow_added_bytes", static_cast<int64_t>(tp.vmm_regrow_added_bytes)},
            {"prefill_sweep_ms", ns_to_ms(tp.prefill_sweep_ns)},
            {"l2_pinned_experts", static_cast<int64_t>(tp.l2_pinned_experts)},
            {"l2_pinned_bytes", static_cast<int64_t>(tp.l2_pinned_bytes)},
            {"l2_pinned_calls", static_cast<int64_t>(tp.l2_pinned_calls)},
            {"l2_pageable_experts", static_cast<int64_t>(tp.l2_pageable_experts)},
            {"l2_pageable_bytes", static_cast<int64_t>(tp.l2_pageable_bytes)},
            {"nvme_prefill_experts", static_cast<int64_t>(tp.nvme_prefill_experts)},
            {"nvme_prefill_bytes", static_cast<int64_t>(tp.nvme_prefill_bytes)},
            {"prefill_pack_wall_ms", ns_to_ms(tp.prefill_pack_wall_ns)},
            {"prefill_direct_io_worker_ms", ns_to_ms(tp.prefill_direct_io_worker_ns)},
            {"prefill_encode_worker_ms", ns_to_ms(tp.prefill_encode_worker_ns)},
            {"prefill_direct_io_bytes", static_cast<int64_t>(tp.prefill_direct_io_bytes)},
            {"prefill_h2d_submit_ms", ns_to_ms(tp.prefill_h2d_submit_ns)},
            {"prefill_h2d_bytes", static_cast<int64_t>(tp.prefill_h2d_bytes)},
            {"prefill_slot_wait_ms", ns_to_ms(tp.prefill_slot_wait_ns)},
            {"restore_pack_wall_ms", ns_to_ms(tp.restore_pack_wall_ns)},
            {"restore_direct_io_worker_ms", ns_to_ms(tp.restore_direct_io_worker_ns)},
            {"restore_encode_worker_ms", ns_to_ms(tp.restore_encode_worker_ns)},
            {"restore_direct_io_bytes", static_cast<int64_t>(tp.restore_direct_io_bytes)},
            {"restore_h2d_submit_ms", ns_to_ms(tp.restore_h2d_submit_ns)},
            {"restore_h2d_bytes", static_cast<int64_t>(tp.restore_h2d_bytes)},
            {"restore_slot_wait_ms", ns_to_ms(tp.restore_slot_wait_ns)},
            {"d2d_capture_submit_ms", ns_to_ms(tp.d2d_capture_submit_ns)},
            {"d2d_capture_calls", static_cast<int64_t>(tp.d2d_capture_calls)},
            {"d2d_capture_bytes", static_cast<int64_t>(tp.d2d_capture_bytes)},
            {"issuer_wait_ms", ns_to_ms(tp.issuer_wait_ns)},
            {"window_ready_wait_ms", ns_to_ms(tp.window_ready_wait_ns)},
            {"deferred_commit_ms", ns_to_ms(tp.deferred_commit_ns)},
            {"deferred_captured_d2d", static_cast<int64_t>(tp.deferred_captured_d2d)},
            {"deferred_uploaded_experts", static_cast<int64_t>(tp.deferred_uploaded_experts)},
            {"deferred_uploaded_bytes", static_cast<int64_t>(tp.deferred_uploaded_bytes)},
        };
    }
    data["fused_decode_steps"] = stats.fused_decode_steps;
    if (stats.diffusion_blocks > 0) data["diffusion_rounds"] = stats.diffusion_rounds;
    if (speculation.draft && !image) {
        data["draft_cached_tokens"] = stats.draft_cached_tokens;
        data["draft_prefilled_tokens"] = stats.draft_prefilled_tokens;
        data["draft_prefill_ms"] = stats.draft_prefill_ms;
        if (stats.draft_cutoff_position) {
            data["draft_cutoff_position"] = stats.draft_cutoff_position;
            data["draft_cutoff_reason"] = reason;
        }
    }
    return data;
}

struct LatchedDeviceFault : std::runtime_error {
    static constexpr auto message = "Backend latched a fatal GPU error; restart required";
    LatchedDeviceFault() : std::runtime_error(message) {}
};

template<class Emit>
InferenceTask generate(const ServeBackend& backend, const BpeTokenizer& tokenizer,
                       const std::vector<int32_t>& prompt, const agent::GenerationParams& params,
                       int limit, Emit emit, const JsonConstraint* constraint, std::span<const InputEmbedding> embeds,
                       const ServeSpeculation& speculation, const std::atomic_bool& cancelled,
                       const std::atomic_bool& faulted, Completion& completion,
                       Telemetry::Turn& turn, std::function<bool(int, int)> on_prefill = {},
                       int prefix_anchor_tokens = 0, bool open_thought = false, int32_t think_close_id = -1,
                       agent::ToolParser* parser = nullptr, std::function<bool()> on_keepalive = {},
                       StallWatchdog* watchdog = nullptr, bool continuation = false) {
    agent::RecipientFilter recipients(parser && tokenizer.recipient_template(), parser);
    StopBuffer stop{params.stops, {}, nullptr};
    Utf8StreamDecoder utf8;
    bool connected = true;
    auto last_wire = Clock::now();
    constexpr auto kKeepaliveInterval = 10s;
    const auto maybe_keepalive = [&]() {
        if (!on_keepalive || !connected) return;
        const auto now = Clock::now();
        if (now - last_wire >= kKeepaliveInterval) {
            last_wire = now;
            connected = on_keepalive();
        }
    };
    const int max_identical_run = backend.behavior.max_identical_token_run;
    int32_t last_token_id = -1;
    int identical_run = 0;
    auto opts = speculation.for_inputs(embeds);
    opts.sampling = params.sampling;
    opts.sampling.prompt_tokens = prompt.size();
    opts.reuse_prefix = true;
    opts.json_constraint = constraint;
    opts.cancel = &cancelled;
    opts.thinking_budget = params.thinking_budget;
    opts.think_close_id = think_close_id;
    opts.open_thought = open_thought;
    opts.prefix_anchor_tokens = prefix_anchor_tokens;
    opts.internal_continuation = continuation;
    opts.spec_tokenizer = &tokenizer;
    if (!continuation) turn.prefill(static_cast<int>(prompt.size()));
    if (watchdog) watchdog->beat(turn.id(), "prefill", static_cast<int64_t>(prompt.size()));
    opts.on_prefill_progress = [&](int cached, int done, double partial) {
        completion.cached_tokens = cached;
        if (!continuation) turn.progress(cached, done, partial);
        if (watchdog) watchdog->beat(turn.id(), "prefill", static_cast<int64_t>(done));
        maybe_keepalive();
    };
    opts.on_prefill = [&](int input_tokens, int cached_tokens) {
        if (!continuation) turn.prefilled(input_tokens, cached_tokens, backend.resident_experts ? backend.resident_experts() : -1);
        if (watchdog) watchdog->beat(turn.id(), "decode", static_cast<int64_t>(input_tokens));
        completion.cached_tokens = cached_tokens;
        connected = !on_prefill || on_prefill(input_tokens, cached_tokens);
        last_wire = Clock::now();
        return connected && !cancelled.load(std::memory_order_relaxed);
    };
    opts.on_token = [&](int32_t id) {
        turn.token(completion.stats, backend.resident_experts ? backend.resident_experts() : -1);
        if (watchdog) watchdog->beat(turn.id(), "decode", static_cast<int64_t>(completion.stats.generated_tokens));
        if (tokenizer.is_end_of_generation(id)) {
            recipients.end_message();
            completion.finish = agent::Finish::stop;
            return false;
        }
        const std::string piece = tokenizer.decode_token(id);
        completion.emitted_tokens.push_back(id);
        if (max_identical_run > 0) {
            if (id == last_token_id) {
                const bool pure_ws = !piece.empty() && std::all_of(piece.begin(), piece.end(), [](unsigned char c) {
                    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
                });
                const int64_t run_limit = pure_ws ? (int64_t{4} * max_identical_run) : max_identical_run;
                if (++identical_run >= run_limit) {
                    std::clog << "warning: aborting generation after " << identical_run
                              << " identical consecutive tokens (token_id=" << id
                              << ", limit=" << run_limit << ")\n";
                    completion.aborted_reason = "identical_token_run";
                    completion.finish = agent::Finish::length;
                    return false;
                }
            } else {
                last_token_id = id;
                identical_run = 1;
            }
        }
        if (!recipients.visible(piece)) {
            if (parser && parser->single_call_complete()) {
                completion.finish = agent::Finish::stop;
                return false;
            }
            if (recipients.in_self() && piece != "<|message|>") ++completion.reasoning_tokens;
            maybe_keepalive();
            return connected && !cancelled.load(std::memory_order_relaxed);
        }
        const bool was_thought = parser && parser->in_thought();
        connected = emit(stop.push(utf8.push(piece)));
        if (was_thought && parser->in_thought()) {
            ++completion.reasoning_tokens;
        }
        if (parser && parser->single_call_complete()) {
            completion.finish = agent::Finish::stop;
            return false;
        }
        maybe_keepalive();
        return connected && !stop.matched && !cancelled.load(std::memory_order_relaxed);
    };
    if (backend.begin) {
        auto step = backend.begin(prompt, limit, completion.stats, std::move(opts));
        for (auto progress = step(); progress != GenerationProgress::done; progress = step()) {
            auto* row = backend.decode_round ? step.ready_batch_item() : nullptr;
            co_yield InferenceYield{progress, row};
            if (row && row->fused_error) std::rethrow_exception(row->fused_error);
            // Another slot may have faulted while this turn was suspended.
            if (faulted.load(std::memory_order_acquire)) throw LatchedDeviceFault();
        }
    } else backend.generate(prompt, limit, completion.stats, opts);
    const auto& stats = completion.stats;
    std::clog << "prompt_tokens=" << stats.prompt_tokens << " prefilled_tokens=" << stats.prefilled_tokens
              << " cached_tokens=" << completion.cached_tokens
              << " prefill_ms=" << stats.prefill_ms;
    if (stats.prefix_reuse.common >= 0)
        std::clog << " prefix_common_tokens=" << stats.prefix_reuse.common
                  << " prefix_restore_gap_tokens=" << stats.prefix_reuse.gap();
    if (stats.prefix_prepare_ms > 0.0)
        std::clog << " prefix_prepare_ms=" << stats.prefix_prepare_ms;
    if (stats.prefilled_tokens > 0 && stats.prefill_ms > 0.0) {
        const double prefill_tok_s = stats.prefill_tok_per_s > 0.0
            ? stats.prefill_tok_per_s
            : (stats.prefilled_tokens * 1000.0 / stats.prefill_ms);
        std::clog << " prefill_tok/s=" << prefill_tok_s;
    }
    std::clog << " decode_ms=" << stats.decode_ms
              << " decode_tok/s=" << stats.decode_tok_per_s << " spec_proposed=" << stats.spec_proposed
              << " spec_accepted=" << stats.spec_accepted << " generated_tokens=" << stats.generated_tokens;
    if (backend.slots > 1) std::clog << " fused_decode_steps=" << stats.fused_decode_steps;
    {
        int total_graph_steps = 0;
        int total_eager_steps = 0;
        int total_graph_denied = 0;
        for (int w = 1; w <= 8; ++w) {
            const auto& gw = stats.graph_by_width[static_cast<size_t>(w)];
            total_graph_steps += gw.graph_steps;
            total_eager_steps += gw.eager_steps;
            total_graph_denied += gw.headroom_denied;
        }
        if (stats.used_cuda_graph || total_graph_steps > 0 || total_eager_steps > 0 || total_graph_denied > 0) {
            std::clog << " graph_steps=" << total_graph_steps
                      << " eager_steps=" << total_eager_steps
                      << " graph_denied=" << total_graph_denied;
        }
    }
    if (speculation.mtp) std::clog << " mtp_prefill_kv_rows=" << stats.mtp_prefill_kv_rows;
    if (speculation.draft && embeds.empty()) {
        std::clog << " draft_cached_tokens=" << stats.draft_cached_tokens
                  << " draft_prefilled_tokens=" << stats.draft_prefilled_tokens << " draft_prefill_ms=" << stats.draft_prefill_ms;
        if (stats.draft_fallback != DraftFallback::none)
            std::clog << " draft_fallback=" << draft_fallback(stats.draft_fallback)
                      << " draft_cutoff_position=" << stats.draft_cutoff_position;
    }
    std::clog << " cancelled=" << (stats.cancelled ? "true" : "false") << std::endl;
    if (!connected || stats.cancelled || cancelled.load(std::memory_order_relaxed)) {
        completion.finish = agent::Finish::cancelled;
        co_return;
    }
    if (!stop.matched && emit(stop.push(utf8.finish())) && !stop.matched) emit(stop.pending);
    if (stop.matched) {
        completion.finish = agent::Finish::stop_sequence;
        completion.stop_sequence = *stop.matched;
    }
    if (constraint) completion.finish = stats.json_complete ? agent::Finish::stop : agent::Finish::length;
}

// The stream has already sent its protocol-specific error. Propagate it to
// the worker for device fault handling without writing another HTTP reply.
struct ReportedStreamError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

InferenceTask complete(const Write& write, const Write& last, const ServeBackend& backend,
                    const BpeTokenizer& tokenizer,
              const std::string& name, const std::vector<int32_t>& prompt, const agent::GenerationParams& params,
              int context, Telemetry::Turn& turn, std::span<const InputEmbedding> embeds,
              const ServeSpeculation& speculation, const std::atomic_bool& cancelled,
              const std::atomic_bool& faulted, StallWatchdog* watchdog = nullptr) {
    const int64_t created = std::time(nullptr);
    const std::string id = "cmpl-" + std::to_string(created) + "-" + std::to_string(turn.id());
    auto response = [&](JsonObject choice) {
        choice["index"] = 0;
        JsonObject chunk{{"id", id}, {"object", "text_completion"}, {"created", created}, {"model", name},
                         {"choices", JsonArray{std::move(choice)}}};
        if (params.stream && params.stream_usage) chunk["usage"] = nullptr;
        return chunk;
    };
    auto event = [&](const JsonValue& v) { return send_event(write, "", v.dump(0)); };
    const int limit = validate_output_budget(backend, params, context, prompt.size());
    if (params.stream && !start_stream(write, turn.id())) co_return;
    std::string result;
    bool connected = true;
    auto emit = [&](const std::string& text) {
        if (text.empty()) return connected;
        if (params.stream) connected = event(response({{"finish_reason", nullptr}, {"text", text}}));
        else result += text;
        return connected;
    };
    Completion completion;
    try {
        auto task = generate(backend, tokenizer, prompt, params, limit, emit, nullptr, embeds, speculation, cancelled, faulted, completion, turn,
                             {}, 0, false, -1, {}, {}, watchdog);
        for (auto step = task.advance(); step.progress != GenerationProgress::done; step = task.advance()) co_yield step;
    } catch (const std::exception& e) {
        if (!params.stream) throw;
        if (connected && event(JsonObject{{"error", JsonObject{{"message", e.what()}, {"type", "server_error"}}}})) {
            send_event(write, "", "[DONE]");
        }
        throw ReportedStreamError(e.what());
    }
    turn.result(completion.stats, completion.reasoning_tokens);
    if (!connected || completion.finish == agent::Finish::cancelled) co_return;
    const bool stopped = completion.finish == agent::Finish::stop || completion.finish == agent::Finish::stop_sequence;
    auto payload = response({{"finish_reason", stopped ? "stop" : "length"},
                             {"text", std::move(result)}});
    payload["fusionrt_diagnostics"] = diagnostics(completion, speculation, !embeds.empty(), turn);
    if (params.stream && !event(payload)) co_return;
    if (!params.stream || params.stream_usage) {
        const auto& stats = completion.stats;
        payload["usage"] = JsonObject{{"prompt_tokens", stats.prompt_tokens}, {"completion_tokens", stats.generated_tokens},
            {"prompt_tokens_details", JsonObject{{"cached_tokens", completion.cached_tokens}}},
            {"total_tokens", stats.prompt_tokens + stats.generated_tokens}};
        if (!params.stream) {
            reply(last, "200 OK", payload, turn.id());
            co_return;
        }
        payload["choices"] = JsonArray{};
        payload.erase("fusionrt_diagnostics");
        if (!event(payload)) co_return;
    }
    send_event(last, "", "[DONE]");
}

InferenceTask complete_agent(const Write& write, const Write& last, const ServeBackend& backend,
                    const BpeTokenizer& tokenizer,
                    const std::string& name, agent::Protocol protocol, const agent::AgentRequest& request,
                    const agent::AgentPrompt& rendered, const std::vector<int32_t>& prompt,
                    int system_prefix_tokens, int context, Telemetry::Turn& turn, const JsonConstraint* constraint,
                    std::span<const InputEmbedding> embeds, const ServeSpeculation& speculation, const std::atomic_bool& cancelled,
                    const std::atomic_bool& faulted, StallWatchdog* watchdog = nullptr, JsonObject sampling_info = {}) {
    const int64_t created = std::time(nullptr);
    const char* prefix = protocol == agent::Protocol::chat ? "chatcmpl-" :
                         protocol == agent::Protocol::responses ? "resp_" : "msg_";
    const auto id = prefix + std::to_string(created) + "-" + std::to_string(turn.id());
    const int limit = validate_output_budget(backend, request.generation, context, prompt.size());
    agent::EventSink event;
    auto last_sse = Clock::now();
    if (request.generation.stream) {
        if (!start_stream(write, turn.id())) co_return;
        event = [&write, &last, &last_sse](std::string_view type, std::string_view data) {
            last_sse = Clock::now();
            const bool terminal = type == "message_stop" || type == "response.completed" ||
                                  type == "response.incomplete" || (type.empty() && data == "[DONE]");
            return send_event(terminal ? last : write, type, data);
        };
    }
    const std::function<bool()> sse_keepalive = request.generation.stream
        ? std::function<bool()>([&write, &last_sse] {
              if (Clock::now() - last_sse < 10s) return true;
              last_sse = Clock::now();
              return write(": keep-alive\n\n");
          })
        : std::function<bool()>{};
    agent::AgentResponse response(protocol, id, name, created, request.generation.stream_usage, std::move(event));
    if (protocol != agent::Protocol::messages) response.start(static_cast<int>(prompt.size()));
    if (!response.connected()) co_return;
    bool emitted_answer = false;
    agent::ToolParser parser(request, rendered,
        [&](std::string_view text) {
            if (text.find_first_not_of(" \t\r\n") != std::string_view::npos) emitted_answer = true;
            response.text(text);
        },
        [&](agent::ToolCall call) {
            emitted_answer = true;
            response.call(std::move(call));
        },
        [&](std::string_view thought) { response.thought(thought); });
    try {
        Completion completion;
        auto generation = request.generation;
        generation.thinking_budget = rendered.thinking_budget;
        auto task = generate(backend, tokenizer, prompt, generation, limit,
            [&](const std::string& text) {
                if (constraint && !rendered.open_thought) response.text(text);
                else parser.push(text);
                return response.connected();
            }, constraint, embeds, speculation, cancelled, faulted, completion, turn, [&](int input_tokens, int cached_tokens) {
                if (protocol == agent::Protocol::messages) response.start(input_tokens, cached_tokens);
                else response.set_input_usage(input_tokens, cached_tokens);
                return response.connected();
            }, system_prefix_tokens, rendered.open_thought, rendered.think_close_id,
            (!constraint || rendered.open_thought) ? &parser : nullptr, sse_keepalive, watchdog);
        for (auto step = task.advance(); step.progress != GenerationProgress::done; step = task.advance()) co_yield step;
        // Reasoning close recovery: if the model emitted EOS inside an unclosed
        // thinking block with zero answer/tool output, close reasoning in place
        // and continue once with the closed reasoning appended to the prompt.
        const int remaining_after_thought = limit - completion.stats.generated_tokens;
        if (response.connected() && !constraint && completion.finish == agent::Finish::stop && parser.in_thought() &&
            !emitted_answer && rendered.think_close_id >= 0 && remaining_after_thought >= 2 &&
            !cancelled.load(std::memory_order_relaxed)) {
            std::vector<int32_t> retry_prompt;
            retry_prompt.reserve(prompt.size() + completion.emitted_tokens.size() + 2);
            retry_prompt.insert(retry_prompt.end(), prompt.begin(), prompt.end());
            retry_prompt.insert(retry_prompt.end(), completion.emitted_tokens.begin(), completion.emitted_tokens.end());
            retry_prompt.push_back(rendered.think_close_id);
            parser.push(tokenizer.decode_token(rendered.think_close_id));
            Completion retry_comp;
            auto retry_gen = generation;
            retry_gen.thinking_budget = 0;
            auto retry_task = generate(backend, tokenizer, retry_prompt, retry_gen, remaining_after_thought - 1,
                [&](const std::string& text) {
                    parser.push(text);
                    return response.connected();
                }, nullptr, embeds, speculation, cancelled, faulted, retry_comp, turn, {},
                system_prefix_tokens, false, rendered.think_close_id,
                &parser, sse_keepalive, watchdog, /*continuation=*/true);
            for (auto step = retry_task.advance(); step.progress != GenerationProgress::done; step = retry_task.advance()) co_yield step;
            completion.append_reasoning_retry(retry_comp);
        }
        turn.result(completion.stats, completion.reasoning_tokens);
        if (!response.connected() || completion.finish == agent::Finish::cancelled) co_return;
        parser.finish();
        if ((request.choice == agent::Choice::required || request.choice == agent::Choice::named) &&
            !response.result().has_calls() &&
            (completion.finish == agent::Finish::stop || completion.finish == agent::Finish::stop_sequence)) {
            throw std::runtime_error("The model ended its turn without producing the requested tool call");
        }
        const auto reason = completion.finish == agent::Finish::length && parser.truncated_call()
            ? agent::Finish::truncated_tool_call : completion.finish;
        auto details = diagnostics(completion, speculation, !embeds.empty(), turn);
        details["reasoning"] = rendered.reasoning;
        if (!sampling_info.empty()) details["sampling"] = std::move(sampling_info);
        details["template"] = JsonObject{
            {"format", chat_format_name(tokenizer.chat_format())},
            {"kind", chat_template_kind_name(tokenizer.chat_template_kind())},
            {"tool_syntax", agent::tool_syntax_name(rendered.tool_syntax)},
        };
        response.finish(reason, completion.stats.generated_tokens, completion.stop_sequence,
                        std::move(details), completion.reasoning_tokens);
        if (!request.generation.stream) reply(last, "200 OK", response.body(), turn.id());
    } catch (const std::exception& e) {
        if (!request.generation.stream) throw;
        response.error(e.what());
        throw ReportedStreamError(e.what());
    }
}

SocketHandle listen_on(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found) != 0) {
        throw std::runtime_error("Cannot resolve bind address: " + host);
    }
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(found, freeaddrinfo);
    for (auto* a = found; a; a = a->ai_next) {
        Socket sock(socket(a->ai_family, a->ai_socktype, a->ai_protocol));
        if (sock.get() == invalid_socket) continue;
#ifdef _WIN32
        const int enabled = 1;
        setsockopt(sock.get(), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&enabled), sizeof(enabled));
#else
        const int enabled = 1;
        setsockopt(sock.get(), SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled));
#endif
        if (bind(sock.get(), a->ai_addr, static_cast<SocketLength>(a->ai_addrlen)) == 0 &&
            listen(sock.get(), SOMAXCONN) == 0) return sock.release();
    }
    throw std::runtime_error("Cannot listen on " + host + ":" + std::to_string(port));
}

JsonObject device_profile_json(const DeviceProfile& p) {
    JsonObject obj{
        {"source", p.loaded_from_file ? "file" : "builtin_heuristic"},
        {"loaded_from_file", p.loaded_from_file},
        {"calibrated", p.calibrated},
        {"hbm_gbps", p.measured_hbm_bw_gbps},
        {"h2d_gbps", p.pcie_h2d_gbps},
        {"cpu_q4_gemv_gbps", p.cpu_q4_gemv_gbps},
        {"mmq_measurements", static_cast<int64_t>(p.mmq_measurements.size())},
    };
    if (!p.generated_at.empty()) obj["generated_at"] = p.generated_at;
    return obj;
}

}  // namespace

void http::serve_backend_http(const ServeBackend& backend, const HybridModelConfig& cfg, const BpeTokenizer& tokenizer,
                              const std::string& model_name, const std::string& host, int port,
                              std::span<const Image> preset_images, const ServeSpeculation& speculation,
                              std::stop_token shutdown, const std::function<void(int)>& on_listen,
                              ServeIdlePolicy idle) {
    const bool vision = static_cast<bool>(backend.encode_vision);
    if (backend.slots < 1 || (backend.slots > 1 && !backend.begin))
        throw std::invalid_argument("Multiple inference slots require a resumable backend");
    if (!vision && !preset_images.empty()) throw std::invalid_argument("Preset images require --mmproj");
    [[maybe_unused]] SocketRuntime sockets;
    Socket listener(listen_on(host, port));
    if (port == 0) {
        sockaddr_storage addr{};
        SocketLength len = sizeof(addr);
        if (getsockname(listener.get(), reinterpret_cast<sockaddr*>(&addr), &len) != 0)
            throw std::runtime_error("Cannot get the HTTP listener port");
        port = ntohs(addr.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port
                                               : reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
    }
    const Dashboard dashboard;
    if (backend.dashboard_port && !dashboard.available())
        throw std::invalid_argument("--dashboard-port requires the built dashboard/ beside the executable");
    Socket monitor(backend.dashboard_port && backend.dashboard_port != port
        ? listen_on("127.0.0.1", backend.dashboard_port) : invalid_socket);
    StopHandler stop_handler;
    Telemetry telemetry;
    StallWatchdog watchdog;
    std::atomic<bool> fatal_gpu_fault{false};
    std::string fatal_gpu_message;
    const auto behavior = agent::model_behavior_summary(tokenizer, &backend.behavior, backend.diffusion_block != 0);
    const auto reasoning = behavior.at("reasoning").as_object();
    std::map<JsonRoot, JsonConstraint> json_constraints;
    // Preserve KV prefix cache when Agent clients shuffle identical tool definitions across turns.
    std::mutex tool_order_mutex;
    std::list<std::pair<std::vector<std::string>, std::vector<std::string>>> tool_order_lru;
    auto stabilize_tools = [&](std::vector<agent::ToolDef>& tools, bool remember) {
        if (tools.size() < 2) return;
        std::vector<std::string> sorted_names;
        sorted_names.reserve(tools.size());
        for (const auto& t : tools) sorted_names.push_back(t.name);
        std::sort(sorted_names.begin(), sorted_names.end());
        std::lock_guard lock(tool_order_mutex);
        for (auto it = tool_order_lru.begin(); it != tool_order_lru.end(); ++it) {
            if (it->first == sorted_names) {
                const auto canonical = it->second;
                if (remember) tool_order_lru.splice(tool_order_lru.begin(), tool_order_lru, it);
                std::vector<agent::ToolDef> reordered;
                reordered.reserve(tools.size());
                for (const auto& name : canonical) {
                    auto found = std::find_if(tools.begin(), tools.end(), [&](const agent::ToolDef& t) {
                        return t.name == name;
                    });
                    if (found != tools.end()) reordered.push_back(std::move(*found));
                }
                if (reordered.size() == tools.size()) tools = std::move(reordered);
                return;
            }
        }
        if (!remember) return;
        std::vector<std::string> order;
        order.reserve(tools.size());
        for (const auto& t : tools) order.push_back(t.name);
        tool_order_lru.emplace_front(std::move(sorted_names), std::move(order));
        if (tool_order_lru.size() > 64) tool_order_lru.pop_back();
    };
    std::mutex health_mutex;
    JsonObject snapshot;
    auto refresh_health = [&] {
        auto health = backend.health();
        health["backend"] = backend.backend_name;
        health["engine_version"] = FUSIONRT_VERSION;
        health["api_port"] = port;
        health["reasoning"] = reasoning;
        health["behavior"] = behavior;
        health["device"] = backend.device_name;
        health["vision"] = vision;
        health["block_diffusion"] = backend.diffusion_block != 0;
        health["speculative"] = speculation.enabled();
        health["speculative_mode"] = speculation.mode();
        if (auto it = health.find("slots"); it != health.end() && it->second.is_int()) {
            const int64_t configured_slots = it->second.as_int();
            if (configured_slots != backend.slots) health["configured_slots"] = configured_slots;
        }
        health["slots"] = backend.slots;
        health["continuous_batching"] = backend.slots > 1;
        health["scheduler_slots"] = backend.slots;
        health.try_emplace("fused_decode_enabled", static_cast<bool>(backend.decode_round));
        health["lifecycle"] = backend.lifecycle_state ? lifecycle_state_name(backend.lifecycle_state()) : "ready";
        std::lock_guard lock(health_mutex);
        snapshot = std::move(health);
        if (!fatal_gpu_fault.load(std::memory_order_relaxed))
            telemetry.set_lifecycle(snapshot.at("lifecycle").as_string());
    };
    refresh_health();
    const auto initial_kv_dtype = snapshot.at("kv_dtype").as_string();

    const auto parse_body = [](Request& req) {
        JsonValue parsed = [&] {
            try {
                return JsonValue::parse(req.body);
            } catch (const std::runtime_error& e) {
                throw std::invalid_argument(e.what());
            }
        }();
        std::string{}.swap(req.body);
        if (!parsed.is_object()) throw std::invalid_argument("Expected a JSON object");
        return parsed;
    };
    const auto prepare_agent = [&](const JsonObject& obj, agent::Protocol protocol, bool counting) {
        auto input = agent::parse_request(obj, protocol, vision && (!counting || backend.vision_info));
        stabilize_tools(input.tools, !counting);
        auto rendered = agent::render_prompt(input, tokenizer, preset_images, &backend.behavior);
        return std::pair{std::move(input), std::move(rendered)};
    };

    auto post = [&](const Write& write, const Write& last, Request& req, std::optional<agent::Protocol> protocol,
                    const std::atomic_bool& cancelled, Telemetry::Turn& turn) -> InferenceTask {
        auto parsed = parse_body(req);
        req.reservation.release();
        const auto& obj = parsed.as_object();
        // Validate the request before waking a sleeping or unloaded model.
        // The available context and speculation policy can change on load.
        // Loading and prompt encoding can each outlive the client. Check again
        // after each synchronous stage before starting the next one.
        const auto activate = [&] {
            if (backend.ensure_loaded && backend.ensure_loaded()) refresh_health();
            if (backend.request_warmup) turn.record_warmup(backend.request_warmup());
            return std::pair{backend.active_max_context ? backend.active_max_context() : backend.max_context,
                             backend.active_speculation ? backend.active_speculation() : speculation};
        };
        if (protocol) {
            auto [input, rendered] = prepare_agent(obj, *protocol, false);
            const auto sampling_res = agent::apply_sampling_defaults(input.generation.sampling, obj, rendered,
                                                                     tokenizer.sampling_defaults(), &backend.behavior);
            const auto sampling_json = sampling_res.to_json(input.generation.sampling);
            parsed = JsonValue{};
            if (backend.diffusion_block && rendered.thinking_budget > 0)
                throw std::invalid_argument("Explicit thinking budgets are unavailable with block diffusion");
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            const auto [context, active_spec] = activate();
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            turn.configure(rendered.images.empty() || active_spec.supports_images() ? active_spec.mode() : "none",
                           rendered.reasoning, sampling_json);
            if (!rendered.images.empty()) turn.vision();
            ServePrompt prompt;
            if (rendered.images.empty()) prompt.tokens = http::encode_prompt(tokenizer, rendered.text, context);
            else prompt = backend.encode_vision(rendered.text, rendered.images, rendered.image_offsets, context);
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            int system_prefix_tokens = 0;
            if (rendered.system_prefix_chars > 0 && rendered.system_prefix_chars <= rendered.text.size() &&
                (rendered.images.empty() || (!rendered.image_offsets.empty() &&
                                             rendered.system_prefix_chars <= rendered.image_offsets.front()))) {
                const auto prefix_ids = tokenizer.encode(rendered.text.substr(0, rendered.system_prefix_chars));
                if (!prefix_ids.empty() && prefix_ids.size() < prompt.tokens.size() &&
                    std::equal(prefix_ids.begin(), prefix_ids.end(), prompt.tokens.begin())) {
                    system_prefix_tokens = static_cast<int>(prefix_ids.size());
                }
            }
            const JsonConstraint* constraint = nullptr;
            if (input.generation.json) {
                if (backend.diffusion_block) throw std::invalid_argument("JSON grammar is unavailable with block diffusion");
                const auto root = *input.generation.json;
                constraint = &json_constraints.try_emplace(root, tokenizer, cfg.vocab_size, root).first->second;
            }
            auto task = complete_agent(write, last, backend, tokenizer, model_name, *protocol, input, rendered, prompt.tokens,
                                       system_prefix_tokens, context, turn, constraint, prompt.inputs_embeds, active_spec,
                                       cancelled, fatal_gpu_fault, &watchdog, sampling_json);
            for (auto step = task.advance(); step.progress != GenerationProgress::done; step = task.advance()) co_yield step;
        } else {
            const auto& text = agent::field(obj, "prompt");
            if (!text.is_string()) throw std::invalid_argument("prompt must be a string");
            auto params = agent::parse_generation(obj, "max_tokens");
            const auto sampling_res = agent::apply_sampling_defaults(params.sampling, obj, {}, tokenizer.sampling_defaults(),
                                                                     &backend.behavior);
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            const auto [context, active_spec] = activate();
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            turn.configure(preset_images.empty() || active_spec.supports_images() ? active_spec.mode() : "none",
                           {}, sampling_res.to_json(params.sampling));
            if (!preset_images.empty()) turn.vision();
            ServePrompt prompt;
            if (preset_images.empty()) prompt.tokens = http::encode_prompt(tokenizer, text.as_string(), context);
            else {
                std::vector<const Image*> images;
                std::vector<size_t> offsets;
                std::string marked;
                for (const auto& image : preset_images) {
                    images.push_back(&image);
                    offsets.push_back(marked.size());
                    marked += image_placeholder;
                }
                prompt = backend.encode_vision(marked + text.as_string(), images, offsets, context);
            }
            parsed = JsonValue{};
            if (cancelled.load(std::memory_order_relaxed)) co_return;
            auto task = complete(write, last, backend, tokenizer, model_name, prompt.tokens, params, context,
                                 turn, prompt.inputs_embeds, active_spec, cancelled, fatal_gpu_fault, &watchdog);
            for (auto step = task.advance(); step.progress != GenerationProgress::done; step = task.advance()) co_yield step;
        }
    };
    auto latch_device_fault = [&](const std::exception& e) {
        if (!StallWatchdog::is_fatal_device_error(e.what())) return;
        std::lock_guard lock(health_mutex);
        if (fatal_gpu_fault.load(std::memory_order_relaxed)) return;
        fatal_gpu_message = e.what();
        fatal_gpu_fault.store(true, std::memory_order_release);
        telemetry.set_lifecycle("fatal_gpu_error");
        std::clog << "ERR fatal GPU error latched: " << e.what() << '\n';
    };
    auto reject_faulted = [&](const Write& write, std::optional<agent::Protocol> protocol) {
        if (!fatal_gpu_fault.load(std::memory_order_acquire)) return false;
        error(write, "503 Service Unavailable", LatchedDeviceFault::message, protocol);
        return true;
    };
    auto execute = [&](std::shared_ptr<ResponsePipe> pipe, Request req, std::optional<agent::Protocol> protocol,
                       std::shared_ptr<Telemetry::Turn> turn) -> InferenceTask {
        const Write enqueue = [&](std::string_view bytes) { return pipe->write(bytes); };
        const Write last = [&](std::string_view bytes) { return pipe->write(bytes, /*terminal=*/true); };
        struct WatchdogScope {
            StallWatchdog& dog;
            uint64_t id;
            WatchdogScope(StallWatchdog& d, uint64_t turn_id) : dog(d), id(turn_id) { dog.begin(id); }
            ~WatchdogScope() { dog.end(id); }
        } guard(watchdog, turn->id());
        // Telemetry is shared across clients. Never include exception text or request content.
        const char* failure = "internal_error";
        try {
            // A queued request may have passed the HTTP check before another turn failed.
            if (reject_faulted(enqueue, protocol)) {
                turn->finish("failed", "backend_unavailable");
                co_return;
            }
            turn->prepare();
            auto task = post(enqueue, last, req, protocol, pipe->cancelled, *turn);
            for (auto step = task.advance(); step.progress != GenerationProgress::done; step = task.advance()) co_yield step;
            turn->finish(pipe->cancelled.load(std::memory_order_relaxed) ? "cancelled" : "completed");
            if (backend.on_turn_complete) {
                try { backend.on_turn_complete(); } catch (...) {}
            }
            co_return;
        } catch (const ReportedStreamError& e) {
            failure = StallWatchdog::is_fatal_device_error(e.what()) ? "device_fault" : "stream_error";
            latch_device_fault(e);
        } catch (const LatchedDeviceFault& e) {
            failure = "backend_unavailable";
            error(enqueue, "503 Service Unavailable", e.what(), protocol);
        } catch (const PromptContextError& e) {
            failure = "context_length_exceeded";
            error(enqueue, "400 Bad Request", e.what(), protocol, "context_length_exceeded");
        } catch (const std::invalid_argument& e) {
            failure = "invalid_request";
            error(enqueue, "400 Bad Request", e.what(), protocol);
        } catch (const std::exception& e) {
            if (StallWatchdog::is_fatal_device_error(e.what())) failure = "device_fault";
            latch_device_fault(e);
            error(enqueue, "500 Internal Server Error", e.what(), protocol);
        }
        turn->finish("failed", failure);
    };
    const auto refresh_health_safely = [&] {
        if (fatal_gpu_fault.load(std::memory_order_acquire)) return;
        try {
            refresh_health();
        } catch (const std::exception& e) {
            latch_device_fault(e);
            std::clog << "HTTP health refresh: " << e.what() << '\n';
        } catch (...) {
            std::clog << "HTTP health refresh: unknown exception\n";
        }
    };
    const auto guard_idle_hook = [&](const char* name, std::function<bool()> hook, bool fallback = false)
        -> std::function<bool()> {
        if (!hook) return {};
        return [&, name, hook = std::move(hook), fallback] {
            if (fatal_gpu_fault.load(std::memory_order_acquire)) return fallback;
            try {
                return hook();
            } catch (const std::exception& e) {
                latch_device_fault(e);
                std::clog << "HTTP idle " << name << ": " << e.what() << '\n';
            } catch (...) {
                std::clog << "HTTP idle " << name << ": unknown exception\n";
            }
            refresh_health_safely(); // The hook may have changed state before failing.
            return fallback;
        };
    };
    InferenceQueue::IdleHooks idle_hooks;
    idle_hooks.sleep_seconds = idle.sleep_seconds;
    idle_hooks.unload_seconds = idle.unload_seconds;
    idle_hooks.sleep_idle = guard_idle_hook("sleep", backend.sleep_idle);
    idle_hooks.unload_idle = guard_idle_hook("unload", backend.unload_idle);
    idle_hooks.on_state_change = refresh_health_safely;
    if (backend.lifecycle_state) {
        // On a failed probe, do not attempt that transition on an unknown state.
        idle_hooks.is_sleeping = guard_idle_hook("sleep state", [&] {
            return backend.lifecycle_state() == ServeLifecycleState::Sleeping;
        }, true);
    }
    // A latched fault disables idle deadlines even without a lifecycle probe.
    idle_hooks.is_unloaded = guard_idle_hook("unload state", [&] {
        return backend.lifecycle_state && backend.lifecycle_state() == ServeLifecycleState::Unloaded;
    }, true);
    InferenceQueue queue(std::max<size_t>(64, static_cast<size_t>(std::max(1, backend.slots)) * 4));
    std::promise<void> ready;
    auto startup = ready.get_future();
    std::jthread worker([&](std::stop_token stop) {
        try {
            if (backend.reset_state) backend.reset_state();
            ready.set_value();
        } catch (...) {
            ready.set_exception(std::current_exception());
            return;
        }
        // The queue dispatches fused rows before resuming their individual turns.
        DecodeRound decode;
        if (backend.decode_round) decode = [&](auto rows) {
            if (fatal_gpu_fault.load(std::memory_order_acquire)) return;
            try {
                backend.decode_round(rows);
            } catch (...) {
                const auto error = std::current_exception();
                for (auto* row : rows) row->fused_error = error;
            }
            // Cancellation can retire a row without resuming its coroutine.
            for (auto* row : rows) {
                if (!row->fused_error) continue;
                try {
                    std::rethrow_exception(row->fused_error);
                } catch (const std::exception& e) {
                    latch_device_fault(e);
                } catch (...) {
                    row->fused_error = std::make_exception_ptr(std::runtime_error("Unknown fused decode error"));
                }
            }
        };
        queue.run(stop, static_cast<size_t>(backend.slots), refresh_health_safely, decode, idle_hooks);
    });
    startup.get();

    auto handle = [&](SocketHandle fd, std::stop_token stop, bool monitor_only) {
        if (!set_nonblocking(fd)) return;
        const Write write = [&](std::string_view bytes) { return send_all(fd, bytes, 6s, stop); };
        std::optional<agent::Protocol> protocol;
        try {
            auto req = read_request(fd, protocol, stop);
            if (!req) return;
            if (req->method == "GET" && dashboard.respond(req->path, write)) return;
            if (monitor_only && (req->method != "GET" || (req->path != "/health" &&
                req->path != "/v1/telemetry" && req->path != "/v1/telemetry/stream"))) {
                error(write, "404 Not Found", "Unknown dashboard route");
            } else if (req->method == "OPTIONS") {
                write(std::string("HTTP/1.1 204 No Content\r\nConnection: close\r\n") + cors + "\r\n");
            } else if (req->method == "GET" && req->path == "/health") {
                JsonObject health;
                bool fatal = false;
                {
                    std::lock_guard lock(health_mutex);
                    health = snapshot;
                    fatal = fatal_gpu_fault.load(std::memory_order_acquire);
                    if (fatal) {
                        health["status"] = "error";
                        health["lifecycle"] = "fatal_gpu_error";
                        health["fatal_error"] = fatal_gpu_message;
                    }
                }
                if (backend.live_health_overlay) {
                    backend.live_health_overlay(health);
                    if (fatal) {
                        health["service_ready"] = false;
                        health["warmup_state"] = "error";
                    }
                } else {
                    const bool loaded = !health.count("loaded") ||
                        (health["loaded"].is_bool() && std::get<bool>(health["loaded"].val));
                    const bool sleeping = health.count("sleeping") &&
                        health["sleeping"].is_bool() && std::get<bool>(health["sleeping"].val);
                    health["service_ready"] = !fatal && loaded && !sleeping;
                    health["warmup_state"] = fatal ? "error" : (loaded && !sleeping ? "complete" : "idle");
                }
                const auto ws = watchdog.status();
                health["stalled"] = ws.stalled;
                if (ws.stalled) {
                    health["stall_turn_id"] = static_cast<int64_t>(ws.turn_id);
                    health["stall_phase"] = ws.phase;
                    health["stall_detail"] = ws.detail;
                    health["stall_seconds"] = ws.idle_seconds;
                    if (!fatal) {
                        health["status"] = "stalled";
                        health["service_ready"] = false;
                    }
                }
                reply(write, (fatal || ws.stalled) ? "503 Service Unavailable" : "200 OK", health);
            } else if (req->method == "GET" && req->path == "/v1/telemetry") {
                reply(write, "200 OK", telemetry.snapshot());
            } else if (req->method == "GET" && req->path == "/v1/telemetry/stream") {
                telemetry.stream(fd, stop);
            } else if (req->method == "GET" && req->path == "/v1/models") {
                reply(write, "200 OK", JsonObject{{"object", "list"}, {"data", JsonArray{JsonObject{
                      {"id", model_name}, {"object", "model"}, {"created", int64_t{0}}, {"owned_by", "fusionrt"},
                      {"reasoning", reasoning}, {"behavior", behavior}}}}});
            } else if (req->method == "POST" && http::count_protocol(req->path)) {
                // Size even over-context requests before clients trim history.
                // Never enter the inference queue or wake a lazy model.
                if (!preset_images.empty() && !backend.vision_info)
                    throw std::invalid_argument("Counting preset images requires vision metadata");
                const auto parsed = parse_body(*req);
                const auto prepared = prepare_agent(parsed.as_object(), *protocol, true);
                const auto& rendered = prepared.second;
                const auto count = rendered.images.empty() ? http::encode_prompt(tokenizer, rendered.text).size()
                    : vision_prompt_token_count(*backend.vision_info, tokenizer, rendered.text, rendered.images,
                                                rendered.image_offsets);
                JsonObject result{{"input_tokens", static_cast<int64_t>(count)}};
                if (*protocol == agent::Protocol::responses) result["object"] = "response.input_tokens";
                reply(write, "200 OK", result);
            } else if (req->method == "POST" && (protocol || req->path == "/v1/completions")) {
                if (!reject_faulted(write, protocol)) {
                    auto pipe = std::make_shared<ResponsePipe>();
                    std::shared_ptr<Telemetry::Turn> turn = telemetry.enqueue();
                    const bool queued = queue.try_push({pipe, execute(pipe, std::move(*req), protocol, turn)});
                    if (queued) {
                        pipe->flush(fd, stop);
                        if (pipe->cancelled.load(std::memory_order_relaxed)) queue.discard_cancelled();
                    } else {
                        turn->discard();
                        error(write, "503 Service Unavailable", "Inference queue is full", protocol);
                    }
                }
            } else error(write, "404 Not Found", "Unknown route", protocol);
        } catch (const http::PayloadTooLarge& e) {
            error(write, http::PayloadTooLarge::status, e.what(), protocol);
        } catch (const http::RequestBodyBusy& e) {
            error(write, http::RequestBodyBusy::status, e.what(), protocol);
        } catch (const std::invalid_argument& e) {
            error(write, "400 Bad Request", e.what(), protocol);
        } catch (const std::exception& e) {
            error(write, "500 Internal Server Error", e.what(), protocol);
        }
    };

    struct Connection {
        std::shared_ptr<std::atomic_bool> done;
        std::jthread io;
    };
    std::vector<Connection> connections;
    std::cout << "fusionrt listening on " << host << ':' << port << " max_seq=" << cfg.dense.max_seq_len
              << " backend=" << backend.backend_name << " kv_type=" << initial_kv_dtype << '\n'
              << agent::format_behavior_banner(behavior) << '\n' << std::flush;
    if (behavior.contains("template_warning")) {
        std::clog << "WARNING: " << behavior.at("template_warning").as_string() << '\n' << std::flush;
    }
    if (dashboard.available()) std::cout << "FusionRT dashboard: http://"
        << (monitor.get() == invalid_socket ? host : "127.0.0.1") << ':'
        << (backend.dashboard_port ? backend.dashboard_port : port) << "/dashboard\n" << std::flush;
    if (on_listen) on_listen(port);
    while (!StopHandler::stopping.load(std::memory_order_relaxed) && !shutdown.stop_requested()) {
        std::erase_if(connections, [](const auto& connection) { return connection.done->load(std::memory_order_acquire); });
        const int incoming = incoming_listener(listener.get(), monitor.get(), 100);
        if (incoming < 0 && !would_block()) throw std::runtime_error("HTTP listener wait failed");
        if (incoming <= 0) continue;
        const bool monitor_only = incoming == 2;
        Socket client(accept(monitor_only ? monitor.get() : listener.get(), nullptr, nullptr));
        if (client.get() == invalid_socket) continue;
        const size_t max_connections = std::max<size_t>(
            128, (static_cast<size_t>(std::max(1, backend.slots)) + queue.max_pending()) * 2);
        if (connections.size() >= max_connections) {
            if (set_nonblocking(client.get())) {
                const Write write = [&](std::string_view bytes) {
                    return send_all(client.get(), bytes, Clock::now() + 10ms, shutdown);
                };
                error(write, "503 Service Unavailable", "Too many connections");
            }
            continue;
        }
        auto done = std::make_shared<std::atomic_bool>(false);
        connections.push_back({done, std::jthread([&, done, monitor_only, client = std::move(client)](std::stop_token stop) {
            handle(client.get(), stop, monitor_only);
            done->store(true, std::memory_order_release);
        })});
    }
    for (auto& connection : connections) connection.io.request_stop();
    worker.request_stop();
    connections.clear();
}

#ifdef FUSIONRT_ENABLE_CUDA
void serve_http(CudaContext& ctx, FusionModel& model, const BpeTokenizer& tokenizer,
                const std::string& model_name, const std::string& host, int port, std::optional<bool> graph,
                const VisionEncoder* vision, std::span<const Image> preset_images, ServeSpeculation speculation,
                std::stop_token shutdown, bool block_diffusion, CudaServeLifecycle lifecycle) {
    http::serve_cuda_http(ctx, model, tokenizer, model_name, host, port, graph, vision, preset_images,
                          speculation, shutdown, block_diffusion, std::move(lifecycle), {});
}

void http::serve_cuda_http(CudaContext& ctx, FusionModel& model, const BpeTokenizer& tokenizer,
                           const std::string& model_name, const std::string& host, int port, std::optional<bool> graph,
                           const VisionEncoder* vision, std::span<const Image> preset_images, ServeSpeculation speculation,
                           std::stop_token shutdown, bool block_diffusion, CudaServeLifecycle lifecycle,
                           const std::function<void(int)>& on_listen) {
    const auto& cfg = model.config();
    const bool vision_configured = vision != nullptr || static_cast<bool>(lifecycle.vision);
    std::vector<CachedVisionImage> image_cache;
    if (block_diffusion && (!cfg.block_diffusion.block_size || vision_configured || speculation.enabled()))
        throw std::invalid_argument("Block diffusion serving requires Clover preview weights without images or speculation");
    if (!block_diffusion && model.num_slots() == 1) model.enable_secondary_cache_slot(true);
    ServeBackend backend{};
    backend.backend_name = "cuda";
    backend.dashboard_port = lifecycle.dashboard_port;
    backend.behavior = lifecycle.behavior;
    backend.on_turn_complete = lifecycle.on_turn_complete;
    backend.device_name = ctx.info().name;
    backend.max_context = model.cuda_is_loaded() ? std::min(cfg.dense.max_seq_len, model.cuda_max_active_tokens())
                                                 : cfg.dense.max_seq_len;
    backend.active_max_context = [&] {
        return model.cuda_is_loaded() ? std::min(model.config().dense.max_seq_len, model.cuda_max_active_tokens())
                                      : model.config().dense.max_seq_len;
    };
    backend.diffusion_block = block_diffusion ? cfg.block_diffusion.block_size : 0;
    backend.lifecycle_state = [&] {
        return !model.cuda_is_loaded() ? ServeLifecycleState::Unloaded
             : model.cuda_is_sleeping() ? ServeLifecycleState::Sleeping
                                        : ServeLifecycleState::Ready;
    };
    backend.ensure_loaded = [&]() -> bool {
        if (!model.cuda_is_loaded()) {
            if (!lifecycle.on_load) throw std::runtime_error("Model is unloaded and no loader was provided");
            lifecycle.on_load();
            return true;
        }
        if (model.cuda_is_sleeping()) {
            if (model.wake_cuda(ctx)) return true;
        }
        return false;
    };
    backend.sleep_idle = [&]() -> bool {
        if (!model.cuda_is_loaded() || model.cuda_is_sleeping()) return false;
        image_cache.clear();
        model.sleep_cuda(ctx);
        return model.cuda_is_sleeping();
    };
    backend.unload_idle = [&]() -> bool {
        if (!model.cuda_is_loaded()) return false;
        image_cache.clear();
        model.unload_cuda(ctx);
        if (lifecycle.on_unload) lifecycle.on_unload();
        return !model.cuda_is_loaded();
    };
    backend.generate = [&](const auto& prompt, int limit, auto& stats, GenerationOptions options) {
        options.block_diffusion = block_diffusion;
        if (block_diffusion) options.reuse_prefix = false;
        options.warn_on_graph_fallback = graph.value_or(false);
        model.generate_cuda(ctx, prompt, limit, true, graph.value_or(model.recommended_cuda_graph()),
                            &stats, false, 0, -1, options);
    };
    // These paths currently own turn-wide scratch/trace state. Keep them on the existing exclusive path.
    if (model.num_slots() > 1 && !block_diffusion && !speculation.enabled() && !ctx.moe_route_trace) {
        backend.slots = model.num_slots();
        backend.begin = [&](const auto& prompt, int limit, auto& stats, GenerationOptions options) {
            options.warn_on_graph_fallback = graph.value_or(false);
            return model.serve_cuda_steps(ctx, prompt, limit, graph.value_or(model.recommended_cuda_graph()),
                                          stats, std::move(options));
        };
        const char* disable_fusion = std::getenv("FUSIONRT_DISABLE_FUSED_CB");
        if ((!disable_fusion || std::string_view(disable_fusion) != "1") &&
            (!model.cuda_is_loaded() || model.can_serve_cuda_decode_batch())) {
            backend.decode_round = [&](auto items) {
                if (model.can_serve_cuda_decode_batch()) model.serve_cuda_decode_batch(ctx, items);
            };
        }
    } else if (model.num_slots() > 1) {
        std::clog << "serve: --slots " << model.num_slots()
                  << " requested, but continuous batching is disabled while "
                  << (block_diffusion ? "block diffusion" :
                      speculation.enabled() ? "speculative decoding" : "MoE route tracing")
                  << " is active; serializing requests on 1 scheduler slot\n";
    }
    if (vision_configured) {
        // The active encoder can be released on idle while HTTP workers count inputs.
        if (lifecycle.vision_info) backend.vision_info = *lifecycle.vision_info;
        else if (vision) backend.vision_info = vision->info();
        backend.encode_vision = [&, vision](auto text, auto images, auto offsets, int context) {
            const VisionEncoder* active_vision = lifecycle.vision ? lifecycle.vision() : vision;
            if (!active_vision) throw std::runtime_error("Vision encoder is not loaded");
            const auto cache_verified = align_vision_cache(image_cache, *active_vision, images);
            auto prompt = encode_vision_prompt(ctx, *active_vision, tokenizer, text, images, offsets, context,
                                               model.cuda_transient_vision_reserve_bytes(), image_cache, &model,
                                               cache_verified);
            return ServePrompt{std::move(prompt.tokens), std::move(prompt.inputs_embeds), std::move(prompt.images)};
        };
    }
    if (lifecycle.draft) {
        backend.active_speculation = [&, speculation] {
            ServeSpeculation current = speculation;
            current.draft = lifecycle.draft();
            return current;
        };
    }
    backend.validate_capacity = [&](int tokens) { model.validate_cuda_kv_capacity(tokens); };
    backend.resident_experts = [&] {
        int total = 0;
        for (const auto& layer : model.moe_layers()) total += layer.cfg.gpu_resident_experts;
        return total;
    };
    backend.reset_state = [&] { FUSIONRT_CUDA_CHECK(cudaSetDevice(ctx.info().device_id)); };
    backend.health = [&] {
        const bool loaded = model.cuda_is_loaded();
        const int active_tokens = loaded ? model.cuda_max_active_tokens() : model.config().dense.max_seq_len;
        const auto mem = loaded ? model.cuda_cache_memory() : ModelMemory{};
        auto health = http::health_body(model_name, model.config(), model.num_slots(), active_tokens, mem);
        health["loaded"] = loaded;
        health["sleeping"] = loaded && model.cuda_is_sleeping();
        // Lazy startup registers a callback before the executor can check the architecture.
        health["fused_decode_enabled"] = loaded && backend.decode_round && model.can_serve_cuda_decode_batch();
        if (loaded) health["graph_enabled"] = graph.value_or(model.recommended_cuda_graph());
        health["kv_dtype_requested"] = ctx.requested_kv_dtype() ? dtype_name(*ctx.requested_kv_dtype()) : "auto";
        health["kv_dtype"] = dtype_name(loaded ? model.cuda_kv_dtype() : ctx.kv_dtype());
        if (const auto placement = model.cuda_placement()) {
            health["placement"] = cuda_placement_json(*placement);
            health["host_kv_budget_bytes"] = static_cast<int64_t>(placement->host_kv_budget_bytes);
            health["host_checkpoint_budget_bytes"] = static_cast<int64_t>(placement->host_checkpoint_budget_bytes);
            if (placement->moe_window_bytes > 0) {
                health["moe_window_bytes"] = static_cast<int64_t>(placement->moe_window_bytes);
                health["moe_windows"] = placement->moe_windows;
            }
            if (placement->moe_pcie_frac >= 0.0) health["moe_pcie_frac"] = placement->moe_pcie_frac;
        }
        health["borrowed_expert_bytes"] = static_cast<int64_t>(loaded ? model.cuda_borrowed_expert_bytes() : 0);
        int full_gpu = 0, resident = 0, slabs = 0;
        if (loaded) {
            for (const auto& layer : model.moe_layers()) {
                full_gpu += layer.cfg.gpu_resident_experts == layer.cfg.num_experts;
                resident += layer.cfg.gpu_resident_experts;
                slabs += layer.borrowed_gate_up_w.data != nullptr;
            }
        }
        health["full_gpu_expert_layers"] = full_gpu;
        health["gpu_resident_experts"] = resident;
        health["borrowed_expert_slabs"] = slabs;
        health["kv_vram_budget_bytes"] = static_cast<int64_t>(mem.kv_vram_budget_bytes);
        health["kv_page_ins"] = static_cast<int64_t>(mem.kv_page_ins);
        health["kv_page_outs"] = static_cast<int64_t>(mem.kv_page_outs);
        health["nvme_kv_bytes"] = static_cast<int64_t>(mem.nvme_kv_bytes);
        health["nvme_kv_pages"] = mem.nvme_kv_pages;
        health["nvme_kv_budget_bytes"] = static_cast<int64_t>(mem.nvme_kv_budget_bytes);
        health["archived_slots"] = static_cast<int64_t>(mem.archived_slots);
        health["disk_prefix"] = JsonObject{
            {"enabled", mem.disk_prefix.enabled},
            {"attempts", static_cast<int64_t>(mem.disk_prefix.attempts)},
            {"hits", static_cast<int64_t>(mem.disk_prefix.hits)},
            {"restored_tokens", static_cast<int64_t>(mem.disk_prefix.restored_tokens)}};
        health["device_profile"] = device_profile_json(ctx.device_profile());
        health["process_ram_bytes"] = static_cast<int64_t>(elastic_host::process_working_set_bytes());
        return health;
    };
    const auto warmup_json = [](const CudaWarmupStatus& w) {
        const double progress = (w.pinned_l2_target_slots > 0)
            ? std::clamp(static_cast<double>(w.pinned_l2_slots) / static_cast<double>(w.pinned_l2_target_slots), 0.0, 1.0)
            : (w.complete ? 1.0 : 0.0);
        return JsonObject{
            {"complete", w.complete},
            {"pinned_l2_enabled", w.pinned_l2_enabled},
            {"pinned_l2_active", w.pinned_l2_active},
            {"pinned_l2_slots", w.pinned_l2_slots},
            {"pinned_l2_target_slots", w.pinned_l2_target_slots},
            {"pinned_l2_bytes", static_cast<int64_t>(w.pinned_l2_bytes)},
            {"pinned_l2_target_bytes", static_cast<int64_t>(w.pinned_l2_target_bytes)},
            {"progress", progress},
        };
    };
    backend.request_warmup = [&model, warmup_json] {
        const auto w = model.cuda_warmup_status();
        return w.pinned_l2_enabled ? warmup_json(w) : JsonObject{};
    };
    backend.live_health_overlay = [&model, warmup_json](JsonObject& health) {
        const auto w = model.cuda_warmup_status();
        const bool loaded = health.count("loaded") && health["loaded"].is_bool() && std::get<bool>(health["loaded"].val);
        const bool sleeping = health.count("sleeping") && health["sleeping"].is_bool() && std::get<bool>(health["sleeping"].val);
        const bool service_ready = loaded && !sleeping;
        health["service_ready"] = service_ready;
        const char* warmup_state = !service_ready ? "idle" : (w.pinned_l2_active ? "warming" : "complete");
        health["warmup_state"] = warmup_state;
        health["warmup"] = warmup_json(w);
        health["process_ram_bytes"] = static_cast<int64_t>(elastic_host::process_working_set_bytes());
        {
            const auto slots_summary = layered_trunk_graph_slots_snapshot();
            if (!slots_summary.empty()) {
                JsonObject graph_slots;
                for (const auto& s : slots_summary) {
                    graph_slots[std::to_string(s.width)] = JsonObject{
                        {"ready", s.ready},
                        {"headroom_denied", s.headroom_denied},
                        {"capture_failed", s.capture_failed},
                    };
                }
                health["graph_slots"] = std::move(graph_slots);
            }
        }
        if (auto it = health.find("placement"); it != health.end() && it->second.is_object()) {
            auto& placement = std::get<JsonObject>(it->second.val);
            if (placement.count("moe_global_arena")) {
                const int64_t base_pinned = placement.count("l2_pinned_bytes") ? placement["l2_pinned_bytes"].as_int() : 0;
                const int64_t base_spill = placement.count("expert_ssd_spill_bytes") ? placement["expert_ssd_spill_bytes"].as_int() : 0;
                const int64_t live_pinned = static_cast<int64_t>(w.pinned_l2_bytes);
                placement["l2_pinned_bytes"] = base_pinned + live_pinned;
                placement["l2_pinned_slots"] = w.pinned_l2_slots;
                placement["l2_pinned_target_slots"] = w.pinned_l2_target_slots;
                placement["l2_pinned_target_bytes"] = static_cast<int64_t>(w.pinned_l2_target_bytes);
                placement["expert_ssd_spill_bytes"] = std::max<int64_t>(0, base_spill - live_pinned);
            }
        }
    };
    http::serve_backend_http(backend, cfg, tokenizer, model_name, host, port, preset_images, speculation, shutdown,
                             on_listen, lifecycle.idle);
}
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
void serve_http(VkContext& ctx, FusionModel& model, const BpeTokenizer& tokenizer,
                const std::string& model_name, const std::string& host, int port,
                const VulkanVisionEncoder* vision, std::span<const Image> preset_images,
                ServeSpeculation speculation, std::stop_token shutdown, int dashboard_port,
                ServeBehaviorDefaults behavior) {
    if (!speculation.dflash2_checkpoint.empty())
        throw std::invalid_argument("DFlash2 speculative decoding requires CUDA");
    if (const int slots = model.vulkan_cache_info().slots; slots > 1) {
        std::clog << "serve: --slots " << slots
                  << " requested on Vulkan; continuous batching requires CUDA, serializing requests on 1 scheduler slot\n";
    }
    const auto& cfg = model.config();
    ServeBackend backend{};
    backend.backend_name = "vulkan";
    backend.dashboard_port = dashboard_port;
    backend.behavior = std::move(behavior);
    backend.device_name = ctx.info().name;
    backend.max_context = cfg.dense.max_seq_len;
    backend.generate = [&](const auto& prompt, int limit, auto& stats, const GenerationOptions& options) {
        model.generate_vulkan(ctx, prompt, limit, &stats, false, 0, -1, options);
    };
    if (vision) backend.vision_info = vision->info();
    if (vision) backend.encode_vision = [&](auto text, auto images, auto offsets, int context) {
        auto prompt = encode_vision_prompt_vulkan(ctx, *vision, tokenizer, text, images, offsets, context);
        ServePrompt result;
        result.tokens = std::move(prompt.tokens);
        result.inputs_embeds = std::move(prompt.inputs_embeds);
        return result;
    };
    backend.reset_state = [&] { model.reset_kv_and_state_vulkan(ctx); };
    backend.health = [&] {
        const auto cache = model.vulkan_cache_info();
        auto health = http::health_body(model_name, cfg, cache.slots, backend.max_context, cache.memory);
        health["loaded"] = true;
        health["kv_dtype_requested"] = ctx.kv_dtype() ? dtype_name(*ctx.kv_dtype()) : "auto";
        health["kv_dtype"] = cache.dtype ? dtype_name(*cache.dtype) : "none";
        health["device_profile"] = device_profile_json(ctx.device_profile());
        return health;
    };
    http::serve_backend_http(backend, cfg, tokenizer, model_name, host, port, preset_images, speculation, shutdown);
}
#endif

}  // namespace fusionrt
