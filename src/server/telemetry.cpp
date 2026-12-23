#include "telemetry.h"

#include <algorithm>
#include <chrono>
#include <string_view>
#include <utility>
#include <vector>

namespace fusionrt::http {
using namespace std::chrono_literals;

namespace {
double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

const char* draft_fallback_name(DraftFallback reason) {
    switch (reason) {
        case DraftFallback::state_not_rewindable: return "state_not_rewindable";
        case DraftFallback::no_proposals: return "no_proposals";
        case DraftFallback::context_limit: return "draft_context_limit";
        case DraftFallback::kv_capacity: return "draft_kv_capacity";
        case DraftFallback::insufficient_scratch: return "insufficient_scratch";
        default: return "";
    }
}
}

void append_prefix_reuse(JsonObject& out, GenerationStats::PrefixReuse prefix) {
    if (prefix.common < 0) return;
    out["prefix_common_tokens"] = prefix.common;
    out["prefix_restore_gap_tokens"] = prefix.gap();
}

void append_draft_window(JsonObject& out, const GenerationStats& stats) {
    if (stats.draft_window_expected_tokens <= 0) return;
    out["draft_window_tokens"] = stats.draft_window_tokens;
    out["draft_window_expected_tokens"] = stats.draft_window_expected_tokens;
}

namespace {
double ns_to_ms(uint64_t ns) {
    return static_cast<double>(ns) / 1e6;
}

void append_graph_and_transition(JsonObject& out, const GenerationStats& stats) {
    out["cuda_graph_partial_fallback"] = stats.cuda_graph_partial_fallback;
    out["cuda_graph_eager_fallback_steps"] = stats.cuda_graph_eager_fallback_steps;
    if (!stats.cuda_graph_fallback_reason.empty()) {
        out["cuda_graph_fallback_reason"] = stats.cuda_graph_fallback_reason;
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
        out["cuda_graph_widths"] = std::move(widths);
    }
    const auto& tp = stats.transition_profile;
    if (tp.has_activity()) {
        out["transition_profile"] = JsonObject{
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
}
} // namespace

void Telemetry::set_lifecycle(std::string_view state) {
    std::lock_guard lock(mutex_);
    if (lifecycle_ == state) return;
    lifecycle_ = state;
    // Sleeping and unloading have no completed request to wake idle SSE clients.
    ++revision_;
    ++epoch_;
    changed_.notify_all();
}

std::unique_ptr<Telemetry::Turn> Telemetry::enqueue() {
    std::lock_guard lock(mutex_);
    auto row = active_.emplace(active_.end());
    row->id = ++last_id_;
    ++epoch_;
    changed_.notify_all();
    return std::unique_ptr<Turn>(new Turn(*this, row));
}

Telemetry::Turn::~Turn() {
    // The queue can discard a disconnected coroutine before its first step.
    if (!finished_) finish("cancelled");
}

uint64_t Telemetry::Turn::id() const { return row_->id; }

void Telemetry::Turn::prepare() {
    std::lock_guard lock(owner_.mutex_);
    row_->started = Clock::now();
    row_->phase = "preparing";
}

void Telemetry::Turn::record_warmup(JsonObject snapshot) {
    if (snapshot.empty()) return;
    std::lock_guard lock(owner_.mutex_);
    row_->warmup = std::make_shared<const JsonObject>(std::move(snapshot));
}

void Telemetry::Turn::append_warmup(JsonObject& out) const {
    if (row_->warmup) out["warmup_at_start"] = *row_->warmup;
}

void Telemetry::Turn::vision() {
    std::lock_guard lock(owner_.mutex_);
    row_->phase = "vision";
}

void Telemetry::Turn::configure(const char* mode, const JsonObject& reasoning, const JsonObject& sampling) {
    std::lock_guard lock(owner_.mutex_);
    row_->mode = mode;
    if (!reasoning.empty()) row_->reasoning = std::make_shared<const JsonObject>(reasoning);
    if (!sampling.empty()) row_->sampling = std::make_shared<const JsonObject>(sampling);
}

void Telemetry::Turn::prefill(int prompt) {
    std::lock_guard lock(owner_.mutex_);
    row_->prompt = prompt;
    row_->phase = "prefill";
    row_->prefill = Clock::now();
}

void Telemetry::Turn::progress(int cached, int done, double partial) {
    std::lock_guard lock(owner_.mutex_);
    row_->cached = cached;
    row_->done = done;
    row_->partial = partial;
}

void Telemetry::Turn::prefilled(int prompt, int cached, int resident) {
    std::lock_guard lock(owner_.mutex_);
    row_->prompt = prompt;
    row_->cached = cached;
    row_->done = prompt - cached;
    row_->resident = resident;
    row_->partial = 0;
    row_->decoded = Clock::now();
    row_->phase = "decode";
}

void Telemetry::Turn::token(const GenerationStats& live, int resident) {
    const auto now = Clock::now();
    std::lock_guard lock(owner_.mutex_);
    auto& r = *row_;
    if (!r.generated) {
        r.first = now;
        r.phase = "decode";
    }
    if (resident >= 0) r.resident = resident;
    r.graph |= live.used_cuda_graph;
    r.proposed = live.spec_proposed;
    r.accepted = live.spec_accepted;
    ++r.generated;
    if (r.generated == 1 || now - r.anchors[r.cursor].at >= 50ms) {
        r.cursor = (r.cursor + 1) % r.anchors.size();
        r.anchors[r.cursor] = {now, r.generated};
    }
}

void Telemetry::Turn::result(const GenerationStats& stats, int reasoning_tokens) {
    std::lock_guard lock(owner_.mutex_);
    row_->graph |= stats.used_cuda_graph;
    row_->stats = std::make_shared<const GenerationStats>(stats);
    row_->reasoning_tokens = reasoning_tokens;
}

void Telemetry::Turn::finish(const char* phase, const char* error_category) {
    if (finished_) return;
    std::lock_guard lock(owner_.mutex_);
    row_->end = Clock::now();
    if (std::string_view(phase) == "failed") {
        row_->failure_phase = row_->phase;
        row_->error_category = error_category;
    }
    row_->phase = phase;
    auto& totals = owner_.totals_;
    ++totals.finished;
    if (std::string_view(phase) == "completed") {
        ++totals.completed;
        if (row_->cached >= 0 && row_->cached <= row_->prompt) {
            totals.prompt += row_->prompt;
            totals.cached += row_->cached;
        }
        if (row_->first != Time{}) {
            totals.first_ms += ms(row_->first - row_->admitted);
            ++totals.first_count;
        }
        const auto& stats = row_->stats;
        totals.generated += stats ? stats->generated_tokens : row_->generated;
        if (stats && stats->prefilled_tokens > 0 && stats->prefill_ms > 0) {
            totals.prefill_ms += stats->prefill_ms;
            totals.prefill_work += stats->prefill_tok_per_s * stats->prefill_ms;
        }
        if (stats && stats->generated_tokens > 1 && stats->decode_ms > 0) {
            totals.decode_ms += stats->decode_ms;
            totals.decode_work += stats->decode_tok_per_s * stats->decode_ms;
        }
    }
    owner_.recent_.splice(owner_.recent_.begin(), owner_.active_, row_);
    if (owner_.recent_.size() > 50) owner_.recent_.pop_back();
    finished_ = true;
    ++owner_.revision_;
    ++owner_.epoch_;
    owner_.changed_.notify_all();
}

void Telemetry::Turn::discard() {
    if (finished_) return;
    std::lock_guard lock(owner_.mutex_);
    owner_.active_.erase(row_);
    finished_ = true;
    ++owner_.epoch_;
    owner_.changed_.notify_all();
}

JsonObject Telemetry::Row::json(Time now) const {
    const auto at = end == Time{} ? now : end;
    JsonObject out{{"id", static_cast<int64_t>(id)}, {"phase", phase}, {"elapsed_ms", ms(at - admitted)},
                   {"queue_ms", ms((started == Time{} ? at : started) - admitted)}, {"generated_tokens", generated},
                   {"speculative_mode", mode}};
    if (failure_phase) out["failure_phase"] = failure_phase;
    if (error_category) out["error_category"] = error_category;
    if (reasoning) out["reasoning"] = *reasoning;
    if (warmup) out["warmup_at_start"] = *warmup;
    if (sampling) out["sampling"] = *sampling;
    if (resident >= 0) out["gpu_resident_experts"] = resident;
    if (first != Time{}) out["first_token_ms"] = ms(first - admitted);
    if (prefill != Time{}) {
        out["prompt_tokens"] = prompt;
        out["prepare_ms"] = ms(prefill - started);
        const double duration = ms((decoded == Time{} ? at : decoded) - prefill);
        out["prefill_ms"] = duration;
        if (cached >= 0) {
            out["cached_tokens"] = cached;
            out["prefilled_tokens"] = done;
            const auto fresh = prompt - cached;
            const auto rows = done + partial;
            if (fresh > 0) out["prefill_progress"] = std::clamp(rows / fresh, 0., 1.);
            if (partial > 0) out["prefill_partial"] = true;
            if (rows > 0 && duration > 0) out["prefill_tok_s"] = 1000. * rows / duration;
        }
    }
    if (first != Time{}) {
        out["decode_ms"] = ms(at - first);
        if (graph) out["cuda_graph"] = true;
        if (proposed > 0) {
            out["speculative_active"] = true;
            out["spec_proposed"] = proposed;
            out["spec_accepted"] = accepted;
        }
        // Use confirmed output tokens, not draft guesses, UTF-8 fragments or
        // SSE packets. Average across bursts from a single verification step.
        const Sample* base = &anchors[cursor];
        for (const auto& sample : anchors)
            if (sample.tokens && at - sample.at <= 550ms && sample.at < base->at) base = &sample;
        if (generated > 1 && at - base->at >= 20ms)
            out["decode_tok_s"] = 1000. * (generated - base->tokens) / ms(at - base->at);
    }
    if (stats) {
        const auto& s = *stats;
        out["reasoning_tokens"] = reasoning_tokens;
        out["generated_tokens"] = s.generated_tokens;
        out["speculative_active"] = s.speculative_active;
        out["spec_proposed"] = s.spec_proposed;
        out["spec_accepted"] = s.spec_accepted;
        const char* fallback = draft_fallback_name(s.draft_fallback);
        const char* disabled_reason = "";
        if (!s.speculative_active) {
            if (*fallback) disabled_reason = fallback;
            else if (std::string_view(mode) == "none") disabled_reason = "disabled";
            else if (s.generated_tokens <= 1) disabled_reason = "single_token";
            else disabled_reason = "not_activated";
        }
        out["speculative_disabled_reason"] = disabled_reason;
        if (std::string_view(mode) == "draft" || s.draft_cached_tokens > 0 ||
            s.draft_prefilled_tokens > 0 || s.draft_prefill_ms > 0.0 || s.draft_cutoff_position > 0) {
            out["draft_cached_tokens"] = s.draft_cached_tokens;
            out["draft_prefilled_tokens"] = s.draft_prefilled_tokens;
            out["draft_prefill_ms"] = s.draft_prefill_ms;
            if (s.draft_cutoff_position) {
                out["draft_cutoff_position"] = s.draft_cutoff_position;
                out["draft_cutoff_reason"] = fallback;
            }
        }
        if (s.prefix_prepare_ms > 0.0) out["prefix_prepare_ms"] = s.prefix_prepare_ms;
        append_prefix_reuse(out, s.prefix_reuse);
        append_draft_window(out, s);
        out["cuda_graph"] = graph;
        append_graph_and_transition(out, s);
        out["fused_decode_steps"] = s.fused_decode_steps;
        if (s.total_expert_routes) {
            out["total_expert_routes"] = s.total_expert_routes;
            out["vram_hit_routes"] = s.vram_hit_routes;
            out["pcie_hit_routes"] = s.pcie_hit_routes;
            out["cpu_fallback_routes"] = s.cpu_fallback_routes;
        }
        out.erase("prefill_tok_s");
        if (s.prefill_ms > 0) {
            out["prefill_ms"] = s.prefill_ms;
            out["prefilled_tokens"] = s.prefilled_tokens;
            if (s.prefilled_tokens > 0) out["prefill_tok_s"] = s.prefill_tok_per_s;
        }
        out.erase("decode_tok_s");
        if (s.generated_tokens > 1 && s.decode_ms > 0) {
            out["decode_ms"] = s.decode_ms;
            out["decode_tok_s"] = s.decode_tok_per_s;
        } else {
            out.erase("decode_ms");
        }
    }
    return out;
}

JsonObject Telemetry::snapshot(std::optional<uint64_t>& seen, bool& busy, uint64_t& epoch) const {
    std::vector<Row> live, history;
    std::string lifecycle;
    bool include;
    Totals totals;
    Time now;
    {
        std::lock_guard lock(mutex_);
        now = Clock::now();
        lifecycle = lifecycle_;
        busy = !active_.empty();
        live.assign(active_.begin(), active_.end());
        include = seen != revision_;
        if (include) history.assign(recent_.begin(), recent_.end());
        if (include) totals = totals_;
        seen = revision_;
        epoch = epoch_;
    }
    JsonArray active;
    for (const auto& row : live) active.emplace_back(row.json(now));
    JsonObject data{{"instance", instance_}, {"lifecycle", std::move(lifecycle)}, {"active", std::move(active)}};
    if (include) {
        JsonObject summary{{"completed", totals.completed}, {"finished", totals.finished},
                           {"prompt", totals.prompt}, {"cached", totals.cached}, {"generated", totals.generated}};
        if (totals.first_count) summary["first_ms"] = totals.first_ms / static_cast<double>(totals.first_count);
        if (totals.prefill_ms > 0) summary["prefill"] = totals.prefill_work / totals.prefill_ms;
        if (totals.decode_ms > 0) summary["decode"] = totals.decode_work / totals.decode_ms;
        data["totals"] = std::move(summary);
        JsonArray recent;
        for (const auto& row : history) recent.emplace_back(row.json(now));
        data["recent"] = std::move(recent);
    }
    return data;
}

JsonObject Telemetry::snapshot() const {
    bool busy = false;
    uint64_t epoch = 0;
    std::optional<uint64_t> seen;
    return snapshot(seen, busy, epoch);
}

void Telemetry::stream(SocketHandle fd, std::stop_token stop) const {
    auto send = [&](std::string_view bytes) { return send_all(fd, bytes, Clock::now() + 2s, stop); };
    if (!send("HTTP/1.1 200 OK\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
              "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
              "Content-Type: text/event-stream\r\nCache-Control: no-store\r\n"
              "X-Accel-Buffering: no\r\nConnection: close\r\n\r\nretry: 1000\n\n")) return;
    std::optional<uint64_t> seen;
    uint64_t epoch = 0;
    bool busy = true;
    auto sent = Clock::now();
    while (!stop.stop_requested() && !disconnected(fd)) {
        const auto data = snapshot(seen, busy, epoch);
        if (busy || data.contains("recent")) {
            if (!send("data: " + JsonValue(data).dump(0) + "\n\n")) return;
            sent = Clock::now();
        } else if (Clock::now() - sent >= 10s) {
            if (!send(": heartbeat\n\n")) return;
            sent = Clock::now();
        }
        std::unique_lock lock(mutex_);
        changed_.wait_for(lock, stop, busy ? 100ms : 1s, [&] { return epoch_ != epoch; });
    }
}

} // namespace fusionrt::http
