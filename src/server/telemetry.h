#pragma once

#include "http_transport.h"
#include "fusionrt/json.h"
#include "fusionrt/model_types.h"

#include <array>
#include <list>
#include <memory>
#include <optional>

namespace fusionrt::http {

void append_draft_window(JsonObject& out, const GenerationStats& stats);
void append_prefix_reuse(JsonObject& out, GenerationStats::PrefixReuse prefix);

// Per-server, content-free accounting. The inference thread publishes only
// counters. JSON encoding, event delivery and slow clients stay on IO threads.
class Telemetry {
    struct Row;
public:
    class Turn {
    public:
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;
        ~Turn();
        uint64_t id() const;
        void prepare();
        void vision();
        void record_warmup(JsonObject snapshot);
        void append_warmup(JsonObject& out) const;
        void configure(const char* mode, const JsonObject& reasoning = {}, const JsonObject& sampling = {});
        void prefill(int prompt);
        void progress(int cached, int done, double partial);
        void prefilled(int prompt, int cached, int resident);
        void token(const GenerationStats& live, int resident = -1);
        void result(const GenerationStats& stats, int reasoning_tokens);
        void finish(const char* phase, const char* error_category = nullptr);
        // Remove an unadmitted turn (e.g. 503 queue_full) without counting it as finished/cancelled.
        void discard();
    private:
        friend class Telemetry;
        Turn(Telemetry& owner, std::list<Row>::iterator row) : owner_(owner), row_(row) {}
        Telemetry& owner_;
        std::list<Row>::iterator row_;
        bool finished_ = false;
    };

    std::unique_ptr<Turn> enqueue();
    void set_lifecycle(std::string_view state);
    JsonObject snapshot() const;
    void stream(SocketHandle fd, std::stop_token stop) const;

private:
    using Time = Clock::time_point;
    struct Sample { Time at{}; int tokens = 0; };
    struct Row {
        uint64_t id = 0;
        const char* phase = "queued";
        const char* failure_phase = nullptr;
        const char* error_category = nullptr;
        const char* mode = "none";
        std::shared_ptr<const JsonObject> reasoning;
        std::shared_ptr<const JsonObject> sampling, warmup;
        Time admitted = Clock::now(), started{}, prefill{}, decoded{}, first{}, end{};
        int prompt = -1, cached = -1, done = 0, generated = 0;
        double partial = 0;
        // Anchors for a short sliding rate window. No per-token allocations.
        std::array<Sample, 12> anchors{};
        size_t cursor = 0;
        int reasoning_tokens = 0;
        int resident = -1;
        int proposed = 0, accepted = 0;
        bool graph = false;
        std::shared_ptr<const GenerationStats> stats;
        JsonObject json(Time now) const;
    };
    JsonObject snapshot(std::optional<uint64_t>& seen, bool& busy, uint64_t& epoch) const;
    const std::string instance_ = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    std::string lifecycle_ = "ready";
    mutable std::mutex mutex_;
    mutable std::condition_variable_any changed_;
    uint64_t last_id_ = 0, revision_ = 0, epoch_ = 0;
    struct Totals {
        int64_t completed = 0, finished = 0, prompt = 0, cached = 0, generated = 0, first_count = 0;
        double first_ms = 0, prefill_ms = 0, decode_ms = 0, prefill_work = 0, decode_work = 0;
    } totals_;
    std::list<Row> active_, recent_;
};

} // namespace fusionrt::http
