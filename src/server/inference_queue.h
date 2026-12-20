#pragma once

#include "http_transport.h"
#include "fusionrt/models.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <coroutine>
#include <exception>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace fusionrt::http {

struct InferenceYield {
    GenerationProgress progress;
    GenerationBatchItem* batch_item = nullptr;
};
using DecodeRound = std::function<void(std::span<GenerationBatchItem* const>)>;

// Suspended HTTP handlers retain their parser, UTF-8/stop buffers and backend step.
// They are resumed and (once started) destroyed only on the inference worker.
class InferenceTask {
public:
    struct promise_type {
        InferenceYield step{GenerationProgress::more};
        std::exception_ptr error;
        InferenceTask get_return_object() { return InferenceTask(Handle::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(InferenceYield next) noexcept { step = next; return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };

    InferenceTask() = default;
    ~InferenceTask() { if (task_) task_.destroy(); }
    InferenceTask(const InferenceTask&) = delete;
    InferenceTask(InferenceTask&& rhs) noexcept : task_(std::exchange(rhs.task_, {})) {}
    InferenceTask& operator=(InferenceTask&& rhs) noexcept {
        if (this != &rhs) {
            if (task_) task_.destroy();
            task_ = std::exchange(rhs.task_, {});
        }
        return *this;
    }
    InferenceYield advance() {
        task_.resume();
        if (task_.promise().error) std::rethrow_exception(task_.promise().error);
        return task_.done() ? InferenceYield{GenerationProgress::done} : task_.promise().step;
    }

private:
    using Handle = std::coroutine_handle<promise_type>;
    explicit InferenceTask(Handle task) : task_(task) {}
    Handle task_{};
};

class InferenceQueue {
public:
    explicit InferenceQueue(size_t max_pending = 64)
        : max_pending_(std::max<size_t>(1, max_pending)) {}

    size_t max_pending() const noexcept { return max_pending_; }

    struct Job {
        std::shared_ptr<ResponsePipe> pipe;
        InferenceTask task;
        GenerationBatchItem* batch_item = nullptr;
    };

    bool try_push(Job job) {
        std::lock_guard lock(mutex_);
        discard_cancelled_locked();
        if (pending_.size() >= max_pending_) return false;
        pending_.push_back(std::move(job));
        ready_.notify_one();
        return true;
    }

    // A busy worker may not call take() for an entire generation. Release
    // queued request bodies and their reservations as soon as clients leave.
    void discard_cancelled() {
        std::lock_guard lock(mutex_);
        discard_cancelled_locked();
    }

    struct IdleHooks {
        double sleep_seconds = 0.0;
        double unload_seconds = 0.0;
        std::function<bool()> sleep_idle;
        std::function<bool()> unload_idle;
        std::function<void()> on_state_change;
        std::function<bool()> is_sleeping;
        std::function<bool()> is_unloaded;
    };

    struct IdleTimers {
        using Clock = std::chrono::steady_clock;
        enum class Action { sleep, unload };

        Clock::time_point idle_since;
        Clock::time_point last_sleep_attempt = Clock::time_point::min();
        Clock::time_point last_unload_attempt = Clock::time_point::min();

        struct Deadline {
            Clock::time_point at;
            Action action;
        };

        std::optional<Deadline> next(const IdleHooks& hooks, bool sleeping, bool unloaded) const {
            if (unloaded) return std::nullopt;
            const auto after = [&](Clock::time_point last_attempt, double seconds) {
                return std::max(idle_since, last_attempt) +
                    std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
            };
            std::optional<Deadline> deadline;
            if (hooks.unload_seconds > 0 && hooks.unload_idle)
                deadline = Deadline{after(last_unload_attempt, hooks.unload_seconds), Action::unload};
            if (!sleeping && hooks.sleep_seconds > 0 && hooks.sleep_idle) {
                const auto at = after(last_sleep_attempt, hooks.sleep_seconds);
                if (!deadline || at < deadline->at) deadline = Deadline{at, Action::sleep};
            }
            return deadline;
        }

        void attempted(Action action, Clock::time_point at) {
            (action == Action::sleep ? last_sleep_attempt : last_unload_attempt) = at;
        }
    };

    void run(std::stop_token stop, size_t slots, const std::function<void()>& on_retire,
             const DecodeRound& decode_round = {}) {
        run(stop, slots, on_retire, decode_round, IdleHooks{});
    }

    void run(std::stop_token stop, size_t slots, const std::function<void()>& on_retire,
             const DecodeRound& decode_round, const IdleHooks& idle) {
        using Clock = std::chrono::steady_clock;
        using Progress = GenerationProgress;
        std::vector<Job> active;
        IdleTimers timers{Clock::now()};
        const auto retire = [&](Job& job) {
            job.task = {}; // GPU lease and response state are released before reusing this slot.
            on_retire();
            job.pipe->finish();
            if (active.empty()) timers.idle_since = Clock::now();
        };
        const auto advance = [](Job& job) {
            const auto next = job.task.advance();
            job.batch_item = next.progress == Progress::more ? next.batch_item : nullptr;
            return next.progress;
        };
        while (!stop.stop_requested()) {
            if (decode_round) {
                std::array<GenerationBatchItem*, kMaxFusedDecodeRows> items{};
                size_t count = 0;
                for (const auto& job : active) {
                    if (job.batch_item && !cancelled(job)) {
                        items[count++] = job.batch_item;
                        if (count == items.size()) {
                            if (!stop.stop_requested()) decode_round(std::span(items).first(count));
                            count = 0;
                        }
                    }
                }
                if (count >= 2 && !stop.stop_requested()) decode_round(std::span(items).first(count));
            }
            bool waiting = false;
            // Every continuing request consumes one result or executes one step.
            for (auto it = active.begin(); it != active.end() && !stop.stop_requested();) {
                const auto result = cancelled(*it) ? Progress::done : advance(*it);
                if (result == Progress::done || cancelled(*it)) {
                    auto done = std::move(*it);
                    it = active.erase(it);
                    retire(done);
                } else {
                    waiting |= result == Progress::waiting;
                    ++it;
                }
            }
            // If the head needs more KV than is currently available, don't let later
            // requests take capacity ahead of it. The other leases still make progress.
            if (!waiting && active.size() < slots) {
                std::optional<IdleTimers::Deadline> deadline;
                if (active.empty()) {
                    const bool unloaded = idle.is_unloaded && idle.is_unloaded();
                    const bool sleeping = !unloaded && idle.is_sleeping && idle.is_sleeping();
                    deadline = timers.next(idle, sleeping, unloaded);
                }
                if (auto job = take(stop, active.empty(), deadline ? std::optional{deadline->at} : std::nullopt)) {
                    if (advance(*job) == Progress::done || cancelled(*job)) retire(*job);
                    else active.push_back(std::move(*job));
                } else if (!stop.stop_requested() && active.empty() && deadline && Clock::now() >= deadline->at) {
                    const bool changed = deadline->action == IdleTimers::Action::sleep ? idle.sleep_idle() : idle.unload_idle();
                    // Failed actions retry independently without postponing the other deadline.
                    timers.attempted(deadline->action, Clock::now());
                    if (changed && idle.on_state_change) idle.on_state_change();
                }
            }
        }
        for (size_t i = 0; i < active.size(); ++i) {
            active[i].task = {};
            on_retire();
            active[i].pipe->finish();
        }
    }

private:
    static bool cancelled(const Job& job) { return job.pipe->cancelled.load(std::memory_order_relaxed); }
    void discard_cancelled_locked() { std::erase_if(pending_, cancelled); }
    std::optional<Job> take(std::stop_token stop, bool wait,
                            std::optional<std::chrono::steady_clock::time_point> deadline = {}) {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (wait) {
                if (deadline) ready_.wait_until(lock, stop, *deadline, [&] { return !pending_.empty(); });
                else ready_.wait(lock, stop, [&] { return !pending_.empty(); });
            }
            if (stop.stop_requested() || pending_.empty()) return std::nullopt;
            auto job = std::move(pending_.front());
            pending_.pop_front();
            if (!cancelled(job)) return job;
        }
    }
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::deque<Job> pending_;
    size_t max_pending_ = 64;
};

}  // namespace fusionrt::http
