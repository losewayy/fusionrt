#pragma once

#include "http_transport.h"
#include "fusionrt/models.h"
#include <array>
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
    struct Job {
        std::shared_ptr<ResponsePipe> pipe;
        InferenceTask task;
        GenerationBatchItem* batch_item = nullptr;
    };

    bool try_push(Job job) {
        std::lock_guard lock(mutex_);
        std::erase_if(pending_, [](const Job& pending) { return cancelled(pending); });
        constexpr size_t max_pending = 8;
        if (pending_.size() >= max_pending) return false;
        pending_.push_back(std::move(job));
        ready_.notify_one();
        return true;
    }

    void run(std::stop_token stop, size_t slots, const std::function<void()>& on_retire,
             const DecodeRound& decode_round = {}) {
        using Progress = GenerationProgress;
        std::vector<Job> active;
        const auto retire = [&](Job& job) {
            job.task = {}; // GPU lease and response state are released before reusing this slot.
            on_retire();
            job.pipe->finish();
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
                    if (job.batch_item && !cancelled(job)) items[count++] = job.batch_item;
                    if (count == items.size()) break; // Extra rows still advance on the scalar path.
                }
                if (count >= 2 && !stop.stop_requested()) decode_round(std::span(items).first(count));
            }
            bool waiting = false;
            // Every continuing request consumes one result or executes one step.
            for (auto it = active.begin(); it != active.end() && !stop.stop_requested();) {
                const auto result = cancelled(*it) ? Progress::done : advance(*it);
                if (result == Progress::done || cancelled(*it)) {
                    retire(*it);
                    it = active.erase(it);
                } else {
                    waiting |= result == Progress::waiting;
                    ++it;
                }
            }
            // If the head needs more KV than is currently available, don't let later
            // requests take capacity ahead of it. The other leases still make progress.
            if (!waiting && active.size() < slots) {
                if (auto job = take(stop, active.empty())) {
                    if (advance(*job) == Progress::done || cancelled(*job)) retire(*job);
                    else active.push_back(std::move(*job));
                }
            }
        }
        for (auto& job : active) retire(job);
    }

private:
    static bool cancelled(const Job& job) { return job.pipe->cancelled.load(std::memory_order_relaxed); }
    std::optional<Job> take(std::stop_token stop, bool wait) {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (wait) ready_.wait(lock, stop, [&] { return !pending_.empty(); });
            if (stop.stop_requested() || pending_.empty()) return std::nullopt;
            auto job = std::move(pending_.front());
            pending_.pop_front();
            if (!cancelled(job)) return job;
        }
    }
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::deque<Job> pending_;
};

}  // namespace fusionrt::http
