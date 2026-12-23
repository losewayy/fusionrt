#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#endif

namespace fusionrt::http {

// Lightweight I/O-aware inference stall watchdog with per-turn tracking.
// Multiple concurrent turns (--slots > 1) are tracked individually so a busy
// turn cannot mask a hung turn, and ending one turn never hides another's phase.
// Background polling distinguishes active disk/page-fault I/O from true hangs
// and surfaces stall state to /health instead of silently returning 200 OK.
class StallWatchdog {
public:
    struct Status {
        bool stalled = false;
        const char* phase = "idle";
        int64_t detail = 0;
        int64_t idle_seconds = 0;
        uint64_t turn_id = 0;
    };

    explicit StallWatchdog(int limit_seconds = default_limit_seconds())
        : limit_s_(limit_seconds), io_limit_s_(limit_seconds > 0 ? limit_seconds * 10 : 0) {
        if (limit_s_ > 0) {
            thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
        }
    }

    ~StallWatchdog() {
        if (thread_.joinable()) {
            thread_.request_stop();
            thread_.join();
        }
    }

    StallWatchdog(const StallWatchdog&) = delete;
    StallWatchdog& operator=(const StallWatchdog&) = delete;

    void begin(uint64_t turn_id, const char* phase = "preparing") noexcept {
        try {
            const auto now = Clock::now();
            std::lock_guard lock(mu_);
            if (auto* existing = find_locked(turn_id)) {
                existing->phase = phase;
                existing->detail = 0;
                existing->last_beat = now;
                existing->idle_seconds = 0;
                existing->stalled = false;
                existing->logged_io_slow = false;
                existing->logged_stall = false;
            } else {
                entries_.push_back(TurnEntry{turn_id, phase, 0, now, 0, false, false, false});
            }
            last_turn_id_ = turn_id;
            recompute_status_locked();
        } catch (...) {
        }
    }

    void beat(uint64_t turn_id, const char* phase, int64_t detail = 0) noexcept {
        const auto now = Clock::now();
        std::lock_guard lock(mu_);
        TurnEntry* entry = find_locked(turn_id);
        if (!entry) return;
        entry->phase = phase;
        entry->detail = detail;
        entry->last_beat = now;
        entry->idle_seconds = 0;
        entry->stalled = false;
        entry->logged_io_slow = false;
        entry->logged_stall = false;
        last_turn_id_ = turn_id;
        recompute_status_locked();
    }

    void beat(const char* phase, int64_t detail = 0) noexcept {
        const auto now = Clock::now();
        std::lock_guard lock(mu_);
        if (entries_.empty()) return;
        TurnEntry* entry = find_locked(last_turn_id_);
        if (!entry) entry = &entries_.back();
        entry->phase = phase;
        entry->detail = detail;
        entry->last_beat = now;
        entry->idle_seconds = 0;
        entry->stalled = false;
        entry->logged_io_slow = false;
        entry->logged_stall = false;
        recompute_status_locked();
    }

    void end(uint64_t turn_id) noexcept {
        std::lock_guard lock(mu_);
        auto it = std::find_if(entries_.begin(), entries_.end(),
                               [turn_id](const TurnEntry& e) { return e.turn_id == turn_id; });
        if (it == entries_.end()) return;
        entries_.erase(it);
        if (last_turn_id_ == turn_id) {
            last_turn_id_ = entries_.empty() ? 0 : entries_.back().turn_id;
        }
        recompute_status_locked();
    }

    void end() noexcept {
        std::lock_guard lock(mu_);
        if (entries_.empty()) return;
        auto it = std::find_if(entries_.begin(), entries_.end(),
                               [this](const TurnEntry& e) { return e.turn_id == last_turn_id_; });
        if (it == entries_.end()) it = std::prev(entries_.end());
        entries_.erase(it);
        last_turn_id_ = entries_.empty() ? 0 : entries_.back().turn_id;
        recompute_status_locked();
    }

    Status status() const noexcept {
        std::lock_guard lock(mu_);
        return status_;
    }

    static int default_limit_seconds() noexcept {
        const char* env = std::getenv("FUSIONRT_WATCHDOG_S");
        if (!env || !*env) return 60;
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || v < 0) return 60;
        return static_cast<int>(v);
    }

    static bool is_fatal_device_error(std::string_view message) noexcept {
        static constexpr std::string_view kNeedles[] = {
            "illegal memory access",
            "unspecified launch failure",
            "illegal instruction",
            "device-side assert",
            "hardware stack error",
            "uncorrectable ECC",
            "device unavailable",
            "CUDA driver version is insufficient",
        };
        for (const auto needle : kNeedles) {
            if (message.find(needle) != std::string_view::npos) return true;
        }
        return false;
    }

private:
    using Clock = std::chrono::steady_clock;

    struct TurnEntry {
        uint64_t turn_id = 0;
        const char* phase = "idle";
        int64_t detail = 0;
        Clock::time_point last_beat{};
        int64_t idle_seconds = 0;
        bool stalled = false;
        bool logged_io_slow = false;
        bool logged_stall = false;
    };

    TurnEntry* find_locked(uint64_t turn_id) noexcept {
        for (auto& entry : entries_) {
            if (entry.turn_id == turn_id) return &entry;
        }
        return nullptr;
    }

    void recompute_status_locked() noexcept {
        if (entries_.empty()) {
            status_ = Status{};
            return;
        }
        const TurnEntry* best_stalled = nullptr;
        const TurnEntry* oldest_active = &entries_.front();
        for (const auto& entry : entries_) {
            if (entry.last_beat < oldest_active->last_beat ||
                (entry.last_beat == oldest_active->last_beat && entry.turn_id < oldest_active->turn_id)) {
                oldest_active = &entry;
            }
            if (!entry.stalled) continue;
            if (!best_stalled || entry.idle_seconds > best_stalled->idle_seconds ||
                (entry.idle_seconds == best_stalled->idle_seconds &&
                 (entry.last_beat < best_stalled->last_beat ||
                  (entry.last_beat == best_stalled->last_beat && entry.turn_id < best_stalled->turn_id)))) {
                best_stalled = &entry;
            }
        }
        if (best_stalled) {
            status_ = Status{true, best_stalled->phase, best_stalled->detail,
                             best_stalled->idle_seconds, best_stalled->turn_id};
        } else {
            status_ = Status{false, oldest_active->phase, oldest_active->detail,
                             0, oldest_active->turn_id};
        }
    }

    static uint64_t process_io_activity() noexcept {
#ifdef _WIN32
        uint64_t score = 0;
        IO_COUNTERS io{};
        if (GetProcessIoCounters(GetCurrentProcess(), &io)) {
            score += static_cast<uint64_t>(io.ReadTransferCount >> 20);  // MiB read
        }
        PROCESS_MEMORY_COUNTERS pmc{};
        pmc.cb = sizeof(pmc);
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            score += static_cast<uint64_t>(pmc.PageFaultCount >> 3);
        }
        return score;
#elif defined(__linux__)
        uint64_t score = 0;
        std::ifstream io("/proc/self/io");
        std::string key;
        uint64_t val = 0;
        while (io >> key >> val) {
            if (key == "read_bytes:") {
                score += val >> 20;
                break;
            }
        }
        std::ifstream st("/proc/self/stat");
        std::string line;
        if (std::getline(st, line)) {
            const auto rp = line.rfind(')');
            if (rp != std::string::npos) {
                std::istringstream iss(line.substr(rp + 2));
                std::string tok;
                for (int field = 3; field <= 12 && (iss >> tok); ++field) {
                    if (field == 12) score += std::strtoull(tok.c_str(), nullptr, 10);
                }
            }
        }
        return score;
#else
        return 0;
#endif
    }

    void run(std::stop_token stop) {
        uint64_t last_io = process_io_activity();
        auto last_io_progress = Clock::now();
        bool saw_io_growth = false;

        struct LogEvent {
            bool is_stall = false;
            uint64_t turn_id = 0;
            const char* phase = "idle";
            int64_t detail = 0;
            int64_t idle_s = 0;
            uint64_t io_delta = 0;
        };
        std::vector<LogEvent> logs;

        while (!stop.stop_requested()) {
            for (int i = 0; i < 10 && !stop.stop_requested(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (stop.stop_requested()) break;

            const auto now = Clock::now();
            const uint64_t cur_io = process_io_activity();
            logs.clear();
            {
                std::lock_guard lock(mu_);
                if (entries_.empty()) {
                    last_io = cur_io;
                    last_io_progress = now;
                    saw_io_growth = false;
                    continue;
                }
                if (cur_io >= last_io + 16) {
                    last_io = cur_io;
                    last_io_progress = now;
                    saw_io_growth = true;
                }
                const bool io_active = saw_io_growth &&
                    std::chrono::duration_cast<std::chrono::seconds>(now - last_io_progress).count() <= 10;
                const int effective_limit = io_active ? io_limit_s_ : limit_s_;
                for (auto& entry : entries_) {
                    const int64_t idle_s = std::max<int64_t>(
                        0, std::chrono::duration_cast<std::chrono::seconds>(now - entry.last_beat).count());
                    if (idle_s >= limit_s_ && io_active && !entry.logged_io_slow) {
                        entry.logged_io_slow = true;
                        logs.push_back({false, entry.turn_id, entry.phase, entry.detail, idle_s, 0});
                    }
                    if (idle_s >= effective_limit) {
                        entry.stalled = true;
                        entry.idle_seconds = idle_s;
                        if (!entry.logged_stall) {
                            entry.logged_stall = true;
                            const uint64_t io_delta = cur_io >= last_io ? cur_io - last_io : 0;
                            logs.push_back({true, entry.turn_id, entry.phase, entry.detail, idle_s, io_delta});
                        }
                    }
                }
                recompute_status_locked();
            }
            for (const auto& ev : logs) {
                if (ev.is_stall) {
                    std::clog << "Watchdog: STALL detected on turn #" << ev.turn_id
                              << " phase=" << ev.phase
                              << " detail=" << ev.detail
                              << " idle_s=" << ev.idle_s
                              << " io_delta=" << ev.io_delta << '\n';
                } else {
                    std::clog << "Watchdog: turn #" << ev.turn_id
                              << " phase=" << ev.phase
                              << " detail=" << ev.detail
                              << " waiting " << ev.idle_s << "s with active disk/page-in I/O (extending limit to "
                              << io_limit_s_ << "s)\n";
                }
            }
        }
    }

    int limit_s_ = 60;
    int io_limit_s_ = 600;
    mutable std::mutex mu_;
    std::vector<TurnEntry> entries_;
    uint64_t last_turn_id_ = 0;
    Status status_{};
    std::jthread thread_;
};

}  // namespace fusionrt::http
