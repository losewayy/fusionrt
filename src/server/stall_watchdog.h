#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>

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

// Lightweight I/O-aware inference stall watchdog.
// Hot-path calls touch only relaxed atomics (phase, detail, beat counter).
// Background polling distinguishes active disk/page-fault I/O from true hangs
// and surfaces stall state to /health instead of silently returning 200 OK.
class StallWatchdog {
public:
    struct Status {
        bool stalled = false;
        const char* phase = "idle";
        int64_t detail = 0;
        int64_t idle_seconds = 0;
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
        turn_id_.store(turn_id, std::memory_order_relaxed);
        phase_.store(phase, std::memory_order_relaxed);
        detail_.store(0, std::memory_order_relaxed);
        active_.fetch_add(1, std::memory_order_acq_rel);
        beat(phase, 0);
    }

    void beat(const char* phase, int64_t detail = 0) noexcept {
        phase_.store(phase, std::memory_order_relaxed);
        detail_.store(detail, std::memory_order_relaxed);
        beats_.fetch_add(1, std::memory_order_release);
        if (stalled_.load(std::memory_order_relaxed)) {
            stalled_.store(false, std::memory_order_release);
            idle_seconds_.store(0, std::memory_order_relaxed);
        }
    }

    void end() noexcept {
        const int prev = active_.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 1) {
            phase_.store("idle", std::memory_order_relaxed);
            detail_.store(0, std::memory_order_relaxed);
            stalled_.store(false, std::memory_order_release);
            idle_seconds_.store(0, std::memory_order_relaxed);
        }
    }

    Status status() const noexcept {
        return {
            stalled_.load(std::memory_order_acquire),
            phase_.load(std::memory_order_relaxed),
            detail_.load(std::memory_order_relaxed),
            idle_seconds_.load(std::memory_order_relaxed),
        };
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
        using Clock = std::chrono::steady_clock;
        uint64_t last_beats = beats_.load(std::memory_order_acquire);
        uint64_t last_io = process_io_activity();
        auto last_progress = Clock::now();
        auto last_io_progress = last_progress;
        bool saw_io_growth = false;
        bool logged_stall = false;
        bool logged_io_slow = false;

        while (!stop.stop_requested()) {
            for (int i = 0; i < 10 && !stop.stop_requested(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (stop.stop_requested()) break;
            if (active_.load(std::memory_order_acquire) <= 0) {
                last_beats = beats_.load(std::memory_order_acquire);
                last_io = process_io_activity();
                last_progress = Clock::now();
                last_io_progress = last_progress;
                saw_io_growth = false;
                logged_stall = false;
                logged_io_slow = false;
                continue;
            }
            const auto now = Clock::now();
            const uint64_t cur_beats = beats_.load(std::memory_order_acquire);
            const uint64_t cur_io = process_io_activity();
            if (cur_beats != last_beats) {
                last_beats = cur_beats;
                last_progress = now;
                last_io = cur_io;
                last_io_progress = now;
                saw_io_growth = false;
                logged_stall = false;
                logged_io_slow = false;
                continue;
            }
            if (cur_io >= last_io + 16) {
                last_io = cur_io;
                last_io_progress = now;
                saw_io_growth = true;
            }
            const int64_t idle_s = std::chrono::duration_cast<std::chrono::seconds>(now - last_progress).count();
            const bool io_active = saw_io_growth &&
                std::chrono::duration_cast<std::chrono::seconds>(now - last_io_progress).count() <= 10;
            const int effective_limit = io_active ? io_limit_s_ : limit_s_;
            if (idle_s >= limit_s_ && io_active && !logged_io_slow) {
                logged_io_slow = true;
                std::clog << "Watchdog: turn #" << turn_id_.load(std::memory_order_relaxed)
                          << " phase=" << phase_.load(std::memory_order_relaxed)
                          << " detail=" << detail_.load(std::memory_order_relaxed)
                          << " waiting " << idle_s << "s with active disk/page-in I/O (extending limit to "
                          << io_limit_s_ << "s)\n";
            }
            if (idle_s >= effective_limit) {
                idle_seconds_.store(idle_s, std::memory_order_relaxed);
                stalled_.store(true, std::memory_order_release);
                if (!logged_stall) {
                    logged_stall = true;
                    std::clog << "Watchdog: STALL detected on turn #" << turn_id_.load(std::memory_order_relaxed)
                              << " phase=" << phase_.load(std::memory_order_relaxed)
                              << " detail=" << detail_.load(std::memory_order_relaxed)
                              << " idle_s=" << idle_s
                              << " io_delta=" << (cur_io >= last_io ? cur_io - last_io : 0) << '\n';
                }
            }
        }
    }

    int limit_s_ = 60;
    int io_limit_s_ = 600;
    std::atomic<int> active_{0};
    std::atomic<uint64_t> turn_id_{0};
    std::atomic<uint64_t> beats_{0};
    std::atomic<const char*> phase_{"idle"};
    std::atomic<int64_t> detail_{0};
    std::atomic<bool> stalled_{false};
    std::atomic<int64_t> idle_seconds_{0};
    std::jthread thread_;
};

}  // namespace fusionrt::http
