#pragma once

#include <atomic>
#include <cstddef>
#include <utility>

namespace fusionrt {

// Includes both live allocations and in-flight allocator calls. Until a
// reservation is destroyed the same bytes cannot be promised to another load.
class HostPinBudget {
public:
    class Reservation {
    public:
        Reservation() = default;
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        Reservation(Reservation&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), bytes_(other.bytes_) {}
        Reservation& operator=(Reservation&& other) noexcept {
            if (this != &other) {
                reset();
                owner_ = std::exchange(other.owner_, nullptr);
                bytes_ = other.bytes_;
            }
            return *this;
        }
        ~Reservation() { reset(); }

        explicit operator bool() const noexcept { return owner_ != nullptr; }
        size_t bytes() const noexcept { return owner_ ? bytes_ : 0; }

    private:
        friend class HostPinBudget;
        Reservation(HostPinBudget& owner, size_t bytes) : owner_(&owner), bytes_(bytes) {}
        void reset() noexcept {
            if (auto* owner = std::exchange(owner_, nullptr))
                owner->reserved_.fetch_sub(bytes_, std::memory_order_relaxed);
        }

        HostPinBudget* owner_ = nullptr;
        size_t bytes_ = 0;
    };

    explicit HostPinBudget(size_t limit) : limit_(limit) {}

    [[nodiscard]] Reservation reserve(size_t bytes) noexcept {
        auto current = reserved_.load(std::memory_order_relaxed);
        while (bytes <= limit_ - current) {
            if (reserved_.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed))
                return Reservation(*this, bytes);
        }
        return {};
    }

    size_t limit() const noexcept { return limit_; }
    size_t reserved() const noexcept { return reserved_.load(std::memory_order_relaxed); }
    size_t available() const noexcept { return limit_ - reserved(); }

private:
    const size_t limit_;
    std::atomic<size_t> reserved_{0};
};

}  // namespace fusionrt
