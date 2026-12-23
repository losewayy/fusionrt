#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>

namespace fusionrt {

// One charge per backing allocation, including snapshots in transit between
// slots. Admission is serialized by the executor. A deferred disk writer may
// release its pageable staging charge concurrently (never acquire a new one).
class HostCheckpointBudget {
    struct Usage {
        std::atomic<size_t> bytes{0};
        std::atomic<size_t> pinned{0};
        std::atomic<size_t> kv_pinned{0};
    };
    std::shared_ptr<Usage> usage_ = std::make_shared<Usage>();
    friend class CudaKvPool;
    void set_kv_pinned(size_t bytes) { usage_->kv_pinned.store(bytes, std::memory_order_relaxed); }

public:
    class Charge {
        const std::shared_ptr<Usage> usage_;
        const size_t bytes_;
        size_t pinned_ = 0;
    public:
        Charge(std::shared_ptr<Usage> usage, size_t bytes) : usage_(std::move(usage)), bytes_(bytes) {
            usage_->bytes.fetch_add(bytes_, std::memory_order_relaxed);
        }
        Charge(const Charge&) = delete;
        Charge& operator=(const Charge&) = delete;
        void pin(size_t bytes) {
            if (bytes > pinned_) usage_->pinned.fetch_add(bytes - pinned_, std::memory_order_relaxed);
            else usage_->pinned.fetch_sub(pinned_ - bytes, std::memory_order_relaxed);
            pinned_ = bytes;
        }
        ~Charge() {
            if (pinned_) usage_->pinned.fetch_sub(pinned_, std::memory_order_relaxed);
            usage_->bytes.fetch_sub(bytes_, std::memory_order_relaxed);
        }
    };
    using Ticket = std::shared_ptr<Charge>;
    size_t target = size_t{2} << 30;  // Existing non-adaptive default.
    size_t used() const { return usage_->bytes.load(std::memory_order_relaxed); }
    // A by-value observer shares the counters even after the pool is gone.
    // KV pins include physical spare pages held for non-replayable leases.
    size_t pinned() const { return usage_->pinned.load(std::memory_order_relaxed); }
    size_t kv_pinned() const { return usage_->kv_pinned.load(std::memory_order_relaxed); }
    size_t borrowed() const {
        const auto bytes = used();
        return bytes > target ? bytes - target : 0;
    }
    size_t kv_capacity(size_t kv) const { return kv - std::min(kv, borrowed()); }

    // One physical pin is either occupied or spare, never both.
    size_t limit(size_t kv, size_t pinned_kv) const {
        const auto spare = kv - std::min(kv, pinned_kv);
        return target + std::min(spare, std::numeric_limits<size_t>::max() - target);
    }
    Ticket reserve(size_t bytes, size_t capacity) const {
        if (bytes > capacity || used() > capacity - bytes) return {};
        return std::make_shared<Charge>(usage_, bytes);
    }
};

}  // namespace fusionrt
