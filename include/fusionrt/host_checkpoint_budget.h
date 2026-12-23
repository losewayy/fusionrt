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
        std::atomic<size_t> kv_budget{0};
        std::atomic<size_t> cold_nvme_budget{0};
    };
    std::shared_ptr<Usage> usage_ = std::make_shared<Usage>();
    friend class CudaKvPool;
    void set_kv_pinned(size_t bytes) { usage_->kv_pinned.store(bytes, std::memory_order_relaxed); }
    void set_kv_budget(size_t bytes) { usage_->kv_budget.store(bytes, std::memory_order_relaxed); }
    void set_cold_nvme_budget(size_t bytes) { usage_->cold_nvme_budget.store(bytes, std::memory_order_relaxed); }
    static size_t add(size_t a, size_t b) { return a + std::min(std::numeric_limits<size_t>::max() - a, b); }
    static size_t remaining(size_t total, size_t used) { return total - std::min(total, used); }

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
    size_t pageable_spare = 0;        // Unassigned placement budget; never a pin reservation.
    size_t used() const { return usage_->bytes.load(std::memory_order_relaxed); }
    // A by-value observer shares the counters even after the pool is gone.
    // KV pins include physical spare pages held for non-replayable leases.
    size_t pinned() const { return usage_->pinned.load(std::memory_order_relaxed); }
    size_t kv_pinned() const { return usage_->kv_pinned.load(std::memory_order_relaxed); }
    size_t kv_budget() const { return usage_->kv_budget.load(std::memory_order_relaxed); }
    size_t cold_nvme_budget() const { return usage_->cold_nvme_budget.load(std::memory_order_relaxed); }
    // Only charges beyond both dedicated ranges consume host KV capacity.
    size_t borrowed(size_t held) const {
        return remaining(remaining(held, target), pageable_spare);
    }
    size_t borrowed() const { return borrowed(used()); }
    bool can_pin() const { return used() <= target; }
    size_t kv_capacity(size_t kv) const { return remaining(kv, borrowed()); }

    // The driver's usage already includes resident pins. A pageable loan
    // reduces the remaining KV allocation before clipping it to one window.
    size_t pending_pins(size_t page, size_t window, size_t checkpoint_pins, size_t staging,
                        size_t page_charge = 0) const {
        const auto held = used();
        const auto loan = borrowed(held);
        const auto kv = std::min(window, remaining(kv_budget(), loan));
        // Each new KV page is a separate allocation, rounded by the OS.
        const auto pages = page ? remaining(kv, kv_pinned()) / page : 0;
        const auto unit = std::max(page, page_charge);
        constexpr auto ceiling = std::numeric_limits<size_t>::max();
        if (pages && unit > ceiling / pages) return ceiling;
        const auto checkpoints = std::min(remaining(checkpoint_pins, pinned()), remaining(target, held));
        return add(add(pages * unit, checkpoints), staging);
    }

    // One physical pin is either occupied or spare, never both.
    size_t limit(size_t kv, size_t pinned_kv) const {
        const auto spare = kv - std::min(kv, pinned_kv);
        return add(add(target, pageable_spare), spare);
    }
    Ticket reserve(size_t bytes, size_t capacity) const {
        if (bytes > capacity || used() > capacity - bytes) return {};
        return std::make_shared<Charge>(usage_, bytes);
    }
};

}  // namespace fusionrt
