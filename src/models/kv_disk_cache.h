#pragma once

#include "fusionrt/host_checkpoint_budget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace fusionrt {

class KvDiskCache {
public:
    struct Key {
        uint64_t model = 0;
        uint64_t runtime = 0;
        bool operator==(const Key&) const = default;
    };
    struct TailRope { int32_t block = -1, offset = 0; uint32_t explicit_positions = 0; };
    struct Checkpoint {
        HostCheckpointBudget::Ticket host_ticket;  // Lifetime of an optional staging allocation; never serialized.
        uint32_t tokens = 0;
        bool pinned = false;
        uint64_t ssm = 0, logits = 0, mtp = 0, qsa = 0;
        std::vector<TailRope> tail_rope;
        std::vector<uint8_t> payload;
        bool optional = false;  // Writer hint only. Never serialized.
    };
    struct Entry {
        std::filesystem::path path;
        Key key;
        std::vector<int32_t> tokens;
        uint64_t kv_page_bytes = 0;
        uint32_t page_count = 0, mtp_valid = 0, checkpoint_count = 0;
        uint64_t bytes = 0;
        struct Endpoint { uint32_t tokens; uint64_t logits; };
        std::vector<Endpoint> endpoints;
    };
    using Pages = std::function<bool(const std::function<bool(std::span<const uint8_t>)>&)>;
    using ConsumePage = std::function<bool(std::span<const uint8_t>)>;

    KvDiskCache(std::filesystem::path dir, uint64_t budget, unsigned min_tokens);
    static uint64_t fingerprint(const std::filesystem::path&);
    static uint64_t fingerprint_with_sidecar(const std::filesystem::path& model,
                                             const std::filesystem::path& sidecar,
                                             std::span<const std::string> extra_shards = {});
    static uint64_t mix(uint64_t hash, uint64_t value) noexcept;
    std::span<const Entry> entries() const noexcept { return entries_; }
    bool enabled() const noexcept { return !directory_.empty() && budget_ != 0; }
    unsigned min_tokens() const noexcept { return min_tokens_; }
    void scan();
    // Metadata only. Return how many leading optional checkpoints to skip,
    // or nullopt if even the required archive cannot be written.
    std::optional<size_t> plan_write(Key, size_t tokens, uint64_t page_bytes, uint32_t page_count,
                                     uint32_t mtp_valid, std::span<const Checkpoint>) const;
    bool write_deferred(Key, std::span<const int32_t>, uint64_t page_bytes, uint32_t page_count,
                        uint32_t mtp_valid, std::vector<Checkpoint>, const Pages&);
    void update_index_after_write(bool wait);
    bool write(Key, std::span<const int32_t>, uint64_t page_bytes, uint32_t page_count,
               uint32_t mtp_valid, std::span<const Checkpoint>, const Pages&);
    using ReserveCheckpoint = std::function<HostCheckpointBudget::Ticket(size_t payload, size_t tails)>;
    bool read(const Entry&, std::vector<Checkpoint>&, const ConsumePage&,
              const ReserveCheckpoint& reserve = {}) const;
    void mark_used(const std::filesystem::path&);
    void forget(const std::filesystem::path&);
private:
    void trim();
    std::filesystem::path directory_;
    uint64_t budget_;
    unsigned min_tokens_;
    std::vector<Entry> entries_;
    std::future<bool> pending_;
};

}  // namespace fusionrt
