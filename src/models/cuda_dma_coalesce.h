#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fusionrt {

struct CopyOp {
    void* dst = nullptr;
    const void* src_host = nullptr;
    const void* src_dev = nullptr;
    size_t bytes = 0;
    uint32_t dst_id = 0;
    int32_t src_id = 0;
};

// Coalesce adjacent H2D DMA copies only when both host/device pointers are
// contiguous AND belong to the same underlying allocation identity.
inline void append_coalesced(std::vector<CopyOp>& ops,
                             void* dst,
                             const void* src_host,
                             const void* src_dev,
                             size_t bytes,
                             uint32_t dst_id,
                             int32_t src_id) {
    if (!bytes || !dst || !src_host) return;
    if (!ops.empty()) {
        auto& prev = ops.back();
        const auto* prev_dst_end = static_cast<const uint8_t*>(prev.dst) + prev.bytes;
        const auto* prev_host_end = static_cast<const uint8_t*>(prev.src_host) + prev.bytes;
        const auto* prev_dev_end = prev.src_dev
            ? (static_cast<const uint8_t*>(prev.src_dev) + prev.bytes)
            : nullptr;
        if (prev.dst_id == dst_id &&
            prev.src_id == src_id &&
            prev_dst_end == static_cast<const uint8_t*>(dst) &&
            prev_host_end == static_cast<const uint8_t*>(src_host) &&
            ((!prev_dev_end && !src_dev) ||
             (prev_dev_end && prev_dev_end == static_cast<const uint8_t*>(src_dev)))) {
            prev.bytes += bytes;
            return;
        }
    }
    ops.push_back({dst, src_host, src_dev, bytes, dst_id, src_id});
}

}  // namespace fusionrt
