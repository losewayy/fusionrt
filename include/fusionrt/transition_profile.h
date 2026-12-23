#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace fusionrt {

// Plain snapshot of per-request state-transition and prefill critical-path costs.
// Populated atomically with near-zero overhead so recovery bottlenecks (archive I/O,
// NVMe Direct I/O read, CPU repack/encode, H2D/D2D transfers, sync wait, overlap)
// are directly observable in telemetry without distorting steady-state latency.
struct TransitionProfileSnapshot {
    // Archive / prefix_prepare breakdown
    uint64_t qsa_d2h_ns = 0;
    uint64_t qsa_d2h_bytes = 0;
    uint64_t qsa_nvme_write_ns = 0;
    uint64_t qsa_nvme_write_bytes = 0;
    uint64_t qsa_trim_ns = 0;
    uint64_t kv_ram_alloc_ns = 0;
    uint64_t kv_ram_d2h_ns = 0;
    uint64_t kv_ram_bytes = 0;
    uint64_t kv_nvme_d2h_wait_ns = 0;
    uint64_t kv_nvme_write_ns = 0;
    uint64_t kv_nvme_write_bytes = 0;
    uint64_t kv_nvme_write_batches = 0;
    uint64_t kv_host_demote_ns = 0;
    uint64_t kv_host_demote_bytes = 0;
    uint64_t kv_nvme_read_ns = 0;
    uint64_t kv_nvme_read_bytes = 0;
    uint64_t vmm_regrow_ns = 0;
    uint64_t vmm_regrow_added_bytes = 0;

    // Prefill shared-window & expert upload breakdown
    uint64_t prefill_sweep_ns = 0;
    uint64_t l2_pinned_experts = 0;
    uint64_t l2_pinned_bytes = 0;
    uint64_t l2_pinned_calls = 0;
    uint64_t l2_pageable_experts = 0;
    uint64_t l2_pageable_bytes = 0;
    uint64_t nvme_prefill_experts = 0;
    uint64_t nvme_prefill_bytes = 0;

    // Inside CudaExpertCache (Prefill phase vs Restore/deferred phase)
    // Note: worker_read_ns and worker_encode_ns are cumulative CPU-thread time across
    // parallel workers; wall_pack_ns is wall-clock pack+IO time per chunk.
    uint64_t prefill_pack_wall_ns = 0;
    uint64_t prefill_direct_io_worker_ns = 0;
    uint64_t prefill_encode_worker_ns = 0;
    uint64_t prefill_direct_io_bytes = 0;
    uint64_t prefill_h2d_submit_ns = 0;
    uint64_t prefill_h2d_bytes = 0;
    uint64_t prefill_slot_wait_ns = 0;

    uint64_t restore_pack_wall_ns = 0;
    uint64_t restore_direct_io_worker_ns = 0;
    uint64_t restore_encode_worker_ns = 0;
    uint64_t restore_direct_io_bytes = 0;
    uint64_t restore_h2d_submit_ns = 0;
    uint64_t restore_h2d_bytes = 0;
    uint64_t restore_slot_wait_ns = 0;

    // D2D capture & stream/issuer synchronization
    uint64_t d2d_capture_submit_ns = 0;
    uint64_t d2d_capture_calls = 0;
    uint64_t d2d_capture_bytes = 0;
    uint64_t issuer_wait_ns = 0;        // GPU thread waiting on issuer thread
    uint64_t window_ready_wait_ns = 0;  // GPU/host wait for window.ready / sync

    // Deferred regrow materialization after prefill
    uint64_t deferred_commit_ns = 0;
    uint64_t deferred_captured_d2d = 0;
    uint64_t deferred_uploaded_experts = 0;
    uint64_t deferred_uploaded_bytes = 0;

    bool has_activity() const {
        return qsa_d2h_bytes > 0 || qsa_nvme_write_bytes > 0 || kv_ram_bytes > 0 || kv_nvme_write_bytes > 0 ||
               kv_host_demote_bytes > 0 || kv_nvme_read_bytes > 0 || vmm_regrow_added_bytes > 0 ||
               prefill_sweep_ns > 0 || prefill_h2d_bytes > 0 || restore_h2d_bytes > 0 ||
               deferred_commit_ns > 0;
    }
};

class TransitionProfiler {
public:
    using Clock = std::chrono::steady_clock;

    static TransitionProfiler& instance() {
        static TransitionProfiler inst;
        return inst;
    }

    static uint64_t elapsed_ns(Clock::time_point start) {
        const auto dt = Clock::now() - start;
        return dt.count() > 0
            ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count())
            : 0ull;
    }

    void reset() {
        qsa_d2h_ns.store(0, std::memory_order_relaxed);
        qsa_d2h_bytes.store(0, std::memory_order_relaxed);
        qsa_nvme_write_ns.store(0, std::memory_order_relaxed);
        qsa_nvme_write_bytes.store(0, std::memory_order_relaxed);
        qsa_trim_ns.store(0, std::memory_order_relaxed);
        kv_ram_alloc_ns.store(0, std::memory_order_relaxed);
        kv_ram_d2h_ns.store(0, std::memory_order_relaxed);
        kv_ram_bytes.store(0, std::memory_order_relaxed);
        kv_nvme_d2h_wait_ns.store(0, std::memory_order_relaxed);
        kv_nvme_write_ns.store(0, std::memory_order_relaxed);
        kv_nvme_write_bytes.store(0, std::memory_order_relaxed);
        kv_nvme_write_batches.store(0, std::memory_order_relaxed);
        kv_host_demote_ns.store(0, std::memory_order_relaxed);
        kv_host_demote_bytes.store(0, std::memory_order_relaxed);
        kv_nvme_read_ns.store(0, std::memory_order_relaxed);
        kv_nvme_read_bytes.store(0, std::memory_order_relaxed);
        vmm_regrow_ns.store(0, std::memory_order_relaxed);
        vmm_regrow_added_bytes.store(0, std::memory_order_relaxed);

        prefill_sweep_ns.store(0, std::memory_order_relaxed);
        l2_pinned_experts.store(0, std::memory_order_relaxed);
        l2_pinned_bytes.store(0, std::memory_order_relaxed);
        l2_pinned_calls.store(0, std::memory_order_relaxed);
        l2_pageable_experts.store(0, std::memory_order_relaxed);
        l2_pageable_bytes.store(0, std::memory_order_relaxed);
        nvme_prefill_experts.store(0, std::memory_order_relaxed);
        nvme_prefill_bytes.store(0, std::memory_order_relaxed);

        prefill_pack_wall_ns.store(0, std::memory_order_relaxed);
        prefill_direct_io_worker_ns.store(0, std::memory_order_relaxed);
        prefill_encode_worker_ns.store(0, std::memory_order_relaxed);
        prefill_direct_io_bytes.store(0, std::memory_order_relaxed);
        prefill_h2d_submit_ns.store(0, std::memory_order_relaxed);
        prefill_h2d_bytes.store(0, std::memory_order_relaxed);
        prefill_slot_wait_ns.store(0, std::memory_order_relaxed);

        restore_pack_wall_ns.store(0, std::memory_order_relaxed);
        restore_direct_io_worker_ns.store(0, std::memory_order_relaxed);
        restore_encode_worker_ns.store(0, std::memory_order_relaxed);
        restore_direct_io_bytes.store(0, std::memory_order_relaxed);
        restore_h2d_submit_ns.store(0, std::memory_order_relaxed);
        restore_h2d_bytes.store(0, std::memory_order_relaxed);
        restore_slot_wait_ns.store(0, std::memory_order_relaxed);

        d2d_capture_submit_ns.store(0, std::memory_order_relaxed);
        d2d_capture_calls.store(0, std::memory_order_relaxed);
        d2d_capture_bytes.store(0, std::memory_order_relaxed);
        issuer_wait_ns.store(0, std::memory_order_relaxed);
        window_ready_wait_ns.store(0, std::memory_order_relaxed);

        deferred_commit_ns.store(0, std::memory_order_relaxed);
        deferred_captured_d2d.store(0, std::memory_order_relaxed);
        deferred_uploaded_experts.store(0, std::memory_order_relaxed);
        deferred_uploaded_bytes.store(0, std::memory_order_relaxed);
    }

    TransitionProfileSnapshot snapshot() const {
        TransitionProfileSnapshot s;
        s.qsa_d2h_ns = qsa_d2h_ns.load(std::memory_order_relaxed);
        s.qsa_d2h_bytes = qsa_d2h_bytes.load(std::memory_order_relaxed);
        s.qsa_nvme_write_ns = qsa_nvme_write_ns.load(std::memory_order_relaxed);
        s.qsa_nvme_write_bytes = qsa_nvme_write_bytes.load(std::memory_order_relaxed);
        s.qsa_trim_ns = qsa_trim_ns.load(std::memory_order_relaxed);
        s.kv_ram_alloc_ns = kv_ram_alloc_ns.load(std::memory_order_relaxed);
        s.kv_ram_d2h_ns = kv_ram_d2h_ns.load(std::memory_order_relaxed);
        s.kv_ram_bytes = kv_ram_bytes.load(std::memory_order_relaxed);
        s.kv_nvme_d2h_wait_ns = kv_nvme_d2h_wait_ns.load(std::memory_order_relaxed);
        s.kv_nvme_write_ns = kv_nvme_write_ns.load(std::memory_order_relaxed);
        s.kv_nvme_write_bytes = kv_nvme_write_bytes.load(std::memory_order_relaxed);
        s.kv_nvme_write_batches = kv_nvme_write_batches.load(std::memory_order_relaxed);
        s.kv_host_demote_ns = kv_host_demote_ns.load(std::memory_order_relaxed);
        s.kv_host_demote_bytes = kv_host_demote_bytes.load(std::memory_order_relaxed);
        s.kv_nvme_read_ns = kv_nvme_read_ns.load(std::memory_order_relaxed);
        s.kv_nvme_read_bytes = kv_nvme_read_bytes.load(std::memory_order_relaxed);
        s.vmm_regrow_ns = vmm_regrow_ns.load(std::memory_order_relaxed);
        s.vmm_regrow_added_bytes = vmm_regrow_added_bytes.load(std::memory_order_relaxed);

        s.prefill_sweep_ns = prefill_sweep_ns.load(std::memory_order_relaxed);
        s.l2_pinned_experts = l2_pinned_experts.load(std::memory_order_relaxed);
        s.l2_pinned_bytes = l2_pinned_bytes.load(std::memory_order_relaxed);
        s.l2_pinned_calls = l2_pinned_calls.load(std::memory_order_relaxed);
        s.l2_pageable_experts = l2_pageable_experts.load(std::memory_order_relaxed);
        s.l2_pageable_bytes = l2_pageable_bytes.load(std::memory_order_relaxed);
        s.nvme_prefill_experts = nvme_prefill_experts.load(std::memory_order_relaxed);
        s.nvme_prefill_bytes = nvme_prefill_bytes.load(std::memory_order_relaxed);

        s.prefill_pack_wall_ns = prefill_pack_wall_ns.load(std::memory_order_relaxed);
        s.prefill_direct_io_worker_ns = prefill_direct_io_worker_ns.load(std::memory_order_relaxed);
        s.prefill_encode_worker_ns = prefill_encode_worker_ns.load(std::memory_order_relaxed);
        s.prefill_direct_io_bytes = prefill_direct_io_bytes.load(std::memory_order_relaxed);
        s.prefill_h2d_submit_ns = prefill_h2d_submit_ns.load(std::memory_order_relaxed);
        s.prefill_h2d_bytes = prefill_h2d_bytes.load(std::memory_order_relaxed);
        s.prefill_slot_wait_ns = prefill_slot_wait_ns.load(std::memory_order_relaxed);

        s.restore_pack_wall_ns = restore_pack_wall_ns.load(std::memory_order_relaxed);
        s.restore_direct_io_worker_ns = restore_direct_io_worker_ns.load(std::memory_order_relaxed);
        s.restore_encode_worker_ns = restore_encode_worker_ns.load(std::memory_order_relaxed);
        s.restore_direct_io_bytes = restore_direct_io_bytes.load(std::memory_order_relaxed);
        s.restore_h2d_submit_ns = restore_h2d_submit_ns.load(std::memory_order_relaxed);
        s.restore_h2d_bytes = restore_h2d_bytes.load(std::memory_order_relaxed);
        s.restore_slot_wait_ns = restore_slot_wait_ns.load(std::memory_order_relaxed);

        s.d2d_capture_submit_ns = d2d_capture_submit_ns.load(std::memory_order_relaxed);
        s.d2d_capture_calls = d2d_capture_calls.load(std::memory_order_relaxed);
        s.d2d_capture_bytes = d2d_capture_bytes.load(std::memory_order_relaxed);
        s.issuer_wait_ns = issuer_wait_ns.load(std::memory_order_relaxed);
        s.window_ready_wait_ns = window_ready_wait_ns.load(std::memory_order_relaxed);

        s.deferred_commit_ns = deferred_commit_ns.load(std::memory_order_relaxed);
        s.deferred_captured_d2d = deferred_captured_d2d.load(std::memory_order_relaxed);
        s.deferred_uploaded_experts = deferred_uploaded_experts.load(std::memory_order_relaxed);
        s.deferred_uploaded_bytes = deferred_uploaded_bytes.load(std::memory_order_relaxed);
        return s;
    }

    std::atomic<uint64_t> qsa_d2h_ns{0};
    std::atomic<uint64_t> qsa_d2h_bytes{0};
    std::atomic<uint64_t> qsa_nvme_write_ns{0};
    std::atomic<uint64_t> qsa_nvme_write_bytes{0};
    std::atomic<uint64_t> qsa_trim_ns{0};
    std::atomic<uint64_t> kv_ram_alloc_ns{0};
    std::atomic<uint64_t> kv_ram_d2h_ns{0};
    std::atomic<uint64_t> kv_ram_bytes{0};
    std::atomic<uint64_t> kv_nvme_d2h_wait_ns{0};
    std::atomic<uint64_t> kv_nvme_write_ns{0};
    std::atomic<uint64_t> kv_nvme_write_bytes{0};
    std::atomic<uint64_t> kv_nvme_write_batches{0};
    std::atomic<uint64_t> kv_host_demote_ns{0};
    std::atomic<uint64_t> kv_host_demote_bytes{0};
    std::atomic<uint64_t> kv_nvme_read_ns{0};
    std::atomic<uint64_t> kv_nvme_read_bytes{0};
    std::atomic<uint64_t> vmm_regrow_ns{0};
    std::atomic<uint64_t> vmm_regrow_added_bytes{0};

    std::atomic<uint64_t> prefill_sweep_ns{0};
    std::atomic<uint64_t> l2_pinned_experts{0};
    std::atomic<uint64_t> l2_pinned_bytes{0};
    std::atomic<uint64_t> l2_pinned_calls{0};
    std::atomic<uint64_t> l2_pageable_experts{0};
    std::atomic<uint64_t> l2_pageable_bytes{0};
    std::atomic<uint64_t> nvme_prefill_experts{0};
    std::atomic<uint64_t> nvme_prefill_bytes{0};

    std::atomic<uint64_t> prefill_pack_wall_ns{0};
    std::atomic<uint64_t> prefill_direct_io_worker_ns{0};
    std::atomic<uint64_t> prefill_encode_worker_ns{0};
    std::atomic<uint64_t> prefill_direct_io_bytes{0};
    std::atomic<uint64_t> prefill_h2d_submit_ns{0};
    std::atomic<uint64_t> prefill_h2d_bytes{0};
    std::atomic<uint64_t> prefill_slot_wait_ns{0};

    std::atomic<uint64_t> restore_pack_wall_ns{0};
    std::atomic<uint64_t> restore_direct_io_worker_ns{0};
    std::atomic<uint64_t> restore_encode_worker_ns{0};
    std::atomic<uint64_t> restore_direct_io_bytes{0};
    std::atomic<uint64_t> restore_h2d_submit_ns{0};
    std::atomic<uint64_t> restore_h2d_bytes{0};
    std::atomic<uint64_t> restore_slot_wait_ns{0};

    std::atomic<uint64_t> d2d_capture_submit_ns{0};
    std::atomic<uint64_t> d2d_capture_calls{0};
    std::atomic<uint64_t> d2d_capture_bytes{0};
    std::atomic<uint64_t> issuer_wait_ns{0};
    std::atomic<uint64_t> window_ready_wait_ns{0};

    std::atomic<uint64_t> deferred_commit_ns{0};
    std::atomic<uint64_t> deferred_captured_d2d{0};
    std::atomic<uint64_t> deferred_uploaded_experts{0};
    std::atomic<uint64_t> deferred_uploaded_bytes{0};
};

}  // namespace fusionrt
