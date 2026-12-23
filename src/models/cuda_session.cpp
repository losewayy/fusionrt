#include "cuda_session.h"
#include "cuda_qwen4exp.h"
#include "cuda_moe_pool.h"
#include "fusionrt/transition_profile.h"
#include "fusionrt/elastic_host_memory.h"
#include "../core/elastic_working_set.h"
#include "cuda_memory_budget.h"
#include "cuda_weights.h"
#include "../core/moe_residency.h"
#include "../core/moe_elastic_budget.h"
#include "fusionrt/cost_model.h"
#include "../core/prefix_cost.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace fusionrt {

static bool trace_cuda_prefix() {
    const auto* trace = std::getenv("FUSIONRT_TRACE_PREFIX");
    return trace && *trace == '1';
}

static void trace_checkpoint_eviction(int tokens, const char* reason) {
    if (trace_cuda_prefix())
        std::clog << "CUDA checkpoint: evicted=" << tokens << " reason=" << reason << '\n';
}

template <class Fn>
static size_t timed_qsa_trim(Fn&& fn) {
    const auto t0 = TransitionProfiler::Clock::now();
    const size_t freed = fn();
    TransitionProfiler::instance().qsa_trim_ns.fetch_add(
        TransitionProfiler::elapsed_ns(t0), std::memory_order_relaxed);
    return freed;
}

void CudaSessionManager::set_kv_commitment_tokens(int tokens) {
    if (tokens < 0) throw std::invalid_argument("KV commitment must be nonnegative");
    kv_commitment_tokens_ = tokens;
}

void CudaSessionManager::clear_archived_slot() {
    for (auto& archived : archived_slots_) cuda_kv_pool_.truncate(archived.pages, 0);
    archived_slots_.clear();
    for (auto& slot : cuda_slots_) if (slot) slot->pending_archive_cow = false;
}

bool CudaSessionManager::evict_archive(size_t max_tokens) {
    if (archived_slots_.empty()) return false;
    const auto victim = std::ranges::min_element(archived_slots_, {}, [](const ArchivedSlot& a) {
        return std::pair(a.cached_tokens.size(), a.last_used);
    });
    if (victim->cached_tokens.size() > max_tokens) return false;
    cuda_kv_pool_.truncate(victim->pages, 0);
    archived_slots_.erase(victim);
    refresh_nvme_footprint();
    return true;
}

void CudaSessionManager::spill_orphaned_archive_pages(CudaContext& ctx) {
    refresh_nvme_footprint();
    while (!archived_slots_.empty()) {
        std::vector<CudaKvPool::Table*> tables;
        tables.reserve(archived_slots_.size());
        for (auto& entry : archived_slots_) tables.push_back(&entry.pages);
        if (cuda_kv_pool_.spill_orphaned_vram_pages(ctx, tables)) return;
        evict_archive();
    }
}

size_t CudaSessionManager::pending_kv_commitment_bytes() const {
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    return budget - std::min(budget, cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_);
}

size_t CudaSessionManager::generation_reserve_bytes() const {
    return fit_offload::add(graph_reserve_bytes_, pending_kv_commitment_bytes());
}

size_t CudaSessionManager::transient_vision_reserve_bytes() const {
    // Transient per-request image embeddings are freed once the turn finishes.
    // When elastic host KV spillover is configured, do not block a few MiB of
    // image embeddings by reserving the entire uncommitted max_seq KV ceiling.
    if (cuda_kv_pool_.host_budget_bytes() > 0) return graph_reserve_bytes_;
    return generation_reserve_bytes();
}

size_t CudaSessionManager::compute_vram_reserve(size_t static_reserve) const {
    // Optional device snapshots and secondary slots must not spend the same
    // graph bytes that placement left available for capture (or recapture).
    // KV pages can replace resident experts without reducing live headroom.
    // That exchange does not create room for optional snapshots or sessions:
    // those allocations outlive the turn and compete with expert regrowth.
    size_t exchanged = 0;
    if (graph_reserve_bytes_) {
        for (const auto& pool : weights_.moe_pools()) {
            if (!pool || !pool->has_elastic_vmm() || pool->l1_slots >= pool->max_l1_slots) continue;
            const auto slots = static_cast<size_t>(pool->max_l1_slots - pool->l1_slots);
            exchanged = fit_offload::add(exchanged, slots * pool->slot_weight_bytes());
        }
    }
    const auto shared = std::min(exchanged, cuda_kv_pool_.reserved_bytes());
    const size_t base_reserve = fit_offload::add(
        fit_offload::add(static_reserve, fit_offload::kRuntimeHeadroom),
        fit_offload::add(generation_reserve_bytes(), shared));
    return checkpoint_vram_reserve_override_ > std::numeric_limits<size_t>::max() - base_reserve
        ? std::numeric_limits<size_t>::max() : base_reserve + checkpoint_vram_reserve_override_;
}

void CudaSessionManager::clear_slot_state(CudaSession& slot) noexcept {
    slot.cached_tokens.clear();
    slot.cached_images.clear();
    slot.checkpoints.clear();
    slot.mtp_kv_valid_len = 0;
    slot.qwen4exp.draft_append_positions = nullptr;
    slot.qwen4exp.committed_tokens = 0;
}

bool CudaSessionManager::needs_checkpoint(const CudaSession& slot) const {
    return slot.ssm_bytes || !slot.qwen4exp.qsa.empty() || weights_.config().qwen4exp.has_ple();
}

size_t CudaSessionManager::qsa_checkpoint_layers(const CudaSession& slot, bool include_mtp) const {
    const auto count = slot.qwen4exp.qsa.size();
    if (count && !include_mtp && weights_.has_native_mtp() && weights_.qwen4exp().layers.back().qsa_index >= 0)
        return count - 1;  // The optional NextN indexer is allocated after all trunk indexers.
    return count;
}

size_t CudaSessionManager::qsa_pooled_bytes(int tokens, size_t layers) const {
    if (!layers || tokens <= 0) return 0;
    const auto& q4 = weights_.config().qwen4exp;
    if (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0) return 0;
    const auto row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
    const auto cells = static_cast<size_t>(tokens / q4.qsa_block_tokens);
    return cells ? layers * cells * row_bytes : 0;
}

size_t CudaSessionManager::qsa_tail_checkpoint_bytes(const CudaSession& slot, int tokens, size_t layers) const {
    if (!layers || tokens <= 0) return 0;
    const auto& q4 = weights_.config().qwen4exp;
    if (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0 || layers > slot.qwen4exp.qsa.size())
        return 0;
    const auto row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
    const auto tail = static_cast<size_t>(tokens % q4.qsa_block_tokens) * row_bytes;
    size_t bytes = 0;
    for (const auto& qs : std::span(slot.qwen4exp.qsa).first(layers)) {
        if (!qs.pooled_k.data || !qs.raw_tail_k.data || !qs.tail_positions.data ||
            tail > qs.raw_tail_k.nbytes() || qs.tail_positions.nbytes() != 4 * sizeof(int32_t))
            return 0;
        bytes = fit_offload::add(bytes, tail + (tail ? qs.tail_positions.nbytes() : 0));
    }
    return bytes;
}

size_t CudaSessionManager::qsa_checkpoint_bytes(const CudaSession& slot, int tokens, size_t layers) const {
    return fit_offload::add(qsa_pooled_bytes(tokens, layers), qsa_tail_checkpoint_bytes(slot, tokens, layers));
}

bool CudaSessionManager::qsa_live_pooled_valid(const CudaSession& slot, int tokens, size_t layers) const {
    if (!layers || tokens <= 0) return true;
    const auto& q4 = weights_.config().qwen4exp;
    if (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0 || layers > slot.qwen4exp.qsa.size())
        return false;
    const int need_cells = tokens / q4.qsa_block_tokens;
    if (need_cells <= 0) return true;
    if (slot.qwen4exp.committed_tokens < tokens) return false;
    const auto need_bytes = static_cast<size_t>(need_cells) * static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
    for (const auto& qs : std::span(slot.qwen4exp.qsa).first(layers)) {
        if (!qs.pooled_k.data || need_bytes > qs.pooled_k.nbytes()) return false;
        if (qs.pooled_k_vmm && qs.pooled_k_vmm->initialized() && qs.pooled_k_vmm->backed_cells() < need_cells)
            return false;
    }
    return true;
}

bool CudaSessionManager::checkpoint_complete(const CudaSession& slot, const GdnCheckpoint& entry,
                                              bool require_mtp, bool from_archive) const {
    if (entry.tokens <= 0 || !entry.snapshot) return false;
    const auto& snapshot = *entry.snapshot;
    const auto layers = snapshot.qsa_tail_rope.size();
    if (snapshot.ssm_bytes != slot.ssm_bytes || (slot.ssm_bytes && !slot.gdn_data) ||
        (require_mtp && !snapshot.mtp_hidden_bytes) || layers < qsa_checkpoint_layers(slot, require_mtp))
        return false;
    if (layers) {
        const auto& q4 = weights_.config().qwen4exp;
        if (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0 || layers > slot.qwen4exp.qsa.size())
            return false;
        const auto tail_bytes = qsa_tail_checkpoint_bytes(slot, entry.tokens, layers);
        if (snapshot.qsa_bytes != tail_bytes || (entry.tokens % q4.qsa_block_tokens != 0 && !tail_bytes))
            return false;
        const int need_cells = entry.tokens / q4.qsa_block_tokens;
        if (need_cells > 0) {
            if (snapshot.qsa_pooled) {
                if (!snapshot.qsa_pooled->covers(layers, need_cells)) return false;
            } else if (snapshot.qsa_pooled_live && !from_archive) {
                if (!qsa_live_pooled_valid(slot, entry.tokens, layers)) return false;
            } else {
                return false;
            }
        }
    } else if (snapshot.qsa_bytes != 0) {
        return false;
    }
    return snapshot.payload_bytes() == 0 || snapshot.data || snapshot.pinned_host ||
        snapshot.pageable_host.size() == snapshot.payload_bytes() ||
        (snapshot.on_nvme() && snapshot.nvme_blob->size() == snapshot.payload_bytes());
}

bool CudaSessionManager::restore_checkpoint_state(CudaContext& ctx, CudaSession& slot,
                                                  const GdnCheckpoint& entry, const uint8_t* host_override,
                                                  bool pooled_already_on_gpu) {
    if (!entry.snapshot) return false;
    const auto& snapshot = *entry.snapshot;
    const auto layers = snapshot.qsa_tail_rope.size();
    const auto& q4 = weights_.config().qwen4exp;
    int pooled_cells = 0;
    if (layers) {
        if (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0 || layers > slot.qwen4exp.qsa.size())
            return false;
        pooled_cells = entry.tokens / q4.qsa_block_tokens;
        const auto cells = qsa_cells(entry.tokens);
        ensure_qsa_backing(slot, cells, kv_reclaimer(ctx, cells));
        if (pooled_cells > 0 && !pooled_already_on_gpu) {
            if (!snapshot.qsa_pooled || !restore_qsa_pooled(ctx, slot, *snapshot.qsa_pooled, layers, pooled_cells))
                return false;
        }
    }
    const bool host = host_override || snapshot.on_host();
    const auto kind = host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    const auto* src = host_override ? host_override : host ? snapshot.host_ptr() : snapshot.data.get();
    auto copy = [&](void* dst, const uint8_t* data, size_t bytes) {
        if (bytes) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, data, bytes, kind, ctx.stream()));
    };
    copy(slot.gdn_data, src, slot.ssm_bytes);
    if (layers) {
        const auto row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
        const auto tail = static_cast<size_t>(entry.tokens % q4.qsa_block_tokens) * row_bytes;
        src += snapshot.qsa_offset();
        for (size_t i = 0; i < layers; ++i) {
            auto& qs = slot.qwen4exp.qsa[i];
            if (tail) {
                copy(qs.raw_tail_k.ptr(), src, tail);
                src += tail;
                copy(qs.tail_positions.ptr(), src, qs.tail_positions.nbytes());
                src += qs.tail_positions.nbytes();
            }
            qs.tail_rope = snapshot.qsa_tail_rope[i];
        }
    }
    if (layers < slot.qwen4exp.qsa.size()) {
        slot.qwen4exp.qsa.back().tail_rope = {};
        slot.mtp_kv_valid_len = 0;
    }
    slot.qwen4exp.committed_tokens = entry.tokens;
    return true;
}

void CudaSessionManager::rebuild_prefix_history(CudaSession& slot, std::span<const int32_t> tokens,
                                                std::span<const CudaPrefixImage> images) const {
    const auto& q4 = weights_.config().qwen4exp;
    if (!q4.enabled()) return;
    auto& state = slot.qwen4exp;
    state.draft_append_positions = nullptr;
    state.draft_last_mrope_row = -1;
    state.first_draft_position = -1;
    state.rope_offset = 0;
    for (const auto& image : images) {
        if (image.end > static_cast<int>(tokens.size())) break;
        if (image.grid_width > 0)
            state.rope_offset += std::max(image.grid_width, image.grid_height) - (image.end - image.start);
    }
    if (q4.has_ple()) {
        const auto keep = std::min(tokens.size(), static_cast<size_t>(std::max(0, q4.ple_ngram_size - 1)));
        const auto tail = tokens.last(keep);
        state.ple_prev_tokens.assign(tail.begin(), tail.end());
    }
}

size_t CudaSessionManager::reusable_archive_tokens(const CudaSession& s, bool has_mtp) const {
    if (!needs_checkpoint(s) && !has_mtp) return s.cached_tokens.size();
    int latest = 0;
    for (const auto& c : s.checkpoints) {
        if (c.tokens > latest && static_cast<size_t>(c.tokens) <= s.cached_tokens.size() &&
            image_prefix_boundary(s.cached_images, c.tokens) == c.tokens &&
            (!has_mtp || c.tokens <= s.mtp_kv_valid_len) && checkpoint_complete(s, c, has_mtp))
            latest = c.tokens;
    }
    return static_cast<size_t>(latest);
}

// Use the actual snapshot size, including the live QSA prefix. Explicit
// budgets are hard limits. Automatic budgets can exchange only unused space,
// without increasing the combined placement budget or the pin ceiling.
size_t CudaSessionManager::host_checkpoint_limit(size_t bytes, bool allow_borrow) const {
    const auto& credit = cuda_kv_pool_.checkpoints();
    if (!allow_borrow || !adaptive_host_budget_ ||
        (!credit.pageable_spare && !cuda_kv_pool_.host_budget_bytes()) ||
        (bytes <= credit.target && credit.used() <= credit.target - bytes)) return credit.target;
    const auto reserve = static_cast<size_t>(std::max(0, weights_.config().moe.ram_reserve_mib)) << 20;
    const auto floor = std::max(reserve, elastic_host::pageable_l2_floor_bytes());
    const auto available = cuda_kv_pool_.host_available_bytes();
    if (available < floor || bytes > available - floor) return credit.target;
    return credit.limit(cuda_kv_pool_.host_budget_bytes(), credit.kv_pinned());
}

HostCheckpointBudget::Ticket CudaSessionManager::reserve_host_snapshot(size_t bytes) const {
    return cuda_kv_pool_.checkpoints().reserve(bytes, host_checkpoint_limit(bytes, true));
}

std::shared_ptr<CudaSessionManager::QsaPooledBackup> CudaSessionManager::materialize_qsa_pooled(
    CudaContext& ctx, const CudaSession& slot, int max_tokens, size_t max_layers,
    bool allow_nvme, bool saving_slot, bool allow_borrow) {
    const auto& q4 = weights_.config().qwen4exp;
    if (!max_layers || max_tokens <= 0 || q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0)
        return {};
    const int pooled_cells = max_tokens / q4.qsa_block_tokens;
    if (pooled_cells <= 0) return {};
    if (!qsa_live_pooled_valid(slot, max_tokens, max_layers)) return {};
    const size_t row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
    const size_t layer_bytes = static_cast<size_t>(pooled_cells) * row_bytes;
    const size_t bytes = max_layers * layer_bytes;
    auto backup = std::make_shared<QsaPooledBackup>();
    backup->layers = max_layers;
    backup->pooled_cells = pooled_cells;
    backup->row_bytes = row_bytes;
    backup->bytes = bytes;

    const bool prefer_nvme = allow_nvme && nvme_blobs_ &&
        cuda_kv_pool_.nvme_auxiliary_capacity() >= bytes &&
        elastic_host::under_pressure(bytes);
    if (!prefer_nvme) {
        const auto& credit = cuda_kv_pool_.checkpoints();
        const auto limit = host_checkpoint_limit(bytes, allow_borrow);
        if (bytes <= limit) {
            if (saving_slot) {
                while (credit.used() > limit - bytes) {
                    if (!demote_archive_snapshot()) break;
                }
            }
            try {
                backup->host_ticket = credit.reserve(bytes, limit);
                if (backup->host_ticket) {
                    const auto d2h_t0 = TransitionProfiler::Clock::now();
                    backup->pageable_host.resize(bytes);
                    for (size_t i = 0; i < max_layers; ++i) {
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                            backup->pageable_host.data() + i * layer_bytes,
                            slot.qwen4exp.qsa[i].pooled_k.ptr(),
                            layer_bytes, cudaMemcpyDeviceToHost, ctx.stream()));
                    }
                    ctx.synchronize();
                    TransitionProfiler::instance().qsa_d2h_ns.fetch_add(
                        TransitionProfiler::elapsed_ns(d2h_t0), std::memory_order_relaxed);
                    TransitionProfiler::instance().qsa_d2h_bytes.fetch_add(
                        bytes, std::memory_order_relaxed);
                    return backup;
                }
            } catch (const std::bad_alloc&) {
                backup->pageable_host.clear();
                backup->host_ticket.reset();
            }
        }
    }
    if (allow_nvme && nvme_blobs_ && cuda_kv_pool_.nvme_auxiliary_capacity()) {
        if (write_qsa_pooled_to_nvme(ctx, slot, *backup)) return backup;
    }
    return {};
}

bool CudaSessionManager::materialize_slot_qsa_pooled(CudaContext& ctx, CudaSession& slot,
                                                     bool allow_nvme, bool saving_slot, bool allow_borrow) {
    const auto& q4 = weights_.config().qwen4exp;
    if (slot.qwen4exp.qsa.empty() || q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0)
        return true;
    const size_t trunk_layers = qsa_checkpoint_layers(slot, false);
    int max_trunk_tokens = 0, max_mtp_tokens = 0;
    size_t max_trunk_layers = 0, max_mtp_layers = 0;
    std::vector<GdnCheckpoint*> needing;
    for (auto& entry : slot.checkpoints) {
        if (!entry.snapshot || entry.tokens < q4.qsa_block_tokens) continue;
        const size_t layers = entry.snapshot->qsa_tail_rope.size();
        if (!layers) continue;
        const int cells = entry.tokens / q4.qsa_block_tokens;
        if (entry.snapshot->qsa_pooled && entry.snapshot->qsa_pooled->covers(layers, cells)) continue;
        if (!entry.snapshot->qsa_pooled_live || !qsa_live_pooled_valid(slot, entry.tokens, layers)) continue;
        needing.push_back(&entry);
        if (layers > trunk_layers) {
            if (entry.tokens > max_mtp_tokens || (entry.tokens == max_mtp_tokens && layers > max_mtp_layers)) {
                max_mtp_tokens = entry.tokens;
                max_mtp_layers = layers;
            }
        }
        if (entry.tokens > max_trunk_tokens || (entry.tokens == max_trunk_tokens && layers > max_trunk_layers)) {
            max_trunk_tokens = entry.tokens;
            max_trunk_layers = layers;
        }
    }
    if (needing.empty()) return true;
    std::shared_ptr<QsaPooledBackup> trunk_backup, mtp_backup;
    if (max_mtp_tokens == max_trunk_tokens && max_mtp_layers > max_trunk_layers) {
        trunk_backup = materialize_qsa_pooled(ctx, slot, max_trunk_tokens, max_mtp_layers,
                                              allow_nvme, saving_slot, allow_borrow);
        mtp_backup = trunk_backup;
    } else {
        trunk_backup = materialize_qsa_pooled(ctx, slot, max_trunk_tokens, max_trunk_layers,
                                              allow_nvme, saving_slot, allow_borrow);
        if (max_mtp_tokens > 0 && max_mtp_layers > max_trunk_layers) {
            mtp_backup = materialize_qsa_pooled(ctx, slot, max_mtp_tokens, max_mtp_layers,
                                                allow_nvme, saving_slot, allow_borrow);
        }
    }
    bool all_covered = true;
    for (auto* entry : needing) {
        const size_t layers = entry->snapshot->qsa_tail_rope.size();
        const int cells = entry->tokens / q4.qsa_block_tokens;
        if (mtp_backup && mtp_backup->covers(layers, cells)) {
            entry->snapshot->qsa_pooled = mtp_backup;
        } else if (trunk_backup && trunk_backup->covers(layers, cells)) {
            entry->snapshot->qsa_pooled = trunk_backup;
        } else {
            all_covered = false;
        }
    }
    return all_covered;
}

bool CudaSessionManager::prune_and_demote_archive_checkpoints(CudaContext& ctx, const CudaSession& slot,
    bool has_mtp, std::vector<GdnCheckpoint>& selected) {
    const GdnCheckpoint* latest = nullptr;
    const GdnCheckpoint* anchor = nullptr;
    const GdnCheckpoint* prompt = nullptr;
    for (const auto& entry : slot.checkpoints) {
        if (!checkpoint_complete(slot, entry, has_mtp) ||
            static_cast<size_t>(entry.tokens) > slot.cached_tokens.size() ||
            image_prefix_boundary(slot.cached_images, entry.tokens) != entry.tokens ||
            (has_mtp && entry.tokens > slot.mtp_kv_valid_len)) continue;
        if (!latest || latest->tokens < entry.tokens) {
            if (latest && latest->snapshot->logits_bytes &&
                (!prompt || latest->tokens > prompt->tokens)) prompt = latest;
            latest = &entry;
        } else if (entry.snapshot->logits_bytes && (!prompt || entry.tokens > prompt->tokens)) {
            prompt = &entry;
        }
        if (entry.pinned && (!anchor || anchor->tokens < entry.tokens)) anchor = &entry;
    }
    if (!latest) return !needs_checkpoint(slot) && !has_mtp;
    const auto demote = [&](const GdnCheckpoint& entry, bool optional) {
        auto& snapshot = *entry.snapshot;
        if (!snapshot.data && !snapshot.pinned_host) return true;
        // For a pin-to-pageable conversion both copies coexist until the copy
        // completes. If there is no staging room, retain the existing pin.
        HostCheckpointBudget::Ticket ticket;
        std::vector<uint8_t> pageable;
        try {
            const auto bytes = snapshot.total_bytes();
            while (!(ticket = reserve_host_snapshot(bytes))) {
                if (!snapshot.data) return true;
                if (optional || bytes > host_checkpoint_limit(bytes, true)) return false;
                if (!demote_archive_snapshot()) return false;
            }
            pageable.resize(snapshot.payload_bytes());
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (snapshot.data) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pageable.data(), snapshot.data.get(), pageable.size(),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
        } else {
            std::copy_n(snapshot.pinned_host.get(), pageable.size(), pageable.data());
        }
        // Changing residency does not change the snapshot; all owners retain one copy.
        snapshot.pageable_host = std::move(pageable);
        snapshot.data.reset();
        snapshot.pinned_host.reset();
        snapshot.host_ticket = std::move(ticket);
        return true;
    };
    selected.reserve(1 + (anchor && latest != anchor) + (prompt && prompt != anchor));
    if (!demote(*latest, false)) return false;
    selected.push_back(*latest);
    if (anchor && latest != anchor) {
        if (!demote(*anchor, false)) return false;
        selected.push_back(*anchor);
    }
    const auto& q4 = weights_.config().qwen4exp;
    const auto needs_pooled = [&](const GdnCheckpoint& entry) {
        if (!entry.snapshot || q4.qsa_block_tokens <= 0 || entry.tokens < q4.qsa_block_tokens) return false;
        const size_t layers = entry.snapshot->qsa_tail_rope.size();
        if (!layers) return false;
        const int cells = entry.tokens / q4.qsa_block_tokens;
        return !(entry.snapshot->qsa_pooled && entry.snapshot->qsa_pooled->covers(layers, cells));
    };
    const size_t trunk_layers = qsa_checkpoint_layers(slot, false);
    int max_trunk_tokens = 0, max_mtp_tokens = 0;
    size_t max_trunk_layers = 0, max_mtp_layers = 0;
    for (const auto& entry : selected) {
        if (!needs_pooled(entry)) continue;
        const size_t layers = entry.snapshot->qsa_tail_rope.size();
        if (layers > trunk_layers && (entry.tokens > max_mtp_tokens ||
            (entry.tokens == max_mtp_tokens && layers > max_mtp_layers))) {
            max_mtp_tokens = entry.tokens;
            max_mtp_layers = layers;
        }
        if (entry.tokens > max_trunk_tokens ||
            (entry.tokens == max_trunk_tokens && layers > max_trunk_layers)) {
            max_trunk_tokens = entry.tokens;
            max_trunk_layers = layers;
        }
    }
    std::shared_ptr<QsaPooledBackup> trunk_backup, mtp_backup;
    if (max_trunk_tokens > 0) {
        if (max_mtp_tokens == max_trunk_tokens && max_mtp_layers > max_trunk_layers) {
            trunk_backup = materialize_qsa_pooled(ctx, slot, max_trunk_tokens, max_mtp_layers,
                                                  /*allow_nvme=*/true, /*saving_slot=*/true, /*allow_borrow=*/true);
            mtp_backup = trunk_backup;
        } else {
            trunk_backup = materialize_qsa_pooled(ctx, slot, max_trunk_tokens, max_trunk_layers,
                                                  /*allow_nvme=*/true, /*saving_slot=*/true, /*allow_borrow=*/true);
            if (!trunk_backup) return false;
            if (max_mtp_tokens > 0 && max_mtp_layers > max_trunk_layers) {
                mtp_backup = materialize_qsa_pooled(ctx, slot, max_mtp_tokens, max_mtp_layers,
                                                    /*allow_nvme=*/true, /*saving_slot=*/true, /*allow_borrow=*/true);
                if (!mtp_backup) return false;
            }
        }
        if (!trunk_backup) return false;
    }
    for (auto& entry : selected) {
        if (!needs_pooled(entry)) continue;
        const size_t layers = entry.snapshot->qsa_tail_rope.size();
        const int cells = entry.tokens / q4.qsa_block_tokens;
        if (mtp_backup && mtp_backup->covers(layers, cells)) {
            entry.snapshot->qsa_pooled = mtp_backup;
        } else if (trunk_backup && trunk_backup->covers(layers, cells)) {
            entry.snapshot->qsa_pooled = trunk_backup;
        } else {
            return false;
        }
    }
    if (prompt && prompt != anchor) {
        // A fork, an exact retry and an append need different boundaries.
        // A system anchor must not exclude reusable prompt logits. Keep them
        // only if already host-backed or affordable after the required state.
        const auto& saved = *prompt->snapshot;
        const bool pooled_ok = !needs_pooled(*prompt) ||
            (mtp_backup && mtp_backup->covers(saved.qsa_tail_rope.size(), prompt->tokens / q4.qsa_block_tokens)) ||
            (trunk_backup && trunk_backup->covers(saved.qsa_tail_rope.size(), prompt->tokens / q4.qsa_block_tokens));
        if (pooled_ok && (!saved.data || !elastic_host::under_pressure(saved.payload_bytes())) && demote(*prompt, true)) {
            if (needs_pooled(*prompt)) {
                const size_t layers = saved.qsa_tail_rope.size();
                const int cells = prompt->tokens / q4.qsa_block_tokens;
                prompt->snapshot->qsa_pooled = (mtp_backup && mtp_backup->covers(layers, cells))
                    ? mtp_backup : trunk_backup;
            }
            selected.push_back(*prompt);
        }
    }
    if (trace_cuda_prefix())
        std::clog << "CUDA prefix archive: latest=" << latest->tokens << " prompt=" << (prompt ? prompt->tokens : 0)
                  << " pinned=" << (anchor ? anchor->tokens : 0) << " saved=" << selected.size()
                  << " pressured=" << elastic_host::under_pressure() << '\n';
    std::ranges::sort(selected, {}, &GdnCheckpoint::tokens);
    return true;
}

bool CudaSessionManager::archive_slot(CudaContext& ctx, CudaSession& slot, bool has_mtp, int keep_prefix,
                                      size_t covered, size_t new_work, bool borrowing) {
    if (slot_local_keys_ || slot.cached_tokens.size() <= covered) return false;
    const auto reusable = reusable_archive_tokens(slot, has_mtp);
    if (reusable <= covered) return false;
    const auto lost = reusable - covered;
    const auto page_bytes = cuda_kv_page_bytes();
    // After this turn, an outgoing device page shared only with older
    // archives must spill once. Evicting its last peer makes it private;
    // retaining that peer leaves an orphan for spill_orphaned_archive_pages.
    std::vector<const CudaKvPool::Table*> archive_owners;
    archive_owners.reserve(archived_slots_.size());
    for (const auto& older : archived_slots_) archive_owners.push_back(&older.pages);
    // fork() initially retains a partial page, but the next write splits it.
    // Reserve the old copy now: the archive would otherwise lose a second
    // victim when spill_orphaned_archive_pages runs after copy-on-write.
    const int shared_tokens = keep_prefix / kKvPageTokens * kKvPageTokens;
    const auto pages = cuda_kv_pool_.private_device_pages(slot.pages, shared_tokens, archive_owners);
    const auto capacity = cuda_kv_pool_.spill_capacity_pages();
    // A fork may initially share every page. Charge at least one page of
    // backing per history: its first divergent write may require a private
    // copy. A borrowed donor is temporarily absent from archived_slots_.
    if (capacity <= size_t(borrowing) || pages > capacity) return false;
    const size_t slots = capacity - size_t(borrowing);
    size_t snapshot_bytes = 0;
    for (const auto& entry : slot.checkpoints)
        if (entry.snapshot && static_cast<size_t>(entry.tokens) == reusable) {
            snapshot_bytes = entry.snapshot->payload_bytes();
            if (entry.snapshot->qsa_pooled_live && !entry.snapshot->qsa_pooled)
                snapshot_bytes = fit_offload::add(
                    snapshot_bytes, qsa_pooled_bytes(entry.tokens, entry.snapshot->qsa_tail_rope.size()));
        }
    const auto& hw = ctx.cost_hardware();
    const auto bytes = pages * page_bytes + snapshot_bytes;
    const auto copies = pages + (snapshot_bytes != 0);
    const auto& profile = ctx.device_profile();
    const double d2h_us = profile.pcie_d2h_latency_us > 0 ? profile.pcie_d2h_latency_us : hw.pcie_latency_us;
    const double transfer = prefix_copy_ms(bytes, copies, profile.pcie_d2h_gbps, d2h_us) +
                            prefix_copy_ms(bytes, copies, hw.pcie_h2d_gbps, hw.pcie_latency_us);
    // An edit wholly inside the shared tail page has no private suffix
    // pages to save. Without timings, use a complete page as the unit of work.
    if (covered && (covered - 1) / kKvPageTokens == (reusable - 1) / kKvPageTokens) return false;
    if (prefix_prefill_ms_per_token_ > 0 && std::isfinite(transfer)
            ? !prefix_restore_worthwhile(transfer, lost * prefix_prefill_ms_per_token_)
            : lost < kKvPageTokens) return false;
    // Plan before demoting anything. Only privately owned spill pages are
    // guaranteed to become available; shared pages cannot be counted twice.
    // Do not trade away more history than either the new work or the work
    // we would actually preserve. An interior borrow cannot displace peers.
    size_t replacement = borrowing ? 0 : std::min(lost, new_work);
    auto free = cuda_kv_pool_.total_spill_free_pages();
    std::vector<size_t> victims;
    if (pages > free || archived_slots_.size() >= slots) {
        if (!replacement) return false;
        std::vector<size_t> order;
        for (size_t i = 0; i < archived_slots_.size(); ++i) order.push_back(i);
        std::ranges::sort(order, {}, [&](size_t i) {
            const auto& a = archived_slots_[i];
            return std::pair(a.cached_tokens.size(), a.last_used);
        });
        for (const auto i : order) {
            const auto& a = archived_slots_[i];
            if (a.cached_tokens.size() > replacement) break;
            const auto release = cuda_kv_pool_.private_spill_pages(a.pages);
            if (!release && archived_slots_.size() - victims.size() < slots) continue;
            replacement -= a.cached_tokens.size();
            victims.push_back(i);
            free += release;
            if (pages <= free && archived_slots_.size() - victims.size() < slots) break;
        }
        if (pages > free || archived_slots_.size() - victims.size() >= slots) return false;
    }
    std::optional<GdnCheckpoint> disk_prompt;
    if (const auto* checkpoint = canonical_disk_checkpoint(slot.checkpoints, slot.cached_tokens.size()))
        disk_prompt = *checkpoint;
    ArchivedSlot archived;
    if (!prune_and_demote_archive_checkpoints(ctx, slot, has_mtp, archived.checkpoints)) return false;
    // Checkpoint demotion may have consumed auxiliary NVMe capacity.
    size_t available = cuda_kv_pool_.total_spill_free_pages();
    for (const auto i : victims) available += cuda_kv_pool_.private_spill_pages(archived_slots_[i].pages);
    if (pages > available) return false;
    std::vector<GdnCheckpoint> retained;
    for (const auto& entry : slot.checkpoints)
        if (entry.tokens <= keep_prefix) retained.push_back(entry);
    if (archived_slots_.size() + 1 + size_t(borrowing) > archived_slots_.capacity())
        archived_slots_.reserve(std::min(capacity, archived_slots_.size() * 2 + 1 + size_t(borrowing)));
    CudaKvPool::Table shared;
    cuda_kv_pool_.fork(shared, slot.pages, keep_prefix);
    try {
        std::ranges::sort(victims, std::greater{});
        for (const auto i : victims) {
            cuda_kv_pool_.truncate(archived_slots_[i].pages, 0);
            archived_slots_.erase(archived_slots_.begin() + static_cast<std::ptrdiff_t>(i));
        }
        if (!victims.empty()) refresh_nvme_footprint();
        if (!cuda_kv_pool_.spill_table_suffix_to_host(ctx, slot.pages, keep_prefix)) {
            cuda_kv_pool_.truncate(shared, 0);
            return false;
        }
        if (elastic_host::under_pressure()) {
            cuda_kv_pool_.demote_host_pages_to_nvme();
            elastic_host::reclaim_after_inference_phase();
        }
    } catch (...) {
        cuda_kv_pool_.truncate(shared, 0);
        throw;
    }
    archived.pages = std::exchange(slot.pages, std::move(shared));
    archived.cached_tokens = std::move(slot.cached_tokens);
    archived.cached_images = std::move(slot.cached_images);
    archived.mtp_kv_valid_len = std::exchange(slot.mtp_kv_valid_len,
                                             std::min(slot.mtp_kv_valid_len, keep_prefix));
    archived.cached_fused = slot.cached_fused;
    archived.last_used = slot.last_used;
    slot.checkpoints = std::move(retained);
    const auto disk_checkpoints = disk_prompt ? std::span<const GdnCheckpoint>(&*disk_prompt, 1) :
                                                std::span<const GdnCheckpoint>(archived.checkpoints);
    persist_archive(ctx, archived.pages, archived.cached_tokens, archived.cached_images,
                    disk_checkpoints, archived.mtp_kv_valid_len, archived.cached_fused, false, &slot);
    archived_slots_.push_back(std::move(archived));
    while (elastic_host::under_pressure() && demote_archive_snapshot()) {}
    return true;
}

void CudaSessionManager::set_num_slots(int n) {
    if (num_leases_) throw std::logic_error("Cannot resize slots while serving requests");
    if (n < 1) throw std::invalid_argument("Expected --slots >= 1");
    const auto count = static_cast<size_t>(n);
    if (count > 1 || active_slot_ >= count) clear_archived_slot();
    if (active_slot_ >= count) {
        invalidate_graph_();
        active_slot_ = 0;
    }
    for (size_t i = count; i < cuda_slots_.size(); ++i) {
        if (cuda_slots_[i]) cuda_kv_pool_.truncate(cuda_slots_[i]->pages, 0);
    }
    cuda_slots_.resize(count);
}

size_t CudaSessionManager::session_storage_bytes() const {
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    size_t table_bytes = 0;
    const auto& loop_plan = weights_.loop_plan();
    size_t base_kv = 0;
    for (const auto& layer : weights_.dense_layers()) {
        if (layer.kv_source_layer >= 0) continue;
        ++base_kv;
        table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
        if (layer.dsa.active()) {
            table_bytes += aligned(static_cast<size_t>(layer.cfg.max_seq_len) * layer.dsa.head_dim * sizeof(float));
        }
    }
    if (loop_plan.enabled()) {
        for (size_t s = base_kv; s < loop_plan.kv_slot_to_dense.size(); ++s) {
            const auto& layer = weights_.dense_layers()[loop_plan.kv_slot_to_dense[s]];
            table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
            if (layer.dsa.active()) {
                table_bytes += aligned(static_cast<size_t>(layer.cfg.max_seq_len) * layer.dsa.head_dim * sizeof(float));
            }
        }
    }
    size_t state_bytes = 0;
    for (const auto& layer : weights_.gdn_layers()) {
        const auto& g = layer.cfg;
        state_bytes += aligned(static_cast<size_t>(layer.conv_w.shape[0]) * 3 * sizeof(float)) +
                       aligned(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim *
                               dtype_type_size(gdn_state_dtype_));
    }
    if (loop_plan.enabled()) {
        for (size_t s = weights_.gdn_layers().size(); s < loop_plan.gdn_slot_to_gdn.size(); ++s) {
            const auto& layer = weights_.gdn_layers()[loop_plan.gdn_slot_to_gdn[s]];
            const auto& g = layer.cfg;
            state_bytes += aligned(static_cast<size_t>(layer.conv_w.shape[0]) * 3 * sizeof(float)) +
                           aligned(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim *
                                   dtype_type_size(gdn_state_dtype_));
        }
    }
    const auto& q4 = weights_.config().qwen4exp;
    size_t qsa_bytes = 0;
    if (q4.enabled()) {
        if (weights_.has_native_mtp()) qsa_bytes += aligned(4 * sizeof(int32_t));
        if (q4.has_ple() && q4.ple_conv_kernel > 1) {
            const size_t hist = static_cast<size_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
            state_bytes += aligned(hist * static_cast<size_t>(q4.residual_streams) * weights_.config().dense.hidden_size * sizeof(float));
        }
        const int qsa_n = loop_plan.enabled()
            ? static_cast<int>(loop_plan.qsa_slot_to_qsa.size())
            : weights_.qwen4exp().qsa_layer_count;
        if (qsa_n > 0 && q4.qsa_block_tokens > 0) {
            const size_t max_pools = static_cast<size_t>((weights_.config().dense.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens);
            const size_t idx_dim = static_cast<size_t>(q4.indexer_key_length);
            const size_t full_pool_bytes = aligned(max_pools * idx_dim * sizeof(float));
            int dev = 0;
            (void)cudaGetDevice(&dev);
            const bool elastic_pooled = full_pool_bytes > (size_t{2} << 20) && VmmElasticKv::is_supported(dev);
            const size_t pooled_budget = elastic_pooled ? (size_t{2} << 20) : full_pool_bytes;
            const size_t tail_bytes = aligned(static_cast<size_t>(q4.qsa_block_tokens) * idx_dim * sizeof(float)) +
                aligned(4 * sizeof(int32_t));
            qsa_bytes += static_cast<size_t>(qsa_n) * (pooled_budget + tail_bytes);
            if (weights_.has_native_mtp() && weights_.qwen4exp().layers.back().qsa_index >= 0)
                qsa_bytes += tail_bytes;
        }
    }
    const auto& v4 = weights_.config().deepseek_v4;
    if (v4.enabled()) {
        const int max_s = weights_.config().dense.max_seq_len;
        const int hd = weights_.config().dense.head_dim;
        for (const auto& layer : weights_.deepseek_v4().layers) {
            qsa_bytes += aligned(static_cast<size_t>(max_s) * hd * sizeof(float));
            if (layer.attn_kind == 1 || layer.attn_kind == 2) {
                const int r = std::max(1, layer.compress_rate);
                const size_t max_w = std::max<size_t>(1, static_cast<size_t>((max_s + r - 1) / r));
                const bool is_csa = layer.attn_kind == 2;
                const int raw_d = is_csa ? 2 * hd : hd;
                qsa_bytes += aligned(max_w * hd * sizeof(float)) +
                             2 * aligned(static_cast<size_t>(r) * raw_d * sizeof(float));
                if (is_csa) {
                    const int id = v4.index_head_dim;
                    qsa_bytes += 2 * aligned(static_cast<size_t>(r) * hd * sizeof(float)) +
                                 aligned(max_w * id * sizeof(float)) +
                                 2 * aligned(static_cast<size_t>(r) * (2 * id) * sizeof(float)) +
                                 2 * aligned(static_cast<size_t>(r) * id * sizeof(float));
                }
            }
        }
    }
    return table_bytes + state_bytes + qsa_bytes;
}

std::unique_ptr<CudaSessionManager::CudaSession> CudaSessionManager::make_cuda_session() const {
    auto slot = std::make_unique<CudaSession>();
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    size_t table_bytes = 0;
    const auto& loop_plan = weights_.loop_plan();
    size_t base_kv = 0;
    for (const auto& layer : weights_.dense_layers()) {
        if (layer.kv_source_layer >= 0) continue;
        ++base_kv;
        table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
        if (layer.dsa.active()) {
            table_bytes += aligned(static_cast<size_t>(layer.cfg.max_seq_len) * layer.dsa.head_dim * sizeof(float));
        }
    }
    if (loop_plan.enabled()) {
        for (size_t s = base_kv; s < loop_plan.kv_slot_to_dense.size(); ++s) {
            const auto& layer = weights_.dense_layers()[loop_plan.kv_slot_to_dense[s]];
            table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
            if (layer.dsa.active()) {
                table_bytes += aligned(static_cast<size_t>(layer.cfg.max_seq_len) * layer.dsa.head_dim * sizeof(float));
            }
        }
    }
    size_t state_bytes = 0;
    for (const auto& layer : weights_.gdn_layers()) {
        const auto& g = layer.cfg;
        slot->gdn.push_back({
            Tensor::from_shape({layer.conv_w.shape[0], 3}, DType::F32, Backend::CUDA),
            Tensor::from_shape({g.num_v_heads, g.head_k_dim, g.head_v_dim}, gdn_state_dtype_, Backend::CUDA)});
        state_bytes += aligned(slot->gdn.back().convolution.nbytes()) + aligned(slot->gdn.back().recurrence.nbytes());
    }
    if (loop_plan.enabled()) {
        for (size_t s = weights_.gdn_layers().size(); s < loop_plan.gdn_slot_to_gdn.size(); ++s) {
            const auto& layer = weights_.gdn_layers()[loop_plan.gdn_slot_to_gdn[s]];
            const auto& g = layer.cfg;
            slot->gdn.push_back({
                Tensor::from_shape({layer.conv_w.shape[0], 3}, DType::F32, Backend::CUDA),
                Tensor::from_shape({g.num_v_heads, g.head_k_dim, g.head_v_dim}, gdn_state_dtype_, Backend::CUDA)});
            state_bytes += aligned(slot->gdn.back().convolution.nbytes()) + aligned(slot->gdn.back().recurrence.nbytes());
        }
    }
    const auto& q4 = weights_.config().qwen4exp;
    size_t qsa_bytes = 0;
    int64_t ple_hist = 0, ple_hc_dim = 0;
    if (q4.enabled()) {
        if (weights_.has_native_mtp()) {
            slot->qwen4exp.draft_last_mrope = Tensor::from_shape({4}, DType::I32, Backend::CUDA);
            qsa_bytes += aligned(slot->qwen4exp.draft_last_mrope.nbytes());
        }
        if (q4.has_ple() && q4.ple_conv_kernel > 1) {
            ple_hist = static_cast<int64_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
            ple_hc_dim = static_cast<int64_t>(q4.residual_streams) * weights_.config().dense.hidden_size;
            slot->qwen4exp.ple_conv_state = Tensor::from_shape({ple_hist, ple_hc_dim}, DType::F32, Backend::CUDA);
            state_bytes += aligned(slot->qwen4exp.ple_conv_state.nbytes());
        }
        const int qsa_n = loop_plan.enabled()
            ? static_cast<int>(loop_plan.qsa_slot_to_qsa.size())
            : weights_.qwen4exp().qsa_layer_count;
        if (qsa_n > 0 && q4.qsa_block_tokens > 0) {
            const int64_t max_pools = (weights_.config().dense.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens;
            const int64_t idx_dim = q4.indexer_key_length;
            const size_t cell_bytes = static_cast<size_t>(idx_dim) * sizeof(float);
            const size_t full_pool_bytes = static_cast<size_t>(max_pools) * cell_bytes;
            int dev = 0;
            (void)cudaGetDevice(&dev);
            const bool try_elastic = full_pool_bytes > (size_t{2} << 20) && VmmElasticKv::is_supported(dev);
            slot->qwen4exp.qsa.resize(static_cast<size_t>(qsa_n));
            for (int q = 0; q < qsa_n; ++q) {
                slot->qwen4exp.qsa[q].pooled_k = Tensor::from_shape({max_pools, idx_dim}, DType::F32, Backend::CUDA);
                slot->qwen4exp.qsa[q].raw_tail_k = Tensor::from_shape({q4.qsa_block_tokens, idx_dim}, DType::F32, Backend::CUDA);
                slot->qwen4exp.qsa[q].tail_positions = Tensor::from_shape({4}, DType::I32, Backend::CUDA);
                if (try_elastic) {
                    auto vmm = std::make_shared<VmmElasticKv>();
                    VmmElasticKv::Config vcfg;
                    vcfg.cell_bytes = cell_bytes;
                    vcfg.max_cells = static_cast<int>(max_pools);
                    const int init_cells = std::max(1, static_cast<int>(std::min<size_t>(
                        static_cast<size_t>(max_pools), (size_t{2} << 20) / cell_bytes)));
                    vcfg.initial_cells = init_cells;
                    vcfg.fixed_cells = init_cells;
                    vcfg.chunk_bytes = size_t{2} << 20;
                    vcfg.device = dev;
                    if (vmm->init(vcfg)) {
                        slot->qwen4exp.qsa[q].pooled_k_vmm = std::move(vmm);
                        slot->qwen4exp.qsa[q].pooled_k.data = slot->qwen4exp.qsa[q].pooled_k_vmm->base();
                    }
                }
                if (!slot->qwen4exp.qsa[q].pooled_k_vmm) {
                    qsa_bytes += aligned(slot->qwen4exp.qsa[q].pooled_k.nbytes());
                }
                qsa_bytes += aligned(slot->qwen4exp.qsa[q].raw_tail_k.nbytes()) +
                             aligned(slot->qwen4exp.qsa[q].tail_positions.nbytes());
            }
            if (weights_.has_native_mtp() && weights_.qwen4exp().layers.back().qsa_index >= 0) {
                auto& draft = slot->qwen4exp.chained_draft_qsa;
                draft.raw_tail_k = Tensor::from_shape({q4.qsa_block_tokens, idx_dim}, DType::F32, Backend::CUDA);
                draft.tail_positions = Tensor::from_shape({4}, DType::I32, Backend::CUDA);
                qsa_bytes += aligned(draft.raw_tail_k.nbytes()) + aligned(draft.tail_positions.nbytes());
            }
        }
    }
    const auto& v4 = weights_.config().deepseek_v4;
    if (v4.enabled()) {
        const int max_s = weights_.config().dense.max_seq_len;
        const int hd = weights_.config().dense.head_dim;
        for (const auto& layer : weights_.deepseek_v4().layers) {
            qsa_bytes += aligned(static_cast<size_t>(max_s) * hd * sizeof(float));
            if (layer.attn_kind == 1 || layer.attn_kind == 2) {
                const int r = std::max(1, layer.compress_rate);
                const size_t max_w = std::max<size_t>(1, static_cast<size_t>((max_s + r - 1) / r));
                const bool is_csa = layer.attn_kind == 2;
                const int raw_d = is_csa ? 2 * hd : hd;
                qsa_bytes += aligned(max_w * hd * sizeof(float)) +
                             2 * aligned(static_cast<size_t>(r) * raw_d * sizeof(float));
                if (is_csa) {
                    const int id = v4.index_head_dim;
                    qsa_bytes += 2 * aligned(static_cast<size_t>(r) * hd * sizeof(float)) +
                                 aligned(max_w * id * sizeof(float)) +
                                 2 * aligned(static_cast<size_t>(r) * (2 * id) * sizeof(float)) +
                                 2 * aligned(static_cast<size_t>(r) * id * sizeof(float));
                }
            }
        }
    }
    slot->storage.init(table_bytes + state_bytes + qsa_bytes);
    slot->dsa_keys.resize(weights_.dense_layers().size());
    for (size_t li = 0; li < weights_.dense_layers().size(); ++li) {
        const auto& layer = weights_.dense_layers()[li];
        const auto& d = layer.cfg;
        const bool mla = d.mla.latent_rank > 0;
        slot->kv.push_back(layer.kv_source_layer >= 0 ? CudaKvView{} :
            make_cuda_kv_view(slot->storage, cuda_kv_dtype_, d.max_seq_len, d.num_key_value_heads,
                              mla ? d.mla.latent_width() : d.head_dim, mla));
        if (layer.dsa.active()) {
            slot->dsa_keys[li] = slot->storage.alloc_tensor({d.max_seq_len, layer.dsa.head_dim}, DType::F32);
        }
    }
    if (loop_plan.enabled() && loop_plan.kv_slot_to_dense.size() > base_kv) {
        const size_t extra_kv = loop_plan.kv_slot_to_dense.size() - base_kv;
        slot->dsa_keys.resize(slot->kv.size() + extra_kv);
        for (size_t s = base_kv; s < loop_plan.kv_slot_to_dense.size(); ++s) {
            const auto& layer = weights_.dense_layers()[loop_plan.kv_slot_to_dense[s]];
            const auto& d = layer.cfg;
            const bool mla = d.mla.latent_rank > 0;
            const size_t idx = slot->kv.size();
            slot->kv.push_back(make_cuda_kv_view(slot->storage, cuda_kv_dtype_, d.max_seq_len,
                                                 d.num_key_value_heads,
                                                 mla ? d.mla.latent_width() : d.head_dim, mla));
            if (layer.dsa.active()) {
                slot->dsa_keys[idx] = slot->storage.alloc_tensor({d.max_seq_len, layer.dsa.head_dim}, DType::F32);
            }
        }
    }
    if (state_bytes != 0) {
        slot->gdn_data = slot->storage.alloc(state_bytes);
        slot->ssm_bytes = state_bytes;
        auto* data = static_cast<uint8_t*>(slot->gdn_data);
        for (auto& state : slot->gdn) {
            state.convolution.data = data;
            data += aligned(state.convolution.nbytes());
            state.recurrence.data = data;
            data += aligned(state.recurrence.nbytes());
        }
        if (ple_hist > 0) {
            slot->qwen4exp.ple_conv_state.data = data;
            data += aligned(slot->qwen4exp.ple_conv_state.nbytes());
        }
    }
    for (auto& qs : slot->qwen4exp.qsa) {
        if (!qs.pooled_k_vmm) qs.pooled_k.data = slot->storage.alloc(qs.pooled_k.nbytes());
        qs.raw_tail_k.data = slot->storage.alloc(qs.raw_tail_k.nbytes());
        qs.tail_positions.data = slot->storage.alloc(qs.tail_positions.nbytes());
    }
    auto& draft = slot->qwen4exp.chained_draft_qsa;
    if (draft.raw_tail_k.ndim != 0) {
        draft.raw_tail_k.data = slot->storage.alloc(draft.raw_tail_k.nbytes());
        draft.tail_positions.data = slot->storage.alloc(draft.tail_positions.nbytes());
    }
    auto& last_mrope = slot->qwen4exp.draft_last_mrope;
    if (last_mrope.ndim != 0) last_mrope.data = slot->storage.alloc(last_mrope.nbytes());
    if (v4.enabled()) {
        const int max_s = weights_.config().dense.max_seq_len;
        const int hd = weights_.config().dense.head_dim;
        slot->deepseek_v4.layers.resize(weights_.deepseek_v4().layers.size());
        for (size_t i = 0; i < weights_.deepseek_v4().layers.size(); ++i) {
            const auto& layer = weights_.deepseek_v4().layers[i];
            auto& st = slot->deepseek_v4.layers[i];
            st.main_kv = slot->storage.alloc_tensor({max_s, hd}, DType::F32);
            if (layer.attn_kind == 1 || layer.attn_kind == 2) {
                const int r = std::max(1, layer.compress_rate);
                const int max_w = std::max(1, (max_s + r - 1) / r);
                const bool is_csa = layer.attn_kind == 2;
                const int raw_d = is_csa ? 2 * hd : hd;
                st.comp_kv = slot->storage.alloc_tensor({max_w, hd}, DType::F32);
                st.comp_tail_kv = slot->storage.alloc_tensor({r, raw_d}, DType::F32);
                st.comp_tail_gate = slot->storage.alloc_tensor({r, raw_d}, DType::F32);
                if (is_csa) {
                    const int id = v4.index_head_dim;
                    st.comp_overlap_kv = slot->storage.alloc_tensor({r, hd}, DType::F32);
                    st.comp_overlap_gate = slot->storage.alloc_tensor({r, hd}, DType::F32);
                    st.idx_comp_kv = slot->storage.alloc_tensor({max_w, id}, DType::F32);
                    st.idx_tail_kv = slot->storage.alloc_tensor({r, 2 * id}, DType::F32);
                    st.idx_tail_gate = slot->storage.alloc_tensor({r, 2 * id}, DType::F32);
                    st.idx_overlap_kv = slot->storage.alloc_tensor({r, id}, DType::F32);
                    st.idx_overlap_gate = slot->storage.alloc_tensor({r, id}, DType::F32);
                }
            }
        }
    }
    return slot;
}

void CudaSessionManager::release_cuda_sessions() {
    invalidate_graph_();
    if (kv_disk_cache_) kv_disk_cache_->update_index_after_write(true);
    clear_archived_slot();
    for (auto& slot : cuda_slots_) slot.reset();
    for (const auto& pool : weights_.moe_pools()) {
        if (pool) pool->emergency_regrow_cb = {};
    }
    cuda_kv_pool_.release();
    covered_demotion_ = regrow_margin_ = 0;
    last_prefix_prepare_ms_ = 0.0;
    refresh_nvme_footprint();
    if (expert_slab_bytes_) ++expert_residency_gen_;
    expert_slabs_.clear();
    expert_slab_bytes_ = 0;
    graph_reserve_bytes_ = 0;
    active_slot_ = 0;
    slot_clock_ = 0;
    num_leases_ = leased_pages_ = 0;
    prefix_prefill_ms_per_token_ = 0;
}

std::vector<CudaSessionManager::GdnCheckpoint>::iterator
CudaSessionManager::checkpoint_victim(CudaSession& slot, int next_tokens, size_t host_shortfall) {
    auto& entries = slot.checkpoints;
    if (entries.empty()) return entries.end();
    const auto [first, tail] = std::ranges::minmax_element(entries, {}, &GdnCheckpoint::tokens);
    const int end = std::max(next_tokens, tail->tokens);
    // One rollback point per doubling of the restorable span: sub-page
    // offsets, then whole pages. A long fixed prefix gives no extra slots.
    // Budget for the scales even if a single append coalesces several bands;
    // live VRAM headroom and host credit still gate every allocation.
    const auto band = [end](int t) { return std::bit_width(static_cast<unsigned>(end - t)); };
    const size_t scales = band(first->tokens);
    if (!host_shortfall && entries.size() <= scales + 1) return entries.end();
    // A generated tail can also have logits. Protect the latest real prompt by
    // kind, the explicit anchor and the live MTP boundary independently.
    const auto prompt = std::ranges::max_element(entries, {}, &GdnCheckpoint::retention_priority);
    auto victim = entries.end();
    size_t optional = 0;
    std::tuple<bool, bool, bool, double> least{};
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it == prompt || it->pinned || it->tokens == slot.mtp_kv_valid_len ||
            (!host_shortfall && it == tail) ||
            (host_shortfall && (!it->snapshot || !it->snapshot->on_host()))) continue;
        ++optional;
        // With restorable lengths l < t < r, removing t adds t-l replay
        // tokens at each branch position in [t,r). This only ranks saved
        // states in one history; restore still validates tokens and images.
        int left = 0, right = 0;
        bool unique = true;
        for (const auto& other : entries) {
            if (it->snapshot->mtp_hidden_bytes && !other.snapshot->mtp_hidden_bytes) continue;
            if (other.tokens != it->tokens && band(other.tokens) == band(it->tokens)) unique = false;
            if (other.tokens < it->tokens) left = std::max(left, other.tokens);
            if (other.tokens > it->tokens && (!right || other.tokens < right)) right = other.tokens;
        }
        // Keep the live append endpoint until no interior candidate remains.
        const auto loss = right ? int64_t{it->tokens - left} * (right - it->tokens)
                                : std::numeric_limits<int64_t>::max();
        // Under actual byte pressure prefer the least replay per byte freed.
        // Dropping a shared reference alone cannot release any host credit.
        const size_t freed = host_shortfall && it->snapshot.use_count() == 1
            ? std::min(host_shortfall, it->snapshot->total_bytes()) : 0;
        const auto rank = std::tuple{host_shortfall && !freed, !right, !host_shortfall && unique,
                                    static_cast<double>(loss) / static_cast<double>(freed ? freed : 1)};
        if (victim == entries.end() || rank < least) {
            victim = it;
            least = rank;
        }
    }
    return !host_shortfall && optional <= scales ? entries.end() : victim;
}

uint8_t* CudaSessionManager::allocate_host_checkpoint(GdnSnapshot& snapshot, CudaSession* saving_slot,
                                                      int prompt_tokens, bool anchor) {
    const size_t bytes = snapshot.total_bytes();
    const auto& credit = cuda_kv_pool_.checkpoints();
    // Avoid spending spill space on every intermediate decode checkpoint,
    // optional dense logits or the device copies about to sleep.
    const auto limit = host_checkpoint_limit(bytes, saving_slot && (prompt_tokens || anchor));
    if (bytes > limit || credit.used() > limit) return nullptr;
    auto evict_one = [&](size_t shortfall) {
        // Ordinary eviction never orphans a live or archived KV history.
        for (const auto& slot : cuda_slots_) {
            if (!slot || (slot.get() != saving_slot && slot->lease_end_pages)) continue;
            const auto victim = checkpoint_victim(*slot, 0, shortfall);
            if (victim == slot->checkpoints.end()) continue;
            trace_checkpoint_eviction(victim->tokens, "host_budget");
            slot->checkpoints.erase(victim);
            return true;
        }
        return demote_archive_snapshot() || evict_archive();
    };
    size_t used = credit.used();
    size_t deferred_bytes = 0;
    size_t deferred_pinned = 0;
    int deferred_victim_tokens = -1;
    while (used > limit - bytes) {
        if (!saving_slot) return nullptr;
        if (!evict_one(used - (limit - bytes))) {
            // A growing prompt may fit alongside its system anchor but not alongside
            // both the anchor and the preceding prompt. Only roll the active slot's
            // private snapshot, keeping a complete rollback point even if allocation
            // fails. Decode and opportunistic checkpoints must not displace a prompt.
            if (!prompt_tokens) return nullptr;
            auto& entries = saving_slot->checkpoints;
            const auto latest = std::max_element(entries.begin(), entries.end(),
                [](const auto& a, const auto& b) { return a.tokens < b.tokens; });
            if (latest == entries.end() || latest->tokens >= prompt_tokens || latest->pinned ||
                latest->snapshot.use_count() != 1 || !latest->snapshot->on_host() ||
                used - latest->snapshot->total_bytes() > limit - bytes)
                return nullptr;
            const bool mtp = snapshot.mtp_hidden_bytes != 0;
            // Mid-prefill intermediate checkpoints exist only to preserve partial progress
            // until the prompt finishes; always allow rolling them into the final prompt
            // checkpoint once the prompt reaches completion.
            if (latest->kind != CheckpointKind::intermediate &&
                std::none_of(entries.begin(), entries.end(), [&](const auto& entry) {
                    return entry.pinned && entry.tokens < latest->tokens &&
                           (!mtp || entry.tokens <= saving_slot->mtp_kv_valid_len) &&
                           checkpoint_complete(*saving_slot, entry, mtp);
                }))
                return nullptr;
            // Defer erasing the victim until credit.reserve() and backing allocation
            // both succeed so an allocation failure preserves the checkpoint intact.
            deferred_bytes = latest->snapshot->total_bytes();
            deferred_pinned = latest->snapshot->pinned_host ? latest->snapshot->payload_bytes() : 0;
            deferred_victim_tokens = latest->tokens;
            break;
        }
        used = credit.used();
    }
    const size_t effective_limit = fit_offload::add(limit, deferred_bytes);
    try {
        snapshot.host_ticket = credit.reserve(bytes, effective_limit);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
    if (!snapshot.host_ticket) return nullptr;
    const size_t payload = snapshot.payload_bytes();
    uint8_t* dst = nullptr;
    const size_t effective_pinned = credit.pinned() - std::min(credit.pinned(), deferred_pinned);
    if (credit.can_pin() &&
        payload <= host_pinned_budget_bytes_ - std::min(effective_pinned, host_pinned_budget_bytes_)) {
        const auto alloc = cuda_host_alloc(&dst, payload);
        if (alloc == cudaSuccess) {
            snapshot.pinned_host.reset(dst);
            snapshot.host_ticket->pin(payload);
        } else {
            if (alloc != cudaErrorMemoryAllocation) FUSIONRT_CUDA_CHECK(alloc);
            (void)cudaGetLastError();
        }
    }
    if (!dst) {
        try {
            snapshot.pageable_host.resize(payload);
        } catch (const std::bad_alloc&) {
            snapshot.host_ticket.reset();
            return nullptr;
        }
        dst = snapshot.pageable_host.data();
    }
    if (deferred_victim_tokens >= 0 && saving_slot) {
        auto& entries = saving_slot->checkpoints;
        const auto victim = std::find_if(entries.begin(), entries.end(),
            [deferred_victim_tokens](const GdnCheckpoint& c) { return c.tokens == deferred_victim_tokens; });
        if (victim != entries.end()) {
            trace_checkpoint_eviction(victim->tokens, "prompt_rollover");
            entries.erase(victim);
        }
    }
    return dst;
}

void CudaSessionManager::sleep_idle(CudaContext& ctx, std::span<CudaSparseMoELayer> moe_layers) {
    require_no_leases();
    if (!initialized()) return;
    ctx.synchronize();
    flush_kv_disk_cache(ctx);
    refresh_nvme_footprint();
    invalidate_graph_();
    invalidate_qwen4exp_graphs();
    reclaim_cuda_expert_slabs(ctx, 0, true, moe_layers);

    // Use the runtime host ceiling. If a checkpoint does not fit, retain the
    // device copy rather than discarding the only reusable recurrent prefix.
    std::unordered_map<const GdnSnapshot*, std::shared_ptr<GdnSnapshot>> demoted;
    auto demote_list = [&](std::vector<GdnCheckpoint>& list) {
        for (auto it = list.rbegin(); it != list.rend(); ++it) {
            auto& entry = *it;
            if (!entry.snapshot || !entry.snapshot->data) continue;
            auto [cached, first] = demoted.try_emplace(entry.snapshot.get());
            if (first) {
                const auto& src = *entry.snapshot;
                auto host = std::make_shared<GdnSnapshot>();
                host->ssm_bytes = src.ssm_bytes;
                host->logits_bytes = src.logits_bytes;
                host->mtp_hidden_bytes = src.mtp_hidden_bytes;
                host->qsa_bytes = src.qsa_bytes;
                host->qsa_pooled_live = src.qsa_pooled_live;
                host->qsa_pooled = src.qsa_pooled;
                host->qsa_tail_rope = src.qsa_tail_rope;
                if (auto* dst = allocate_host_checkpoint(*host, nullptr)) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src.data.get(), src.payload_bytes(),
                                                        cudaMemcpyDeviceToHost, ctx.stream()));
                    ctx.synchronize();
                    cached->second = std::move(host);
                }
            }
            if (cached->second) entry.snapshot = cached->second;
        }
    };
    for (auto& archived : archived_slots_) demote_list(archived.checkpoints);
    for (auto& slot : cuda_slots_) if (slot) demote_list(slot->checkpoints);
    demoted.clear();  // Do not keep charges alive when spill retries evict a history.

    const auto spill_all = [&] {
        std::vector<CudaKvPool::Table*> tables;
        for (const auto& slot : cuda_slots_) if (slot) tables.push_back(&slot->pages);
        for (auto& archived : archived_slots_) tables.push_back(&archived.pages);
        return cuda_kv_pool_.spill_tables_to_host(ctx, tables);
    };
    for (;;) {
        if (spill_all()) break;
        if (evict_archive()) continue;
        // A shared page cannot be retired by spilling its owners individually.
        // Drop the oldest remaining history as a unit and retry the shared set.
        CudaSession* victim = nullptr;
        for (const auto& slot : cuda_slots_) {
            if (!slot || slot->cached_tokens.empty()) continue;
            if (!victim || slot->last_used < victim->last_used) victim = slot.get();
        }
        if (!victim) {
            for (const auto& slot : cuda_slots_) if (slot) cuda_kv_pool_.truncate(slot->pages, 0);
            break;
        }
        cuda_kv_pool_.truncate(victim->pages, 0);
        timed_qsa_trim([&] { return trim_qsa_backing(*victim, 0, &ctx); });
        clear_slot_state(*victim);
    }
    ctx.synchronize();
    cuda_kv_pool_.release_unused_tail();
    for (auto& slot : cuda_slots_) {
        if (!slot) continue;
        // Materialize at most one shared QsaPooledBackup per surviving slot so
        // trim_sleeping_qsa can safely drop GPU pooled_k backing to 0 when backed
        // on host or NVMe (and retain GPU pooled_k if neither can hold it).
        (void)materialize_slot_qsa_pooled(ctx, *slot, /*allow_nvme=*/true, /*saving_slot=*/false,
                                          /*allow_borrow=*/false);
        trim_sleeping_qsa(*slot);
    }
}

void CudaSessionManager::clear_cuda_history() {
    clear_slot_state(active());
}

void CudaSessionManager::retain_tokens(std::span<const int32_t> tokens, bool fused,
                                       std::span<const CudaPrefixImage> images) {
    auto& slot = active();
    slot.cached_tokens.assign(tokens.begin(), tokens.end());
    const auto end = std::upper_bound(images.begin(), images.end(), static_cast<int>(tokens.size()),
        [](int n, const auto& image) { return n < image.end; });
    slot.cached_images.assign(images.begin(), end);
    slot.cached_fused = fused;
    rebuild_prefix_history(slot, tokens, images);
}

bool CudaSessionManager::rollback_to_prefix(CudaContext& ctx, std::span<const int32_t> tokens, int limit, bool fused,
                                            std::span<const CudaPrefixImage> images) {
    (void)cudaStreamSynchronize(ctx.stream());
    const int target = image_prefix_boundary(images, std::min(limit, static_cast<int>(tokens.size())));
    if (target <= 0) {
        clear_cuda_history();
        truncate(0);
        timed_qsa_trim([&] { return trim_qsa_backing(active(), 0); });
        return false;
    }
    auto& slot = active();
    if (needs_checkpoint(slot)) {
        const GdnCheckpoint* best = nullptr;
        for (const auto& entry : slot.checkpoints) {
            if (entry.tokens <= target && (!best || entry.tokens > best->tokens) &&
                image_prefix_boundary(images, entry.tokens) == entry.tokens &&
                checkpoint_complete(slot, entry, false))
                best = &entry;
        }
        if (!best) {
            clear_cuda_history();
            truncate(0);
            timed_qsa_trim([&] { return trim_qsa_backing(slot, 0); });
            return false;
        }
        const int keep_tokens = best->tokens;
        SnapshotStage staged;
        if (best->snapshot->on_nvme() && !staged.read(*best->snapshot, *this)) {
            clear_cuda_history();
            truncate(0);
            timed_qsa_trim([&] { return trim_qsa_backing(slot, 0); });
            return false;
        }
        const bool pooled_on_gpu = qsa_live_pooled_valid(slot, keep_tokens, best->snapshot->qsa_tail_rope.size());
        if (!restore_checkpoint_state(ctx, slot, *best, staged.bytes(), pooled_on_gpu)) {
            clear_cuda_history();
            truncate(0);
            timed_qsa_trim([&] { return trim_qsa_backing(slot, 0); });
            return false;
        }
        ctx.synchronize();
        truncate(keep_tokens);
        timed_qsa_trim([&] { return trim_qsa_backing(slot, keep_tokens); });
        retain_tokens(tokens.first(keep_tokens), fused, images);
        return true;
    }
    truncate(target);
    retain_tokens(tokens.first(target), fused, images);
    return true;
}

void CudaSessionManager::truncate(int tokens) {
    auto& slot = active();
    cuda_kv_pool_.truncate(slot.pages, tokens);
    slot.mtp_kv_valid_len = std::min(slot.mtp_kv_valid_len, tokens);
    std::erase_if(slot.checkpoints, [=](const auto& entry) { return entry.tokens > tokens; });
}

void CudaSessionManager::select_slot(size_t index) {
    if (!cuda_slots_[index]) cuda_slots_[index] = make_cuda_session();
    if (active_slot_ != index) {
        invalidate_graph_();
        active_slot_ = index;
    }
}

// With recurrent state, slot-local indices or image embeddings, never discard a paused table.
// In lease order, each turn must fit at its end alongside the later turns'
// current pages. Finished predecessors release their storage before the next
// takes over. Do not promise disk space shared with auxiliary snapshots.
size_t CudaSessionManager::lease_backing_pages(uint64_t order, size_t pages, bool may_spill) const {
    // Replace the renewing lease's old charge. A parked text-only table can
    // be replayed, but an active one still needs its own device pages.
    size_t peak = pages;
    for (const auto& slot : cuda_slots_) {
        if (!slot || slot->last_used == order) continue;
        peak += slot->leased_pages + (slot->lease_replayable ? 0 : slot->parked_pages);
    }
    for (const auto& older : cuda_slots_) {
        if (!older || !older->lease_end_pages) continue;
        size_t needed = older->lease_end_pages;
        if (may_spill && order > older->last_used) needed += pages;
        for (const auto& younger : cuda_slots_) {
            if (!younger || younger->last_used <= older->last_used || younger->last_used == order ||
                younger->lease_replayable) continue;
            const auto charge = younger->leased_pages + younger->parked_pages;
            // Leases already at their bound never need to yield.
            if (charge < younger->lease_end_pages) needed += charge;
        }
        peak = std::max(peak, needed);
    }
    return peak;
}

bool CudaSessionManager::reserve_lease_backing(uint64_t order, size_t pages, bool may_spill, size_t page_bytes) {
    if (!page_bytes || !cuda_kv_pool_.vram_budget_bytes())
        return cuda_kv_pool_.reserve_lease_pages(0, page_bytes);
    const auto peak = lease_backing_pages(order, pages, may_spill);
    const auto gpu = cuda_kv_pool_.vram_budget_bytes() / page_bytes;
    const auto host = peak - std::min(peak, gpu);
    const auto capacity = cuda_kv_pool_.host_capacity_bytes();
    if (host <= capacity / page_bytes) return cuda_kv_pool_.reserve_lease_pages(host, page_bytes);
    if (!adaptive_host_budget_ || host > cuda_kv_pool_.host_budget_bytes() / page_bytes) return false;

    // Appending a prompt can turn a required snapshot into optional history.
    // Return its KV loan on demand, without giving up the only restorable
    // state, the current prompt, explicit anchors or any in-flight history.
    size_t need = host * page_bytes - capacity;
    std::vector<std::pair<CudaSession*, const GdnSnapshot*>> release;
    for (const auto& slot : cuda_slots_) {
        if (!slot || slot->lease_end_pages || slot->checkpoints.empty()) continue;
        const auto& entries = slot->checkpoints;
        const auto prompt = std::ranges::max_element(entries, {}, &GdnCheckpoint::retention_priority);
        const bool mtp = slot->mtp_kv_valid_len > 0;
        if (!checkpoint_complete(*slot, *prompt, mtp) || (mtp && prompt->tokens > slot->mtp_kv_valid_len) ||
            static_cast<size_t>(prompt->tokens) > slot->cached_tokens.size() ||
            image_prefix_boundary(slot->cached_images, prompt->tokens) != prompt->tokens) continue;
        for (const auto& entry : entries) {
            if (entry.pinned || entry.tokens >= prompt->tokens || entry.tokens == slot->mtp_kv_valid_len ||
                entry.snapshot.use_count() != 1 || !entry.snapshot->on_host() ||
                entry.snapshot->host_ticket.use_count() != 1) continue;
            try {
                release.emplace_back(slot.get(), entry.snapshot.get());
            } catch (const std::bad_alloc&) {
                return false;
            }
            need -= std::min(need, entry.snapshot->total_bytes());
            if (!need) break;
        }
        if (!need) break;
    }
    if (need) return false;
    return cuda_kv_pool_.reserve_lease_pages(host, page_bytes, [&]() noexcept {
        for (const auto& item : release)
            std::erase_if(item.first->checkpoints, [&](const auto& entry) { return entry.snapshot.get() == item.second; });
    });
}

std::optional<size_t> CudaSessionManager::try_lease(int tokens, std::span<const int32_t> reusable_prompt,
                                                     std::span<const CudaPrefixImage> images, int end_tokens,
                                                     bool has_embeddings) {
    size_t pages = 1 + (tokens - 1) / kKvPageTokens;
    const size_t end_pages = 1 + (std::max(tokens, end_tokens) - 1) / kKvPageTokens;
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto bytes = cuda_kv_page_bytes();
    // Once a page boundary caused pressure, drain that cohort before admitting
    // later arrivals. In particular a waiting queue head cannot take the pages
    // just lent by an older, still unfinished request.
    for (const auto& slot : cuda_slots_)
        if (slot && slot->lease_state != LeaseState::normal) return std::nullopt;
    // Charge independent page tables even when they happen to share prefixes.
    // A short bounded task that cannot be parked may still run if we can
    // guarantee its entire remaining lifetime. It will never need to grow.
    if (budget && bytes && pages + leased_pages_ > budget / bytes) return std::nullopt;
    const auto end = cuda_slots_.size();
    size_t target = end, append = end;
    std::tuple<bool, bool, size_t, uint64_t> best_rank{};
    for (size_t i = 0; i < end; ++i) {
        const auto& slot = cuda_slots_[i];
        if (slot && slot->leased_pages) continue;
        const size_t cached = slot ? slot->cached_tokens.size() : 0;
        const size_t common = cached && slot->cached_fused
            ? matching_cuda_prefix(reusable_prompt, images, slot->cached_tokens, slot->cached_images) : 0;
        // A retry matches the prompt but not the previous answer. With no free
        // slot, replace that answer before evicting an unrelated prompt.
        // prepare_prefix still validates all KV/checkpoints.
        const bool retry = common && common == reusable_prompt.size();
        const auto rank = std::tuple(cached != 0, !retry, cached - common, slot ? slot->last_used : 0);
        if (target == end || rank < best_rank) {
            target = i;
            best_rank = rank;
        }
        // Prefer an in-place continuation, which can retain live recurrent state.
        if (cached && common == cached &&
            (append == end || std::pair(slot->cached_tokens.size(), slot->last_used) >
                              std::pair(cuda_slots_[append]->cached_tokens.size(), cuda_slots_[append]->last_used)))
            append = i;
    }
    if (append != end) target = append;
    if (target == end) return std::nullopt;
    if (!cuda_slots_[target]) cuda_slots_[target] = make_cuda_session();
    auto& slot = *cuda_slots_[target];
    const bool replayable = !has_embeddings && images.empty() && !slot_local_keys_ && !needs_checkpoint(slot);
    if (!replayable && pages < end_pages && !reserve_lease_backing(slot_clock_ + 1, pages, true, bytes)) {
        pages = end_pages;
        if (budget && bytes && pages + leased_pages_ > budget / bytes) return std::nullopt;
    }
    select_slot(target);
    slot.lease_replayable = replayable;
    slot.leased_pages = pages;
    slot.lease_end_pages = end_pages;
    slot.last_used = ++slot_clock_;
    leased_pages_ += pages;
    ++num_leases_;
    return target;
}

CudaSessionManager::LeaseResult CudaSessionManager::renew_lease(size_t index, int tokens, bool may_park) {
    auto& slot = *cuda_slots_[index];
    const size_t pages = 1 + (tokens - 1) / kKvPageTokens;
    if (pages <= slot.leased_pages) return LeaseResult::ready;
    const bool replay = slot.lease_state == LeaseState::evicted;
    const bool parked = replay || slot.lease_state == LeaseState::parked;
    if (parked) {
        if (leased_pages_ != 0 || !may_park) return LeaseResult::waiting;
        for (const auto& other : cuda_slots_)
            if (other && other->lease_state != LeaseState::normal && other->last_used < slot.last_used)
                return LeaseResult::waiting;
    }
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto bytes = cuda_kv_page_bytes();
    const auto required = leased_pages_ - slot.leased_pages + pages;
    if ((budget && bytes && required > budget / bytes) ||
        !reserve_lease_backing(slot.last_used, pages, !slot.lease_replayable && pages < slot.lease_end_pages, bytes)) {
        if (budget && bytes && pages > budget / bytes) validate_cuda_kv_capacity(tokens);
        // Batch preflight cannot park a row. Its normal scalar step owns the
        // transition and can safely yield without consuming a sample.
        if (may_park) {
            const bool older = std::ranges::any_of(cuda_slots_, [&](const auto& other) {
                return other && other->lease_end_pages && other->last_used < slot.last_used;
            });
            if (older) {
                slot.parked_pages = std::exchange(slot.leased_pages, 0);
                leased_pages_ -= slot.parked_pages;
                slot.lease_state = LeaseState::parked;
            } else {
                // Younger turns can still finish their current page, or park
                // on the next boundary. The head never lends its own pages.
                slot.lease_state = LeaseState::draining;
            }
        }
        return LeaseResult::waiting;
    }
    // The last unparked request always fits alone (validated at admission).
    // Resume parked requests once, in lease order; charge only the next page.
    if (parked) slot.lease_state = LeaseState::draining;
    slot.parked_pages = 0;
    leased_pages_ = required;
    slot.leased_pages = pages;
    return replay ? LeaseResult::replay : LeaseResult::ready;
}

void CudaSessionManager::release_lease(size_t index, bool keep_prefix) {
    auto& slot = *cuda_slots_[index];
    slot.lease_state = LeaseState::normal;
    slot.lease_replayable = false;
    slot.lease_end_pages = slot.parked_pages = 0;
    leased_pages_ -= std::exchange(slot.leased_pages, 0);
    --num_leases_;
    slot.last_used = ++slot_clock_;
    if (cuda_kv_pool_.lease_pages()) reserve_lease_backing(0, 0, false, cuda_kv_page_bytes());
    if (!keep_prefix) {
        cuda_kv_pool_.truncate(slot.pages, 0);
        timed_qsa_trim([&] { return trim_qsa_backing(slot, 0); });
        clear_slot_state(slot);
    }
}

void CudaSessionManager::zero_cuda_gdn(CudaContext& ctx) {
    auto& slot = active();
    if (slot.ssm_bytes != 0) {
        const auto prev = cudaPeekAtLastError();
        const auto st = cudaMemsetAsync(slot.gdn_data, 0, slot.ssm_bytes, ctx.stream());
        if (st != cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            const auto mi = cudaMemGetInfo(&free_b, &total_b);
            std::clog << "zero_cuda_gdn cudaMemsetAsync failed: " << cudaGetErrorString(st)
                      << " prev_err=" << cudaGetErrorString(prev)
                      << " meminfo_err=" << cudaGetErrorString(mi)
                      << " ssm_bytes=" << slot.ssm_bytes
                      << " cuda_free=" << free_b << " cuda_total=" << total_b << '\n';
            FUSIONRT_CUDA_CHECK(st);
        }
    }
    slot.qwen4exp.ple_prev_tokens.clear();
    slot.qwen4exp.committed_tokens = 0;
    slot.qwen4exp.rope_offset = 0;
    slot.qwen4exp.draft_append_positions = nullptr;
    slot.qwen4exp.draft_last_mrope_row = -1;
    slot.qwen4exp.first_draft_position = -1;
    for (auto& gc : slot.qwen4exp.graph_caches) gc.reset();
    slot.qwen4exp.mtp_graph_cache.reset();
    for (auto& qs : slot.qwen4exp.qsa) {
        qs.tail_rope = {};
        if (qs.raw_tail_k.data) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(qs.raw_tail_k.ptr(), 0, qs.raw_tail_k.nbytes(), ctx.stream()));
        }
    }
    for (auto& d4 : slot.deepseek_v4.layers) {
        d4.entry_count = 0;
        d4.tail_count = 0;
        d4.has_overlap = false;
    }
}

void CudaSessionManager::invalidate_qwen4exp_graphs() {
    for (auto& slot : cuda_slots_) {
        if (!slot) continue;
        for (auto& gc : slot->qwen4exp.graph_caches) gc.reset();
        slot->qwen4exp.mtp_graph_cache.reset();
    }
    clear_layered_graph_slots_snapshot();
}

void CudaSessionManager::reset_kv_and_state(CudaContext& ctx, int next_tokens) {
    clear_cuda_history();
    truncate(0);
    zero_cuda_gdn(ctx);
    invalidate_qwen4exp_graphs();
    ctx.synchronize();
    const int keep_qsa_tokens = (has_elastic_vmm_pools() && next_tokens > 0)
        ? elastic_prefill_rows(0, next_tokens)
        : next_tokens;
    timed_qsa_trim([&] { return trim_qsa_backing(active(), keep_qsa_tokens); });
    if (cuda_kv_pool_.bytes() < cuda_kv_pool_.reserved_bytes()) {
        std::vector<CudaKvPool::Table*> owners;
        for (const auto& slot : cuda_slots_) if (slot) owners.push_back(&slot->pages);
        for (auto& archived : archived_slots_) owners.push_back(&archived.pages);
        cuda_kv_pool_.release_empty_slabs(owners);
    }
    regrow_margin_ = 0;
}

void CudaSessionManager::require_cuda_graph_headroom(CudaContext& ctx, CudaGraphExec& replacing,
                                                     int first_write, int end) const {
    last_headroom_shortfall_bytes_ = 0;
#ifdef _WIN32
    // A replacement need not coexist with the old executable. Check only on
    // capture/recapture, not on the per-token replay path.
    auto memory = sample_cuda_memory(ctx);
    if (memory.uses_wddm) {
        if (replacing.valid()) {
            replacing.reset();
            memory = sample_cuda_memory(ctx);
        }
        // Use the turn's remaining allocations, not the model's context budget.
        // The live sample already accounts for resident slabs; free pages in the
        // pool can be used without a new allocation. When elastic VMM expert
        // pools are active, CudaKvPool::ensure reclaims chunks on demand as KV
        // actually grows, so only budget a bounded near-term decode window.
        const int horizon = elastic_kv_lookahead_tokens(first_write, end);
        const auto pending_kv = cuda_kv_pool_.pending_growth_bytes(active().pages, first_write, horizon);
        const bool elastic = ctx.device_profile().elastic_vram;
        if (!memory.has_graph_headroom(elastic, pending_kv)) {
            // The amount to release also covers any existing DXGI budget overrun.
            const auto room = memory.expert_room(elastic, true, pending_kv);
            last_headroom_shortfall_bytes_ = room.yield_bytes;
            throw CudaGraphHeadroomError("insufficient WDDM headroom for CUDA Graph (free=" +
                std::to_string(memory.headroom()) + " bytes, pending KV=" + std::to_string(pending_kv) +
                " bytes, residency reserve=" + std::to_string(memory.static_reserve(elastic)) +
                " bytes, graph reserve=" + std::to_string(memory.graph_reserve()) +
                " bytes, shortfall including budget overrun=" + std::to_string(room.yield_bytes) + " bytes)");
        }
    }
#else
    (void)ctx;
    (void)replacing;
    (void)first_write;
    (void)end;
#endif
}

void CudaSessionManager::adjust_elasticity(CudaContext& ctx) {
    if (adaptive_host_budget_ && !num_leases_)
        elastic_host::trim_adaptive_working_set();
    if (!ctx.device_profile().elastic_vram) return;
    // In-place L1 slot swaps in the pre-allocated global expert arena consume 0 new VRAM;
    // pausing admission under normal WDDM free-memory headroom freezes VRAM hit rate at ~27%.
    if (weights_.global_expert_arena() != nullptr) return;
    const auto& moe = weights_.moe_layers();
    if (std::none_of(moe.begin(), moe.end(), [](const auto& layer) { return layer.dynamic_cache != nullptr; })) return;
    const auto now = RuntimeElasticityController::Clock::now();
    if (!elasticity_.begin_sample(now)) return;
    const auto sample = sample_cuda_memory(ctx);
    const RuntimeElasticityController::Memory memory{sample.headroom(), sample.budget()};
    const auto next = elasticity_.evaluate_admission(memory, now);
    if (!next) return;
    for (const auto& layer : moe)
        if (layer.dynamic_cache) layer.dynamic_cache->set_admission_paused(next->pause_admission);
    elasticity_.commit_admission(*next, now);
    std::clog << "Elasticity: CUDA free=" << memory.free << " reserve=" << elasticity_.reserve(memory.budget)
              << ", MoE admission " << (next->pause_admission ? "paused" : "resumed") << '\n';
}

size_t CudaSessionManager::cuda_kv_page_bytes() const {
    size_t page_bytes = 0;
    for (const auto& layer : active().kv) page_bytes += layer.page_bytes();
    return page_bytes;
}

int CudaSessionManager::cuda_max_active_tokens() const {
    const int context = weights_.config().dense.max_seq_len;
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto page_bytes = cuda_kv_page_bytes();
    if (!budget || !page_bytes) return context;
    const auto pages = std::min(budget / page_bytes, static_cast<size_t>(1 + (context - 1) / kKvPageTokens));
    return static_cast<int>(std::min(pages * kKvPageTokens, static_cast<size_t>(context)));
}

void CudaSessionManager::validate_cuda_kv_capacity(int tokens) const {
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    if (tokens <= 0 || !budget) return;
    const auto page_bytes = cuda_kv_page_bytes();
    const size_t needed = static_cast<size_t>(1 + (tokens - 1) / kKvPageTokens) * page_bytes;
    if (needed > budget)
        throw std::invalid_argument("Active KV for " + std::to_string(tokens) + " tokens needs " +
            std::to_string(needed) + " bytes, exceeding the " + std::to_string(budget) + "-byte KV budget");
}

// An external temporary allocation can arrive before KV admission (e.g. a
// vision encoder). Only back off remappable weights with retained host copies.
size_t CudaSessionManager::yield_expert_memory(CudaContext& ctx, size_t bytes) {
    size_t freed = 0;
    for (const auto& pool : weights_.moe_pools()) {
        if (freed >= bytes) break;
        if (!pool || !pool->has_elastic_vmm()) continue;
        const int old_slots = pool->l1_slots;
        freed += pool->yield_elastic_vram(ctx, bytes - freed);
        if (pool->l1_slots != old_slots) {
            invalidate_graph_();
            ++expert_residency_gen_;
        }
    }
    return freed;
}

bool CudaSessionManager::has_elastic_vmm_pools() const {
    return std::ranges::any_of(weights_.moe_pools(), [](const auto& pool) {
        return pool && pool->has_elastic_vmm();
    });
}

int CudaSessionManager::elastic_prefill_rows(int start, int count) const {
    constexpr int sweep = detail::kMoePrefillSweepRows + kMoePrefillUbatchMax;
    if (count <= sweep || !has_elastic_vmm_pools()) return count;
    // Estimate contiguous bank room for the widest sweep plus two full
    // expert windows. The borrow planner still admits the actual layout.
    size_t floor = SIZE_MAX, room = 0;
    for (const auto& pool : weights_.moe_pools()) {
        if (!pool || !pool->has_elastic_vmm()) continue;
        floor = std::min(floor, pool->elastic_kv_floor_bytes);
        const auto stride = std::max({pool->unit_gate, pool->unit_up, pool->unit_down});
        if (!stride) continue;
        const auto scratch = (cuda_prefill_scratch_budget(sweep) + stride - 1) / stride;
        const size_t keep = 2 * static_cast<size_t>(pool->E) + scratch;
        const size_t slots = pool->max_l1_slots;
        room += (slots - std::min(slots, keep)) * pool->slot_weight_bytes();
    }
    const auto side = extra_qsa_bytes(qsa_cells(start + count));
    const auto budget = floor + (room - std::min(room, side));
    return detail::prefill_phase_rows(start, count, sweep, kKvPageTokens, cuda_kv_page_bytes(), budget);
}

size_t CudaSessionManager::elastic_kv_lookahead_pages() const {
    return detail::elastic_kv_window_pages(cuda_kv_page_bytes());
}

int CudaSessionManager::elastic_kv_lookahead_tokens(int current_tokens, int max_end_tokens) const {
    // VMM elastic pools reclaim VRAM lazily inside CudaKvPool::ensure() as KV
    // actually grows (and invalidate/recapture graphs cleanly). Do not pre-evict
    // hundreds of GPU-resident experts at turn start for hypothetical 256K
    // generations when max_tokens is omitted; reserve a near-term window instead.
    if (max_end_tokens <= current_tokens || !has_elastic_vmm_pools()) return max_end_tokens;
    const int64_t lookahead_tokens = static_cast<int64_t>(elastic_kv_lookahead_pages()) * kKvPageTokens;
    const int64_t capped = static_cast<int64_t>(std::max(0, current_tokens)) + lookahead_tokens;
    return static_cast<int>(std::min<int64_t>(max_end_tokens, capped));
}

void CudaSessionManager::bind_emergency_regrow_callbacks() {
    for (const auto& pool : weights_.moe_pools()) {
        if (!pool || !pool->has_elastic_vmm() || pool->emergency_regrow_cb) continue;
        pool->emergency_regrow_cb = [this](CudaContext& c, bool graph) -> bool {
            std::vector<CudaMoePool*> elastic_pools;
            for (const auto& p : weights_.moe_pools()) {
                if (p && p->has_elastic_vmm()) elastic_pools.push_back(p.get());
            }
            if (elastic_pools.empty()) return false;
            const auto before_gen = expert_residency_gen_;
            const auto kv_res = cuda_kv_pool_.reserved_bytes();
            const auto qsa_extra = extra_qsa_bytes(0);
            balance_elastic_experts(c, elastic_pools, /*pending=*/0, graph, kv_res + qsa_extra, false);
            return expert_residency_gen_ != before_gen;
        };
    }
}

void CudaSessionManager::materialize_deferred_regrow(CudaContext& ctx) {
    bool any_committed = false;
    for (const auto& pool : weights_.moe_pools()) {
        if (pool && pool->has_deferred_regrow()) {
            any_committed |= pool->commit_deferred_regrow(ctx);
        }
    }
    if (any_committed) {
        invalidate_graph_();
        ++expert_residency_gen_;
    }
}

void CudaSessionManager::discard_deferred_regrow(CudaContext& ctx) {
    for (const auto& pool : weights_.moe_pools()) {
        if (pool && pool->has_deferred_regrow()) {
            pool->discard_deferred_regrow(ctx);
        }
    }
}

void CudaSessionManager::trim_active_qsa_backing(CudaContext& ctx, int keep_tokens) {
    if (!initialized()) return;
    (void)timed_qsa_trim([&] { return trim_qsa_backing(active(), keep_tokens, &ctx); });
}

// Prefill can reclaim only the planned band. At a decode boundary even a
// short, eager request can return further host-backed frames to WDDM.
void CudaSessionManager::balance_elastic_experts(CudaContext& ctx, std::span<CudaMoePool* const> pools,
        size_t pending, bool graph, std::optional<size_t> regrow_commitment, bool defer_uploads,
        size_t returned_backing) {
    if (pools.empty()) return;
    const auto memory = sample_cuda_memory(ctx);
    const bool live = memory.uses_wddm && ctx.device_profile().elastic_vram;
    auto room = memory.expert_room(ctx.device_profile().elastic_vram, graph, pending);
    const size_t raw_yield = room.yield_bytes;
    const auto previous = covered_demotion_;
    size_t round_covered = previous;
    std::optional<size_t> displaced_sample;
    if (live) {
        displaced_sample = cuda_local_demotion(ctx);
        if (displaced_sample) {
            room = room.account_demotion(*displaced_sample, round_covered, returned_backing);
            if (previous != round_covered)
                std::clog << "MoE WDDM local demotion: bytes=" << *displaced_sample
                          << " yield_request_bytes=" << room.yield_bytes << '\n';
        }
    }
    bool resized = false;
    if (room.yield_bytes) {
        const bool pressure = live && !regrow_commitment;
        const auto resident_bytes = [&] {
            size_t total = 0;
            for (const auto* pool : pools) total += pool->elastic_vram_bytes();
            return total;
        };
        const auto before = resident_bytes();
        size_t yield_request = room.yield_bytes;
        size_t extra_demotion_yield = room.yield_bytes > raw_yield ? (room.yield_bytes - raw_yield) : 0;
        bool chunk_step_attempted = false;
        constexpr int kMaxYieldRounds = 3;
        for (int round = 0; round < kMaxYieldRounds; ++round) {
            const size_t round_before = resident_bytes();
            const bool round_resized = CudaMoePool::yield_elastic_pools(ctx, pools, yield_request, pressure);
            resized |= round_resized;
            const size_t round_after = resident_bytes();
            const size_t round_released = round_before > round_after ? (round_before - round_after) : 0;
            if (!live || round + 1 >= kMaxYieldRounds) break;

            const auto next_mem = sample_cuda_memory(ctx);
            auto next_room = next_mem.expert_room(ctx.device_profile().elastic_vram, graph, pending);
            const size_t next_raw_yield = next_room.yield_bytes;
            if (const auto next_demoted = cuda_local_demotion(ctx)) {
                displaced_sample = next_demoted;
                next_room = next_room.account_demotion(*next_demoted, round_covered);
                if (next_room.yield_bytes > next_raw_yield) {
                    extra_demotion_yield = fit_offload::add(
                        extra_demotion_yield, next_room.yield_bytes - next_raw_yield);
                }
            }
            if (!next_room.yield_bytes) break;

            bool has_shrinkable = false;
            size_t min_chunk_step = 0;
            for (const auto* pool : pools) {
                if (!pool || !pool->has_elastic_vmm() || !pool->readonly_cache ||
                    pool->prefill_active || pool->prefetch_slots > 0) continue;
                const size_t unit = pool->slot_weight_bytes();
                const size_t floor_bytes = static_cast<size_t>(std::max(0, pool->min_l1_slots)) * unit;
                if (pool->elastic_vram_bytes() <= floor_bytes) continue;
                has_shrinkable = true;
                size_t step = 0;
                if (pool->vmm_gate && pool->vmm_gate->initialized()) {
                    step = pool->vmm_gate->chunk_allocation_bytes();
                }
                if (pool->vmm_up && pool->vmm_up->initialized()) {
                    const size_t up_step = pool->vmm_up->chunk_allocation_bytes();
                    if (up_step > 0 && (step == 0 || up_step < step)) step = up_step;
                }
                if (pool->vmm_down && pool->vmm_down->initialized()) {
                    const size_t down_step = pool->vmm_down->chunk_allocation_bytes();
                    if (down_step > 0 && (step == 0 || down_step < step)) step = down_step;
                }
                const size_t pool_min_step = std::max(step, unit);
                if (pool_min_step > 0 && (min_chunk_step == 0 || pool_min_step < min_chunk_step)) {
                    min_chunk_step = pool_min_step;
                }
            }
            if (!has_shrinkable) break;
            if (round_released == 0) {
                // Shrink may be blocked by VMM physical chunk granularity.
                // Make at most one live-queried 1-chunk step retry.
                if (chunk_step_attempted || min_chunk_step == 0) break;
                chunk_step_attempted = true;
                yield_request = std::max(next_room.yield_bytes, min_chunk_step);
            } else {
                yield_request = next_room.yield_bytes;
            }
        }
        // A displacement not covered by the prefill band must still be
        // visible to decode. Count only bytes actually released.
        const auto released = before - std::min(before, resident_bytes());
        covered_demotion_ = round_covered;
        if (covered_demotion_ > previous)
            covered_demotion_ = previous + std::min(covered_demotion_ - previous, released);
        // Planned KV growth is a loan; once that KV is gone its backing
        // can be reused in full. Only latch actual unplanned external
        // non-demotion overrun (persisting demotion is already deducted by
        // account_demotion() on every call).
        const auto displaced = covered_demotion_ - std::min(covered_demotion_, previous);
        const auto released_for_external = released > extra_demotion_yield ? (released - extra_demotion_yield) : 0;
        const auto recoverable_backing = fit_offload::add(cuda_kv_pool_.reserved_bytes(), extra_qsa_bytes(0));
        const auto unplanned = ElasticRegrowPolicy::unplanned_pressure_margin(
            displaced, released_for_external, raw_yield, pending, recoverable_backing,
            /*demotion_tracked=*/displaced_sample.has_value());
        if (resized && live && unplanned > 0) regrow_margin_ = std::max(regrow_margin_, unplanned);
    } else {
        covered_demotion_ = round_covered;
        if (live && displaced_sample.has_value() && *displaced_sample == 0 && regrow_margin_ > 0) {
            regrow_margin_ = 0;
        }
        if (regrow_commitment && room.grow_bytes > regrow_margin_) {
            // Do not immediately borrow the bytes just returned to WDDM.
            // Only independently recovered headroom finances new experts.
            resized = CudaMoePool::regrow_elastic_pools(ctx, pools, *regrow_commitment,
                                                       room.grow_bytes - regrow_margin_,
                                                       /*reserve_graph=*/graph,
                                                       /*defer_uploads=*/defer_uploads);
            if (resized) regrow_margin_ = 0;
        }
    }
    if (resized) {
        invalidate_graph_();
        ++expert_residency_gen_;
    }
}

// Never invalidate graphs during a captured traversal. Sample before work
// binds any graph, on the first decode and as accepted tokens cross KV pages.
void CudaSessionManager::prepare_decode_memory(CudaContext& ctx, int first_write, int end, bool graph, bool force) {
#ifdef _WIN32
    auto& slot = active();
    const bool first = slot.decode_window.page < 0;
    if (!ctx.device_profile().elastic_vram || (!slot.decode_window.advance(first_write, kKvPageTokens) && !force))
        return;
    std::vector<CudaMoePool*> pools;
    for (const auto& pool : weights_.moe_pools())
        if (pool && pool->has_elastic_vmm()) pools.push_back(pool.get());
    if (pools.empty()) return;
    const int horizon = elastic_kv_lookahead_tokens(first_write, std::max(first_write, end));
    auto pending = cuda_kv_pool_.pending_growth_bytes(slot.pages, first_write, horizon);
    const int block = weights_.config().qwen4exp.qsa_block_tokens;
    if (block > 0 && horizon > 0 && !slot.qwen4exp.qsa.empty())
        pending += extra_qsa_bytes(1 + (horizon - 1) / block) - extra_qsa_bytes(0);
    balance_elastic_experts(ctx, pools, pending, graph && (force || first), std::nullopt);
#else
    (void)ctx;
    (void)first_write;
    (void)end;
    (void)graph;
    (void)force;
#endif
}

void CudaSessionManager::prepare_cuda_graph_memory(CudaContext& ctx, int first_write, int end) {
    prepare_decode_memory(ctx, first_write, end, /*graph=*/true, /*force=*/true);
}

// All slots draw from one elastic budget. Price actual VMM chunks above the
// fixed placement, including any remaining growth on a partial allocation retry.
size_t CudaSessionManager::extra_qsa_bytes(int active_cells) const {
    size_t extra = 0;
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        for (const auto& qs : slot->qwen4exp.qsa) {
            const auto& pool = qs.pooled_k_vmm;
            if (!pool || !pool->initialized()) continue;
            const auto base = pool->backing_for_cells(pool->config().fixed_cells);
            auto bytes = pool->backed_bytes();
            if (slot == cuda_slots_[active_slot_] && active_cells > pool->backed_cells())
                bytes = std::max(bytes, pool->backing_for_cells(active_cells));
            if (bytes > base) extra += bytes - base;
        }
    }
    return extra;
}

void CudaSessionManager::promote_cuda_expert_slabs(CudaContext& ctx, int budgeted_tokens,
                                                   std::span<CudaSparseMoELayer> moe_layers, bool graph,
                                                   bool defer_uploads_for_prefill, size_t returned_qsa) {
    active().decode_window = {};
    if (elasticity_.admission_paused()) return;
    bind_emergency_regrow_callbacks();
    const size_t prior_kv = cuda_kv_pool_.reserved_bytes();
    if (cuda_kv_pool_.bytes() < prior_kv) {
        ctx.synchronize();
        std::vector<CudaKvPool::Table*> owners;
        for (const auto& slot : cuda_slots_) if (slot) owners.push_back(&slot->pages);
        for (auto& archived : archived_slots_) owners.push_back(&archived.pages);
        cuda_kv_pool_.release_empty_slabs(owners);
    }
    const auto per_page = cuda_kv_page_bytes();
    const auto lookahead_pages = static_cast<size_t>(1 + std::max(0, budgeted_tokens - 1) / kKvPageTokens);
    const auto pages = std::max(leased_pages_, lookahead_pages);
    const auto required = std::max(cuda_kv_pool_.reserved_bytes(), per_page * pages);
    {
        std::vector<CudaMoePool*> elastic_pools;
        for (const auto& layer : moe_layers) {
            auto* pool = layer.global_pool.get();
            if (!pool || !pool->has_elastic_vmm() ||
                std::ranges::find(elastic_pools, pool) != elastic_pools.end()) continue;
            elastic_pools.push_back(pool);
        }
        if (!elastic_pools.empty()) {
            // For elastic VMM pools, do not charge conservative leases for
            // requests with non-replayable state. Use
            // the live/lookahead KV footprint so unused context stays invested in
            // GPU-resident experts while CudaKvPool::ensure reclaims on demand.
            size_t elastic_pages = lookahead_pages;
            if (num_leases_ > 1) {
                const size_t other_lookahead = elastic_kv_lookahead_pages();
                size_t active_other = 0;
                for (size_t i = 0; i < cuda_slots_.size(); ++i) {
                    if (i != active_slot_ && cuda_slots_[i] && cuda_slots_[i]->leased_pages) {
                        const size_t cached_pages = cuda_slots_[i]->cached_tokens.empty()
                            ? size_t{0}
                            : (1 + (cuda_slots_[i]->cached_tokens.size() - 1) / kKvPageTokens);
                        active_other += cached_pages + other_lookahead;
                    }
                }
                elastic_pages = std::min(leased_pages_, lookahead_pages + active_other);
            }
            const auto kv = std::max(cuda_kv_pool_.reserved_bytes(), per_page * elastic_pages);
            const auto base_qsa = extra_qsa_bytes(0);
            const auto target_qsa = budgeted_tokens > 0 ? extra_qsa_bytes(qsa_cells(budgeted_tokens)) : base_qsa;
            const auto pending_qsa = target_qsa > base_qsa ? (target_qsa - base_qsa) : 0;
            const auto elastic_required = kv + target_qsa;
            const auto pending = (kv - cuda_kv_pool_.reserved_bytes()) + pending_qsa;
            const auto returned = fit_offload::add(returned_qsa, prior_kv - std::min(prior_kv, cuda_kv_pool_.reserved_bytes()));
            balance_elastic_experts(ctx, elastic_pools, pending, graph, elastic_required, defer_uploads_for_prefill,
                                    returned - std::min(returned, pending));
        }
    }
    if (expert_slabs_.empty()) return;
    const auto commitment = cuda_kv_pool_.vram_budget_bytes();
    if (required >= commitment || expert_slab_bytes_ >= commitment - required) return;
    size_t available = commitment - required - expert_slab_bytes_;
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    int promoted = 0;
    for (size_t i = 0; i < moe_layers.size(); ++i) {
        auto& layer = moe_layers[i];
        auto& slab = expert_slabs_[i];
        const int base = layer.cfg.gpu_resident_experts;
        const int tail = layer.cfg.num_experts - base;
        if (tail == 0 || slab.storage) continue;
        const auto gate = layer.cpu_gate_up_w.bytes().size() / tail;
        const auto up = layer.cpu_up_w.bytes().size() / tail;
        const auto down = layer.cpu_down_w.bytes().size() / tail;
        if (!gate || !down) continue;
        auto bytes_for = [&](int n) { return align(gate * n) + align(up * n) + align(down * n); };
        int count = tail;
        while (count > 0 && bytes_for(count) > available) --count;
        if (!count) continue;
        const size_t bytes = bytes_for(count);
        uint8_t* ptr = nullptr;
        const auto status = cudaMalloc(&ptr, bytes);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            break;
        }
        FUSIONRT_CUDA_CHECK(status);
        ExpertSlab candidate;
        candidate.storage.reset(ptr);
        candidate.bytes = bytes;
        auto upload = [&](const HostTensor& source, size_t unit, uint8_t*& dest) {
            if (!unit) return Tensor{};
            const auto& shape = source.desc.shape;
            auto tensor = Tensor::make_contiguous({count, shape[1], shape[2]}, source.desc.dtype, Backend::CUDA, dest);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dest, source.bytes().data(), unit * count,
                                                cudaMemcpyHostToDevice, ctx.stream()));
            dest += align(unit * count);
            return tensor;
        };
        auto g = upload(layer.cpu_gate_up_w, gate, ptr);
        auto u = upload(layer.cpu_up_w, up, ptr);
        auto d = upload(layer.cpu_down_w, down, ptr);
        if (promoted++ == 0) {
            invalidate_graph_();
        }
        slab = std::move(candidate);
        layer.borrowed_gate_up_w = std::move(g);
        layer.borrowed_up_w = std::move(u);
        layer.borrowed_down_w = std::move(d);
        layer.cfg.gpu_resident_experts += count;
        available -= bytes;
        expert_slab_bytes_ += bytes;
        ++expert_residency_gen_;
    }
    if (promoted) {
        int full = 0;
        for (const auto& layer : moe_layers) full += layer.cfg.gpu_resident_experts == layer.cfg.num_experts;
        std::clog << "MoE slabs promoted=" << promoted << " borrowed_bytes=" << expert_slab_bytes_
                  << " full_gpu_layers=" << full << " kv_reserved_bytes=" << cuda_kv_pool_.reserved_bytes() << '\n';
    }
}

void CudaSessionManager::reclaim_cuda_expert_slabs(CudaContext& ctx, size_t target_kv_bytes, bool allocation_failed, std::span<CudaSparseMoELayer> moe_layers) {
    const auto commitment = cuda_kv_pool_.vram_budget_bytes();
    const size_t allowed = allocation_failed ? 0 : commitment - std::min(commitment, target_kv_bytes);
    if (expert_slab_bytes_ <= allowed) return;
    ctx.synchronize();
    invalidate_graph_();
    int evicted = 0;
    for (size_t i = expert_slabs_.size(); i > 0 && expert_slab_bytes_ > allowed;) {
        --i;
        auto& slab = expert_slabs_[i];
        if (!slab.storage) continue;
        auto& layer = moe_layers[i];
        auto* ptr = slab.storage.release();
        FUSIONRT_CUDA_CHECK(cudaFree(ptr));
        expert_slab_bytes_ -= slab.bytes;
        slab.bytes = 0;
        layer.cfg.gpu_resident_experts -= static_cast<int>(layer.borrowed_gate_up_w.shape[0]);
        layer.borrowed_gate_up_w = {};
        layer.borrowed_up_w = {};
        layer.borrowed_down_w = {};
        ++evicted;
        ++expert_residency_gen_;
    }
    std::clog << "MoE slabs evicted=" << evicted << " borrowed_bytes=" << expert_slab_bytes_
              << " target_kv_bytes=" << target_kv_bytes << '\n';
}

// Both disk import and live growth must return borrowed expert storage before
// allocating KV, including the first request when page size is not known yet.
std::function<void(size_t, bool)> CudaSessionManager::kv_reclaimer(CudaContext& ctx, int qsa_cells) {
    if (!expert_slab_bytes_ && weights_.moe_pools().empty()) return {};
    return [this, &ctx, qsa_cells](size_t target, bool failed) {
        const auto extra = extra_qsa_bytes(qsa_cells);
        if (expert_slab_bytes_)
            reclaim_cuda_expert_slabs(ctx, target + extra, failed, weights_.borrowable_experts());
        std::vector<CudaMoePool*> elastic_pools;
        for (const auto& pool : weights_.moe_pools()) {
            if (pool && pool->has_elastic_vmm()) elastic_pools.push_back(pool.get());
        }
        const auto reserved = cuda_kv_pool_.reserved_bytes();
        const auto retry = failed ? std::max(target - std::min(reserved, target), extra - extra_qsa_bytes(0)) : 0;
        const bool changed = CudaMoePool::reclaim_elastic_pools(ctx, elastic_pools, target, retry, extra);
        if (changed) {
            invalidate_graph_();
            ++expert_residency_gen_;
        }
    };
}

void CudaSessionManager::ensure_cuda_kv(CudaContext& ctx, int first_write, int tokens) {
    if (nvme_blobs_) refresh_nvme_footprint();
    auto& slot = active();
    const int need_pools = qsa_cells(tokens);
    const auto reclaim = kv_reclaimer(ctx, need_pools);
    ensure_qsa_backing(slot, need_pools, reclaim);
    const bool evict_idle = may_evict_paused_cuda_slots_ || num_leases_ != 0;
    const bool spill = cuda_kv_pool_.host_budget_bytes() || cuda_kv_pool_.nvme_budget_bytes();
    if (archived_slots_.empty() && (cuda_slots_.size() == 1 || !spill)) {
        try {
            cuda_kv_pool_.ensure(ctx, slot.kv, slot.pages, first_write, tokens, {}, reclaim);
            return;
        } catch (const KvVramExhausted&) {
            if (!evict_idle || cuda_slots_.size() == 1) throw;
        }
    }
    // An archive and a paused slot can share the same physical page. Pass
    // both owners to the pool so that one spill can release the device page.
    std::vector<CudaSession*> paused;
    for (const auto& candidate : cuda_slots_) {
        if (candidate && candidate.get() != &slot && !candidate->leased_pages) paused.push_back(candidate.get());
    }
    std::ranges::sort(paused, {}, [](const CudaSession* s) {
        return std::tuple(s->parked_pages != 0, s->parked_pages && !s->lease_replayable,
                          s->cached_tokens.size(), s->last_used);
    });
    std::vector<CudaKvPool::Table*> victims;
    size_t evicted = 0;
    for (;;) {
        victims.clear();
        if (spill) {
            for (auto& archived : archived_slots_) victims.push_back(&archived.pages);
            for (size_t i = evicted; i < paused.size(); ++i) victims.push_back(&paused[i]->pages);
        }
        try {
            cuda_kv_pool_.ensure(ctx, slot.kv, slot.pages, first_write, tokens, victims, reclaim);
            if (first_write < tokens && std::exchange(slot.pending_archive_cow, false))
                spill_orphaned_archive_pages(ctx);
            return;
        } catch (const KvVramExhausted&) {
            const auto* idle = evict_idle && evicted < paused.size() ? paused[evicted] : nullptr;
            if (evict_archive(idle && !idle->parked_pages ? idle->cached_tokens.size() :
                                                            std::numeric_limits<size_t>::max())) continue;
            if (!idle || (idle->parked_pages && !idle->lease_replayable)) throw;
            auto& victim = *paused[evicted++];
            if (victim.lease_state == LeaseState::parked) victim.lease_state = LeaseState::evicted;
            cuda_kv_pool_.truncate(victim.pages, 0);
            timed_qsa_trim([&] { return trim_qsa_backing(victim, 0, &ctx); });
            clear_slot_state(victim);
        }
    }
}

bool CudaSessionManager::pin_checkpoint(int tokens) {
    if (tokens <= 0) return false;
    auto& checkpoints = active().checkpoints;
    const auto it = std::find_if(checkpoints.begin(), checkpoints.end(),
                                 [=](const auto& entry) { return entry.tokens == tokens; });
    if (it == checkpoints.end()) return false;
    // Each request names one anchor. Superseded anchors remain usable but
    // compete with other exact rollback points when capacity is needed.
    for (auto& entry : checkpoints) entry.pinned = entry.tokens == tokens;
    return true;
}

bool CudaSessionManager::is_canonical_prompt_checkpoint(int tokens) const {
    return std::ranges::any_of(active().checkpoints, [tokens](const auto& entry) {
        return entry.tokens == tokens && entry.snapshot && entry.kind == CheckpointKind::canonical_prompt;
    });
}

void CudaSessionManager::save_cuda_checkpoint(CudaContext& ctx, int tokens, const Tensor* logits,
                                              const Tensor& mtp_hidden, bool pinned, CheckpointKind kind) {
    auto& slot = active();
    const bool logits_only = !needs_checkpoint(slot) && !mtp_hidden.data;
    if (tokens <= 0 || (logits_only && !logits)) return;
    const auto& q4 = weights_.config().qwen4exp;
    if (q4.enabled() && slot.qwen4exp.committed_tokens != tokens) return;
    if (mtp_hidden.data && slot.mtp_kv_valid_len < tokens) return;

    auto snapshot = std::make_shared<GdnSnapshot>();
    snapshot->ssm_bytes = slot.ssm_bytes;
    snapshot->logits_bytes = logits ? logits->nbytes() : 0;
    snapshot->mtp_hidden_bytes = mtp_hidden.data ? mtp_hidden.nbytes() : 0;
    const size_t qsa_layers = qsa_checkpoint_layers(slot, mtp_hidden.data != nullptr);
    if (qsa_layers && (q4.qsa_block_tokens <= 0 || q4.indexer_key_length <= 0)) return;
    snapshot->qsa_bytes = qsa_tail_checkpoint_bytes(slot, tokens, qsa_layers);
    if (qsa_layers && tokens % q4.qsa_block_tokens != 0 && !snapshot->qsa_bytes) return;
    snapshot->qsa_pooled_live = qsa_layers && tokens >= q4.qsa_block_tokens;
    snapshot->qsa_tail_rope.resize(qsa_layers);
    if (qsa_layers && tokens % q4.qsa_block_tokens != 0) {
        for (size_t i = 0; i < qsa_layers; ++i) {
            const auto& tail = slot.qwen4exp.qsa[i].tail_rope;
            if (tail.block == tokens / q4.qsa_block_tokens) snapshot->qsa_tail_rope[i] = tail;
        }
    }
    const size_t payload_bytes = snapshot->payload_bytes();
    auto& checkpoints = slot.checkpoints;
    // KV-only slots need just the latest prompt row. Never displace recurrent
    // or MTP state to make room for an optional retry.
    if (logits_only) {
        std::erase_if(checkpoints, [](const auto& entry) { return !entry.snapshot->mtp_hidden_bytes; });
        if (std::ranges::any_of(checkpoints, [tokens](const auto& entry) { return entry.tokens == tokens; }))
            return;
    }
    const bool keep_pinned = pinned || std::any_of(checkpoints.begin(), checkpoints.end(),
        [=](const auto& entry) { return entry.tokens == tokens && entry.pinned; });

    const auto memory = sample_cuda_memory(ctx);
    const size_t reserve = compute_vram_reserve(memory.static_reserve(ctx.device_profile().elastic_vram));
    const size_t free = memory.headroom();
    uint8_t* device_dst = nullptr;
    if (payload_bytes && free >= reserve && payload_bytes <= free - reserve) {
        const auto allocated = allocate_checkpoint_(reinterpret_cast<void**>(&device_dst), payload_bytes);
        if (allocated == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            device_dst = nullptr;
        } else {
            FUSIONRT_CUDA_CHECK(allocated);
        }
    }

    auto copy_snapshot = [&](uint8_t* dst, cudaMemcpyKind kind) {
        auto copy = [&](const void* src, size_t bytes) {
            if (bytes) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, ctx.stream()));
                dst += bytes;
            }
        };
        copy(slot.gdn_data, slot.ssm_bytes);
        if (logits) copy(logits->ptr(), snapshot->logits_bytes);
        if (mtp_hidden.data) copy(mtp_hidden.ptr(), snapshot->mtp_hidden_bytes);
        if (!qsa_layers) return;
        const auto row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
        const auto tail = static_cast<size_t>(tokens % q4.qsa_block_tokens) * row_bytes;
        if (!tail) return;
        for (const auto& qs : std::span(slot.qwen4exp.qsa).first(qsa_layers)) {
            copy(qs.raw_tail_k.ptr(), tail);
            copy(qs.tail_positions.ptr(), qs.tail_positions.nbytes());
        }
    };

    if (device_dst) {
        snapshot->data.reset(device_dst);
        copy_snapshot(device_dst, cudaMemcpyDeviceToDevice);
    } else if (payload_bytes) {
        auto* host_dst = allocate_host_checkpoint(*snapshot, logits_only ? nullptr : &slot,
            kind == CheckpointKind::intermediate ? 0 : tokens, keep_pinned);
        bool saved_nvme = false;
        if (!host_dst && !logits_only && (kind != CheckpointKind::intermediate || keep_pinned) &&
            nvme_blobs_ && cuda_kv_pool_.nvme_auxiliary_capacity() >= payload_bytes) {
            try {
                std::vector<uint8_t> staging(payload_bytes);
                copy_snapshot(staging.data(), cudaMemcpyDeviceToHost);
                ctx.synchronize();
                if (auto blob = nvme_blobs_->write(staging, cuda_kv_pool_.nvme_auxiliary_capacity())) {
                    snapshot->nvme_blob_id = blob->id();
                    snapshot->nvme_blob = std::move(blob);
                    refresh_nvme_footprint();
                    saved_nvme = true;
                }
            } catch (const std::bad_alloc&) {
                saved_nvme = false;
            }
        }
        if (trace_cuda_prefix() && kind != CheckpointKind::intermediate) {
            const auto& credit = cuda_kv_pool_.checkpoints();
            std::clog << "CUDA prefix host snapshot: tokens=" << tokens << " bytes=" << snapshot->total_bytes()
                      << " saved=" << (host_dst != nullptr) << " saved_nvme=" << saved_nvme
                      << " used=" << credit.used() << " target=" << credit.target
                      << " borrowed=" << credit.borrowed() << '\n';
        }
        if (host_dst) {
            copy_snapshot(host_dst, cudaMemcpyDeviceToHost);
            ctx.synchronize();
        } else if (!saved_nvme) {
            return;
        }
    }
    std::erase_if(checkpoints, [=](const auto& entry) { return entry.tokens == tokens; });
    if (!logits_only) {
        const auto victim = checkpoint_victim(slot, tokens);
        if (victim != checkpoints.end()) {
            trace_checkpoint_eviction(victim->tokens, "slot_capacity");
            checkpoints.erase(victim);
        }
    }
    checkpoints.push_back({tokens, std::move(snapshot), keep_pinned, kind});
    if (keep_pinned) pin_checkpoint(tokens);
}

ModelMemory CudaSessionManager::cache_memory() const {
    ModelMemory result;
    result.kv_pages = cuda_kv_pool_.pages();
    result.kv_bytes = cuda_kv_pool_.bytes();
    result.kv_reserved_bytes = cuda_kv_pool_.reserved_bytes();
    result.kv_vram_budget_bytes = cuda_kv_pool_.vram_budget_bytes();
    result.kv_page_ins = cuda_kv_pool_.page_ins();
    result.kv_page_outs = cuda_kv_pool_.page_outs();
    result.host_kv_bytes = cuda_kv_pool_.host_bytes();
    result.host_kv_pages = cuda_kv_pool_.host_pages();
    result.nvme_kv_bytes = cuda_kv_pool_.nvme_bytes();
    result.nvme_kv_pages = cuda_kv_pool_.nvme_pages();
    result.nvme_kv_budget_bytes = cuda_kv_pool_.nvme_budget_bytes();
    result.archived_slots = archived_slots_.size();
    result.disk_prefix = disk_prefix_;
    std::unordered_set<const GdnSnapshot*> counted;
    std::unordered_set<const QsaPooledBackup*> counted_pooled;
    auto account_checkpoints = [&](const std::vector<GdnCheckpoint>& checkpoints) {
        for (const auto& checkpoint : checkpoints) {
            if (!checkpoint.snapshot) continue;
            if (checkpoint.snapshot->qsa_pooled &&
                counted_pooled.insert(checkpoint.snapshot->qsa_pooled.get()).second &&
                !checkpoint.snapshot->qsa_pooled->on_nvme() &&
                checkpoint.snapshot->qsa_pooled->on_host()) {
                result.host_ssm_bytes += checkpoint.snapshot->qsa_pooled->bytes;
            }
            if (!counted.insert(checkpoint.snapshot.get()).second) continue;
            if (checkpoint.snapshot->on_nvme()) continue;
            if (checkpoint.snapshot->on_host()) {
                result.host_ssm_bytes += checkpoint.snapshot->total_bytes();
            } else {
                result.ssm_bytes += checkpoint.snapshot->ssm_bytes + checkpoint.snapshot->qsa_bytes;
                result.persistent_bytes += checkpoint.snapshot->payload_bytes();
            }
        }
    };
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        result.ssm_bytes += slot->ssm_bytes;
        result.persistent_bytes += slot->storage.capacity();
        for (const auto& qs : slot->qwen4exp.qsa) {
            if (qs.pooled_k_vmm && qs.pooled_k_vmm->initialized()) {
                result.persistent_bytes += qs.pooled_k_vmm->backed_bytes();
            }
        }
        account_checkpoints(slot->checkpoints);
    }
    for (const auto& archived : archived_slots_) account_checkpoints(archived.checkpoints);
    return result;
}

void CudaSessionManager::observe_prefix_prefill(int tokens, double ms) {
    const double per_token = ms / tokens;
    prefix_prefill_ms_per_token_ = prefix_prefill_ms_per_token_ > 0
        ? std::lerp(prefix_prefill_ms_per_token_, per_token, 0.125) : per_token;
}

CudaSessionManager::Prefix CudaSessionManager::prepare_prefix(CudaContext& ctx,
    const std::vector<int32_t>& prompt, bool use_fused, PrefixOutput output, const Tensor& logits,
    const Tensor* mtp_hidden, bool fixed_destination, std::span<const CudaPrefixImage> images) {
    if (slot_local_keys_) {
        // Compressed windows and overlap buffers cannot rewind. DSA keys are
        // position indexed and can reuse a prefix in the same live slot only.
        if (!can_rewind_prefix()) {
            forget_tokens();
            truncate(0);
            zero_cuda_gdn(ctx);
            return {0, false};
        }
        fixed_destination = true;
    }
    const bool state_only = output == PrefixOutput::state_only;
    const bool allow_cached_logits = output == PrefixOutput::cached_logits;
    const int length = static_cast<int>(prompt.size());
    const auto& hw = ctx.cost_hardware();
    const auto page_bytes = cuda_kv_page_bytes();
    struct Match {
        size_t index = 0;
        bool from_archive = false;
        int common = 0;
        int prefix = 0;
        bool append = false;
        uint64_t last_used = 0;
        std::shared_ptr<GdnSnapshot> snapshot;
        double restore_ms = 0;
    } best;
    const auto rank = [&](const Match& match) {
        const bool cached_logits = allow_cached_logits && match.prefix == length;
        const auto score = prefix_reuse_rank(match.prefix, cached_logits, match.append && match.prefix == match.common,
                                             match.restore_ms, prefix_prefill_ms_per_token_);
        return std::tuple(score, match.common, match.last_used);
    };
    int longest_common = 0;
    auto evaluate_candidate = [&](size_t index, bool from_archive, const std::vector<int32_t>& cached_tokens,
                                  std::span<const CudaPrefixImage> cached_images, bool cached_fused,
                                  uint64_t last_used, const CudaKvPool::Table& pages,
                                  const std::vector<GdnCheckpoint>& checkpoints, int mtp_kv_valid_len,
                                  const CudaSession& layout) {
        if (cached_fused != use_fused || cached_tokens.empty()) return;
        const int common = matching_cuda_prefix(prompt, images, cached_tokens, cached_images);
        longest_common = std::max(longest_common, common);
        // Live recurrent state is only usable when staying in place on the same live slot.
        const bool append = !from_archive && common == static_cast<int>(cached_tokens.size()) &&
                            (!weights_.config().qwen4exp.enabled() || layout.qwen4exp.committed_tokens == common) &&
                            (!fixed_destination || index == active_slot_);
        const auto consider = [&](int tokens, const std::shared_ptr<GdnSnapshot>& snapshot = {}) {
            if (tokens <= 0) {
                // No saved logits: retry in place only if nothing can be reused.
                if (!mtp_hidden && append && common == length && !best.prefix)
                    best = Match{index, from_archive, common, 0, append, last_used, {}, 0};
                return false;
            }
            const bool exact = tokens == length;
            const bool live_append = append && tokens == common;
            const auto spills = cuda_kv_pool_.spilled_pages(pages, tokens);
            const auto disk = spills ? cuda_kv_pool_.nvme_spilled_pages(pages, tokens) : 0;
            const auto ram = spills - disk;
            const size_t state_bytes = snapshot && !live_append ? snapshot->ssm_bytes + snapshot->qsa_bytes : 0;
            const size_t qsa_layers = snapshot ? snapshot->qsa_tail_rope.size() : 0;
            const bool need_pooled_transfer = snapshot && !live_append && qsa_layers > 0 &&
                weights_.config().qwen4exp.qsa_block_tokens > 0 &&
                tokens >= weights_.config().qwen4exp.qsa_block_tokens &&
                (from_archive || index != active_slot_ || !qsa_live_pooled_valid(layout, tokens, qsa_layers));
            const size_t pooled_transfer_bytes = need_pooled_transfer
                ? qsa_pooled_bytes(tokens, qsa_layers) : 0;
            const bool pooled_on_nvme = need_pooled_transfer && snapshot->qsa_pooled && snapshot->qsa_pooled->on_nvme();
            const bool pooled_on_host = need_pooled_transfer && snapshot->qsa_pooled && !pooled_on_nvme &&
                snapshot->qsa_pooled->on_host();
            const bool pooled_d2d = need_pooled_transfer && !pooled_on_nvme && !pooled_on_host;
            const size_t cow_bytes = !from_archive && !append && !exact && cuda_slots_.size() > 1 &&
                tokens % kKvPageTokens != 0 ? page_bytes : 0;
            const size_t logits_bytes = snapshot && exact && !state_only ? snapshot->logits_bytes : 0;
            const size_t mtp_bytes = snapshot && mtp_hidden ? snapshot->mtp_hidden_bytes : 0;
            const bool host_snapshot = snapshot && (snapshot->on_host() || snapshot->on_nvme());
            // Missing rates are unknown, not a property of the draft type.
            // In that case rank by usable length without inventing a device.
            const auto& device = ctx.device_profile();
            const double pcie = hw.pcie_h2d_gbps, pcie_us = hw.pcie_latency_us;
            const double nvme = device.storage_read_256k_gbps, nvme_us = device.storage_rand4k_read_us;
            const auto payload = state_bytes + logits_bytes + mtp_bytes;
            const auto copies = (state_bytes != 0) + (logits_bytes != 0) + (mtp_bytes != 0);
            const double host_ms = prefix_copy_ms(static_cast<size_t>(ram) * page_bytes, ram, pcie, pcie_us);
            const double disk_ms = prefix_copy_ms(static_cast<size_t>(disk) * page_bytes,
                                                  cuda_kv_pool_.nvme_restore_batches(disk), nvme, nvme_us);
            const double staging_ms = prefix_copy_ms(static_cast<size_t>(disk) * page_bytes, disk, pcie, pcie_us);
            const double restore_ms =
                (ram && disk && ctx.aux_stream() ? std::max(host_ms + staging_ms, disk_ms)
                                               : host_ms + std::max(disk_ms, staging_ms)) +
                (snapshot && snapshot->on_nvme() ? prefix_copy_ms(snapshot->payload_bytes(), 1, nvme, nvme_us) : 0) +
                (pooled_on_nvme ? prefix_copy_ms(pooled_transfer_bytes, 1, nvme, nvme_us) +
                                  prefix_copy_ms(pooled_transfer_bytes, 1, pcie, pcie_us) : 0) +
                (host_snapshot ? prefix_copy_ms(payload, copies, pcie, pcie_us) : 0) +
                (pooled_on_host ? prefix_copy_ms(pooled_transfer_bytes, 1, pcie, pcie_us) : 0) +
                prefix_copy_ms(cow_bytes + (pooled_d2d ? pooled_transfer_bytes : 0) + (host_snapshot ? 0 : payload),
                               (cow_bytes != 0) + (pooled_d2d ? 1 : 0) + (host_snapshot ? 0 : copies),
                               hw.hbm_bw_gbps, device.launch_floor_us);
            if (mtp_hidden && snapshot && !exact && (prefix_prefill_ms_per_token_ > 0 && std::isfinite(restore_ms)
                    ? !prefix_restore_worthwhile(restore_ms, tokens * prefix_prefill_ms_per_token_)
                    : (!from_archive && spills != 0))) return false;
            if (!mtp_hidden && from_archive && !exact && prefix_prefill_ms_per_token_ > 0 &&
                std::isfinite(restore_ms) && !prefix_restore_worthwhile(restore_ms, tokens * prefix_prefill_ms_per_token_))
                return false;
            Match candidate{index, from_archive, common, tokens, append, last_used, snapshot, restore_ms};
            if (!best.prefix || rank(candidate) > rank(best)) best = std::move(candidate);
            return true;
        };
        const bool recurrent = needs_checkpoint(layout);
        if (!mtp_hidden && !recurrent) {
            consider(image_prefix_boundary(images, std::min(common, length - !state_only)));
            // A dense exact retry can still restore its original logits below.
            if (!allow_cached_logits || common != length) return;
        } else if (!mtp_hidden && append && (common < length || state_only)) {
            consider(common);
            return;
        }
        const int valid = mtp_hidden ? std::min(common, mtp_kv_valid_len) : common;
        bool has_endpoint = false;
        for (const auto& checkpoint : checkpoints) {
            const int tokens = checkpoint.tokens;
            if (tokens <= 0 || tokens > valid || (!mtp_hidden && !recurrent && tokens != length) ||
                image_prefix_boundary(images, tokens) != tokens ||
                !checkpoint_complete(layout, checkpoint, mtp_hidden != nullptr, from_archive)) continue;
            const auto& snapshot = *checkpoint.snapshot;
            if (mtp_hidden && (!mtp_hidden->data || snapshot.mtp_hidden_bytes != mtp_hidden->nbytes())) continue;
            if (tokens == length && !state_only &&
                (!allow_cached_logits || !logits.data || snapshot.logits_bytes != logits.nbytes())) continue;
            if (consider(tokens, checkpoint.snapshot) && tokens == common) has_endpoint = true;
        }
        if (!mtp_hidden && recurrent && append && common == length && !best.prefix) consider(0);
        // Single-slot MTP can retain the live seed even without a reusable snapshot.
        if (mtp_hidden && !from_archive && cuda_slots_.size() == 1 && append &&
            common < length && valid == common && !has_endpoint) consider(common);
    };
    const auto select_memory = [&] {
        for (size_t i = 0; i < cuda_slots_.size(); ++i) {
            const auto& slot = cuda_slots_[i];
            if (!slot) continue;
            if (slot_local_keys_ && i != active_slot_) continue;
            evaluate_candidate(i, false, slot->cached_tokens, slot->cached_images, slot->cached_fused, slot->last_used,
                               slot->pages, slot->checkpoints, slot->mtp_kv_valid_len, *slot);
        }
        for (size_t i = 0; i < archived_slots_.size(); ++i) {
            const auto& archived = archived_slots_[i];
            const auto& base = *cuda_slots_[0];
            evaluate_candidate(i, true, archived.cached_tokens, archived.cached_images,
                               archived.cached_fused, archived.last_used, archived.pages, archived.checkpoints,
                               archived.mtp_kv_valid_len, base);
        }
    };
    select_memory();

    bool imported_prefix = false;
    if (kv_disk_cache_ && model_disk_identity_ && images.empty() && length > best.prefix) {
        kv_disk_cache_->update_index_after_write(false);
        const auto key = disk_key(use_fused);
        bool prepared = false;
        for (;;) {
            const KvDiskCache::Entry* match = nullptr;
            int disk_common = best.prefix;
            for (const auto& entry : kv_disk_cache_->entries()) {
                if (entry.key != key || entry.tokens.size() < kv_disk_cache_->min_tokens()) continue;
                const auto matched = std::mismatch(prompt.begin(), prompt.end(), entry.tokens.begin(), entry.tokens.end());
                int common = static_cast<int>(matched.first - prompt.begin());
                if (needs_checkpoint(active()) || mtp_hidden) {
                    // A shared chat template alone cannot restore recurrent state.
                    // Rank by a usable checkpoint before discarding the live slot.
                    int usable = 0;
                    for (const auto& endpoint : entry.endpoints) {
                        const int at = static_cast<int>(endpoint.tokens);
                        if (at <= usable || at > common ||
                            (mtp_hidden && endpoint.tokens > entry.mtp_valid)) continue;
                        if (at == length && !state_only &&
                            (!allow_cached_logits || !logits.data || endpoint.logits != logits.nbytes())) continue;
                        usable = at;
                    }
                    common = usable;
                } else if (common == length && !state_only) {
                    // Dense KV needs the last token replayed unless its logits were saved.
                    const bool exact = allow_cached_logits && logits.data &&
                        std::ranges::any_of(entry.endpoints, [&](const auto& endpoint) {
                            return endpoint.tokens == static_cast<uint32_t>(length) &&
                                   endpoint.logits == logits.nbytes();
                        });
                    if (!exact) --common;
                }
                // A long archive may only share a chat template. Reading it checks
                // every page, so apply the configured minimum before releasing live KV.
                if (static_cast<size_t>(common) < kv_disk_cache_->min_tokens()) continue;
                if (best.prefix && common > best.prefix && common < length && prefix_prefill_ms_per_token_ > 0) {
                    const auto& profile = ctx.device_profile();
                    const double read_ms = prefix_copy_ms(entry.bytes, 1, profile.storage_read_256k_gbps,
                                                           profile.storage_rand4k_read_us);
                    const double extra = (common - best.prefix) * prefix_prefill_ms_per_token_;
                    if (std::isfinite(read_ms) && read_ms >= extra + best.restore_ms) continue;
                }
                if (common > disk_common || (match && common == disk_common && entry.bytes < match->bytes)) {
                    disk_common = common;
                    match = &entry;
                }
            }
            if (!match) break;
            // Archiving the destination can refresh the index. Keep the selected
            // entry alive and release the destination only on the first try.
            const auto disk_hit = *match;
            auto& destination = active();
            if (!prepared) {
                if (cuda_slots_.size() == 1 && secondary_cache_slot_enabled_)
                    archive_slot(ctx, destination, mtp_hidden != nullptr, 0, 0, 0);
                cuda_kv_pool_.truncate(destination.pages, 0);
                clear_cuda_history();
                spill_orphaned_archive_pages(ctx);
                // The live destination is gone and archiving can move or evict
                // donors. Rebuild the fallback from the surviving tables.
                const bool had_prefix = best.prefix > 0;
                best = {};
                if (had_prefix) select_memory();
                if (best.prefix >= disk_common) break;
                prepared = true;
            }
            ++disk_prefix_.attempts;
            std::optional<ArchivedSlot> restored;
            try {
                restored = load_disk_archive(ctx, destination, disk_hit, disk_common);
            } catch (const std::exception& e) {
                // A resource failure does not establish that the file is bad.
                std::clog << "KV disk cache restore: " << e.what() << '\n';
                break;
            }
            if (!restored) {
                // Failed reads and invalid snapshots have already released their
                // pages. Remove only the index entry, then try the next prefix.
                kv_disk_cache_->forget(disk_hit.path);
                continue;
            }
            auto fallback = std::exchange(best, Match{});
            const auto index = archived_slots_.size();
            restored->cached_fused = use_fused;
            evaluate_candidate(index, true, restored->cached_tokens, restored->cached_images,
                use_fused, restored->last_used, restored->pages, restored->checkpoints,
                restored->mtp_kv_valid_len, destination);
            if (best.prefix > fallback.prefix && (!fallback.prefix || rank(best) > rank(fallback))) {
                archived_slots_.push_back(std::move(*restored));
                imported_prefix = true;
            } else {
                cuda_kv_pool_.truncate(restored->pages, 0);
                best = std::move(fallback);
            }
            break;
        }
    }

    if (!fixed_destination && !best.append && !best.from_archive && cuda_slots_.size() == 1 &&
        secondary_cache_slot_enabled_ && cuda_slots_[0] &&
        cuda_slots_[0]->cached_tokens.size() > static_cast<size_t>(best.prefix)) {
        const auto memory = sample_cuda_memory(ctx);
        const size_t free = memory.headroom();
        const auto budget = cuda_kv_pool_.vram_budget_bytes();
        const size_t session_bytes = session_storage_bytes();
        const size_t reserve = compute_vram_reserve(memory.static_reserve(ctx.device_profile().elastic_vram));
        const size_t req_pages = length > 0 ? 1 + static_cast<size_t>(length - 1) / kKvPageTokens : 0;
        // Count only complete shared GPU pages: a partial page may need CoW,
        // and a host-resident shared page still needs a device destination.
        const auto& donor = cuda_slots_[0]->pages;
        const int shared_tokens = best.prefix / kKvPageTokens * kKvPageTokens;
        const size_t shared = shared_tokens / kKvPageTokens - cuda_kv_pool_.spilled_pages(donor, shared_tokens);
        const size_t combined = cuda_kv_pool_.pages() + req_pages - shared;
        const size_t limit = budget && page_bytes ? budget / page_bytes : combined;
        const size_t spill = combined - std::min(combined, limit);
        const auto saved = cuda_slots_[0]->cached_tokens.size() - static_cast<size_t>(best.prefix);
        // Keep the existing live state when its replacement costs less storage
        // than the KV rows preserved, or the request is only a temporary detour.
        const bool useful = saved > static_cast<size_t>(length - best.prefix) ||
            saved * (page_bytes / kKvPageTokens) >= session_bytes;
        const bool kv_fits = req_pages <= limit && spill <= cuda_kv_pool_.total_spill_free_pages() &&
            (!spill || spill <= cuda_kv_pool_.private_device_pages(donor, shared_tokens));
        const size_t reserved = cuda_kv_pool_.reserved_bytes();
        const size_t kv_margin = budget == 0 ? combined * page_bytes - std::min(combined * page_bytes, reserved) : 0;
        const bool headroom_fits = free >= reserve && free - reserve >= kv_margin &&
            session_bytes <= free - reserve - kv_margin;
        // A second history is optional. On WDDM its state must leave room to
        // capture a graph for the incoming turn, even with host KV spill enabled.
        const bool graph_fits = memory.has_graph_headroom(ctx.device_profile().elastic_vram,
            fit_offload::add(session_bytes, kv_margin));
        if (useful && kv_fits && headroom_fits && graph_fits) {
            try {
                cuda_slots_.push_back(make_cuda_session());
            } catch (...) {
                (void)cudaGetLastError();
            }
        }
    }
    size_t target = (fixed_destination || best.from_archive) ? active_slot_ : best.index;
    if (!fixed_destination && !best.append && cuda_slots_.size() > 1) {
        const auto victim_rank = [](const CudaSession& s) {
            return std::pair(s.cached_tokens.size(), s.last_used);
        };
        size_t oldest = cuda_slots_.size();
        for (size_t i = 0; i < cuda_slots_.size(); ++i) {
            if (!best.from_archive && best.prefix > 0 && i == best.index) continue;
            const auto& slot = cuda_slots_[i];
            if (!slot || slot->cached_tokens.empty()) {
                oldest = i;
                break;
            }
            if (oldest == cuda_slots_.size() || victim_rank(*slot) < victim_rank(*cuda_slots_[oldest])) oldest = i;
        }
        target = oldest;
        if (secondary_cache_slot_enabled_ && !best.from_archive && best.prefix > 0 &&
            cuda_slots_[target] && !cuda_slots_[target]->cached_tokens.empty()) {
            // The donor is also a legal destination. Do not evict an unrelated
            // long history just to keep a shorter donor or its partial-page tail.
            const auto source = cuda_slots_[best.index]->cached_tokens.size();
            if (source < cuda_slots_[target]->cached_tokens.size() ||
                (source - 1) / kKvPageTokens == static_cast<size_t>(best.prefix - 1) / kKvPageTokens)
                target = best.index;
        }
    }
    select_slot(target);
    auto& slot = active();
    const int old_cached_tokens = static_cast<int>(slot.cached_tokens.size());
    int prefix = best.prefix;
    const size_t best_qsa_layers = best.snapshot ? best.snapshot->qsa_tail_rope.size() : 0;
    const int qsa_block = weights_.config().qwen4exp.qsa_block_tokens;
    const int best_pooled_cells = best_qsa_layers && qsa_block > 0 ? prefix / qsa_block : 0;
    // Record before trim_qsa_backing (which resets committed_tokens when dropping
    // tail chunks above length even though [0, prefix) remains intact on GPU).
    bool same_slot_live_pooled_valid = !best.from_archive && target == best.index && best.snapshot &&
        best_pooled_cells > 0 && qsa_live_pooled_valid(slot, prefix, best_qsa_layers);
    const auto archive_if_needed = [&](bool in_place, bool borrowing = false) {
        if (!secondary_cache_slot_enabled_ || best.append || slot.cached_tokens.empty()) return;
        const int covered = in_place ? prefix : (prefix && slot.cached_fused == use_fused
            ? std::min(prefix, matching_cuda_prefix(prompt, images, slot.cached_tokens, slot.cached_images)) : 0);
        archive_slot(ctx, slot, mtp_hidden != nullptr, in_place ? prefix : 0,
                     static_cast<size_t>(covered), static_cast<size_t>(length - prefix), borrowing);
    };
    if (best.from_archive) {
        // Non-destructive subagent borrow: when an incoming request matches only
        // an interior prefix (e.g., pinned system-prompt anchor) of a much longer
        // archived conversation, fork [0, prefix) via paged-KV CoW while keeping
        // the archived donor intact and guarded from self-eviction.
        const auto& candidate_archive = archived_slots_[best.index];
        const bool borrow_archive = prefix > 0 && static_cast<size_t>(prefix) < candidate_archive.cached_tokens.size() &&
            (static_cast<size_t>(prefix - 1) / kKvPageTokens != (candidate_archive.cached_tokens.size() - 1) / kKvPageTokens ||
             static_cast<size_t>(length) < candidate_archive.cached_tokens.size());
        auto incoming = std::move(archived_slots_[best.index]);
        archived_slots_.erase(archived_slots_.begin() + static_cast<std::ptrdiff_t>(best.index));
        try {
            archive_if_needed(false, borrow_archive);
        } catch (...) {
            archived_slots_.push_back(std::move(incoming));
            throw;
        }
        cuda_kv_pool_.truncate(slot.pages, 0);
        forget_tokens();
        slot.last_used = ++slot_clock_;
        if (borrow_archive) {
            incoming.last_used = ++slot_clock_;
            archived_slots_.push_back(std::move(incoming));
            const auto& donor = archived_slots_.back();
            slot.checkpoints.clear();
            for (const auto& entry : donor.checkpoints) {
                if (entry.tokens <= prefix) slot.checkpoints.push_back(entry);
            }
            cuda_kv_pool_.fork(slot.pages, donor.pages, prefix);
            slot.mtp_kv_valid_len = std::min(donor.mtp_kv_valid_len, prefix);
        } else {
            slot.checkpoints = std::move(incoming.checkpoints);
            slot.pages = std::move(incoming.pages);
            slot.mtp_kv_valid_len = incoming.mtp_kv_valid_len;
            truncate(prefix);
        }
    } else {
        archive_if_needed(prefix > 0 && target == best.index);
        forget_tokens();
        slot.last_used = ++slot_clock_;
        if (target != best.index && prefix > 0) {
            const auto& source = *cuda_slots_[best.index];
            slot.checkpoints.clear();
            for (const auto& entry : source.checkpoints) {
                if (entry.tokens <= prefix) slot.checkpoints.push_back(entry);
            }
            cuda_kv_pool_.fork(slot.pages, source.pages, prefix);
            slot.mtp_kv_valid_len = std::min(source.mtp_kv_valid_len, prefix);
        } else {
            truncate(prefix);
        }
    }
    spill_orphaned_archive_pages(ctx);
    slot.pending_archive_cow = prefix % kKvPageTokens != 0 && !archived_slots_.empty();
    // The old history is now either archived or discarded. Reserve only the
    // first prefill phase's QSA extent (always >= prefix so in-place pooled_k
    // reuse for [0, prefix) stays valid).
    const int phase_qsa_tokens = std::max(
        prefix, prefix + elastic_prefill_rows(prefix, std::max(0, length - prefix)));
    const size_t freed_qsa = timed_qsa_trim([&] { return trim_qsa_backing(slot, phase_qsa_tokens, &ctx); });
    if (has_elastic_vmm_pools()) {
        const size_t reclaimable_kv = cuda_kv_pool_.bytes() < cuda_kv_pool_.reserved_bytes()
            ? (cuda_kv_pool_.reserved_bytes() - cuda_kv_pool_.bytes())
            : 0;
        const bool below_min_l1 = std::ranges::any_of(weights_.moe_pools(), [](const auto& pool) {
            return pool && pool->has_elastic_vmm() && pool->l1_slots < pool->min_l1_slots;
        });
        const bool below_max_l1 = std::ranges::any_of(weights_.moe_pools(), [](const auto& pool) {
            return pool && pool->has_elastic_vmm() && pool->effective_l1_slots() < pool->max_l1_slots;
        });
        if (ElasticRegrowPolicy::should_regrow_after_prefix(
                true, freed_qsa, reclaimable_kv > 0, below_min_l1, prefix, old_cached_tokens) ||
            (below_max_l1 && regrow_margin_ == 0)) {
            const size_t freed_backing = fit_offload::add(freed_qsa, reclaimable_kv);
            if (freed_backing > 0) {
                regrow_margin_ = ElasticRegrowPolicy::reduce_margin_on_reclaim(regrow_margin_, freed_backing);
            }
            const int fresh_tokens = std::max(0, length - prefix);
            const int lookahead_cap = std::min(
                weights_.config().dense.max_seq_len,
                length + static_cast<int>(elastic_kv_lookahead_pages()) * kKvPageTokens);
            const int target_budget_tokens = elastic_kv_lookahead_tokens(phase_qsa_tokens, lookahead_cap);
            // When entering a multi-token prefill, expand VMM backing only (no blocking
            // NVMe upload before prefill); shared prefill borrows the unpopulated tail
            // and populates it once at prefill finish with zero double-upload.
            const bool defer_uploads = fresh_tokens >= 16;
            promote_cuda_expert_slabs(
                ctx, target_budget_tokens,
                weights_.borrowable_experts(), /*graph=*/true, defer_uploads, freed_qsa);
        }
    }
    if (same_slot_live_pooled_valid) {
        for (const auto& qs : std::span(slot.qwen4exp.qsa).first(best_qsa_layers)) {
            if (qs.pooled_k_vmm && qs.pooled_k_vmm->initialized() && qs.pooled_k_vmm->backed_cells() < best_pooled_cells) {
                same_slot_live_pooled_valid = false;
                break;
            }
        }
    }
    SnapshotStage staged;
    if (best.snapshot && best.snapshot->on_nvme() && !staged.read(*best.snapshot, *this)) {
        prefix = 0;
        truncate(0);
        best.snapshot.reset();
    }
    if (best.snapshot) {
        const bool disk = best.snapshot->on_nvme();
        const bool host = disk || best.snapshot->on_host();
        const uint8_t* data = disk ? staged.bytes() : host ? best.snapshot->host_ptr() : best.snapshot->data.get();
        const cudaMemcpyKind kind = host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
        bool copied_from_host = false;
        bool pooled_on_gpu = same_slot_live_pooled_valid;
        if (!best.from_archive && target != best.index && best_pooled_cells > 0 &&
            best.snapshot->qsa_pooled_live && !best.snapshot->qsa_pooled &&
            best.index < cuda_slots_.size() && cuda_slots_[best.index]) {
            const auto& source = *cuda_slots_[best.index];
            std::vector<int> copy_cells(source.qwen4exp.qsa.size(), 0);
            for (size_t i = 0; i < best_qsa_layers; ++i)
                copy_cells[i] = std::max(copy_cells[i], best_pooled_cells);
            for (const auto& entry : slot.checkpoints) {
                if (!entry.snapshot || entry.snapshot->qsa_pooled || !entry.snapshot->qsa_pooled_live) continue;
                const size_t el = entry.snapshot->qsa_tail_rope.size();
                if (el && qsa_block > 0 && entry.tokens >= qsa_block &&
                    qsa_live_pooled_valid(source, entry.tokens, el)) {
                    for (size_t i = 0; i < el; ++i)
                        copy_cells[i] = std::max(copy_cells[i], entry.tokens / qsa_block);
                }
            }
            const int max_cells = copy_cells.empty() ? 0 : *std::ranges::max_element(copy_cells);
            if (max_cells > 0 && qsa_live_pooled_valid(source, best_pooled_cells * qsa_block, best_qsa_layers)) {
                ensure_qsa_backing(slot, max_cells, kv_reclaimer(ctx, max_cells));
                const size_t row_bytes = static_cast<size_t>(weights_.config().qwen4exp.indexer_key_length) * sizeof(float);
                for (size_t i = 0; i < copy_cells.size(); ++i) {
                    if (copy_cells[i] <= 0) continue;
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                        slot.qwen4exp.qsa[i].pooled_k.ptr(),
                        source.qwen4exp.qsa[i].pooled_k.ptr(),
                        static_cast<size_t>(copy_cells[i]) * row_bytes,
                        cudaMemcpyDeviceToDevice, ctx.stream()));
                }
                pooled_on_gpu = true;
            }
            std::erase_if(slot.checkpoints, [&](const GdnCheckpoint& entry) {
                if (!entry.snapshot || entry.snapshot->qsa_pooled || !entry.snapshot->qsa_pooled_live) return false;
                const size_t el = entry.snapshot->qsa_tail_rope.size();
                if (!el || qsa_block <= 0 || entry.tokens < qsa_block) return false;
                const int need = entry.tokens / qsa_block;
                for (size_t i = 0; i < el; ++i) {
                    if (i >= copy_cells.size() || copy_cells[i] < need) return true;
                }
                return false;
            });
        } else if (!best.from_archive && target != best.index) {
            // Avoid retaining unbacked qsa_pooled_live checkpoints from another slot.
            std::erase_if(slot.checkpoints, [&](const GdnCheckpoint& entry) {
                return entry.snapshot && entry.snapshot->qsa_pooled_live && !entry.snapshot->qsa_pooled &&
                       qsa_block > 0 && entry.tokens >= qsa_block;
            });
        }
        bool state_ok = true;
        if (!(best.append && prefix == best.common)) {
            state_ok = restore_checkpoint_state(ctx, slot, {prefix, best.snapshot}, staged.bytes(), pooled_on_gpu);
            const bool pooled_copied_from_host = best.snapshot->qsa_pooled && !pooled_on_gpu &&
                                                 best.snapshot->qsa_pooled->on_host();
            copied_from_host = pooled_copied_from_host ||
                               (host && (best.snapshot->ssm_bytes || best.snapshot->qsa_bytes));
        }
        if (!state_ok) {
            prefix = 0;
            truncate(0);
            best.snapshot.reset();
            zero_cuda_gdn(ctx);
        } else {
            if (prefix == length && !state_only) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.ptr(), data + slot.ssm_bytes,
                                                    logits.nbytes(), kind, ctx.stream()));
                copied_from_host |= host;
            }
            if (mtp_hidden) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(mtp_hidden->ptr(), data + slot.ssm_bytes + best.snapshot->logits_bytes,
                                                    mtp_hidden->nbytes(), kind, ctx.stream()));
                copied_from_host |= host;
            }
            if (copied_from_host) ctx.synchronize();
        }
    } else if (prefix == 0) {
        zero_cuda_gdn(ctx);
    }
    rebuild_prefix_history(slot, std::span(prompt).first(prefix), images);
    // A matching file can still fail page or checkpoint validation.
    if (imported_prefix && prefix > 0) {
        ++disk_prefix_.hits;
        disk_prefix_.restored_tokens += prefix;
    }
    if (trace_cuda_prefix()) {
        std::clog << "CUDA prefix: input=" << length << " longest_common=" << longest_common
                  << " selected_common=" << best.common << " restored=" << prefix
                  << " archive=" << best.from_archive << " append=" << best.append << '\n';
    }
    return {prefix, needs_checkpoint(slot) || mtp_hidden != nullptr, longest_common};
}

CudaLoadSettings CudaSessionManager::load_settings() const {
    size_t releasable = cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_;
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        releasable += slot->storage.capacity();
        for (const auto& qs : slot->qwen4exp.qsa)
            if (qs.pooled_k_vmm) releasable += qs.pooled_k_vmm->backed_bytes();
    }
    return {.requested_kv_bytes = requested_kv_budget_, .releasable_session_bytes = releasable,
            .commitment_tokens = kv_commitment_tokens_, .slots = num_slots(),
            .host_kv_budget_bytes = cuda_kv_pool_.host_budget_bytes(),
            .host_checkpoint_budget_bytes = cuda_kv_pool_.checkpoints().target,
            .adaptive_host_budget = adaptive_host_budget_,
            .gdn_state_dtype = gdn_state_dtype_};
}

void CudaSessionManager::configure_nvme_kv(std::optional<size_t> budget, std::filesystem::path dir) {
    if (budget) cuda_kv_pool_.set_kv_nvme_budget_bytes(*budget);
    cuda_kv_pool_.set_kv_nvme_dir(dir);
    if (nvme_blobs_ && nvme_blobs_->used_bytes()) {
        refresh_nvme_footprint();
    } else {
        nvme_blobs_ = std::make_unique<NvmeBlobStore>(std::move(dir));
        refresh_nvme_footprint();
    }
    nvme_kv_override_ = budget;
}

void CudaSessionManager::configure_placement(DType dtype, CudaPlacementCommitment budget) {
    cuda_kv_dtype_ = dtype;
    cuda_kv_pool_.set_kv_vram_budget_bytes(budget.kv_bytes);
    if (budget.host_kv_bytes) {
        cuda_kv_pool_.set_kv_host_budget_bytes(*budget.host_kv_bytes);
        const char* disable_nvme = std::getenv("FUSIONRT_DISABLE_NVME_KV");
        const bool allow_nvme = !disable_nvme || disable_nvme[0] != '1';
        if (!nvme_kv_override_)
            cuda_kv_pool_.set_kv_nvme_budget_bytes(allow_nvme && *budget.host_kv_bytes > 0 ? size_t{8} << 30 : 0);
    }
    if (budget.host_checkpoint_bytes) {
        auto& credit = cuda_kv_pool_.checkpoints();
        credit.target = budget.host_checkpoint_bytes->target;
        credit.pageable_spare = budget.host_checkpoint_bytes->pageable_spare;
    }
    if (budget.host_pinned_bytes) host_pinned_budget_bytes_ = *budget.host_pinned_bytes;
    graph_reserve_bytes_ = budget.graph_bytes;
    may_evict_paused_cuda_slots_ = true;
}

void CudaSessionManager::start_sessions(DType dtype, size_t slab_count) {
    cuda_kv_dtype_ = dtype;
    const auto reserve = static_cast<size_t>(std::max(0, weights_.config().moe.ram_reserve_mib)) << 20;
    cuda_kv_pool_.set_host_reserve_bytes(reserve);
    elasticity_ = {};
    if (slab_count) expert_slabs_.resize(slab_count);
    cuda_slots_[0] = make_cuda_session();
    const auto& slot = *cuda_slots_[0];
    slot_local_keys_ = !slot.deepseek_v4.layers.empty() ||
        std::any_of(slot.dsa_keys.begin(), slot.dsa_keys.end(), [](const Tensor& key) { return key.data != nullptr; });
    bind_emergency_regrow_callbacks();
}

void CudaSessionManager::clear_histories() {
    clear_archived_slot();
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        clear_slot_state(*slot);
    }
    prefix_prefill_ms_per_token_ = 0;
}

void CudaSessionManager::download_recurrent(CudaContext& ctx, HostRecurrentState& snapshot) const {
    for (const auto& state : active().gdn) {
        snapshot.emplace_back(ctx.download(state.convolution), ctx.download(state.recurrence));
    }
    if (active().qwen4exp.ple_conv_state.data) {
        HostTensor prev_ht;
        if (!active().qwen4exp.ple_prev_tokens.empty()) {
            prev_ht = HostTensor::create({static_cast<int64_t>(active().qwen4exp.ple_prev_tokens.size())}, DType::I32);
            std::memcpy(prev_ht.data<int32_t>(), active().qwen4exp.ple_prev_tokens.data(), prev_ht.bytes().size());
        }
        snapshot.emplace_back(ctx.download(active().qwen4exp.ple_conv_state), std::move(prev_ht));
    }
}

void CudaSessionManager::upload_recurrent(CudaContext& ctx, const HostRecurrentState& snapshot) {
    const size_t n_gdn = active().gdn.size();
    for (size_t i = 0; i < std::min(snapshot.size(), n_gdn); ++i) {
        ctx.upload_into(snapshot[i].first, active().gdn[i].convolution);
        ctx.upload_into(snapshot[i].second, active().gdn[i].recurrence);
    }
    if (snapshot.size() > n_gdn && active().qwen4exp.ple_conv_state.data) {
        ctx.upload_into(snapshot[n_gdn].first, active().qwen4exp.ple_conv_state);
        active().qwen4exp.ple_prev_tokens.clear();
        if (!snapshot[n_gdn].second.bytes().empty()) {
            const auto* p = snapshot[n_gdn].second.data<int32_t>();
            active().qwen4exp.ple_prev_tokens.assign(p, p + snapshot[n_gdn].second.desc.numel());
        }
    }
}

void CudaSessionManager::save_recurrent(CudaContext& ctx, void* dst) const {
    if (active().ssm_bytes) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, active().gdn_data,
        active().ssm_bytes, cudaMemcpyDeviceToDevice, ctx.stream()));
}

void CudaSessionManager::restore_recurrent(CudaContext& ctx, const void* src) {
    if (active().ssm_bytes) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(active().gdn_data, src,
        active().ssm_bytes, cudaMemcpyDeviceToDevice, ctx.stream()));
}

}  // namespace fusionrt
#endif
