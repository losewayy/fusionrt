#include "cuda_session.h"
#include "kv_archive_page.h"
#include "../cuda/qwen4_prefill_policy.h"
#include "cuda_weights.h"
#include "cuda_moe_pool.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/elastic_host_memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <iostream>

namespace fusionrt {

bool CudaSessionManager::SnapshotStage::read(const GdnSnapshot& snapshot, const CudaSessionManager& manager) {
    if (!snapshot.on_nvme()) return false;
    const auto size = snapshot.payload_bytes();
    const auto& credit = manager.cuda_kv_pool_.checkpoints();
    try {
        host_ticket = manager.reserve_host_snapshot(size);
        if (!host_ticket) return false;
        const auto pins = manager.host_pinned_budget_bytes_;
        uint8_t* raw = nullptr;
        if (!credit.borrowed() && size <= pins - std::min(pins, credit.pinned())) {
            if (cuda_host_alloc(&raw, size) == cudaSuccess) {
                pinned.reset(raw);
                host_ticket->pin(size);
            } else {
                (void)cudaGetLastError();
            }
        }
        if (!pinned) pageable.resize(size);
        return snapshot.nvme_blob->read({pinned ? pinned.get() : pageable.data(), size});
    } catch (const std::bad_alloc&) {
        return false;
    }
}

void CudaSessionManager::refresh_nvme_footprint() {
    cuda_kv_pool_.set_nvme_auxiliary_bytes(nvme_blobs_ ? nvme_blobs_->used_bytes() : 0);
}

bool CudaSessionManager::demote_archive_snapshot() {
    if (!nvme_blobs_ || !cuda_kv_pool_.nvme_auxiliary_capacity()) return false;
    std::vector<ArchivedSlot*> oldest;
    for (auto& archived : archived_slots_) oldest.push_back(&archived);
    std::ranges::sort(oldest, {}, [](const ArchivedSlot* a) { return a->last_used; });
    for (auto* archived : oldest) {
        for (auto& checkpoint : archived->checkpoints) {
            auto& s = *checkpoint.snapshot;
            if (s.pageable_host.empty()) continue;
            // Leave a live slot's shared anchor in RAM whenever it is still in active use.
            if (std::ranges::any_of(cuda_slots_, [&](const auto& slot) {
                return slot && std::ranges::any_of(slot->checkpoints, [&](const auto& current) {
                    return current.snapshot == checkpoint.snapshot;
                });
            })) continue;
            try {
                auto blob = nvme_blobs_->write(s.pageable_host, cuda_kv_pool_.nvme_auxiliary_capacity());
                if (!blob) continue;
                s.nvme_blob_id = blob->id();
                s.nvme_blob = std::move(blob);
                std::vector<uint8_t>().swap(s.pageable_host);
                s.host_ticket.reset();
                refresh_nvme_footprint();
                return true;
            } catch (const std::bad_alloc&) {
                return false;
            }
        }
    }
    return false;
}

void CudaSessionManager::configure_kv_disk_cache(std::filesystem::path directory, uint64_t budget, unsigned min_tokens) {
    if (directory.empty() || !budget) {
        kv_disk_cache_.reset();
        disk_prefix_ = {};
        return;
    }
    auto cache = std::make_unique<KvDiskCache>(std::move(directory), budget, min_tokens);
    cache->scan();
    kv_disk_cache_ = std::move(cache);
    disk_prefix_ = {true};
}

void CudaSessionManager::identify_kv_model() {
    model_disk_identity_ = 0;
    const auto& paths = weights_.checkpoint_paths();
    if (!kv_disk_cache_ || paths.empty()) return;
    if (slot_local_keys_) {
        std::clog << "KV disk cache disabled: sparse attention state requires its original live slot\n";
        disk_prefix_ = {};
        return;
    }
    const auto file = [](const std::string& name) {
        return std::filesystem::path(std::u8string(name.begin(), name.end()));
    };
    const auto& config = weights_.config().qwen4exp;
    const auto sidecar = config.has_ple() ? file(config.ngram_table_path) : std::filesystem::path{};
    model_disk_identity_ = KvDiskCache::fingerprint_with_sidecar(
        file(paths.front()), sidecar, std::span(paths).subspan(1));
    if (!model_disk_identity_) return;
    // Older engines ignored YaRN gain and extrapolation. Include the default
    // score scale too, since a frequency change alone invalidates the archive.
    for (const auto& layer : weights_.dense_layers()) {
        if (layer.rope_factors.data)
            model_disk_identity_ = KvDiskCache::mix(model_disk_identity_, std::bit_cast<uint32_t>(layer.attention_scale));
    }
}

void CudaSessionManager::identify_kv_synthetic(uint64_t seed) {
    model_disk_identity_ = kv_disk_cache_ ? KvDiskCache::mix(0x46525453594e5448ULL, seed) : 0;
}

KvDiskCache::Key CudaSessionManager::disk_key(bool fused) const {
    const auto& c = weights_.config();
    uint64_t model = model_disk_identity_;
    if (!model) return {};
    for (char ch : c.arch) model = KvDiskCache::mix(model, static_cast<uint8_t>(ch));
    for (char ch : c.model_architecture) model = KvDiskCache::mix(model, static_cast<uint8_t>(ch));
    for (const int shape : {c.num_layers, c.vocab_size, c.dense.hidden_size, c.dense.num_attention_heads,
                            c.dense.num_key_value_heads, c.dense.head_dim, c.gdn.num_k_heads, c.gdn.num_v_heads, c.gdn.conv_kernel_size})
        model = KvDiskCache::mix(model, static_cast<uint32_t>(shape));
    uint64_t runtime = 0x4652544b56303031ULL;
    const auto mix = [&](uint64_t v) { runtime = KvDiskCache::mix(runtime, v); };
    mix(static_cast<uint32_t>(cuda_kv_dtype_));
    mix(static_cast<uint32_t>(gdn_state_dtype_));
    mix(static_cast<uint32_t>(c.dense.max_seq_len));
    mix(kKvPageTokens);
    mix(fused);
    if (uses_canonical_disk_math()) mix(qwen4_prefill::kCacheRecipe);
    if (c.qwen4exp.enabled() && fused) {
        // A different recurrence or expert reduction must not inherit old
        // prompt state. Leave the file format and all other models unchanged.
        mix(qwen4_prefill::kRankedRecipe);
        // Older mixed-format prompts accumulated hot and cold sums separately.
        if (qwen4_prefill::ranked_prompt(weights_.moe_pools()) == qwen4_prefill::RankedPrompt::ChunksOnly)
            mix(qwen4_prefill::kMixedRows);
        for (const auto& pool : weights_.moe_pools())
            mix(pool && pool->async_ring && pool->async_ring->device_ranks());
    }
    mix(weights_.has_native_mtp());
    mix(static_cast<uint32_t>(c.qwen4exp.qsa_block_tokens));
    mix(static_cast<uint32_t>(c.qwen4exp.indexer_key_length));
    if (weights_.loop_plan().enabled()) mix(weights_.loop_plan().signature());
    mix(cuda_kv_page_bytes());
    if (initialized()) mix(active().ssm_bytes);
    return {model, runtime};
}

bool CudaSessionManager::uses_canonical_disk_math() const {
    return weights_.config().qwen4exp.enabled() && qwen4_prefill::enabled();
}

const CudaSessionManager::GdnCheckpoint* CudaSessionManager::canonical_disk_checkpoint(
    std::span<const GdnCheckpoint> entries, size_t tokens) const {
    if (!uses_canonical_disk_math() || !kv_disk_cache_) return nullptr;
    const GdnCheckpoint* best = nullptr;
    for (const auto& entry : entries) {
        if (!entry.snapshot || entry.kind != CheckpointKind::canonical_prompt || !qwen4_prefill::aligned_checkpoint(entry.tokens))
            continue;
        const auto length = static_cast<size_t>(entry.tokens);
        if (length < kv_disk_cache_->min_tokens() || length > tokens ||
            tokens - length >= qwen4_prefill::kCheckpointRows) continue;
        if (!best || entry.tokens > best->tokens) best = &entry;
    }
    return best;
}

bool CudaSessionManager::persist_archive(CudaContext& ctx, const CudaKvPool::Table& pages,
    std::span<const int32_t> tokens, std::span<const CudaPrefixImage> images,
    std::span<const GdnCheckpoint> entries, int mtp_valid, bool fused, bool wait) {
    if (!kv_disk_cache_ || !model_disk_identity_ || !images.empty() || tokens.size() < kv_disk_cache_->min_tokens())
        return false;
    try {
        const GdnCheckpoint* latest = nullptr;
        const GdnCheckpoint* anchor = nullptr;
        for (const auto& entry : entries) {
            if (!entry.snapshot || entry.tokens <= 0 || static_cast<size_t>(entry.tokens) > tokens.size()) continue;
            if (!latest || latest->tokens < entry.tokens) latest = &entry;
            if (entry.pinned && (!anchor || anchor->tokens < entry.tokens)) anchor = &entry;
        }
        if (uses_canonical_disk_math()) {
            // Only persist provably aligned prompt state. In-memory decode
            // checkpoints are still kept independently for fast live resumes.
            latest = canonical_disk_checkpoint(entries, tokens.size());
            if (!latest) return false;
            tokens = tokens.first(static_cast<size_t>(latest->tokens));
            mtp_valid = std::min(mtp_valid, latest->tokens);
            if (anchor && (anchor->kind != CheckpointKind::canonical_prompt || anchor->tokens > latest->tokens)) anchor = nullptr;
        }
        if (anchor == latest) anchor = nullptr;
        // With no explicit anchor, preserve a retry of the question as well
        // as a continuation of the answer. Keep canonical archives unchanged.
        if (!anchor && latest && !uses_canonical_disk_math()) {
            for (const auto& entry : entries) {
                if (entry.snapshot && entry.snapshot->logits_bytes && entry.tokens > 0 &&
                    entry.tokens < latest->tokens && (!anchor || entry.tokens > anchor->tokens))
                    anchor = &entry;
            }
        }
        if ((needs_checkpoint() || weights_.has_native_mtp()) && !latest) return false;
        std::vector<KvDiskCache::Checkpoint> checkpoints;
        const std::array sources{anchor, latest};
        for (const auto* entry : sources) {
            if (!entry) continue;
            const auto& s = *entry->snapshot;
            KvDiskCache::Checkpoint c;
            c.optional = entry == anchor && !entry->pinned;
            c.tokens = static_cast<uint32_t>(entry->tokens);
            c.pinned = entry->pinned;
            c.ssm = s.ssm_bytes;
            c.logits = s.logits_bytes;
            c.mtp = s.mtp_hidden_bytes;
            c.qsa = s.qsa_bytes;
            for (const auto& tail : s.qsa_tail_rope)
                c.tail_rope.push_back({tail.block, tail.offset, static_cast<uint32_t>(tail.explicit_positions)});
            checkpoints.push_back(std::move(c));
        }
        const auto bytes = cuda_kv_page_bytes();
        const auto count = bytes ? static_cast<uint32_t>(1 + (tokens.size() - 1) / kKvPageTokens) : 0;
        // Plan before fetching checkpoints from VRAM, host memory or NVMe.
        const auto key = disk_key(fused);
        const auto skip = kv_disk_cache_->plan_write(key, tokens.size(), bytes, count,
                                                     static_cast<uint32_t>(mtp_valid), checkpoints);
        if (!skip) return false;
        if (*skip) checkpoints.erase(checkpoints.begin());
        // The latest checkpoint is always last, with an optional anchor before it.
        const auto selected = std::span(sources).last(checkpoints.size());
        for (size_t i = 0; i < selected.size(); ++i) {
            auto& c = checkpoints[i];
            const auto& s = *selected[i]->snapshot;
            // The writer can outlive this call. Its charge travels with the
            // payload until the deferred copy has actually been released.
            c.host_ticket = reserve_host_snapshot(s.total_bytes());
            if (!c.host_ticket) return false;
            c.payload.resize(s.payload_bytes());
            if (s.on_nvme()) {
                if (!s.nvme_blob->read(c.payload)) return false;
            } else if (s.data) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(c.payload.data(), s.data.get(), c.payload.size(),
                                                    cudaMemcpyDeviceToHost, ctx.stream()));
                ctx.synchronize();
            } else if (!c.payload.empty()) {
                if (!s.on_host()) return false;
                std::copy_n(s.host_ptr(), c.payload.size(), c.payload.data());
            }
        }
        if (wait) kv_disk_cache_->update_index_after_write(true);
        const auto export_data = [&](const auto& write) {
            const size_t last_tokens = weights_.has_native_mtp()
                ? std::min(tokens.size(), static_cast<size_t>(std::max(0, mtp_valid))) : tokens.size();
            size_t offset = 0;
            std::vector<uint8_t> copy;
            return cuda_kv_pool_.export_pages(ctx, pages, static_cast<int>(tokens.size()),
                [&](std::span<const uint8_t> page) {
                    const size_t rows = std::min<size_t>(kKvPageTokens, tokens.size() - offset);
                    const size_t last_rows = std::min(rows, last_tokens - std::min(last_tokens, offset));
                    offset += kKvPageTokens;
                    if (last_rows == kKvPageTokens) return write(page);
                    copy.assign(page.begin(), page.end());
                    clear_kv_archive_page(copy, kv(), rows, last_rows, [&](size_t i) {
                        return weights_.dense_layers()[weights_.kv_slot_dense_index(i)].cfg.num_key_value_heads;
                    });
                    return write(copy);
                });
        };
        if (wait)
            return kv_disk_cache_->write(key, tokens, bytes, count, static_cast<uint32_t>(mtp_valid),
                checkpoints, export_data);
        return kv_disk_cache_->write_deferred(key, tokens, bytes, count, static_cast<uint32_t>(mtp_valid),
            std::move(checkpoints), export_data);
    } catch (const std::exception& e) {
        std::clog << "KV disk cache write: " << e.what() << '\n';
        return false;
    }
}

void CudaSessionManager::flush_kv_disk_cache(CudaContext& ctx) {
    if (!kv_disk_cache_ || !initialized()) return;
    kv_disk_cache_->update_index_after_write(true);
    for (const auto& slot : cuda_slots_) {
        if (slot) persist_archive(ctx, slot->pages, slot->cached_tokens, slot->cached_images,
                                   slot->checkpoints, slot->mtp_kv_valid_len, slot->cached_fused, true);
    }
}

std::optional<CudaSessionManager::ArchivedSlot> CudaSessionManager::load_disk_archive(
    CudaContext& ctx, CudaSession& slot, const KvDiskCache::Entry& entry, int common) {
    ArchivedSlot loaded;
    if (entry.kv_page_bytes != cuda_kv_page_bytes() || common <= 0 ||
        entry.tokens.size() > static_cast<size_t>(weights_.config().dense.max_seq_len) ||
        entry.page_count != (entry.kv_page_bytes ? 1 + (entry.tokens.size() - 1) / kKvPageTokens : 0))
        return {};
    if (std::ranges::any_of(entry.tokens, [&](int32_t token) {
        return token < 0 || token >= weights_.config().vocab_size;
    })) return {};
    try {
        std::vector<KvDiskCache::Checkpoint> states;
        if (!cuda_kv_pool_.import_pages(ctx, slot.kv, loaded.pages, common, [&](const auto& accept) {
            return kv_disk_cache_->read(entry, states, accept, [&](size_t payload, size_t tails) {
                return reserve_host_snapshot(payload + tails * sizeof(CudaQsaIndexerState::TailRope));
            });
        }, kv_reclaimer(ctx))) return {};
        for (auto& state : states) {
            if (state.tokens > static_cast<uint32_t>(common)) continue;
            auto gdn = std::make_shared<GdnSnapshot>();
            gdn->ssm_bytes = static_cast<size_t>(state.ssm);
            gdn->logits_bytes = static_cast<size_t>(state.logits);
            gdn->mtp_hidden_bytes = static_cast<size_t>(state.mtp);
            gdn->qsa_bytes = static_cast<size_t>(state.qsa);
            gdn->host_ticket = std::move(state.host_ticket);
            gdn->pageable_host = std::move(state.payload);
            gdn->qsa_tail_rope.reserve(state.tail_rope.size());
            for (const auto& tail : state.tail_rope)
                gdn->qsa_tail_rope.push_back({tail.block, tail.offset, tail.explicit_positions != 0});
            GdnCheckpoint checkpoint{static_cast<int>(state.tokens), std::move(gdn), state.pinned,
                                     uses_canonical_disk_math() &&
                                         qwen4_prefill::aligned_checkpoint(static_cast<int>(state.tokens))
                                         ? CheckpointKind::canonical_prompt : CheckpointKind::intermediate};
            if (checkpoint_complete(slot, checkpoint, false)) loaded.checkpoints.push_back(std::move(checkpoint));
        }
        if (needs_checkpoint(slot) && loaded.checkpoints.empty()) {
            cuda_kv_pool_.truncate(loaded.pages, 0);
            return {};
        }
        std::ranges::sort(loaded.checkpoints, {}, &GdnCheckpoint::tokens);
        loaded.cached_tokens.assign(entry.tokens.begin(), entry.tokens.begin() + common);
        loaded.mtp_kv_valid_len = std::min(static_cast<int>(entry.mtp_valid), common);
        loaded.last_used = ++slot_clock_;
        kv_disk_cache_->mark_used(entry.path);
        return loaded;
    } catch (...) {
        cuda_kv_pool_.truncate(loaded.pages, 0);
        throw;
    }
}

}  // namespace fusionrt
#endif
