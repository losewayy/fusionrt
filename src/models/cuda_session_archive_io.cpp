#include "cuda_session.h"
#include "kv_archive_page.h"
#include "../cuda/qwen4_prefill_policy.h"
#include "cuda_weights.h"
#include "cuda_moe_pool.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/elastic_host_memory.h"
#include "fusionrt/transition_profile.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iostream>

namespace fusionrt {
namespace {
constexpr size_t kQsaNvmeChunkBytes = size_t{16} << 20;  // Multiple of NvmeBlobStore's 64 KiB page.
}  // namespace

bool CudaSessionManager::SnapshotStage::read(const GdnSnapshot& snapshot, const CudaSessionManager& manager) {
    if (!snapshot.on_nvme()) return false;
    const auto size = snapshot.payload_bytes();
    const auto& credit = manager.cuda_kv_pool_.checkpoints();
    try {
        host_ticket = manager.reserve_host_snapshot(size);
        if (!host_ticket) return false;
        const auto pins = manager.host_pinned_budget_bytes_;
        uint8_t* raw = nullptr;
        if (credit.can_pin() && size <= pins - std::min(pins, credit.pinned())) {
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

bool CudaSessionManager::write_qsa_pooled_to_nvme(CudaContext& ctx, const CudaSession& slot,
                                                   QsaPooledBackup& backup) {
    if (!nvme_blobs_ || !cuda_kv_pool_.nvme_auxiliary_capacity() || !backup.bytes || !backup.layers ||
        backup.pooled_cells <= 0 || !backup.row_bytes) return false;
    const auto qsa_nvme_t0 = TransitionProfiler::Clock::now();
    try {
        std::vector<uint8_t> staging(std::min(kQsaNvmeChunkBytes, backup.bytes));
        std::vector<QsaPooledBackup::NvmeChunk> chunks;
        const size_t layer_bytes = static_cast<size_t>(backup.pooled_cells) * backup.row_bytes;
        size_t chunk_offset = 0;
        size_t buffered = 0;
        auto flush = [&] {
            if (!buffered) return true;
            auto blob = nvme_blobs_->write(std::span(staging).first(buffered),
                                           cuda_kv_pool_.nvme_auxiliary_capacity());
            if (!blob) return false;
            chunks.push_back({std::move(blob), -1, chunk_offset, buffered});
            chunks.back().id = chunks.back().blob->id();
            chunk_offset += buffered;
            buffered = 0;
            return true;
        };
        for (size_t i = 0; i < backup.layers; ++i) {
            const auto* src = slot.qwen4exp.qsa[i].pooled_k.ptr<uint8_t>();
            size_t pos = 0;
            while (pos < layer_bytes) {
                const size_t take = std::min(layer_bytes - pos, staging.size() - buffered);
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(staging.data() + buffered, src + pos, take,
                                                    cudaMemcpyDeviceToHost, ctx.stream()));
                buffered += take;
                pos += take;
                if (buffered == staging.size()) {
                    ctx.synchronize();
                    if (!flush()) {
                        chunks.clear();
                        refresh_nvme_footprint();
                        return false;
                    }
                }
            }
        }
        if (buffered) {
            ctx.synchronize();
            if (!flush()) {
                chunks.clear();
                refresh_nvme_footprint();
                return false;
            }
        }
        backup.nvme_chunks = std::move(chunks);
        std::vector<uint8_t>().swap(backup.pageable_host);
        backup.host_ticket.reset();
        refresh_nvme_footprint();
        TransitionProfiler::instance().qsa_nvme_write_ns.fetch_add(
            TransitionProfiler::elapsed_ns(qsa_nvme_t0), std::memory_order_relaxed);
        TransitionProfiler::instance().qsa_nvme_write_bytes.fetch_add(
            backup.bytes, std::memory_order_relaxed);
        return true;
    } catch (const std::bad_alloc&) {
        refresh_nvme_footprint();
        return false;
    }
}

bool CudaSessionManager::demote_qsa_pooled_to_nvme(QsaPooledBackup& backup) {
    if (!nvme_blobs_ || !cuda_kv_pool_.nvme_auxiliary_capacity() || !backup.bytes || !backup.on_host() ||
        backup.pageable_host.empty()) return false;
    const auto qsa_nvme_t0 = TransitionProfiler::Clock::now();
    try {
        std::vector<QsaPooledBackup::NvmeChunk> chunks;
        for (size_t offset = 0; offset < backup.bytes; offset += kQsaNvmeChunkBytes) {
            const size_t len = std::min(kQsaNvmeChunkBytes, backup.bytes - offset);
            auto blob = nvme_blobs_->write(std::span(backup.pageable_host).subspan(offset, len),
                                           cuda_kv_pool_.nvme_auxiliary_capacity());
            if (!blob) {
                chunks.clear();
                refresh_nvme_footprint();
                return false;
            }
            const auto id = blob->id();
            chunks.push_back({std::move(blob), id, offset, len});
        }
        backup.nvme_chunks = std::move(chunks);
        std::vector<uint8_t>().swap(backup.pageable_host);
        backup.host_ticket.reset();
        refresh_nvme_footprint();
        TransitionProfiler::instance().qsa_nvme_write_ns.fetch_add(
            TransitionProfiler::elapsed_ns(qsa_nvme_t0), std::memory_order_relaxed);
        TransitionProfiler::instance().qsa_nvme_write_bytes.fetch_add(
            backup.bytes, std::memory_order_relaxed);
        return true;
    } catch (const std::bad_alloc&) {
        refresh_nvme_footprint();
        return false;
    }
}

bool CudaSessionManager::read_qsa_pooled_layer_from_nvme(const QsaPooledBackup& backup, size_t layer,
                                                           size_t bytes, uint8_t* dst) const {
    if (layer >= backup.layers || !backup.on_nvme()) return false;
    const size_t stride = static_cast<size_t>(backup.pooled_cells) * backup.row_bytes;
    if (bytes > stride) return false;
    if (!bytes) return true;
    const size_t layer_lo = layer * stride;
    const size_t layer_hi = layer_lo + bytes;
    try {
        std::vector<uint8_t> staging;
        for (const auto& ch : backup.nvme_chunks) {
            const size_t ch_hi = ch.offset + ch.size;
            const size_t lo = std::max(ch.offset, layer_lo);
            const size_t hi = std::min(ch_hi, layer_hi);
            if (lo >= hi) continue;
            staging.resize(ch.size);
            if (!ch.blob->read(staging)) return false;
            std::memcpy(dst + (lo - layer_lo), staging.data() + (lo - ch.offset), hi - lo);
        }
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

bool CudaSessionManager::restore_qsa_pooled(CudaContext& ctx, CudaSession& slot, const QsaPooledBackup& backup,
                                            size_t layers, int cells) {
    if (!layers || cells <= 0) return true;
    if (!backup.covers(layers, cells) || layers > slot.qwen4exp.qsa.size()) return false;
    const size_t copy_bytes = static_cast<size_t>(cells) * backup.row_bytes;
    const size_t stride = static_cast<size_t>(backup.pooled_cells) * backup.row_bytes;
    if (backup.on_host()) {
        for (size_t i = 0; i < layers; ++i) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                slot.qwen4exp.qsa[i].pooled_k.ptr(),
                backup.pageable_host.data() + i * stride,
                copy_bytes, cudaMemcpyHostToDevice, ctx.stream()));
        }
        return true;
    }
    if (!backup.on_nvme()) return false;
    try {
        std::vector<uint8_t> staging;
        for (const auto& ch : backup.nvme_chunks) {
            const size_t ch_hi = ch.offset + ch.size;
            bool needed = false;
            for (size_t i = 0; i < layers; ++i) {
                const size_t l_lo = i * stride;
                const size_t l_hi = l_lo + copy_bytes;
                if (std::max(ch.offset, l_lo) < std::min(ch_hi, l_hi)) {
                    needed = true;
                    break;
                }
            }
            if (!needed) continue;
            staging.resize(ch.size);
            if (!ch.blob->read(staging)) return false;
            for (size_t i = 0; i < layers; ++i) {
                const size_t l_lo = i * stride;
                const size_t l_hi = l_lo + copy_bytes;
                const size_t lo = std::max(ch.offset, l_lo);
                const size_t hi = std::min(ch_hi, l_hi);
                if (lo >= hi) continue;
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    slot.qwen4exp.qsa[i].pooled_k.ptr<uint8_t>() + (lo - l_lo),
                    staging.data() + (lo - ch.offset),
                    hi - lo, cudaMemcpyHostToDevice, ctx.stream()));
            }
            ctx.synchronize();
        }
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

bool CudaSessionManager::demote_archive_qsa_pooled() {
    if (!nvme_blobs_ || !cuda_kv_pool_.nvme_auxiliary_capacity()) return false;
    std::vector<ArchivedSlot*> oldest;
    for (auto& archived : archived_slots_) oldest.push_back(&archived);
    std::ranges::sort(oldest, {}, [](const ArchivedSlot* a) { return a->last_used; });
    auto live_uses = [&](const QsaPooledBackup* target, bool require_gpu_copy) {
        return std::ranges::any_of(cuda_slots_, [&](const auto& slot) {
            return slot && std::ranges::any_of(slot->checkpoints, [&](const auto& current) {
                if (!current.snapshot || current.snapshot->qsa_pooled.get() != target) return false;
                return !require_gpu_copy || !current.snapshot->qsa_pooled_live;
            });
        });
    };
    for (bool allow_live_with_gpu : {false, true}) {
        for (auto* archived : oldest) {
            for (auto& checkpoint : archived->checkpoints) {
                if (!checkpoint.snapshot || !checkpoint.snapshot->qsa_pooled) continue;
                auto& pooled = *checkpoint.snapshot->qsa_pooled;
                if (!pooled.bytes || !pooled.on_host() || pooled.pageable_host.empty()) continue;
                if (allow_live_with_gpu ? live_uses(&pooled, true) : live_uses(&pooled, false)) continue;
                if (demote_qsa_pooled_to_nvme(pooled)) return true;
            }
        }
    }
    return false;
}

bool CudaSessionManager::demote_archive_snapshot() {
    if (!nvme_blobs_ || !cuda_kv_pool_.nvme_auxiliary_capacity()) return false;
    std::vector<ArchivedSlot*> oldest;
    for (auto& archived : archived_slots_) oldest.push_back(&archived);
    std::ranges::sort(oldest, {}, [](const ArchivedSlot* a) { return a->last_used; });
    for (auto* archived : oldest) {
        for (auto& checkpoint : archived->checkpoints) {
            auto& s = *checkpoint.snapshot;
            const size_t size = s.payload_bytes();
            if (!size || (!s.pinned_host && s.pageable_host.empty())) continue;
            // Leave a live slot's shared anchor in RAM whenever it is still in active use.
            if (std::ranges::any_of(cuda_slots_, [&](const auto& slot) {
                return slot && std::ranges::any_of(slot->checkpoints, [&](const auto& current) {
                    return current.snapshot == checkpoint.snapshot;
                });
            })) continue;
            try {
                auto blob = nvme_blobs_->write({s.host_ptr(), size}, cuda_kv_pool_.nvme_auxiliary_capacity());
                if (!blob) continue;
                s.nvme_blob_id = blob->id();
                s.nvme_blob = std::move(blob);
                std::vector<uint8_t>().swap(s.pageable_host);
                s.pinned_host.reset();
                s.host_ticket.reset();
                refresh_nvme_footprint();
                return true;
            } catch (const std::bad_alloc&) {
                return false;
            }
        }
    }
    return demote_archive_qsa_pooled();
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
    std::span<const GdnCheckpoint> entries, int mtp_valid, bool fused, bool wait,
    const CudaSession* live_source) {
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
        const auto& q4 = weights_.config().qwen4exp;
        std::vector<KvDiskCache::Checkpoint> checkpoints;
        const std::array sources{anchor, latest};
        for (const auto* entry : sources) {
            if (!entry) continue;
            const auto& s = *entry->snapshot;
            const size_t qsa_layers = s.qsa_tail_rope.size();
            const size_t pooled_len = qsa_layers ? qsa_pooled_bytes(entry->tokens, 1) : 0;
            const size_t disk_qsa = qsa_layers ? qsa_layers * pooled_len + s.qsa_bytes : 0;
            KvDiskCache::Checkpoint c;
            c.optional = entry == anchor && !entry->pinned;
            c.tokens = static_cast<uint32_t>(entry->tokens);
            c.pinned = entry->pinned;
            c.ssm = s.ssm_bytes;
            c.logits = s.logits_bytes;
            c.mtp = s.mtp_hidden_bytes;
            c.qsa = disk_qsa;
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
            const size_t frontier_bytes = s.payload_bytes();
            const size_t disk_payload = static_cast<size_t>(c.ssm + c.logits + c.mtp + c.qsa);
            // The writer can outlive this call. Its charge travels with the
            // payload until the deferred copy has actually been released.
            c.host_ticket = reserve_host_snapshot(disk_payload + s.qsa_tail_rope.capacity() * sizeof(s.qsa_tail_rope[0]));
            if (!c.host_ticket) return false;
            c.payload.resize(disk_payload);
            const size_t qsa_off = s.qsa_offset();
            std::vector<uint8_t> tail_buf;
            if (s.on_nvme()) {
                if (!s.qsa_tail_rope.empty() && s.qsa_bytes) {
                    std::vector<uint8_t> frontier(frontier_bytes);
                    if (!s.nvme_blob->read(frontier)) return false;
                    if (qsa_off) std::copy_n(frontier.data(), qsa_off, c.payload.data());
                    tail_buf.assign(frontier.begin() + static_cast<std::ptrdiff_t>(qsa_off), frontier.end());
                } else {
                    if (frontier_bytes && !s.nvme_blob->read({c.payload.data(), frontier_bytes})) return false;
                }
            } else if (s.data) {
                if (qsa_off) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(c.payload.data(), s.data.get(), qsa_off,
                                                        cudaMemcpyDeviceToHost, ctx.stream()));
                }
                if (s.qsa_bytes) {
                    tail_buf.resize(s.qsa_bytes);
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(tail_buf.data(), s.data.get() + qsa_off, s.qsa_bytes,
                                                        cudaMemcpyDeviceToHost, ctx.stream()));
                }
                if (qsa_off || s.qsa_bytes) ctx.synchronize();
            } else if (frontier_bytes) {
                if (!s.on_host()) return false;
                if (qsa_off) std::copy_n(s.host_ptr(), qsa_off, c.payload.data());
                if (s.qsa_bytes) {
                    tail_buf.assign(s.host_ptr() + qsa_off, s.host_ptr() + qsa_off + s.qsa_bytes);
                }
            }
            const size_t qsa_layers = s.qsa_tail_rope.size();
            if (qsa_layers) {
                const int entry_tokens = selected[i]->tokens;
                const int pooled_cells = entry_tokens / q4.qsa_block_tokens;
                const size_t row_bytes = static_cast<size_t>(q4.indexer_key_length) * sizeof(float);
                const size_t pooled_len = static_cast<size_t>(pooled_cells) * row_bytes;
                const size_t tail_raw = static_cast<size_t>(entry_tokens % q4.qsa_block_tokens) * row_bytes;
                const size_t tail_len = tail_raw + (tail_raw ? 4 * sizeof(int32_t) : 0);
                if (tail_buf.size() != qsa_layers * tail_len) return false;
                const bool use_backup = pooled_len > 0 && s.qsa_pooled && s.qsa_pooled->covers(qsa_layers, pooled_cells);
                const bool use_live = !use_backup && pooled_len > 0 && s.qsa_pooled_live && live_source &&
                    qsa_live_pooled_valid(*live_source, entry_tokens, qsa_layers);
                if (pooled_len > 0 && !use_backup && !use_live) return false;
                uint8_t* dst = c.payload.data() + qsa_off;
                bool copied_gpu = false;
                for (size_t layer = 0; layer < qsa_layers; ++layer) {
                    if (pooled_len) {
                        if (use_backup) {
                            const auto& backup = *s.qsa_pooled;
                            const size_t stride = static_cast<size_t>(backup.pooled_cells) * backup.row_bytes;
                            if (backup.on_host()) {
                                std::copy_n(backup.pageable_host.data() + layer * stride, pooled_len, dst);
                            } else if (!read_qsa_pooled_layer_from_nvme(backup, layer, pooled_len, dst)) {
                                return false;
                            }
                        } else {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                dst, live_source->qwen4exp.qsa[layer].pooled_k.ptr(),
                                pooled_len, cudaMemcpyDeviceToHost, ctx.stream()));
                            copied_gpu = true;
                        }
                        dst += pooled_len;
                    }
                    if (tail_len) {
                        std::copy_n(tail_buf.data() + layer * tail_len, tail_len, dst);
                        dst += tail_len;
                    }
                }
                if (copied_gpu) ctx.synchronize();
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
                                   slot->checkpoints, slot->mtp_kv_valid_len, slot->cached_fused, true, slot.get());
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
        const auto& q4 = weights_.config().qwen4exp;
        const size_t trunk_layers = qsa_checkpoint_layers(slot, false);
        const bool has_qsa = q4.qsa_block_tokens > 0 && q4.indexer_key_length > 0 && !slot.qwen4exp.qsa.empty();
        const size_t row_bytes = has_qsa ? static_cast<size_t>(q4.indexer_key_length) * sizeof(float) : 0;
        // Identify the longest trunk and (if shorter) longest MTP checkpoint so we
        // materialize shared QsaPooledBackup(s) with zero duplication across entries.
        int max_trunk_tokens = 0, max_mtp_tokens = 0;
        size_t max_trunk_layers = 0, max_mtp_layers = 0;
        const KvDiskCache::Checkpoint* trunk_src = nullptr;
        const KvDiskCache::Checkpoint* mtp_src = nullptr;
        bool split_any = false;
        for (const auto& state : states) {
            if (state.tokens > static_cast<uint32_t>(common) || state.tail_rope.empty()) continue;
            if (!has_qsa || state.tail_rope.size() > slot.qwen4exp.qsa.size()) continue;
            split_any = true;
            const int tok = static_cast<int>(state.tokens);
            const size_t nl = state.tail_rope.size();
            const size_t pooled_len = static_cast<size_t>(tok / q4.qsa_block_tokens) * row_bytes;
            const size_t tail_raw = static_cast<size_t>(tok % q4.qsa_block_tokens) * row_bytes;
            const size_t tail_len = tail_raw + (tail_raw ? 4 * sizeof(int32_t) : 0);
            if (static_cast<size_t>(state.qsa) != nl * (pooled_len + tail_len)) continue;
            if (tok >= q4.qsa_block_tokens) {
                if (nl > trunk_layers) {
                    if (tok > max_mtp_tokens || (tok == max_mtp_tokens && nl > max_mtp_layers)) {
                        max_mtp_tokens = tok;
                        max_mtp_layers = nl;
                        mtp_src = &state;
                    }
                }
                if (tok > max_trunk_tokens || (tok == max_trunk_tokens && nl > max_trunk_layers)) {
                    max_trunk_tokens = tok;
                    max_trunk_layers = nl;
                    trunk_src = &state;
                }
            }
        }
        auto build_backup = [&](const KvDiskCache::Checkpoint* src, size_t layers) -> std::shared_ptr<QsaPooledBackup> {
            if (!src || !layers) return {};
            const int tok = static_cast<int>(src->tokens);
            const int cells = tok / q4.qsa_block_tokens;
            if (cells <= 0) return {};
            const size_t pooled_len = static_cast<size_t>(cells) * row_bytes;
            const size_t tail_raw = static_cast<size_t>(tok % q4.qsa_block_tokens) * row_bytes;
            const size_t tail_len = tail_raw + (tail_raw ? 4 * sizeof(int32_t) : 0);
            const size_t qsa_off = static_cast<size_t>(src->ssm + src->logits + src->mtp);
            auto backup = std::make_shared<QsaPooledBackup>();
            backup->layers = layers;
            backup->pooled_cells = cells;
            backup->row_bytes = row_bytes;
            backup->bytes = layers * pooled_len;
            backup->pageable_host.resize(backup->bytes);
            for (size_t layer = 0; layer < layers; ++layer) {
                std::copy_n(src->payload.data() + qsa_off + layer * (pooled_len + tail_len),
                            pooled_len, backup->pageable_host.data() + layer * pooled_len);
            }
            return backup;
        };
        std::shared_ptr<QsaPooledBackup> trunk_pooled, mtp_pooled;
        if (trunk_src) {
            trunk_pooled = build_backup(trunk_src, max_trunk_layers);
            if (mtp_src && max_mtp_tokens > 0 && max_mtp_layers > max_trunk_layers) {
                mtp_pooled = build_backup(mtp_src, max_mtp_layers);
            } else if (mtp_src && max_mtp_layers <= max_trunk_layers) {
                mtp_pooled = trunk_pooled;
            }
        }
        std::vector<std::shared_ptr<GdnSnapshot>> created_snaps;
        for (auto& state : states) {
            if (state.tokens > static_cast<uint32_t>(common)) {
                std::vector<uint8_t>{}.swap(state.payload);
                state.host_ticket.reset();
                continue;
            }
            auto gdn = std::make_shared<GdnSnapshot>();
            gdn->ssm_bytes = static_cast<size_t>(state.ssm);
            gdn->logits_bytes = static_cast<size_t>(state.logits);
            gdn->mtp_hidden_bytes = static_cast<size_t>(state.mtp);
            gdn->qsa_tail_rope.reserve(state.tail_rope.size());
            for (const auto& tail : state.tail_rope)
                gdn->qsa_tail_rope.push_back({tail.block, tail.offset, tail.explicit_positions != 0});
            const size_t nl = state.tail_rope.size();
            if (nl) {
                if (!has_qsa || nl > slot.qwen4exp.qsa.size()) {
                    std::vector<uint8_t>{}.swap(state.payload);
                    state.host_ticket.reset();
                    continue;
                }
                const int tok = static_cast<int>(state.tokens);
                const size_t pooled_len = static_cast<size_t>(tok / q4.qsa_block_tokens) * row_bytes;
                const size_t tail_raw = static_cast<size_t>(tok % q4.qsa_block_tokens) * row_bytes;
                const size_t tail_len = tail_raw + (tail_raw ? 4 * sizeof(int32_t) : 0);
                if (static_cast<size_t>(state.qsa) != nl * (pooled_len + tail_len)) {
                    std::vector<uint8_t>{}.swap(state.payload);
                    state.host_ticket.reset();
                    continue;
                }
                const size_t qsa_off = static_cast<size_t>(state.ssm + state.logits + state.mtp);
                gdn->qsa_bytes = nl * tail_len;
                gdn->qsa_pooled_live = false;
                if (pooled_len > 0) {
                    if (mtp_pooled && mtp_pooled->covers(nl, tok / q4.qsa_block_tokens))
                        gdn->qsa_pooled = mtp_pooled;
                    else if (trunk_pooled && trunk_pooled->covers(nl, tok / q4.qsa_block_tokens))
                        gdn->qsa_pooled = trunk_pooled;
                }
                gdn->pageable_host.resize(gdn->payload_bytes());
                if (qsa_off) std::copy_n(state.payload.data(), qsa_off, gdn->pageable_host.data());
                for (size_t layer = 0; layer < nl; ++layer) {
                    if (tail_len) {
                        std::copy_n(state.payload.data() + qsa_off + layer * (pooled_len + tail_len) + pooled_len,
                                    tail_len, gdn->pageable_host.data() + qsa_off + layer * tail_len);
                    }
                }
                // Release the oversized raw payload and ticket progressively as soon as
                // pooled/tail slices are extracted, avoiding ~2x peak host RAM during split.
                std::vector<uint8_t>{}.swap(state.payload);
                state.host_ticket.reset();
            } else {
                gdn->qsa_bytes = static_cast<size_t>(state.qsa);
                gdn->host_ticket = std::move(state.host_ticket);
                gdn->pageable_host = std::move(state.payload);
            }
            created_snaps.push_back(gdn);
            GdnCheckpoint checkpoint{static_cast<int>(state.tokens), std::move(gdn), state.pinned,
                                     uses_canonical_disk_math() &&
                                         qwen4_prefill::aligned_checkpoint(static_cast<int>(state.tokens))
                                         ? CheckpointKind::canonical_prompt : CheckpointKind::intermediate};
            loaded.checkpoints.push_back(std::move(checkpoint));
        }
        if (split_any) {
            // Release original oversized per-checkpoint tickets before reserving the
            // strictly smaller deduplicated pooled backup + O(1) frontier tickets.
            states.clear();
            auto reserve_backup = [&](const std::shared_ptr<QsaPooledBackup>& b) {
                if (!b || !b->bytes || b->host_ticket) return true;
                b->host_ticket = reserve_host_snapshot(b->bytes);
                return static_cast<bool>(b->host_ticket);
            };
            if (!reserve_backup(trunk_pooled) || !reserve_backup(mtp_pooled)) {
                cuda_kv_pool_.truncate(loaded.pages, 0);
                return {};
            }
            for (const auto& gdn : created_snaps) {
                if (!gdn->qsa_tail_rope.empty() && !gdn->host_ticket) {
                    gdn->host_ticket = reserve_host_snapshot(gdn->total_bytes());
                    if (!gdn->host_ticket) {
                        cuda_kv_pool_.truncate(loaded.pages, 0);
                        return {};
                    }
                }
            }
        }
        std::erase_if(loaded.checkpoints, [&](const GdnCheckpoint& checkpoint) {
            return !checkpoint_complete(slot, checkpoint, false, /*from_archive=*/true);
        });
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
