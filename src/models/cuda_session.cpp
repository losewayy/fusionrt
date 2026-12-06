#include "cuda_session.h"
#include "cuda_memory_budget.h"
#include "cuda_weights.h"
#include "../core/moe_residency.h"
#include "../core/spec_cost.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <iostream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace fusionrt {

void CudaSessionManager::set_kv_commitment_tokens(int tokens) {
    if (tokens < 0) throw std::invalid_argument("KV commitment must be nonnegative");
    kv_commitment_tokens_ = tokens;
}

void CudaSessionManager::clear_archived_slot() {
    if (!archived_slot_) return;
    cuda_kv_pool_.truncate(archived_slot_->pages, 0);
    archived_slot_.reset();
}

size_t CudaSessionManager::pending_kv_commitment_bytes() const {
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    return budget - std::min(budget, cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_);
}

size_t CudaSessionManager::generation_reserve_bytes() const {
    return fit_offload::add(graph_reserve_bytes_, pending_kv_commitment_bytes());
}

size_t CudaSessionManager::compute_vram_reserve(size_t static_reserve) const {
    // Optional device snapshots and secondary slots must not spend the same
    // graph bytes that placement left available for capture (or recapture).
    const size_t base_reserve = fit_offload::add(
        fit_offload::add(static_reserve, fit_offload::kRuntimeHeadroom),
        generation_reserve_bytes());
    return checkpoint_vram_reserve_override_ > std::numeric_limits<size_t>::max() - base_reserve
        ? std::numeric_limits<size_t>::max() : base_reserve + checkpoint_vram_reserve_override_;
}

bool CudaSessionManager::has_reusable_checkpoint(const CudaSession& s, bool has_mtp) const {
    if (s.gdn.empty() && !has_mtp) return true;
    return std::any_of(s.checkpoints.begin(), s.checkpoints.end(), [&](const auto& c) {
        if (c.tokens <= 0 || static_cast<size_t>(c.tokens) > s.cached_tokens.size()) return false;
        if (has_mtp) return c.tokens <= s.mtp_kv_valid_len && c.snapshot && c.snapshot->mtp_hidden_bytes > 0;
        return true;
    });
}

bool CudaSessionManager::archive_slot(CudaContext& ctx, CudaSession& s, bool has_mtp) {
    if (!has_reusable_checkpoint(s, has_mtp)) return false;
    if (archived_slot_) {
        const size_t page_bytes = cuda_kv_page_bytes();
        if (page_bytes > 0 && static_cast<size_t>(cuda_kv_pool_.pages()) * page_bytes > cuda_kv_pool_.host_budget_bytes()) {
            return false;
        }
        clear_archived_slot();
    }
    if (!cuda_kv_pool_.spill_table_to_host(ctx, s.pages)) return false;
    ArchivedSlot archived;
    archived.pages = std::move(s.pages);
    archived.checkpoints = std::move(s.checkpoints);
    archived.cached_tokens = std::move(s.cached_tokens);
    archived.cached_images = std::move(s.cached_images);
    archived.mtp_kv_valid_len = s.mtp_kv_valid_len;
    archived.cached_fused = s.cached_fused;
    archived.last_used = s.last_used;
    archived_slot_ = std::move(archived);
    s.checkpoints.clear();
    s.cached_tokens.clear();
    s.cached_images.clear();
    s.mtp_kv_valid_len = 0;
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
    for (const auto& layer : weights_.dense_layers()) {
        if (layer.kv_source_layer >= 0) continue;
        table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
    }
    size_t state_bytes = 0;
    for (const auto& layer : weights_.gdn_layers()) {
        const auto& g = layer.cfg;
        state_bytes += aligned(static_cast<size_t>(layer.conv_w.shape[0]) * 3 * sizeof(float)) +
                       aligned(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim *
                               dtype_type_size(gdn_state_dtype_));
    }
    const auto& q4 = weights_.config().qwen4exp;
    size_t qsa_bytes = 0;
    if (q4.enabled()) {
        if (q4.has_ple() && q4.ple_conv_kernel > 1) {
            const size_t hist = static_cast<size_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
            state_bytes += aligned(hist * static_cast<size_t>(q4.residual_streams) * weights_.config().dense.hidden_size * sizeof(float));
        }
        const int qsa_n = weights_.qwen4exp().qsa_layer_count;
        if (qsa_n > 0 && q4.qsa_block_tokens > 0) {
            const size_t max_pools = static_cast<size_t>((weights_.config().dense.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens);
            const size_t idx_dim = static_cast<size_t>(q4.indexer_key_length);
            qsa_bytes = static_cast<size_t>(qsa_n) * (
                aligned(max_pools * idx_dim * sizeof(float)) +
                aligned(static_cast<size_t>(q4.qsa_block_tokens) * idx_dim * sizeof(float)));
        }
    }
    return table_bytes + state_bytes + qsa_bytes;
}

std::unique_ptr<CudaSessionManager::CudaSession> CudaSessionManager::make_cuda_session() const {
    auto slot = std::make_unique<CudaSession>();
    auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    size_t table_bytes = 0;
    for (const auto& layer : weights_.dense_layers()) {
        if (layer.kv_source_layer >= 0) continue;
        table_bytes += aligned((1 + (layer.cfg.max_seq_len - 1) / kKvPageTokens) * sizeof(uint8_t*));
    }
    size_t state_bytes = 0;
    for (const auto& layer : weights_.gdn_layers()) {
        const auto& g = layer.cfg;
        slot->gdn.push_back({
            Tensor::from_shape({layer.conv_w.shape[0], 3}, DType::F32, Backend::CUDA),
            Tensor::from_shape({g.num_v_heads, g.head_k_dim, g.head_v_dim}, gdn_state_dtype_, Backend::CUDA)});
        state_bytes += aligned(slot->gdn.back().convolution.nbytes()) + aligned(slot->gdn.back().recurrence.nbytes());
    }
    const auto& q4 = weights_.config().qwen4exp;
    size_t qsa_bytes = 0;
    int64_t ple_hist = 0, ple_hc_dim = 0;
    if (q4.enabled()) {
        if (q4.has_ple() && q4.ple_conv_kernel > 1) {
            ple_hist = static_cast<int64_t>(q4.ple_conv_kernel - 1) * std::max(1, q4.ple_ngram_size);
            ple_hc_dim = static_cast<int64_t>(q4.residual_streams) * weights_.config().dense.hidden_size;
            slot->qwen4exp.ple_conv_state = Tensor::from_shape({ple_hist, ple_hc_dim}, DType::F32, Backend::CUDA);
            state_bytes += aligned(slot->qwen4exp.ple_conv_state.nbytes());
        }
        const int qsa_n = weights_.qwen4exp().qsa_layer_count;
        if (qsa_n > 0 && q4.qsa_block_tokens > 0) {
            const int64_t max_pools = (weights_.config().dense.max_seq_len + q4.qsa_block_tokens - 1) / q4.qsa_block_tokens;
            const int64_t idx_dim = q4.indexer_key_length;
            slot->qwen4exp.qsa.resize(static_cast<size_t>(qsa_n));
            for (int q = 0; q < qsa_n; ++q) {
                slot->qwen4exp.qsa[q].pooled_k = Tensor::from_shape({max_pools, idx_dim}, DType::F32, Backend::CUDA);
                slot->qwen4exp.qsa[q].raw_tail_k = Tensor::from_shape({q4.qsa_block_tokens, idx_dim}, DType::F32, Backend::CUDA);
                qsa_bytes += aligned(slot->qwen4exp.qsa[q].pooled_k.nbytes()) +
                             aligned(slot->qwen4exp.qsa[q].raw_tail_k.nbytes());
            }
        }
    }
    slot->storage.init(table_bytes + state_bytes + qsa_bytes);
    for (const auto& layer : weights_.dense_layers()) {
        const auto& d = layer.cfg;
        const bool mla = d.mla.latent_rank > 0;
        slot->kv.push_back(layer.kv_source_layer >= 0 ? CudaKvView{} :
            make_cuda_kv_view(slot->storage, cuda_kv_dtype_, d.max_seq_len, d.num_key_value_heads,
                              mla ? d.mla.latent_width() : d.head_dim, mla));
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
        qs.pooled_k.data = slot->storage.alloc(qs.pooled_k.nbytes());
        qs.raw_tail_k.data = slot->storage.alloc(qs.raw_tail_k.nbytes());
    }
    return slot;
}

void CudaSessionManager::release_cuda_sessions() {
    invalidate_graph_();
    clear_archived_slot();
    for (auto& slot : cuda_slots_) slot.reset();
    cuda_kv_pool_.release();
    if (expert_slab_bytes_) ++expert_residency_gen_;
    expert_slabs_.clear();
    expert_slab_bytes_ = 0;
    graph_reserve_bytes_ = 0;
    active_slot_ = 0;
    slot_clock_ = 0;
    num_leases_ = leased_pages_ = 0;
    prefix_prefill_ms_per_token_ = 0;
}

void CudaSessionManager::sleep_idle(CudaContext& ctx, std::span<CudaSparseMoELayer> moe_layers) {
    require_no_leases();
    if (!initialized()) return;
    ctx.synchronize();
    invalidate_graph_();
    invalidate_qwen4exp_graphs();
    reclaim_cuda_expert_slabs(ctx, 0, true, moe_layers);

    // Demote any device-resident GDN checkpoints to host (or evict if host budget is zero).
    std::unordered_map<const GdnSnapshot*, std::shared_ptr<const GdnSnapshot>> demoted;
    auto host_checkpoint_usage = [&] {
        size_t total = 0, pinned = 0;
        std::unordered_set<const GdnSnapshot*> seen;
        auto add = [&](const std::vector<GdnCheckpoint>& list) {
            for (const auto& entry : list) {
                if (entry.snapshot && entry.snapshot->on_host() && seen.insert(entry.snapshot.get()).second) {
                    total += entry.snapshot->total_bytes();
                    if (entry.snapshot->pinned_host) pinned += entry.snapshot->total_bytes();
                }
            }
        };
        for (const auto& slot : cuda_slots_) if (slot) add(slot->checkpoints);
        if (archived_slot_) add(archived_slot_->checkpoints);
        return std::pair{total, pinned};
    };
    auto demote_list = [&](std::vector<GdnCheckpoint>& list) {
        std::vector<GdnCheckpoint> kept;
        kept.reserve(list.size());
        for (auto& entry : list) {
            if (!entry.snapshot || entry.snapshot->on_host() || !entry.snapshot->data) {
                kept.push_back(std::move(entry));
                continue;
            }
            if (auto it = demoted.find(entry.snapshot.get()); it != demoted.end()) {
                if (it->second) {
                    entry.snapshot = it->second;
                    kept.push_back(std::move(entry));
                }
                continue;
            }
            const auto& src = *entry.snapshot;
            const size_t bytes = src.total_bytes();
            const auto [used, pinned] = host_checkpoint_usage();
            if (used + bytes > host_checkpoint_budget_bytes_) {
                demoted.emplace(entry.snapshot.get(), nullptr);
                continue;
            }
            auto host = std::make_shared<GdnSnapshot>();
            host->ssm_bytes = src.ssm_bytes;
            host->logits_bytes = src.logits_bytes;
            host->mtp_hidden_bytes = src.mtp_hidden_bytes;
            uint8_t* dst = nullptr;
            const bool pin_allowed = pinned + bytes <= host_pinned_budget_bytes_;
            const auto alloc = pin_allowed ? cuda_host_alloc(reinterpret_cast<void**>(&dst), bytes)
                                           : cudaErrorMemoryAllocation;
            if (alloc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                host->pageable_host.resize(bytes);
                dst = host->pageable_host.data();
            } else {
                FUSIONRT_CUDA_CHECK(alloc);
                host->pinned_host.reset(dst);
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src.data.get(), bytes, cudaMemcpyDeviceToHost, ctx.stream()));
            demoted.emplace(entry.snapshot.get(), host);
            entry.snapshot = std::move(host);
            kept.push_back(std::move(entry));
        }
        list = std::move(kept);
    };
    for (auto& slot : cuda_slots_) if (slot) demote_list(slot->checkpoints);
    if (archived_slot_) demote_list(archived_slot_->checkpoints);

    std::vector<CudaKvPool::Table*> tables;
    for (const auto& slot : cuda_slots_) if (slot) tables.push_back(&slot->pages);
    if (archived_slot_) tables.push_back(&archived_slot_->pages);
    if (!cuda_kv_pool_.spill_tables_to_host(ctx, tables)) {
        for (auto& slot : cuda_slots_) {
            if (!slot) continue;
            if (!cuda_kv_pool_.spill_table_to_host(ctx, slot->pages)) {
                cuda_kv_pool_.truncate(slot->pages, 0);
                slot->cached_tokens.clear();
                slot->cached_images.clear();
                slot->checkpoints.clear();
                slot->mtp_kv_valid_len = 0;
            }
        }
        if (archived_slot_ && !cuda_kv_pool_.spill_table_to_host(ctx, archived_slot_->pages)) {
            clear_archived_slot();
        }
    }
    ctx.synchronize();
    cuda_kv_pool_.release_unused_tail();
}

void CudaSessionManager::clear_cuda_history() {
    auto& slot = active();
    forget_tokens();
    slot.checkpoints.clear();
    slot.mtp_kv_valid_len = 0;
}

void CudaSessionManager::retain_tokens(std::span<const int32_t> tokens, bool fused,
                                       std::span<const CudaPrefixImage> images) {
    auto& slot = active();
    slot.cached_tokens.assign(tokens.begin(), tokens.end());
    const auto end = std::upper_bound(images.begin(), images.end(), static_cast<int>(tokens.size()),
        [](int n, const auto& image) { return n < image.end; });
    slot.cached_images.assign(images.begin(), end);
    slot.cached_fused = fused;
}

bool CudaSessionManager::rollback_to_prefix(CudaContext& ctx, std::span<const int32_t> tokens, int limit, bool fused,
                                            std::span<const CudaPrefixImage> images) {
    (void)cudaStreamSynchronize(ctx.stream());
    const int target = image_prefix_boundary(images, std::min(limit, static_cast<int>(tokens.size())));
    if (target <= 0) {
        clear_cuda_history();
        return false;
    }
    auto& slot = active();
    if (!slot.gdn.empty()) {
        const GdnCheckpoint* best = nullptr;
        for (const auto& entry : slot.checkpoints) {
            if (entry.tokens <= target && (!best || entry.tokens > best->tokens)) best = &entry;
        }
        if (!best) {
            clear_cuda_history();
            return false;
        }
        const int keep_tokens = best->tokens;
        const auto snapshot = best->snapshot;
        if (slot.ssm_bytes) {
            const bool host = snapshot->on_host();
            const uint8_t* src = host ? snapshot->host_ptr() : snapshot->data.get();
            const cudaMemcpyKind kind = host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(slot.gdn_data, src, slot.ssm_bytes, kind, ctx.stream()));
            ctx.synchronize();
        }
        truncate(keep_tokens);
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

std::optional<size_t> CudaSessionManager::try_lease(int tokens, std::span<const int32_t> reusable_prompt,
                                                     std::span<const CudaPrefixImage> images) {
    const size_t pages = 1 + (tokens - 1) / kKvPageTokens;
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto bytes = cuda_kv_page_bytes();
    // Charge whole independent sequences, even if prefix pages happen to be shared.
    // Host spill can store idle prefixes; an active attention page table needs device pages.
    if (budget && bytes && pages + leased_pages_ > budget / bytes) return std::nullopt;
    const auto victim_rank = [](const CudaSession& s) {
        return std::pair(s.cached_tokens.size() >= kProtectedPrefixTokens, s.last_used);
    };
    const auto end = cuda_slots_.size();
    size_t target = end, append = end;
    for (size_t i = 0; i < end; ++i) {
        const auto& slot = cuda_slots_[i];
        if (slot && slot->leased_pages) continue;
        if (target == end || (cuda_slots_[target] && (!slot || victim_rank(*slot) < victim_rank(*cuda_slots_[target]))))
            target = i;
        // Prefer in-place continuation on an idle slot; otherwise prepare_prefix
        // can still fork the best partial prefix (including from a leased slot).
        if (slot && slot->cached_fused && !slot->cached_tokens.empty() &&
            matching_cuda_prefix(reusable_prompt, images, slot->cached_tokens, slot->cached_images) ==
                static_cast<int>(slot->cached_tokens.size()) &&
            (append == end || std::pair(slot->cached_tokens.size(), slot->last_used) >
                              std::pair(cuda_slots_[append]->cached_tokens.size(), cuda_slots_[append]->last_used)))
            append = i;
    }
    if (append != end) target = append;
    if (target == end) return std::nullopt;
    select_slot(target);
    auto& slot = active();
    slot.leased_pages = pages;
    slot.last_used = ++slot_clock_;
    leased_pages_ += pages;
    ++num_leases_;
    return target;
}

void CudaSessionManager::release_lease(size_t index, bool keep_prefix) {
    auto& slot = *cuda_slots_[index];
    leased_pages_ -= std::exchange(slot.leased_pages, 0);
    --num_leases_;
    slot.last_used = ++slot_clock_;
    if (!keep_prefix) {
        cuda_kv_pool_.truncate(slot.pages, 0);
        slot.cached_tokens.clear();
        slot.cached_images.clear();
        slot.checkpoints.clear();
        slot.mtp_kv_valid_len = 0;
    }
}

void CudaSessionManager::zero_cuda_gdn(CudaContext& ctx) {
    auto& slot = active();
    if (slot.ssm_bytes != 0) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(slot.gdn_data, 0, slot.ssm_bytes, ctx.stream()));
    }
    slot.qwen4exp.ple_prev_tokens.clear();
    for (auto& gc : slot.qwen4exp.graph_caches) gc.reset();
    slot.qwen4exp.mtp_graph_cache.reset();
    for (auto& qs : slot.qwen4exp.qsa) {
        if (qs.raw_tail_k.data) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(qs.raw_tail_k.ptr(), 0, qs.raw_tail_k.nbytes(), ctx.stream()));
        }
    }
}

void CudaSessionManager::invalidate_qwen4exp_graphs() {
    for (auto& slot : cuda_slots_) {
        if (!slot) continue;
        for (auto& gc : slot->qwen4exp.graph_caches) gc.reset();
        slot->qwen4exp.mtp_graph_cache.reset();
    }
}

void CudaSessionManager::reset_kv_and_state(CudaContext& ctx) {
    clear_cuda_history();
    truncate(0);
    zero_cuda_gdn(ctx);
    invalidate_qwen4exp_graphs();
    ctx.synchronize();
}

void CudaSessionManager::require_cuda_graph_headroom(CudaContext& ctx, CudaGraphExec& replacing,
                                                     int first_write, int end) const {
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
        // pool can be used without a new allocation.
        const auto pending_kv = cuda_kv_pool_.pending_growth_bytes(active().pages, first_write, end);
        if (!memory.has_graph_headroom(ctx.device_profile().elastic_vram, pending_kv)) {
            throw CudaGraphHeadroomError("insufficient WDDM headroom for CUDA Graph (free=" +
                std::to_string(memory.headroom()) + " bytes, pending KV=" + std::to_string(pending_kv) + " bytes)");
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
    // KV representation belongs to model placement, not runtime pressure policy.
    const auto next = elasticity_.evaluate(memory, now, cuda_kv_dtype_, cuda_kv_dtype_,
                                           false, false, true, false, false);
    if (!next) return;
    for (const auto& layer : moe)
        if (layer.dynamic_cache) layer.dynamic_cache->set_admission_paused(next->pause_admission);
    elasticity_.commit(*next, now);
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

void CudaSessionManager::promote_cuda_expert_slabs(CudaContext& ctx, int budgeted_tokens,
                                                   std::span<CudaSparseMoELayer> moe_layers) {
    if (expert_slabs_.empty() || elasticity_.admission_paused()) return;
    if (cuda_kv_pool_.bytes() < cuda_kv_pool_.reserved_bytes()) {
        ctx.synchronize();
        cuda_kv_pool_.release_unused_tail();
    }
    const auto per_page = cuda_kv_page_bytes();
    const auto pages = std::max(leased_pages_, static_cast<size_t>(1 + (budgeted_tokens - 1) / kKvPageTokens));
    const auto required = std::max(cuda_kv_pool_.reserved_bytes(), per_page * pages);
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

void CudaSessionManager::ensure_cuda_kv(CudaContext& ctx, int first_write, int tokens,
                                       std::span<CudaSparseMoELayer> moe_layers) {
    auto& slot = active();
    std::function<void(size_t, bool)> reclaim;
    if (expert_slab_bytes_) reclaim = [&](size_t target, bool failed) { reclaim_cuda_expert_slabs(ctx, target, failed, moe_layers); };
    const bool evict_idle = may_evict_paused_cuda_slots_ || num_leases_ != 0;
    if (cuda_slots_.size() == 1 || (!evict_idle && cuda_kv_pool_.host_budget_bytes() == 0)) {
        cuda_kv_pool_.ensure(ctx, slot.kv, slot.pages, first_write, tokens, {}, reclaim);
        return;
    }
    if (cuda_kv_pool_.host_budget_bytes() == 0) {
        try {
            cuda_kv_pool_.ensure(ctx, slot.kv, slot.pages, first_write, tokens, {}, reclaim);
            return;
        } catch (const KvVramExhausted&) {
            // A paused prefix can be evicted and prefilled again when the active request needs its pages.
        }
    }
    std::vector<CudaSession*> paused;
    for (const auto& candidate : cuda_slots_) {
        if (candidate && candidate.get() != &slot && !candidate->leased_pages) paused.push_back(candidate.get());
    }
    std::sort(paused.begin(), paused.end(), [](const CudaSession* a, const CudaSession* b) {
        return std::pair(a->cached_tokens.size() >= kProtectedPrefixTokens, a->last_used) <
               std::pair(b->cached_tokens.size() >= kProtectedPrefixTokens, b->last_used);
    });
    std::vector<CudaKvPool::Table*> victims;
    victims.reserve(paused.size());
    for (auto* candidate : paused) victims.push_back(&candidate->pages);
    for (size_t evicted = 0;; ++evicted) {
        try {
            cuda_kv_pool_.ensure(ctx, slot.kv, slot.pages, first_write, tokens,
                cuda_kv_pool_.host_budget_bytes() ? std::span(victims).subspan(evicted) :
                                                  std::span<CudaKvPool::Table*>{}, reclaim);
            break;
        } catch (const KvVramExhausted&) {
            if (!evict_idle || evicted >= paused.size()) throw;
            auto& victim = *paused[evicted];
            cuda_kv_pool_.truncate(victim.pages, 0);
            victim.cached_tokens.clear();
            victim.cached_images.clear();
            victim.checkpoints.clear();
            victim.mtp_kv_valid_len = 0;
        }
    }
}

bool CudaSessionManager::pin_checkpoint(int tokens) {
    if (tokens <= 0) return false;
    auto& checkpoints = active().checkpoints;
    const auto it = std::find_if(checkpoints.begin(), checkpoints.end(),
                                 [=](const auto& entry) { return entry.tokens == tokens; });
    if (it == checkpoints.end()) return false;
    auto entry = std::move(*it);
    checkpoints.erase(it);
    entry.pinned = true;
    constexpr size_t max_pinned_checkpoints = 2;
    while (static_cast<size_t>(std::count_if(checkpoints.begin(), checkpoints.end(),
               [](const auto& item) { return item.pinned; })) >= max_pinned_checkpoints) {
        const auto oldest_pinned = std::find_if(checkpoints.begin(), checkpoints.end(),
            [](const auto& item) { return item.pinned; });
        if (oldest_pinned == checkpoints.end()) break;
        checkpoints.erase(oldest_pinned);
    }
    checkpoints.push_back(std::move(entry));
    return true;
}

void CudaSessionManager::save_cuda_checkpoint(CudaContext& ctx, int tokens, const Tensor* logits,
                                              const Tensor& mtp_hidden, bool pinned) {
    auto& slot = active();
    if (slot.gdn.empty() && !mtp_hidden.data) return;
    const size_t logits_bytes = logits ? logits->nbytes() : 0;
    const size_t mtp_hidden_bytes = mtp_hidden.data ? mtp_hidden.nbytes() : 0;
    const size_t snapshot_bytes = slot.ssm_bytes + logits_bytes + mtp_hidden_bytes;
    constexpr size_t max_checkpoints = 12;
    constexpr size_t max_pinned_checkpoints = 2;
    auto& checkpoints = slot.checkpoints;
    bool keep_pinned = pinned;
    for (const auto& entry : checkpoints) {
        if (entry.tokens == tokens && entry.pinned) keep_pinned = true;
    }
    std::erase_if(checkpoints, [=](const auto& entry) { return entry.tokens == tokens; });
    if (keep_pinned) {
        while (static_cast<size_t>(std::count_if(checkpoints.begin(), checkpoints.end(),
                   [](const auto& entry) { return entry.pinned; })) >= max_pinned_checkpoints) {
            const auto oldest_pinned = std::find_if(checkpoints.begin(), checkpoints.end(),
                [](const auto& entry) { return entry.pinned; });
            if (oldest_pinned == checkpoints.end()) break;
            checkpoints.erase(oldest_pinned);
        }
    }
    while (checkpoints.size() >= max_checkpoints) {
        // Never evict a pinned system-prefix anchor while any unpinned checkpoint exists.
        auto oldest = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto& entry) {
            return !entry.pinned && entry.tokens != slot.mtp_kv_valid_len;
        });
        if (oldest == checkpoints.end()) {
            oldest = std::find_if(checkpoints.begin(), checkpoints.end(),
                [](const auto& entry) { return !entry.pinned; });
        }
        if (oldest == checkpoints.end()) oldest = checkpoints.begin();
        checkpoints.erase(oldest);
    }

    auto snapshot = std::make_shared<GdnSnapshot>();
    snapshot->ssm_bytes = slot.ssm_bytes;
    snapshot->logits_bytes = logits_bytes;
    snapshot->mtp_hidden_bytes = mtp_hidden_bytes;

    const auto memory = sample_cuda_memory(ctx);
    const size_t reserve = compute_vram_reserve(memory.static_reserve(ctx.device_profile().elastic_vram));
    const size_t free = memory.headroom();
    uint8_t* device_dst = nullptr;
    if (free >= reserve && snapshot_bytes <= free - reserve) {
        const auto allocated = allocate_checkpoint_(reinterpret_cast<void**>(&device_dst), snapshot_bytes);
        if (allocated == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            device_dst = nullptr;
        } else {
            FUSIONRT_CUDA_CHECK(allocated);
        }
    }

    auto copy_snapshot = [&](uint8_t* dst, cudaMemcpyKind kind) {
        if (slot.ssm_bytes) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, slot.gdn_data, slot.ssm_bytes, kind, ctx.stream()));
        }
        if (logits) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst + slot.ssm_bytes, logits->ptr(), snapshot->logits_bytes,
                                                kind, ctx.stream()));
        }
        if (mtp_hidden.data) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst + slot.ssm_bytes + snapshot->logits_bytes, mtp_hidden.ptr(),
                                                snapshot->mtp_hidden_bytes, kind, ctx.stream()));
        }
    };

    if (device_dst) {
        snapshot->data.reset(device_dst);
        copy_snapshot(device_dst, cudaMemcpyDeviceToDevice);
    } else {
        auto host_bytes_used = [&] {
            size_t total = 0, pinned = 0;
            std::unordered_set<const GdnSnapshot*> seen;
            auto add_checkpoints = [&](const std::vector<GdnCheckpoint>& list) {
                for (const auto& entry : list) {
                    if (entry.snapshot->on_host() && seen.insert(entry.snapshot.get()).second) {
                        total += entry.snapshot->total_bytes();
                        if (entry.snapshot->pinned_host) pinned += entry.snapshot->total_bytes();
                    }
                }
            };
            for (const auto& s : cuda_slots_) {
                if (s) add_checkpoints(s->checkpoints);
            }
            if (archived_slot_) add_checkpoints(archived_slot_->checkpoints);
            return std::pair{total, pinned};
        };
        auto evict_one_host = [&] {
            auto find_idle_host = [&](bool allow_pinned) {
                auto erase_from = [&](std::vector<GdnCheckpoint>& idle_checkpoints) {
                    const auto it = std::find_if(idle_checkpoints.begin(), idle_checkpoints.end(),
                        [=](const auto& entry) { return entry.snapshot->on_host() && (allow_pinned || !entry.pinned); });
                    if (it == idle_checkpoints.end()) return false;
                    idle_checkpoints.erase(it);
                    return true;
                };
                for (auto& candidate : cuda_slots_) {
                    if (!candidate || candidate.get() == &slot || candidate->leased_pages) continue;
                    if (erase_from(candidate->checkpoints)) return true;
                }
                return archived_slot_ && erase_from(archived_slot_->checkpoints);
            };
            if (find_idle_host(false)) return true;
            auto it = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto& entry) {
                return entry.snapshot->on_host() && !entry.pinned && entry.tokens != slot.mtp_kv_valid_len;
            });
            if (it == checkpoints.end()) {
                it = std::find_if(checkpoints.begin(), checkpoints.end(),
                    [](const auto& entry) { return entry.snapshot->on_host() && !entry.pinned; });
            }
            if (it == checkpoints.end() && find_idle_host(true)) return true;
            if (it == checkpoints.end()) {
                it = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto& entry) {
                    return entry.snapshot->on_host() && entry.tokens != slot.mtp_kv_valid_len;
                });
            }
            if (it == checkpoints.end()) {
                it = std::find_if(checkpoints.begin(), checkpoints.end(),
                    [](const auto& entry) { return entry.snapshot->on_host(); });
            }
            if (it == checkpoints.end()) return false;
            checkpoints.erase(it);
            return true;
        };
        while (host_bytes_used().first + snapshot_bytes > host_checkpoint_budget_bytes_ && evict_one_host()) {}

        uint8_t* host_dst = nullptr;
        // Pinned checkpoints stay within the pinned ceiling; the overflow uses
        // pageable memory instead of silently dropping the snapshot.
        const bool pin_allowed = host_bytes_used().second + snapshot_bytes <= host_pinned_budget_bytes_;
        const auto host_alloc = pin_allowed ? cuda_host_alloc(reinterpret_cast<void**>(&host_dst), snapshot_bytes)
                                            : cudaErrorMemoryAllocation;
        if (host_alloc == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            snapshot->pageable_host.resize(snapshot_bytes);
            host_dst = snapshot->pageable_host.data();
        } else {
            FUSIONRT_CUDA_CHECK(host_alloc);
            snapshot->pinned_host.reset(host_dst);
        }
        copy_snapshot(host_dst, cudaMemcpyDeviceToHost);
        ctx.synchronize();
    }
    checkpoints.push_back({tokens, std::move(snapshot), keep_pinned});
}

ModelMemory CudaSessionManager::cache_memory() const {
    ModelMemory result;
    result.kv_pages = cuda_kv_pool_.pages();
    result.kv_bytes = cuda_kv_pool_.bytes();
    result.kv_reserved_bytes = cuda_kv_pool_.reserved_bytes();
    result.host_kv_bytes = cuda_kv_pool_.host_bytes();
    result.host_kv_pages = cuda_kv_pool_.host_pages();
    std::unordered_set<const GdnSnapshot*> counted;
    auto account_checkpoints = [&](const std::vector<GdnCheckpoint>& checkpoints) {
        for (const auto& checkpoint : checkpoints) {
            if (!counted.insert(checkpoint.snapshot.get()).second) continue;
            if (checkpoint.snapshot->on_host()) {
                result.host_ssm_bytes += checkpoint.snapshot->total_bytes();
            } else {
                result.ssm_bytes += checkpoint.snapshot->ssm_bytes;
                result.persistent_bytes += checkpoint.snapshot->total_bytes();
            }
        }
    };
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        result.ssm_bytes += slot->ssm_bytes;
        result.persistent_bytes += slot->storage.capacity();
        account_checkpoints(slot->checkpoints);
    }
    if (archived_slot_) account_checkpoints(archived_slot_->checkpoints);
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
    const bool state_only = output == PrefixOutput::state_only;
    const bool allow_cached_logits = output == PrefixOutput::cached_logits;
    const int length = static_cast<int>(prompt.size());
    const auto& hw = ctx.cost_hardware();
    const auto page_bytes = mtp_hidden ? cuda_kv_page_bytes() : 0;
    struct Match {
        size_t index = 0;
        bool from_archive = false;
        int common = 0;
        int prefix = 0;
        bool append = false;
        uint64_t last_used = 0;
        std::shared_ptr<const GdnSnapshot> snapshot;
    } best;
    int max_common = 0;
    auto evaluate_candidate = [&](size_t index, bool from_archive, const std::vector<int32_t>& cached_tokens,
                                  std::span<const CudaPrefixImage> cached_images, bool cached_fused,
                                  uint64_t last_used, const CudaKvPool::Table& pages,
                                  const std::vector<GdnCheckpoint>& checkpoints, int mtp_kv_valid_len,
                                  size_t ssm_bytes, bool gdn_empty) {
        if (cached_fused != use_fused || cached_tokens.empty()) return;
        const int common = matching_cuda_prefix(prompt, images, cached_tokens, cached_images);
        max_common = std::max(max_common, common);
        // Live recurrent state is only usable when staying in place on the same live slot.
        const bool append = !from_archive && common == static_cast<int>(cached_tokens.size()) &&
                            (!fixed_destination || index == active_slot_);
        Match candidate{index, from_archive, common, 0, append, last_used, {}};
        if (mtp_hidden) {
            const int valid = std::min(common, mtp_kv_valid_len);
            for (const auto& checkpoint : checkpoints) {
                const auto& snapshot = *checkpoint.snapshot;
                if (checkpoint.tokens > valid || checkpoint.tokens <= candidate.prefix || !snapshot.mtp_hidden_bytes)
                    continue;
                const bool exact = checkpoint.tokens == length;
                if (exact && (!snapshot.logits_bytes || !allow_cached_logits)) continue;
                const auto spills = cuda_kv_pool_.spilled_pages(pages, checkpoint.tokens);
                const bool live_append = append && checkpoint.tokens == common;
                const size_t state_bytes = live_append ? 0 : ssm_bytes;
                const size_t cow_bytes = !from_archive && !append && !exact && cuda_slots_.size() > 1 &&
                    checkpoint.tokens % kKvPageTokens != 0 ? page_bytes : 0;
                const size_t logits_bytes = exact ? snapshot.logits_bytes : 0;
                const bool host_snapshot = snapshot.on_host();
                const double snap_pcie_gbps = hw.pcie_h2d_gbps > 0 ? hw.pcie_h2d_gbps : 12.0;
                const double snap_pcie_latency_us = hw.pcie_h2d_gbps > 0 ? hw.pcie_latency_us : 15.0;
                const size_t h2d_bytes = host_snapshot ? state_bytes + logits_bytes + snapshot.mtp_hidden_bytes : 0;
                const size_t h2d_copies = host_snapshot ? (state_bytes != 0) + (logits_bytes != 0) + 1 : 0;
                const size_t d2d_bytes = cow_bytes + (host_snapshot ? 0 : state_bytes + logits_bytes + snapshot.mtp_hidden_bytes);
                const size_t d2d_copies = (cow_bytes != 0) + (host_snapshot ? 0 : (state_bytes != 0) + (logits_bytes != 0) + 1);
                const double restore_ms =
                    prefix_copy_ms(static_cast<size_t>(spills) * page_bytes, spills, snap_pcie_gbps, snap_pcie_latency_us) +
                    prefix_copy_ms(h2d_bytes, h2d_copies, snap_pcie_gbps, snap_pcie_latency_us) +
                    prefix_copy_ms(d2d_bytes, d2d_copies, hw.hbm_bw_gbps, ctx.device_profile().launch_floor_us);
                if (prefix_prefill_ms_per_token_ > 0
                        ? !prefix_restore_worthwhile(restore_ms, checkpoint.tokens * prefix_prefill_ms_per_token_)
                        : (!from_archive && spills != 0))
                    continue;
                candidate.prefix = checkpoint.tokens;
                candidate.snapshot = checkpoint.snapshot;
            }
            if (!from_archive && cuda_slots_.size() == 1 && append && common < length && valid == common &&
                candidate.prefix < common) {
                candidate.prefix = common;
                candidate.snapshot.reset();
            }
        } else if (gdn_empty) {
            candidate.prefix = image_prefix_boundary(images, std::min(common, length - !state_only));
        } else if (append && (common < length || state_only)) {
            candidate.prefix = common;
        } else {
            for (const auto& checkpoint : checkpoints) {
                if (checkpoint.tokens > common || checkpoint.tokens <= candidate.prefix) continue;
                if (checkpoint.tokens == length && !state_only &&
                    (!checkpoint.snapshot->logits_bytes || !allow_cached_logits)) continue;
                candidate.prefix = checkpoint.tokens;
                candidate.snapshot = checkpoint.snapshot;
            }
        }
        if (mtp_hidden && candidate.prefix > 0) {
            if (std::tie(candidate.prefix, candidate.append, candidate.last_used) >
                std::tie(best.prefix, best.append, best.last_used)) best = std::move(candidate);
        } else if (!mtp_hidden && (candidate.prefix > 0 || (candidate.append && candidate.common == length))) {
            if (std::tie(candidate.append, candidate.prefix, candidate.common, candidate.last_used) >
                std::tie(best.append, best.prefix, best.common, best.last_used)) {
                best = std::move(candidate);
            }
        }
    };
    for (size_t i = 0; i < cuda_slots_.size(); ++i) {
        const auto& slot = cuda_slots_[i];
        if (!slot) continue;
        evaluate_candidate(i, false, slot->cached_tokens, slot->cached_images, slot->cached_fused, slot->last_used,
                           slot->pages, slot->checkpoints, slot->mtp_kv_valid_len, slot->ssm_bytes,
                           slot->gdn.empty());
    }
    if (archived_slot_) {
        const auto& base = *cuda_slots_[0];
        evaluate_candidate(0, true, archived_slot_->cached_tokens, archived_slot_->cached_images, archived_slot_->cached_fused,
                           archived_slot_->last_used, archived_slot_->pages, archived_slot_->checkpoints,
                           archived_slot_->mtp_kv_valid_len, base.ssm_bytes, base.gdn.empty());
    }

    if (!fixed_destination && !best.append && !best.from_archive && cuda_slots_.size() == 1 &&
        secondary_cache_slot_enabled_ && cuda_slots_[0] &&
        cuda_slots_[0]->cached_tokens.size() >= kProtectedPrefixTokens) {
        const auto memory = sample_cuda_memory(ctx);
        const size_t free = memory.headroom();
        const auto budget = cuda_kv_pool_.vram_budget_bytes();
        const auto slot_page_bytes = cuda_kv_page_bytes();
        const size_t session_bytes = session_storage_bytes();
        const size_t reserve = compute_vram_reserve(memory.static_reserve(ctx.device_profile().elastic_vram));
        const size_t req_pages = length > 0 ? 1 + static_cast<size_t>(length - 1) / kKvPageTokens : 0;
        const size_t kv_margin = budget == 0 ? slot_page_bytes * req_pages : 0;
        const bool kv_fits = !budget || !slot_page_bytes || cuda_kv_pool_.host_budget_bytes() > 0 ||
            static_cast<size_t>(cuda_kv_pool_.pages()) + req_pages <= budget / slot_page_bytes;
        const bool headroom_fits = free >= reserve && free - reserve >= kv_margin &&
            session_bytes <= free - reserve - kv_margin;
        if (kv_fits && headroom_fits) {
            try {
                cuda_slots_.push_back(make_cuda_session());
            } catch (...) {
                (void)cudaGetLastError();
            }
        }
    }
    if (cuda_slots_.size() == 1 && secondary_cache_slot_enabled_ && !best.append && !best.from_archive &&
        cuda_slots_[0] && cuda_slots_[0]->cached_tokens.size() >= kProtectedPrefixTokens &&
        max_common < 64 && archive_slot(ctx, *cuda_slots_[0], mtp_hidden != nullptr)) {
        best = {};
    }

    size_t target = (fixed_destination || best.from_archive) ? active_slot_ : best.index;
    if (!fixed_destination && !best.from_archive && !best.append && cuda_slots_.size() > 1) {
        const auto victim_rank = [](const CudaSession& s) {
            return std::pair(s.cached_tokens.size() >= kProtectedPrefixTokens, s.last_used);
        };
        size_t oldest = cuda_slots_.size();
        for (size_t i = 0; i < cuda_slots_.size(); ++i) {
            if (best.prefix > 0 && i == best.index) continue;
            const auto& slot = cuda_slots_[i];
            if (!slot || slot->cached_tokens.empty()) {
                oldest = i;
                break;
            }
            if (oldest == cuda_slots_.size() || victim_rank(*slot) < victim_rank(*cuda_slots_[oldest])) oldest = i;
        }
        target = oldest;
    }
    select_slot(target);
    auto& slot = active();
    const int prefix = best.prefix;
    if (best.from_archive) {
        auto incoming = std::move(*archived_slot_);
        archived_slot_.reset();
        const bool keep_active = secondary_cache_slot_enabled_ && cuda_slots_.size() == 1 &&
            slot.cached_tokens.size() >= kProtectedPrefixTokens &&
            archive_slot(ctx, slot, mtp_hidden != nullptr);
        if (!keep_active) cuda_kv_pool_.truncate(slot.pages, 0);
        forget_tokens();
        slot.last_used = ++slot_clock_;
        slot.checkpoints = std::move(incoming.checkpoints);
        slot.pages = std::move(incoming.pages);
        slot.mtp_kv_valid_len = incoming.mtp_kv_valid_len;
        truncate(prefix);
    } else {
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
    if (best.snapshot) {
        const bool host = best.snapshot->on_host();
        const uint8_t* data = host ? best.snapshot->host_ptr() : best.snapshot->data.get();
        const cudaMemcpyKind kind = host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
        bool copied_from_host = false;
        if (slot.ssm_bytes && !(best.append && prefix == best.common)) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(slot.gdn_data, data, slot.ssm_bytes, kind, ctx.stream()));
            copied_from_host |= host;
        }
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
    } else if (prefix == 0) {
        zero_cuda_gdn(ctx);
    }
    return {prefix, !slot.gdn.empty() || mtp_hidden != nullptr};
}

CudaLoadSettings CudaSessionManager::load_settings() const {
    size_t releasable = cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_;
    for (const auto& slot : cuda_slots_) if (slot) releasable += slot->storage.capacity();
    return {.requested_kv_bytes = requested_kv_budget_, .releasable_session_bytes = releasable,
            .commitment_tokens = kv_commitment_tokens_, .slots = num_slots(),
            .host_kv_budget_bytes = cuda_kv_pool_.host_budget_bytes(),
            .host_checkpoint_budget_bytes = host_checkpoint_budget_bytes_,
            .adaptive_host_budget = adaptive_host_budget_,
            .gdn_state_dtype = gdn_state_dtype_};
}

void CudaSessionManager::configure_placement(DType dtype, CudaPlacementCommitment budget) {
    cuda_kv_dtype_ = dtype;
    cuda_kv_pool_.set_kv_vram_budget_bytes(budget.kv_bytes);
    if (budget.host_kv_bytes) cuda_kv_pool_.set_kv_host_budget_bytes(*budget.host_kv_bytes);
    if (budget.host_checkpoint_bytes) host_checkpoint_budget_bytes_ = *budget.host_checkpoint_bytes;
    if (budget.host_pinned_bytes) host_pinned_budget_bytes_ = *budget.host_pinned_bytes;
    graph_reserve_bytes_ = budget.graph_bytes;
    may_evict_paused_cuda_slots_ = true;
}

void CudaSessionManager::start_sessions(DType dtype, size_t slab_count) {
    cuda_kv_dtype_ = dtype;
    elasticity_ = {};
    if (slab_count) expert_slabs_.resize(slab_count);
    cuda_slots_[0] = make_cuda_session();
}

void CudaSessionManager::clear_histories() {
    clear_archived_slot();
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        slot->cached_tokens.clear();
        slot->cached_images.clear();
        slot->checkpoints.clear();
        slot->mtp_kv_valid_len = 0;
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
