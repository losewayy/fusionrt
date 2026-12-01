#include "cuda_session.h"
#include "cuda_weights.h"
#include "../core/moe_residency.h"
#include "../core/spec_cost.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <iostream>
#include <tuple>
#include <unordered_set>
#include <utility>
#ifdef _WIN32
#include <dxgi1_4.h>
#include <cstring>
#endif

namespace fusionrt {

namespace {

RuntimeElasticityController::Memory cuda_memory_headroom(const CudaContext& ctx) {
    RuntimeElasticityController::Memory memory;
    if (cudaMemGetInfo(&memory.free, &memory.budget) != cudaSuccess) return {};
#ifdef _WIN32
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, ctx.info().device_id) != cudaSuccess || !properties.luidDeviceNodeMask)
        return memory;
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(properties.luid));
    std::memcpy(&luid, properties.luid, sizeof(luid));
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return memory;
    IDXGIAdapter3* adapter = nullptr;
    const auto found = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(found)) return memory;
    DXGI_QUERY_VIDEO_MEMORY_INFO budget{};
    const auto queried = adapter->QueryVideoMemoryInfo(std::countr_zero(properties.luidDeviceNodeMask),
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &budget);
    adapter->Release();
    if (SUCCEEDED(queried) && budget.Budget) {
        memory.free = std::min(memory.free, static_cast<size_t>(budget.Budget - std::min(budget.Budget, budget.CurrentUsage)));
        memory.budget = std::min(memory.budget, static_cast<size_t>(budget.Budget));
    }
#else
    (void)ctx;
#endif
    return memory;
}

}  // namespace

void CudaSessionManager::set_kv_commitment_tokens(int tokens) {
    if (tokens < 0) throw std::invalid_argument("KV commitment must be nonnegative");
    kv_commitment_tokens_ = tokens;
}

void CudaSessionManager::set_num_slots(int n) {
    if (num_leases_) throw std::logic_error("Cannot resize slots while serving requests");
    if (n < 1) throw std::invalid_argument("Expected --slots >= 1");
    const auto count = static_cast<size_t>(n);
    if (active_slot_ >= count) {
        invalidate_graph_();
        active_slot_ = 0;
    }
    for (size_t i = count; i < cuda_slots_.size(); ++i) {
        if (cuda_slots_[i]) cuda_kv_pool_.truncate(cuda_slots_[i]->pages, 0);
    }
    cuda_slots_.resize(count);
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
            Tensor::from_shape({g.num_v_heads, g.head_k_dim, g.head_v_dim}, DType::F32, Backend::CUDA)});
        state_bytes += aligned(slot->gdn.back().convolution.nbytes()) + aligned(slot->gdn.back().recurrence.nbytes());
    }
    slot->storage.init(table_bytes + state_bytes);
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
    }
    return slot;
}

void CudaSessionManager::release_cuda_sessions() {
    invalidate_graph_();
    for (auto& slot : cuda_slots_) slot.reset();
    cuda_kv_pool_.release();
    if (expert_slab_bytes_) ++expert_residency_gen_;
    expert_slabs_.clear();
    expert_slab_bytes_ = 0;
    active_slot_ = 0;
    slot_clock_ = 0;
    num_leases_ = leased_pages_ = 0;
    prefix_prefill_ms_per_token_ = 0;
}

void CudaSessionManager::clear_cuda_history() {
    auto& slot = active();
    slot.cached_tokens.clear();
    slot.checkpoints.clear();
    slot.mtp_kv_valid_len = 0;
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

std::optional<size_t> CudaSessionManager::try_lease(int tokens, std::span<const int32_t> reusable_prompt) {
    const size_t pages = 1 + (tokens - 1) / kKvPageTokens;
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto bytes = cuda_kv_page_bytes();
    // Charge whole independent sequences, even if prefix pages happen to be shared.
    // Host spill can store idle prefixes; an active attention page table needs device pages.
    if (budget && bytes && pages + leased_pages_ > budget / bytes) return std::nullopt;
    const auto end = cuda_slots_.size();
    size_t target = end, append = end;
    for (size_t i = 0; i < end; ++i) {
        const auto& slot = cuda_slots_[i];
        if (slot && slot->leased_pages) continue;
        if (target == end || (cuda_slots_[target] && (!slot || slot->last_used < cuda_slots_[target]->last_used)))
            target = i;
        // Prefer in-place continuation on an idle slot; otherwise prepare_prefix
        // can still fork the best partial prefix (including from a leased slot).
        if (slot && slot->cached_fused && !slot->cached_tokens.empty() &&
            slot->cached_tokens.size() <= reusable_prompt.size() &&
            std::equal(slot->cached_tokens.begin(), slot->cached_tokens.end(), reusable_prompt.begin()) &&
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
        slot.checkpoints.clear();
        slot.mtp_kv_valid_len = 0;
    }
}

void CudaSessionManager::zero_cuda_gdn(CudaContext& ctx) {
    auto& slot = active();
    if (slot.ssm_bytes != 0) {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(slot.gdn_data, 0, slot.ssm_bytes, ctx.stream()));
    }
}

void CudaSessionManager::reset_kv_and_state(CudaContext& ctx) {
    clear_cuda_history();
    truncate(0);
    zero_cuda_gdn(ctx);
    ctx.synchronize();
}

void CudaSessionManager::adjust_elasticity(CudaContext& ctx) {
    if (!ctx.device_profile().elastic_vram) return;
    const auto& moe = weights_.moe_layers();
    if (std::none_of(moe.begin(), moe.end(), [](const auto& layer) { return layer.dynamic_cache != nullptr; })) return;
    const auto now = RuntimeElasticityController::Clock::now();
    if (!elasticity_.begin_sample(now)) return;
    const auto memory = cuda_memory_headroom(ctx);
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
        return a->last_used < b->last_used;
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
            victim.checkpoints.clear();
            victim.mtp_kv_valid_len = 0;
        }
    }
}

void CudaSessionManager::save_cuda_checkpoint(CudaContext& ctx, int tokens, const Tensor* logits,
                                              const Tensor& mtp_hidden) {
    auto& slot = active();
    if (slot.gdn.empty() && !mtp_hidden.data) return;
    const size_t logits_bytes = logits ? logits->nbytes() : 0;
    const size_t mtp_hidden_bytes = mtp_hidden.data ? mtp_hidden.nbytes() : 0;
    const size_t snapshot_bytes = slot.ssm_bytes + logits_bytes + mtp_hidden_bytes;
    const auto memory = cuda_memory_headroom(ctx);
    const auto budget = cuda_kv_pool_.vram_budget_bytes();
    const auto committed_growth = budget - std::min(budget, cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_);
    const size_t reserve = wddm_residency_reserve(memory.budget) + committed_growth;
    if (memory.free < reserve || snapshot_bytes > memory.free - reserve) return;
    constexpr size_t max_checkpoints = 6;
    auto& checkpoints = slot.checkpoints;
    std::erase_if(checkpoints, [=](const auto& entry) { return entry.tokens == tokens; });
    if (checkpoints.size() == max_checkpoints) {
        // A non-MTP continuation can still share the earlier verified NextN boundary.
        const auto oldest = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto& entry) {
            return entry.tokens != slot.mtp_kv_valid_len;
        });
        checkpoints.erase(oldest);
    }
    auto snapshot = std::make_shared<GdnSnapshot>();
    snapshot->logits_bytes = logits_bytes;
    snapshot->mtp_hidden_bytes = mtp_hidden_bytes;
    uint8_t* data = nullptr;
    const auto allocated = cudaMalloc(&data, snapshot_bytes);
    if (allocated == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return;
    }
    FUSIONRT_CUDA_CHECK(allocated);
    snapshot->data.reset(data);
    if (slot.ssm_bytes) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(data, slot.gdn_data, slot.ssm_bytes,
                                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    if (logits) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(data + slot.ssm_bytes, logits->ptr(), snapshot->logits_bytes,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (mtp_hidden.data) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(data + slot.ssm_bytes + snapshot->logits_bytes, mtp_hidden.ptr(),
                                            snapshot->mtp_hidden_bytes, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    checkpoints.push_back({tokens, std::move(snapshot)});
}

ModelMemory CudaSessionManager::cache_memory() const {
    ModelMemory result;
    result.kv_pages = cuda_kv_pool_.pages();
    result.kv_bytes = cuda_kv_pool_.bytes();
    result.kv_reserved_bytes = cuda_kv_pool_.reserved_bytes();
    result.host_kv_bytes = cuda_kv_pool_.host_bytes();
    result.host_kv_pages = cuda_kv_pool_.host_pages();
    std::unordered_set<const GdnSnapshot*> counted;
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        result.ssm_bytes += slot->ssm_bytes;
        result.persistent_bytes += slot->storage.capacity();
        for (const auto& checkpoint : slot->checkpoints) {
            if (!counted.insert(checkpoint.snapshot.get()).second) continue;
            result.ssm_bytes += slot->ssm_bytes;
            result.persistent_bytes += slot->ssm_bytes + checkpoint.snapshot->logits_bytes +
                                       checkpoint.snapshot->mtp_hidden_bytes;
        }
    }
    return result;
}

void CudaSessionManager::observe_prefix_prefill(int tokens, double ms) {
    const double per_token = ms / tokens;
    prefix_prefill_ms_per_token_ = prefix_prefill_ms_per_token_ > 0
        ? std::lerp(prefix_prefill_ms_per_token_, per_token, 0.125) : per_token;
}

CudaSessionManager::Prefix CudaSessionManager::prepare_prefix(CudaContext& ctx,
    const std::vector<int32_t>& prompt, bool use_fused, PrefixOutput output, const Tensor& logits,
    const Tensor* mtp_hidden, bool fixed_destination) {
    const bool state_only = output == PrefixOutput::state_only;
    const bool allow_cached_logits = output == PrefixOutput::cached_logits;
    const int length = static_cast<int>(prompt.size());
    const auto& hw = ctx.cost_hardware();
    const auto page_bytes = mtp_hidden ? cuda_kv_page_bytes() : 0;
    struct Match {
        size_t index = 0;
        int common = 0;
        int prefix = 0;
        bool append = false;
        uint64_t last_used = 0;
        std::shared_ptr<const GdnSnapshot> snapshot;
    } best;
    for (size_t i = 0; i < cuda_slots_.size(); ++i) {
        const auto& slot = cuda_slots_[i];
        if (!slot || slot->cached_fused != use_fused || slot->cached_tokens.empty()) continue;
        const int common = static_cast<int>(std::mismatch(prompt.begin(), prompt.end(), slot->cached_tokens.begin(),
                                                          slot->cached_tokens.end()).first - prompt.begin());
        // Live recurrent state is only usable when staying on the same slot.
        const bool append = common == static_cast<int>(slot->cached_tokens.size()) &&
                            (!fixed_destination || i == active_slot_);
        Match candidate{i, common, 0, append, slot->last_used, {}};
        if (mtp_hidden) {
            const int valid = std::min(common, slot->mtp_kv_valid_len);
            for (const auto& checkpoint : slot->checkpoints) {
                const auto& snapshot = *checkpoint.snapshot;
                if (checkpoint.tokens > valid || checkpoint.tokens <= candidate.prefix || !snapshot.mtp_hidden_bytes)
                    continue;
                const bool exact = checkpoint.tokens == length;
                if (exact && (!snapshot.logits_bytes || !allow_cached_logits)) continue;
                const auto spills = cuda_kv_pool_.spilled_pages(slot->pages, checkpoint.tokens);
                const bool live_append = append && checkpoint.tokens == common;
                const size_t state_bytes = live_append ? 0 : slot->ssm_bytes;
                const size_t cow_bytes = !append && !exact && cuda_slots_.size() > 1 &&
                    checkpoint.tokens % kKvPageTokens != 0 ? page_bytes : 0;
                const size_t logits_bytes = exact ? snapshot.logits_bytes : 0;
                const double restore_ms = prefix_copy_ms(static_cast<size_t>(spills) * page_bytes, spills,
                    hw.pcie_h2d_gbps, hw.pcie_latency_us) + prefix_copy_ms(
                    state_bytes + logits_bytes + snapshot.mtp_hidden_bytes + cow_bytes,
                    (state_bytes != 0) + (logits_bytes != 0) + 1 + (cow_bytes != 0),
                    hw.hbm_bw_gbps, ctx.device_profile().launch_floor_us);
                if (prefix_prefill_ms_per_token_ > 0
                        ? !prefix_restore_worthwhile(restore_ms, checkpoint.tokens * prefix_prefill_ms_per_token_)
                        : spills != 0)
                    continue;
                candidate.prefix = checkpoint.tokens;
                candidate.snapshot = checkpoint.snapshot;
            }
        } else if (slot->gdn.empty()) {
            candidate.prefix = std::min(common, length - !state_only);
        } else if (append && (common < length || state_only)) {
            candidate.prefix = common;
        } else {
            for (const auto& checkpoint : slot->checkpoints) {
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
    }

    size_t target = fixed_destination ? active_slot_ : best.index;
    if (!fixed_destination && !best.append && cuda_slots_.size() > 1) {
        size_t oldest = cuda_slots_.size();
        for (size_t i = 0; i < cuda_slots_.size(); ++i) {
            if (best.prefix > 0 && i == best.index) continue;
            const auto& slot = cuda_slots_[i];
            if (!slot || slot->cached_tokens.empty()) {
                oldest = i;
                break;
            }
            if (oldest == cuda_slots_.size() || slot->last_used < cuda_slots_[oldest]->last_used) oldest = i;
        }
        target = oldest;
    }
    select_slot(target);
    auto& slot = active();
    slot.cached_tokens.clear();
    slot.last_used = ++slot_clock_;
    const int prefix = best.prefix;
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
    if (best.snapshot) {
        const auto* data = best.snapshot->data.get();
        if (slot.ssm_bytes && !(best.append && prefix == best.common)) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(slot.gdn_data, data, slot.ssm_bytes,
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        if (prefix == length && !state_only) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.ptr(), data + slot.ssm_bytes,
                                                logits.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        if (mtp_hidden) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(mtp_hidden->ptr(), data + slot.ssm_bytes + best.snapshot->logits_bytes,
                                                mtp_hidden->nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
    } else if (prefix == 0) {
        zero_cuda_gdn(ctx);
    }
    return {prefix, !slot.gdn.empty() || mtp_hidden != nullptr};
}

CudaLoadSettings CudaSessionManager::load_settings() const {
    size_t releasable = cuda_kv_pool_.reserved_bytes() + expert_slab_bytes_;
    for (const auto& slot : cuda_slots_) if (slot) releasable += slot->storage.capacity();
    return {requested_kv_budget_, releasable, kv_commitment_tokens_, num_slots()};
}

void CudaSessionManager::configure_placement(DType dtype, size_t kv_budget) {
    cuda_kv_dtype_ = dtype;
    cuda_kv_pool_.set_kv_vram_budget_bytes(kv_budget);
    may_evict_paused_cuda_slots_ = true;
}

void CudaSessionManager::start_sessions(DType dtype, size_t slab_count) {
    cuda_kv_dtype_ = dtype;
    elasticity_ = {};
    if (slab_count) expert_slabs_.resize(slab_count);
    cuda_slots_[0] = make_cuda_session();
}

void CudaSessionManager::clear_histories() {
    for (const auto& slot : cuda_slots_) {
        if (!slot) continue;
        slot->cached_tokens.clear();
        slot->checkpoints.clear();
        slot->mtp_kv_valid_len = 0;
    }
    prefix_prefill_ms_per_token_ = 0;
}

void CudaSessionManager::download_recurrent(CudaContext& ctx, HostRecurrentState& snapshot) const {
    for (const auto& state : active().gdn) {
        snapshot.emplace_back(ctx.download(state.convolution), ctx.download(state.recurrence));
    }
}

void CudaSessionManager::upload_recurrent(CudaContext& ctx, const HostRecurrentState& snapshot) {
    for (size_t i = 0; i < snapshot.size(); ++i) {
        ctx.upload_into(snapshot[i].first, active().gdn[i].convolution);
        ctx.upload_into(snapshot[i].second, active().gdn[i].recurrence);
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
