#include "vulkan_session.h"
#include "fusionrt/models.h"
#include "vulkan_weights.h"
#include "fusionrt/vulkan_dispatch.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <utility>

namespace fusionrt {

RuntimeElasticityController::Memory VulkanSessionManager::memory_headroom(VkContext& ctx) {
    const auto budget = ctx.weight_heap_budget();
    if (!budget) return {};
    return {static_cast<size_t>(budget->first), static_cast<size_t>(budget->second)};
}

VulkanCacheInfo VulkanSessionManager::cache_info() const {
    VulkanCacheInfo info;
    info.slots = static_cast<int>(slots_.size());
    auto& memory = info.memory;
    memory.kv_pages = static_cast<int>(refs_.size());
    for (const auto& kv : dense_kv_) {
        if (!kv.owns) continue;
        if (kv.latent.vk_buffer) {
            info.dtype = kv.latent.dtype;
            memory.kv_bytes += kv.latent.nbytes();
            memory.kv_reserved_bytes += kv.latent.nbytes();
        } else {
            info.dtype = kv.dtype;
            memory.kv_bytes += kv.key.nbytes() + kv.value.nbytes();
            // Elastic compression changes the views but keeps the original allocation.
            memory.kv_reserved_bytes += kv.key.shape[0] * kv.key.shape[1] *
                                        kv_row_nbytes(initial_dtype_, kv.key.shape[2]);
        }
    }
    for (const auto& state : gdn_states_)
        memory.ssm_bytes += state.conv.nbytes() + state.ssm.nbytes() +
                            state.conv_snapshot.nbytes() + state.ssm_snapshot.nbytes();
    for (const auto& slot : slots_) {
        for (const auto* saved : {&slot.gdn, &slot.prefix_gdn})
            for (const auto& state : *saved) memory.ssm_bytes += state.conv.nbytes() + state.ssm.nbytes();
    }
    return info;
}

void VulkanSessionManager::configure_slots(int count) {
    if (count < 0 || count > (INT32_MAX - 2) / 2) throw std::invalid_argument("Invalid Vulkan slot count");
    slots_.resize(static_cast<size_t>(count));
}

void VulkanSessionManager::allocate_page_table(VkContext& ctx, int context, const Tensor& extra_cache) {
    if (slots_.empty()) return;
    const auto pages = storage_tokens(context, 1) / page_tokens;
    page_table_ = ctx.weight_arena().alloc_tensor({pages}, DType::I32, "vk_kv_page_table");
    extra_cache_ = extra_cache;
    refs_.resize(static_cast<size_t>(pages));
    free_pages_.resize(refs_.size());
    std::iota(free_pages_.rbegin(), free_pages_.rend(), 0u);
}

void VulkanSessionManager::trim_slot(Slot& slot, size_t pages) {
    while (slot.pages.size() > pages) {
        const auto id = slot.pages.back();
        if (--refs_[id] == 0) free_pages_.push_back(id);
        slot.pages.pop_back();
    }
}

void VulkanSessionManager::copy_page(VkContext& ctx, uint32_t from, uint32_t to) const {
    VulkanDispatch::Batch batch{ctx};
    const auto copy = [&](const Tensor& tensor) {
        if (!tensor.vk_buffer) return;
        const auto bytes = tensor.nbytes() / refs_.size();
        VulkanDispatch::append_copy(batch, tensor, tensor, {{from * bytes, to * bytes, bytes}});
    };
    for (const auto& kv : dense_kv_) {
        if (!kv.owns) continue;
        copy(kv.key);
        copy(kv.value);
        copy(kv.latent);
    }
    copy(extra_cache_);
    if (!batch.ops.empty()) ctx.dispatch_batched(batch.ops, false);
}

void VulkanSessionManager::copy_slot_gdn(VkContext& ctx, std::span<const VulkanGdnCheckpoint> gdn, bool restore) const {
    VulkanDispatch::Batch batch{ctx};
    const auto copy = [&](const Tensor& live, const Tensor& saved) {
        VulkanDispatch::append_copy(batch, restore ? saved : live, restore ? live : saved, {{0, 0, live.nbytes()}});
    };
    for (size_t i = 0; i < gdn_states_.size(); ++i) {
        copy(gdn_states_[i].conv, gdn[i].conv);
        copy(gdn_states_[i].ssm, gdn[i].ssm);
    }
    if (!batch.ops.empty()) ctx.dispatch_batched(batch.ops, false);
}

int VulkanSessionManager::begin_slot(VkContext& ctx, std::span<const int32_t> prompt, bool reuse,
                                     VulkanPromptOutput* output, bool greedy) {
    if (!page_table_.vk_buffer) return 0;
    if (prompt.empty()) throw std::invalid_argument("Empty Vulkan prefix");
    size_t source = slots_.size(), matched = 0, shared = 0;
    bool retry = false;
    for (size_t i = 0; reuse && i < slots_.size(); ++i) {
        const auto& saved = slots_[i].tokens;
        const auto common = static_cast<size_t>(std::mismatch(saved.begin(), saved.end(), prompt.begin(), prompt.end()).first - saved.begin());
        // Replaying the final row as a single-token decode can change the
        // attention reduction and even the sampled continuation.
        const auto& prediction = slots_[i].output;
        const bool same_prompt = common == prompt.size() && static_cast<size_t>(prediction.tokens) == common;
        const bool exact = output && same_prompt &&
                           (greedy ? prediction.greedy_id >= 0 : !prediction.logits.empty());
        const auto checkpoint = static_cast<size_t>(slots_[i].prefix_tokens);
        auto usable = gdn_states_.empty() ? (exact ? common : std::min(common, prompt.size() - 1)) :
            common == saved.size() && common < prompt.size() ? common :
            checkpoint <= common && checkpoint < prompt.size() ? checkpoint : 0;
        const auto anchor = static_cast<size_t>(slots_[i].anchor_tokens);
        if (anchor <= common && anchor < prompt.size()) usable = std::max(usable, anchor);
        // Prefer the original slot on ties, including a retry with no reusable GDN rows.
        if (usable > shared || (usable == shared && (same_prompt != retry ? same_prompt :
                usable && slots_[i].recently_used > slots_[source].recently_used))) {
            source = i;
            retry = same_prompt;
            shared = usable;
            matched = common;
        }
    }
    size_t target = source;
    // A generated suffix after the same prompt does not require a new branch.
    const bool diverged = !retry && source < slots_.size() && matched < slots_[source].tokens.size();
    if (source == slots_.size() || (diverged && slots_.size() > 1)) {
        target = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == source) continue;
            if (target == slots_.size() || slots_[i].tokens.empty() ||
                (!slots_[target].tokens.empty() && slots_[i].recently_used < slots_[target].recently_used)) target = i;
        }
    }
    auto& next = slots_[target];
    const size_t retained = (shared + page_tokens - 1) / page_tokens;
    if (target == source) {
        trim_slot(next, retained);
    } else {
        trim_slot(next, 0);
        if (shared) {
            const auto& old = slots_[source].pages;
            next.pages.assign(old.begin(), old.begin() + retained);
            for (const auto id : next.pages) ++refs_[id];
        }
    }
    const bool exact_state = shared && shared == slots_[source].tokens.size();
    if (output && shared == prompt.size()) *output = std::move(next.output);
    active_ = target;
    const int anchor = shared && slots_[source].anchor_tokens <= shared ? slots_[source].anchor_tokens : 0;
    next.clear_history();
    next.anchor_tokens = anchor;
    table_dirty_ = true;
    if (shared) {
        const auto& previous = slots_[source];
        if (next.anchor_tokens == shared) restore_gdn_state(ctx, 0, gdn_states_.size());
        else copy_slot_gdn(ctx, exact_state ? previous.gdn : previous.prefix_gdn, true);
    }
    return static_cast<int>(shared);
}

void VulkanSessionManager::save_slot(VkContext& ctx, std::span<const int32_t> tokens,
                                     VulkanPromptOutput output, bool cancelled) {
    if (!page_table_.vk_buffer) return;
    auto& slot = slots_[active_];
    if (cancelled && !gdn_states_.empty()) {
        // Live recurrent state can include discarded decode steps. Promote the
        // prefill checkpoint without copying it back through the live buffers.
        tokens = tokens.first(slot.prefix_tokens);
        slot.gdn.swap(slot.prefix_gdn);
        slot.prefix_tokens = 0;
        if (static_cast<size_t>(slot.anchor_tokens) > tokens.size()) slot.anchor_tokens = 0;
        output = {};
    } else {
        copy_slot_gdn(ctx, slot.gdn, false);
    }
    trim_slot(slot, (tokens.size() + page_tokens - 1) / page_tokens);
    slot.tokens.assign(tokens.begin(), tokens.end());
    slot.output = std::move(output);
    slot.recently_used = ++access_clock_;
}

void VulkanSessionManager::checkpoint_slot(VkContext& ctx, int tokens) {
    if (!page_table_.vk_buffer || gdn_states_.empty()) return;
    auto& slot = slots_[active_];
    copy_slot_gdn(ctx, slot.prefix_gdn, false);
    slot.prefix_tokens = tokens;
}

void VulkanSessionManager::discard_slot_tokens() {
    if (slots_.empty()) return;
    slots_[active_].clear_history();
}

void VulkanSessionManager::prepare_pages(VkContext& ctx, int first, int end) {
    if (!page_table_.vk_buffer) return;
    auto& slot = slots_[active_];
    const size_t needed = (static_cast<size_t>(end) + page_tokens - 1) / page_tokens;
    const auto evict = [&] {
        size_t victim = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == active_ || slots_[i].pages.empty()) continue;
            if (victim == slots_.size() || slots_[i].recently_used < slots_[victim].recently_used) victim = i;
        }
        if (victim == slots_.size()) throw std::logic_error("Vulkan KV page pool exhausted by active slot");
        trim_slot(slots_[victim], 0);
        slots_[victim].clear_history();
    };
    while (slot.pages.size() < needed) {
        while (free_pages_.empty()) evict();
        const auto id = free_pages_.back();
        slot.pages.push_back(id);
        free_pages_.pop_back();
        refs_[id] = 1;
        table_dirty_ = true;
    }
    for (size_t logical = static_cast<size_t>(first) / page_tokens; logical < needed; ++logical) {
        const auto old = slot.pages[logical];
        while (refs_[old] > 1 && free_pages_.empty()) evict();
        if (refs_[old] <= 1) continue;
        const auto id = free_pages_.back();
        copy_page(ctx, old, id);
        free_pages_.pop_back();
        refs_[id] = 1;
        --refs_[old];
        slot.pages[logical] = id;
        table_dirty_ = true;
    }
    if (table_dirty_) {
        ctx.write_buffer(page_table_, std::as_bytes(std::span(slot.pages)));
        table_dirty_ = false;
    }
}

std::vector<VkBufferCopy> VulkanSessionManager::page_regions(int first, int rows, VkDeviceSize stride, bool into_pages) const {
    if (!page_table_.vk_buffer) {
        VkBufferCopy region{0, first * stride, rows * stride};
        if (!into_pages) std::swap(region.srcOffset, region.dstOffset);
        return {region};
    }
    std::vector<VkBufferCopy> regions;
    for (int i = 0; i < rows;) {
        const int token = first + i, within = token % page_tokens;
        const int count = std::min(rows - i, page_tokens - within);
        const auto id = slots_[active_].pages.at(token / page_tokens);
        VkBufferCopy region{i * stride, (static_cast<VkDeviceSize>(id) * page_tokens + within) * stride, count * stride};
        if (!into_pages) std::swap(region.srcOffset, region.dstOffset);
        regions.push_back(region);
        i += count;
    }
    return regions;
}

void VulkanSessionManager::allocate_dense(VkContext& ctx, const DenseGQAConfig& cfg, DType dtype, int source) {
    if (source >= 0) {
        auto shared = dense_kv_.at(source);
        shared.owns = false;
        dense_kv_.push_back(std::move(shared));
        return;
    }
    if (dense_kv_.empty()) initial_dtype_ = dtype;
    const auto tokens = storage_tokens(cfg.max_seq_len, static_cast<int>(slots_.size()));
    if (cfg.mla.latent_rank > 0) {
        dense_kv_.push_back({{}, {}, ctx.weight_arena().alloc_tensor(
            {tokens, cfg.mla.latent_width()}, dtype, "vk_mla_cache")});
        return;
    }
    const std::vector<int64_t> shape{tokens, cfg.num_key_value_heads, cfg.head_dim};
    auto& arena = ctx.weight_arena();
    dense_kv_.push_back({arena.alloc_tensor(shape, kv_key_dtype(dtype), "vk_kc"),
                         arena.alloc_tensor(shape, kv_value_dtype(dtype), "vk_vc"), {}, true, dtype});
}

void VulkanSessionManager::allocate_gdn(VkContext& ctx, const GatedDeltaNetConfig& cfg, int conv_dim) {
    auto& arena = ctx.weight_arena();
    const std::vector<int64_t> conv{conv_dim, std::max(1, cfg.conv_kernel_size - 1)};
    const std::vector<int64_t> ssm{cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim};
    gdn_states_.push_back({arena.alloc_tensor(conv, DType::F32, "vk_cs"),
                           arena.alloc_tensor(ssm, DType::F32, "vk_ss"),
                           arena.alloc_tensor(conv, DType::F32, "vk_cs_snapshot"),
                           arena.alloc_tensor(ssm, DType::F32, "vk_ss_snapshot")});
    for (auto& slot : slots_) {
        slot.gdn.push_back({arena.alloc_tensor(conv, DType::F32), arena.alloc_tensor(ssm, DType::F32)});
        slot.prefix_gdn.push_back({arena.alloc_tensor(conv, DType::F32), arena.alloc_tensor(ssm, DType::F32)});
    }
}

void VulkanSessionManager::copy_gdn_state(VkContext& ctx, size_t first, size_t end, bool restore) const {
    VulkanDispatch::Batch batch{ctx};
    const auto copy = [&](const Tensor& live, const Tensor& snapshot) {
        VulkanDispatch::append_copy(batch, restore ? snapshot : live, restore ? live : snapshot,
                                    {{0, 0, live.nbytes()}});
    };
    for (size_t index = first; index < end; ++index) {
        const auto& state = gdn_states_.at(index);
        copy(state.conv, state.conv_snapshot);
        copy(state.ssm, state.ssm_snapshot);
    }
    if (!batch.ops.empty()) ctx.dispatch_batched(batch.ops, false);
}

void VulkanSessionManager::checkpoint_anchor(VkContext& ctx, int tokens) {
    snapshot_gdn_state(ctx, 0, gdn_states_.size());
    slots_[active_].anchor_tokens = tokens;
}

void VulkanSessionManager::snapshot_gdn_state(VkContext& ctx, size_t first, size_t end) {
    // Non-speculative turns can borrow the rollback buffers for one shared
    // prefix. Any write (even a partial speculative snapshot) replaces it.
    for (auto& slot : slots_) slot.anchor_tokens = 0;
    copy_gdn_state(ctx, first, end, false);
}

void VulkanSessionManager::restore_gdn_state(VkContext& ctx, size_t first, size_t end) const {
    copy_gdn_state(ctx, first, end, true);
}

VkDeviceSize VulkanSessionManager::gdn_checkpoint_bytes(const VkContext& ctx, size_t layers, int prefixes) const {
    const auto align = ctx.info().min_storage_offset_align;
    VkDeviceSize bytes = 0;
    for (size_t i = 0; i < layers; ++i) {
        const auto& layer = gdn_states_[i];
        for (const auto* state : {&layer.conv, &layer.ssm}) {
            const auto size = VkDeviceSize{state->nbytes()} * prefixes;
            if (size > ctx.info().max_storage_buffer_range) return 0;
            bytes += detail::checked_align_up(std::max<VkDeviceSize>(size, 16), align);
        }
    }
    return bytes;
}

std::vector<VulkanGdnCheckpoint> VulkanSessionManager::allocate_gdn_checkpoints(VkContext& ctx, size_t layers,
                                                                               int prefixes) const {
    auto& arena = ctx.scratch_arena();
    std::vector<VulkanGdnCheckpoint> checkpoints;
    checkpoints.reserve(layers);
    for (size_t i = 0; i < layers; ++i) {
        const auto& state = gdn_states_[i];
        checkpoints.push_back({arena.alloc_tensor({prefixes, state.conv.numel()}, DType::F32),
                               arena.alloc_tensor({prefixes, state.ssm.numel()}, DType::F32)});
    }
    return checkpoints;
}

void VulkanSessionManager::restore_gdn_checkpoint(VkContext& ctx, std::span<const VulkanGdnCheckpoint> checkpoints,
                                                  int prefix) const {
    VulkanDispatch::Batch batch{ctx};
    const auto copy = [&](const Tensor& saved, const Tensor& live) {
        const auto bytes = live.nbytes();
        VulkanDispatch::append_copy(batch, saved, live, {{static_cast<VkDeviceSize>(prefix - 1) * bytes, 0, bytes}});
    };
    for (size_t i = 0; i < checkpoints.size(); ++i) {
        copy(checkpoints[i].conv, gdn_states_[i].conv);
        copy(checkpoints[i].ssm, gdn_states_[i].ssm);
    }
    ctx.dispatch_batched(batch.ops, false);
}

void VulkanSessionManager::clear_pages() {
    for (auto& slot : slots_) {
        trim_slot(slot, 0);
        slot.clear_history();
    }
    table_dirty_ = true;
}

void VulkanSessionManager::reset_kv_and_state_vulkan(VkContext& ctx) {
    clear_pages();
    reset_state(ctx, dense_kv_);
    full_reset_pending_ = true;
}

void VulkanSessionManager::reset_gdn_from(VkContext& ctx, size_t first) const {
    std::vector<Tensor> state;
    for (size_t i = first; i < gdn_states_.size(); ++i) {
        state.push_back(gdn_states_[i].conv);
        state.push_back(gdn_states_[i].ssm);
    }
    if (!state.empty()) ctx.zero_buffers(state);
}

void VulkanSessionManager::start_turn(VkContext& ctx, const VulkanModelWeights& weights, bool fresh_prompt, bool full_reset) {
    const bool reset = std::exchange(full_reset_pending_, false) || full_reset;
    const bool changed_kv = adjust_elasticity(ctx, weights, fresh_prompt, reset);
    if (full_reset && !changed_kv) reset_state(ctx, dense_kv_);
}

bool VulkanSessionManager::adjust_elasticity(VkContext& ctx, const VulkanModelWeights& weights,
                                            bool fresh_prompt, bool full_reset) {
    if (!ctx.device_profile().elastic_vram) return false;
    const bool dynamic = weights.has_dynamic_expert_cache();
    const auto dtype = dense_kv_.empty() ? DType::F32 : dense_kv_.front().dtype;
    const bool quantizable = (slots_.empty() || full_reset) && fresh_prompt && initial_dtype_ == DType::F16 && !dense_kv_.empty() &&
        std::all_of(dense_kv_.begin(), dense_kv_.end(), [dtype](const auto& kv) {
            return kv.key.vk_buffer && kv.key.shape[2] % 32 == 0 && kv.key.dtype == dtype && kv.value.dtype == dtype;
        });
    if (!dynamic && !quantizable) return false;
    const auto now = RuntimeElasticityController::Clock::now();
    if (!elasticity_.begin_sample(now)) return false;
    const auto memory = memory_headroom(ctx);
    const auto next = elasticity_.evaluate(memory, now, dtype, initial_dtype_, false, quantizable,
                                           dynamic, false, full_reset);
    if (!next) return false;

    const bool changed_kv = next->kv_dtype != dtype;
    if (changed_kv) {
        // Keep the F16 reservation in the weight arena so recovery can restore the original views.
        auto views = dense_kv_;
        for (auto& kv : views) {
            kv.dtype = next->kv_dtype;
            kv.key.dtype = kv_key_dtype(kv.dtype);
            kv.value.dtype = kv_value_dtype(kv.dtype);
        }
        // Paused slots refer to the old per-page stride and cannot survive a format change.
        clear_pages();
        reset_state(ctx, views);
        ctx.invalidate_replay();
        dense_kv_.swap(views);
    }
    const bool admission_changed = next->pause_admission != elasticity_.admission_paused();
    if (admission_changed) weights.set_expert_admission_paused(next->pause_admission);
    elasticity_.commit(*next, now);
    std::clog << "Elasticity: Vulkan free=" << memory.free << " reserve=" << elasticity_.reserve(memory.budget);
    if (changed_kv) std::clog << ", KV " << dtype_name(dtype) << " -> " << dtype_name(next->kv_dtype);
    if (admission_changed) std::clog << ", MoE admission " << (next->pause_admission ? "paused" : "resumed");
    std::clog << '\n';
    return changed_kv;
}

void VulkanSessionManager::reset_state(VkContext& ctx, std::span<const VulkanDenseKv> views) const {
    std::vector<Tensor> state;
    state.reserve(2 * (views.size() + gdn_states_.size()));
    for (const auto& kv : views) {
        if (page_table_.vk_buffer || !kv.owns) continue;
        if (kv.latent.vk_buffer) {
            state.push_back(kv.latent);
        } else {
            state.push_back(kv.key);
            state.push_back(kv.value);
        }
    }
    for (const auto& gdn : gdn_states_) {
        state.push_back(gdn.conv);
        state.push_back(gdn.ssm);
    }
    ctx.zero_buffers(state);
}

}  // namespace fusionrt
