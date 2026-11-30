#include "vulkan_session.h"
#include "vulkan_weights.h"
#include "fusionrt/vulkan_dispatch.h"

#include <algorithm>
#include <iostream>
#include <utility>

namespace fusionrt {

RuntimeElasticityController::Memory VulkanSessionManager::memory_headroom(VkContext& ctx) {
    const auto budget = ctx.weight_heap_budget();
    if (!budget) return {};
    return {static_cast<size_t>(budget->first), static_cast<size_t>(budget->second)};
}

void VulkanSessionManager::allocate_dense(VkContext& ctx, const DenseGQAConfig& cfg, DType dtype, int source) {
    if (source >= 0) {
        auto shared = dense_kv_.at(source);
        shared.owns = false;
        dense_kv_.push_back(std::move(shared));
        return;
    }
    if (dense_kv_.empty()) initial_dtype_ = dtype;
    if (cfg.mla.latent_rank > 0) {
        dense_kv_.push_back({{}, {}, ctx.weight_arena().alloc_tensor(
            {cfg.max_seq_len, cfg.mla.latent_width()}, dtype, "vk_mla_cache")});
        return;
    }
    const std::vector<int64_t> shape{cfg.max_seq_len, cfg.num_key_value_heads, cfg.head_dim};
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

void VulkanSessionManager::snapshot_gdn_state(VkContext& ctx, size_t first, size_t end) const {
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

void VulkanSessionManager::reset_kv_and_state_vulkan(VkContext& ctx) {
    reset_state(ctx, dense_kv_);
    full_reset_pending_ = true;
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
    const bool quantizable = fresh_prompt && initial_dtype_ == DType::F16 && !dense_kv_.empty() &&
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
        if (!kv.owns) continue;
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
