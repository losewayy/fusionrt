#include "vulkan_session.h"
#include "vulkan_weights.h"
#include "fusionrt/vulkan_dispatch.h"

#include <algorithm>
#include <iostream>
#include <string_view>
#include <utility>

namespace fusionrt {

VulkanSessionManager::~VulkanSessionManager() {
    if (budget_instance_) vkDestroyInstance(budget_instance_, nullptr);
}

RuntimeElasticityController::Memory VulkanSessionManager::memory_headroom(VkContext& ctx) {
    if (!budget_probe_initialized_) {
        budget_probe_initialized_ = true;
        // The context keeps its physical device private. An instance with the same
        // device ordering can query the process's live heap budget without a queue.
        const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "fusionrt",
                                    VK_MAKE_VERSION(0, 1, 0), nullptr, 0, VK_API_VERSION_1_3};
        const VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        if (vkCreateInstance(&info, nullptr, &budget_instance_) != VK_SUCCESS) return {};
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(budget_instance_, &count, nullptr) != VK_SUCCESS || ctx.info().device_index >= count)
            return {};
        std::vector<VkPhysicalDevice> devices(count);
        if (vkEnumeratePhysicalDevices(budget_instance_, &count, devices.data()) != VK_SUCCESS ||
            ctx.info().device_index >= count) return {};
        const auto device = devices[ctx.info().device_index];
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(device, &properties);
        if (properties.vendorID != ctx.info().vendor_id || properties.deviceID != ctx.info().device_id ||
            properties.deviceName != ctx.info().name) return {};
        if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS) return {};
        std::vector<VkExtensionProperties> extensions(count);
        if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data()) != VK_SUCCESS ||
            std::none_of(extensions.begin(), extensions.end(), [](const auto& ext) {
                return std::string_view(ext.extensionName) == VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
            })) return {};

        VkMemoryRequirements requirements{};
        if (!ctx.weight_arena().buffer()) return {};
        vkGetBufferMemoryRequirements(ctx.device(), ctx.weight_arena().buffer(), &requirements);
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(device, &memory);
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            const auto& type = memory.memoryTypes[i];
            if ((requirements.memoryTypeBits & (1u << i)) && (type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                budget_device_ = device;
                budget_heap_ = type.heapIndex;
                break;
            }
        }
    }
    if (!budget_device_) return {};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(budget_device_, &memory);
    const auto limit = budget.heapBudget[budget_heap_];
    return {static_cast<size_t>(limit - std::min(limit, budget.heapUsage[budget_heap_])), static_cast<size_t>(limit)};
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
    dense_kv_.push_back({arena.alloc_tensor(shape, dtype, "vk_kc"),
                         arena.alloc_tensor(shape, dtype, "vk_vc")});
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
    const auto dtype = dense_kv_.empty() ? DType::F32 : dense_kv_.front().key.dtype;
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
        for (auto& kv : views) kv.key.dtype = kv.value.dtype = next->kv_dtype;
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
