#pragma once

#include "fusionrt/vulkan_backend.h"

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace fusionrt::vulkan_detail {

inline uint32_t select_memory_type(const VkPhysicalDeviceMemoryProperties& memory, const VkMemoryRequirements& req,
                                   VkMemoryPropertyFlags props, const VkArena::Preflight& preflight, bool shared_uma,
                                   VkMemoryPropertyFlags preferred = 0) {
    std::exception_ptr budget_error;
    for (bool prefer : {true, false}) {
        if (!preferred && prefer) continue;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            const auto flags = memory.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i)) || (flags & props) != props ||
                (preferred && ((flags & preferred) == preferred) != prefer)) continue;
            try {
                if (preflight) preflight(i, req.size);
                else if (req.size > memory.memoryHeaps[memory.memoryTypes[i].heapIndex].size) continue;
                return i;
            } catch (const std::runtime_error&) {
                budget_error = std::current_exception();
            }
        }
    }
    // On UMA the driver can mark the shared heap as host-visible only.
    if (shared_uma) {
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            const auto& type = memory.memoryTypes[i];
            if (!(req.memoryTypeBits & (1u << i)) || !(type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
                (type.propertyFlags & props) == props) continue;
            try {
                if (preflight) preflight(i, req.size);
                else if (req.size > memory.memoryHeaps[type.heapIndex].size) continue;
                return i;
            } catch (const std::runtime_error&) {
                budget_error = std::current_exception();
            }
        }
    }
    if (budget_error) std::rethrow_exception(budget_error);
    throw std::runtime_error("Failed to find suitable Vulkan memory type");
}

inline VkDeviceSize available_heap_bytes(const VkPhysicalDeviceMemoryProperties& memory,
                                         const VkPhysicalDeviceMemoryBudgetPropertiesEXT* budget,
                                         uint32_t memory_type, VkDeviceSize known_usage) {
    const auto heap = memory.memoryTypes[memory_type].heapIndex;
    if (budget && budget->heapBudget[heap])
        return budget->heapBudget[heap] - std::min(budget->heapBudget[heap], budget->heapUsage[heap]);
    const auto size = memory.memoryHeaps[heap].size;
    return size - std::min(size, known_usage);
}

}  // namespace fusionrt::vulkan_detail
