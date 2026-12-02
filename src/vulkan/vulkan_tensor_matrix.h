#pragma once

#include "fusionrt/vulkan_backend.h"

namespace fusionrt::detail {

// GEMV_CONFIG in codec_common.glsl: 3 token bits, 6 dtype bits (zero is unset).
inline constexpr uint32_t gemv_subgroup_flag = 1u << 9;
inline constexpr uint32_t gemv_geglu_flag = 1u << 10;

inline constexpr uint32_t tensor_matmul_tile = 64;
inline constexpr uint32_t tensor_matmul_wide_m = 256;
inline constexpr uint32_t tensor_matmul_wide_n = 128;
inline constexpr uint32_t tensor_glu_m = 128;
inline constexpr uint32_t tensor_glu_n = 64;

#if defined(FUSIONRT_VULKAN_COOPMAT2) && defined(VK_NV_cooperative_matrix_decode_vector)
inline VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV tensor_decode_features() {
    VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV;
    features.cooperativeMatrixDecodeVector = VK_TRUE;
    return features;
}

inline VkPhysicalDeviceCooperativeMatrix2FeaturesNV tensor_matmul_features() {
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    features.cooperativeMatrixWorkgroupScope = VK_TRUE;
    features.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    features.cooperativeMatrixTensorAddressing = VK_TRUE;
    features.cooperativeMatrixBlockLoads = VK_TRUE;
    features.cooperativeMatrixConversions = VK_TRUE;
    features.cooperativeMatrixReductions = VK_TRUE;
    features.cooperativeMatrixPerElementOperations = VK_TRUE;
    return features;
}

#if defined(FUSIONRT_VULKAN_BFLOAT16) && defined(VK_KHR_shader_bfloat16)
inline VkPhysicalDeviceShaderBfloat16FeaturesKHR tensor_bfloat16_features() {
    VkPhysicalDeviceShaderBfloat16FeaturesKHR features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
    features.shaderBFloat16Type = VK_TRUE;
    features.shaderBFloat16CooperativeMatrix = VK_TRUE;
    return features;
}
#endif

inline bool supports_tensor_matmul(VkInstance instance, VkPhysicalDevice device, VkDeviceInfo& info,
                                  bool has_bfloat16_extension) {
    auto decode = tensor_decode_features();
    auto matrix = tensor_matmul_features();
    matrix.pNext = &decode;
#if defined(FUSIONRT_VULKAN_BFLOAT16) && defined(VK_KHR_shader_bfloat16)
    auto bfloat16 = tensor_bfloat16_features();
    if (has_bfloat16_extension) decode.pNext = &bfloat16;
#else
    (void)has_bfloat16_extension;
#endif
    VkPhysicalDeviceVulkan12Features core{};
    core.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    core.pNext = &matrix;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &core;
    vkGetPhysicalDeviceFeatures2(device, &features);
    if (!matrix.cooperativeMatrixWorkgroupScope || !matrix.cooperativeMatrixFlexibleDimensions ||
        !matrix.cooperativeMatrixTensorAddressing || !matrix.cooperativeMatrixBlockLoads ||
        !matrix.cooperativeMatrixConversions || !matrix.cooperativeMatrixReductions ||
        !matrix.cooperativeMatrixPerElementOperations || !decode.cooperativeMatrixDecodeVector ||
        !core.bufferDeviceAddress || !core.shaderFloat16 || !core.shaderInt8) return false;

    VkPhysicalDeviceCooperativeMatrix2PropertiesNV matrix_props{};
    matrix_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &matrix_props;
    vkGetPhysicalDeviceProperties2(device, &properties);
    if (matrix_props.cooperativeMatrixFlexibleDimensionsMaxDimension < 512 ||
        matrix_props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize < 128) return false;

    info.tensor_reserved_shared_bytes = matrix_props.cooperativeMatrixWorkgroupScopeReservedSharedMemory;

    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
    uint32_t count = 0;
    if (!query || query(device, &count, nullptr) != VK_SUCCESS || count == 0) return false;
    std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> shapes(count);
    for (auto& shape : shapes)
        shape.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV;
    if (query(device, &count, shapes.data()) != VK_SUCCESS) return false;
    bool narrow = false;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& shape = shapes[i];
        if (shape.scope != VK_SCOPE_WORKGROUP_KHR || shape.CType != shape.ResultType ||
            shape.saturatingAccumulation || 32 % shape.MGranularity != 0 ||
            32 % shape.NGranularity != 0 || 32 % shape.KGranularity != 0) continue;
#if defined(FUSIONRT_VULKAN_BFLOAT16) && defined(VK_KHR_shader_bfloat16)
        if (has_bfloat16_extension && bfloat16.shaderBFloat16Type && bfloat16.shaderBFloat16CooperativeMatrix &&
            shape.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && shape.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
            shape.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && shape.workgroupInvocations == 128) {
            info.has_bf16_tensor_matmul = true;
            // Match the BF16 GDN tiles and shared arrays, including the implementation reserve.
            constexpr uint32_t gdn_shared_bytes = 40160;
            info.has_tensor_gdn |= 16 % shape.NGranularity == 0 && 16 % shape.KGranularity == 0 && gdn_shared_bytes +
                uint64_t{matrix_props.cooperativeMatrixWorkgroupScopeReservedSharedMemory} <= info.shared_mem_bytes;
        }
#endif
        if (shape.AType != VK_COMPONENT_TYPE_FLOAT16_KHR || shape.BType != VK_COMPONENT_TYPE_FLOAT16_KHR) continue;
        if (shape.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
            narrow |= shape.workgroupInvocations == 128;
            info.has_wide_tensor_matmul |= shape.workgroupInvocations == 256;
        } else if (shape.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
            info.has_tensor_fp16_acc |= shape.workgroupInvocations == 128;
            info.has_wide_tensor_fp16_acc |= shape.workgroupInvocations == 256;
        }
    }
    return narrow;
}
#endif

inline bool tensor_matmul_format(DType type) {
    switch (type) {
        case DType::Q4_0: case DType::Q8_0: case DType::Q4_1:
        case DType::Q4_K: case DType::Q5_K: case DType::Q6_K: case DType::Q2_K:
            return true;
        default:
            return false;
    }
}

}  // namespace fusionrt::detail
