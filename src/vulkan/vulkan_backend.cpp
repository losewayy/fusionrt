#include "vulkan_memory.h"
#include "vulkan_shader.h"
#include "vulkan_sync.h"
#include "vulkan_tensor_matrix.h"
#include "fusionrt/vulkan_backend.h"
#include "fusionrt/cost_model.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fusionrt {

void check_vk(VkResult res, const char* expr, const char* file, int line) {
    if (res != VK_SUCCESS) {
        std::ostringstream oss;
        oss << "Vulkan error (" << static_cast<int>(res) << ") at "
            << file << ":" << line << " (" << expr << ")";
        throw std::runtime_error(oss.str());
    }
}

namespace {

VkBufferAllocation create_vk_buffer(VkDevice device, VkPhysicalDevice phys, VkDeviceSize size,
                                    VkBufferUsageFlags usage, VkMemoryPropertyFlags props, bool map_mem,
                                    const VkArena::Preflight& preflight = {}, bool shared_uma = false,
                                    VkMemoryPropertyFlags preferred = 0) {
    VkBufferAllocation out{};
    out.size = size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<VkDeviceSize>(size, 256);
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    FUSIONRT_VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &out.buffer));

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out.buffer, &req);

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    try {
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(phys, &memory);
        mai.memoryTypeIndex = vulkan_detail::select_memory_type(memory, req, props, preflight, shared_uma, preferred);
        const auto& memory_type = memory.memoryTypes[mai.memoryTypeIndex];
        out.heap_index = memory_type.heapIndex;
        out.allocation_size = req.size;
        FUSIONRT_VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &out.memory));
        FUSIONRT_VK_CHECK(vkBindBufferMemory(device, out.buffer, out.memory, 0));
        constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const bool map_uma = shared_uma && (memory_type.propertyFlags & coherent) == coherent;
        if (map_mem || map_uma) FUSIONRT_VK_CHECK(vkMapMemory(device, out.memory, 0, size, 0, &out.mapped));
    } catch (...) {
        vkDestroyBuffer(device, out.buffer, nullptr);
        if (out.memory) vkFreeMemory(device, out.memory, nullptr);
        throw;
    }
    return out;
}

std::vector<uint32_t> read_spv_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open SPIR-V shader: " + path);
    }
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (size <= 0 || (size % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V shader size: " + path);
    }
    std::vector<uint32_t> words(static_cast<size_t>(size / 4));
    if (!ifs.read(reinterpret_cast<char*>(words.data()), size)) {
        throw std::runtime_error("Failed to read SPIR-V shader: " + path);
    }
    return words;
}

std::string get_exe_dir() {
#ifdef _WIN32
    char buf[MAX_PATH]{};
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path().string();
    }
#endif
    return ".";
}

bool has_device_ext(VkPhysicalDevice phys, const char* ext_name) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, ext_name) == 0) return true;
    }
    return false;
}

VkDeviceInfo query_vk_device_info(VkInstance instance, VkPhysicalDevice phys, uint32_t idx) {
    VkDeviceInfo info;
    info.device_index = idx;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    props2.pNext = &sg_props;
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    sg_props.pNext = &driver;
    VkPhysicalDeviceSubgroupSizeControlProperties sg_control{};
    sg_control.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceIDProperties id{};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    driver.pNext = &id;
    id.pNext = &sg_control;
    VkPhysicalDeviceShaderIntegerDotProductProperties dot{};
    dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
    sg_control.pNext = &dot;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    const auto& p = props2.properties;
    info.name = p.deviceName;
    info.vendor_id = p.vendorID;
    info.device_id = p.deviceID;
    info.device_uuid = format_device_uuid(id.deviceUUID);
    info.api_version = p.apiVersion;
    info.subgroup_size = sg_props.subgroupSize;
    if (sg_control.minSubgroupSize) {
        info.min_subgroup_size = sg_control.minSubgroupSize;
        info.max_subgroup_size = sg_control.maxSubgroupSize;
    }
    if (p.apiVersion >= VK_API_VERSION_1_3) {
        VkPhysicalDeviceVulkan13Features features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceFeatures2 available{};
        available.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        available.pNext = &features;
        vkGetPhysicalDeviceFeatures2(phys, &available);
        info.can_require_subgroup32 = features.subgroupSizeControl && features.computeFullSubgroups &&
            (sg_control.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            info.min_subgroup_size <= 32 && info.max_subgroup_size >= 32;
    }
    info.has_subgroup_arithmetic = (sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                   (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
#ifdef FUSIONRT_VULKAN_PACKED_DOT
    info.has_packed_dot = dot.integerDotProduct4x8BitPackedSignedAccelerated;
#endif
    info.shared_mem_bytes = p.limits.maxComputeSharedMemorySize;
    info.min_storage_offset_align = std::max<uint64_t>(256, p.limits.minStorageBufferOffsetAlignment);
    info.max_storage_buffer_range = p.limits.maxStorageBufferRange;
    info.max_compute_groups_x = p.limits.maxComputeWorkGroupCount[0];
    info.max_compute_groups_y = p.limits.maxComputeWorkGroupCount[1];
    info.timestamp_period_ns = p.limits.timestampPeriod;

    switch (p.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: info.device_type = "discrete"; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: info.device_type = "integrated"; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: info.device_type = "cpu"; break;
        default: info.device_type = "other"; break;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
        if (mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            info.device_local_vram_bytes += mem_props.memoryHeaps[h].size;
        }
    }

    VkPhysicalDevice16BitStorageFeatures storage16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceVulkan12Features core12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &storage16};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &core12};
    vkGetPhysicalDeviceFeatures2(phys, &features);
    info.has_shader_float16 = core12.shaderFloat16;
    info.has_shader_int8 = core12.shaderInt8;
    info.has_fp16_int8 = info.has_shader_float16 && info.has_shader_int8;
    info.has_16bit_storage = storage16.storageBuffer16BitAccess;
    info.has_8bit_storage = core12.storageBuffer8BitAccess;
    const auto coopmat_disabled = std::getenv("FUSIONRT_VK_DISABLE_COOPMAT");
    info.has_coop_matrix = !(coopmat_disabled && std::string_view(coopmat_disabled) == "1") &&
        has_device_ext(phys, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    // This Radeon 610M driver advertises CoopMat but crashes during pipeline creation.
    const bool broken_coop = driver.driverID == VK_DRIVER_ID_AMD_PROPRIETARY && p.deviceID == 0x164e;
    if (broken_coop) info.has_coop_matrix = false;
    if (info.has_coop_matrix) {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
        VkPhysicalDeviceFeatures2 query_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &cm_features};
        VkPhysicalDeviceProperties2 query_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &properties};
        vkGetPhysicalDeviceFeatures2(phys, &query_features);
        vkGetPhysicalDeviceProperties2(phys, &query_properties);
        info.has_coop_matrix = cm_features.cooperativeMatrix && core12.vulkanMemoryModel && (properties.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT);
    }
    if (info.has_coop_matrix) {
        auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (fn) {
            uint32_t cm_count = 0;
            fn(phys, &cm_count, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_count);
            for (auto& c : cm_props) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            fn(phys, &cm_count, cm_props.data());
            for (const auto& c : cm_props) {
                if (c.MSize == 16 && c.NSize == 16 && c.KSize == 32 && c.scope == VK_SCOPE_SUBGROUP_KHR &&
                    c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    c.CType == VK_COMPONENT_TYPE_SINT32_KHR && c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    c.saturatingAccumulation == VK_FALSE) info.coop_mat.int8_in_int32_acc = true;
                if (c.MSize == 16 && c.NSize == 16 && c.KSize == 16 &&
                    c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    c.scope == VK_SCOPE_SUBGROUP_KHR) {
                    if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                        info.coop_mat.fp16_in_fp32_acc = true;
                        info.coop_mat.supported = true;
                        info.coop_mat.m = 16;
                        info.coop_mat.n = 16;
                        info.coop_mat.k = 16;
                    }
                    if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                        info.coop_mat.fp16_in_fp16_acc = true;
                    }
                }
            }
        }
    }
#if defined(FUSIONRT_VULKAN_COOPMAT2) && defined(VK_NV_cooperative_matrix_decode_vector)
#if defined(FUSIONRT_VULKAN_BFLOAT16) && defined(VK_KHR_shader_bfloat16)
    const bool has_bfloat16_extension = has_device_ext(phys, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
#else
    const bool has_bfloat16_extension = false;
#endif
    const auto nv_coopmat_disabled = std::getenv("FUSIONRT_VK_DISABLE_NV_COOPMAT");
    info.has_tensor_matmul = !(nv_coopmat_disabled && std::string_view(nv_coopmat_disabled) == "1") &&
        info.coop_mat.supported && info.can_require_subgroup32 &&
        info.has_fp16_int8 && info.has_16bit_storage && info.has_8bit_storage &&
        has_device_ext(phys, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME) &&
        has_device_ext(phys, VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME) &&
        detail::supports_tensor_matmul(instance, phys, info, has_bfloat16_extension);
    info.has_bf16_tensor_matmul &= info.has_tensor_matmul;
    constexpr VkSubgroupFeatureFlags gdn_subgroup_ops = VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    info.has_tensor_gdn &= info.has_bf16_tensor_matmul && info.has_subgroup_arithmetic &&
        (sg_props.supportedOperations & gdn_subgroup_ops) == gdn_subgroup_ops;
    if (info.has_tensor_matmul && has_device_ext(phys, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm{};
        sm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &sm;
        vkGetPhysicalDeviceProperties2(phys, &properties);
        info.tensor_matmul_sms = sm.shaderSMCount;
    }
#endif
    return info;
}

}  // namespace

VkArena::~VkArena() { release(device_); }

void VkArena::init(VkDevice device, VkPhysicalDevice phys, VkDeviceSize capacity_bytes,
                   VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_props, VkDeviceSize align,
                   const Preflight& preflight, VkMemoryPropertyFlags preferred) {
    if (!std::has_single_bit(align)) throw std::invalid_argument("Invalid Vulkan arena alignment");
    release(device_);
    align_ = std::max<VkDeviceSize>(align, 256);
    bool map_mem = (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool shared_uma = owner_ && owner_->info().device_type == "integrated" &&
                            mem_props == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (shared_uma) preferred |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    alloc_ = create_vk_buffer(device, phys, capacity_bytes, usage, mem_props, map_mem, preflight, shared_uma, preferred);
    device_ = device;
    offset_ = 0;
}

void VkArena::release(VkDevice) {
    const auto device = device_;
    if (owner_ && alloc_.buffer) owner_->invalidate_replay();
    if (alloc_.mapped && device != VK_NULL_HANDLE) {
        vkUnmapMemory(device, alloc_.memory);
        alloc_.mapped = nullptr;
    }
    if (alloc_.buffer != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, alloc_.buffer, nullptr);
        alloc_.buffer = VK_NULL_HANDLE;
    }
    if (alloc_.memory != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
        vkFreeMemory(device, alloc_.memory, nullptr);
        alloc_.memory = VK_NULL_HANDLE;
    }
    alloc_ = {};
    device_ = VK_NULL_HANDLE;
    reset();
}

VkDeviceSize VkArena::alloc(VkDeviceSize bytes) {
    const auto aligned = detail::checked_align_up(offset_, align_);
    if (aligned > alloc_.size || bytes > alloc_.size - aligned) {
        std::ostringstream oss;
        oss << "VkArena OOM: requested " << bytes << " at " << aligned << " exceeds " << alloc_.size;
        throw std::runtime_error(oss.str());
    }
    offset_ = aligned + bytes;
    return aligned;
}

Tensor VkArena::alloc_tensor(const std::vector<int64_t>& shape, DType dt, const std::string& name) {
    Tensor t = Tensor::from_shape(shape, dt, Backend::Vulkan);
    t.name = name;
    t.vk_buffer = reinterpret_cast<uint64_t>(alloc_.buffer);
    t.vk_offset = alloc(std::max<VkDeviceSize>(detail::checked_align_up<VkDeviceSize>(t.nbytes(), 4), 16));
    return t;
}

std::string VkContext::find_shader_path(const std::string& shader_name) {
    namespace fs = std::filesystem;
    std::string fname = shader_name;
    if (fname.size() < 4 || fname.substr(fname.size() - 4) != ".spv") {
        fname += ".spv";
    }
    std::vector<fs::path> candidates;
    if (const char* env_dir = std::getenv("FUSIONRT_SHADER_DIR")) {
        candidates.push_back(fs::path(env_dir) / fname);
    }
    fs::path exe_dir = get_exe_dir();
    candidates.push_back(exe_dir / "shaders" / fname);
    candidates.push_back(exe_dir / ".." / "shaders" / fname);
    candidates.push_back(fs::current_path() / "shaders" / fname);
    candidates.push_back(fs::current_path() / "build" / "shaders" / fname);

    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) return p.string();
    }
    throw std::runtime_error("Cannot locate compiled SPIR-V shader: " + fname);
}

static VkResult create_instance(VkInstance* instance) {
    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "fusionrt",
                                VK_MAKE_VERSION(0, 1, 0), nullptr, 0, VK_API_VERSION_1_3};
    const VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    return vkCreateInstance(&info, nullptr, instance);
}

std::vector<VkDeviceInfo> VkContext::enumerate_devices() {
    std::vector<VkDeviceInfo> result;
    VkInstance inst = VK_NULL_HANDLE;
    if (create_instance(&inst) != VK_SUCCESS) return result;

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, nullptr);
    std::vector<VkPhysicalDevice> phys(count);
    if (count > 0) {
        vkEnumeratePhysicalDevices(inst, &count, phys.data());
    }
    for (uint32_t i = 0; i < count; ++i) {
        result.push_back(query_vk_device_info(inst, phys[i], i));
    }
    vkDestroyInstance(inst, nullptr);
    return result;
}

void VkContext::create_instance_and_device(uint32_t device_index) {
    FUSIONRT_VK_CHECK(create_instance(&instance_));

    uint32_t count = 0;
    FUSIONRT_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, nullptr));
    if (device_index >= count) {
        throw std::runtime_error("Invalid Vulkan device_index");
    }
    std::vector<VkPhysicalDevice> devs(count);
    FUSIONRT_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, devs.data()));
    phys_ = devs[device_index];
    info_ = query_vk_device_info(instance_, phys_, device_index);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qf_count, qfs.data());
    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            queue_family_ = i;
            found_qf = true;
            if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;  // prefer async compute if available
        }
    }
    if (!found_qf) throw std::runtime_error("No Vulkan compute queue family found");
    timestamp_bits_ = qfs[queue_family_].timestampValidBits;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    std::vector<const char*> exts;
    if (info_.has_coop_matrix) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (info_.api_version >= VK_API_VERSION_1_3) {
        VkPhysicalDeviceFeatures2 available{};
        available.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        available.pNext = &feat13;
        vkGetPhysicalDeviceFeatures2(phys_, &available);
        int_dot_ = feat13.shaderIntegerDotProduct == VK_TRUE;
    }
    feat13 = {};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.shaderIntegerDotProduct = int_dot_;
    feat13.subgroupSizeControl = info_.can_require_subgroup32;
    feat13.computeFullSubgroups = info_.can_require_subgroup32;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext = &feat13;
    VkPhysicalDeviceVulkan12Features available12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 query12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &available12};
    vkGetPhysicalDeviceFeatures2(phys_, &query12);
    feat12.shaderFloat16 = info_.has_shader_float16;
    feat12.shaderInt8 = info_.has_shader_int8;
    feat12.storageBuffer8BitAccess = info_.has_8bit_storage ? VK_TRUE : VK_FALSE;
    feat12.uniformAndStorageBuffer8BitAccess = available12.uniformAndStorageBuffer8BitAccess;
    feat12.vulkanMemoryModel = available12.vulkanMemoryModel;
    feat12.vulkanMemoryModelDeviceScope = available12.vulkanMemoryModelDeviceScope;

    VkPhysicalDevice16BitStorageFeatures feat16{};
    feat16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    feat16.storageBuffer16BitAccess = info_.has_16bit_storage ? VK_TRUE : VK_FALSE;
    feat13.pNext = &feat16;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_cm{};
    feat_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    feat_cm.cooperativeMatrix = info_.has_coop_matrix ? VK_TRUE : VK_FALSE;
    if (info_.has_coop_matrix) {
        feat16.pNext = &feat_cm;
    }
#if defined(FUSIONRT_VULKAN_COOPMAT2) && defined(VK_NV_cooperative_matrix_decode_vector)
    auto feat_cm2 = detail::tensor_matmul_features();
    auto feat_decode = detail::tensor_decode_features();
#if defined(FUSIONRT_VULKAN_BFLOAT16) && defined(VK_KHR_shader_bfloat16)
    auto feat_bfloat16 = detail::tensor_bfloat16_features();
    if (info_.has_bf16_tensor_matmul) {
        exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        feat_decode.pNext = &feat_bfloat16;
    }
#endif
    if (info_.has_tensor_matmul) {
        exts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
        exts.push_back(VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME);
        feat_cm.pNext = &feat_cm2;
        feat_cm2.pNext = &feat_decode;
        feat12.bufferDeviceAddress = VK_TRUE;
    }
#endif

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();
    FUSIONRT_VK_CHECK(vkCreateDevice(phys_, &dci, nullptr, &device_));

    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
}

struct VkContext::BatchCache {
    struct Pool {
        VkDescriptorPool handle = VK_NULL_HANDLE;
        uint32_t sets = 0, bindings = 0;
    };
    struct Access {
        VkBuffer buffer;
        VkDeviceSize begin, end;
        bool writes;
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::vector<Pool> pools;
    size_t pool_index = 0;
    std::unordered_map<std::string, VkDescriptorSet> sets;
    std::vector<Access> previous, current;
    std::vector<VkBufferCopy> copies;
    std::vector<VkDescriptorBufferInfo> buffers;
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::pair<const VkPipelineEntry*, VkDescriptorSet>> bindings;
    std::string recorded, key, recorded_bindings, binding_key, descriptor_key;
    std::vector<uint8_t> barriers;
    std::vector<uint64_t> timestamps;
    uint32_t query_capacity = 2;
    size_t recorded_barriers = 0;
    bool has_external_buffers = false;
};

VkContext::VkContext(uint32_t device_index, size_t weight_arena_mb, size_t scratch_arena_mb) {
    constexpr VkDeviceSize mib = 1024 * 1024;
    if (weight_arena_mb > std::numeric_limits<VkDeviceSize>::max() / mib ||
        scratch_arena_mb > std::numeric_limits<VkDeviceSize>::max() / mib)
        throw std::invalid_argument("Vulkan arena size overflows");
    try {
        create_instance_and_device(device_index);
        if (const auto* force = std::getenv("FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL")) {
            force_q4k_int8_prefill_ = std::strcmp(force, "1") == 0;
            if (force_q4k_int8_prefill_ && (!supports_int8_coopmat() || !info_.has_subgroup_arithmetic))
                throw std::runtime_error("Q4_K INT8 Vulkan prefill requires KHR 16x16x32 INT8/INT32 cooperative matrix and subgroup-32 arithmetic");
        }

        const VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                           VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family_};
        FUSIONRT_VK_CHECK(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_));

        const VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                         VK_QUERY_TYPE_TIMESTAMP, 2, 0};
        FUSIONRT_VK_CHECK(vkCreateQueryPool(device_, &qpci, nullptr, &query_pool_));

        const VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        FUSIONRT_VK_CHECK(vkCreateFence(device_, &fci, nullptr, &fence_));

        VkBufferUsageFlags buf_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        weight_arena_.owner_ = scratch_arena_.owner_ = this;
        VkArena::Preflight preflight;
        if (info_.device_type == "integrated") {
            preflight = [this](uint32_t type, VkDeviceSize required) {
                if (required > available_device_bytes(type))
                    throw std::runtime_error("Vulkan arena exceeds the integrated device heap budget");
            };
        }
        if (weight_arena_mb)
            weight_arena_.init(device_, phys_, weight_arena_mb * mib,
                               buf_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, info_.min_storage_offset_align, preflight);
        if (scratch_arena_mb)
            scratch_arena_.init(device_, phys_, scratch_arena_mb * mib,
                                buf_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, info_.min_storage_offset_align, preflight);
        staging_arena_.init(device_, phys_, 8ULL * 1024ULL * 1024ULL,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            info_.min_storage_offset_align, {}, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    } catch (...) {
        release();
        throw;
    }
}

void VkContext::set_kv_dtype(std::optional<DType> dtype) {
    if (dtype && (!is_kv_dtype(*dtype) || *dtype == DType::TQ3 || *dtype == DType::NVFP4))
        throw std::invalid_argument("Vulkan KV cache supports F32, F16, BF16, F8_E4M3, Q8_0, K8V4 and K4V4");
    kv_dtype_ = dtype;
}

void VkContext::set_prefill_batch(int rows) {
    if (rows < 1 || rows > 8192) throw std::invalid_argument("--ubatch must be between 1 and 8192");
    prefill_batch_ = rows;
}

std::optional<std::pair<VkDeviceSize, VkDeviceSize>> VkContext::weight_heap_budget() const {
    if (!weight_arena_.alloc_.memory || !has_device_ext(phys_, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        return std::nullopt;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys_, &memory);
    const auto heap = weight_arena_.alloc_.heap_index;
    const auto limit = budget.heapBudget[heap];
    if (!limit) return std::nullopt;
    return std::pair{limit - std::min(limit, budget.heapUsage[heap]), limit};
}

VkDeviceSize VkContext::available_device_bytes(uint32_t memory_type) const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (has_device_ext(phys_, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys_, &memory);
    const auto heap = memory.memoryProperties.memoryTypes[memory_type].heapIndex;
    const auto reserved = [heap](const VkBufferAllocation& a) {
        return a.heap_index == heap ? a.allocation_size : VkDeviceSize{0};
    };
    const auto known_usage = reserved(weight_arena_.alloc_) + reserved(scratch_arena_.alloc_) +
                             reserved(staging_arena_.alloc_) + reserved(l2_flush_buf_);
    auto limit = memory.memoryProperties.memoryHeaps[heap].size;
    if (profile_.vram_total_mb > 0) {
        const double profile_bytes = profile_.vram_total_mb * (1024 * 1024);
        // Only treat vram_total_mb as an explicit synthetic cap when it is
        // clearly below the physical heap; normal saved profiles rely on live
        // VK_EXT_memory_budget headroom.
        if (profile_bytes < static_cast<double>(limit) * 0.90)
            limit = static_cast<VkDeviceSize>(profile_bytes);
    }
    if (budget.heapBudget[heap]) limit = std::min(limit, budget.heapBudget[heap]);
    return wddm_model_available(limit, std::max(known_usage, budget.heapUsage[heap]), 0);
}

void VkContext::reserve_model_memory(VkDeviceSize weight_bytes, VkDeviceSize context_bytes) {
    if (context_bytes > std::numeric_limits<VkDeviceSize>::max() - weight_bytes)
        throw std::overflow_error("Vulkan model allocation size overflow");
    const auto bytes = weight_bytes + context_bytes;
    const auto alignment = std::max<VkDeviceSize>(info_.min_storage_offset_align, 256);
    const auto used = detail::checked_align_up(weight_arena_.used(), alignment);
    const auto unused = weight_arena_.capacity() - std::min(used, weight_arena_.capacity());
    if (bytes <= unused) return;
    const auto failure = [&](VkDeviceSize available) {
        return std::runtime_error("Vulkan model needs " + std::to_string(weight_bytes) +
            " weight/workspace bytes and " + std::to_string(context_bytes) +
            " KV/state bytes (" + std::to_string(bytes) + " total), but only " +
            std::to_string(available) + " device bytes are available");
    };
    if (used) throw failure(unused);
    VkDeviceSize available = 0;
    try {
        constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        weight_arena_.init(device_, phys_, bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, alignment,
                           [&](uint32_t type, VkDeviceSize required) {
                               const auto candidate = available_device_bytes(type);
                               available = std::max(available, candidate);
                               if (required > candidate) throw failure(candidate);
        });
    } catch (const std::runtime_error& e) {
        if (available >= bytes) throw std::runtime_error(std::string(failure(available).what()) + ". " + e.what());
        throw failure(available);
    }
}

bool VkContext::try_reserve_scratch_memory(VkDeviceSize bytes) {
    const auto alignment = std::max<VkDeviceSize>(info_.min_storage_offset_align, 256);
    const auto used = detail::checked_align_up(scratch_arena_.used(), alignment);
    if (bytes <= scratch_arena_.capacity() - std::min(used, scratch_arena_.capacity())) return true;
    if (used) return false;
    constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    try {
        scratch_arena_.init(device_, phys_, bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, alignment,
                            [&](uint32_t type, VkDeviceSize required) {
            if (required > available_device_bytes(type)) throw std::runtime_error("Vulkan scratch exceeds the device budget");
        });
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

static void destroy_pipeline(VkDevice device, const VkPipelineEntry& entry) noexcept {
    if (entry.pipeline) vkDestroyPipeline(device, entry.pipeline, nullptr);
    if (entry.pipe_layout) vkDestroyPipelineLayout(device, entry.pipe_layout, nullptr);
    if (entry.desc_layout) vkDestroyDescriptorSetLayout(device, entry.desc_layout, nullptr);
    if (entry.shader) vkDestroyShaderModule(device, entry.shader, nullptr);
}

VkContext::~VkContext() { release(); }

void VkContext::release() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (cmd_pool_) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        if (batch_) {
            for (const auto& pool : batch_->pools) vkDestroyDescriptorPool(device_, pool.handle, nullptr);
            batch_.reset();
        }
        for (const auto& [name, entry] : pipelines_) destroy_pipeline(device_, entry);
        if (l2_flush_buf_.buffer) vkDestroyBuffer(device_, l2_flush_buf_.buffer, nullptr);
        if (l2_flush_buf_.memory) vkFreeMemory(device_, l2_flush_buf_.memory, nullptr);
        decode_args_.release(device_);
        staging_arena_.release(device_);
        scratch_arena_.release(device_);
        weight_arena_.release(device_);
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (query_pool_) vkDestroyQueryPool(device_, query_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

static VkCommandBuffer allocate_primary(VkDevice device, VkCommandPool pool) {
    const VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                           pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    FUSIONRT_VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));
    return cmd;
}

void VkContext::submit_once(const std::function<void(VkCommandBuffer)>& record) {
    readback_command_.reset();
    VkCommandBuffer cmd = allocate_primary(device_, cmd_pool_);
    try {
        const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        FUSIONRT_VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
        record(cmd);
        FUSIONRT_VK_CHECK(vkEndCommandBuffer(cmd));
        submit_recorded(cmd);
    } catch (...) {
        vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
        throw;
    }
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
}

void VkContext::submit_recorded(VkCommandBuffer cmd) {
    const VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    FUSIONRT_VK_CHECK(vkResetFences(device_, 1, &fence_));
    FUSIONRT_VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
    const auto result = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
        vkQueueWaitIdle(queue_);
        FUSIONRT_VK_CHECK(result);
    }
}

void VkContext::synchronize() {
    FUSIONRT_VK_CHECK(vkQueueWaitIdle(queue_));
}

void VkContext::set_replay_enabled(bool enabled) {
    if (replay_enabled_ != enabled) {
        readback_command_.reset();
        if (batch_) batch_->recorded.clear();
    }
    replay_enabled_ = enabled;
}

void VkContext::invalidate_replay() {
    readback_command_.reset();
    if (!batch_) return;
    batch_->recorded.clear();
    batch_->recorded_bindings.clear();
    batch_->sets.clear();
    batch_->pool_index = 0;
    batch_->has_external_buffers = false;
    for (auto& pool : batch_->pools) {
        FUSIONRT_VK_CHECK(vkResetDescriptorPool(device_, pool.handle, 0));
        pool.sets = pool.bindings = 0;
    }
}

void VkContext::reset_arenas() {
    invalidate_replay();
    weight_arena_.reset();
    scratch_arena_.reset();
}

static void append_key(std::string& key, const auto& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

void VkContext::record_batch(const std::vector<VkBatchDispatch>& dispatches, uint32_t query_count) {
    auto& c = *batch_;
    c.recorded.clear();
    const bool plan_changed = c.binding_key != c.recorded_bindings;
    if (plan_changed) {
        c.recorded_bindings.clear();
        c.barriers.resize(dispatches.size());
    }
    if (!c.cmd) c.cmd = allocate_primary(device_, cmd_pool_);
    else FUSIONRT_VK_CHECK(vkResetCommandBuffer(c.cmd, 0));
    const VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
    FUSIONRT_VK_CHECK(vkBeginCommandBuffer(c.cmd, &begin));
    if (query_count) {
        vkCmdResetQueryPool(c.cmd, query_pool_, 0, query_count);
        vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    }
    c.previous.clear();
    c.recorded_barriers = 0;
    bool readback = false;
    const auto barrier = [&] {
        memory_barrier(c.cmd, compute_and_transfer, compute_and_transfer, device_writes, device_accesses);
        ++c.recorded_barriers;
        c.previous.clear();
    };
    for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& d = dispatches[i];
        if (plan_changed) {
            const auto access = [&](size_t binding, VkDeviceSize offset, VkDeviceSize size, bool writes) {
                const auto& t = d.buffers[binding];
                const auto start = t.vk_offset + offset;
                c.current.push_back({reinterpret_cast<VkBuffer>(t.vk_buffer), start, start + size, writes});
            };
            c.current.clear();
            if (d.copies.empty()) {
                const auto mask = c.bindings[i].first->read_only_bindings;
                for (size_t j = 0; j < d.buffers.size(); ++j)
                    access(j, 0, std::max<VkDeviceSize>((d.buffers[j].nbytes() + 3) & ~VkDeviceSize{3}, 16),
                           j >= 32 || (mask & (1u << j)) == 0);
            } else {
                for (const auto& r : d.copies) {
                    access(0, r.srcOffset, r.size, false);
                    access(1, r.dstOffset, r.size, true);
                }
            }
            // External buffers can alias one another through imported memory.
            c.barriers[i] = (!c.previous.empty() && c.has_external_buffers) ||
                std::any_of(c.current.begin(), c.current.end(), [&](const auto& a) {
                    return std::any_of(c.previous.begin(), c.previous.end(), [&](const auto& b) {
                        return (a.writes || b.writes) && a.buffer == b.buffer && a.begin < b.end && b.begin < a.end;
                    });
                });
        }
        if (c.barriers[i]) barrier();
        const auto query = 2 + 2 * static_cast<uint32_t>(i);
        if (query_count > 2) vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, query);
        if (!d.copies.empty()) {
            readback |= d.buffers[1].vk_buffer == reinterpret_cast<uint64_t>(staging_arena_.buffer());
            c.copies = d.copies;
            for (auto& r : c.copies) {
                r.srcOffset += d.buffers[0].vk_offset;
                r.dstOffset += d.buffers[1].vk_offset;
            }
            vkCmdCopyBuffer(c.cmd, reinterpret_cast<VkBuffer>(d.buffers[0].vk_buffer),
                            reinterpret_cast<VkBuffer>(d.buffers[1].vk_buffer),
                            static_cast<uint32_t>(c.copies.size()), c.copies.data());
        } else {
            const auto& [pipe, set] = c.bindings[i];
            vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
            vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe_layout, 0, 1, &set, 0, nullptr);
            if (d.push_size)
                vkCmdPushConstants(c.cmd, pipe->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, d.push_size, d.push_data);
            vkCmdDispatch(c.cmd, d.gx, d.gy, d.gz);
        }
        if (query_count > 2) vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, query + 1);
        if (plan_changed) c.previous.insert(c.previous.end(), c.current.begin(), c.current.end());
    }
    barrier();  // Make writes visible to later submissions on this queue.
    if (readback)
        memory_barrier(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    if (query_count) vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    FUSIONRT_VK_CHECK(vkEndCommandBuffer(c.cmd));
    c.recorded_bindings.swap(c.binding_key);
    if (replay_enabled_) c.recorded.swap(c.key);
}

double VkContext::dispatch_profiled(const std::vector<VkBatchDispatch>& dispatches, std::span<double> op_ms) {
    if (op_ms.size() != dispatches.size() || op_ms.size() > (UINT32_MAX - 2) / 2)
        throw std::invalid_argument("Vulkan profiling requires one timing slot per dispatch");
    return dispatch_cached(dispatches, true, op_ms);
}

double VkContext::dispatch_cached(const std::vector<VkBatchDispatch>& dispatches, bool timed, std::span<double> op_ms) {
    readback_command_.reset();
    last_batch_descriptor_allocs_ = last_batch_barriers_ = 0;
    last_batch_replay_hit_ = false;
    if (dispatches.empty()) return 0.0;
    for (const auto& d : dispatches)
        if (!d.copies.empty()) validate_batch_copy(d);
    if (!batch_) batch_ = std::make_unique<BatchCache>();
    auto& c = *batch_;
    // Keep ordinary scratch rewinds reusable, but cap growth across changing shapes.
    if (c.has_external_buffers || c.sets.size() >= 16384) invalidate_replay();
    const uint32_t queries = timed && timestamp_bits_ > 0 ? 2 + 2 * static_cast<uint32_t>(op_ms.size()) : 0;
    if (queries > c.query_capacity) {
        const VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                         VK_QUERY_TYPE_TIMESTAMP, queries, 0};
        VkQueryPool next;
        FUSIONRT_VK_CHECK(vkCreateQueryPool(device_, &info, nullptr, &next));
        vkDestroyQueryPool(device_, query_pool_, nullptr);
        query_pool_ = next;
        c.query_capacity = queries;
        c.recorded.clear();
    }
    c.key.clear();
    c.binding_key.clear();
    append_key(c.key, queries);
    c.bindings.resize(dispatches.size());
    for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto& d = dispatches[i];
        for (const auto& b : d.buffers) {
            const auto handle = reinterpret_cast<VkBuffer>(b.vk_buffer);
            c.has_external_buffers |= handle != weight_arena_.buffer() && handle != scratch_arena_.buffer() &&
                                      handle != staging_arena_.buffer() && handle != decode_args_.buffer();
        }
        append_key(c.binding_key, d.copies.size());
        if (!d.copies.empty()) {
            for (const auto& b : std::span(d.buffers).first(2)) {
                append_key(c.binding_key, b.vk_buffer);
                append_key(c.binding_key, b.vk_offset);
            }
            for (const auto& r : d.copies) {
                append_key(c.binding_key, r.srcOffset);
                append_key(c.binding_key, r.dstOffset);
                append_key(c.binding_key, r.size);
            }
            continue;
        }

        const auto count = static_cast<uint32_t>(d.buffers.size());
        const auto& pipe = get_pipeline_with_specialization(d.shader_name, count, d.push_size, d.specialization);
        c.descriptor_key.clear();
        append_key(c.descriptor_key, pipe.pipeline);
        c.buffers.clear();
        for (const auto& b : d.buffers) {
            const auto range = std::max<VkDeviceSize>((b.nbytes() + 3) & ~VkDeviceSize{3}, 16);
            c.buffers.push_back({reinterpret_cast<VkBuffer>(b.vk_buffer), b.vk_offset, range});
            append_key(c.descriptor_key, b.vk_buffer);
            append_key(c.descriptor_key, b.vk_offset);
            append_key(c.descriptor_key, range);
        }
        auto it = c.sets.find(c.descriptor_key);
        if (it == c.sets.end()) {
            constexpr uint32_t pool_sets = 1024, pool_bindings = 8192;
            while (c.pool_index < c.pools.size() &&
                   (c.pools[c.pool_index].sets == pool_sets || c.pools[c.pool_index].bindings + count > pool_bindings))
                ++c.pool_index;
            if (c.pool_index == c.pools.size()) {
                const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pool_bindings};
                const VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                                       nullptr, 0, pool_sets, 1, &size};
                c.pools.reserve(c.pools.size() + 1);
                BatchCache::Pool pool;
                FUSIONRT_VK_CHECK(vkCreateDescriptorPool(device_, &info, nullptr, &pool.handle));
                c.pools.push_back(pool);
            }
            auto& pool = c.pools[c.pool_index];
            const VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                  nullptr, pool.handle, 1, &pipe.desc_layout};
            VkDescriptorSet set;
            FUSIONRT_VK_CHECK(vkAllocateDescriptorSets(device_, &ai, &set));
            ++pool.sets;
            pool.bindings += count;
            ++last_batch_descriptor_allocs_;
            c.writes.clear();
            for (uint32_t j = 0; j < count; ++j)
                c.writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, j, 0, 1,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &c.buffers[j], nullptr});
            vkUpdateDescriptorSets(device_, count, c.writes.data(), 0, nullptr);
            it = c.sets.emplace(c.descriptor_key, set).first;
        }
        c.bindings[i] = {&pipe, it->second};
        append_key(c.binding_key, it->second);
        append_key(c.key, d.gx);
        append_key(c.key, d.gy);
        append_key(c.key, d.gz);
        append_key(c.key, d.push_size);
        if (d.push_size) c.key.append(static_cast<const char*>(d.push_data), d.push_size);
    }

    last_batch_replay_hit_ = replay_enabled_ && c.key == c.recorded && c.binding_key == c.recorded_bindings;
    if (!last_batch_replay_hit_) record_batch(dispatches, queries);
    last_batch_barriers_ = c.recorded_barriers;
    submit_recorded(c.cmd);
    if (!queries) {
        std::fill(op_ms.begin(), op_ms.end(), 0.0);
        return 0.0;
    }
    c.timestamps.resize(queries);
    FUSIONRT_VK_CHECK(vkGetQueryPoolResults(device_, query_pool_, 0, queries, queries * sizeof(uint64_t),
                                          c.timestamps.data(), sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    const auto elapsed = [&](size_t query) {
        const auto ticks = (c.timestamps[query + 1] - c.timestamps[query]) & (UINT64_MAX >> (64 - timestamp_bits_));
        return static_cast<double>(ticks) * static_cast<double>(info_.timestamp_period_ns) * 1e-6;
    };
    for (size_t i = 0; i < op_ms.size(); ++i) op_ms[i] = elapsed(2 + 2 * i);
    return elapsed(0);
}

VkCommandBuffer VkContext::reusable_readback_command() const {
    if (!replay_enabled_ || op_trace_ || !decode_args_.mapped() || !batch_ || batch_->has_external_buffers)
        return VK_NULL_HANDLE;
    return batch_->cmd;
}

const VkPipelineEntry& VkContext::get_pipeline(const std::string& shader_name, uint32_t num_bindings, uint32_t push_bytes) {
    return get_pipeline_with_specialization(shader_name, num_bindings, push_bytes, std::nullopt);
}

const VkPipelineEntry& VkContext::get_pipeline_with_specialization(const std::string& shader_name, uint32_t num_bindings,
                                                                  uint32_t push_bytes, std::optional<uint32_t> specialization) {
    auto& key = pipeline_key_;
    key = shader_name;
    append_key(key, num_bindings);
    append_key(key, push_bytes);
    if (specialization) append_key(key, *specialization);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;

    const bool require_subgroup32 = shader_name == "gemm_coopmat.comp" ||
        shader_name == "matmul/gemm_coopmat_int8.spv" ||
        shader_name == "matmul/pack_q4k_int8_activation.spv" || shader_name == "matmul/gemm_q4k_int8_prefill.spv" ||
        shader_name == "matmul/pack_dot_activation.spv" || shader_name == "matmul/gemv_codec_dot.spv" ||
        shader_name == "matmul/gemv_codec_dot_ptq_planes.spv" || shader_name.starts_with("matmul/gemm_coopmat_quant") ||
        (shader_name.starts_with("gemv_vec4") && specialization.value_or(0) == 1) ||
        ((shader_name == "matmul/gemv_quant_k.spv" || shader_name == "matmul/gemv_quant_k_storage16.spv") &&
         (specialization.value_or(0) & detail::gemv_subgroup_flag) != 0) ||
        shader_name.starts_with("matmul/gemv_kblock") ||
        shader_name == "matmul/gemv_quant_k_storage16_glu.spv" ||
        shader_name.starts_with("matmul/gemv_quant_k_storage16_wide") ||
        shader_name.starts_with("matmul/gemm_tensor_quant") ||
        shader_name == "epilogue/moe_grouped_q4k_int8.spv" ||
        shader_name == "epilogue/moe_grouped_coopmat.spv" ||
        shader_name.starts_with("matmul/gemm_tensor_panel") ||
        shader_name == "sequence/gdn_chunk_bf16.spv" || shader_name == "sequence/gdn_normalize.spv" ||
        shader_name.starts_with("sequence/flash_attention_prefill_tensor") ||
        shader_name.starts_with("sequence/flash_attention_prefill_khr") ||
        shader_name.starts_with("sequence/flash_attention_prefill_f16") ||
        shader_name.starts_with("sequence/flash_attention_decode_packed");
    if (require_subgroup32 && !info_.can_require_subgroup32)
        throw std::runtime_error("Vulkan shader requires subgroup size 32: " + shader_name);
    VkPipelineEntry entry;
    try {
        entry.num_bindings = num_bindings;
        auto spv = read_spv_file(find_shader_path(shader_name));
        entry.read_only_bindings = vulkan_detail::readonly_bindings(spv);

        const VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                            spv.size() * sizeof(uint32_t), spv.data()};
        FUSIONRT_VK_CHECK(vkCreateShaderModule(device_, &smci, nullptr, &entry.shader));

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }

        const VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                    nullptr, 0, num_bindings, bindings.data()};
        FUSIONRT_VK_CHECK(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &entry.desc_layout));

        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        const VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                              &entry.desc_layout, uint32_t(push_bytes > 0), push_bytes ? &pcr : nullptr};
        FUSIONRT_VK_CHECK(vkCreatePipelineLayout(device_, &plci, nullptr, &entry.pipe_layout));

        const uint32_t sg_size = 32;
        const uint32_t spec_value = specialization.value_or(sg_size);
        const VkSpecializationMapEntry spec_entry{0, 0, sizeof(sg_size)};
        const VkSpecializationInfo spec_info{1, &spec_entry, sizeof(spec_value), &spec_value};
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, sg_size};

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
             entry.shader, "main", nullptr}, entry.pipe_layout, VK_NULL_HANDLE, -1};
        if (require_subgroup32) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            cpci.stage.pNext = &req_sg;
        }
        if (specialization || shader_name == "gemm_coopmat.comp")
            cpci.stage.pSpecializationInfo = &spec_info;
        FUSIONRT_VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &entry.pipeline));

        return pipelines_.emplace(key, entry).first->second;
    } catch (...) {
        destroy_pipeline(device_, entry);
        throw;
    }
}

void VkContext::flush_l2() {
    if (!l2_flush_buf_.buffer) {
        const auto& p = device_profile();
        const uint64_t l2_bytes = std::max({p.empirical_l2_bytes, p.reported_l2_bytes, p.heuristic_l2_bytes});
        l2_flush_bytes_ = std::max<size_t>(64ULL << 20, static_cast<size_t>(l2_bytes) * 2);
        l2_flush_buf_ = create_vk_buffer(device_, phys_, l2_flush_bytes_,
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    }
    submit_once([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, l2_flush_buf_.buffer, 0, l2_flush_bytes_, 0x5A5A5A5Au);
    });
}

}  // namespace fusionrt
