#pragma once

#include "fusionrt/arena_mark.h"

#include "fusionrt/device_profile.h"
#include "fusionrt/tensor.h"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <functional>
#include <utility>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace fusionrt {

struct OpTrace;
class VkContext;

struct VkCoopMatConfig {
    bool supported = false;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    bool fp16_in_fp32_acc = false;
    bool int8_in_int32_acc = false;
    bool fp16_in_fp16_acc = false;
};

struct VkDeviceInfo {
    uint32_t device_index = 0;
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string device_type;  // discrete, integrated, cpu, other
    uint32_t api_version = 0;
    uint32_t subgroup_size = 32;
    uint32_t min_subgroup_size = 32;
    uint32_t max_subgroup_size = 32;
    uint32_t shared_mem_bytes = 0;
    uint64_t device_local_vram_bytes = 0;
    uint64_t min_storage_offset_align = 256;
    uint32_t max_storage_buffer_range = 128u << 20;
    uint32_t max_compute_groups_x = 65535;
    uint32_t max_compute_groups_y = 65535;
    float timestamp_period_ns = 1.0f;
    bool has_fp16_int8 = false;
    bool has_shader_float16 = false, has_shader_int8 = false;
    bool has_16bit_storage = false;
    bool has_8bit_storage = false;
    bool has_coop_matrix = false;
    bool has_tensor_matmul = false;
    bool has_bf16_tensor_matmul = false;
    bool has_tensor_gdn = false;
    bool has_wide_tensor_matmul = false;
    bool has_tensor_fp16_acc = false;
    bool has_wide_tensor_fp16_acc = false;
    uint32_t tensor_matmul_sms = 0;
    uint32_t tensor_reserved_shared_bytes = 0;
    VkCoopMatConfig coop_mat;
    bool has_subgroup_arithmetic = false;
    bool has_packed_dot = false;
    bool can_require_subgroup32 = false;
    std::string device_uuid{};
};

struct VkBufferAllocation {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize allocation_size = 0;
    uint32_t heap_index = 0;
    void* mapped = nullptr;
};

class VkArena {
public:
    using Preflight = std::function<void(uint32_t, VkDeviceSize)>;
    VkArena() = default;
    ~VkArena();
    VkArena(const VkArena&) = delete;
    VkArena& operator=(const VkArena&) = delete;

    void init(VkDevice device, VkPhysicalDevice phys, VkDeviceSize capacity_bytes,
              VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_props, VkDeviceSize align,
              const Preflight& preflight = {}, VkMemoryPropertyFlags preferred = 0);
    void release(VkDevice device);

    VkDeviceSize alloc(VkDeviceSize bytes);
    Tensor alloc_tensor(const std::vector<int64_t>& shape, DType dt, const std::string& name = "");

    using Mark = detail::ArenaMarks<VkDeviceSize>::Mark;
    [[nodiscard]] Mark mark() const { return marks_.save(offset_); }
    [[nodiscard]] auto scoped_rewind() { return marks_.scoped_rewind(offset_); }
    void reset(const Mark& mark) { offset_ = marks_.rewind(mark, offset_, capacity()); }
    void reset() { marks_.clear(); offset_ = 0; }
    VkBuffer buffer() const { return alloc_.buffer; }
    VkDeviceSize capacity() const { return alloc_.size; }
    VkDeviceSize used() const { return offset_; }
    void* mapped() const { return alloc_.mapped; }

private:
    friend class VkContext;
    VkContext* owner_ = nullptr;
    VkDevice device_ = VK_NULL_HANDLE;
    VkBufferAllocation alloc_;
    VkDeviceSize offset_ = 0;
    detail::ArenaMarks<VkDeviceSize> marks_;
    VkDeviceSize align_ = 256;
};

struct VkPipelineEntry {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t read_only_bindings = 0;
};

struct VkBatchDispatch {
    std::string shader_name;
    uint32_t gx = 1, gy = 1, gz = 1;
    std::vector<Tensor> buffers;
    const void* push_data = nullptr;
    uint32_t push_size = 0;
    std::vector<VkBufferCopy> copies{};  // Relative to buffers[0] and buffers[1].
    std::optional<uint32_t> specialization{};  // Value for specialization constant ID 0.
    const char* compute_class = "unknown";
};

class VkContext {
public:
    explicit VkContext(uint32_t device_index = 0, size_t weight_arena_mb = 256, size_t scratch_arena_mb = 256);
    ~VkContext();
    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    const VkDeviceInfo& info() const { return info_; }
    VkDevice device() const { return device_; }
    // Available bytes and total budget for the weight arena's current heap.
    std::optional<std::pair<VkDeviceSize, VkDeviceSize>> weight_heap_budget() const;
    VkQueue queue() const { return queue_; }

    bool supports_coopmat() const { return info_.coop_mat.supported && info_.has_shader_float16 && info_.can_require_subgroup32; }
    bool supports_int8_coopmat() const { return info_.coop_mat.int8_in_int32_acc && info_.has_shader_int8 && info_.can_require_subgroup32; }
    bool force_q4k_int8_prefill() const { return force_q4k_int8_prefill_; }
    bool supports_int_dot() const { return int_dot_; }
    bool supports_packed_dot() const {
        return int_dot_ && info_.has_packed_dot && info_.can_require_subgroup32 && info_.has_subgroup_arithmetic;
    }
    uint32_t subgroup_size() const { return info_.subgroup_size; }
    DeviceIdentity device_identity() const { return {Backend::Vulkan, static_cast<int>(info_.device_index), info_.device_uuid}; }
    void set_device_profile(const DeviceProfile& profile) {
        readback_command_.reset();
        profile_ = profile.device.matches(device_identity()) ? profile : DeviceProfile{};
        profile_.elastic_vram = profile.elastic_vram;
    }
    const DeviceProfile& device_profile() const { return profile_; }
    void set_kv_dtype(std::optional<DType> dtype);
    std::optional<DType> kv_dtype() const { return kv_dtype_; }
    void set_prefill_batch(int rows);
    int prefill_batch() const { return prefill_batch_; }
    void set_op_trace(OpTrace* trace) { op_trace_ = trace; }
    OpTrace* op_trace() const { return op_trace_; }

    VkArena& weight_arena() { return weight_arena_; }
    void reserve_model_memory(VkDeviceSize weight_bytes, VkDeviceSize context_bytes);
    bool try_reserve_scratch_memory(VkDeviceSize bytes);
    VkArena& scratch_arena() { return scratch_arena_; }

    Tensor upload(const HostTensor& ht, bool persistent = true);
    Tensor upload_slices(std::span<const int64_t> shape, DType dtype,
                         std::span<const std::span<const uint8_t>> slices,
                         bool persistent = true, const std::string& name = "");
    HostTensor download(const Tensor& t);
    void write_buffer(const Tensor& target, std::span<const std::byte> bytes);
    Tensor update_decode_args(int32_t token, int32_t position);
    // Clear nonempty, 4-byte-aligned tensor ranges in a single synchronous submission.
    void zero_buffers(std::span<const Tensor> tensors);
    void synchronize();

    // Load SPIR-V shader pipeline on demand (with descriptor pool caching)
    const VkPipelineEntry& get_pipeline(const std::string& shader_name, uint32_t num_bindings, uint32_t push_bytes);

    // Execute a single compute dispatch synchronously (returns GPU timestamp ms if enabled)
    double dispatch_single(const VkBatchDispatch& d, bool measure_timestamp = false);

    // Execute a sequence of compute dispatches and copies in one synchronous submission.
    // Returns total GPU execution time in milliseconds via VK_QUERY_TYPE_TIMESTAMP.
    double dispatch_batched(const std::vector<VkBatchDispatch>& dispatches, bool measure_timestamp = true);
    double dispatch_profiled(const std::vector<VkBatchDispatch>& dispatches, std::span<double> op_ms);
    class ReadbackReplay {
    public:
        explicit ReadbackReplay(VkDeviceSize scratch = 0) : scratch_used(scratch) {}
        bool available() const { return !command.expired(); }
    private:
        friend class VkContext;
        std::weak_ptr<const VkCommandBuffer> command;
        VkDeviceSize scratch_used = 0;
        VkDeviceSize staging_offset = 0;
        size_t bytes = 0;
    };
    void dispatch_readback(std::vector<VkBatchDispatch>& dispatches, const Tensor& source, std::span<int32_t> ids,
                           ReadbackReplay* replay = nullptr);
    std::vector<float> dispatch_readback(std::vector<VkBatchDispatch>& dispatches, const Tensor& source,
                                         ReadbackReplay* replay = nullptr);
    bool replay_readback(const ReadbackReplay& replay, int32_t token, int32_t position, std::span<std::byte> output);

    void set_replay_enabled(bool enabled);
    bool replay_enabled() const { return replay_enabled_; }
    void invalidate_replay();
    void reset_arenas();
    size_t last_batch_descriptor_allocs() const { return last_batch_descriptor_allocs_; }
    // Includes the final barrier for later submissions on the same queue.
    size_t last_batch_barriers() const { return last_batch_barriers_; }
    bool last_batch_replay_hit() const { return last_batch_replay_hit_; }

    // Unbatched baseline: submits one command buffer + queue submit per dispatch
    double dispatch_unbatched(const std::vector<VkBatchDispatch>& dispatches, bool measure_timestamp = true);

    void flush_l2();

    static std::vector<VkDeviceInfo> enumerate_devices();
    static std::string find_shader_path(const std::string& shader_name);

private:
    struct BatchCache;
    const VkPipelineEntry& get_pipeline_with_specialization(const std::string& shader_name, uint32_t num_bindings,
                                                           uint32_t push_bytes, std::optional<uint32_t> specialization);
    double dispatch_cached(const std::vector<VkBatchDispatch>& dispatches, bool measure_timestamp,
                           std::span<double> op_ms = {});
    void record_batch(const std::vector<VkBatchDispatch>& dispatches, uint32_t query_count);
    VkDeviceSize available_device_bytes(uint32_t memory_type) const;
    void create_instance_and_device(uint32_t device_index);
    void release() noexcept;
    void submit_once(const std::function<void(VkCommandBuffer)>& record);
    void submit_recorded(VkCommandBuffer cmd);
    static void validate_batch_copy(const VkBatchDispatch& dispatch);
    Tensor upload_spans(std::span<const int64_t> shape, DType dtype,
                        std::span<const std::span<const uint8_t>> slices,
                        size_t total_bytes, bool persistent, const std::string& name);
    void copy_buffer(VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes);
    void dispatch_readback_bytes(std::vector<VkBatchDispatch>& dispatches, const Tensor& source,
                                 std::span<std::byte> output, ReadbackReplay* replay);
    VkCommandBuffer reusable_readback_command() const;
    std::shared_ptr<const VkCommandBuffer> readback_command_;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    uint32_t timestamp_bits_ = 0;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    std::unique_ptr<BatchCache> batch_;
    bool replay_enabled_ = true;
    bool last_batch_replay_hit_ = false;
    size_t last_batch_descriptor_allocs_ = 0;
    size_t last_batch_barriers_ = 0;

    VkDeviceInfo info_;
    bool int_dot_ = false;
    bool force_q4k_int8_prefill_ = false;
    DeviceProfile profile_;
    std::optional<DType> kv_dtype_;
    int prefill_batch_ = 512;
    OpTrace* op_trace_ = nullptr;
    VkArena weight_arena_;
    VkArena scratch_arena_;
    VkArena staging_arena_;
    VkArena decode_args_;
    VkDeviceSize l2_flush_bytes_ = 0;
    VkBufferAllocation l2_flush_buf_;

    std::unordered_map<std::string, VkPipelineEntry> pipelines_;
    std::string pipeline_key_;
};

void check_vk(VkResult res, const char* expr, const char* file, int line);
#define FUSIONRT_VK_CHECK(expr) ::fusionrt::check_vk((expr), #expr, __FILE__, __LINE__)

}  // namespace fusionrt
