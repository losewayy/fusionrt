#pragma once

#include "fusionrt/model_types.h"
#include "fusionrt/cost_model.h"

namespace fusionrt {

class VulkanModelWeights;

struct VulkanDenseKv {
    Tensor key, value, latent;
    bool owns = true;
    DType dtype = DType::F32;
};

struct VulkanGdnState {
    Tensor conv, ssm, conv_snapshot, ssm_snapshot;
};

struct VulkanGdnCheckpoint {
    Tensor conv, ssm;
};

class VulkanSessionManager {
public:
    VulkanSessionManager() = default;
    VulkanSessionManager(const VulkanSessionManager&) = delete;
    VulkanSessionManager& operator=(const VulkanSessionManager&) = delete;
    void allocate_dense(VkContext&, const DenseGQAConfig&, DType dtype = DType::F32, int source = -1);
    void allocate_gdn(VkContext&, const GatedDeltaNetConfig&, int conv_dim);
    void reset_kv_and_state_vulkan(VkContext&);
    void start_turn(VkContext&, const VulkanModelWeights&, bool fresh_prompt, bool full_reset);
    void snapshot_gdn_state(VkContext&, size_t first, size_t end) const;
    void restore_gdn_state(VkContext&, size_t first, size_t end) const;
    VkDeviceSize gdn_checkpoint_bytes(const VkContext&, size_t layers, int prefixes) const;
    std::vector<VulkanGdnCheckpoint> allocate_gdn_checkpoints(VkContext&, size_t layers, int prefixes) const;
    void restore_gdn_checkpoint(VkContext&, std::span<const VulkanGdnCheckpoint>, int prefix) const;
    size_t gdn_count() const { return gdn_states_.size(); }

    const VulkanDenseKv& dense(size_t index) const { return dense_kv_[index]; }
    const VulkanGdnState& gdn(size_t index) const { return gdn_states_[index]; }

private:
    bool adjust_elasticity(VkContext&, const VulkanModelWeights&, bool fresh_prompt, bool full_reset);
    void reset_state(VkContext&, std::span<const VulkanDenseKv>) const;
    RuntimeElasticityController::Memory memory_headroom(VkContext&);
    void copy_gdn_state(VkContext&, size_t first, size_t end, bool restore) const;
    std::vector<VulkanDenseKv> dense_kv_;
    std::vector<VulkanGdnState> gdn_states_;
    RuntimeElasticityController elasticity_;
    DType initial_dtype_ = DType::F32;
    bool full_reset_pending_ = false;
};

}  // namespace fusionrt
