#pragma once

#include "fusionrt/model_types.h"
#include "fusionrt/cost_model.h"

namespace fusionrt {

class VulkanModelWeights;
struct VulkanCacheInfo;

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

// The last prompt row is separate from the generated continuation. Retain
// either the device argmax or unmasked scores, never a stochastic draw.
struct VulkanPromptOutput {
    int tokens = 0;
    int32_t greedy_id = -1;
    std::vector<float> logits;
};

class VulkanSessionManager {
public:
    VulkanSessionManager() = default;
    VulkanSessionManager(const VulkanSessionManager&) = delete;
    VulkanSessionManager& operator=(const VulkanSessionManager&) = delete;
    static constexpr int page_tokens = 128;
    static int64_t storage_tokens(int logical, int slots) {
        return slots ? (int64_t{logical} + page_tokens - 1) / page_tokens * page_tokens : logical;
    }
    VulkanCacheInfo cache_info() const;
    void configure_slots(int count);
    void allocate_page_table(VkContext&, int context, const Tensor& extra_cache);
    int begin_slot(VkContext&, std::span<const int32_t> prompt, bool reuse,
                   VulkanPromptOutput* output = nullptr, bool greedy = false);
    void save_slot(VkContext&, std::span<const int32_t> tokens, VulkanPromptOutput output = {},
                   bool cancelled = false);
    void checkpoint_anchor(VkContext&, int tokens);
    void checkpoint_slot(VkContext&, int tokens);
    void discard_slot_tokens();
    void prepare_pages(VkContext&, int first, int end);
    const Tensor& page_table() const { return page_table_; }
    std::vector<VkBufferCopy> page_regions(int first, int rows, VkDeviceSize stride, bool into_pages) const;

    void allocate_dense(VkContext&, const DenseGQAConfig&, DType dtype = DType::F32, int source = -1);
    void allocate_gdn(VkContext&, const GatedDeltaNetConfig&, int conv_dim);
    void reset_kv_and_state_vulkan(VkContext&);
    void reset_gdn_from(VkContext&, size_t first) const;
    void start_turn(VkContext&, const VulkanModelWeights&, bool fresh_prompt, bool full_reset);
    void snapshot_gdn_state(VkContext&, size_t first, size_t end);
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
    struct Slot {
        std::vector<int32_t> tokens;
        VulkanPromptOutput output;
        std::vector<uint32_t> pages;
        std::vector<VulkanGdnCheckpoint> gdn, prefix_gdn;
        int prefix_tokens = 0;
        int anchor_tokens = 0;
        uint64_t recently_used = 0;
        void clear_history() {
            tokens.clear();
            output = {};
            prefix_tokens = anchor_tokens = 0;
        }
    };
    void trim_slot(Slot&, size_t pages);
    void clear_pages();
    void copy_page(VkContext&, uint32_t from, uint32_t to) const;
    void copy_slot_gdn(VkContext&, std::span<const VulkanGdnCheckpoint>, bool restore) const;
    std::vector<Slot> slots_;
    std::vector<uint32_t> refs_, free_pages_;
    Tensor page_table_, extra_cache_;
    size_t active_ = 0;
    uint64_t access_clock_ = 0;
    bool table_dirty_ = true;
    std::vector<VulkanDenseKv> dense_kv_;
    std::vector<VulkanGdnState> gdn_states_;
    RuntimeElasticityController elasticity_;
    DType initial_dtype_ = DType::F32;
    bool full_reset_pending_ = false;
};

}  // namespace fusionrt
