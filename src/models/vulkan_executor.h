#pragma once

#include "fusionrt/model_types.h"
#include "../core/cpu_moe.h"

namespace fusionrt {

struct GenerationOptions;
struct VulkanGdnCheckpoint;

class VulkanModelWeights;
class VulkanSessionManager;

class VulkanExecutor {
public:
    VulkanExecutor(const VulkanModelWeights& weights, VulkanSessionManager& sessions)
        : weights_(weights), sessions_(sessions) {}

    std::vector<float> forward_batch_vulkan(VkContext&, std::span<const int32_t>, int start_pos,
                                            bool compute_logits = true, std::span<const InputEmbedding> embeds = {},
                                            int prompt_offset = 0);
    std::vector<float> forward_verify_vulkan(VkContext&, std::span<const int32_t>, int start_pos,
                                             std::span<int32_t> greedy_ids = {},
                                             std::span<const VulkanGdnCheckpoint> checkpoints = {});
    std::vector<float> forward_mtp_step_vulkan(VkContext&, int32_t token, int pos, bool chained, bool predict,
                                               std::span<int32_t> greedy_ids = {});
    std::vector<float> forward_token_vulkan(VkContext&, int32_t token_id, int pos);
    std::vector<float> forward_prefill_vulkan(VkContext&, std::span<const int32_t>, int start_pos);
    std::vector<int32_t> generate_vulkan(VkContext&, const std::vector<int32_t>& prompt_ids, int max_new_tokens,
                                         GenerationStats*, bool keep_state, int start_pos, int32_t stop_eos_id);
    std::vector<int32_t> generate_vulkan(VkContext&, const std::vector<int32_t>& prompt_ids, int max_new_tokens,
                                         GenerationStats*, bool keep_state, int start_pos, int32_t stop_eos_id,
                                         const GenerationOptions&, VulkanExecutor* draft = nullptr, VkContext* draft_ctx = nullptr);

private:
    int64_t dot_input_words(const VkContext&, int rows) const;
    int64_t q4k_int8_input_words(const VkContext&, int rows) const;
    std::vector<float> prefill_vulkan(VkContext&, std::span<const int32_t>, int start_pos,
                                      const GenerationOptions&, int& prefilled, bool compute_logits,
                                      std::span<int32_t> greedy_id = {}, int checkpoint_at = 0, int anchor = 0);

    enum class ForwardMode { Trunk, Verify, Draft, ChainedDraft };
    std::vector<float> forward_impl(VkContext&, std::span<const int32_t>, int start_pos,
                                    bool compute_logits, std::span<const InputEmbedding>, int prompt_offset,
                                    ForwardMode mode, std::span<int32_t> greedy_ids = {},
                                    std::span<const VulkanGdnCheckpoint> checkpoints = {});
    size_t trunk_gdn_count() const;

    const VulkanModelWeights& weights_;
    VulkanSessionManager& sessions_;
    VkContext::ReadbackReplay decode_replay_;
    bool decode_replay_is_greedy_ = false;
    std::unique_ptr<CpuWorkers> moe_workers_;
    CpuMoeWorkspace moe_workspace_;
    VkDeviceSize scratch_bytes(const VkContext&, int rows, bool embeds, bool verify = false, bool mtp = false) const;
};

}  // namespace fusionrt
