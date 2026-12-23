#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fusionrt {

// Unified global addressing for every routed expert:
//   gid = layer * experts_per_layer + expert_id
//
// The arena owns three coupled structures:
//   * L1 VRAM slot table: h_slot_map[total] (-1 = host resident, else 0..l1_slots-1)
//     plus slot_to_expert[l1_slots]. The map is a plain int32 array so it can be
//     mirrored to device memory (d_slot_map) without any repacking.
//   * L2 pinned-RAM exact complement: every non-L1 expert owns exactly one dense
//     l2 index in [0, total - l1_slots); a swap transfers that index from the
//     promoted expert to the evicted one, so occupancy never duplicates and the
//     host tier only spills to SSD when the RAM budget is genuinely too small.
//   * Decayed routing heat (gamma 0.85), used to plan and commit slot swaps.
//
// The class is deliberately backend free so it can be unit tested without a GPU.
class GlobalExpertArena {
public:
    struct Config {
        int num_layers = 0;
        int experts_per_layer = 0;
        int l1_slots = 0;            // VRAM residents
        int swap_scratch_slots = 0;  // extra host staging slots beyond the complement
        double decay = 0.85;         // heat decay per adaptation tick
        int adapt_every = 1;         // observe_routing calls per decay tick
        // Swap planning uses a second, much slower estimate of routed frequency.
        // A single fresh observation must not look hotter than a steady resident
        // (the 0.85 EWMA of a rare expert spikes to ~1.0 on first sighting while a
        // genuinely hot expert settles near p / (1 - decay)). 0.999 gives a
        // ~1000-token horizon for admission without delaying telemetry.
        double swap_decay = 0.999;
        // Promotions require this many sightings inside the recent ring. This
        // stops one-off tail experts from thrashing the resident set.
        int recent_window = 64;
        int recent_min = 2;
        // A candidate must beat the coldest resident by this ratio before it
        // displaces it. Together with the recent gate this keeps the resident
        // set at the true hot working set instead of a recency cache.
        double swap_margin = 2.0;
    };

    struct SwapOp {
        int32_t evict_slot = -1;      // L1 slot that changes owner
        int32_t evict_expert = -1;    // gid leaving VRAM
        int32_t promote_expert = -1;  // gid entering VRAM
        int32_t l2_index = -1;        // host index the promoted expert used to own

        bool valid() const { return evict_slot >= 0 && evict_expert >= 0 && promote_expert >= 0; }
    };

    GlobalExpertArena() = default;
    explicit GlobalExpertArena(Config config);

    static int32_t global_id(int layer, int expert, int experts_per_layer);
    static int split_id(int32_t gid, int experts_per_layer, int* layer, int* expert);

    bool initialized() const { return initialized_; }
    const Config& config() const { return config_; }
    int num_layers() const { return config_.num_layers; }
    int experts_per_layer() const { return config_.experts_per_layer; }
    int total_experts() const { return total_; }
    int l1_slots() const { return config_.l1_slots; }
    int l2_slots() const { return total_ - config_.l1_slots; }
    int l2_capacity() const { return l2_slots() + config_.swap_scratch_slots; }
    int l2_used() const { return total_ - config_.l1_slots; }
    int resident_count() const;
    double decay() const { return config_.decay; }
    int64_t observations() const { return observations_; }
    uint64_t swap_count() const { return swap_count_; }

    // Routing observation: each call is one adaptation tick. Invalid ids are ignored.
    void observe_routing(int layer, std::span<const int32_t> experts);
    void observe_routing(int layer, const int32_t* experts, int count) {
        if (count <= 0 || experts == nullptr) return observe_routing(layer, std::span<const int32_t>{});
        observe_routing(layer, std::span<const int32_t>(experts, static_cast<size_t>(count)));
    }

    // Step-synchronous cross-layer runtime helpers: decay once per token step so all
    // layers keep uniform EMA weighting, and plan swaps from a single layer's routes.
    void observe_step_decay();
    void observe_layer_routes(int layer, std::span<const int32_t> experts);
    void warm_prefill_layer(int layer, std::span<const int32_t> experts);
    void warm_prefill_counts(int layer, std::span<const int32_t> counts);
    void normalize_prefill_heat(double max_heat = 4.0);
    // Close the current request episode: merge episode-normalized routing counts
    // into slow_prob_ via Dirichlet-Multinomial conjugacy and triangle-inequality
    // persistent-drift forgetting, then clear transient episode state.
    void finish_episode();
    bool has_active_episode() const;
    std::vector<SwapOp> plan_layer_swaps(int layer, int max_swaps, std::span<const int32_t> recent_experts,
                                         bool force = false, int active_l1_limit = -1);
    // Only evict slots in [first_slot, active_l1_limit); a negative limit
    // means the end of the arena. Incoming candidates remain global.
    std::vector<SwapOp> plan_batch_swaps(
        std::span<const std::pair<int, std::span<const int32_t>>> layer_routes,
        int total_budget, int per_layer_cap, size_t& round_robin_cursor,
        bool force = false, int active_l1_limit = -1, int first_slot = 0, bool staged_copy = false);
    bool release_slot_for_swap(int32_t slot, int32_t expected_expert);
    bool complete_swap(int32_t slot, int32_t promote_expert);
    // Publish (released slot, incoming gid) pairs after the copy event.
    // On error all slots stay released and no promotion is counted.
    bool complete_swaps(std::span<const std::pair<int32_t, int32_t>> promotions);

    // Candidates need recent_min sightings within the recent ring and strictly
    // more heat than their victim. The current observation batch is never evicted.
    std::vector<SwapOp> plan_swaps(int max_swaps);

    // Returns false (and leaves the arena untouched) when `op` no longer matches
    // the current slot table, e.g. it was planned against stale state.
    bool commit_swap(const SwapOp& op);

    // Initial placement. `gids` order defines slot assignment order.
    bool seed_uniform();
    bool set_resident(std::span<const int32_t> gids);
    bool seed_from_heat();

    // Dynamic L1 capacity resizing for unified VMM elastic VRAM sharing with KV cache.
    // Shrinking evicts trailing slots [new_l1_slots .. old_l1_slots) back to L2.
    // Growing fills [old_l1_slots .. new_l1_slots) with the hottest cold experts and
    // returns the (slot, gid) pairs for the caller to upload into VRAM.
    bool shrink_l1_slots(int new_l1_slots);
    std::vector<std::pair<int32_t, int32_t>> grow_l1_slots(int new_l1_slots);
    // Reorder the currently resident experts within [begin_slot, end_slot) in place.
    // Fails without modifying state unless ordered_gids is an exact permutation of
    // the experts currently occupying that slot range.
    bool reorder_l1_range(int begin_slot, int end_slot, std::span<const int32_t> ordered_gids);

    // Initial heat (e.g. from a route trace or a saved .fprof profile).
    void set_heat(int layer, std::span<const double> per_expert);
    double prior_episodes() const { return prior_episodes_; }
    void set_prior_episodes(double episodes);
    double slow_prob(int32_t gid) const;
    double layer_scale(int layer) const;

    int32_t l1_slot(int32_t gid) const;
    int32_t slot_expert(int slot) const;
    int32_t l2_index(int32_t gid) const;
    std::span<const int32_t> slot_map() const { return slot_map_; }
    std::span<const int32_t> slot_to_expert() const { return slot_to_expert_; }
    std::span<const int32_t> l2_index_map() const { return l2_index_; }

    double heat(int32_t gid) const;
    // Slower-horizon estimate used by plan_swaps (see Config::swap_decay).
    double placement_heat(int32_t gid) const;
    std::vector<int32_t> ranked_heat() const;

    // Lightweight heat profile: ~L*E ranked (layer, expert) rows, text only.
    bool save_fprof(const std::filesystem::path& path, std::string_view prefetch = {}) const;
    bool load_fprof(const std::filesystem::path& path);

    // Full consistency audit (tests and debug assertions). Optionally reports
    // the first violation through `error`.
    bool check_invariants(std::string* error = nullptr) const;

private:
    bool valid_gid(int32_t gid) const { return gid >= 0 && gid < total_; }
    void push_recent(int32_t gid);
    int recent_sightings(int32_t gid) const;
    bool assign_residents(std::span<const int32_t> gids);
    void rebuild_l2_indices();
    void recompute_prior_layer_sum_mean();
    void refresh_placement_heat_layer(int layer);
    void refresh_all_placement_heat();

    Config config_{};
    bool initialized_ = false;
    int total_ = 0;
    std::vector<int32_t> slot_map_;       // gid -> L1 slot or -1
    std::vector<int32_t> slot_to_expert_;  // L1 slot -> gid
    std::vector<int32_t> l2_index_;       // gid -> dense host index or -1
    std::vector<double> heat_;            // gid -> decayed routing heat
    std::vector<double> placement_heat_;  // gid -> derived posterior cache for swap planning
    std::vector<double> slow_prob_;       // gid -> per-layer long-term simplex prior pi_{l,e}
    std::vector<double> prev_ep_prob_;    // gid -> previous episode simplex distribution q^{(r-1)}
    bool has_prev_ep_ = false;
    double prior_episodes_ = 0.0;         // effective independent episode count N_ep >= 0
    bool prior_episodes_explicit_ = false;
    std::vector<double> ep_counts_;       // gid -> raw route counts in current episode
    std::vector<double> fast_heat_;       // gid -> step-level fast EWMA (decayed by swap_decay)
    std::vector<double> layer_ep_counts_sum_;  // layer -> total route counts in current episode
    std::vector<double> layer_prior_scale_;    // layer -> dimension-alignment scale from prior
    std::vector<double> layer_var_sqrt_sum_;   // layer -> sum_e sqrt(pi_{l,e} * (1 - pi_{l,e}))
    double prior_layer_sum_mean_ = 0.0;
    int64_t ep_steps_ = 0;                // step-decay ticks in current episode
    std::vector<int32_t> batch_;          // gids observed in the current tick
    std::vector<int32_t> ring_;           // recent observation ring
    std::vector<int32_t> recent_counts_;  // gid -> sightings inside `ring_`
    size_t ring_pos_ = 0;
    int64_t observations_ = 0;
    uint64_t swap_count_ = 0;
};

}  // namespace fusionrt
