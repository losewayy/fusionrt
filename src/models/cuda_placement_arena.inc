// Route heat and initial resident slots; compiled only by cuda_placement.cpp.
bool mapped_moe_slots(const MoEConfig& config) {
    return config.dynamic_cache || !config.route_profile.empty();
}

std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost> costs, const MoEConfig& config) {
    const auto& path = config.route_profile;
    return moe_layer_heat(costs, std::filesystem::path(std::u8string(path.begin(), path.end())), config.dynamic_cache);
}

namespace {

// MoE layers must share one expert count for the unified global id space.
std::vector<int> uniform_moe_layers(std::span<const MoeLayerCost> costs, int* experts_per_layer) {
    std::vector<int> layers;
    int experts = 0;
    for (size_t i = 0; i < costs.size(); ++i) {
        if (!costs[i].experts) continue;
        if (!experts) experts = costs[i].experts;
        else if (costs[i].experts != experts) return {};
        layers.push_back(static_cast<int>(i));
    }
    if (experts_per_layer) *experts_per_layer = experts;
    return layers;
}

std::filesystem::path utf8_fs_path(const std::string& path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

std::string existing_prefetch_section(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::string line, section;
    if (!std::getline(input, line) || !line.starts_with("FUSIONRT-FPROF ")) return {};
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "heat") break;
        if (line.starts_with("prefetch-v1 ") || (!section.empty() && line.starts_with("prefetch-row ")))
            section.append(line).push_back('\n');
    }
    return section;
}

// Rebuilds per-layer MoeLayerHeat from a saved .fprof profile. Returns an empty
// vector when the profile is absent, unreadable or sized for another model.
std::vector<MoeLayerHeat> fprof_layer_heat(const std::vector<MoeLayerCost>& costs,
                                           const std::vector<int>& moe_layers, int experts_per_layer,
                                           const std::string& path) {
    if (path.empty() || experts_per_layer <= 0 || moe_layers.empty()) return {};
    GlobalExpertArena::Config arena_config{};
    arena_config.num_layers = static_cast<int>(moe_layers.size());
    arena_config.experts_per_layer = experts_per_layer;
    arena_config.l1_slots = experts_per_layer;
    GlobalExpertArena arena(arena_config);
    if (!arena.load_fprof(utf8_fs_path(path))) return {};
    std::vector<MoeLayerHeat> result;
    result.reserve(costs.size());
    std::vector<double> heat(static_cast<size_t>(experts_per_layer));
    for (size_t i = 0; i < costs.size(); ++i) {
        const auto it = std::find(moe_layers.begin(), moe_layers.end(), static_cast<int>(i));
        if (it == moe_layers.end()) {
            result.emplace_back(std::span<const double>{});
            continue;
        }
        const int layer = static_cast<int>(it - moe_layers.begin());
        for (int expert = 0; expert < experts_per_layer; ++expert)
            heat[static_cast<size_t>(expert)] = arena.heat(GlobalExpertArena::global_id(layer, expert, experts_per_layer));
        result.emplace_back(heat);
    }
    return result;
}

}  // namespace

namespace {

std::shared_ptr<GlobalExpertArena> build_placement_arena(
    const MoEConfig& config, std::span<const MoeLayerCost> costs, std::span<const MoeLayerHeat> heat,
    std::span<const int> moe_layer_ids, int experts_per_layer, std::span<const int> placements,
    int experts_gpu, std::span<const std::vector<int32_t>> ranked_experts, const GlobalExpertArena* fprof_prior_arena,
    bool persist_heat_profile, bool readonly_host_source, size_t reclaimable_raw_heap,
    size_t offloaded_embedding_bytes, CudaPlacementReport& report) {
    GlobalExpertArena::Config arena_config{};
    arena_config.num_layers = static_cast<int>(moe_layer_ids.size());
    arena_config.experts_per_layer = experts_per_layer;
    arena_config.l1_slots = experts_gpu;
    // push_recent() records every routed expert per layer (top_k * num_layers per token),
    // so size the window in token-steps (32 tokens) rather than raw pushes.
    const int top_k = std::max(1, config.top_k);
    arena_config.recent_window = std::max(64, arena_config.num_layers * top_k * 32);
    arena_config.swap_margin = 1.25;
    GlobalExpertArena arena(arena_config);
    std::vector<int32_t> resident;
    resident.reserve(static_cast<size_t>(experts_gpu));
    for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
        const int count = std::min(placements[moe_layer_ids[a]], experts_per_layer);
        const auto& layer_heat = heat.size() == costs.size() ? &heat[moe_layer_ids[a]] : nullptr;
        const bool ranked = layer_heat &&
            layer_heat->ranked_experts.size() == static_cast<size_t>(experts_per_layer);
        const auto* choice_ranked = (!ranked && moe_layer_ids[a] < ranked_experts.size() &&
            ranked_experts[moe_layer_ids[a]].size() == static_cast<size_t>(experts_per_layer))
            ? &ranked_experts[moe_layer_ids[a]]
            : nullptr;
        for (int r = 0; r < count; ++r) {
            const int expert = ranked ? layer_heat->ranked_experts[r]
                : (choice_ranked ? (*choice_ranked)[static_cast<size_t>(r)] : r);
            resident.push_back(GlobalExpertArena::global_id(static_cast<int>(a), expert, experts_per_layer));
        }
    }
    if (resident.size() == static_cast<size_t>(experts_gpu) && arena.set_resident(resident) &&
        arena.check_invariants(nullptr)) {
        if (fprof_prior_arena) {
            // Normalize loaded prior heats so the L1 boundary slot starts around 2.0
            // regardless of calibration length, allowing new domains to adapt while
            // shielding stable residents behind swap_margin.
            std::vector<double> all_prior;
            all_prior.reserve(moe_layer_ids.size() * static_cast<size_t>(experts_per_layer));
            double max_prior = 0.0;
            for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                for (int e = 0; e < experts_per_layer; ++e) {
                    const double h = fprof_prior_arena->heat(
                        GlobalExpertArena::global_id(static_cast<int>(a), e, experts_per_layer));
                    all_prior.push_back(h);
                    max_prior = std::max(max_prior, h);
                }
            }
            double scale = 1.0;
            if (experts_gpu > 0 && static_cast<size_t>(experts_gpu) <= all_prior.size()) {
                const size_t nth = static_cast<size_t>(experts_gpu - 1);
                std::nth_element(all_prior.begin(), all_prior.begin() + nth, all_prior.end(),
                                 [](double x, double y) { return x > y; });
                const double prior_boundary = all_prior[nth];
                if (prior_boundary > 0.0) scale = 2.0 / prior_boundary;
                else if (max_prior > 0.0) scale = 8.0 / max_prior;
            } else if (max_prior > 0.0) {
                scale = 8.0 / max_prior;
            }
            std::vector<double> raw_heat(static_cast<size_t>(experts_per_layer));
            for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                for (int e = 0; e < experts_per_layer; ++e) {
                    const double h = fprof_prior_arena->heat(
                        GlobalExpertArena::global_id(static_cast<int>(a), e, experts_per_layer));
                    raw_heat[static_cast<size_t>(e)] = std::min(32.0, h * scale);
                }
                arena.set_heat(static_cast<int>(a), raw_heat);
            }
        } else if (heat.size() == costs.size()) {
            std::vector<double> frequencies(static_cast<size_t>(experts_per_layer));
            for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
                const auto& layer_heat = heat[moe_layer_ids[a]];
                if (layer_heat.ranked_experts.size() != static_cast<size_t>(experts_per_layer)) continue;
                for (int r = 0; r < experts_per_layer; ++r)
                    frequencies[layer_heat.ranked_experts[r]] =
                        layer_heat.cumulative_hits[r + 1] - layer_heat.cumulative_hits[r];
                arena.set_heat(static_cast<int>(a), frequencies);
            }
        }
        size_t l2_bytes = 0;
        size_t max_unit = 0;
        for (size_t a = 0; a < moe_layer_ids.size(); ++a) {
            const auto& cost = costs[moe_layer_ids[a]];
            const int cold = experts_per_layer - std::min(placements[moe_layer_ids[a]], experts_per_layer);
            size_t unit = 0;
            for (const auto bytes : cost.expert_tensor_bytes) unit += (bytes + 255) & ~size_t{255};
            max_unit = std::max(max_unit, unit);
            l2_bytes += unit * static_cast<size_t>(std::max(0, cold));
        }
        const size_t raw_host_avail = query_host_available_memory_bytes() + reclaimable_raw_heap;
        const size_t host_avail = raw_host_avail - std::min(raw_host_avail, offloaded_embedding_bytes);
        if (readonly_host_source) {
            // The mmap owns every CPU expert; the only pinned weight bytes
            // belong to the model-wide staging cache, not the complement.
            report.expert_ssd_spill_bytes = l2_bytes;
        } else if (host_avail > 0) {
            const size_t ram_reserve = static_cast<size_t>(std::max(0, config.ram_reserve_mib)) << 20;
            const size_t usable = host_avail - std::min(host_avail, ram_reserve);
            // Allow page-locking up to 80% of usable host RAM for the L2 expert complement
            // plus small exchange spare slots when available (avoiding arbitrary 3 GiB caps).
            const auto pins = cuda_pinned_host_usage();
            const size_t pin_headroom = pins.limit_bytes - pins.reserved_bytes;
            // Capacity for decode bridge, session pages and loaders is not
            // part of the legacy L2 complement.
            constexpr size_t other_host_pins = size_t{512} << 20;
            const size_t pinned_cap = std::min(usable - usable / 5,
                pin_headroom - std::min(pin_headroom, other_host_pins));
            const size_t spare = size_t{32} * max_unit;
            report.l2_pinned_bytes = std::min(l2_bytes + spare, pinned_cap);
            report.l2_pageable_bytes = std::min(l2_bytes, usable) - std::min(l2_bytes, report.l2_pinned_bytes);
            report.expert_ssd_spill_bytes = l2_bytes - std::min(l2_bytes, usable);
        } else {
            report.l2_pageable_bytes = l2_bytes;
        }
        report.moe_global_arena = true;
        report.l1_expert_slots = arena.l1_slots();
        report.l2_expert_slots = arena.l2_slots();
        if (persist_heat_profile && !config.heat_profile.empty() &&
            !config.route_profile.empty()) {
            const auto path = utf8_fs_path(config.heat_profile);
            const auto prefetch = existing_prefetch_section(path);
            if (arena.save_fprof(path, prefetch))
                std::clog << "MoE global arena saved fprof " << config.heat_profile << '\n';
            else
                std::clog << "MoE global arena could not write fprof " << config.heat_profile << '\n';
        }
        std::clog << "MoE global arena l1_slots=" << report.l1_expert_slots
                  << " l2_slots=" << report.l2_expert_slots << " l2_bytes=" << l2_bytes
                  << " l2_pinned_bytes=" << report.l2_pinned_bytes
                  << " l2_pageable_bytes=" << report.l2_pageable_bytes
                  << " expert_ssd_spill_bytes=" << report.expert_ssd_spill_bytes << '\n';
        return std::make_shared<GlobalExpertArena>(std::move(arena));
    }
    std::clog << "MoE global arena fallback: slot table failed validation, keeping per-layer placement\n";
    return {};
}

}  // namespace
