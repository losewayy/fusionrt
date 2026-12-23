#include "test_support.h"
#include "test_sam_draft_support.h"
#include "../src/models/cuda_executor.h"
#include "../src/models/cuda_graph_prefix.h"
#include "../src/models/cuda_memory_budget.h"
#include "../src/models/cuda_moe_pool.h"
#include "../src/models/cuda_session.h"
#include "../src/models/cuda_weights.h"
#include "../src/models/multimodal_positions.h"
#include "../src/models/vision_cache.h"
#include "../src/core/batch_sampling.h"
#include "../src/core/unified_cost_planner.h"
#include "../src/cuda/sequence/qsa_attention.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <bit>
#include "../src/models/cuda_dflash2.h"
#include "test_qwen4_checkpoints.h"

namespace fusionrt {

void CudaReviewTestAccess::verify_archives(FusionModel& model, size_t count, int shared_tokens) {
    const auto& manager = *model.sessions_;
    if (manager.archived_slots_.size() != count) throw std::runtime_error("Expected " + std::to_string(count) +
        " CUDA archives, got " + std::to_string(manager.archived_slots_.size()));
    for (const auto& entry : manager.archived_slots_) {
        bool saw_anchor = false, saw_prompt = false;
        for (size_t i = 0; i + 1 < entry.checkpoints.size(); ++i) {
            const auto& c = entry.checkpoints[i];
            bool& seen = c.pinned ? saw_anchor : saw_prompt;
            if (seen || c.tokens >= entry.checkpoints[i + 1].tokens || (!c.pinned && !c.snapshot->logits_bytes))
                throw std::runtime_error("Archive retained duplicate boundaries or incidental checkpoints");
            seen = true;
        }
        for (const auto& checkpoint : entry.checkpoints)
            if (checkpoint.snapshot->data || checkpoint.snapshot->pinned_host)
                throw std::runtime_error("Archive checkpoint retained device or pinned memory");
        if (shared_tokens && manager.cuda_kv_pool_.spilled_pages(entry.pages, shared_tokens))
            throw std::runtime_error("Shared CUDA prefix was spilled");
        if (!shared_tokens && manager.cuda_kv_pool_.spilled_pages(entry.pages,
                static_cast<int>(entry.cached_tokens.size())) !=
                (static_cast<int>(entry.cached_tokens.size()) + kKvPageTokens - 1) / kKvPageTokens)
            throw std::runtime_error("Orphaned archive pages stayed in VRAM");
    }
}

bool CudaReviewTestAccess::has_archive(FusionModel& model, const std::vector<int32_t>& expected) {
    return std::ranges::any_of(model.sessions_->archived_slots_, [&](const auto& entry) {
        return entry.cached_tokens.size() >= expected.size() &&
            std::equal(expected.begin(), expected.end(), entry.cached_tokens.begin());
    });
}

void CudaReviewTestAccess::verify_archive_budget(CudaContext& ctx, FusionModel& model, int prompt_tokens) {
    auto& manager = *model.sessions_;
    auto& slot = manager.active();
    const auto latest = static_cast<int>(slot.cached_tokens.size());
    if (latest <= prompt_tokens) throw std::runtime_error("Expected a generated continuation");
    const auto saved_budget = manager.cuda_kv_pool_.checkpoints().target;
    const auto find = [&](int tokens) -> auto& {
        for (auto& c : slot.checkpoints) if (c.tokens == tokens) return c;
        throw std::runtime_error("Missing prompt or continuation checkpoint");
    };
    auto& prompt = find(prompt_tokens);
    if (!prompt.snapshot->logits_bytes || !prompt.snapshot->data)
        throw std::runtime_error("Expected device prompt logits");
    const auto& last = *find(latest).snapshot;
    manager.cuda_kv_pool_.checkpoints().target = manager.cuda_kv_pool_.checkpoints().used() +
        (last.data ? last.total_bytes() : 0);
    std::vector<CudaSessionManager::GdnCheckpoint> selected;
    if (!manager.prune_and_demote_archive_checkpoints(ctx, slot, false, selected) ||
        selected.size() != 1 || selected.front().tokens != latest || !prompt.snapshot->data ||
        manager.cuda_kv_pool_.checkpoints().used() > manager.cuda_kv_pool_.checkpoints().target)
        throw std::runtime_error("Optional prompt displaced a required continuation");
    manager.cuda_kv_pool_.checkpoints().target = saved_budget;
}

bool CudaReviewTestAccess::demote_archive(FusionModel& model) {
    const auto& manager = *model.sessions_;
    return model.sessions_->demote_archive_snapshot() &&
        std::ranges::any_of(manager.archived_slots_, [](const auto& archive) {
            return std::ranges::any_of(archive.checkpoints, [](const auto& c) { return c.snapshot->on_nvme(); });
        });
}

VmmElasticKv* CudaReviewTestAccess::expand_qsa_for_test(CudaContext& ctx, FusionModel& model) {
    if (!VmmElasticKv::is_supported(ctx.info().device_id)) return nullptr;
    // Keep the tiny fixture's real keys but simulate an earlier long turn
    // using driver-backed pages. No need to prefill a million synthetic rows.
    auto& manager = *model.sessions_;
    auto& slot = manager.active();
    auto& index = slot.qwen4exp.qsa.at(0);
    const auto row = static_cast<size_t>(index.pooled_k.shape[1]) * sizeof(float);
    auto bank = std::make_shared<VmmElasticKv>();
    VmmElasticKv::Config config;
    config.cell_bytes = row;
    config.initial_cells = config.fixed_cells = static_cast<int>(index.pooled_k.shape[0]);
    config.max_cells = static_cast<int>((size_t{16} << 20) / row);
    config.device = ctx.info().device_id;
    if (!bank->init(config)) throw std::runtime_error(bank->status());
    const auto base = bank->backed_bytes();
    int checks = 0;
    index.pooled_k_vmm = bank;
    manager.ensure_qsa_backing(slot, config.max_cells, [&](size_t, bool) { ++checks; });
    if (checks != 1 || bank->backed_bytes() <= base || bank->backing_for_cells(0) != base)
        throw std::runtime_error("QSA side state did not share the KV growth and fixed backing contract");
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(bank->base(), index.pooled_k.ptr(), index.pooled_k.nbytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    ctx.synchronize();
    index.pooled_k.data = bank->base();
    const auto full = bank->backed_bytes();
    auto checkpoints = std::exchange(slot.checkpoints, {});
    manager.trim_sleeping_qsa(slot);
    slot.checkpoints = std::move(checkpoints);
    if (bank->backed_bytes() > full || bank->backed_cells() < manager.qsa_cells(slot.qwen4exp.committed_tokens) ||
        !slot.qwen4exp.committed_tokens)
        throw std::runtime_error("Sleeping without a checkpoint lost the live QSA state");
    if (!bank->ensure_cells(config.max_cells)) throw std::runtime_error(bank->status());
    return bank.get();
}

void CudaReviewTestAccess::reject_incomplete_qwen4_checkpoint(
    CudaContext& ctx, FusionModel& model, const std::vector<int32_t>& prefix,
    std::span<const InputEmbedding> embeds) {
    auto& sessions = *model.sessions_;
    const auto images = model.executor_->prefix_images(ctx, embeds);
    // Start with a real longer prefix; shortening it must never select a damaged checkpoint.
    auto& slot = sessions.active();
    auto incomplete = std::make_shared<CudaSessionManager::GdnSnapshot>();
    incomplete->ssm_bytes = slot.ssm_bytes;
    slot.checkpoints = {{static_cast<int>(prefix.size()), std::move(incomplete)}};
    if (sessions.prepare_prefix(ctx, prefix, true, CudaSessionManager::PrefixOutput::state_only,
                                {}, nullptr, true, images).length != 0)
        throw std::runtime_error("An incomplete Qwen4Exp checkpoint counted as a prefix hit");

    // Verify a checkpoint with qsa_tail_rope but neither qsa_pooled nor qsa_pooled_live is rejected.
    if (!slot.qwen4exp.qsa.empty() && static_cast<int>(prefix.size()) >= model.config().qwen4exp.qsa_block_tokens) {
        auto missing_pooled = std::make_shared<CudaSessionManager::GdnSnapshot>();
        missing_pooled->ssm_bytes = slot.ssm_bytes;
        missing_pooled->qsa_tail_rope.resize(slot.qwen4exp.qsa.size());
        missing_pooled->qsa_bytes = sessions.qsa_tail_checkpoint_bytes(
            slot, static_cast<int>(prefix.size()), slot.qwen4exp.qsa.size());
        missing_pooled->pageable_host.resize(missing_pooled->payload_bytes());
        slot.checkpoints = {{static_cast<int>(prefix.size()), missing_pooled}};
        if (sessions.checkpoint_complete(slot, slot.checkpoints.back(), false, false))
            throw std::runtime_error("Checkpoint missing both qsa_pooled and qsa_pooled_live passed validation");
        missing_pooled->qsa_pooled_live = true;
        if (sessions.checkpoint_complete(slot, slot.checkpoints.back(), false, true))
            throw std::runtime_error("Live-only QSA checkpoint passed archive validation");
    }

    // Verify rollback_to_prefix failure truncates KV pages to 0 and clears committed_tokens.
    sessions.ensure_cuda_kv(ctx, 0, static_cast<int>(prefix.size()));
    slot.qwen4exp.committed_tokens = static_cast<int>(prefix.size());
    slot.checkpoints.clear();
    if (sessions.rollback_to_prefix(ctx, prefix, static_cast<int>(prefix.size()), true, images))
        throw std::runtime_error("rollback_to_prefix succeeded without a valid checkpoint");
    if (sessions.cuda_kv_pool_.pages() != 0 || slot.qwen4exp.committed_tokens != 0)
        throw std::runtime_error("rollback_to_prefix failure leaked KV pages or left stale committed_tokens");

    // Verify release_lease(false) clears committed_tokens even without VMM shrinking.
    const auto leased = sessions.try_lease(static_cast<int>(prefix.size()), prefix, images);
    if (!leased) throw std::runtime_error("Failed to acquire lease for clear_slot_state check");
    sessions.select_slot(*leased);
    sessions.active().qwen4exp.committed_tokens = static_cast<int>(prefix.size());
    sessions.release_lease(*leased, false);
    if (sessions.active().qwen4exp.committed_tokens != 0 || sessions.cuda_kv_pool_.pages() != 0)
        throw std::runtime_error("release_lease(false) left stale committed_tokens or KV pages");

    // Verify pinned archived snapshots can also be demoted to NVMe under host pressure.
    const test::TestTempDirectory pin_nvme("pin-archive-nvme");
    const auto saved_target = sessions.cuda_kv_pool_.checkpoints().target;
    sessions.cuda_kv_pool_.checkpoints().target = std::max(saved_target, size_t{4096});
    sessions.configure_nvme_kv(size_t{4} << 20, pin_nvme.dir);
    auto pinned_snap = std::make_shared<CudaSessionManager::GdnSnapshot>();
    constexpr size_t pin_bytes = 256;
    uint8_t* raw_pin = nullptr;
    if (cuda_host_alloc(&raw_pin, pin_bytes) == cudaSuccess) {
        pinned_snap->pinned_host.reset(raw_pin);
        std::memset(raw_pin, 0x5a, pin_bytes);
        pinned_snap->ssm_bytes = pin_bytes;
        pinned_snap->host_ticket = sessions.reserve_host_snapshot(pin_bytes);
        if (!pinned_snap->host_ticket) throw std::runtime_error("Failed to reserve ticket for pinned demote test");
        pinned_snap->host_ticket->pin(pin_bytes);
        CudaSessionManager::ArchivedSlot archived;
        archived.cached_tokens = prefix;
        archived.checkpoints.push_back({static_cast<int>(prefix.size()), pinned_snap, true});
        archived.last_used = 1;
        sessions.archived_slots_.push_back(std::move(archived));
        const bool demoted = sessions.demote_archive_snapshot();
        const bool ok = demoted && pinned_snap->on_nvme() && !pinned_snap->pinned_host;
        sessions.clear_archived_slot();
        sessions.cuda_kv_pool_.checkpoints().target = saved_target;
        if (!ok) throw std::runtime_error("demote_archive_snapshot failed to demote pinned archive snapshot to NVMe");
    } else {
        (void)cudaGetLastError();
        sessions.cuda_kv_pool_.checkpoints().target = saved_target;
    }
}

decltype(CudaKvPool::allocate_)& CudaReviewTestAccess::allocator(FusionModel& model) {
    return model.sessions_->cuda_kv_pool_.allocate_;
}
CudaReviewTestAccess::CheckpointAllocator& CudaReviewTestAccess::checkpoint_allocator(FusionModel& model) {
    return model.sessions_->allocate_checkpoint_;
}
size_t& CudaReviewTestAccess::checkpoint_reserve_override(FusionModel& model) {
    return model.sessions_->checkpoint_vram_reserve_override_;
}
size_t& CudaReviewTestAccess::checkpoint_host_budget(FusionModel& model) {
    return model.sessions_->cuda_kv_pool_.checkpoints().target;
}
void CudaReviewTestAccess::set_kv_available_bytes(FusionModel& model, size_t bytes) {
    model.sessions_->cuda_kv_pool_.available_host_ = [bytes] { return bytes; };
}
void CudaReviewTestAccess::verify_checkpoint_lease_credit(FusionModel& model) {
    auto& manager = *model.sessions_;
    auto& pool = manager.cuda_kv_pool_;
    auto& credit = pool.checkpoints();
    const size_t page = manager.cuda_kv_page_bytes();
    if (!page || !manager.needs_checkpoint()) throw std::runtime_error("Missing hybrid lease fixture");
    {
        // Exercise the live eviction policy without allocating a million-token KV.
        using Manager = CudaSessionManager;
        Manager::CudaSession history;
        auto& entries = history.checkpoints;
        auto append = [&](int t) {
            auto victim = manager.checkpoint_victim(history, t);
            if (victim != entries.end()) entries.erase(victim);
            entries.push_back({t, std::make_shared<Manager::GdnSnapshot>(), false, Manager::CheckpointKind::prompt});
        };
        constexpr int end = 1 << 20;
        size_t expected = 1;
        for (int distance = end / 2; distance >= kKvPageTokens; distance /= 2) {
            append(end - distance);
            ++expected;
        }
        append(end);
        if (entries.size() != expected || entries.front().tokens != end / 2)
            throw std::runtime_error("Sparse page-scale rollback boundaries lost on a long history");
        constexpr unsigned span = 256;
        for (int start : {64, end - static_cast<int>(span)}) {
            entries.clear();
            for (int t = start; t <= start + static_cast<int>(span); t += 4) append(t);
            if (entries.size() > std::bit_width(span) + 2u || entries.front().tokens != start ||
                !std::ranges::any_of(entries, [start](const auto& e) { return e.tokens == start + 224; }))
                throw std::runtime_error("Dense appends crowded out the root or a recent rollback scale");
        }
        entries.clear();
        for (int t : {100, 200, 300, 400}) {
            append(t);
            auto& state = *entries.back().snapshot;
            state.ssm_bytes = t == 200 ? 4 : 1;
            state.pageable_host.resize(state.ssm_bytes);
        }
        // Equal replay loss. One large private eviction suffices; a shared
        // reference does not free its bytes. Keep the prompt and MTP boundary.
        if (manager.checkpoint_victim(history, 0, 4) != entries.begin() + 1)
            throw std::runtime_error("Host pressure ignored reclaimable snapshot bytes");
        const auto shared = entries[1].snapshot;
        history.mtp_kv_valid_len = 100;
        if (manager.checkpoint_victim(history, 0, 4) != entries.begin() + 2)
            throw std::runtime_error("Shared or MTP snapshot displaced a privately releasable row");
    }
    // A hard pin limit of zero must not prohibit pageable prompt rollback.
    // Use byte-sized accounting to exercise the real allocation path with
    // no dependency on the test host's memory pressure.
    manager.set_kv_host_budget_bytes(0);
    credit.target = 1;
    credit.pageable_spare = 1;
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    if (manager.reserve_host_snapshot(2))
        throw std::runtime_error("Explicit host settings used automatic checkpoint slack");
    manager.enable_adaptive_host_budget(true);
    set_kv_available_bytes(model, 0);
    if (manager.reserve_host_snapshot(2))
        throw std::runtime_error("A large pageable checkpoint ignored live RAM pressure");
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    {
        CudaSessionManager::GdnSnapshot snap;
        snap.ssm_bytes = 2;
        if (manager.allocate_host_checkpoint(snap, &manager.active()) ||
            manager.reserve_host_snapshot(3))
            throw std::runtime_error("Optional or oversized checkpoint consumed unassigned RAM");
        if (!manager.allocate_host_checkpoint(snap, &manager.active(), 1) || snap.pageable_host.size() != 2 ||
            credit.pinned() || credit.borrowed() || credit.used() != 2 || pool.host_capacity_bytes())
            throw std::runtime_error("Required checkpoint failed with free RAM and no host KV pins");
    }
    if (credit.used()) throw std::runtime_error("Pageable snapshot charge did not retire");
    // R315 Review #3: failed rollover reservation must preserve the existing intermediate checkpoint.
    {
        auto& active_slot = manager.active();
        const auto saved_checkpoints = std::exchange(active_slot.checkpoints, {});
        const auto saved_target = credit.target;
        const auto saved_spare = credit.pageable_spare;
        credit.target = 4;
        credit.pageable_spare = 0;
        set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
        auto existing = std::make_shared<CudaSessionManager::GdnSnapshot>();
        existing->ssm_bytes = 4;
        if (!manager.allocate_host_checkpoint(*existing, &active_slot, 0))
            throw std::runtime_error("Failed to seed intermediate checkpoint for rollover test");
        active_slot.checkpoints.push_back({10, std::move(existing), false, CudaSessionManager::CheckpointKind::intermediate});
        CudaSessionManager::GdnSnapshot oversized;
        oversized.ssm_bytes = 5;  // exceeds limit (4) even after rolling victim (4)
        if (manager.allocate_host_checkpoint(oversized, &active_slot, 20))
            throw std::runtime_error("Oversized replacement checkpoint must fail rollover");
        if (active_slot.checkpoints.size() != 1 || active_slot.checkpoints.front().tokens != 10 ||
            !active_slot.checkpoints.front().snapshot->on_host())
            throw std::runtime_error("Failed rollover must preserve existing intermediate checkpoint intact");
        // Fitting replacement rolls the intermediate checkpoint cleanly after reserve+alloc succeed.
        CudaSessionManager::GdnSnapshot fitting;
        fitting.ssm_bytes = 4;
        if (!manager.allocate_host_checkpoint(fitting, &active_slot, 20))
            throw std::runtime_error("Fitting prompt replacement must roll intermediate checkpoint");
        if (!active_slot.checkpoints.empty())
            throw std::runtime_error("Successful prompt rollover must erase the rolled intermediate checkpoint");
        active_slot.checkpoints = saved_checkpoints;
        credit.target = saved_target;
        credit.pageable_spare = saved_spare;
    }
    // GlobalExpertArena dual-layer episode-normalized conjugate estimator (zero magic constants).
    // Covers 5 scenarios: homogeneous shock & length invariance, steady workload,
    // permanent P->Q shift (uniform low-peak Q), periodic A<->B alternation, and
    // cold start + .fprof episodes round-trip / legacy backward compatibility.
    {
        // Scenario 1: Homogeneous 1M-scale shock (130,000 tile=8 steps) and length invariance (1K vs 1M).
        auto run_shock = [](int steps) {
            GlobalExpertArena::Config cfg{};
            cfg.num_layers = 1;
            cfg.experts_per_layer = 4;
            cfg.l1_slots = 2;
            cfg.decay = 0.85;
            cfg.swap_decay = 0.99;
            GlobalExpertArena arena(cfg);
            const std::array<double, 4> prior{10.0, 8.0, 0.0, 0.0};
            arena.set_heat(0, prior);
            const std::array<int32_t, 8> mono_tile{2, 2, 2, 2, 2, 2, 2, 2};
            for (int step = 0; step < steps; ++step) {
                arena.observe_step_decay();
                arena.observe_layer_routes(0, mono_tile);
            }
            arena.finish_episode();
            return arena;
        };
        const GlobalExpertArena shock_1k = run_shock(1000);
        const GlobalExpertArena shock_1m = run_shock(130000);
        if (!(shock_1m.placement_heat(0) > 2.0 * shock_1m.placement_heat(2) &&
              shock_1m.placement_heat(1) > 2.0 * shock_1m.placement_heat(2) &&
              shock_1m.placement_heat(2) > shock_1m.placement_heat(3))) {
            throw std::runtime_error("Scenario 1 failed: core prior experts must survive 130k tile=8 homogeneous shock");
        }
        if (std::abs(shock_1k.prior_episodes() - shock_1m.prior_episodes()) > 1e-3) {
            throw std::runtime_error("Scenario 1 failed: prior_episodes not length-invariant between 1K and 1M steps");
        }
        for (int32_t gid = 0; gid < 4; ++gid) {
            if (std::abs(shock_1k.slow_prob(gid) - shock_1m.slow_prob(gid)) > 1e-3 ||
                std::abs(shock_1k.placement_heat(gid) - shock_1m.placement_heat(gid)) > 1e-2) {
                throw std::runtime_error("Scenario 1 failed: posterior shifted differently for 1K vs 1M homogeneous input");
            }
        }
    }
    {
        // Scenario 2: Steady workload (multi-episode variable-length sampling).
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 1;
        cfg.experts_per_layer = 8;
        cfg.l1_slots = 4;
        cfg.decay = 0.85;
        cfg.swap_decay = 0.96;
        cfg.recent_window = 64;
        cfg.recent_min = 2;
        cfg.swap_margin = 1.25;
        GlobalExpertArena arena(cfg);
        const std::array<double, 8> p_true{0.35, 0.25, 0.20, 0.12, 0.05, 0.02, 0.01, 0.0};
        std::mt19937 rng(42);
        std::discrete_distribution<int32_t> dist(p_true.begin(), p_true.end());
        std::array<double, 8> ewma{};
        double arena_l1_sum = 0.0;
        double ewma_l1_sum = 0.0;
        int measured_eps = 0;
        uint64_t late_swaps = 0;
        for (int ep = 0; ep < 24; ++ep) {
            const int ep_len = (ep % 2 == 0) ? 40 : 400;
            for (int step = 0; step < ep_len; ++step) {
                const std::array<int32_t, 1> r{dist(rng)};
                arena.observe_step_decay();
                arena.observe_layer_routes(0, r);
                for (double& v : ewma) v *= cfg.swap_decay;
                ewma[static_cast<size_t>(r[0])] += 1.0;
                if (ep >= 12) {
                    for (const auto& op : arena.plan_swaps(2)) {
                        if (arena.commit_swap(op)) ++late_swaps;
                    }
                }
            }
            arena.finish_episode();
            if (ep == 11) {
                std::vector<int32_t> order(8);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                    return arena.placement_heat(a) > arena.placement_heat(b);
                });
                if (!arena.set_resident(std::span<const int32_t>(order.data(), 4))) {
                    throw std::runtime_error("Scenario 2 setup failed: set_resident top-4 placement_heat");
                }
            }
            if (ep >= 12) {
                const double ewma_sum = std::accumulate(ewma.begin(), ewma.end(), 0.0);
                double l1_a = 0.0, l1_e = 0.0;
                for (int e = 0; e < 8; ++e) {
                    l1_a += std::abs(arena.slow_prob(e) - p_true[static_cast<size_t>(e)]);
                    l1_e += std::abs((ewma_sum > 0.0 ? ewma[static_cast<size_t>(e)] / ewma_sum : 0.0) -
                                     p_true[static_cast<size_t>(e)]);
                }
                arena_l1_sum += l1_a;
                ewma_l1_sum += l1_e;
                ++measured_eps;
            }
        }
        if (!(arena_l1_sum / measured_eps < ewma_l1_sum / measured_eps)) {
            throw std::runtime_error("Scenario 2 failed: conjugate estimator L1 error must beat pure fast EWMA");
        }
        if (late_swaps != 0) {
            throw std::runtime_error("Scenario 2 failed: L1 resident set thrashed under steady workload");
        }
    }
    {
        // Scenario 3: Permanent shift P -> Q where Q is uniform/low-peak (deadlocked under old 0.25 floor).
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 1;
        cfg.experts_per_layer = 8;
        cfg.l1_slots = 6;
        cfg.decay = 0.85;
        cfg.swap_decay = 0.99;
        cfg.recent_window = 64;
        cfg.recent_min = 1;
        cfg.swap_margin = 1.25;
        GlobalExpertArena arena(cfg);
        const std::array<double, 8> prior_p{50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        arena.set_heat(0, prior_p);
        const std::array<int32_t, 6> init_res{0, 1, 2, 3, 4, 5};
        if (!arena.set_resident(init_res)) {
            throw std::runtime_error("Scenario 3 setup failed: set_resident");
        }
        const std::array<int32_t, 6> q_routes{2, 3, 4, 5, 6, 7};
        for (int ep = 0; ep < 16; ++ep) {
            for (int step = 0; step < 200; ++step) {
                arena.observe_step_decay();
                arena.observe_layer_routes(0, q_routes);
                for (const auto& op : arena.plan_swaps(2)) (void)arena.commit_swap(op);
            }
            arena.finish_episode();
            for (const auto& op : arena.plan_swaps(2)) (void)arena.commit_swap(op);
        }
        int dead_p_residents = 0;
        if (arena.l1_slot(0) >= 0) ++dead_p_residents;
        if (arena.l1_slot(1) >= 0) ++dead_p_residents;
        if (dead_p_residents != 0) {
            throw std::runtime_error("Scenario 3 failed: old P experts remained deadlocked in L1 after P->Q shift");
        }
        if (!(arena.slow_prob(0) < 0.02 && arena.slow_prob(1) < 0.02)) {
            throw std::runtime_error("Scenario 3 failed: old P expert weights did not decay near zero");
        }
        for (int32_t gid = 2; gid < 8; ++gid) {
            if (!(arena.slow_prob(gid) > 0.15 && arena.l1_slot(gid) >= 0)) {
                throw std::runtime_error("Scenario 3 failed: uniform Q experts did not take over L1");
            }
        }
    }
    {
        // Scenario 4: Periodic alternating workload A <-> B.
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 1;
        cfg.experts_per_layer = 4;
        cfg.l1_slots = 2;
        cfg.decay = 0.85;
        cfg.swap_decay = 0.99;
        cfg.recent_min = 1;
        GlobalExpertArena arena(cfg);
        const std::array<int32_t, 2> phase_a{0, 1};
        const std::array<int32_t, 2> phase_b{0, 2};
        for (int ep = 0; ep < 16; ++ep) {
            const auto& routes = (ep % 2 == 0) ? phase_a : phase_b;
            for (int step = 0; step < 200; ++step) {
                arena.observe_step_decay();
                arena.observe_layer_routes(0, routes);
            }
            arena.finish_episode();
        }
        if (!(arena.slow_prob(0) > 0.48 &&
              arena.slow_prob(1) > 0.20 &&
              arena.slow_prob(2) > 0.20 &&
              std::abs(arena.slow_prob(1) - arena.slow_prob(2)) < 0.05 &&
              arena.slow_prob(3) == 0.0)) {
            throw std::runtime_error("Scenario 4 failed: A<->B alternation must rank shared #1 and balance A/B");
        }
        // Within an active B phase, fast EWMA grants short-term preference to B over A.
        for (int step = 0; step < 200; ++step) {
            arena.observe_step_decay();
            arena.observe_layer_routes(0, phase_b);
        }
        if (!(arena.placement_heat(0) > arena.placement_heat(2) &&
              arena.placement_heat(2) > arena.placement_heat(1))) {
            throw std::runtime_error("Scenario 4 failed: active phase fast EWMA must prefer current phase B");
        }
    }
    {
        // Scenario 5: Cold start without .fprof + .fprof episodes round-trip and legacy compatibility.
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 1;
        cfg.experts_per_layer = 4;
        cfg.l1_slots = 2;
        cfg.decay = 0.85;
        cfg.swap_decay = 0.99;
        GlobalExpertArena arena(cfg);
        if (arena.prior_episodes() != 0.0) {
            throw std::runtime_error("Scenario 5 setup failed: fresh arena must start with 0 prior episodes");
        }
        const std::array<int32_t, 8> bad_mono{3, 3, 3, 3, 3, 3, 3, 3};
        for (int step = 0; step < 1000; ++step) {
            arena.observe_step_decay();
            arena.observe_layer_routes(0, bad_mono);
        }
        arena.finish_episode();
        if (!(arena.prior_episodes() > 0.0 && arena.prior_episodes() <= 1.0)) {
            throw std::runtime_error("Scenario 5 failed: first cold-start shock must contribute at most 1.0 episode");
        }
        const std::array<int32_t, 2> normal_routes{0, 1};
        for (int ep = 0; ep < 8; ++ep) {
            for (int step = 0; step < 200; ++step) {
                arena.observe_step_decay();
                arena.observe_layer_routes(0, normal_routes);
            }
            arena.finish_episode();
        }
        if (!(arena.slow_prob(3) < 0.05 && arena.slow_prob(0) > 0.45 && arena.slow_prob(1) > 0.45)) {
            throw std::runtime_error("Scenario 5 failed: cold-start anomalous first prompt was not washed out");
        }

        // .fprof episodes round-trip and legacy file backward compatibility.
        struct TempFprof {
            std::filesystem::path path;
            ~TempFprof() {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        } modern{"test-arena-episodes.fprof"}, legacy{"test-arena-legacy.fprof"};
        if (!arena.save_fprof(modern.path)) {
            throw std::runtime_error("Scenario 5 failed: save_fprof with episodes");
        }
        {
            std::ifstream check_in(modern.path, std::ios::binary);
            std::string content((std::istreambuf_iterator<char>(check_in)), std::istreambuf_iterator<char>());
            if (content.find("episodes ") == std::string::npos) {
                throw std::runtime_error("Scenario 5 failed: saved .fprof missing episodes header");
            }
        }
        GlobalExpertArena loaded(cfg);
        if (!loaded.load_fprof(modern.path)) {
            throw std::runtime_error("Scenario 5 failed: load_fprof with episodes");
        }
        if (std::abs(loaded.prior_episodes() - arena.prior_episodes()) > 1e-9) {
            throw std::runtime_error("Scenario 5 failed: episodes round-trip mismatch");
        }
        for (int32_t gid = 0; gid < 4; ++gid) {
            if (std::abs(loaded.slow_prob(gid) - arena.slow_prob(gid)) > 1e-9) {
                throw std::runtime_error("Scenario 5 failed: slow_prob round-trip mismatch");
            }
        }
        {
            std::ofstream out(legacy.path, std::ios::binary);
            out << "FUSIONRT-FPROF 1\n"
                << "layers 1\n"
                << "experts 4\n"
                << "l1_slots 2\n"
                << "decay 0.85\n"
                << "observations 10\n"
                << "heat\n"
                << "0 10\n"
                << "1 8\n";
        }
        GlobalExpertArena legacy_loaded(cfg);
        if (!legacy_loaded.load_fprof(legacy.path)) {
            throw std::runtime_error("Scenario 5 failed: legacy .fprof without episodes must load");
        }
        const double expected_ep = 1.0 / (1.0 - cfg.decay);
        if (std::abs(legacy_loaded.prior_episodes() - expected_ep) > 1e-9) {
            throw std::runtime_error("Scenario 5 failed: legacy .fprof did not initialize prior_episodes from decay");
        }
    }
    {
        // Scenario 6: reorder_l1_range preserves invariants on valid permutations and rejects invalid inputs.
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 2;
        cfg.experts_per_layer = 4;
        cfg.l1_slots = 5;
        GlobalExpertArena arena(cfg);
        const std::vector<int32_t> before(arena.slot_to_expert().begin(), arena.slot_to_expert().end());
        const std::vector<int32_t> perm{before[4], before[2], before[3]};
        if (!arena.reorder_l1_range(2, 5, perm)) {
            throw std::runtime_error("Scenario 6 failed: valid reorder_l1_range rejected");
        }
        std::string err;
        if (!arena.check_invariants(&err)) {
            throw std::runtime_error("Scenario 6 failed: invariants broken after reorder_l1_range: " + err);
        }
        if (arena.slot_expert(0) != before[0] || arena.slot_expert(1) != before[1] ||
            arena.slot_expert(2) != perm[0] || arena.slot_expert(3) != perm[1] ||
            arena.slot_expert(4) != perm[2]) {
            throw std::runtime_error("Scenario 6 failed: unexpected slot layout after reorder_l1_range");
        }
        for (size_t i = 0; i < perm.size(); ++i) {
            if (arena.l1_slot(perm[i]) != static_cast<int32_t>(2 + i)) {
                throw std::runtime_error("Scenario 6 failed: slot_map mismatch after reorder_l1_range");
            }
        }
        // Empty range is a valid no-op.
        if (!arena.reorder_l1_range(2, 2, {})) {
            throw std::runtime_error("Scenario 6 failed: empty reorder_l1_range rejected");
        }
        // Reject out-of-bounds, wrong size, duplicate, outside-range resident, and non-resident gid.
        const std::vector<int32_t> after(arena.slot_to_expert().begin(), arena.slot_to_expert().end());
        const int32_t cold_gid = [&]() {
            for (int32_t g = 0; g < arena.total_experts(); ++g) {
                if (arena.l1_slot(g) < 0) return g;
            }
            return -1;
        }();
        const std::vector<int32_t> dup{after[2], after[2], after[4]};
        const std::vector<int32_t> wrong_range{after[0], after[3], after[4]};
        const std::vector<int32_t> with_cold{cold_gid, after[3], after[4]};
        const std::vector<int32_t> short_vec{after[2], after[3]};
        if (arena.reorder_l1_range(-1, 2, short_vec) ||
            arena.reorder_l1_range(2, 6, after) ||
            arena.reorder_l1_range(3, 2, {}) ||
            arena.reorder_l1_range(2, 5, short_vec) ||
            arena.reorder_l1_range(2, 5, dup) ||
            arena.reorder_l1_range(2, 5, wrong_range) ||
            arena.reorder_l1_range(2, 5, with_cold)) {
            throw std::runtime_error("Scenario 6 failed: invalid reorder_l1_range accepted");
        }
        for (int s = 0; s < cfg.l1_slots; ++s) {
            if (arena.slot_expert(s) != after[static_cast<size_t>(s)]) {
                throw std::runtime_error("Scenario 6 failed: rejected reorder_l1_range mutated state");
            }
        }
        if (!arena.check_invariants(&err)) {
            throw std::runtime_error("Scenario 6 failed: invariants broken after rejected calls: " + err);
        }
    }
    {
        // Scenario 7: Intra-episode working-set shift (e.g. structured JSON decode on top of generic .fprof)
        // must promote hot cold experts past staged_copy transfer cost within a single episode without
        // corrupting slow_prob_ after finish_episode().
        GlobalExpertArena::Config cfg{};
        cfg.num_layers = 1;
        cfg.experts_per_layer = 256;
        cfg.l1_slots = 110;
        cfg.decay = 0.85;
        cfg.swap_decay = 0.99;
        cfg.recent_window = 64;
        cfg.recent_min = 2;
        cfg.swap_margin = 2.0;
        GlobalExpertArena arena(cfg);
        std::vector<double> fprof_heat(256, 0.5);
        for (int e = 0; e < 110; ++e) fprof_heat[static_cast<size_t>(e)] = 150.0 - 1.3 * static_cast<double>(e);
        arena.set_heat(0, fprof_heat);
        std::vector<int32_t> init_res(110);
        std::iota(init_res.begin(), init_res.end(), 0);
        if (!arena.set_resident(init_res)) {
            throw std::runtime_error("Scenario 7 setup failed: set_resident");
        }
        // Cold JSON experts 200..207 routed repeatedly (8 tokens x 8 experts = 64 ranks/step).
        std::vector<int32_t> json_step;
        for (int tok = 0; tok < 8; ++tok) {
            for (int e = 200; e < 208; ++e) json_step.push_back(e);
        }
        size_t cursor = 0;
        int promoted = 0;
        for (int step = 0; step < 30; ++step) {
            arena.observe_step_decay();
            arena.observe_layer_routes(0, json_step);
            std::array<std::pair<int, std::span<const int32_t>>, 1> routes{
                std::make_pair(0, std::span<const int32_t>(json_step))};
            for (const auto& op : arena.plan_batch_swaps(routes, 4, 4, cursor, false, -1, 0, true)) {
                if (arena.commit_swap(op)) ++promoted;
            }
        }
        int json_resident = 0;
        for (int e = 200; e < 208; ++e) {
            if (arena.l1_slot(e) >= 0) ++json_resident;
        }
        if (json_resident < 8 || promoted < 8) {
            throw std::runtime_error("Scenario 7 failed: cold JSON working set did not promote into L1 within 30 steps");
        }
        arena.finish_episode();
        // Cross-episode prior must still keep top .fprof experts ahead of single-episode JSON experts.
        if (!(arena.placement_heat(0) > arena.placement_heat(200))) {
            throw std::runtime_error("Scenario 7 failed: single shifted episode overwrote cross-episode prior");
        }
    }
    {
        // Regression guard for aa3cf52: normal decode commit (skipped_rows == 0) must never wipe
        // the DFlash 2 context ring back to position.
        int ring_start = 0;
        const int window = 2048;
        // Normal 16K prefill where 14358 rows were skipped -> ring covers last 2048 tokens [14358, 16406).
        ring_start = advance_dflash2_ring_start(ring_start, 0, 14358, 16406, window);
        if (ring_start != 14358 || (16406 - ring_start) != 2048) {
            throw std::runtime_error("DFlash2 ring_start failed on skipped prefill");
        }
        // Subsequent normal decode step (skipped_rows == 0, position == 16406, rows == 4 -> frontier 16410).
        ring_start = advance_dflash2_ring_start(ring_start, 16406, 0, 16410, window);
        if (ring_start != 14362 || (16410 - ring_start) != 2048) {
            throw std::runtime_error("DFlash2 ring_start regression: skipped_rows==0 wiped context window");
        }
        // Short prompt (position 52, rows 4, skipped_rows == 0): ring_start must remain 0, visible == 56.
        const int short_ring = advance_dflash2_ring_start(0, 52, 0, 56, window);
        if (short_ring != 0) {
            throw std::runtime_error("DFlash2 ring_start regression on short prompt decode");
        }
    }
    // R315 Review #5: demotion_tracked excludes persisting demotion from regrow_margin_.
    {
        constexpr size_t MiB = size_t{1} << 20;
        constexpr size_t GiB = size_t{1} << 30;
        if (ElasticRegrowPolicy::unplanned_pressure_margin(512 * MiB, 512 * MiB, 0, 0, 6 * GiB, true) != 0)
            throw std::runtime_error("Tracked WDDM demotion must not be double-deducted in regrow_margin_");
        if (ElasticRegrowPolicy::unplanned_pressure_margin(0, 256 * MiB, 600 * MiB, 100 * MiB, 0, true) != 256 * MiB)
            throw std::runtime_error("Non-demotion external overrun must still latch in regrow_margin_");
    }
    manager.set_kv_vram_budget_bytes(3 * page);
    manager.set_kv_host_budget_bytes(page + 1);
    credit.target = 1;
    credit.pageable_spare = 2;
    {
        const auto observer = credit;
        auto staged = credit.reserve(3, 3);
        if (!staged || observer.pending_pins(page, 2 * page, 0, 0) != page)
            throw std::runtime_error("Dedicated pageable memory reduced the pending KV pin commitment");
    }
    credit.pageable_spare = 0;
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    if (manager.reserve_host_snapshot(2))
        throw std::runtime_error("An explicit KV budget was lent to a checkpoint");
    manager.enable_adaptive_host_budget(true);
    const auto first = manager.try_lease(1, {}, {}, 3 * kKvPageTokens);
    if (!first) throw std::runtime_error("Missing initial checkpoint lease");
    auto held = credit.reserve(3, 3);
    if (!held || pool.host_capacity_bytes() != page - 1 || manager.try_lease(1, {}, {}, 3 * kKvPageTokens))
        throw std::runtime_error("Partial Host KV page counted as full backing");
    held.reset();
    set_kv_available_bytes(model, pool.host_reserve_bytes_ + page - 1);
    if (manager.try_lease(1, {}, {}, 3 * kKvPageTokens) || credit.kv_pinned())
        throw std::runtime_error("Lease admitted without physical spill backing");
    set_kv_available_bytes(model, pool.host_reserve_bytes_ + page);
    const auto second = manager.try_lease(1, {}, {}, 3 * kKvPageTokens);
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    if (!second || credit.kv_pinned() != page || manager.reserve_host_snapshot(3) || !manager.reserve_host_snapshot(2))
        throw std::runtime_error("Checkpoint oversubscribed a promised host page");
    set_kv_available_bytes(model, 0);
    using Result = CudaSessionManager::LeaseResult;
    if (manager.renew_lease(*second, kKvPageTokens + 1, true) != Result::waiting ||
        credit.kv_pinned() != page ||
        manager.renew_lease(*first, 3 * kKvPageTokens, true) != Result::ready)
        throw std::runtime_error("Checkpoint displaced parked KV backing");
    manager.release_lease(*first, false);
    manager.release_lease(*second, false);
    if (credit.used() || credit.kv_pinned() || pool.host_capacity_bytes() != page + 1)
        throw std::runtime_error("Checkpoint credit did not return to the pool");

    // One old prompt has become optional. Two bytes of borrowed capacity
    // prevent a full page from fitting. An unsuccessful lease must preserve
    // every entry; a successful one returns only the private predecessor.
    auto& slot = manager.active();
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    slot.cached_tokens.assign(3, 1);
    const auto bytes = slot.ssm_bytes + sizeof(float);
    credit.target = 3 * bytes - 2;
    for (int t : {1, 2, 3}) {
        auto snap = std::make_shared<CudaSessionManager::GdnSnapshot>();
        snap->ssm_bytes = slot.ssm_bytes;
        snap->logits_bytes = sizeof(float);
        snap->pageable_host.resize(bytes);
        snap->host_ticket = manager.reserve_host_snapshot(bytes);
        if (!snap->host_ticket) throw std::runtime_error("Missing private rollback charge");
        slot.checkpoints.push_back({t, std::move(snap), t == 1, CudaSessionManager::CheckpointKind::prompt});
    }
    auto shared = slot.checkpoints[1].snapshot;
    auto need_page = [&] { return manager.reserve_lease_backing(0, 4, false, page); };
    if (credit.borrowed() != 2 || need_page() || slot.checkpoints.size() != 3)
        throw std::runtime_error("A shared predecessor cannot repay a lease");
    shared.reset();
    set_kv_available_bytes(model, 0);
    if (need_page() || credit.borrowed() != 2 || slot.checkpoints.size() != 3)
        throw std::runtime_error("Rejected lease dropped usable history");
    set_kv_available_bytes(model, std::numeric_limits<size_t>::max());
    if (!need_page() || credit.borrowed() || credit.kv_pinned() != page || slot.checkpoints.size() != 2 ||
        !slot.checkpoints.front().pinned || slot.checkpoints.back().tokens != 3)
        throw std::runtime_error("A private predecessor blocked a real lease or displaced the prompt");
    slot.checkpoints.clear();
    slot.cached_tokens.clear();
    if (!manager.reserve_lease_backing(0, 0, false, page) || credit.used() || credit.kv_pinned())
        throw std::runtime_error("Repayment leaked a page or snapshot");
}

void CudaReviewTestAccess::verify_local_prefix(CudaContext& ctx, FusionModel& model) {
    auto& sessions = *model.sessions_;
    sessions.slot_local_keys_ = true;
    const std::vector<int32_t> prompt{1, 2, 3, 4, 5};
    const auto expected = model.prefill_cached_cuda(ctx, prompt);
    int prefilled = 0;
    model.prefill_cached_cuda(ctx, prompt, true, &prefilled);
    if (prefilled != 0) throw std::runtime_error("Live position-indexed keys lost their own prefix");
    sessions.select_slot(1);
    const auto actual = model.prefill_cached_cuda(ctx, prompt, true, &prefilled);
    if (prefilled != static_cast<int>(prompt.size()) || actual != expected)
        throw std::runtime_error("A slot borrowed KV without the matching index keys");
    auto& compressed = sessions.active().deepseek_v4.layers.emplace_back();
    compressed.entry_count = compressed.tail_count = 1;
    compressed.has_overlap = true;
    const auto hit = sessions.prepare_prefix(ctx, prompt, true, CudaSessionManager::PrefixOutput::state_only);
    if (hit.length || compressed.entry_count || compressed.tail_count || compressed.has_overlap)
        throw std::runtime_error("Reused compressed attention without restoring its window state");
    GenerationOptions options;
    options.spec_ngram = 4;
    GenerationStats stats;
    const auto ordinary = model.generate_cuda(ctx, prompt, 8);
    const auto result = model.generate_cuda(ctx, prompt, 8, true, false, &stats, false, 0, -1, options);
    if (stats.draft_fallback != DraftFallback::state_not_rewindable || stats.spec_proposed || result != ordinary)
        throw std::runtime_error("Non-rewindable attention entered speculative verification");
}

void CudaReviewTestAccess::disable_checkpoint_storage(FusionModel& model) {
    model.sessions_->allocate_checkpoint_ = [](void**, size_t) { return cudaErrorMemoryAllocation; };
    model.sessions_->cuda_kv_pool_.checkpoints().target = 0;
}
CudaGraphExec& CudaReviewTestAccess::graph(FusionModel& model) { return model.executor_->work_.decode_graph; }
}  // namespace fusionrt
#endif

namespace fusionrt::test {

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

void test_cuda_host_checkpoint_budget() {
    constexpr size_t gib = size_t{1} << 30, mib = size_t{1} << 20;
    for (const bool readonly : {false, true}) {
        // Pure-GQA model (recurrent_snapshot_bytes == 0) must reserve 0 bytes for checkpoints.
        const auto pure_gqa = plan_workload_host_cache_budget(
            64 * gib, 64 * gib, 2 * gib, 4 * gib, 24 * gib, readonly, 0, 20 * gib);
        if (pure_gqa.checkpoint_bytes != 0 || pure_gqa.kv_bytes <= 12 * gib)
            throw std::runtime_error("Workload host planner must allocate >12 GiB KV without wasting checkpoint budget on pure GQA");
        // Recurrent model with snapshots must respect physical RAM, reserve, and pin headroom.
        for (const auto available : {6 * gib, 12 * gib}) {
            const auto capped = plan_workload_host_cache_budget(
                available, 32 * gib, 2 * gib, 8 * gib, 64 * mib, readonly, 32 * mib, 4 * gib);
            const auto spare = available > 10 * gib ? available - 10 * gib : 0;
            if (capped.kv_bytes + capped.checkpoint_bytes > spare ||
                capped.kv_bytes + capped.pinned_bytes > 64 * mib ||
                (spare == 0 && capped.checkpoint_bytes != 0) ||
                (spare > 0 && (capped.kv_bytes != 64 * mib || capped.checkpoint_bytes == 0)))
                throw std::runtime_error("CUDA host placement exceeded physical RAM, reserve or available pins");
        }
        const auto pageable = plan_workload_host_cache_budget(
            12 * gib, 32 * gib, 2 * gib, 8 * gib, 0, readonly, 32 * mib, 4 * gib);
        if (pageable.kv_bytes || pageable.pinned_bytes || !pageable.checkpoint_bytes)
            throw std::runtime_error("Pageable CUDA checkpoints must not compete for the pinned KV budget");
    }
}

void test_qsa_pool_positions(CudaContext& ctx) {
    using namespace cuda_ops;
    constexpr int dim = 8, blocks = 3, offset = 2, rows = blocks * kQsaBlockTokens;
    constexpr float theta = 10000.f, eps = 1e-6f;
    const auto rewind = ctx.scratch_arena().scoped_rewind();
    std::mt19937_64 rng(80);
    const auto raw = ctx.upload(test::rand_f32({rows, dim}, rng, 1.f), false);
    auto coords = HostTensor::create({rows, 4}, DType::I32);
    for (int row = 0; row < rows; ++row) {
        const int pos = offset * kQsaBlockTokens + row;
        auto* p = coords.data<int32_t>() + row * 4;
        p[0] = pos + 1;
        p[1] = pos + 8;
        p[2] = pos + 12;
        p[3] = pos + 16;
    }
    const auto positions = ctx.upload(coords, false);
    auto& arena = ctx.scratch_arena();
    const auto batch = arena.alloc_tensor({blocks, dim}, DType::F32);
    const auto scalar = arena.alloc_tensor({blocks + offset, dim}, DType::F32);
    const auto tail = arena.alloc_tensor({kQsaBlockTokens, dim}, DType::F32);
    const auto group = arena.alloc_tensor({4}, DType::I32);
    const auto stream = ctx.stream();
    for (const bool multimodal : {false, true}) {
        const auto* pos = multimodal ? positions.ptr<int32_t>() : nullptr;
        const CudaMultimodalRope pending{pos, 0, 1, 1, 1};
        // Batch starts two rows into the first group; use its saved first row,
        // then take the first row of each later group from the current chunk.
        qsa_pool_index_keys_f32(raw.ptr<float>(), batch.ptr<float>(), nullptr, blocks, dim, dim,
            eps, false, theta, offset, stream, {pos ? pos + 8 : nullptr, 0, 1, 1, 1}, 2, pending);
        for (int row = 0; row < rows; ++row) {
            qsa_append_and_pool_m1_f32(raw.ptr<float>() + row * dim, scalar.ptr<float>(), tail.ptr<float>(),
                nullptr, nullptr, offset * kQsaBlockTokens + row, kQsaBlockTokens, dim, dim, eps, false, theta,
                stream, {pos ? pos + row * 4 : nullptr, 0, 1, 1, 1}, pos ? group.ptr<int32_t>() : nullptr);
        }
        const auto a = ctx.download(batch);
        const auto b = ctx.download(scalar.slice_dim0(offset, blocks));
        expect_close(std::vector<float>(a.data<float>(), a.data<float>() + blocks * dim),
            std::vector<double>(b.data<float>(), b.data<float>() + blocks * dim),
            1e-6, 1e-6, multimodal ? "QSA MRoPE cross-chunk pooling" : "QSA text block positions");
    }
}

double fixture_profile_limit(CudaContext& ctx, size_t planned_bytes, size_t reclaimable = 0) {
    ctx.synchronize();
    const auto memory = sample_cuda_memory(ctx, true);
    const size_t resident = memory.wddm ? memory.wddm->usage : memory.total - memory.free;
    const size_t retained = std::max(ctx.scratch_arena().capacity(), resident - std::min(resident, reclaimable));
    return (retained + planned_bytes) / (1024.0 * 1024.0);
}

// These fixtures use an auto-sized context arena and reload the same model.
double reload_profile_limit(CudaContext& ctx, FusionModel& model, size_t planned_bytes) {
    model.set_device_profile(ctx, {});
    return fixture_profile_limit(ctx, planned_bytes,
                                 ctx.weight_arena().capacity() + model.cuda_private_allocation_bytes());
}

}  // namespace
#endif

namespace {

void test_vision_feature_hash_cpu() {
    auto fnv_ref = [](std::initializer_list<std::span<const uint8_t>> parts) {
        uint64_t h = UINT64_C(14695981039346656037);
        for (const auto part : parts)
            for (const auto b : part) h = (h ^ b) * UINT64_C(1099511628211);
        return h;
    };
    const auto check = [](bool ok, const char* msg) {
        if (!ok) throw std::runtime_error(msg);
    };
    check(kVisionFeatureHashSeed == UINT64_C(14695981039346656037), "Vision hash seed mismatch");
    const std::vector<uint8_t> empty;
    const std::vector<uint8_t> rows{0, 1, 2, 3, 255, 128, 64, 32};
    const std::vector<uint8_t> rows_alt{0, 1, 2, 3, 254, 128, 64, 32};
    const std::vector<uint8_t> ds0{10, 20, 30, 40};
    const std::vector<uint8_t> ds1{99, 88, 77, 66, 55};

    check(mix_vision_feature_bytes(kVisionFeatureHashSeed, empty) == fnv_ref({empty}), "Empty hash mismatch");
    const uint64_t single = mix_vision_feature_bytes(kVisionFeatureHashSeed, rows);
    const uint64_t single_alt = mix_vision_feature_bytes(kVisionFeatureHashSeed, rows_alt);
    check(single == fnv_ref({rows}), "Single buffer hash mismatch");
    check(single != single_alt, "Same-size different-content buffers collided");

    uint64_t multi = mix_vision_feature_bytes(kVisionFeatureHashSeed, rows);
    multi = mix_vision_feature_bytes(multi, ds0);
    multi = mix_vision_feature_bytes(multi, ds1);
    check(multi == fnv_ref({rows, ds0, ds1}), "Multi-DeepStack hash mismatch");

    uint64_t chunked = kVisionFeatureHashSeed;
    const std::span<const uint8_t> rows_span(rows);
    chunked = mix_vision_feature_bytes(chunked, rows_span.first(3));
    chunked = mix_vision_feature_bytes(chunked, rows_span.subspan(3));
    check(chunked == single, "Chunked FNV-1a hash diverged");

    Tensor dummy_rows = Tensor::make_contiguous({4, 2}, DType::F32, Backend::CPU, nullptr);
    const InputEmbedding with_hash{10, dummy_rows, true, {}, 2, 2, {}, multi};
    const InputEmbedding without_hash{18, dummy_rows, false, {}, 2, 2, {}, std::nullopt};
    const std::array<InputEmbedding, 2> spans{with_hash, without_hash};
    const ImagePrefillSuffix suffix(spans, 4);
    check(suffix.spans.size() == 2 && suffix.spans[0].start == 6 && suffix.spans[0].content_hash == multi &&
              suffix.spans[1].start == 14 && !suffix.spans[1].content_hash.has_value(),
          "ImagePrefillSuffix failed to preserve content_hash");
    // A slot may yield on any row budget, but never expose partial image
    // state. Check every candidate anchor, including both image interiors.
    auto media = spans;
    const std::array deepstack{dummy_rows};
    media[1].deepstack = deepstack;
    constexpr int length = 26;
    const auto whole = image_rope_positions(0, length, media);
    for (int budget = 1; budget <= length; ++budget) for (int anchor = 0; anchor <= length; ++anchor) {
        int seen = 0;
        for (int pos = 0; pos < length;) {
            const ImagePrefillSuffix rest(media, pos);
            const auto phase = image_prefill_phase(rest.spans, length - pos, budget, anchor - pos);
            const int end = pos + phase.rows;
            check(phase.rows > 0 && end <= length, "Image phase made no progress or exceeded the prompt");
            check(phase.rows <= budget || (phase.spans.size() == 1 && phase.spans.front().start == 0 &&
                  phase.rows == phase.spans.front().rows.shape[0]), "Only a leading image may exceed a slot quantum");
            const auto inside = [](int n) { return (10 < n && n < 14) || (18 < n && n < 22); };
            check(!inside(end) && (inside(anchor) || anchor <= pos || anchor >= end),
                  "Phase crossed a valid checkpoint or cut an image");
            for (const auto& image : phase.spans) {
                check(seen < 2 && image.start + pos == media[seen].start &&
                      image.start + image.rows.shape[0] <= phase.rows &&
                      image.bidirectional == media[seen].bidirectional &&
                      image.content_hash == media[seen].content_hash &&
                      image.deepstack.data() == media[seen].deepstack.data(), "Image phase lost mask, identity or features");
                ++seen;
            }
            const auto sliced = image_rope_positions(pos, phase.rows, phase.spans, rest.rope_offset);
            for (int row = 0; row < phase.rows; ++row) {
                const int text = pos + row + rest.rope_offset;
                const auto coords = sliced.empty() ? std::array<int32_t, 4>{text, text, text, text} : sliced[row];
                check(coords == whole[pos + row], "A phase changed M-RoPE coordinates");
            }
            pos = end;
        }
        check(seen == 2, "A phase lost or repeated an image");
    }
    const auto plan = image_prefill_plan(media, 64, 16, 32, 8);
    check(plan.media == 22 && !plan.text, "A long text continuation must leave the image pass");
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_vision_feature_hash_cuda(CudaContext& ctx) {
    const auto check = [](bool ok, const char* msg) {
        if (!ok) throw std::runtime_error(msg);
    };
    std::mt19937_64 rng(9041);
    auto hash_hosts = [](std::span<const HostTensor* const> hosts) {
        uint64_t h = kVisionFeatureHashSeed;
        for (const auto* host : hosts) h = mix_vision_feature_bytes(h, host->bytes());
        return h;
    };
    HybridModelConfig exec_cfg;
    CudaModelWeights exec_weights(exec_cfg);
    CudaSessionManager exec_sessions(exec_weights, [] {});
    CudaExecutor executor(exec_weights, exec_sessions);

    auto weight_scope = ctx.weight_arena().scoped_rewind();
    auto scratch_scope = ctx.scratch_arena().scoped_rewind();
    const auto h_rows_a = rand_f32({4, 16}, rng, 0.25f);
    const auto h_rows_b = rand_f32({4, 16}, rng, 0.25f);
    const auto h_ds0 = rand_f32({4, 16}, rng, 0.2f);
    const auto h_ds1 = rand_f32({4, 16}, rng, 0.2f);
    const auto d_rows_a = ctx.upload(h_rows_a, false);
    const auto d_rows_b = ctx.upload(h_rows_b, false);
    const auto d_ds0 = ctx.upload(h_ds0, false);
    const auto d_ds1 = ctx.upload(h_ds1, false);
    const std::array<Tensor, 2> d_ds_pair{d_ds0, d_ds1};

    const HostTensor* single_a[]{&h_rows_a};
    const HostTensor* single_b[]{&h_rows_b};
    const HostTensor* multi_a[]{&h_rows_a, &h_ds0, &h_ds1};
    const uint64_t ref_single_a = hash_hosts(single_a);
    const uint64_t ref_single_b = hash_hosts(single_b);
    const uint64_t ref_multi_a = hash_hosts(multi_a);
    check(ref_single_a != ref_single_b, "Synthetic image tensors produced identical hash");
    check(ref_single_a != ref_multi_a, "DeepStack tensors must affect prefix content hash");

    // 1. Fallback path (manual InputEmbedding without content_hash): single, multi-DeepStack, same-size diff, mixed batch.
    const std::array<InputEmbedding, 4> manual_spans{{
        {0, d_rows_a, false, {}, 2, 2, {}, std::nullopt},
        {4, d_rows_b, false, {}, 2, 2, {}, std::nullopt},
        {8, d_rows_a, false, {}, 2, 2, d_ds_pair, std::nullopt},
        {12, d_rows_a, false, {}, 2, 2, d_ds_pair, ref_multi_a},
    }};
    const auto keys = executor.prefix_images(ctx, manual_spans);
    check(keys.size() == 4 && keys[0].content == ref_single_a && keys[1].content == ref_single_b &&
              keys[2].content == ref_multi_a && keys[3].content == ref_multi_a,
          "prefix_images fallback hash diverged from mix_vision_feature_bytes");

    // 2. Full remember -> restore -> align_vision_cache -> prefix_images pipeline with real VisionEncoder + DeepStack.
    constexpr int gx = 4, gy = 4, p = 2, h = 16, intermediate = 32, mid = 32, max_tokens = 512;
    struct Fixture {
        std::string path = "vision-hash-" + std::to_string(std::random_device{}()) + ".gguf";
        ~Fixture() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("clip")}, {"clip.vision.projector_type", std::string("qwen3vl_merger")},
        {"clip.vision.patch_size", uint32_t{p}}, {"clip.vision.spatial_merge_size", uint32_t{2}},
        {"clip.vision.embedding_length", uint32_t{h}}, {"clip.vision.attention.head_count", uint32_t{1}},
        {"clip.vision.block_count", uint32_t{1}}
    };
    const auto ones = make_ones_f32({h});
    const std::vector<std::pair<std::string, HostTensor>> tensors{
        {"v.patch_embd.weight", rand_f32({h, 3, p, p}, rng)}, {"v.patch_embd.weight.1", rand_f32({h, 3, p, p}, rng)},
        {"v.position_embd.weight", rand_f32({4, h}, rng)}, {"v.pre_ln.weight", ones}, {"v.post_ln.weight", ones},
        {"v.blk.0.ln1.weight", ones}, {"v.blk.0.ln2.weight", ones},
        {"v.blk.0.attn_qkv.weight", rand_f32({3 * h, h}, rng, 0.04f)}, {"v.blk.0.attn_qkv.bias", rand_f32({3 * h}, rng)},
        {"v.blk.0.attn_out.weight", rand_f32({h, h}, rng, 0.07f)},
        {"v.blk.0.ffn_up.weight", rand_f32({intermediate, h}, rng, 0.08f)},
        {"v.blk.0.ffn_gate.weight", rand_f32({intermediate, h}, rng, 0.08f)},
        {"v.blk.0.ffn_down.weight", rand_f32({h, intermediate}, rng, 0.03f)},
        {"v.blk.0.ffn_post_norm.weight", ones}, {"v.deepstack.0.norm.weight", make_ones_f32({4 * h})},
        {"v.deepstack.0.fc1.weight", rand_f32({mid, 4 * h}, rng, 0.04f)},
        {"v.deepstack.0.fc2.weight", rand_f32({h, mid}, rng, 0.04f)},
        {"mm.0.weight", rand_f32({mid, 4 * h}, rng, 0.04f)}, {"mm.2.weight", rand_f32({h, mid}, rng, 0.04f)}
    };
    std::string error;
    check(GgufFile::write_v3(fixture.path, meta, tensors, &error), error.c_str());
    const auto plan = VisionEncoder::plan_weights(fixture.path);
    VisionEncoder encoder(ctx, plan, h);

    Image img_a{gx * p, gy * p, std::vector<uint8_t>(gx * gy * p * p * 3)};
    for (auto& byte : img_a.rgb) byte = static_cast<uint8_t>(rng());
    Image img_b = img_a;
    img_b.rgb.front() ^= 1;

    auto make_span = [](int start, const VisionEmbedding& emb, bool use_hash) {
        return InputEmbedding{start, emb.rows, false, {}, emb.grid_width, emb.grid_height, emb.deepstack,
                              use_hash ? emb.content_hash : std::nullopt};
    };
    auto prefix_hash = [&](const VisionEmbedding& emb, bool use_hash) {
        const std::array<InputEmbedding, 1> sp{make_span(0, emb, use_hash)};
        return executor.prefix_images(ctx, sp).front().content;
    };

    std::vector<CachedVisionImage> cache(1);
    const auto emb_a_miss = encoder.encode(ctx, img_a, max_tokens, 0, &cache[0], false);
    const uint64_t hash_a_ref = prefix_hash(emb_a_miss, false);
    check(emb_a_miss.deepstack.size() == 1 && !emb_a_miss.reused, "Expected fresh encode with 1 DeepStack layer");
    if (emb_a_miss.content_hash.has_value()) {
        check(*emb_a_miss.content_hash == hash_a_ref && prefix_hash(emb_a_miss, true) == hash_a_ref,
              "remember() content_hash diverged from fallback D2H hash");

        // Exact pixel change (same dimensions) must never match cache or collide in prefix hash.
        CachedVisionImage probe_b;
        const auto emb_b_miss = encoder.encode(ctx, img_b, max_tokens, 0, &probe_b, false);
        const uint64_t hash_b_ref = prefix_hash(emb_b_miss, false);
        check(hash_b_ref != hash_a_ref && !cache[0].matches(encoder, img_b),
              "Changed pixel image collided with cached image");
        if (emb_b_miss.content_hash.has_value())
            check(*emb_b_miss.content_hash == hash_b_ref, "Image B content_hash mismatch");

        // Duplicate [A, A] from single cached slot [A].
        const Image* dup_imgs[]{&img_a, &img_a};
        const auto dup_mask = align_vision_cache(cache, encoder, dup_imgs);
        check(cache.size() == 2 && dup_mask.size() == 2 && dup_mask[0] == 1 && dup_mask[1] == 1,
              "Duplicate [A, A] alignment failed to clone cached slot");
        const auto dup0 = encoder.encode(ctx, img_a, max_tokens, 0, &cache[0], dup_mask[0] != 0);
        const auto dup1 = encoder.encode(ctx, img_a, max_tokens, 0, &cache[1], dup_mask[1] != 0);
        check(dup0.reused && dup1.reused && dup0.content_hash == hash_a_ref && dup1.content_hash == hash_a_ref &&
                  prefix_hash(dup0, true) == hash_a_ref && prefix_hash(dup1, true) == hash_a_ref,
              "Duplicate [A, A] restore lost cached content_hash");

        // Populate [A, B], then reorder to [B, A].
        const auto fresh_b = encoder.encode(ctx, img_b, max_tokens, 0, &cache[1], false);
        check(!fresh_b.reused && fresh_b.content_hash == hash_b_ref, "Expected fresh encode for slot B");
        const Image* swapped_imgs[]{&img_b, &img_a};
        const auto swap_mask = align_vision_cache(cache, encoder, swapped_imgs);
        check(swap_mask == std::vector<uint8_t>({1, 1}), "Reordered [B, A] alignment missed cache");
        const auto got_b = encoder.encode(ctx, img_b, max_tokens, 0, &cache[0], swap_mask[0] != 0);
        const auto got_a = encoder.encode(ctx, img_a, max_tokens, 0, &cache[1], swap_mask[1] != 0);
        const int b_rows = static_cast<int>(got_b.rows.shape[0]);
        const std::array<InputEmbedding, 2> ba_spans{make_span(0, got_b, true), make_span(b_rows, got_a, true)};
        const auto ba_keys = executor.prefix_images(ctx, ba_spans);
        check(got_b.reused && got_a.reused && ba_keys[0].content == hash_b_ref && ba_keys[1].content == hash_a_ref,
              "Reordered [B, A] restore returned wrong content hashes");

        // [A, A'] from [A]: must never alias same-dimension different-pixel A' onto A.
        std::vector<CachedVisionImage> single_cache(1);
        single_cache[0] = std::move(cache[1]);
        const Image* pair_diff[]{&img_a, &img_b};
        const auto diff_mask = align_vision_cache(single_cache, encoder, pair_diff);
        check(diff_mask == std::vector<uint8_t>({1, 0}) && !single_cache[1].matches(encoder, img_b),
              "Same-size different-pixel image aliased inside align_vision_cache");
    }
    std::cout << "  [PASS] Vision feature content_hash parity, restore, [A, A] duplicate & [B, A] reorder\n";
}
#endif

}  // namespace

void test_wave3() {
    std::cout << "Testing sampling, UTF-8, device profile, GGUF biases and prefix reuse...\n";
    test_vision_feature_hash_cpu();
    auto check = [](bool passed, const char* error) {
        if (!passed) throw std::runtime_error(error);
    };
    {
        // Exercise the production boundary proof with no CUDA device, including
        // the fused residual pattern that used to move across the placement cut.
        MiniGraph ir;
        ir.hidden_size = 32;
        ir.input_value = ir.new_value(32);
        const int boundary = ir.new_value(32);
        const int normalized = ir.new_value(32);
        ir.output_value = ir.new_value(32);
        std::array<float, 32 * 32> storage{};
        auto norm = Tensor::make_contiguous({32}, DType::F32, Backend::CPU, storage.data());
        auto matrix = Tensor::make_contiguous({32, 32}, DType::F32, Backend::CPU, storage.data());
        ir.add_node({.op = OpKind::ADD_RESIDUAL, .inputs = {ir.input_value, ir.input_value},
                     .out = boundary, .output_cols = 32});
        ir.add_node({.op = OpKind::RMSNORM, .inputs = {boundary}, .out = normalized, .output_cols = 32,
                     .input_cols = 32, .norm_weight = &norm, .weight_stage = 1});
        ir.add_node({.op = OpKind::LINEAR, .inputs = {normalized}, .out = ir.output_value, .output_cols = 32,
                     .input_cols = 32, .weight = &matrix, .weight_stage = 1});
        const auto prefix = [&] {
            return find_cuda_graph_prefix(ir, [](const IRNode&) { return true; },
                [&](int cut, int value) { return cuda_ir_can_split(ir, cut, value); });
        };
        check(prefix() == std::pair{1, boundary}, "Raw streamed CUDA IR should have a resident graph prefix");
        optimize_graph(ir);
        check(ir.nodes.size() == 2 && prefix() == std::pair{1, boundary}, "Fusion must preserve the resident graph cut");
        ir.nodes.back().inputs.push_back(ir.input_value);
        check(!prefix(), "Reject a suffix that needs a second prefix activation");
        ir.nodes.back().inputs.pop_back();
        ir.nodes.front().weight_stage = 0;
        check(!prefix(), "Do not capture a prefix when the first layer streams");
    }
    {
        // The draft head permutes target IDs and leaves a shortlist slot unused.
        const float masked = -std::numeric_limits<float>::infinity();
        const float full[] = {3, masked, 1, masked, 2};
        const float draft[] = {2, 3, 1, 99};
        const int32_t ids[] = {4, 0, 2, -1};
        const int32_t proposed[] = {4};
        SamplingParams p;
        p.temperature = 1;
        p.top_k = 0;
        p.top_p = 1;
        p.repeat_penalty = 2;
        p.prompt_tokens = 1;
        for (int window : {0, 1, 2, 3}) {
            p.repeat_last_n = window;
            for (float presence : {0.f, 0.5f}) {
                p.presence_penalty = presence;
                const auto expected = Sampler::distribution(full, 5, {0, 2, 4}, p);
                check(distribution_for_rows(draft, 5, ids, {0, 2}, proposed, p) == expected &&
                      distribution_for_rows(full, 5, {}, {0, 2}, proposed, p) == expected,
                      "Draft penalties must use the combined history in target token space");
            }
        }
        p.repeat_penalty = 1;
        p.presence_penalty = 0;
        p.top_k = 1;
        const float tied[] = {3, 3, 1, 99};
        check(distribution_for_rows(tied, 5, ids, {}, {}, p).front().second == 0,
              "Break mapped draft ties by target ID and ignore unused slots");
    }
    const float logits[] = {3.0f, 2.0f, -4.0f};
    std::mt19937_64 rng(42);
    SamplingParams params;
    check(Sampler::sample(logits, 3, {}, params, rng) == 0, "Greedy sampler");
    params.repeat_penalty = 2.0f;
    check(Sampler::sample(logits, 3, {0, 0}, params, rng) == 1, "Repetition penalty");
    params.repeat_penalty = 1.0f;
    params.temperature = 0.7f;
    params.top_k = 1;
    check(Sampler::sample(logits, 3, {}, params, rng) == 0, "Top-k sampler");
    params.top_k = 0;
    params.top_p = 0.1f;
    check(Sampler::sample(logits, 3, {}, params, rng) == 0, "Top-p sampler");
    params.top_p = 1.0f;
    params.min_p = 0.5f;
    check(Sampler::sample(logits, 3, {}, params, rng) == 0, "Min-p sampler");
    params.min_p = 0.0f;
    std::mt19937_64 first(42), second(42);
    bool saw_second = false;
    for (int i = 0; i < 32; ++i) {
        int32_t a = Sampler::sample(logits, 3, {}, params, first);
        check(a == Sampler::sample(logits, 3, {}, params, second), "Seeded sampler reproducibility");
        saw_second |= a == 1;
    }
    check(saw_second, "Temperature sampling yielded only the argmax");
    Utf8StreamDecoder utf8;
    check(utf8.push("A\xe4").compare("A") == 0 && utf8.push("\xb8").empty() &&
          utf8.push("\xad" "B") == "\xe4\xb8\xad" "B" && utf8.finish().empty(), "UTF-8 token split");
    check(utf8.push("\xed\xa0\x80") == "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd", "Invalid UTF-8");

    struct Fixtures {
        std::filesystem::path profile = "test-profile.json";
        std::filesystem::path model = "test-model.gguf";
        ~Fixtures() {
            std::error_code ec;
            std::filesystem::remove(profile, ec);
            std::filesystem::remove(model, ec);
        }
    } files;
    std::ofstream(files.profile) << R"({"schema_version":"device_profile.v1","mmq_crossover_m":7,
        "recommend_cuda_graph":true,"empirical_l2_bytes":33554432,
        "preferred_gemv_warps":4,"preferred_gemv_rows_per_warp":2})";
    const auto profile = DeviceProfile::load(files.profile.string());
    check(profile.mmq_crossover_m == 7 && profile.recommend_cuda_graph &&
          profile.empirical_l2_bytes == 33554432 && profile.preferred_gemv_warps == 4 &&
          profile.preferred_gemv_rows_per_warp == 2, "Device profile fields");

#ifdef FUSIONRT_ENABLE_CUDA
    CudaContext ctx(0, 64, 64);
    test_vision_feature_hash_cuda(ctx);
    {
        auto verify_topk = [&](const std::vector<float>& host_logits, int k) {
            const int n = static_cast<int>(host_logits.size());
            HostTensor ht = HostTensor::create({n}, DType::F32);
            std::copy(host_logits.begin(), host_logits.end(), ht.data<float>());
            auto dev_logits = ctx.upload(ht, false);
            auto& arena = ctx.scratch_arena();
            const auto mark = arena.mark();
            auto* out_v = static_cast<float*>(arena.alloc(static_cast<size_t>(k) * sizeof(float)));
            auto* out_i = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(k) * sizeof(int32_t)));
            void* scratch = n > 4096 ? arena.alloc(cuda_ops::kTopKScratchBytes) : nullptr;
            cuda_ops::topk_f32(dev_logits.ptr<float>(), n, k, out_v, out_i, ctx.stream(), scratch);
            std::vector<float> got_v(k);
            std::vector<int32_t> got_i(k);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(got_v.data(), out_v, got_v.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(got_i.data(), out_i, got_i.size() * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            arena.reset(mark);

            SamplingParams tp;
            tp.temperature = 0.7f;
            tp.top_k = k;
            tp.top_p = 0.95f;
            tp.min_p = 0.05f;
            for (uint64_t seed = 100; seed < 116; ++seed) {
                std::mt19937_64 r1(seed), r2(seed);
                const int32_t gpu_tok = Sampler::sample_topk(got_v, got_i, tp, r1);
                const int32_t cpu_tok = Sampler::sample(host_logits.data(), n, {}, tp, r2);
                if (gpu_tok != cpu_tok) {
                    throw std::runtime_error("GPU topk_f32 diverged from CPU Sampler::sample");
                }
            }
        };

        std::vector<float> small_logits(257, -std::numeric_limits<float>::infinity());
        small_logits[199] = 4.25f;
        small_logits[5] = 4.25f;
        small_logits[42] = 4.25f;
        small_logits[17] = std::numeric_limits<float>::quiet_NaN();
        small_logits[3] = 1.5f;
        for (int k : {1, 7, 40, 256}) verify_topk(small_logits, k);

        std::vector<float> large_logits(262144);
        for (size_t i = 0; i < large_logits.size(); ++i) {
            large_logits[i] = -5.0f + 0.0001f * static_cast<float>(i);
        }
        large_logits[12345] = 9.0f;
        large_logits[54321] = std::numeric_limits<float>::quiet_NaN();
        for (int k : {1, 40, 256}) verify_topk(large_logits, k);

        auto random_ht = rand_f32({262144}, rng, 5.0f);
        std::vector<float> random_logits(random_ht.data<float>(), random_ht.data<float>() + 262144);
        for (size_t i = 0; i < random_logits.size(); i += 137) {
            random_logits[i] = random_logits[i % 19] + 25.0f;
        }
        random_logits[777] = random_logits[200001] = 40.0f;
        for (int k : {1, 40, 256}) verify_topk(random_logits, k);
        std::cout << "  [PASS] CUDA topk_f32 matches CPU Sampler across 257 and 262144 vocabs\n";
    }
    std::map<std::string, GgufMetaValue> metadata{
        {"general.architecture", std::string("qwen2")}, {"qwen2.block_count", uint32_t{1}},
        {"qwen2.embedding_length", uint32_t{256}}, {"qwen2.attention.head_count", uint32_t{8}},
        {"qwen2.attention.head_count_kv", uint32_t{2}}, {"qwen2.feed_forward_length", uint32_t{256}},
        {"qwen2.rope.freq_base", 12345.0f}, {"qwen2.rope.dimension_count", uint32_t{16}},
        {"tokenizer.ggml.model", std::string("gpt2")},
        {"tokenizer.ggml.tokens", std::vector<std::string>{"<|im_start|>", "<|im_end|>", "a"}},
        {"tokenizer.chat_template", std::string("{{ '<|im_start|>' }}{{ '<|im_end|>' }}")}
    };
    const auto emb = rand_f32({32, 256}, rng, 0.1f);
    HostTensor q_emb = HostTensor::create({32, 256}, DType::Q4_0);
    for (int i = 0; i < 32; ++i) {
        quantize_row_q4_0(emb.data<float>() + i * 256, q_emb.data<BlockQ4_0>() + i * 8, 256);
    }
    std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", q_emb}, {"output_norm.weight", make_ones_f32({256})},
        {"blk.0.attn_norm.weight", make_ones_f32({256})}, {"blk.0.ffn_norm.weight", make_ones_f32({256})},
        {"blk.0.attn_q.weight", rand_f32({256, 256}, rng, 0.03f)}, {"blk.0.attn_q.bias", rand_f32({256}, rng)},
        {"blk.0.attn_k.weight", rand_f32({64, 256}, rng, 0.03f)}, {"blk.0.attn_k.bias", rand_f32({64}, rng)},
        {"blk.0.attn_v.weight", rand_f32({64, 256}, rng, 0.03f)}, {"blk.0.attn_v.bias", rand_f32({64}, rng)},
        {"blk.0.attn_output.weight", rand_f32({256, 256}, rng, 0.03f)},
        {"blk.0.ffn_gate.weight", rand_f32({256, 256}, rng, 0.03f)},
        {"blk.0.ffn_up.weight", rand_f32({256, 256}, rng, 0.03f)},
        {"blk.0.ffn_down.weight", rand_f32({256, 256}, rng, 0.03f)}
    };
    FusionModel tied(HybridModelConfig{}), untied(HybridModelConfig{});
    std::string error;
    const auto model_path = files.model.string();
    auto load = [&](FusionModel& model) {
        if (!GgufFile::write_v3(model_path, metadata, weights, &error) ||
            !model.load_gguf(ctx, model_path, &error, 32)) throw std::runtime_error(error);
    };
    load(tied);
    GgufFile gguf;
    BpeTokenizer tokenizer;
    check(gguf.load(model_path) && tokenizer.load_from_gguf(gguf) &&
          tokenizer.format_chat_messages({{"user", "a"}}) == "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n" &&
          tokenizer.is_end_of_generation(1), "ChatML metadata");
    tied.set_device_profile(ctx, profile);
    const auto geometry = ctx.preferred_gemv_geometry();
    check(ctx.mmq_crossover_m() == 7 && tied.recommended_cuda_graph() && ctx.empirical_l2_bytes() == 33554432 &&
          geometry.warps == 4 && geometry.rows_per_warp == 2, "Device profile applied");
    const auto& layer = tied.dense_layers().front();
    check(layer.q_bias.data && layer.k_bias.data && layer.v_bias.data && layer.cfg.rope_neox &&
          layer.cfg.partial_rotary_factor == 0.5f && layer.cfg.rope_theta == 12345.0f, "Qwen2 metadata and QKV biases");
    gguf = {};
    {
        auto fit_metadata = metadata;
        auto fit_weights = weights;
        fit_metadata["qwen2.block_count"] = uint32_t{5};
        for (int block = 1; block < 5; ++block) {
            for (const auto& [name, tensor] : weights) {
                if (!name.starts_with("blk.0.")) continue;
                // Distinct weights detect stale copies and reuse of a live slot.
                const auto copy = name.ends_with("attn_q.weight") || name.ends_with("ffn_gate.weight")
                    ? rand_f32({256, 256}, rng, 0.03f) : tensor;
                fit_weights.emplace_back("blk." + std::to_string(block) + "." + name.substr(6), copy);
            }
        }
        check(GgufFile::write_v3(model_path, fit_metadata, fit_weights, &error), "Write streamed graph fixture");
        const std::vector<int32_t> prompt{1, 2, 3, 5};
        CudaContext resident_ctx(0, 0, 64);
        FusionModel resident(HybridModelConfig{});
        check(resident.load_gguf(resident_ctx, model_path, &error, 32), "Load resident reference");
        const auto expected = resident.generate_cuda(resident_ctx, prompt, 8, true, false);
        for (bool single : {false, true}) {
            CudaContext fit_ctx(0, 3, 64);  // Fixed resident arena, independent of actual device size.
            auto fit_profile = profile;
            if (single)
                fit_profile.vram_total_mb = fixture_profile_limit(fit_ctx, fit_offload::kRuntimeHeadroom + 2 * 1024 * 1024);
            FusionModel streamed(HybridModelConfig{});
            streamed.set_device_profile(fit_ctx, fit_profile);
            streamed.enable_auto_fit(true);
            check(streamed.load_gguf(fit_ctx, model_path, &error, 32), "Load streamed graph fixture");
            const auto& layers = streamed.dense_layers();
            check(layers[2].q_proj.data == layers[4].q_proj.data, "The tail must reuse its first transfer slot");
            int copy_engines = 0;
            FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&copy_engines, cudaDevAttrAsyncEngineCount, fit_ctx.info().device_id));
            check((layers[2].q_proj.data == layers[3].q_proj.data) == (single || !copy_engines),
                  "Tight budget must use one slot; feasible overlap must bind alternating device addresses");
            check(streamed.recommended_cuda_graph(), "Recommended graph should allow a streamed tail");
            check(streamed.generate_cuda(fit_ctx, prompt, 8, true, false) == expected, "Streamed eager token parity");
            streamed.reset_kv_and_state(fit_ctx);
            check(streamed.generate_cuda(fit_ctx, prompt, 8, true, true) == expected &&
                  CudaReviewTestAccess::graph(streamed).valid(), "Resident prefix graph must replay with streamed token parity");
        }
    }
    weights.emplace_back("output.weight", q_emb);
    load(untied);
    const std::vector<int32_t> prefix{1, 2, 3}, branched{1, 2, 5, 6};
    untied.reset_kv_and_state(ctx);
    const auto explicit_logits = untied.forward_prefill_cuda(ctx, branched, 0);
    tied.prefill_cached_cuda(ctx, prefix);
    int prefilled = 0;
    const auto reused = tied.prefill_cached_cuda(ctx, branched, true, &prefilled);
    check(prefilled == 2, "Dense prefix should reuse KV before a divergence");
    expect_close(reused, std::vector<double>(explicit_logits.begin(), explicit_logits.end()),
                 1e-5, 1e-5, "Biased Qwen2 with reused KV and tied embeddings");
    const std::vector<int32_t> repeated{1, 2, 5, 6, 7};
    const auto first_logits = tied.prefill_cached_cuda(ctx, repeated);
    const auto repeat = tied.prefill_cached_cuda(ctx, repeated, true, &prefilled);
    check(prefilled == 0 && repeat == first_logits, "Dense exact repeat should restore the original logits");
    ctx.weight_arena().reset();
    std::erase_if(weights, [](const auto& row) { return row.first.ends_with(".bias"); });
    FusionModel unbiased(HybridModelConfig{});
    load(unbiased);
    const auto no_bias = unbiased.prefill_cached_cuda(ctx, branched);
    check(std::abs(no_bias[0] - explicit_logits[0]) > 1e-4, "QKV biases were ignored in the graph");

    for (const auto& [key, value] : std::map(metadata)) {
        if (key.starts_with("qwen2.")) metadata["qwen3moe." + key.substr(6)] = value;
    }
    metadata["general.architecture"] = std::string("qwen3moe");
    weights.emplace_back("blk.0.ffn_gate_inp.weight", rand_f32({2, 256}, rng));
    weights.emplace_back("blk.0.ffn_gate_up_exps.weight", rand_f32({2, 64, 256}, rng, 0.03f));
    weights.emplace_back("blk.0.ffn_down_exps.weight", rand_f32({2, 256, 32}, rng, 0.03f));
    FusionModel routed(HybridModelConfig{});
    load(routed);
    check(routed.dense_layers().size() == 1 && routed.moe_layers().size() == 1 &&
          std::isfinite(routed.prefill_cached_cuda(ctx, branched)[0]), "GGUF MoE retains its GQA attention");

    HybridModelConfig hybrid;
    hybrid.arch = "hybrid";
    hybrid.num_layers = 1;
    hybrid.vocab_size = 32;
    hybrid.dense.max_seq_len = 32;
    FusionModel recurrent(hybrid);
    recurrent.init_synthetic(ctx, 111);
    GenerationOptions options;
    options.reuse_prefix = true;
    recurrent.generate_cuda(ctx, prefix, 0, true, false, nullptr, false, 0, -1, options);
    const std::vector<int32_t> extended{1, 2, 3, 4, 5};
    const auto appended = recurrent.prefill_cached_cuda(ctx, extended, true, &prefilled);
    check(prefilled == 2, "Hybrid prefix should append to live state");
    const auto reset = recurrent.prefill_cached_cuda(ctx, branched, true, &prefilled);
    check(prefilled == static_cast<int>(branched.size()), "Hybrid divergence must reset state");
    auto fresh = [&](const auto& ids) {
        recurrent.reset_kv_and_state(ctx);
        const auto scores = recurrent.forward_prefill_cuda(ctx, ids, 0);
        return std::vector<double>(scores.begin(), scores.end());
    };
    // Fresh M>=4 GDN prefill uses paired-BF16 chunked MMA (2^-15 precision) vs FP32 step replay.
    expect_close(appended, fresh(extended), 5e-5, 5e-5, "Hybrid appending cached state");
    expect_close(reset, fresh(branched), 1e-5, 1e-5, "Hybrid divergence resets cached state");
#endif
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_cuda_session_slots() {
    std::cout << "Testing CUDA session slots, KV sharing, GDN checkpoints and LRU...\n";
    CudaContext ctx(0, 48, 48);
    test_cuda_host_checkpoint_budget();
    test_qsa_pool_positions(ctx);
    test_qwen4_checkpoints(ctx);
    ctx.set_kv_dtype(DType::Q8_0);
    HybridModelConfig cfg;
    cfg.num_layers = 2;
    cfg.vocab_size = 64;
    cfg.dense.hidden_size = cfg.gdn.hidden_size = 128;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.intermediate_size = cfg.gdn.intermediate_size = 128;
    cfg.dense.max_seq_len = 512;
    auto hybrid = cfg;
    hybrid.arch = "hybrid";
    hybrid.num_layers = 4;
    const auto mark = ctx.weight_arena().mark();
    int prefilled = 0;

    ctx.set_kv_dtype(DType::NVFP4);
    {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(cfg);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        CudaReviewTestAccess::verify_local_prefix(ctx, model);
    }
    for (bool allow_checkpoint : {false, true}) {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(cfg);
        model.init_synthetic(ctx);
        if (!allow_checkpoint) CudaReviewTestAccess::disable_checkpoint_storage(model);
        std::vector<int32_t> prompt(kKvPageTokens + 1, 1);
        const auto first = model.prefill_cached_cuda(ctx, prompt);
        const auto retry = model.prefill_cached_cuda(ctx, prompt, true, &prefilled);
        if (prefilled != (allow_checkpoint ? 0 : 1) || (allow_checkpoint && first != retry))
            throw std::runtime_error("Dense retry must restore exact logits or replay when storage is unavailable");
        prompt.back() = 2;
        model.prefill_cached_cuda(ctx, prompt, true, &prefilled);
        if (prefilled != 1) throw std::runtime_error("Changed last token reused stale logits");
    }

    for (const auto* config : {&cfg, &hybrid}) {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(*config);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        std::vector<int32_t> prompt(2 * kKvPageTokens + 3);
        for (int i = 0; i < static_cast<int>(prompt.size()); ++i) prompt[i] = i % cfg.vocab_size;
        const auto original = model.prefill_cached_cuda(ctx, prompt);
        // The original prompt is followed by an answer in its slot.
        GenerationOptions opts;
        opts.reuse_prefix = true;
        model.generate_cuda(ctx, prompt, 3, true, false, nullptr, false, 0, -1, opts);
        const std::vector<int32_t> shorter(prompt.begin(), prompt.begin() + kKvPageTokens + 1);
        model.prefill_cached_cuda(ctx, shorter);
        const auto retry = model.prefill_cached_cuda(ctx, prompt, true, &prefilled);
        if (prefilled || retry != original)
            throw std::runtime_error("Exact prompt checkpoint lost to shorter append, prefilled=" +
                                     std::to_string(prefilled) + " logits_equal=" + std::to_string(retry == original));
    }

    for (const auto* config : {&cfg, &hybrid}) {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(*config);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        std::vector<int32_t> prompt(2 * kKvPageTokens + 3, 7);
        model.prefill_cached_cuda(ctx, prompt);
        GenerationOptions opts;
        opts.reuse_prefix = true;
        const auto answer = model.generate_cuda(ctx, prompt, 3, true, false, nullptr, false, 0, -1, opts);
        // Slot 1 can append at token 129. Slot 0 can fork at the original
        // prompt checkpoint, saving a further full page of work.
        model.prefill_cached_cuda(ctx, {prompt.begin(), prompt.begin() + kKvPageTokens + 1});
        auto branch = prompt;
        branch.push_back((answer.at(prompt.size()) + 1) % cfg.vocab_size);
        const auto forked = model.prefill_cached_cuda(ctx, branch, true, &prefilled);
        if (prefilled != 1) throw std::runtime_error("Short append hid the longer prompt checkpoint");
        model.set_num_slots(1);
        model.reset_kv_and_state(ctx);
        model.prefill_cached_cuda(ctx, prompt);
        if (forked != model.prefill_cached_cuda(ctx, branch))
            throw std::runtime_error("Forked continuation differs from the same split without competing donors");
    }

    auto verify_dense_fork = [&] {
        FusionModel model(cfg);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        const std::vector<int32_t> a(170, 1);
        const std::vector<int32_t> a_append{3};
        model.forward_prefill_cuda(ctx, a, 0);
        model.forward_prefill_cuda(ctx, a_append, static_cast<int>(a.size()));
        const auto cold = model.forward_token_cuda(ctx, 4, static_cast<int>(a.size() + 1), true, true);
        model.reset_kv_and_state(ctx);
        model.prefill_cached_cuda(ctx, a);
        const auto a_cache = model.cuda_cache_memory();
        auto b = a;
        std::fill(b.begin() + 145, b.end(), 2);
        model.prefill_cached_cuda(ctx, b, true, &prefilled);
        const auto b_cache = model.cuda_cache_memory();
        if (prefilled != 25 || a_cache.kv_pages != 2 || b_cache.kv_pages != 3 ||
            b_cache.kv_bytes * 2 != a_cache.kv_bytes * 3) {
            throw std::runtime_error("Dense fork must share the complete page and copy only the partial page");
        }
        auto a_next = a;
        a_next.push_back(a_append.front());
        model.prefill_cached_cuda(ctx, a_next, true, &prefilled);
        const auto resumed = model.forward_token_cuda(ctx, 4, static_cast<int>(a_next.size()), true, true);
        if (prefilled != 1 || resumed != cold) {
            throw std::runtime_error("Dense slot A decode after the fork must match cold logits exactly");
        }
    };
    for (const auto dtype : {DType::F32, DType::F16, DType::BF16, DType::F8_E4M3,
                             DType::Q8_0, DType::K8V4, DType::K4V4}) {
        ctx.set_kv_dtype(dtype);
        verify_dense_fork();
        ctx.weight_arena().reset(mark);
    }

    ctx.set_kv_dtype(DType::Q8_0);
    {
        FusionModel model(hybrid);
        model.init_synthetic(ctx);
        const std::vector<int32_t> original(300, 1);
        auto branch = original;
        std::fill(branch.begin() + 270, branch.end(), 2);
        auto expected = model.generate_cuda(ctx, branch, 8);
        GenerationOptions reuse;
        reuse.reuse_prefix = true;
        int cached = -1;
        reuse.on_prefill = [&](int prompt, int hit) {
            if (prompt != static_cast<int>(branch.size())) throw std::runtime_error("Unexpected prefill usage length");
            cached = hit;
            return true;
        };
        reuse.on_token = [&](int32_t) {
            if (cached < 0) throw std::runtime_error("Output preceded prefill usage");
            return true;
        };
        model.prefill_cached_cuda(ctx, original);
        const auto actual = model.generate_cuda(ctx, branch, 8, true, false, nullptr, false, 0, -1, reuse);
        if (actual != expected || cached != 2 * kKvPageTokens)
            throw std::runtime_error("Single-slot late divergence must reuse the nearest GDN page and preserve greedy IDs");
    }
    ctx.weight_arena().reset(mark);
    {
        FusionModel model(hybrid);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        std::vector<int32_t> a(147, 1);
        GenerationOptions options;
        options.reuse_prefix = true;
        GenerationStats stats;
        auto turn = model.generate_cuda(ctx, a, 3, true, true, &stats, false, 0, -1, options);
        turn.pop_back();  // Only the forwarded tokens have a checkpoint.
        auto next = turn;
        next.insert(next.end(), 7, 2);
        model.prefill_cached_cuda(ctx, next, true, &prefilled);
        if (prefilled != 7) throw std::runtime_error("Hybrid turn must append to the live recurrent state");

        auto b = turn;
        b.insert(b.end(), 8, 3);
        const auto forked = model.prefill_cached_cuda(ctx, b, true, &prefilled);
        if (prefilled != 8) throw std::runtime_error("Hybrid fork must restore the turn checkpoint");
        model.reset_kv_and_state(ctx);
        const auto cold = model.forward_prefill_cuda(ctx, b, 0);
        // Cold M=157 uses paired-BF16 chunked GDN (2^-15 precision) across 3 layers vs FP32 step replay.
        expect_close(forked, {cold.begin(), cold.end()}, 1e-4, 1e-4,
                     "Hybrid GDN turn checkpoint fork against cold prefill");
    }
    ctx.weight_arena().reset(mark);

    {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(hybrid);
        model.set_num_slots(2);
        model.init_synthetic(ctx, 29);
        CudaReviewTestAccess::verify_checkpoint_lease_credit(model);
    }

    // Host RAM spillover for GDN checkpoints under tight VRAM headroom and cudaMalloc OOM.
    for (const bool simulate_oom : {false, true}) {
        FusionModel model(hybrid);
        model.set_num_slots(2);
        model.init_synthetic(ctx, 29);
        const auto initial_ssm = model.cuda_cache_memory().ssm_bytes;
        if (simulate_oom) {
            CudaReviewTestAccess::checkpoint_allocator(model) = [](void**, size_t) {
                return cudaErrorMemoryAllocation;
            };
        } else {
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
        }

        const std::vector<int32_t> original(300, 1);
        model.prefill_cached_cuda(ctx, original);
        const auto after_fill = model.cuda_cache_memory();
        if (!after_fill.host_ssm_bytes || after_fill.ssm_bytes != initial_ssm) {
            throw std::runtime_error("Tight VRAM must spill GDN checkpoints to Host RAM instead of dropping them");
        }
        auto branch = original;
        std::fill(branch.begin() + 270, branch.end(), 2);
        const auto forked = model.prefill_cached_cuda(ctx, branch, true, &prefilled);
        if (prefilled != static_cast<int>(branch.size() % kKvPageTokens)) {
            throw std::runtime_error("Host-spilled GDN checkpoint fork must restore page boundary 256 and prefill 44 tokens");
        }
        auto resume_original = original;
        resume_original.push_back(5);
        const auto resumed = model.prefill_cached_cuda(ctx, resume_original, true, &prefilled);
        if (prefilled != 1) {
            throw std::runtime_error("Slot A must still resume from its host-spilled GDN checkpoint after fork");
        }
        model.reset_kv_and_state(ctx);
        const auto cold_branch = model.forward_prefill_cuda(ctx, branch, 0);
        model.reset_kv_and_state(ctx);
        model.forward_prefill_cuda(ctx, original, 0);
        const auto cold_resume_step = model.forward_prefill_cuda(ctx, {5}, static_cast<int>(original.size()));
        model.reset_kv_and_state(ctx);
        const auto cold_resume = model.forward_prefill_cuda(ctx, resume_original, 0);
        expect_close(forked, {cold_branch.begin(), cold_branch.end()}, 1e-4, 1e-4,
                     "Host-spilled GDN checkpoint fork parity");
        expect_close(resumed, {cold_resume_step.begin(), cold_resume_step.end()}, 1e-5, 1e-5,
                     "Host-spilled GDN checkpoint exact step resume parity");
        // Cold M=301 uses paired-BF16 chunked GDN across 4 layers vs 300 chunked + 1 FP32 step.
        expect_close(resumed, {cold_resume.begin(), cold_resume.end()}, 5e-4, 5e-4,
                     "Host-spilled GDN checkpoint resume vs cold single-shot prefill");
        ctx.weight_arena().reset(mark);
    }

    {
        FusionModel model(cfg);
        model.set_num_slots(2);
        model.init_synthetic(ctx);
        const std::vector<int32_t> a(300, 1), b(150, 2), c(80, 3);
        model.prefill_cached_cuda(ctx, a);
        model.prefill_cached_cuda(ctx, b);
        model.prefill_cached_cuda(ctx, a);
        const auto before = model.cuda_cache_memory();
        model.prefill_cached_cuda(ctx, c, true, &prefilled);
        const auto after = model.cuda_cache_memory();
        if (prefilled != 80 || before.kv_pages != 5 || after.kv_pages != 4 ||
            after.kv_reserved_bytes != before.kv_reserved_bytes) {
            throw std::runtime_error("LRU eviction must return unreferenced pages to the free list");
        }
        model.prefill_cached_cuda(ctx, a, true, &prefilled);
        if (prefilled != 0) throw std::runtime_error("LRU eviction must keep the most recently used slot");
        model.prefill_cached_cuda(ctx, b, true, &prefilled);
        const auto reused = model.cuda_cache_memory();
        if (prefilled != 150 || reused.kv_pages != 5 || reused.kv_reserved_bytes != before.kv_reserved_bytes) {
            throw std::runtime_error("An evicted prompt must start cold and recycle the released pages");
        }
    }
    ctx.weight_arena().reset(mark);

    // Pinned system-prefix GDN checkpoints survive repeated turns and /compact.
    for (const bool spill_host : {false, true}) {
        FusionModel model(hybrid);
        model.init_synthetic(ctx, 73);
        if (spill_host) {
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
        }
        constexpr int sys_len = 70;
        std::vector<int32_t> sys_prefix(sys_len);
        for (int i = 0; i < sys_len; ++i) sys_prefix[i] = 1 + (i % 50);
        auto prompt = sys_prefix;
        prompt.insert(prompt.end(), 140, 2);  // total 210 tokens; anchor 70 is before page boundary 128.
        model.prefill_cached_cuda(ctx, prompt, true, &prefilled, nullptr, nullptr, nullptr, sys_len);
        if (prefilled != static_cast<int>(prompt.size())) {
            throw std::runtime_error("Initial pinned-anchor prefill must be cold");
        }
        for (int turn = 0; turn < 16; ++turn) {
            for (int k = 0; k < 4; ++k) prompt.push_back(3 + ((turn + k) % 40));
            model.prefill_cached_cuda(ctx, prompt, true, &prefilled, nullptr, nullptr, nullptr, sys_len);
            if (prefilled != 4) throw std::runtime_error("Extending turn must append 4 tokens");
        }
        // Simulated /compact: keep exact system_prefix, drop turns 1..16, add short summary + new query.
        auto compacted = sys_prefix;
        for (int k = 0; k < 45; ++k) compacted.push_back(10 + (k % 30));
        const auto reused = model.prefill_cached_cuda(ctx, compacted, true, &prefilled, nullptr, nullptr, nullptr, sys_len);
        if (prefilled != 45) {
            throw std::runtime_error(std::string("Pinned system-prefix GDN checkpoint did not survive repeated turns (") +
                                     (spill_host ? "host spill" : "VRAM") + ", prefilled=" + std::to_string(prefilled) + ")");
        }
        model.reset_kv_and_state(ctx);
        const auto cold = model.forward_prefill_cuda(ctx, compacted, 0);
        expect_close(reused, {cold.begin(), cold.end()}, 5e-4, 5e-4,
                     spill_host ? "Pinned GDN /compact restore from Host RAM" : "Pinned GDN /compact restore from VRAM");
        ctx.weight_arena().reset(mark);
    }

    // An agent can move its explicit anchor forward while extending a
    // conversation. Compaction may later return to the original system text.
    for (const bool pin_existing : {false, true}) {
        auto rewind = ctx.weight_arena().scoped_rewind();
        FusionModel model(hybrid);
        model.init_synthetic(ctx, 73);
        if (pin_existing)
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
        const std::vector<int32_t> system(70, 1);
        auto history = system;
        if (pin_existing) model.prefill_cached_cuda(ctx, history);
        for (int anchor : {70, 100, 130}) {
            // Exercise both pinning an existing prompt and taking a fresh
            // checkpoint between the old and new prompt endpoints.
            history.resize(anchor + (pin_existing ? 30 : 10), 2);
            model.prefill_cached_cuda(ctx, history, true, &prefilled, nullptr, nullptr, nullptr, anchor);
        }
        for (int turn = 0; turn < 16; ++turn) {
            history.insert(history.end(), 4, 3);
            model.prefill_cached_cuda(ctx, history, true, &prefilled, nullptr, nullptr, nullptr, 130);
            if (prefilled != 4) throw std::runtime_error("Moving an anchor broke live GDN append");
        }
        auto compacted = system;
        compacted.insert(compacted.end(), 45, 4);
        const auto restored = model.prefill_cached_cuda(ctx, compacted, true, &prefilled);
        if (prefilled != 45) throw std::runtime_error("Nearby boundaries displaced the shared GDN root");
        auto changed = compacted;
        changed[system.size() - 1] = 5;
        model.prefill_cached_cuda(ctx, changed, true, &prefilled);
        if (prefilled != static_cast<int>(changed.size()))
            throw std::runtime_error("A changed system token reused a longer GDN checkpoint");
        model.reset_kv_and_state(ctx);
        const auto cold = model.forward_prefill_cuda(ctx, compacted, 0);
        expect_close(restored, {cold.begin(), cold.end()}, 5e-4, 5e-4, "Moving GDN anchor vs cold prefill");
    }

    // Multi-slot serve_cuda_steps pinned checkpoint + /compact fork.
    {
        FusionModel model(hybrid);
        model.set_num_slots(2);
        model.init_synthetic(ctx, 89);
        std::vector<int32_t> sys(70, 5);
        auto turn_prompt = sys;
        turn_prompt.insert(turn_prompt.end(), 120, 6);
        auto run_serve_turn = [&](const std::vector<int32_t>& p, int max_new, int anchor, int* cached_out) {
            GenerationStats stats;
            GenerationOptions opts;
            opts.reuse_prefix = true;
            opts.prefix_anchor_tokens = anchor;
            opts.on_prefill = [&](int, int c) {
                if (cached_out) *cached_out = c;
                return true;
            };
            auto step = model.serve_cuda_steps(ctx, p, max_new, false, stats, std::move(opts));
            while (step() != GenerationProgress::done) {}
            return stats;
        };
        int cached_hit = -1;
        run_serve_turn(turn_prompt, 4, 70, &cached_hit);
        if (cached_hit != 0) throw std::runtime_error("Initial serve turn must be cold");
        auto compact_prompt = sys;
        compact_prompt.insert(compact_prompt.end(), 35, 7);
        run_serve_turn(compact_prompt, 4, 70, &cached_hit);
        if (cached_hit != 70) {
            throw std::runtime_error("serve_cuda_steps must reuse pinned system-prefix anchor after /compact");
        }
        ctx.weight_arena().reset(mark);
    }

    // CUDA thinking_budget enforcement: standard (eager + graph + stochastic), ngram speculative, and serve_cuda_steps.
    {
        auto dense_cfg = cfg;
        dense_cfg.num_layers = 2;
        FusionModel model(dense_cfg);
        model.set_num_slots(2);
        model.init_synthetic(ctx, 131);
        const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
        const auto greedy_base = model.generate_cuda(ctx, prompt, 10, true, false);
        int32_t close_id = 10;
        while (std::find(greedy_base.begin() + prompt.size(), greedy_base.begin() + prompt.size() + 6, close_id) !=
               greedy_base.begin() + prompt.size() + 6) {
            ++close_id;
        }
        for (const bool use_graph : {false, true}) {
            GenerationOptions opts;
            opts.open_thought = true;
            opts.thinking_budget = 3;
            opts.think_close_id = close_id;
            const auto out = model.generate_cuda(ctx, prompt, 10, true, use_graph, nullptr, false, 0, -1, opts);
            if (out.size() != prompt.size() + 10 || out[prompt.size() + 3] != close_id) {
                throw std::runtime_error("CUDA thinking budget did not force </think> at budget boundary");
            }
            // Subsequent tokens must continue from the forced </think> token.
            const std::vector<int32_t> prefix_after_close(out.begin(), out.begin() + prompt.size() + 4);
            const auto cont = model.generate_cuda(ctx, prefix_after_close, 6, true, false);
            if (out != cont) {
                throw std::runtime_error("Tokens generated after forced </think> diverged from continuation");
            }
        }
        // Stochastic sampling path.
        {
            GenerationOptions opts;
            opts.open_thought = true;
            opts.thinking_budget = 3;
            opts.think_close_id = close_id;
            opts.sampling.temperature = 0.8f;
            opts.sampling.seed = 99;
            const auto out = model.generate_cuda(ctx, prompt, 10, true, false, nullptr, false, 0, -1, opts);
            if (out.size() != prompt.size() + 10 || out[prompt.size() + 3] != close_id) {
                throw std::runtime_error("Stochastic CUDA thinking budget did not force </think>");
            }
        }
        // Speculative ngram path.
        {
            const std::vector<int32_t> rep_prompt{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
            GenerationOptions opts;
            opts.open_thought = true;
            opts.thinking_budget = 4;
            opts.think_close_id = close_id;
            const auto baseline = model.generate_cuda(ctx, rep_prompt, 10, true, false, nullptr, false, 0, -1, opts);
            opts.spec_ngram = 4;
            const auto anchor = rep_prompt.size() + 2;
            opts.spec_corpus = sam_fixture(std::span(baseline).first(anchor), std::span(baseline).subspan(anchor));
            GenerationStats stats;
            const auto out = model.generate_cuda(ctx, rep_prompt, 10, true, false, &stats, false, 0, -1, opts);
            if (out != baseline || !stats.spec_proposed || out.size() != rep_prompt.size() + 10 ||
                out[rep_prompt.size() + opts.thinking_budget] != close_id) {
                throw std::runtime_error("Speculative ngram thinking budget did not force </think>");
            }
        }
        // Natural close before budget must not force a duplicate </think>.
        {
            GenerationOptions opts;
            opts.open_thought = true;
            opts.thinking_budget = 6;
            opts.think_close_id = greedy_base[prompt.size() + 1];
            const auto out = model.generate_cuda(ctx, prompt, 10, true, false, nullptr, false, 0, -1, opts);
            if (out != greedy_base) {
                throw std::runtime_error("Natural </think> before budget must preserve baseline tokens");
            }
        }
        // At zero temperature the thought uses the CPU sampler, but JSON may
        // switch to GPU Top-K. Its presence history must include both phases.
        {
            auto json_cfg = dense_cfg;
            json_cfg.vocab_size = 260;
            FusionModel json_model(json_cfg);
            json_model.init_synthetic(ctx, 131);
            BpeTokenizer tokenizer;
            tokenizer.init_byte_fallback(json_cfg.vocab_size);
            JsonConstraint array(tokenizer, json_cfg.vocab_size, JsonRoot::array);
            GenerationOptions opts;
            opts.open_thought = true;
            opts.thinking_budget = 3;
            opts.think_close_id = 259;
            opts.json_constraint = &array;
            opts.sampling.presence_penalty = -2.f;
            const auto run = [&](bool cpu) {
                // A zero repetition window leaves scores unchanged while
                // a non-unit penalty forces full-vocabulary host sampling.
                opts.sampling.repeat_last_n = 0;
                opts.sampling.repeat_penalty = cpu ? 1.1f : 1.f;
                GenerationStats stats;
                std::vector<int32_t> ids;
                opts.on_token = [&](int32_t id) { ids.push_back(id); return true; };
                auto step = json_model.serve_cuda_steps(ctx, prompt, 24, false, stats, opts);
                while (step() != GenerationProgress::done) {}
                return ids;
            };
            const auto ref = run(true);
            if (ref.size() <= 4 || ref[3] != opts.think_close_id || run(false) != ref)
                throw std::runtime_error("CUDA JSON presence history lost across thought boundary");
        }
        // serve_cuda_steps scalar & fused batch thinking budget.
        {
            GenerationStats s1, s2;
            GenerationOptions o1, o2;
            std::vector<int32_t> t1, t2;
            o1.open_thought = o2.open_thought = true;
            o1.thinking_budget = o2.thinking_budget = 3;
            o1.think_close_id = o2.think_close_id = close_id;
            o1.on_token = [&](int32_t id) { t1.push_back(id); return true; };
            o2.on_token = [&](int32_t id) { t2.push_back(id); return true; };
            auto step1 = model.serve_cuda_steps(ctx, prompt, 10, false, s1, std::move(o1));
            auto step2 = model.serve_cuda_steps(ctx, prompt, 10, false, s2, std::move(o2));
            while (!s1.cancelled && (t1.size() < 10 || t2.size() < 10)) {
                auto p1 = t1.size() < 10 ? step1() : GenerationProgress::done;
                auto p2 = t2.size() < 10 ? step2() : GenerationProgress::done;
                std::array<GenerationBatchItem*, 2> batch{};
                int n = 0;
                if (auto* item = step1.ready_batch_item()) batch[n++] = item;
                if (auto* item = step2.ready_batch_item()) batch[n++] = item;
                if (n >= 2) model.serve_cuda_decode_batch(ctx, std::span(batch).first(n));
                if (p1 == GenerationProgress::done && p2 == GenerationProgress::done) break;
            }
            if (t1.size() != 10 || t1[3] != close_id || t2 != t1 || s1.fused_decode_steps == 0) {
                throw std::runtime_error("serve_cuda_steps fused batch thinking budget failed");
            }
        }
        std::cout << "  [PASS] CUDA thinking_budget enforcement (standard eager/graph, stochastic, spec_ngram, serve_cuda_steps fused)\n";
        ctx.weight_arena().reset(mark);
    }

    // Cancel mid-generation preserves prefilled prefix cache (generate_cuda + serve_cuda_steps).
    {
        FusionModel model(hybrid);
        model.set_num_slots(2);
        model.init_synthetic(ctx, 151);
        constexpr int anchor = 70;
        std::vector<int32_t> prompt(220);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + static_cast<int32_t>(i % 50);

        // 1) generate_cuda cancel mid-decode keeps 100% prefilled prompt cache.
        std::atomic_bool cancel{false};
        GenerationOptions cancel_opts;
        cancel_opts.reuse_prefix = true;
        cancel_opts.prefix_anchor_tokens = anchor;
        cancel_opts.cancel = &cancel;
        int seen = 0;
        cancel_opts.on_token = [&](int32_t) {
            if (++seen >= 2) cancel.store(true, std::memory_order_relaxed);
            return true;
        };
        GenerationStats cancel_stats;
        (void)model.generate_cuda(ctx, prompt, 10, true, false, &cancel_stats, false, 0, -1, cancel_opts);
        if (!cancel_stats.cancelled || cancel_stats.generated_tokens < 2) {
            throw std::runtime_error("Expected mid-decode cancellation in generate_cuda");
        }
        auto retry_prompt = prompt;
        retry_prompt.insert(retry_prompt.end(), {11, 12, 13});
        int retry_cached = -1;
        GenerationOptions retry_opts;
        retry_opts.reuse_prefix = true;
        retry_opts.on_prefill = [&](int, int c) { retry_cached = c; return true; };
        const auto retry_out = model.generate_cuda(ctx, retry_prompt, 4, true, false, nullptr, false, 0, -1, retry_opts);
        if (retry_cached != static_cast<int>(prompt.size())) {
            throw std::runtime_error("Mid-decode cancel must preserve 100% of prefilled prompt cache (got " +
                                     std::to_string(retry_cached) + ")");
        }

        // 2) Mid-prefill cancel preserves earlier pinned anchor checkpoint.
        std::atomic_bool cancel_prefill{false};
        auto long_div = std::vector<int32_t>(prompt.begin(), prompt.begin() + anchor);
        long_div.insert(long_div.end(), 180, 9);
        int prefill_cb = 0;
        GenerationOptions prefill_cancel_opts;
        prefill_cancel_opts.reuse_prefix = true;
        prefill_cancel_opts.prefix_anchor_tokens = anchor;
        prefill_cancel_opts.cancel = &cancel_prefill;
        cancel_prefill.store(true, std::memory_order_relaxed);
        GenerationStats mid_stats;
        (void)model.generate_cuda(ctx, long_div, 4, true, false, &mid_stats, false, 0, -1, prefill_cancel_opts);
        if (!mid_stats.cancelled) throw std::runtime_error("Expected mid-prefill cancel");
        auto compact_retry = std::vector<int32_t>(prompt.begin(), prompt.begin() + anchor);
        compact_retry.insert(compact_retry.end(), 30, 8);
        model.prefill_cached_cuda(ctx, compact_retry, true, &prefill_cb);
        if (prefill_cb != 30) {
            throw std::runtime_error("Mid-prefill cancel must not wipe previously pinned anchor checkpoint");
        }

        // 3) serve_cuda_steps cancel mid-decode preserves prefilled prompt cache.
        model.reset_kv_and_state(ctx);
        // Reset clears only the active slot. Give this case its own prefix so
        // the other slot's complete retry from (1) cannot mask a lost checkpoint.
        prompt.front() = retry_prompt.front() = 51;
        std::atomic_bool serve_cancel{false};
        int serve_seen = 0;
        GenerationStats s_cancel;
        GenerationOptions so_cancel;
        so_cancel.reuse_prefix = true;
        so_cancel.cancel = &serve_cancel;
        so_cancel.on_token = [&](int32_t) {
            if (++serve_seen >= 2) serve_cancel.store(true, std::memory_order_relaxed);
            return true;
        };
        auto step1 = model.serve_cuda_steps(ctx, prompt, 8, false, s_cancel, std::move(so_cancel));
        while (step1() != GenerationProgress::done) {}
        if (!s_cancel.cancelled) throw std::runtime_error("Expected mid-decode cancel in serve_cuda_steps");
        int serve_cached = -1;
        GenerationStats s_retry;
        GenerationOptions so_retry;
        so_retry.reuse_prefix = true;
        so_retry.on_prefill = [&](int, int c) { serve_cached = c; return true; };
        auto step2 = model.serve_cuda_steps(ctx, retry_prompt, 4, false, s_retry, std::move(so_retry));
        while (step2() != GenerationProgress::done) {}
        if (serve_cached != static_cast<int>(prompt.size())) {
            throw std::runtime_error("serve_cuda_steps cancel must preserve 100% of prefilled prompt cache");
        }
        std::cout << "  [PASS] Cancel mid-generation/mid-prefill preserves prefilled prefix cache and pinned checkpoints\n";
        ctx.weight_arena().reset(mark);
    }

    // Two independent full-context limits must not serialize short turns. Both
    // streams then hit a page boundary together, with and without host backing.
    for (bool recurrent : {false, true}) {
        auto rewind = ctx.weight_arena().scoped_rewind();
        using P = GenerationProgress;
        FusionModel model(recurrent ? hybrid : cfg);
        model.set_num_slots(3);
        model.init_synthetic(ctx, 179);
        const auto& d = model.config().dense;
        const auto page = model.dense_layers().size() *
            kv_row_nbytes(DType::Q8_0, kKvPageTokens * d.num_key_value_heads * d.head_dim);
        model.set_kv_vram_budget_bytes(2 * page);
        model.set_kv_host_budget_bytes(recurrent ? page : 0);
        if (model.cuda_max_active_tokens() != 2 * kKvPageTokens)
            throw std::runtime_error("Invalid two-page KV lease fixture");
        const std::vector<int32_t> a(kKvPageTokens - 1, 7), b(kKvPageTokens - 1, 19);
        const int limit = model.cuda_max_active_tokens() - static_cast<int>(a.size());
        GenerationStats sa, sb, sc;
        std::vector<int32_t> out_a, out_b;
        int prefilled_a = 0, prefilled_b = 0;
        std::atomic_bool cancel_b{false};
        auto make = [&](const auto& prompt, GenerationStats& stats, auto& out, int& calls) {
            GenerationOptions opts;
            opts.reuse_prefix = true;
            opts.cancel = &stats == &sb ? &cancel_b : nullptr;
            opts.sampling.temperature = 0.7f;
            opts.sampling.top_k = 20;
            opts.sampling.seed = 31;
            opts.sampling.presence_penalty = 0.5f;
            opts.sampling.prompt_tokens = prompt.size();
            opts.on_prefill = [&](int, int) { ++calls; return true; };
            opts.on_token = [&](int32_t token) { out.push_back(token); return out.size() < 5; };
            return model.serve_cuda_steps(ctx, prompt, limit, false, stats, std::move(opts));
        };
        const auto run = [](const GenerationStep& step) {
            auto progress = step();
            while (progress == P::more) progress = step();
            if (progress != P::done) throw std::runtime_error("Idle lease made no decode progress");
        };
        const auto start = [](const GenerationStep& step, const GenerationStats& stats) {
            auto progress = step();
            while (progress == P::more && !stats.generated_tokens) progress = step();
            return progress;
        };
        if (!recurrent) {
            // An embedding range cannot be reconstructed from the placeholder
            // IDs, including when history reuse (and its image keys) is off.
            HostTensor rows({1, d.hidden_size}, DType::F32);
            std::fill_n(rows.data<float>(), d.hidden_size, 0.25f);
            const std::array image{InputEmbedding{.start = 1, .rows = ctx.upload(rows, true)}};
            for (bool reuse : {false, true}) {
                GenerationOptions opts;
                opts.inputs_embeds = image;
                opts.reuse_prefix = reuse;
                opts.on_token = [](int32_t) { return false; };
                auto text = make(a, sa, out_a, prefilled_a);
                auto picture = model.serve_cuda_steps(ctx, b, limit, false, sb, opts);
                if (start(text, sa) != P::more || picture() != P::waiting)
                    throw std::runtime_error("An image lease was accepted without backing for its embeddings");
                run(text);
                run(picture);
                out_a.clear();
            }
        } else {
            // Without backing, keep a second unbounded recurrent turn queued,
            // but permit a short turn that is guaranteed to fit to completion.
            model.set_kv_host_budget_bytes(0);
            out_a.clear();
            out_b.clear();
            auto long_turn = make(a, sa, out_a, prefilled_a);
            auto waiting = make(b, sb, out_b, prefilled_b);
            auto short_turn = model.serve_cuda_steps(ctx, {21}, 1, false, sc, {});
            if (start(long_turn, sa) != P::more || waiting() != P::waiting || short_turn() != P::done)
                throw std::runtime_error("Unbacked recurrent admission did not honor the completion bound");
            run(long_turn);
            run(waiting);
            out_a.clear();
            out_b.clear();
            model.set_kv_host_budget_bytes(page);
        }
        run(make(a, sa, out_a, prefilled_a));
        run(make(b, sb, out_b, prefilled_b));
        const auto expected_a = std::exchange(out_a, {});
        const auto expected_b = std::exchange(out_b, {});
        prefilled_a = prefilled_b = 0;
        auto left = make(a, sa, out_a, prefilled_a);
        auto right = make(b, sb, out_b, prefilled_b);
        auto queued = model.serve_cuda_steps(ctx, {24}, 1, false, sc, {});
        if (start(left, sa) != P::more || start(right, sb) != P::more || out_a.size() != 1 || out_b.size() != 1)
            throw std::runtime_error("Full-context output limits serialized two short prompts");
        const auto batch = [&] {
            std::array rows{left.ready_batch_item(), right.ready_batch_item()};
            if (!recurrent) model.serve_cuda_decode_batch(ctx, rows);
        };
        batch();
        if (left() != P::more || right() != P::more || (!recurrent && sa.fused_decode_steps != 1))
            throw std::runtime_error("Two last-page rows did not advance together");
        batch();
        if (left() != P::waiting || right() != P::waiting || queued() != P::waiting ||
            out_a.size() != 2 || out_b.size() != 2 || right.ready_batch_item())
            throw std::runtime_error("Page pressure sampled a blocked row or let a new request jump the queue");
        if (left() != P::more || model.cuda_cache_memory().kv_pages > 2 ||
            (recurrent && model.cuda_cache_memory().host_kv_pages != 1))
            throw std::runtime_error("Head could not borrow the paused turn's KV page");
        run(left);
        if (queued() != P::waiting) throw std::runtime_error("Waiting head overtook an already parked turn");
        run(right);
        if (out_a != expected_a || out_b != expected_b || prefilled_a != 1 || prefilled_b != 1 ||
            queued() != P::done || model.cuda_cache_memory().kv_pages > 2)
            throw std::runtime_error("KV lease recovery changed samples, callbacks or queue progress");
        out_a.clear();
        out_b.clear();
        auto first = make(a, sa, out_a, prefilled_a);
        auto cancelled_turn = make(b, sb, out_b, prefilled_b);
        if (start(first, sa) != P::more || start(cancelled_turn, sb) != P::more ||
            first() != P::more || cancelled_turn() != P::more ||
            first() != P::waiting || cancelled_turn() != P::waiting)
            throw std::runtime_error("Cancellation fixture did not reach pressure");
        cancel_b = true;
        if (cancelled_turn() != P::done || !sb.cancelled) throw std::runtime_error("Parked cancellation lost");
        run(first);
        // A client callback can also fail while the other row is parked.
        // Destroying the failed step must release its claim before resumption.
        cancel_b = false;
        out_b.clear();
        auto survivor = make(b, sb, out_b, prefilled_b);
        struct ClientError {};
        int emitted = 0;
        GenerationOptions broken;
        broken.on_token = [&](int32_t) {
            if (++emitted == 3) throw ClientError{};
            return true;
        };
        try {
            auto throwing = model.serve_cuda_steps(ctx, a, limit, false, sa, broken);
            if (start(throwing, sa) != P::more || start(survivor, sb) != P::more || throwing() != P::more ||
                survivor() != P::more || throwing() != P::waiting || survivor() != P::waiting)
                throw std::runtime_error("Callback failure fixture did not reach pressure");
            (void)throwing();
            throw std::runtime_error("Client callback failure was swallowed");
        } catch (const ClientError&) {}
        run(survivor);
        if (out_b != expected_b) throw std::runtime_error("Other request failed after callback exception");
        model.set_num_slots(1);  // No outstanding lease after cancellation or error.
    }

    // Secondary cache slot + Host KV spill protects the main conversation from short divergent requests.
    {
        auto long_hybrid = hybrid;
        long_hybrid.dense.max_seq_len = 2560;

        const auto turn = [&](FusionModel& model, const std::vector<int32_t>& prompt,
                              int steps = 4, int* cached = nullptr, bool reuse = true) {
            GenerationOptions options;
            options.reuse_prefix = reuse;
            if (cached) options.on_prefill = [cached](int, int hit) { *cached = hit; return true; };
            return model.generate_cuda(ctx, prompt, steps, true, false, nullptr, false, 0, -1, options);
        };
        constexpr int main_len = 1100;
        const auto branch_after_background = [&](FusionModel& model, int first_background = 220) {
            std::vector<int32_t> prompt(main_len);
            for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + static_cast<int32_t>(i % 40);
            auto next = turn(model, prompt);
            next.pop_back();  // The final token has not been forwarded yet.
            const int expected_hit = static_cast<int>(next.size());
            turn(model, std::vector<int32_t>(first_background, 55));
            turn(model, std::vector<int32_t>(220, 56));
            next.insert(next.end(), {7, 8, 9});
            return std::pair{std::move(next), expected_hit};
        };
        const auto page_bytes = [](const FusionModel& model) {
            const auto& d = model.config().dense;
            return model.dense_layers().size() *
                kv_row_nbytes(model.cuda_kv_dtype(), kKvPageTokens * d.num_key_value_heads * d.head_dim);
        };

        for (const bool tight_vram_spill : {false, true}) {
            FusionModel model(long_hybrid);
            model.set_num_slots(1);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 177);
            const auto actual_page_bytes = page_bytes(model);
            if (tight_vram_spill) {
                // Only 10 VRAM KV pages (1280 tokens): main (1100t = 9 pages) + short (220t = 2 pages) forces host spill!
                model.set_kv_vram_budget_bytes(10 * actual_page_bytes);
                model.set_kv_host_budget_bytes(16 * actual_page_bytes);
            }

            const auto [main_t2, expected_hit] = branch_after_background(model);
            if (model.num_slots() != 2) {
                throw std::runtime_error("Secondary cache slot should be enabled lazily on divergent background request");
            }
            if (tight_vram_spill && model.cuda_cache_memory().host_kv_pages == 0) {
                throw std::runtime_error("Expected tight VRAM secondary slot to spill paused main pages to Host KV");
            }
            int cached = -1;
            (void)turn(model, main_t2, 4, &cached);
            if (cached != expected_hit)
                throw std::runtime_error("The main conversation lost its prefix after background requests");
            ctx.weight_arena().reset(mark);
        }

        // With 0 host budget and KV budget too tight for 2 sequences, gracefully fall back to 1 slot without OOM.
        {
            FusionModel model(long_hybrid);
            model.set_num_slots(1);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 177);
            const auto actual_page_bytes = page_bytes(model);
            model.set_kv_vram_budget_bytes(10 * actual_page_bytes);
            model.set_kv_host_budget_bytes(0);
            turn(model, std::vector<int32_t>(1100, 3), 2);
            turn(model, std::vector<int32_t>(260, 9), 2);
            if (model.num_slots() != 1) {
                throw std::runtime_error("Tight VRAM without host KV spill must gracefully keep 1 slot");
            }
            ctx.weight_arena().reset(mark);
        }

        // Tight VRAM headroom (e.g. 12 GB WDDM + mmproj blocking a 2nd VRAM CudaSession):
        // spill the main conversation to Host RAM and restore it after background requests.
        for (const std::string arch : {"hybrid", "dense"}) {
            auto model_cfg = long_hybrid;
            model_cfg.arch = arch;
            FusionModel model(model_cfg);
            model.set_num_slots(1);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 189);
            const auto actual_page_bytes = page_bytes(model);
            // Fill the host budget with the main turn. A second long turn must
            // not displace it when archiving the replacement runs out of space.
            constexpr size_t main_pages = (main_len + 3 + kKvPageTokens - 1) / kKvPageTokens;
            model.set_kv_host_budget_bytes(main_pages * actual_page_bytes);
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;

            const auto [main_t2, expected_hit] = branch_after_background(model, main_len);
            if (model.num_slots() != 1 || model.cuda_cache_memory().host_kv_pages == 0) {
                throw std::runtime_error("Tight VRAM host-archive fallback must keep 1 VRAM slot and spill main KV to Host RAM");
            }
            int cached = -1;
            const auto t2_gen = turn(model, main_t2, 4, &cached);
            if (cached != expected_hit)
                throw std::runtime_error("Host archive lost the main prefix for " + arch);
            model.reset_kv_and_state(ctx);
            const auto cold_gen = turn(model, main_t2, 4, nullptr, false);
            if (t2_gen != cold_gen) {
                throw std::runtime_error("Host-archived restore output must match cold prefill (" + arch + ")");
            }
            ctx.weight_arena().reset(mark);
        }
        {
            FusionModel model(long_hybrid);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 209);
            model.set_kv_host_budget_bytes(160 * page_bytes(model));
            const std::vector<int32_t> prompt(main_len, 7);
            const auto expected = turn(model, prompt);
            CudaReviewTestAccess::verify_archive_budget(ctx, model, main_len);
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            turn(model, std::vector<int32_t>(200, 9));
            CudaReviewTestAccess::verify_archives(model, 1);
            int cached = -1;
            if (turn(model, prompt, 4, &cached) != expected || cached != main_len)
                throw std::runtime_error("Prompt retry did not restore the archived logits");
        }
        {
            // Force the single-device-slot path (no second session can fit).
            auto archive_cfg = long_hybrid;
            archive_cfg.dense.max_seq_len = 4608;
            FusionModel model(archive_cfg);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 210);
            model.set_kv_host_budget_bytes(512 * page_bytes(model));
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            constexpr int common = 2048;
            std::vector<int32_t> a(common + 2048, 3), b = a;
            std::fill(b.begin() + common, b.end(), 4);
            const auto anchored_turn = [&](const std::vector<int32_t>& prompt, int& cached, bool reuse = true) {
                GenerationOptions opts;
                opts.reuse_prefix = reuse;
                opts.prefix_anchor_tokens = common;
                opts.on_prefill = [&](int, int hit) { cached = hit; return true; };
                return model.generate_cuda(ctx, prompt, 2, true, false, nullptr, false, 0, -1, opts);
            };
            int cached = -1;
            auto a_again = anchored_turn(a, cached);
            auto b_again = anchored_turn(b, cached);
            if (cached != common) throw std::runtime_error("Branch lost the shared checkpoint anchor");
            CudaReviewTestAccess::verify_archives(model, 1, common);
            a_again.pop_back();  // Final emitted token was not forwarded.
            const auto expected_a = static_cast<int>(a_again.size());
            a_again.push_back(11);
            const auto warm = anchored_turn(a_again, cached);
            if (cached != expected_a) throw std::runtime_error("Archive A lost its complete prompt");
            CudaReviewTestAccess::verify_archives(model, 1, common);
            b_again.pop_back();
            const auto expected_b = static_cast<int>(b_again.size());
            b_again.push_back(12);
            anchored_turn(b_again, cached);
            if (cached != expected_b) throw std::runtime_error("Archive B lost its complete prompt");
            anchored_turn(std::vector<int32_t>(200, 9), cached);
            CudaReviewTestAccess::verify_archives(model, 2);
            anchored_turn(a_again, cached);
            if (model.num_slots() != 1 || !CudaReviewTestAccess::has_archive(model, b))
                throw std::runtime_error("Short title request displaced a long conversation");
            model.reset_kv_and_state(ctx);
            if (warm != anchored_turn(a_again, cached, false))
                throw std::runtime_error("COW archive output differs from cold prefill");
            model.reset_kv_and_state(ctx);
            const auto original = anchored_turn(a, cached);
            anchored_turn(b, cached);
            if (cached != common || anchored_turn(a, cached) != original || cached != static_cast<int>(a.size()))
                throw std::runtime_error("Pinned system anchor excluded the exact retry checkpoint");
        }
        const size_t main_pages = (main_len + kKvPageTokens - 1) / kKvPageTokens;
        for (const size_t capacity : {size_t{2}, size_t{17}}) {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto archive_cfg = long_hybrid;
            archive_cfg.arch = "dense";
            FusionModel model(archive_cfg);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 211);
            model.set_kv_host_budget_bytes(capacity * main_pages * page_bytes(model));
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            for (int32_t i = 3; i < 21; ++i) turn(model, std::vector<int32_t>(main_len, i), 1);
            CudaReviewTestAccess::verify_archives(model, capacity);
            const auto oldest = static_cast<int32_t>(20 - capacity);
            if (!CudaReviewTestAccess::has_archive(model, std::vector<int32_t>(main_len, oldest)) ||
                CudaReviewTestAccess::has_archive(model, std::vector<int32_t>(main_len, oldest - 1)))
                throw std::runtime_error("Equal-value histories must fill the page budget in LRU order");
            if (capacity == 2) {
                const std::vector<int32_t> oversized(capacity * main_pages * kKvPageTokens + 1, 31);
                turn(model, oversized, 1);
                turn(model, std::vector<int32_t>(main_len, 32), 1);
                CudaReviewTestAccess::verify_archives(model, capacity);
                if (!CudaReviewTestAccess::has_archive(model, std::vector<int32_t>(main_len, 19)) ||
                    !CudaReviewTestAccess::has_archive(model, std::vector<int32_t>(main_len, 20)))
                    throw std::runtime_error("An impossible spill evicted usable history");
            }
        }
        {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto small = long_hybrid;
            small.arch = "dense";
            FusionModel model(small);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 215);
            model.set_kv_host_budget_bytes(main_pages * page_bytes(model));
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            // Both use eight KV pages. Crossing the old 1024-token boundary
            // must not decide which of these histories may be recovered.
            const std::vector<int32_t> shorter(1023, 7), longer(1024, 8);
            const auto expected = model.prefill_cached_cuda(ctx, shorter);
            model.prefill_cached_cuda(ctx, longer);
            if (!CudaReviewTestAccess::has_archive(model, shorter) ||
                model.prefill_cached_cuda(ctx, shorter, true, &prefilled) != expected || prefilled)
                throw std::runtime_error("A sub-1024 prompt lost its reusable checkpoint");
        }
        for (const size_t capacity : {size_t{3}, size_t{4}}) {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto small = long_hybrid;
            small.arch = "dense";
            FusionModel model(small);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 218);
            model.set_kv_host_budget_bytes(capacity * page_bytes(model));
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            // A and B share one complete device page. Evicting A frees two
            // host pages but also makes the shared page private to B.
            const std::vector<int32_t> a(3 * kKvPageTokens, 11);
            std::vector<int32_t> b(4 * kKvPageTokens, 12);
            std::copy_n(a.begin(), kKvPageTokens, b.begin());
            const auto logits_a = model.prefill_cached_cuda(ctx, a);
            const auto logits_b = model.prefill_cached_cuda(ctx, b, true, &prefilled);
            if (prefilled != static_cast<int>(b.size()) - kKvPageTokens ||
                model.num_slots() != 1 || model.cuda_cache_memory().host_kv_pages != 2)
                throw std::runtime_error("Expected two spilled pages and one shared device page");
            CudaReviewTestAccess::verify_archives(model, 1, kKvPageTokens);
            model.prefill_cached_cuda(ctx, std::vector<int32_t>(b.size(), 13));
            const auto& expected = capacity == 3 ? a : b;
            const auto& logits = capacity == 3 ? logits_a : logits_b;
            CudaReviewTestAccess::verify_archives(model, 1);
            if (!CudaReviewTestAccess::has_archive(model, expected) ||
                model.prefill_cached_cuda(ctx, expected, true, &prefilled) != logits || prefilled)
                throw std::runtime_error("Shared-page replacement destroyed the recoverable archive");
        }
        {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto small = long_hybrid;
            small.arch = "dense";
            FusionModel model(small);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 219);
            model.set_kv_host_budget_bytes(page_bytes(model));
            CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
            // One full shared page plus one token: writing B makes A's
            // second page private, so A cannot replace a one-page history.
            const std::vector<int32_t> saved(kKvPageTokens, 7), a(3 * kKvPageTokens, 8);
            std::vector<int32_t> b(4 * kKvPageTokens, 9);
            std::copy_n(a.begin(), kKvPageTokens + 1, b.begin());
            const auto expected = model.prefill_cached_cuda(ctx, saved);
            model.prefill_cached_cuda(ctx, a);
            model.prefill_cached_cuda(ctx, b, true, &prefilled);
            if (prefilled != static_cast<int>(b.size()) - kKvPageTokens - 1 ||
                !CudaReviewTestAccess::has_archive(model, saved) ||
                model.prefill_cached_cuda(ctx, saved, true, &prefilled) != expected || prefilled)
                throw std::runtime_error("Partial-page fork evicted an archive before checking copy-on-write");
        }
        for (const size_t free_host : {size_t{0}, size_t{1}}) {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto small = long_hybrid;
            small.arch = "dense";
            FusionModel model(small);
            model.enable_secondary_cache_slot(true);
            model.init_synthetic(ctx, 216);
            const auto bytes = page_bytes(model);
            model.set_kv_host_budget_bytes(free_host);
            // Two 9-page branches share two complete pages. An unrelated
            // branch cannot use a single host byte as a full spill page.
            model.set_kv_vram_budget_bytes((2 * main_pages - 2) * bytes);
            const std::vector<int32_t> a(main_len, 13);
            auto b = a;
            std::fill(b.begin() + 2 * kKvPageTokens, b.end(), 14);
            model.prefill_cached_cuda(ctx, a);
            model.prefill_cached_cuda(ctx, free_host ? std::vector<int32_t>(main_len, 15) : b);
            if (model.num_slots() != (free_host ? 1 : 2))
                throw std::runtime_error("Secondary slot ignored exact spill capacity or shared KV pages");
        }
        {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto small = long_hybrid;
            small.arch = "dense";
            FusionModel model(small);
            model.enable_secondary_cache_slot(true);
            model.set_num_slots(2);
            model.init_synthetic(ctx, 217);
            model.set_kv_host_budget_bytes(0);
            const std::vector<int32_t> primary(small.dense.max_seq_len - 1, 11);
            std::vector<int32_t> background(2070, 9);
            const auto saved = model.prefill_cached_cuda(ctx, primary);
            model.prefill_cached_cuda(ctx, background);
            for (int id = 10; id <= 13; ++id) {
                background.back() = id;
                model.prefill_cached_cuda(ctx, background, true, &prefilled);
                if (prefilled != 1 || model.cuda_cache_memory().archived_slots)
                    throw std::runtime_error("A short tail rewrite created unnecessary archival work");
            }
            if (model.prefill_cached_cuda(ctx, primary, true, &prefilled) != saved || prefilled)
                throw std::runtime_error("A tiny fork displaced the longer primary history");
        }
        {
            const auto root = std::filesystem::temp_directory_path() /
                ("fusionrt-session-cache-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            const auto persistent = root / "persistent";
            const auto temporary = root / "temporary";
            auto archive_cfg = long_hybrid;
            constexpr auto seed = 215;
            ctx.set_kv_dtype(DType::F32);
            constexpr size_t mib = 1 << 20;
            std::vector<int32_t> a(1100, 3), short_turn(200, 9), again, reference;
            int cached = 0, expected = 0;
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(archive_cfg);
                model.configure_kv_disk_cache(persistent, 64 * mib, 1024);
                model.configure_nvme_kv(32 * mib, temporary);
                model.enable_secondary_cache_slot(true);
                model.init_synthetic(ctx, seed);
                model.set_kv_host_budget_bytes(16 * mib);
                CudaReviewTestAccess::checkpoint_reserve_override(model) = std::numeric_limits<size_t>::max() / 2;
                again = turn(model, a, 2);
                again.pop_back();
                expected = static_cast<int>(again.size());
                again.push_back(11);
                turn(model, short_turn, 1);
                if (!CudaReviewTestAccess::demote_archive(model))
                    throw std::runtime_error("Archive recurrent checkpoint did not reach NVMe");
                reference = turn(model, again, 2, &cached);
                if (cached != expected) throw std::runtime_error("NVMe recurrent checkpoint did not restore");
                model.reset_kv_and_state(ctx);
                if (reference != turn(model, again, 2, nullptr, false))
                    throw std::runtime_error("NVMe recurrent checkpoint changed greedy tokens");
            }
            // A large archive can share only a short template with the next request.
            // Check the reusable prefix, including the final token replay for dense KV.
            const auto dense_dir = root / "dense";
            auto dense = cfg;
            dense.dense.max_seq_len = long_hybrid.dense.max_seq_len;
            constexpr int minimum = 1024;
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(dense);
                model.configure_kv_disk_cache(dense_dir, 64 * mib, minimum);
                model.init_synthetic(ctx, seed);
                turn(model, a, 2);
                model.flush_kv_disk_cache(ctx);
            }
            const auto check_prefix = [&](int common, bool append, int hit) {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(dense);
                model.configure_kv_disk_cache(dense_dir, 64 * mib, minimum);
                model.init_synthetic(ctx, seed);
                std::vector<int32_t> prompt(a.begin(), a.begin() + common);
                if (append) prompt.push_back(9);
                turn(model, prompt, 1, &cached);
                const auto stats = model.cuda_cache_memory().disk_prefix;
                if (cached != hit || stats.attempts != static_cast<uint64_t>(hit > 0) ||
                    stats.hits != stats.attempts || stats.restored_tokens != static_cast<uint64_t>(hit))
                    throw std::runtime_error("Disk restore ignored the usable prefix minimum");
            };
            check_prefix(minimum - 1, true, 0);
            check_prefix(minimum, false, 0);
            check_prefix(minimum, true, minimum);
            const auto corrupt_snapshots = [](const auto& directory) {
                for (const auto& item : std::filesystem::directory_iterator(directory)) {
                    if (item.path().extension() != ".frtkv") continue;
                    std::fstream corrupt(item.path(), std::ios::binary | std::ios::in | std::ios::out);
                    corrupt.seekg(-5, std::ios::end);
                    char b = 0;
                    corrupt.get(b);
                    corrupt.seekp(-5, std::ios::end);
                    corrupt.put(static_cast<char>(static_cast<unsigned char>(b) ^ 1U));
                }
            };
            // A corrupt longer disk match must not hide a live prefix in a paused slot.
            corrupt_snapshots(dense_dir);
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(dense);
                model.set_num_slots(2);
                model.configure_kv_disk_cache(dense_dir, 64 * mib, minimum);
                model.init_synthetic(ctx, seed);
                const std::vector<int32_t> prefix(a.begin(), a.begin() + minimum - 1);
                turn(model, prefix, 1);
                turn(model, short_turn, 1);
                const auto result = turn(model, a, 2, &cached);
                const auto stats = model.cuda_cache_memory().disk_prefix;
                if (cached != static_cast<int>(prefix.size()) || stats.attempts != 1 || stats.hits || stats.restored_tokens)
                    throw std::runtime_error("Bad disk match hid live KV: cached=" + std::to_string(cached) +
                                             " attempts=" + std::to_string(stats.attempts));
                if (result != turn(model, a, 2, nullptr, false))
                    throw std::runtime_error("Live fallback after disk failure changed generation");
            }
            std::filesystem::remove_all(dense_dir);
            // The saved answer extends beyond the prompt checkpoint. Raising
            // the restore minimum must also exclude that shorter checkpoint.
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(archive_cfg);
                model.configure_kv_disk_cache(persistent, 64 * mib, static_cast<unsigned>(expected));
                model.init_synthetic(ctx, seed);
                turn(model, a, 1, &cached);
                if (cached || model.cuda_cache_memory().disk_prefix.attempts)
                    throw std::runtime_error("Restored recurrent checkpoint below disk prefix minimum");
            }
            const auto replay = [&](const HybridModelConfig& config, uint64_t new_seed, DType dtype,
                                    bool expect_import = false) {
                auto weights = ctx.weight_arena().scoped_rewind();
                ctx.set_kv_dtype(dtype);
                FusionModel model(config);
                model.configure_kv_disk_cache(persistent, 64 * mib, 1024);
                model.init_synthetic(ctx, new_seed);
                auto tokens = turn(model, again, 2, &cached);
                const auto stats = model.cuda_cache_memory().disk_prefix;
                if (!stats.enabled || stats.attempts != static_cast<uint64_t>(expect_import) ||
                    stats.hits != static_cast<uint64_t>(cached > 0) ||
                    stats.restored_tokens != static_cast<uint64_t>(cached))
                    throw std::runtime_error("Persistent prefix restore counters disagree with replay");
                return tokens;
            };
            const auto dtype = DType::F32;
            const auto resumed = replay(archive_cfg, seed, dtype, true);
            if (cached != expected || resumed != reference)
                throw std::runtime_error("Restarted disk-cache tokens differ from cold generation");
            auto modified = archive_cfg;
            modified.dense.max_seq_len += 128;
            replay(modified, seed, dtype);
            if (cached) throw std::runtime_error("Disk cache accepted changed runtime context");
            replay(archive_cfg, seed + 1, dtype);
            if (cached) throw std::runtime_error("Disk cache accepted changed model fingerprint");
            const auto alternate = dtype == DType::F16 ? DType::F32 : DType::F16;
            replay(archive_cfg, seed, alternate);
            if (cached) throw std::runtime_error("Disk cache accepted changed KV dtype");
            // A bad exact match must not hide the valid shorter recurrent checkpoint.
            const auto mixed = root / "mixed";
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                ctx.set_kv_dtype(dtype);
                FusionModel model(archive_cfg);
                model.configure_kv_disk_cache(mixed, 64 * mib, 1024);
                model.init_synthetic(ctx, seed);
                turn(model, again, 2);
                model.flush_kv_disk_cache(ctx);
            }
            corrupt_snapshots(mixed);
            for (const auto& item : std::filesystem::directory_iterator(persistent))
                if (item.path().extension() == ".frtkv")
                    std::filesystem::copy_file(item.path(), mixed / item.path().filename());
            {
                auto weights = ctx.weight_arena().scoped_rewind();
                FusionModel model(archive_cfg);
                model.configure_kv_disk_cache(mixed, 64 * mib, 1024);
                model.init_synthetic(ctx, seed);
                const auto recovered = turn(model, again, 2, &cached);
                const auto stats = model.cuda_cache_memory().disk_prefix;
                if (recovered != reference || cached != expected || stats.attempts != 2 || stats.hits != 1 ||
                    stats.restored_tokens != static_cast<uint64_t>(expected))
                    throw std::runtime_error("Corrupted longer snapshot masked a valid shorter prefix");
            }
            std::filesystem::remove_all(mixed);
            corrupt_snapshots(persistent);
            const auto fallback = replay(archive_cfg, seed, dtype, true);
            if (cached || fallback != reference) throw std::runtime_error("Corrupted disk cache did not recompute");
            // Verify NVFP4 KV + GDN recurrent snapshot round-trips bit-exactly via persistent disk cache.
            {
                const auto nvfp4_dir = root / "nvfp4_persistent";
                std::vector<int32_t> nv_ref, nv_again;
                int nv_cached = 0, nv_expected = 0;
                {
                    auto weights = ctx.weight_arena().scoped_rewind();
                    ctx.set_kv_dtype(DType::NVFP4);
                    FusionModel model(archive_cfg);
                    model.configure_kv_disk_cache(nvfp4_dir, 64 * mib, 1024);
                    model.init_synthetic(ctx, seed);
                    nv_again = turn(model, a, 2);
                    model.flush_kv_disk_cache(ctx);
                    nv_again.pop_back();
                    nv_expected = static_cast<int>(nv_again.size());
                    nv_again.push_back(11);
                    nv_ref = turn(model, nv_again, 2, &nv_cached);
                    if (nv_cached != nv_expected) throw std::runtime_error("NVFP4 in-memory prefix cache missed");
                }
                {
                    auto weights = ctx.weight_arena().scoped_rewind();
                    ctx.set_kv_dtype(DType::NVFP4);
                    FusionModel model(archive_cfg);
                    model.configure_kv_disk_cache(nvfp4_dir, 64 * mib, 1024);
                    model.init_synthetic(ctx, seed);
                    const auto nv_resumed = turn(model, nv_again, 2, &nv_cached);
                    if (nv_cached != nv_expected || nv_resumed != nv_ref)
                        throw std::runtime_error("NVFP4 persistent disk cache tokens differed from cold generation");
                }
                std::filesystem::remove_all(nvfp4_dir);
                ctx.set_kv_dtype(DType::F32);
            }
            for (const auto& item : std::filesystem::directory_iterator(persistent)) std::filesystem::remove(item.path());
            std::filesystem::remove(persistent);
            std::filesystem::remove(temporary);
            std::filesystem::remove(root);
        }
        {
            static_assert(single_sweep_checkpoint(0, 11264, 4096, true) == 4096);
            static_assert(single_sweep_checkpoint(4096, 11264, 4096, true) == 11264);
            static_assert(single_sweep_checkpoint(0, 11264, 4096, false) == 11264);
            auto archive_cfg = long_hybrid;
            archive_cfg.arch = "dense";
            FusionModel model(archive_cfg);
            model.enable_secondary_cache_slot(true);
            model.set_num_slots(2);  // exercise two live slots under the adaptive single-slot policy
            model.init_synthetic(ctx, 212);
            model.set_kv_host_budget_bytes(160 * page_bytes(model));
            std::vector<int32_t> a(1100, 15), b(1100, 16);
            auto a_next = turn(model, a, 4);
            auto b_next = turn(model, b, 4);
            a_next.pop_back();
            b_next.pop_back();
            const auto a_cached = static_cast<int>(a_next.size());
            const auto b_cached = static_cast<int>(b_next.size());
            a_next.push_back(27);
            b_next.push_back(28);
            turn(model, std::vector<int32_t>(200, 18), 2);
            if (!CudaReviewTestAccess::has_archive(model, a))
                throw std::runtime_error("Title generation evicted a long turn from an adaptive CUDA slot");
            int cached = -1;
            turn(model, a_next, 2, &cached);
            if (cached != a_cached) throw std::runtime_error("Adaptive CUDA archive A prefix was lost");
            turn(model, b_next, 2, &cached);
            if (cached != b_cached) throw std::runtime_error("Adaptive CUDA archive B prefix was lost");
        }
        for (const bool room : {false, true}) {
            auto rewind = ctx.weight_arena().scoped_rewind();
            auto archive_cfg = long_hybrid;
            archive_cfg.arch = "dense";
            FusionModel model(archive_cfg);
            model.enable_secondary_cache_slot(true);
            model.set_num_slots(2);
            model.init_synthetic(ctx, 213);
            const size_t branch_pages = (main_len + kKvPageTokens - 1) / kKvPageTokens;
            model.set_kv_host_budget_bytes((room ? branch_pages : branch_pages - 1) * page_bytes(model));
            const std::vector<int32_t> a(main_len, 15), b(main_len, 16);
            auto c = a;
            std::fill(c.begin() + 2 * kKvPageTokens, c.end(), 17);
            model.prefill_cached_cuda(ctx, a);
            const auto original_b = model.prefill_cached_cuda(ctx, b);
            model.prefill_cached_cuda(ctx, c, true, &prefilled);
            if (prefilled != main_len - 2 * kKvPageTokens)
                throw std::runtime_error("Long branch did not fork from the expected live prefix");
            CudaReviewTestAccess::verify_archives(model, room ? 1 : 0);
            if (room && !CudaReviewTestAccess::has_archive(model, b))
                throw std::runtime_error("Long branch discarded the other live history despite free spill space");
            const auto resumed_b = model.prefill_cached_cuda(ctx, b, true, &prefilled);
            if (prefilled != (room ? 0 : main_len) || resumed_b != original_b)
                throw std::runtime_error("Unexpected cache hit or changed logits after long-branch eviction");
        }
        std::cout << "  [PASS] Secondary cache slot + Host KV spill protects the main cache across divergent requests\n";
    }
}

void test_tiered_cuda_kv() {
    CudaContext ctx(0, 32, 32);
    HybridModelConfig cfg;
    cfg.num_layers = 2;
    cfg.vocab_size = 64;
    cfg.dense.hidden_size = cfg.dense.intermediate_size = 128;
    cfg.dense.num_attention_heads = cfg.dense.num_key_value_heads = 2;
    cfg.dense.head_dim = 64;
    cfg.dense.max_seq_len = 384;
    const auto elements = kKvPageTokens * cfg.dense.num_key_value_heads * cfg.dense.head_dim;
    const size_t q8 = cfg.num_layers * kv_row_nbytes(DType::Q8_0, elements);
    const size_t f16 = cfg.num_layers * kv_row_nbytes(DType::F16, elements);
    const size_t mixed = cfg.num_layers * kv_row_nbytes(DType::K8V4, elements);
    if (mixed * 68 != q8 * 52 || mixed * 128 != f16 * 52)
        throw std::runtime_error("K8V4 KV must save 23.5% vs Q8_0 and 59.4% vs F16");
    const std::vector<int32_t> a(300, 1);
    auto b = a;
    std::fill(b.begin() + kKvPageTokens, b.end(), 2);
    auto resumed_prompt = a;
    resumed_prompt.push_back(3);

    auto run = [&](size_t page_bytes, size_t budget, size_t host_budget) {
        const auto mark = ctx.weight_arena().mark();
        FusionModel model(cfg);
        model.set_num_slots(2);
        model.set_kv_vram_budget_bytes(budget);
        model.set_kv_host_budget_bytes(host_budget);
        model.init_synthetic(ctx, 41);
        int prefilled = 0;
        model.prefill_cached_cuda(ctx, a);
        model.prefill_cached_cuda(ctx, b, true, &prefilled);
        const auto paused = model.cuda_cache_memory();
        if (paused.kv_page_ins || paused.kv_page_outs != (budget ? 2u : 0u) ||
            (budget && paused.kv_vram_budget_bytes != budget))
            throw std::runtime_error("Tiered KV must count each evicted physical page once");
        if (prefilled != 300 - kKvPageTokens ||
            (budget && (paused.kv_pages != 3 || paused.kv_reserved_bytes != budget ||
                        paused.host_kv_pages != 2 || paused.host_kv_bytes != 2 * page_bytes)) ||
            (!budget && (paused.kv_pages != 5 || paused.host_kv_bytes != 0))) {
            throw std::runtime_error("Tiered KV must spill only the paused slot's two private pages");
        }
        model.prefill_cached_cuda(ctx, resumed_prompt, true, &prefilled);
        const auto active = model.cuda_cache_memory();
        if (active.kv_page_ins != (budget ? 2u : 0u) || active.kv_page_outs != (budget ? 4u : 0u))
            throw std::runtime_error("Tiered KV must count both directions of a full-tier exchange");
        if (prefilled != 1 || (budget && (active.kv_reserved_bytes > budget || active.host_kv_pages != 2))) {
            throw std::runtime_error("Tiered KV must restore the prefix and prefill only the new token");
        }
        std::vector<float> logits = model.forward_token_cuda(ctx, 4, static_cast<int>(resumed_prompt.size()), true, true);
        ctx.weight_arena().reset(mark);
        return logits;
    };
    for (const auto dtype : {DType::F32, DType::F16, DType::BF16, DType::F8_E4M3,
                             DType::Q8_0, DType::K8V4, DType::K4V4}) {
        ctx.set_kv_dtype(dtype);
        const size_t page_bytes = cfg.num_layers * kv_row_nbytes(dtype, elements);
        const size_t vram_budget = 3 * page_bytes;
        const auto unspilled = run(page_bytes, 0, 0);
        const auto spilled = run(page_bytes, vram_budget, 4 * page_bytes);
        const auto full_host = run(page_bytes, vram_budget, 2 * page_bytes);
        if (spilled != unspilled || full_host != unspilled)
            throw std::runtime_error("Tiered KV decode logits differ after restore");
        std::cout << "  [PASS] Tiered " << dtype_name(dtype) << " KV: GPU " << vram_budget
                  << " B, pinned host " << 2 * page_bytes << " B (2 pages), reused 300 tokens, max_abs=0\n";
    }
    for (const auto dtype : {DType::F32, DType::F16, DType::Q8_0, DType::K8V4}) {
        auto scratch = ctx.scratch_arena().scoped_rewind();
        const auto view = [&] { return make_cuda_kv_view(ctx.scratch_arena(), dtype, kKvPageTokens, 1, 32); };
        const auto a_view = view(), b_view = view(), c_view = view();
        CudaKvPool pool;
        CudaKvPool::Table a_slot, b_slot, c_slot;
        pool.set_kv_vram_budget_bytes(a_view.page_bytes());
        pool.set_kv_host_budget_bytes(2 * a_view.page_bytes());
        auto page = [](const CudaKvView& v) {
            uint8_t* ptr = nullptr;
            FUSIONRT_CUDA_CHECK(cudaMemcpy(&ptr, v.pages, sizeof(ptr), cudaMemcpyDeviceToHost));
            return ptr;
        };
        auto byte = [&](const CudaKvView& v) {
            uint8_t n = 0;
            FUSIONRT_CUDA_CHECK(cudaMemcpy(&n, page(v), 1, cudaMemcpyDeviceToHost));
            return n;
        };
        pool.ensure(ctx, std::span(&a_view, 1), a_slot, 0, kKvPageTokens);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(page(a_view), 71, a_view.page_bytes(), ctx.stream()));
        pool.fork(b_slot, a_slot, kKvPageTokens);
        const std::array shared_owners{&a_slot, &b_slot};
        pool.ensure(ctx, std::span(&c_view, 1), c_slot, 0, kKvPageTokens, shared_owners);
        if (pool.host_pages() != 1 || pool.spilled_pages(a_slot, kKvPageTokens) != 1 ||
            pool.spilled_pages(b_slot, kKvPageTokens) != 1)
            throw std::runtime_error("A shared paused prefix must occupy only one pinned host page");
        const std::array pause_c{&c_slot};
        pool.ensure(ctx, std::span(&a_view, 1), a_slot, kKvPageTokens, kKvPageTokens, pause_c);
        if (byte(a_view) != 71) throw std::runtime_error("Restoring a shared prefix changed KV data");
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(page(a_view), 99, a_view.page_bytes(), ctx.stream()));
        const std::array pause_a{&a_slot};
        pool.ensure(ctx, std::span(&b_view, 1), b_slot, kKvPageTokens, kKvPageTokens, pause_a);
        if (byte(b_view) != 71 || pool.host_pages() != 2)
            throw std::runtime_error("Full-tier exchange must not overwrite another slot's shared prefix");

        pool.truncate(a_slot, 0);
        pool.truncate(b_slot, 0);
        pool.truncate(c_slot, 0);
        pool.ensure(ctx, std::span(&a_view, 1), a_slot, 0, kKvPageTokens);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(page(a_view), 37, a_view.page_bytes(), ctx.stream()));
        pool.fork(b_slot, a_slot, kKvPageTokens / 2);
        pool.ensure(ctx, std::span(&b_view, 1), b_slot, kKvPageTokens / 2, kKvPageTokens, pause_a);
        if (byte(b_view) != 37 || pool.spilled_pages(a_slot, kKvPageTokens) != 1 || pool.pages() != 1)
            throw std::runtime_error("A fork should preserve the paused parent even with no spare device page for COW");
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(page(b_view), 63, b_view.page_bytes(), ctx.stream()));
        const std::array pause_b{&b_slot};
        pool.ensure(ctx, std::span(&a_view, 1), a_slot, kKvPageTokens, kKvPageTokens, pause_b);
        if (byte(a_view) != 37) throw std::runtime_error("Copy-on-write changed the parent's saved KV bytes");
        std::cout << "  [PASS] " << dtype_name(dtype) << " KV shared-prefix spill and full-tier exchange\n";
    }
}

HostTensor moe_test_weights(std::vector<int64_t> shape, DType dtype, std::mt19937_64& rng) {
    if (dtype == DType::F32) return rand_f32(shape, rng, 0.04f);
    if (dtype == DType::Q2_K) return model_io::quantize_host_matrix(rand_f32(shape, rng, 0.04f), dtype);
    auto result = HostTensor::create(shape, dtype);
    if (dtype == DType::Q4_K) {
        for (size_t i = 0; i < result.storage.size() / sizeof(BlockQ4_K); ++i) {
            auto& block = result.data<BlockQ4_K>()[i];
            block.d = fp32_to_fp16(0.00018f);
            block.dmin = fp32_to_fp16(0.00135f);
            for (auto& scale : block.scales) scale = static_cast<uint8_t>(rng());
            for (auto& q : block.qs) q = static_cast<uint8_t>(rng());
        }
    } else if (dtype == DType::Q5_K) {
        for (size_t i = 0; i < result.storage.size() / sizeof(BlockQ5_K); ++i) {
            auto& block = result.data<BlockQ5_K>()[i];
            block.d = fp32_to_fp16(0.00009f);
            block.dmin = fp32_to_fp16(0.00135f);
            for (auto& scale : block.scales) scale = static_cast<uint8_t>(rng());
            for (auto& q : block.qs) q = static_cast<uint8_t>(rng());
            for (auto& q : block.qh) q = static_cast<uint8_t>(rng());
        }
    } else if (dtype == DType::Q6_K) {
        for (size_t i = 0; i < result.storage.size() / sizeof(BlockQ6_K); ++i) {
            auto& block = result.data<BlockQ6_K>()[i];
            block.d = fp32_to_fp16(0.000023f);
            for (auto& scale : block.scales) scale = static_cast<int8_t>(rng());
            for (auto& q : block.ql) q = static_cast<uint8_t>(rng());
            for (auto& q : block.qh) q = static_cast<uint8_t>(rng());
        }
    } else if (dtype == DType::Q4_0) {
        for (size_t i = 0; i < result.storage.size() / sizeof(BlockQ4_0); ++i) {
            auto& block = result.data<BlockQ4_0>()[i];
            block.d = fp32_to_fp16(0.009f);
            for (auto& q : block.qs) q = static_cast<uint8_t>(rng());
        }
    } else if (dtype == DType::Q8_0) {
        for (size_t i = 0; i < result.storage.size() / sizeof(BlockQ8_0); ++i) {
            auto& block = result.data<BlockQ8_0>()[i];
            block.d = fp32_to_fp16(0.0005f);
            for (auto& q : block.qs) q = static_cast<int8_t>(rng());
        }
    }
    return result;
}

void test_cuda_native_quantized_moe() {
    constexpr int H = 256, I = 256, E = 8, resident = 3, V = 64;
    struct Fixture {
        std::filesystem::path path = "test-u4-moe.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    CudaContext ctx(0, 0, 32);
    ctx.set_cpu_moe_q8(false);
    for (const auto dtype : {DType::Q4_0, DType::Q2_K, DType::Q4_K, DType::Q6_K, DType::F32}) {
        const std::string arch = dtype == DType::Q2_K ? "llama" : "qwen3moe";
        const auto prefix = arch + ".";
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", arch}, {prefix + "block_count", uint32_t{1}},
            {prefix + "embedding_length", uint32_t{H}}, {prefix + "attention.head_count", uint32_t{8}},
            {prefix + "attention.head_count_kv", uint32_t{2}}, {prefix + "feed_forward_length", uint32_t{I}},
            {prefix + "expert_count", uint32_t{E}}, {prefix + "expert_used_count", uint32_t{2}}
        };
        FusionModel model(HybridModelConfig{});
        model.set_device_profile(ctx, {});
        const bool normalize = dtype != DType::Q6_K;
        meta[prefix + "expert_weights_norm"] = normalize;
        std::mt19937_64 rng(841);
        auto embeddings = rand_f32({V, H}, rng, 0.1f);
        for (int t = 0; t < V; ++t) embeddings.data<float>()[t * H] = 0.35f;
        HostTensor router({E, H}, DType::F32);
        // With a zero attention output, the positive first hidden feature routes to one hot and one cold expert.
        router.data<float>()[H] = 0.9f;
        router.data<float>()[6 * H] = 0.7f;
        std::vector<std::pair<std::string, HostTensor>> weights{
            {"token_embd.weight", std::move(embeddings)}, {"output_norm.weight", make_ones_f32({H})},
            {"blk.0.attn_norm.weight", make_ones_f32({H})}, {"blk.0.ffn_norm.weight", make_ones_f32({H})},
            {"blk.0.attn_q.weight", rand_f32({H, H}, rng)}, {"blk.0.attn_k.weight", rand_f32({64, H}, rng)},
            {"blk.0.attn_q_norm.weight", make_ones_f32({32})}, {"blk.0.attn_k_norm.weight", make_ones_f32({32})},
            {"blk.0.attn_v.weight", rand_f32({64, H}, rng)}, {"blk.0.attn_output.weight", HostTensor({H, H}, DType::F32)},
            {"blk.0.ffn_gate_inp.weight", std::move(router)},
            {"blk.0.ffn_gate_shexp.weight", rand_f32({I, H}, rng, 0.035f)},
            {"blk.0.ffn_up_shexp.weight", rand_f32({I, H}, rng, 0.035f)},
            {"blk.0.ffn_down_shexp.weight", rand_f32({H, I}, rng, 0.035f)},
            {"blk.0.ffn_down_exps.weight", moe_test_weights({E, H, I}, dtype, rng)}
        };
        const bool split = dtype == DType::Q4_K || dtype == DType::Q6_K;
        const auto gate_type = dtype == DType::Q6_K ? DType::Q4_K : dtype;
        const auto up_type = dtype == DType::Q4_K ? DType::Q8_0 : gate_type;
        weights.emplace_back(split ? "blk.0.ffn_gate_exps.weight" : "blk.0.ffn_gate_up_exps.weight",
                             moe_test_weights({E, split ? I : 2 * I, H}, gate_type, rng));
        if (split) weights.emplace_back("blk.0.ffn_up_exps.weight", moe_test_weights({E, I, H}, up_type, rng));
        std::string error;
        if (!GgufFile::write_v3(fixture.path.string(), meta, weights, &error)) throw std::runtime_error(error);

        const size_t gate_bytes = (split ? I : 2 * I) * row_nbytes(gate_type, H);
        const size_t down_bytes = H * row_nbytes(dtype, I);
        const size_t up_bytes = split ? I * row_nbytes(up_type, H) : 0;
        auto load = [&](int expert_override, int expected, int context = 32) {
            model.set_moe_gpu_experts(expert_override);
            if (!model.load_gguf(ctx, fixture.path.string(), &error, context)) throw std::runtime_error(error);
            const auto& layer = model.moe_layers().at(0);
            const int cold = E - expected;
            if (!layer.cfg.has_shared_expert || layer.cfg.top_k != 2 ||
                layer.cfg.norm_topk_prob != normalize || !model.config().dense.qk_norm ||
                model.config().moe.gpu_resident_experts != expected || layer.cfg.gpu_resident_experts != expected ||
                layer.gpu_gate_up_w.dtype != gate_type || layer.gpu_down_w.dtype != dtype ||
                layer.gpu_gate_up_w.nbytes() != expected * gate_bytes ||
                layer.gpu_down_w.nbytes() != expected * down_bytes ||
                layer.gpu_up_w.nbytes() != expected * up_bytes ||
                layer.cpu_gate_up_w.bytes().size() != cold * gate_bytes ||
                layer.cpu_down_w.bytes().size() != cold * down_bytes ||
                layer.cpu_up_w.bytes().size() != cold * up_bytes ||
                !layer.cpu_gate_up_w.storage.empty() || !layer.cpu_down_w.storage.empty() || !layer.cpu_up_w.storage.empty() ||
                (cold && (layer.cpu_gate_up_w.desc.dtype != gate_type || layer.cpu_down_w.desc.dtype != dtype)) ||
                (split && (layer.gpu_up_w.dtype != up_type || (cold && layer.cpu_up_w.desc.dtype != up_type)))) {
                throw std::runtime_error("MoE placement or native expert dtype/byte count is incorrect");
            }
        };
        auto logits = [&] {
            const std::vector<int32_t> prompt{2, 3, 4, 5, 6, 7, 8, 9};
            auto prefill = model.forward_prefill_cuda(ctx, prompt, 0);
            auto decode = model.forward_token_cuda(ctx, 10, static_cast<int>(prompt.size()), true, true);
            return std::pair{std::move(prefill), std::move(decode)};
        };
        load(E, E);
        const size_t full_arena = ctx.weight_arena().capacity();
        const auto gpu = logits();
        if (dtype == DType::Q4_0) {
            FusionModel second(HybridModelConfig{});
            second.set_moe_gpu_experts(E);
            if (!second.load_gguf(ctx, fixture.path.string(), &error, 32))
                throw std::runtime_error("Two models must be able to load on one CUDA context: " + error);
            const auto before = second.forward_prefill_cuda(ctx, {2, 3, 4}, 0);
            load(resident, resident);
            if (second.forward_prefill_cuda(ctx, {2, 3, 4}, 0) != before)
                throw std::runtime_error("Reloading one model changed the other model's live CUDA weights");
        } else {
            load(resident, resident);
        }
        const auto hybrid = logits();
        DeviceProfile profile;
        const size_t kv_bytes = 2 * kKvPageTokens * 64 * sizeof(float);
        profile.vram_total_mb = reload_profile_limit(ctx, model, kv_bytes + 256 + full_arena -
                                                     (E - resident) * (gate_bytes + up_bytes + down_bytes));
        profile.cpu_q4_gemv_gbps = 51.38;
        profile.pcie_h2d_gbps = 14.24;
        model.set_device_profile(ctx, profile);
        load(-1, resident);
        const auto automatic = logits();
        const double tolerance = dtype == DType::F32 ? 1e-6 : 1e-4;
        auto compare = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double diff_sq = 0.0, ref_sq = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double diff = static_cast<double>(a[i]) - b[i];
                diff_sq += diff * diff;
                ref_sq += static_cast<double>(a[i]) * a[i];
            }
            const double rel_l2 = std::sqrt(diff_sq / ref_sq);
            if (!(rel_l2 < tolerance)) throw std::runtime_error("GPU vs hybrid MoE logits differ");
            return rel_l2;
        };
        if (automatic != hybrid) throw std::runtime_error("MoE auto placement must match the explicit split");
        if (dtype == DType::Q2_K || dtype == DType::Q4_K || dtype == DType::Q6_K) {
            ctx.set_cpu_moe_q8(true);
            const auto integer = logits();
            ctx.set_cpu_moe_q8(false);
            expect_close(integer.first, {hybrid.first.begin(), hybrid.first.end()}, 0.02, 0.02,
                         "Q8_K hybrid prefill vs F32 activation");
            expect_close(integer.second, {hybrid.second.begin(), hybrid.second.end()}, 0.02, 0.02,
                         "Q8_K hybrid decode vs F32 activation");
        }
        std::cout << "  [PASS] Native " << dtype_name(dtype) << " MoE 8x top-2 + shared: gpu_resident=3 cpu_cold=5"
                  << " prefill(M=8) rel_l2=" << compare(gpu.first, hybrid.first)
                  << " decode(M=1) rel_l2=" << compare(gpu.second, hybrid.second) << '\n';
        if (dtype == DType::F32) {
            constexpr int context = 4096, base = E - 2;
            model.set_device_profile(ctx, {});
            load(E, E, context);
            profile.vram_total_mb = reload_profile_limit(ctx, model, ctx.weight_arena().capacity() + 256 +
                (context / kKvPageTokens) * kv_bytes - (E - base) * (gate_bytes + down_bytes));
            model.set_device_profile(ctx, profile);
            load(-1, base, context);
            const auto short_result = model.generate_cuda(ctx, {1, 2, 3}, 4);
            const auto borrowed = model.cuda_borrowed_expert_bytes();
            if (!borrowed || model.moe_layers()[0].cfg.gpu_resident_experts != E)
                throw std::runtime_error("Short request must allow experts to borrow unused KV memory");
            const auto long_result = model.generate_cuda(ctx, std::vector<int32_t>(1152, 1), 4);
            if (model.cuda_borrowed_expert_bytes() != 0 || model.moe_layers()[0].cfg.gpu_resident_experts != base ||
                long_result.size() != 1152 + 4)
                throw std::runtime_error("Growing KV cache must reclaim borrowed expert memory");
            if (model.generate_cuda(ctx, {1, 2, 3}, 4) != short_result || model.cuda_borrowed_expert_bytes() != borrowed)
                throw std::runtime_error("After the KV cache resets, expert re-promotion must preserve output");
            auto& allocate = CudaReviewTestAccess::allocator(model);
            const auto normal = allocate;
            static int attempts = 0;
            static cudaError_t oom = cudaSuccess;
            attempts = 0;
            allocate = [](void** address, size_t bytes) {
                if (++attempts != 1) return cudaMalloc(address, bytes);
                // Larger than the GPU virtual address space, so this fails without consuming VRAM.
                oom = cudaMalloc(address, std::numeric_limits<size_t>::max() / 2);
                return oom;
            };
            const auto recovered = model.generate_cuda(ctx, {1, 2, 3}, 4);
            allocate = normal;
            if (oom != cudaErrorMemoryAllocation || attempts != 2 || model.cuda_borrowed_expert_bytes() != 0 ||
                recovered.size() != short_result.size() || model.moe_layers()[0].cfg.gpu_resident_experts != base)
                throw std::runtime_error("Actual CUDA KV allocation failure must reclaim the borrowed slab and retry");
            std::cout << "  [PASS] CUDA allocation OOM evicts borrowed experts before retry\n";

            model.set_device_profile(ctx, {});
            model.set_num_slots(2);
            model.set_kv_vram_budget_bytes(3 * kv_bytes);
            model.set_kv_host_budget_bytes(kv_bytes);
            load(E, E, context);
            model.prefill_cached_cuda(ctx, std::vector<int32_t>(kKvPageTokens + 1, 1));
            int prefilled = 0;
            const std::vector<int32_t> active(2 * kKvPageTokens + 1, 2);
            const auto active_logits = model.prefill_cached_cuda(ctx, active, true, &prefilled);
            if (prefilled != static_cast<int>(active.size()) || active_logits.size() != V ||
                model.cuda_cache_memory().kv_pages != 3 || model.cuda_cache_memory().host_kv_pages != 0)
                throw std::runtime_error("When host KV cannot fit the spill, reclaim the paused prefix and retry");
            std::cout << "  [PASS] Full host KV recovery evicts the paused slot\n";
            FusionModel explicit_model(HybridModelConfig{});
            ctx.set_kv_dtype(std::nullopt);
            explicit_model.set_moe_gpu_experts(1);
            explicit_model.set_kv_vram_budget_bytes(2 * row_nbytes(DType::Q8_0, kKvPageTokens * 64));
            if (!explicit_model.load_gguf(ctx, fixture.path.string(), &error, 32, true) ||
                explicit_model.cuda_kv_dtype() != DType::Q8_0 ||
                explicit_model.moe_layers()[0].cfg.gpu_resident_experts != 1)
                throw std::runtime_error("Explicit expert count must still allow auto KV precision fallback");
            ctx.set_kv_dtype(DType::F32);
            std::cout << "  [PASS] Explicit GPU expert placement retains auto Q8_0 KV fallback\n";
            std::cout << "  [PASS] MoE expert slabs promote, yield to KV, and re-promote: " << borrowed << " bytes\n";
        }
        ctx.weight_arena().release();
    }
}

void test_cpu_moe_q8_dots() {
    constexpr int cols = 768, rows = 64;
    std::mt19937_64 rng(0x84);
    const auto input = rand_f32({cols}, rng);
    std::array<CpuQ8K, cols / 256> q8;
    cpu_moe_quantize_q8(input.data<float>(), q8.data(), cols);
    std::array<float, cols> quantized{};
    for (int i = 0; i < cols; ++i) quantized[i] = q8[i / 256].scale * q8[i / 256].values[i % 256];
    for (const auto dtype : {DType::Q2_K, DType::Q4_K, DType::Q5_K, DType::Q6_K}) {
        const auto dot = cpu_moe_q8_dot(dtype);
        if (!dot) continue;
        const auto w = moe_test_weights({1, rows, cols}, dtype, rng);
        const auto values = model_io::to_f32_host(w);
        const auto stride = row_nbytes(dtype, cols);
        const auto narrow = cpu_moe_vnni_dot(dtype);
        const auto wide = cpu_moe_vnni_dot(dtype, true);
        double error = 0.0, reference = 0.0, quant_error = 0.0;
        for (int row = 0; row < rows; ++row) {
            const auto* x = values.data<float>() + row * cols;
            const double expected = std::inner_product(quantized.begin(), quantized.end(), x, 0.0);
            const double exact = std::inner_product(input.data<float>(), input.data<float>() + cols, x, 0.0);
            const auto* weight = w.bytes().data() + row * stride;
            const double actual = dot(weight, q8.data(), cols);
            if (wide && narrow && narrow(weight, q8.data(), cols) != wide(weight, q8.data(), cols))
                throw std::runtime_error("256-bit and 512-bit VNNI must produce identical dots");
            error += (actual - expected) * (actual - expected);
            quant_error += (actual - exact) * (actual - exact);
            reference += expected * expected;
        }
        const double rel = std::sqrt(error / reference), quant_rel = std::sqrt(quant_error / reference);
        if (!(rel < 2e-6 && quant_rel < 0.02))
            throw std::runtime_error("Integer Q8_K dot parity failed");
        const char* kernel = dot == wide ? "VNNI-512" : dot == narrow ? "VNNI-256" : "AVX2";
        std::cout << "  [PASS] " << kernel << ' ' << dtype_name(dtype) << " x Q8_K scalar rel_l2=" << rel
                  << " F32_activation_rel_l2=" << quant_rel << '\n';
    }
    std::array<CpuQ8Small, cols / 32> q8_small;
    cpu_moe_quantize_q8_small(input.data<float>(), q8_small.data(), cols);
    for (int b = 0; b < cols / 32; ++b) {
        const auto* src = input.data<float>() + b * 32;
        float peak = 0.f;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(src[j]));
        const float inv = peak == 0.f ? 0.f : 127.f / peak;
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const auto reference = static_cast<int>(std::nearbyint(src[j] * inv));
            if (q8_small[b].values[j] != reference) throw std::runtime_error("Q8 small activation byte order or rounding");
            sum += reference;
        }
        if (q8_small[b].scale != peak / 127.f || q8_small[b].sum != sum)
            throw std::runtime_error("Q8 small activation scale or sum");
    }
    std::array<float, 32> nonfinite{};
    nonfinite[2] = std::numeric_limits<float>::infinity();
    nonfinite[5] = std::numeric_limits<float>::quiet_NaN();
    nonfinite[13] = -std::numeric_limits<float>::infinity();
    CpuQ8Small cleaned;
    cpu_moe_quantize_q8_small(nonfinite.data(), &cleaned, static_cast<int>(nonfinite.size()));
    if (cleaned.scale != 0.f || cleaned.sum != 0 || std::ranges::any_of(cleaned.values, [](int v) { return v != 0; }))
        throw std::runtime_error("Q8 small activation must ignore non-finite values");
    nonfinite[0] = std::numeric_limits<float>::min();
    nonfinite[1] = -nonfinite[0];
    cpu_moe_quantize_q8_small(nonfinite.data(), &cleaned, static_cast<int>(nonfinite.size()));
    if (cleaned.values[0] != 127 || cleaned.values[1] != -127 || cleaned.sum != 0)
        throw std::runtime_error("Q8 small activation reciprocal overflow");
    for (int i = 0; i < cols; ++i) quantized[i] = q8_small[i / 32].scale * q8_small[i / 32].values[i % 32];
    for (const auto dtype : {DType::Q4_0, DType::Q8_0}) {
        const auto dot = cpu_moe_vnni_small_dot(dtype);
        if (!dot) continue;
        const auto weights = moe_test_weights({1, rows, cols}, dtype, rng);
        const auto values = model_io::to_f32_host(weights);
        const auto stride = row_nbytes(dtype, cols);
        double squared_error = 0.0, squared_reference = 0.0;
        for (int row = 0; row < rows; ++row) {
            const double expected = std::inner_product(quantized.begin(), quantized.end(), values.data<float>() + row * cols, 0.0);
            const double actual = dot(weights.bytes().data() + row * stride, q8_small.data(), cols);
            squared_error += (actual - expected) * (actual - expected);
            squared_reference += expected * expected;
        }
        const double rel = std::sqrt(squared_error / squared_reference);
        if (!(rel < 2e-6)) throw std::runtime_error("VNNI Q8_0 dot parity failed");
        std::cout << "  [PASS] VNNI " << dtype_name(dtype) << " x Q8_0 scalar rel_l2=" << rel << '\n';
    }
}

void test_cpu_moe_multirow() {
    constexpr int hidden = 256, inter = 256, experts = 4, rows = 7, top_k = 2;
    const std::array<int32_t, rows * top_k> ids{1,2, 2,1, 2,3, 1,3, 2,3, 2,1, 3,1};
    std::array<float, rows * top_k> weights{};
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (i % 2 == 0) ? 0.7f : 0.3f;
    std::mt19937_64 rng(123);
    const auto x = rand_f32({rows, hidden}, rng);
    CpuWorkers pool(4);
    CpuMoeWorkspace scratch;
    for (const auto dtype : {DType::Q2_K, DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::Q8_0}) {
        const auto gate = moe_test_weights({experts, 2 * inter, hidden}, dtype, rng);
        const auto down = moe_test_weights({experts, hidden, inter}, dtype, rng);
        std::vector<float> reference(rows * hidden), result(rows * hidden);
        for (int row = 0; row < rows; ++row)
            cpu_moe_accumulate_layer(&pool, scratch, gate, {}, down, ids.data() + row * top_k,
                weights.data() + row * top_k, 0, 0, 1, top_k, x.data<float>() + row * hidden,
                reference.data() + row * hidden, CpuMoeMode::ParallelQ8);
        cpu_moe_accumulate_layer(&pool, scratch, gate, {}, down, ids.data(), weights.data(), 0, 0, rows,
            top_k, x.data<float>(), result.data(), CpuMoeMode::ParallelQ8);
        double error = 0.0, norm = 0.0;
        for (size_t i = 0; i < result.size(); ++i) {
            const double delta = result[i] - reference[i];
            error += delta * delta;
            norm += static_cast<double>(reference[i]) * reference[i];
        }
        const double rel = std::sqrt(error / norm);
        if (!(rel < 1e-6)) throw std::runtime_error("Multi-row cold expert output differs from single-row");
        std::cout << "  [PASS] " << dtype_name(dtype) << " cold expert multi-row rel_l2=" << rel << '\n';
    }
}

void test_long_context_kv_admission() {
    HybridModelConfig cfg;
    cfg.num_layers = 1;
    cfg.vocab_size = 32;
    cfg.dense.hidden_size = 64;
    cfg.dense.intermediate_size = 128;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 32;
    cfg.dense.max_seq_len = 32768;
    constexpr size_t page = 2 * kKvPageTokens * 32 * sizeof(uint16_t);
    CudaContext ctx(0, 4, 16);
    ctx.set_kv_dtype(std::nullopt);
    FusionModel model(cfg);
    model.set_num_slots(2);
    model.set_kv_vram_budget_bytes(page);
    model.init_synthetic(ctx);
    if (model.cuda_kv_dtype() != DType::F16 || model.cuda_cache_memory().kv_reserved_bytes != 0 ||
        model.cuda_max_active_tokens() != kKvPageTokens)
        throw std::runtime_error("32K context must start with zero physical KV pages");
    const auto short_request = model.generate_cuda(ctx, {1, 2, 3}, 4);
    if (short_request.size() != 7 || model.cuda_cache_memory().kv_reserved_bytes != page)
        throw std::runtime_error("Short request must only allocate a single KV page");
    bool rejected = false;
    try { (void)model.generate_cuda(ctx, {1, 2, 3}, 126); }
    catch (const std::invalid_argument& e) {
        const std::string_view message = e.what();
        rejected = message.find("129 tokens") != message.npos && message.find("KV budget") != message.npos;
    }
    if (!rejected || model.cuda_cache_memory().kv_reserved_bytes != page)
        throw std::runtime_error("The over-budget 32K request must be rejected before allocating or mutating KV");
    std::cout << "  [PASS] 32K two-slot short KV allocation and over-budget admission\n";
}

void test_dense_auto_kv_fallback() {
    constexpr int H = 64, context = 2 * kKvPageTokens;
    struct Fixture {
        std::filesystem::path path = "test-dense-auto-kv.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("llama")}, {"llama.block_count", uint32_t{1}},
        {"llama.embedding_length", uint32_t{H}}, {"llama.attention.head_count", uint32_t{2}},
        {"llama.attention.head_count_kv", uint32_t{1}}, {"llama.feed_forward_length", uint32_t{H}}
    };
    const std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", HostTensor({32, H}, DType::F32)}, {"output_norm.weight", make_ones_f32({H})},
        {"blk.0.attn_norm.weight", make_ones_f32({H})}, {"blk.0.ffn_norm.weight", make_ones_f32({H})},
        {"blk.0.attn_q.weight", HostTensor({H,H}, DType::F32)}, {"blk.0.attn_k.weight", HostTensor({H/2,H}, DType::F32)},
        {"blk.0.attn_v.weight", HostTensor({H/2,H}, DType::F32)}, {"blk.0.attn_output.weight", HostTensor({H,H}, DType::F32)},
        {"blk.0.ffn_gate_up.weight", HostTensor({2 * H,H}, DType::F32)}, {"blk.0.ffn_down.weight", HostTensor({H,H}, DType::F32)}
    };
    CudaContext ctx(0, 0, 32);
    ctx.set_kv_dtype(std::nullopt);
    FusionModel model(HybridModelConfig{});
    std::string error;
    if (!GgufFile::write_v3(fixture.path.string(), meta, weights, &error) ||
        !model.load_gguf(ctx, fixture.path.string(), &error, context) || model.cuda_kv_dtype() != DType::F16)
        throw std::runtime_error("Dense auto KV baseline: " + error);
    const std::vector<int32_t> first{1, 2, 3}, second{4, 5, 6};
    model.set_num_slots(2);
    model.prefill_cached_cuda(ctx, first);
    model.prefill_cached_cuda(ctx, second);
    // Changing the requested precision applies to the next load, not to either cached slot.
    ctx.set_kv_dtype(DType::Q8_0);
    auto follow_up = first;
    follow_up.push_back(7);
    int prefilled = 0;
    model.prefill_cached_cuda(ctx, follow_up, true, &prefilled);
    if (model.cuda_kv_dtype() != DType::F16 || prefilled != 1)
        throw std::runtime_error("Loaded Auto KV dtype or prefix changed between turns");
    ctx.set_kv_dtype(std::nullopt);
    model.set_num_slots(1);
    const size_t q8 = 2 * row_nbytes(DType::Q8_0, context * (H / 2));
    DeviceProfile profile;
    const auto apply_tight_profile = [&] {
        profile.vram_total_mb = reload_profile_limit(ctx, model, ctx.weight_arena().capacity() + 256 + q8);
        model.set_device_profile(ctx, profile);
    };
    apply_tight_profile();
    if (!model.load_gguf(ctx, fixture.path.string(), &error, context) ||
        model.cuda_kv_dtype() != DType::Q8_0 || model.cuda_max_active_tokens() != context)
        throw std::runtime_error("Dense auto KV must use Q8_0 under a profile between the F16 and Q8_0 footprints");
    std::cout << "  [PASS] Dense auto KV uses Q8_0 when F16 cannot fit the full context\n";

    const size_t mixed = kv_row_nbytes(DType::K8V4, context * (H / 2));
    ctx.set_kv_dtype(DType::K8V4);
    model.set_kv_vram_budget_bytes(mixed);
    apply_tight_profile();
    if (!model.load_gguf(ctx, fixture.path.string(), &error, context) ||
        model.cuda_kv_dtype() != DType::K8V4 || model.cuda_max_active_tokens() != context)
        throw std::runtime_error("Explicit K8V4 KV must fit two pages within its byte budget: " + error);
    model.forward_prefill_cuda(ctx, std::vector<int32_t>(context, 1), 0);
    if (model.cuda_cache_memory().kv_reserved_bytes != mixed)
        throw std::runtime_error("K8V4 KV allocation must match its loader budget");
    std::cout << "  [PASS] Explicit K8V4 loader and session agree on the two-page budget\n";
}

void test_cpu_quantized_moe_parallel() {
    constexpr int width = 1536;
    std::mt19937_64 rng(161);
    const auto input = rand_f32({width}, rng, 0.25f);
    const HostTensor no_separate_up;
    for (const auto dtype : {DType::Q4_0, DType::Q4_K, DType::Q6_K}) {
        const auto gate_up = moe_test_weights({1, 2 * width, width}, dtype, rng);
        const auto down = moe_test_weights({1, width, width}, dtype, rng);
        std::vector<float> scalar(width), parallel(width);
        cpu_moe_accumulate(gate_up, no_separate_up, down, 0, input.data<float>(), 0.5f, scalar.data(),
                           CpuMoeMode::Scalar);
        cpu_moe_accumulate(gate_up, no_separate_up, down, 0, input.data<float>(), 0.5f, parallel.data(),
                           CpuMoeMode::ParallelF32);
        expect_close(parallel, {scalar.begin(), scalar.end()}, 3e-4, 1e-4, "CPU native expert vs scalar");
    }
}

void test_chunked_prefill_and_k_quant_gdn() {
    std::cout << "Testing chunked prefill and K-quant GDN GGUF...\n";
    CudaContext ctx(0, 64, 64);
    ctx.set_prefill_batch(128);
    const auto mark = ctx.weight_arena().mark();
    for (const std::string arch : {"dense", "hybrid"}) {
        HybridModelConfig cfg;
        cfg.arch = arch;
        cfg.num_layers = 2;
        cfg.vocab_size = 64;
        cfg.dense.hidden_size = cfg.gdn.hidden_size = 256;
        cfg.dense.intermediate_size = cfg.gdn.intermediate_size = 256;
        cfg.dense.max_seq_len = 160;
        FusionModel model(cfg);
        model.init_synthetic(ctx, 13);
        std::vector<int32_t> prompt(129);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(i % 63 + 1);
        for (int count : {127, 128, 129}) {
            const std::vector<int32_t> tokens(prompt.begin(), prompt.begin() + count);
            const std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + 65);
            model.reset_kv_and_state(ctx);
            OpTrace ops;
            LayerTrace layers;
            const auto whole = model.prefill_cached_cuda(ctx, tokens, true, nullptr, &layers, &ops);
            const auto next = model.forward_token_cuda(ctx, 8, count);
            const auto head = std::find_if(ops.ops.begin(), ops.ops.end(),
                [](const OpTiming& op) { return op.name == "lm_head"; });
            if (head == ops.ops.end() || head->calls != 1 || layers.outputs.size() != 2) {
                throw std::runtime_error("Chunked prefill must project logits once and trace the final chunk");
            }
            model.reset_kv_and_state(ctx);
            model.prefill_cached_cuda(ctx, prefix);
            int processed = 0;
            const auto resumed = model.prefill_cached_cuda(ctx, tokens, true, &processed);
            const auto resumed_next = model.forward_token_cuda(ctx, 8, count);
            if (processed != count - static_cast<int>(prefix.size())) {
                throw std::runtime_error("Chunked prefill did not reuse the cached prefix");
            }
            expect_close(resumed, {whole.begin(), whole.end()}, 1e-4, 1e-4,
                         arch + " prefix prefill " + std::to_string(count));
            expect_close(resumed_next, {next.begin(), next.end()}, 1e-4, 1e-4,
                         arch + " first decode after " + std::to_string(count));
        }
        ctx.weight_arena().reset(mark);
    }

    struct Fixture {
        std::filesystem::path path = "k-quant-gdn-test.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    ctx.weight_arena().init(0);
    constexpr int H = 256, K = 2, V = 4, D = 64;
    constexpr int conv = 2 * K * D + V * D;
    std::mt19937_64 rng(748);
    auto quantized = [&](int rows) {
        HostTensor result = HostTensor::create({rows, H}, DType::Q4_K);
        for (int row = 0; row < rows; ++row) {
            auto& block = result.data<BlockQ4_K>()[row];
            block.d = fp32_to_fp16(0.002f);
            block.dmin = fp32_to_fp16(0.012f);
            std::fill(std::begin(block.scales), std::end(block.scales), uint8_t{1});
            for (auto& q : block.qs) q = static_cast<uint8_t>(rng());
        }
        return result;
    };
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen35")}, {"qwen35.block_count", uint32_t{1}},
        {"qwen35.embedding_length", uint32_t{H}}, {"qwen35.feed_forward_length", uint32_t{H}},
        {"qwen35.ssm.group_count", uint32_t{K}}, {"qwen35.ssm.time_step_rank", uint32_t{V}},
        {"qwen35.ssm.state_size", uint32_t{D}}, {"qwen35.ssm.inner_size", uint32_t{V * D}},
    };
    const std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", rand_f32({32, H}, rng, 0.1f)}, {"output_norm.weight", make_ones_f32({H})},
        {"blk.0.attn_norm.weight", make_ones_f32({H})}, {"blk.0.attn_qkv.weight", quantized(conv)},
        {"blk.0.attn_gate.weight", quantized(V * D)}, {"blk.0.ssm_alpha.weight", rand_f32({V, H}, rng, 0.03f)},
        {"blk.0.ssm_beta.weight", rand_f32({V, H}, rng, 0.03f)}, {"blk.0.ssm_conv1d.weight", rand_f32({conv, 4}, rng)},
        {"blk.0.ssm_a", rand_f32({V}, rng)}, {"blk.0.ssm_dt.bias", rand_f32({V}, rng)},
        {"blk.0.ssm_norm.weight", make_ones_f32({D})}, {"blk.0.ssm_out.weight", rand_f32({H, V * D}, rng, 0.03f)},
        {"blk.0.ffn_norm.weight", make_ones_f32({H})}, {"blk.0.ffn_gate.weight", rand_f32({H, H}, rng, 0.03f)},
        {"blk.0.ffn_up.weight", rand_f32({H, H}, rng, 0.03f)}, {"blk.0.ffn_down.weight", rand_f32({H, H}, rng, 0.03f)},
    };
    FusionModel model(HybridModelConfig{});
    std::string error;
    const auto path = fixture.path.string();
    const std::tuple<const char*, uint32_t, const char*> bad_gdn_shapes[] = {
        {"qwen35.ssm.conv_kernel", 5, "conv_kernel=5"},
        {"qwen35.ssm.state_size", 129, "dk=129"},
        {"qwen35.ssm.inner_size", V * 257, "dv=257"}};
    for (const auto& [key, value, detail] : bad_gdn_shapes) {
        auto invalid = meta;
        invalid[key] = value;
        model_io::LoadedModelRaw raw;
        if (!GgufFile::write_v3(path, invalid, weights, &error) ||
            model_io::parse_gguf_model_raw(path, 32, raw, &error) ||
            error.find("Unsupported GDN shape") == std::string::npos ||
            error.find(detail) == std::string::npos)
            throw std::runtime_error("Unsupported GDN shape must be rejected before upload");
    }
    if (!GgufFile::write_v3(path, meta, weights, &error) || !model.load_gguf(ctx, path, &error, 32)) {
        throw std::runtime_error("K-quant GDN GGUF load failed: " + error);
    }
    const auto& layer = model.gdn_layers().front();
    if (layer.qkv_proj.dtype != DType::Q4_KA || layer.z_proj.dtype != DType::Q4_KA ||
        layer.a_proj.dtype != DType::F32 || layer.b_proj.dtype != DType::F32) {
        throw std::runtime_error("GDN projections must preserve their weight precision");
    }
    const std::vector<int32_t> prompt{1, 2, 3, 4, 5};
    model.reset_kv_and_state(ctx);
    const auto logits = model.forward_prefill_cuda(ctx, prompt, 0);
    const auto next = model.forward_token_cuda(ctx, 6, static_cast<int>(prompt.size()));
    if (logits.size() != 32 || next.size() != 32 ||
        !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }) ||
        !std::all_of(next.begin(), next.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("K-quant GDN must produce finite prefill and decode logits");
    }
}
#endif

void test_stage7c_mla() {
    constexpr int hidden = 32, vocab = 48, layers = 2, heads = 8;
    constexpr int rank = 152, rope = 8, nope = 24, key = nope + rope, value = 24;
    constexpr int experts = 4, top_k = 2, expert_width = 16, shared = 2;
    constexpr int query_rank = 24;
    constexpr float eps = 1e-6f, router_scale = 1.35f, yarn_log_mul = 0.07f;
    struct Fixture {
        std::filesystem::path path = "test-stage7c-mla.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
#ifdef FUSIONRT_ENABLE_CUDA
    CudaContext ctx(0, 0, 32);
#endif
    for (const bool lora : {false, true}) {
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::string("deepseek2")}, {"deepseek2.block_count", uint32_t{layers}},
            {"deepseek2.embedding_length", uint32_t{hidden}}, {"deepseek2.attention.head_count", uint32_t{heads}},
            {"deepseek2.attention.head_count_kv", uint32_t{1}}, {"deepseek2.context_length", uint32_t{256}},
            {"deepseek2.attention.key_length", static_cast<uint32_t>(lora ? rank + rope : key)},
            {"deepseek2.attention.value_length", static_cast<uint32_t>(lora ? rank : value)},
            {"deepseek2.attention.kv_lora_rank", uint32_t{rank}}, {"deepseek2.rope.dimension_count", uint32_t{rope}},
            {"deepseek2.rope.freq_base", 100.0f}, {"deepseek2.attention.layer_norm_rms_epsilon", eps},
            {"deepseek2.feed_forward_length", uint32_t{hidden}}, {"deepseek2.leading_dense_block_count", uint32_t{1}},
            {"deepseek2.expert_count", uint32_t{experts}}, {"deepseek2.expert_used_count", uint32_t{top_k}},
            {"deepseek2.expert_shared_count", uint32_t{shared}}, {"deepseek2.expert_feed_forward_length", uint32_t{expert_width}},
            {"deepseek2.expert_gating_func", uint32_t{2}}, {"deepseek2.expert_weights_norm", true},
            {"deepseek2.expert_weights_scale", router_scale}
        };
        if (lora) {
            meta["deepseek2.attention.q_lora_rank"] = uint32_t{query_rank};
            meta["deepseek2.attention.key_length_mla"] = uint32_t{key};
            meta["deepseek2.attention.value_length_mla"] = uint32_t{value};
            meta["deepseek2.rope.scaling.type"] = std::string("yarn");
            meta["deepseek2.rope.scaling.factor"] = 4.0f;
            meta["deepseek2.rope.scaling.original_context_length"] = uint32_t{256};
            meta["deepseek2.rope.scaling.yarn_log_multiplier"] = yarn_log_mul;
            meta["deepseek2.expert_group_count"] = uint32_t{2};
            meta["deepseek2.expert_group_used_count"] = uint32_t{1};
        } else {
            meta["deepseek2.rope.scaling.type"] = std::string("linear");
            meta["deepseek2.rope.scaling.factor"] = 4.0f;
        }
        std::mt19937_64 rng(7003);
        std::vector<std::pair<std::string, HostTensor>> tensors;
        auto add = [&](const std::string& name, std::vector<int64_t> shape, float scale = 0.09f) {
            tensors.emplace_back(name, model_io::make_rand_f32(shape, rng, scale));
        };
        auto norm_weight = [&](const std::string& name, int width) {
            add(name, {width}, 0.04f);
            float* w = tensors.back().second.data<float>();
            for (int i = 0; i < width; ++i) w[i] += 1.0f;
        };
        add("token_embd.weight", {vocab, hidden});
        add("output.weight", {vocab, hidden});
        norm_weight("output_norm.weight", hidden);
        std::array<HostTensor, layers> combined;
        for (int i = 0; i < layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            norm_weight(p + "attn_norm.weight", hidden);
            norm_weight(p + "ffn_norm.weight", hidden);
            norm_weight(p + "attn_kv_a_norm.weight", rank);
            add(p + "attn_kv_a_mqa.weight", {rank + rope, hidden});
            if (lora) {
                add(p + "attn_q_a.weight", {query_rank, hidden});
                norm_weight(p + "attn_q_a_norm.weight", query_rank);
                add(p + "attn_q_b.weight", {heads * key, query_rank});
            } else {
                add(p + "attn_q.weight", {heads * key, hidden});
            }
            add(p + "attn_output.weight", {hidden, heads * value}, 0.04f);
            combined[i] = model_io::make_rand_f32({heads, nope + value, rank}, rng, 0.04f);
            if (lora) {
                // Store split KV-B in FP16 and use the same rounded weights in the expanded reference.
                combined[i] = model_io::to_f32_host(model_io::quantize_host_matrix(combined[i], DType::F16));
                HostTensor k({heads, rank, nope}, DType::F32), v({heads, value, rank}, DType::F32);
                for (int h = 0; h < heads; ++h) {
                    const float* src = combined[i].data<float>() + h * (nope + value) * rank;
                    for (int d = 0; d < nope; ++d)
                        for (int c = 0; c < rank; ++c) k.data<float>()[(h * rank + c) * nope + d] = src[d * rank + c];
                    std::copy_n(src + nope * rank, value * rank, v.data<float>() + h * value * rank);
                }
                tensors.emplace_back(p + "attn_k_b.weight", model_io::quantize_host_matrix(k, DType::F16));
                tensors.emplace_back(p + "attn_v_b.weight", model_io::quantize_host_matrix(v, DType::F16));
            } else {
                auto packed = combined[i];
                packed.desc = Tensor::from_shape({heads * (nope + value), rank}, DType::F32, Backend::CPU);
                tensors.emplace_back(p + "attn_kv_b.weight", std::move(packed));
            }
            if (i == 0) {
                add(p + "ffn_gate.weight", {hidden, hidden});
                add(p + "ffn_up.weight", {hidden, hidden});
                add(p + "ffn_down.weight", {hidden, hidden});
            } else {
                add(p + "ffn_gate_inp.weight", {experts, hidden});
                add(p + "exp_probs_b.bias", {experts});
                auto* bias = tensors.back().second.data<float>();
                bias[0] = 3.6f;
                bias[1] = -3.0f;
                bias[2] = 1.8f;
                bias[3] = 0.7f;
                add(p + "ffn_gate_exps.weight", {experts, expert_width, hidden});
                add(p + "ffn_up_exps.weight", {experts, expert_width, hidden});
                add(p + "ffn_down_exps.weight", {experts, hidden, expert_width});
                add(p + "ffn_gate_shexp.weight", {shared * expert_width, hidden});
                add(p + "ffn_up_shexp.weight", {shared * expert_width, hidden});
                add(p + "ffn_down_shexp.weight", {hidden, shared * expert_width});
            }
        }
        std::string error;
        const auto path = fixture.path.string();
        model_io::LoadedModelRaw raw;
        if (!GgufFile::write_v3(path, meta, tensors, &error) ||
            !model_io::parse_gguf_model_raw(path, 0, raw, &error)) {
            throw std::runtime_error("DeepSeek MLA GGUF roundtrip: " + error);
        }
        const auto& mla = raw.cfg.dense.mla;
        const double mscale = 1 + (lora ? yarn_log_mul : 0.1) * std::log(4.0);
        const double attention_scale = mscale * mscale / std::sqrt(key);
        if (std::abs(mla.attention_scale - attention_scale) > 1e-6 || mla.rope_amplitude != 1.f)
            throw std::runtime_error("MLA score multiplier and rotary amplitude must be independent");
        if (mla.query_rank != (lora ? query_rank : 0) || mla.latent_width() != rank + rope ||
            mla.value_dim != value || mla.leading_dense_layers != 1 || raw.cfg.dense.head_dim != key ||
            raw.cfg.dense.num_key_value_heads != 1 || raw.cfg.moe.num_experts != experts ||
            !raw.cfg.moe.sigmoid_router || raw.cfg.moe.top_k != top_k || raw.cfg.moe.expert_weights_scale != router_scale ||
            raw.cfg.moe.expert_groups != (lora ? 2 : 1) || raw.cfg.moe.expert_groups_used != 1 ||
            !raw.layers.at(0).router_w.bytes().empty() || raw.layers.at(1).router_bias.bytes().empty() ||
            !raw.layers.at(1).has_shared || raw.cfg.moe.shared_intermediate_size != shared * expert_width) {
            throw std::runtime_error("DeepSeek MLA roundtrip metadata and tensors");
        }
        std::cout << "  [PASS] DeepSeek MLA GGUF " << (lora ? "Q-LoRA/split KV-B/YaRN" : "direct Q/combined KV-B")
                  << ", dense + MoE, shared and sigmoid+bias routing\n";
#ifdef FUSIONRT_ENABLE_CUDA
        FusionModel model(HybridModelConfig{});
        model.set_moe_gpu_experts(experts);
        if (!model.load_gguf(ctx, path, &error, 0, true)) throw std::runtime_error(error);
        ctx.set_kv_dtype(DType::K8V4);
        bool incompatible = false;
        try {
            (void)model.load_gguf(ctx, path, &error, 0, true);
        } catch (const std::invalid_argument&) { incompatible = true; }
        ctx.set_kv_dtype(DType::F32);
        if (!incompatible || model.cuda_max_active_tokens() != 256)
            throw std::runtime_error("Incompatible reload must preserve the initialized CUDA session");
        const std::vector<int32_t> prompt{2, 9, 11, 3, 5, 24, 7, 8, 16};
        using Row = std::vector<double>;
        auto weight = [&](const std::string& name) -> const HostTensor& {
            return std::find_if(tensors.begin(), tensors.end(), [&](const auto& entry) { return entry.first == name; })->second;
        };
        auto linear = [](const HostTensor& w, const Row& input, int group = 0) {
            const int64_t n = w.desc.shape[w.desc.ndim - 2], k = w.desc.shape[w.desc.ndim - 1];
            const float* p = w.data<float>() + group * n * k;
            Row out(n);
            for (int64_t i = 0; i < n; ++i)
                out[i] = std::inner_product(input.begin(), input.end(), p + i * k, 0.0);
            return out;
        };
        auto norm = [&](const std::string& name, Row input) {
            const double rms = std::sqrt(std::inner_product(input.begin(), input.end(), input.begin(), 0.0) / input.size() + eps);
            const float* w = weight(name).data<float>();
            for (size_t i = 0; i < input.size(); ++i) input[i] *= w[i] / rms;
            return input;
        };
        auto rotate = [&](double* x, size_t t) {
            for (int j = 0; j < rope / 2; ++j) {
                // For this YaRN fixture the correction interval is [0, 4].
                const double rate = lora ? (1 - 0.75 * j / 4) : 0.25;
                const double a = t * std::pow(100.0, -2.0 * j / rope) * rate;
                const double c = std::cos(a), s = std::sin(a), re = x[2 * j], im = x[2 * j + 1];
                x[2 * j] = c * re - s * im;
                x[2 * j + 1] = s * re + c * im;
            }
        };
        auto ffn = [&](const std::string& p, const std::string& suffix, const Row& input, int group = 0) {
            auto gate = linear(weight(p + "ffn_gate" + suffix + ".weight"), input, group);
            auto up = linear(weight(p + "ffn_up" + suffix + ".weight"), input, group);
            for (size_t j = 0; j < gate.size(); ++j) gate[j] *= up[j] / (1.0 + std::exp(-gate[j]));
            return linear(weight(p + "ffn_down" + suffix + ".weight"), gate, group);
        };
        std::vector<Row> h;
        for (const int token : prompt) {
            const auto* emb = weight("token_embd.weight").data<float>() + token * hidden;
            h.emplace_back(emb, emb + hidden);
        }
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            std::vector<Row> queries, keys, expanded_kv;
            for (size_t t = 0; t < h.size(); ++t) {
                auto input = norm(p + "attn_norm.weight", h[t]);
                auto q = lora ? linear(weight(p + "attn_q_b.weight"),
                                       norm(p + "attn_q_a_norm.weight", linear(weight(p + "attn_q_a.weight"), input)))
                              : linear(weight(p + "attn_q.weight"), input);
                for (int a = 0; a < heads; ++a) rotate(q.data() + a * key + nope, t);
                queries.push_back(std::move(q));
                auto latent = linear(weight(p + "attn_kv_a_mqa.weight"), input);
                keys.emplace_back(latent.begin() + rank, latent.end());
                rotate(keys.back().data(), t);
                latent.resize(rank);
                latent = norm(p + "attn_kv_a_norm.weight", std::move(latent));
                expanded_kv.emplace_back();
                for (int a = 0; a < heads; ++a) {
                    const auto full = linear(combined[l], latent, a);
                    expanded_kv.back().insert(expanded_kv.back().end(), full.begin(), full.end());
                }
            }
            for (size_t t = 0; t < h.size(); ++t) {
                Row attended(heads * value, 0.0);
                for (int a = 0; a < heads; ++a) {
                    const double* q = queries[t].data() + a * key;
                    Row scores(t + 1);
                    for (size_t j = 0; j <= t; ++j) {
                        const double* k = expanded_kv[j].data() + a * (nope + value);
                        scores[j] = attention_scale * (std::inner_product(q, q + nope, k, 0.0) +
                            std::inner_product(q + nope, q + key, keys[j].begin(), 0.0));
                    }
                    const double peak = *std::max_element(scores.begin(), scores.end());
                    double mass = 0;
                    for (size_t j = 0; j <= t; ++j) {
                        const double probability = std::exp(scores[j] - peak);
                        mass += probability;
                        const double* v = expanded_kv[j].data() + a * (nope + value) + nope;
                        for (int d = 0; d < value; ++d) attended[a * value + d] += probability * v[d];
                    }
                    for (int d = 0; d < value; ++d) attended[a * value + d] /= mass;
                }
                auto projected = linear(weight(p + "attn_output.weight"), attended);
                for (int d = 0; d < hidden; ++d) h[t][d] += projected[d];
                const auto input = norm(p + "ffn_norm.weight", h[t]);
                auto ff = ffn(p, l == 0 ? "" : "_shexp", input);
                if (l != 0) {
                    auto gates = linear(weight(p + "ffn_gate_inp.weight"), input);
                    for (double& g : gates) g = 1.0 / (1.0 + std::exp(-g));
                    // Group routing selects group 1 even though expert 0 has the highest individual score.
                    const int other = lora ? 3 : 0;
                    const double sum = gates[other] + gates[2];
                    for (const int e : {other, 2}) {
                        const auto update = ffn(p, "_exps", input, e);
                        for (int d = 0; d < hidden; ++d) ff[d] += router_scale * gates[e] / sum * update[d];
                    }
                }
                for (int d = 0; d < hidden; ++d) h[t][d] += ff[d];
            }
        }
        auto rel_l2 = [](const auto& actual, const auto& reference, double tolerance = 1e-5) {
            double diff = 0, magnitude = 0;
            for (size_t i = 0; i < reference.size(); ++i) {
                const double err = double(actual[i]) - reference[i];
                diff += err * err;
                magnitude += double(reference[i]) * reference[i];
            }
            const double result = std::sqrt(diff / magnitude);
            if (!(result < tolerance)) throw std::runtime_error("DeepSeek MLA rel_l2=" + std::to_string(result));
            return result;
        };
        const auto reference = [&](size_t t) { return linear(weight("output.weight"), norm("output_norm.weight", h[t])); };
        const auto batch = model.forward_prefill_cuda(ctx, prompt, 0);
        constexpr size_t latent_bytes = layers * kKvPageTokens * (rank + rope) * sizeof(float);
        constexpr size_t expanded_bytes = layers * kKvPageTokens * heads * (key + value) * sizeof(float);
        static_assert(latent_bytes < expanded_bytes);
        if (model.cuda_cache_memory().kv_bytes != latent_bytes) throw std::runtime_error("DeepSeek MLA latent KV bytes");
        model.reset_kv_and_state(ctx);
        std::vector<float> step;
        double step_error = 0;
        for (size_t t = 0; t < prompt.size(); ++t) {
            step = model.forward_token_cuda(ctx, prompt[t], static_cast<int>(t));
            step_error = std::max(step_error, rel_l2(step, reference(t)));
        }
        const auto eager = model.generate_cuda(ctx, prompt, 16, true, false);
        const auto graph = model.generate_cuda(ctx, prompt, 16, true, true);
        if (eager != graph || graph.size() != prompt.size() + 16) throw std::runtime_error("DeepSeek MLA graph tokens");

        std::vector<int32_t> prefix(kKvPageTokens + 9);
        for (auto& token : prefix) token = static_cast<int32_t>(rng() % vocab);
        auto branch = prefix;
        std::fill(branch.begin() + kKvPageTokens + 4, branch.end(), 21);
        prefix.push_back(31);
        model.reset_kv_and_state(ctx);
        const auto fresh_a = model.forward_prefill_cuda(ctx, prefix, 0);
        model.reset_kv_and_state(ctx);
        const auto fresh_b = model.forward_prefill_cuda(ctx, branch, 0);
        model.reset_kv_and_state(ctx);
        model.set_num_slots(2);
        model.set_kv_vram_budget_bytes(3 * latent_bytes);
        model.prefill_cached_cuda(ctx, {prefix.begin(), prefix.end() - 1});
        int prefilled = 0;
        const auto reuse_b = model.prefill_cached_cuda(ctx, branch, true, &prefilled);
        if (prefilled != 5 || model.cuda_cache_memory().kv_bytes != 3 * latent_bytes)
            throw std::runtime_error("DeepSeek MLA slots must share the complete page and fork the partial page");
        const auto reuse_a = model.prefill_cached_cuda(ctx, prefix, true, &prefilled);
        if (prefilled != 1) throw std::runtime_error("DeepSeek MLA slot resume did not reuse the prefix");
        std::cout << "  [PASS] DeepSeek MLA batch/FP64=" << rel_l2(batch, reference(h.size() - 1))
                  << " step/FP64(max)=" << step_error << " batch/step=" << rel_l2(batch, step)
                  << " latent_bytes=" << latent_bytes << " expanded_bytes=" << expanded_bytes
                  << " Graph/eager=16/16 slot_fork=" << rel_l2(reuse_b, fresh_b)
                  << " slot_resume=" << rel_l2(reuse_a, fresh_a) << "\n";
        for (const auto dtype : {DType::F16, DType::Q8_0}) {
            ctx.set_kv_dtype(dtype);
            FusionModel compressed(HybridModelConfig{});
            compressed.set_moe_gpu_experts(experts);
            if (!compressed.load_gguf(ctx, path, &error, 0, true)) throw std::runtime_error(error);
            const auto logits = compressed.forward_prefill_cuda(ctx, prompt, 0);
            const auto error_l2 = rel_l2(logits, reference(h.size() - 1), dtype == DType::F16 ? 0.001 : 0.015);
            const size_t bytes = layers * row_nbytes(dtype, kKvPageTokens * (rank + rope));
            if (compressed.cuda_kv_dtype() != dtype || compressed.cuda_cache_memory().kv_bytes != bytes)
                throw std::runtime_error("MLA compressed cache must allocate only one latent plane");
            const auto eager_quant = compressed.generate_cuda(ctx, prefix, 16, true, false);
            const auto graph_quant = compressed.generate_cuda(ctx, prefix, 16, true, true);
            if (eager_quant != graph_quant || graph_quant.size() != prefix.size() + 16)
                throw std::runtime_error("MLA compressed cache eager/graph mismatch across pages");
            std::cout << "  [PASS] DeepSeek MLA " << dtype_name(dtype) << " relative logit error=" << error_l2
                      << ", graph/eager=16/16 and latent_bytes=" << bytes << '\n';
        }
        ctx.set_kv_dtype(DType::F32);
#endif
    }
}

void test_cuda_sleep_and_unload() {
#ifdef FUSIONRT_ENABLE_CUDA
    std::cout << "[Test] CUDA idle sleep KV offload and unload/reload...\n";
    CudaContext ctx(0, 32, 32);
    ctx.set_kv_dtype(DType::F16);
    HybridModelConfig cfg;
    cfg.num_layers = 2;
    cfg.vocab_size = 64;
    cfg.dense.hidden_size = cfg.dense.intermediate_size = 128;
    cfg.dense.num_attention_heads = cfg.dense.num_key_value_heads = 2;
    cfg.dense.head_dim = 64;
    cfg.dense.max_seq_len = 256;
    const size_t elements = kKvPageTokens * cfg.dense.num_key_value_heads * cfg.dense.head_dim;
    const size_t page_bytes = cfg.num_layers * kv_row_nbytes(DType::F16, elements);

    FusionModel model(cfg);
    model.set_num_slots(2);
    model.set_kv_vram_budget_bytes(8 * page_bytes);
    model.set_kv_host_budget_bytes(8 * page_bytes);
    model.init_synthetic(ctx, 97);
    if (!model.cuda_is_loaded() || model.cuda_is_sleeping())
        throw std::runtime_error("Model must be loaded and awake after init_synthetic");

    const std::vector<int32_t> prompt_a(100, 3);
    auto prompt_b = prompt_a;
    prompt_b.push_back(5);
    model.prefill_cached_cuda(ctx, prompt_a);
    const auto active_before = model.cuda_cache_memory();
    if (active_before.kv_bytes == 0 || active_before.kv_reserved_bytes == 0)
        throw std::runtime_error("Expected resident KV cache bytes before sleep");

    model.sleep_cuda(ctx);
    if (!model.cuda_is_loaded() || !model.cuda_is_sleeping())
        throw std::runtime_error("Model must report sleeping after sleep_cuda");
    const auto sleeping_mem = model.cuda_cache_memory();
    if (sleeping_mem.kv_bytes != 0 || sleeping_mem.kv_reserved_bytes != 0 ||
        sleeping_mem.host_kv_bytes != active_before.kv_bytes || ctx.scratch_arena().capacity() != 0) {
        throw std::runtime_error("sleep_cuda must offload KV to host, drop KV VRAM slabs, and release scratch");
    }

    if (!model.wake_cuda(ctx) || model.cuda_is_sleeping() || ctx.scratch_arena().capacity() == 0)
        throw std::runtime_error("wake_cuda must restore ready state and scratch arena");

    int prefilled = 0;
    model.prefill_cached_cuda(ctx, prompt_b, true, &prefilled);
    if (prefilled != 1 || model.cuda_cache_memory().kv_bytes == 0)
        throw std::runtime_error("Prefix KV offloaded on sleep must restore cleanly on wake");
    (void)model.forward_token_cuda(ctx, 7, static_cast<int>(prompt_b.size()), true, true);

    model.unload_cuda(ctx);
    if (model.cuda_is_loaded() || model.cuda_is_sleeping())
        throw std::runtime_error("unload_cuda must clear loaded state");
    const auto unloaded_mem = model.cuda_cache_memory();
    if (unloaded_mem.kv_bytes != 0 || unloaded_mem.kv_reserved_bytes != 0 ||
        unloaded_mem.ssm_bytes != 0 || ctx.scratch_arena().capacity() != 0) {
        throw std::runtime_error("unload_cuda must release all session caches and device arenas");
    }

    // Transparent reload into the same FusionModel instance.
    ctx.scratch_arena().init(32ull << 20);
    model.init_synthetic(ctx, 97);
    if (!model.cuda_is_loaded() || model.cuda_is_sleeping())
        throw std::runtime_error("Reload after unload must return to loaded awake state");
    std::cout << "  [PASS] CUDA sleep offloaded " << active_before.kv_bytes << " B KV -> 0 B VRAM, woke & unloaded cleanly\n";
#endif
}

}  // namespace fusionrt::test
