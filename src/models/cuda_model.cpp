#include "fusionrt/models.h"
#include "loop_plan.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_dflash2.h"
#include "cuda_executor.h"
#include "cuda_moe_pool.h"
#include "cuda_moe_prefetch.h"
#include "cuda_session.h"
#include "cuda_weights.h"
#include "draft_provider.h"

#include <thread>

namespace fusionrt::cuda_ops {
cudaError_t load_qsa_module();
cudaError_t load_gqa_module();
cudaError_t load_gemv_module();
cudaError_t load_q8_module();
}

namespace fusionrt {
namespace {
// Resolve the lazy CUDA modules while the loader is parsing weights.
// No model data or work stream is shared. If the worker cannot run, CUDA
// will resolve the same modules on first use as usual.
std::jthread preload_prompt_modules(CudaContext& ctx) {
    try {
        return std::jthread([context = ctx.driver_context()](std::stop_token stop) {
            try {
                const CudaDeviceGuard device(context);
                for (auto load : {cuda_ops::load_qsa_module, cuda_ops::load_gqa_module,
                                  cuda_ops::load_gemv_module, cuda_ops::load_q8_module}) {
                    if (stop.stop_requested()) break;
                    if (load() != cudaSuccess) (void)cudaGetLastError();
                }
            } catch (...) {
                // The calling thread still owns all mandatory CUDA operations.
            }
        });
    } catch (const std::system_error&) {
        return {};
    } catch (const std::bad_alloc&) {
        return {};
    }
}
}  // namespace
}  // namespace fusionrt
#endif

namespace fusionrt {

FusionModel::FusionModel(HybridModelConfig cfg) : cfg_(std::move(cfg))
#ifdef FUSIONRT_ENABLE_CUDA
    , weights_(std::make_unique<CudaModelWeights>(cfg_)),
      sessions_(std::make_unique<CudaSessionManager>(*weights_, [this] { executor_->invalidate_graph(); })),
      executor_(std::make_unique<CudaExecutor>(*weights_, *sessions_))
#endif
{}

void FusionModel::set_experimental_loop_layers(std::string spec) {
    const auto parsed = LoopSpec::parse(spec);
#ifdef FUSIONRT_ENABLE_CUDA
    const std::lock_guard lock(cuda_mutex_);
    experimental_loop_spec_ = std::move(spec);
    if (weights_) weights_->set_loop_spec(experimental_loop_spec_);
    (void)parsed;
#else
    if (parsed.active()) {
        throw std::invalid_argument("--experimental-loop-layers requires the CUDA backend");
    }
#endif
}

#ifdef FUSIONRT_ENABLE_CUDA
FusionModel::~FusionModel() {
    const CudaDeviceGuard device(cuda_driver_context_, std::nothrow);
    dflash2_.reset();
    dflash2_path_.clear();
    executor_.reset();
    sessions_.reset();
    weights_.reset();
}

void FusionModel::require_cuda_context(const CudaContext& ctx) const {
    if (cuda_context_id_ != ctx.instance_id())
        throw std::invalid_argument("CUDA model belongs to a different context or is not loaded");
}

void FusionModel::bind_cuda_context(const CudaContext& ctx) {
    if (cuda_context_id_) require_cuda_context(ctx);
    cuda_context_id_ = ctx.instance_id();
    cuda_driver_context_ = ctx.driver_context();
}

static CudaLoadHooks load_hooks(CudaSessionManager& sessions, CudaExecutor& executor,
                                const std::function<void()>& bind) {
    return {
        [bind, &sessions] { bind(); sessions.release_cuda_sessions(); },
        [&](DType dtype, CudaPlacementCommitment budget) { sessions.configure_placement(dtype, budget); },
        [&](CudaArena& arena, int hidden, int vocab, int context) {
            executor.allocate_workspace(arena, hidden, vocab, context);
        },
        [&](DType dtype, size_t slabs) { sessions.start_sessions(dtype, slabs); },
        [&](CudaArena& arena, int hidden) { executor.allocate_mtp_seed(arena, hidden); },
        [&sessions] { return sessions.host_credit(); }
    };
}

void FusionModel::init_synthetic(CudaContext& ctx, uint64_t seed) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_no_leases();
    if (cuda_context_id_) require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    if (sleep_scratch_bytes_ > 0 && ctx.scratch_arena().capacity() == 0) {
        ctx.scratch_arena().init(sleep_scratch_bytes_);
    }
    cuda_sleeping_ = false;
    sleep_scratch_bytes_ = 0;
    dflash2_.reset();
    dflash2_path_.clear();
    weights_->set_loop_spec(experimental_loop_spec_);
    weights_->init_synthetic(ctx, seed, load_hooks(*sessions_, *executor_, [&] { bind_cuda_context(ctx); }));
    sessions_->identify_kv_synthetic(seed);
#ifdef FUSIONRT_HAS_NVRTC
    executor_->prepare_decode_jit(ctx);
#endif
}

bool FusionModel::load_gguf(CudaContext& ctx, const std::string& path, std::string* err, int context, bool own_weights,
                           size_t attached_device_bytes, size_t attached_resident_device_bytes, bool speculative_graph) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_no_leases();
    const auto runtime = ctx.lock_runtime();
    if (cuda_context_id_ && cuda_context_id_ != ctx.instance_id()) {
        if (err) *err = "CUDA model belongs to a different context";
        return false;
    }
    const auto device = ctx.activate();
    if (sleep_scratch_bytes_ > 0 && ctx.scratch_arena().capacity() == 0) {
        ctx.scratch_arena().init(sleep_scratch_bytes_);
    }
    cuda_sleeping_ = false;
    sleep_scratch_bytes_ = 0;
    dflash2_.reset();
    dflash2_path_.clear();
    auto settings = sessions_->load_settings();
    settings.speculative_graph = speculative_graph;
    settings.attached_device_bytes = attached_device_bytes;
    settings.attached_resident_device_bytes = attached_resident_device_bytes;
    weights_->set_loop_spec(experimental_loop_spec_);
    const bool loaded = weights_->load_gguf(ctx, path, err, context, own_weights, settings,
                               load_hooks(*sessions_, *executor_, [&] { bind_cuda_context(ctx); }));
    if (loaded) sessions_->identify_kv_model();
#ifdef FUSIONRT_HAS_NVRTC
    executor_->discard_decode_jit();
    if (loaded) executor_->prepare_decode_jit(ctx);
#endif
    return loaded;
}

bool FusionModel::load_safetensors(CudaContext& ctx, const std::string& path, std::string* err, int context,
                                  size_t attached_device_bytes, size_t attached_resident_device_bytes, bool speculative_graph) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_no_leases();
    const auto runtime = ctx.lock_runtime();
    if (cuda_context_id_ && cuda_context_id_ != ctx.instance_id()) {
        if (err) *err = "CUDA model belongs to a different context";
        return false;
    }
    const auto device = ctx.activate();
    if (sleep_scratch_bytes_ > 0 && ctx.scratch_arena().capacity() == 0) {
        ctx.scratch_arena().init(sleep_scratch_bytes_);
    }
    cuda_sleeping_ = false;
    sleep_scratch_bytes_ = 0;
    dflash2_.reset();
    dflash2_path_.clear();
    auto settings = sessions_->load_settings();
    settings.speculative_graph = speculative_graph;
    settings.attached_device_bytes = attached_device_bytes;
    settings.attached_resident_device_bytes = attached_resident_device_bytes;
    const auto modules = preload_prompt_modules(ctx);
    weights_->set_loop_spec(experimental_loop_spec_);
    const bool loaded = weights_->load_safetensors(ctx, path, err, context, settings,
                                      load_hooks(*sessions_, *executor_, [&] { bind_cuda_context(ctx); }));
    if (loaded) sessions_->identify_kv_model();
#ifdef FUSIONRT_HAS_NVRTC
    executor_->discard_decode_jit();
    if (loaded) executor_->prepare_decode_jit(ctx);
#endif
    return loaded;
}

bool FusionModel::cuda_is_loaded() const {
    const std::lock_guard lock(cuda_mutex_);
    return cuda_context_id_ != 0 && sessions_->initialized();
}

bool FusionModel::cuda_is_sleeping() const {
    const std::lock_guard lock(cuda_mutex_);
    return cuda_context_id_ != 0 && sessions_->initialized() && cuda_sleeping_;
}

void FusionModel::sleep_cuda(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_no_leases();
    if (cuda_context_id_ == 0 || !sessions_->initialized() || cuda_sleeping_) return;
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    executor_->invalidate_capture();
    executor_->reset_decode_batch_workspace();
    sessions_->sleep_idle(ctx, weights_->borrowable_experts());
    if (ctx.scratch_arena().capacity() > 0) {
        sleep_scratch_bytes_ = ctx.scratch_arena().capacity();
        ctx.scratch_arena().release();
    }
    cuda_sleeping_ = true;
}

bool FusionModel::wake_cuda(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    if (cuda_context_id_ == 0 || !sessions_->initialized()) return false;
    if (!cuda_sleeping_) return true;
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    if (sleep_scratch_bytes_ > 0 && ctx.scratch_arena().capacity() == 0) {
        ctx.scratch_arena().init(sleep_scratch_bytes_);
    }
    sleep_scratch_bytes_ = 0;
    cuda_sleeping_ = false;
    return true;
}

void FusionModel::unload_cuda(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_no_leases();
    if (cuda_context_id_ == 0) {
        cuda_sleeping_ = false;
        sleep_scratch_bytes_ = 0;
        return;
    }
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    ctx.synchronize();
    executor_->invalidate_capture();
    executor_->reset_decode_batch_workspace();
#ifdef FUSIONRT_HAS_NVRTC
    executor_->discard_decode_jit();
#endif
    dflash2_.reset();
    dflash2_path_.clear();
    sessions_->flush_kv_disk_cache(ctx);
    sessions_->release_cuda_sessions();
    weights_->release(ctx);
    if (ctx.scratch_arena().capacity() > 0 && sleep_scratch_bytes_ == 0) {
        sleep_scratch_bytes_ = ctx.scratch_arena().capacity();
    }
    ctx.scratch_arena().release();
    cuda_context_id_ = 0;
    cuda_driver_context_ = nullptr;
    cuda_sleeping_ = false;
}

void FusionModel::load_dflash2_cuda(CudaContext& ctx, const std::string& checkpoint) {
    const std::lock_guard lock(cuda_mutex_);
    if (checkpoint.empty()) {
        unload_dflash2_cuda();
        return;
    }
    require_cuda_context(ctx);
    sessions_->require_loaded();
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    if (dflash2_ && dflash2_path_ == checkpoint) return;
    dflash2_.reset();
    dflash2_path_.clear();
    dflash2_ = create_dflash2_provider(ctx, DFlash2Weights::load(std::u8string(checkpoint.begin(), checkpoint.end())), *weights_);
    dflash2_path_ = checkpoint;
}

void FusionModel::unload_dflash2_cuda() {
    const std::lock_guard lock(cuda_mutex_);
    const CudaDeviceGuard device(cuda_driver_context_, std::nothrow);
    dflash2_.reset();
    dflash2_path_.clear();
}

void FusionModel::set_num_slots(int n) {
    const std::lock_guard lock(cuda_mutex_);
    std::optional<CudaDeviceGuard> device;
    if (cuda_driver_context_) device.emplace(cuda_driver_context_);
    sessions_->set_num_slots(n);
}
int FusionModel::num_slots() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->num_slots();
}
void FusionModel::enable_secondary_cache_slot(bool enabled) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->enable_secondary_cache_slot(enabled);
}
void FusionModel::set_kv_vram_budget_bytes(size_t bytes) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->set_kv_vram_budget_bytes(bytes);
}
void FusionModel::set_kv_host_budget_bytes(size_t bytes) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->set_kv_host_budget_bytes(bytes);
}
void FusionModel::configure_nvme_kv(std::optional<size_t> budget, std::filesystem::path directory) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->configure_nvme_kv(budget, std::move(directory));
}
void FusionModel::configure_kv_disk_cache(std::filesystem::path directory, uint64_t budget, unsigned min_tokens) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->configure_kv_disk_cache(std::move(directory), budget, min_tokens);
}
void FusionModel::flush_kv_disk_cache(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    if (!cuda_context_id_ || sessions_->num_leases()) return;
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    sessions_->flush_kv_disk_cache(ctx);
}
void FusionModel::enable_adaptive_host_cache(bool enabled) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->enable_adaptive_host_budget(enabled);
}
void FusionModel::set_gdn_state_dtype(DType dtype) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->set_gdn_state_dtype(dtype);
}
void FusionModel::set_kv_commitment_tokens(int tokens) {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->set_kv_commitment_tokens(tokens);
}
void FusionModel::enable_native_mtp(bool enabled) {
    const std::lock_guard lock(cuda_mutex_);
    weights_->enable_native_mtp(enabled);
}
void FusionModel::set_mtp_sidecar(std::string path) {
    const std::lock_guard lock(cuda_mutex_);
    weights_->set_mtp_sidecar(std::move(path));
}
void FusionModel::set_mtp_draft_head(int mode) {
    const std::lock_guard lock(cuda_mutex_);
    weights_->set_mtp_draft_head(mode);
}
bool FusionModel::has_native_mtp() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->initialized() && weights_->has_native_mtp();
}
void FusionModel::validate_cuda_kv_capacity(int tokens) const {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->validate_cuda_kv_capacity(tokens);
}
void FusionModel::set_moe_gpu_experts(int count) {
    const std::lock_guard lock(cuda_mutex_);
    weights_->set_moe_gpu_experts(count);
}
void FusionModel::enable_auto_fit(bool enabled) {
    const std::lock_guard lock(cuda_mutex_);
    weights_->enable_auto_fit(enabled);
}
void FusionModel::reset_kv_and_state(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    const auto device = ctx.activate();
    sessions_->reset_kv_and_state(ctx);
    if (dflash2_) (void)dflash2_->rewind_to({});
}
int FusionModel::cuda_max_active_tokens() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->cuda_max_active_tokens();
}
DType FusionModel::cuda_kv_dtype() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->dtype();
}
bool FusionModel::recommended_cuda_graph() const {
    const std::lock_guard lock(cuda_mutex_);
    return weights_->recommended_cuda_graph();
}
const std::vector<CudaDenseGQALayer>& FusionModel::dense_layers() const { return weights_->dense_layers(); }
const std::vector<CudaGatedDeltaNetLayer>& FusionModel::gdn_layers() const { return weights_->gdn_layers(); }
const std::vector<CudaSparseMoELayer>& FusionModel::moe_layers() const { return weights_->moe_layers(); }
size_t FusionModel::cuda_borrowed_expert_bytes() const {
    const std::lock_guard lock(cuda_mutex_);
    return sessions_->borrowed_bytes();
}
const MiniGraph& FusionModel::raw_ir_graph() const { return weights_->raw_ir(); }
const MiniGraph& FusionModel::fused_ir_graph() const { return weights_->fused_ir(); }
void FusionModel::rebuild_cuda_ir() {
    const std::lock_guard lock(cuda_mutex_);
    executor_->reset_decode_batch_workspace();
#ifdef FUSIONRT_HAS_NVRTC
    executor_->invalidate_graph();
    executor_->discard_decode_jit();
#endif
    weights_->rebuild_ir();
}
int FusionModel::prefill_batch_limit(CudaContext& ctx, bool verify) const {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    return executor_->prefill_batch_limit(ctx, verify);
}

size_t FusionModel::cuda_generation_reserve_bytes() const {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_loaded();
    return sessions_->generation_reserve_bytes();
}

size_t FusionModel::cuda_transient_vision_reserve_bytes() const {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_loaded();
    return sessions_->transient_vision_reserve_bytes();
}

size_t FusionModel::yield_cuda_expert_memory(CudaContext& ctx, size_t bytes) {
    const std::lock_guard lock(cuda_mutex_);
    require_cuda_context(ctx);
    const auto runtime = ctx.lock_runtime();
    sessions_->require_loaded();
    return sessions_->yield_expert_memory(ctx, bytes);
}

size_t FusionModel::cuda_private_allocation_bytes() const {
    const std::lock_guard lock(cuda_mutex_);
    sessions_->require_loaded();
    return weights_->private_allocation_bytes() + sessions_->load_settings().releasable_session_bytes;
}

void FusionModel::set_device_profile(CudaContext& ctx, const DeviceProfile& profile) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    if (cuda_context_id_) require_cuda_context(ctx);
    const auto device = ctx.activate();
    weights_->set_device_profile(ctx, profile);
    executor_->invalidate_capture();
#ifdef FUSIONRT_HAS_NVRTC
    if (sessions_->initialized()) executor_->prepare_decode_jit(ctx);
#endif
    sessions_->clear_histories();
}

ModelMemory FusionModel::cuda_cache_memory() const {
    const std::lock_guard lock(cuda_mutex_);

    return sessions_->cache_memory();
}

CudaPlacementReport FusionModel::preflight_cuda_gguf(CudaContext& ctx, const std::string& path, int context,
    size_t attached_device_bytes, size_t pending_scratch_bytes, bool speculative_graph) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    if (cuda_context_id_) require_cuda_context(ctx);
    const auto device = ctx.activate();
    auto settings = sessions_->load_settings();
    settings.speculative_graph = speculative_graph;
    settings.attached_device_bytes = attached_device_bytes;
    settings.pending_scratch_bytes = pending_scratch_bytes;
    CudaPlacementReport report;
    std::string error;
    if (!weights_->load_gguf(ctx, path, &error, context, false, settings, {}, &report))
        throw std::runtime_error("Error reading model for CUDA preflight: " + error);
    return report;
}

std::optional<CudaPlacementReport> FusionModel::cuda_placement() const {
    const std::lock_guard lock(cuda_mutex_);
    return weights_->placement();
}

CudaWarmupStatus FusionModel::cuda_warmup_status() const {
    return weights_ ? weights_->warmup_status() : CudaWarmupStatus{};
}

size_t FusionModel::cuda_moe_lifetime_observations() const {
    const std::lock_guard lock(cuda_mutex_);
    if (!weights_) return 0;
    size_t max_obs = 0;
    for (const auto& p : weights_->moe_pools()) {
        if (p && p->lifetime_observations > 0)
            max_obs = std::max(max_obs, static_cast<size_t>(p->lifetime_observations));
    }
    return max_obs;
}

bool FusionModel::save_moe_fprof_cuda(const std::string& path, size_t min_observations) const {
    if (path.empty()) return false;
    const std::lock_guard lock(cuda_mutex_);
    const auto fspath = std::filesystem::path(std::u8string(path.begin(), path.end()));
    auto write_atomic = [&](const auto& arena, const std::string& pf) -> bool {
        std::error_code ec;
        if (fspath.has_parent_path()) std::filesystem::create_directories(fspath.parent_path(), ec);
        auto tmp = fspath;
        tmp += ".tmp";
        if (!arena.save_fprof(tmp, pf)) return false;
        std::filesystem::rename(tmp, fspath, ec);
        if (ec) {
            // Fallback for platforms/filesystems where rename does not replace existing targets.
            std::filesystem::remove(fspath, ec);
            ec.clear();
            std::filesystem::rename(tmp, fspath, ec);
            if (ec) {
                std::filesystem::remove(tmp, ec);
                return arena.save_fprof(fspath, pf);
            }
        }
        return true;
    };
    const auto prefetch = weights_->moe_prefetch() ? weights_->moe_prefetch()->fprof_section() : std::string{};
    const auto& pools = weights_->moe_pools();
    if (!pools.empty()) {
        int total_layers = 0;
        int experts = 0;
        int total_slots = 0;
        size_t max_observations = 0;
        for (const auto& p : pools) {
            if (!p || !p->arena.initialized()) continue;
            if (!experts) experts = p->E;
            else if (p->E != experts) { experts = 0; break; }
            total_layers += p->arena.num_layers();
            total_slots += p->arena.l1_slots();
            if (p->lifetime_observations > 0)
                max_observations = std::max(max_observations, static_cast<size_t>(p->lifetime_observations));
        }
        if (min_observations > 0 && max_observations < min_observations) return false;
        if (total_layers > 0 && experts > 0 && total_slots > 0 && total_slots < total_layers * experts) {
            GlobalExpertArena::Config cfg{};
            cfg.num_layers = total_layers;
            cfg.experts_per_layer = experts;
            cfg.l1_slots = total_slots;
            GlobalExpertArena merged(cfg);
            double merged_episodes_sum = 0.0;
            int merged_episode_layers = 0;
            for (const auto& p : pools) {
                if (!p || !p->arena.initialized()) continue;
                GlobalExpertArena snap = p->arena;
                if (snap.has_active_episode()) snap.finish_episode();
                const bool use_slow = snap.prior_episodes() > 0.0;
                int pool_ep_layers = 0;
                for (size_t pl = 0; pl < p->layers.size(); ++pl) {
                    const auto& lr = p->layers[pl];
                    if (lr.model_moe_index < 0 || lr.model_moe_index >= total_layers) continue;
                    std::vector<double> layer_heat(static_cast<size_t>(experts), 0.0);
                    double layer_sum = 0.0;
                    const double scale = use_slow ? snap.layer_scale(static_cast<int>(pl)) : 1.0;
                    for (int e = 0; e < experts; ++e) {
                        const int32_t gid = GlobalExpertArena::global_id(static_cast<int>(pl), e, experts);
                        const double v = use_slow
                            ? snap.slow_prob(gid) * scale
                            : p->arena.heat(gid);
                        layer_heat[static_cast<size_t>(e)] = v;
                        layer_sum += v;
                    }
                    merged.set_heat(lr.model_moe_index, layer_heat);
                    if (use_slow && layer_sum > 0.0) ++pool_ep_layers;
                }
                if (use_slow && pool_ep_layers > 0) {
                    merged_episodes_sum += snap.prior_episodes() * static_cast<double>(pool_ep_layers);
                    merged_episode_layers += pool_ep_layers;
                }
            }
            if (merged_episode_layers > 0) {
                merged.set_prior_episodes(merged_episodes_sum / static_cast<double>(merged_episode_layers));
            }
            return write_atomic(merged, prefetch);
        }
    }
    if (min_observations > 0) return false;
    if (const auto& prior = weights_->global_expert_arena(); prior && prior->initialized()) {
        return write_atomic(*prior, prefetch);
    }
    return false;
}

ModelMemory FusionModel::inspect_cuda(CudaContext& ctx) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    const auto device = ctx.activate();
    sessions_->require_loaded();
    auto result = cuda_cache_memory();
    weights_->inspect_cuda(ctx, result);
    result.static_scratch_bytes = executor_->inspect_scratch(ctx);
    return result;
}

std::vector<float> FusionModel::forward_token_cuda(CudaContext& ctx, int32_t token_id, int pos,
                                                   bool use_fused, bool use_graph) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    const auto device = ctx.activate();
    if (pos < 0 || pos >= cfg_.dense.max_seq_len) throw std::invalid_argument("Token position exceeds context");
    validate_token_id(token_id, pos, cfg_.vocab_size);
    sessions_->clear_cuda_history();
    executor_->ensure_kv(ctx, pos, pos + 1);
    auto request = executor_->begin_decode(use_fused);
    const CudaMoeAsyncStepScope moe_step(ctx, *weights_);
    executor_->decode(ctx, *request, pos, use_graph, false, true, &token_id, false);
    HostTensor h_logits = ctx.download(executor_->logits());
    weights_->finish_moe_async_step(ctx, false);
    return {h_logits.data<float>(), h_logits.data<float>() + cfg_.vocab_size};
}

std::vector<float> FusionModel::forward_prefill_cuda(CudaContext& ctx, const std::vector<int32_t>& token_ids,
                                                     int start_pos, bool use_fused,
                                                     std::span<const InputEmbedding> inputs_embeds) {
    const std::lock_guard lock(cuda_mutex_);
    const auto runtime = ctx.lock_runtime();
    require_cuda_context(ctx);
    const auto device = ctx.activate();
    executor_->validate_input_embeddings(inputs_embeds, token_ids.size());
    if (token_ids.empty()) return {};
    if (start_pos < 0) throw std::invalid_argument("Invalid prefill start position");
    const auto total_tokens = static_cast<size_t>(start_pos) + token_ids.size();
    if (total_tokens > static_cast<size_t>(cfg_.dense.max_seq_len)) {
        throw prompt_context_error(total_tokens, cfg_.dense.max_seq_len);
    }
    validate_token_ids(token_ids, start_pos, cfg_.vocab_size);
    sessions_->clear_cuda_history();
    return executor_->prefill_cuda_impl(ctx, token_ids.data(), static_cast<int>(token_ids.size()), start_pos, use_fused,
                             nullptr, nullptr, false, inputs_embeds);
}


#endif

}  // namespace fusionrt
