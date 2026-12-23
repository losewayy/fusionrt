#pragma once

#include <array>
#include <memory>
#include "fusionrt/model_types.h"
#include "fusionrt/cost_model.h"
#include "cuda_prefix.h"
#include "kv_disk_cache.h"
#include "fusionrt/nvme_blob_store.h"
#include "../cuda/vmm_elastic_kv.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "../core/moe_elastic_budget.h"

namespace fusionrt {

class CudaModelWeights;
struct CudaMoePool;
struct CudaLoadSettings;
struct CudaPlacementCommitment;

struct CudaQsaIndexerState {
    struct TailRope {
        int block = -1;
        int offset = 0;
        bool explicit_positions = false;
    };
    Tensor pooled_k;    // [max_pools, idx_dim] F32
    std::shared_ptr<VmmElasticKv> pooled_k_vmm;
    Tensor raw_tail_k;  // [block_tokens, idx_dim] F32
    Tensor tail_positions;  // [4] I32, first token of the unfinished block
    TailRope tail_rope;
};

struct Qwen4ExpGraphCache;
struct Qwen4ExpMtpGraphCache;

struct CudaQwen4ExpState {
    Tensor ple_conv_state;               // [(K-1)*D, hc*H] F32 (aliased inside gdn_data)
    std::vector<int32_t> ple_prev_tokens; // trailing (ngram_size - 1) tokens in oldest-first order
    std::vector<CudaQsaIndexerState> qsa;
    int committed_tokens = 0;  // Trunk recurrent/QSA state, excluding unaccepted verification rows.
    int rope_offset = 0;
    // Borrowed only between layered prefill and the immediately following draft KV append.
    const int32_t* draft_append_positions = nullptr;
    int draft_append_start = 0, draft_append_rows = 0;
    Tensor draft_last_mrope;  // [4] I32, used when an uncached image prefill goes straight to draft.
    int draft_last_mrope_row = -1;
    CudaQsaIndexerState chained_draft_qsa;
    int first_draft_position = -1;
    std::array<std::shared_ptr<Qwen4ExpGraphCache>, 10> graph_caches;
    std::shared_ptr<Qwen4ExpMtpGraphCache> mtp_graph_cache;
};

struct CudaDeepseekV4LayerState {
    Tensor main_kv;             // [max_seq_len, head_dim] F32
    Tensor comp_kv;             // [max_windows, head_dim] F32
    Tensor comp_tail_kv;        // [compress_rate, comp_raw_dim] F32
    Tensor comp_tail_gate;      // [compress_rate, comp_raw_dim] F32
    Tensor comp_overlap_kv;     // [compress_rate, head_dim] F32
    Tensor comp_overlap_gate;   // [compress_rate, head_dim] F32
    Tensor idx_comp_kv;         // [max_windows, index_head_dim] F32
    Tensor idx_tail_kv;         // [compress_rate, 2 * index_head_dim] F32
    Tensor idx_tail_gate;       // [compress_rate, 2 * index_head_dim] F32
    Tensor idx_overlap_kv;      // [compress_rate, index_head_dim] F32
    Tensor idx_overlap_gate;    // [compress_rate, index_head_dim] F32
    int entry_count = 0;
    int tail_count = 0;
    bool has_overlap = false;
};

struct CudaDeepseekV4State {
    std::vector<CudaDeepseekV4LayerState> layers;
};

class CudaSessionManager {
public:
    CudaSessionManager(CudaModelWeights& weights, std::function<void()> invalidate_graph)
        : weights_(weights), invalidate_graph_(std::move(invalidate_graph)) {}
    void set_num_slots(int n);
    int num_slots() const { return static_cast<int>(cuda_slots_.size()); }
    void enable_secondary_cache_slot(bool enabled) { secondary_cache_slot_enabled_ = enabled; }
    CudaLoadSettings load_settings() const;
    void require_no_leases() const {
        if (num_leases_) throw std::logic_error("Cannot replace a CUDA model with active requests");
    }
    void configure_placement(DType, CudaPlacementCommitment);
    void start_sessions(DType, size_t slab_count);
    void release_cuda_sessions();
    void sleep_idle(CudaContext&, std::span<CudaSparseMoELayer>);
    void set_kv_vram_budget_bytes(size_t bytes) {
        const auto old = cuda_kv_pool_.vram_budget_bytes();
        if (num_leases_ && bytes && (!old || bytes < old))
            throw std::logic_error("Cannot shrink KV VRAM backing while serving requests");
        cuda_kv_pool_.set_kv_vram_budget_bytes(bytes);
        requested_kv_budget_ = bytes;
    }
    void configure_nvme_kv(std::optional<size_t>, std::filesystem::path);
    void configure_kv_disk_cache(std::filesystem::path, uint64_t budget, unsigned min_tokens);
    void identify_kv_model();
    void identify_kv_synthetic(uint64_t seed);
    void flush_kv_disk_cache(CudaContext&);
    void set_kv_host_budget_bytes(size_t bytes) {
        if (num_leases_ && bytes < cuda_kv_pool_.host_budget_bytes())
            throw std::logic_error("Cannot shrink KV host backing while serving requests");
        cuda_kv_pool_.set_kv_host_budget_bytes(bytes);
        // A user-provided replacement is not a pool of automatic credits.
        adaptive_host_budget_ = false;
    }
    void enable_adaptive_host_budget(bool enabled) { adaptive_host_budget_ = enabled; }
    HostCheckpointBudget host_credit() const { return cuda_kv_pool_.checkpoints(); }
    void set_gdn_state_dtype(DType dtype) {
        if (dtype != DType::F32 && dtype != DType::BF16)
            throw std::invalid_argument("GDN recurrent state supports fp32 or bf16");
        gdn_state_dtype_ = dtype;
    }
    void set_kv_commitment_tokens(int tokens);
    DType dtype() const { return cuda_kv_dtype_; }
    size_t borrowed_bytes() const { return expert_slab_bytes_; }
    uint64_t expert_residency_generation() const { return expert_residency_gen_; }
    void require_loaded() const {
        if (!initialized()) throw std::logic_error("CUDA model is not loaded");
    }
    bool initialized() const { return cuda_slots_[0] != nullptr; }
    const std::vector<CudaKvView>& kv() const { return active().kv; }
    const std::vector<Tensor>& dsa_keys() const { return active().dsa_keys; }
    const std::vector<CudaGdnState>& gdn() const { return active().gdn; }
    CudaQwen4ExpState& qwen4exp_state() { return active().qwen4exp; }
    const CudaQwen4ExpState& qwen4exp_state() const { return active().qwen4exp; }
    CudaDeepseekV4State& deepseek_v4_state() { return active().deepseek_v4; }
    const CudaDeepseekV4State& deepseek_v4_state() const { return active().deepseek_v4; }
    // Window compression mutates the live tail and overlap, outside the KV table.
    bool can_rewind_prefix() const { return active().deepseek_v4.layers.empty(); }
    size_t recurrent_bytes() const { return active().ssm_bytes; }
    void save_recurrent(CudaContext&, void* dst) const;
    void restore_recurrent(CudaContext&, const void* src);
    using HostRecurrentState = std::vector<std::pair<HostTensor, HostTensor>>;
    void download_recurrent(CudaContext&, HostRecurrentState&) const;
    void upload_recurrent(CudaContext&, const HostRecurrentState&);
    void clear_cuda_history();
    void clear_histories();
    bool rollback_to_prefix(CudaContext&, std::span<const int32_t> tokens, int limit, bool fused,
                            std::span<const CudaPrefixImage> images = {});
    void forget_tokens() { active().cached_tokens.clear(); active().cached_images.clear(); }
    void retain_tokens(std::span<const int32_t> tokens, bool fused, std::span<const CudaPrefixImage> images = {});
    void truncate(int tokens);
    int mtp_kv_valid_len() const { return active().mtp_kv_valid_len; }
    void set_mtp_kv_valid_len(int tokens) { active().mtp_kv_valid_len = tokens; }
    // A parked turn keeps its slot identity while temporarily lending its pages.
    // Only ordinary paged KV can be rebuilt from the text transcript alone.
    enum class LeaseResult { ready, waiting, replay };
    LeaseResult renew_lease(size_t index, int tokens, bool may_park);
    std::optional<size_t> try_lease(int tokens, std::span<const int32_t> reusable_prompt,
                                    std::span<const CudaPrefixImage> images = {}, int end_tokens = 0,
                                    bool has_embeddings = false);
    bool lease_evicted(size_t index) const { return cuda_slots_[index]->lease_state == LeaseState::evicted; }
    void select_slot(size_t index);
    void release_lease(size_t index, bool keep_prefix);
    size_t num_leases() const { return num_leases_; }
    bool is_leased(size_t index) const {
        return index < cuda_slots_.size() && cuda_slots_[index] && cuda_slots_[index]->leased_pages;
    }
    void zero_cuda_gdn(CudaContext&);
    void reset_kv_and_state(CudaContext&, int next_tokens = 0);
    void invalidate_qwen4exp_graphs();
    void adjust_elasticity(CudaContext&);
    void require_cuda_graph_headroom(CudaContext&, CudaGraphExec& replacing,
                                     int first_write = 0, int end = 0) const;
    size_t last_headroom_shortfall_bytes() const noexcept { return last_headroom_shortfall_bytes_; }
    size_t pending_graph_kv_bytes(int first_write, int end) const {
        const int horizon = elastic_kv_lookahead_tokens(first_write, std::max(first_write, end));
        return cuda_kv_pool_.pending_growth_bytes(active().pages, first_write, horizon);
    }
    void ensure_cuda_kv(CudaContext&, int first_write, int tokens);
    void validate_cuda_kv_capacity(int tokens) const;
    size_t generation_reserve_bytes() const;
    size_t transient_vision_reserve_bytes() const;
    bool has_elastic_vmm_pools() const;
    int elastic_prefill_rows(int start, int count) const;
    size_t elastic_kv_lookahead_pages() const;
    int elastic_kv_lookahead_tokens(int current_tokens, int max_end_tokens) const;
    void promote_cuda_expert_slabs(CudaContext&, int budgeted_tokens, std::span<CudaSparseMoELayer>,
                                   bool graph = false, bool defer_uploads_for_prefill = false,
                                   size_t returned_qsa = 0);
    void materialize_deferred_regrow(CudaContext&);
    void discard_deferred_regrow(CudaContext&);
    void trim_active_qsa_backing(CudaContext&, int keep_tokens = 0);
    double last_prefix_prepare_ms() const noexcept { return last_prefix_prepare_ms_; }
    void set_last_prefix_prepare_ms(double ms) noexcept { last_prefix_prepare_ms_ = ms; }
    void prepare_cuda_graph_memory(CudaContext&, int first_write, int end);
    void prepare_decode_memory(CudaContext&, int first_write, int end, bool graph, bool force = false);
    size_t yield_expert_memory(CudaContext&, size_t bytes);
    enum class CheckpointKind { intermediate, prompt, canonical_prompt };
    void save_cuda_checkpoint(CudaContext&, int tokens, const Tensor* logits, const Tensor& mtp_hidden = {},
                              bool pinned = false, CheckpointKind kind = CheckpointKind::intermediate);
    bool pin_checkpoint(int tokens);
    bool is_canonical_prompt_checkpoint(int tokens) const;
    bool needs_checkpoint() const { return needs_checkpoint(active()); }
    void observe_prefix_prefill(int tokens, double ms);
    ModelMemory cache_memory() const;
    int cuda_max_active_tokens() const;
    struct Prefix { int length; bool checkpoint_pages; int common = -1; };
    enum class PrefixOutput { cached_logits, recompute_logits, state_only };
    Prefix prepare_prefix(CudaContext&, const std::vector<int32_t>&, bool fused,
                          PrefixOutput, const Tensor& logits = {}, const Tensor* mtp_hidden = nullptr,
                          bool fixed_destination = false, std::span<const CudaPrefixImage> images = {});

private:
    friend struct CudaReviewTestAccess;
    CudaModelWeights& weights_;
    std::function<void()> invalidate_graph_;
    size_t pending_kv_commitment_bytes() const;
    struct QsaPooledBackup {
        struct NvmeChunk {
            std::shared_ptr<const NvmeBlobStore::Blob> blob;
            int64_t id = -1;
            size_t offset = 0;
            size_t size = 0;
        };
        size_t layers = 0;
        int pooled_cells = 0;
        size_t row_bytes = 0;
        size_t bytes = 0;
        HostCheckpointBudget::Ticket host_ticket;
        std::vector<uint8_t> pageable_host;
        std::vector<NvmeChunk> nvme_chunks;

        bool on_nvme() const {
            if (!bytes || nvme_chunks.empty()) return false;
            size_t covered = 0;
            for (const auto& ch : nvme_chunks) {
                if (!ch.blob || ch.id < 0 || ch.offset != covered || ch.size == 0 || ch.blob->size() != ch.size)
                    return false;
                if (ch.size > bytes - covered) return false;
                covered += ch.size;
            }
            return covered == bytes;
        }
        bool on_host() const { return bytes == 0 || pageable_host.size() == bytes; }
        bool covers(size_t need_layers, int need_cells) const {
            if (!need_layers || need_cells <= 0) return true;
            return layers >= need_layers && pooled_cells >= need_cells && (on_host() || on_nvme());
        }
    };
    struct GdnSnapshot {
        HostCheckpointBudget::Ticket host_ticket;
        std::unique_ptr<uint8_t, decltype(&cudaFree)> data{nullptr, cudaFree};
        std::unique_ptr<uint8_t, decltype(&cuda_host_free)> pinned_host{nullptr, cuda_host_free};
        std::vector<uint8_t> pageable_host;
        std::shared_ptr<const NvmeBlobStore::Blob> nvme_blob;
        int64_t nvme_blob_id = -1;
        bool on_nvme() const { return nvme_blob != nullptr && nvme_blob_id >= 0; }
        size_t ssm_bytes = 0;
        size_t logits_bytes = 0;
        size_t mtp_hidden_bytes = 0;
        size_t qsa_bytes = 0;  // O(1) mutable QSA tail bytes only (raw_tail_k + tail_positions).
        bool qsa_pooled_live = false;  // [0, tokens / qsa_block_tokens) lives in live slot GPU pooled_k.
        std::shared_ptr<QsaPooledBackup> qsa_pooled;
        std::vector<CudaQsaIndexerState::TailRope> qsa_tail_rope;

        bool on_host() const { return !data && (pinned_host != nullptr || !pageable_host.empty()); }
        const uint8_t* host_ptr() const { return pinned_host ? pinned_host.get() : pageable_host.data(); }
        size_t qsa_offset() const { return ssm_bytes + logits_bytes + mtp_hidden_bytes; }
        size_t payload_bytes() const { return qsa_offset() + qsa_bytes; }
        size_t total_bytes() const { return payload_bytes() + qsa_tail_rope.capacity() * sizeof(qsa_tail_rope[0]); }
    };
    struct GdnCheckpoint {
        int tokens;
        std::shared_ptr<GdnSnapshot> snapshot;
        bool pinned = false;
        CheckpointKind kind = CheckpointKind::intermediate;

        auto retention_priority() const {
            return std::pair{kind != CheckpointKind::intermediate, tokens};
        }
    };
    size_t lease_backing_pages(uint64_t order = 0, size_t pages = 0, bool may_spill = false) const;
    bool reserve_lease_backing(uint64_t order, size_t pages, bool may_spill, size_t page_bytes);
    enum class LeaseState { normal, parked, evicted, draining };
    struct CudaSession {
        CudaArena storage;
        std::vector<CudaKvView> kv;
        std::vector<Tensor> dsa_keys;
        CudaKvPool::Table pages;
        std::vector<CudaGdnState> gdn;
        CudaQwen4ExpState qwen4exp;
        CudaDeepseekV4State deepseek_v4;
        void* gdn_data = nullptr;
        size_t ssm_bytes = 0;
        std::vector<GdnCheckpoint> checkpoints;
        // Checkpoints belong to exact prefixes of these tokens and images.
        std::vector<int32_t> cached_tokens;
        std::vector<CudaPrefixImage> cached_images;
        int mtp_kv_valid_len = 0;
        bool cached_fused = true;
        uint64_t last_used = 0;
        size_t leased_pages = 0;  // Nonzero even on architectures without paged KV.
        detail::DecodeMemoryWindow decode_window;
        size_t parked_pages = 0, lease_end_pages = 0;
        LeaseState lease_state = LeaseState::normal;
        bool lease_replayable = false;
        bool pending_archive_cow = false;
    };
    struct ArchivedSlot {
        CudaKvPool::Table pages;
        std::vector<GdnCheckpoint> checkpoints;
        std::vector<int32_t> cached_tokens;
        std::vector<CudaPrefixImage> cached_images;
        int mtp_kv_valid_len = 0;
        bool cached_fused = true;
        uint64_t last_used = 0;
    };
    CudaSession& active() { require_loaded(); return *cuda_slots_[active_slot_]; }
    const CudaSession& active() const { require_loaded(); return *cuda_slots_[active_slot_]; }
    std::unique_ptr<CudaSession> make_cuda_session() const;
    size_t session_storage_bytes() const;
    size_t cuda_kv_page_bytes() const;
    size_t compute_vram_reserve(size_t static_reserve) const;
    void clear_slot_state(CudaSession&) noexcept;
    bool needs_checkpoint(const CudaSession&) const;
    size_t qsa_checkpoint_layers(const CudaSession&, bool include_mtp) const;
    size_t qsa_pooled_bytes(int tokens, size_t layers) const;
    size_t qsa_tail_checkpoint_bytes(const CudaSession&, int tokens, size_t layers) const;
    size_t qsa_checkpoint_bytes(const CudaSession&, int tokens, size_t layers) const;
    bool qsa_live_pooled_valid(const CudaSession&, int tokens, size_t layers) const;
    bool checkpoint_complete(const CudaSession&, const GdnCheckpoint&, bool require_mtp,
                             bool from_archive = false) const;
    static std::vector<GdnCheckpoint>::iterator checkpoint_victim(CudaSession&, int next_tokens,
                                                                  size_t host_shortfall = 0);
    bool restore_checkpoint_state(CudaContext&, CudaSession&, const GdnCheckpoint&,
                                  const uint8_t* host_override = nullptr, bool pooled_already_on_gpu = false);
    int qsa_cells(int tokens) const;
    void ensure_qsa_backing(CudaSession&, int, const std::function<void(size_t, bool)>&);
    size_t trim_qsa_backing(CudaSession&, int keep_tokens, CudaContext* pending = nullptr);
    void trim_sleeping_qsa(CudaSession&);
    bool write_qsa_pooled_to_nvme(CudaContext&, const CudaSession&, QsaPooledBackup&);
    bool demote_qsa_pooled_to_nvme(QsaPooledBackup&);
    bool read_qsa_pooled_layer_from_nvme(const QsaPooledBackup&, size_t layer, size_t bytes, uint8_t* dst) const;
    bool restore_qsa_pooled(CudaContext&, CudaSession&, const QsaPooledBackup&, size_t layers, int cells);
    std::shared_ptr<QsaPooledBackup> materialize_qsa_pooled(CudaContext&, const CudaSession&, int max_tokens,
                                                            size_t max_layers, bool allow_nvme, bool saving_slot,
                                                            bool allow_borrow);
    bool materialize_slot_qsa_pooled(CudaContext&, CudaSession&, bool allow_nvme, bool saving_slot, bool allow_borrow);
    struct SnapshotStage {
        HostCheckpointBudget::Ticket host_ticket;
        std::unique_ptr<uint8_t, decltype(&cuda_host_free)> pinned{nullptr, cuda_host_free};
        std::vector<uint8_t> pageable;
        bool read(const GdnSnapshot&, const CudaSessionManager&);
        const uint8_t* bytes() const { return pinned ? pinned.get() : pageable.empty() ? nullptr : pageable.data(); }
    };
    bool demote_archive_qsa_pooled();
    bool demote_archive_snapshot();
    void refresh_nvme_footprint();
    KvDiskCache::Key disk_key(bool fused) const;
    bool uses_canonical_disk_math() const;
    const GdnCheckpoint* canonical_disk_checkpoint(std::span<const GdnCheckpoint>, size_t tokens) const;
    bool persist_archive(CudaContext&, const CudaKvPool::Table&, std::span<const int32_t>,
                         std::span<const CudaPrefixImage>, std::span<const GdnCheckpoint>, int, bool,
                         bool wait = false, const CudaSession* live_source = nullptr);
    std::optional<ArchivedSlot> load_disk_archive(CudaContext&, CudaSession&, const KvDiskCache::Entry&, int);
    void rebuild_prefix_history(CudaSession&, std::span<const int32_t>, std::span<const CudaPrefixImage>) const;
    uint8_t* allocate_host_checkpoint(GdnSnapshot&, CudaSession* saving_slot, int prompt_tokens = 0, bool anchor = false);
    void clear_archived_slot();
    bool evict_archive(size_t max_tokens = std::numeric_limits<size_t>::max());
    void spill_orphaned_archive_pages(CudaContext&);
    bool prune_and_demote_archive_checkpoints(CudaContext&, const CudaSession&, bool,
                                               std::vector<GdnCheckpoint>&);
    size_t host_checkpoint_limit(size_t bytes, bool allow_borrow) const;
    HostCheckpointBudget::Ticket reserve_host_snapshot(size_t bytes) const;
    size_t reusable_archive_tokens(const CudaSession& s, bool has_mtp) const;
    bool archive_slot(CudaContext&, CudaSession&, bool has_mtp, int keep_prefix,
                      size_t covered, size_t new_work, bool borrowing = false);
    void reclaim_cuda_expert_slabs(CudaContext&, size_t, bool, std::span<CudaSparseMoELayer>);
    size_t extra_qsa_bytes(int active_cells) const;
    std::function<void(size_t, bool)> kv_reclaimer(CudaContext&, int qsa_cells = 0);

    CudaKvPool cuda_kv_pool_;
    std::vector<std::unique_ptr<CudaSession>> cuda_slots_{1};
    std::vector<ArchivedSlot> archived_slots_;
    DType cuda_kv_dtype_ = DType::F32;
    RuntimeElasticityController elasticity_;
    size_t active_slot_ = 0;
    uint64_t slot_clock_ = 0;
    size_t num_leases_ = 0, leased_pages_ = 0;
    double prefix_prefill_ms_per_token_ = 0;
    size_t requested_kv_budget_ = 0;
    std::optional<size_t> nvme_kv_override_;
    std::unique_ptr<NvmeBlobStore> nvme_blobs_;
    std::unique_ptr<KvDiskCache> kv_disk_cache_;
    PrefixRestoreStats disk_prefix_;
    uint64_t model_disk_identity_ = 0;
    size_t host_pinned_budget_bytes_ = std::numeric_limits<size_t>::max();
    bool adaptive_host_budget_ = false;
    DType gdn_state_dtype_ = DType::F32;
    size_t graph_reserve_bytes_ = 0;
    mutable size_t last_headroom_shortfall_bytes_ = 0;
    int kv_commitment_tokens_ = 0;
    bool may_evict_paused_cuda_slots_ = false;
    // Paged KV and checkpoints do not include auxiliary sparse-attention keys.
    bool slot_local_keys_ = false;
    bool secondary_cache_slot_enabled_ = false;
    struct ExpertSlab {
        std::unique_ptr<uint8_t, decltype(&cudaFree)> storage{nullptr, cudaFree};
        size_t bytes = 0;
    };
    cudaError_t (*allocate_checkpoint_)(void**, size_t) = [](void** data, size_t bytes) {
        return cudaMalloc(data, bytes);
    };
    size_t checkpoint_vram_reserve_override_ = 0;
    std::vector<ExpertSlab> expert_slabs_;
    size_t expert_slab_bytes_ = 0;
    uint64_t expert_residency_gen_ = 0;
    void balance_elastic_experts(CudaContext&, std::span<CudaMoePool* const>, size_t pending,
                                 bool graph, std::optional<size_t> regrow_commitment,
                                 bool defer_uploads = false, size_t returned_backing = 0);
    void bind_emergency_regrow_callbacks();
    size_t regrow_margin_ = 0;
    size_t covered_demotion_ = 0;
    double last_prefix_prepare_ms_ = 0.0;
};

}  // namespace fusionrt
#endif
