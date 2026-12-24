#pragma once
#include "cuda_decode_jit.h"
#include "cuda_megakernel.h"

#include "../core/spec_cost.h"
#include "cuda_session.h"
#include "cuda_weights.h"
#include "fusionrt/sampler.h"
#include <atomic>
#include <random>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

struct CudaIRVision;
class CudaPrefillProgress;
class DraftProvider;

class CudaExecutor {
public:
    CudaExecutor(CudaModelWeights& weights, CudaSessionManager& sessions)
        : weights_(weights), sessions_(sessions) {}

    void allocate_workspace(CudaArena&, int hidden, int vocab, int context);
#ifdef FUSIONRT_HAS_NVRTC
    void prepare_decode_jit(CudaContext&);
    void discard_decode_jit();
#endif
    void allocate_mtp_seed(CudaArena& arena, int hidden) {
        mtp_seed_ = arena.alloc_tensor({1, hidden}, DType::F32);
    }
    void invalidate_graph() { work_.decode_graph.reset(); invalidate_capture(); }
    void invalidate_capture() {
        work_.graph_captured = false;
        reset_spec_graphs();
        sessions_.invalidate_qwen4exp_graphs();
#ifdef FUSIONRT_HAS_NVRTC
        if (megakernel_) megakernel_->invalidate();
#endif
    }
    bool can_use_cuda_graph() const;
    bool has_graph_prefix(bool fused) const;
    bool supports_split_cuda_graph() const;
    const Tensor& logits() const { return work_.logits; }
    void set_mtp_hidden_capture(bool capture) { capture_mtp_hidden_ = capture; }
    std::vector<float> prefill_cached(CudaContext&, const std::vector<int32_t>&, bool fused, int* prefilled_tokens,
                                      LayerTrace*, OpTrace*, const std::atomic_bool* cancel,
                                      int prefix_anchor_tokens = 0, std::span<const InputEmbedding> = {},
                                      std::span<const CudaPrefixImage> = {}, DraftProvider* draft = nullptr,
                                      CudaPrefillProgress* progress = nullptr, bool internal_continuation = false,
                                      GenerationStats::PrefixReuse* reuse = nullptr);
    int prefill_draft_cached(CudaContext&, const std::vector<int32_t>&, bool fused, const std::atomic_bool* cancel);
    void save_prefix_checkpoint(CudaContext&, int tokens, const Tensor* logits, bool pinned = false,
                                bool canonical_prompt = false);
    void save_decode_checkpoint(CudaContext& ctx, int tokens, const Tensor* logits) {
        if (capture_mtp_hidden_ || sessions_.needs_checkpoint())
            sessions_.save_cuda_checkpoint(ctx, tokens, logits, capture_mtp_hidden_ ? mtp_seed_ : Tensor{});
    }
    int prefill_batch_limit(CudaContext&, bool verify = false) const;
    void validate_input_embeddings(std::span<const InputEmbedding>, size_t tokens) const;
    std::vector<CudaPrefixImage> prefix_images(CudaContext&, std::span<const InputEmbedding>) const;
    void ensure_kv(CudaContext&, int first_write, int tokens);
    void prepare_decode_kv(CudaContext&, int first_write, int tokens, int end, bool graph, bool ensure = true);
    bool preview_block(CudaContext&, std::span<const int32_t>, int prefix, bool fused, std::span<float> logits,
                       CudaGraphExec* graph);
    struct PrefillReplay;
    void execute_prefill_chunks(CudaContext&, const int32_t*, int count, int start_pos, bool fused,
                                LayerTrace*, OpTrace*, bool compute_logits = true, bool checkpoint_pages = false,
                                std::span<const InputEmbedding> = {}, const std::atomic_bool* cancel = nullptr,
                                PrefillReplay* = nullptr, bool allow_row_prune = false,
                                int prefix_anchor_tokens = 0, bool* rows_pruned = nullptr, int rope_offset = 0,
                                DraftProvider* draft = nullptr, CudaPrefillProgress* progress = nullptr);
    std::vector<float> prefill_cuda_impl(CudaContext&, const int32_t*, int count, int start_pos, bool fused,
                                       LayerTrace* = nullptr, OpTrace* = nullptr, bool checkpoint_pages = false,
                                       std::span<const InputEmbedding> = {}, const std::atomic_bool* cancel = nullptr,
                                       bool allow_row_prune = true, int prefix_anchor_tokens = 0, int rope_offset = 0,
                                       DraftProvider* draft = nullptr, CudaPrefillProgress* progress = nullptr);
    size_t inspect_scratch(CudaContext&);
    int32_t download_argmax(CudaContext&);
    int32_t sample_gpu(CudaContext&);
    int32_t sample_topk_gpu(CudaContext&, const SamplingParams&, std::mt19937_64&, const Tensor* row = nullptr,
                            const uint8_t* presence_mask = nullptr, std::span<const int32_t> repeat_history = {});
    struct TopKDistributionSample {
        int32_t token = -1;
        float confidence = 1.0f;
        Sampler::Distribution distribution;
        std::vector<float> topk_vals;
        std::vector<int32_t> topk_ids;
    };
    TopKDistributionSample sample_topk_distribution_gpu(
        CudaContext&, const SamplingParams&, std::mt19937_64&, const Tensor* row = nullptr,
        const uint8_t* presence_mask = nullptr, std::span<const int32_t> repeat_history = {},
        float draft_temp_scale = 1.0f, std::span<const int32_t> extra_seen = {});
    bool try_sample_json_topk_gpu(CudaContext&, const SamplingParams&, std::mt19937_64&,
                                  const JsonConstraint&, const JsonGrammarState&, int remaining_tokens,
                                  int32_t& out_token, const Tensor* row = nullptr,
                                  const uint8_t* presence_mask = nullptr);
    void enqueue_argmax(CudaContext&, const Tensor& row, Tensor& id);
    void enqueue_topk_row(CudaContext&, const Tensor& row, int k, float* d_vals, int32_t* d_ids,
                          void* scratch, const uint8_t* presence_mask = nullptr, float presence_penalty = 0.0f);
    void set_token(CudaContext&, const int32_t*);
    int64_t token_history_capacity() const { return work_.token_ids.shape[0]; }
    void clear_invalid_token(CudaContext&);
    void download_token_history(CudaContext&, int offset, std::span<int32_t>, bool check_invalid = false);
    void store_token_history(CudaContext&, int offset);

    // These request handles own transient graph and execution state.
    struct Decode;
    struct Verify;
    MtpDepthController& mtp_costs(bool greedy, bool graph) { return mtp_costs_[greedy][graph]; }
    struct MtpDraft;
    struct Bench;
    template<class T> using Request = std::unique_ptr<T, void(*)(T*)>;
    Request<Decode> begin_decode(bool fused, OpTrace* trace = nullptr, bool allocate_timer = false,
                                 int rope_offset = 0, int kv_end = 0, bool allow_megakernel = true);
    bool decode(CudaContext&, Decode&, int pos, bool graph, bool argmax, bool first_step = true,
                const int32_t* token = nullptr, bool ensure = true, bool* wrote_history = nullptr);

    struct DecodeBatchRow { size_t slot; int position; int32_t token; };
    bool can_decode_batch() const;
    // Returns rows of logits in caller-owned scratch. Synchronize the stream
    // before invoking again or destroying the executor's host staging buffers.
    Tensor decode_batch(CudaContext&, std::span<const DecodeBatchRow>);
    void reset_decode_batch_workspace();

    Request<Verify> begin_verify(CudaContext&, bool native_mtp, bool graph, int batch_limit,
                                 int rope_offset = 0, int kv_end = 0, bool sam_target = false,
                                 bool record_draft_features = false);
    int sam_verify_batch_limit(CudaContext&, int cap) const;
    Tensor allocate_verify_logits(CudaContext&, int rows) const;
    void retain_verified_logits(CudaContext&, const Tensor&, int kept_rows);
    struct VerifyTopK {
        int k = 0;
        float presence_penalty = 0.0f;
        const uint8_t* presence_mask = nullptr;
        std::vector<float>* values = nullptr;
        std::vector<int32_t>* indices = nullptr;
        float repeat_penalty = 1.0f;
        int repeat_last_n = 0;
        std::span<const int32_t> repeat_history{};
    };
    bool verify_cuda(CudaContext&, const std::vector<int32_t>&, int pos, bool fused,
                     std::vector<float>&, std::vector<int32_t>&, bool greedy, bool retain_last_logits,
                     Verify* = nullptr, const Tensor* caller_logits = nullptr, DraftProvider* draft = nullptr,
                     bool adaptive_draft = false, const VerifyTopK* topk = nullptr,
                     bool* freshly_captured = nullptr, bool pin_dflash2_graph = false);
    // ReplaySSM: verify left the recurrent state untouched; fold the accepted prefix.
    bool replay_records_active(const Verify&) const;
    void fold_verified_recurrence(CudaContext&, const Verify&, int columns);
    void commit_mtp_rows(CudaContext&, const Verify&, std::span<const int32_t>, int position,
                         bool pending_kv_written, bool fused);
    Request<MtpDraft> begin_mtp(CudaContext&, bool cutoff, int stochastic_top_k = 0);
    void note_mtp_shortlist_tokens(MtpDraft&, std::span<const int32_t>);
    bool can_device_chain_mtp() const;
    bool mtp_step(CudaContext&, MtpDraft&, int position, int32_t token, bool use_draft_hidden, bool fused, Verify&,
                  bool skip_argmax = false, bool token_on_device = false, bool map_output = false,
                  int in_graph_topk_k = 0);
    struct MtpChainResult {
        std::vector<int32_t> tokens;
        std::vector<float> confidences;
        std::vector<Sampler::Distribution> distributions;
        std::vector<float> topk_vals;   // [tokens.size() * topk_k] when stochastic
        std::vector<int32_t> topk_ids;  // [tokens.size() * topk_k] when stochastic
        int topk_k = 0;
        int steps_executed = 0;
        int graph_steps = 0;
        bool cutoff = false;
    };
    MtpChainResult mtp_draft_chain(CudaContext&, MtpDraft&, Verify&, int start_pos, int32_t anchor,
                                   int limit, bool fused, bool stochastic, float spec_p_min,
                                   const SamplingParams& params, std::mt19937_64& rng,
                                   std::span<const int32_t> recent_tokens,
                                   const uint8_t* presence_mask = nullptr,
                                   float draft_temp_scale = 1.0f);
    std::pair<int32_t, float> read_mtp(CudaContext&, const MtpDraft&);
    struct MtpSample {
        int32_t token = -1;
        float confidence = 1.0f;
        Sampler::Distribution distribution;
    };
    MtpSample read_mtp_stochastic(CudaContext&, const MtpDraft&, const SamplingParams&, std::mt19937_64&,
                                  const std::vector<int32_t>& recent_tokens,
                                  const uint8_t* presence_mask = nullptr,
                                  std::span<const int32_t> extra_seen = {});

    Request<Bench> begin_bench(CudaContext&, int pp);
    int32_t* bench_args(Bench&);
    void prepare_bench_decode(CudaContext&, Bench&, bool allow_megakernel);
    bool bench_prefill_prefers_eager(CudaContext&, int pp) const;
    bool bench_prefill(CudaContext&, Bench&, int pp, bool replay_prefix = false, bool* rows_pruned = nullptr);
    void bench_decode(CudaContext&, Bench&, int pos, bool graph);
    bool bench_decode_prefix(CudaContext&, Bench&, int pos);
    bool bench_decode_needs_capture(CudaContext&, const Bench&, int pos) const;
    void capture_bench(CudaContext&, Bench&, int size_or_pos, bool prefill);
    void launch_bench(CudaContext&, Bench&);
    void clear_bench_graph(Bench&);

private:
    void execute_prefill_phase(CudaContext&, const int32_t*, int count, int start_pos, bool fused,
                               LayerTrace*, OpTrace*, bool compute_logits, bool checkpoint_pages,
                               std::span<const InputEmbedding>, const std::atomic_bool*, PrefillReplay*,
                               bool allow_row_prune, int prefix_anchor_tokens, bool* rows_pruned,
                               int rope_offset, DraftProvider*, CudaPrefillProgress*);
    struct PrefillWorkspace {
        int rows;
        size_t grouped_bytes;
    };
    PrefillWorkspace prefill_workspace(CudaContext&, bool verify, int row_limit, size_t resident_bytes = 0) const;
    void project_mtp_input(CudaContext&, const Tensor& ids, const float* seed, float* projected,
                           int rows, bool zero_first, bool fused, const CudaIRVision&);
    void append_mtp_kv_rows(CudaContext&, const Tensor& ids, const float* seed, int position, int rows, bool fused,
                            const CudaIRVision&);
    friend struct CudaReviewTestAccess;
    CudaModelWeights& weights_;
    CudaSessionManager& sessions_;
#ifdef FUSIONRT_HAS_NVRTC
    CudaDecodeJitPlan decode_jit_;
    std::unique_ptr<CudaMegakernel> megakernel_;
#endif
    struct Workspace {
        Tensor hidden, logits, token_ids, position, kv_length, invalid_token;
        CudaGraphExec decode_graph;
        bool graph_captured = false;
        bool graph_fused = true;
        bool graph_has_argmax = false;
        int graph_split_bucket = 0;
        int graph_prefix_cut = 0;
        int graph_rope_offset = 0;
        uint64_t graph_residency_generation = 0;
#ifdef FUSIONRT_HAS_NVRTC
        uint64_t graph_jit_generation = 0;
#endif
    } work_;
    MtpDepthController mtp_costs_[2][2];
    Tensor mtp_seed_;
    struct DecodeBatchWorkspace;
    std::shared_ptr<DecodeBatchWorkspace> decode_batch_;
    struct VerifyHostStaging;
    std::shared_ptr<VerifyHostStaging> verify_staging_;
    VerifyHostStaging& ensure_verify_staging(CudaContext&);
    struct PersistentSpecGraphs;
    std::shared_ptr<PersistentSpecGraphs> spec_graphs_;
    PersistentSpecGraphs& ensure_spec_graphs();
    void reset_spec_graphs();
    int32_t last_host_token_ = -1;
    bool capture_mtp_hidden_ = false;
    bool sizing_workspace_ = false;
};

}  // namespace fusionrt
#endif
