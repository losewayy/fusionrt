#include "cuda_dflash2.h"
#include "cuda_draft_commit.h"
#include "cuda_dispatch.h"
#include "cuda_memory_budget.h"
#include "cuda_prefix.h"
#include "cuda_weights.h"
#include "dflash2_selector.h"
#include "model_loader.h"
#include "fusionrt/cuda_host_memory.h"
#include "fusionrt/cuda_pdl.cuh"
#include "../core/cpu_moe.h"
#include "../cuda/sequence/dflash2_kernels.cuh"
#include "../cuda/sequence/dflash2_path_ext.h"
#include "../cuda/sequence/dynamic_grouped_conv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace fusionrt {
namespace {

constexpr int kDFlash2RingSlack = 64;
constexpr int kDFlash2ShortlistBase = 16384;
constexpr int kDFlash2ShortlistDyn = 8192;
constexpr int kDFlash2ShortlistCap = kDFlash2ShortlistBase + kDFlash2ShortlistDyn;

struct DraftProjection {
    Tensor norm, out, conv_projection, conv_kernel;
};

struct DraftLayer {
    DraftProjection attention, mlp;
    Tensor q, k, v, q_norm, k_norm, gate, up;
    Tensor key_ring, value_ring;
};

// Use Q8 for attention (including Q and the output) to improve draft
// proposals. Retain the compact Q4 layout for the larger MLP matrices.
constexpr bool kCompactAttention = false;
constexpr bool kCompactMlp = true;

template<class F>
void projection_tensors(const DFlash2Projection& p, bool compact, F visit) {
    visit(p.norm, DType::F32, false);
    visit(p.out, DType::BF16, compact);
    visit(p.conv_projection, DType::BF16, false);
    visit(p.conv_kernel, DType::F32, false);
}

DType draft_linear_dtype(const HostTensor& host, DType requested, bool compact_q4 = false) {
    if (requested == DType::BF16 && host.desc.ndim == 2 &&
        host.desc.shape[1] >= 256 && (host.desc.shape[1] % 256 == 0)) {
        return compact_q4 ? DType::Q4_A : DType::Q8_A;
    }
    return requested;
}

int ring_capacity_for(const DFlash2Geometry& g) {
    return g.window + kDFlash2RingSlack;
}

size_t device_storage_bytes(const DFlash2Weights& weights) {
    const auto& g = weights.geometry;
    const auto reserve = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const int cap = ring_capacity_for(g);
    const int64_t kv = static_cast<int64_t>(g.kv_heads) * g.head_dim;
    const int64_t conv_w = 2LL * g.convolution_taps * (g.hidden / g.convolution_group);
    const auto ring_shape = std::vector<int64_t>{cap, kv};
    // Keep only the fixed verify-width observation frame permanently resident
    // (required for CUDA Graph capture); larger prefill frames are transient.
    const auto feature_shape = std::vector<int64_t>{g.width, static_cast<int64_t>(g.target_layers.size()) * g.hidden};
    size_t bytes = reserve(Tensor::from_shape(feature_shape, DType::F32, Backend::CUDA).nbytes());
    const auto count = [&](const HostTensor& host, DType dtype, bool compact_q4 = false) {
        const DType dt = draft_linear_dtype(host, dtype, compact_q4);
        bytes += reserve(static_cast<size_t>(host.desc.numel()) / dtype_block_size(dt) * dtype_type_size(dt));
    };
    count(weights.context_projection, DType::BF16, false);
    count(weights.context_norm, DType::F32);
    count(weights.output_norm, DType::F32);
    count(weights.selector_projection, DType::BF16, false);
    for (const auto& layer : weights.layers) {
        projection_tensors(layer.attention, kCompactAttention, count);
        projection_tensors(layer.mlp, kCompactMlp, count);
        count(layer.q, DType::BF16, kCompactAttention);
        count(layer.k, DType::BF16, kCompactAttention);
        count(layer.v, DType::BF16, kCompactAttention);
        count(layer.gate, DType::BF16, kCompactMlp);
        count(layer.up, DType::BF16, kCompactMlp);
        count(layer.q_norm, DType::F32);
        count(layer.k_norm, DType::F32);
        bytes += 2 * reserve(Tensor::from_shape(ring_shape, DType::BF16, Backend::CUDA).nbytes());
    }
    // Persistent graph-safe propose() work buffers (~3.2 MiB total; logits stay in ctx.scratch_arena()).
    const int rows = g.width;
    const int d1 = std::max(1, g.width - 1);
    bytes += reserve(static_cast<size_t>(g.hidden) * sizeof(float));                        // mask_embed_
    bytes += reserve(10 * sizeof(int32_t));                                                 // d_meta_
    bytes += reserve(static_cast<size_t>(d1) * sizeof(cuda_ops::DFlash2Pick));               // d_picks_
    bytes += reserve(static_cast<size_t>(d1) * g.selector_top_k * sizeof(float));            // d_probs_
    bytes += reserve(static_cast<size_t>(d1) * g.selector_top_k * sizeof(float));            // d_scores_
    bytes += reserve(static_cast<size_t>(cuda_ops::kTopKMaxRepeatWindow) * sizeof(int32_t)); // d_repeat_
    bytes += 4 * reserve(static_cast<size_t>(rows) * g.hidden * sizeof(float));             // x, norm, conv, out
    bytes += reserve(static_cast<size_t>(rows) * conv_w * sizeof(float));                   // delta
    bytes += reserve(static_cast<size_t>(rows) * g.hidden * sizeof(float));                 // q
    bytes += 2 * reserve(static_cast<size_t>(rows) * kv * sizeof(float));                   // k, v
    bytes += 2 * reserve(static_cast<size_t>(rows) * g.intermediate * sizeof(float));       // gate, up
    bytes += reserve(cuda_ops::dflash2_ring_attn_scratch_floats(rows, g.query_heads, g.head_dim) * sizeof(float));
    bytes += reserve(static_cast<size_t>(d1) * g.selector_rank * sizeof(float));            // projected
    bytes += reserve(static_cast<size_t>(d1) * g.selector_top_k * sizeof(int32_t));         // top_ids
    bytes += reserve(static_cast<size_t>(d1) * g.selector_top_k * sizeof(float));           // top_vals
    bytes += reserve(static_cast<size_t>(d1) * cuda_ops::kDFlash2TopKParts * g.selector_top_k * sizeof(float));
    bytes += reserve(static_cast<size_t>(d1) * cuda_ops::kDFlash2TopKParts * g.selector_top_k * sizeof(int32_t));
    if (g.vocab > kDFlash2ShortlistCap) {
        bytes += reserve(static_cast<size_t>(kDFlash2ShortlistCap) * sizeof(int32_t));      // d_shortlist_ids_
    }
    return bytes;
}

class CudaDFlash2 final : public DraftProvider {
public:
    CudaDFlash2(CudaContext& ctx, DFlash2Weights weights, const CudaModelWeights& target);
    ~CudaDFlash2() override;

    void prepare_shortlist_cache(CudaContext& ctx);
    int proposal_capacity() const override { return g().width - 1; }
    int window_size() const override { return g().window; }
    int visible_window_tokens() const override { return std::clamp(frontier_ - ring_start_, 0, g().window); }
    bool rewind_to(std::span<const int32_t> prefix_tokens, std::span<const CudaPrefixImage> images) override;
    void skip_prefill(int position, int rows, std::span<const int32_t> tokens = {}) override;
    DraftObservation observe(CudaContext&, int position, int rows) override;
    void commit(CudaContext&, int position, int rows, std::span<const int32_t> tokens = {}) override;
    std::vector<DraftToken> propose(CudaContext&, int32_t anchor, int position,
                                  int limit, float temperature, std::mt19937_64&, const DraftCommit*,
                                  int top_k, float top_p, float min_p, float presence_penalty,
                                  const uint8_t* presence_mask,
                                  float repeat_penalty, std::span<const int32_t> repeat_history,
                                  DraftPhaseProfile* phases) override;

private:
    void release_prefill_observed() noexcept {
        if (prefill_observed_ptr_) {
            (void)cudaFree(prefill_observed_ptr_);
            prefill_observed_ptr_ = nullptr;
        }
        prefill_observed_in_scratch_ = false;
        prefill_observed_ = {};
    }
    const DFlash2Geometry& g() const { return weights_.geometry; }
    int kv_width() const { return g().kv_heads * g().head_dim; }
    int feature_width() const { return static_cast<int>(g().target_layers.size()) * g().hidden; }
    int conv_width() const { return 2 * g().convolution_taps * (g().hidden / g().convolution_group); }
    Tensor upload(CudaContext&, const HostTensor&, DType, bool compact_q4 = false);
    void prepare_proposal_conv(CudaContext&, const DraftProjection&, Tensor& x, Tensor& normalized,
                               Tensor& conv, Tensor& delta) const;
    void finish_proposal_conv(CudaContext&, const DraftProjection&, const Tensor& source,
                              const Tensor& delta, Tensor& residual) const;
    void emit_propose_body(CudaContext& ctx, int limit, bool embed_anchor_on_gpu,
                           bool gpu_select, bool stochastic_gpu, bool use_shortlist, Tensor& logits,
                           const uint8_t* presence_mask, float repeat_penalty) const;
    void note_shortlist_tokens(std::span<const int32_t> tokens);
    void flush_shortlist_updates(cudaStream_t stream);

    DFlash2Weights weights_;
    const CudaModelWeights& target_;
    CudaArena arena_;
    Tensor context_projection_, context_norm_, output_norm_, selector_projection_, observed_;
    Tensor prefill_observed_;
    void* prefill_observed_ptr_ = nullptr;
    bool prefill_observed_in_scratch_ = false;
    std::vector<DraftLayer> layers_;

    // Ring-native + CUDA Graph persistent state
    int ring_cap_ = 0;
    Tensor mask_embed_, d_meta_, d_picks_, d_probs_, d_scores_, d_repeat_;
    Tensor d_x_, d_norm_, d_conv_, d_delta_, d_q_, d_k_, d_v_, d_out_, d_gate_, d_up_;
    Tensor d_attn_part_, d_projected_, d_top_ids_, d_top_vals_, d_topk_part_vals_, d_topk_part_ids_;
    int32_t* h_meta_ = nullptr;
    cuda_ops::DFlash2Pick* h_picks_ = nullptr;
    float* h_probs_ = nullptr;
    float* h_scores_ = nullptr;
    int32_t* h_top_ids_ = nullptr;
    int32_t* h_repeat_ = nullptr;
    Tensor d_shortlist_ids_;
    int32_t* h_shortlist_ = nullptr;
    std::vector<uint8_t> shortlist_in_set_;
    int shortlist_len_ = 0;
    size_t shortlist_dyn_cursor_ = 0;
    int shortlist_dirty_lo_ = 0;
    int shortlist_dirty_hi_ = 0;
    void* pred_mapped_host_ = nullptr;
    void* succ_mapped_host_ = nullptr;
    const uint16_t* pred_dev_ = nullptr;
    const uint16_t* succ_dev_ = nullptr;
    cuda_ops::DFlash2ShortlistCache shortlist_cache_{};
    bool mask_cached_ = false;
    bool graph_failed_ = false;
    CudaGraphExec propose_graph_;
    const void* graph_logits_ = nullptr;
    bool graph_embed_on_gpu_ = false;
    bool graph_shortlist_ = false;
    bool graph_stochastic_ = false;
    const uint8_t* graph_presence_mask_ = nullptr;
    float graph_repeat_penalty_ = 1.0f;

    int frontier_ = 0;
    int ring_start_ = 0;
    int observed_position_ = 0;
    int observed_rows_ = 0;
    int skipped_rows_ = 0;
    std::vector<int32_t> committed_tokens_;
    std::vector<CudaPrefixImage> prompt_images_;
};

CudaDFlash2::~CudaDFlash2() {
    propose_graph_.reset();
    release_prefill_observed();
    if (shortlist_cache_.pred) (void)cudaFree(shortlist_cache_.pred);
    if (h_meta_) { (void)cuda_host_free(h_meta_); h_meta_ = nullptr; }
    if (h_shortlist_) { (void)cuda_host_free(h_shortlist_); h_shortlist_ = nullptr; }
    if (pred_mapped_host_) { (void)cuda_host_free(pred_mapped_host_); pred_mapped_host_ = nullptr; }
    if (succ_mapped_host_) { (void)cuda_host_free(succ_mapped_host_); succ_mapped_host_ = nullptr; }
}

CudaDFlash2::CudaDFlash2(CudaContext& ctx, DFlash2Weights weights, const CudaModelWeights& target)
    : weights_(std::move(weights)), target_(target) {
    const auto& config = target_.config();
    if (g().hidden != config.dense.hidden_size || g().vocab != config.vocab_size ||
        g().width > 8 || g().selector_top_k > cuda_ops::kTopKMax || g().window > 65535 ||
        *std::max_element(g().target_layers.begin(), g().target_layers.end()) >= config.num_layers - 1)
        throw std::invalid_argument("DFlash 2 checkpoint geometry is incompatible with the target");

    ring_cap_ = ring_capacity_for(g());
    const std::vector<int64_t> ring_shape{ring_cap_, kv_width()};
    const std::vector<int64_t> feature_shape{g().width, feature_width()};
    arena_.init(device_storage_bytes(weights_));
    observed_ = arena_.alloc_tensor(feature_shape, DType::F32);
    {
        CudaContext::WeightUploadBatch upload_batch(ctx);
        context_projection_ = upload(ctx, weights_.context_projection, DType::BF16);
        context_norm_ = upload(ctx, weights_.context_norm, DType::F32);
        output_norm_ = upload(ctx, weights_.output_norm, DType::F32);
        selector_projection_ = upload(ctx, weights_.selector_projection, DType::BF16);
        const auto projection = [&](const DFlash2Projection& p, bool compact) {
            return DraftProjection{upload(ctx, p.norm, DType::F32), upload(ctx, p.out, DType::BF16, compact),
                upload(ctx, p.conv_projection, DType::BF16, false), upload(ctx, p.conv_kernel, DType::F32)};
        };
        layers_.reserve(weights_.layers.size());
        for (const auto& layer : weights_.layers) {
            layers_.push_back({projection(layer.attention, kCompactAttention), projection(layer.mlp, kCompactMlp),
                upload(ctx, layer.q, DType::BF16, kCompactAttention),
                upload(ctx, layer.k, DType::BF16, kCompactAttention),
                upload(ctx, layer.v, DType::BF16, kCompactAttention), upload(ctx, layer.q_norm, DType::F32),
                upload(ctx, layer.k_norm, DType::F32),
                upload(ctx, layer.gate, DType::BF16, kCompactMlp), upload(ctx, layer.up, DType::BF16, kCompactMlp),
                arena_.alloc_tensor(ring_shape, DType::BF16), arena_.alloc_tensor(ring_shape, DType::BF16)});
        }
        upload_batch.finish();
    }

    const int rows = g().width;
    const int d1 = std::max(1, g().width - 1);
    mask_embed_ = arena_.alloc_tensor({g().hidden}, DType::F32);
    d_meta_ = arena_.alloc_tensor({10}, DType::I32);
    static_assert(sizeof(cuda_ops::DFlash2Pick) == 2 * sizeof(int32_t));
    d_picks_ = arena_.alloc_tensor({d1, 2}, DType::I32);
    d_probs_ = arena_.alloc_tensor({d1, g().selector_top_k}, DType::F32);
    d_scores_ = arena_.alloc_tensor({d1, g().selector_top_k}, DType::F32);
    d_repeat_ = arena_.alloc_tensor({cuda_ops::kTopKMaxRepeatWindow}, DType::I32);
    d_x_ = arena_.alloc_tensor({rows, g().hidden}, DType::F32);
    d_norm_ = arena_.alloc_tensor({rows, g().hidden}, DType::F32);
    d_conv_ = arena_.alloc_tensor({rows, g().hidden}, DType::F32);
    d_out_ = arena_.alloc_tensor({rows, g().hidden}, DType::F32);
    d_delta_ = arena_.alloc_tensor({rows, conv_width()}, DType::F32);
    d_q_ = arena_.alloc_tensor({rows, g().hidden}, DType::F32);
    d_k_ = arena_.alloc_tensor({rows, kv_width()}, DType::F32);
    d_v_ = arena_.alloc_tensor({rows, kv_width()}, DType::F32);
    d_gate_ = arena_.alloc_tensor({rows, g().intermediate}, DType::F32);
    d_up_ = arena_.alloc_tensor({rows, g().intermediate}, DType::F32);
    d_attn_part_ = arena_.alloc_tensor(
        {static_cast<int64_t>(cuda_ops::dflash2_ring_attn_scratch_floats(rows, g().query_heads, g().head_dim))},
        DType::F32);
    d_projected_ = arena_.alloc_tensor({d1, g().selector_rank}, DType::F32);
    d_top_ids_ = arena_.alloc_tensor({d1, g().selector_top_k}, DType::I32);
    d_top_vals_ = arena_.alloc_tensor({d1, g().selector_top_k}, DType::F32);
    d_topk_part_vals_ = arena_.alloc_tensor({d1, cuda_ops::kDFlash2TopKParts, g().selector_top_k}, DType::F32);
    d_topk_part_ids_ = arena_.alloc_tensor({d1, cuda_ops::kDFlash2TopKParts, g().selector_top_k}, DType::I32);

    const auto& head_w = target_.lm_head();
    const bool head_indexed_ok = !head_w.hadamard_block && g().hidden % 256 == 0 &&
        (head_w.dtype == DType::Q6_A || head_w.dtype == DType::Q8_A || head_w.dtype == DType::Q4_A ||
         head_w.dtype == DType::Q6_K || head_w.dtype == DType::Q4_K || head_w.dtype == DType::Q8_0 ||
         head_w.dtype == DType::Q4_0);
    if (g().vocab > kDFlash2ShortlistCap && head_indexed_ok) {
        d_shortlist_ids_ = arena_.alloc_tensor({kDFlash2ShortlistCap}, DType::I32);
        void* hs = nullptr;
        if (cuda_host_alloc(&hs, static_cast<size_t>(kDFlash2ShortlistCap) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
            h_shortlist_ = static_cast<int32_t*>(hs);
            shortlist_len_ = kDFlash2ShortlistCap;
            shortlist_in_set_.assign(static_cast<size_t>(g().vocab), 0);
            for (int i = 0; i < shortlist_len_; ++i) {
                h_shortlist_[i] = i;
                shortlist_in_set_[static_cast<size_t>(i)] = 1;
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                d_shortlist_ids_.ptr(), h_shortlist_,
                static_cast<size_t>(shortlist_len_) * sizeof(int32_t),
                cudaMemcpyHostToDevice, ctx.stream()));
        } else {
            (void)cudaGetLastError();
        }
    }

    // One pinned page for both directions (meta, picks, repeat window, and stochastic top-k probs/scores/ids).
    void* staging = nullptr;
    constexpr size_t meta_bytes = 10 * sizeof(int32_t);
    const size_t picks_bytes = d_picks_.nbytes();
    const size_t probs_bytes = d_probs_.nbytes();
    const size_t scores_bytes = d_scores_.nbytes();
    const size_t ids_bytes = d_top_ids_.nbytes();
    const size_t repeat_bytes = d_repeat_.nbytes();
    if (cuda_host_alloc(&staging, meta_bytes + picks_bytes + probs_bytes + scores_bytes + ids_bytes + repeat_bytes,
                        cudaHostAllocDefault) == cudaSuccess) {
        auto* base = static_cast<uint8_t*>(staging);
        h_meta_ = reinterpret_cast<int32_t*>(base);
        h_picks_ = reinterpret_cast<cuda_ops::DFlash2Pick*>(base + meta_bytes);
        h_probs_ = reinterpret_cast<float*>(base + meta_bytes + picks_bytes);
        h_scores_ = reinterpret_cast<float*>(base + meta_bytes + picks_bytes + probs_bytes);
        h_top_ids_ = reinterpret_cast<int32_t*>(base + meta_bytes + picks_bytes + probs_bytes + scores_bytes);
        h_repeat_ = reinterpret_cast<int32_t*>(base + meta_bytes + picks_bytes + probs_bytes + scores_bytes + ids_bytes);
    } else {
        (void)cudaGetLastError();
    }

    // Full BF16 codebooks back both the mapped selector and the optional device shortlist.
    const size_t cb_bytes = weights_.predecessor_codebook.bytes().size();
    if (cb_bytes > 0 && cb_bytes == weights_.successor_codebook.bytes().size()) {
        void* pm = nullptr;
        void* sm = nullptr;
        void* pd = nullptr;
        void* sd = nullptr;
        if (cuda_host_alloc(&pm, cb_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cuda_host_alloc(&sm, cb_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&pd, pm, 0) == cudaSuccess &&
            cudaHostGetDevicePointer(&sd, sm, 0) == cudaSuccess) {
            std::memcpy(pm, weights_.predecessor_codebook.bytes().data(), cb_bytes);
            std::memcpy(sm, weights_.successor_codebook.bytes().data(), cb_bytes);
            pred_mapped_host_ = pm;
            succ_mapped_host_ = sm;
            pred_dev_ = static_cast<const uint16_t*>(pd);
            succ_dev_ = static_cast<const uint16_t*>(sd);
        } else {
            (void)cudaGetLastError();
            if (pm) (void)cuda_host_free(pm);
            if (sm) (void)cuda_host_free(sm);
        }
    }

    // All draft layer weights are now resident in GPU VRAM (and codebooks copied
    // to mapped host memory when allocation succeeded). Drop the retained host
    // tensor views so the DFlash 2 Safetensors file mappings can unmap immediately.
    weights_.context_projection = {};
    weights_.context_norm = {};
    weights_.output_norm = {};
    weights_.selector_projection = {};
    weights_.layers.clear();
    weights_.layers.shrink_to_fit();
    if (pred_mapped_host_ && succ_mapped_host_) {
        weights_.predecessor_codebook = {};
        weights_.successor_codebook = {};
    }
}

Tensor CudaDFlash2::upload(CudaContext& ctx, const HostTensor& host, DType dtype, bool compact_q4) {
    const DType target_dt = draft_linear_dtype(host, dtype, compact_q4);
    const std::vector<int64_t> shape(host.desc.shape.begin(), host.desc.shape.begin() + host.desc.ndim);
    auto tensor = arena_.alloc_tensor(shape, target_dt);
    if (target_dt == DType::Q8_A || target_dt == DType::Q4_A) {
        const int64_t rows = host.desc.shape[0];
        const int64_t cols = host.desc.shape[1];
        auto quantized = HostTensor::create(shape, target_dt);
        const auto* src_bf16 = host.data<uint16_t>();
        auto worker = [&](int64_t r0, int64_t r1) {
            std::vector<float> row_f32(static_cast<size_t>(cols));
            if (target_dt == DType::Q4_A) {
                std::vector<BlockQ4_0> tmp(static_cast<size_t>(cols / 32));
                auto* dst = reinterpret_cast<BlockQ4_A*>(quantized.storage.data());
                const int64_t nsa = cols / 256;
                for (int64_t r = r0; r < r1; ++r) {
                    convert_bf16_to_f32(src_bf16 + r * cols, row_f32.data(), cols);
                    quantize_row_q4_0(row_f32.data(), tmp.data(), cols);
                    repack_q4_0_to_q4_a(tmp.data(), dst + r * nsa, cols);
                }
            } else {
                std::vector<BlockQ8_0> tmp(static_cast<size_t>(cols / 32));
                auto* dst = reinterpret_cast<BlockQ8_A*>(quantized.storage.data());
                const int64_t nsa = cols / 256;
                for (int64_t r = r0; r < r1; ++r) {
                    convert_bf16_to_f32(src_bf16 + r * cols, row_f32.data(), cols);
                    quantize_row_q8_0(row_f32.data(), tmp.data(), cols);
                    repack_q8_0_to_q8_a(tmp.data(), dst + r * nsa, cols);
                }
            }
        };
        if (rows < 64) {
            worker(0, rows);
        } else {
            ctx.cpu_workers().run(rows, worker);
        }
        ctx.upload_into(quantized, tensor);
    } else if (target_dt == DType::BF16) {
        ctx.upload_into(host, tensor);
    } else {
        auto f32 = HostTensor::create(shape, DType::F32);
        convert_bf16_to_f32(host.data<uint16_t>(), f32.data<float>(), host.desc.numel());
        ctx.upload_into(f32, tensor);
    }
    return tensor;
}

bool CudaDFlash2::rewind_to(std::span<const int32_t> prefix_tokens, std::span<const CudaPrefixImage> images) {
    release_prefill_observed();
    observed_rows_ = 0;
    skipped_rows_ = 0;
    const int p = static_cast<int>(prefix_tokens.size());
    // Cached target checkpoints can outlive the draft ring. Repeated image
    // placeholder IDs are insufficient to identify the observed features.
    const bool match = p > 0 && p <= frontier_ && p >= ring_start_ &&
        matching_cuda_prefix(prefix_tokens, images, committed_tokens_, prompt_images_) == p;
    prompt_images_.assign(images.begin(), images.end());
    if (p == 0) {
        frontier_ = 0;
        ring_start_ = 0;
        committed_tokens_.clear();
        return true;
    }
    if (match) {
        frontier_ = p;
        committed_tokens_.resize(static_cast<size_t>(p));
        return true;
    }
    frontier_ = p;
    ring_start_ = p;
    committed_tokens_.assign(prefix_tokens.begin(), prefix_tokens.end());
    return false;
}

void CudaDFlash2::note_shortlist_tokens(std::span<const int32_t> tokens) {
    if (!h_shortlist_ || shortlist_len_ <= kDFlash2ShortlistBase) return;
    const int vocab = g().vocab;
    for (const int32_t tok : tokens) {
        if (tok < kDFlash2ShortlistBase || tok >= vocab) continue;
        if (shortlist_in_set_[static_cast<size_t>(tok)]) continue;
        const int slot = kDFlash2ShortlistBase + static_cast<int>(shortlist_dyn_cursor_ % kDFlash2ShortlistDyn);
        ++shortlist_dyn_cursor_;
        const int32_t prev = h_shortlist_[slot];
        if (prev >= 0 && prev < vocab) shortlist_in_set_[static_cast<size_t>(prev)] = 0;
        h_shortlist_[slot] = tok;
        shortlist_in_set_[static_cast<size_t>(tok)] = 1;
        if (shortlist_dirty_lo_ >= shortlist_dirty_hi_) {
            shortlist_dirty_lo_ = slot;
            shortlist_dirty_hi_ = slot + 1;
        } else {
            shortlist_dirty_lo_ = std::min(shortlist_dirty_lo_, slot);
            shortlist_dirty_hi_ = std::max(shortlist_dirty_hi_, slot + 1);
        }
    }
}

void CudaDFlash2::prepare_shortlist_cache(CudaContext& ctx) {
    if (!shortlist_len_ || !h_picks_ || !pred_dev_ || !succ_dev_ || g().head_dim != 128 ||
        g().selector_top_k > 32 || g().selector_rank % 8 != 0) return;
    // This optional allocation follows the mandatory draft weights. It already
    // counts in subsequent live samples; do not reserve it in the load plan.
    const size_t elements = static_cast<size_t>(shortlist_len_) * g().selector_rank;
    const size_t bytes = 2 * elements * sizeof(uint16_t) + static_cast<size_t>(g().vocab) * sizeof(int32_t);
    const auto memory = sample_cuda_memory(ctx);
    if (memory.expert_room(ctx.device_profile().elastic_vram, true, 0).grow_bytes < bytes) return;

    void* storage = nullptr;
    const auto status = cudaMalloc(&storage, bytes);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return; // The existing mapped selector needs no device cache.
    }
    FUSIONRT_CUDA_CHECK(status);
    auto* pred = static_cast<uint16_t*>(storage);
    shortlist_cache_ = {pred, pred + elements, reinterpret_cast<int32_t*>(pred + 2 * elements)};
    cuda_ops::dflash2_refresh_shortlist(shortlist_cache_, d_shortlist_ids_.ptr<int32_t>(),
        0, shortlist_len_, g().selector_rank, pred_dev_, succ_dev_, ctx.stream());
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
}

void CudaDFlash2::flush_shortlist_updates(cudaStream_t stream) {
    if (!h_shortlist_ || shortlist_dirty_lo_ >= shortlist_dirty_hi_) return;
    const int count = shortlist_dirty_hi_ - shortlist_dirty_lo_;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
        d_shortlist_ids_.ptr<int32_t>() + shortlist_dirty_lo_,
        h_shortlist_ + shortlist_dirty_lo_,
        static_cast<size_t>(count) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    if (shortlist_cache_.pred) {
        cuda_ops::dflash2_refresh_shortlist(shortlist_cache_, d_shortlist_ids_.ptr<int32_t>(),
            shortlist_dirty_lo_, count, g().selector_rank, pred_dev_, succ_dev_, stream);
    }
    shortlist_dirty_lo_ = 0;
    shortlist_dirty_hi_ = 0;
}

void CudaDFlash2::skip_prefill(int position, int rows, std::span<const int32_t> tokens) {
    if (position != frontier_ || rows <= 0)
        throw std::logic_error("DFlash 2 skip_prefill is not at the draft frontier");
    release_prefill_observed();
    note_shortlist_tokens(tokens);
    frontier_ += rows;
    ring_start_ = frontier_;
    observed_rows_ = 0;
    skipped_rows_ = 0;
    if (!tokens.empty() && static_cast<int>(tokens.size()) == rows &&
        static_cast<int>(committed_tokens_.size()) == position) {
        committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
    } else {
        committed_tokens_.clear();
    }
}

DraftObservation CudaDFlash2::observe(CudaContext& ctx, int position, int rows) {
    if (position != frontier_ || rows <= 0) throw std::logic_error("DFlash 2 observation is not at the draft frontier");
    release_prefill_observed();
    skipped_rows_ = std::max(0, rows - g().window);
    observed_rows_ = rows;
    observed_position_ = position;
    const int kept_rows = rows - skipped_rows_;
    if (kept_rows <= g().width) {
        return {g().target_layers, observed_.slice_dim0(0, kept_rows), skipped_rows_};
    }
    const size_t row_bytes = static_cast<size_t>(feature_width()) * sizeof(float);
    const size_t need = static_cast<size_t>(kept_rows) * row_bytes;
    const size_t trunk_reserve = std::max<size_t>(
        48ULL << 20, static_cast<size_t>(std::min(rows, 4096)) * 72ULL * 1024ULL);
    auto& arena = ctx.scratch_arena();
    const size_t avail = arena.capacity() > arena.used() ? (arena.capacity() - arena.used()) : 0;
    if (need + trunk_reserve <= avail) {
        prefill_observed_ = cuda_scratch(ctx, {kept_rows, feature_width()});
        prefill_observed_in_scratch_ = true;
        return {g().target_layers, prefill_observed_, skipped_rows_};
    }
    void* ptr = nullptr;
    auto status = cudaMalloc(&ptr, need);
    if (status == cudaSuccess) {
        prefill_observed_ptr_ = ptr;
        prefill_observed_ = Tensor::make_contiguous({kept_rows, feature_width()}, DType::F32, Backend::CUDA);
        prefill_observed_.data = prefill_observed_ptr_;
        return {g().target_layers, prefill_observed_, skipped_rows_};
    }
    if (status != cudaErrorMemoryAllocation) FUSIONRT_CUDA_CHECK(status);
    (void)cudaGetLastError();

    // Out of VRAM for the full observation window: shrink toward what fits
    // (scratch first, then halved cudaMalloc, finally the persistent ring buffer).
    if (avail > trunk_reserve) {
        const int scratch_rows = static_cast<int>((avail - trunk_reserve) / row_bytes);
        if (scratch_rows > g().width) {
            const int shrunk = std::min(kept_rows, scratch_rows);
            skipped_rows_ = rows - shrunk;
            std::clog << "warning: DFlash 2 observe OOM for " << kept_rows
                      << " rows; shrinking to " << shrunk << " scratch rows\n";
            prefill_observed_ = cuda_scratch(ctx, {shrunk, feature_width()});
            prefill_observed_in_scratch_ = true;
            return {g().target_layers, prefill_observed_, skipped_rows_};
        }
    }
    for (int shrunk = kept_rows / 2; shrunk > g().width; shrunk /= 2) {
        status = cudaMalloc(&ptr, static_cast<size_t>(shrunk) * row_bytes);
        if (status == cudaSuccess) {
            skipped_rows_ = rows - shrunk;
            std::clog << "warning: DFlash 2 observe OOM for " << kept_rows
                      << " rows; shrinking to " << shrunk << " device rows\n";
            prefill_observed_ptr_ = ptr;
            prefill_observed_ = Tensor::make_contiguous({shrunk, feature_width()}, DType::F32, Backend::CUDA);
            prefill_observed_.data = prefill_observed_ptr_;
            return {g().target_layers, prefill_observed_, skipped_rows_};
        }
        if (status != cudaErrorMemoryAllocation) FUSIONRT_CUDA_CHECK(status);
        (void)cudaGetLastError();
    }
    const int fallback_rows = std::min(rows, g().width);
    skipped_rows_ = rows - fallback_rows;
    std::clog << "warning: DFlash 2 observe OOM for " << kept_rows
              << " rows; falling back to " << fallback_rows << " persistent ring rows\n";
    return {g().target_layers, observed_.slice_dim0(0, fallback_rows), skipped_rows_};
}

void CudaDFlash2::commit(CudaContext& ctx, int position, int rows, std::span<const int32_t> tokens) {
    if (position != frontier_ || position != observed_position_ || rows <= skipped_rows_ || rows > observed_rows_)
        throw std::logic_error("DFlash 2 commit is outside the observed target prefix");
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const int first = position + skipped_rows_;
    const int count = rows - skipped_rows_;
    const int hidden = g().hidden;
    const int kv = kv_width();
    auto cond = cuda_scratch(ctx, {count, hidden});
    auto norm = cuda_scratch(ctx, {count, hidden});
    auto key = cuda_scratch(ctx, {count, kv});
    auto value = cuda_scratch(ctx, {count, kv});
    const float* obs_ptr = (prefill_observed_ptr_ || prefill_observed_in_scratch_)
        ? prefill_observed_.ptr<float>() : observed_.ptr<float>();
    dispatch_linear(ctx, obs_ptr, context_projection_, cond.ptr<float>(), count, hidden, feature_width(), true);
    cuda_ops::rmsnorm_f32(cond.ptr<float>(), context_norm_.ptr<float>(), norm.ptr<float>(), count, hidden, g().rms_eps, ctx.stream());
    for (const auto& layer : layers_) {
        const SharedLinearTarget kv_targets[] = {
            {&layer.k, key.ptr<float>()},
            {&layer.v, value.ptr<float>()},
        };
        if (count > 8 || !dispatch_shared_q8_1_linears(ctx, norm.ptr<float>(), count, hidden, kv_targets, true, true)) {
            dispatch_linear(ctx, norm.ptr<float>(), layer.k, key.ptr<float>(), count, kv, hidden, true);
            dispatch_linear(ctx, norm.ptr<float>(), layer.v, value.ptr<float>(), count, kv, hidden, true);
        }
        cuda_ops::dflash2_ring_qk_append_f32(
            nullptr, key.ptr<float>(), value.ptr<float>(),
            nullptr, layer.k_norm.ptr<float>(),
            layer.key_ring.ptr(), layer.value_ring.ptr(),
            count, g().query_heads, g().kv_heads, g().head_dim, ring_cap_,
            nullptr, first, g().rope_theta, g().rms_eps, ctx.stream());
    }
    if (prefill_observed_ptr_) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        release_prefill_observed();
    } else if (prefill_observed_in_scratch_) {
        release_prefill_observed();
    }
    frontier_ += rows;
    ring_start_ = advance_dflash2_ring_start(ring_start_, position, skipped_rows_, frontier_, g().window);
    note_shortlist_tokens(tokens);
    if (!tokens.empty() && static_cast<int>(tokens.size()) == rows &&
        static_cast<int>(committed_tokens_.size()) == position) {
        committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
    } else {
        committed_tokens_.clear();
    }
    observed_rows_ = 0;
    skipped_rows_ = 0;
}

void CudaDFlash2::prepare_proposal_conv(CudaContext& ctx, const DraftProjection& p, Tensor& x, Tensor& normalized,
                                       Tensor& conv, Tensor& delta) const {
    const int hidden = g().hidden;
    const int rows = g().width;
    cuda_ops::rmsnorm_f32(x.ptr<float>(), p.norm.ptr<float>(), normalized.ptr<float>(), rows, hidden, g().rms_eps, ctx.stream());
    dispatch_linear(ctx, normalized.ptr<float>(), p.conv_projection, delta.ptr<float>(), rows, conv_width(), hidden, true);
    cuda_ops::dynamic_grouped_conv_f32(normalized.ptr<float>(), delta.ptr<float>(), p.conv_kernel.ptr<float>(), nullptr,
        conv.ptr<float>(), rows, hidden, g().convolution_group, g().convolution_taps, conv_width(), ctx.stream());
}

void CudaDFlash2::finish_proposal_conv(CudaContext& ctx, const DraftProjection& p, const Tensor& source,
                                      const Tensor& delta, Tensor& residual) const {
    cuda_ops::dynamic_grouped_conv_f32(source.ptr<float>(), delta.ptr<float>() + conv_width() / 2,
        p.conv_kernel.ptr<float>() + static_cast<size_t>(g().convolution_taps) * g().hidden,
        residual.ptr<float>(), residual.ptr<float>(), g().width, g().hidden, g().convolution_group,
        g().convolution_taps, conv_width(), ctx.stream());
}

void CudaDFlash2::emit_propose_body(CudaContext& ctx, int limit, bool embed_anchor_on_gpu,
                                    bool gpu_select, bool stochastic_gpu, bool use_shortlist, Tensor& logits,
                                    const uint8_t* presence_mask, float repeat_penalty) const {
    const auto stream = ctx.stream();
    const int rows = g().width, hidden = g().hidden, kv = kv_width();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(g().head_dim));
    Tensor x = d_x_, normalized = d_norm_, conv = d_conv_, delta = d_delta_;
    Tensor q = d_q_, k = d_k_, v = d_v_, out = d_out_, gate = d_gate_, up = d_up_;

    cuda_ops::PdlScope pdl(true, /*first_plain=*/true);
    if (embed_anchor_on_gpu) {
        cuda_ops::embed_lookup_f32(target_.embeddings().ptr(), target_.embeddings().dtype,
            d_meta_.ptr<int32_t>(), x.ptr<float>(), 1, hidden, g().vocab, stream);
    }
    cuda_ops::dflash2_fill_mask_rows_f32(mask_embed_.ptr<float>(), x.ptr<float>(), rows, hidden, stream);

    for (const auto& layer : layers_) {
        prepare_proposal_conv(ctx, layer.attention, x, normalized, conv, delta);
        const SharedLinearTarget qkv_targets[] = {
            {&layer.q, q.ptr<float>()},
            {&layer.k, k.ptr<float>()},
            {&layer.v, v.ptr<float>()},
        };
        if (!dispatch_shared_q8_1_linears(ctx, conv.ptr<float>(), rows, hidden, qkv_targets, true, true)) {
            dispatch_linear(ctx, conv.ptr<float>(), layer.q, q.ptr<float>(), rows, hidden, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.k, k.ptr<float>(), rows, kv, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.v, v.ptr<float>(), rows, kv, hidden, true);
        }
        cuda_ops::dflash2_ring_qk_append_f32(
            q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
            layer.q_norm.ptr<float>(), layer.k_norm.ptr<float>(),
            layer.key_ring.ptr(), layer.value_ring.ptr(),
            rows, g().query_heads, g().kv_heads, g().head_dim, ring_cap_,
            d_meta_.ptr<int32_t>() + 1, 0, g().rope_theta, g().rms_eps, stream);
        cuda_ops::dflash2_ring_attn_splitk_f32(
            q.ptr<float>(), layer.key_ring.ptr(), layer.value_ring.ptr(),
            conv.ptr<float>(), d_attn_part_.ptr<float>(),
            rows, g().query_heads, g().kv_heads, g().head_dim,
            ring_cap_, g().window, g().causal, attn_scale, d_meta_.ptr<int32_t>(), stream);
        dispatch_linear(ctx, conv.ptr<float>(), layer.attention.out, out.ptr<float>(), rows, hidden, hidden, true);
        finish_proposal_conv(ctx, layer.attention, out, delta, x);

        prepare_proposal_conv(ctx, layer.mlp, x, normalized, conv, delta);
        const SharedLinearTarget gate_up_targets[] = {
            {&layer.gate, gate.ptr<float>()},
            {&layer.up, up.ptr<float>()},
        };
        if (!dispatch_shared_q8_1_linears(ctx, conv.ptr<float>(), rows, hidden, gate_up_targets, true, true)) {
            dispatch_linear(ctx, conv.ptr<float>(), layer.gate, gate.ptr<float>(), rows, g().intermediate, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.up, up.ptr<float>(), rows, g().intermediate, hidden, true);
        }
        cuda_ops::swiglu_f32(gate.ptr<float>(), up.ptr<float>(), gate.ptr<float>(),
                             static_cast<int64_t>(rows) * g().intermediate, stream);
        dispatch_linear(ctx, gate.ptr<float>(), layer.mlp.out, out.ptr<float>(), rows, hidden, g().intermediate, true);
        finish_proposal_conv(ctx, layer.mlp, out, delta, x);
    }

    cuda_ops::rmsnorm_f32(x.ptr<float>() + hidden, output_norm_.ptr<float>(), normalized.ptr<float>(),
                         limit, hidden, g().rms_eps, stream);
    dispatch_linear(ctx, normalized.ptr<float>(), selector_projection_, d_projected_.ptr<float>(),
                    limit, g().selector_rank, hidden, true);
    if (use_shortlist) {
        auto head_rewind = ctx.scratch_arena().scoped_rewind();
        void* norm_q8 = ctx.scratch_arena().alloc(static_cast<size_t>(limit) * row_nbytes(DType::Q8_1, hidden));
        cuda_ops::quantize_x_q8_1(normalized.ptr<float>(), nullptr, nullptr, nullptr, norm_q8, limit, hidden, 0.0f, stream);
        if (!cuda_ops::gemv_batched_q8_1_indexed(norm_q8, target_.lm_head().ptr(), target_.lm_head().dtype,
                                                 d_shortlist_ids_.ptr<int32_t>(), logits.ptr<float>(),
                                                 limit, shortlist_len_, hidden, stream)) {
            throw std::logic_error("gemv_batched_q8_1_indexed declined shortlisted draft LM head");
        }
        cuda_ops::dflash2_topk_batch_f32(
            logits.ptr<float>(), limit, shortlist_len_, g().selector_top_k,
            d_top_vals_.ptr<float>(), d_top_ids_.ptr<int32_t>(),
            d_topk_part_vals_.ptr<float>(), d_topk_part_ids_.ptr<int32_t>(),
            stream, d_shortlist_ids_.ptr<int32_t>());
    } else {
        dispatch_linear(ctx, normalized.ptr<float>(), target_.lm_head(), logits.ptr<float>(), limit, g().vocab, hidden, true);
        cuda_ops::dflash2_topk_batch_f32(
            logits.ptr<float>(), limit, g().vocab, g().selector_top_k,
            d_top_vals_.ptr<float>(), d_top_ids_.ptr<int32_t>(),
            d_topk_part_vals_.ptr<float>(), d_topk_part_ids_.ptr<int32_t>(), stream);
    }
    if (gpu_select) {
        const bool use_repeat = stochastic_gpu && repeat_penalty > 1.0f && d_repeat_.data != nullptr;
        cuda_ops::dflash2_candidate_path_scores_f32(
            d_top_ids_.ptr<int32_t>(), d_top_vals_.ptr<float>(), d_projected_.ptr<float>(),
            pred_dev_, succ_dev_, d_meta_.ptr<int32_t>(), limit, g().selector_top_k, g().selector_rank,
            d_picks_.ptr<cuda_ops::DFlash2Pick>(),
            stochastic_gpu ? d_probs_.ptr<float>() : nullptr,
            stochastic_gpu ? d_scores_.ptr<float>() : nullptr,
            stream, use_shortlist ? shortlist_cache_ : cuda_ops::DFlash2ShortlistCache{},
            stochastic_gpu ? presence_mask : nullptr,
            use_repeat ? d_repeat_.ptr<int32_t>() : nullptr,
            use_repeat ? cuda_ops::kTopKMaxRepeatWindow : 0,
            use_repeat ? repeat_penalty : 1.0f);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            h_picks_, d_picks_.ptr(), static_cast<size_t>(limit) * sizeof(cuda_ops::DFlash2Pick),
            cudaMemcpyDeviceToHost, stream));
        if (stochastic_gpu) {
            const size_t n_cand = static_cast<size_t>(limit) * static_cast<size_t>(g().selector_top_k);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_probs_, d_probs_.ptr(), n_cand * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
            if (h_scores_) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_scores_, d_scores_.ptr(), n_cand * sizeof(float),
                                                    cudaMemcpyDeviceToHost, stream));
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_top_ids_, d_top_ids_.ptr(), n_cand * sizeof(int32_t),
                                                cudaMemcpyDeviceToHost, stream));
        }
    }
}

std::vector<DraftToken> CudaDFlash2::propose(CudaContext& ctx, int32_t anchor, int position, int limit,
                                           float temperature, std::mt19937_64& rng, const DraftCommit* pending,
                                           int top_k, float top_p, float min_p, float presence_penalty,
                                           const uint8_t* presence_mask,
                                           float repeat_penalty, std::span<const int32_t> repeat_history,
                                           DraftPhaseProfile* phases) {
    if (position != frontier_ || limit < 1 || limit >= g().width || anchor < 0 || anchor >= g().vocab)
        throw std::invalid_argument("Invalid DFlash 2 proposal frontier, width, or anchor");
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int hidden = g().hidden;

    // Cache the constant mask_id embedding row on GPU once.
    if (!mask_cached_) {
        const int32_t mask_id = g().mask_id;
        if (!target_.upload_token_rows(ctx, std::span<const int32_t>(&mask_id, 1), mask_embed_.ptr<float>(), 1.0f)) {
            auto dev_mask = cuda_scratch(ctx, {1}, DType::I32);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_mask.ptr(), &mask_id, sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream));
            cuda_ops::embed_lookup_f32(target_.embeddings().ptr(), target_.embeddings().dtype,
                dev_mask.ptr<int32_t>(), mask_embed_.ptr<float>(), 1, hidden, g().vocab, stream);
        }
        mask_cached_ = true;
    }

    const bool fast_ring_ok = (g().head_dim == 128 && g().selector_top_k <= 32);
    const bool stochastic_gpu = temperature > 0.0f;
    const bool gpu_select = fast_ring_ok && pred_dev_ && succ_dev_ && h_picks_ && (!stochastic_gpu || (h_probs_ && h_top_ids_));
    const bool use_shortlist = fast_ring_ok && (shortlist_len_ > 0) && d_shortlist_ids_.data;

    if (fast_ring_ok) {
        if (use_shortlist) {
            note_shortlist_tokens(std::span<const int32_t>(&anchor, 1));
            flush_shortlist_updates(stream);
        }
        const float eff_temp = stochastic_gpu ? temperature : 0.0f;
        const float eff_presence = (stochastic_gpu && presence_mask) ? presence_penalty : 0.0f;
        const float eff_min_p = stochastic_gpu ? min_p : 0.0f;
        const uint8_t* eff_mask = (eff_presence != 0.0f) ? presence_mask : nullptr;
        const uint64_t round_seed = stochastic_gpu ? rng() : 0ULL;
        int32_t temp_bits = 0, top_p_bits = 0, pres_bits = 0, min_p_bits = 0;
        std::memcpy(&temp_bits, &eff_temp, sizeof(int32_t));
        std::memcpy(&top_p_bits, &top_p, sizeof(int32_t));
        std::memcpy(&pres_bits, &eff_presence, sizeof(int32_t));
        std::memcpy(&min_p_bits, &eff_min_p, sizeof(int32_t));
        const int32_t meta_vals[10] = {
            anchor, position, ring_start_, temp_bits, top_p_bits, top_k,
            static_cast<int32_t>(static_cast<uint32_t>(round_seed & 0xffffffffULL)),
            static_cast<int32_t>(static_cast<uint32_t>(round_seed >> 32)),
            pres_bits, min_p_bits
        };
        if (h_meta_) {
            std::memcpy(h_meta_, meta_vals, sizeof(meta_vals));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_meta_.ptr(), h_meta_, sizeof(meta_vals),
                                                cudaMemcpyHostToDevice, stream));
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_meta_.ptr(), meta_vals, sizeof(meta_vals),
                                                cudaMemcpyHostToDevice, stream));
        }
        using Clock = DraftPhaseProfile::Clock;
        const auto anchor_start = phases ? Clock::now() : Clock::time_point{};
        const bool uploaded_anchor = target_.upload_token_rows(
            ctx, std::span<const int32_t>(&anchor, 1), d_x_.ptr<float>(), 1.0f);
        if (phases && uploaded_anchor) {
            ++phases->anchors;
            phases->anchor_host_ms += DraftPhaseProfile::ms(anchor_start, Clock::now());
        }
        const bool embed_anchor_on_gpu = !uploaded_anchor;

        // The graph and its scratch addresses do not depend on the target's
        // remaining output budget or adaptive verification bucket.
        const float eff_repeat = (stochastic_gpu && repeat_penalty > 1.0f) ? repeat_penalty : 1.0f;
        if (eff_repeat > 1.0f && d_repeat_.data && h_repeat_) {
            const size_t n_copy = std::min(repeat_history.size(), static_cast<size_t>(cuda_ops::kTopKMaxRepeatWindow));
            if (n_copy > 0) {
                std::memcpy(h_repeat_, repeat_history.data() + (repeat_history.size() - n_copy),
                            n_copy * sizeof(int32_t));
            }
            for (size_t i = n_copy; i < static_cast<size_t>(cuda_ops::kTopKMaxRepeatWindow); ++i) {
                h_repeat_[i] = -1;
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_repeat_.ptr(), h_repeat_, d_repeat_.nbytes(),
                                                cudaMemcpyHostToDevice, stream));
        }
        const int capacity = proposal_capacity();
        auto logits = cuda_scratch(ctx, {capacity, use_shortlist ? shortlist_len_ : g().vocab});
        if (gpu_select && !graph_failed_) {
            const bool key_match = propose_graph_.valid() &&
                graph_logits_ == logits.ptr() &&
                graph_embed_on_gpu_ == embed_anchor_on_gpu &&
                graph_shortlist_ == use_shortlist &&
                graph_stochastic_ == stochastic_gpu &&
                graph_presence_mask_ == eff_mask &&
                graph_repeat_penalty_ == eff_repeat;
            if (!key_match) {
                propose_graph_.reset();
                try {
                    propose_graph_.capture(stream, [&]() {
                        emit_propose_body(ctx, capacity, embed_anchor_on_gpu, true, stochastic_gpu, use_shortlist, logits, eff_mask, eff_repeat);
                    });
                    graph_logits_ = logits.ptr();
                    graph_embed_on_gpu_ = embed_anchor_on_gpu;
                    graph_shortlist_ = use_shortlist;
                    graph_stochastic_ = stochastic_gpu;
                    graph_presence_mask_ = eff_mask;
                    graph_repeat_penalty_ = eff_repeat;
                } catch (const std::exception& e) {
                    propose_graph_.reset();
                    graph_failed_ = true;
                    std::clog << "DFlash2: CUDA Graph capture failed, falling back to eager: "
                              << e.what() << '\n';
                }
            }
        }
        if (gpu_select && propose_graph_.valid()) {
            run_draft_graph(ctx, propose_graph_, observed_, observed_rows_ == 0 ? pending : nullptr, phases);
        } else {
            emit_propose_body(ctx, capacity, embed_anchor_on_gpu, gpu_select, stochastic_gpu, use_shortlist, logits, eff_mask, eff_repeat);
            if (gpu_select) FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (gpu_select) {
            std::vector<DraftToken> result;
            result.reserve(static_cast<size_t>(limit));
            const int sk = g().selector_top_k;
            for (int i = 0; i < limit; ++i) {
                const auto [id, confidence] = h_picks_[i];
                if (id < 0 || id >= g().vocab)
                    throw std::runtime_error("DFlash 2 GPU path produced an invalid candidate ID");
                if (!stochastic_gpu) {
                    result.push_back({id, {{1.0, id}}, confidence, {}, {}});
                } else {
                    Sampler::Distribution dist;
                    dist.reserve(static_cast<size_t>(sk));
                    const float* rp = h_probs_ + static_cast<size_t>(i) * static_cast<size_t>(sk);
                    const int32_t* ri = h_top_ids_ + static_cast<size_t>(i) * static_cast<size_t>(sk);
                    for (int k = 0; k < sk; ++k) {
                        if (ri[k] >= 0 && rp[k] > 0.0f) dist.emplace_back(static_cast<double>(rp[k]), ri[k]);
                    }
                    std::sort(dist.begin(), dist.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                    DraftToken tok{id, std::move(dist), confidence, {}, {}, true};
                    if (h_scores_) {
                        const float* rs = h_scores_ + static_cast<size_t>(i) * static_cast<size_t>(sk);
                        tok.topk_vals.assign(rs, rs + sk);
                        tok.topk_ids.assign(ri, ri + sk);
                    }
                    result.push_back(std::move(tok));
                }
            }
            return result;
        }
        const auto ids_view = d_top_ids_.slice_dim0(0, limit);
        const auto vals_view = d_top_vals_.slice_dim0(0, limit);
        const auto proj_view = d_projected_.slice_dim0(0, limit);
        const auto host_ids = ctx.download(ids_view);
        const auto host_values = ctx.download(vals_view);
        const auto host_projected = ctx.download(proj_view);
        return select_dflash2_path(weights_, {{host_ids.data<int32_t>(), static_cast<size_t>(ids_view.numel())},
            {host_values.data<float>(), static_cast<size_t>(vals_view.numel())},
            {host_projected.data<float>(), static_cast<size_t>(proj_view.numel())}}, anchor, temperature, rng);
    }

    // Fallback for non-128 head_dim or selector_top_k > 32.
    const int rows = g().width, kv = kv_width();
    const int visible = visible_window_tokens();
    const int first = position - visible;
    std::vector<int32_t> ids(rows, g().mask_id);
    ids[0] = anchor;
    auto x = cuda_scratch(ctx, {rows, hidden});
    if (!target_.upload_token_rows(ctx, ids, x.ptr<float>(), 1.0f)) {
        auto device_ids = cuda_scratch(ctx, {rows}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device_ids.ptr(), ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        cuda_ops::embed_lookup_f32(target_.embeddings().ptr(), target_.embeddings().dtype,
            device_ids.ptr<int32_t>(), x.ptr<float>(), rows, hidden, g().vocab, stream);
    }
    auto normalized = cuda_scratch(ctx, {rows, hidden});
    auto conv = cuda_scratch(ctx, {rows, hidden});
    auto delta = cuda_scratch(ctx, {rows, conv_width()});
    auto q = cuda_scratch(ctx, {rows, hidden});
    auto k = cuda_scratch(ctx, {rows, kv});
    auto v = cuda_scratch(ctx, {rows, kv});
    auto keys = cuda_scratch(ctx, {visible + rows, kv}, DType::BF16);
    auto values = cuda_scratch(ctx, {visible + rows, kv}, DType::BF16);
    auto out = cuda_scratch(ctx, {rows, hidden});
    auto gate = cuda_scratch(ctx, {rows, g().intermediate});
    auto up = cuda_scratch(ctx, {rows, g().intermediate});
    const auto copy_ring = [&](const Tensor& ring, Tensor& dst) {
        for (int done = 0; done < visible;) {
            const int src = (first + done) % ring_cap_;
            const int n = std::min(ring_cap_ - src, visible - done);
            const size_t row_bytes = static_cast<size_t>(kv) * sizeof(uint16_t);
            const auto* from = ring.ptr<uint8_t>() + static_cast<size_t>(src) * row_bytes;
            auto* to = dst.ptr<uint8_t>() + static_cast<size_t>(done) * row_bytes;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(to, from, static_cast<size_t>(n) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            done += n;
        }
    };
    for (const auto& layer : layers_) {
        prepare_proposal_conv(ctx, layer.attention, x, normalized, conv, delta);
        const SharedLinearTarget qkv_targets[] = {{&layer.q, q.ptr<float>()}, {&layer.k, k.ptr<float>()}, {&layer.v, v.ptr<float>()}};
        if (!dispatch_shared_q8_1_linears(ctx, conv.ptr<float>(), rows, hidden, qkv_targets, true, true)) {
            dispatch_linear(ctx, conv.ptr<float>(), layer.q, q.ptr<float>(), rows, hidden, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.k, k.ptr<float>(), rows, kv, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.v, v.ptr<float>(), rows, kv, hidden, true);
        }
        copy_ring(layer.key_ring, keys);
        copy_ring(layer.value_ring, values);
        cuda_ops::CudaMultimodalRope rope{};
        rope.offset = position - visible;
        cuda_ops::batched_qk_norm_rope_kv_append_f32(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
            layer.q_norm.ptr<float>(), layer.k_norm.ptr<float>(), keys.ptr(), values.ptr(), rows,
            g().query_heads, g().kv_heads, g().head_dim, g().head_dim, visible, static_cast<int>(keys.shape[0]),
            g().rope_theta, g().rms_eps, true, stream, 0, 0, 0, nullptr, DType::BF16, {}, false, nullptr, rope);
        cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), keys.ptr(), values.ptr(), conv.ptr<float>(), rows,
            g().query_heads, g().kv_heads, g().head_dim, visible, visible + rows,
            1.0f / std::sqrt(static_cast<float>(g().head_dim)), stream, 0, DType::BF16, {}, g().window, g().causal);
        dispatch_linear(ctx, conv.ptr<float>(), layer.attention.out, out.ptr<float>(), rows, hidden, hidden, true);
        finish_proposal_conv(ctx, layer.attention, out, delta, x);

        prepare_proposal_conv(ctx, layer.mlp, x, normalized, conv, delta);
        const SharedLinearTarget gate_up_targets[] = {{&layer.gate, gate.ptr<float>()}, {&layer.up, up.ptr<float>()}};
        if (!dispatch_shared_q8_1_linears(ctx, conv.ptr<float>(), rows, hidden, gate_up_targets, true, true)) {
            dispatch_linear(ctx, conv.ptr<float>(), layer.gate, gate.ptr<float>(), rows, g().intermediate, hidden, true);
            dispatch_linear(ctx, conv.ptr<float>(), layer.up, up.ptr<float>(), rows, g().intermediate, hidden, true);
        }
        cuda_ops::swiglu_f32(gate.ptr<float>(), up.ptr<float>(), gate.ptr<float>(), static_cast<int64_t>(rows) * g().intermediate, stream);
        dispatch_linear(ctx, gate.ptr<float>(), layer.mlp.out, out.ptr<float>(), rows, hidden, g().intermediate, true);
        finish_proposal_conv(ctx, layer.mlp, out, delta, x);
    }
    auto logits = cuda_scratch(ctx, {limit, g().vocab});
    auto projected = cuda_scratch(ctx, {limit, g().selector_rank});
    auto top_ids = cuda_scratch(ctx, {limit, g().selector_top_k}, DType::I32);
    auto top_values = cuda_scratch(ctx, {limit, g().selector_top_k});
    void* top_scratch = ctx.scratch_arena().alloc(cuda_ops::kTopKScratchBytes);
    cuda_ops::rmsnorm_f32(x.ptr<float>() + hidden, output_norm_.ptr<float>(), normalized.ptr<float>(), limit, hidden, g().rms_eps, stream);
    dispatch_linear(ctx, normalized.ptr<float>(), target_.lm_head(), logits.ptr<float>(), limit, g().vocab, hidden, true);
    dispatch_linear(ctx, normalized.ptr<float>(), selector_projection_, projected.ptr<float>(), limit, g().selector_rank, hidden, true);
    for (int row = 0; row < limit; ++row) {
        const size_t offset = static_cast<size_t>(row) * g().selector_top_k;
        cuda_ops::topk_f32(logits.ptr<float>() + static_cast<size_t>(row) * g().vocab, g().vocab,
            g().selector_top_k, top_values.ptr<float>() + offset, top_ids.ptr<int32_t>() + offset, stream, top_scratch);
    }
    const auto host_ids = ctx.download(top_ids);
    const auto host_values = ctx.download(top_values);
    const auto host_projected = ctx.download(projected);
    return select_dflash2_path(weights_, {{host_ids.data<int32_t>(), static_cast<size_t>(top_ids.numel())},
        {host_values.data<float>(), static_cast<size_t>(top_values.numel())},
        {host_projected.data<float>(), static_cast<size_t>(projected.numel())}}, anchor, temperature, rng);
}

}  // namespace

size_t dflash2_attachment_bytes(const std::string& checkpoint) {
    if (checkpoint.empty()) return 0;
    return device_storage_bytes(DFlash2Weights::load(std::u8string(checkpoint.begin(), checkpoint.end())));
}

std::unique_ptr<DraftProvider> create_dflash2_provider(CudaContext& ctx, DFlash2Weights weights,
                                                       const CudaModelWeights& target) {
    auto draft = std::make_unique<CudaDFlash2>(ctx, std::move(weights), target);
    draft->prepare_shortlist_cache(ctx);
    return draft;
}

}  // namespace fusionrt
