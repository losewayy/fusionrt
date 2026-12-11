#include "cuda_dflash2.h"
#include "cuda_dispatch.h"
#include "cuda_weights.h"
#include "dflash2_selector.h"
#include "model_loader.h"
#include "../cuda/sequence/dynamic_grouped_conv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace fusionrt {
namespace {

struct DraftProjection {
    Tensor norm, out, conv_projection, conv_kernel;
};

struct DraftLayer {
    DraftProjection attention, mlp;
    Tensor q, k, v, q_norm, k_norm, gate, up;
    Tensor key_ring, value_ring;
};

template<class F>
void projection_tensors(const DFlash2Projection& p, F visit) {
    visit(p.norm, DType::F32, false);
    visit(p.out, DType::BF16, true);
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

size_t device_storage_bytes(const DFlash2Weights& weights) {
    const auto& g = weights.geometry;
    const auto reserve = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const auto ring_shape = std::vector<int64_t>{g.window, static_cast<int64_t>(g.kv_heads) * g.head_dim};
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
        projection_tensors(layer.attention, count);
        projection_tensors(layer.mlp, count);
        count(layer.q, DType::BF16, true);
        count(layer.k, DType::BF16, false);
        count(layer.v, DType::BF16, false);
        count(layer.gate, DType::BF16, true);
        count(layer.up, DType::BF16, true);
        count(layer.q_norm, DType::F32);
        count(layer.k_norm, DType::F32);
        bytes += 2 * reserve(Tensor::from_shape(ring_shape, DType::BF16, Backend::CUDA).nbytes());
    }
    return bytes;
}

class CudaDFlash2 final : public DraftProvider {
public:
    CudaDFlash2(CudaContext& ctx, DFlash2Weights weights, const CudaModelWeights& target);
    ~CudaDFlash2() override { release_prefill_observed(); }

    int proposal_capacity() const override { return g().width - 1; }
    int window_size() const override { return g().window; }
    bool rewind_to(std::span<const int32_t> prefix_tokens) override;
    void skip_prefill(int position, int rows, std::span<const int32_t> tokens = {}) override;
    DraftObservation observe(CudaContext&, int position, int rows) override;
    void commit(CudaContext&, int position, int rows, std::span<const int32_t> tokens = {}) override;
    std::vector<DraftToken> propose(CudaContext&, int32_t anchor, int position,
                                  int limit, float temperature, std::mt19937_64&) override;

private:
    void release_prefill_observed() noexcept {
        if (prefill_observed_ptr_) {
            (void)cudaFree(prefill_observed_ptr_);
            prefill_observed_ptr_ = nullptr;
            prefill_observed_ = {};
        }
    }
    const DFlash2Geometry& g() const { return weights_.geometry; }
    int kv_width() const { return g().kv_heads * g().head_dim; }
    int feature_width() const { return static_cast<int>(g().target_layers.size()) * g().hidden; }
    int conv_width() const { return 2 * g().convolution_taps * (g().hidden / g().convolution_group); }
    Tensor upload(CudaContext&, const HostTensor&, DType, bool compact_q4 = false);
    void append_kv(CudaContext&, const DraftLayer&, float* q, float* k, const float* v,
                   const Tensor& key, const Tensor& value, int rows, int cache_pos, int rope_pos) const;
    void prepare_proposal_conv(CudaContext&, const DraftProjection&, Tensor& x, Tensor& normalized,
                               Tensor& conv, Tensor& delta) const;
    void finish_proposal_conv(CudaContext&, const DraftProjection&, const Tensor& source,
                              const Tensor& delta, Tensor& residual) const;

    DFlash2Weights weights_;
    const CudaModelWeights& target_;
    CudaArena arena_;
    Tensor context_projection_, context_norm_, output_norm_, selector_projection_, observed_;
    Tensor prefill_observed_;
    void* prefill_observed_ptr_ = nullptr;
    std::vector<DraftLayer> layers_;
    int frontier_ = 0;
    int ring_start_ = 0;
    int observed_position_ = 0;
    int observed_rows_ = 0;
    int skipped_rows_ = 0;
    std::vector<int32_t> committed_tokens_;
};

CudaDFlash2::CudaDFlash2(CudaContext& ctx, DFlash2Weights weights, const CudaModelWeights& target)
    : weights_(std::move(weights)), target_(target) {
    const auto& config = target_.config();
    if (g().hidden != config.dense.hidden_size || g().vocab != config.vocab_size ||
        g().width > 8 || g().selector_top_k > cuda_ops::kTopKMax || g().window > 65535 ||
        *std::max_element(g().target_layers.begin(), g().target_layers.end()) >= config.num_layers - 1)
        throw std::invalid_argument("DFlash 2 checkpoint geometry is incompatible with the target");

    const std::vector<int64_t> ring_shape{g().window, kv_width()};
    const std::vector<int64_t> feature_shape{g().width, feature_width()};
    arena_.init(device_storage_bytes(weights_));
    observed_ = arena_.alloc_tensor(feature_shape, DType::F32);
    context_projection_ = upload(ctx, weights_.context_projection, DType::BF16);
    context_norm_ = upload(ctx, weights_.context_norm, DType::F32);
    output_norm_ = upload(ctx, weights_.output_norm, DType::F32);
    selector_projection_ = upload(ctx, weights_.selector_projection, DType::BF16);
    const auto projection = [&](const DFlash2Projection& p) {
        return DraftProjection{upload(ctx, p.norm, DType::F32), upload(ctx, p.out, DType::BF16, true),
            upload(ctx, p.conv_projection, DType::BF16, false), upload(ctx, p.conv_kernel, DType::F32)};
    };
    layers_.reserve(weights_.layers.size());
    for (const auto& layer : weights_.layers) {
        layers_.push_back({projection(layer.attention), projection(layer.mlp), upload(ctx, layer.q, DType::BF16, true),
            upload(ctx, layer.k, DType::BF16, false), upload(ctx, layer.v, DType::BF16, false), upload(ctx, layer.q_norm, DType::F32),
            upload(ctx, layer.k_norm, DType::F32), upload(ctx, layer.gate, DType::BF16, true), upload(ctx, layer.up, DType::BF16, true),
            arena_.alloc_tensor(ring_shape, DType::BF16), arena_.alloc_tensor(ring_shape, DType::BF16)});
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
        const int n_threads = std::max(1, std::min<int>(static_cast<int>(rows),
            static_cast<int>(std::min<unsigned>(16u, std::max(1u, std::thread::hardware_concurrency())))));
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
        if (n_threads <= 1 || rows < 64) {
            worker(0, rows);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) {
                const int64_t r0 = rows * t / n_threads;
                const int64_t r1 = rows * (t + 1) / n_threads;
                threads.emplace_back(worker, r0, r1);
            }
            for (auto& th : threads) th.join();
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

bool CudaDFlash2::rewind_to(std::span<const int32_t> prefix_tokens) {
    release_prefill_observed();
    observed_rows_ = 0;
    skipped_rows_ = 0;
    const int p = static_cast<int>(prefix_tokens.size());
    if (p == 0) {
        frontier_ = 0;
        ring_start_ = 0;
        committed_tokens_.clear();
        return true;
    }
    const bool token_match = static_cast<int>(committed_tokens_.size()) >= p &&
        std::equal(prefix_tokens.begin(), prefix_tokens.end(), committed_tokens_.begin());
    if (token_match && p <= frontier_ && p >= ring_start_) {
        frontier_ = p;
        committed_tokens_.resize(static_cast<size_t>(p));
        return true;
    }
    // Soft-reanchor at the target prefix without invalidating target KV cache:
    // new suffix + generated tokens will refill the 2048-token sliding window.
    frontier_ = p;
    ring_start_ = p;
    committed_tokens_.assign(prefix_tokens.begin(), prefix_tokens.end());
    return false;
}

void CudaDFlash2::skip_prefill(int position, int rows, std::span<const int32_t> tokens) {
    if (position != frontier_ || rows <= 0)
        throw std::logic_error("DFlash 2 skip_prefill is not at the draft frontier");
    release_prefill_observed();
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

DraftObservation CudaDFlash2::observe(CudaContext&, int position, int rows) {
    if (position != frontier_ || rows <= 0) throw std::logic_error("DFlash 2 observation is not at the draft frontier");
    release_prefill_observed();
    skipped_rows_ = std::max(0, rows - g().window);
    observed_rows_ = rows;
    observed_position_ = position;
    const int kept_rows = rows - skipped_rows_;
    if (kept_rows <= g().width) {
        return {g().target_layers, observed_.slice_dim0(0, kept_rows), skipped_rows_};
    }
    prefill_observed_ = Tensor::make_contiguous({kept_rows, feature_width()}, DType::F32, Backend::CUDA);
    FUSIONRT_CUDA_CHECK(cudaMalloc(&prefill_observed_ptr_, prefill_observed_.nbytes()));
    prefill_observed_.data = prefill_observed_ptr_;
    return {g().target_layers, prefill_observed_, skipped_rows_};
}

void CudaDFlash2::append_kv(CudaContext& ctx, const DraftLayer& layer, float* q, float* k, const float* v,
                           const Tensor& key, const Tensor& value, int rows, int cache_pos, int rope_pos) const {
    cuda_ops::CudaMultimodalRope rope{};
    rope.offset = rope_pos - cache_pos;
    cuda_ops::batched_qk_norm_rope_kv_append_f32(q, k, v, q ? layer.q_norm.ptr<float>() : nullptr,
        layer.k_norm.ptr<float>(), key.ptr(), value.ptr(), rows, q ? g().query_heads : 0, g().kv_heads, g().head_dim,
        g().head_dim, cache_pos, static_cast<int>(key.shape[0]), g().rope_theta, g().rms_eps, true, ctx.stream(),
        0, 0, 0, nullptr, DType::BF16, {}, false, nullptr, rope);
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
    const float* obs_ptr = prefill_observed_ptr_ ? prefill_observed_.ptr<float>() : observed_.ptr<float>();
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
        for (int done = 0; done < count;) {
            const int index = (first + done) % g().window;
            const int n = std::min(g().window - index, count - done);
            const size_t offset = static_cast<size_t>(done) * kv;
            append_kv(ctx, layer, nullptr, key.ptr<float>() + offset, value.ptr<float>() + offset,
                      layer.key_ring, layer.value_ring, n, index, first + done);
            done += n;
        }
    }
    if (prefill_observed_ptr_) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        release_prefill_observed();
    }
    frontier_ += rows;
    ring_start_ = std::max(ring_start_, frontier_ - g().window);
    if (!tokens.empty() && static_cast<int>(tokens.size()) == rows &&
        static_cast<int>(committed_tokens_.size()) == position) {
        committed_tokens_.insert(committed_tokens_.end(), tokens.begin(), tokens.end());
    } else {
        committed_tokens_.clear();
    }
    observed_rows_ = 0;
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

std::vector<DraftToken> CudaDFlash2::propose(CudaContext& ctx, int32_t anchor, int position, int limit,
                                           float temperature, std::mt19937_64& rng) {
    if (position != frontier_ || limit < 1 || limit >= g().width || anchor < 0 || anchor >= g().vocab)
        throw std::invalid_argument("Invalid DFlash 2 proposal frontier, width, or anchor");
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const auto stream = ctx.stream();
    const int rows = g().width, hidden = g().hidden, kv = kv_width();
    const int visible = std::max(0, std::min(position - ring_start_, g().window));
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
            const int src = (first + done) % g().window;
            const int n = std::min(g().window - src, visible - done);
            const size_t row_bytes = static_cast<size_t>(kv) * sizeof(uint16_t);
            const auto* from = ring.ptr<uint8_t>() + static_cast<size_t>(src) * row_bytes;
            auto* to = dst.ptr<uint8_t>() + static_cast<size_t>(done) * row_bytes;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(to, from, static_cast<size_t>(n) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            done += n;
        }
    };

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
        copy_ring(layer.key_ring, keys);
        copy_ring(layer.value_ring, values);
        append_kv(ctx, layer, q.ptr<float>(), k.ptr<float>(), v.ptr<float>(), keys, values, rows, visible, position);
        cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), keys.ptr(), values.ptr(), conv.ptr<float>(), rows,
            g().query_heads, g().kv_heads, g().head_dim, visible, visible + rows, 1.0f / std::sqrt(static_cast<float>(g().head_dim)),
            stream, 0, DType::BF16, {}, g().window, g().causal);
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
        cuda_ops::swiglu_f32(gate.ptr<float>(), up.ptr<float>(), gate.ptr<float>(), static_cast<int64_t>(rows) * g().intermediate, stream);
        dispatch_linear(ctx, gate.ptr<float>(), layer.mlp.out, out.ptr<float>(), rows, hidden, g().intermediate, true);
        finish_proposal_conv(ctx, layer.mlp, out, delta, x);
    }

    auto logits = cuda_scratch(ctx, {limit, g().vocab});
    auto projected = cuda_scratch(ctx, {limit, g().selector_rank});
    auto top_ids = cuda_scratch(ctx, {limit, g().selector_top_k}, DType::I32);
    auto top_values = cuda_scratch(ctx, {limit, g().selector_top_k});
    void* top_scratch = ctx.scratch_arena().alloc(cuda_ops::kTopKScratchBytes);
    cuda_ops::rmsnorm_f32(x.ptr<float>() + hidden, output_norm_.ptr<float>(), normalized.ptr<float>(),
                         limit, hidden, g().rms_eps, stream);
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
    return std::make_unique<CudaDFlash2>(ctx, std::move(weights), target);
}

}  // namespace fusionrt
