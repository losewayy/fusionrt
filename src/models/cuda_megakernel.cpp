#include "cuda_megakernel.h"
#include "cuda_memory_budget.h"
#include "cuda_session.h"
#include "cuda_weights.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace fusionrt {
namespace {

using namespace cuda_jit;

bool matrix(const Tensor& t, int rows, int columns) {
    return t.data && t.backend == Backend::CUDA && t.ndim == 2 && t.shape[0] == rows && t.shape[1] == columns &&
           !t.hadamard_block && t.is_contiguous() && megakernel_weight(t.dtype) &&
           reinterpret_cast<uintptr_t>(t.data) % 16 == 0;
}

bool norm(const Tensor& t, int columns) {
    return t.data && t.backend == Backend::CUDA && t.ndim == 1 && t.shape[0] == columns &&
           t.dtype == DType::F32 && t.is_contiguous();
}

MegakernelMatrix view(const Tensor& t, size_t offset = 0) {
    return {t.ptr<const unsigned char>() + offset, static_cast<int>(t.dtype)};
}

} // namespace

std::unique_ptr<CudaMegakernel> CudaMegakernel::prepare(CudaContext& ctx, const CudaModelWeights& weights, DType kv) {
    // Keep the production decode path until a measured configuration beats
    // Stage 3. Explicit opt-in remains available for parity and ABBA runs.
    const auto* flag = std::getenv("FUSIONRT_MEGAKERNEL");
    if (!flag || std::string_view(flag) != "1") return {};
    const auto& c = weights.config();
    const auto& d = c.dense;
    if (c.model_architecture != "qwen3" || c.arch != "dense" || c.embed_scale != 1.f || c.final_logit_softcapping ||
        weights.streams_weights() || weights.has_native_mtp() || weights.has_per_layer_embeddings() ||
        !weights.moe_layers().empty() || !weights.gdn_layers().empty() || !d.qk_norm || !d.rope_neox ||
        d.gated_q_attn || d.mla.latent_rank || d.head_dim != mega_head_dim || d.rotary_dims() != d.head_dim ||
        d.mrope_sections != std::array<int, 3>{} || d.num_key_value_heads <= 0 ||
        d.num_attention_heads / d.num_key_value_heads > 2 ||
        d.max_seq_len <= 0 || d.max_seq_len > std::numeric_limits<int>::max() / mega_head_dim ||
        (kv != DType::F16 && kv != DType::Q8_0) ||
        weights.dense_layers().size() != static_cast<size_t>(c.num_layers))
        return {};
    const auto& embedding = weights.embeddings();
    const auto& head = weights.lm_head();
    const int h = d.hidden_size, inter = d.intermediate_size, q = d.num_attention_heads * d.head_dim,
              k = d.num_key_value_heads * d.head_dim;
    if (!matrix(embedding, c.vocab_size, h) || !matrix(head, c.vocab_size, h) || !norm(weights.final_norm(), h))
        return {};

    auto next = std::make_unique<CudaMegakernel>();
    for (const auto& l : weights.dense_layers()) {
        if (l.moe_index >= 0 || l.kv_source_layer >= 0 || l.sliding_window || l.attention_scale ||
            l.output_scale != 1.f || l.v_norm || l.geglu || l.q_bias.data || l.k_bias.data || l.v_bias.data ||
            l.attn_post_norm_w.data || l.ffn_post_norm_w.data || l.ple_gate.data || l.rope_factors.data ||
            l.cfg.num_attention_heads != d.num_attention_heads || l.cfg.num_key_value_heads != d.num_key_value_heads ||
            l.cfg.head_dim != d.head_dim || l.cfg.rms_norm_eps != d.rms_norm_eps || l.cfg.rope_theta != d.rope_theta ||
            !norm(l.attn_norm_w, h) || !norm(l.mlp_norm_w, h) ||
            !norm(l.q_norm_w, d.head_dim) || !norm(l.k_norm_w, d.head_dim) ||
            !matrix(l.q_proj, q, h) || !matrix(l.k_proj, k, h) || !matrix(l.v_proj, k, h) ||
            !matrix(l.o_proj, h, q) || !matrix(l.down_proj, h, inter))
            return {};
        MegakernelMatrix gate{}, up{};
        if (matrix(l.gate_up_proj, 2 * inter, h)) {
            gate = view(l.gate_up_proj);
            up = view(l.gate_up_proj, inter * row_nbytes(l.gate_up_proj.dtype, h));
        } else if (matrix(l.gate_proj, inter, h) && matrix(l.up_proj, inter, h)) {
            gate = view(l.gate_proj);
            up = view(l.up_proj);
        } else return {};
        next->layers_.push_back({view(l.q_proj), view(l.k_proj), view(l.v_proj), view(l.o_proj), gate, up,
            view(l.down_proj), l.attn_norm_w.ptr<float>(), l.q_norm_w.ptr<float>(), l.k_norm_w.ptr<float>(),
            l.mlp_norm_w.ptr<float>(), nullptr});
    }

    const size_t layer_bytes = next->layers_.size() * sizeof(MegakernelLayer);
    const auto projection_bytes = std::max(q + 2 * k, 2 * inter) * sizeof(float);
    const auto act_bytes = std::max({h, q, inter}) / 32 * sizeof(BlockQ8_1);
    const auto partial_bytes = d.num_attention_heads * mega_max_splits * (mega_head_dim + 2) * sizeof(float);
    const size_t rope_bytes = static_cast<size_t>(d.max_seq_len) * d.head_dim * sizeof(float);
    const size_t bytes = layer_bytes + projection_bytes + act_bytes + partial_bytes + rope_bytes + 6 * 256;
    if (!sample_cuda_memory(ctx).has_graph_headroom(ctx.device_profile().elastic_vram, bytes)) return {};
    MegakernelSpec spec{h, inter, d.num_attention_heads, d.num_key_value_heads, c.num_layers, c.vocab_size,
                       embedding.dtype, head.dtype, kv};
    for (const auto& l : next->layers_) {
        const std::array matrices{l.q, l.k, l.v, l.out, l.gate, l.up, l.down};
        for (size_t i = 0; i < matrices.size(); ++i) spec.matrix_types[i] |= 1u << matrices[i].type;
    }
    next->kernel_ = prewarm_megakernel(ctx, spec);
    if (!next->kernel_.function) return {};
    next->kv_ = kv;
    next->arena_.init(bytes);
    next->device_layers_ = static_cast<MegakernelLayer*>(next->arena_.alloc(layer_bytes));
    auto& args = next->fixed_;
    args.layers = next->device_layers_;
    args.embedding = embedding.data;
    args.head = head.data;
    args.final_norm = weights.final_norm().ptr<float>();
    args.projection = static_cast<float*>(next->arena_.alloc(projection_bytes));
    args.activation = next->arena_.alloc(act_bytes);
    args.partials = static_cast<float*>(next->arena_.alloc(partial_bytes));
    args.barrier = static_cast<unsigned*>(next->arena_.alloc(sizeof(unsigned)));
    auto* rope = static_cast<float*>(next->arena_.alloc(rope_bytes));
    args.rope = rope;
    args.eps = d.rms_norm_eps;
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(args.barrier, 0, sizeof(unsigned), ctx.stream()));
    prepare_megakernel_rope(next->kernel_, ctx.stream(), rope, d.max_seq_len, d.rope_theta);
    return next;
}

bool CudaMegakernel::bind(CudaContext& ctx, const CudaSessionManager& sessions) {
    if (sessions.num_slots() != 1 || sessions.kv().size() != layers_.size()) return false;
    if (bound_) return true;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& cache = sessions.kv()[i];
        if (!cache.pages || cache.latent || cache.dtype != kv_) return false;
        layers_[i].pages = cache.pages;
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device_layers_, layers_.data(), layers_.size() * sizeof(MegakernelLayer),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    bound_ = true;
    return true;
}

void CudaMegakernel::invalidate() {
    graph_.reset();
    graph_mode_ = -1;
    bound_ = false;
}

MegakernelStep CudaMegakernel::step(float* hidden, float* logits, int* token, int* pos, int* length,
                                    int* invalid, int history_capacity, bool greedy) const {
    auto args = fixed_;
    args.hidden = hidden;
    args.logits = logits;
    args.token = token;
    args.position = pos;
    args.kv_length = length;
    args.invalid = invalid;
    args.history_capacity = history_capacity;
    args.greedy = greedy;
    return args;
}

void CudaMegakernel::launch(CudaContext& ctx, const MegakernelStep& args) const {
    launch_megakernel(kernel_, ctx.stream(), args);
}

bool CudaMegakernel::decode(CudaContext& ctx, const CudaSessionManager& sessions, const MegakernelStep& args,
                            int pos, int kv_end, bool graph) {
    if (graph && !graph_unsupported_ && graph_mode_ != args.greedy) {
        // The headroom check may reclaim its argument. Leave the previous
        // executable intact until capture has produced its replacement.
        try {
            CudaGraphExec reserve;
            sessions.require_cuda_graph_headroom(ctx, reserve, pos, kv_end);
        } catch (const CudaGraphHeadroomError&) {
            graph = false;
        }
        if (graph) {
            try {
                graph_.capture(ctx.stream(), [&] { launch(ctx, args); });
                graph_mode_ = args.greedy;
            } catch (const std::runtime_error& error) {
                graph_unsupported_ = true;
                std::clog << "Megakernel Graph capture failed, using cooperative launch: " << error.what() << '\n';
            }
        }
    }
    if (graph && graph_mode_ == args.greedy && graph_.valid()) {
        graph_.launch(ctx.stream());
        return true;
    }
    launch(ctx, args);
    return false;
}

} // namespace fusionrt
