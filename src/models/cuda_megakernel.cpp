#include "cuda_megakernel.h"
#include "../cuda/jit/decode_jit.h"
#include "cuda_memory_budget.h"
#include "cuda_session.h"
#include "cuda_weights.h"

#include <cstdlib>
#include <iostream>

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

bool workspace_fits(CudaContext& ctx, const CudaSessionManager& sessions, size_t bytes) {
    const auto memory = sample_cuda_memory(ctx);
    // Includes the unallocated portion of the KV commitment, not the pages
    // already charged against live headroom, and the session's graph reserve.
    const size_t reserved = sessions.generation_reserve_bytes();
    const auto headroom = memory.headroom();
    return reserved <= headroom && bytes <= headroom - reserved &&
        memory.has_graph_headroom(ctx.device_profile().elastic_vram, reserved + bytes);
}

} // namespace

std::unique_ptr<CudaMegakernel> CudaMegakernel::prepare(CudaContext& ctx, const CudaModelWeights& weights,
                                                       const CudaSessionManager& sessions) {
    // Keep the production decode path until a measured configuration beats
    // Stage 3. Explicit opt-in remains available for parity and ABBA runs.
    const auto* flag = std::getenv("FUSIONRT_MEGAKERNEL");
    if (!flag || std::string_view(flag) != "1" || sessions.num_slots() != 1) return {};
    const auto& c = weights.config();
    const auto& d = c.dense;
    if (c.model_architecture != "qwen3" || c.arch != "dense" || c.embed_scale != 1.f || c.final_logit_softcapping ||
        weights.streams_weights() || weights.has_native_mtp() || weights.has_per_layer_embeddings() ||
        !weights.moe_layers().empty() || !weights.gdn_layers().empty() || !d.qk_norm || !d.rope_neox ||
        d.gated_q_attn || d.mla.latent_rank || d.head_dim != mega_head_dim || d.rotary_dims() != d.head_dim ||
        d.mrope_sections != std::array<int, 3>{} ||
        weights.dense_layers().size() != static_cast<size_t>(c.num_layers))
        return {};
    const auto& embedding = weights.embeddings();
    const auto& head = weights.lm_head();
    MegakernelSpec spec{d.hidden_size, d.intermediate_size, d.num_attention_heads, d.num_key_value_heads,
                       c.num_layers, c.vocab_size, embedding.dtype, head.dtype, sessions.dtype(), d.max_seq_len};
    const auto workspace = megakernel_workspace(spec);
    if (!workspace) return {};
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
            up = view(l.gate_up_proj, static_cast<uint64_t>(inter) * row_nbytes(l.gate_up_proj.dtype, h));
        } else if (matrix(l.gate_proj, inter, h) && matrix(l.up_proj, inter, h)) {
            gate = view(l.gate_proj);
            up = view(l.up_proj);
        } else return {};
        next->layers_.push_back({view(l.q_proj), view(l.k_proj), view(l.v_proj), view(l.o_proj), gate, up,
            view(l.down_proj), l.attn_norm_w.ptr<float>(), l.q_norm_w.ptr<float>(), l.k_norm_w.ptr<float>(),
            l.mlp_norm_w.ptr<float>(), nullptr});
    }

    for (const auto& l : next->layers_) {
        const std::array matrices{l.q, l.k, l.v, l.out, l.gate, l.up, l.down};
        for (size_t i = 0; i < matrices.size(); ++i) spec.matrix_types[i] |= 1u << matrices[i].type;
    }
    if (!workspace_fits(ctx, sessions, workspace->bytes)) return {};
    next->kernel_ = prewarm_megakernel(ctx, spec);
    if (!next->kernel_.function) return {};
    next->workspace_ = *workspace;
    next->kv_ = spec.kv;
    next->context_ = spec.context;
    next->rope_theta_ = d.rope_theta;
    next->fixed_.embedding = embedding.data;
    next->fixed_.head = head.data;
    next->fixed_.final_norm = weights.final_norm().ptr<float>();
    next->fixed_.eps = d.rms_norm_eps;
    if (!next->allocate_workspace(ctx, sessions)) return {};
    return next;
}

bool CudaMegakernel::allocate_workspace(CudaContext& ctx, const CudaSessionManager& sessions) {
    if (sessions.num_slots() != 1 || !workspace_fits(ctx, sessions, workspace_.bytes)) return false;
    try {
        arena_.init(workspace_.bytes);
    } catch (const std::runtime_error& error) {
        const auto status = cuCtxSynchronize();
        if (status != CUDA_SUCCESS) throw JitDeviceError(status, "megakernel workspace initialization");
        std::clog << "Megakernel workspace unavailable: " << error.what() << '\n';
        release_workspace();
        return false;
    }
    auto args = fixed_;
    auto* layers = static_cast<MegakernelLayer*>(arena_.alloc(workspace_.layers));
    args.layers = layers;
    args.projection = static_cast<float*>(arena_.alloc(workspace_.projection));
    args.activation = arena_.alloc(workspace_.activation);
    args.partials = static_cast<float*>(arena_.alloc(workspace_.partials));
    args.barrier = static_cast<unsigned*>(arena_.alloc(sizeof(unsigned)));
    auto* rope = static_cast<float*>(arena_.alloc(workspace_.rope));
    args.rope = rope;
    const auto launched = prepare_megakernel_rope(kernel_, ctx.stream(), rope, context_, rope_theta_);
    if (launched != CUDA_SUCCESS) {
        if (!jit_launch_rejected(launched)) throw JitDeviceError(launched, "megakernel RoPE launch");
        release_workspace();
        return false;
    }
    const auto synced = cuStreamSynchronize(ctx.stream());
    if (synced != CUDA_SUCCESS) throw JitDeviceError(synced, "megakernel RoPE initialization");
    fixed_ = args;
    device_layers_ = layers;
    return true;
}

bool CudaMegakernel::bind(CudaContext& ctx, const CudaSessionManager& sessions) {
    if (sessions.num_slots() != 1) {
        release_workspace();
        return false;
    }
    if (disabled_ || sessions.kv().size() != layers_.size()) return false;
    if (bound_) return true;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& cache = sessions.kv()[i];
        if (!cache.pages || cache.latent || cache.dtype != kv_) return false;
        layers_[i].pages = cache.pages;
    }
    if (!arena_.capacity() && !allocate_workspace(ctx, sessions)) return false;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device_layers_, layers_.data(), workspace_.layers,
                                        cudaMemcpyHostToDevice, ctx.stream()));
    bound_ = true;
    return true;
}

void CudaMegakernel::invalidate() {
    graph_.reset();
    graph_mode_ = -1;
    bound_ = false;
}

void CudaMegakernel::release_workspace() {
    invalidate();
    arena_.release();
    device_layers_ = nullptr;
    fixed_.layers = nullptr;
    fixed_.projection = fixed_.partials = nullptr;
    fixed_.activation = nullptr;
    fixed_.barrier = nullptr;
    fixed_.rope = nullptr;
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

bool CudaMegakernel::launch(CudaContext& ctx, const MegakernelStep& args) {
    if (disabled_) return false;
    const auto status = launch_megakernel(kernel_, ctx.stream(), args);
    if (status == CUDA_SUCCESS) return true;
    if (!jit_launch_rejected(status)) throw JitDeviceError(status, "cooperative megakernel launch");
    disabled_ = true;
    require_eager_jit_fallback(status, ctx.stream());
    return false;
}

CudaMegakernel::DecodeResult CudaMegakernel::decode(CudaContext& ctx, const CudaSessionManager& sessions,
                                                  const MegakernelStep& args, int pos, int kv_end, bool graph) {
    if (disabled_ || pos < 0 || pos >= context_) return DecodeResult::rejected;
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
            } catch (const JitCaptureRejected&) {
                require_jit_stream_healthy(ctx.stream(), "cooperative megakernel capture");
                release_workspace();
                return DecodeResult::rejected;
            } catch (const std::runtime_error& error) {
                require_jit_stream_healthy(ctx.stream(), "cooperative megakernel capture");
                graph_unsupported_ = true;
                std::clog << "Megakernel Graph capture failed, using cooperative launch: " << error.what() << '\n';
            }
        }
    }
    if (graph && graph_mode_ == args.greedy && graph_.valid()) {
        graph_.launch(ctx.stream());
        return DecodeResult::graph;
    }
    if (launch(ctx, args)) return DecodeResult::eager;
    release_workspace();
    return DecodeResult::rejected;
}

} // namespace fusionrt
