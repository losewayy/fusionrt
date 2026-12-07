#include "cuda_trace.h"
#include "cuda_placement.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include <algorithm>

namespace fusionrt {
namespace {

int mla_head_groups(const DenseGQAConfig& cfg) {
    return cfg.mla.latent_width() <= 1024 ? (cfg.num_attention_heads + 3) / 4 : cfg.num_attention_heads;
}

const char* linear_compute_class(CudaLinearExecution execution) {
    switch (execution) {
        case CudaLinearExecution::Fp32Simt: return "fp32";
        case CudaLinearExecution::CublasSgemm: return "fp32";
        case CudaLinearExecution::CublasBf16:
        case CudaLinearExecution::Bf16Tensor: return "bf16";
        case CudaLinearExecution::Fp16Tensor: return "fp16";
        case CudaLinearExecution::CublasFp16: return "fp16";
        case CudaLinearExecution::Int8Tensor: return "int8";
        case CudaLinearExecution::Mxfp4Tensor: return "mxfp4";
        case CudaLinearExecution::Dp4a: return "dp4a";
        case CudaLinearExecution::Mixed: return "mixed";
        default: return "unknown";
    }
}

static OpTiming operator_work(const IRNode& node, int rows, int pos, const CudaDenseGQALayer* dense,
                               DType kv_dtype, const CudaSparseMoELayer* moe_layer,
                               const CudaNodeObservation& observation) {
    const auto& gqa = observation.gqa;
    const auto mla_splits = observation.mla_splits;
    const auto linear_execution = observation.linear.execution;
    const bool packed_input = observation.packed_input, packed_output = observation.packed_output;
    const bool fused_gqa_bias = gqa.fused_bias;
    const int64_t m = rows, f32 = sizeof(float);
    const int64_t n = node.op == OpKind::GQA_ATTN_BLOCK ? node.attention.query_heads :
                      node.op == OpKind::GDN_RECURRENT_BLOCK ? node.recurrent.key_heads : node.output_cols;
    const int64_t k = node.op == OpKind::GQA_ATTN_BLOCK ? node.attention.kv_heads :
                      node.op == OpKind::GDN_RECURRENT_BLOCK ? node.recurrent.value_heads : node.input_cols;
    OpTiming work;
    work.name = node.tag;
    work.kind = op_kind_name(node.op);
    work.calls = 1;
    const char* compute_class = "fp32";
    const char* execution = "cuda_elementwise";
    auto norm = [&](int64_t width, int64_t count, bool output) {
        work.bytes += f32 * width * (1 + count * (output ? 2 : 1));
        work.flops += count * (4 * width + 2);
    };
    auto linear = [&](const Tensor& w, bool reads_activation) {
        compute_class = linear_compute_class(linear_execution);
        execution = linear_execution == CudaLinearExecution::CublasFp16 ? "cublas_fp16" : "cuda_linear";
        if (linear_execution == CudaLinearExecution::CublasSgemm) execution = "cublas_sgemm";
        if (linear_execution == CudaLinearExecution::CublasBf16x9) execution = "cublas_bf16x9";
        if (linear_execution == CudaLinearExecution::CublasBf16) execution = "cublas_bf16_pair";
        if (linear_execution == CudaLinearExecution::Int8Tensor) execution = packed_output ? "cuda_gated_mmq" : "cuda_mmq";
        if (linear_execution == CudaLinearExecution::Dp4a) execution = "cuda_dp4a";
        if (linear_execution == CudaLinearExecution::Mxfp4Tensor) execution = "cuda_mxfp4_mma";

        const bool batched = observation.linear.batched;
        const bool mmq = linear_execution == CudaLinearExecution::Int8Tensor;
        const bool q8 = mmq || linear_execution == CudaLinearExecution::Dp4a ||
                        linear_execution == CudaLinearExecution::Mxfp4Tensor || packed_input;
        if (w.hadamard_block) {
            const bool fused = observation.linear.fused_rotation;
            if (fused) work.kind += "_FWHT_Q8_1";
            else work.bytes += 2 * f32 * m * k;
            work.flops += m * k * std::bit_width(static_cast<unsigned>(w.hadamard_block));
        }
        const int64_t input = packed_input ? m * row_nbytes(DType::Q8_1, k) : f32 * m * k;
        const int64_t output = packed_output ? m * row_nbytes(DType::Q8_1, n / 2) : f32 * m * n;
        work.working_set_bytes += w.nbytes() + input + output;
        if (node.norm_weight) work.working_set_bytes += node.norm_weight->nbytes();
        work.bytes += w.nbytes() + f32 * m * (n + (reads_activation && !packed_input ? k : 0));
        work.flops += 2 * m * n * k;
        if (q8) {
            const int64_t quantized = m * row_nbytes(DType::Q8_1, k);
            work.bytes += (packed_input ? 1 : 2) * quantized;
            if (!packed_input) work.working_set_bytes += quantized;
        }
        if (mmq) work.kind += "_MMQ_INT8";
        else if (linear_execution == CudaLinearExecution::Mxfp4Tensor) work.kind += "_MMQ_MXFP4";
        else if (batched) work.kind += "_BATCHED_GEMV_INT8";
        else if (q8) work.kind += "_GEMV_INT8";
        else if (m == 1) work.kind += "_GEMV";
        else if (linear_execution == CudaLinearExecution::CublasFp16) {
            work.bytes += 2 * sizeof(uint16_t) * m * k;
            if (w.dtype != DType::F16) work.bytes += 2 * sizeof(uint16_t) * n * k;
            work.kind += "_GEMM_FP16";
        } else if (linear_execution == CudaLinearExecution::CublasBf16) {
            work.bytes += 4 * sizeof(uint16_t) * (m + n) * k;
            work.kind += "_GEMM_BF16";
        } else work.kind += "_LINEAR";
        if (packed_output) {
            const auto inter = n / 2;
            work.bytes -= f32 * m * n;
            work.bytes += m * row_nbytes(DType::Q8_1, inter);
            work.flops += 5 * m * inter;
            work.kind += "_GATED";
        }
    };
    switch (node.op) {
        case OpKind::FUSED_ADD_RMSNORM:
            work.flops += m * k;
            work.bytes += 2 * f32 * m * k;
            [[fallthrough]];
        case OpKind::RMSNORM:
            norm(k, m, !packed_output);
            work.working_set_bytes = work.bytes + (packed_output ? m * row_nbytes(DType::Q8_1, k) : 0);
            if (packed_output) {
                work.bytes += m * row_nbytes(DType::Q8_1, k);
                work.kind += "_Q8_1";
            }
            break;
        case OpKind::SHARED_Q8_PROJECTIONS: {
            const auto cols = node.secondary_weight->shape[0];
            work.working_set_bytes += node.secondary_weight->nbytes() + f32 * m * cols;
            work.bytes += node.secondary_weight->nbytes() + f32 * m * cols;
            if (packed_input) work.bytes += m * row_nbytes(DType::Q8_1, k);
            work.flops += 2 * m * cols * k;
            [[fallthrough]];
        }
        case OpKind::LINEAR:
            linear(*node.weight, true);
            break;
        case OpKind::FUSED_ADD_RMSNORM_LINEAR:
            work.flops += m * k;
            work.bytes += f32 * m * k * (node.residual_out >= 0 && !node.output_logits ? 2 : 1);
            [[fallthrough]];
        case OpKind::FUSED_RMSNORM_LINEAR:
            norm(k, m, false);
            linear(*node.weight, false);
            break;
        case OpKind::FUSED_RMSNORM_RESIDUAL:
            work.working_set_bytes = f32 * (3 * m * n + n);
            work.bytes = work.working_set_bytes + f32 * m * n;
            work.flops = 6 * m * n;
            break;
        case OpKind::ADD_RESIDUAL:
            work.bytes = work.working_set_bytes = 3 * f32 * m * n;
            work.flops = m * n;
            break;
        case OpKind::GEMMA_PLE_PROJECT:
            work.bytes = work.working_set_bytes = f32 * m * k;
            work.flops = 5 * m * k;
            linear(*node.weight, true);
            break;
        case OpKind::GEMMA_PLE_GATE:
        case OpKind::GEGLU_INTERLEAVED:
        case OpKind::SWIGLU_INTERLEAVED:
            work.bytes = work.working_set_bytes = 3 * f32 * m * n;
            work.flops = 5 * m * n;
            break;
        case OpKind::GEGLU_Q8_LINEAR:
        case OpKind::SWIGLU_Q8_LINEAR:
            if (!packed_input) {
                work.bytes = 2 * f32 * m * k;
                work.working_set_bytes += f32 * m * k;
                work.flops = 5 * m * k;
            }
            linear(*node.weight, false);
            break;
        case OpKind::MLA_ATTN_BLOCK: {
            compute_class = "unknown";
            execution = mla_splits > 1 ? "cuda_mla_splitk" : "cuda_mla";
            const auto& d = dense->cfg;
            const int64_t heads = d.num_attention_heads, rank = d.mla.latent_rank, width = d.mla.latent_width();
            const int64_t pairs = m * pos + m * (m + 1) / 2;
            const int64_t projections = rank * (d.head_dim - d.mla.rope_dims + d.mla.value_dim);
            work.flops += 2 * heads * (m * projections + pairs * (width + rank));
            const auto latent_bytes = static_cast<int64_t>(row_nbytes(kv_dtype, width));
            work.bytes += m * (dense->mla_k_b.nbytes() + dense->mla_v_b.nbytes()) +
                          latent_bytes * (pairs * mla_head_groups(d) + m) + f32 * m * (2 * width +
                          heads * (d.head_dim + d.mla.value_dim + (1 + mla_splits) * width + 2 * rank));
            if (mla_splits > 1) {
                work.bytes += 2 * cuda_ops::mla_attention_splitk_workspace_bytes(rows, static_cast<int>(heads),
                    static_cast<int>(rank), mla_splits);
                work.flops += heads * m * mla_splits * (2 * rank + 5);
            }
            break;
        }
        case OpKind::GQA_ATTN_BLOCK: {
            const int64_t hd = node.attention.head_dim;
            compute_class = gqa.compute_class;
            execution = gqa.execution;
            work.flops = n * gqa.pairs * (4 * hd + 4) + 3 * m * (n + k) * node.attention.rotary_dims;
            work.flops += n * gqa.merge_splits * (2 * hd + 5);
            const int64_t kv_row = kv_row_nbytes(kv_dtype, hd) * k;
            const int64_t appended = dense->kv_source_layer < 0 ? m : 0;
            const int64_t q_bytes = f32 * hd * m * n;
            const int64_t output = packed_output ? m * row_nbytes(DType::Q8_1, n * hd) : q_bytes;
            const int64_t activations = q_bytes + output + f32 * hd * 2 * appended * k;
            // Count compulsory KV traffic and the populated output reads of the split merge.
            work.bytes = activations + kv_row * (gqa.kv_rows + appended) + gqa.partial_writes + gqa.partial_reads +
                         f32 * hd * n * gqa.repeated_queries;
            work.working_set_bytes = activations + kv_row * gqa.kv_rows + gqa.peak_partial_bytes;
            if (node.attention.query_norm) work.working_set_bytes += f32 * hd;
            if (node.attention.key_norm && appended > 0) work.working_set_bytes += f32 * hd;
            if (node.attention.query_norm) norm(hd, m * n, false);
            if (node.attention.key_norm && appended > 0) norm(hd, m * k, false);
            if (node.attention.gated && packed_output) work.bytes += q_bytes;
            if (node.attention.gated) {
                work.flops += 5 * m * n * hd;
                work.bytes += 4 * f32 * m * n * hd;
                work.working_set_bytes += 3 * f32 * m * n * hd;
            }
            if (fused_gqa_bias) {
                work.kind += "_BIAS_QK_NORM_ROPE_KV_APPEND";
                if (dense->kv_source_layer < 0) work.bytes -= f32 * m * k * hd;
            }
            for (const Tensor* bias : {&dense->q_bias, &dense->k_bias, &dense->v_bias}) {
                if (!bias->data) continue;
                const bool separate = !fused_gqa_bias || (node.attention.gated && bias == &dense->q_bias);
                work.flops += m * bias->numel();
                work.bytes += (separate ? 2 * m + 1 : m) * bias->nbytes();
                work.working_set_bytes += bias->nbytes();
            }
            break;
        }
        case OpKind::GDN_PREVIEW_BLOCK:
            break;  // Block preview does not use the causal operation profiler.
        case OpKind::GDN_RECURRENT_BLOCK: {
            compute_class = "mixed";
            execution = "cuda_gdn";
            const int64_t dk = node.recurrent.key_dim, dv = node.recurrent.value_dim;
            const int64_t conv = 2 * n * dk + k * dv;
            const int64_t state = k * dk * dv;
            work.bytes = f32 * (m * (conv + 2 * k * dv + 2 * k) + 10 * conv + 2 * state + 2 * k + dv);
            work.flops = m * (12 * conv + 6 * n * dk + k * (10 * dv + 12));
            if (!observation.gdn_state_tile) {
                compute_class = "fp32";
                work.flops += 7 * m * state;
            } else {
                execution = "cuda_gdn_chunked";
                for (int64_t start = 0; start < m; start += 16) {
                    const int64_t count = std::min<int64_t>(16, m - start);
                    const int64_t triangle = count * (count + 1) / 2;
                    const bool has_state = pos > 0 || start > 0;
                    work.flops += k * (4 * triangle * (dk + dv) + count * (count * count - 1) / 3)
                                  + (2 + (has_state ? 4 : 0)) * count * state + 2 * state;
                    work.bytes += f32 * k * (2 * triangle + 2 * count) * (1 + dv / observation.gdn_state_tile);
                }
            }
            break;
        }
        case OpKind::MOE_FFN_BLOCK: {
            const auto& moe = observation.moe;
            work.moe = moe;
            compute_class = "mixed";
            execution = moe.cpu_bytes ? (moe.grouped_routes ? "cuda_grouped_cpu_moe" : "cuda_cpu_moe") :
                        moe.grouped_routes ? "cuda_grouped_moe" : "cuda_indexed_moe";
            const auto& cfg = moe_layer->cfg;
            // Count logical matmul work for the router and the selected experts,
            // independent of whether the experts run on the GPU or CPU.
            const int64_t routed_cols = 3LL * cfg.top_k * cfg.intermediate_size;
            const int64_t shared_cols = cfg.has_shared_expert ?
                3LL * cfg.shared_intermediate_size + (moe_layer->shared_gate_w.data != nullptr) : 0;
            work.flops = 2 * m * cfg.hidden_size * (cfg.num_experts + routed_cols + shared_cols);
            // Mixed traffic is available only by engine.
            work.bytes = work.working_set_bytes = 0;
            break;
        }
    }
    work.compute_class = compute_class;
    work.execution = execution;
    return work;
}

OpTiming ple_input_work(const MiniGraph& graph, int rows, const CudaNodeObservation& observation) {
    const auto& weights = graph.gemma_inputs;
    const int64_t cols = weights.token_embeddings->shape[1];
    const int64_t width = weights.norm->shape[0];
    const int64_t values = rows * cols;
    OpTiming work{"gemma_ple_input", "GEMMA_PLE_INPUT"};
    work.calls = 1;
    work.compute_class = "mixed";
    work.execution = "cuda_ple_input";
    work.flops = 2 * values * graph.hidden_size + 8 * values + 2 * (values / width);
    work.bytes = weights.projection->nbytes() + weights.norm->nbytes() +
                 rows * row_nbytes(weights.token_embeddings->dtype, cols) +
                 sizeof(float) * (int64_t{rows} * graph.hidden_size + 5 * values) + rows * sizeof(int32_t);
    if (observation.linear.execution == CudaLinearExecution::CublasFp16)
        work.bytes += 2 * sizeof(uint16_t) * (int64_t{rows} * graph.hidden_size +
            (weights.projection->dtype == DType::F16 ? 0 : cols * graph.hidden_size));
    return work;
}

}  // namespace

CudaTraceObserver::CudaTraceObserver(CudaContext& ctx, const MiniGraph& graph, CudaOpTimer* timer, OpTrace* trace)
    : ctx_(ctx), graph_(graph), timer_(timer), trace_(trace) {
    if (timer_ && trace_) {
        trace_->bind_device(ctx.device_identity());
        observations_.resize(graph.nodes.size() + 1);
    } else {
        timer_ = nullptr;
    }
}

CudaNodeObservation* CudaTraceObserver::begin(size_t index) {
    if (!timer_) return nullptr;
    FUSIONRT_CUDA_CHECK(cudaEventRecord(timer_->event(index, 0), ctx_.stream()));
    auto& observation = observations_[index];
    observation.executed = true;
    return &observation;
}

void CudaTraceObserver::end(size_t index, const IRNode& node, const std::vector<Tensor>& buffers) {
    if (!timer_) return;
    FUSIONRT_CUDA_CHECK(cudaEventRecord(timer_->event(index, 1), ctx_.stream()));
    auto& observation = observations_[index];
    observation.packed_input = !node.inputs.empty() && buffers[node.inputs[0]].dtype == DType::Q8_1;
    observation.packed_output = buffers[node.out].dtype == DType::Q8_1;
}

void CudaTraceObserver::end_ple() {
    if (timer_) FUSIONRT_CUDA_CHECK(cudaEventRecord(timer_->event(graph_.nodes.size(), 1), ctx_.stream()));
}

double CudaTraceObserver::elapsed(size_t index) const {
    float ms = 0;
    FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&ms, timer_->event(index, 0), timer_->event(index, 1)));
    return ms;
}

void CudaTraceObserver::collect(int first, int end, int rows, int pos, int start_pos, bool compute_logits,
                                bool all_logits, const int* image_bounds,
                                const std::vector<CudaDenseGQALayer>& dense_layers,
                                const std::vector<CudaKvView>& kv_states,
                                const std::vector<CudaSparseMoELayer>& moe_layers) {
    if (!timer_) return;
    std::vector<int> image_mask;
    if (image_bounds && rows > 1) {
        image_mask.resize(static_cast<size_t>(rows) * 2);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(image_mask.data(), image_bounds, image_mask.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, ctx_.stream()));
    }
    ctx_.synchronize();
    if (observations_.back().executed) {
        auto work = ple_input_work(graph_, rows, observations_.back());
        work.total_ms = elapsed(graph_.nodes.size());
        trace_->add(std::move(work));
    }
    for (int i = first; i < end; ++i) {
        auto& observation = observations_[i];
        if (!observation.executed) continue;
        const auto& node = graph_.nodes[i];
        OpTiming work;
        if (node.output_logits && !compute_logits) {
            work.name = node.tag + "_residual";
            work.kind = op_kind_name(OpKind::ADD_RESIDUAL);
            work.calls = 1;
            work.flops = int64_t{rows} * node.input_cols;
            work.bytes = work.working_set_bytes = 3 * sizeof(float) * work.flops;
            work.compute_class = "fp32";
            work.execution = "cuda_elementwise";
        } else {
            const CudaDenseGQALayer* dense = nullptr;
            auto kv_dtype = DType::F32;
            if (node.op == OpKind::GQA_ATTN_BLOCK || node.op == OpKind::MLA_ATTN_BLOCK)
                dense = &dense_layers[node.layer_index];
            if (node.op == OpKind::GQA_ATTN_BLOCK) {
                observation.gqa.count_mask(rows == 1 ? pos : start_pos, rows, dense->sliding_window,
                                           image_mask.empty() ? nullptr : image_mask.data());
                kv_dtype = kv_states[dense->kv_source_layer >= 0 ? dense->kv_source_layer : node.layer_index].dtype;
            } else if (node.op == OpKind::MLA_ATTN_BLOCK) {
                kv_dtype = kv_states[node.layer_index].dtype;
            }
            const auto* moe = node.op == OpKind::MOE_FFN_BLOCK ? &moe_layers[node.layer_index] : nullptr;
            work = operator_work(node, node.output_logits && !all_logits ? 1 : rows, start_pos, dense,
                                 kv_dtype, moe, observation);
        }
        work.total_ms = elapsed(i);
        trace_->add(std::move(work));
    }
}

JsonObject cuda_placement_json(const CudaPlacementReport& report) {
    JsonObject out{
        {"schema", "fusionrt.placement.v1"},
        {"device_budget_bytes", static_cast<int64_t>(report.device_budget_bytes)},
        {"required_device_bytes", static_cast<int64_t>(report.required_device_bytes)},
        {"attached_device_bytes", static_cast<int64_t>(report.attached_device_bytes)},
        {"total_layers", report.total_layers},
        {"gpu_resident_layers", report.gpu_resident_layers},
        {"host_streamed_weight_bytes", static_cast<int64_t>(report.host_streamed_weight_bytes)},
        {"total_experts", report.total_experts},
        {"gpu_resident_experts", report.gpu_resident_experts},
        {"kv_dtype", dtype_name(report.kv_dtype)},
        {"max_seq", report.max_seq},
        {"max_active_tokens", report.max_active_tokens},
        {"host_kv_budget_bytes", static_cast<int64_t>(report.host_kv_budget_bytes)},
        {"host_checkpoint_budget_bytes", static_cast<int64_t>(report.host_checkpoint_budget_bytes)},
    };
    if (report.moe_window_bytes > 0) {
        out["moe_window_bytes"] = static_cast<int64_t>(report.moe_window_bytes);
        out["moe_windows"] = report.moe_windows;
    }
    if (report.moe_pcie_frac >= 0.0) out["moe_pcie_frac"] = report.moe_pcie_frac;
    if (report.tier3_ssd_bytes > 0) {
        out["tier3_ssd_bytes"] = static_cast<int64_t>(report.tier3_ssd_bytes);
        out["tier3_ram_lru_bytes"] = static_cast<int64_t>(report.tier3_ram_lru_bytes);
    }
    if (report.storage_read_256k_gbps > 0.0) out["storage_read_256k_gbps"] = report.storage_read_256k_gbps;
    if (report.storage_rand4k_read_us > 0.0) out["storage_rand4k_read_us"] = report.storage_rand4k_read_us;
    if (report.moe_global_arena) {
        out["moe_global_arena"] = true;
        out["l1_expert_slots"] = report.l1_expert_slots;
        out["l2_expert_slots"] = report.l2_expert_slots;
        out["l2_pinned_bytes"] = static_cast<int64_t>(report.l2_pinned_bytes);
        out["l2_pageable_bytes"] = static_cast<int64_t>(report.l2_pageable_bytes);
        out["expert_ssd_spill_bytes"] = static_cast<int64_t>(report.expert_ssd_spill_bytes);
    }
    return out;
}

}  // namespace fusionrt
#endif
