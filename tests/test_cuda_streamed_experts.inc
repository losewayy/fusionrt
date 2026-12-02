void test_cuda_streamed_codec_experts(CudaContext& ctx) {
    struct Restore {
        CudaContext& ctx;
        DeviceProfile profile;
        bool q8;
        ~Restore() {
            ctx.set_device_profile(profile);
            ctx.set_cpu_moe_q8(q8);
        }
    } restore{ctx, ctx.device_profile(), ctx.cpu_moe_q8()};
    auto profile = restore.profile;
    profile.mmq_crossover_m = 16;
    profile.measured_hbm_bw_gbps = 256;
    profile.cpu_q4_gemv_gbps = 8;
    profile.pcie_h2d_gbps = 32;
    profile.pcie_latency_us = 0.1;
    ctx.set_device_profile(profile);
    ctx.set_cpu_moe_q8(true);
    const int minimum = cuda_mmq_prefill_min_rows(ctx);
    constexpr int E = 4, rows = 33, top_k = 2;

    for (const auto& f : codec_fixtures) {
        if (supports_cuda_mmq_prefill(f.type) != !dtype_is_fp8(f.type))
            throw std::runtime_error("WeightCodec MMQ capability differs from CUDA dispatch");
    }
    for (const auto dtype : cost_detail::tuned_mmq_formats) {
        if (!supports_cuda_mmq_prefill(dtype)) throw std::runtime_error("Missing tuned MMQ capability");
    }
    if (!supports_cuda_mmq_prefill(DType::Q2_K) || supports_cuda_mmq_prefill(DType::F32))
        throw std::runtime_error("Incorrect native-basis MMQ capability");

    for (const DType dtype : {DType::IQ3_XXS, DType::IQ3_S, DType::IQ4_XS, DType::Q3_K, DType::MXFP4}) {
        const auto& f = *std::ranges::find(codec_fixtures, dtype, &CodecFixture::type);
        // Exercise K32 alignment (not K256) for MXFP4, and MMQ output tile tails.
        const int H = 3 * f.elements, I = f.elements;
        const auto mark = ctx.scratch_arena().scoped_rewind();
        const auto make_weight = [&](int out, int in, int salt) {
            auto w = packed_fixture(f, {E, out, in});
            const size_t rb = row_nbytes(dtype, in);
            for (int e = 0; e < E; ++e) {
                auto* first = w.storage.data() + e * out * rb;
                // Distinct experts make stale copies or slot reuse visible.
                std::rotate(first, first + (2 * e + salt) * rb, first + out * rb);
            }
            return w;
        };
        const auto gate = make_weight(I, H, 1), up = make_weight(I, H, 4);
        CudaSparseMoELayer layer;
        layer.cfg.hidden_size = H;
        layer.cfg.intermediate_size = I;
        layer.cfg.num_experts = E;
        layer.cfg.top_k = top_k;
        layer.cfg.gpu_resident_experts = 0;
        layer.cpu_down_w = make_weight(H, I, 7);
        HostTensor x({rows, H}, DType::F32), weights({rows, top_k}, DType::F32);
        const auto input = codec_input(rows, H);
        std::copy(input.begin(), input.end(), x.data<float>());
        std::array<int32_t, rows * top_k> ids;
        for (int r = 0; r < rows; ++r) {
            ids[2 * r] = r % 3;
            ids[2 * r + 1] = (r + 1) % 3;
            weights.data<float>()[2 * r] = 0.75f;
            weights.data<float>()[2 * r + 1] = 0.25f;
        }
        ids.back() = 3;  // Below the per-expert MMQ threshold.
        const auto reference = codec_reference_moe(gate, up, layer.cpu_down_w, input, ids,
            {weights.data<float>(), ids.size()}, rows, top_k);
        HostTensor indices({rows, top_k}, DType::I32);
        std::copy(ids.begin(), ids.end(), indices.data<int32_t>());
        const auto dx = ctx.upload(x, false), dw = ctx.upload(weights, false), di = ctx.upload(indices, false);
        const auto out = cuda_scratch(ctx, {rows, H});
        for (bool split : {false, true}) {
            if (split) {
                layer.cpu_gate_up_w = gate;
                layer.cpu_up_w = up;
            } else {
                // Match the loader: concatenate the complete gate and up matrices
                // within each expert, rather than alternating their output rows.
                std::vector<HostTensor> parts;
                parts.reserve(2 * E);
                for (int e = 0; e < E; ++e) {
                    for (const auto* weight : {&gate, &up}) {
                        auto part = weight->slice_dim0(e, 1);
                        part.desc = part.desc.view({I, H});
                        parts.push_back(std::move(part));
                    }
                }
                layer.cpu_gate_up_w = model_io::concat_rows_same_dtype(parts);
                layer.cpu_gate_up_w.desc = layer.cpu_gate_up_w.desc.view({E, 2 * I, H});
            }
            const auto stride = streamed_expert_stride(layer, ctx, rows, minimum);
            const auto aligned = [&](const HostTensor& w) {
                return detail::checked_align_up(w.bytes().size() / E, size_t{256});
            };
            if (stride != aligned(layer.cpu_gate_up_w) + aligned(layer.cpu_up_w) + aligned(layer.cpu_down_w) ||
                !stride || streamed_expert_stride(layer, ctx, 1, minimum) != 0)
                throw std::runtime_error(std::string(dtype_name(dtype)) + " invalid streamed expert stride");
            const int capacity = streamed_expert_capacity(layer, stride);
            const auto map_bytes = detail::checked_align_up(E * sizeof(int32_t), size_t{256});
            auto* staging = reinterpret_cast<int32_t*>(ctx.moe_transfer_buffer(map_bytes + capacity * stride));
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0, out.nbytes(), ctx.stream()));
            const auto stream_groups = [&](MoeTraceWork* trace) {
                return stream_expert_groups(ctx, layer, ids, staging, stride, capacity, 0, minimum,
                    dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), trace);
            };
            auto slow_pcie = profile;
            slow_pcie.pcie_h2d_gbps = 0.1;
            ctx.set_device_profile(slow_pcie);
            if (!stream_groups(nullptr).empty()) throw std::runtime_error("Expert streaming ignored PCIe crossover");
            ctx.set_device_profile(profile);
            MoeTraceWork trace;
            const auto remaining = stream_groups(&trace);
            // The staged map leaves the small route on CPU. All three experts
            // share one transfer, with each projection packed contiguously.
            const auto staged = [&](const HostTensor& w) {
                return detail::checked_align_up(3 * w.bytes().size() / E, size_t{256});
            };
            const auto transferred = map_bytes + staged(layer.cpu_gate_up_w) + staged(layer.cpu_up_w) + staged(layer.cpu_down_w);
            if (remaining.size() != ids.size() || remaining.back() != ids.back() ||
                !std::all_of(remaining.begin(), remaining.end() - 1, [](int32_t id) { return id == -1; }) ||
                trace.pcie_h2d_bytes != static_cast<int64_t>(transferred) || trace.streamed_routes != rows * top_k - 1)
                throw std::runtime_error(std::string(dtype_name(dtype)) + " expert groups did not stream");
            CpuMoeWorkspace workspace;
            std::vector<float> cold(input.size());
            if (cpu_moe_accumulate_layer(nullptr, workspace, layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w,
                remaining.data(), weights.data<float>(), 0, 0, rows, top_k, input.data(), cold.data(),
                CpuMoeMode::ParallelF32) != 1) throw std::runtime_error("Expected one CPU fallback route");
            auto actual = ctx.download(out);
            for (size_t i = 0; i < cold.size(); ++i) actual.data<float>()[i] += cold[i];
            const double error = codec_rel_l2({actual.data<float>(), cold.size()}, reference);
            // Both the input and the post-SwiGLU activation are quantized to Q8_1.
            if (!(error < 0.025)) throw std::runtime_error(std::string(dtype_name(dtype)) +
                (split ? " split" : " fused") + " streamed expert relative L2 vs FP32: " + std::to_string(error));
        }
    }
    std::cout << "  [PASS] Streamed WeightCodec expert groups (split and fused), CPU crossover and parity\n";
}
