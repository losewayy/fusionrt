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
                    dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), true, trace);
            };
            auto slow_pcie = profile;
            slow_pcie.pcie_h2d_gbps = 0.1;
            ctx.set_device_profile(slow_pcie);
            if (stream_groups(nullptr)) throw std::runtime_error("Expert streaming ignored PCIe crossover");
            ctx.set_device_profile(profile);
            MoeTraceWork trace;
            if (!stream_groups(&trace)) throw std::runtime_error("Expert streaming was not selected");
            // The staged map leaves the small route on CPU. All three experts
            // share one transfer, with each projection packed contiguously.
            const auto staged = [&](const HostTensor& w) {
                return detail::checked_align_up(3 * w.bytes().size() / E, size_t{256});
            };
            const auto transferred = map_bytes + staged(layer.cpu_gate_up_w) + staged(layer.cpu_up_w) + staged(layer.cpu_down_w);
            if (staging[3] >= 0 || !std::all_of(staging, staging + 3, [](int32_t slot) { return slot >= 0; }) ||
                trace.pcie_h2d_bytes != static_cast<int64_t>(transferred) || trace.streamed_routes != rows * top_k - 1)
                throw std::runtime_error(std::string(dtype_name(dtype)) + " expert groups did not stream");
            CpuMoeWorkspace workspace;
            std::vector<float> cold(input.size());
            if (cpu_moe_accumulate_layer(nullptr, workspace, layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w,
                ids.data(), weights.data<float>(), 0, 0, rows, top_k, input.data(), cold.data(),
                CpuMoeMode::ParallelF32, false, nullptr, nullptr, nullptr, nullptr, nullptr, {staging, E}) != 1)
                throw std::runtime_error("Expected one CPU fallback route");
            auto actual = ctx.download(out);
            for (size_t i = 0; i < cold.size(); ++i) actual.data<float>()[i] += cold[i];
            const double error = codec_rel_l2({actual.data<float>(), cold.size()}, reference);
            // Both the input and the post-SwiGLU activation are quantized to Q8_1.
            if (!(error < 0.025)) throw std::runtime_error(std::string(dtype_name(dtype)) +
                (split ? " split" : " fused") + " streamed expert relative L2 vs FP32: " + std::to_string(error));
        }
    }
    std::cout << "  [PASS] Streamed WeightCodec expert groups (split and fused), CPU crossover and parity\n";

    // Compare the actual overlapped dispatch against the same quantized
    // branches executed serially, with an independently masked CPU route list.
    // The serial CPU expert uses the dispatcher's 32-element Q8_1 activation contract.
    constexpr int H = 256, I = 256;
    const auto& f = *std::ranges::find(codec_fixtures, DType::Q3_K, &CodecFixture::type);
    auto overlap_profile = profile;
    overlap_profile.cpu_q4_gemv_gbps = 1;
    ctx.set_device_profile(overlap_profile);
    for (const int m : {rows, 1}) {
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const bool decode = m == 1;
        CudaSparseMoELayer layer;
        layer.cfg.hidden_size = H;
        layer.cfg.intermediate_size = I;
        layer.cfg.num_experts = E;
        layer.cfg.top_k = top_k;
        layer.cfg.norm_topk_prob = true;
        layer.cfg.has_shared_expert = false;
        layer.cfg.gpu_resident_experts = decode ? 1 : 0;
        const auto gate = packed_fixture(f, {E, I, H});
        const auto up = packed_fixture(f, {E, I, H});
        const auto down = packed_fixture(f, {E, H, I});
        const int first_cold = layer.cfg.gpu_resident_experts;
        layer.cpu_gate_up_w = gate.slice_dim0(first_cold, E - first_cold);
        layer.cpu_up_w = up.slice_dim0(first_cold, E - first_cold);
        layer.cpu_down_w = down.slice_dim0(first_cold, E - first_cold);
        if (decode) {
            layer.gpu_gate_up_w = ctx.upload(gate.slice_dim0(0, 1), false);
            layer.gpu_up_w = ctx.upload(up.slice_dim0(0, 1), false);
            layer.gpu_down_w = ctx.upload(down.slice_dim0(0, 1), false);
        }
        auto& pool = ctx.cpu_workers();
        layer.cpu_prepared_w = std::make_shared<CpuMoePreparedWeights>(CpuMoePreparedWeights{
            cpu_moe_prepare_weight(pool, layer.cpu_gate_up_w), cpu_moe_prepare_weight(pool, layer.cpu_up_w),
            cpu_moe_prepare_weight(pool, layer.cpu_down_w)});
        layer.norm_w = ctx.upload(model_io::make_ones_f32({H}), false);
        HostTensor router({E, H}, DType::F32);
        for (int e = 0; e < E; ++e) router.data<float>()[e * H + e] = e == 0 ? 2.f : 1.f;
        layer.router_w = ctx.upload(router, false);
        const auto stream = ctx.stream();
        for (int turn = 0; turn < 2; ++turn) {
            auto scratch = ctx.scratch_arena().scoped_rewind();
            HostTensor input({m, H}, DType::F32);
            const auto values = codec_input(m, H);
            std::copy(values.begin(), values.end(), input.data<float>());
            for (int r = 0; r < m; ++r) {
                auto* x = input.data<float>() + r * H;
                std::fill_n(x, E, 0.f);
                x[0] = x[1 + (r + turn) % (E - 1)] = 1.f;
            }
            auto actual = ctx.upload(input, false);
            auto serial = ctx.upload(input, false);
            const auto x = cuda_scratch(ctx, {m, H});
            const auto y = cuda_scratch(ctx, {m, H});
            const auto logits = cuda_scratch(ctx, {m, E});
            const auto di = cuda_scratch(ctx, {m, top_k}, DType::I32);
            const auto dw = cuda_scratch(ctx, {m, top_k});
            cuda_ops::rmsnorm_f32(serial.ptr<float>(), layer.norm_w.ptr<float>(), x.ptr<float>(), m, H,
                                  layer.cfg.rms_norm_eps, stream);
            cuda_ops::linear_f32(x.ptr<float>(), layer.router_w.ptr<float>(), logits.ptr<float>(), m, E, H, stream);
            cuda_ops::moe_topk_router_f32(logits.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), E, top_k, true,
                                         stream, nullptr, false, 1.f, 1, 1, m);
            auto ids = ctx.download(di);
            const auto weights = ctx.download(dw), host_x = ctx.download(x);
            if (decode) {
                const auto inter = cuda_scratch(ctx, {top_k, I});
                cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(), layer.gpu_gate_up_w.ptr(), f.type,
                    layer.gpu_up_w.ptr(), f.type, layer.gpu_down_w.ptr(), f.type, dw.ptr<float>(), y.ptr<float>(),
                    inter.ptr<float>(), H, I, top_k, 1, stream, 0, false, nullptr, nullptr, nullptr, 1,
                    &ctx.scratch_arena());
            } else {
                const auto stride = streamed_expert_stride(layer, ctx, m, minimum);
                const auto capacity = streamed_expert_capacity(layer, stride);
                const auto map_bytes = detail::checked_align_up(E * sizeof(int32_t), size_t{256});
                auto* staging = reinterpret_cast<int32_t*>(ctx.moe_transfer_buffer(map_bytes + capacity * stride));
                if (!stream_expert_groups(ctx, layer, {ids.data<int32_t>(), static_cast<size_t>(m * top_k)},
                    staging, stride, capacity, 0, minimum, x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
                    y.ptr<float>(), false, nullptr)) throw std::runtime_error("Expected streamed prefill routes");
            }
            ctx.synchronize(); // Deliberately serialize the reference GPU and CPU branches.
            for (int r = 0; r < m; ++r) {
                auto* route = ids.data<int32_t>() + r * top_k;
                if (route[0] != 0 || route[1] != 1 + (r + turn) % (E - 1))
                    throw std::runtime_error("Unexpected routes in heterogeneous MoE fixture");
                route[0] = -1;
            }
            HostTensor cold({m, H}, DType::F32);
            CpuMoeWorkspace workspace;
            if (cpu_moe_accumulate_layer(&pool, workspace, layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w,
                ids.data<int32_t>(), weights.data<float>(), first_cold, first_cold, m, top_k, host_x.data<float>(),
                cold.data<float>(), CpuMoeMode::ParallelQ8_1, false, nullptr, nullptr, nullptr,
                layer.cpu_prepared_w.get()) != m) throw std::runtime_error("Expected one CPU route per token");
            const auto dc = ctx.upload(cold, false);
            cuda_ops::moe_merge_residual_f32(y.ptr<float>(), dc.ptr<float>(), serial.ptr<float>(), m * H, true, stream);
            MoeTraceWork observation;
            layer.forward_prefill_cuda(ctx, actual, m, true, -1, -1, true, &observation);
            if (observation.cpu_routes != m || observation.hot_routes != (decode ? m : 0) ||
                observation.streamed_routes != (decode ? 0 : m))
                throw std::runtime_error("Heterogeneous dispatch did not run both branches");
            const auto expected = ctx.download(serial);
            const auto result = ctx.download(actual);
            if (!std::ranges::equal(expected.bytes(), result.bytes()))
                throw std::runtime_error(decode ? "Mixed decode differs from serial execution" :
                                                  "CPU + streamed MMQ differs from serial execution");
        }
    }
    std::cout << "  [PASS] Exact serial parity for CPU + streamed prefill and CPU + resident decode\n";
}
