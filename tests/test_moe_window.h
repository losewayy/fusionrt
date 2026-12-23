// Included inside namespace fusionrt::test from test_quant_codecs.cpp, after the
// codec fixtures. Exercises the elastic MoE window: dual-stream prefill parity,
// single-window degradation, partial coverage with CPU complement, large/small-T
// switching with lazy rebuild, cancel/retire safety and the decode PCIe split.
static void test_cuda_nvfp4_route_order(CudaContext& ctx, int tokens, int hidden, int experts) {
    // The down projection must cross a panel boundary and handle a short tail.
    constexpr int intermediate = 256, top_k = 4;
    const auto& fixture = *std::ranges::find(codec_fixtures, DType::NVFP4, &CodecFixture::type);
    const auto make_plane = [&](int n, int k, int salt) {
        auto plane = packed_fixture(fixture, {experts, n, k});
        const size_t expert_bytes = plane.storage.size() / experts;
        for (int expert = 0; expert < experts; ++expert) {
            for (size_t offset = 0; offset < expert_bytes; offset += fixture.bytes)
                plane.storage[expert * expert_bytes + offset + 5] ^= static_cast<uint8_t>((expert + 1) * salt);
        }
        return ctx.upload(plane, false);
    };

    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    const auto gate = make_plane(intermediate, hidden, 0x13);
    const auto up = make_plane(intermediate, hidden, 0x2d);
    const auto down = make_plane(hidden, intermediate, 0x37);
    HostTensor input({tokens, hidden}, DType::F32);
    const auto values = codec_input(tokens, hidden);
    std::copy(values.begin(), values.end(), input.data<float>());
    const auto x = ctx.upload(input, false);
    const auto y = cuda_scratch(ctx, {tokens, hidden});

    HostTensor ids({tokens, top_k}, DType::I32), weights({tokens, top_k}, DType::F32);
    constexpr std::array route_weights{0.37f, 0.29f, 0.21f, 0.13f};
    for (int row = 0; row < tokens; ++row) {
        for (int route = 0; route < top_k; ++route) {
            ids.data<int32_t>()[row * top_k + route] = (row + route) % 11 == 0
                ? -1 : (row + row / 7 + 2 * route) % experts;
            if (tokens == 1024) {
                // A single route averages 25.6 rows/expert (BM32); all routes
                // use BM64. Keep the same single-term quantization on both.
                constexpr std::array edges{1, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65};
                constexpr int count = static_cast<int>(edges.size());
                int id = count + (row + 3 * route) % (experts - count);
                if (route == 0) {
                    int n = row;
                    for (int j = 0; j < count; ++j) {
                        if (n < edges[j]) { id = j; break; }
                        n -= edges[j];
                    }
                } else if (!(row % 17)) id = -1;
                ids.data<int32_t>()[row * top_k + route] = id;
            }
            weights.data<float>()[row * top_k + route] = route_weights[route];
        }
    }
    const auto launch = [&](const Tensor& route_ids, const Tensor& route_scale, int routes, int first, int count) {
        const auto offset = static_cast<size_t>(first) * hidden;
        const auto route_offset = static_cast<size_t>(first) * routes;
        if (!cuda_ops::moe_grouped_mmq_f32(x.ptr<float>() + offset, route_ids.ptr<int32_t>() + route_offset,
                route_scale.ptr<float>() + route_offset, nullptr, gate, up, down, y.ptr<float>() + offset,
                count, hidden, intermediate, routes, experts, false, arena, ctx.stream(), 0))
            throw std::runtime_error("SM120 NVFP4 fixed-route fixture declined");
    };

    const size_t elements = tokens * hidden;
    std::vector<float> reference(elements, 0.0f);
    for (int route = 0; route < top_k; ++route) {
        auto route_scratch = arena.scoped_rewind();
        HostTensor one_id({tokens, 1}, DType::I32), one_weight({tokens, 1}, DType::F32);
        for (int row = 0; row < tokens; ++row) {
            one_id.data<int32_t>()[row] = ids.data<int32_t>()[row * top_k + route];
            one_weight.data<float>()[row] = weights.data<float>()[row * top_k + route];
        }
        const auto d_id = ctx.upload(one_id, false), d_weight = ctx.upload(one_weight, false);
        launch(d_id, d_weight, 1, 0, tokens);
        const auto wide = ctx.download(y);
        const auto* part = wide.data<float>();
        if (tokens == 512) {
            // One contribution per output, using the small-row (two K blocks) path.
            launch(d_id, d_weight, 1, 0, tokens / 2);
            launch(d_id, d_weight, 1, tokens / 2, tokens / 2);
            const auto term = ctx.download(y);
            if (std::memcmp(part, term.data<float>(), elements * sizeof(float)) != 0)
                throw std::runtime_error("SM120 NVFP4 wide tile changed a fixed route contribution");
        }
        for (size_t i = 0; i < elements; ++i) reference[i] += part[i];
    }

    const auto d_ids = ctx.upload(ids, false), d_weights = ctx.upload(weights, false);
    for (int run = 0; run < 3; ++run) {
        launch(d_ids, d_weights, top_k, 0, tokens);
        const auto output = ctx.download(y);
        if (std::memcmp(reference.data(), output.data<float>(), elements * sizeof(float)) != 0)
            throw std::runtime_error("SM120 NVFP4 output differs from the bitwise fixed-order route sum");
    }
    std::cout << "  [PASS] SM120 NVFP4 fixed routes: bitwise tile and route-sum parity\n";
}

static void test_cuda_native_nvfp4(CudaContext& ctx) {
    if (!cuda_ops::nvfp4_native_supported()) return;
    {
        // The four sub-block scales occupy different bytes of one MMA operand.
        // Each output reads exactly one sub-block, including the fourth.
        constexpr int rows = 16, width = 64, outputs = 8;
        HostTensor activation = model_io::make_zeros_f32({rows, width});
        HostTensor weight({outputs, width}, DType::NVFP4_SCALED);
        constexpr float global = 0.25f;
        for (int col = 0; col < outputs; ++col) {
            const int sub_block = col / 2;
            auto* block = weight.storage.data() + static_cast<size_t>(col) * dtype_type_size(weight.desc.dtype);
            block[sub_block] = 0x38; // E4M3 1.0
            block[4 + sub_block * 8 + col % 2] = 0x02; // E2M1 1.0
            std::memcpy(block + 36, &global, sizeof(global));
        }
        for (int row = 0; row < rows; ++row) {
            for (int sub_block = 0; sub_block < 4; ++sub_block) {
                activation.data<float>()[row * width + sub_block * 16] = 3.f + sub_block;
                activation.data<float>()[row * width + sub_block * 16 + 1] = 1.125f;
            }
        }
        auto& arena = ctx.scratch_arena();
        const auto rewind = arena.scoped_rewind();
        const auto x = ctx.upload(activation, false), w = ctx.upload(weight, false);
        const auto y = cuda_scratch(ctx, {rows, outputs});
        if (!cuda_ops::try_nvfp4_native_f32(x.ptr<float>(), nullptr, w.ptr(), weight.desc.dtype,
                y.ptr<float>(), rows, outputs, width, 0.f, arena, ctx.stream()))
            throw std::runtime_error("SM120 NVFP4 activation-scale fixture declined");
        const auto result = ctx.download(y);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < outputs; ++col) {
                const float expected = (col % 2 ? 1.125f : 3.f + col / 2) * global;
                const float actual = result.data<float>()[row * outputs + col];
                if (!(std::abs(actual - expected) < 0.005f))
                    throw std::runtime_error("SM120 NVFP4 activation scale mismatch at output " +
                        std::to_string(col) + ": " + std::to_string(actual) + " vs " + std::to_string(expected));
            }
        }
        std::cout << "  [PASS] SM120 NVFP4 packs all four activation scales\n";

        {
            constexpr int tiled_width = 256, tiled_rows = 17;
            HostTensor selected({tiled_width, tiled_width}, DType::NVFP4_SCALED);
            HostTensor values({tiled_rows, tiled_width}, DType::F32);
            const float samples[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            for (int col = 0; col < tiled_width; ++col) {
                auto* block = selected.storage.data() + (col * (tiled_width / 64) + col / 64) * 40;
                const int group = col % 64 / 16;
                block[group] = 0x38;
                block[4 + 8 * group + col % 8] = (col % 16 < 8) ? 0x02 : 0x20;
                std::memcpy(block + 36, &global, sizeof(global));
            }
            for (int m = 0; m < tiled_rows; ++m) for (int k = 0; k < tiled_width; ++k) {
                const float sign = ((m + (k >> 3) + (k >> 5)) & 1) ? -1.f : 1.f;
                values.data<float>()[m * tiled_width + k] = sign * samples[(m * 3 + k + (k >> 3) + (k >> 6)) % 8];
            }
            const auto matrix = ctx.upload(selected, false), input = ctx.upload(values, false);
            const auto dest = cuda_scratch(ctx, {tiled_rows, tiled_width});
            if (!cuda_ops::try_nvfp4_native_f32(input.ptr<float>(), nullptr, matrix.ptr(), matrix.dtype,
                    dest.ptr<float>(), tiled_rows, tiled_width, tiled_width, 0.f, arena, ctx.stream()))
                throw std::runtime_error("SM120 NVFP4 identity fixture declined");
            const auto got = ctx.download(dest);
            for (int i = 0; i < tiled_rows * tiled_width; ++i) {
                if (!(std::abs(got.data<float>()[i] - global * values.data<float>()[i]) <= 0.005f))
                    throw std::runtime_error("SM120 NVFP4 reused a stale K fragment at element " + std::to_string(i));
            }
            std::cout << "  [PASS] SM120 NVFP4 multi-tile K identity\n";
        }

        constexpr int tokens = 17, H = 256, I = 128, E = 4, K = 2;
        const auto& fixture = *std::ranges::find(codec_fixtures, DType::NVFP4_SCALED, &CodecFixture::type);
        auto gate = packed_fixture(fixture, {E, I, H});
        auto up = packed_fixture(fixture, {E, I, H});
        auto down = packed_fixture(fixture, {E, H, I});
        for (size_t j = 4; j < up.storage.size(); j += 40) up.storage[j] ^= 0x88;
        for (size_t j = 11; j < down.storage.size(); j += 40) down.storage[j] ^= 0x77;
        HostTensor scales({E}, DType::F32);
        for (int expert = 0; expert < E; ++expert) {
            const float scalar = 0.25f * (expert + 1);
            scales.data<float>()[expert] = scalar;
            for (auto* plane : {&gate, &up, &down}) {
                const size_t bytes = plane->storage.size() / E;
                auto* data = plane->storage.data() + expert * bytes;
                for (size_t b = 0; b < bytes; b += 40) {
                    data[b + 5] ^= static_cast<uint8_t>(expert * 0x13);
                    std::memcpy(data + b + 36, &scalar, sizeof(scalar));
                }
            }
        }
        HostTensor embeds({tokens, H}, DType::F32), routes({tokens, K}, DType::F32), ids({tokens, K}, DType::I32);
        const auto input = codec_input(tokens, H);
        std::copy(input.begin(), input.end(), embeds.data<float>());
        for (int m = 0; m < tokens; ++m) {
            ids.data<int32_t>()[m * K] = m % E;
            ids.data<int32_t>()[m * K + 1] = (m + 1) % E;
            routes.data<float>()[m * K] = 0.625f;
            routes.data<float>()[m * K + 1] = 0.375f;
        }
        const auto reference = codec_reference_moe(gate, up, down, input,
            {ids.data<int32_t>(), tokens * K}, {routes.data<float>(), tokens * K}, tokens, K);
        const auto d_x = ctx.upload(embeds, false), d_ids = ctx.upload(ids, false), d_routes = ctx.upload(routes, false);
        const auto d_gate = ctx.upload(gate, false), d_up = ctx.upload(up, false), d_down = ctx.upload(down, false);
        const auto d_output = cuda_scratch(ctx, {tokens, H});
        if (!cuda_ops::moe_grouped_mmq_f32(d_x.ptr<float>(), d_ids.ptr<int32_t>(), d_routes.ptr<float>(), nullptr,
                d_gate, d_up, d_down, d_output.ptr<float>(), tokens, H, I, K, E, false, arena, ctx.stream(), 0))
            throw std::runtime_error("SM120 NVFP4 grouped MoE fixture declined");
        const auto output = ctx.download(d_output);
        const double error = codec_rel_l2({output.data<float>(), reference.size()}, reference);
        if (!(error < 0.025)) throw std::runtime_error("SM120 NVFP4 grouped MoE exceeds the FP32 error bound");
        std::cout << "  [PASS] SM120 NVFP4 grouped MoE versus FP32, rel-L2=" << error << '\n';

        const auto bank = [&](const HostTensor& plane, const std::array<int, 2>& experts) {
            HostTensor packed({2, plane.desc.shape[1], plane.desc.shape[2]}, DType::NVFP4);
            const size_t bytes = plane.storage.size() / E;
            for (size_t slot = 0; slot < experts.size(); ++slot) {
                const auto* source = plane.storage.data() + experts[slot] * bytes;
                for (size_t b = 0; b < bytes / 40; ++b)
                    std::memcpy(packed.storage.data() + (slot * (bytes / 40) + b) * 36, source + b * 40, 36);
            }
            return ctx.upload(packed, false);
        };
        constexpr std::array hot{2, 0}, cold{3, 1};
        const std::array resident{bank(gate, hot), bank(up, hot), bank(down, hot)};
        const std::array streamed{bank(gate, cold), bank(up, cold), bank(down, cold)};
        HostTensor locations({E}, DType::I32);
        for (size_t slot = 0; slot < hot.size(); ++slot) {
            locations.data<int32_t>()[hot[slot]] = static_cast<int32_t>(slot);
            locations.data<int32_t>()[cold[slot]] = ~static_cast<int32_t>(slot);
        }
        const auto d_locations = ctx.upload(locations, false), d_scales = ctx.upload(scales, false);
        for (int r = 0; r < tokens * K; ++r)
            routes.data<float>()[r] *= scales.data<float>()[ids.data<int32_t>()[r]];
        const auto weighted_down = ctx.upload(routes, false);
        const cuda_ops::MoeWindowBank address{d_locations.ptr<int32_t>(),
            streamed[0].ptr(), streamed[1].ptr(), streamed[2].ptr()};
        if (!cuda_ops::moe_grouped_window_mmq_f32(d_x.ptr<float>(), d_ids.ptr<int32_t>(), weighted_down.ptr<float>(),
                resident[0], resident[1], resident[2], address, d_output.ptr<float>(), tokens, H, I, K, E, false,
                arena, ctx.stream(), {d_scales.ptr<float>(), d_scales.ptr<float>()}))
            throw std::runtime_error("SM120 NVFP4 rejected the compact signed expert window");
        const auto from_window = ctx.download(d_output);
        const std::span<const float> expected(output.data<float>(), reference.size());
        const double window_error = codec_rel_l2({from_window.data<float>(), reference.size()}, expected);
        if (!(window_error < 2e-6)) throw std::runtime_error("SM120 NVFP4 signed expert window changed output");
        std::cout << "  [PASS] SM120 NVFP4 permuted hot/cold windows and projection scales, rel-L2=" << window_error << '\n';
    }
    test_cuda_nvfp4_route_order(ctx, 512, 576, 5);
    using cuda_ops::nvfp4_sm120::grouped_tile_rows;
    static_assert(grouped_tile_rows(1024, 1024, 40, 768, 256, DType::NVFP4) == 32);
    static_assert(grouped_tile_rows(1024, 4096, 40, 768, 256, DType::NVFP4) == 64);
    static_assert(grouped_tile_rows(1024, 4096, 40, 576, 256, DType::NVFP4) == 32);
    static_assert(grouped_tile_rows(1024, 4096, 40, 768, 256, DType::NVFP4_SCALED) == 32);
    test_cuda_nvfp4_route_order(ctx, 1024, 768, 40);
}

static void test_cuda_layer_prefill_plan() {
    MiniGraph graph;
    graph.hidden_size = 32;
    graph.input_value = graph.new_value(32);
    const int first = graph.new_value(32), second = graph.new_value(32);
    graph.output_value = graph.new_value(32);
    graph.add_node({.op = OpKind::MOE_FFN_BLOCK, .inputs = {graph.input_value},
                    .out = first, .output_cols = 32, .layer_index = 0});
    graph.add_node({.op = OpKind::MOE_FFN_BLOCK, .inputs = {first},
                    .out = second, .output_cols = 32, .layer_index = 1});
    graph.add_node({.op = OpKind::ADD_RESIDUAL, .inputs = {second, second},
                    .out = graph.output_value, .output_cols = 32});
    CudaIRWorkspace workspace(graph);
    const auto plan = plan_cuda_layer_prefill(workspace);
    if (plan.size() != 3 || plan[0].boundary_value != first ||
        plan[1].input_value != first || plan[1].boundary_value != second || plan[2].input_value != second)
        throw std::runtime_error("Layer-major MoE plan did not preserve the residual order");

    // An edge over both cuts cannot be reconstructed from a single residual.
    graph.nodes.back().inputs[1] = graph.input_value;
    CudaIRWorkspace crossing(graph);
    if (!plan_cuda_layer_prefill(crossing).empty())
        throw std::runtime_error("Layer-major MoE plan discarded a live activation");
    std::cout << "  [PASS] MoE layer-major prefill IR boundary proof\n";
}

static void test_grouped_float_experts(CudaContext& ctx, int minimum, DType type, bool split) {
    // routes / E = 105 / 16 = 6 < 8 forces the scalar path while keeping M >= minimum.
    constexpr int M = 35, H = 256, I = 128, E = 16, K = 3;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    CudaSparseMoELayer layer;
    layer.model_layer_index = 0;
    layer.cfg.hidden_size = H;
    layer.cfg.intermediate_size = I;
    layer.cfg.num_experts = E;
    layer.cfg.top_k = K;
    layer.cfg.gpu_resident_experts = 0;
    layer.cfg.has_shared_expert = false;
    layer.geglu = split;
    // Give each row and expert distinct finite FP8 codes. Non-half-exact
    // scales make inadvertent FP16 staging observable on the scaled path.
    auto make_plane = [&](int n, int k, uint32_t seed) {
        HostTensor t({E, n, k}, type);
        const int block = static_cast<int>(dtype_block_size(type));
        const size_t stride = dtype_type_size(type);
        for (size_t j = 0; j < t.storage.size(); j += stride) {
            for (int i = 0; i < block; ++i) {
                seed = seed * 1664525u + 1013904223u;
                t.storage[j + i] = static_cast<uint8_t>(((seed >> 24) & 0x8f) | 0x20);
            }
            if (type == DType::F8_E4M3_SCALED) {
                const float scale = (1 + seed % 13) / 17.0f;
                std::memcpy(t.storage.data() + j + block, &scale, sizeof(scale));
            }
        }
        return t;
    };
    layer.cpu_gate_up_w = make_plane(split ? I : 2 * I, H, 1);
    if (split) layer.cpu_up_w = make_plane(I, H, 2);
    layer.cpu_down_w = make_plane(H, I, 3);
    HostTensor input({M, H}, DType::F32), ids({M, K}, DType::I32), weights({M, K}, DType::F32);
    const auto values = codec_input(M, H);
    std::copy(values.begin(), values.end(), input.data<float>());
    // Expert zero gets 34 routes (two full 16-route tiles plus a 2-route tail).
    // The last row contains no active route. Dyadic weights isolate projection
    // parity from contraction of the final route multiply and add.
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            ids.data<int32_t>()[m * K + k] = m == M - 1 ? -1 : (k == 0 ? 0 : 1 + (m + k) % (E - 1));
            weights.data<float>()[m * K + k] = k ? 0.25f : 0.5f;
        }
    }
    const auto x = ctx.upload(input, false), di = ctx.upload(ids, false), dw = ctx.upload(weights, false);
    constexpr std::array hot{2, 0, 4, 6, 8, 10, 12, 14}, cold{3, 1, 5, 7, 9, 11, 13, 15};
    HostTensor locations({E}, DType::I32);
    for (int s = 0; s < E / 2; ++s) {
        locations.data<int32_t>()[hot[s]] = s;
        locations.data<int32_t>()[cold[s]] = ~s;
    }
    const auto loc = ctx.upload(locations, false);
    const auto upload = [&](const auto& order) {
        const auto plane = [&](const HostTensor& t) {
            if (!t.desc.ndim) return Tensor{};
            HostTensor bank({static_cast<int64_t>(order.size()), t.desc.shape[1], t.desc.shape[2]}, type);
            const size_t unit = t.storage.size() / E;
            for (size_t i = 0; i < order.size(); ++i)
                std::memcpy(bank.storage.data() + i * unit, t.storage.data() + order[i] * unit, unit);
            return ctx.upload(bank, false);
        };
        return std::array{plane(layer.cpu_gate_up_w), plane(layer.cpu_up_w), plane(layer.cpu_down_w)};
    };
    const auto full = upload(std::array{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}),
               fixed = upload(hot), streamed = upload(cold);
    const auto ref = cuda_scratch(ctx, {M, H}), out = cuda_scratch(ctx, {M, H});
    const auto scratch = cuda_scratch(ctx, {M * K, I});
    // A null arena forces the indexed FP32 oracle, even if Q8 dispatch changes.
    cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(), full[0].ptr(), type,
        full[1].ptr(), type, full[2].ptr(), type, dw.ptr<float>(), ref.ptr<float>(), scratch.ptr<float>(),
        H, I, K, E, ctx.stream(), 0, layer.geglu, nullptr, nullptr, nullptr, M, nullptr);
    const auto expected = ctx.download(ref);
    const auto* y = expected.data<float>();
    if (!std::all_of(y, y + M * H, [](float v) { return std::isfinite(v); }) ||
        std::all_of(y, y + M * H, [](float v) { return v == 0.f; }))
        throw std::runtime_error("Degenerate indexed FP8 expert reference");
    const auto poison = [&]() {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0xff, out.nbytes(), ctx.stream()));
    };
    const auto check = [&](bool launched, const char* path) {
        if (!launched) throw std::runtime_error(std::string(path) + " declined FP8 expert fixture");
        const auto actual = ctx.download(out);
        if (!std::ranges::equal(expected.bytes(), actual.bytes()))
            throw std::runtime_error(std::string(path) + " differs from indexed FP32 expert projection");
    };
    poison();
    check(cuda_ops::moe_grouped_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), nullptr,
        full[0], full[1], full[2], out.ptr<float>(), M, H, I, K, E, layer.geglu, arena, ctx.stream()), "Grouped");
    const auto available = arena.capacity() - detail::checked_align_up(arena.used(), size_t{256});
    if (!cuda_ops::moe_grouped_window_fits(fixed[0], fixed[1], fixed[2], M, H, I, K, E, {}, available))
        throw std::runtime_error("FP8 grouped window preflight declined");
    const cuda_ops::MoeWindowBank bank{loc.ptr<int32_t>(), streamed[0].ptr(), streamed[1].ptr(), streamed[2].ptr()};
    poison();
    check(cuda_ops::moe_grouped_window_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
        fixed[0], fixed[1], fixed[2], bank, out.ptr<float>(), M, H, I, K, E, layer.geglu, arena, ctx.stream()),
        "Signed window");
    const auto stride = streamed_expert_stride(layer, ctx, M, minimum);
    if (!stride) throw std::runtime_error("FP8 cold expert stride declined");
    const auto bytes = detail::checked_align_up(E * sizeof(int32_t), size_t{256}) + E * stride;
    const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{2 * bytes, 2, 1});
    if (!window || !window->can_stream_full_layer(ctx, layer, M, minimum, false))
        throw std::runtime_error("FP8 full-layer streaming preflight declined");
    poison();
    check(window->stream_layer(ctx, layer, M, minimum, {}, nullptr, x.ptr<float>(), di.ptr<int32_t>(),
        dw.ptr<float>(), out.ptr<float>(), false, nullptr), "Full-layer streaming");

    // Verify non-dyadic softmax-normalized routing weights match the indexed oracle.
    HostTensor softmax_weights({M, K}, DType::F32);
    for (int m = 0; m < M; ++m) {
        std::array<float, K> raw{};
        float denom = 0.f;
        for (int k = 0; k < K; ++k) {
            raw[k] = std::exp(0.37f * static_cast<float>((m * 7 + k * 5) % 11) - 1.5f);
            denom += raw[k];
        }
        for (int k = 0; k < K; ++k) softmax_weights.data<float>()[m * K + k] = raw[k] / denom;
    }
    const auto dsw = ctx.upload(softmax_weights, false);
    cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(), full[0].ptr(), type,
        full[1].ptr(), type, full[2].ptr(), type, dsw.ptr<float>(), ref.ptr<float>(), scratch.ptr<float>(),
        H, I, K, E, ctx.stream(), 0, layer.geglu, nullptr, nullptr, nullptr, M, nullptr);
    poison();
    if (!cuda_ops::moe_grouped_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dsw.ptr<float>(), nullptr,
            full[0], full[1], full[2], out.ptr<float>(), M, H, I, K, E, layer.geglu, arena, ctx.stream()))
        throw std::runtime_error("Grouped FP8 softmax-weight fixture declined");
    const auto soft_ref = ctx.download(ref), soft_got = ctx.download(out);
    if (!(codec_rel_l2({soft_got.data<float>(), static_cast<size_t>(M * H)},
                       {soft_ref.data<float>(), static_cast<size_t>(M * H)}) < 1e-6))
        throw std::runtime_error("Grouped FP8 softmax-weight output differs from indexed FP32 oracle");
}

static void test_grouped_float_experts_tc(CudaContext& ctx, int minimum, DType type, bool split,
                                          int M, int E, int K) {
    constexpr int H = 256, I = 128;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    CudaSparseMoELayer layer;
    layer.model_layer_index = 0;
    layer.cfg.hidden_size = H;
    layer.cfg.intermediate_size = I;
    layer.cfg.num_experts = E;
    layer.cfg.top_k = K;
    layer.cfg.gpu_resident_experts = 0;
    layer.cfg.has_shared_expert = false;
    layer.geglu = split;
    auto make_plane = [&](int n, int k, uint32_t seed) {
        HostTensor t({E, n, k}, type);
        const int block = static_cast<int>(dtype_block_size(type));
        const size_t stride = dtype_type_size(type);
        for (size_t j = 0; j < t.storage.size(); j += stride) {
            for (int i = 0; i < block; ++i) {
                seed = seed * 1664525u + 1013904223u;
                t.storage[j + i] = static_cast<uint8_t>(((seed >> 24) & 0x8f) | 0x20);
            }
            if (type == DType::F8_E4M3_SCALED) {
                const float scale = (1 + seed % 13) / 17.0f;
                std::memcpy(t.storage.data() + j + block, &scale, sizeof(scale));
            }
        }
        return t;
    };
    layer.cpu_gate_up_w = make_plane(split ? I : 2 * I, H, 11);
    if (split) layer.cpu_up_w = make_plane(I, H, 23);
    layer.cpu_down_w = make_plane(H, I, 37);
    HostTensor input({M, H}, DType::F32), ids({M, K}, DType::I32), weights({M, K}, DType::F32);
    const auto values = codec_input(M, H);
    std::copy(values.begin(), values.end(), input.data<float>());
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            ids.data<int32_t>()[m * K + k] = m == M - 1 ? -1 : (k ? 1 + (m + k) % (E - 1) : 0);
            weights.data<float>()[m * K + k] = k ? 0.25f : 0.5f;
        }
    }
    const auto x = ctx.upload(input, false), di = ctx.upload(ids, false), dw = ctx.upload(weights, false);
    constexpr std::array hot{2, 0}, cold{3, 1};
    HostTensor locations({E}, DType::I32);
    for (int s = 0; s < E / 2; ++s) {
        locations.data<int32_t>()[hot[s]] = s;
        locations.data<int32_t>()[cold[s]] = ~s;
    }
    const auto loc = ctx.upload(locations, false);
    const auto upload = [&](const auto& order) {
        const auto plane = [&](const HostTensor& t) {
            if (!t.desc.ndim) return Tensor{};
            HostTensor bank({static_cast<int64_t>(order.size()), t.desc.shape[1], t.desc.shape[2]}, type);
            const size_t unit = t.storage.size() / E;
            for (size_t i = 0; i < order.size(); ++i)
                std::memcpy(bank.storage.data() + i * unit, t.storage.data() + order[i] * unit, unit);
            return ctx.upload(bank, false);
        };
        return std::array{plane(layer.cpu_gate_up_w), plane(layer.cpu_up_w), plane(layer.cpu_down_w)};
    };
    const auto full = upload(std::array{0, 1, 2, 3}), fixed = upload(hot), streamed = upload(cold);
    const auto ref = cuda_scratch(ctx, {M, H}), out = cuda_scratch(ctx, {M, H});
    const auto scratch = cuda_scratch(ctx, {M * K, I});
    cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(), full[0].ptr(), type,
        full[1].ptr(), type, full[2].ptr(), type, dw.ptr<float>(), ref.ptr<float>(), scratch.ptr<float>(),
        H, I, K, E, ctx.stream(), 0, layer.geglu, nullptr, nullptr, nullptr, M, nullptr);
    const auto expected = ctx.download(ref);
    const auto* y = expected.data<float>();
    if (!std::all_of(y, y + M * H, [](float v) { return std::isfinite(v); }) ||
        std::all_of(y, y + M * H, [](float v) { return v == 0.f; }))
        throw std::runtime_error("Degenerate indexed FP8 TC expert reference");

    const auto poison = [&]() {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0xff, out.nbytes(), ctx.stream()));
    };
    poison();
    if (!cuda_ops::moe_grouped_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), nullptr,
            full[0], full[1], full[2], out.ptr<float>(), M, H, I, K, E, layer.geglu, arena, ctx.stream()))
        throw std::runtime_error("Grouped FP8 TC fixture declined");
    const auto grouped = ctx.download(out);
    const double err = codec_rel_l2({grouped.data<float>(), static_cast<size_t>(M * H)},
                                    {expected.data<float>(), static_cast<size_t>(M * H)});
    if (!(err < 5e-3))
        throw std::runtime_error("Grouped FP8 TC exceeds rel-L2 bound vs indexed FP32: " + std::to_string(err));

    const auto available = arena.capacity() - detail::checked_align_up(arena.used(), size_t{256});
    if (!cuda_ops::moe_grouped_window_fits(fixed[0], fixed[1], fixed[2], M, H, I, K, E, {}, available))
        throw std::runtime_error("FP8 TC grouped window preflight declined");
    const cuda_ops::MoeWindowBank bank{loc.ptr<int32_t>(), streamed[0].ptr(), streamed[1].ptr(), streamed[2].ptr()};
    poison();
    if (!cuda_ops::moe_grouped_window_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
            fixed[0], fixed[1], fixed[2], bank, out.ptr<float>(), M, H, I, K, E, layer.geglu, arena, ctx.stream()))
        throw std::runtime_error("Signed window FP8 TC fixture declined");
    const auto windowed = ctx.download(out);
    if (!std::ranges::equal(grouped.bytes(), windowed.bytes()))
        throw std::runtime_error("Signed window FP8 TC differs bitwise from Grouped");

    const auto stride = streamed_expert_stride(layer, ctx, M, minimum);
    if (!stride) throw std::runtime_error("FP8 TC cold expert stride declined");
    const auto bytes = detail::checked_align_up(E * sizeof(int32_t), size_t{256}) + E * stride;
    const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{2 * bytes, 2, 1});
    if (!window || !window->can_stream_full_layer(ctx, layer, M, minimum, false))
        throw std::runtime_error("FP8 TC full-layer streaming preflight declined");
    poison();
    if (!window->stream_layer(ctx, layer, M, minimum, {}, nullptr, x.ptr<float>(), di.ptr<int32_t>(),
            dw.ptr<float>(), out.ptr<float>(), false, nullptr))
        throw std::runtime_error("Full-layer streaming FP8 TC fixture declined");
    const auto streamed_out = ctx.download(out);
    if (!std::ranges::equal(grouped.bytes(), streamed_out.bytes()))
        throw std::runtime_error("Full-layer streaming FP8 TC differs bitwise from Grouped");
}

static void test_planar_channel_fp8_fused_grouped(CudaContext& ctx, int rows, int hidden, int inter,
                                                  int E, int K, bool geglu, size_t extra_stride_pad = 0) {
    constexpr DType type = DType::F8_E4M3_SCALED;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    const int routes = rows * K;
    const int tile_rows = cuda_ops::fp8_grouped_tile_rows(rows, routes, E);
    const int capacity = static_cast<int>(std::min<int64_t>(routes, int64_t{routes / tile_rows} + E));

    auto make_interleaved = [&](int n, int k, uint32_t seed) {
        HostTensor t({E, n, k}, type);
        const int blocks_per_row = k / 128;
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < n; ++r) {
                seed = seed * 1664525u + 1013904223u;
                const float scale = (1 + (seed % 13)) / 17.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    uint8_t* blk = t.storage.data() +
                        ((static_cast<size_t>(e) * n + r) * blocks_per_row + b) * 132;
                    for (int i = 0; i < 128; ++i) {
                        seed = seed * 1664525u + 1013904223u;
                        blk[i] = static_cast<uint8_t>(((seed >> 24) & 0x8f) | 0x20);
                    }
                    std::memcpy(blk + 128, &scale, sizeof(scale));
                }
            }
        }
        return t;
    };

    auto pack_planar = [&](const HostTensor& interleaved, const std::vector<int>& order, size_t stride) {
        const int slots = static_cast<int>(order.size());
        const int n = static_cast<int>(interleaved.desc.shape[1]);
        const int k = static_cast<int>(interleaved.desc.shape[2]);
        const int blocks_per_row = k / 128;
        HostTensor raw({static_cast<int64_t>(static_cast<size_t>(slots) * stride)}, DType::U8);
        std::fill(raw.storage.begin(), raw.storage.end(), uint8_t{0});
        for (int s = 0; s < slots; ++s) {
            const int e = order[s];
            uint8_t* dst = raw.storage.data() + static_cast<size_t>(s) * stride;
            auto* scales = reinterpret_cast<float*>(dst + static_cast<size_t>(n) * k);
            for (int r = 0; r < n; ++r) {
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = interleaved.storage.data() +
                        ((static_cast<size_t>(e) * n + r) * blocks_per_row + b) * 132;
                    std::memcpy(dst + static_cast<size_t>(r) * k + b * 128, blk, 128);
                    if (b == 0) std::memcpy(scales + r, blk + 128, sizeof(float));
                }
            }
        }
        return raw;
    };

    const auto make_desc = [&](int slots, int n, int k, const Tensor& backing) {
        return Tensor::make_contiguous({slots, n, k}, type, Backend::CUDA, backing.data);
    };

    const HostTensor h_gate = make_interleaved(inter, hidden, 101);
    const HostTensor h_up = make_interleaved(inter, hidden, 211);
    const HostTensor h_down = make_interleaved(hidden, inter, 307);

    const size_t g_stride = cuda_ops::channel_fp8_planar_bytes(inter, hidden) + extra_stride_pad;
    const size_t u_stride = cuda_ops::channel_fp8_planar_bytes(inter, hidden) + extra_stride_pad;
    const size_t d_stride = cuda_ops::channel_fp8_planar_bytes(hidden, inter) + extra_stride_pad;
    const cuda_ops::MoeExpertStrides strides{g_stride, u_stride, d_stride};

    const std::vector<int> full_order{0, 1, 2, 3};
    const std::vector<int> hot_order{2, 0};
    const std::vector<int> cold_order{3, 1};

    const auto full_g_buf = ctx.upload(pack_planar(h_gate, full_order, g_stride), false);
    const auto full_u_buf = ctx.upload(pack_planar(h_up, full_order, u_stride), false);
    const auto full_d_buf = ctx.upload(pack_planar(h_down, full_order, d_stride), false);
    const auto hot_g_buf = ctx.upload(pack_planar(h_gate, hot_order, g_stride), false);
    const auto hot_u_buf = ctx.upload(pack_planar(h_up, hot_order, u_stride), false);
    const auto hot_d_buf = ctx.upload(pack_planar(h_down, hot_order, d_stride), false);
    const auto cold_g_buf = ctx.upload(pack_planar(h_gate, cold_order, g_stride), false);
    const auto cold_u_buf = ctx.upload(pack_planar(h_up, cold_order, u_stride), false);
    const auto cold_d_buf = ctx.upload(pack_planar(h_down, cold_order, d_stride), false);

    const Tensor full_g = make_desc(E, inter, hidden, full_g_buf);
    const Tensor full_u = make_desc(E, inter, hidden, full_u_buf);
    const Tensor full_d = make_desc(E, hidden, inter, full_d_buf);
    const Tensor hot_g = make_desc(2, inter, hidden, hot_g_buf);
    const Tensor hot_u = make_desc(2, inter, hidden, hot_u_buf);
    const Tensor hot_d = make_desc(2, hidden, inter, hot_d_buf);

    const auto oracle_g = ctx.upload(h_gate, false);
    const auto oracle_u = ctx.upload(h_up, false);
    const auto oracle_d = ctx.upload(h_down, false);

    HostTensor input({rows, hidden}, DType::F32), ids({rows, K}, DType::I32), weights({rows, K}, DType::F32);
    const auto values = codec_input(rows, hidden);
    std::copy(values.begin(), values.end(), input.data<float>());
    for (int m = 0; m < rows; ++m) {
        float denom = 0.0f;
        std::vector<float> raw_w(K);
        for (int k = 0; k < K; ++k) {
            const bool drop = (m == rows - 1) || (k == K - 1 && (m % 13 == 0));
            ids.data<int32_t>()[m * K + k] = drop ? -1 : ((m + k * 3) % E);
            raw_w[k] = std::exp(0.31f * static_cast<float>((m * 5 + k * 7) % 11) - 1.2f);
            denom += raw_w[k];
        }
        for (int k = 0; k < K; ++k) weights.data<float>()[m * K + k] = raw_w[k] / denom;
    }
    HostTensor locations({E}, DType::I32);
    for (int s = 0; s < E / 2; ++s) {
        locations.data<int32_t>()[hot_order[s]] = s;
        locations.data<int32_t>()[cold_order[s]] = ~s;
    }

    const auto x = ctx.upload(input, false);
    const auto di = ctx.upload(ids, false);
    const auto dw = ctx.upload(weights, false);
    const auto loc = ctx.upload(locations, false);
    const auto ref = cuda_scratch(ctx, {rows, hidden});
    const auto out = cuda_scratch(ctx, {rows, hidden});
    const auto scratch = cuda_scratch(ctx, {routes, inter});

    // Exact FP32 oracle via indexed GEMV (null arena skips Q8 quantization).
    cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), di.ptr<int32_t>(),
        oracle_g.ptr(), type, oracle_u.ptr(), type, oracle_d.ptr(), type,
        dw.ptr<float>(), ref.ptr<float>(), scratch.ptr<float>(),
        hidden, inter, K, E, ctx.stream(), 0, geglu, nullptr, nullptr, nullptr, rows, nullptr);
    const auto expected = ctx.download(ref);

    const auto poison = [&]() {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0xff, out.nbytes(), ctx.stream()));
    };

    // 1. Direct planar fused ChannelFp8 grouped MoE.
    poison();
    if (!cuda_ops::moe_grouped_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), nullptr,
            full_g, full_u, full_d, out.ptr<float>(), rows, hidden, inter, K, E, geglu,
            arena, ctx.stream(), 0, {}, MappedWeightLayout::ChannelFp8, strides))
        throw std::runtime_error("Fused planar ChannelFp8 grouped MoE declined");
    const auto got = ctx.download(out);
    const size_t total_elems = static_cast<size_t>(rows) * hidden;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        const float a = got.data<float>()[i];
        const float b = expected.data<float>()[i];
        if (!std::isfinite(a))
            throw std::runtime_error("Fused planar ChannelFp8 produced non-finite output");
        dot += static_cast<double>(a) * b;
        na += static_cast<double>(a) * a;
        nb += static_cast<double>(b) * b;
    }
    for (int c = 0; c < hidden; ++c) {
        if (got.data<float>()[static_cast<size_t>(rows - 1) * hidden + c] != 0.0f)
            throw std::runtime_error("Fused planar ChannelFp8 inactive row was not zeroed");
    }
    const double rel = codec_rel_l2({got.data<float>(), total_elems}, {expected.data<float>(), total_elems});
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    if (!(rel < 5e-3 && cos_sim > 0.9999))
        throw std::runtime_error("Fused planar ChannelFp8 accuracy mismatch: rel=" +
            std::to_string(rel) + " cos=" + std::to_string(cos_sim));

    // 2. Mixed resident + cold streamed bank with permuted expert locations.
    const cuda_ops::MoeWindowBank bank{
        loc.ptr<int32_t>(), cold_g_buf.data, cold_u_buf.data, cold_d_buf.data,
        MappedWeightLayout::ChannelFp8, g_stride, u_stride, d_stride};
    poison();
    if (!cuda_ops::moe_grouped_window_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
            hot_g, hot_u, hot_d, bank, out.ptr<float>(), rows, hidden, inter, K, E, geglu,
            arena, ctx.stream()))
        throw std::runtime_error("Fused planar ChannelFp8 windowed MoE declined");
    const auto windowed = ctx.download(out);
    if (!std::ranges::equal(got.bytes(), windowed.bytes()))
        throw std::runtime_error("Fused planar ChannelFp8 windowed output differs bitwise from direct");

    // 3. Compact striped workspace preflight and tight-arena BF16 execution proof.
    const auto aligned_total = [](std::initializer_list<size_t> sizes) {
        size_t off = 0;
        for (size_t s : sizes) off = detail::checked_align_up(off, size_t{256}) + s;
        return off;
    };
    const size_t tile_bytes = static_cast<size_t>(capacity) * 3 * sizeof(int32_t);
    const size_t down_bytes = static_cast<size_t>(routes) * std::min(hidden, 256) * sizeof(float);
    const size_t compact_float_bytes = aligned_total({
        static_cast<size_t>(E) * sizeof(int32_t), static_cast<size_t>(E) * sizeof(int32_t),
        static_cast<size_t>(routes) * sizeof(int32_t), tile_bytes, sizeof(int32_t),
        static_cast<size_t>(routes) * 2 * inter * sizeof(float), down_bytes});
    const size_t compact_planar_bytes = aligned_total({
        static_cast<size_t>(E) * sizeof(int32_t), static_cast<size_t>(E) * sizeof(int32_t),
        static_cast<size_t>(routes) * sizeof(int32_t), tile_bytes, sizeof(int32_t),
        static_cast<size_t>(routes) * inter * sizeof(uint16_t), down_bytes});
    if (!(compact_planar_bytes < compact_float_bytes))
        throw std::runtime_error("Expected compact planar FP8 workspace to be smaller than striped float workspace");
    if (!cuda_ops::moe_grouped_window_fits(hot_g, hot_u, hot_d, rows, hidden, inter, K, E, {}, compact_float_bytes) ||
        cuda_ops::moe_grouped_window_fits(hot_g, hot_u, hot_d, rows, hidden, inter, K, E, {}, compact_float_bytes - 1))
        throw std::runtime_error("moe_grouped_window_fits did not match striped panel=256 workspace budget");

    CudaArena tight;
    tight.init(compact_planar_bytes);
    poison();
    if (!cuda_ops::moe_grouped_mmq_f32(x.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), nullptr,
            full_g, full_u, full_d, out.ptr<float>(), rows, hidden, inter, K, E, geglu,
            tight, ctx.stream(), 0, {}, MappedWeightLayout::ChannelFp8, strides))
        throw std::runtime_error("Fused planar ChannelFp8 declined tight compact BF16 arena");
    const auto tight_got = ctx.download(out);
    if (!std::ranges::equal(got.bytes(), tight_got.bytes()))
        throw std::runtime_error("Fused planar ChannelFp8 tight-arena output differs bitwise");
}

static void test_moe_decode_down_parallel_multirow(CudaContext& ctx) {
    constexpr int max_rows = 8, H = 256, I = 128, E = 4, K = 4;
    constexpr DType type = DType::F8_E4M3_SCALED;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    auto make_plane = [&](int n, int k, uint32_t seed) {
        HostTensor t({E, n, k}, type);
        const int block = static_cast<int>(dtype_block_size(type));
        const size_t stride = dtype_type_size(type);
        for (size_t j = 0; j < t.storage.size(); j += stride) {
            for (int i = 0; i < block; ++i) {
                seed = seed * 1664525u + 1013904223u;
                t.storage[j + i] = static_cast<uint8_t>(((seed >> 24) & 0x8f) | 0x20);
            }
            const float scale = (1 + seed % 13) / 17.0f;
            std::memcpy(t.storage.data() + j + block, &scale, sizeof(scale));
        }
        return ctx.upload(t, false);
    };
    const auto gate = make_plane(I, H, 11), up = make_plane(I, H, 23), down = make_plane(H, I, 37);
    HostTensor input({max_rows, H}, DType::F32), ids({max_rows, K}, DType::I32), weights({max_rows, K}, DType::F32);
    const auto values = codec_input(max_rows, H);
    std::copy(values.begin(), values.end(), input.data<float>());
    for (int m = 0; m < max_rows; ++m) {
        float denom = 0.f;
        for (int k = 0; k < K; ++k) {
            ids.data<int32_t>()[m * K + k] = (m == max_rows - 1 && k == K - 1) ? -1 : (m + k) % E;
            const float w = std::exp(0.29f * static_cast<float>((m * 3 + k * 7) % 9) - 1.0f);
            weights.data<float>()[m * K + k] = w;
            denom += w;
        }
        for (int k = 0; k < K; ++k) weights.data<float>()[m * K + k] /= denom;
    }
    HostTensor map_host({E}, DType::I32);
    constexpr std::array<int, E> perm{2, 0, 3, 1};
    for (int e = 0; e < E; ++e) map_host.data<int32_t>()[e] = perm[e];
    const auto dx = ctx.upload(input, false), di = ctx.upload(ids, false), dw = ctx.upload(weights, false);
    const auto dmap = ctx.upload(map_host, false);
    const auto ref = cuda_scratch(ctx, {max_rows, H}), out = cuda_scratch(ctx, {max_rows, H});
    const auto scratch = cuda_scratch(ctx, {max_rows * K, I});
    for (bool mapped : {false, true}) {
        const int32_t* slot_map = mapped ? dmap.ptr<int32_t>() : nullptr;
        for (int m = 0; m < max_rows; ++m) {
            cuda_ops::moe_indexed_swiglu_gemv(
                dx.ptr<float>() + m * H, di.ptr<int32_t>() + m * K,
                gate.ptr(), type, up.ptr(), type, down.ptr(), type,
                dw.ptr<float>() + m * K, ref.ptr<float>() + m * H, scratch.ptr<float>(),
                H, I, K, E, ctx.stream(), 0, false, nullptr, nullptr, slot_map, 1, nullptr);
        }
        const auto expected = ctx.download(ref);
        for (int rows = 2; rows <= max_rows; ++rows) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0xff, static_cast<size_t>(rows) * H * sizeof(float), ctx.stream()));
            cuda_ops::moe_indexed_swiglu_gemv(
                dx.ptr<float>(), di.ptr<int32_t>(),
                gate.ptr(), type, up.ptr(), type, down.ptr(), type,
                dw.ptr<float>(), out.ptr<float>(), scratch.ptr<float>(),
                H, I, K, E, ctx.stream(), 0, false, nullptr, nullptr, slot_map, rows, nullptr);
            const auto actual = ctx.download(out);
            const size_t nbytes = static_cast<size_t>(rows) * H * sizeof(float);
            if (std::memcmp(expected.bytes().data(), actual.bytes().data(), nbytes) != 0)
                throw std::runtime_error("Parallel MoE decode down M=" + std::to_string(rows) +
                    " differs from M=1 row-by-row");
        }
    }
    std::cout << "  [PASS] Parallel MoE decode down M=2..8 bitwise parity with M=1\n";
}

void test_cuda_moe_window(CudaContext& ctx) {
    const auto device = ctx.activate();
    test_cuda_layer_prefill_plan();
    test_cuda_native_nvfp4(ctx);
    struct Restore {
        CudaContext& ctx;
        DeviceProfile profile;
        bool q8;
        double frac;
        ~Restore() {
            ctx.set_device_profile(profile);
            ctx.set_cpu_moe_q8(q8);
            ctx.set_moe_pcie_frac(frac);
            ctx.attach_moe_window(make_cuda_moe_window(ctx, {}));
        }
    } restore{ctx, ctx.device_profile(), ctx.cpu_moe_q8(), ctx.moe_pcie_frac()};
    auto profile = restore.profile;
    profile.mmq_crossover_m = 16;
    profile.measured_hbm_bw_gbps = 256;
    profile.cpu_q4_gemv_gbps = 8;
    profile.pcie_h2d_gbps = 32;
    profile.pcie_latency_us = 0.1;
    profile.pcie_h2d_latency_us = profile.pcie_latency_us;
    ctx.set_device_profile(profile);
    ctx.set_cpu_moe_q8(true);
    const int minimum = cuda_mmq_prefill_min_rows(ctx);
    for (const auto type : {DType::F8_E4M3_SCALED, DType::F8_E4M3, DType::F8_E5M2})
        for (bool split : {false, true}) test_grouped_float_experts(ctx, minimum, type, split);
    std::cout << "  [PASS] FP8 grouped scalar (<16), signed window, softmax weights and full-layer parity with indexed FP32 experts\n";
    for (const auto type : {DType::F8_E4M3_SCALED, DType::F8_E4M3, DType::F8_E5M2})
        for (bool split : {false, true}) test_grouped_float_experts_tc(ctx, minimum, type, split, 35, 4, 3);
    test_grouped_float_experts_tc(ctx, minimum, DType::F8_E4M3_SCALED, true, 1024, 4, 2);
    std::cout << "  [PASS] FP8 grouped BF16 TC (BM=32/64), signed window and full-layer bitwise parity\n";
    test_planar_channel_fp8_fused_grouped(ctx, 128, 512, 256, 4, 2, false);
    test_planar_channel_fp8_fused_grouped(ctx, 128, 512, 256, 4, 2, true);
    test_planar_channel_fp8_fused_grouped(ctx, 128, 384, 256, 4, 2, false, 4);
    test_planar_channel_fp8_fused_grouped(ctx, 1024, 512, 256, 4, 2, false);
    test_planar_channel_fp8_fused_grouped(ctx, 1024, 512, 256, 4, 2, true);
    std::cout << "  [PASS] Fused planar ChannelFp8 Gate+Up+Act (BM=32/64, SwiGLU/GeGLU, striped down panel=256, tight BF16 arena)\n";
    test_moe_decode_down_parallel_multirow(ctx);
    const auto& f = *std::ranges::find(codec_fixtures, DType::Q3_K, &CodecFixture::type);
    constexpr int H = 256, I = 256, E = 8, K = 2;
    const auto gate = packed_fixture(f, {E, I, H});
    const auto up = packed_fixture(f, {E, I, H});
    const auto down = packed_fixture(f, {E, H, I});
    const auto aligned_unit = [](const HostTensor& w) {
        return detail::checked_align_up(w.bytes().size() / E, size_t{256});
    };
    const size_t stride = aligned_unit(gate) + aligned_unit(up) + aligned_unit(down);
    const size_t map_bytes = detail::checked_align_up(E * sizeof(int32_t), size_t{256});
    if (!stride) throw std::runtime_error("MoE window fixture stride");

    const auto make_layer = [&](int index, int resident) {
        CudaSparseMoELayer layer;
        layer.cfg.hidden_size = H;
        layer.cfg.intermediate_size = I;
        layer.cfg.num_experts = E;
        layer.cfg.top_k = K;
        layer.cfg.gpu_resident_experts = resident;
        layer.cfg.has_shared_expert = false;
        layer.model_layer_index = index;
        layer.cpu_gate_up_w = gate.slice_dim0(resident, E - resident);
        layer.cpu_up_w = up.slice_dim0(resident, E - resident);
        layer.cpu_down_w = down.slice_dim0(resident, E - resident);
        return layer;
    };
    const auto upload_routes = [&](int M, int top_k, int salt) {
        HostTensor x({M, H}, DType::F32), w({M, top_k}, DType::F32), idx({M, top_k}, DType::I32);
        const auto input = codec_input(M, H);
        std::copy(input.begin(), input.end(), x.data<float>());
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < top_k; ++k) {
                idx.data<int32_t>()[r * top_k + k] = (r + salt + k * 3) % E;
                w.data<float>()[r * top_k + k] = k == 0 ? 0.75f : 0.25f;
            }
        }
        return std::make_tuple(x, w, idx, input);
    };

    // --- Dual-window full-coverage prefill: rel-L2 vs FP32 and bitwise vs legacy ---
    {
        constexpr int M = 64;
        auto layer = make_layer(0, 0);
        auto [x, w, idx, input] = upload_routes(M, K, 0);
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), M * K}, {w.data<float>(), M * K}, M, K);
        const size_t window_bytes = map_bytes + E * stride;
        // Retire each fixture's host registrations before the next fixture
        // starts uploading unrelated buffers from the same heap.
        const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{2 * window_bytes, 2, 1});
        if (!window || window->windows() != 2) throw std::runtime_error("Dual window not planned");
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto out = cuda_scratch(ctx, {M, H});
        std::vector<int32_t> host_map(E, -2);
        MoeTraceWork trace;
        if (!window->stream_layer(ctx, layer, M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), false, &trace))
            throw std::runtime_error("Dual-window stream declined");
        if (std::any_of(host_map.begin(), host_map.end(), [](int32_t s) { return s < 0; }) ||
            trace.streamed_routes != M * K)
            throw std::runtime_error("Dual window did not cover every cold expert");
        auto actual = ctx.download(out);
        if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + M * H}, reference) < 0.025))
            throw std::runtime_error("Dual-window prefill rel-L2 vs FP32");
        // The legacy scratch path selects the same experts; route-k summation is
        // slot-order independent, so the two GPU paths must agree bitwise.
        const auto legacy = cuda_scratch(ctx, {M, H});
        auto* staging = reinterpret_cast<int32_t*>(ctx.moe_transfer_buffer(map_bytes + E * stride));
        if (!stream_expert_groups(ctx, layer, {idx.data<int32_t>(), M * K}, staging, stride, E, 0, minimum,
                dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), legacy.ptr<float>(), false, nullptr))
            throw std::runtime_error("Legacy stream declined");
        ctx.synchronize();
        const auto expected = ctx.download(legacy);
        if (!std::ranges::equal(expected.bytes(), actual.bytes()))
            throw std::runtime_error("Dual-window vs legacy prefill not bitwise");
    }
    std::cout << "  [PASS] MoE dual-window prefill parity (FP32 rel-L2 and bitwise vs legacy)\n";

    // A signed window map must select the same expert even when neither bank
    // is in logical order. Give every expert distinct weights.
    {
        constexpr int M = 211;
        const auto permute_rows = [&](HostTensor weight) {
            const auto bytes = row_nbytes(weight.desc.dtype, weight.desc.shape[2]);
            const auto per_expert = weight.bytes().size() / E;
            for (int e = 0; e < E; ++e) {
                auto* start = weight.storage.data() + e * per_expert;
                std::rotate(start, start + e * bytes, start + per_expert);
            }
            return weight;
        };
        const std::array logical{permute_rows(gate), permute_rows(up), permute_rows(down)};
        constexpr std::array<int, E / 2> hot{6, 0, 7, 2}, cold{5, 1, 4, 3};
        HostTensor locations({E}, DType::I32);
        for (size_t i = 0; i < hot.size(); ++i) {
            locations.data<int32_t>()[hot[i]] = static_cast<int32_t>(i);
            locations.data<int32_t>()[cold[i]] = ~static_cast<int32_t>(i);
        }
        const auto upload_bank = [&](const HostTensor& weight, const auto& order) {
            const size_t stride = weight.bytes().size() / E;
            HostTensor bank({static_cast<int64_t>(order.size()), weight.desc.shape[1], weight.desc.shape[2]}, weight.desc.dtype);
            for (size_t i = 0; i < order.size(); ++i)
                std::memcpy(bank.storage.data() + i * stride, weight.bytes().data() + order[i] * stride, stride);
            return ctx.upload(bank, false);
        };

        auto [x, w, idx, input] = upload_routes(M, K, 3);
        idx.data<int32_t>()[M * K - 1] = -1;
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto dl = ctx.upload(locations, false);
        const std::array full{ctx.upload(logical[0], false), ctx.upload(logical[1], false), ctx.upload(logical[2], false)};
        const std::array fixed{upload_bank(logical[0], hot), upload_bank(logical[1], hot), upload_bank(logical[2], hot)};
        const std::array window{upload_bank(logical[0], cold), upload_bank(logical[1], cold), upload_bank(logical[2], cold)};
        auto& arena = ctx.scratch_arena();
        auto rewind = arena.scoped_rewind();
        const auto expected = cuda_scratch(ctx, {M, H}), actual = cuda_scratch(ctx, {M, H});
        const auto available = arena.capacity() - detail::checked_align_up(arena.used(), size_t{256});
        const auto can_use_window = [&](size_t bytes, cuda_ops::MoeProjectionScales scales = {}) {
            return cuda_ops::moe_grouped_window_fits(fixed[0], fixed[1], fixed[2], M, H, I, K, E, scales, bytes);
        };
        if (!can_use_window(available) || can_use_window(256) ||
            can_use_window(available, {dw.ptr<float>(), nullptr}))
            throw std::runtime_error("MoE window preflight ignored its workspace or projection scales");
        const cuda_ops::MoeWindowBank bank{dl.ptr<int32_t>(), window[0].data, window[1].data, window[2].data};
        if (!cuda_ops::moe_grouped_mmq_f32(dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), nullptr,
                full[0], full[1], full[2], expected.ptr<float>(), M, H, I, K, E, false, arena, ctx.stream(), 0) ||
            !cuda_ops::moe_grouped_window_mmq_f32(dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
                fixed[0], fixed[1], fixed[2], bank, actual.ptr<float>(), M, H, I, K, E, false, arena, ctx.stream()))
            throw std::runtime_error("Shared MoE MMQ declined a valid signed location table");
        const auto reference = ctx.download(expected), result = ctx.download(actual);
        if (!std::ranges::equal(reference.bytes(), result.bytes()))
            throw std::runtime_error("Shared MoE MMQ changed output when experts moved between banks");

        // Exercise both a full activation pack and compact waves with a narrow
        // down panel. Neither may change the original summation or its addend.
        cuda_ops::add_residual_f32(expected.ptr<float>(), dx.ptr<float>(), expected.ptr<float>(), M * H, ctx.stream());
        const auto with_addend = ctx.download(expected);
        constexpr int row_tile = 64;
        const size_t route_bytes = M * K * (sizeof(int32_t) + row_nbytes(DType::Q8_1, I));
        const size_t reserved_bytes = 2 * row_tile * H * sizeof(float) + 512;
        const size_t gate_wave_bytes = row_tile * (row_nbytes(DType::Q8_1, H) + 2 * 32 * sizeof(float));
        CudaArena bounded;
        bounded.init(route_bytes + reserved_bytes + gate_wave_bytes + 4 * 256);
        const auto staging = cuda_scratch(ctx, {M, K * 16});
        for (auto* scratch : {&arena, &bounded}) {
            auto scope = scratch->scoped_rewind();
            const auto chunk = cuda_ops::reserve_moe_window_chunk(*scratch, staging, M, H, I, K, E, row_tile);
            if (!chunk.capacity || (scratch == &bounded ? chunk.wave_tiles == 0 || chunk.down_columns != 16
                                                       : chunk.wave_tiles != 0))
                throw std::runtime_error("Expected distinct full and bounded MoE chunk plans");
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(actual.ptr(), dx.ptr(), dx.nbytes(),
                                               cudaMemcpyDeviceToDevice, ctx.stream()));
            cuda_ops::moe_window_chunk_gate(chunk, dx.ptr<float>(), di.ptr<int32_t>(), fixed[0], fixed[1],
                bank, M, H, I, K, E, false, *scratch, ctx.stream());
            cuda_ops::moe_window_chunk_down(chunk, di.ptr<int32_t>(), dw.ptr<float>(), fixed[2], bank,
                actual.ptr<float>(), M, H, K, E, true, *scratch, ctx.stream());
            const auto chunked = ctx.download(actual);
            if (!std::ranges::equal(with_addend.bytes(), chunked.bytes()))
                throw std::runtime_error("Whole-chunk MoE differs from grouped MMQ in route-rank order");
        }
    }
    std::cout << "  [PASS] Grouped MMQ exact parity with permuted resident and streamed banks\n";

    // --- Single-window degradation and partial coverage with CPU complement ---
    for (const int slots : {E, 3}) {
        constexpr int M = 48;
        auto layer = make_layer(0, 0);
        auto [x, w, idx, input] = upload_routes(M, K, 1);
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), M * K}, {w.data<float>(), M * K}, M, K);
        const size_t window_bytes = map_bytes + static_cast<size_t>(slots) * stride;
        const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{window_bytes, 1, 1});
        if (window->windows() != 1) throw std::runtime_error("Single window not planned");
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto out = cuda_scratch(ctx, {M, H});
        cudaMemsetAsync(out.ptr(), 0, out.nbytes(), ctx.stream());
        std::vector<int32_t> host_map(E, -2);
        MoeTraceWork trace;
        if (!window->stream_layer(ctx, layer, M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), true, &trace))
            throw std::runtime_error("Single-window stream declined");
        const int covered = static_cast<int>(std::count_if(host_map.begin(), host_map.end(),
            [](int32_t s) { return s >= 0; }));
        if (covered != slots) throw std::runtime_error("Window coverage != planned slots");
        CpuMoeWorkspace workspace;
        std::vector<float> cold(M * H);
        const int cpu_routes = cpu_moe_accumulate_layer(nullptr, workspace, layer.cpu_gate_up_w, layer.cpu_up_w,
            layer.cpu_down_w, idx.data<int32_t>(), w.data<float>(), 0, 0, M, K, input.data(), cold.data(),
            CpuMoeMode::ParallelF32, false, nullptr, nullptr, nullptr, nullptr, nullptr, {host_map.data(), E});
        auto actual = ctx.download(out);
        for (int i = 0; i < M * H; ++i) actual.data<float>()[i] += cold[i];
        if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + M * H}, reference) < 0.025))
            throw std::runtime_error("Partial-window + CPU complement rel-L2");
        if (slots == E && cpu_routes != 0) throw std::runtime_error("Full window left CPU routes");
        if (slots == 3 && cpu_routes == 0) throw std::runtime_error("Partial window skipped CPU complement");
    }
    std::cout << "  [PASS] MoE single-window degradation and partial coverage CPU complement\n";

    // --- Multi-layer prefetch, then mid-pipeline retire and clean re-use ---
    {
        constexpr int M = 40;
        auto layer0 = make_layer(0, 0), layer1 = make_layer(1, 0);
        auto [x, w, idx, input] = upload_routes(M, K, 2);
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), M * K}, {w.data<float>(), M * K}, M, K);
        const size_t window_bytes = map_bytes + E * stride;
        for (const int pass : {0, 1}) {
            const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{2 * window_bytes, 2, 2});
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {M, H});
            std::vector<int32_t> host_map(E, -2);
            if (!window->stream_layer(ctx, layer0, M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                    dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), false, nullptr))
                throw std::runtime_error("Prefetch pass declined");
            // Layer 1 was prefetched into the other window; retiring now must drain
            // that in-flight copy without leaking events, streams or pinned memory.
            if (pass == 0) {
                window->retire();
                continue;
            }
            const auto out1 = cuda_scratch(ctx, {M, H});
            if (!window->stream_layer(ctx, layer1, M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                    dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out1.ptr<float>(), false, nullptr))
                throw std::runtime_error("Consumed prefetch declined");
            ctx.synchronize();
            const auto a = ctx.download(out), b = ctx.download(out1);
            if (!std::ranges::equal(a.bytes(), b.bytes()))
                throw std::runtime_error("Prefetched layer differs from direct upload");
            if (!(codec_rel_l2({b.data<float>(), b.data<float>() + M * H}, reference) < 0.025))
                throw std::runtime_error("Prefetched layer rel-L2");
        }
    }
    std::cout << "  [PASS] MoE cross-layer prefetch, cancel retire and re-use\n";

    // --- Decode PCIe split: off / explicit / auto, hit residency, mode switch ---
    {
        constexpr int DK = 4;
        auto layer = make_layer(0, 0);
        layer.cfg.top_k = DK;
        HostTensor x({1, H}, DType::F32), w({1, DK}, DType::F32), idx({1, DK}, DType::I32);
        const auto input = codec_input(1, H);
        std::copy(input.begin(), input.end(), x.data<float>());
        for (int k = 0; k < DK; ++k) {
            idx.data<int32_t>()[k] = k;
            w.data<float>()[k] = 1.0f / DK;
        }
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), DK}, {w.data<float>(), DK}, 1, DK);
        const size_t slice = map_bytes + 4 * stride;
        const auto run_decode = [&](double frac, bool expect_gpu, int token) {
            ctx.set_moe_pcie_frac(frac);
            auto window = make_cuda_moe_window(ctx, MoeWindowPlan{slice, 1, 1});
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {1, H});
            cudaMemsetAsync(out.ptr(), 0, out.nbytes(), ctx.stream());
            std::vector<int32_t> host_map(E, -2);
            MoeTraceWork trace;
            // Reuse the same window across tokens to exercise lazy hit residency.
            const bool gpu = window->decode_layer(ctx, layer, {idx.data<int32_t>(), DK},
                {w.data<float>(), DK}, host_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
                out.ptr<float>(), true, &trace);
            if (gpu != expect_gpu) throw std::runtime_error("Decode GPU participation mismatch");
            CpuMoeWorkspace workspace;
            std::vector<float> cold(H);
            cpu_moe_accumulate_layer(nullptr, workspace, layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w,
                idx.data<int32_t>(), w.data<float>(), 0, 0, 1, DK, input.data(), cold.data(),
                CpuMoeMode::ParallelF32, false, nullptr, nullptr, nullptr, nullptr, nullptr,
                gpu ? std::span<const int32_t>(host_map.data(), E) : std::span<const int32_t>{});
            auto actual = ctx.download(out);
            for (int i = 0; i < H; ++i) actual.data<float>()[i] += cold[i];
            if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, reference) < 0.025))
                throw std::runtime_error("Decode split rel-L2 (token " + std::to_string(token) + ")");
            return window;
        };
        run_decode(0.0, false, 0);     // split disabled: pure CPU complement
        run_decode(0.5, true, 1);      // explicit fraction admits cold experts
        auto window = run_decode(-1.0, true, 2);  // auto: positive admission under the fixture's cost profile
        // Second token on the same window hits the resident cache even with frac 0.
        ctx.set_moe_pcie_frac(0.0);
        {
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {1, H});
            cudaMemsetAsync(out.ptr(), 0, out.nbytes(), ctx.stream());
            std::vector<int32_t> host_map(E, -2);
            if (!window->decode_layer(ctx, layer, {idx.data<int32_t>(), DK}, {w.data<float>(), DK},
                    host_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(),
                    true, nullptr))
                throw std::runtime_error("Resident decode hit did not run on GPU");
        }
        window.reset();
        // Promote expert 0 to the fixed pool. A token without any remaining
        // window hits must still publish that eviction before the next GEMV.
        {
            auto promoted = run_decode(1.0, true, 3);
            layer.expert_to_slot.assign(E, -1);
            layer.expert_to_slot[0] = 0;
            ctx.set_moe_pcie_frac(0.0);
            HostTensor skip({1, DK}, DType::I32);
            skip.data<int32_t>()[0] = 0;
            for (int k = 1; k < DK; ++k) skip.data<int32_t>()[k] = DK + k - 1;
            const auto dskip = ctx.upload(skip, false);
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {1, H});
            std::vector<int32_t> host_map(E, -2);
            MoeTraceWork trace;
            if (promoted->decode_layer(ctx, layer, {skip.data<int32_t>(), DK}, {w.data<float>(), DK},
                    host_map.data(), dx.ptr<float>(), dskip.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(),
                    false, &trace) || host_map[0] != -1 || trace.pcie_h2d_bytes != E * sizeof(int32_t))
                throw std::runtime_error("Eviction-only decode did not publish the revised resident map");
            if (!promoted->decode_layer(ctx, layer, {idx.data<int32_t>(), DK}, {w.data<float>(), DK},
                    host_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(),
                    false, &trace) || trace.streamed_routes != DK - 1 || trace.pcie_h2d_bytes != E * sizeof(int32_t))
                throw std::runtime_error("Decode did not retain the unpromoted hits");
            std::array<float, DK> remaining{};
            std::copy_n(w.data<float>() + 1, DK - 1, remaining.begin() + 1);
            const auto expected = codec_reference_moe(gate, up, down, input,
                {idx.data<int32_t>(), DK}, remaining, 1, DK);
            auto actual = ctx.download(out);
            if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, expected) < 0.025))
                throw std::runtime_error("Promoted expert contributed twice after eviction-only decode");
            layer.expert_to_slot.clear();
        }
        // Full-layer resident fast path must bail out once a cached slot holds a
        // promoted expert, so decode_layer evicts it and avoids double-counting.
        {
            ctx.set_moe_pcie_frac(0.0);
            auto full_resident = make_cuda_moe_window(ctx, MoeWindowPlan{map_bytes + E * stride, 1, 1});
            full_resident->register_layers(ctx, std::span<const CudaSparseMoELayer>(&layer, 1));
            if (!full_resident->can_decode_full_layer(ctx, layer))
                throw std::runtime_error("Fully resident layer did not qualify for decode_full_layer");
            layer.expert_to_slot.assign(E, -1);
            layer.expert_to_slot[0] = 0;
            if (full_resident->can_decode_full_layer(ctx, layer))
                throw std::runtime_error("can_decode_full_layer stayed true after promoting a cached expert");
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {1, H});
            std::vector<int32_t> host_map(E, -2);
            MoeTraceWork trace;
            if (!full_resident->decode_layer(ctx, layer, {idx.data<int32_t>(), DK}, {w.data<float>(), DK},
                    host_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(),
                    false, &trace) || host_map[0] != -1 || trace.streamed_routes != DK - 1 ||
                trace.pcie_h2d_bytes != E * sizeof(int32_t))
                throw std::runtime_error("decode_layer did not evict and republish promoted expert from full-resident slice");
            std::array<float, DK> remaining{};
            std::copy_n(w.data<float>() + 1, DK - 1, remaining.begin() + 1);
            const auto expected = codec_reference_moe(gate, up, down, input,
                {idx.data<int32_t>(), DK}, remaining, 1, DK);
            auto actual = ctx.download(out);
            if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, expected) < 0.025))
                throw std::runtime_error("Promoted expert double-counted after full-resident fallback");
            if (!full_resident->can_decode_full_layer(ctx, layer))
                throw std::runtime_error("can_decode_full_layer did not re-enable after evicting the promoted expert");
            layer.expert_to_slot.clear();
        }
        // Consecutive admissions of a wide then a narrow expert must use
        // disjoint bounce slots. Do not download or synchronize between layers.
        {
            auto wide = make_layer(0, 0), narrow = make_layer(1, 0);
            wide.cfg.intermediate_size = 2 * I;
            wide.cpu_gate_up_w = packed_fixture(f, {E, 2 * I, H});
            wide.cpu_up_w = packed_fixture(f, {E, 2 * I, H});
            wide.cpu_down_w = packed_fixture(f, {E, H, 2 * I});
            wide.cfg.top_k = narrow.cfg.top_k = 1;
            wide.expert_to_slot.assign(E, -1);
            narrow.expert_to_slot.assign(E, -1);
            ctx.set_moe_pcie_frac(1.);
            auto mixed = make_cuda_moe_window(ctx, MoeWindowPlan{2 * map_bytes + E * 3 * stride, 1, 2});
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto a = cuda_scratch(ctx, {1, H}), b = cuda_scratch(ctx, {1, H});
            const auto admit = [&](const CudaSparseMoELayer& source, const Tensor& output) {
                std::array<int32_t, E> map{};
                MoeTraceWork trace;
                const auto bytes = source.cpu_gate_up_w.bytes().size() + source.cpu_up_w.bytes().size() +
                                   source.cpu_down_w.bytes().size();
                if (!mixed->decode_layer(ctx, source, {idx.data<int32_t>(), 1}, {w.data<float>(), 1},
                        map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), output.ptr<float>(),
                        false, &trace) || trace.pcie_h2d_bytes != static_cast<int64_t>(bytes / E + sizeof(map)))
                    throw std::runtime_error("Mixed-width admission or H2D payload accounting failed");
            };
            admit(wide, a);
            admit(narrow, b);
            const auto check = [&](const CudaSparseMoELayer& source, const Tensor& output) {
                const auto expected = codec_reference_moe(source.cpu_gate_up_w, source.cpu_up_w, source.cpu_down_w,
                    input, {idx.data<int32_t>(), 1}, {w.data<float>(), 1}, 1, 1);
                auto actual = ctx.download(output);
                if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, expected) < 0.025))
                    throw std::runtime_error("Mixed-width bounce DMA corrupted a resident expert");
            };
            check(wide, a);
            check(narrow, b);
        }
        // Switch from large-T prefill to Decode on one pool.
        {
            constexpr int M = 32;
            auto prefill = make_layer(0, 0);
            auto [px, pw, pidx, pinput] = upload_routes(M, K, 3);
            const auto pdx = ctx.upload(px, false), pdw = ctx.upload(pw, false), pdi = ctx.upload(pidx, false);
            auto rewind = ctx.scratch_arena().scoped_rewind();
            const auto out = cuda_scratch(ctx, {M, H});
            std::vector<int32_t> host_map(E, -2);
            const auto switched = make_cuda_moe_window(ctx, MoeWindowPlan{2 * (map_bytes + E * stride), 2, 1});
            if (!switched->stream_layer(ctx, prefill, M, minimum, {pidx.data<int32_t>(), M * K},
                    host_map.data(), pdx.ptr<float>(), pdi.ptr<int32_t>(), pdw.ptr<float>(), out.ptr<float>(),
                    false, nullptr))
                throw std::runtime_error("Decode->prefill mode switch declined");
            // Large-T back to small-T on the same pool: entering Resident now
            // bulk-populates each slice with the deterministic cold selection, so
            // the first decode already hits full hot residency (no CPU fallback).
            const auto lazy_decode = [&](double frac, bool expect_gpu) {
                ctx.set_moe_pcie_frac(frac);
                auto lazy_rewind = ctx.scratch_arena().scoped_rewind();
                const auto lazy_out = cuda_scratch(ctx, {1, H});
                cudaMemsetAsync(lazy_out.ptr(), 0, lazy_out.nbytes(), ctx.stream());
                std::vector<int32_t> lazy_map(E, -2);
                const bool gpu = switched->decode_layer(ctx, layer, {idx.data<int32_t>(), DK},
                    {w.data<float>(), DK}, lazy_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(),
                    lazy_out.ptr<float>(), true, nullptr);
                if (gpu != expect_gpu) throw std::runtime_error("Resident rebuild GPU participation mismatch");
                CpuMoeWorkspace workspace;
                std::vector<float> cold(H);
                cpu_moe_accumulate_layer(nullptr, workspace, layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w,
                    idx.data<int32_t>(), w.data<float>(), 0, 0, 1, DK, input.data(), cold.data(),
                    CpuMoeMode::ParallelF32, false, nullptr, nullptr, nullptr, nullptr, nullptr,
                    gpu ? std::span<const int32_t>(lazy_map.data(), E) : std::span<const int32_t>{});
                auto actual = ctx.download(lazy_out);
                for (int i = 0; i < H; ++i) actual.data<float>()[i] += cold[i];
                if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, reference) < 0.025))
                    throw std::runtime_error("Resident rebuild decode rel-L2");
            };
            lazy_decode(0.0, true);   // pre-populated slice: pure GPU, frac 0 still hits
            lazy_decode(0.5, true);   // already fully resident: nothing to admit
        }
    }
    std::cout << "  [PASS] MoE decode PCIe split (off/explicit/auto), hit residency and mode switching\n";

    // --- Zero-copy registered DMA with up-front layer registration ---
    {
        constexpr int M = 64;
        std::array<CudaSparseMoELayer, 2> layers{make_layer(0, 0), make_layer(1, 0)};
        auto [x, w, idx, input] = upload_routes(M, K, 4);
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), M * K}, {w.data<float>(), M * K}, M, K);
        const size_t window_bytes = map_bytes + E * stride;
        const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{2 * window_bytes, 2, 2});
        if (window->windows() != 2) throw std::runtime_error("Zero-copy window not planned");
        // Register all cold layers before the first stream so Layer 1 is prefetched
        // while Layer 0 runs and the DMA reads the pinned host tensors directly.
        window->register_layers(ctx, std::span<const CudaSparseMoELayer>(layers));
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto out0 = cuda_scratch(ctx, {M, H});
        std::vector<int32_t> host_map(E, -2);
        if (!window->stream_layer(ctx, layers[0], M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out0.ptr<float>(), false, nullptr))
            throw std::runtime_error("Zero-copy layer 0 declined");
        const auto out1 = cuda_scratch(ctx, {M, H});
        if (!window->stream_layer(ctx, layers[1], M, minimum, {idx.data<int32_t>(), M * K}, host_map.data(),
                dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out1.ptr<float>(), false, nullptr))
            throw std::runtime_error("Pre-registered layer 1 declined");
        ctx.synchronize();
        const auto r0 = ctx.download(out0), r1 = ctx.download(out1);
        if (!(codec_rel_l2({r0.data<float>(), r0.data<float>() + M * H}, reference) < 0.025))
            throw std::runtime_error("Zero-copy prefill rel-L2");
        if (!std::ranges::equal(r0.bytes(), r1.bytes()))
            throw std::runtime_error("Pre-registered prefetch differs from direct upload");
    }
    std::cout << "  [PASS] MoE zero-copy registered DMA with pre-registered prefetch\n";

    // --- Resident pre-population parity: Decode hits the cached cold set at token 0 ---
    {
        constexpr int DK = 4;
        auto layer = make_layer(0, 0);
        layer.cfg.top_k = DK;
        HostTensor x({1, H}, DType::F32), w({1, DK}, DType::F32), idx({1, DK}, DType::I32);
        const auto input = codec_input(1, H);
        std::copy(input.begin(), input.end(), x.data<float>());
        for (int k = 0; k < DK; ++k) { idx.data<int32_t>()[k] = k; w.data<float>()[k] = 1.0f / DK; }
        const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false), di = ctx.upload(idx, false);
        const auto reference = codec_reference_moe(gate, up, down, input,
            {idx.data<int32_t>(), DK}, {w.data<float>(), DK}, 1, DK);
        std::array<CudaSparseMoELayer, 1> layers{std::move(layer)};
        const auto window = make_cuda_moe_window(ctx, MoeWindowPlan{map_bytes + E * stride, 1, 1});
        window->register_layers(ctx, std::span<const CudaSparseMoELayer>(layers));  // bulk populates every slot
        ctx.set_moe_pcie_frac(0.0);
        auto rewind = ctx.scratch_arena().scoped_rewind();
        const auto out = cuda_scratch(ctx, {1, H});
        cudaMemsetAsync(out.ptr(), 0, out.nbytes(), ctx.stream());
        std::vector<int32_t> host_map(E, -2);
        const bool gpu = window->decode_layer(ctx, layers[0], {idx.data<int32_t>(), DK}, {w.data<float>(), DK},
            host_map.data(), dx.ptr<float>(), di.ptr<int32_t>(), dw.ptr<float>(), out.ptr<float>(), true, nullptr);
        if (!gpu) throw std::runtime_error("Resident pre-population did not run on GPU");
        if (std::any_of(host_map.begin(), host_map.end(), [](int32_t s) { return s < 0; }))
            throw std::runtime_error("Resident pre-population left slots unmapped");
        auto actual = ctx.download(out);
        if (!(codec_rel_l2({actual.data<float>(), actual.data<float>() + H}, reference) < 0.025))
            throw std::runtime_error("Resident pre-population parity");
    }
    std::cout << "  [PASS] MoE resident pre-population parity\n";

    // --- End-to-end dispatch wiring: the window covers every cold expert ---
    {
        constexpr int M = 128;
        auto layer = make_layer(0, 0);
        layer.cfg.norm_topk_prob = true;
        layer.norm_w = ctx.upload(model_io::make_ones_f32({H}), false);
        HostTensor router({E, H}, DType::F32);
        for (int e = 0; e < E; ++e) router.data<float>()[e * H + e] = 1.f;
        layer.router_w = ctx.upload(router, false);
        HostTensor input({M, H}, DType::F32);
        const auto values = codec_input(M, H);
        std::copy(values.begin(), values.end(), input.data<float>());
        const size_t window_bytes = map_bytes + E * stride;
        ctx.attach_moe_window(make_cuda_moe_window(ctx, MoeWindowPlan{2 * window_bytes, 2, 1}));
        auto x = ctx.upload(input, false);
        MoeTraceWork obs;
        layer.forward_prefill_cuda(ctx, x, M, true, -1, -1, true, &obs);
        ctx.synchronize();
        if (obs.streamed_routes != M * K || obs.cpu_routes != 0)
            throw std::runtime_error("Dispatch did not stream the full cold set through the window");
        const auto result = ctx.download(x);
        ctx.attach_moe_window(make_cuda_moe_window(ctx, {}));
        auto cpu = ctx.upload(input, false);
        MoeTraceWork cpu_work;
        layer.forward_prefill_cuda(ctx, cpu, M, true, -1, -1, false, &cpu_work);
        const auto reference = ctx.download(cpu);
        if (cpu_work.cpu_routes != M * K ||
            !(codec_rel_l2({result.data<float>(), M * H}, {reference.data<float>(), M * H}) < 0.025))
            throw std::runtime_error("Streamed MoE dispatch differs from the CPU cold path");
    }
    std::cout << "  [PASS] MoE window end-to-end dispatch full coverage\n";
}
