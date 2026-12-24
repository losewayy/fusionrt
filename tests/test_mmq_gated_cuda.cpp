#include <cstdlib>
#include <cstring>
#include <optional>

#include "test_support.h"
#include "fusionrt/repack.h"
#include "../src/models/cuda_ir.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/epilogue/gated_residual.h"
namespace fusionrt::test {
namespace {

constexpr int kInput = 512, kInter = 512;

class WideGatedMmqSetting {
public:
    WideGatedMmqSetting() {
        if (const char* initial = std::getenv(key)) original_ = initial;
    }
    ~WideGatedMmqSetting() { set(original_ ? original_->c_str() : nullptr); }

    static int set(const char* value) {
#ifdef _WIN32
        return _putenv_s(key, value ? value : "");
#else
        return value ? setenv(key, value, 1) : unsetenv(key);
#endif
    }

private:
    static constexpr const char* key = "FUSIONRT_WIDE_GATED_MMQ";
    std::optional<std::string> original_;
};

template<class Block>
Tensor make_gated_weight(CudaContext& ctx, std::mt19937_64& rng, DType dtype, int rows, int cols) {
    HostTensor host({rows, cols}, dtype);
    for (auto& byte : host.storage) byte = static_cast<uint8_t>(rng());
    for (auto& block : std::span(host.data<Block>(), host.storage.size() / sizeof(Block))) {
        if constexpr (std::is_array_v<decltype(block.d)>) {
            for (auto& scale : block.d) scale = fp32_to_fp16(0.0005f);
        } else {
            block.d = fp32_to_fp16(0.00002f);
            if constexpr (requires { block.dmin; }) block.dmin = fp32_to_fp16(0.0001f);
        }
    }
    return ctx.upload(host, false);
}

void check_hc_rounding(CudaContext& ctx) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    std::mt19937_64 rng(508);
    constexpr int rows = 8, width = 128, rank = 256;
    const auto w = make_gated_weight<BlockQ8_A>(ctx, rng, DType::Q8_A, 4 * width, rank);
    const auto x = ctx.upload(rand_f32({rows, rank}, rng), false);
    const auto res = ctx.upload(rand_f32({rows * 4, width}, rng), false);
    const auto norm = ctx.upload(rand_f32({4, width}, rng), false);
    const auto inv = ctx.upload(rand_f32({rows, 4}, rng), false);
    auto q = ctx.scratch_arena().alloc_tensor({rows, rank}, DType::Q8_1);
    auto y = ctx.scratch_arena().alloc_tensor({rows, width}, DType::F32);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), rows, rank, 0.f, ctx.stream());
    const cuda_ops::HcReadRows input{res.ptr<float>(), norm.ptr<float>(), inv.ptr<float>()};
    cuda_ops::hc_up_gemv_q8_a(q.ptr(), w.ptr(), input, y.ptr<float>(), width, ctx.stream(), rows);
    const auto batch = ctx.download(y);
    for (int i = 0; i < rows; ++i) {
        const cuda_ops::HcReadRows row{input.residual + i * 4 * width, input.norm, input.inverse_rms + i * 4};
        cuda_ops::hc_up_gemv_q8_a(q.ptr<BlockQ8_1>() + i * (rank / 32), w.ptr(), row,
                                   y.ptr<float>() + i * width, width, ctx.stream(), 1);
    }
    const auto scalar = ctx.download(y);
    if (std::memcmp(batch.data<float>(), scalar.data<float>(), rows * width * sizeof(float)) != 0)
        throw std::runtime_error("Packed HC product rounding diverged from single-row decode");
}

void check_gated_ir(CudaContext& ctx, std::mt19937_64& rng, const Tensor& gate, const Tensor& down,
                    int rows, OpKind producer, bool packed, bool geglu) {
    const int inter = static_cast<int>(down.shape[1]);
    const bool add = producer == OpKind::FUSED_ADD_RMSNORM_LINEAR;
    const bool norm = producer != OpKind::LINEAR;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto host_x = rand_f32({rows, kInput}, rng);
    const auto x = ctx.upload(host_x, false);
    const auto norm_w = ctx.upload(rand_f32({kInput}, rng, 1.f), false);
    auto output = arena.alloc_tensor({rows, kInput}, DType::F32);
    Tensor unused;
    MiniGraph graph;
    graph.hidden_size = kInput;
    const int input = graph.input_value = graph.new_value(kInput);
    int activation = input;
    if (packed) {
        activation = graph.new_value(kInput);
        graph.add_node({.op = OpKind::RMSNORM, .inputs = {input}, .out = activation, .output_cols = kInput,
                        .input_cols = kInput, .norm_weight = &norm_w, .share_quantized_activation = true});
    }
    const int gate_up = graph.new_value(2 * inter);
    const int residual = add ? graph.new_value(kInput) : -1;
    const int projected = graph.new_value(kInput);
    graph.add_node({.op = producer, .inputs = add ? std::vector{input, input} : std::vector{activation},
                    .out = gate_up, .residual_out = residual, .output_cols = 2 * inter, .input_cols = kInput,
                    .weight = &gate, .norm_weight = norm ? &norm_w : nullptr, .tag = "gate_up"});
    // The first live consumer can be separated from its producer by a dead node.
    const int dead = graph.add_node({.inputs = {gate_up}});
    graph.nodes[dead].alive = false;
    graph.add_node({.op = geglu ? OpKind::GEGLU_Q8_LINEAR : OpKind::SWIGLU_Q8_LINEAR,
                    .inputs = {gate_up}, .out = projected, .output_cols = kInput, .input_cols = inter,
                    .weight = &down, .tag = "down"});
    graph.output_value = projected;
    if (add) {
        graph.output_value = graph.new_value(kInput);
        graph.add_node({.op = OpKind::ADD_RESIDUAL, .inputs = {projected, residual},
                        .out = graph.output_value, .output_cols = kInput});
    }
    const auto end = static_cast<int>(graph.nodes.size());
    CudaIRSegment segment{0, end, input, graph.output_value, &output};
    CudaIRWorkspace ws(graph);
    const auto scratch_mark = arena.mark();

    auto execute = [&](bool expect_packed = true) {
        execute_ir_graph_cuda(graph, ws, ctx, x, unused, unused, rows, 0, 0,
            nullptr, nullptr, {}, {}, {}, {}, {}, true, nullptr, nullptr, nullptr, true, false, &segment);
        const auto dtype = expect_packed && graph.nextn_hidden != gate_up ? DType::Q8_1 : DType::F32;
        if (ws.bufs[gate_up].dtype != dtype || arena.mark() != scratch_mark)
            throw std::runtime_error("Gated MMQ IR selected the wrong path or leaked scratch");
    };
    auto capture = [&](CudaGraphExec& executable) {
        executable.capture(ctx.stream(), [&] { execute(); });
    };
    auto compare = [&](const HostTensor& actual, const HostTensor& expected, const char* what) {
        const size_t count = rows * kInput;
        const double error = codec_rel_l2({actual.data<float>(), count}, {expected.data<float>(), count});
        if (!(error < 0.002))
            throw std::runtime_error(std::string(dtype_name(gate.dtype)) + " M=" + std::to_string(rows) +
                                     " " + what + " relative L2=" + std::to_string(error));
    };
    {
        std::optional<WideGatedMmqSetting> wide_setting;
        std::optional<HostTensor> default_output;
        if (inter > kInter) {
            wide_setting.emplace();
            if (wide_setting->set("0")) throw std::runtime_error("Could not disable wide gated MMQ");
            execute(false);
            default_output.emplace(ctx.download(output));
            if (wide_setting->set("1")) throw std::runtime_error("Could not enable wide gated MMQ");
            prepare_cuda_ir_capture(graph, ctx, rows, true, false);
        }
        // Capture before any gated launch of this dtype/shape to exercise cold shared-memory opt-in.
        CudaGraphExec cold;
        capture(cold);
        cold.launch(ctx.stream());
        const auto cold_output = ctx.download(output);

        // An externally visible gate/up value forces the original FP32 path.
        graph.nextn_hidden = gate_up;
        execute();
        const auto expected = ctx.download(output);
        if (default_output) compare(*default_output, expected, "default vs visible gate/up");
        compare(cold_output, expected, "cold Graph vs separate gate/up");
        CudaGraphExec separate;
        capture(separate);

        graph.nextn_hidden = -1;
        execute();
        compare(ctx.download(output), expected, "eager vs separate gate/up");
        CudaGraphExec warm;
        capture(warm);
        const auto updated = rand_f32({rows, kInput}, rng);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(x.ptr(), updated.storage.data(), x.nbytes(),
                                           cudaMemcpyHostToDevice, ctx.stream()));
        separate.launch(ctx.stream());
        const auto updated_expected = ctx.download(output);
        cold.launch(ctx.stream());
        compare(ctx.download(output), updated_expected, "cold Graph replay with new input");
        warm.launch(ctx.stream());
        compare(ctx.download(output), updated_expected, "warm Graph replay with new input");
    }
    arena.reset(mark);
}

template<class Block>
void check_verify_projection(CudaContext& ctx, DType dtype, int K, int N) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    std::mt19937_64 rng(178);
    HostTensor host({N, K}, dtype);
    for (auto& b : std::span(host.data<Block>(), N * K / 256)) {
        for (auto& q : b.qs) {
            const auto bits = static_cast<uint32_t>(rng());
            std::memcpy(&q, &bits, sizeof(bits));
        }
        for (auto& d : b.d) d = fp32_to_fp16((int(rng() % 1025) - 512) * 0.00013f);
    }
    const auto w = ctx.upload(host, false);
    const auto x = ctx.upload(rand_f32({8, K}, rng), false);
    auto q8 = ctx.scratch_arena().alloc_tensor({8, K}, DType::Q8_1);
    auto ref = ctx.scratch_arena().alloc_tensor({9, N}, DType::F32);
    auto out = ctx.scratch_arena().alloc_tensor({9, N}, DType::F32);
    const auto s = ctx.stream();
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q8.ptr(), 8, K, 0.f, s);
    for (int m = 3; m <= 8; ++m) {
        // Request the generic DP4A path even when the Q8_A cache exceeds 48 KiB
        // and the launcher falls back to uncached reads. Poison one extra row.
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(ref.ptr(), 0xff, ref.nbytes(), s));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out.ptr(), 0xff, out.nbytes(), s));
        bool used_mma = true;
        if (!cuda_ops::gemv_batched_q8_1(q8.ptr(), w.ptr(), dtype, ref.ptr<float>(), m, N, K,
                                         s, {4, 1}, true, used_mma) || used_mma)
            throw std::runtime_error("Verify projection needs a DP4A reference");
        CudaLinearObservation observed;
        dispatch_q8_1_decode_rows(ctx, q8.ptr(), w, out.ptr<float>(), m, N, K, &observed);
        const auto path = dtype == DType::Q4_A && m >= 4 ? CudaLinearExecution::Int8Tensor : CudaLinearExecution::Dp4a;
        if (!observed.batched || observed.execution != path)
            throw std::runtime_error("Verify projection selected the wrong path");
        const auto expected = ctx.download(ref), actual = ctx.download(out);
        if (std::memcmp(expected.data<float>(), actual.data<float>(), ref.nbytes()))
            throw std::runtime_error("Verify projection differs bitwise from DP4A or overwrote a tail row");
    }
}

void check_repacked_q5(CudaContext& ctx, std::mt19937_64& rng) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    constexpr int M = 257, N = 149, K = 768;
    HostTensor raw({N, K}, DType::Q5_K);
    auto blocks = std::span(raw.data<BlockQ5_K>(), N * K / 256);
    for (auto& b : blocks) {
        for (auto& v : std::span(reinterpret_cast<uint8_t*>(&b), sizeof(b))) v = static_cast<uint8_t>(rng());
        b.d = fp32_to_fp16(0.002f);
        b.dmin = fp32_to_fp16(0.01f);
    }
    HostTensor packed({N, K}, DType::Q5_KA);
    if (!repack::repack_matrix_blocks(raw.data<BlockQ5_K>(), DType::Q5_K,
                                      packed.data<BlockQ5_KA>(), DType::Q5_KA, N, K))
        throw std::runtime_error("Q5_KA repack failed");
    const auto rw = ctx.upload(raw, false), pw = ctx.upload(packed, false);
    const auto x = ctx.upload(rand_f32({M, K}, rng), false);
    auto y = ctx.scratch_arena().alloc_tensor({M, N}, DType::F32);
    auto q8 = ctx.scratch_arena().alloc_tensor({M, K}, DType::Q8_1);
    const auto s = ctx.stream();
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q8.ptr(), M, K, 0.f, s);
    auto compare = [&](const HostTensor& expected, int count, const char* which) {
        const auto actual = ctx.download(y);
        if (!(codec_rel_l2({actual.data<float>(), static_cast<size_t>(count)},
                           {expected.data<float>(), static_cast<size_t>(count)}) < 2e-6))
            throw std::runtime_error(which);
    };
    cuda_ops::mmq_q5_k_q8_1(q8.ptr(), rw.ptr(), y.ptr<float>(), M, N, K, s, ctx.cost_hardware());
    const auto mmq = ctx.download(y);
    cuda_ops::mmq_q5_ka_q8_1(q8.ptr(), pw.ptr(), y.ptr<float>(), M, N, K, s, ctx.cost_hardware());
    compare(mmq, M * N, "Q5_KA MMQ vs GGUF Q5_K");
    cuda_ops::gemv_q5_k_q8_1(q8.ptr(), rw.ptr(), y.ptr<float>(), N, K, s, ctx.preferred_gemv_geometry());
    const auto gemv = ctx.download(y);
    cuda_ops::gemv_q5_ka_q8_1(q8.ptr(), pw.ptr(), y.ptr<float>(), N, K, s, ctx.preferred_gemv_geometry());
    compare(gemv, N, "Q5_KA DP4A vs GGUF Q5_K");
    constexpr int batch = 5;
    for (int row = 0; row < batch; ++row)
        cuda_ops::gemv_q5_k_q8_1(q8.ptr<BlockQ8_1>() + row * (K / 32), rw.ptr(), y.ptr<float>() + row * N,
                                N, K, s, ctx.preferred_gemv_geometry());
    const auto batched = ctx.download(y);
    cuda_ops::gemv_batched_q5_ka_q8_1(q8.ptr(), pw.ptr(), y.ptr<float>(), batch, N, K,
                                     s, ctx.preferred_gemv_geometry());
    compare(batched, batch * N, "Q5_KA batched DP4A vs GGUF Q5_K");
    cuda_ops::fused_gemv_q5_k(x.ptr<float>(), rw.ptr(), y.ptr<float>(), 1, N, K, s);
    const auto f32 = ctx.download(y);
    cuda_ops::linear_q5_ka_f32(x.ptr<float>(), pw.ptr(), y.ptr<float>(), 1, N, K, s);
    compare(f32, N, "Q5_KA F32 fallback vs GGUF Q5_K");
}

}  // namespace

void test_wave_d_gated_mmq(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const int crossover = ctx.mmq_crossover_m();
    ctx.set_mmq_crossover_m(4);
    std::mt19937_64 rng(502);
    check_hc_rounding(ctx);
    check_repacked_q5(ctx, rng);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 512, 2048);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 1024, 1024);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 2048, 256);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 2048, 512);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 2048, 4096);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 4096, 1024);
    check_verify_projection<BlockQ4_A>(ctx, DType::Q4_A, 4096, 2048);
    check_verify_projection<BlockQ8_A>(ctx, DType::Q8_A, 8192, 256);
    check_verify_projection<BlockQ8_A>(ctx, DType::Q8_A, 8192, 260);
    const auto down = make_gated_weight<BlockQ5_K>(ctx, rng, DType::Q5_K, kInput, kInter);
    auto check = [&]<class Block>(DType dtype) {
        const auto dtype_mark = arena.mark();
        const auto gate = make_gated_weight<Block>(ctx, rng, dtype, 2 * kInter, kInput);
        check_gated_ir(ctx, rng, gate, down, 65, OpKind::FUSED_ADD_RMSNORM_LINEAR, false, true);
        check_gated_ir(ctx, rng, gate, down, 5, OpKind::FUSED_RMSNORM_LINEAR, false, false);
        check_gated_ir(ctx, rng, gate, down, 5, OpKind::LINEAR, false, false);
        check_gated_ir(ctx, rng, gate, down, 5, OpKind::LINEAR, true, true);
        arena.reset(dtype_mark);
    };
    check.operator()<BlockQ4_KA>(DType::Q4_KA);
    check.operator()<BlockQ4_K>(DType::Q4_K);
    check.operator()<BlockQ4_A>(DType::Q4_A);
    check.operator()<BlockQ5_K>(DType::Q5_K);
    check.operator()<BlockQ5_KA>(DType::Q5_KA);
    check.operator()<BlockQ6_K>(DType::Q6_K);
    check.operator()<BlockQ6_A>(DType::Q6_A);
    check.operator()<BlockQ8_A>(DType::Q8_A);
    constexpr int wide_inter = 9216;
    const auto wide_gate = make_gated_weight<BlockQ5_KA>(ctx, rng, DType::Q5_KA, 2 * wide_inter, kInput);
    const auto wide_down = make_gated_weight<BlockQ4_KA>(ctx, rng, DType::Q4_KA, kInput, wide_inter);
    check_gated_ir(ctx, rng, wide_gate, wide_down, 257, OpKind::FUSED_ADD_RMSNORM_LINEAR, false, false);
    ctx.set_mmq_crossover_m(crossover);
    arena.reset(mark);
    std::cout << "  [PASS] Wave D-2 gated MMQ eager, cold capture and Graph replay parity\n";
}

}  // namespace fusionrt::test
#endif
