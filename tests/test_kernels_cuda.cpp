#include "test_temp_directory.h"
#include "test_support.h"
#include "test_gdn_replay.h"
#include "../src/cuda/sequence/flash_attention.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/sequence/gdn_output.h"
#include "../src/cuda/matmul/nvfp4_verify_tc.cuh"
#endif
#include "../src/models/cuda_ir.h"
#include "../src/models/cuda_profile.h"

#include <array>
#include <cstring>

namespace fusionrt::test {

#ifdef FUSIONRT_ENABLE_CUDA
// Compare complete prompt groups against successive calls with the original
// recurrence boundaries. Check the stored state as well as the packed sink.
static void test_gdn_prompt_chunks(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    auto frame = arena.scoped_rewind();
    constexpr int nk = 2, nv = 4, dim = 128, rows = 256;
    constexpr int channels = (2 * nk + nv) * dim, width = nv * dim;
    std::mt19937_64 rng(731);
    auto qkv = ctx.upload(rand_f32({rows, channels}, rng, 0.25f), false);
    auto z = ctx.upload(rand_f32({rows, width}, rng, 0.25f), false);
    auto a = ctx.upload(rand_f32({rows, nv}, rng, 0.1f), false);
    auto b = ctx.upload(rand_f32({rows, nv}, rng, 0.1f), false);
    auto conv = ctx.upload(rand_f32({channels, 4}, rng, 0.2f), false);
    auto log_a = ctx.upload(rand_f32({nv}, rng, 0.15f), false);
    auto bias = ctx.upload(rand_f32({nv}, rng, 0.1f), false);
    auto norm = ctx.upload(rand_f32({dim}, rng, 0.5f), false);
    const auto history = rand_f32({channels, 3}, rng, 0.15f);
    const auto state = rand_f32({nv, dim, dim}, rng, 0.1f);
    const auto run = [&](int length, int batch, int recurrence) {
        auto release = arena.scoped_rewind();
        auto h = ctx.upload(history, false);
        auto s = ctx.upload(state, false);
        auto y = arena.alloc_tensor({length, width}, DType::Q8_1);
        const size_t size = recurrence
            ? cuda_ops::gdn_grouped_scratch_floats(batch, recurrence, nk, nv, dim, dim)
            : cuda_ops::gated_deltanet_prefill_scratch_floats(batch, nk, nv, dim, dim);
        auto work = arena.alloc_tensor({static_cast<int64_t>(size)}, DType::F32);
        for (int r = 0; r < length; r += batch) {
            cuda_ops::fused_gated_deltanet_prefill(
                qkv.ptr<float>() + r * channels, channels, z.ptr<float>() + r * width, width,
                a.ptr<float>() + r * nv, nv, b.ptr<float>() + r * nv, nv,
                conv.ptr<float>(), nullptr, log_a.ptr<float>(), bias.ptr<float>(), norm.ptr<float>(),
                h.ptr<float>(), s.ptr<float>(), {.q8_1 = y.ptr<BlockQ8_1>() + r * (width / 32)},
                batch, nk, nv, dim, dim, 1e-6f, 1.f / std::sqrt(float(dim)), ctx.stream(),
                work.ptr<float>(), size, true, 4, 0, false, false, recurrence);
        }
        return std::array{ctx.download(y), ctx.download(h), ctx.download(s)};
    };
    for (const auto& [length, batch, recurrence] : {std::array{128, 8, 8}, std::array{256, 128, 0}}) {
        const auto reference = run(length, batch, 0);
        const auto actual = run(length, length, recurrence);
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto& x = reference[i].storage;
            const auto& y = actual[i].storage;
            if (x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size()) != 0)
                throw std::runtime_error("GDN prompt output/history/state differs for rows=" +
                                         std::to_string(length) + ", buffer=" + std::to_string(i));
        }
    }
}

void test_cuda_fused_rmsnorm_linear(CudaContext& ctx) {
    std::cout << "[2/7] Testing CUDA Fused Pre-Norm + Linear (F32, Q8_0, Q4_0)...\n";
    std::mt19937_64 rng(202);
    int M = 3, K = 512, N = 256;
    HostTensor hx = rand_f32({M, K}, rng, 0.5f);
    HostTensor hnw = rand_f32({K}, rng, 0.5f);
    HostTensor hw = rand_f32({N, K}, rng, 0.2f);

    // FP64 reference
    std::vector<double> ref(static_cast<size_t>(M * N), 0.0);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) {
            double v = hx.data<float>()[m * K + k];
            ss += v * v;
        }
        double inv = 1.0 / std::sqrt(ss / K + 1e-6);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (hx.data<float>()[m * K + k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
            }
            ref[static_cast<size_t>(m * N + n)] = acc;
        }
    }

    Tensor dx = ctx.upload(hx, false);
    Tensor dnw = ctx.upload(hnw, false);
    Tensor dw = ctx.upload(hw, false);
    Tensor dy = ctx.scratch_arena().alloc_tensor({M, N}, DType::F32);
    cuda_ops::fused_rmsnorm_linear_f32(dx.ptr<float>(), dnw.ptr<float>(), dw.ptr<float>(), dy.ptr<float>(), M, N, K, 1e-6f, ctx.stream());
    HostTensor hy = ctx.download(dy);
    expect_close(std::vector<float>(hy.data<float>(), hy.data<float>() + M * N), ref, 1e-4, 1e-4, "CUDA fused_rmsnorm_linear_f32");

    // Q8_0 and Q4_0 fused vs unfused
    HostTensor hq8 = HostTensor::create({N, K}, DType::Q8_0);
    HostTensor hq4 = HostTensor::create({N, K}, DType::Q4_0);
    for (int n = 0; n < N; ++n) {
        quantize_row_q8_0(hw.data<float>() + n * K, reinterpret_cast<BlockQ8_0*>(hq8.storage.data()) + n * (K / 32), K);
        quantize_row_q4_0(hw.data<float>() + n * K, reinterpret_cast<BlockQ4_0*>(hq4.storage.data()) + n * (K / 32), K);
    }
    Tensor dq8 = ctx.upload(hq8, false);
    Tensor dq4 = ctx.upload(hq4, false);
    Tensor dy_q8 = ctx.scratch_arena().alloc_tensor({M, N}, DType::F32);
    Tensor dy_q4 = ctx.scratch_arena().alloc_tensor({M, N}, DType::F32);
    cuda_ops::fused_rmsnorm_linear_q8_0(dx.ptr<float>(), dnw.ptr<float>(), dq8.ptr(), dy_q8.ptr<float>(), M, N, K, 1e-6f, ctx.stream());
    cuda_ops::fused_rmsnorm_linear_q4_0(dx.ptr<float>(), dnw.ptr<float>(), dq4.ptr(), dy_q4.ptr<float>(), M, N, K, 1e-6f, ctx.stream());
    HostTensor hy8 = ctx.download(dy_q8);
    HostTensor hy4 = ctx.download(dy_q4);
    expect_close(std::vector<float>(hy8.data<float>(), hy8.data<float>() + M * N), ref, 0.08, 0.02, "CUDA fused_rmsnorm_linear_q8_0");
    expect_close(std::vector<float>(hy4.data<float>(), hy4.data<float>() + M * N), ref, 0.65, 0.12, "CUDA fused_rmsnorm_linear_q4_0");

    // Verify M >= 16 WMMA Tensor Core prefill path (Q8_0, Q4_0, Q4_1, F16) against FP64 reference
    {
        int MP = 32;
        HostTensor hxp = rand_f32({MP, K}, rng, 0.4f);
        std::vector<double> ref_p(static_cast<size_t>(MP * N), 0.0);
        for (int m = 0; m < MP; ++m) {
            double ss = 0.0;
            for (int k = 0; k < K; ++k) {
                double v = hxp.data<float>()[m * K + k];
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / K + 1e-6);
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += (hxp.data<float>()[m * K + k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
                }
                ref_p[static_cast<size_t>(m * N + n)] = acc;
            }
        }
        Tensor dxp = ctx.upload(hxp, false);
        Tensor dyp_q8 = ctx.scratch_arena().alloc_tensor({MP, N}, DType::F32);
        Tensor dyp_q4 = ctx.scratch_arena().alloc_tensor({MP, N}, DType::F32);
        cuda_ops::fused_rmsnorm_linear_q8_0(dxp.ptr<float>(), dnw.ptr<float>(), dq8.ptr(), dyp_q8.ptr<float>(), MP, N, K, 1e-6f, ctx.stream());
        cuda_ops::fused_rmsnorm_linear_q4_0(dxp.ptr<float>(), dnw.ptr<float>(), dq4.ptr(), dyp_q4.ptr<float>(), MP, N, K, 1e-6f, ctx.stream());
        HostTensor hyp8 = ctx.download(dyp_q8);
        HostTensor hyp4 = ctx.download(dyp_q4);
        expect_close(std::vector<float>(hyp8.data<float>(), hyp8.data<float>() + MP * N), ref_p, 0.15, 0.02, "CUDA WMMA prefill M=32 Q8_0");
        expect_close(std::vector<float>(hyp4.data<float>(), hyp4.data<float>() + MP * N), ref_p, 0.85, 0.14, "CUDA WMMA prefill M=32 Q4_0");
    }
    ctx.scratch_arena().reset();
}

void test_cuda_step1_fast_paths(CudaContext& ctx) {
    std::cout << "[2b/7] Testing CUDA Q4_A/Q8_A dp4a, cuBLAS FP16 prefill, and 3-stage GDN prefill...\n";
    std::mt19937_64 rng(2026);
    int N = 256, K = 512;
    HostTensor hx1 = rand_f32({1, K}, rng, 0.5f);
    HostTensor hnw = rand_f32({K}, rng, 0.5f);
    HostTensor hw = rand_f32({N, K}, rng, 0.25f);

    // FP64 reference M=1 normalized
    std::vector<double> ref1(static_cast<size_t>(N), 0.0);
    {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) ss += hx1.data<float>()[k] * hx1.data<float>()[k];
        double inv = 1.0 / std::sqrt(ss / K + 1e-6);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (hx1.data<float>()[k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
            }
            ref1[static_cast<size_t>(n)] = acc;
        }
    }

    HostTensor hq8a = HostTensor::create({N, K}, DType::Q8_A);
    HostTensor hq4a = HostTensor::create({N, K}, DType::Q4_A);
    {
        std::vector<BlockQ8_0> tmp8(static_cast<size_t>(K / 32));
        std::vector<BlockQ4_0> tmp4(static_cast<size_t>(K / 32));
        for (int n = 0; n < N; ++n) {
            quantize_row_q8_0(hw.data<float>() + n * K, tmp8.data(), K);
            repack_q8_0_to_q8_a(tmp8.data(), reinterpret_cast<BlockQ8_A*>(hq8a.storage.data()) + n * (K / 256), K);
            quantize_row_q4_0(hw.data<float>() + n * K, tmp4.data(), K);
            repack_q4_0_to_q4_a(tmp4.data(), reinterpret_cast<BlockQ4_A*>(hq4a.storage.data()) + n * (K / 256), K);
        }
    }
    Tensor dx1 = ctx.upload(hx1, false);
    Tensor dnw = ctx.upload(hnw, false);
    Tensor dq8a = ctx.upload(hq8a, false);
    Tensor dq4a = ctx.upload(hq4a, false);
    Tensor dy8a = ctx.scratch_arena().alloc_tensor({1, N}, DType::F32);
    Tensor dy4a = ctx.scratch_arena().alloc_tensor({1, N}, DType::F32);
    cuda_ops::fused_rmsnorm_linear_q8_a(dx1.ptr<float>(), dnw.ptr<float>(), dq8a.ptr(), dy8a.ptr<float>(), 1, N, K, 1e-6f, ctx.stream());
    cuda_ops::fused_rmsnorm_linear_q4_a(dx1.ptr<float>(), dnw.ptr<float>(), dq4a.ptr(), dy4a.ptr<float>(), 1, N, K, 1e-6f, ctx.stream());
    HostTensor hy8a = ctx.download(dy8a);
    HostTensor hy4a = ctx.download(dy4a);
    expect_close(std::vector<float>(hy8a.data<float>(), hy8a.data<float>() + N), ref1, 0.08, 0.02, "CUDA Q8_A dp4a M=1");
    expect_close(std::vector<float>(hy4a.data<float>(), hy4a.data<float>() + N), ref1, 0.65, 0.12, "CUDA Q4_A dp4a M=1");

    // cuBLAS prefill M=32 parity on Q4_A and Q8_A
    {
        int MP = 32;
        HostTensor hxp = rand_f32({MP, K}, rng, 0.4f);
        std::vector<double> refp(static_cast<size_t>(MP * N), 0.0);
        for (int m = 0; m < MP; ++m) {
            double ss = 0.0;
            for (int k = 0; k < K; ++k) ss += hxp.data<float>()[m * K + k] * hxp.data<float>()[m * K + k];
            double inv = 1.0 / std::sqrt(ss / K + 1e-6);
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += (hxp.data<float>()[m * K + k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
                }
                refp[static_cast<size_t>(m * N + n)] = acc;
            }
        }
        Tensor dxp = ctx.upload(hxp, false);
        Tensor dx16 = ctx.scratch_arena().alloc_tensor({MP, K}, DType::F16);
        Tensor dw16 = ctx.scratch_arena().alloc_tensor({N, K}, DType::F16);
        Tensor dycb = ctx.scratch_arena().alloc_tensor({MP, N}, DType::F32);
        cuda_ops::rmsnorm_or_copy_to_f16(dxp.ptr<float>(), dnw.ptr<float>(), dx16.ptr<uint16_t>(), MP, K, 1e-6f, ctx.stream());
        cuda_ops::dequantize_to_f16(dq8a.ptr(), DType::Q8_A, dw16.ptr<uint16_t>(), N, K, ctx.stream());
        cuda_ops::cublas_linear_f16_f32(ctx.cublas(), dx16.ptr<uint16_t>(), dw16.ptr<uint16_t>(), dycb.ptr<float>(), MP, N, K);
        HostTensor hycb = ctx.download(dycb);
        expect_close(std::vector<float>(hycb.data<float>(), hycb.data<float>() + MP * N), refp, 0.15, 0.02, "CUDA cuBLAS prefill M=32 Q8_A");
    }

    test_gdn_prompt_chunks(ctx);

    // Cover both short prefill fallbacks and the chunked path under racecheck.
    for (const auto& [M, nk, nv, dk, dv] : {std::array{2, 4, 4, 128, 128},
                                            std::array{2, 4, 16, 128, 80},
                                            std::array{17, 1, 3, 64, 80},
                                            std::array{257, 1, 4, 128, 64}}) {
        int conv_dim = 2 * nk * dk + nv * dv;
        int v_dim = nv * dv;
        HostTensor hqkv = rand_f32({M, conv_dim}, rng, 0.25f);
        HostTensor hz = rand_f32({M, v_dim}, rng, 0.25f);
        HostTensor ha = rand_f32({M, nv}, rng, 0.15f);
        HostTensor hb = rand_f32({M, nv}, rng, 0.15f);
        HostTensor hcw = rand_f32({conv_dim, 4}, rng, 0.2f);
        HostTensor hcb = rand_f32({conv_dim}, rng, 0.05f);
        HostTensor hal = HostTensor::create({nv}, DType::F32);
        for (int i = 0; i < nv; ++i) hal.data<float>()[i] = -1.2f;
        HostTensor hdt = rand_f32({nv}, rng, 0.05f);
        std::fill_n(hal.data<float>(), nv, 0.f);
        // A huge first decay must not erase later interval decays.
        for (int m = 0; m < M; ++m) for (int h = 0; h < nv; ++h)
            ha.data<float>()[m * nv + h] = m == 0 ? 1e8f : std::log(std::expm1(1.f)) - hdt.data<float>()[h];
        HostTensor hnw_g = rand_f32({dv}, rng, 0.5f);

        Tensor d_qkv = ctx.upload(hqkv, false), d_z = ctx.upload(hz, false);
        Tensor d_a = ctx.upload(ha, false), d_b = ctx.upload(hb, false);
        Tensor d_cw = ctx.upload(hcw, false), d_cb = ctx.upload(hcb, false);
        Tensor d_al = ctx.upload(hal, false), d_dt = ctx.upload(hdt, false), d_nwg = ctx.upload(hnw_g, false);

        Tensor d_cs1 = ctx.scratch_arena().alloc_tensor({conv_dim, 3}, DType::F32);
        Tensor d_ss1 = ctx.scratch_arena().alloc_tensor({nv, dk, dv}, DType::F32);
        Tensor d_cs2 = ctx.scratch_arena().alloc_tensor({conv_dim, 3}, DType::F32);
        Tensor d_ss2 = ctx.scratch_arena().alloc_tensor({nv, dk, dv}, DType::F32);
        FUSIONRT_CUDA_CHECK(cudaMemset(d_cs1.ptr(), 0, d_cs1.nbytes()));
        FUSIONRT_CUDA_CHECK(cudaMemset(d_ss1.ptr(), 0, d_ss1.nbytes()));
        FUSIONRT_CUDA_CHECK(cudaMemset(d_cs2.ptr(), 0, d_cs2.nbytes()));
        FUSIONRT_CUDA_CHECK(cudaMemset(d_ss2.ptr(), 0, d_ss2.nbytes()));

        Tensor out_step = ctx.scratch_arena().alloc_tensor({M, v_dim}, DType::F32);
        Tensor out_pf = ctx.scratch_arena().alloc_tensor({M, v_dim}, DType::F32);
        Tensor gdn_ws = ctx.scratch_arena().alloc_tensor({static_cast<int64_t>(
            cuda_ops::gated_deltanet_prefill_scratch_floats(M, nk, nv, dk, dv))}, DType::F32);
        float qs = 1.0f / std::sqrt(static_cast<float>(dk));
        for (int m = 0; m < M; ++m) {
            cuda_ops::fused_gated_deltanet_step_f32(
                d_qkv.ptr<float>() + m * conv_dim, d_z.ptr<float>() + m * v_dim,
                d_a.ptr<float>() + m * nv, d_b.ptr<float>() + m * nv,
                d_cw.ptr<float>(), d_cb.ptr<float>(), d_al.ptr<float>(), d_dt.ptr<float>(),
                d_nwg.ptr<float>(), d_cs1.ptr<float>(), d_ss1.ptr<float>(),
                out_step.ptr<float>() + m * v_dim, nk, nv, dk, dv, 1e-6f, qs, ctx.stream());
        }
        cuda_ops::fused_gated_deltanet_prefill_f32(
            d_qkv.ptr<float>(), conv_dim, d_z.ptr<float>(), v_dim,
            d_a.ptr<float>(), nv, d_b.ptr<float>(), nv,
            d_cw.ptr<float>(), d_cb.ptr<float>(), d_al.ptr<float>(), d_dt.ptr<float>(),
            d_nwg.ptr<float>(), d_cs2.ptr<float>(), d_ss2.ptr<float>(),
            out_pf.ptr<float>(), M, nk, nv, dk, dv, 1e-6f, qs, ctx.stream(), gdn_ws.ptr<float>(), gdn_ws.numel());
        HostTensor h1 = ctx.download(out_step);
        HostTensor h2 = ctx.download(out_pf);
        std::vector<double> ref_v(h1.data<float>(), h1.data<float>() + M * v_dim);
        expect_close(std::vector<float>(h2.data<float>(), h2.data<float>() + M * v_dim),
                     ref_v, 1e-4, 1e-4, "CUDA GDN prefill vs scratchless decode M=" + std::to_string(M) +
                         " nk=" + std::to_string(nk) + " nv=" + std::to_string(nv) + " dk=" + std::to_string(dk) +
                         " dv=" + std::to_string(dv));
        if (M == 2) continue;

        HostTensor odd_qkv = HostTensor::create({M, conv_dim + 1}, DType::F32);
        for (int row = 0; row < M; ++row) {
            std::copy_n(hqkv.data<float>() + row * conv_dim, conv_dim,
                        odd_qkv.data<float>() + row * (conv_dim + 1));
        }
        const auto d_odd_qkv = ctx.upload(odd_qkv, false);
        const auto bit_equal = [](const HostTensor& lhs, const HostTensor& rhs) {
            return lhs.storage.size() == rhs.storage.size() &&
                   std::memcmp(lhs.storage.data(), rhs.storage.data(), lhs.storage.size()) == 0;
        };
        const auto prefill = [&](const Tensor& projection, int stride, int rows, int sm_count = 0) {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_cs2.ptr(), 0, d_cs2.nbytes(), ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_ss2.ptr(), 0, d_ss2.nbytes(), ctx.stream()));
            return cuda_ops::fused_gated_deltanet_prefill_f32(
                projection.ptr<float>(), stride, d_z.ptr<float>(), v_dim, d_a.ptr<float>(), nv, d_b.ptr<float>(), nv,
                d_cw.ptr<float>(), d_cb.ptr<float>(), d_al.ptr<float>(), d_dt.ptr<float>(), d_nwg.ptr<float>(),
                d_cs2.ptr<float>(), d_ss2.ptr<float>(), out_pf.ptr<float>(), rows, nk, nv, dk, dv, 1e-6f, qs,
                ctx.stream(), gdn_ws.ptr<float>(), gdn_ws.numel(), false, 4, sm_count);
        };
        if (M == 257) {
            const auto expected_ssm = ctx.download(d_ss2);
            // Eight wide CTAs on six SMs leave a two-CTA tail. Half-sized
            // tiles reduce padded work without changing the recurrence.
            if (prefill(d_qkv, conv_dim, M, 6) != 16 ||
                !bit_equal(h2, ctx.download(out_pf)) || !bit_equal(expected_ssm, ctx.download(d_ss2)))
                throw std::runtime_error("Compact GDN tail tile must match the wide tile bit-for-bit");

            // Check the exact bytes consumed by GEMV/MMQ, not only the dequantized values.
            for (int rows : {1, 17}) {
                auto& arena = ctx.scratch_arena();
                auto rewind = arena.scoped_rewind();
                auto packed = arena.alloc_tensor({rows, v_dim}, DType::Q8_1);
                auto split = arena.alloc_tensor({rows, v_dim}, DType::Q8_1);
                for (bool sigmoid : {false, true}) {
                    const auto run = [&](cuda_ops::GdnOutput output) {
                        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_cs2.ptr(), 0, d_cs2.nbytes(), ctx.stream()));
                        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_ss2.ptr(), 0, d_ss2.nbytes(), ctx.stream()));
                        if (rows == 1) {
                            cuda_ops::fused_gated_deltanet_step(
                                d_qkv.ptr<float>(), d_z.ptr<float>(), d_a.ptr<float>(), d_b.ptr<float>(),
                                d_cw.ptr<float>(), d_cb.ptr<float>(), d_al.ptr<float>(), d_dt.ptr<float>(),
                                d_nwg.ptr<float>(), d_cs2.ptr<float>(), d_ss2.ptr<float>(), output,
                                nk, nv, dk, dv, 1e-6f, qs, ctx.stream(), gdn_ws.ptr<float>(), false, 4, false, sigmoid);
                        } else {
                            cuda_ops::fused_gated_deltanet_prefill(
                                d_qkv.ptr<float>(), conv_dim, d_z.ptr<float>(), v_dim, d_a.ptr<float>(), nv,
                                d_b.ptr<float>(), nv, d_cw.ptr<float>(), d_cb.ptr<float>(), d_al.ptr<float>(),
                                d_dt.ptr<float>(), d_nwg.ptr<float>(), d_cs2.ptr<float>(), d_ss2.ptr<float>(),
                                output, rows, nk, nv, dk, dv, 1e-6f, qs, ctx.stream(), gdn_ws.ptr<float>(),
                                gdn_ws.numel(), false, 4, 0, false, sigmoid);
                        }
                    };
                    run({out_pf.ptr<float>()});
                    cuda_ops::quantize_x_q8_1(out_pf.ptr<float>(), nullptr, nullptr, nullptr, split.ptr(),
                                              rows, v_dim, 0.f, ctx.stream());
                    const auto conv = ctx.download(d_cs2);
                    const auto ssm = ctx.download(d_ss2);
                    run({.q8_1 = packed.ptr<BlockQ8_1>()});
                    if (!bit_equal(ctx.download(split), ctx.download(packed)) ||
                        !bit_equal(conv, ctx.download(d_cs2)) || !bit_equal(ssm, ctx.download(d_ss2))) {
                        throw std::runtime_error("GDN packed output or state differs: rows=" + std::to_string(rows) +
                                                 " sigmoid=" + std::to_string(sigmoid));
                    }
                }
            }
        }
        for (int rows : {15, 16, 17}) {
            prefill(d_qkv, conv_dim, rows);
            const auto expected = ctx.download(out_pf.slice_dim0(0, rows));
            const auto expected_conv = ctx.download(d_cs2);
            const auto expected_ssm = ctx.download(d_ss2);
            prefill(d_odd_qkv, conv_dim + 1, rows);
            if (!bit_equal(expected, ctx.download(out_pf.slice_dim0(0, rows))) ||
                !bit_equal(expected_conv, ctx.download(d_cs2)) || !bit_equal(expected_ssm, ctx.download(d_ss2))) {
                throw std::runtime_error("GDN aligned and scalar preparation must be bit-exact");
            }
        }
    }

    // Step 2: Fused Add+RMSNorm+Linear Q4_A/Q8_A + MiniGraph optimization stats & IR parity
    {
        HostTensor hres_b = rand_f32({1, K}, rng, 0.3f);
        Tensor db = ctx.upload(hres_b, false);
        Tensor d_res_out = ctx.scratch_arena().alloc_tensor({1, K}, DType::F32);
        Tensor dy_add_q4a = ctx.scratch_arena().alloc_tensor({1, N}, DType::F32);
        Tensor dy_add_q8a = ctx.scratch_arena().alloc_tensor({1, N}, DType::F32);
        cuda_ops::fused_add_rmsnorm_linear_q4_a(dx1.ptr<float>(), db.ptr<float>(), dnw.ptr<float>(),
                                                dq4a.ptr(), d_res_out.ptr<float>(), dy_add_q4a.ptr<float>(),
                                                N, K, 1e-6f, ctx.stream());
        cuda_ops::fused_add_rmsnorm_linear_q8_a(dx1.ptr<float>(), db.ptr<float>(), dnw.ptr<float>(),
                                                dq8a.ptr(), d_res_out.ptr<float>(), dy_add_q8a.ptr<float>(),
                                                N, K, 1e-6f, ctx.stream());

        const auto reject = [](const auto& call) {
            try { call(); } catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("Fused projection accepted an invalid buffer or incomplete K256 block");
        };
        for (const auto& [launch, weight] : {std::pair{&cuda_ops::fused_add_rmsnorm_linear_q4_a, dq4a.ptr()},
                                             std::pair{&cuda_ops::fused_add_rmsnorm_linear_q8_a, dq8a.ptr()}}) {
            auto* x = dx1.ptr<float>();
            auto* residual = db.ptr<float>();
            auto* norm = dnw.ptr<float>();
            auto* out = d_res_out.ptr<float>();
            auto run = [&](const float* a, const float* b, const float* w, float* res, int cols) {
                launch(a, b, w, weight, res, dy_add_q4a.ptr<float>(), N, cols, 1e-6f, ctx.stream());
            };
            reject([&] { run(x, residual, norm, out, 288); });
            reject([&] { run(x + 1, residual, norm, out, K); });
            reject([&] { run(x, residual + 1, norm, out, K); });
            reject([&] { run(x, residual, norm + 1, out, K); });
            reject([&] { run(x, residual, norm, out + 1, K); });
            reject([&] { run(x, residual, norm, x, K); });
            reject([&] { run(x, residual, norm, x + 4, K); });
            reject([&] { run(x, residual, norm, residual, K); });
        }
        auto* y4 = dy_add_q4a.ptr<float>();
        auto* y8 = dy_add_q8a.ptr<float>();
        auto dual = [&](const void* x, float* extra, int rows, int cols) {
            cuda_ops::project_q4_a_and_q8_a(x, dq4a.ptr(), dq8a.ptr(), y4, extra,
                                            rows, 4096, 64, cols, ctx.stream(), {});
        };
        reject([&] { dual(dx1.ptr(), y8, 64, 288); });
        reject([&] { dual(dx1.ptr(), y8, 1, 1056); });
        reject([&] { dual(dx1.ptr<float>() + 1, y8, 1, 1280); });
        reject([&] { dual(dx1.ptr<float>() + 1, y8, 64, 512); });
        reject([&] { dual(dx1.ptr(), y4, 1, 1280); });
        reject([&] { dual(dx1.ptr(), y4, 64, 512); });
        reject([&] { dual(dx1.ptr(), y4 + 1, 1, 1280); });
        reject([&] { dual(dx1.ptr(), y4 + 1, 64, 512); });

        constexpr int wide_K = 36864;
        auto wide = ctx.scratch_arena().alloc_tensor({3, wide_K}, DType::F32);
        auto wide_w = ctx.scratch_arena().alloc_tensor({N, wide_K}, DType::Q4_A);
        auto* w_input = wide.ptr<float>();
        reject([&] { cuda_ops::fused_add_rmsnorm_linear_q4_a(w_input, w_input + wide_K, w_input + 2 * wide_K,
            wide_w.ptr(), nullptr, y4, N, wide_K, 1e-6f, ctx.stream()); });

        std::vector<double> ref_sum(static_cast<size_t>(K));
        double ss = 0.0;
        for (int k = 0; k < K; ++k) {
            ref_sum[k] = static_cast<double>(hx1.data<float>()[k]) + static_cast<double>(hres_b.data<float>()[k]);
            ss += ref_sum[k] * ref_sum[k];
        }
        double inv = 1.0 / std::sqrt(ss / K + 1e-6);
        std::vector<double> ref_add_y(static_cast<size_t>(N), 0.0);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (ref_sum[k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
            }
            ref_add_y[static_cast<size_t>(n)] = acc;
        }
        HostTensor hres_chk = ctx.download(d_res_out);
        HostTensor hy_add8 = ctx.download(dy_add_q8a);
        HostTensor hy_add4 = ctx.download(dy_add_q4a);
        expect_close(std::vector<float>(hres_chk.data<float>(), hres_chk.data<float>() + K), ref_sum, 1e-5, 1e-5, "CUDA fused_add_rmsnorm res_out");
        expect_close(std::vector<float>(hy_add8.data<float>(), hy_add8.data<float>() + N), ref_add_y, 0.08, 0.02, "CUDA fused_add_rmsnorm_linear_q8_a");
        expect_close(std::vector<float>(hy_add4.data<float>(), hy_add4.data<float>() + N), ref_add_y, 0.75, 0.14, "CUDA fused_add_rmsnorm_linear_q4_a");
    }
    ctx.scratch_arena().reset();
}

void test_cuda_gated_deltanet_fused_vs_unfused_and_fp64(CudaContext& ctx) {
    std::cout << "[3/7] Testing CUDA Fused Register-Resident GatedDeltaNet vs FP64 ref...\n";
    std::mt19937_64 rng(303);
    int nk = 4, nv = 8, dk = 64, dv = 64;
    int q_dim = nk * dk, v_dim = nv * dv, conv_dim = 2 * q_dim + v_dim;

    HostTensor h_cw = rand_f32({conv_dim, 4}, rng, 0.2f);
    HostTensor h_cb = rand_f32({conv_dim}, rng, 0.05f);
    HostTensor h_alog = HostTensor::create({nv}, DType::F32);
    for (int i = 0; i < nv; ++i) h_alog.data<float>()[i] = -1.5f;
    HostTensor h_dtb = rand_f32({nv}, rng, 0.05f);
    HostTensor h_nw = rand_f32({dv}, rng, 0.5f);

    Tensor d_cw = ctx.upload(h_cw, false);
    Tensor d_cb = ctx.upload(h_cb, false);
    Tensor d_alog = ctx.upload(h_alog, false);
    Tensor d_dtb = ctx.upload(h_dtb, false);
    Tensor d_nw = ctx.upload(h_nw, false);

    Tensor d_cs_f = ctx.scratch_arena().alloc_tensor({conv_dim, 3}, DType::F32);
    Tensor d_ss_f = ctx.scratch_arena().alloc_tensor({nv, dk, dv}, DType::F32);
    Tensor d_cs_u = ctx.scratch_arena().alloc_tensor({conv_dim, 3}, DType::F32);
    Tensor d_ss_u = ctx.scratch_arena().alloc_tensor({nv, dk, dv}, DType::F32);
    FUSIONRT_CUDA_CHECK(cudaMemset(d_cs_f.ptr(), 0, d_cs_f.nbytes()));
    FUSIONRT_CUDA_CHECK(cudaMemset(d_ss_f.ptr(), 0, d_ss_f.nbytes()));
    FUSIONRT_CUDA_CHECK(cudaMemset(d_cs_u.ptr(), 0, d_cs_u.nbytes()));
    FUSIONRT_CUDA_CHECK(cudaMemset(d_ss_u.ptr(), 0, d_ss_u.nbytes()));

    // Host FP64 reference state
    std::vector<double> r_cs(static_cast<size_t>(conv_dim * 3), 0.0);
    std::vector<double> r_ss(static_cast<size_t>(nv * dk * dv), 0.0);
    std::vector<double> r_out(static_cast<size_t>(v_dim), 0.0);

    float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    int steps = 6;
    Tensor d_out_f = ctx.scratch_arena().alloc_tensor({v_dim}, DType::F32);
    Tensor d_out_u = ctx.scratch_arena().alloc_tensor({v_dim}, DType::F32);
    Tensor sqkv = ctx.scratch_arena().alloc_tensor({conv_dim}, DType::F32);
    Tensor sy = ctx.scratch_arena().alloc_tensor({v_dim}, DType::F32);

    for (int step = 0; step < steps; ++step) {
        HostTensor h_qkv = rand_f32({conv_dim}, rng, 0.3f);
        HostTensor h_z = rand_f32({v_dim}, rng, 0.3f);
        HostTensor h_a = rand_f32({nv}, rng, 0.2f);
        HostTensor h_b = rand_f32({nv}, rng, 0.2f);

        Tensor dqkv = ctx.upload(h_qkv, false);
        Tensor dz = ctx.upload(h_z, false);
        Tensor da = ctx.upload(h_a, false);
        Tensor db = ctx.upload(h_b, false);

        cuda_ops::fused_gated_deltanet_step_f32(
            dqkv.ptr<float>(), dz.ptr<float>(), da.ptr<float>(), db.ptr<float>(),
            d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(),
            d_nw.ptr<float>(), d_cs_f.ptr<float>(), d_ss_f.ptr<float>(), d_out_f.ptr<float>(),
            nk, nv, dk, dv, 1e-6f, q_scale, ctx.stream(), nullptr, true);

        cuda_ops::unfused_gated_deltanet_step_f32(
            dqkv.ptr<float>(), dz.ptr<float>(), da.ptr<float>(), db.ptr<float>(),
            d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(),
            d_nw.ptr<float>(), d_cs_u.ptr<float>(), d_ss_u.ptr<float>(), d_out_u.ptr<float>(),
            sqkv.ptr<float>(), sy.ptr<float>(), nk, nv, dk, dv, 1e-6f, q_scale, ctx.stream(), true);

        // FP64 step
        std::vector<double> qkv_silu(static_cast<size_t>(conv_dim), 0.0);
        for (int ch = 0; ch < conv_dim; ++ch) {
            double c0 = r_cs[ch * 3 + 0], c1 = r_cs[ch * 3 + 1], c2 = r_cs[ch * 3 + 2];
            double cur = h_qkv.data<float>()[ch];
            double acc = c0 * h_cw.data<float>()[ch * 4 + 0] + c1 * h_cw.data<float>()[ch * 4 + 1]
                       + c2 * h_cw.data<float>()[ch * 4 + 2] + cur * h_cw.data<float>()[ch * 4 + 3]
                       + h_cb.data<float>()[ch];
            r_cs[ch * 3 + 0] = c1; r_cs[ch * 3 + 1] = c2; r_cs[ch * 3 + 2] = cur;
            qkv_silu[ch] = acc / (1.0 + std::exp(-acc));
        }
        for (int kh = 0; kh < nk; ++kh) {
            double qss = 0.0, kss = 0.0;
            for (int i = 0; i < dk; ++i) {
                qss += qkv_silu[kh * dk + i] * qkv_silu[kh * dk + i];
                kss += qkv_silu[q_dim + kh * dk + i] * qkv_silu[q_dim + kh * dk + i];
            }
            double qinv = 1.0 / std::sqrt(qss + 1e-6) * q_scale;
            double kinv = 1.0 / std::sqrt(kss + 1e-6);
            for (int i = 0; i < dk; ++i) {
                qkv_silu[kh * dk + i] *= qinv;
                qkv_silu[q_dim + kh * dk + i] *= kinv;
            }
        }
        for (int vh = 0; vh < nv; ++vh) {
            int kh = vh % nk;
            double x_sp = h_a.data<float>()[vh] + h_dtb.data<float>()[vh];
            double sp = (x_sp > 20.0) ? x_sp : std::log1p(std::exp(x_sp));
            double g = std::exp(-std::exp(h_alog.data<float>()[vh]) * sp);
            double beta = 1.0 / (1.0 + std::exp(-h_b.data<float>()[vh]));
            std::vector<double> y(static_cast<size_t>(dv), 0.0);
            for (int j = 0; j < dv; ++j) {
                double kv_mem = 0.0;
                for (int i = 0; i < dk; ++i) {
                    size_t idx = (static_cast<size_t>(vh) * dk + i) * dv + j;
                    r_ss[idx] *= g;
                    kv_mem += r_ss[idx] * qkv_silu[q_dim + kh * dk + i];
                }
                double v_j = qkv_silu[2 * q_dim + vh * dv + j];
                double delta = (v_j - kv_mem) * beta;
                for (int i = 0; i < dk; ++i) {
                    size_t idx = (static_cast<size_t>(vh) * dk + i) * dv + j;
                    r_ss[idx] += qkv_silu[q_dim + kh * dk + i] * delta;
                    y[j] += r_ss[idx] * qkv_silu[kh * dk + i];
                }
            }
            double yss = 0.0;
            for (int j = 0; j < dv; ++j) yss += y[j] * y[j];
            double yinv = 1.0 / std::sqrt(yss / dv + 1e-6);
            for (int j = 0; j < dv; ++j) {
                double zv = h_z.data<float>()[vh * dv + j];
                double sz = zv / (1.0 + std::exp(-zv));
                r_out[vh * dv + j] = (y[j] * yinv * h_nw.data<float>()[j]) * sz;
            }
        }
    }

    HostTensor hf = ctx.download(d_out_f);
    HostTensor hu = ctx.download(d_out_u);
    expect_close(std::vector<float>(hf.data<float>(), hf.data<float>() + v_dim), r_out, 1e-4, 1e-4, "CUDA fused GatedDeltaNet 6-step vs FP64");
    expect_close(std::vector<float>(hu.data<float>(), hu.data<float>() + v_dim), r_out, 1e-4, 1e-4, "CUDA unfused GatedDeltaNet 6-step vs FP64");
    ctx.scratch_arena().reset();
}

void test_cuda_wave1_decode(CudaContext& ctx) {
    std::cout << "Testing Q8_1 decode kernels and CUDA Graph replay...\n";
    std::mt19937_64 rng(451);
    auto& arena = ctx.scratch_arena();
    auto mark = arena.mark();
    constexpr int M = 2, N = 19, K = 1280;
    constexpr int blocks = K / 256;
    const float eps = 1e-6f;
    HostTensor x = rand_f32({M, K}, rng);
    HostTensor res = rand_f32({M, K}, rng);
    HostTensor norm = rand_f32({K}, rng, 1.0f);
    HostTensor gate_up = rand_f32({M, 2 * K}, rng);
    std::fill_n(x.data<float>(), 32, 0.0f);
    std::fill_n(res.data<float>(), 32, 0.0f);
    std::fill_n(gate_up.data<float>(), 32, 0.0f);
    Tensor dx = ctx.upload(x, false);
    Tensor dr = ctx.upload(res, false);
    Tensor dn = ctx.upload(norm, false);
    Tensor dgu = ctx.upload(gate_up, false);
    Tensor res_out = arena.alloc_tensor({M, K}, DType::F32);
    Tensor qx = arena.alloc_tensor({M, K}, DType::Q8_1);
    Tensor qsw = arena.alloc_tensor({M, K}, DType::Q8_1);
    cuda_ops::quantize_x_q8_1(dx.ptr<float>(), dr.ptr<float>(), dn.ptr<float>(), res_out.ptr<float>(),
                             qx.ptr(), M, K, eps, ctx.stream());
    cuda_ops::swiglu_interleaved_q8_1(dgu.ptr<float>(), qsw.ptr(), M, K, ctx.stream());

    std::vector<double> activation(M * K), swiglu(M * K), residual(M * K);
    for (int m = 0; m < M; ++m) {
        double squares = 0.0;
        for (int k = 0; k < K; ++k) {
            int j = m * K + k;
            residual[j] = x.data<float>()[j] + res.data<float>()[j];
            squares += residual[j] * residual[j];
            float gate = gate_up.data<float>()[2 * m * K + k];
            float up = gate_up.data<float>()[2 * m * K + K + k];
            swiglu[j] = gate / (1.0 + std::exp(-gate)) * up;
        }
        double inv = 1.0 / std::sqrt(squares / K + eps);
        for (int k = 0; k < K; ++k) activation[m * K + k] = residual[m * K + k] * inv * norm.data<float>()[k];
    }
    auto hr = ctx.download(res_out);
    expect_close({hr.data<float>(), hr.data<float>() + M * K}, residual, 1e-7, 1e-7, "Q8_1 residual");
    auto check_q8 = [&](const Tensor& t, const std::vector<double>& ref, const char* label) {
        auto host = ctx.download(t);
        std::vector<float> reconstructed(M * K);
        for (int b = 0; b < M * K / 32; ++b) {
            const auto& q = host.data<BlockQ8_1>()[b];
            const auto* bytes = reinterpret_cast<const int8_t*>(q.qs);
            int lo = 0, hi = 0;
            for (int i = 0; i < 32; ++i) {
                reconstructed[32 * b + i] = q.d * bytes[i];
                (i < 16 ? lo : hi) += bytes[i];
            }
            if (q.s_lo != q.d * lo || q.s_hi != q.d * hi || q.s_all != q.d * (lo + hi)) {
                throw std::runtime_error("Incorrect Q8_1 activation sums");
            }
        }
        expect_close(reconstructed, ref, 0.025, 0.012, label);
        return reconstructed;
    };
    auto quantized = check_q8(qx, activation, "residual + RMSNorm + Q8_1");
    check_q8(qsw, swiglu, "SwiGLU + Q8_1");

    {
        constexpr int wide = 4096;
        const auto wide_x = ctx.upload(rand_f32({2, wide}, rng), false);
        const auto wide_res = ctx.upload(rand_f32({2, wide}, rng), false);
        const auto wide_norm = ctx.upload(rand_f32({wide}, rng), false);
        const auto output = arena.alloc_tensor({1, wide}, DType::Q8_1);
        const auto reference = arena.alloc_tensor({2, wide}, DType::Q8_1);
        const auto out_res = arena.alloc_tensor({1, wide}, DType::F32);
        const auto ref_res = arena.alloc_tensor({2, wide}, DType::F32);
        for (const float* add : std::array<const float*, 2>{nullptr, wide_res.ptr<float>()}) {
            cuda_ops::quantize_x_q8_1(wide_x.ptr<float>(), add, wide_norm.ptr<float>(),
                                     ref_res.ptr<float>(), reference.ptr(), 2, wide, eps, ctx.stream());
            cuda_ops::quantize_x_q8_1(wide_x.ptr<float>(), add, wide_norm.ptr<float>(),
                                     out_res.ptr<float>(), output.ptr(), 1, wide, eps, ctx.stream());
            if (std::memcmp(ctx.download(output).storage.data(), ctx.download(reference).storage.data(), output.nbytes()) ||
                std::memcmp(ctx.download(out_res).storage.data(), ctx.download(ref_res).storage.data(), out_res.nbytes())) {
                throw std::runtime_error("Single-row Q8_1 RMSNorm changed quantized or residual values");
            }
        }
    }

    auto check_gemv = [&]<typename W>(DType dtype, auto gemv, auto dequantize) {
        HostTensor w = HostTensor::create({N, K}, dtype);
        for (uint8_t& byte : w.storage) byte = static_cast<uint8_t>(rng());
        for (int b = 0; b < N * blocks; ++b) {
            W& block = w.data<W>()[b];
            if constexpr (std::is_same_v<W, BlockQ4_A> || std::is_same_v<W, BlockQ8_A>) {
                for (auto& d : block.d) d = fp32_to_fp16(0.002f + 0.0001f * (b % 7));
            } else {
                block.d = fp32_to_fp16(0.00002f + 0.000001f * (b % 7));
                if constexpr (!std::is_same_v<W, BlockQ6_K> && !std::is_same_v<W, BlockQ6_A>)
                    block.dmin = fp32_to_fp16(0.0001f);
            }
        }
        Tensor dw = ctx.upload(w, false);
        Tensor dy = arena.alloc_tensor({N}, DType::F32);
        gemv(qx.ptr(), dw.ptr(), dy.ptr<float>(), N, K, ctx.stream(), {});
        auto hy = ctx.download(dy);
        std::vector<float> wf(K);
        std::vector<double> ref(N), ref_quantized(N);
        for (int n = 0; n < N; ++n) {
            dequantize(w.data<W>() + n * blocks, wf.data(), K);
            for (int k = 0; k < K; ++k) {
                ref[n] += wf[k] * activation[k];
                ref_quantized[n] += static_cast<double>(wf[k]) * quantized[k];
            }
        }
        std::vector<float> got(hy.data<float>(), hy.data<float>() + N);
        expect_close(got, ref_quantized, 2e-5, 1e-5, dtype_name(dtype));
        expect_close(got, ref, 0.05, 0.022, std::string(dtype_name(dtype)) + " vs FP32 activations");
        if constexpr (std::is_same_v<W, BlockQ5_K>) {
            Tensor prefill = arena.alloc_tensor({M, N}, DType::F32);
            cuda_ops::fused_gemv_q5_k(dx.ptr<float>(), dw.ptr(), prefill.ptr<float>(), M, N, K, ctx.stream());
            auto prefill_out = ctx.download(prefill);
            Tensor dw16 = arena.alloc_tensor({N, K}, DType::F16);
            cuda_ops::dequantize_to_f16(dw.ptr(), dtype, dw16.ptr<uint16_t>(), N, K, ctx.stream());
            auto hw16 = ctx.download(dw16);
            std::vector<double> prefill_ref(M * N, 0.0);
            for (int n = 0; n < N; ++n) {
                dequantize(w.data<W>() + n * blocks, wf.data(), K);
                for (int k = 0; k < K; ++k) {
                    uint16_t half = hw16.data<uint16_t>()[n * K + k];
                    if (half != fp32_to_fp16(wf[k]) && std::abs(fp16_to_fp32(half) - wf[k]) > 2e-5f) {
                        throw std::runtime_error("Incorrect Q5_K to F16 conversion");
                    }
                    for (int m = 0; m < M; ++m) {
                        prefill_ref[m * N + n] += static_cast<double>(wf[k]) * x.data<float>()[m * K + k];
                    }
                }
            }
            expect_close({prefill_out.data<float>(), prefill_out.data<float>() + M * N},
                         prefill_ref, 1e-5, 1e-5, "Q5_K short prefill");
        }
    };
    check_gemv.operator()<BlockQ4_A>(DType::Q4_A, cuda_ops::gemv_q4_a_q8_1, dequantize_row_q4_a);
    check_gemv.operator()<BlockQ8_A>(DType::Q8_A, cuda_ops::gemv_q8_a_q8_1, dequantize_row_q8_a);
    check_gemv.operator()<BlockQ6_K>(DType::Q6_K, cuda_ops::gemv_q6_k_q8_1, dequantize_row_q6_k);
    check_gemv.operator()<BlockQ4_K>(DType::Q4_K, cuda_ops::gemv_q4_k_q8_1, dequantize_row_q4_k);
    check_gemv.operator()<BlockQ5_K>(DType::Q5_K, cuda_ops::gemv_q5_k_q8_1, dequantize_row_q5_k);
    arena.reset(mark);

    constexpr int nk = 4, nv = 16, dk = 128, dv = 128;
    constexpr int vdim = nv * dv, conv = 2 * nk * dk + vdim;
    auto upload = [&](const std::vector<int64_t>& shape, float scale) {
        return ctx.upload(rand_f32(shape, rng, scale), false);
    };
    Tensor cw = upload({conv, 4}, 0.2f), cb = upload({conv}, 0.05f);
    Tensor alog = upload({nv}, 0.4f), dt = upload({nv}, 0.1f), nw = upload({dv}, 0.5f);
    auto init_conv = rand_f32({conv, 3}, rng, 0.2f);
    auto init_ssm = rand_f32({nv, dk, dv}, rng, 0.1f);
    Tensor conv_state[] = {ctx.upload(init_conv, false), ctx.upload(init_conv, false)};
    Tensor ssm[] = {ctx.upload(init_ssm, false), ctx.upload(init_ssm, false)};
    Tensor out[] = {arena.alloc_tensor({vdim}, DType::F32), arena.alloc_tensor({vdim}, DType::F32)};
    Tensor ws = arena.alloc_tensor({conv + vdim + 2 * nv}, DType::F32);
    for (int step = 0; step < 3; ++step) {
        Tensor qkv = upload({conv}, 0.3f), z = upload({vdim}, 0.3f);
        Tensor a = upload({nv}, 0.2f), b = upload({nv}, 0.2f);
        for (int i = 0; i < 2; ++i) {
            cuda_ops::fused_gated_deltanet_step_f32(
                qkv.ptr<float>(), z.ptr<float>(), a.ptr<float>(), b.ptr<float>(), cw.ptr<float>(), cb.ptr<float>(),
                alog.ptr<float>(), dt.ptr<float>(), nw.ptr<float>(), conv_state[i].ptr<float>(), ssm[i].ptr<float>(),
                out[i].ptr<float>(), nk, nv, dk, dv, eps, 1.0f / std::sqrt(float(dk)), ctx.stream(),
                i == 0 ? nullptr : ws.ptr<float>());
        }
    }
    auto gdn_ref = ctx.download(out[0]), gdn_split = ctx.download(out[1]);
    for (int i = 0; i < vdim; ++i) {
        if (!(std::abs(gdn_split.data<float>()[i] - gdn_ref.data<float>()[i]) < 1e-4f)) {
            throw std::runtime_error("64-CTA GDN decode exceeded max_abs");
        }
    }
    expect_close({gdn_split.data<float>(), gdn_split.data<float>() + vdim},
                 {gdn_ref.data<float>(), gdn_ref.data<float>() + vdim}, 9.99e-5, 1e-4, "64-CTA GDN decode");
    arena.reset(mark);

    HybridModelConfig cfg;
    cfg.arch = "hybrid";
    cfg.vocab_size = 256;
    cfg.num_layers = 4;
    cfg.dense.hidden_size = cfg.gdn.hidden_size = 256;
    cfg.dense.num_attention_heads = 4;
    cfg.dense.num_key_value_heads = 2;
    cfg.dense.head_dim = 64;
    cfg.dense.intermediate_size = cfg.gdn.intermediate_size = 512;
    cfg.dense.max_seq_len = 256;
    cfg.dense.weight_dtype = cfg.gdn.weight_dtype = DType::Q4_A;
    cfg.gdn.num_k_heads = 4;
    cfg.gdn.num_v_heads = 16;
    cfg.gdn.head_k_dim = cfg.gdn.head_v_dim = 128;
    FusionModel model(cfg);
    auto weights_mark = ctx.weight_arena().mark();
    model.init_synthetic(ctx, 452);
    int swiglu_fusions = 0;
    for (const auto& node : model.fused_ir_graph().nodes) {
        if (node.op == OpKind::SWIGLU_Q8_LINEAR) ++swiglu_fusions;
    }
    if (swiglu_fusions != cfg.num_layers) throw std::runtime_error("Missing Q8_1 SwiGLU fusion");
    const std::vector<int32_t> prompt{1, 10, 20};
    auto eager = model.generate_cuda(ctx, prompt, 16, true, false);
    auto graph = model.generate_cuda(ctx, prompt, 16, true, true);
    auto replay = model.generate_cuda(ctx, prompt, 16, true, true);
    if (graph != eager || replay != eager || eager.size() != prompt.size() + 16) {
        throw std::runtime_error("Q8_1 CUDA Graph token-ID replay mismatch");
    }
    std::cout << "  [PASS/CHECK] Q8_1 hybrid eager and CUDA Graph token IDs match exactly\n";
    ctx.weight_arena().reset(weights_mark);
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
static void test_cuda_compressed_attention(CudaContext& ctx, DType dtype) {
    constexpr int seq = kKvPageTokens + 8, nq = 8, nkv = 2, splits = 8, window = 32;
    constexpr int start = kKvPageTokens - 1;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(787);
    for (const int hd : {64, 128, 256, 512}) {
        const int qs = nq * hd, ks = nkv * hd;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const auto q = ctx.upload(rand_f32({seq, qs}, rng, 1.0f), false);
        const auto k = ctx.upload(rand_f32({seq, ks}, rng, 1.0f), false);
        const auto hv = rand_f32({seq, ks}, rng, 0.25f);
        const auto v = ctx.upload(hv, false);
        const auto out = arena.alloc_tensor({seq, qs}, DType::F32);
        const auto partial = arena.alloc_tensor({nq, splits, hd}, DType::F32);
        const auto stats = arena.alloc_tensor({nq, splits, 2}, DType::F32);
        const auto lengths = arena.alloc_tensor({4}, DType::I32);
        const int verify_lengths[] = {start + 1, start + 2, start + 3, start + 4};
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(lengths.ptr(), verify_lengths, sizeof(verify_lengths),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        {
            const auto cache = make_cuda_kv_view(arena, dtype, seq, nkv, hd);
            CudaKvPool pool;
            CudaKvPool::Table pages;
            pool.ensure(ctx, std::span(&cache, 1), pages, 0, seq);
            const auto elements = kKvPageTokens * ks;
            if (cache.plane_bytes != row_nbytes(kv_key_dtype(dtype), elements) ||
                pool.bytes() != 2 * kv_row_nbytes(dtype, elements))
                throw std::runtime_error("Compressed KV page byte budget");

            cuda_ops::batched_qk_norm_rope_kv_append_f32(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, seq - 1, nq, nkv, hd, 0, 0, seq, 10000.f, 1e-6f, true,
                ctx.stream(), qs, ks, ks, nullptr, dtype, cache);
            cuda_ops::fused_qk_norm_rope_kv_append_f32(q.ptr<float>() + (seq - 1) * qs,
                k.ptr<float>() + (seq - 1) * ks, v.ptr<float>() + (seq - 1) * ks, nullptr, nullptr,
                nullptr, nullptr, nq, nkv, hd, 0, nullptr, seq - 1, seq, 10000.f, 1e-6f, true,
                ctx.stream(), nullptr, dtype, cache);

            double min_cosine = 1.0, max_rmse = 0.0;
            auto compare = [&](const HostTensor& reference, int rows, const char* path) {
                const auto packed = ctx.download(out);
                const int count = rows * qs;
                const auto* expected = reference.data<float>();
                const auto* actual = packed.data<float>();
                const double dot = std::inner_product(actual, actual + count, expected, 0.0);
                const double aa = std::inner_product(actual, actual + count, actual, 0.0);
                const double bb = std::inner_product(expected, expected + count, expected, 0.0);
                double sse = 0.0;
                for (int j = 0; j < count; ++j) {
                    const double error = actual[j] - expected[j];
                    sse += error * error;
                }
                const double cosine = dot / std::sqrt(aa * bb), rmse = std::sqrt(sse / count);
                min_cosine = std::min(min_cosine, cosine);
                max_rmse = std::max(max_rmse, rmse);
                if (!(cosine > (dtype == DType::K4V4 ? 0.99 : 0.995) && rmse < 0.03))
                    throw std::runtime_error(std::string(dtype_name(dtype)) + " " + path + " hd=" + std::to_string(hd) +
                        " rows=" + std::to_string(rows) + " cosine=" + std::to_string(cosine) +
                        " RMSE=" + std::to_string(rmse));
                return packed;
            };
            auto reference = [&](int pos, int rows, int sw, bool causal) {
                cuda_ops::gqa_prefill_causal_f32(q.ptr<float>() + pos * qs, k.ptr(), v.ptr(), out.ptr<float>(),
                    rows, nq, nkv, hd, pos, seq, scale, ctx.stream(), qs, DType::F32, {}, sw, causal);
                return ctx.download(out);
            };
            const auto causal = reference(0, seq, 0, true);
            cuda_ops::gqa_prefill_online_f32(q.ptr<float>(), qs, cache, out.ptr<float>(), seq, nq, nkv,
                                            hd, 0, scale, ctx.stream());
            const auto online = compare(causal, seq, "online prefill");
            // A single visible token returns the value of that head without mixing rows.
            const auto first_value = model_io::to_f32_host(model_io::quantize_host_matrix(hv, kv_value_dtype(dtype)));
            for (int h = 0; h < nkv; ++h) {
                const auto* expected = first_value.data<float>() + h * hd;
                const auto* actual = online.data<float>() + h * (nq / nkv) * hd;
                expect_close({actual, actual + hd}, {expected, expected + hd}, 4e-4, 1e-3, "Compressed single-token value");
            }

            auto* query = q.ptr<float>() + start * qs;
            for (int rows = 1; rows <= 8; ++rows) {
                const auto sw = reference(start, rows, window, true);
                cuda_ops::gqa_prefill_causal_f32(query, nullptr, nullptr, out.ptr<float>(), rows,
                    nq, nkv, hd, start, seq, scale, ctx.stream(), qs, dtype, cache, window);
                compare(sw, rows, "tiled SWA");
            }
            const auto bidirectional = reference(0, seq, 0, false);
            cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), nullptr, nullptr, out.ptr<float>(), seq,
                nq, nkv, hd, 0, seq, scale, ctx.stream(), qs, dtype, cache, 0, false);
            compare(bidirectional, seq, "bidirectional prefill");

            HostTensor image({4, 2}, DType::I32);
            for (int row = 0; row < 4; ++row) {
                image.data<int32_t>()[2 * row] = start;
                image.data<int32_t>()[2 * row + 1] = start + 4;
            }
            const auto bounds = ctx.upload(image, false);
            cuda_ops::gqa_prefill_causal_f32(query, k.ptr(), v.ptr(), out.ptr<float>(), 4,
                nq, nkv, hd, start, seq, scale, ctx.stream(), qs, DType::F32, {}, window, true, bounds.ptr<int>());
            const auto image_ref = ctx.download(out);
            cuda_ops::gqa_prefill_causal_f32(query, nullptr, nullptr, out.ptr<float>(), 4,
                nq, nkv, hd, start, seq, scale, ctx.stream(), qs, dtype, cache, window, true, bounds.ptr<int>());
            compare(image_ref, 4, "image mask with SWA");

            const auto verify = reference(start, 4, window, true);
            cuda_ops::batched_qk_norm_rope_kv_append_f32(query, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, 4, nq, 0, hd, 0, start, seq, 10000.f, 1e-6f, true,
                ctx.stream(), qs, 0, 0, nullptr, dtype, cache);
            cuda_ops::gqa_prefill_online_f32(query, qs, cache, out.ptr<float>(), 4, nq, nkv,
                                            hd, start, scale, ctx.stream(), window);
            compare(verify, 4, "online SWA with shared KV");
            for (const int count : {1, splits}) {
                for (int row = 0; row < 4; ++row) {
                    cuda_ops::gqa_splitk_decode_f32(query + row * qs, nullptr, nullptr, out.ptr<float>() + row * qs,
                        partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd, lengths.ptr<int>() + row,
                        verify_lengths[row], seq, scale, count, ctx.stream(), true, dtype, nullptr, nullptr, cache, window);
                }
                compare(verify, 4, "decode and M=4 verify");
            }
            std::cout << "  [PASS] " << dtype_name(dtype) << " attention vs FP32 hd=" << hd
                      << " min_cosine=" << min_cosine << " max_RMSE=" << max_rmse << '\n';
        }
        arena.reset(mark);
    }
}

static void test_cuda_kv_cache_contents(CudaContext& ctx) {
    constexpr int nq = 16, nkv = 8, hd = 128, seq = kKvPageTokens + 3, splits = 8;
    constexpr int qs = nq * hd, ks = nkv * hd, page_elements = kKvPageTokens * ks;
    std::mt19937_64 rng(903);
    const auto q = rand_f32({seq, qs}, rng, 1.f);
    const auto k = rand_f32({seq, ks}, rng, 1.f);
    const auto v = rand_f32({seq, ks}, rng, 0.25f);
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    const auto norm = ctx.upload(make_ones_f32({hd}), false);
    const auto dv = ctx.upload(v, false);
    const auto partial = arena.alloc_tensor({nq, splits, hd}, DType::F32);
    const auto stats = arena.alloc_tensor({nq, splits, 2}, DType::F32);
    const auto out = arena.alloc_tensor({nq, hd}, DType::F32);
    HostTensor rotated;
    for (const auto dtype : {DType::F32, DType::F16, DType::BF16, DType::F8_E4M3,
                             DType::Q8_0, DType::K8V4, DType::K4V4}) {
        auto frame = arena.scoped_rewind();
        const auto cache = make_cuda_kv_view(arena, dtype, seq, nkv, hd);
        CudaKvPool pool;
        CudaKvPool::Table table;
        pool.ensure(ctx, std::span(&cache, 1), table, 0, seq);
        const auto dq = ctx.upload(q, false), dk = ctx.upload(k, false);
        cuda_ops::batched_qk_norm_rope_kv_append_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
            norm.ptr<float>(), norm.ptr<float>(), nullptr, nullptr, kKvPageTokens, nq, nkv, hd, hd, 0, seq,
            1000000.f, 1e-6f, true, ctx.stream(), qs, ks, ks, nullptr, dtype, cache);
        for (int pos = kKvPageTokens; pos < seq; ++pos) {
            cuda_ops::fused_qk_norm_rope_kv_append_f32(dq.ptr<float>() + pos * qs, dk.ptr<float>() + pos * ks,
                dv.ptr<float>() + pos * ks, norm.ptr<float>(), norm.ptr<float>(), nullptr, nullptr, nq, nkv, hd,
                hd, nullptr, pos, seq, 1000000.f, 1e-6f, true, ctx.stream(), nullptr, dtype, cache);
        }
        if (dtype == DType::F32) rotated = ctx.download(dk);
        auto expected_k = model_io::quantize_host_matrix(rotated, kv_key_dtype(dtype));
        auto expected_v = model_io::quantize_host_matrix(v, kv_value_dtype(dtype));
        size_t rounding_ties = 0;
        std::array<uint8_t*, 2> pages{};
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pages.data(), cache.pages, sizeof(pages), cudaMemcpyDeviceToHost, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        for (int page = 0; page < static_cast<int>(pages.size()); ++page) {
            std::vector<uint8_t> bytes(cache.page_bytes());
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(bytes.data(), pages[page], bytes.size(), cudaMemcpyDeviceToHost, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            const auto check_plane = [&](HostTensor& expected, const HostTensor& input, size_t offset) {
                const auto type = expected.desc.dtype;
                const auto row_bytes = row_nbytes(type, hd);
                for (int t = 0; t < std::min(kKvPageTokens, seq - page * kKvPageTokens); ++t) {
                    for (int h = 0; h < nkv; ++h) {
                        const int row = (page * kKvPageTokens + t) * nkv + h;
                        auto* ref = expected.storage.data() + row * row_bytes;
                        const auto* source = input.data<float>() + row * hd;
                        const auto* plane = bytes.data() + offset;
                        const auto require = [&](bool ok) {
                            if (!ok) throw std::runtime_error(std::string(dtype_name(dtype)) + " stored KV differs from CPU encoding, row=" +
                                std::to_string(row) + (offset ? " V" : " K"));
                        };
                        if (type == DType::Q8_0 || type == DType::Q4_0) {
                            const size_t payload = type == DType::Q4_0 ? 16 : 32;
                            const int group = (h * kKvPageTokens + t) * (hd / 32);
                            const auto* scales = plane + (page_elements / 32) * payload;
                            for (int b = 0; b < hd / 32; ++b) {
                                auto* block = ref + b * (payload + 2);
                                const auto* scale = scales + 2 * (group + b);
                                const auto* packed = plane + payload * (group + b);
                                const auto* x = source + 32 * b;
                                const float peak = *std::max_element(x, x + 32, [](float a, float c) {
                                    return std::abs(a) < std::abs(c);
                                });
                                const bool q4 = type == DType::Q4_0;
                                const double ideal_scale = q4 ? peak / -8.0 : std::abs(peak) / 127.0;
                                // Division vs reciprocal-multiply can straddle a rounding boundary.
                                if (std::memcmp(scale, block, 2) != 0) {
                                    uint16_t actual_bits, ref_bits;
                                    std::memcpy(&actual_bits, scale, 2);
                                    std::memcpy(&ref_bits, block, 2);
                                    const auto ae = std::abs(fp16_to_fp32(actual_bits) - ideal_scale);
                                    const auto ee = std::abs(fp16_to_fp32(ref_bits) - ideal_scale);
                                    require(ae <= ee + std::abs(ideal_scale) * 2e-7);
                                    ++rounding_ties;
                                }
                                if (std::memcmp(packed, block + 2, payload) != 0) {
                                    const auto code = [&](const uint8_t* p, int i) -> int {
                                        return q4 ? (p[i % 16] >> (4 * (i / 16)) & 15) - 8 : static_cast<int8_t>(p[i]);
                                    };
                                    for (int i = 0; i < 32; ++i) {
                                        const auto actual = code(packed, i), ref_code = code(block + 2, i);
                                        if (actual == ref_code) continue;
                                        require(std::abs(actual - ref_code) == 1 && ideal_scale != 0 &&
                                                std::abs(x[i] / ideal_scale - (actual + ref_code) * 0.5) <= 2e-5);
                                        ++rounding_ties;
                                    }
                                }
                                // Decode must agree when both sides consume the same rounded values.
                                std::memcpy(block, scale, 2);
                                std::memcpy(block + 2, packed, payload);
                            }
                        } else {
                            require(std::memcmp(plane + (t * nkv + h) * row_bytes, ref, row_bytes) == 0);
                        }
                    }
                }
            };
            check_plane(expected_k, rotated, 0);
            check_plane(expected_v, v, cache.plane_bytes);
        }
        const auto key_f32 = ctx.upload(model_io::to_f32_host(expected_k), false);
        const auto val_f32 = ctx.upload(model_io::to_f32_host(expected_v), false);
        for (const int length : {46, kKvPageTokens + 1, seq}) {
            const auto* query = dq.ptr<float>() + (length - 1) * qs;
            const float scale = 1.f / std::sqrt(static_cast<float>(hd));
            cuda_ops::gqa_splitk_decode_f32(query, key_f32.ptr(), val_f32.ptr(), out.ptr<float>(),
                partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd, nullptr, length, seq, scale, splits,
                ctx.stream(), true, DType::F32);
            const auto expected = ctx.download(out);
            cuda_ops::gqa_splitk_decode_f32(query, nullptr, nullptr, out.ptr<float>(),
                partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd, nullptr, length, seq, scale, splits,
                ctx.stream(), true, dtype, nullptr, nullptr, cache);
            const auto actual = ctx.download(out);
            require_codec_close(dtype, "KV decode against the same dequantized values",
                {actual.data<float>(), qs}, {expected.data<float>(), qs});
        }
        std::cout << "  [PASS] GQA 16:8 HD128 " << dtype_name(dtype) << ": KV encoding and decode, rounding ties="
                  << rounding_ties << '\n';
    }
}

static void test_cuda_wide_q8_decode(CudaContext& ctx) {
    constexpr int nq = 2, nkv = 1, splits = 13;
    constexpr int window = 32 * kKvPageTokens + 3, seq = window + 10;
    std::mt19937_64 rng(249);
    auto& arena = ctx.scratch_arena();
    for (const int hd : {256, 512}) {
        auto frame = arena.scoped_rewind();
        const auto cache = make_cuda_kv_view(arena, DType::Q8_0, seq, nkv, hd);
        CudaKvPool pool;
        CudaKvPool::Table pages;
        pool.ensure(ctx, std::span(&cache, 1), pages, 0, seq);
        const auto q = ctx.upload(rand_f32({seq, nq * hd}, rng, 1.f), false);
        const auto k = ctx.upload(rand_f32({seq, hd}, rng, 1.f), false);
        const auto v = ctx.upload(rand_f32({seq, hd}, rng, 0.25f), false);
        cuda_ops::batched_qk_norm_rope_kv_append_f32(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, seq, nq, nkv, hd, 0, 0, seq, 10000.f, 1e-6f, true,
            ctx.stream(), nq * hd, hd, hd, nullptr, DType::Q8_0, cache);
        const auto len = arena.alloc_tensor({1}, DType::I32);
        const int length = seq;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(len.ptr(), &length, sizeof(length), cudaMemcpyHostToDevice, ctx.stream()));
        const auto partial = arena.alloc_tensor({nq, splits, hd}, DType::F32);
        const auto stats = arena.alloc_tensor({nq, splits, 2}, DType::F32);
        const auto out = arena.alloc_tensor({nq, hd}, DType::F32);
        auto decode = [&](int dispatch_length) {
            const auto* query = q.ptr<float>() + static_cast<int64_t>(seq - 1) * nq * hd;
            cuda_ops::gqa_splitk_decode_f32(query, nullptr, nullptr, out.ptr<float>(), partial.ptr<float>(),
                stats.ptr<float>(), nq, nkv, hd, len.ptr<int>(), dispatch_length, seq, 1.f / std::sqrt(float(hd)),
                splits, ctx.stream(), true, DType::Q8_0, nullptr, nullptr, cache, window);
            return ctx.download(out);
        };
        // Graph-style device length gives both kernels identical split ranges,
        // including a non-page-aligned window and short split tails.
        const auto original = decode(kKvPageTokens);
        const auto wide = decode(seq);
        if (wide.storage != original.storage) throw std::runtime_error("Wide Q8 KV staging changed split decode output");
    }
}

void test_cuda_sliding_window(CudaContext& ctx) {
    test_cuda_kv_cache_contents(ctx);
    test_cuda_wide_q8_decode(ctx);
    constexpr int seq = 192, window = 32, nq = 4, nkv = 2, splits = 8;
    std::mt19937_64 rng(343);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    for (const int hd : {64, 256}) {
        const int q_dim = nq * hd, kv_dim = nkv * hd;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const auto q = rand_f32({seq, q_dim}, rng, 0.5f);
        const auto k = rand_f32({seq, kv_dim}, rng, 0.5f);
        const auto v = rand_f32({seq, kv_dim}, rng, 0.25f);
        const auto dq = ctx.upload(q, false), dk = ctx.upload(k, false), dv = ctx.upload(v, false);
        const auto out = arena.alloc_tensor({seq, q_dim}, DType::F32);
        const auto decoded = arena.alloc_tensor({q_dim}, DType::F32);
        const auto partial = arena.alloc_tensor({nq, splits, hd}, DType::F32);
        const auto stats = arena.alloc_tensor({nq, splits, 2}, DType::F32);

        std::vector<double> reference(seq * q_dim);
        for (int pos = 0; pos < seq; ++pos) {
            const int first = std::max(0, pos + 1 - window);
            for (int h = 0; h < nq; ++h) {
                const int kh = h / (nq / nkv);
                const auto* query = q.data<float>() + pos * q_dim + h * hd;
                auto* dst = reference.data() + pos * q_dim + h * hd;
                float probability[window];
                float sum = 0.0f;
                for (int t = first; t <= pos; ++t) {
                    const auto* key = k.data<float>() + t * kv_dim + kh * hd;
                    float dot = 0.0f;
                    for (int i = 0; i < hd; ++i) dot += query[i] * key[i];
                    const float p = std::exp(dot * scale);
                    probability[t - first] = p;
                    sum += p;
                }
                for (int t = first; t <= pos; ++t) {
                    const auto* value = v.data<float>() + t * kv_dim + kh * hd;
                    for (int i = 0; i < hd; ++i) dst[i] += (probability[t - first] / sum) * value[i];
                }
            }
        }
        for (const auto dtype : {DType::F32, DType::F16}) {
            const auto cache = make_cuda_kv_view(arena, dtype, seq, nkv, hd);
            CudaKvPool pool;
            CudaKvPool::Table pages;
            pool.ensure(ctx, std::span(&cache, 1), pages, 0, seq);
            cuda_ops::batched_qk_norm_rope_kv_append_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, seq, nq, nkv, hd, 0, 0, seq, 10000.0f, 1e-6f, true,
                ctx.stream(), q_dim, kv_dim, kv_dim, nullptr, dtype, cache);
            auto read = [&](const Tensor& t) {
                const auto host = ctx.download(t);
                return std::vector<float>(host.data<float>(), host.data<float>() + host.desc.numel());
            };

            cuda_ops::gqa_prefill_online_f32(dq.ptr<float>(), q_dim, cache, out.ptr<float>(), seq, nq, nkv,
                hd, 0, scale, ctx.stream(), window);
            expect_close(read(out), reference, 2.5e-4, 2e-3, "SWA paged online prefill");
            cuda_ops::gqa_prefill_causal_f32(dq.ptr<float>(), nullptr, nullptr, out.ptr<float>(), seq, nq, nkv,
                hd, 0, seq, scale, ctx.stream(), q_dim, dtype, cache, window);
            expect_close(read(out), reference, 8e-5, 1e-3, "SWA paged tiled prefill");
            for (const int length : {3, kKvPageTokens + 3, seq}) {
                cuda_ops::gqa_splitk_decode_f32(dq.ptr<float>() + (length - 1) * q_dim, nullptr, nullptr,
                    decoded.ptr<float>(), partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd, nullptr,
                    length, seq, scale, splits, ctx.stream(), true, dtype, nullptr, nullptr, cache, window);
                auto first = reference.begin() + (length - 1) * q_dim;
                expect_close(read(decoded), {first, first + q_dim}, 8e-5, 1e-3, "SWA paged Split-KV decode");
            }
        }
        arena.reset(mark);
    }
    std::cout << "  [PASS] SWA window 32, 192 tokens, online/tiled prefill and Split-KV decode vs FP32\n";
    for (const auto dtype : {DType::Q8_0, DType::K8V4, DType::K4V4, DType::BF16, DType::F8_E4M3})
        test_cuda_compressed_attention(ctx, dtype);
}

void test_cuda_gemma_epilogues(CudaContext& ctx) {
    constexpr int rows = 3, width = 64;
    constexpr float eps = 1e-6f, cap = 0.5f;
    std::mt19937_64 rng(419);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto gate_up = rand_f32({rows, 2 * width}, rng, 2.0f);
    const auto w = rand_f32({width}, rng, 1.0f);
    const auto dgu = ctx.upload(gate_up, false), dw = ctx.upload(w, false);
    const auto out = arena.alloc_tensor({rows, width}, DType::F32);
    const auto q8 = arena.alloc_tensor({rows, width}, DType::Q8_1);
    std::vector<double> act(rows * width), post(rows * width);
    for (int r = 0; r < rows; ++r) {
        const auto* gate = gate_up.data<float>() + r * 2 * width;
        float sq = 0.0f;
        for (int i = 0; i < width; ++i) {
            const float x = gate[i];
            const float y = 0.5f * x * (1.0f + std::tanh(std::sqrt(2.0f / 3.14159265359f) *
                (x + 0.044715f * x * x * x))) * gate[width + i];
            act[r * width + i] = y;
            sq += y * y;
        }
        const float inv = 1.0f / std::sqrt(sq / width + eps);
        for (int i = 0; i < width; ++i) post[r * width + i] = act[r * width + i] * inv * w.data<float>()[i];
    }
    auto read = [&]() {
        const auto h = ctx.download(out);
        return std::vector<float>(h.data<float>(), h.data<float>() + rows * width);
    };
    cuda_ops::geglu_interleaved_f32(dgu.ptr<float>(), out.ptr<float>(), rows, width, ctx.stream());
    expect_close(read(), act, 2e-6, 1e-6, "GeGLU F32");
    cuda_ops::geglu_interleaved_q8_1(dgu.ptr<float>(), q8.ptr(), rows, width, ctx.stream());
    const auto packed = ctx.download(q8);
    for (int i = 0; i < rows * width; i += 32) {
        const auto& block = packed.data<BlockQ8_1>()[i / 32];
        const auto* bytes = reinterpret_cast<const int8_t*>(block.qs);
        float maximum = 0.0f;
        int lo = 0, hi = 0;
        for (int j = 0; j < 32; ++j) {
            maximum = std::max(maximum, static_cast<float>(std::abs(act[i + j])));
            (j < 16 ? lo : hi) += bytes[j];
            if (std::abs(block.d * bytes[j] - act[i + j]) > block.d * 0.5f + 3e-6f) {
                throw std::runtime_error("GeGLU Q8_1 quantization parity");
            }
        }
        if (std::abs(block.d - maximum / 127.0f) > 1e-7f ||
            std::abs(block.s_lo - block.d * lo) > 1e-6f ||
            std::abs(block.s_hi - block.d * hi) > 1e-6f ||
            std::abs(block.s_all - block.d * (lo + hi)) > 1e-6f) {
            throw std::runtime_error("GeGLU Q8_1 block metadata parity");
        }
    }
    const auto normalized = arena.alloc_tensor({rows, width}, DType::F32);
    cuda_ops::rmsnorm_f32(out.ptr<float>(), dw.ptr<float>(), normalized.ptr<float>(), rows, width, eps, ctx.stream());
    auto host = ctx.download(normalized);
    expect_close({host.data<float>(), host.data<float>() + rows * width}, post, 2e-6, 1e-6, "Gemma post RMSNorm");
    auto mixed = arena.alloc_tensor({rows, width}, DType::F32);
    auto split = arena.alloc_tensor({rows, width}, DType::F32);
    for (auto* dst : {&mixed, &split}) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst->ptr(), out.ptr(), out.nbytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    constexpr float input_scale = 1.41421356f, output_scale = 0.70710678f;
    cuda_ops::scale_f32(split.ptr<float>(), rows * width, input_scale, ctx.stream());
    cuda_ops::add_residual_f32(split.ptr<float>(), normalized.ptr<float>(), split.ptr<float>(), rows * width, ctx.stream());
    cuda_ops::scale_f32(split.ptr<float>(), rows * width, output_scale, ctx.stream());
    cuda_ops::rmsnorm_mix_f32(out.ptr<float>(), dw.ptr<float>(), mixed.ptr<float>(), rows, width,
                            eps, input_scale, output_scale, ctx.stream());
    const auto mix_host = ctx.download(mixed), split_host = ctx.download(split);
    if (!std::equal(mix_host.data<float>(), mix_host.data<float>() + rows * width, split_host.data<float>()))
        throw std::runtime_error("Fused RMSNorm mix changes the split epilogue result");
    cuda_ops::add_residual_f32(out.ptr<float>(), normalized.ptr<float>(), split.ptr<float>(), rows * width, ctx.stream());
    cuda_ops::scale_f32(split.ptr<float>(), rows * width, output_scale, ctx.stream());
    cuda_ops::rmsnorm_residual_f32(out.ptr<float>(), dw.ptr<float>(), out.ptr<float>(), mixed.ptr<float>(),
                                 rows, width, eps, output_scale, ctx.stream());
    if (ctx.download(mixed).storage != ctx.download(split).storage)
        throw std::runtime_error("Fused RMSNorm residual changes the split epilogue result");
    constexpr int out_cols = 7, stride = 2 * width + 3, offset = width + 3;
    const auto ple = ctx.upload(rand_f32({rows, stride}, rng), false);
    const auto bf16_w = arena.alloc_tensor({out_cols, width}, DType::BF16);
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(bf16_w.ptr(), 0, bf16_w.nbytes(), ctx.stream()));
    const auto x1 = arena.alloc_tensor({rows, 2 * width}, DType::BF16);
    const auto x2 = arena.alloc_tensor({rows, 2 * width}, DType::BF16);
    const auto w1 = arena.alloc_tensor({out_cols, 2 * width}, DType::BF16);
    const auto w2 = arena.alloc_tensor({out_cols, 2 * width}, DType::BF16);
    cuda_ops::gemma_ple_gate_f32(out.ptr<float>(), ple.ptr<float>(), mixed.ptr<float>(),
                                rows, width, stride, offset, ctx.stream());
    const auto packed_ref = arena.alloc_tensor({rows, width}, DType::Q8_1);
    cuda_ops::quantize_x_q8_1(mixed.ptr<float>(), nullptr, nullptr, nullptr, packed_ref.ptr(), rows, width, 0.f, ctx.stream());
    cuda_ops::gemma_ple_gate_q8_1(out.ptr<float>(), ple.ptr<float>(), q8.ptr(), rows, width, stride, offset, ctx.stream());
    if (ctx.download(q8).storage != ctx.download(packed_ref).storage)
        throw std::runtime_error("Gated Q8_1 changes the split projection input");
    cuda_ops::pack_bf16_gemm_pair(mixed.ptr<float>(), bf16_w.ptr<uint16_t>(), x1.ptr<uint16_t>(), w1.ptr<uint16_t>(),
                                  rows, out_cols, width, ctx.stream());
    cuda_ops::pack_gated_bf16_gemm_pair(out.ptr<float>(), bf16_w.ptr<uint16_t>(), x2.ptr<uint16_t>(), w2.ptr<uint16_t>(),
                                        rows, out_cols, width, ple.ptr<float>(), stride, offset, ctx.stream());
    if (ctx.download(x1).storage != ctx.download(x2).storage || ctx.download(w1).storage != ctx.download(w2).storage)
        throw std::runtime_error("Gated BF16 pair changes the split projection input");
    cuda_ops::softcap_f32(normalized.ptr<float>(), rows * width, cap, ctx.stream());
    for (auto& x : post) x = cap * std::tanh(x / cap);
    host = ctx.download(normalized);
    expect_close({host.data<float>(), host.data<float>() + rows * width}, post, 2e-6, 1e-6, "Gemma logit softcap");
    arena.reset(mark);
    std::cout << "  [PASS] GeGLU F32/Q8_1, post RMSNorm and logit softcap vs FP32\n";
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
void test_wave_d_gated_mmq(CudaContext& ctx);

void test_cuda_wave2_prefill(CudaContext& ctx) {
    test_wave_d_gated_mmq(ctx);
    std::cout << "Testing INT8 MMQ, chunkwise GatedDeltaNet, and tiled GQA prefill...\n";
    std::mt19937_64 rng(452);
    auto& arena = ctx.scratch_arena();
    auto upload_random = [&](std::initializer_list<int64_t> shape, float scale = 0.25f) {
        return ctx.upload(rand_f32(shape, rng, scale), false);
    };
    auto read = [&](const Tensor& t) {
        auto h = ctx.download(t);
        return std::vector<float>(h.data<float>(), h.data<float>() + h.desc.numel());
    };
    {
        const auto rewind = arena.scoped_rewind();
        constexpr int rows = 128, cols = 64, width = 2048;
        std::mt19937_64 linear_rng(193);
        auto input = rand_f32({rows, width}, linear_rng, 1.73f);
        auto weight = rand_f32({cols, width}, linear_rng, 0.06f);
        input.data<float>()[0] = std::numeric_limits<float>::infinity();
        weight.data<float>()[0] = 0.06f;
        const auto dx = ctx.upload(input, false);
        const auto dw = ctx.upload(weight, false);
        auto actual = arena.alloc_tensor({rows, cols}, DType::F32);

        // An unaligned output selects the existing scalar FP32 tile.
        auto ref_storage = arena.alloc_tensor({rows * cols + 1}, DType::F32);
        auto ref = Tensor::make_contiguous({rows, cols}, DType::F32, Backend::CUDA, ref_storage.ptr<float>() + 1);
        cuda_ops::linear_f32(dx.ptr<float>(), dw.ptr<float>(), ref.ptr<float>(), rows, cols, width, ctx.stream());
        cuda_ops::linear_f32(dx.ptr<float>(), dw.ptr<float>(), actual.ptr<float>(), rows, cols, width, ctx.stream());
        const auto expected = ctx.download(ref);
        const auto got = ctx.download(actual);
        if (std::memcmp(got.storage.data(), expected.storage.data(), actual.nbytes()) != 0) {
            throw std::runtime_error("Register-tiled FP32 prefill changed the scalar accumulation result");
        }
    }
    auto mark = arena.mark();
    constexpr int M = 128, N = 73, K = 768;
    HostTensor x = rand_f32({M, K}, rng);
    auto dx = ctx.upload(x, false);
    auto qx = arena.alloc_tensor({M, K}, DType::Q8_1);
    cuda_ops::quantize_x_q8_1(dx.ptr<float>(), nullptr, nullptr, nullptr, qx.ptr(), M, K, 0.0f, ctx.stream());
    auto hq = ctx.download(qx);
    std::vector<float> quantized(M * K);
    for (int block = 0; block < M * K / 32; ++block) {
        const auto& q = hq.data<BlockQ8_1>()[block];
        const auto* qs = reinterpret_cast<const int8_t*>(q.qs);
        for (int k = 0; k < 32; ++k) quantized[block * 32 + k] = q.d * qs[k];
    }

    auto check_mmq = [&]<typename W>(DType dtype, auto mmq, auto dequantize) {
        constexpr int blocks = K / 256;
        HostTensor w = HostTensor::create({N, K}, dtype);
        for (auto& byte : w.storage) byte = static_cast<uint8_t>(rng());
        for (int i = 0; i < N * blocks; ++i) {
            auto& block = w.data<W>()[i];
            if constexpr (std::is_same_v<W, BlockQ4_A> || std::is_same_v<W, BlockQ8_A>) {
                for (int sub = 0; sub < 8; ++sub) block.d[sub] = fp32_to_fp16(0.002f + 0.0001f * sub);
            } else {
                block.d = fp32_to_fp16(0.00002f + 0.000001f * (i % 7));
                if constexpr (!std::is_same_v<W, BlockQ6_K> && !std::is_same_v<W, BlockQ6_A>)
                    block.dmin = fp32_to_fp16(0.0001f);
            }
        }
        auto dw = ctx.upload(w, false);
        std::vector<float> weights(N * K);
        for (int n = 0; n < N; ++n) dequantize(w.data<W>() + n * blocks, weights.data() + n * K, K);
        for (int rows : {4, 17, 64, M}) {
            auto dy = arena.alloc_tensor({rows, N}, DType::F32);
            mmq(qx.ptr(), dw.ptr(), dy.ptr<float>(), rows, N, K, ctx.stream(), ctx.cost_hardware());
            std::vector<double> ref(rows * N), ref_quantized(rows * N);
            for (int m = 0; m < rows; ++m) {
                for (int n = 0; n < N; ++n) {
                    for (int k = 0; k < K; ++k) {
                        double weight = weights[n * K + k];
                        ref[m * N + n] += weight * x.data<float>()[m * K + k];
                        ref_quantized[m * N + n] += weight * quantized[m * K + k];
                    }
                }
            }
            std::string label = std::string("MMQ ") + dtype_name(dtype) + " M=" + std::to_string(rows);
            auto got = read(dy);
            expect_close(got, ref_quantized, 2e-5, 1e-5, label + " with dequantized inputs");
            expect_close(got, ref, 0.0, 0.015, label + " with FP32 activations");
        }
    };
    check_mmq.operator()<BlockQ4_A>(DType::Q4_A, cuda_ops::mmq_q4_a_q8_1, dequantize_row_q4_a);
    check_mmq.operator()<BlockQ8_A>(DType::Q8_A, cuda_ops::mmq_q8_a_q8_1, dequantize_row_q8_a);
    check_mmq.operator()<BlockQ6_K>(DType::Q6_K, cuda_ops::mmq_q6_k_q8_1, dequantize_row_q6_k);
    check_mmq.operator()<BlockQ4_K>(DType::Q4_K, cuda_ops::mmq_q4_k_q8_1, dequantize_row_q4_k);
    check_mmq.operator()<BlockQ5_K>(DType::Q5_K, cuda_ops::mmq_q5_k_q8_1, dequantize_row_q5_k);
    check_mmq.operator()<BlockQ6_A>(DType::Q6_A, cuda_ops::mmq_q6_a_q8_1, dequantize_row_q6_a);
    arena.reset(mark);

    constexpr int nk = 2, nv = 4, dk = 128, dv = 128;
    constexpr int vdim = nv * dv, conv = 2 * nk * dk + vdim;
    const float qs = 1.0f / std::sqrt(static_cast<float>(dk));
    auto qkv = upload_random({M, conv}), z = upload_random({M, vdim});
    auto a = upload_random({M, nv}), b = upload_random({M, nv});
    auto cw = upload_random({conv, 4}), cb = upload_random({conv}, 0.05f);
    auto al = upload_random({nv}), dt = upload_random({nv}), norm = upload_random({dv});
    auto init_conv = rand_f32({conv, 3}, rng), init_state = rand_f32({nv, dk, dv}, rng, 0.01f);
    auto cs_ref = ctx.upload(init_conv, false), ss_ref = ctx.upload(init_state, false);
    auto cs = ctx.upload(init_conv, false), ss = ctx.upload(init_state, false);
    auto ref = arena.alloc_tensor({M, vdim}, DType::F32), out = arena.alloc_tensor({M, vdim}, DType::F32);
    auto scratch = arena.alloc_tensor({static_cast<int64_t>(
        cuda_ops::gated_deltanet_prefill_scratch_floats(M, nk, nv, dk, dv))}, DType::F32);
    for (int m = 0; m < M; ++m) {
        cuda_ops::fused_gated_deltanet_step_f32(
            qkv.ptr<float>() + m * conv, z.ptr<float>() + m * vdim, a.ptr<float>() + m * nv, b.ptr<float>() + m * nv,
            cw.ptr<float>(), cb.ptr<float>(), al.ptr<float>(), dt.ptr<float>(), norm.ptr<float>(),
            cs_ref.ptr<float>(), ss_ref.ptr<float>(), ref.ptr<float>() + m * vdim,
            nk, nv, dk, dv, 1e-6f, qs, ctx.stream(), nullptr, true);
    }
    cuda_ops::fused_gated_deltanet_prefill_f32(
        qkv.ptr<float>(), conv, z.ptr<float>(), vdim, a.ptr<float>(), nv, b.ptr<float>(), nv,
        cw.ptr<float>(), cb.ptr<float>(), al.ptr<float>(), dt.ptr<float>(), norm.ptr<float>(),
        cs.ptr<float>(), ss.ptr<float>(), out.ptr<float>(), M, nk, nv, dk, dv, 1e-6f, qs, ctx.stream(),
        scratch.ptr<float>(), scratch.numel(), true);
    auto expected = read(ref);
    expect_close(read(out), {expected.begin(), expected.end()}, 9.99e-5, 9.99e-5, "GDN prefill output M=128");
    expected = read(ss_ref);
    expect_close(read(ss), {expected.begin(), expected.end()}, 9.99e-5, 9.99e-5, "GDN recurrent state M=128");
    expected = read(cs_ref);
    expect_close(read(cs), {expected.begin(), expected.end()}, 0.0, 0.0, "GDN convolution state M=128");
    arena.reset(mark);

    constexpr int nq = 6, nkv = 2, start = 5;
    for (int hd : {128, 256}) {
        int qcols = nq * hd, stride = qcols + 64;
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        auto q = upload_random({M, stride}, 0.8f);
        auto k = upload_random({start + M, nkv, hd}, 0.8f);
        auto v = upload_random({start + M, nkv, hd});
        for (int rows : {17, M}) {
            auto seq = arena.alloc_tensor({rows, qcols}, DType::F32);
            auto tiled = arena.alloc_tensor({rows, qcols}, DType::F32);
            for (int m = 0; m < rows; ++m) {
                cuda_ops::gqa_splitk_decode_f32(q.ptr<float>() + m * stride, k.ptr<float>(), v.ptr<float>(),
                    seq.ptr<float>() + m * qcols, nullptr, nullptr, nq, nkv, hd, nullptr, start + m + 1,
                    start + M, scale, 1, ctx.stream());
            }
            cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(), tiled.ptr<float>(),
                rows, nq, nkv, hd, start, start + M, scale, ctx.stream(), stride);
            expected = read(seq);
            expect_close(read(tiled), {expected.begin(), expected.end()}, 9.99e-6, 0.0,
                "GQA prefill head_dim=" + std::to_string(hd) + " M=" + std::to_string(rows));
            if (rows == M && hd == 128) {
                Tensor kh = arena.alloc_tensor({start + M, nkv, hd}, DType::F16);
                Tensor vh = arena.alloc_tensor({start + M, nkv, hd}, DType::F16);
                cuda_ops::dequantize_to_f16(k.ptr(), DType::F32, kh.ptr<uint16_t>(), start + M, nkv * hd, ctx.stream());
                cuda_ops::dequantize_to_f16(v.ptr(), DType::F32, vh.ptr<uint16_t>(), start + M, nkv * hd, ctx.stream());
                cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), kh.ptr(), vh.ptr(), tiled.ptr<float>(),
                    M, nq, nkv, hd, start, start + M, scale, ctx.stream(), stride, DType::F16);
                expect_close(read(tiled), {expected.begin(), expected.end()}, 4e-4, 1e-3, "GQA FP16 KV prefill");
                constexpr int splits = 4;
                auto partial = arena.alloc_tensor({nq, splits, hd}, DType::F32);
                auto stats = arena.alloc_tensor({nq, splits, 2}, DType::F32);
                auto step = arena.alloc_tensor({qcols}, DType::F32);
                cuda_ops::gqa_splitk_decode_f32(q.ptr<float>() + (M - 1) * stride, kh.ptr(), vh.ptr(),
                    step.ptr<float>(), partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd,
                    nullptr, start + M, start + M, scale, splits, ctx.stream(), true, DType::F16);
                expect_close(read(step), {expected.end() - qcols, expected.end()}, 4e-4, 1e-3,
                    "Grouped decode after FP16 KV prefill");
                const auto reference = arena.alloc_tensor({1, qcols}, DType::Q8_1);
                const auto packed = arena.alloc_tensor({1, qcols}, DType::Q8_1);
                cuda_ops::apply_sigmoid_gate_f32(step.ptr<float>(), q.ptr<float>(), qcols, ctx.stream());
                cuda_ops::quantize_x_q8_1(step.ptr<float>(), nullptr, nullptr, nullptr, reference.ptr(),
                                          1, qcols, 0, ctx.stream());
                cuda_ops::gqa_splitk_decode_f32(q.ptr<float>() + (M - 1) * stride, kh.ptr(), vh.ptr(),
                    nullptr, partial.ptr<float>(), stats.ptr<float>(), nq, nkv, hd,
                    nullptr, start + M, start + M, scale, splits, ctx.stream(), true, DType::F16,
                    packed.ptr<BlockQ8_1>(), q.ptr<float>());
                if (ctx.download(reference).storage != ctx.download(packed).storage) {
                    throw std::runtime_error("Fused attention and gate must produce the same Q8_1 blocks");
                }
            }
        }
        arena.reset(mark);
    }
    const auto old_kv_dtype = ctx.kv_dtype();
    for (int hd : {64, 128, 256, 512}) {
        const int prefix = kKvPageTokens - 3, rows = 23, total = prefix + rows;
        const int stride = nq * hd + 64;
        const float scale = hd == 512 ? 1.f : 1.0f / std::sqrt(static_cast<float>(hd));
        const auto q = upload_random({total, stride}, 0.5f);
        const auto k = upload_random({total, nkv * hd}, 0.5f);
        const auto v = upload_random({total, nkv * hd}, 0.25f);
        const auto reference_out = arena.alloc_tensor({rows, nq * hd}, DType::F32);
        const auto online_out = arena.alloc_tensor({rows, nq * hd}, DType::F32);
        std::vector<double> f16;
        for (auto dtype : {DType::F16, DType::F32, DType::Q8_0, DType::K8V4}) {
            if (hd == 512 && dtype == DType::F32) continue;
            ctx.set_kv_dtype(dtype);
            const auto persistent_mark = ctx.weight_arena().mark();
            {
                const auto cache = make_cuda_kv_view(ctx.weight_arena(), dtype, 262144, nkv, hd);
                CudaKvPool pool;
                CudaKvPool::Table pages;
                auto append = [&](int from, int count) {
                    pool.ensure(ctx, std::span(&cache, 1), pages, from, from + count);
                    cuda_ops::batched_qk_norm_rope_kv_append_f32(
                        q.ptr<float>() + from * stride, k.ptr<float>() + from * nkv * hd, v.ptr<float>() + from * nkv * hd,
                        nullptr, nullptr, nullptr, nullptr, count, nq, nkv, hd, 0, from, total, 10000.0f, 1e-6f,
                        true, ctx.stream(), stride, nkv * hd, nkv * hd, nullptr, dtype, cache);
                };
                append(0, prefix);
                if (pool.pages() != 1) throw std::runtime_error("KV must allocate only the first page");
                if (dtype != DType::F32) {
                    cuda_ops::gqa_prefill_causal_f32(q.ptr<float>(), nullptr, nullptr, reference_out.ptr<float>(),
                        rows, nq, nkv, hd, 0, total, scale, ctx.stream(), stride, dtype, cache);
                    cuda_ops::gqa_prefill_online_f32(q.ptr<float>(), stride, cache, online_out.ptr<float>(), rows,
                        nq, nkv, hd, 0, scale, ctx.stream());
                    const auto first_page = read(reference_out);
                    const auto online = read(online_out);
                    if (dtype == DType::F16 && online != first_page)
                        throw std::runtime_error("Streamed F16 prefill must preserve the FP32 reduction");
                    expect_close(online, {first_page.begin(), first_page.end()}, 2e-4, 1e-3,
                                 "Online attention on the first KV page");
                }
                append(prefix, rows);
                const auto bytes = 2 * kKvPageTokens * nkv * kv_row_nbytes(dtype, hd);
                if (pool.pages() != 2 || pool.bytes() != bytes) throw std::runtime_error("KV page payload size mismatch");
                const float* query = q.ptr<float>() + prefix * stride;
                cuda_ops::gqa_prefill_causal_f32(query, nullptr, nullptr, reference_out.ptr<float>(), rows,
                    nq, nkv, hd, prefix, total, scale, ctx.stream(), stride, dtype, cache);
                cuda_ops::gqa_prefill_online_f32(query, stride, cache, online_out.ptr<float>(), rows,
                    nq, nkv, hd, prefix, scale, ctx.stream());
                const auto reference = read(reference_out);
                const auto online = read(online_out);
                const auto tolerance = hd == 512 ? 6e-4 : 2e-4;
                expect_close(online, {reference.begin(), reference.end()}, tolerance, 1e-3, "Paged online attention");
                if (dtype != DType::F32) {
                    constexpr int window = 7;
                    auto range = HostTensor::create({rows, 2}, DType::I32);
                    auto* spans = range.data<int32_t>();
                    std::fill_n(spans, 2 * rows, -1);
                    for (int r = 1; r < rows - 2; ++r) {
                        spans[2 * r] = prefix + 1;
                        spans[2 * r + 1] = total - 2;
                    }
                    const auto mask = ctx.upload(range, false);
                    for (const int* bounds : {static_cast<const int*>(nullptr), mask.ptr<const int>()}) {
                        cuda_ops::gqa_prefill_causal_f32(query, nullptr, nullptr, reference_out.ptr<float>(), rows,
                            nq, nkv, hd, prefix, total, scale, ctx.stream(), stride, dtype, cache, window, true, bounds);
                        cuda_ops::gqa_prefill_online_f32(query, stride, cache, online_out.ptr<float>(), rows,
                            nq, nkv, hd, prefix, scale, ctx.stream(), window, bounds);
                        const auto masked = read(reference_out);
                        const auto result = read(online_out);
                        if (dtype == DType::F16 && result != masked)
                            throw std::runtime_error("Streamed F16 prefill must preserve the masked FP32 reduction");
                        expect_close(result, {masked.begin(), masked.end()}, tolerance, 1e-3,
                                     bounds ? "Online attention with image spans and sliding window" : "Online sliding window");
                    }
                }
                if (dtype == DType::Q8_0 || dtype == DType::K8V4) {
                    constexpr int window = 37, max_splits = 64;
                    const auto* last_q = query + (rows - 1) * stride;
                    cuda_ops::gqa_prefill_causal_f32(last_q, nullptr, nullptr, reference_out.ptr<float>(), 1,
                        nq, nkv, hd, total - 1, total, scale, ctx.stream(), stride, dtype, cache, window);
                    const auto decode_ref = read(reference_out);
                    auto length = HostTensor::create({1}, DType::I32);
                    length.data<int>()[0] = total;
                    const auto dev_length = ctx.upload(length, false);
                    const auto partial = arena.alloc_tensor({nq, max_splits, hd}, DType::F32);
                    const auto ml = arena.alloc_tensor({nq, max_splits, 2}, DType::F32);
                    const auto decoded = arena.alloc_tensor({nq, hd}, DType::F32);
                    const auto packed = arena.alloc_tensor({1, nq * hd}, DType::Q8_1);
                    const auto packed_ref = arena.alloc_tensor({1, nq * hd}, DType::Q8_1);
                    for (int splits : {1, 4, max_splits}) {
                        cuda_ops::gqa_splitk_decode_f32(last_q, nullptr, nullptr, decoded.ptr<float>(),
                            partial.ptr<float>(), ml.ptr<float>(), nq, nkv, hd, dev_length.ptr<int>(), total,
                            total, scale, splits, ctx.stream(), true, dtype, nullptr, nullptr, cache, window);
                        expect_close(read(decoded), {decode_ref.begin(), decode_ref.begin() + nq * hd}, 1e-5, 1e-5,
                            "Compressed paged decode across a page with sliding window and splits=" + std::to_string(splits));
                        if (splits != max_splits) continue;
                        cuda_ops::quantize_x_q8_1(decoded.ptr<float>(), nullptr, nullptr, nullptr, packed_ref.ptr(),
                            1, nq * hd, 0, ctx.stream());
                        cuda_ops::gqa_splitk_decode_f32(last_q, nullptr, nullptr, nullptr,
                            partial.ptr<float>(), ml.ptr<float>(), nq, nkv, hd, dev_length.ptr<int>(), total,
                            total, scale, splits, ctx.stream(), true, dtype, packed.ptr<BlockQ8_1>(), nullptr, cache, window);
                        if (ctx.download(packed_ref).storage != ctx.download(packed).storage)
                            throw std::runtime_error("Compressed split-KV decode must preserve the packed output");
                    }
                }
                if (hd != 512 && dtype == DType::F16) f16.assign(reference.begin(), reference.end());
                if (hd != 512 && dtype == DType::Q8_0) expect_close(online, f16, 1.5e-3, 1e-2, "Q8 KV attention accuracy");
            }
            ctx.weight_arena().reset(persistent_mark);
        }
        arena.reset(mark);
    }
    const auto& gpu = ctx.info();
    if (gpu.shared_mem_per_block_optin >= 96 * 1024) {
        constexpr int hd = 512, split_nq = 8, split_nkv = 2, stride = split_nq * hd + 64;
        const int rows = 16 * ((gpu.multi_processor_count + 1) / 2) + 1;
        const int prefix = rows + 17, total = prefix + rows;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const auto q = upload_random({total, stride}, 0.5f);
        const auto k = upload_random({total, split_nkv * hd}, 0.5f);
        const auto v = upload_random({total, split_nkv * hd}, 0.25f);
        const auto split_out = arena.alloc_tensor({rows, split_nq * hd}, DType::F32);
        auto persistent = ctx.weight_arena().scoped_rewind();
        const auto cache = make_cuda_kv_view(ctx.weight_arena(), DType::F16, total, split_nkv, hd);
        CudaKvPool pool;
        CudaKvPool::Table pages;
        pool.ensure(ctx, std::span(&cache, 1), pages, 0, total);
        cuda_ops::batched_qk_norm_rope_kv_append_f32(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, total, split_nq, split_nkv, hd, 0, 0, total, 10000.0f, 1e-6f,
            true, ctx.stream(), stride, split_nkv * hd, split_nkv * hd, nullptr, cache.dtype, cache);
        const float* query = q.ptr<float>() + prefix * stride;
        auto range = HostTensor::create({rows, 2}, DType::I32);
        auto* spans = range.data<int32_t>();
        std::fill_n(spans, 2 * rows, -1);
        for (int r = 1; r < rows - 1; ++r) {
            spans[2 * r] = prefix + 1;
            spans[2 * r + 1] = total - 1;
        }
        const auto mask = ctx.upload(range, false);
        auto check_split = [&](int window, const int* bounds) {
            cuda_ops::gqa_prefill_online_f32(query, stride, cache, split_out.ptr<float>(), rows, split_nq, split_nkv, hd,
                prefix, scale, ctx.stream(), window, bounds);
            const auto expected = read(split_out);
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(split_out.ptr(), 0, split_out.nbytes(), ctx.stream()));
            const auto used = arena.used();
            if (!cuda_ops::try_gqa_prefill_hd512_f16_split(ctx, query, stride, cache, split_out.ptr<float>(),
                rows, split_nq, split_nkv, prefix, scale, window, bounds) || arena.used() != used)
                throw std::runtime_error("HD512 split prefill did not launch or did not release its scratch");
            expect_close(read(split_out), {expected.begin(), expected.end()}, 1e-4, 1e-3, "HD512 F16 split prefill");
        };
        check_split(0, nullptr);
        check_split(std::max(rows + 3, 128), nullptr);
        check_split(std::max(rows + 3, 128), mask.ptr<int>());
        arena.reset(mark);
    }
    ctx.set_kv_dtype(old_kv_dtype);
}

void test_cuda_qk_rope_and_gqa_64k(CudaContext& ctx) {
    std::cout << "[4/7] Testing CUDA Fused Q/K Norm + Partial RoPE + GQA 64K Split-K...\n";
    std::mt19937_64 rng(404);
    int nq = 8, nkv = 2, hd = 64, rot_dim = 32, pos = 65535, max_seq = 65536;
    HostTensor hq = rand_f32({nq, hd}, rng, 0.3f);
    HostTensor hk = rand_f32({nkv, hd}, rng, 0.3f);
    HostTensor hv = rand_f32({nkv, hd}, rng, 0.3f);
    HostTensor hqn = rand_f32({hd}, rng, 0.5f);
    HostTensor hkn = rand_f32({hd}, rng, 0.5f);

    Tensor dq = ctx.upload(hq, false);
    Tensor dk = ctx.upload(hk, false);
    Tensor dv = ctx.upload(hv, false);
    Tensor dqn = ctx.upload(hqn, false);
    Tensor dkn = ctx.upload(hkn, false);
    Tensor dkc = ctx.scratch_arena().alloc_tensor({max_seq, nkv, hd}, DType::F32);
    Tensor dvc = ctx.scratch_arena().alloc_tensor({max_seq, nkv, hd}, DType::F32);
    FUSIONRT_CUDA_CHECK(cudaMemset(dkc.ptr(), 0, dkc.nbytes()));
    FUSIONRT_CUDA_CHECK(cudaMemset(dvc.ptr(), 0, dvc.nbytes()));

    // Fused Q/K Norm + Partial RoPE (rot_dim=32) + Append at pos=65535
    cuda_ops::fused_qk_norm_rope_kv_append_f32(
        dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
        dqn.ptr<float>(), dkn.ptr<float>(), dkc.ptr<float>(), dvc.ptr<float>(),
        nq, nkv, hd, rot_dim, nullptr, pos, max_seq, 1000000.0f, 1e-6f, true, ctx.stream());

    Tensor out_s1 = ctx.scratch_arena().alloc_tensor({nq, hd}, DType::F32);
    Tensor out_s16 = ctx.scratch_arena().alloc_tensor({nq, hd}, DType::F32);
    Tensor part_out = ctx.scratch_arena().alloc_tensor({nq, 16, hd}, DType::F32);
    Tensor part_ml = ctx.scratch_arena().alloc_tensor({nq, 16, 2}, DType::F32);
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    cuda_ops::gqa_splitk_decode_f32(dq.ptr<float>(), dkc.ptr<float>(), dvc.ptr<float>(),
                                    out_s1.ptr<float>(), part_out.ptr<float>(), part_ml.ptr<float>(),
                                    nq, nkv, hd, nullptr, 65536, max_seq, scale, 1, ctx.stream());
    cuda_ops::gqa_splitk_decode_f32(dq.ptr<float>(), dkc.ptr<float>(), dvc.ptr<float>(),
                                    out_s16.ptr<float>(), part_out.ptr<float>(), part_ml.ptr<float>(),
                                    nq, nkv, hd, nullptr, 65536, max_seq, scale, 16, ctx.stream());
    HostTensor h1 = ctx.download(out_s1);
    HostTensor h16 = ctx.download(out_s16);
    std::vector<double> ref(h1.data<float>(), h1.data<float>() + nq * hd);
    expect_close(std::vector<float>(h16.data<float>(), h16.data<float>() + nq * hd), ref, 1e-5, 1e-5, "CUDA GQA 64K Split-K=16 vs Split-K=1");
    {
        auto packed = ctx.scratch_arena().alloc_tensor({nq, hd}, DType::Q8_1);
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] {
            cuda_ops::gqa_splitk_decode_f32(dq.ptr<float>(), dkc.ptr<float>(), dvc.ptr<float>(), nullptr,
                part_out.ptr<float>(), part_ml.ptr<float>(), nq, nkv, hd, nullptr, max_seq, max_seq,
                scale, 1, ctx.stream(), true, DType::F32, packed.ptr<BlockQ8_1>());
        });
        graph.launch(ctx.stream());
        const auto actual = ctx.download(packed);
        std::vector<float> unpacked(nq * hd);
        for (int i = 0; i < nq * hd; ++i) {
            const auto& b = actual.data<BlockQ8_1>()[i / 32];
            unpacked[i] = b.d * reinterpret_cast<const int8_t*>(b.qs)[i % 32];
        }
        expect_close(unpacked, ref, 1e-6, 0.012, "CUDA GQA single split Q8_1 Graph output");
    }
    const auto old_kv_dtype = ctx.kv_dtype();
    const auto mark = ctx.weight_arena().mark();
    ctx.set_kv_dtype(DType::Q8_0);
    {
        CudaKvPool pool;
        CudaKvPool::Table pages;
        const auto cache = make_cuda_kv_view(ctx.weight_arena(), ctx.kv_dtype(), max_seq, nkv, hd);
        pool.ensure(ctx, std::span(&cache, 1), pages, pos, max_seq);
        ctx.upload_into(hq, dq);
        ctx.upload_into(hk, dk);
        cuda_ops::fused_qk_norm_rope_kv_append_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
            dqn.ptr<float>(), dkn.ptr<float>(), nullptr, nullptr, nq, nkv, hd, rot_dim, nullptr, pos, max_seq,
            1000000.0f, 1e-6f, true, ctx.stream(), nullptr, DType::Q8_0, cache);
        constexpr int splits = 128;
        auto parts = ctx.scratch_arena().alloc_tensor({nq, splits, hd}, DType::F32);
        auto ml = ctx.scratch_arena().alloc_tensor({nq, splits, 2}, DType::F32);
        cuda_ops::gqa_splitk_decode_f32(dq.ptr<float>(), nullptr, nullptr, out_s16.ptr<float>(),
            parts.ptr<float>(), ml.ptr<float>(), nq, nkv, hd, nullptr, max_seq, max_seq, scale,
            splits, ctx.stream(), true, DType::Q8_0, nullptr, nullptr, cache);
        const auto actual = ctx.download(out_s16);
        expect_close({actual.data<float>(), actual.data<float>() + nq * hd}, ref,
                     1e-7, 1e-2, "Paged Q8 attention with 128 splits at 64K");
    }
    ctx.set_kv_dtype(old_kv_dtype);
    ctx.weight_arena().reset(mark);
    ctx.scratch_arena().reset();
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
static void test_wave_d_fused_projection(CudaContext& ctx) {
    constexpr int N = 131, K = 256, max_rows = 16, block = 128;
    constexpr float eps = 1e-6f;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(224);
    const auto hx = rand_f32({max_rows, K}, rng);
    const auto hn = rand_f32({K}, rng, 1.0f);
    const auto x = ctx.upload(hx, false), norm = ctx.upload(hn, false);
    std::array<int8_t, K> signs;
    for (auto& s : signs) s = (rng() & 1) ? 1 : -1;
    auto* dev_signs = static_cast<int8_t*>(arena.alloc(signs.size()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_signs, signs.data(), signs.size(), cudaMemcpyHostToDevice, ctx.stream()));
    const auto rotated = arena.alloc_tensor({max_rows, K}, DType::F32);
    const auto q = arena.alloc_tensor({max_rows, K}, DType::Q8_1);
    const auto out = arena.alloc_tensor({max_rows, N}, DType::F32);
    HostTensor iq4({N, K}, DType::IQ4_NL);
    for (auto& byte : iq4.storage) byte = static_cast<uint8_t>(rng());
    for (int i = 0; i < N * K / 32; ++i) {
        const auto d = fp32_to_fp16(0.002f);
        std::memcpy(iq4.storage.data() + i * dtype_type_size(iq4.desc.dtype), &d, sizeof(d));
    }
    auto codec = ctx.upload(iq4, false);
    codec.hadamard_block = block;
    codec.hadamard_signs = dev_signs;
    const auto expected_out = arena.alloc_tensor({max_rows, N}, DType::F32);
    {
        const auto other = arena.alloc_tensor({max_rows, K}, DType::Q8_1);
        for (const bool normalize : {false, true}) {
            auto rotate = [&](const float* in, void* out, int rows) {
                if (normalize) {
                    cuda_ops::fused_rmsnorm_hadamard_q8_1(in, norm.ptr<float>(), dev_signs, out, rows, K, block,
                                                          eps, ctx.stream());
                } else {
                    cuda_ops::blockwise_hadamard_q8_1(in, dev_signs, out, rows, K, block, ctx.stream(), false, 32, 2);
                }
            };
            rotate(x.ptr<float>(), q.ptr(), max_rows);
            for (int row = 0; row < max_rows; ++row)
                rotate(x.ptr<float>() + row * K, other.ptr<BlockQ8_1>() + row * K / 32, 1);
            const auto a = ctx.download(q), b = ctx.download(other);
            if (!std::equal(a.bytes().begin(), a.bytes().end(), b.bytes().begin()))
                throw std::runtime_error(normalize ? "Signed FWHT with RMS changed Q8_1 bytes" :
                                                     "Signed FWHT with head permutation changed Q8_1 bytes");
        }
    }
    const auto scratch_mark = arena.mark();
    for (const int rows : {1, max_rows}) for (const bool with_norm : {false, true}) {
        const float* scale = with_norm ? norm.ptr<float>() : nullptr;
        if (with_norm) {
            cuda_ops::rmsnorm_f32(x.ptr<float>(), scale, rotated.ptr<float>(), rows, K, eps, ctx.stream());
            cuda_ops::blockwise_hadamard_f32(rotated.ptr<float>(), dev_signs, rotated.ptr<float>(),
                                              rows, K, block, ctx.stream());
        } else {
            cuda_ops::blockwise_hadamard_f32(x.ptr<float>(), dev_signs, rotated.ptr<float>(),
                                              rows, K, block, ctx.stream());
        }
        cuda_ops::quantize_x_q8_1(rotated.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), rows, K, 0, ctx.stream());
        if (rows == 1) {
            cuda_ops::codec_gemv_q8_1(q.ptr(), codec.ptr(), codec.dtype, expected_out.ptr<float>(), rows, N, K,
                                      ctx.stream(), nullptr);
        } else {
            cuda_ops::codec_mmq_q8_1(q.ptr(), codec.ptr(), codec.dtype, expected_out.ptr<float>(), rows, N, K, ctx.stream());
        }
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] {
            if (with_norm) {
                dispatch_rmsnorm_linear(ctx, x.ptr<float>(), norm, codec, out.ptr<float>(), rows, N, K, eps, true);
            } else {
                dispatch_linear(ctx, x.ptr<float>(), codec, out.ptr<float>(), rows, N, K, true);
            }
        });
        graph.launch(ctx.stream());
        const auto got = ctx.download(out), expected = ctx.download(expected_out);
        require_codec_close(codec.dtype, "FWHT fused Q8_1 Graph vs separate FP32 transform and quantize",
            {got.data<float>(), static_cast<size_t>(rows * N)}, {expected.data<float>(), static_cast<size_t>(rows * N)});
        if (arena.mark() != scratch_mark) throw std::runtime_error("FWHT projection leaked scratch");
    }

    HostTensor packed({N, K}, DType::Q4_K);
    for (auto& byte : packed.storage) byte = static_cast<uint8_t>(rng());
    for (int i = 0; i < N; ++i) {
        packed.data<BlockQ4_K>()[i].d = fp32_to_fp16(0.0002f);
        packed.data<BlockQ4_K>()[i].dmin = fp32_to_fp16(0.001f);
    }
    const auto w = ctx.upload(packed, false);
    const auto decoded = model_io::to_f32_host(packed);
    const int crossover = ctx.mmq_crossover_m();
    ctx.set_mmq_crossover_m(9);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), 8, K, 0, ctx.stream());
    const auto hq = ctx.download(q);
    const auto gemv_mark = arena.mark();
    double max_raw = 0, max_quantized = 0;
    for (int rows = 2; rows <= 8; ++rows) {
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] {
            dispatch_linear(ctx, x.ptr<float>(), w, out.ptr<float>(), rows, N, K, true);
        });
        graph.launch(ctx.stream());
        const auto actual = ctx.download(out);
        std::vector<float> ref(rows * N), raw(rows * N);
        for (int m = 0; m < rows; ++m) {
            std::array<float, K> rounded;
            for (int i = 0; i < K; ++i) {
                const auto& b = hq.data<BlockQ8_1>()[(m * K + i) / 32];
                rounded[i] = b.d * reinterpret_cast<const int8_t*>(b.qs)[i % 32];
            }
            for (int n = 0; n < N; ++n) {
                const auto* weights = decoded.data<float>() + n * K;
                ref[m * N + n] = static_cast<float>(codec_reference_dot(weights, rounded.data(), K));
                raw[m * N + n] = static_cast<float>(codec_reference_dot(weights, hx.data<float>() + m * K, K));
            }
        }
        const std::span<const float> got(actual.data<float>(), ref.size());
        require_codec_close(w.dtype, "batched Q8_1 GEMV Graph vs FP64 dot", got, ref);
        max_quantized = std::max(max_quantized, codec_rel_l2(got, ref));
        max_raw = std::max(max_raw, codec_rel_l2(got, raw));
    }
    ctx.set_mmq_crossover_m(crossover);
    if (!(max_raw < 0.012))
        throw std::runtime_error("Batched GEMV FP32 relative L2=" + std::to_string(max_raw));
    if (arena.mark() != gemv_mark) throw std::runtime_error("Batched GEMV projection leaked scratch");
    arena.reset(mark);
    std::cout << "  [PASS] Wave D FWHT/Q8_1 and batched GEMV Graph parity, relative L2 Q8_1=" << max_quantized
              << " FP32=" << max_raw << '\n';
}

static void test_wave_d_mla(CudaContext& ctx) {
    constexpr int rank = 32, heads = 5, rope = 2, width = rank + rope, rows = 2;
    constexpr int capacity = 3 * kKvPageTokens, start = 2 * kKvPageTokens - 1;
    constexpr float eps = 1e-6f, scale = 0.2f;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(418);
    const auto hx = rand_f32({capacity, width}, rng);
    auto hq = rand_f32({rows, heads, 1 + rope}, rng);
    const auto hk = rand_f32({heads, rank, 1}, rng);
    const auto hv = rand_f32({heads, 1, rank}, rng);
    auto latent_cache = model_io::make_zeros_f32({capacity, width});
    for (int t = 0; t < capacity; ++t) {
        const auto* x = hx.data<float>() + t * width;
        const double inv = 1.0 / std::sqrt(codec_reference_dot(x, x, rank) / rank + eps);
        for (int d = 0; d < rank; ++d) latent_cache.data<float>()[t * width + d] = static_cast<float>(inv * x[d]);
    }
    for (int j = 0; j < rows * heads; ++j) {
        hq.data<float>()[j * (1 + rope) + 1] = 0;
        hq.data<float>()[j * (1 + rope) + 2] = 0;
    }
    const auto q = ctx.upload(hq, false), norm = ctx.upload(make_ones_f32({rank}), false);
    const auto k = ctx.upload(hk, false), v = ctx.upload(hv, false);
    const auto freq = ctx.upload(make_ones_f32({rope / 2}), false);
    const auto kv = arena.alloc_tensor({rows, width}, DType::F32);
    const auto pos = arena.alloc_tensor({1}, DType::I32);
    const auto cache = make_cuda_kv_view(arena, DType::F32, capacity, 1, width, true);
    std::array<uint8_t*, capacity / kKvPageTokens> pages;
    for (size_t i = 0; i < pages.size(); ++i) {
        pages[i] = static_cast<uint8_t*>(arena.alloc(cache.page_bytes()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pages[i], latent_cache.storage.data() + i * cache.page_bytes(),
                                            cache.page_bytes(), cudaMemcpyHostToDevice, ctx.stream()));
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(cache.pages, pages.data(), sizeof(pages), cudaMemcpyHostToDevice, ctx.stream()));
    const auto absorbed = arena.alloc_tensor({rows, heads, width}, DType::F32);
    const auto latent = arena.alloc_tensor({rows, heads, rank}, DType::F32);
    const auto output = arena.alloc_tensor({rows, heads}, DType::F32);
    DenseGQAConfig cfg;
    cfg.num_attention_heads = heads;
    cfg.mla.latent_rank = rank;
    cfg.mla.rope_dims = rope;
    const int splits = mla_attention_splits(ctx.cost_hardware(), cfg, rows, start + rows);
    if (splits != 2 || mla_attention_splits(ctx.cost_hardware(), cfg, rows, start + rows + 1) != splits ||
        mla_attention_splits(ctx.cost_hardware(), cfg, rows, start) != 1 ||
        cuda_ops::mla_attention_splitk_workspace_bytes(rows, heads, rank, 1) != 0)
        throw std::runtime_error("Invalid MLA context bucket or workspace");
    auto* partial = static_cast<float*>(arena.alloc(cuda_ops::mla_attention_splitk_workspace_bytes(rows, heads, rank, splits)));
    auto run = [&](int position, const int* dev, int parts, float* scratch) {
        cuda_ops::mla_attention_splitk_f32(q.ptr<float>(), kv.ptr<float>(), norm.ptr<float>(), k, v, freq.ptr<float>(),
            absorbed.ptr<float>(), latent.ptr<float>(), output.ptr<float>(), cache,
            rows, heads, 1 + rope, position, dev, eps, scale, 1.f, parts, scratch, ctx.stream());
    };
    {
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] { run(start, pos.ptr<int>(), splits, partial); });
        for (const int position : {start, start + 1}) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(kv.ptr(), hx.data<float>() + position * width, kv.nbytes(),
                                                cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pos.ptr(), &position, sizeof(position),
                                                cudaMemcpyHostToDevice, ctx.stream()));
            run(position, nullptr, 1, nullptr);
            const auto single = ctx.download(output);
            graph.launch(ctx.stream());
            const auto actual = ctx.download(output);
            require_codec_close(DType::F32, "MLA split Graph vs single split", {actual.data<float>(), rows * heads},
                                {single.data<float>(), rows * heads});
            std::vector<double> expected(rows * heads);
            for (int m = 0; m < rows; ++m) for (int head = 0; head < heads; ++head) {
                double mass = 0, value = 0;
                for (int t = 0; t <= position + m; ++t) {
                    const auto* item = latent_cache.data<float>() + t * width;
                    const double score = scale * hq.data<float>()[(m * heads + head) * (1 + rope)] *
                        codec_reference_dot(hk.data<float>() + head * rank, item, rank);
                    const double p = std::exp(score);
                    mass += p;
                    value += p * codec_reference_dot(hv.data<float>() + head * rank, item, rank);
                }
                expected[m * heads + head] = value / mass;
            }
            expect_close({actual.data<float>(), actual.data<float>() + rows * heads}, expected,
                         1e-6, 1e-5, "Wave D MLA split Graph vs FP64");
        }
    }
    arena.reset(mark);
}

static void test_layered_decode_trace(CudaContext& ctx) {
    DecodeStepProf prof;
    OpTrace trace;
    auto* first = &prof.layer(0);
    if (&prof.layer(64) == &prof.layer(63) || &prof.layer(0) != first)
        throw std::runtime_error("Decode events must retain independent slots past layer 63");
    FUSIONRT_CUDA_CHECK(cudaEventCreate(&first->pre_a));
    FUSIONRT_CUDA_CHECK(cudaEventCreate(&first->pre_b));
    for (int step = 0; step < 2; ++step) {
        prof.begin_step_if_enabled(true);
        prof.gdn_layers = 1;
        first->has_pre = true;
        FUSIONRT_CUDA_CHECK(cudaEventRecord(first->pre_a, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(first->pre_a));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(first->pre_b, ctx.stream()));
        prof.finish_step(ctx.stream(), "test", &trace);
    }
    prof.begin_step_if_enabled();
    if (prof.active || prof.printed || trace.ops.size() != 1 || trace.ops.front().calls != 2 ||
        trace.ops.front().execution != "layered_decode_stage")
        throw std::runtime_error("Trace must aggregate each step without enabling console profiling");
}

static void test_gqa_dispatch_trace(CudaContext& ctx) {
    constexpr int hd = 96, nq = 2, nkv = 1, rows = 3, start = 7, max_seq = 16, window = 3;
    constexpr int q_dim = nq * hd, width = q_dim + 2 * hd;
    constexpr int64_t kv_bytes = 2 * hd * sizeof(float);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(772);
    auto input = ctx.upload(rand_f32({rows, width}, rng), false);
    auto output = arena.alloc_tensor({rows, q_dim}, DType::F32);
    auto query = ctx.upload(rand_f32({nq, hd}, rng), false);
    auto key = ctx.upload(rand_f32({max_seq, hd}, rng), false);
    auto value = ctx.upload(rand_f32({max_seq, hd}, rng), false);
    auto decode = arena.alloc_tensor({nq, hd}, DType::F32);
    auto prefill = arena.alloc_tensor({nq, hd}, DType::F32);
    cuda_ops::gqa_splitk_decode_f32(query.ptr<float>(), key.ptr(), value.ptr(), decode.ptr<float>(),
        nullptr, nullptr, nq, nkv, hd, nullptr, start + 1, max_seq, 0.25f, 1, ctx.stream(), true, DType::F32,
        nullptr, nullptr, {}, window);
    cuda_ops::gqa_prefill_causal_f32(query.ptr<float>(), key.ptr(), value.ptr(), prefill.ptr<float>(),
        1, nq, nkv, hd, start, max_seq, 0.25f, ctx.stream(), q_dim, DType::F32, {}, window);
    if (ctx.download(decode).storage != ctx.download(prefill).storage)
        throw std::runtime_error("Scalar CUDA decode and prefill softmax must be bit-exact");

    MiniGraph ir;
    ir.hidden_size = width;
    ir.input_value = ir.new_value(width);
    ir.output_value = ir.new_value(q_dim);
    ir.add_node({.op = OpKind::GQA_ATTN_BLOCK, .inputs = {ir.input_value, ir.input_value, ir.input_value},
        .out = ir.output_value, .output_cols = q_dim, .layer_index = 0,
        .attention = {nq, nkv, hd, 0, max_seq}, .input_offsets = {0, q_dim, q_dim + hd}, .tag = "gqa"});
    CudaIRWorkspace ws(ir);
    CudaOpTimer timer(1);
    std::vector<CudaDenseGQALayer> layers(1);
    layers[0].sliding_window = window;
    layers[0].cfg.num_attention_heads = nq;
    layers[0].cfg.num_key_value_heads = nkv;
    layers[0].cfg.head_dim = hd;
    std::vector<CudaKvView> kv{make_cuda_kv_view(arena, DType::F32, max_seq, nkv, hd)};
    CudaKvPool pool;
    CudaKvPool::Table pages;
    pool.ensure(ctx, kv, pages, 0, max_seq);
    // Initialize the prefix; the trace case deliberately supplies a different pos_host from start_pos.
    const CudaIRSegment segment{0, 1, ir.input_value, ir.output_value, &output};
    auto run = [&](int count, int pos, int begin, OpTrace* trace) {
        execute_ir_graph_cuda<true>(ir, ws, ctx, input, {}, output, count, pos, begin, nullptr, nullptr,
            layers, {}, kv, {}, {}, true, trace, trace ? &timer : nullptr, nullptr, true, false, &segment);
    };
    run(rows, 0, 0, nullptr);
    run(rows, 3, 3, nullptr);
    run(1, 6, 6, nullptr);
    OpTrace prefill_trace;
    run(rows, 1, start, &prefill_trace);
    const int64_t base = 2 * rows * (q_dim + hd) * sizeof(float);
    if (prefill_trace.ops.size() != 1 || prefill_trace.ops[0].flops != nq * rows * window * (4 * hd + 4) ||
        prefill_trace.ops[0].bytes != base + (window + 2 + rows) * kv_bytes ||
        prefill_trace.ops[0].working_set_bytes != base + (window + 2) * kv_bytes)
        throw std::runtime_error("CUDA GQA prefill trace must account for the dispatched window and start position");

    const TestTempDirectory trace_dir("gqa-trace");
    const auto path = trace_dir.dir / "trace.json";
    const auto utf8 = path.u8string();
    prefill_trace.write(std::string(utf8.begin(), utf8.end()), "fixture");
    std::ifstream trace_file(path);
    std::string json((std::istreambuf_iterator<char>(trace_file)), std::istreambuf_iterator<char>());
    const auto trace = JsonValue::parse(json);
    const auto& op = trace.as_object().at("ops").as_array().front().as_object();
    if (op.at("kind").as_string() != "GQA_ATTN_BLOCK" || op.at("backend").as_string() != "cuda" ||
        op.at("compute_class").as_string() != "fp32" || op.at("execution").as_string() != "cuda_gqa_prefill_causal")
        throw std::runtime_error("CUDA GQA trace must export the dispatched compute class and execution path");

    OpTrace decode_trace;
    run(1, start + rows, start + rows, &decode_trace);
    const int splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), window, nq, nkv, hd,
                                                           DType::F32, kMaxDecodeSplits);
    const int64_t partial = splits > 1 ? nq * splits * (hd + 2) * sizeof(float) : 0;
    const int64_t decode_base = 2 * (q_dim + hd) * sizeof(float);
    const int64_t merge = splits > 1 ? nq * (2 * splits + hd * std::min(window, splits)) * sizeof(float) : 0;
    const int64_t queries = int64_t{splits - 1} * nq * hd * sizeof(float);
    if (decode_trace.ops.size() != 1 ||
        decode_trace.ops[0].bytes != decode_base + (window + 1) * kv_bytes + partial + merge + queries ||
        decode_trace.ops[0].working_set_bytes != decode_base + window * kv_bytes + partial)
        throw std::runtime_error("CUDA GQA trace must count split writes and merge reads with a distinct footprint");
    arena.reset(mark);
}

void test_dense_upload(CudaContext& ctx);

static void test_nvfp4_mxfp4_narrow_verify_tc(CudaContext& ctx) {
    auto make_fp4_weight = [](DType dtype, int N, int K, uint64_t seed) {
        std::mt19937_64 rng(seed);
        HostTensor ht({N, K}, dtype);
        const size_t blk_elems = dtype_block_size(dtype);
        const size_t blk_bytes = dtype_type_size(dtype);
        const size_t n_blocks = static_cast<size_t>(N) * (static_cast<size_t>(K) / blk_elems);
        uint8_t* p = ht.storage.data();
        for (size_t b = 0; b < n_blocks; ++b) {
            uint8_t* blk = p + b * blk_bytes;
            if (dtype == DType::MXFP4) {
                blk[0] = static_cast<uint8_t>(122 + (rng() % 9));  // UE8M0 in [2^-5, 2^+3]
                for (size_t j = 1; j < 17; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xffu);
            } else {
                for (size_t s = 0; s < 4; ++s) {
                    // Valid positive non-NaN E4M3 scales in [0x24..0x40] (~0.1875..2.0)
                    blk[s] = static_cast<uint8_t>(0x24u + (rng() % 29u));
                }
                for (size_t j = 4; j < 36; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xffu);
                if (dtype == DType::NVFP4_SCALED) {
                    const float g = ((b & 3u) == 0 ? -1.0f : 1.0f) * (0.25f + 0.125f * static_cast<float>(b % 7u));
                    std::memcpy(blk + 36, &g, sizeof(float));
                }
            }
        }
        return ht;
    };

    auto check_parity = [](const float* got, const float* ref, size_t count, const std::string& label,
                           double max_rel_l2 = 0.015, double min_cos = 0.9998) {
        double err_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double g = got[i], r = ref[i];
            if (!std::isfinite(g)) throw std::runtime_error(label + ": non-finite output at " + std::to_string(i));
            const double d = g - r;
            err_sq += d * d;
            ref_sq += r * r;
            got_sq += g * g;
            dot += g * r;
        }
        const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
        const double cos_sim = dot / std::sqrt(std::max(got_sq * ref_sq, 1e-30));
        if (!(rel_l2 < max_rel_l2) || !(cos_sim > min_cos)) {
            throw std::runtime_error(label + " failed parity: rel_l2=" + std::to_string(rel_l2) +
                                     " cos=" + std::to_string(cos_sim));
        }
        return std::pair{rel_l2, cos_sim};
    };

    auto& arena = ctx.scratch_arena();
    std::mt19937_64 rng(20261218);
    double worst_rel_l2 = 0.0;
    double worst_cos = 1.0;

    // A streamed weight boundary splits residual add from the normalized projection.
    if (cuda_ops::nvfp4_native_supported()) {
        std::mt19937_64 prefill_rng(20261221);
        constexpr int M = 128, K = 2048, N = 256;
        for (const auto dt : {DType::NVFP4, DType::NVFP4_SCALED}) {
            auto rewind = arena.scoped_rewind();
            const auto w = ctx.upload(make_fp4_weight(dt, N, K, 1701), false);
            const auto norm = ctx.upload(rand_f32({K}, prefill_rng, 0.7f), false);
            const auto a = ctx.upload(rand_f32({M, K}, prefill_rng, 0.6f), false);
            const auto b = ctx.upload(rand_f32({M, K}, prefill_rng, 0.4f), false);
            auto sum = arena.alloc_tensor({M, K}, DType::F32);
            auto split = arena.alloc_tensor({M, N}, DType::F32);
            auto fused = arena.alloc_tensor({M, N}, DType::F32);
            cuda_ops::add_residual_f32(a.ptr<float>(), b.ptr<float>(), sum.ptr<float>(), M * K, ctx.stream());
            dispatch_rmsnorm_linear(ctx, sum.ptr<float>(), norm, w, split.ptr<float>(), M, N, K, 1e-6f, true);
            dispatch_add_rmsnorm_linear(ctx, a.ptr<float>(), b.ptr<float>(), norm, w, sum.ptr<float>(),
                                        fused.ptr<float>(), M, N, K, 1e-6f, true);
            if (ctx.download(split).storage != ctx.download(fused).storage)
                throw std::runtime_error("NVFP4 prefill changed across a streamed weight boundary");
        }
    }

    // 1. NVFP4 & NVFP4_SCALED across real Qwen4 dimensions + non-16-aligned tail N, M = 2, 4, 6, 8.
    const std::array<std::pair<int, int>, 5> nv_shapes{{
        {1024, 2048}, {2048, 2048}, {4096, 2048}, {2048, 4096}, {1027, 2048},
    }};
    for (const DType dt : {DType::NVFP4, DType::NVFP4_SCALED}) {
        for (const auto& [N, K] : nv_shapes) {
            const HostTensor hw = make_fp4_weight(dt, N, K, 1000u + static_cast<uint64_t>(dt) * 100 + N + K);
            const Tensor dw = ctx.upload(hw, false);
            const Tensor dw_f32 = ctx.upload(model_io::to_f32_host(hw), false);
            const HostTensor hnw = rand_f32({K}, rng, 0.7f);
            const Tensor dnw = ctx.upload(hnw, false);

            for (const int M : {2, 4, 6, 8}) {
                auto rewind = arena.scoped_rewind();
                const HostTensor hx = rand_f32({M, K}, rng, 0.6f);
                const Tensor dx = ctx.upload(hx, false);
                Tensor dy_got = arena.alloc_tensor({M, N}, DType::F32);
                Tensor dy_ref = arena.alloc_tensor({M, N}, DType::F32);

                CudaLinearObservation obs{};
                dispatch_linear(ctx, dx.ptr<float>(), dw, dy_got.ptr<float>(), M, N, K, true, true, &obs);
                if (cuda_ops::nvfp4_native_supported() &&
                    (obs.execution != CudaLinearExecution::Mxfp4Tensor || !obs.batched)) {
                    throw std::runtime_error(std::string(dtype_name(dt)) + " M=" + std::to_string(M) +
                                             " did not select SM120 FP4 Tensor Core verify path");
                }
                cuda_ops::linear_f32(dx.ptr<float>(), dw_f32.ptr<float>(), dy_ref.ptr<float>(), M, N, K, ctx.stream());
                const auto got = ctx.download(dy_got);
                const auto ref = ctx.download(dy_ref);
                const auto [rl2, cs] = check_parity(
                    got.data<float>(), ref.data<float>(), static_cast<size_t>(M) * N,
                    std::string(dtype_name(dt)) + " linear M=" + std::to_string(M) +
                        " N=" + std::to_string(N) + " K=" + std::to_string(K));
                worst_rel_l2 = std::max(worst_rel_l2, rl2);
                worst_cos = std::min(worst_cos, cs);

                // Verify fused RMSNorm + in-place residual add + CUDA Graph determinism on representative shape.
                if (N == 1027 && K == 2048) {
                    const HostTensor hres = rand_f32({M, K}, rng, 0.4f);
                    Tensor dx_mut = ctx.upload(hx, false);
                    const Tensor dres = ctx.upload(hres, false);
                    Tensor dx_ref_res = arena.alloc_tensor({M, K}, DType::F32);
                    Tensor dx_ref_norm = arena.alloc_tensor({M, K}, DType::F32);
                    cuda_ops::add_rmsnorm_f32(dx.ptr<float>(), dres.ptr<float>(), dnw.ptr<float>(),
                                              dx_ref_res.ptr<float>(), dx_ref_norm.ptr<float>(),
                                              M, K, 1e-6f, ctx.stream());
                    cuda_ops::linear_f32(dx_ref_norm.ptr<float>(), dw_f32.ptr<float>(),
                                         dy_ref.ptr<float>(), M, N, K, ctx.stream());

                    CudaLinearObservation obs_ar{};
                    // In-place residual output (res_out == a) tests L1 write-read coherence.
                    dispatch_add_rmsnorm_linear(ctx, dx_mut.ptr<float>(), dres.ptr<float>(), dnw, dw,
                                                dx_mut.ptr<float>(), dy_got.ptr<float>(), M, N, K, 1e-6f,
                                                true, true, &obs_ar);
                    if (cuda_ops::nvfp4_native_supported() &&
                        obs_ar.execution != CudaLinearExecution::Mxfp4Tensor) {
                        throw std::runtime_error("Fused add+rmsnorm NVFP4 verify did not use SM120 FP4 TC");
                    }
                    const auto res_got = ctx.download(dx_mut);
                    const auto res_ref = ctx.download(dx_ref_res);
                    check_parity(res_got.data<float>(), res_ref.data<float>(), static_cast<size_t>(M) * K,
                                 std::string(dtype_name(dt)) + " in-place residual out", 1e-5, 0.999999);
                    const auto ar_got = ctx.download(dy_got);
                    const auto ar_ref = ctx.download(dy_ref);
                    check_parity(ar_got.data<float>(), ar_ref.data<float>(), static_cast<size_t>(M) * N,
                                 std::string(dtype_name(dt)) + " add+rmsnorm M=" + std::to_string(M));

                    // CUDA graph capture/replay must be bitwise identical to eager execution.
                    Tensor dy_graph = arena.alloc_tensor({M, N}, DType::F32);
                    CudaGraphExec graph;
                    graph.capture(ctx.stream(), [&] {
                        dispatch_linear(ctx, dx.ptr<float>(), dw, dy_graph.ptr<float>(), M, N, K, true, true);
                    });
                    graph.launch(ctx.stream());
                    if (ctx.download(dy_graph).storage != got.storage) {
                        throw std::runtime_error(std::string(dtype_name(dt)) + " SM120 verify graph replay mismatch");
                    }
                }
            }
        }
    }

    // 2. Shared-input NVFP4/NVFP4_SCALED dispatch_shared_q8_1_linears parity (Q/K/V-style).
    {
        constexpr int M = 6, K = 2048, N0 = 2048, N1 = 1024;
        auto rewind = arena.scoped_rewind();
        const Tensor dw0 = ctx.upload(make_fp4_weight(DType::NVFP4, N0, K, 7701), false);
        const Tensor dw1 = ctx.upload(make_fp4_weight(DType::NVFP4_SCALED, N1, K, 7702), false);
        const Tensor dx = ctx.upload(rand_f32({M, K}, rng, 0.5f), false);
        Tensor y0_sh = arena.alloc_tensor({M, N0}, DType::F32);
        Tensor y1_sh = arena.alloc_tensor({M, N1}, DType::F32);
        Tensor y0_ind = arena.alloc_tensor({M, N0}, DType::F32);
        Tensor y1_ind = arena.alloc_tensor({M, N1}, DType::F32);
        const std::array<SharedLinearTarget, 2> targets{{
            {&dw0, y0_sh.ptr<float>()}, {&dw1, y1_sh.ptr<float>()},
        }};
        if (!dispatch_shared_q8_1_linears(ctx, dx.ptr<float>(), M, K, targets, true, true)) {
            throw std::runtime_error("Shared NVFP4 verify dispatch declined");
        }
        dispatch_linear(ctx, dx.ptr<float>(), dw0, y0_ind.ptr<float>(), M, N0, K, true, true);
        dispatch_linear(ctx, dx.ptr<float>(), dw1, y1_ind.ptr<float>(), M, N1, K, true, true);
        if (ctx.download(y0_sh).storage != ctx.download(y0_ind).storage ||
            ctx.download(y1_sh).storage != ctx.download(y1_ind).storage) {
            throw std::runtime_error("Shared NVFP4 verify output differs from individual dispatch");
        }
    }

    // 3. MXFP4 SM120 narrow-batch Tensor Core verify (raw + prepacked + odd-K32 tail, M = 2, 4, 6, 8).
    if (cuda_ops::mxfp4_native_supported()) {
        const std::array<std::pair<int, int>, 5> mx_shapes{{
            {1024, 2048}, {2048, 2048}, {4096, 2048}, {2048, 4096}, {1027, 2016},
        }};
        for (const auto& [N, K] : mx_shapes) {
            const HostTensor hw = make_fp4_weight(DType::MXFP4, N, K, 9000u + N + K);
            const Tensor dw = ctx.upload(hw, false);
            const Tensor dw_f32 = ctx.upload(model_io::to_f32_host(hw), false);
            auto rewind_w = arena.scoped_rewind();
            void* prepacked = arena.alloc(cuda_ops::mxfp4_native_weight_bytes(N, K));
            cuda_ops::pack_mxfp4_native_weights(dw.ptr(), prepacked, N, K, ctx.stream());

            for (const int M : {2, 4, 6, 8}) {
                auto rewind = arena.scoped_rewind();
                const HostTensor hx = rand_f32({M, K}, rng, 0.6f);
                const Tensor dx = ctx.upload(hx, false);
                Tensor dy_raw = arena.alloc_tensor({M, N}, DType::F32);
                Tensor dy_pre = arena.alloc_tensor({M, N}, DType::F32);
                Tensor dy_ref = arena.alloc_tensor({M, N}, DType::F32);

                if (!cuda_ops::try_mxfp4_verify_tc_f32(dx.ptr<float>(), nullptr, nullptr, nullptr,
                                                       dw.ptr(), nullptr, dy_raw.ptr<float>(),
                                                       M, N, K, 0.0f, arena, ctx.stream())) {
                    throw std::runtime_error("SM120 MXFP4 raw verify TC declined");
                }
                if (!cuda_ops::try_mxfp4_verify_tc_f32(dx.ptr<float>(), nullptr, nullptr, nullptr,
                                                       nullptr, prepacked, dy_pre.ptr<float>(),
                                                       M, N, K, 0.0f, arena, ctx.stream())) {
                    throw std::runtime_error("SM120 MXFP4 prepacked verify TC declined");
                }
                cuda_ops::linear_f32(dx.ptr<float>(), dw_f32.ptr<float>(), dy_ref.ptr<float>(), M, N, K, ctx.stream());
                const auto raw_host = ctx.download(dy_raw);
                const auto pre_host = ctx.download(dy_pre);
                const auto ref_host = ctx.download(dy_ref);
                if (raw_host.storage != pre_host.storage) {
                    throw std::runtime_error("SM120 MXFP4 raw vs prepacked verify TC outputs differ");
                }
                const auto [rl2, cs] = check_parity(
                    raw_host.data<float>(), ref_host.data<float>(), static_cast<size_t>(M) * N,
                    "MXFP4 TC verify M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
                worst_rel_l2 = std::max(worst_rel_l2, rl2);
                worst_cos = std::min(worst_cos, cs);

                // Verify dispatch_linear routes MXFP4 M=6,8 (>= 1 MiB) onto SM120 FP4 TC.
                if (M >= 6 && N == 2048 && K == 2048 && cuda_ops::mxfp4_native_enabled()) {
                    CudaLinearObservation obs{};
                    Tensor dy_disp = arena.alloc_tensor({M, N}, DType::F32);
                    dispatch_linear(ctx, dx.ptr<float>(), dw, dy_disp.ptr<float>(), M, N, K, true, true, &obs);
                    if (obs.execution != CudaLinearExecution::Mxfp4Tensor || !obs.batched ||
                        ctx.download(dy_disp).storage != raw_host.storage) {
                        throw std::runtime_error("MXFP4 dispatch_linear M>=5 did not match SM120 FP4 TC");
                    }
                }
            }
        }
    }
    std::cout << "  [PASS] SM120 NVFP4/NVFP4_SCALED/MXFP4 narrow-batch verify TC (M=2,4,6,8): "
              << "worst_rel_l2=" << worst_rel_l2 << " min_cos=" << worst_cos << "\n";
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
static void test_mtp_conditional_while_graph(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto stream = ctx.stream();
    constexpr int vocab = 64, seed_cols = 32, max_chain = 6, k = 8;

    auto ctrl_dev = arena.alloc_tensor({static_cast<int64_t>((sizeof(cuda_ops::MtpChainControl) + 3) / 4)}, DType::I32);
    auto dev_args = arena.alloc_tensor({3}, DType::I32);
    auto mtp_seed = arena.alloc_tensor({seed_cols}, DType::F32);
    auto draft_seed = arena.alloc_tensor({seed_cols}, DType::F32);
    auto draft_hidden = arena.alloc_tensor({seed_cols}, DType::F32);
    auto logits = arena.alloc_tensor({vocab}, DType::F32);
    auto prob = arena.alloc_tensor({1}, DType::F32);
    auto mass = arena.alloc_tensor({cuda_ops::kArgmaxParts}, DType::F32);
    auto chain_toks = arena.alloc_tensor({max_chain}, DType::I32);
    auto chain_confs = arena.alloc_tensor({max_chain}, DType::F32);

    auto h_seed = HostTensor::create({seed_cols}, DType::F32);
    auto h_hid = HostTensor::create({seed_cols}, DType::F32);
    for (int i = 0; i < seed_cols; ++i) {
        h_seed.data<float>()[i] = 1.0f + static_cast<float>(i);
        h_hid.data<float>()[i] = 2.0f + static_cast<float>(i);
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(mtp_seed.ptr(), h_seed.bytes().data(), h_seed.bytes().size(), cudaMemcpyHostToDevice, stream));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft_hidden.ptr(), h_hid.bytes().data(), h_hid.bytes().size(), cudaMemcpyHostToDevice, stream));

    auto* ctrl_ptr = reinterpret_cast<cuda_ops::MtpChainControl*>(ctrl_dev.ptr());
    CudaGraphExec while_graph;
    while_graph.capture_while(
        stream,
        [&](cudaGraphConditionalHandle handle) {
            cuda_ops::mtp_chain_while_init(handle, ctrl_ptr, dev_args.ptr<int32_t>(),
                                           mtp_seed.ptr<float>(), draft_seed.ptr<float>(), seed_cols, stream);
        },
        [&](cudaGraphConditionalHandle handle) {
            cuda_ops::argmax_f32(logits.ptr<float>(), vocab, dev_args.ptr<int32_t>(), stream);
            cuda_ops::argmax_probability_f32(logits.ptr<float>(), vocab, dev_args.ptr<int32_t>(),
                                             prob.ptr<float>(), mass.ptr<float>(), stream);
            cuda_ops::mtp_chain_while_advance_greedy(
                handle, ctrl_ptr, dev_args.ptr<int32_t>(), prob.ptr<float>(),
                draft_hidden.ptr<float>(), draft_seed.ptr<float>(), seed_cols,
                chain_toks.ptr<int32_t>(), chain_confs.ptr<float>(), stream);
        });

    auto run_case = [&](float peak_logit, int limit, float p_min, int expected_exec) {
        auto h_logits = HostTensor::create({vocab}, DType::F32);
        std::fill_n(h_logits.data<float>(), vocab, 0.0f);
        h_logits.data<float>()[7] = peak_logit;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.ptr(), h_logits.bytes().data(), h_logits.bytes().size(), cudaMemcpyHostToDevice, stream));

        cuda_ops::MtpChainControl ctrl{};
        ctrl.anchor = 11;
        ctrl.start_pos = 100;
        ctrl.limit = limit;
        ctrl.spec_p_min = p_min;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ctrl_ptr, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, stream));
        while_graph.launch(stream);
        cuda_ops::MtpChainControl out_ctrl{};
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&out_ctrl, ctrl_ptr, sizeof(out_ctrl), cudaMemcpyDeviceToHost, stream));
        ctx.synchronize();
        if (out_ctrl.executed != expected_exec) {
            throw std::runtime_error("MTP conditional WHILE graph executed=" + std::to_string(out_ctrl.executed) +
                                     " expected=" + std::to_string(expected_exec));
        }
        const auto got_toks = ctx.download(chain_toks);
        for (int i = 0; i < expected_exec; ++i) {
            if (got_toks.data<int32_t>()[i] != 7)
                throw std::runtime_error("MTP conditional WHILE graph token mismatch");
        }
    };

    run_case(10.0f, 5, 0.50f, 5);
    run_case(0.5f, 5, 0.50f, 1);
    run_case(0.5f, 3, 0.0f, 3);

    auto step_vals = arena.alloc_tensor({k}, DType::F32);
    auto step_ids = arena.alloc_tensor({k}, DType::I32);
    auto chain_probs = arena.alloc_tensor({max_chain, k}, DType::F32);
    auto chain_vals = arena.alloc_tensor({max_chain, k}, DType::F32);
    auto chain_ids = arena.alloc_tensor({max_chain, k}, DType::I32);
    auto ref_probs = arena.alloc_tensor({k}, DType::F32);
    auto ref_tok = arena.alloc_tensor({1}, DType::I32);
    auto ref_conf = arena.alloc_tensor({1}, DType::F32);

    auto hv = HostTensor::create({k}, DType::F32);
    auto hi = HostTensor::create({k}, DType::I32);
    for (int j = 0; j < k; ++j) {
        hv.data<float>()[j] = 3.0f - 0.35f * static_cast<float>(j);
        hi.data<int32_t>()[j] = 100 + j * 3;
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(step_vals.ptr(), hv.bytes().data(), hv.bytes().size(), cudaMemcpyHostToDevice, stream));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(step_ids.ptr(), hi.bytes().data(), hi.bytes().size(), cudaMemcpyHostToDevice, stream));

    const uint64_t seed0 = 0x123456789abcdef0ull;
    cuda_ops::sample_from_topk_f32(step_vals.ptr<float>(), step_ids.ptr<int32_t>(), k,
                                   0.8f, 0.95f, 0.02f, seed0,
                                   ref_probs.ptr<float>(), ref_tok.ptr<int32_t>(), nullptr, ref_conf.ptr<float>(), stream);

    CudaGraphExec stoch_graph;
    stoch_graph.capture_while(
        stream,
        [&](cudaGraphConditionalHandle handle) {
            cuda_ops::mtp_chain_while_init(handle, ctrl_ptr, dev_args.ptr<int32_t>(),
                                           mtp_seed.ptr<float>(), draft_seed.ptr<float>(), seed_cols, stream);
        },
        [&](cudaGraphConditionalHandle handle) {
            cuda_ops::mtp_chain_while_sample_and_advance_stoch(
                handle, ctrl_ptr, dev_args.ptr<int32_t>(),
                step_vals.ptr<float>(), step_ids.ptr<int32_t>(), k,
                draft_hidden.ptr<float>(), draft_seed.ptr<float>(), seed_cols,
                chain_probs.ptr<float>(), chain_vals.ptr<float>(), chain_ids.ptr<int32_t>(),
                chain_toks.ptr<int32_t>(), chain_confs.ptr<float>(), stream);
        });
    cuda_ops::MtpChainControl sctrl{};
    sctrl.anchor = 11;
    sctrl.start_pos = 10;
    sctrl.limit = 4;
    sctrl.spec_p_min = 0.99f;
    sctrl.eff_temp = 0.8f;
    sctrl.top_p = 0.95f;
    sctrl.min_p = 0.02f;
    sctrl.seeds[0] = seed0;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ctrl_ptr, &sctrl, sizeof(sctrl), cudaMemcpyHostToDevice, stream));
    stoch_graph.launch(stream);
    cuda_ops::MtpChainControl sout{};
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&sout, ctrl_ptr, sizeof(sout), cudaMemcpyDeviceToHost, stream));
    ctx.synchronize();
    if (sout.executed != 1) throw std::runtime_error("Stochastic MTP WHILE graph failed early exit");
    const auto got_st_tok = ctx.download(chain_toks).data<int32_t>()[0];
    const auto exp_st_tok = ctx.download(ref_tok).data<int32_t>()[0];
    const auto got_st_conf = ctx.download(chain_confs).data<float>()[0];
    const auto exp_st_conf = ctx.download(ref_conf).data<float>()[0];
    if (got_st_tok != exp_st_tok || got_st_conf != exp_st_conf)
        throw std::runtime_error("Stochastic MTP WHILE graph mismatch vs sample_from_topk_f32");
    const auto got_pr = ctx.download(chain_probs);
    const auto exp_pr = ctx.download(ref_probs);
    for (int j = 0; j < k; ++j) {
        if (got_pr.data<float>()[j] != exp_pr.data<float>()[j])
            throw std::runtime_error("Stochastic MTP WHILE graph probability mismatch");
    }

    arena.reset(mark);
    std::cout << "  [PASS] CUDA 12.4+ Conditional WHILE Graph MTP early exit & stochastic parity\n";
}
#endif

void test_review_cuda_kernels(CudaContext& ctx) {
    test_nvfp4_mxfp4_narrow_verify_tc(ctx);
    test_dense_upload(ctx);
    test_wave_d_fused_projection(ctx);
    test_wave_d_mla(ctx);
    test_layered_decode_trace(ctx);
    test_gqa_dispatch_trace(ctx);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    test_mtp_conditional_while_graph(ctx);
#endif
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    auto buffer = arena.alloc_tensor({4}, DType::F32);
    auto captured_grid = [&](auto launch) {
        FUSIONRT_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
        launch(buffer.ptr<float>());
        cudaGraph_t raw = nullptr;
        FUSIONRT_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &raw));
        std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> graph(raw, cudaGraphDestroy);
        cudaGraphNode_t node = nullptr;
        size_t count = 1;
        FUSIONRT_CUDA_CHECK(cudaGraphGetNodes(graph.get(), &node, &count));
        if (count != 1) throw std::runtime_error("Expected a single captured CUDA kernel");
        cudaKernelNodeParams params{};
        FUSIONRT_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
        return params.gridDim;
    };
    // Inspect the actual launch without allocating gigabytes of attention inputs.
    const auto gqa = captured_grid([&](float* p) {
        cuda_ops::gqa_prefill_causal_f32(p, p, p, p, 32768, 32, 2, 512, 0, 32768, 1.0f, ctx.stream());
    });
    if (gqa.x != 65536 || gqa.y != 2) throw std::runtime_error("HD512 prefill grid must fit CUDA's Y dimension");
    const auto online = make_cuda_kv_view(arena, DType::F16, 131072, 1, 512);
    auto* ptr = buffer.ptr<float>();
    cuda_ops::gqa_prefill_online_f32(nullptr, 0, {}, nullptr, 0, 0, 0, 0, 0, 1.f, ctx.stream());
    const auto reject_online = [&](int rows, float* out) {
        try {
            cuda_ops::gqa_prefill_online_f32(ptr, 16 * 512, online, out, rows, 16, 1, 512, 0, 1.f, ctx.stream());
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Online HD512 accepted invalid output alignment or grid Y");
    };
    reject_online(131072, ptr);
    reject_online(2, ptr + 1);
    const auto ple = captured_grid([&](float* p) {
        cuda_ops::gemma_ple_gate_f32(p, p, p, 65536, 32769, 32769, 0, ctx.stream());
    });
    if (ple.x != 65535) throw std::runtime_error("Large Gemma PLE launch must use a bounded grid");

    bool invalid_router = false;
    try {
        cuda_ops::moe_topk_router_f32(nullptr, nullptr, nullptr, 8, 5, true, ctx.stream(), nullptr, true, 1.0f, 2, 1);
    } catch (const std::invalid_argument&) {
        invalid_router = true;
    }
    if (!invalid_router) throw std::runtime_error("Grouped router accepted more experts than the selected groups contain");

    auto upload = [&](std::initializer_list<float> values, std::vector<int64_t> dims) {
        auto host = HostTensor::create(dims, DType::F32);
        std::copy(values.begin(), values.end(), host.data<float>());
        return ctx.upload(host, false);
    };
    const auto gate = upload({1, 2}, {2}), up = upload({2, 3}, {2});
    cuda_ops::swiglu_f32(gate.ptr<float>(), up.ptr<float>(), up.ptr<float>(), 2, ctx.stream());
    cuda_ops::add_residual_f32(gate.ptr<float>(), up.ptr<float>(), up.ptr<float>(), 2, ctx.stream());
    const auto updated = ctx.download(up);
    expect_close({updated.data<float>(), updated.data<float>() + 2},
                 {1 + 2 / (1 + std::exp(-1.0)), 2 + 6 / (1 + std::exp(-2.0))},
                 1e-6, 1e-6, "Aliased up/output and residual/output");

    const auto q = upload({-1e20f, 0, 0}, {1,3});
    const auto kv = upload({1, 0, 0}, {1,3});
    const auto norm = upload({1e20f}, {1});
    const auto k_b = upload({1}, {1,1,1}), v_b = upload({1}, {1,1,1});
    const auto frequency = upload({1}, {1});
    const auto cache = make_cuda_kv_view(arena, DType::F32, 1, 1, 3, true);
    auto* page = static_cast<uint8_t*>(arena.alloc(cache.page_bytes()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(cache.pages, &page, sizeof(page), cudaMemcpyHostToDevice, ctx.stream()));
    auto absorbed = arena.alloc_tensor({3}, DType::F32), latent = arena.alloc_tensor({1}, DType::F32);
    cuda_ops::mla_attention_f32(q.ptr<float>(), kv.ptr<float>(), norm.ptr<float>(), k_b, v_b, frequency.ptr<float>(),
        absorbed.ptr<float>(), latent.ptr<float>(), buffer.ptr<float>(), cache, 1, 1, 3, 0, nullptr, 1e-6f, 1.0f, 1.0f, ctx.stream());
    if (ctx.download(buffer).data<float>()[0] != 0.0f) throw std::runtime_error("All -Inf MLA scores must produce zero");
    arena.reset(mark);
    std::cout << "  [PASS] HD512 grid.x=65536, 64-bit PLE, MoE launch validation and all-masked MLA zero output\n";
}
#endif

}  // namespace fusionrt::test
