#pragma once

#include "test_support.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/models/cuda_placement.h"
#endif

#include <cstring>

namespace fusionrt::test {

// Host-side round-to-nearest-even F32 -> BF16, matching __float2bfloat16_rn.
inline uint16_t bf16_rne_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void test_host_cache_budget() {
    std::cout << "Testing adaptive host cache budget...\n";
    const auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    constexpr size_t gib = size_t{1} << 30;

#if defined(_WIN32) || defined(__linux__)
    const size_t total = query_host_total_memory_bytes();
    const size_t avail = query_host_available_memory_bytes();
    check(total > 0, "Host total memory probe returned zero");
    check(avail > 0 && avail <= total, "Host available memory probe out of range");
#endif

    // No free memory: every budget collapses to zero without underflow.
    auto b = select_host_cache_budget(0, 16 * gib, 0);
    check(b.kv_bytes == 0 && b.checkpoint_bytes == 0 && b.pinned_bytes == 0, "Zero availability budget");
    // CPU weights larger than availability are clamped, not wrapped.
    b = select_host_cache_budget(4 * gib, 16 * gib, 100 * gib);
    check(b.kv_bytes == 0 && b.checkpoint_bytes == 0 && b.pinned_bytes == 0, "Clamped CPU weight budget");
    // 4 GiB cushion floor on a 16 GiB machine: (8-4)/2 = 2 GiB cache, 75/25 split.
    b = select_host_cache_budget(8 * gib, 16 * gib, 0);
    check(b.kv_bytes == 3 * gib / 2 && b.checkpoint_bytes == gib / 2, "Cushion floor 75/25 split");
    check(b.pinned_bytes == 2 * gib, "Pinned ceiling equals cache when availability allows");
    // Pinned allocations never exceed 25% of available memory.
    b = select_host_cache_budget(16 * gib, 16 * gib, 0);
    check(b.kv_bytes + b.checkpoint_bytes == 6 * gib, "16 GiB availability cache volume");
    check(b.pinned_bytes == 4 * gib && b.pinned_bytes < b.kv_bytes + b.checkpoint_bytes,
          "Pinned ceiling clamps to avail/4 with pageable overflow");
    // 15% cushion dominates on large RAM; 12 GiB cache cap binds.
    b = select_host_cache_budget(200 * gib, 200 * gib, 0);
    check(b.kv_bytes == 9 * gib && b.checkpoint_bytes == 3 * gib, "12 GiB cache cap 75/25 split");
    check(b.pinned_bytes == 12 * gib, "Pinned ceiling at cache cap");
    // CPU-resident weights are subtracted before the cushion.
    b = select_host_cache_budget(64 * gib, 200 * gib, 40 * gib);
    check(b.kv_bytes == 0 && b.checkpoint_bytes == 0, "Weights plus cushion exhaust availability");
    b = select_host_cache_budget(64 * gib, 200 * gib, 8 * gib);
    check(b.kv_bytes + b.checkpoint_bytes == 12 * gib, "Cache cap after weight subtraction");

#ifdef FUSIONRT_ENABLE_CUDA
    // The placement JSON (serve --preflight and /health placement) must carry
    // both host budgets verbatim.
    {
        CudaPlacementReport report;
        report.host_kv_budget_bytes = 3 * gib / 2;
        report.host_checkpoint_budget_bytes = gib / 2;
        const auto json = cuda_placement_json(report);
        check(json.at("host_kv_budget_bytes").as_int() == static_cast<int64_t>(3 * gib / 2),
              "Placement JSON host KV budget");
        check(json.at("host_checkpoint_budget_bytes").as_int() == static_cast<int64_t>(gib / 2),
              "Placement JSON host checkpoint budget");
    }
#endif
    std::cout << "  [PASS] adaptive host budget boundaries\n";
}

#if defined(FUSIONRT_ENABLE_CUDA) && defined(FUSIONRT_GDN_BF16_STATE)
void test_gdn_bf16_state_cuda(CudaContext& ctx) {
    std::cout << "Testing GDN BF16 state storage (FP32 accumulation + RNE writeback)...\n";
    const auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    std::mt19937_64 rng(909);
    const int nk = 4, nv = 8, dk = 64, dv = 64;
    const int q_dim = nk * dk, v_dim = nv * dv, conv_dim = 2 * q_dim + v_dim;
    const size_t state_elems = static_cast<size_t>(nv) * dk * dv;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));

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

    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    Tensor d_cs_f = arena.alloc_tensor({conv_dim, 3}, DType::F32);
    Tensor d_ss_f = arena.alloc_tensor({nv, dk, dv}, DType::F32);
    Tensor d_cs_b = arena.alloc_tensor({conv_dim, 3}, DType::F32);
    Tensor d_ss_b = arena.alloc_tensor({nv, dk, dv}, DType::BF16);
    Tensor d_out_f = arena.alloc_tensor({v_dim}, DType::F32);
    Tensor d_out_b = arena.alloc_tensor({v_dim}, DType::F32);
    Tensor sqkv = arena.alloc_tensor({conv_dim}, DType::F32);
    Tensor sy = arena.alloc_tensor({v_dim}, DType::F32);
    Tensor d_scratch = arena.alloc_tensor({conv_dim + v_dim + 2 * nv}, DType::F32);
    check(d_ss_b.nbytes() * 2 == d_ss_f.nbytes(), "BF16 state halves storage bytes");

    // Memsets must run on the context stream: it is non-blocking, so default
    // stream memsets would race with the kernels launched below.
    const auto zero_states = [&] {
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_cs_f.ptr(), 0, d_cs_f.nbytes(), ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_ss_f.ptr(), 0, d_ss_f.nbytes(), ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_cs_b.ptr(), 0, d_cs_b.nbytes(), ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_ss_b.ptr(), 0, d_ss_b.nbytes(), ctx.stream()));
    };

    // One decode step through a chosen path; bf16 selects the BF16 state kernels.
    const auto run_step = [&](bool fused, bool with_scratch, bool bf16, const HostTensor& h_qkv,
                              const HostTensor& h_z, const HostTensor& h_a, const HostTensor& h_b) {
        Tensor dqkv = ctx.upload(h_qkv, false);
        Tensor dz = ctx.upload(h_z, false);
        Tensor da = ctx.upload(h_a, false);
        Tensor db = ctx.upload(h_b, false);
        Tensor cs = bf16 ? d_cs_b : d_cs_f;
        Tensor ss = bf16 ? d_ss_b : d_ss_f;
        Tensor out = bf16 ? d_out_b : d_out_f;
        if (fused) {
            cuda_ops::fused_gated_deltanet_step_f32(
                dqkv.ptr<float>(), dz.ptr<float>(), da.ptr<float>(), db.ptr<float>(),
                d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(),
                d_nw.ptr<float>(), cs.ptr<float>(), ss.ptr<float>(), out.ptr<float>(),
                nk, nv, dk, dv, 1e-6f, q_scale, ctx.stream(), with_scratch ? d_scratch.ptr<float>() : nullptr,
                true, 4, bf16);
        } else {
            cuda_ops::unfused_gated_deltanet_step_f32(
                dqkv.ptr<float>(), dz.ptr<float>(), da.ptr<float>(), db.ptr<float>(),
                d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(),
                d_nw.ptr<float>(), cs.ptr<float>(), ss.ptr<float>(), out.ptr<float>(),
                sqkv.ptr<float>(), sy.ptr<float>(), nk, nv, dk, dv, 1e-6f, q_scale, ctx.stream(), true, 4, bf16);
        }
    };

    // Single step: outputs stay bit-identical (y uses unrounded FP32 values) and
    // the stored BF16 state equals RNE of the FP32 state element-for-element.
    const auto single_step_bit_exact = [&](bool fused, bool with_scratch, const char* label) {
        zero_states();
        HostTensor h_qkv = rand_f32({conv_dim}, rng, 0.3f);
        HostTensor h_z = rand_f32({v_dim}, rng, 0.3f);
        HostTensor h_a = rand_f32({nv}, rng, 0.2f);
        HostTensor h_b = rand_f32({nv}, rng, 0.2f);
        run_step(fused, with_scratch, false, h_qkv, h_z, h_a, h_b);
        run_step(fused, with_scratch, true, h_qkv, h_z, h_a, h_b);
        HostTensor out_f = ctx.download(d_out_f);
        HostTensor out_b = ctx.download(d_out_b);
        check(std::memcmp(out_f.data<float>(), out_b.data<float>(), static_cast<size_t>(v_dim) * 4) == 0,
              std::string(label).append(": BF16 single-step output must match FP32 bit-for-bit").c_str());
        HostTensor ss_f = ctx.download(d_ss_f);
        HostTensor ss_b = ctx.download(d_ss_b);
        for (size_t i = 0; i < state_elems; ++i) {
            if (ss_b.data<uint16_t>()[i] != bf16_rne_bits(ss_f.data<float>()[i]))
                throw std::runtime_error(std::string(label) + ": BF16 state is not RNE of the FP32 state");
        }
        std::cout << "  [PASS] " << label << " single-step RNE writeback + bit-identical output\n";
    };
    single_step_bit_exact(true, true, "GDN fused decode-scratch");
    single_step_bit_exact(true, false, "GDN fused decode-tile");
    single_step_bit_exact(false, false, "GDN unfused decode");

    // FP64 reference that emulates BF16 state storage: accumulate in double,
    // round the stored state to BF16 after every update, read y before rounding.
    struct Reference {
        const float *cw, *cb, *alog, *dtb, *nw;
        float q_scale;
        std::vector<double> cs, ss, out;
        Reference(const HostTensor& h_cw, const HostTensor& h_cb, const HostTensor& h_alog,
                  const HostTensor& h_dtb, const HostTensor& h_nw, float scale)
            : cw(h_cw.data<float>()), cb(h_cb.data<float>()), alog(h_alog.data<float>()),
              dtb(h_dtb.data<float>()), nw(h_nw.data<float>()), q_scale(scale),
              cs(static_cast<size_t>(conv_dim) * 3, 0.0), ss(state_elems, 0.0), out(v_dim, 0.0) {}
        void step(const HostTensor& h_qkv, const HostTensor& h_z, const HostTensor& h_a, const HostTensor& h_b,
                  bool round_state) {
            std::vector<double> act(static_cast<size_t>(conv_dim), 0.0);
            for (int ch = 0; ch < conv_dim; ++ch) {
                double c0 = cs[ch * 3], c1 = cs[ch * 3 + 1], c2 = cs[ch * 3 + 2];
                double cur = h_qkv.data<float>()[ch];
                double acc = c0 * cw[ch * 4] + c1 * cw[ch * 4 + 1]
                           + c2 * cw[ch * 4 + 2] + cur * cw[ch * 4 + 3] + cb[ch];
                cs[ch * 3] = c1; cs[ch * 3 + 1] = c2; cs[ch * 3 + 2] = cur;
                act[ch] = acc / (1.0 + std::exp(-acc));
            }
            for (int kh = 0; kh < nk; ++kh) {
                double qss = 0.0, kss = 0.0;
                for (int i = 0; i < dk; ++i) {
                    qss += act[kh * dk + i] * act[kh * dk + i];
                    kss += act[q_dim + kh * dk + i] * act[q_dim + kh * dk + i];
                }
                const double qinv = 1.0 / std::sqrt(qss + 1e-6) * q_scale;
                const double kinv = 1.0 / std::sqrt(kss + 1e-6);
                for (int i = 0; i < dk; ++i) {
                    act[kh * dk + i] *= qinv;
                    act[q_dim + kh * dk + i] *= kinv;
                }
            }
            for (int vh = 0; vh < nv; ++vh) {
                const int kh = vh % nk;
                const double x_sp = h_a.data<float>()[vh] + dtb[vh];
                const double sp = (x_sp > 20.0) ? x_sp : std::log1p(std::exp(x_sp));
                const double g = std::exp(-std::exp(alog[vh]) * sp);
                const double beta = 1.0 / (1.0 + std::exp(-h_b.data<float>()[vh]));
                std::vector<double> y(static_cast<size_t>(dv), 0.0);
                for (int j = 0; j < dv; ++j) {
                    double kv_mem = 0.0;
                    for (int i = 0; i < dk; ++i)
                        kv_mem += ss[(static_cast<size_t>(vh) * dk + i) * dv + j] * g * act[q_dim + kh * dk + i];
                    const double delta = (act[2 * q_dim + vh * dv + j] - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) {
                        const size_t idx = (static_cast<size_t>(vh) * dk + i) * dv + j;
                        const double s_new = ss[idx] * g + act[q_dim + kh * dk + i] * delta;
                        y[j] += s_new * act[kh * dk + i];
                        ss[idx] = round_state ? bf16_bits_to_f32(bf16_rne_bits(static_cast<float>(s_new))) : s_new;
                    }
                }
                double yss = 0.0;
                for (int j = 0; j < dv; ++j) yss += y[j] * y[j];
                const double yinv = 1.0 / std::sqrt(yss / dv + 1e-6);
                for (int j = 0; j < dv; ++j) {
                    const double zv = h_z.data<float>()[vh * dv + j];
                    out[vh * dv + j] = (y[j] * yinv * nw[j]) * (zv / (1.0 + std::exp(-zv)));
                }
            }
        }
    };

    // 32 decode steps: BF16 state must track the BF16-emulated FP64 reference.
    const auto multi_step = [&](bool fused, bool with_scratch, const char* label) {
        zero_states();
        Reference ref(h_cw, h_cb, h_alog, h_dtb, h_nw, q_scale);
        for (int step = 0; step < 32; ++step) {
            HostTensor h_qkv = rand_f32({conv_dim}, rng, 0.3f);
            HostTensor h_z = rand_f32({v_dim}, rng, 0.3f);
            HostTensor h_a = rand_f32({nv}, rng, 0.2f);
            HostTensor h_b = rand_f32({nv}, rng, 0.2f);
            run_step(fused, with_scratch, true, h_qkv, h_z, h_a, h_b);
            ref.step(h_qkv, h_z, h_a, h_b, true);
        }
        HostTensor out_b = ctx.download(d_out_b);
        HostTensor ss_b = ctx.download(d_ss_b);
        std::vector<float> state_f(state_elems);
        for (size_t i = 0; i < state_elems; ++i) state_f[i] = bf16_bits_to_f32(ss_b.data<uint16_t>()[i]);
        expect_close(std::vector<float>(out_b.data<float>(), out_b.data<float>() + v_dim), ref.out,
                     3e-3, 3e-3, std::string(label) + " BF16 32-step output vs BF16-emulated FP64");
        expect_close(state_f, ref.ss, 3e-3, 3e-3, std::string(label) + " BF16 32-step state vs BF16-emulated FP64");
    };
    multi_step(true, true, "GDN fused decode-scratch");
    multi_step(false, false, "GDN unfused decode");

    // Prefill (generic path, nk != nv): per-token RNE writeback, and the chunked
    // fast path must stay disabled for BF16 state even when scratch is supplied.
    {
        const int M = 8;
        zero_states();
        HostTensor h_qkv = rand_f32({M, conv_dim}, rng, 0.3f);
        HostTensor h_z = rand_f32({M, v_dim}, rng, 0.3f);
        HostTensor h_a = rand_f32({M, nv}, rng, 0.2f);
        HostTensor h_b = rand_f32({M, nv}, rng, 0.2f);
        Tensor dqkv = ctx.upload(h_qkv, false);
        Tensor dz = ctx.upload(h_z, false);
        Tensor da = ctx.upload(h_a, false);
        Tensor db = ctx.upload(h_b, false);
        Tensor d_pf_out = arena.alloc_tensor({M, v_dim}, DType::F32);
        const auto prefill = [&](bool bf16, float* scratch, size_t scratch_floats) {
            return cuda_ops::fused_gated_deltanet_prefill_f32(
                dqkv.ptr<float>(), conv_dim, dz.ptr<float>(), v_dim, da.ptr<float>(), nv, db.ptr<float>(), nv,
                d_cw.ptr<float>(), d_cb.ptr<float>(), d_alog.ptr<float>(), d_dtb.ptr<float>(),
                d_nw.ptr<float>(), bf16 ? d_cs_b.ptr<float>() : d_cs_f.ptr<float>(),
                bf16 ? d_ss_b.ptr<float>() : d_ss_f.ptr<float>(), d_pf_out.ptr<float>(),
                M, nk, nv, dk, dv, 1e-6f, q_scale, ctx.stream(), scratch, scratch_floats, true, 4, 0, bf16);
        };
        check(prefill(true, nullptr, 0) == 0, "BF16 prefill must use the scalar fallback");
        HostTensor out_b = ctx.download(d_pf_out);
        // Per-row reference replay: the generic prefill rounds state after every token.
        Reference replay(h_cw, h_cb, h_alog, h_dtb, h_nw, q_scale);
        std::vector<double> all_out(static_cast<size_t>(M) * v_dim, 0.0);
        for (int m = 0; m < M; ++m) {
            HostTensor row_qkv = HostTensor::create({conv_dim}, DType::F32);
            HostTensor row_z = HostTensor::create({v_dim}, DType::F32);
            HostTensor row_a = HostTensor::create({nv}, DType::F32);
            HostTensor row_b = HostTensor::create({nv}, DType::F32);
            std::memcpy(row_qkv.data<float>(), h_qkv.data<float>() + static_cast<size_t>(m) * conv_dim, conv_dim * 4);
            std::memcpy(row_z.data<float>(), h_z.data<float>() + static_cast<size_t>(m) * v_dim, v_dim * 4);
            std::memcpy(row_a.data<float>(), h_a.data<float>() + static_cast<size_t>(m) * nv, nv * 4);
            std::memcpy(row_b.data<float>(), h_b.data<float>() + static_cast<size_t>(m) * nv, nv * 4);
            replay.step(row_qkv, row_z, row_a, row_b, true);
            std::copy(replay.out.begin(), replay.out.end(), all_out.begin() + static_cast<size_t>(m) * v_dim);
        }
        expect_close(std::vector<float>(out_b.data<float>(), out_b.data<float>() + static_cast<size_t>(M) * v_dim),
                     all_out, 3e-3, 3e-3, "GDN BF16 prefill all rows vs BF16-emulated FP64");
        HostTensor ss_b = ctx.download(d_ss_b);
        std::vector<float> state_f(state_elems);
        for (size_t i = 0; i < state_elems; ++i) state_f[i] = bf16_bits_to_f32(ss_b.data<uint16_t>()[i]);
        expect_close(state_f, replay.ss, 3e-3, 3e-3, "GDN BF16 prefill final state vs BF16-emulated FP64");

        // Supplying chunked scratch must not change the BF16 result or tile choice.
        const size_t scratch_floats = cuda_ops::gated_deltanet_prefill_scratch_floats(M, nk, nv, dk, dv);
        Tensor d_pf_scratch = arena.alloc_tensor({static_cast<int64_t>(scratch_floats)}, DType::F32);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_cs_b.ptr(), 0, d_cs_b.nbytes(), ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(d_ss_b.ptr(), 0, d_ss_b.nbytes(), ctx.stream()));
        check(prefill(true, d_pf_scratch.ptr<float>(), scratch_floats) == 0,
              "BF16 prefill must skip the chunked path even with scratch");
        HostTensor out_scratch = ctx.download(d_pf_out);
        check(std::memcmp(out_b.data<float>(), out_scratch.data<float>(), static_cast<size_t>(M) * v_dim * 4) == 0,
              "BF16 prefill with scratch must match the fallback bit-for-bit");
        std::cout << "  [PASS] GDN BF16 prefill fallback + chunked guard\n";
    }
    arena.reset(mark);
}
#endif

}  // namespace fusionrt::test