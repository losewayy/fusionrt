#pragma once

// The activation record is word-major, then token. Load each vector once for
// both output rows, and use the same FP32 reduction order as the legacy GEMV.
template<int Tokens, int Outputs, bool Even>
__global__ void k_ptq_planar_pair(const int* __restrict__ x, const uint8_t* __restrict__ w,
                                 float* __restrict__ y, int n, int blocks) {
    using Codec = WeightCodec<DType::PTQ1_0>;
    constexpr int Pitch = Tokens <= 2 ? 2 : Tokens <= 4 ? 4 : 8;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Outputs;
    if (col >= n) return;
    const int lane = threadIdx.x & 31, word = lane & 3;
    const int64_t stride = int64_t{blocks} * Codec::kBlockBytes;
    float sum[Outputs][Tokens]{};
    for (int k = lane / 4; k < blocks; k += 8) {
        codec_detail::Ptq1WarpBlock packed[Outputs];
        PtqDigits primary[Outputs], secondary[Outputs];
        float dot[Outputs][Tokens]{};
        #pragma unroll
        for (int i = 0; i < Outputs; ++i) {
            if constexpr (!Even) if (col + i >= n) continue;
            packed[i] = Codec::load_int8_block(w + (col + i) * stride + k * Codec::kBlockBytes, word);
            primary[i] = ptq_digits(packed[i].primary);
            secondary[i] = ptq_digits(packed[i].secondary, word < 2 ? 1 : 3);
        }
        auto group = [&]<int Sub> {
            int2 q[Outputs];
            #pragma unroll
            for (int i = 0; i < Outputs; ++i) {
                if constexpr (!Even) if (col + i >= n) continue;
                const auto u = ptq_next_words<Sub>(primary[i], secondary[i], packed[i].tail, word);
                q[i] = make_int2(signed_ptq_word(u.x), signed_ptq_word(u.y));
            }
            const auto* a = x + (k * 4 + Sub) * 9 * Pitch;
            constexpr int width = Pitch == 2 ? 2 : 4;
            #pragma unroll
            for (int j = 0; j < Tokens; j += width) {
                using Vec = std::conditional_t<Pitch == 2, int2, int4>;
                const auto lo = __ldg(reinterpret_cast<const Vec*>(a + word * Pitch + j));
                const auto hi = __ldg(reinterpret_cast<const Vec*>(a + (word + 4) * Pitch + j));
                const auto ds = __ldg(reinterpret_cast<const Vec*>(a + 8 * Pitch + j));
                auto apply = [&](int r, int xl, int xh, int d) {
                    #pragma unroll
                    for (int i = 0; i < Outputs; ++i) {
                        if constexpr (!Even) if (col + i >= n) continue;
                        const int v = __dp4a(q[i].y, xh, __dp4a(q[i].x, xl, 0));
                        dot[i][r] = fmaf(__int_as_float(d), v, dot[i][r]);
                    }
                };
                apply(j, lo.x, hi.x, ds.x);
                if (j + 1 < Tokens) apply(j + 1, lo.y, hi.y, ds.y);
                if constexpr (Pitch != 2) {
                    if (j + 2 < Tokens) apply(j + 2, lo.z, hi.z, ds.z);
                    if (j + 3 < Tokens) apply(j + 3, lo.w, hi.w, ds.w);
                }
            }
        };
        group.template operator()<0>();
        group.template operator()<1>();
        group.template operator()<2>();
        group.template operator()<3>();
        #pragma unroll
        for (int i = 0; i < Outputs; ++i) {
            if constexpr (!Even) if (col + i >= n) continue;
            const float scale = packed[i].scale();
            #pragma unroll
            for (int j = 0; j < Tokens; ++j) sum[i][j] = fmaf(scale, dot[i][j], sum[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Outputs; ++i) {
        if constexpr (!Even) if (col + i >= n) continue;
        #pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            const float v = warp_reduce_sum(sum[i][j]);
            if (lane == 0) y[int64_t{j} * n + col + i] = v;
        }
    }
}
