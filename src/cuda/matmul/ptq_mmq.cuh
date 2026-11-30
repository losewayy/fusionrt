#pragma once

// Included by mmq_prefill.cu after the INT8 MMA helpers.
namespace {

template<int BM, int BN>
struct PtqMmqTile {
    using Codec = WeightCodec<DType::PTQ1_0>;
    using Weight = MmqCodecBlock<Codec, true>;
    static constexpr int m = BM, n = BN, threads = 256;
    static constexpr int wm = 2, wn = 4;
    static_assert((BM / (16 * wm)) * (BN / (8 * wn)) == threads / 32);

    struct Storage {
        BlockQ8MmqD4 activation[2][BM];
        MmqQuants<BN, 8> weights;
        alignas(8) float scale[BN];
        alignas(8) uint64_t barrier[2];
    };

    __device__ static void swizzle(int& mt, int& nt, int rows, int cols) {
        // Reuse each compact weight tile across neighboring activation tiles.
        const int64_t tile = int64_t{mt} * cols + nt;
        mt = static_cast<int>(tile % rows);
        nt = static_cast<int>(tile / rows);
    }

    // K-major makes a complete activation panel contiguous. Leave the compact
    // weights in global memory and expand only the current K128 block in shared.
    __device__ static void copy(Storage& buf, const BlockQ8MmqD4* src, int i) {
#if __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) {
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(buf.activation[i]));
            const auto bar = static_cast<unsigned>(__cvta_generic_to_shared(&buf.barrier[i]));
            constexpr int bytes = BM * sizeof(BlockQ8MmqD4);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
        }
#else
        auto* dst = reinterpret_cast<uint4*>(buf.activation[i]);
        const auto* from = reinterpret_cast<const uint4*>(src);
        for (int j = threadIdx.x; j < BM * sizeof(BlockQ8MmqD4) / sizeof(uint4); j += threads)
            dst[j] = from[j];
#endif
    }

    __device__ static void wait(Storage& buf, int i, unsigned parity) {
#if __CUDA_ARCH__ >= 900
        const auto bar = static_cast<unsigned>(__cvta_generic_to_shared(&buf.barrier[i]));
        asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
                     "@!p bra WAIT_%=; }" :: "r"(bar), "r"(parity) : "memory");
#endif
    }

    __device__ static void run(const BlockQ8MmqD4* activation, const Weight* w, float* y, int M, int N, int K,
                               int mt, int nt, Storage& buf, float* partial, int first, int last) {
        const int t = threadIdx.x, lane = t % 32, warp = t / 32;
        const int word = lane % 4, group = lane / 4;
        const int warp_m = warp / (BN / (8 * wn)) * (16 * wm);
        const int warp_n = warp % (BN / (8 * wn)) * (8 * wn);
        const int m0 = mt * BM, n0 = nt * BN, blocks = K / 128;
        const auto* x = activation + m0;
#if __CUDA_ARCH__ >= 900
        if (t == 0) {
            for (auto& barrier : buf.barrier) {
                const auto bar = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
#endif
        copy(buf, x + int64_t{first} * M, 0);
        static_assert(BN * 4 == threads);
        const int weight_row = t / 4;
        const auto* weight = w + int64_t{n0 + min(weight_row, N - 1 - n0)} * blocks;
        auto packed = Codec::load_int8_block(weight[first].packed, word);
        float4 acc[wm][wn]{};
        for (int kb = first; kb < last; ++kb) {
            const int stage = (kb - first) & 1;
            const bool next = kb + 1 < last;
            if (next) copy(buf, x + int64_t{kb + 1} * M, 1 - stage);
            if (word == 0) buf.scale[weight_row] = packed.scale();
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                buf.weights.segment(weight_row, 2 * sub)[word] = packed.word(sub, word);
                buf.weights.segment(weight_row, 2 * sub + 1)[word] = packed.word(sub, word + 4);
            }
            // The compressed next block needs only three registers per lane.
            if (next) packed = Codec::load_int8_block(weight[kb + 1].packed, word);
            __syncthreads();
            wait(buf, stage, ((kb - first) / 2) & 1);
            float2 d[wn];
            #pragma unroll
            for (int j = 0; j < wn; ++j)
                d[j] = *reinterpret_cast<const float2*>(buf.scale + warp_n + j * 8 + word * 2);
            #pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                uint2 b[wn];
                #pragma unroll
                for (int j = 0; j < wn; j += 2) {
                    const auto wb = mmq_load_a(buf.weights.segment(warp_n + j * 8 + lane % 8 + lane / 16 * 8,
                                                                   sub * 2 + (lane / 8) % 2));
                    b[j] = make_uint2(wb.x, wb.y);
                    b[j + 1] = make_uint2(wb.z, wb.w);
                }
                #pragma unroll
                for (int i = 0; i < wm; ++i) {
                    const auto* a = buf.activation[stage] + warp_m + i * 16;
                    const auto q = mmq_load_a(reinterpret_cast<const unsigned*>(a[lane % 16].qs[sub]) + lane / 16 * 4);
                    const float d0 = a[group].scales[sub], d1 = a[group + 8].scales[sub];
                    #pragma unroll
                    for (int j = 0; j < wn; ++j) {
                        const int4 ab = mma_s8(q.x, q.y, q.z, q.w, b[j].x, b[j].y);
                        auto& f = acc[i][j];
                        f.x = fmaf(d0 * d[j].x, ab.x, f.x);
                        f.y = fmaf(d0 * d[j].y, ab.y, f.y);
                        f.z = fmaf(d1 * d[j].x, ab.z, f.z);
                        f.w = fmaf(d1 * d[j].y, ab.w, f.w);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < wm; ++i) {
            const int row = warp_m + 16 * i + group;
            #pragma unroll
            for (int j = 0; j < wn; ++j) {
                const int col = warp_n + 8 * j + 2 * word;
                const auto f = acc[i][j];
                if (partial) {
                    *reinterpret_cast<float2*>(partial + row * BN + col) = make_float2(f.x, f.y);
                    *reinterpret_cast<float2*>(partial + (row + 8) * BN + col) = make_float2(f.z, f.w);
                } else if (n0 + col < N) {
                    auto* lo = y + int64_t{m0 + row} * N + n0 + col;
                    auto* hi = lo + int64_t{8} * N;
                    lo[0] = f.x;
                    hi[0] = f.z;
                    if (n0 + col + 1 < N) { lo[1] = f.y; hi[1] = f.w; }
                }
            }
        }
    }
};

template<class Tile>
__global__ __launch_bounds__(Tile::threads)
void k_ptq_mmq(const BlockQ8MmqD4* x, const typename Tile::Weight* w, float* y, int M, int N, int K) {
    __shared__ typename Tile::Storage buf;
    int mt = blockIdx.y, nt = blockIdx.x;
    Tile::swizzle(mt, nt, gridDim.y, gridDim.x);
    Tile::run(x, w, y, M, N, K, mt, nt, buf, nullptr, 0, K / 128);
}

}  // namespace
