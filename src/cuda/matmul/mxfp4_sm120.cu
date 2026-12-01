#include "fusionrt/cuda_kernels.h"
#include "fusionrt/weight_codec.h"
#include "mxfp4_scale.h"

#include <cuda_fp4.h>

#include <algorithm>

namespace fusionrt::cuda_ops::mxfp4_sm120 {
namespace {

constexpr int BK = 2, WN = 4;
constexpr int words_per_pair = 8;
constexpr unsigned unit_exponent = 127;

int panel_groups(int K) { return (K - 1) / 64 + 1; }

struct Fp4Panels {
    unsigned* words;
    unsigned* scales;
};

__device__ uint32_t pack_q8_fp4(const BlockQ8_1& x, uint32_t* out) {
    const auto* qs = reinterpret_cast<const int8_t*>(x.qs);
    int maxq = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) maxq = max(maxq, abs(static_cast<int>(qs[j])));
    const auto [e, mul] = activation_scale(x.d, maxq);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = w * 8 + j * 2;
            const __nv_fp4x2_e2m1 pair(make_float2(mul * qs[pos], mul * qs[pos + 1]));
            word |= static_cast<uint32_t>(pair.__x) << (8 * j);
        }
        out[w] = word;
    }
    return e;
}

__device__ unsigned compact_nibbles(unsigned word) {
    const unsigned lo = word & 0x0f0f0f0fu;
    const unsigned pairs = (lo | (lo >> 4)) & 0x00ff00ffu;
    return (pairs | (pairs >> 8)) & 0xffffu;
}

__device__ unsigned pack_fp4_weight(const uint8_t* src, uint32_t* dst) {
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const unsigned a = codec_detail::le32(src + 1 + w * 8);
        const unsigned b = codec_detail::le32(src + 5 + w * 8);
        dst[w] = compact_nibbles(a) | (compact_nibbles(b) << 16);
        dst[w + 2] = compact_nibbles(a >> 4) | (compact_nibbles(b >> 4) << 16);
    }
    return src[0];
}

template<bool HasKTail>
__global__ void k_pack(const BlockQ8_1* x, const uint8_t* w, Fp4Panels a, Fp4Panels b,
                       size_t na, size_t nb, int groups) {
    const size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t index = start; index < na + nb; index += stride) {
        const bool activation = index < na;
        const size_t pair = activation ? index : index - na;
        size_t block = 2 * pair;
        bool has_high = true;
        if constexpr (HasKTail) {
            // Source rows have one fewer K32 block than the pair-padded rows.
            const size_t row = pair / groups;
            block -= row;
            has_high = pair - row * groups != groups - 1;
        }
        const auto panel = activation ? a : b;
        auto* dst = panel.words + pair * words_per_pair;
        const auto* src = activation ? nullptr : w + block * 17;
        const unsigned lo = activation ? pack_q8_fp4(x[block], dst) : pack_fp4_weight(src, dst);
        unsigned hi = unit_exponent;
        if (has_high) {
            hi = activation ? pack_q8_fp4(x[block + 1], dst + 4) : pack_fp4_weight(src + 17, dst + 4);
        } else {
#pragma unroll
            for (int i = 4; i < 8; ++i) dst[i] = 0;
        }
        panel.scales[pair] = lo | (hi << 8);
    }
}

template<int Bytes>
__device__ void copy_async(unsigned* dst, const unsigned* src, int size) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                 :: "r"(addr), "l"(src), "n"(Bytes), "r"(size) : "memory");
}

__device__ uint4 load_a(const unsigned* p) {
    uint4 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr));
    return v;
}

__device__ uint2 load_b(const unsigned* p) {
    uint2 v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(v.x),"=r"(v.y):"r"(addr));
    return v;
}

__device__ void mma_fp4(float4& c, uint4 a, uint2 b, unsigned sa, unsigned sb) {
    asm("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10,{0,0},%11,{0,0};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb));
}

template<int Rows> struct Fp4Tile {
    alignas(16) unsigned words[Rows][BK * 8 + 4];
    unsigned scale[BK][Rows];
};

template<int BM, int BN, int Threads>
__device__ void stage(Fp4Tile<BM>& a, Fp4Tile<BN>& b, Fp4Panels x, Fp4Panels w,
                     int M, int N, int m0, int n0, int groups, int k) {
    for (int index = threadIdx.x; index < BK * (BM + BN); index += Threads) {
        const int part = index % BK;
        const int row = index / BK;
        const bool is_x = row < BM;
        const int r = is_x ? row : row - BM;
        const int global = is_x ? min(m0 + r, M - 1) : min(n0 + r, N - 1);
        const bool valid = k + part < groups;
        const auto source = is_x ? x : w;
        const auto block = static_cast<int64_t>(global) * groups + min(k + part, groups - 1);
        auto* dst = (is_x ? a.words[r] : b.words[r]) + part * 8;
        const auto* src = source.words + block * words_per_pair;
        copy_async<16>(dst, src, valid ? 16 : 0);
        copy_async<16>(dst + 4, src + 4, valid ? 16 : 0);
        auto* scale = is_x ? a.scale[part] + r : b.scale[part] + r;
        // Zero data with a finite exponent keeps padding out of the dot product.
        if (valid) copy_async<4>(scale, source.scales + block, 4);
        else *scale = unit_exponent | (unit_exponent << 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int BM, int BN, int WM, int Threads>
__global__ __maxnreg__(128) void k_mxfp4(Fp4Panels x, Fp4Panels w, float* y, int M, int N, int groups) {
    __shared__ Fp4Tile<BM> acts[2];
    __shared__ Fp4Tile<BN> weights[2];
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / (BN / (WN * 8))) * (WM * 16);
    const int wn = (warp % (BN / (WN * 8))) * (WN * 8);
    const int group = lane / 4, word = lane % 4;
    float4 c[WM][WN]{};
    stage<BM, BN, Threads>(acts[0], weights[0], x, w, M, N, m0, n0, groups, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (int k = 0; k < groups; k += BK) {
        const int buffer = (k / BK) % 2;
        const bool next = k + BK < groups;
        if (next)
            stage<BM, BN, Threads>(acts[1 - buffer], weights[1 - buffer], x, w, M, N, m0, n0, groups, k + BK);
        const auto& a = acts[buffer];
        const auto& b = weights[buffer];
#pragma unroll
        for (int part = 0; part < BK; ++part) {
            uint2 bv[WN];
            unsigned bs[WN];
#pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int n = wn + ni * 8;
                bv[ni] = load_b(b.words[n + lane % 8] + part * 8 + ((lane / 8) % 2) * 4);
                bs[ni] = b.scale[part][n + group];
            }
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int m = wm + mi * 16;
                const auto av = load_a(a.words[m + lane % 16] + part * 8 + (lane / 16) * 4);
                const auto as = a.scale[part][m + group + (lane % 2) * 8];
#pragma unroll
                for (int ni = 0; ni < WN; ++ni)
                    mma_fp4(c[mi][ni], av, bv[ni], as, bs[ni]);
            }
        }
        if (next) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
#pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const auto m = static_cast<int64_t>(m0 + wm + 16 * mi + group);
#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int n = n0 + wn + 8 * ni + 2 * word;
            const auto v = c[mi][ni];
            if (m < M && n < N) y[m * N + n] = v.x;
            if (m < M && n + 1 < N) y[m * N + n + 1] = v.y;
            if (m + 8 < M && n < N) y[(m + 8) * N + n] = v.z;
            if (m + 8 < M && n + 1 < N) y[(m + 8) * N + n + 1] = v.w;
        }
    }
}

}  // namespace

size_t panel_bytes(int rows, int K) {
    const auto bytes = static_cast<size_t>(rows) * panel_groups(K) * (words_per_pair + 1) * sizeof(unsigned);
    return (bytes + 15) & ~size_t{15};
}

static Fp4Panels panels(void* storage, size_t pairs) {
    auto* words = static_cast<unsigned*>(storage);
    return {words, words + pairs * words_per_pair};
}

static unsigned pack_grid(size_t count) {
    return static_cast<unsigned>(std::min((count - 1) / 128 + 1, size_t{65535}));
}

static void pack(const BlockQ8_1* x, const void* w, Fp4Panels a, Fp4Panels b,
                 size_t na, size_t nb, int K, cudaStream_t stream) {
    const auto* bytes = static_cast<const uint8_t*>(w);
    const auto grid = pack_grid(na + nb);
    if (K % 64)
        k_pack<true><<<grid, 128, 0, stream>>>(x, bytes, a, b, na, nb, panel_groups(K));
    else
        k_pack<false><<<grid, 128, 0, stream>>>(x, bytes, a, b, na, nb, panel_groups(K));
}

void pack_weights(const void* w, void* packed, int N, int K, cudaStream_t stream) {
    const size_t nb = static_cast<size_t>(N) * panel_groups(K);
    pack(nullptr, w, {}, panels(packed, nb), 0, nb, K, stream);
}

void launch(const BlockQ8_1* x, const void* w, const void* prepacked, float* y, int M, int N, int K,
            void* scratch, cudaStream_t stream) {
    const int groups = panel_groups(K);
    const size_t na = static_cast<size_t>(M) * groups, nb = static_cast<size_t>(N) * groups;
    auto* packed = prepacked ? const_cast<void*>(prepacked) : static_cast<uint8_t*>(scratch) + panel_bytes(M, K);
    const auto a = panels(scratch, na), b = panels(packed, nb);
    pack(x, w, a, b, na, prepacked ? 0 : nb, K, stream);
    if (M >= 128 && N >= 128)
        k_mxfp4<128, 128, 4, 256><<<dim3((N - 1) / 128 + 1, (M - 1) / 128 + 1), 256, 0, stream>>>(
            a, b, y, M, N, groups);
    else
        k_mxfp4<64, 64, 2, 128><<<dim3((N - 1) / 64 + 1, (M - 1) / 64 + 1), 128, 0, stream>>>(
            a, b, y, M, N, groups);
}

}  // namespace fusionrt::cuda_ops::mxfp4_sm120
