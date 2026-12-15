// One warp owns 128 keys by eight values. The MMA accumulator contains
// elements [lane/4,2*(lane%4)+{0,1}], repeated eight rows below.
// Transpose each 8x8 half of both BF16 planes to form operand B, without
// staging the FP32 state, RHS or delta through shared memory.
__device__ __forceinline__ unsigned gdn_transpose_pair(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ GdnMmaB gdn_state_operand(float4 x) {
    const auto a = gdn_split_bf16_pair(x.x, x.y);
    const auto b = gdn_split_bf16_pair(x.z, x.w);
    return {make_uint2(gdn_transpose_pair(a.x), gdn_transpose_pair(b.x)),
            make_uint2(gdn_transpose_pair(a.y), gdn_transpose_pair(b.y))};
}

__global__ void __launch_bounds__(128, 4)
k_gdn_resident_state(const uint2* __restrict__ qk, float* __restrict__ values,
                  const unsigned* __restrict__ coefficients, float* __restrict__ state,
                  int rows, int nk, int nv, int dv, bool tiled) {
    constexpr int DK = 128, C = kGdnChunk, V = kGdnWideStateTile;
    static_assert(C == 16 && V == 32);
    __shared__ GdnBf16Matrix<C, DK> qtile, ktile;
    __shared__ GdnBf16Matrix<C, C> solve, local;
    __shared__ float before[C], after[C];
    const int tid = threadIdx.x, lane = tid % 32;
    const int row = lane / 4;
    const int col = (tid / 32) * 8 + 2 * (lane % 4);
    const int vh = blockIdx.x, kh = gdn_key_head(vh, nk, nv, tiled);
    const int v = blockIdx.y * V + col;
    const int stride = nv * dv;
    const auto* queries = qk + static_cast<int64_t>(kh) * rows * (DK / 2);
    const auto* keys = queries + static_cast<int64_t>(nk) * rows * (DK / 2);
    auto* head = state + static_cast<int64_t>(vh) * DK * dv + v;
    float4 carry[DK / C];
    bool nonzero = false;
    #pragma unroll
    for (int i = 0; i < DK / C; ++i) {
        const auto* p = head + (i * C + row) * dv;
        const auto a = make_float4(p[0], p[1], p[8 * dv], p[8 * dv + 1]);
        carry[i] = a;
        nonzero |= a.x != 0.f || a.y != 0.f || a.z != 0.f || a.w != 0.f;
    }
    bool live = __syncthreads_or(nonzero);
    for (int base = 0; base < rows; base += C) {
        auto* out = values + static_cast<int64_t>(base + row) * stride + vh * dv + v;
        const auto y = make_float4(out[0], out[1], out[8 * stride], out[8 * stride + 1]);
        const auto* coeff = coefficients + (static_cast<int64_t>(base / C) * nv + vh) * kGdnCoeffStride;
        const auto* att = coeff + kGdnTriangle;
        const auto* decay = reinterpret_cast<const float*>(att + kGdnTriangle);
        if (tid < C) {
            before[tid] = decay[tid];
            after[tid] = decay[C + tid];
        }
        const int t = tid / (C / 2), j = 2 * (tid % (C / 2));
        const int at = gdn_tri_row(t) + j;
        uint2 a{}, b{};
        if (j <= t) {
            a = gdn_coefficient_pair(coeff[at], j < t ? coeff[at + 1] : 0);
            b = gdn_coefficient_pair(att[at], j < t ? att[at + 1] : 0);
        }
        solve.store(t, j, a);
        local.store(t, j, b);
        #pragma unroll
        for (int i = tid; i < C * (DK / 2); i += 128) {
            const int r = i / (DK / 2), c = 2 * (i % (DK / 2));
            const int64_t src = static_cast<int64_t>(base) * (DK / 2) + i;
            ktile.store(r, c, keys[src]);
            if (live) qtile.store(r, c, queries[src]);
        }
        __syncthreads();
        float4 qs{}, ks{};
        if (live) {
            #pragma unroll
            for (int i = 0; i < DK / C; ++i) {
                const auto operand = gdn_state_operand(carry[i]);
                gdn_mma(gdn_shared_a(qtile, 0, i * C, lane), operand, qs);
                gdn_mma(gdn_shared_a(ktile, 0, i * C, lane), operand, ks);
            }
        }
        const float p = before[row], q = before[row + 8];
        const auto rhs = make_float4(fmaf(-p, ks.x, y.x), fmaf(-p, ks.y, y.y),
                                     fmaf(-q, ks.z, y.z), fmaf(-q, ks.w, y.w));
        float4 d{}, mix{};
        gdn_mma(gdn_shared_a(solve, 0, 0, lane), gdn_state_operand(rhs), d);
        gdn_mma(gdn_shared_a(local, 0, 0, lane), gdn_state_operand(d), mix);
        out[0] = fmaf(p, qs.x, mix.x);
        out[1] = fmaf(p, qs.y, mix.y);
        out[8 * stride] = fmaf(q, qs.z, mix.z);
        out[8 * stride + 1] = fmaf(q, qs.w, mix.w);
        const float u = after[row], w = after[row + 8];
        const auto weighted = gdn_state_operand(make_float4(u * d.x, u * d.y, w * d.z, w * d.w));
        const float g = before[C - 1];
        #pragma unroll
        for (int i = 0; i < DK / C; ++i) {
            const auto s = carry[i];
            auto next = make_float4(g * s.x, g * s.y, g * s.z, g * s.w);
            gdn_mma(gdn_shared_a<true>(ktile, i * C, 0, lane), weighted, next);
            carry[i] = next;
        }
        live = true;
        if (base + C < rows) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < DK / C; ++i) {
        auto* p = head + (i * C + row) * dv;
        const auto a = carry[i];
        p[0] = a.x;
        p[1] = a.y;
        p[8 * dv] = a.z;
        p[8 * dv + 1] = a.w;
    }
}
