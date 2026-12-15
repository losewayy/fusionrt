constexpr int kGdnChunk = 16;
constexpr int kGdnPromptStep = kGdnChunk / 2;
constexpr int kGdnTriangle = kGdnChunk * (kGdnChunk + 1) / 2;
constexpr int kGdnCoeffStride = 2 * kGdnTriangle + 2 * kGdnChunk;
constexpr int kGdnStateTile = 16;
constexpr int kGdnWideStateTile = 32;
constexpr int kGdnConvTile = 16;
constexpr int kGdnStateThreads = 256;
constexpr int kGdnGateWarps = 4;

__device__ __forceinline__ int gdn_tri_row(int row) {
    return row * (row + 1) / 2;
}

__device__ __forceinline__ unsigned gdn_bf16_bits(__nv_bfloat162 value) {
    const __nv_bfloat162_raw raw = value;
    return static_cast<unsigned>(raw.x) | (static_cast<unsigned>(raw.y) << 16);
}

__device__ __forceinline__ uint2 gdn_split_bf16_pair(float x, float y) {
    const auto hi = __floats2bfloat162_rn(x, y);
    const float2 rounded = __bfloat1622float2(hi);
    const auto lo = __floats2bfloat162_rn(x - rounded.x, y - rounded.y);
    return make_uint2(gdn_bf16_bits(hi), gdn_bf16_bits(lo));
}

__device__ __forceinline__ unsigned gdn_split_bf16(float x) {
    const auto hi = __float2bfloat16_rn(x);
    const auto lo = __float2bfloat16_rn(x - __bfloat162float(hi));
    return static_cast<unsigned>(__bfloat16_as_ushort(hi)) | (static_cast<unsigned>(__bfloat16_as_ushort(lo)) << 16);
}

template <int DK>
__global__ void k_gdn_prefill_prepare(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ conv_w, const float* __restrict__ conv_bias,
    float* __restrict__ conv_state, uint2* __restrict__ qk, float* __restrict__ values,
    int M, int packed_rows, int nk, int v_dim, float q_scale)
{
    constexpr int RowsPerWarp = kGdnConvTile / 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int tile = blockIdx.x, first = blockIdx.y * kGdnConvTile + warp * RowsPerWarp;
    const int end = min(M, first + RowsPerWarp);
    const bool is_qk = tile < 2 * nk;
    const int width = is_qk ? DK : min(DK, v_dim - (tile - 2 * nk) * DK);
    if (first >= end) return;
    const int ch = tile * DK;
    auto feature = [=](int i) { return 2 * lane + (i / 2) * 64 + i % 2; };
    float c0[DK / 32], c1[DK / 32], c2[DK / 32];
    float4 weights[DK / 32];
    float bias[DK / 32];
    #pragma unroll
    for (int i = 0; i < DK / 32; ++i) {
        if (feature(i) < width) {
            int d = ch + feature(i);
            auto at = [&](int t) {
                return t < 0 ? conv_state[d * 3 + t + 3] : qkv_proj[static_cast<int64_t>(t) * qkv_stride + d];
            };
            c0[i] = at(first - 3);
            c1[i] = at(first - 2);
            c2[i] = at(first - 1);
            weights[i] = make_float4(conv_w[d * 4], conv_w[d * 4 + 1], conv_w[d * 4 + 2], conv_w[d * 4 + 3]);
            bias[i] = conv_bias ? conv_bias[d] : 0.0f;
        }
    }

    for (int t = first; t < end; ++t) {
        const float* input = qkv_proj + static_cast<int64_t>(t) * qkv_stride + tile * DK;
        float x[DK / 32], squares = 0.0f;
        const bool aligned = qkv_stride % 2 == 0 && reinterpret_cast<uintptr_t>(input) % alignof(float2) == 0;
        auto update = [&](int i, float cur) {
            const float4 w = weights[i];
            x[i] = silu_f(c0[i] * w.x + c1[i] * w.y + c2[i] * w.z + cur * w.w + bias[i]);
            c0[i] = c1[i];
            c1[i] = c2[i];
            c2[i] = cur;
        };
        #pragma unroll
        for (int i = 0; i < DK / 32; i += 2) {
            const int col = feature(i);
            if (aligned && col + 1 < width) {
                const float2 pair = *reinterpret_cast<const float2*>(input + col);
                update(i, pair.x);
                update(i + 1, pair.y);
            } else {
                if (col < width) update(i, input[col]);
                if (col + 1 < width) update(i + 1, input[col + 1]);
            }
        }
        if (is_qk) {
            #pragma unroll
            for (int i = 0; i < DK / 32; ++i) squares += x[i] * x[i];
            const float norm_sq = __shfl_sync(0xffffffffu, warp_reduce_sum(squares), 0);
            float scale = rsqrtf(norm_sq + 1e-6f);
            if (tile < nk) scale *= q_scale;
            uint2* row = qk + (static_cast<int64_t>(tile) * packed_rows + t) * (DK / 2) + lane;
            #pragma unroll
            for (int i = 0; i < DK / 64; ++i) row[32 * i] = gdn_split_bf16_pair(x[2 * i] * scale, x[2 * i + 1] * scale);
        } else {
            float* row = values + static_cast<int64_t>(t) * v_dim + (tile - 2 * nk) * DK;
            #pragma unroll
            for (int i = 0; i < DK / 32; ++i) {
                if (feature(i) < width) row[feature(i)] = x[i];
            }
        }
    }

    // Only the warp starting at zero reads the old history. It also owns the final write.
    if (first == 0) {
        #pragma unroll
        for (int i = 0; i < DK / 32; ++i) {
            if (feature(i) < width) {
                const int d = ch + feature(i);
                float* history = conv_state + d * 3;
                if (M <= RowsPerWarp) {
                    history[0] = c0[i];
                    history[1] = c1[i];
                    history[2] = c2[i];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        const int t = M - 3 + j;
                        history[j] = qkv_proj[static_cast<int64_t>(t) * qkv_stride + d];
                    }
                }
            }
        }
    }

    if (is_qk && end == M) {
        for (int t = M; t < packed_rows; ++t) {
            uint2* row = qk + (static_cast<int64_t>(tile) * packed_rows + t) * (DK / 2) + lane;
            #pragma unroll
            for (int i = 0; i < DK / 64; ++i) row[32 * i] = {};
        }
    }
}

struct GdnMmaA { uint4 hi, lo; };
struct GdnMmaB { uint2 hi, lo; };

__device__ __forceinline__ void gdn_mma_bf16(uint4 a, uint2 b, float4& c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void gdn_mma(GdnMmaA a, GdnMmaB b, float4& c) {
    gdn_mma_bf16(a.lo, b.hi, c);
    gdn_mma_bf16(a.hi, b.lo, c);
    gdn_mma_bf16(a.hi, b.hi, c);
}

template <int R, int C>
struct alignas(16) GdnBf16Matrix {
    unsigned hi[R][C / 2], lo[R][C / 2];

    __device__ static __forceinline__ int pair_index(int r, int c) {
        // Rotate 16-byte sectors while keeping each sector aligned for ldmatrix.
        constexpr int sectors = C < 64 ? C / 8 : 8;
        return (c / 2) ^ ((r & (sectors - 1)) * 4);
    }

    __device__ __forceinline__ void store(int r, int c, uint2 pair) {
        const int i = pair_index(r, c);
        hi[r][i] = pair.x;
        lo[r][i] = pair.y;
    }

    __device__ __forceinline__ void split(int r, int c, float x, float y) {
        store(r, c, gdn_split_bf16_pair(x, y));
    }
};

template <bool Transpose>
__device__ __forceinline__ uint4 gdn_ldmatrix4(const unsigned* src) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(src));
    uint4 x;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr));
    }
    return x;
}

template <bool Transpose>
__device__ __forceinline__ uint2 gdn_ldmatrix2(const unsigned* src) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(src));
    uint2 x;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(x.x), "=r"(x.y) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(x.x), "=r"(x.y) : "r"(addr));
    }
    return x;
}

template <bool Transpose = false, int R, int C>
__device__ __forceinline__ GdnMmaA gdn_shared_a(const GdnBf16Matrix<R, C>& a, int row, int k, int lane) {
    const int r = Transpose ? k + lane % 8 + (lane / 16) * 8 : row + lane % 16;
    const int c = Transpose ? row + (lane / 8 % 2) * 8 : k + (lane / 16) * 8;
    const int pk = a.pair_index(r, c);
    return {gdn_ldmatrix4<Transpose>(&a.hi[r][pk]), gdn_ldmatrix4<Transpose>(&a.lo[r][pk])};
}

template <bool Transpose = true, int R, int C>
__device__ __forceinline__ GdnMmaB gdn_shared_b(const GdnBf16Matrix<R, C>& b, int k, int col, int lane) {
    const int r = Transpose ? k + lane % 16 : col + lane % 8;
    const int c = Transpose ? col : k + (lane / 8 % 2) * 8;
    const int pk = b.pair_index(r, c);
    return {gdn_ldmatrix2<Transpose>(&b.hi[r][pk]), gdn_ldmatrix2<Transpose>(&b.lo[r][pk])};
}

__device__ __forceinline__ uint2 gdn_coefficient_pair(unsigned a, unsigned b) {
    return make_uint2(__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632));
}

__device__ __forceinline__ int gdn_key_head(int vh, int nk, int nv, bool tiled) {
    return tiled ? vh % nk : vh / (nv / nk);
}

// S[t] = D[t] S_prev + sum_j exp(logD[t] - logD[j]) k[j]^T delta[j].
// Substitution into the delta rule yields a unit lower-triangular system.
template <int DK, int Step = kGdnChunk>
__global__ void k_gdn_chunk_coefficients(
    const uint2* __restrict__ qk,
    const float* __restrict__ a, int a_stride, const float* __restrict__ b, int b_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    unsigned* __restrict__ coefficients, int M, int packed_rows, int nk, int nv, bool tiled_value_heads)
{
    constexpr int C = kGdnChunk;
    union Workspace {
        GdnBf16Matrix<C, DK> queries;
        float inverse[C][C + 8];
    };
    __shared__ Workspace scratch;
    __shared__ GdnBf16Matrix<C, DK> keys;
    __shared__ float lower[C][C + 1], decay[C], rate[C];
    __shared__ bool direct_decays;
    const int vh = blockIdx.x, kh = gdn_key_head(vh, nk, nv, tiled_value_heads), base = blockIdx.y * Step;
    const int count = min(Step, M - base);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int key_base = warp * 8;
    const int row = lane / 4, word = lane % 4;
    const bool active = key_base < count;
    const uint2* q = qk + (static_cast<int64_t>(kh) * packed_rows + base) * (DK / 2);
    const uint2* k = q + static_cast<int64_t>(nk) * packed_rows * (DK / 2);
    unsigned* coeff = coefficients + (static_cast<int64_t>(blockIdx.y) * nv + vh) * kGdnCoeffStride;
    unsigned* attention = coeff + kGdnTriangle;
    float* before = reinterpret_cast<float*>(attention + kGdnTriangle);
    float* after = before + C;

    if (warp == 0) {
        float g = 0.0f;
        if (lane < count) {
            int m = base + lane;
            g = -expf(A_log[vh]) * softplus_f(a[static_cast<int64_t>(m) * a_stride + vh] + dt_bias[vh]);
            rate[lane] = 1.0f / (1.0f + expf(-b[static_cast<int64_t>(m) * b_stride + vh]));
        }
        const float log_step = g;
        for (int step = 1; step < C; step *= 2) {
            const float prev = __shfl_up_sync(0xffffffffu, g, step);
            if (lane >= step) g += prev;
        }
        const float last = __shfl_sync(0xffffffffu, g, count - 1);
        // At this magnitude, FP32 prefix spacing can erase a measurable decay.
        const bool direct = last <= -0x1p12f;
        if (lane == 0) direct_decays = direct;
        if (lane < C) decay[lane] = direct ? log_step : g;
        float tail = 0.0f;
        if (direct) {
            for (int i = 1; i < count; ++i) {
                const float term = __shfl_sync(0xffffffffu, log_step, i);
                if (i > lane) tail += term;
            }
        } else {
            tail = last - g;
        }
        if (lane < count) {
            before[lane] = expf(g);
            after[lane] = expf(tail);
        }
    }

    float4 kk = {}, qk_dot = {};
    for (int i = tid; i < C * (DK / 2); i += blockDim.x) {
        const int t = i / (DK / 2), col = 2 * (i % (DK / 2));
        // Each short group still sees a zero-padded 16-row MMA tile.
        keys.store(t, col, t < Step ? k[i] : uint2{});
        scratch.queries.store(t, col, t < Step ? q[i] : uint2{});
    }
    __syncthreads();
    if (active) {
        #pragma unroll
        for (int d = 0; d < DK; d += 16) {
            const auto rhs = gdn_shared_b<false>(keys, d, key_base, lane);
            gdn_mma(gdn_shared_a(keys, 0, d, lane), rhs, kk);
            gdn_mma(gdn_shared_a(scratch.queries, 0, d, lane), rhs, qk_dot);
        }
        auto write = [&](int i, int j, float dot_kk, float dot_qk) {
            if (i < count && j <= i) {
                float interval = 0.0f;
                if (direct_decays) {
                    for (int t = j + 1; t <= i; ++t) interval += decay[t];
                } else {
                    interval = decay[i] - decay[j];
                }
                const float g = expf(interval);
                lower[i][j] = rate[i] * g * dot_kk;
                attention[gdn_tri_row(i) + j] = gdn_split_bf16(g * dot_qk);
            }
        };
        const int col = key_base + 2 * word;
        write(row, col, kk.x, qk_dot.x);
        write(row, col + 1, kk.y, qk_dot.y);
        write(row + 8, col, kk.z, qk_dot.z);
        write(row + 8, col + 1, kk.w, qk_dot.w);
    }
    __syncthreads();

    // Each warp solves eight columns of (I + L) X = diag(beta). Four lanes
    // split each row dot; the shared stride puts their inverse loads in separate banks.
    if (warp < C / 8) {
        const int first_col = warp * 8, col = first_col + lane % 8;
        for (int t = first_col; t < count; ++t) {
            float x = 0.0f;
            for (int j = first_col + lane / 8; j < t; j += 4) {
                if (j >= col) x = fmaf(-lower[t][j], scratch.inverse[j][col], x);
            }
            x += __shfl_xor_sync(0xffffffffu, x, 16);
            x += __shfl_xor_sync(0xffffffffu, x, 8);
            if (lane < 8 && col <= t) {
                const float entry = col == t ? rate[t] : x;
                scratch.inverse[t][col] = entry;
                coeff[gdn_tri_row(t) + col] = gdn_split_bf16(entry);
            }
            __syncwarp();
        }
    }
}

template <int DK, int V, int Threads = kGdnStateThreads, int Step = kGdnChunk>
__global__
#if __CUDACC_VER_MAJOR__ >= 13 && __CUDA_ARCH__ == 1200
__maxnreg__(DK == 128 && V == 32 ? 96 : 80)
#else
__launch_bounds__(Threads, 2)
#endif
void k_gdn_chunkwise_ssm(
    const uint2* __restrict__ qk, float* __restrict__ values_and_output,
    const unsigned* __restrict__ coefficients, float* __restrict__ ssm_state,
    int M, int packed_rows, int nk, int nv, int dv, bool tiled_value_heads)
{
    constexpr int C = kGdnChunk, ValueWarps = V / 8;
    constexpr int StateRows = Threads / 32 / ValueWarps * 16;
    static_assert(C == 16 && DK % StateRows == 0 && 2 * ValueWarps <= Threads / 32);
    // The state operands are dead before the triangular matrices are staged.
    union Workspace {
        GdnBf16Matrix<DK, V> state;
        GdnBf16Matrix<C, C> matrix[2];
    };
    __shared__ Workspace scratch;
    __shared__ GdnBf16Matrix<C, DK> keys, queries_shared;
    __shared__ GdnBf16Matrix<C, V> rhs, delta, weighted;
    __shared__ float before[C], after[C];

    const int vh = blockIdx.x, kh = gdn_key_head(vh, nk, nv, tiled_value_heads);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_base = (warp / ValueWarps) * 16, group = lane / 4;
    const int v_tile = (warp % ValueWarps) * 8, col = v_tile + 2 * (lane % 4);
    const int row = row_base + group;
    // Separate warps project Q and K over the same 16 tokens and value columns.
    const bool project_queries = row_base == 0;
    const bool project_keys = row_base == C;
    const int v_dim = nv * dv, vbase = vh * dv + blockIdx.y * V;
    float* state_head = ssm_state + static_cast<int64_t>(vh) * DK * dv + blockIdx.y * V;
    const uint2* queries = qk + static_cast<int64_t>(kh) * packed_rows * (DK / 2);
    const uint2* packed_keys = queries + static_cast<int64_t>(nk) * packed_rows * (DK / 2);

    float4 state[DK / StateRows];
    bool nonzero = false;
    #pragma unroll
    for (int tile = 0; tile < DK / StateRows; ++tile) {
        const float* p = state_head + (row + tile * StateRows) * dv + col;
        const float4 s = make_float4(p[0], p[1], p[8 * dv], p[8 * dv + 1]);
        state[tile] = s;
        nonzero |= s.x != 0.0f || s.y != 0.0f || s.z != 0.0f || s.w != 0.0f;
    }
    bool has_state = __syncthreads_or(nonzero);

    for (int base = 0; base < M; base += Step) {
        const int count = min(Step, M - base);
        const unsigned* coeff = coefficients + (static_cast<int64_t>(base / Step) * nv + vh) * kGdnCoeffStride;
        const unsigned* attention = coeff + kGdnTriangle;
        const uint2* q = queries + static_cast<int64_t>(base) * (DK / 2);
        const uint2* k = packed_keys + static_cast<int64_t>(base) * (DK / 2);
        float* y = values_and_output + static_cast<int64_t>(base) * v_dim + vbase;

        if (tid < count) {
            const float* decay = reinterpret_cast<const float*>(attention + kGdnTriangle);
            before[tid] = decay[tid];
            after[tid] = decay[C + tid];
        }
        for (int i = tid; i < C * (DK / 2); i += Threads) {
            const int r = i / (DK / 2), c = 2 * (i % (DK / 2));
            keys.store(r, c, r < Step ? k[i] : uint2{});
            // Each projection warp reads the same Q tile for its own V columns.
            if (has_state) queries_shared.store(r, c, r < Step ? q[i] : uint2{});
        }
        if (has_state) {
            #pragma unroll
            for (int tile = 0; tile < DK / StateRows; ++tile) {
                const int r = row + tile * StateRows;
                const float4 s = state[tile];
                scratch.state.split(r, col, s.x, s.y);
                scratch.state.split(r + 8, col, s.z, s.w);
            }
        }
        __syncthreads();

        auto project = [&](auto read) {
            float4 accum = {};
            #pragma unroll 1
            for (int d = 0; d < DK; d += 16) {
                const auto state_input = gdn_shared_b(scratch.state, d, v_tile, lane);
                gdn_mma(read(d), state_input, accum);
            }
            return accum;
        };
        const float4 qstate = has_state && project_queries
            ? project([&](int d) { return gdn_shared_a(queries_shared, 0, d, lane); })
            : float4{};
        if (project_keys) {
            const float4 projection = has_state ? project([&](int d) { return gdn_shared_a(keys, 0, d, lane); }) : float4{};
            auto stage_rhs = [&](int t, float x, float z) {
                if (t < count) {
                    const float* v = y + static_cast<int64_t>(t) * v_dim + col;
                    const float g = before[t];
                    rhs.split(t, col, fmaf(-g, x, v[0]), fmaf(-g, z, v[1]));
                } else {
                    rhs.store(t, col, {});
                }
            };
            stage_rhs(group, projection.x, projection.y);
            stage_rhs(group + 8, projection.z, projection.w);
        }
        if (has_state) __syncthreads();

        #pragma unroll
        for (int i = tid; i < C * (C / 2); i += Threads) {
            const int t = i / (C / 2), j = 2 * (i % (C / 2));
            const int index = gdn_tri_row(t) + j;
            uint2 lower_pair = {}, attention_pair = {};
            if (t < count && j <= t) {
                lower_pair = gdn_coefficient_pair(coeff[index], j < t ? coeff[index + 1] : 0);
                attention_pair = gdn_coefficient_pair(attention[index], j < t ? attention[index + 1] : 0);
            }
            scratch.matrix[0].store(t, j, lower_pair);
            scratch.matrix[1].store(t, j, attention_pair);
        }
        __syncthreads();

        auto product = [&](int plane, const GdnBf16Matrix<C, V>& input) {
            float4 accum = {};
            gdn_mma(gdn_shared_a(scratch.matrix[plane], 0, 0, lane),
                    gdn_shared_b(input, 0, v_tile, lane), accum);
            return accum;
        };
        if (project_queries) {
            const float4 d = product(0, rhs);
            auto stage_delta = [&](int t, float x, float z) {
                delta.split(t, col, x, z);
                if (t < count) {
                    const float g = after[t];
                    weighted.split(t, col, g * x, g * z);
                } else {
                    weighted.store(t, col, {});
                }
            };
            stage_delta(row, d.x, d.y);
            stage_delta(row + 8, d.z, d.w);
        }
        __syncthreads();

        if (project_queries) {
            const float4 local = product(1, delta);
            auto write = [&](int t, float2 intra, float2 projected) {
                if (t < count) {
                    float* out = y + static_cast<int64_t>(t) * v_dim + col;
                    const float g = before[t];
                    out[0] = fmaf(g, projected.x, intra.x);
                    out[1] = fmaf(g, projected.y, intra.y);
                }
            };
            write(row, make_float2(local.x, local.y), make_float2(qstate.x, qstate.y));
            write(row + 8, make_float2(local.z, local.w), make_float2(qstate.z, qstate.w));
        }

        const float g = before[count - 1];
        #pragma unroll
        for (int tile = 0; tile < DK / StateRows; ++tile) {
            const float4 s = state[tile];
            float4 carry = make_float4(g * s.x, g * s.y, g * s.z, g * s.w);
            gdn_mma(gdn_shared_a<true>(keys, row_base + tile * StateRows, 0, lane),
                    gdn_shared_b(weighted, 0, v_tile, lane), carry);
            state[tile] = carry;
        }
        if constexpr (Step == kGdnChunk) {
            if (base + Step < M) __syncthreads();
            has_state = true;
        } else if (base + Step < M) {
            // Match the previous per-tile prologue even for a state that
            // completely decayed to zero. This also fences shared storage.
            bool active = false;
            #pragma unroll
            for (int tile = 0; tile < DK / StateRows; ++tile) {
                const auto v = state[tile];
                active |= v.x != 0.f || v.y != 0.f || v.z != 0.f || v.w != 0.f;
            }
            has_state = __syncthreads_or(active);
        }
    }
    #pragma unroll
    for (int tile = 0; tile < DK / StateRows; ++tile) {
        float* p = state_head + (row + tile * StateRows) * dv + col;
        const float4 s = state[tile];
        p[0] = s.x;
        p[1] = s.y;
        p[8 * dv] = s.z;
        p[8 * dv + 1] = s.w;
    }
}

template <bool Aligned>
__device__ __forceinline__ float4 gdn_load4(const float* p) {
    if constexpr (Aligned) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool Aligned, typename Out>
__global__ void k_gdn_prefill_gated_rmsnorm(
    const float* __restrict__ y_raw, const float* __restrict__ z, int z_stride,
    const float* __restrict__ norm_w, Out* __restrict__ out,
    int M, int nv, int dv, float eps, bool sigmoid_gate)
{
    constexpr int ElementsPerWarp = 128;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kGdnGateWarps + threadIdx.x / 32;
    if (row >= static_cast<int64_t>(M) * nv) return;
    const int col = (threadIdx.x % 32) * 4;
    const int64_t offset = row * dv;
    const float* gate = z + (row / nv) * z_stride + (row % nv) * dv;

    float4 values[2];
    float squares = 0.0f;
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int j = col + tile * ElementsPerWarp;
        if (j < dv) {
            const float4 y = gdn_load4<Aligned>(y_raw + offset + j);
            values[tile] = y;
            squares += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        }
    }
    const float sum = __shfl_sync(0xffffffffu, warp_reduce_sum(squares), 0);
    const float inv = rsqrtf(sum / static_cast<float>(dv) + eps);

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int j = col + tile * ElementsPerWarp;
        if (j < dv) {
            const float4 y = values[tile], w = gdn_load4<Aligned>(norm_w + j), g = gdn_load4<Aligned>(gate + j);
            auto act = [sigmoid_gate](float v) { return gdn_out_gate_f(v, sigmoid_gate); };
            const float4 x = make_float4((y.x * inv * w.x) * act(g.x), (y.y * inv * w.y) * act(g.y),
                                         (y.z * inv * w.z) * act(g.z), (y.w * inv * w.w) * act(g.w));
            if constexpr (std::is_same_v<Out, BlockQ8_1>) {
                store_q8_1x4(x, out + (offset + j) / 32);
            } else {
                float* dst = out + offset + j;
                if constexpr (Aligned) {
                    *reinterpret_cast<float4*>(dst) = x;
                } else {
                    dst[0] = x.x;
                    dst[1] = x.y;
                    dst[2] = x.z;
                    dst[3] = x.w;
                }
            }
        }
    }
}
