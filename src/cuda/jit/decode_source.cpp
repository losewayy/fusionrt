#include "decode_jit.h"

#include <cstddef>
#include <sstream>

namespace fusionrt::cuda_jit {
namespace {

constexpr auto source = R"JIT(
using U8 = unsigned char;
using U16 = unsigned short;
using U32 = unsigned int;
using U64 = unsigned long long;
struct __align__(16) Q8 {
    int qs[8];
    float d, sl, sh, sa;
};
static_assert(sizeof(Q8) == ACT_BYTES, "Q8_1 ABI");
struct __align__(16) W4 { U32 w[4]; };
constexpr unsigned mask = 0xffffffffu;
constexpr U32 nibbles = 0x0f0f0f0fu;
constexpr U32 high2 = 0x03030303u;
constexpr int groups = K / 32;
constexpr int blocks = K / 256;

__device__ __forceinline__ float half(const U8* p) {
    float result;
    U16 bits = *reinterpret_cast<const U16*>(p);
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
    return result;
}

__device__ __forceinline__ W4 aligned_words(const U8* p) {
    return *reinterpret_cast<const W4*>(p);
}

__device__ __forceinline__ W4 words2(const U8* p) {
    const U64 address = reinterpret_cast<U64>(p);
    const auto* aligned = reinterpret_cast<const U32*>(address & ~3ull);
    const unsigned shift = (address & 2) * 8;
    W4 result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) result.w[i] = __funnelshift_r(aligned[i], aligned[i+1], shift);
    return result;
}

// Runtime format IDs and field offsets are emitted from the host codec ABI.
template<int Type>
__device__ __forceinline__ float dot(const U8* w, int sub, const Q8& x) {
    W4 low, high;
    if constexpr (Type == Q8A) {
        low = aligned_words(w + Q8A_qs + 32 * sub);
        high = aligned_words(w + Q8A_qs + 32 * sub + 16);
    } else if constexpr (Type == Q6K || Type == Q6A) {
        W4 lo, hi, top;
        int low_shift_a, low_shift_b, high_shift_a, high_shift_b;
        if constexpr (Type == Q6K) {
            const int part = sub % 4;
            const U8* ql = w + Q6K_ql + sub / 4 * 64 + part % 2 * 32;
            lo = words2(ql);
            hi = words2(ql + 16);
            top = words2(w + Q6K_qh + sub / 4 * 32);
            low_shift_a = low_shift_b = (part / 2) * 4;
            high_shift_a = high_shift_b = part * 2;
        } else {
            lo = hi = aligned_words(w + Q6A_ql + sub * 16);
            top = aligned_words(w + Q6A_qh + sub / 2 * 16);
            low_shift_a = 0;
            low_shift_b = 4;
            high_shift_a = (sub % 2) * 4;
            high_shift_b = high_shift_a + 2;
        }
        W4 top_hi = top;
        if constexpr (Type == Q6K) top_hi = words2(w + Q6K_qh + sub / 4 * 32 + 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            low.w[i] = ((lo.w[i] >> low_shift_a) & nibbles) | (((top.w[i] >> high_shift_a) & high2) << 4);
            high.w[i] = ((hi.w[i] >> low_shift_b) & nibbles) | (((top_hi.w[i] >> high_shift_b) & high2) << 4);
        }
    } else {
        if constexpr (Type == Q4K) {
            const U8* p = w + Q4K_qs + sub / 2 * 32;
            low = aligned_words(p);
            high = aligned_words(p + 16);
        } else {
            low = high = aligned_words(w + (Type == Q4KA ? Q4KA_q : Q4A_qs) + sub * 16);
        }
        const int shift = Type == Q4K ? (sub % 2) * 4 : 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            low.w[i] = (low.w[i] >> shift) & nibbles;
            high.w[i] = (high.w[i] >> (Type == Q4K ? shift : 4)) & nibbles;
        }
    }
    int l = 0, h = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        l = __dp4a(int(low.w[i]), x.qs[i], l);
        h = __dp4a(int(high.w[i]), x.qs[i + 4], h);
    }
    if constexpr (Type == Q6K || Type == Q6A) {
        const auto* scales = reinterpret_cast<const signed char*>(w + (Type == Q6K ? Q6K_scales : Q6A_scale));
        const float d = half(w + (Type == Q6K ? Q6K_d : Q6A_d));
        return d * (float(scales[2 * sub]) * (x.d * l - 32.f * x.sl) +
                    float(scales[2 * sub + 1]) * (x.d * h - 32.f * x.sh));
    }
    if constexpr (Type == Q8A) return half(w + Q8A_d + 2 * sub) * x.d * (l + h);
    if constexpr (Type == Q4A) return half(w + Q4A_d + 2 * sub) * (x.d * (l + h) - 8.f * x.sa);
    unsigned scale = 0, min = 0;
    if constexpr (Type == Q4KA) {
        const U8* s = w + Q4KA_scales;
        const int i = sub + sub / 2;
        const unsigned factor = (unsigned(s[i]) | (unsigned(s[i + 1]) << 8)) >> ((sub & 1) * 4);
        scale = factor & 63;
        min = (factor >> 6) & 63;
    } else {
        const U8* s = w + Q4K_scales;
        if (sub < 4) {
            scale = s[sub] & 63;
            min = s[sub + 4] & 63;
        } else {
            const unsigned low = s[sub + 4];
            scale = (low & 15) | ((s[sub - 4] >> 6) << 4);
            min = (low >> 4) | ((s[sub] >> 6) << 4);
        }
    }
    const float d = half(w + (Type == Q4KA ? Q4KA_d : Q4K_d)) * scale;
    const float dm = half(w + (Type == Q4KA ? Q4KA_dmin : Q4K_dmin)) * min;
    return d * x.d * (l + h) - dm * x.sa;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset; offset /= 2) v += __shfl_down_sync(mask, v, offset);
    return v;
}

template<int Type, int Width, int Bytes, int OutRows = NR, int OutWarps = WARPS>
__device__ __forceinline__ void gemv(const Q8* x, const void* weight, float* y, unsigned cta) {
    const int row = (cta * OutWarps + threadIdx.x / 32) * OutRows;
    if (row >= Width || threadIdx.x >= OutWarps * 32) return;
    const auto* w = static_cast<const U8*>(weight) + U64(row) * blocks * Bytes;
    const int lane = threadIdx.x & 31;
    float acc[OutRows]{};
    #pragma unroll 2
    for (int b = lane; b < groups; b += 32) {
        const Q8 activation = x[b];
        #pragma unroll
        for (int row_offset = 0; row_offset < OutRows; ++row_offset) {
            if (row_offset == 0 || row + row_offset < Width)
                acc[row_offset] += dot<Type>(w + (row_offset * blocks + b / 8) * Bytes, b % 8, activation);
        }
    }
    #pragma unroll
    for (int r = 0; r < OutRows; ++r) {
        const float total = warp_sum(acc[r]);
        if (lane == 0 && row + r < Width) y[row + r] = total;
    }
}

__device__ __forceinline__ int pack_byte(int q) { return q & 255; }

__device__ __forceinline__ void pack_scalar(float v, Q8& block) {
    const int lane = threadIdx.x & 31;
    const float amax = __int_as_float(__reduce_max_sync(mask, __float_as_int(fabsf(v))));
    const int q = __float2int_rn(v * (amax > 0.f ? __fdividef(127.f, amax) : 0.f));
    const int b = pack_byte(q);
    const unsigned q1 = __shfl_down_sync(mask, b, 1);
    const unsigned q2 = __shfl_down_sync(mask, b, 2);
    const unsigned q3 = __shfl_down_sync(mask, b, 3);
    if ((lane & 3) == 0) block.qs[lane / 4] = b | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const int half_sum = __reduce_add_sync(0xffffu << (lane & 16), q);
    const int high_sum = __shfl_sync(mask, half_sum, 16);
    if (lane == 0) {
        const float d = amax * (1.f / 127.f);
        block.d = d;
        block.sl = d * half_sum;
        block.sh = d * high_sum;
        block.sa = d * (half_sum + high_sum);
    }
}

__device__ __forceinline__ void pack_four(const float (&v)[4], Q8& block) {
    const int lane = threadIdx.x & 31;
    const unsigned group = 0xffu << (lane & ~7);
    int local_max = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) local_max = max(local_max, __float_as_int(fabsf(v[i])));
    const float amax = __int_as_float(__reduce_max_sync(group, local_max));
    const float mul = amax > 0.f ? __fdividef(127.f, amax) : 0.f;
    unsigned packed = 0;
    int local_sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = __float2int_rn(v[i] * mul);
        packed |= unsigned(pack_byte(q)) << (i * 8);
        local_sum += q;
    }
    block.qs[lane & 7] = packed;
    const int sum = __reduce_add_sync(0xfu << (lane & ~3), local_sum);
    const int hi = __shfl_sync(group, sum, (lane & ~7) + 4);
    if ((lane & 7) == 0) {
        const float d = amax * (1.f / 127.f);
        block.d = d;
        block.sl = d * sum;
        block.sh = d * hi;
        block.sa = d * (sum + hi);
    }
}

extern "C" __global__ void fusionrt_decode(const void* input, const void* weight, float* output,
    const float* residual, const float* norm, float* residual_out, float eps,
    const void* secondary_weight, float* secondary_out, Q8* test_q8) {
    if constexpr (MODE == PAIR) {
        constexpr unsigned first_grid = (N - 1) / (WARPS * NR) + 1;
        if (blockIdx.x < first_grid) gemv<TYPE, N, WEIGHT_BYTES>(static_cast<const Q8*>(input), weight, output, blockIdx.x);
        else gemv<Q8A, SECONDARY_N, Q8A_BYTES>(static_cast<const Q8*>(input), secondary_weight, secondary_out, blockIdx.x - first_grid);
    } else if constexpr (MODE == GEMV) {
        gemv<TYPE, N, WEIGHT_BYTES>(static_cast<const Q8*>(input), weight, output, blockIdx.x);
    } else {
        extern __shared__ Q8 packed[];
        const auto* x = static_cast<const float*>(input);
        const int tid = threadIdx.x;
        if constexpr (MODE == NORM || MODE == ADD_NORM) {
            // Process the reference's logical warps in batches. Every physical
            // warp still handles GEMV work; no extra threads are launched.
            constexpr int rms_threads = K < 1024 ? K : 1024;
            __shared__ float reduction[rms_threads / 32];
            for (int logical = tid; logical < rms_threads; logical += WARPS * 32) {
                float sq = 0.f;
                for (int c = logical; c < K; c += rms_threads) {
                    const float v = MODE == ADD_NORM ? x[c] + residual[c] : x[c];
                    sq += v * v;
                    if (MODE == ADD_NORM && blockIdx.x == 0 && residual_out) residual_out[c] = v;
                }
                const float warp = warp_sum(sq);
                if ((tid & 31) == 0) reduction[logical / 32] = warp;
            }
            __syncthreads();
            if (tid < 32) {
                const float total = warp_sum(tid < rms_threads / 32 ? reduction[tid] : 0.f);
                if (tid == 0) reduction[0] = rsqrtf(__fdiv_rn(total, float(K)) + eps);
            }
            __syncthreads();
            const float inv = reduction[0];
            for (int c = tid; c < K; c += WARPS * 32) {
                const float v = MODE == ADD_NORM ? x[c] + residual[c] : x[c];
                pack_scalar(v * inv * norm[c], packed[c / 32]);
            }
        } else {
            for (int i = tid; i < K / 4; i += WARPS * 32) {
                float values[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = x[4 * i + j], u = x[K + 4 * i + j];
                    if constexpr (MODE == GEGLU)
                        values[j] = (0.5f * g) * (1.f + tanhf(0.7978845608028654f * g * (1.f + 0.044715f * g * g))) * u;
                    else values[j] = (g / (1.f + expf(-g))) * u;
                }
                pack_four(values, packed[i / 8]);
            }
        }
        __syncthreads();
        if (test_q8 && blockIdx.x == 0) {
            for (int i = tid; i < groups; i += WARPS * 32) test_q8[i] = packed[i];
        }
        gemv<TYPE, N, WEIGHT_BYTES>(packed, weight, output, blockIdx.x);
    }
}
)JIT";

} // namespace

std::string decode_source(DecodeSpec s) {
    std::ostringstream out;
    const auto define = [&](const char* name, auto value) { out << "#define " << name << ' ' << value << '\n'; };
    define("MODE", static_cast<int>(s.op));
    define("TYPE", static_cast<int>(s.dtype));
    define("N", s.n);
    define("K", s.k);
    define("SECONDARY_N", s.secondary_n);
    define("WARPS", s.warps);
    define("NR", s.rows);
    define("ACT_BYTES", sizeof(BlockQ8_1));
    define("WEIGHT_BYTES", row_nbytes(s.dtype, 256));
    define("Q8A_BYTES", sizeof(BlockQ8_A));
#define OP(name, value) define(#name, static_cast<int>(DecodeOp::value))
    OP(NORM, norm); OP(ADD_NORM, add_norm); OP(GEGLU, geglu); OP(GEMV, gemv); OP(PAIR, pair);
#undef OP
#define TYPE_ID(name, value) define(#name, static_cast<int>(DType::value))
    TYPE_ID(Q4K, Q4_K); TYPE_ID(Q4KA, Q4_KA); TYPE_ID(Q4A, Q4_A);
    TYPE_ID(Q6K, Q6_K); TYPE_ID(Q6A, Q6_A); TYPE_ID(Q8A, Q8_A);
#undef TYPE_ID
#define FIELD(name, type, field) define(#name "_" #field, offsetof(type, field))
    FIELD(Q4K, BlockQ4_K, qs); FIELD(Q4K, BlockQ4_K, scales); FIELD(Q4K, BlockQ4_K, d); FIELD(Q4K, BlockQ4_K, dmin);
    FIELD(Q4KA, BlockQ4_KA, q); FIELD(Q4KA, BlockQ4_KA, scales); FIELD(Q4KA, BlockQ4_KA, d); FIELD(Q4KA, BlockQ4_KA, dmin);
    FIELD(Q4A, BlockQ4_A, qs); FIELD(Q4A, BlockQ4_A, d);
    FIELD(Q6K, BlockQ6_K, ql); FIELD(Q6K, BlockQ6_K, qh); FIELD(Q6K, BlockQ6_K, scales); FIELD(Q6K, BlockQ6_K, d);
    FIELD(Q6A, BlockQ6_A, ql); FIELD(Q6A, BlockQ6_A, qh); FIELD(Q6A, BlockQ6_A, scale); FIELD(Q6A, BlockQ6_A, d);
    FIELD(Q8A, BlockQ8_A, qs); FIELD(Q8A, BlockQ8_A, d);
#undef FIELD
    out << source;
    return out.str();
}

} // namespace fusionrt::cuda_jit
