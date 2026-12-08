#include "decode_jit.h"
#include "decode_primitives.h"

#include <cstddef>
#include <sstream>

namespace fusionrt::cuda_jit {
namespace {

constexpr auto geometry = R"JIT(constexpr int groups = K / 32;
constexpr int blocks = K / 256;

)JIT";

constexpr auto gemv_source = R"JIT(template<int Type, int Width, int Bytes, int OutRows = NR, int OutWarps = WARPS>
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

)JIT";

constexpr auto kernel = R"JIT(extern "C" __global__ void fusionrt_decode(const void* input, const void* weight, float* output,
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
    emit_decode_codec_defines(define);
    out << '\n' << decode_types << geometry << decode_dot_begin << decode_q6_word_load
        << decode_dot_end << gemv_source << decode_packing << kernel;
    return out.str();
}

} // namespace fusionrt::cuda_jit
