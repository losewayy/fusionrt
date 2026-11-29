#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_NV_cooperative_matrix2 : require
#ifdef TENSOR_BFLOAT16
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_bfloat16 : require
#define MATMUL_OPERAND bfloat16_t
#else
#extension GL_NV_cooperative_matrix_decode_vector : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#define MATMUL_OPERAND float16_t
#endif

layout(local_size_x = TENSOR_THREADS) in;
layout(std430, binding = 0) readonly buffer X { float x[]; };
#ifdef TENSOR_BFLOAT16
layout(std430, binding = 1) readonly buffer W { bfloat16_t w[]; };
#else
layout(std430, binding = 1) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer WeightHeaders { uvec4 weight_words[]; };
#endif
layout(std430, binding = 2) writeonly buffer Y { float y[]; };

layout(push_constant) uniform Push { int M; int N; int K; int dtype; } pc;
#ifndef TENSOR_BFLOAT16
layout(constant_id = 0) const uint CONFIG = 18u * 256u + 4u;
const int FORMAT = int(CONFIG & 255u);
const uint BLOCK_BYTES = (CONFIG >> 8u) & 65535u;

#define FUSIONRT_MAINLINE_ONLY
#define FUSIONRT_KBLOCK_VECTOR_HEADER
#include "../epilogue/codec_common.glsl"

#ifdef TENSOR_GLU
#include "../epilogue/activation.glsl"

float apply_glu(const in uint row, const in uint col, const in float gate, const in float up) {
    const bool geglu = (CONFIG & 0x80000000u) != 0u;
    return (geglu ? gelu_tanh(vec4(gate)).x : silu(gate)) * up;
}
#endif

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer PackedBlock { uint8_t data[BLOCK_BYTES]; };

uint packed_offset(const in uint coords[2]) {
    uint blocks_per_row = uint(pc.K) / weight_block_layout(FORMAT).x;
    return (coords[0] * blocks_per_row + coords[1]) * BLOCK_BYTES;
}

#include "gemm_tensor_scale.glsl"

float16_t decode_weight(const in PackedBlock block, const in uint coords[2], const in uint inner[2]) {
    if (AFFINE_BLOCK) return float16_t(decode_affine(coords, inner[1] & ~3u)[inner[1] % 4u]);
    return float16_t(dequantize_mainline(FORMAT, packed_offset(coords), inner[1]));
}

f16vec4 decode_weight4(const in PackedBlock block, const in uint coords[2], const in uint inner[2]) {
    if (AFFINE_BLOCK) return f16vec4(decode_affine(coords, inner[1]));
    return f16vec4(dequantize_adjacent4(FORMAT, packed_offset(coords), inner[1]));
}
#endif

#ifdef TENSOR_CHECKED_FP16
float16_t nonfinite_reduce(const in float16_t a, const in float16_t b) {
    return isinf(float(a)) || isnan(float(a)) || isinf(float(b)) || isnan(float(b))
        ? float16_t(uintBitsToFloat(0x7f800000u)) : float16_t(0.0);
}

bool all_finite(const in coopmat<float16_t, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> a) {
    coopmat<float16_t, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> reduced;
    coopMatReduceNV(reduced, a, gl_CooperativeMatrixReduceRowAndColumnNV, nonfinite_reduce);
    return !isinf(float(reduced[0]));
}
#endif

void main() {
    uint n = gl_WorkGroupID.x * TILE_N;
    uint m = gl_WorkGroupID.y * TILE_M;
    const int clamp = TENSOR_CLAMP;
    tensorLayoutNV<2, clamp> weights = createTensorLayoutNV(2, clamp);
#ifndef TENSOR_BFLOAT16
    uvec2 block = weight_block_layout(FORMAT);
    weights = setTensorLayoutBlockSizeNV(weights, 1, block.x);
#endif
#ifdef TENSOR_GLU
    weights = setTensorLayoutDimensionNV(weights, 2 * pc.N, pc.K);
#else
    weights = setTensorLayoutDimensionNV(weights, pc.N, pc.K);
#endif
    tensorLayoutNV<2, clamp> input_layout = createTensorLayoutNV(2, clamp);
    input_layout = setTensorLayoutDimensionNV(input_layout, pc.M, pc.K);
    tensorLayoutNV<2, clamp> output_layout = createTensorLayoutNV(2, clamp);
    output_layout = setTensorLayoutDimensionNV(output_layout, pc.M, pc.N);
    tensorViewNV<2, false, 1, 0> transpose_view = createTensorViewNV(2, false, 1, 0);

#ifdef TENSOR_CHECKED_FP16
    {
#define ACC_TYPE float16_t
#include "gemm_tensor_accumulate.glsl"
#undef ACC_TYPE
        bool finite = all_finite(sum);
#ifdef TENSOR_GLU
        finite = all_finite(up) && finite;
#endif
        // Recompute the tile in FP32 on overflow to preserve the output range.
        if (finite) {
            coopmat<float, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> sum32 =
                coopmat<float, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator>(sum);
#ifdef TENSOR_GLU
            coopmat<float, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> up32 =
                coopmat<float, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator>(up);
            coopMatPerElementNV(sum32, sum32, apply_glu, up32);
#endif
            coopMatStoreTensorNV(sum32, y, 0, sliceTensorLayoutNV(output_layout, m, TILE_M, n, TILE_N), transpose_view);
            return;
        }
    }
#endif
#define ACC_TYPE float
#include "gemm_tensor_accumulate.glsl"
#undef ACC_TYPE
#ifdef TENSOR_GLU
    coopMatPerElementNV(sum, sum, apply_glu, up);
#endif
    coopMatStoreTensorNV(sum, y, 0, sliceTensorLayoutNV(output_layout, m, TILE_M, n, TILE_N), transpose_view);
}
