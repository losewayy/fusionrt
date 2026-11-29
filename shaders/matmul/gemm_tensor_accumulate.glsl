coopmat<ACC_TYPE, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> sum =
    coopmat<ACC_TYPE, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator>(ACC_TYPE(0.0));
#ifdef TENSOR_GLU
coopmat<ACC_TYPE, gl_ScopeWorkgroup, TILE_N, TILE_M, gl_MatrixUseAccumulator> up = sum;
#endif
for (uint k = 0u; k < uint(pc.K); k += TILE_K) {
#ifndef TENSOR_BFLOAT16
    if (AFFINE_BLOCK && k % AFFINE_BLOCK_SIZE == 0u) prepare_scales(n, k);
#endif
    coopmat<MATMUL_OPERAND, gl_ScopeWorkgroup, TILE_N, TILE_K, gl_MatrixUseA> a;
#ifdef TENSOR_BFLOAT16
    coopMatLoadTensorNV(a, w, 0, sliceTensorLayoutNV(weights, n, TILE_N, k, TILE_K));
#else
    coopMatLoadTensorNV(a, w, 0, sliceTensorLayoutNV(weights, n, TILE_N, k, TILE_K),
                        decode_weight, decode_weight4);
#endif
    coopmat<float, gl_ScopeWorkgroup, TILE_K, TILE_M, gl_MatrixUseAccumulator> activation;
    coopMatLoadTensorNV(activation, x, 0, sliceTensorLayoutNV(input_layout, m, TILE_M, k, TILE_K), transpose_view);
    coopmat<MATMUL_OPERAND, gl_ScopeWorkgroup, TILE_K, TILE_M, gl_MatrixUseB> b =
        coopmat<MATMUL_OPERAND, gl_ScopeWorkgroup, TILE_K, TILE_M, gl_MatrixUseB>(activation);
    sum = coopMatMulAdd(a, b, sum);
#ifdef TENSOR_GLU
    coopMatLoadTensorNV(a, w, 0, sliceTensorLayoutNV(weights, n + pc.N, TILE_N, k, TILE_K),
                        decode_weight, decode_weight4);
    up = coopMatMulAdd(a, b, up);
#endif
}
