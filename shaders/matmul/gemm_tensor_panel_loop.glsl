    coopmat<ACC_TYPE, gl_ScopeWorkgroup, OUT_TILE, TOKEN_TILE, gl_MatrixUseAccumulator> acc =
        coopmat<ACC_TYPE, gl_ScopeWorkgroup, OUT_TILE, TOKEN_TILE, gl_MatrixUseAccumulator>(0.0);
#ifdef TENSOR_PANEL_AFFINE
    const uint column = gl_LocalInvocationID.x / 2u;
    const uint first_group = (gl_LocalInvocationID.x % 2u) * 4u;
    uvec4 header = read_header(n, first_block, column);
#endif
    for (uint block = first_block; block < last_block; ++block) {
#ifdef TENSOR_PANEL_AFFINE
        stage_header(header, column, first_group);
        if (block + 1u < last_block) header = read_header(n, block + 1u, column);
#endif
        [[unroll]] for (uint step = 0; step < PANEL_DEPTH / INNER_TILE; ++step) {
            uint k = block * PANEL_DEPTH + step * INNER_TILE;
            coopmat<float16_t, gl_ScopeWorkgroup, OUT_TILE, INNER_TILE, gl_MatrixUseA> a;
            coopmat<float16_t, gl_ScopeWorkgroup, INNER_TILE, TOKEN_TILE, gl_MatrixUseB> b;
            coopMatLoadTensorNV(a, w, 0, sliceTensorLayoutNV(a_layout, n, OUT_TILE, k, INNER_TILE), convert1, convert4);
            coopMatLoadTensorNV(b, x, 0, sliceTensorLayoutNV(b_layout, m, TOKEN_TILE, k, INNER_TILE), transpose);
            acc = coopMatMulAdd(a, b, acc);
        }
    }
