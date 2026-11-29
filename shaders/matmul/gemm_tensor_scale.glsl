const bool AFFINE_BLOCK = FORMAT == DTYPE_Q4_K || FORMAT == DTYPE_Q5_K;
const uint AFFINE_BLOCK_SIZE = 256u;
const uint AFFINE_GROUP_SIZE = 32u;
const uint AFFINE_GROUPS = AFFINE_BLOCK_SIZE / AFFINE_GROUP_SIZE;
const uint AFFINE_STRIDE = TILE_N + 2u;
#ifdef TENSOR_GLU
const uint AFFINE_PROJECTIONS = 2u;
#else
const uint AFFINE_PROJECTIONS = 1u;
#endif

shared vec2 scales[AFFINE_STRIDE * AFFINE_GROUPS * AFFINE_PROJECTIONS];

// All K slices of a block use the same eight scale/minimum pairs.
void prepare_scales(uint n, uint k) {
    barrier();
    const uint blocks = uint(pc.K) / AFFINE_BLOCK_SIZE;
    for (uint i = gl_LocalInvocationID.x; i < TILE_N * AFFINE_PROJECTIONS; i += gl_WorkGroupSize.x) {
        const uint projection = i / TILE_N;
        const uint column = i % TILE_N;
        const uint row = n + projection * uint(pc.N) + column;
        uvec4 header = uvec4(0u);
        if (row < uint(pc.N) * AFFINE_PROJECTIONS) {
            const uint block = row * blocks + k / AFFINE_BLOCK_SIZE;
            header = weight_words[block * (BLOCK_BYTES / 16u)];
        }
        const vec2 base = unpackHalf2x16(header.x);
        for (uint group = 0u; group < AFFINE_GROUPS; ++group) {
            const uvec2 coefficients = k45_vector_scales(header.yzw, group);
            scales[(projection * AFFINE_GROUPS + group) * AFFINE_STRIDE + column] = base * vec2(coefficients);
        }
    }
    barrier();
}

vec4 decode_affine(const in uint coords[2], uint i) {
#ifdef TENSOR_GLU
    const uint projection = coords[0] / uint(pc.N);
#else
    const uint projection = 0u;
#endif
    const uint group = i / AFFINE_GROUP_SIZE;
    const vec2 coefficients = scales[(projection * AFFINE_GROUPS + group) * AFFINE_STRIDE + coords[0] % TILE_N];
    return dequantize_k45_vec4(FORMAT, packed_offset(coords), i, coefficients);
}
