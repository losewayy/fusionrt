#extension GL_KHR_shader_subgroup_arithmetic : enable

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer XBuf { float x[]; };
layout(std430, binding = 1) readonly buffer WBuf { float w[]; };
#ifdef FUSIONRT_NORM_FP16
layout(std430, binding = 2) writeonly buffer YBuf { uint packed[]; };
#else
layout(std430, binding = 2) writeonly buffer YBuf { float y[]; };
#endif

#ifdef FUSIONRT_RESIDUAL_NORM
layout(std430, binding = 3) readonly buffer Residual { float residual[]; };
#endif

layout(push_constant) uniform Params {
    int rows;
    int cols;
    float eps;
#ifdef FUSIONRT_RESIDUAL_NORM
    float scale;
#endif
};

shared float smem[32];

void main() {
    uint row = gl_WorkGroupID.x;
    if (int(row) >= rows) return;
    uint tid = gl_LocalInvocationID.x;

    float sq = 0.0;
    for (int c = int(tid); c < cols; c += 256) {
        float v = x[int(row) * cols + c];
        sq += v * v;
    }
    float sg_sum = subgroupAdd(sq);
    if (subgroupElect()) {
        smem[gl_SubgroupID] = sg_sum;
    }
    barrier();

    if (gl_SubgroupID == 0) {
        float val = (gl_SubgroupInvocationID < gl_NumSubgroups) ? smem[gl_SubgroupInvocationID] : 0.0;
        float tot = subgroupAdd(val);
        if (subgroupElect()) {
            smem[0] = inversesqrt(tot / float(cols) + eps);
        }
    }
    barrier();

    float inv_rms = smem[0];
#ifdef FUSIONRT_NORM_FP16
    for (int pair = int(tid); pair < cols / 2; pair += 256) {
        const int col = pair * 2;
        const int index = int(row) * cols + col;
        const vec2 value = vec2(x[index], x[index + 1]) * inv_rms * vec2(w[col], w[col + 1]);
        packed[index / 2] = packHalf2x16(value);
    }
#else
    for (int c = int(tid); c < cols; c += 256) {
        int index = int(row) * cols + c;
#ifdef FUSIONRT_RESIDUAL_NORM
        precise float normalized = x[index] * inv_rms * w[c];
        y[index] = scale == 1.0 ? residual[index] + normalized :
                   residual[index] * scale + normalized * scale;
#else
        y[index] = x[index] * inv_rms * w[c];
#endif
    }
#endif
}
