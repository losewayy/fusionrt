vec4 gelu_tanh(vec4 x) {
    vec4 arg = 0.7978845608028654 * x * (1.0 + 0.044715 * x * x);
    return (0.5 * x) * (1.0 + tanh(clamp(arg, -10.0, 10.0)));
}

float silu(float x) {
    return x / (1.0 + exp(-x));
}
