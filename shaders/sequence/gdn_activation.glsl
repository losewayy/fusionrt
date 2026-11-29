float softplus(float x) {
    if (x > 20.0) return x;
    const float e = exp(x);
    const float u = 1.0 + e;
    // Recover the precision lost when adding a small e to 1.
    return u == 1.0 ? e : log(u) * (e / (u - 1.0));
}
