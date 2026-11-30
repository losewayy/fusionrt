float fp8_value(uint byte, bool e4m3) {
    const uint magnitude = byte & 127u, sign_bit = (byte & 128u) << 24u;
    const uint bits = e4m3 ? 3u : 2u;
    const uint exp = magnitude >> bits;
    const uint mant = magnitude & ((1u << bits) - 1u);
    if (e4m3 && magnitude == 127u) return uintBitsToFloat(sign_bit | 0x7fc00000u);
    if (!e4m3 && exp == 31u) return uintBitsToFloat(sign_bit | (mant != 0u ? 0x7fc00000u : 0x7f800000u));
    if (exp == 0u) return uintBitsToFloat(sign_bit | floatBitsToUint(float(mant) * (e4m3 ? 1.0 / 512.0 : 1.0 / 65536.0)));
    return uintBitsToFloat(sign_bit | ((127u + exp - (e4m3 ? 7u : 15u)) << 23u) | (mant << (23u - bits)));
}
