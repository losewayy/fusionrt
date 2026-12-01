// E5M2 is the high byte of binary16. E4M3 can use the same unpack with
// a bias correction; the half subnormals are exactly the E4M3 subnormals.
vec4 fp8_unpack4(uint word, bool e4m3) {
    if (!e4m3) {
        uint lo = (word & 0xffu) << 8u | (word & 0xff00u) << 16u;
        uint hi = ((word >> 8u) & 0xff00u) | (word & 0xff000000u);
        return vec4(unpackHalf2x16(lo), unpackHalf2x16(hi));
    }
    uint mag = word & 0x7f7f7f7fu;
    uint lo = (mag & 0x7fu) << 7u | (mag & 0x7f00u) << 15u;
    uint hi = ((mag >> 9u) & 0x3f80u) | ((mag & 0x7f000000u) >> 1u);
    vec4 v = 256.0 * vec4(unpackHalf2x16(lo), unpackHalf2x16(hi));
    uvec4 bits = mix(floatBitsToUint(v), uvec4(0x7fc00000u),
                     equal((uvec4(mag) >> uvec4(0u, 8u, 16u, 24u)) & 127u, uvec4(127u)));
    return uintBitsToFloat(bits | ((uvec4(word) << uvec4(24u, 16u, 8u, 0u)) & 0x80000000u));
}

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
