#pragma once

// PTQ bytes store five digits in base three. Multiplication advances the
// remainder and places the next digit in the high byte of each 16-bit lane.
struct PtqDigits {
    unsigned lo, hi;

    __device__ __forceinline__ unsigned next() {
        const unsigned l = lo * 3, h = hi * 3;
        lo = l & 0x00ff00ffu;
        hi = h & 0x00ff00ffu;
        return __byte_perm(l, h, 0x7531);
    }
};

__device__ __forceinline__ PtqDigits ptq_digits(unsigned packed, unsigned factor = 1) {
    return {__byte_perm(packed, 0, 0x4140) * factor & 0x00ff00ffu,
            __byte_perm(packed, 0, 0x4342) * factor & 0x00ff00ffu};
}

__device__ __forceinline__ int dot_ptq_digits(unsigned w, int x, int acc) {
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(w), "r"(x));
    return acc;
}

// Four lanes share each packed block; each lane consumes two words per K32.
template<int Sub>
__device__ __forceinline__ uint2 ptq_next_words(PtqDigits& primary, PtqDigits& secondary,
                                                unsigned packed_tail, int word) {
    if constexpr (Sub < 2) {
        const unsigned u = primary.next();
        return {u, primary.next()};
    } else if constexpr (Sub == 2) {
        const unsigned u = primary.next(), v = secondary.next();
        secondary.next();
        return {u, v};
    } else {
        const unsigned u = secondary.next();
        if (word < 2) {
            secondary.next();
            return {u, secondary.next()};
        }
        auto tail = ptq_digits(packed_tail, word == 2 ? 1 : 9);
        const unsigned first = tail.next(), second = tail.next();
        return {u, (first & 0xffffu) | (second << 16)};
    }
}

__device__ __forceinline__ int signed_ptq_word(unsigned q) {
    return static_cast<int>((q + 0x7f7f7f7fu) ^ 0x80808080u);
}
