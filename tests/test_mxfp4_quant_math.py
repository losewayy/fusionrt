"""CPU-only exact arithmetic reference for the SM120 block-scale MMA contract.

Run directly with Python 3. Models encoded operands, register/scale routing and
mathematical dot products, not an undocumented tensor core reduction order.
"""
from bisect import bisect_left
from fractions import Fraction as F
import unittest


def pow2(n):
    return F(1 << n) if n >= 0 else F(1, 1 << -n)


FP4 = [F(i, 2) for i in (0, 1, 2, 3, 4, 6, 8, 12)]
FP8 = [F(i, 512) for i in range(8)] + [
    F(8 + (i & 7), 8) * pow2((i >> 3) - 7) for i in range(8, 127)
]


def encode(block, grid, e=None):
    """Smallest valid UE8M0 scale (unless supplied), then RNE + SATFINITE."""
    if e is None:
        amax = max(map(abs, block))
        if amax == 0:
            return 127, [0] * 32
        exponents = [grid[-1] * pow2(e - 127) for e in range(255)]
        e = min(254, bisect_left(exponents, amax))
    scale = pow2(e - 127)
    sign_bit = 8 if grid is FP4 else 128
    quantized = []
    for x in block:
        v = abs(x) / scale
        i = bisect_left(grid, v)
        candidates = range(max(0, i - 1), min(len(grid), i + 1))
        code = min(candidates, key=lambda j: (abs(v - grid[j]), j % 2))
        quantized.append(code | (sign_bit if x < 0 else 0))
    return e, quantized


def decode(e, code, grid):
    sign_bit = 8 if grid is FP4 else 128
    return (-1 if code & sign_bit else 1) * grid[code & (sign_bit - 1)] * pow2(e - 127)


def exact_dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def pack_fp4(codes):
    return [sum(codes[k + i] << (4 * i) for i in range(8)) for k in range(0, 32, 8)]


def pack_gguf(block):
    def compact(v):
        v &= 0x0f0f0f0f
        v = (v | (v >> 4)) & 0x00ff00ff
        return (v | (v >> 8)) & 0xffff

    out = [0] * 4
    for w in range(2):
        a = int.from_bytes(block[1 + 8*w:5 + 8*w], 'little')
        b = int.from_bytes(block[5 + 8*w:9 + 8*w], 'little')
        out[w] = compact(a) | compact(b) << 16
        out[w + 2] = compact(a >> 4) | compact(b >> 4) << 16
    return out


class BlockScaleMmaTest(unittest.TestCase):
    def test_e4m3_can_reverse_top1_without_any_accumulation_error(self):
        # Q8_1 quantization of this F32 block has d=1 and is exact.
        x = [127, 123, 120, 2] + [0] * 28
        selectors = [[0, 1, 0, 0] + [0] * 28, [0, 0, 1, 1] + [0] * 28]
        e, payload = encode(x, FP8)
        self.assertEqual(e, 126)
        x8 = [decode(e, c, FP8) for c in payload]
        self.assertEqual(x8[:4], [128, 120, 120, 2])
        self.assertEqual([exact_dot(x, w) for w in selectors], [123, 122])
        self.assertEqual([exact_dot(x8, w) for w in selectors], [120, 122])
        # A floor-based exponent that clips amax, or a coarser scale in
        # the normal range, still reverses this ranking.
        for e in (125, 127, 128):
            _, payload = encode(x, FP8, e)
            dx = [decode(e, c, FP8) for c in payload]
            self.assertLess(exact_dot(dx, selectors[0]), exact_dot(dx, selectors[1]))
        # An odd significand of 123 needs 7 bits, including the leading 1.
        self.assertFalse(any(decode(e, c, FP8) == 123 for e in range(255) for c in range(127)))

    def test_fp4_can_reverse_top1_without_any_accumulation_error(self):
        x = [127, 111, 93, 33] + [0] * 28
        selectors = [[0, 1, 0, 0] + [0] * 28, [0, 0, 1, F(1, 2)] + [0] * 28]
        e, payload = encode(x, FP4)
        self.assertEqual(e, 132)
        x4 = [decode(e, c, FP4) for c in payload]
        self.assertEqual([exact_dot(x, w) for w in selectors], [111, F(219, 2)])
        self.assertEqual([exact_dot(x4, w) for w in selectors], [96, 112])

    def test_scales_saturation_and_ties(self):
        for amax, expected in [(pow2(-128), 0), (6*pow2(-127), 0), (7*pow2(-127), 1),
                               (pow2(128), 253), (6*pow2(126), 253), (pow2(129), 254),
                               (pow2(135), 254)]:
            self.assertEqual(encode([amax] + [0]*31, FP4)[0], expected)
        for lo, hi in zip(range(7), range(1, 8)):
            z = (FP4[lo] + FP4[hi]) / 2
            e, values = encode([6, z, -z] + [0]*29, FP4)
            self.assertEqual((e, values[:3]), (127, [7, hi if lo % 2 else lo, (hi if lo % 2 else lo) + 8]))
        # Q8 values can be recovered exactly with two E4M3 terms, unlike one.
        for q in range(-128, 128):
            e, a = encode([127, q] + [0]*30, FP8)
            hi = decode(e, a[1], FP8)
            e, b = encode([127, q - hi] + [0]*30, FP8)
            self.assertEqual(hi + decode(e, b[1], FP8), q)

    def test_paired_panel_padding_is_row_local(self):
        for rows in range(1, 18):
            for blocks in (1, 2, 3, 6, 7):
                groups = (blocks + 1) // 2
                flat = [(r, b) for r in range(rows) for b in range(blocks)]
                pairs = []
                for p in range(rows * groups):
                    row = p // groups
                    src = 2*p - (row if blocks % 2 else 0)
                    high = not (blocks % 2 and p % groups == groups - 1)
                    pairs.append((flat[src], flat[src+1] if high else None))
                for r in range(rows):
                    packed = [b for pair in pairs[r*groups:(r+1)*groups] for b in pair]
                    self.assertEqual(packed[:blocks], [(r, b) for b in range(blocks)])
                    self.assertEqual(packed[blocks:], [None] if blocks % 2 else [])

    def test_ldmatrix_and_2x_selector_layout(self):
        # Different tagged operands and exponents in both K32 halves. Model
        # ldmatrix x4/x2 first; invert with PTX m16n8k64 mappings, not row reads.
        x = [[encode([F((3*m + 7*t + k) % 17 - 8, 2) * pow2((m + 2*t) % 7) for k in range(32)], FP4)
              for t in range(2)] for m in range(16)]
        w = [[(121 + (n + 3*t) % 9, [(n*11 + t*3 + k*5 + (k//8)*3) % 16 for k in range(32)])
              for t in range(2)] for n in range(8)]
        ap = [sum((pack_fp4(c) for _, c in row), []) for row in x]
        bp = [sum((pack_gguf(bytes([e] + [c[i] | c[i+16] << 4 for i in range(16)]))
                   for e, c in row), []) for row in w]
        sa = [sum(x[(lane//4) + (lane%2)*8][t][0] << (8*t) for t in range(2)) for lane in range(32)]
        sb = [sum(w[lane//4][t][0] << (8*t) for t in range(2)) for lane in range(32)]
        ma, mb = [[None]*64 for _ in range(16)], [[None]*64 for _ in range(8)]
        for lane in range(32):
            g, word = divmod(lane, 4)
            # r*8+g contributes the row address of row g in matrix r;
            # ldmatrix returns the word-th 32 bits from that row to this lane.
            for r in range(4):
                addr = r*8 + g
                reg = ap[addr%16][4*(addr//16) + word]
                for i in range(8):
                    k = 8*word + i + 32*(r//2)
                    row = g + 8*(r%2)
                    exp = (sa[4*g + (r%2)] >> (8*(k//32))) & 255
                    ma[row][k] = decode(exp, (reg >> (4*i)) & 15, FP4)
            for r in range(2):
                addr = r*8 + g
                reg = bp[addr%8][4*(addr//8) + word]
                for i in range(8):
                    k = 8*word + i + 32*r
                    mb[g][k] = decode((sb[4*g] >> (8*r)) & 255, (reg >> (4*i)) & 15, FP4)
        for m in range(16):
            for n in range(8):
                direct_x = [decode(e, c, FP4) for e, cs in x[m] for c in cs]
                direct_w = [decode(e, c, FP4) for e, cs in w[n] for c in cs]
                self.assertEqual(ma[m], direct_x)
                self.assertEqual(mb[n], direct_w)
                self.assertEqual(exact_dot(ma[m], mb[n]), exact_dot(direct_x, direct_w))


if __name__ == '__main__':
    unittest.main(verbosity=2)
