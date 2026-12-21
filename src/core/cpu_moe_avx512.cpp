#include "cpu_moe_x86_repack.h"
#include "moe_silu.h"

#include <bit>

namespace fusionrt {
namespace {

using namespace cpu_moe_x86;

__m512i join(__m256i lo, __m256i hi) {
    return _mm512_maskz_inserti64x4(0xff, _mm512_castsi256_si512(lo), hi, 1);
}

int sum_wide(__m512i value) {
    return horizontal_sum(_mm512_castsi512_si256(value)) +
           horizontal_sum(_mm512_maskz_extracti64x4_epi64(0x0f, value, 1));
}

template<class Block>
float dot_k(const uint8_t* row, const CpuQ8K* input, int cols) {
    float result;
    dot_k_rows<Block, true, 1>(row, &input, cols, &result);
    return result;
}

template<class Block>
float dot_k_wide(const uint8_t* row, const CpuQ8K* input, int cols) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float result = 0.0f;
    for (int i = 0; i < cols / 256; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        int bias = 0;
        auto acc = _mm512_setzero_si512();
        const auto groups = weight_groups(w);
        for (int part = 0; part < 8; part += 2) {
            const auto lo = groups(part);
            const auto hi = groups(part + 1);
            const auto a = _mm512_loadu_si512(x.values + part * 32);
            const auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), join(lo.values, hi.values), a);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot, join(lo.scales, hi.scales)));
            bias += lo.bias(x, part) + hi.bias(x, part + 1);
        }
        result += finish(w, x, sum_wide(acc), bias);
    }
    return result;
}

template<class Block>
float dot_small(const uint8_t* row, const CpuQ8Small* input, int cols) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float result = 0.0f;
    for (int i = 0; i < cols / 32; ++i) {
        const auto& w = blocks[i];
        const auto& x = input[i];
        __m256i q;
        int zero_point;
        if constexpr (std::is_same_v<Block, BlockQ4_0>) {
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
            const auto nibble = _mm_set1_epi8(15);
            q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(packed, 4), nibble), _mm_and_si128(packed, nibble));
            zero_point = 8;
        } else {
            q = _mm256_xor_si256(load_bytes(w.qs), _mm256_set1_epi8(-128));
            zero_point = 128;
        }
        const auto dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q, load_bytes(x.values));
        result += (fp16_to_fp32(w.d) * x.scale) * static_cast<float>(horizontal_sum(dot) - zero_point * x.sum);
    }
    return result;
}

}  // namespace

CpuMoeQ8Dot cpu_moe_avx512_q8_dot(DType dtype, bool wide) {
    if (dtype == DType::Q2_K) return wide ? dot_k_wide<BlockQ2_K> : dot_k<BlockQ2_K>;
    if (dtype == DType::Q4_K) return wide ? dot_k_wide<BlockQ4_K> : dot_k<BlockQ4_K>;
    if (dtype == DType::Q5_K) return wide ? dot_k_wide<BlockQ5_K> : dot_k<BlockQ5_K>;
    if (dtype == DType::Q6_K) return wide ? dot_k_wide<BlockQ6_K> : dot_k<BlockQ6_K>;
    return nullptr;
}

CpuMoeQ8Rows cpu_moe_avx512_q8_rows(DType dtype) {
    if (dtype == DType::Q2_K) return dot_k_dispatch<BlockQ2_K, true>;
    if (dtype == DType::Q4_K) return dot_k_dispatch<BlockQ4_K, true>;
    if (dtype == DType::Q5_K) return dot_k_dispatch<BlockQ5_K, true>;
    if (dtype == DType::Q6_K) return dot_k_dispatch<BlockQ6_K, true>;
    return nullptr;
}

namespace {

// 256-entry UE4M3 LUT matching codec_detail::nvfp4_scale(uint8_t) bit-for-bit.
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo) nvfp4_avx512.cpp.
struct Nvfp4ScaleLut {
    float v[256];
    constexpr Nvfp4ScaleLut() : v{} {
        for (unsigned enc = 0; enc < 256u; ++enc) {
            if (enc == 127u) {
                v[enc] = 0.0f;
            } else {
                const unsigned u = enc & 127u;
                const unsigned exp = u >> 3;
                const unsigned mant = u & 7u;
                if (exp == 0u) {
                    v[enc] = static_cast<float>(mant) * (1.0f / 1024.0f);
                } else {
                    v[enc] = std::bit_cast<float>(((exp + 119u) << 23) | (mant << 20));
                }
            }
        }
    }
};
constexpr Nvfp4ScaleLut kNvfp4ScaleLut{};

template<int Rows>
void avx512_mapped_nvfp4_rows_impl(const uint8_t* weight, const uint8_t* scales, float global,
                                   const CpuQ8Small* const* inputs, int cols, float* out) {
    const auto grid = _mm512_broadcast_i32x4(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
    const auto zero = _mm512_setzero_si512();
    const auto mask_lo = _mm512_set1_epi16(15);
    const auto mask_hi = _mm512_set1_epi16(0x0f00);
    const auto lane_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const auto g_vec = _mm_set1_ps(global);
    __m512 acc[Rows];
    for (int m = 0; m < Rows; ++m) acc[m] = _mm512_setzero_ps();
    for (int block = 0; block < cols / 64; ++block, weight += 32, scales += 4) {
        const auto packed = _mm512_cvtepu8_epi16(load_bytes(weight));
        const auto even = _mm512_and_si512(packed, mask_lo);
        const auto odd = _mm512_and_si512(_mm512_slli_epi16(packed, 4), mask_hi);
        const auto codes = _mm512_shuffle_epi8(grid, _mm512_or_si512(even, odd));
        const auto sign_mask = _mm512_movepi8_mask(codes);
        const auto abs_codes = _mm512_abs_epi8(codes);
        const auto ws4 = _mm_mul_ps(
            _mm_setr_ps(kNvfp4ScaleLut.v[scales[0]], kNvfp4ScaleLut.v[scales[1]],
                        kNvfp4ScaleLut.v[scales[2]], kNvfp4ScaleLut.v[scales[3]]),
            g_vec);
        const auto ws16 = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(ws4));
        const int base = block * 2;
        for (int m = 0; m < Rows; ++m) {
            const CpuQ8Small* in = inputs[m] + base;
            const auto x = join(load_bytes(in[0].values), load_bytes(in[1].values));
            const auto signed_x = _mm512_mask_sub_epi8(x, sign_mask, zero, x);
            const auto products = _mm512_dpbusd_epi32(zero, abs_codes, signed_x);
            const auto ds16 = _mm512_mask_blend_ps(
                0xff00u, _mm512_set1_ps(in[0].scale), _mm512_set1_ps(in[1].scale));
            acc[m] = _mm512_fmadd_ps(_mm512_mul_ps(ws16, ds16), _mm512_cvtepi32_ps(products), acc[m]);
        }
    }
    for (int m = 0; m < Rows; ++m) out[m] = _mm512_reduce_add_ps(acc[m]);
}

constexpr int kMappedMaxNb = 256; // up to K = 16384
constexpr int kMappedMaxT = 8;

struct MappedActScratch {
    alignas(64) int8_t qx[kMappedMaxT * kMappedMaxNb * 64];
    alignas(64) float dv[kMappedMaxT * kMappedMaxNb * 16];
};

MappedActScratch& mapped_act_scratch() {
    static thread_local MappedActScratch s;
    return s;
}

template <int NT>
inline void pack_mapped_activations(const CpuQ8Small* const* inputs, int nb, MappedActScratch& sc) {
    for (int t = 0; t < NT; ++t) {
        const CpuQ8Small* in_base = inputs[t];
        int8_t* qdst = sc.qx + static_cast<size_t>(t) * nb * 64;
        float* ddst = sc.dv + static_cast<size_t>(t) * nb * 16;
        for (int b = 0; b < nb; ++b) {
            const CpuQ8Small* in = in_base + b * 2;
            const auto x = join(load_bytes(in[0].values), load_bytes(in[1].values));
            _mm512_store_si512(qdst + b * 64, x);
            const auto ds16 = _mm512_mask_blend_ps(
                0xff00u, _mm512_set1_ps(in[0].scale), _mm512_set1_ps(in[1].scale));
            _mm512_store_ps(ddst + b * 16, ds16);
        }
    }
}

template <int R, int NT, bool BlockLayout = false>
inline void mapped_rows_dot_packed(const uint8_t* const* w_ptrs, const uint8_t* const* s_ptrs,
                                   const float* globs, int nb, const MappedActScratch& sc,
                                   float (*res)[kMappedMaxT]) {
    const auto grid = _mm512_broadcast_i32x4(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codec_detail::kvalues_fp4)));
    const auto zero = _mm512_setzero_si512();
    const auto mask_lo = _mm512_set1_epi16(15);
    const auto mask_hi = _mm512_set1_epi16(0x0f00);
    const auto perm_dup = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const auto mask_0f = _mm512_set1_epi8(15);
    const auto lane_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    (void)mask_lo;
    (void)mask_hi;
    (void)perm_dup;
    (void)mask_0f;
    (void)s_ptrs;
    (void)globs;

    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        __m512i aw[R];
        __mmask64 sign_k[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) {
            if constexpr (BlockLayout) {
                const uint8_t* blk = w_ptrs[k] + static_cast<size_t>(b) * 36;
                const auto q0 = _mm_castpd_si128(_mm_loaddup_pd(reinterpret_cast<const double*>(blk + 4)));
                const auto q1 = _mm_castpd_si128(_mm_loaddup_pd(reinterpret_cast<const double*>(blk + 12)));
                const auto q2 = _mm_castpd_si128(_mm_loaddup_pd(reinterpret_cast<const double*>(blk + 20)));
                const auto q3 = _mm_castpd_si128(_mm_loaddup_pd(reinterpret_cast<const double*>(blk + 28)));
                const auto lo256 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
                const auto hi256 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q3, 1);
                const auto dup = join(lo256, hi256);
                const auto nibs = _mm512_and_si512(_mm512_mask_srli_epi16(dup, 0xF0F0F0F0u, dup, 4), mask_0f);
                const auto codes = _mm512_shuffle_epi8(grid, nibs);
                sign_k[k] = _mm512_movepi8_mask(codes);
                aw[k] = _mm512_abs_epi8(codes);
                const auto ws4 = _mm_setr_ps(
                    kNvfp4ScaleLut.v[blk[0]], kNvfp4ScaleLut.v[blk[1]],
                    kNvfp4ScaleLut.v[blk[2]], kNvfp4ScaleLut.v[blk[3]]);
                ws[k] = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(ws4));
            } else {
                const auto packed = _mm512_cvtepu8_epi16(load_bytes(w_ptrs[k] + b * 32));
                const auto even = _mm512_and_si512(packed, mask_lo);
                const auto odd = _mm512_and_si512(_mm512_slli_epi16(packed, 4), mask_hi);
                const auto codes = _mm512_shuffle_epi8(grid, _mm512_or_si512(even, odd));
                sign_k[k] = _mm512_movepi8_mask(codes);
                aw[k] = _mm512_abs_epi8(codes);
                const uint8_t* sc4 = s_ptrs[k] + b * 4;
                const auto ws4 = _mm_setr_ps(
                    kNvfp4ScaleLut.v[sc4[0]], kNvfp4ScaleLut.v[sc4[1]],
                    kNvfp4ScaleLut.v[sc4[2]], kNvfp4ScaleLut.v[sc4[3]]);
                ws[k] = _mm512_permutexvar_ps(lane_idx, _mm512_castps128_ps512(ws4));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const auto x = _mm512_load_si512(sc.qx + (static_cast<size_t>(t) * nb + b) * 64);
            const auto ds = _mm512_load_ps(sc.dv + (static_cast<size_t>(t) * nb + b) * 16);
            for (int k = 0; k < R; ++k) {
                const auto sx = _mm512_mask_sub_epi8(x, sign_k[k], zero, x);
                const auto prod = _mm512_dpbusd_epi32(zero, aw[k], sx);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(ws[k], ds), _mm512_cvtepi32_ps(prod), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        for (int t = 0; t < NT; ++t) {
            if constexpr (BlockLayout) res[k][t] = _mm512_reduce_add_ps(acc[k][t]);
            else res[k][t] = _mm512_reduce_add_ps(acc[k][t]) * globs[k];
        }
    }
}

inline float activate_glu(float g, float u, bool geglu, float gs, float us) {
    g *= gs;
    u *= us;
    if (geglu) return (0.5f * g) * (1.0f + std::tanh(0.7978845608f * g * (1.0f + 0.044715f * g * g))) * u;
    return (g / (1.0f + std::exp(-g))) * u;
}

template <bool Ranked>
inline float activate_mapped_glu(float gate, float up, bool geglu, float gs, float us) {
    if constexpr (Ranked) {
        if (!geglu) return moe_math::silu_up(gate * gs, up * us);
    }
    return activate_glu(gate, up, geglu, gs, us);
}

template <int NT, bool Ranked>
void avx512_gate_up_chunk_impl(
    const uint8_t* g_val, const uint8_t* g_scl, float g_glob,
    const uint8_t* u_val, const uint8_t* u_scl, float u_glob,
    const CpuQ8Small* const* inputs, int cols,
    int row_begin, int row_end, int up_row_offset,
    bool geglu, float g_proj_scale, float u_proj_scale,
    float* const* acts) {
    const int nb = cols / 64;
    const size_t v_stride = static_cast<size_t>(cols / 2);
    const size_t s_stride = static_cast<size_t>(cols / 16);
    auto& sc = mapped_act_scratch();
    pack_mapped_activations<NT>(inputs, nb, sc);
    int r = row_begin;
    if constexpr (NT == 1) {
        const float globs4[4] = {g_glob, g_glob, u_glob, u_glob};
        float res[4][kMappedMaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t gr0 = static_cast<size_t>(r);
            const size_t ur0 = static_cast<size_t>(up_row_offset + r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_val + (gr0 + 2) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_val + (ur0 + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                g_val + gr0 * v_stride, g_val + (gr0 + 1) * v_stride,
                u_val + ur0 * v_stride, u_val + (ur0 + 1) * v_stride
            };
            const uint8_t* sp[4] = {
                g_scl + gr0 * s_stride, g_scl + (gr0 + 1) * s_stride,
                u_scl + ur0 * s_stride, u_scl + (ur0 + 1) * s_stride
            };
            mapped_rows_dot_packed<4, NT>(wp, sp, globs4, nb, sc, res);
            acts[0][r] = activate_mapped_glu<Ranked>(res[0][0], res[2][0], geglu, g_proj_scale, u_proj_scale);
            acts[0][r + 1] = activate_mapped_glu<Ranked>(res[1][0], res[3][0], geglu, g_proj_scale, u_proj_scale);
        }
    }
    if constexpr (NT <= 4) {
        const float globs2[2] = {g_glob, u_glob};
        float res2[2][kMappedMaxT];
        for (; r < row_end; ++r) {
            const size_t gr = static_cast<size_t>(r);
            const size_t ur = static_cast<size_t>(up_row_offset + r);
            if (r + 2 < row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_val + (gr + 2) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_val + (ur + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {g_val + gr * v_stride, u_val + ur * v_stride};
            const uint8_t* sp[2] = {g_scl + gr * s_stride, u_scl + ur * s_stride};
            mapped_rows_dot_packed<2, NT>(wp, sp, globs2, nb, sc, res2);
            for (int t = 0; t < NT; ++t) {
                acts[t][r] = activate_mapped_glu<Ranked>(res2[0][t], res2[1][t], geglu, g_proj_scale, u_proj_scale);
            }
        }
    } else {
        const float gg[1] = {g_glob};
        const float ug[1] = {u_glob};
        float resg[1][kMappedMaxT];
        float resu[1][kMappedMaxT];
        for (; r < row_end; ++r) {
            const size_t gr = static_cast<size_t>(r);
            const size_t ur = static_cast<size_t>(up_row_offset + r);
            const uint8_t* wpg[1] = {g_val + gr * v_stride};
            const uint8_t* spg[1] = {g_scl + gr * s_stride};
            const uint8_t* wpu[1] = {u_val + ur * v_stride};
            const uint8_t* spu[1] = {u_scl + ur * s_stride};
            mapped_rows_dot_packed<1, NT>(wpg, spg, gg, nb, sc, resg);
            mapped_rows_dot_packed<1, NT>(wpu, spu, ug, nb, sc, resu);
            for (int t = 0; t < NT; ++t) {
                acts[t][r] = activate_mapped_glu<Ranked>(resg[0][t], resu[0][t], geglu, g_proj_scale, u_proj_scale);
            }
        }
    }
}

template <int NT>
void avx512_down_chunk_impl(
    const uint8_t* d_val, const uint8_t* d_scl, float d_glob,
    const CpuQ8Small* const* inputs, int cols,
    int row_begin, int row_end,
    float* const* outs) {
    const int nb = cols / 64;
    const size_t v_stride = static_cast<size_t>(cols / 2);
    const size_t s_stride = static_cast<size_t>(cols / 16);
    auto& sc = mapped_act_scratch();
    pack_mapped_activations<NT>(inputs, nb, sc);
    int r = row_begin;
    if constexpr (NT == 1) {
        const float globs4[4] = {d_glob, d_glob, d_glob, d_glob};
        float res4[4][kMappedMaxT];
        for (; r + 4 <= row_end; r += 4) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 8 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_val + (rr + 4) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d_val + (rr + 6) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                d_val + rr * v_stride, d_val + (rr + 1) * v_stride,
                d_val + (rr + 2) * v_stride, d_val + (rr + 3) * v_stride
            };
            const uint8_t* sp[4] = {
                d_scl + rr * s_stride, d_scl + (rr + 1) * s_stride,
                d_scl + (rr + 2) * s_stride, d_scl + (rr + 3) * s_stride
            };
            mapped_rows_dot_packed<4, NT>(wp, sp, globs4, nb, sc, res4);
            const int o = r - row_begin;
            outs[0][o + 0] = res4[0][0];
            outs[0][o + 1] = res4[1][0];
            outs[0][o + 2] = res4[2][0];
            outs[0][o + 3] = res4[3][0];
        }
    }
    if constexpr (NT <= 4) {
        const float globs2[2] = {d_glob, d_glob};
        float res2[2][kMappedMaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_val + (rr + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {d_val + rr * v_stride, d_val + (rr + 1) * v_stride};
            const uint8_t* sp[2] = {d_scl + rr * s_stride, d_scl + (rr + 1) * s_stride};
            mapped_rows_dot_packed<2, NT>(wp, sp, globs2, nb, sc, res2);
            const int o = r - row_begin;
            for (int t = 0; t < NT; ++t) {
                outs[t][o] = res2[0][t];
                outs[t][o + 1] = res2[1][t];
            }
        }
    }
    const float glob1[1] = {d_glob};
    float res1[1][kMappedMaxT];
    for (; r < row_end; ++r) {
        const size_t rr = static_cast<size_t>(r);
        const uint8_t* wp[1] = {d_val + rr * v_stride};
        const uint8_t* sp[1] = {d_scl + rr * s_stride};
        mapped_rows_dot_packed<1, NT>(wp, sp, glob1, nb, sc, res1);
        const int o = r - row_begin;
        for (int t = 0; t < NT; ++t) outs[t][o] = res1[0][t];
    }
}

template <int NT, bool Ranked = false>
void avx512_block_nvfp4_gate_up_chunk_impl(
    const uint8_t* g_blk, const uint8_t* u_blk,
    const CpuQ8Small* const* inputs, int cols,
    int row_begin, int row_end,
    bool geglu, float g_proj_scale, float u_proj_scale,
    float* const* acts) {
    const int nb = cols / 64;
    const size_t v_stride = static_cast<size_t>(nb) * 36;
    auto& sc = mapped_act_scratch();
    pack_mapped_activations<NT>(inputs, nb, sc);
    int r = row_begin;
    if constexpr (NT == 1) {
        float res[4][kMappedMaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_blk + (rr + 2) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_blk + (rr + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                g_blk + rr * v_stride, g_blk + (rr + 1) * v_stride,
                u_blk + rr * v_stride, u_blk + (rr + 1) * v_stride
            };
            mapped_rows_dot_packed<4, NT, true>(wp, nullptr, nullptr, nb, sc, res);
            acts[0][r] = activate_mapped_glu<Ranked>(res[0][0], res[2][0], geglu, g_proj_scale, u_proj_scale);
            acts[0][r + 1] = activate_mapped_glu<Ranked>(res[1][0], res[3][0], geglu, g_proj_scale, u_proj_scale);
        }
    }
    if constexpr (NT <= 4) {
        float res2[2][kMappedMaxT];
        for (; r < row_end; ++r) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 2 < row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_blk + (rr + 2) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_blk + (rr + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {g_blk + rr * v_stride, u_blk + rr * v_stride};
            mapped_rows_dot_packed<2, NT, true>(wp, nullptr, nullptr, nb, sc, res2);
            for (int t = 0; t < NT; ++t) {
                acts[t][r] = activate_mapped_glu<Ranked>(res2[0][t], res2[1][t], geglu, g_proj_scale, u_proj_scale);
            }
        }
    } else {
        float resg[1][kMappedMaxT];
        float resu[1][kMappedMaxT];
        for (; r < row_end; ++r) {
            const size_t rr = static_cast<size_t>(r);
            const uint8_t* wpg[1] = {g_blk + rr * v_stride};
            const uint8_t* wpu[1] = {u_blk + rr * v_stride};
            mapped_rows_dot_packed<1, NT, true>(wpg, nullptr, nullptr, nb, sc, resg);
            mapped_rows_dot_packed<1, NT, true>(wpu, nullptr, nullptr, nb, sc, resu);
            for (int t = 0; t < NT; ++t) {
                acts[t][r] = activate_mapped_glu<Ranked>(resg[0][t], resu[0][t], geglu, g_proj_scale, u_proj_scale);
            }
        }
    }
}

template <int NT>
void avx512_block_nvfp4_down_chunk_impl(
    const uint8_t* d_blk,
    const CpuQ8Small* const* inputs, int cols,
    int row_begin, int row_end,
    float* const* outs) {
    const int nb = cols / 64;
    const size_t v_stride = static_cast<size_t>(nb) * 36;
    auto& sc = mapped_act_scratch();
    pack_mapped_activations<NT>(inputs, nb, sc);
    int r = row_begin;
    if constexpr (NT == 1) {
        float res4[4][kMappedMaxT];
        for (; r + 4 <= row_end; r += 4) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 8 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_blk + (rr + 4) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d_blk + (rr + 6) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                d_blk + rr * v_stride, d_blk + (rr + 1) * v_stride,
                d_blk + (rr + 2) * v_stride, d_blk + (rr + 3) * v_stride
            };
            mapped_rows_dot_packed<4, NT, true>(wp, nullptr, nullptr, nb, sc, res4);
            const int o = r - row_begin;
            outs[0][o + 0] = res4[0][0];
            outs[0][o + 1] = res4[1][0];
            outs[0][o + 2] = res4[2][0];
            outs[0][o + 3] = res4[3][0];
        }
    }
    if constexpr (NT <= 4) {
        float res2[2][kMappedMaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_blk + (rr + 2) * v_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {d_blk + rr * v_stride, d_blk + (rr + 1) * v_stride};
            mapped_rows_dot_packed<2, NT, true>(wp, nullptr, nullptr, nb, sc, res2);
            const int o = r - row_begin;
            for (int t = 0; t < NT; ++t) {
                outs[t][o] = res2[0][t];
                outs[t][o + 1] = res2[1][t];
            }
        }
    }
    float res1[1][kMappedMaxT];
    for (; r < row_end; ++r) {
        const size_t rr = static_cast<size_t>(r);
        const uint8_t* wp[1] = {d_blk + rr * v_stride};
        mapped_rows_dot_packed<1, NT, true>(wp, nullptr, nullptr, nb, sc, res1);
        const int o = r - row_begin;
        for (int t = 0; t < NT; ++t) outs[t][o] = res1[0][t];
    }
}
}  // namespace

template <bool Ranked>
static CpuMoeBlockNvfp4GateUpChunk block_nvfp4_gate_up() {
    return [](const uint8_t* g_blk, const uint8_t* u_blk,
              const CpuQ8Small* const* inputs, int cols, int count,
              int row_begin, int row_end,
              bool geglu, float g_proj_scale, float u_proj_scale,
              float* const* acts) {
        if (cols / 64 > kMappedMaxNb) return;
        for (int i = 0; i < count;) {
            const int n = std::min(kMappedMaxT, count - i);
            switch (n) {
                case 1: avx512_block_nvfp4_gate_up_chunk_impl<1, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 2: avx512_block_nvfp4_gate_up_chunk_impl<2, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 3: avx512_block_nvfp4_gate_up_chunk_impl<3, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 4: avx512_block_nvfp4_gate_up_chunk_impl<4, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 5: avx512_block_nvfp4_gate_up_chunk_impl<5, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 6: avx512_block_nvfp4_gate_up_chunk_impl<6, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 7: avx512_block_nvfp4_gate_up_chunk_impl<7, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                default: avx512_block_nvfp4_gate_up_chunk_impl<8, Ranked>(g_blk, u_blk, inputs + i, cols, row_begin, row_end, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            }
            i += n;
        }
    };
}

CpuMoeBlockNvfp4GateUpChunk cpu_moe_avx512_block_nvfp4_gate_up_chunk() {
    return block_nvfp4_gate_up<false>();
}

CpuMoeBlockNvfp4GateUpChunk cpu_moe_avx512_block_nvfp4_ranked_gate_up() {
    return block_nvfp4_gate_up<true>();
}

CpuMoeBlockNvfp4DownChunk cpu_moe_avx512_block_nvfp4_down_chunk() {
    return [](const uint8_t* d_blk,
              const CpuQ8Small* const* inputs, int cols, int count,
              int row_begin, int row_end, float* const* outs) {
        if (cols / 64 > kMappedMaxNb) return;
        for (int i = 0; i < count;) {
            const int n = std::min(kMappedMaxT, count - i);
            switch (n) {
                case 1: avx512_block_nvfp4_down_chunk_impl<1>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 2: avx512_block_nvfp4_down_chunk_impl<2>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 3: avx512_block_nvfp4_down_chunk_impl<3>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 4: avx512_block_nvfp4_down_chunk_impl<4>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 5: avx512_block_nvfp4_down_chunk_impl<5>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 6: avx512_block_nvfp4_down_chunk_impl<6>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 7: avx512_block_nvfp4_down_chunk_impl<7>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
                default: avx512_block_nvfp4_down_chunk_impl<8>(d_blk, inputs + i, cols, row_begin, row_end, outs + i); break;
            }
            i += n;
        }
    };
}

template <bool Ranked>
static CpuMoeMappedNvfp4::GateUpChunk mapped_gate_up() {
    return [](const uint8_t* g_val, const uint8_t* g_scl, float g_glob,
              const uint8_t* u_val, const uint8_t* u_scl, float u_glob,
              const CpuQ8Small* const* inputs, int cols, int count,
              int row_begin, int row_end, int up_row_offset,
              bool geglu, float g_proj_scale, float u_proj_scale,
              float* const* acts) {
        if (cols / 64 > kMappedMaxNb) return;
        for (int i = 0; i < count;) {
            const int n = std::min(kMappedMaxT, count - i);
            switch (n) {
                case 1: avx512_gate_up_chunk_impl<1, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 2: avx512_gate_up_chunk_impl<2, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 3: avx512_gate_up_chunk_impl<3, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 4: avx512_gate_up_chunk_impl<4, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 5: avx512_gate_up_chunk_impl<5, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 6: avx512_gate_up_chunk_impl<6, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                case 7: avx512_gate_up_chunk_impl<7, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
                default: avx512_gate_up_chunk_impl<8, Ranked>(g_val, g_scl, g_glob, u_val, u_scl, u_glob, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            }
            i += n;
        }
    };
}

CpuMoeMappedNvfp4::GateUpChunk cpu_moe_avx512_mapped_nvfp4_gate_up_chunk() {
    return mapped_gate_up<false>();
}

CpuMoeMappedNvfp4::GateUpChunk cpu_moe_avx512_ranked_gate_up() {
    return mapped_gate_up<true>();
}

CpuMoeMappedNvfp4::DownChunk cpu_moe_avx512_mapped_nvfp4_down_chunk() {
    return [](const uint8_t* d_val, const uint8_t* d_scl, float d_glob,
              const CpuQ8Small* const* inputs, int cols, int count,
              int row_begin, int row_end, float* const* outs) {
        if (cols / 64 > kMappedMaxNb) return;
        for (int i = 0; i < count;) {
            const int n = std::min(kMappedMaxT, count - i);
            switch (n) {
                case 1: avx512_down_chunk_impl<1>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 2: avx512_down_chunk_impl<2>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 3: avx512_down_chunk_impl<3>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 4: avx512_down_chunk_impl<4>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 5: avx512_down_chunk_impl<5>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 6: avx512_down_chunk_impl<6>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                case 7: avx512_down_chunk_impl<7>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
                default: avx512_down_chunk_impl<8>(d_val, d_scl, d_glob, inputs + i, cols, row_begin, row_end, outs + i); break;
            }
            i += n;
        }
    };
}

CpuMoeMappedNvfp4::Dot cpu_moe_avx512_mapped_nvfp4_dot() {
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* input, int cols) {
        float out = 0.f;
        avx512_mapped_nvfp4_rows_impl<1>(weight, scales, global, &input, cols, &out);
        return out;
    };
}

CpuMoeMappedNvfp4::Rows cpu_moe_avx512_mapped_nvfp4_rows() {
    return [](const uint8_t* weight, const uint8_t* scales, float global,
              const CpuQ8Small* const* inputs, int cols, int count, float* out) {
        switch (count) {
            case 1: return avx512_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs, cols, out);
            case 2: return avx512_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs, cols, out);
            case 3: return avx512_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs, cols, out);
            case 4: return avx512_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs, cols, out);
            case 5: return avx512_mapped_nvfp4_rows_impl<5>(weight, scales, global, inputs, cols, out);
            case 6: return avx512_mapped_nvfp4_rows_impl<6>(weight, scales, global, inputs, cols, out);
            case 7: return avx512_mapped_nvfp4_rows_impl<7>(weight, scales, global, inputs, cols, out);
            case 8: return avx512_mapped_nvfp4_rows_impl<8>(weight, scales, global, inputs, cols, out);
            default:
                for (int i = 0; i < count;) {
                    const int n = std::min(8, count - i);
                    switch (n) {
                        case 1: avx512_mapped_nvfp4_rows_impl<1>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 2: avx512_mapped_nvfp4_rows_impl<2>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 3: avx512_mapped_nvfp4_rows_impl<3>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 4: avx512_mapped_nvfp4_rows_impl<4>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 5: avx512_mapped_nvfp4_rows_impl<5>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 6: avx512_mapped_nvfp4_rows_impl<6>(weight, scales, global, inputs + i, cols, out + i); break;
                        case 7: avx512_mapped_nvfp4_rows_impl<7>(weight, scales, global, inputs + i, cols, out + i); break;
                        default: avx512_mapped_nvfp4_rows_impl<8>(weight, scales, global, inputs + i, cols, out + i); break;
                    }
                    i += n;
                }
        }
    };
}

CpuMoeQ8SmallDot cpu_moe_avx512_small_dot(DType dtype) {
    if (dtype == DType::Q4_0) return dot_small<BlockQ4_0>;
    if (dtype == DType::Q8_0) return dot_small<BlockQ8_0>;
    if (const auto dot = visit_native_moe_q8_1(dtype, []<DType Type> { return basis_q8_dot<Type, true>; }))
        return dot;
    switch (dtype) {
#define FUSIONRT_CPU_BASIS_DOT(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return basis_q8_dot<DType::name, true>; else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CPU_BASIS_DOT)
#undef FUSIONRT_CPU_BASIS_DOT
        default: return nullptr;
    }
}

CpuMoeQ8SmallRows cpu_moe_avx512_basis_q8_rows(DType dtype) {
    if (const auto rows = visit_native_moe_q8_1(dtype, []<DType Type> { return basis_q8_dispatch<Type, true>; }))
        return rows;
    switch (dtype) {
#define FUSIONRT_CPU_BASIS_ROWS(name, id, block, bytes) case DType::name: \
    if constexpr (!dtype_is_fp8(DType::name)) return basis_q8_dispatch<DType::name, true>; else return nullptr;
        FUSIONRT_WEIGHT_CODEC_FORMATS(FUSIONRT_CPU_BASIS_ROWS)
#undef FUSIONRT_CPU_BASIS_ROWS
        default: return nullptr;
    }
}

namespace {

constexpr int kFp8MaxT = 8;

// Branchless EVEX FP8 E4M3 -> F32 / 256 conversion matching
// codec_detail::fp8_value<DType::F8_E4M3> across all 256 code points
// (+0.0, -0.0, subnormals, normals, +-448, +qNaN 0x7fc00000, -qNaN 0xffc00000).
// VCVTPH2PS handles FP16 subnormals directly in hardware with zero denormal penalty.
inline __m512 fp8_e4m3_x16_to_f32_div256(const uint8_t* p) {
    const __m128i raw8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m256i u16 = _mm256_cvtepu8_epi16(raw8);
    const __m256i sign_hi = _mm256_slli_epi16(_mm256_and_si256(u16, _mm256_set1_epi16(0x0080)), 8);
    const __m256i mag = _mm256_and_si256(u16, _mm256_set1_epi16(0x007f));
    const __m256i h_val = _mm256_or_si256(sign_hi, _mm256_slli_epi16(mag, 7));
    const __mmask16 is_nan = _mm256_cmpeq_epi16_mask(mag, _mm256_set1_epi16(127));
    const __m256i h_nan = _mm256_or_si256(sign_hi, _mm256_set1_epi16(0x7e00));
    const __m256i h = _mm256_mask_blend_epi16(is_nan, h_val, h_nan);
    return _mm512_cvtph_ps(h);
}

inline float finish_fp8_scale(float sum, float row_scale) {
    const float eff = row_scale * 256.0f;
    return std::isfinite(eff) ? (sum * eff) : ((sum * row_scale) * 256.0f);
}

inline float load_fp8_scale(const float* p) {
    float s = 0.0f;
    std::memcpy(&s, p, sizeof(float));
    return s;
}

template <bool BlockPacked>
float avx512_fp8_dot_impl(const uint8_t* w, const float* row_scale_ptr,
                          const float* input, int cols) {
    const int nblocks = cols / 128;
    if (nblocks <= 0) return 0.0f;
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    float row_scale = 0.0f;
    // BlockPacked F8_E4M3_SCALED assumes uniform per-row channel scale
    // (ChannelFp8 invariant from ExpertStore); reading block 0's trailing float suffices.
    if constexpr (BlockPacked) std::memcpy(&row_scale, w + 128, sizeof(float));
    else row_scale = load_fp8_scale(row_scale_ptr);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* wp = w + static_cast<size_t>(b) * kBlockStep;
        const float* xp = input + static_cast<size_t>(b) * 128;
        acc0 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 0), _mm512_loadu_ps(xp + 0), acc0);
        acc1 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 16), _mm512_loadu_ps(xp + 16), acc1);
        acc2 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 32), _mm512_loadu_ps(xp + 32), acc2);
        acc3 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 48), _mm512_loadu_ps(xp + 48), acc3);
        acc0 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 64), _mm512_loadu_ps(xp + 64), acc0);
        acc1 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 80), _mm512_loadu_ps(xp + 80), acc1);
        acc2 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 96), _mm512_loadu_ps(xp + 96), acc2);
        acc3 = _mm512_fmadd_ps(fp8_e4m3_x16_to_f32_div256(wp + 112), _mm512_loadu_ps(xp + 112), acc3);
    }
    const __m512 sum = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    return finish_fp8_scale(_mm512_reduce_add_ps(sum), row_scale);
}

template <int R, int NT, bool BlockPacked>
inline void avx512_fp8_rows_dot_f32(const uint8_t* const* w_ptrs, const float* row_scales,
                                    int nblocks, const float* const* inputs, float (*res)[kFp8MaxT]) {
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    float scales[R];
    for (int k = 0; k < R; ++k) {
        // BlockPacked F8_E4M3_SCALED assumes uniform per-row channel scale
        // (ChannelFp8 invariant from ExpertStore); reading block 0's trailing float suffices.
        if constexpr (BlockPacked) std::memcpy(&scales[k], w_ptrs[k] + 128, sizeof(float));
        else scales[k] = row_scales[k];
    }
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();
    for (int b = 0; b < nblocks; ++b) {
        const size_t blk_off = static_cast<size_t>(b) * kBlockStep;
        const size_t x_base = static_cast<size_t>(b) * 128;
        for (int j = 0; j < 128; j += 16) {
            __m512 w[R];
            for (int k = 0; k < R; ++k) w[k] = fp8_e4m3_x16_to_f32_div256(w_ptrs[k] + blk_off + j);
            for (int t = 0; t < NT; ++t) {
                const __m512 x = _mm512_loadu_ps(inputs[t] + x_base + j);
                for (int k = 0; k < R; ++k) acc[k][t] = _mm512_fmadd_ps(w[k], x, acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t)
            res[k][t] = finish_fp8_scale(_mm512_reduce_add_ps(acc[k][t]), scales[k]);
}

template <int Rows, bool BlockPacked>
void avx512_fp8_rows_impl(const uint8_t* w, const float* row_scale_ptr,
                          const float* const* inputs, int cols, float* out) {
    const int nblocks = cols / 128;
    if (nblocks <= 0) {
        for (int m = 0; m < Rows; ++m) out[m] = 0.0f;
        return;
    }
    const float sc = BlockPacked ? 0.0f : load_fp8_scale(row_scale_ptr);
    const uint8_t* wp[1] = {w};
    float res[1][kFp8MaxT];
    avx512_fp8_rows_dot_f32<1, Rows, BlockPacked>(wp, &sc, nblocks, inputs, res);
    for (int m = 0; m < Rows; ++m) out[m] = res[0][m];
}

template <int NT, bool BlockPacked>
void avx512_fp8_gate_up_chunk_impl(
    const uint8_t* g_w, const float* g_scales,
    const uint8_t* u_w, const float* u_scales,
    const float* const* inputs, int cols,
    int row_begin, int row_end, int up_row_offset,
    bool geglu, float g_proj_scale, float u_proj_scale,
    float* const* acts) {
    const int nblocks = cols / 128;
    if (nblocks <= 0 || row_begin >= row_end) return;
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    const size_t row_stride = static_cast<size_t>(nblocks) * kBlockStep;
    int r = row_begin;
    if constexpr (NT == 1) {
        float res[4][kFp8MaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t gr0 = static_cast<size_t>(r);
            const size_t ur0 = static_cast<size_t>(up_row_offset + r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_w + (gr0 + 2) * row_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_w + (ur0 + 2) * row_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                g_w + gr0 * row_stride, g_w + (gr0 + 1) * row_stride,
                u_w + ur0 * row_stride, u_w + (ur0 + 1) * row_stride
            };
            const float sc[4] = {
                BlockPacked ? 0.0f : load_fp8_scale(g_scales + gr0),
                BlockPacked ? 0.0f : load_fp8_scale(g_scales + gr0 + 1),
                BlockPacked ? 0.0f : load_fp8_scale(u_scales + ur0),
                BlockPacked ? 0.0f : load_fp8_scale(u_scales + ur0 + 1)
            };
            avx512_fp8_rows_dot_f32<4, NT, BlockPacked>(wp, sc, nblocks, inputs, res);
            acts[0][r] = activate_glu(res[0][0], res[2][0], geglu, g_proj_scale, u_proj_scale);
            acts[0][r + 1] = activate_glu(res[1][0], res[3][0], geglu, g_proj_scale, u_proj_scale);
        }
    }
    if constexpr (NT <= 4) {
        float res2[2][kFp8MaxT];
        for (; r < row_end; ++r) {
            const size_t gr = static_cast<size_t>(r);
            const size_t ur = static_cast<size_t>(up_row_offset + r);
            if (r + 2 < row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_w + (gr + 2) * row_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_w + (ur + 2) * row_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {g_w + gr * row_stride, u_w + ur * row_stride};
            const float sc[2] = {
                BlockPacked ? 0.0f : load_fp8_scale(g_scales + gr),
                BlockPacked ? 0.0f : load_fp8_scale(u_scales + ur)
            };
            avx512_fp8_rows_dot_f32<2, NT, BlockPacked>(wp, sc, nblocks, inputs, res2);
            for (int t = 0; t < NT; ++t)
                acts[t][r] = activate_glu(res2[0][t], res2[1][t], geglu, g_proj_scale, u_proj_scale);
        }
    } else {
        float resg[1][kFp8MaxT];
        float resu[1][kFp8MaxT];
        for (; r < row_end; ++r) {
            const size_t gr = static_cast<size_t>(r);
            const size_t ur = static_cast<size_t>(up_row_offset + r);
            if (r + 2 < row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(g_w + (gr + 2) * row_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(u_w + (ur + 2) * row_stride), _MM_HINT_T0);
            }
            const uint8_t* wpg[1] = {g_w + gr * row_stride};
            const uint8_t* wpu[1] = {u_w + ur * row_stride};
            const float sg = BlockPacked ? 0.0f : load_fp8_scale(g_scales + gr);
            const float su = BlockPacked ? 0.0f : load_fp8_scale(u_scales + ur);
            avx512_fp8_rows_dot_f32<1, NT, BlockPacked>(wpg, &sg, nblocks, inputs, resg);
            avx512_fp8_rows_dot_f32<1, NT, BlockPacked>(wpu, &su, nblocks, inputs, resu);
            for (int t = 0; t < NT; ++t)
                acts[t][r] = activate_glu(resg[0][t], resu[0][t], geglu, g_proj_scale, u_proj_scale);
        }
    }
}

template <int NT, bool BlockPacked>
void avx512_fp8_down_chunk_impl(
    const uint8_t* d_w, const float* d_scales,
    const float* const* inputs, int cols,
    int row_begin, int row_end,
    float* const* outs) {
    const int nblocks = cols / 128;
    if (nblocks <= 0 || row_begin >= row_end) return;
    constexpr size_t kBlockStep = BlockPacked ? 132 : 128;
    const size_t row_stride = static_cast<size_t>(nblocks) * kBlockStep;
    int r = row_begin;
    if constexpr (NT == 1) {
        float res4[4][kFp8MaxT];
        for (; r + 4 <= row_end; r += 4) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 8 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_w + (rr + 4) * row_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d_w + (rr + 6) * row_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[4] = {
                d_w + rr * row_stride, d_w + (rr + 1) * row_stride,
                d_w + (rr + 2) * row_stride, d_w + (rr + 3) * row_stride
            };
            const float sc[4] = {
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr),
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr + 1),
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr + 2),
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr + 3)
            };
            avx512_fp8_rows_dot_f32<4, NT, BlockPacked>(wp, sc, nblocks, inputs, res4);
            const int o = r - row_begin;
            outs[0][o + 0] = res4[0][0];
            outs[0][o + 1] = res4[1][0];
            outs[0][o + 2] = res4[2][0];
            outs[0][o + 3] = res4[3][0];
        }
    }
    if constexpr (NT <= 4) {
        float res2[2][kFp8MaxT];
        for (; r + 2 <= row_end; r += 2) {
            const size_t rr = static_cast<size_t>(r);
            if (r + 4 <= row_end) {
                _mm_prefetch(reinterpret_cast<const char*>(d_w + (rr + 2) * row_stride), _MM_HINT_T0);
            }
            const uint8_t* wp[2] = {d_w + rr * row_stride, d_w + (rr + 1) * row_stride};
            const float sc[2] = {
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr),
                BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr + 1)
            };
            avx512_fp8_rows_dot_f32<2, NT, BlockPacked>(wp, sc, nblocks, inputs, res2);
            const int o = r - row_begin;
            for (int t = 0; t < NT; ++t) {
                outs[t][o] = res2[0][t];
                outs[t][o + 1] = res2[1][t];
            }
        }
    }
    float res1[1][kFp8MaxT];
    for (; r < row_end; ++r) {
        const size_t rr = static_cast<size_t>(r);
        if (r + 2 < row_end) {
            _mm_prefetch(reinterpret_cast<const char*>(d_w + (rr + 2) * row_stride), _MM_HINT_T0);
        }
        const uint8_t* wp[1] = {d_w + rr * row_stride};
        const float sc = BlockPacked ? 0.0f : load_fp8_scale(d_scales + rr);
        avx512_fp8_rows_dot_f32<1, NT, BlockPacked>(wp, &sc, nblocks, inputs, res1);
        const int o = r - row_begin;
        for (int t = 0; t < NT; ++t) outs[t][o] = res1[0][t];
    }
}

template <bool BlockPacked>
void avx512_fp8_rows_dispatch(const uint8_t* w, const float* row_scale,
                              const float* const* inputs, int cols, int count, float* out) {
    for (int i = 0; i < count;) {
        const int n = std::min(kFp8MaxT, count - i);
        switch (n) {
            case 1: avx512_fp8_rows_impl<1, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 2: avx512_fp8_rows_impl<2, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 3: avx512_fp8_rows_impl<3, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 4: avx512_fp8_rows_impl<4, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 5: avx512_fp8_rows_impl<5, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 6: avx512_fp8_rows_impl<6, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            case 7: avx512_fp8_rows_impl<7, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
            default: avx512_fp8_rows_impl<8, BlockPacked>(w, row_scale, inputs + i, cols, out + i); break;
        }
        i += n;
    }
}

template <bool BlockPacked>
void avx512_fp8_gate_up_dispatch(
    const uint8_t* g_w, const float* g_scales,
    const uint8_t* u_w, const float* u_scales,
    const float* const* inputs, int cols, int count,
    int row_begin, int row_end, int up_row_offset,
    bool geglu, float g_proj_scale, float u_proj_scale,
    float* const* acts) {
    for (int i = 0; i < count;) {
        const int n = std::min(kFp8MaxT, count - i);
        switch (n) {
            case 1: avx512_fp8_gate_up_chunk_impl<1, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 2: avx512_fp8_gate_up_chunk_impl<2, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 3: avx512_fp8_gate_up_chunk_impl<3, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 4: avx512_fp8_gate_up_chunk_impl<4, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 5: avx512_fp8_gate_up_chunk_impl<5, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 6: avx512_fp8_gate_up_chunk_impl<6, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            case 7: avx512_fp8_gate_up_chunk_impl<7, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
            default: avx512_fp8_gate_up_chunk_impl<8, BlockPacked>(g_w, g_scales, u_w, u_scales, inputs + i, cols, row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts + i); break;
        }
        i += n;
    }
}

template <bool BlockPacked>
void avx512_fp8_down_dispatch(
    const uint8_t* d_w, const float* d_scales,
    const float* const* inputs, int cols, int count,
    int row_begin, int row_end,
    float* const* outs) {
    for (int i = 0; i < count;) {
        const int n = std::min(kFp8MaxT, count - i);
        switch (n) {
            case 1: avx512_fp8_down_chunk_impl<1, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 2: avx512_fp8_down_chunk_impl<2, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 3: avx512_fp8_down_chunk_impl<3, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 4: avx512_fp8_down_chunk_impl<4, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 5: avx512_fp8_down_chunk_impl<5, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 6: avx512_fp8_down_chunk_impl<6, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            case 7: avx512_fp8_down_chunk_impl<7, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
            default: avx512_fp8_down_chunk_impl<8, BlockPacked>(d_w, d_scales, inputs + i, cols, row_begin, row_end, outs + i); break;
        }
        i += n;
    }
}

}  // namespace

CpuMoeMappedFp8::Dot cpu_moe_avx512_mapped_fp8_dot() {
    return [](const uint8_t* w, const float* row_scale, const float* input, int cols, bool block_packed) {
        return block_packed ? avx512_fp8_dot_impl<true>(w, row_scale, input, cols)
                            : avx512_fp8_dot_impl<false>(w, row_scale, input, cols);
    };
}

CpuMoeMappedFp8::Rows cpu_moe_avx512_mapped_fp8_rows() {
    return [](const uint8_t* w, const float* row_scale, const float* const* inputs,
              int cols, int count, float* out, bool block_packed) {
        if (block_packed) avx512_fp8_rows_dispatch<true>(w, row_scale, inputs, cols, count, out);
        else avx512_fp8_rows_dispatch<false>(w, row_scale, inputs, cols, count, out);
    };
}

CpuMoeMappedFp8::GateUpChunk cpu_moe_avx512_mapped_fp8_gate_up_chunk() {
    return [](const uint8_t* g_w, const float* g_scales,
              const uint8_t* u_w, const float* u_scales,
              const float* const* inputs, int cols, int count,
              int row_begin, int row_end, int up_row_offset,
              bool geglu, float g_proj_scale, float u_proj_scale,
              float* const* acts, bool block_packed) {
        if (block_packed)
            avx512_fp8_gate_up_dispatch<true>(g_w, g_scales, u_w, u_scales, inputs, cols, count,
                                              row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts);
        else
            avx512_fp8_gate_up_dispatch<false>(g_w, g_scales, u_w, u_scales, inputs, cols, count,
                                               row_begin, row_end, up_row_offset, geglu, g_proj_scale, u_proj_scale, acts);
    };
}

CpuMoeMappedFp8::DownChunk cpu_moe_avx512_mapped_fp8_down_chunk() {
    return [](const uint8_t* d_w, const float* d_scales,
              const float* const* inputs, int cols, int count,
              int row_begin, int row_end, float* const* outs, bool block_packed) {
        if (block_packed)
            avx512_fp8_down_dispatch<true>(d_w, d_scales, inputs, cols, count, row_begin, row_end, outs);
        else
            avx512_fp8_down_dispatch<false>(d_w, d_scales, inputs, cols, count, row_begin, row_end, outs);
    };
}

namespace cpu_moe_repack {
namespace {

__m512i pair_codes(const uint8_t* w) {
    const auto p = _mm512_broadcast_i64x4(load_codes(w));
    return _mm512_and_si512(_mm512_mask_srli_epi16(p, 0xffff0000u, p, 4), _mm512_set1_epi8(15));
}

template<DType Type>
struct RepackedDecode512 {
    struct SignedPair { __m512i magnitude; __mmask64 signs; };
    static constexpr bool split_scale = Type == DType::Q3_K;
    static constexpr int bias_shift = Type == DType::IQ3_XXS ? 6 : Type == DType::IQ3_S ? 4 : 7;
    using Pair = std::conditional_t<split_scale, SignedPair, __m512i>;

    static FUSIONRT_MOE_INLINE Pair pair(const uint8_t* w) {
        const auto table = _mm512_broadcast_i32x4(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(nibble_grid<Type>())));
        const auto codes = pair_codes(w);
        if constexpr (split_scale) {
            const auto q = _mm512_shuffle_epi8(table, codes);
            return {_mm512_abs_epi8(q), _mm512_movepi8_mask(q)};
        } else {
            // VNNI accepts unsigned weights. For 32-channel scales, the existing
            // activation sum cheaply removes a constant bias (no sign masks).
            const auto shifted = _mm512_add_epi8(table, _mm512_set1_epi8(static_cast<char>(1 << bias_shift)));
            return _mm512_shuffle_epi8(shifted, codes);
        }
    }

    template<int First>
    static FUSIONRT_MOE_INLINE auto load(const uint8_t* w) {
        return std::array{pair(w + First * 16), pair(w + (First + 2) * 16)};
    }

    static FUSIONRT_MOE_INLINE __m512i dot(const Pair& w, const CpuQ8Small* x) {
        const auto a = join(load_bytes(x[0].values), load_bytes(x[1].values));
        if constexpr (split_scale) {
            const auto signed_a = _mm512_mask_sub_epi8(a, w.signs, _mm512_setzero_si512(), a);
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w.magnitude, signed_a);
        } else {
            return _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
        }
    }

    static FUSIONRT_MOE_INLINE __m256i dot4(const std::array<Pair, 2>& w, const CpuQ8Small* x) {
        const auto lo = dot(w[0], x), hi = dot(w[1], x + 2);
        const auto sums = reduce_four_groups(_mm512_castsi512_si256(lo), _mm512_extracti64x4_epi64(lo, 1),
                                            _mm512_castsi512_si256(hi), _mm512_extracti64x4_epi64(hi, 1));
        if constexpr (split_scale) return sums;
        else {
            // The finish combines the two halves in integer precision before scaling.
            const auto correction = _mm_slli_epi32(_mm_setr_epi32(x[0].sum, x[1].sum, x[2].sum, x[3].sum), bias_shift);
            return _mm256_inserti128_si256(sums, _mm_sub_epi32(_mm256_castsi256_si128(sums), correction), 0);
        }
    }

    static FUSIONRT_MOE_INLINE std::array<int, 2> dot_pair(const Pair& w, const CpuQ8Small* x) {
        static_assert(!split_scale);
        const auto d = dot(w, x);
        return {horizontal_sum(_mm512_castsi512_si256(d)) - x[0].sum * (1 << bias_shift),
                horizontal_sum(_mm512_extracti64x4_epi64(d, 1)) - x[1].sum * (1 << bias_shift)};
    }
};

struct RepackedQ4Vnni {
    using Vec = __m512i;
    struct Pair { Vec values, scales; };
    static int sum(Vec v) {
        return horizontal_sum(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)));
    }
    static FUSIONRT_MOE_INLINE Pair pair(const uint8_t* w, const uint8_t* scales) {
        return {pair_codes(w), join(_mm256_set1_epi32(scales[0]), _mm256_set1_epi32(scales[1]))};
    }
    static FUSIONRT_MOE_INLINE Vec accumulate(Vec sum, const Pair& p, const int8_t* x) {
        const auto q = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p.values, _mm512_loadu_si512(x));
        return _mm512_add_epi32(sum, _mm512_mullo_epi32(q, p.scales));
    }
};
}  // namespace

CpuMoeQ8SmallDot vnni_small_dot(DType type) {
    return visit_small_repacked<RepackedDecode512>(type, []<class Kernel> { return repacked_dot<Kernel>; });
}

CpuMoeQ8SmallRows vnni_small_rows(DType type) {
    return visit_small_repacked<RepackedDecode512>(type, []<class Kernel> { return repacked_rows<Kernel>; });
}

CpuMoeQ8Dot vnni_q8_dot(DType type) {
    return type == DType::Q4_K ? repacked_dot<RepackedQ4<RepackedQ4Vnni>> : nullptr;
}

CpuMoeQ8Rows vnni_q8_rows(DType type) {
    return type == DType::Q4_K ? repacked_rows<RepackedQ4<RepackedQ4Vnni>> : nullptr;
}
}  // namespace cpu_moe_repack
}  // namespace fusionrt
