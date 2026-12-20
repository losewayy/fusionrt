#include "cpu_moe_repack.h"
#include "fusionrt/arena_mark.h"
#include "fusionrt/weight_codec.h"
#include <array>
#include <chrono>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <tuple>

namespace fusionrt {
namespace {
using namespace cpu_moe_repack;

template<DType Type>
constexpr int nibble_index(int q) {
    if constexpr (Type == DType::Q3_K) {
        return q + 4;
    } else {
        const int magnitude = q < 0 ? -q : q;
        return (magnitude >> (Type == DType::IQ3_XXS ? 3 : 1)) | (q < 0 ? 8 : 0);
    }
}

template<DType Type, size_t N>
constexpr bool grid_matches(const uint32_t (&table)[N]) {
    for (auto word : table) {
        for (int j = 0; j < 4; ++j) {
            const int q = (word >> (8 * j)) & 255;
            if (grid<Type>[nibble_index<Type>(q)] != q || grid<Type>[nibble_index<Type>(-q)] != -q)
                return false;
        }
    }
    return true;
}
static_assert(grid_matches<DType::IQ3_XXS>(codec_detail::iq3xxs_grid));
static_assert(grid_matches<DType::IQ3_S>(codec_detail::iq3s_grid));

template<DType Type>
void repack_block(const uint8_t* src, uint8_t* codes, uint8_t* meta) {
    using namespace codec_detail;
    if constexpr (Type == DType::Q4_K) {
        std::memcpy(codes, src + 16, kCodes);
        std::memcpy(meta, src, 4);
        for (int g = 0; g < 8; ++g) {
            const unsigned sm = unpack_k_scale_min(src + 4, g);
            meta[4 + g] = static_cast<uint8_t>(sm & 63);
            meta[12 + g] = static_cast<uint8_t>(sm >> 8);
        }
    } else {
        std::memcpy(meta, src + (Type == DType::Q3_K ? 108 : 0), 2);
        for (int g = 0; g < 8; ++g) {
            if constexpr (Type == DType::Q3_K) {
                for (int h = 0; h < 2; ++h) {
                    const int i = 2 * g + h;
                    const int low = (src[96 + i % 8] >> (4 * (i / 8))) & 15;
                    const int high = (src[104 + i % 4] >> (2 * (i / 4))) & 3;
                    meta[2 + i] = static_cast<uint8_t>((low | (high << 4)) - 32);
                }
            } else if constexpr (Type == DType::IQ4_XS) {
                const int low = (src[4 + g / 2] >> (4 * (g % 2))) & 15;
                const int high = (le16(src + 2) >> (2 * g)) & 3;
                meta[2 + g] = static_cast<uint8_t>((low | (high << 4)) - 32);
            } else {
                const int scale = Type == DType::IQ3_XXS ? src[69 + 4 * g] >> 4 :
                    (src[106 + g / 2] >> (4 * (g % 2))) & 15;
                meta[2 + g] = static_cast<uint8_t>(2 * scale + 1);
            }
        }
        // Put each adjacent pair of logical 32-channel groups in a 32-byte
        // vector. Two pairs occupy one aligned cache line at any row width.
        for (int g = 0; g < 8; g += 2) {
            for (int j = 0; j < 8; ++j) {
                if constexpr (Type == DType::IQ4_XS) {
                    const auto lo = WeightCodec<Type>::nibble_word(src, g * 8 + j);
                    const auto hi = WeightCodec<Type>::nibble_word(src, (g + 1) * 8 + j);
                    const uint32_t pair = lo | (hi << 4);
                    std::memcpy(codes + g * 16 + j * 4, &pair, sizeof(pair));
                } else {
                    const auto lo = WeightCodec<Type>::mmq_codebook_word(src, g, j);
                    const auto hi = WeightCodec<Type>::mmq_codebook_word(src, g + 1, j);
                    for (int k = 0; k < 4; ++k) {
                        codes[g * 16 + j * 4 + k] = static_cast<uint8_t>(
                            nibble_index<Type>(signed_byte(lo >> (8 * k))) |
                            (nibble_index<Type>(signed_byte(hi >> (8 * k))) << 4));
                    }
                }
            }
        }
    }
}

CpuMoeRepackedMatrix pack_rows(CpuWorkers& workers, const uint8_t* input, DType type, size_t blocks,
                             size_t rows, size_t stride) {
    if (!rows || rows > std::numeric_limits<size_t>::max() / stride) return {};
    const auto src_block = dtype_type_size(type);
    const auto src_stride = blocks * src_block;
    const auto meta_bytes = metadata_bytes(type);
    // Packing is an optimization. Keep the GGUF path if the companion buffer
    // cannot be allocated (e.g. when a CPU offload is already memory-tight).
    constexpr auto alignment = std::align_val_t{kAlignment};
    auto* data = static_cast<uint8_t*>(::operator new(rows * stride, alignment, std::nothrow));
    if (!data) return {};
    CpuMoeRepackedMatrix result{{data, [](uint8_t* p) { ::operator delete(p, alignment); }}, stride, rows * stride};
    using Pack = void (*)(const uint8_t*, uint8_t*, uint8_t*);
    Pack pack;
    switch (type) {
        case DType::IQ3_XXS: pack = repack_block<DType::IQ3_XXS>; break;
        case DType::IQ3_S: pack = repack_block<DType::IQ3_S>; break;
        case DType::IQ4_XS: pack = repack_block<DType::IQ4_XS>; break;
        case DType::Q3_K: pack = repack_block<DType::Q3_K>; break;
        case DType::Q4_K: pack = repack_block<DType::Q4_K>; break;
        default: return {};
    }
    workers.run(static_cast<int64_t>(rows), [&](int64_t begin, int64_t end) {
        for (auto i = begin; i < end; ++i) {
            const auto* src = input + i * src_stride;
            auto* codes = data + i * stride;
            auto* meta = codes + blocks * kCodes;
            for (size_t b = 0; b < blocks; ++b) pack(src + b * src_block, codes + b * kCodes, meta + b * meta_bytes);
        }
    });
    return result;
}

struct LayoutChoice {
    int decode = 0, prefill = 0; // raw, repacked AVX2, repacked VNNI
    std::array<double, kTileRows> prefill_ns{};
};
constexpr std::array layout_isas{CpuMoeRepackIsa::Auto, CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni};

template<class Activation, class Dot, class Rows, class Quantize>
LayoutChoice benchmark_layouts(CpuWorkers& workers, const uint8_t* raw, size_t raw_stride,
    const CpuMoeRepackedMatrix& packed, size_t channels, int cols, int blocks, Quantize quantize,
    const std::array<Dot, 3>& dots, const std::array<Rows, 3>& tiles) {
    using Clock = std::chrono::steady_clock;
    if (!dots[0] || !tiles[0]) return {};
    std::vector<float> out(channels * kTileRows), x(cols);
    std::vector<Activation> q(static_cast<size_t>(blocks) * kTileRows);
    std::array<const Activation*, kTileRows> inputs{};
    for (int r = 0; r < kTileRows; ++r) {
        for (int j = 0; j < cols; ++j) x[j] = static_cast<float>((j + 11 * r) % 127 - 63) * 0.03125f;
        auto* row = q.data() + r * blocks;
        quantize(x.data(), row, cols);
        inputs[r] = row;
    }
    auto measure = [&](int i, int batch) {
        const auto* data = i ? packed.data.get() : raw;
        const auto stride = i ? packed.stride : raw_stride;
        const auto start = Clock::now();
        workers.run(static_cast<int64_t>(channels), [&](int64_t begin, int64_t end) {
            for (auto row = begin; row < end; ++row) {
                auto* dst = out.data() + row * kTileRows;
                if (batch == 1) dst[0] = dots[i](data + row * stride, inputs[0], cols);
                else tiles[i](data + row * stride, inputs.data(), cols, batch, dst);
            }
        });
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count() / channels;
    };
    auto choose = [&](int batch) {
        constexpr auto inf = std::numeric_limits<double>::infinity();
        std::array best{inf, inf, inf};
        // Rotate order to reduce cache/clock bias; ignore transient worker wakeup stalls.
        for (int pass = 0; pass < 3; ++pass)
            for (int j = 0; j < 3; ++j) {
                const int i = (pass + j) % 3;
                if (dots[i] && tiles[i]) best[i] = std::min(best[i], measure(i, batch));
            }
        const int winner = best[1] < best[2] ? 1 : 2;
        // Do not allocate a companion plane for a gain within timing noise.
        const int selected = best[winner] < best[0] * 0.95 ? winner : 0;
        return std::pair{selected, best[selected]};
    };
    const auto [decode, single_ns] = choose(1);
    const auto [prefill, full_ns] = choose(kTileRows);
    LayoutChoice result{decode, prefill};
    result.prefill_ns.back() = full_ns;
    for (int m = 1; m < kTileRows; ++m) {
        if (m == 1 && decode == prefill) result.prefill_ns[0] = single_ns;
        else {
            // A larger tile should not be priced below a smaller one just due to noise.
            const auto ns = std::min({measure(prefill, m), measure(prefill, m), measure(prefill, m)});
            result.prefill_ns[m - 1] = std::min(full_ns, ns);
        }
        if (m > 1) result.prefill_ns[m - 1] = std::max(result.prefill_ns[m - 2], result.prefill_ns[m - 1]);
    }
    return result;
}

LayoutChoice choose_layout(CpuWorkers& workers, DType type, const uint8_t* raw, size_t rows, int cols, size_t stride) {
    // Bounded sample of real weights, not a single hot dot. Cache by shape and worker count.
    constexpr size_t sample_budget = 32 * size_t{1024} * 1024;
    const auto count = std::min({rows, sample_budget / stride, static_cast<size_t>(workers.count()) * 256});
    if (count < static_cast<size_t>(workers.count()) * 32) return {};
    static std::mutex mutex;
    static std::map<std::tuple<DType, int, int, size_t>, LayoutChoice> cache;
    std::lock_guard lock(mutex);
    const auto key = std::tuple{type, cols, workers.count(), count};
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    const auto packed = pack_rows(workers, raw, type, cols / 256, count, stride);
    if (!packed.data) return {};
    const auto raw_stride = row_nbytes(type, cols);
    constexpr auto avx2 = CpuMoeRepackIsa::Avx2, vnni = CpuMoeRepackIsa::Vnni;
    LayoutChoice choice;
    if (type == DType::Q4_K) {
        choice = benchmark_layouts<CpuQ8K>(workers, raw, raw_stride, packed, count, cols, cols / 256, cpu_moe_quantize_q8,
            std::array{cpu_moe_q8_dot(type), cpu_moe_repacked_q8_dot(type, avx2), cpu_moe_repacked_q8_dot(type, vnni)},
            std::array{cpu_moe_q8_rows(type), cpu_moe_repacked_q8_rows(type, avx2), cpu_moe_repacked_q8_rows(type, vnni)});
    } else {
        auto raw_rows = cpu_moe_vnni_basis_q8_rows(type);
        if (!raw_rows) raw_rows = cpu_moe_basis_q8_rows(type);
        choice = benchmark_layouts<CpuQ8Small>(workers, raw, raw_stride, packed, count, cols, cols / 32,
            cpu_moe_quantize_q8_small,
            std::array{cpu_moe_basis_q8_dot(type), cpu_moe_repacked_small_dot(type, avx2), cpu_moe_repacked_small_dot(type, vnni)},
            std::array{raw_rows, cpu_moe_repacked_small_rows(type, avx2), cpu_moe_repacked_small_rows(type, vnni)});
    }
    cache.emplace(key, choice);
    return choice;
}
}  // namespace

CpuMoeRepackedMatrix cpu_moe_prepare_weight(CpuWorkers& workers, const HostTensor& weights,
                                           CpuMoeRepackPolicy policy, CpuMoeMode mode) {
    const auto type = weights.desc.dtype;
    if (!cpu_moe_can_repack(type, mode)) return {};
    const auto meta_bytes = metadata_bytes(type);
    if (weights.desc.ndim == 0 || weights.bytes().empty() || !meta_bytes ||
        (!cpu_moe_repacked_small_dot(type) && !cpu_moe_repacked_q8_dot(type))) return {};
    const auto cols = weights.desc.shape[weights.desc.ndim - 1];
    if (cols <= 0 || cols % 256 || cols > std::numeric_limits<int>::max()) return {};
    const auto blocks = static_cast<size_t>(cols / 256);
    const auto input = weights.payload();
    const auto rows = input.size() / row_nbytes(type, cols);
    const auto stride = detail::checked_align_up(blocks * (kCodes + meta_bytes), kAlignment);
    if (policy == CpuMoeRepackPolicy::Always) return pack_rows(workers, input.data(), type, blocks, rows, stride);
    const auto choice = choose_layout(workers, type, input.data(), rows, static_cast<int>(cols), stride);
    auto result = choice.decode || choice.prefill ? pack_rows(workers, input.data(), type, blocks, rows, stride)
                                                 : CpuMoeRepackedMatrix{};
    result.pack_decode = choice.decode != 0;
    result.pack_prefill = choice.prefill != 0;
    result.decode_isa = layout_isas[choice.decode];
    result.prefill_isa = layout_isas[choice.prefill];
    if (!result.pack_prefill || result.data) result.prefill_ns = choice.prefill_ns;
    return result;
}
}  // namespace fusionrt
