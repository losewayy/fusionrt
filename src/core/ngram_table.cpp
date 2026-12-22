#include "ngram_table.h"

#include "fusionrt/types.h"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace fusionrt {

namespace {

inline uint64_t splitmix64(uint64_t value) {
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

inline uint64_t mix_token(uint64_t hash, int32_t token, uint64_t multiplier) {
    return splitmix64(hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(token)) * multiplier));
}

inline uint16_t read_u16_le(const uint8_t* src) {
    uint16_t value = 0;
    std::memcpy(&value, src, sizeof(value));
    return value;
}

inline void write_u16_le(uint8_t* dst, uint16_t value) { std::memcpy(dst, &value, sizeof(value)); }

constexpr size_t kQuantBlockBytes = 18;  // fp16 scale + 16 packed nibble bytes
constexpr int kQuantBlockElems = 32;

constexpr std::array<float, 16> kNvfp4Fp4Lut = []() constexpr {
    std::array<float, 16> table{};
    for (int i = 0; i < 16; ++i) table[static_cast<size_t>(i)] = static_cast<float>(codec_detail::kvalues_fp4[i]);
    return table;
}();

constexpr float nvfp4_scale_lut_entry(uint8_t encoded) {
    // Exact match to codec_detail::nvfp4_scale in weight_codec.h.
    if (encoded == 127u) return 0.f;
    const unsigned u = encoded & 127u;
    const unsigned exp = u >> 3;
    const unsigned mant = u & 7u;
    return exp ? std::bit_cast<float>(((exp + 119u) << 23) | (mant << 20))
               : static_cast<float>(mant) * (1.f / 1024.f);
}

constexpr std::array<float, 256> kNvfp4ScaleLut = []() constexpr {
    std::array<float, 256> table{};
    for (int i = 0; i < 256; ++i) table[static_cast<size_t>(i)] = nvfp4_scale_lut_entry(static_cast<uint8_t>(i));
    return table;
}();

template <bool HasScale>
inline void decode_nvfp4_row(const uint8_t* src, float* dst, int cols, float out_scale) {
    constexpr int block = static_cast<int>(dtype_block_size(DType::NVFP4));
    constexpr size_t block_bytes = dtype_type_size(DType::NVFP4);
    static_assert(block == 64 && block_bytes == 36);
    for (int i = 0; i < cols; i += block) {
        for (int g = 0; g < 4; ++g) {
            const float s = kNvfp4ScaleLut[src[g]];
            const uint8_t* const p = src + 4 + g * 8;
            float* const out = dst + i + g * 16;
            for (int l = 0; l < 8; ++l) {
                const uint8_t packed = p[l];
                float lo = s * kNvfp4Fp4Lut[packed & 0x0Fu];
                float hi = s * kNvfp4Fp4Lut[packed >> 4];
                if constexpr (HasScale) {
                    lo *= out_scale;
                    hi *= out_scale;
                }
                out[l] = lo;
                out[8 + l] = hi;
            }
        }
        src += block_bytes;
    }
}

// QLoRA / NInfer NF4 codebook (16 levels, roughly normal quantiles).
constexpr float kNf4Codebook[16] = {
    -1.0f,        -0.6961928f,  -0.52507305f, -0.39491749f, -0.28444138f, -0.18477343f,
    -0.09105004f, 0.0f,         0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
    0.44070983f,  0.56261700f,  0.72295684f,  1.0f,
};

int nearest_nf4_level(float value) {
    int best = 0;
    float best_error = std::fabs(value - kNf4Codebook[0]);
    for (int i = 1; i < 16; ++i) {
        const float error = std::fabs(value - kNf4Codebook[i]);
        if (error < best_error) {
            best_error = error;
            best = i;
        }
    }
    return best;
}

std::filesystem::path path_from_utf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

#ifdef _WIN32
std::string ascii_lower(std::string text) {
    for (char& c : text)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return text;
}
#endif

}  // namespace

uint64_t ngram_hash_2(int32_t t_prev, int32_t t_curr, uint64_t num_buckets) {
    if (num_buckets == 0) throw std::invalid_argument("ngram_hash_2: num_buckets must be > 0");
    uint64_t hash = kNgramSeed2;
    hash = mix_token(hash, t_prev, 0xC2B2AE3D27D4EB4Full);
    hash = mix_token(hash, t_curr, 0x9E3779B97F4A7C15ull);
    return hash % num_buckets;
}

uint64_t ngram_hash_3(int32_t t_prev2, int32_t t_prev1, int32_t t_curr, uint64_t num_buckets) {
    if (num_buckets == 0) throw std::invalid_argument("ngram_hash_3: num_buckets must be > 0");
    uint64_t hash = kNgramSeed3;
    hash = mix_token(hash, t_prev2, 0x165667B19E3779F9ull);
    hash = mix_token(hash, t_prev1, 0xC2B2AE3D27D4EB4Full);
    hash = mix_token(hash, t_curr, 0x9E3779B97F4A7C15ull);
    return hash % num_buckets;
}

size_t ngram_row_bytes(NgramRowFormat format, int embed_dim) {
    if (embed_dim <= 0) throw std::invalid_argument("ngram_row_bytes: embed_dim must be > 0");
    const size_t cols = static_cast<size_t>(embed_dim);
    switch (format) {
        case NgramRowFormat::F32: return cols * sizeof(float);
        case NgramRowFormat::FP8_E4M3: return cols;
        case NgramRowFormat::NVFP4: return row_nbytes(DType::NVFP4, embed_dim);
        case NgramRowFormat::F16:
        case NgramRowFormat::BF16: return cols * sizeof(uint16_t);
        case NgramRowFormat::Q4_0:
        case NgramRowFormat::NF4:
        case NgramRowFormat::IQ4_NL: return ((cols + kQuantBlockElems - 1) / kQuantBlockElems) * kQuantBlockBytes;
        default: throw std::invalid_argument("ngram_row_bytes: unknown row format");
    }
}

const char* ngram_row_format_name(NgramRowFormat format) {
    switch (format) {
        case NgramRowFormat::F32: return "F32";
        case NgramRowFormat::F16: return "F16";
        case NgramRowFormat::BF16: return "BF16";
        case NgramRowFormat::Q4_0: return "Q4_0";
        case NgramRowFormat::NF4: return "NF4";
        case NgramRowFormat::IQ4_NL: return "IQ4_NL";
        case NgramRowFormat::FP8_E4M3: return "FP8_E4M3";
        case NgramRowFormat::NVFP4: return "NVFP4";
        default: return "UNKNOWN";
    }
}

void encode_nf4_row(const float* src, uint8_t* dst, int cols) {
    if (cols <= 0) throw std::invalid_argument("encode_nf4_row: cols must be > 0");
    if (src == nullptr || dst == nullptr) throw std::invalid_argument("encode_nf4_row: null buffer");
    const int blocks = (cols + kQuantBlockElems - 1) / kQuantBlockElems;
    for (int block = 0; block < blocks; ++block) {
        const int base = block * kQuantBlockElems;
        const int count = std::min(kQuantBlockElems, cols - base);
        float abs_max = 0.0f;
        for (int i = 0; i < count; ++i) abs_max = std::max(abs_max, std::fabs(src[base + i]));
        uint8_t* const out = dst + static_cast<size_t>(block) * kQuantBlockBytes;
        write_u16_le(out, fp32_to_fp16(abs_max));
        const float inverse = abs_max > 0.0f ? 1.0f / abs_max : 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int even = 2 * i;
            const int odd = even + 1;
            const int level_even = nearest_nf4_level(even < count ? src[base + even] * inverse : 0.0f);
            const int level_odd = nearest_nf4_level(odd < count ? src[base + odd] * inverse : 0.0f);
            out[2 + i] = static_cast<uint8_t>(level_even | (level_odd << 4));
        }
    }
}

void decode_nf4_row(const uint8_t* src, float* dst, int cols) {
    if (cols <= 0) throw std::invalid_argument("decode_nf4_row: cols must be > 0");
    if (src == nullptr || dst == nullptr) throw std::invalid_argument("decode_nf4_row: null buffer");
    const int blocks = (cols + kQuantBlockElems - 1) / kQuantBlockElems;
    for (int block = 0; block < blocks; ++block) {
        const int base = block * kQuantBlockElems;
        const uint8_t* const in = src + static_cast<size_t>(block) * kQuantBlockBytes;
        const float scale = fp16_to_fp32(read_u16_le(in));
        for (int i = 0; i < 16; ++i) {
            const int even = base + 2 * i;
            const int odd = even + 1;
            const uint8_t packed = in[2 + i];
            if (even < cols) dst[even] = kNf4Codebook[packed & 0x0F] * scale;
            if (odd < cols) dst[odd] = kNf4Codebook[packed >> 4] * scale;
        }
    }
}

void decode_ngram_row(NgramRowFormat format, const uint8_t* src, float* dst, int cols) {
    if (cols <= 0) throw std::invalid_argument("decode_ngram_row: cols must be > 0");
    if (src == nullptr || dst == nullptr) throw std::invalid_argument("decode_ngram_row: null buffer");
    switch (format) {
        case NgramRowFormat::F32:
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            return;
        case NgramRowFormat::NVFP4: {
            constexpr int block = static_cast<int>(dtype_block_size(DType::NVFP4));
            if (cols % block) throw std::invalid_argument("Invalid NVFP4 row width");
            decode_nvfp4_row<false>(src, dst, cols, 1.0f);
            return;
        }
        case NgramRowFormat::FP8_E4M3:
            for (int i = 0; i < cols; ++i) dst[i] = codec_detail::fp8_value<DType::F8_E4M3>(src[i]);
            return;
        case NgramRowFormat::F16:
            for (int i = 0; i < cols; ++i) dst[i] = fp16_to_fp32(read_u16_le(src + 2 * i));
            return;
        case NgramRowFormat::BF16:
            for (int i = 0; i < cols; ++i) dst[i] = bf16_to_fp32(read_u16_le(src + 2 * i));
            return;
        case NgramRowFormat::Q4_0: {
            const int blocks = (cols + kQuantBlockElems - 1) / kQuantBlockElems;
            for (int block = 0; block < blocks; ++block) {
                const int base = block * kQuantBlockElems;
                const uint8_t* const in = src + static_cast<size_t>(block) * kQuantBlockBytes;
                const float scale = fp16_to_fp32(read_u16_le(in));
                for (int i = 0; i < 16; ++i) {
                    const int low = base + i;
                    const int high = low + 16;
                    const uint8_t packed = in[2 + i];
                    if (low < cols) dst[low] = scale * static_cast<float>(static_cast<int>(packed & 0x0F) - 8);
                    if (high < cols) dst[high] = scale * static_cast<float>(static_cast<int>(packed >> 4) - 8);
                }
            }
            return;
        }
        case NgramRowFormat::NF4:
            decode_nf4_row(src, dst, cols);
            return;
        case NgramRowFormat::IQ4_NL: {
            const int blocks = (cols + kQuantBlockElems - 1) / kQuantBlockElems;
            for (int block = 0; block < blocks; ++block) {
                const int base = block * kQuantBlockElems;
                const uint8_t* const in = src + static_cast<size_t>(block) * kQuantBlockBytes;
                const float scale = fp16_to_fp32(read_u16_le(in));
                for (int i = 0; i < 16; ++i) {
                    const int low = base + i;
                    const int high = low + 16;
                    const uint8_t packed = in[2 + i];
                    if (low < cols) dst[low] = scale * static_cast<float>(codec_detail::kvalues_iq4nl[packed & 0x0F]);
                    if (high < cols) dst[high] = scale * static_cast<float>(codec_detail::kvalues_iq4nl[packed >> 4]);
                }
            }
            return;
        }
        default: throw std::invalid_argument("decode_ngram_row: unknown row format");
    }
}

NgramRowIds ngram_row_ids(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1, size_t index,
                          uint64_t num_buckets) {
    if (index >= tokens.size()) throw std::out_of_range("ngram_row_ids: index outside tokens");
    const int32_t curr = tokens[index];
    const int32_t p1 = index >= 1 ? tokens[index - 1] : prev1;
    const int32_t p2 = index >= 2 ? tokens[index - 2] : (index == 1 ? prev1 : prev2);
    return {ngram_hash_2(p1, curr, num_buckets), ngram_hash_3(p2, p1, curr, num_buckets)};
}

NgramPleTable::NgramPleTable(const NgramPleConfig& config) : config_(config) {
    if (config_.path.empty()) throw std::invalid_argument("NgramPleTable: path is empty");
    if (config_.embed_dim <= 0) throw std::invalid_argument("NgramPleTable: embed_dim must be > 0");
    if (config_.bucket_count == 0) throw std::invalid_argument("NgramPleTable: bucket_count must be > 0");
    if (!std::isfinite(config_.combine_scale)) throw std::invalid_argument("NgramPleTable: combine_scale is not finite");
    if (config_.max_ram_budget_bytes > 0) {
        config_.ram_budget_bytes = std::min(config_.ram_budget_bytes, config_.max_ram_budget_bytes);
    }

    io::SsdPagerConfig pager_config;
    pager_config.path = config_.path;
    pager_config.data_offset = config_.data_offset;
    pager_config.row_count = config_.bucket_count;
    pager_config.row_bytes = ngram_row_bytes(config_.format, config_.embed_dim);
    pager_config.ram_budget_bytes = config_.ram_budget_bytes;
    pager_config.io_threads = config_.io_threads;
    pager_.open(pager_config);

    decode_2g_.resize(static_cast<size_t>(config_.embed_dim));
    decode_3g_.resize(static_cast<size_t>(config_.embed_dim));
}

NgramPleTable::~NgramPleTable() = default;

void NgramPleTable::prefetch_tokens(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1) {
    row_ids_.clear();
    if (tokens.empty()) return;
    row_ids_.resize(tokens.size() * 2);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const NgramRowIds ids = ngram_row_ids(tokens, prev2, prev1, i, config_.bucket_count);
        row_ids_[2 * i] = ids.row_2g;
        row_ids_[2 * i + 1] = ids.row_3g;
    }
    pager_.prefetch_rows(row_ids_);
}

void NgramPleTable::lookup_tokens(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1, float* out_f32) {
    if (tokens.empty()) return;
    if (out_f32 == nullptr) throw std::invalid_argument("NgramPleTable::lookup_tokens: output is null");
    row_ids_.resize(tokens.size() * 2);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const NgramRowIds ids = ngram_row_ids(tokens, prev2, prev1, i, config_.bucket_count);
        row_ids_[2 * i] = ids.row_2g;
        row_ids_[2 * i + 1] = ids.row_3g;
    }
    const size_t stride = pager_.row_bytes();
    row_scratch_.resize(row_ids_.size() * stride);
    pager_.fetch_rows(row_ids_, row_scratch_.data());

    const int dim = config_.embed_dim;
    for (size_t i = 0; i < tokens.size(); ++i) {
        decode_ngram_row(config_.format, row_scratch_.data() + (2 * i) * stride, decode_2g_.data(), dim);
        decode_ngram_row(config_.format, row_scratch_.data() + (2 * i + 1) * stride, decode_3g_.data(), dim);
        float* const out = out_f32 + i * static_cast<size_t>(dim);
        for (int c = 0; c < dim; ++c) out[c] = (decode_2g_[static_cast<size_t>(c)] + decode_3g_[static_cast<size_t>(c)]) *
                                              config_.combine_scale;
    }
}

void ple_dilated_depthwise_conv1d_f32(const float* input, const float* weight, const float* bias,
                                      const float* gate, float* output, PleConvState& state, int M,
                                      int channels, int kernel_size, int dilation) {
    if (channels <= 0 || kernel_size <= 0 || dilation <= 0 || M < 0)
        throw std::invalid_argument("ple_dilated_depthwise_conv1d_f32: invalid shape");
    if (weight == nullptr) throw std::invalid_argument("ple_dilated_depthwise_conv1d_f32: weight is null");
    if (M > 0 && (input == nullptr || output == nullptr))
        throw std::invalid_argument("ple_dilated_depthwise_conv1d_f32: input/output is null");

    const int history_rows = (kernel_size - 1) * dilation;
    const size_t cols = static_cast<size_t>(channels);
    const size_t history_elems = static_cast<size_t>(history_rows) * cols;
    if (state.history.size() != history_elems) {
        if (!state.history.empty())
            throw std::invalid_argument("ple_dilated_depthwise_conv1d_f32: PleConvState::history has the wrong shape");
        state.history.assign(history_elems, 0.0f);
    }
    if (M == 0) return;

    std::vector<float> extended((static_cast<size_t>(history_rows) + static_cast<size_t>(M)) * cols);
    std::copy(state.history.begin(), state.history.end(), extended.begin());
    std::copy(input, input + static_cast<size_t>(M) * cols, extended.begin() + history_elems);

    for (int t = 0; t < M; ++t) {
        const size_t tap_base = static_cast<size_t>(t) * cols;
        for (int c = 0; c < channels; ++c) {
            const size_t channel = static_cast<size_t>(c);
            double sum = bias != nullptr ? static_cast<double>(bias[c]) : 0.0;
            for (int k = 0; k < kernel_size; ++k) {
                const int tau = t - (kernel_size - 1 - k) * dilation;
                const size_t row = static_cast<size_t>(tau + history_rows);
                sum += static_cast<double>(weight[static_cast<size_t>(k) * cols + channel]) *
                       static_cast<double>(extended[row * cols + channel]);
            }
            double value = sum;
            if (gate != nullptr)
                value *= 1.0 / (1.0 + std::exp(-static_cast<double>(gate[tap_base + channel])));
            output[tap_base + channel] = static_cast<float>(value);
        }
    }

    std::copy(extended.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(M) * cols), extended.end(),
              state.history.begin());
}

Qwen4PleTable::Qwen4PleTable(const Qwen4PleConfig& config) : config_(config) {
    if (config_.path.empty() && config_.segments.empty()) throw std::invalid_argument("Qwen4PleTable: path is empty");
    if (config_.head_dim <= 0 || config_.ngram_size < 2 || config_.heads_per_ngram <= 0 || config_.row_count == 0)
        throw std::invalid_argument("Qwen4PleTable: invalid geometry");
    const size_t n_heads = static_cast<size_t>(config_.total_heads());
    if (config_.layer_multipliers.size() < static_cast<size_t>(config_.ngram_size) ||
        config_.head_offsets.size() < n_heads || config_.head_vocab_sizes.size() < n_heads)
        throw std::invalid_argument("Qwen4PleTable: incomplete hash metadata");
    io::SsdPagerConfig pager_config;
    pager_config.path = config_.path;
    pager_config.data_offset = config_.data_offset;
    pager_config.row_count = config_.row_count;
    pager_config.row_bytes = ngram_row_bytes(config_.format, config_.head_dim);
    pager_config.ram_budget_bytes = config_.ram_budget_bytes;
    pager_config.io_threads = config_.io_threads;
    pager_config.segments = config_.segments;
    pager_.open(pager_config);
}

Qwen4PleTable::~Qwen4PleTable() = default;

void Qwen4PleTable::compute_row_ids(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens,
                                    std::vector<uint64_t>& out_rows) const {
    const int n_gram = config_.ngram_size;
    const int per_gram = config_.heads_per_ngram;
    const int n_heads = config_.total_heads();
    const int64_t eos = config_.eos_token_id;
    const size_t n_prev = prev_tokens.size();
    out_rows.resize(tokens.size() * static_cast<size_t>(n_heads));

    std::vector<int64_t> ctx(static_cast<size_t>(n_gram));
    for (size_t i = 0; i < tokens.size(); ++i) {
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (static_cast<size_t>(s) <= i) {
                    t = tokens[i - static_cast<size_t>(s)];
                } else {
                    const size_t back = static_cast<size_t>(s) - i;  // 1 => most recent in prev_tokens
                    if (back <= n_prev) t = prev_tokens[n_prev - back];
                }
            }
            cut = cut || t < 0 || t == eos;
            ctx[static_cast<size_t>(s)] = cut ? eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * config_.layer_multipliers[0];
            for (int j = 1; j < n; ++j)
                mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * config_.layer_multipliers[static_cast<size_t>(j)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const size_t h_i = static_cast<size_t>(base + g);
                const uint64_t row = mixed % config_.head_vocab_sizes[h_i] + config_.head_offsets[h_i];
                out_rows[i * static_cast<size_t>(n_heads) + h_i] = row;
            }
        }
    }
}

void Qwen4PleTable::prefetch_tokens(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens) {
    if (tokens.empty()) return;
    compute_row_ids(tokens, prev_tokens, row_ids_);
    pager_.prefetch_rows(row_ids_);
}

void Qwen4PleTable::lookup_tokens(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens, float* out_f32) {
    if (tokens.empty()) return;
    if (out_f32 == nullptr) throw std::invalid_argument("Qwen4PleTable::lookup_tokens: output is null");
    compute_row_ids(tokens, prev_tokens, row_ids_);
    const size_t stride = pager_.row_bytes();
    row_scratch_.resize(row_ids_.size() * stride);
    pager_.fetch_rows(row_ids_, row_scratch_.data());
    const int head_dim = config_.head_dim;
    const float scale = config_.scale;
    // Batch-only: same conversion and scaling for all heads of this table.
    if (config_.format == NgramRowFormat::FP8_E4M3 && tokens.size() >= 128 &&
        stride == static_cast<size_t>(head_dim)) {
        float values[256];
        for (int code = 0; code < 256; ++code) {
            float value = codec_detail::fp8_value<DType::F8_E4M3>(static_cast<uint8_t>(code));
            if (scale != 1.0f) value *= scale;
            values[code] = value;
        }
        for (size_t i = 0; i < row_scratch_.size(); ++i) out_f32[i] = values[row_scratch_[i]];
        return;
    }
    if (config_.format == NgramRowFormat::NVFP4) {
        constexpr int block = static_cast<int>(dtype_block_size(DType::NVFP4));
        if (head_dim % block) throw std::invalid_argument("Invalid NVFP4 row width");
        if (scale != 1.0f) {
            for (size_t r = 0; r < row_ids_.size(); ++r) {
                decode_nvfp4_row<true>(row_scratch_.data() + r * stride,
                                       out_f32 + r * static_cast<size_t>(head_dim), head_dim, scale);
            }
        } else {
            for (size_t r = 0; r < row_ids_.size(); ++r) {
                decode_nvfp4_row<false>(row_scratch_.data() + r * stride,
                                        out_f32 + r * static_cast<size_t>(head_dim), head_dim, 1.0f);
            }
        }
        return;
    }
    for (size_t r = 0; r < row_ids_.size(); ++r) {
        float* const dst = out_f32 + r * static_cast<size_t>(head_dim);
        decode_ngram_row(config_.format, row_scratch_.data() + r * stride, dst, head_dim);
        if (scale != 1.0f) {
            for (int d = 0; d < head_dim; ++d) dst[d] *= scale;
        }
    }
}

std::string discover_ngram_sidecar(const std::string& model_path, const std::string& explicit_path) {
    namespace fs = std::filesystem;
    if (!explicit_path.empty()) {
        std::error_code error;
        if (!fs::is_regular_file(path_from_utf8(explicit_path), error))
            throw std::runtime_error("N-gram sidecar not found: " + explicit_path);
        return explicit_path;
    }
    if (model_path.empty()) throw std::invalid_argument("discover_ngram_sidecar: model_path is empty");

    const fs::path model = path_from_utf8(model_path);
    const fs::path directory = model.parent_path().empty() ? fs::path(".") : model.parent_path();
    const std::string stem = path_to_utf8(model.stem());
    const std::string candidates[4] = {stem + ".ngram.gguf", stem + "-ngram.gguf", "ngram_table.gguf", "ngram.bin"};

#ifdef _WIN32
    fs::path matches[4];
    std::error_code error;
    for (fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
        std::error_code entry_error;
        if (!it->is_regular_file(entry_error)) continue;
        const std::string name = ascii_lower(path_to_utf8(it->path().filename()));
        for (int i = 0; i < 4; ++i)
            if (matches[i].empty() && name == ascii_lower(candidates[i])) matches[i] = it->path();
    }
    for (const auto& match : matches)
        if (!match.empty()) return path_to_utf8(match);
#else
    for (const auto& candidate : candidates) {
        std::error_code error;
        const fs::path path = directory / path_from_utf8(candidate);
        if (fs::is_regular_file(path, error)) return path_to_utf8(path);
    }
#endif
    return {};
}

}  // namespace fusionrt
