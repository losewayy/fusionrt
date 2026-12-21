#pragma once

#include "../io/ssd_pager.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace fusionrt {

// N-gram hashing is over raw token IDs only; vision features never replace them.
inline constexpr uint64_t kNgramSeed2 = 0x243F6A8885A308D3ull;
inline constexpr uint64_t kNgramSeed3 = 0x13198A2E03707344ull;

// Both return a bucket index in [0, num_buckets). Negative token IDs (context
// sentinels) are still mixed deterministically as their two's-complement bits.
uint64_t ngram_hash_2(int32_t t_prev, int32_t t_curr, uint64_t num_buckets);
uint64_t ngram_hash_3(int32_t t_prev2, int32_t t_prev1, int32_t t_curr, uint64_t num_buckets);

enum class NgramRowFormat { F32, F16, BF16, Q4_0, NF4, IQ4_NL, FP8_E4M3, NVFP4 };

// Bytes per stored row. Quantized formats pack blocks of 32 elements (18 bytes
// for Q4_0/NF4), padding the final partial block.
size_t ngram_row_bytes(NgramRowFormat format, int embed_dim);
const char* ngram_row_format_name(NgramRowFormat format);

// NF4 (NormalFloat4, QLoRA/NInfer codebook): per 32-element block a little
// endian fp16 absmax scale followed by 16 packed bytes; low nibble is the even
// element index and high nibble the odd one.
void encode_nf4_row(const float* src, uint8_t* dst, int cols);
void decode_nf4_row(const uint8_t* src, float* dst, int cols);

// Decodes any supported row encoding into cols FP32 values.
void decode_ngram_row(NgramRowFormat format, const uint8_t* src, float* dst, int cols);

struct NgramPleConfig {
    std::string path;
    uint64_t data_offset = 0;
    uint64_t bucket_count = 0;
    int embed_dim = 0;
    NgramRowFormat format = NgramRowFormat::NF4;
    size_t ram_budget_bytes = 256ull * 1024 * 1024;
    size_t max_ram_budget_bytes = 0;  // 0 = honor caller/placement ram_budget_bytes without artificial cap
    int io_threads = 12;
    float combine_scale = 0.5f;
};

struct NgramRowIds {
    uint64_t row_2g = 0;
    uint64_t row_3g = 0;
};

// Row buckets for position `index` of `tokens`, whose preceding tokens are
// prev1 (immediately before tokens[0]) and prev2 (before that). Missing
// context is passed through as a sentinel and hashed deterministically.
NgramRowIds ngram_row_ids(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1, size_t index,
                          uint64_t num_buckets);

// Tier 3A PLE table: every row lives on SSD, pulled through a bounded RAM LRU
// and combined as (row_2g + row_3g) * combine_scale.
class NgramPleTable {
public:
    explicit NgramPleTable(const NgramPleConfig& config);
    ~NgramPleTable();

    NgramPleTable(const NgramPleTable&) = delete;
    NgramPleTable& operator=(const NgramPleTable&) = delete;
    NgramPleTable(NgramPleTable&&) = delete;
    NgramPleTable& operator=(NgramPleTable&&) = delete;

    // Warms the 2-gram/3-gram rows for every token so disk reads overlap with
    // earlier layer compute.
    void prefetch_tokens(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1);

    // Writes [tokens.size(), embed_dim] FP32 rows into out_f32.
    void lookup_tokens(std::span<const int32_t> tokens, int32_t prev2, int32_t prev1, float* out_f32);

    const NgramPleConfig& config() const { return config_; }
    int embed_dim() const { return config_.embed_dim; }
    size_t row_bytes() const { return pager_.row_bytes(); }
    io::SsdPagerStats stats() const { return pager_.stats(); }
    void close() { pager_.close(); }

private:
    NgramPleConfig config_;
    io::SsdPager pager_;
    std::vector<uint64_t> row_ids_;
    std::vector<uint8_t> row_scratch_;
    std::vector<float> decode_2g_;
    std::vector<float> decode_3g_;
};

// Causal dilated depthwise conv state. Only the trailing (kernel_size - 1) *
// dilation input rows are kept; the n-gram table is never part of the state.
struct PleConvState {
    std::vector<float> history;  // [(kernel_size - 1) * dilation, channels]
    int32_t prev2_token = -1;
    int32_t prev1_token = -1;
};

// Weight layout is [kernel_size, channels] with tap 0 the oldest input at
// t - (kernel_size - 1) * dilation and tap kernel_size - 1 the current t.
// bias/gate are optional; a gate applies sigmoid(gate) multiplicatively.
// Batch (M > 1) and per-step (M == 1) evaluation produce identical results.
void ple_dilated_depthwise_conv1d_f32(const float* input, const float* weight, const float* bias,
                                      const float* gate, float* output, PleConvState& state, int M,
                                      int channels, int kernel_size, int dilation);

// Qwen4Exp multi-head n-gram PLE table backed by Tier 3 SsdPager (zero full-table RAM copy).
// Exact upstream hash: mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1]);
// row[h_i] = mixed_n % head_vocab_sizes[h_i] + head_offsets[h_i].
// An EOS token in the predecessor window cuts everything at or before it to EOS.
struct Qwen4PleConfig {
    std::string path;
    uint64_t data_offset = 0;
    uint64_t row_count = 0;
    int head_dim = 128;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int32_t eos_token_id = 248044;
    int32_t image_token_id = 248056;
    float scale = 1.0f;
    NgramRowFormat format = NgramRowFormat::IQ4_NL;
    std::vector<uint64_t> layer_multipliers;
    std::vector<uint64_t> head_offsets;
    std::vector<uint64_t> head_vocab_sizes;
    std::vector<io::SsdPagerConfig::FileSegment> segments;
    size_t ram_budget_bytes = 256ull * 1024 * 1024;
    int io_threads = 12;

    int total_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int output_dim() const { return total_heads() * head_dim; }
};

class Qwen4PleTable {
public:
    explicit Qwen4PleTable(const Qwen4PleConfig& config);
    ~Qwen4PleTable();

    Qwen4PleTable(const Qwen4PleTable&) = delete;
    Qwen4PleTable& operator=(const Qwen4PleTable&) = delete;

    // Look up [tokens.size(), total_heads * head_dim] FP32 embeddings.
    // prev_tokens holds up to (ngram_size - 1) preceding tokens in oldest-first order
    // (negative values or missing entries are treated as EOS).
    void lookup_tokens(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens, float* out_f32);
    void prefetch_tokens(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens);

    const Qwen4PleConfig& config() const { return config_; }
    io::SsdPagerStats stats() const { return pager_.stats(); }
    void close() { pager_.close(); }

private:
    void compute_row_ids(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens,
                         std::vector<uint64_t>& out_rows) const;

    Qwen4PleConfig config_;
    io::SsdPager pager_;
    std::vector<uint64_t> row_ids_;
    std::vector<uint8_t> row_scratch_;
};

// Returns explicit_path if given (throwing if missing), else the first existing
// sibling of model_path among <stem>.ngram.gguf, <stem>-ngram.gguf,
// ngram_table.gguf, and ngram.bin (case-insensitive on Windows); "" if none.
std::string discover_ngram_sidecar(const std::string& model_path, const std::string& explicit_path = {});

}  // namespace fusionrt
