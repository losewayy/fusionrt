#pragma once

#include "../src/core/ngram_table.h"
#include "../src/io/ssd_pager.h"
#include "fusionrt/device_profile.h"
#include "fusionrt/packed_weight_source.h"
#include "fusionrt/types.h"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace fusionrt::test {

namespace tier3_detail {

inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

inline std::filesystem::path unique_temp_path(const char* tag) {
    static std::mt19937_64 rng(std::random_device{}());
    for (int attempt = 0; attempt < 64; ++attempt) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("fusionrt_tier3_" + std::string(tag) + "_" + std::to_string(rng()) + ".tmp");
        std::error_code error;
        if (!std::filesystem::exists(path, error)) return path;
    }
    throw std::runtime_error("Could not allocate a temporary file path");
}

inline std::filesystem::path unique_temp_dir(const char* tag) {
    static std::mt19937_64 rng(std::random_device{}());
    for (int attempt = 0; attempt < 64; ++attempt) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("fusionrt_tier3_" + std::string(tag) + "_" + std::to_string(rng()));
        std::error_code error;
        if (!std::filesystem::exists(path, error) && std::filesystem::create_directory(path, error)) return path;
    }
    throw std::runtime_error("Could not create a temporary directory");
}

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct TempDir {
    std::filesystem::path path;
    ~TempDir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

inline std::string as_utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

inline std::filesystem::path from_utf8(const std::string& text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

inline void write_bytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to create temporary file");
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("Failed to write temporary file");
}

inline void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to create temporary file");
    out << text;
    if (!out) throw std::runtime_error("Failed to write temporary file");
}

inline double rel_l2(std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("Vector size mismatch");
    double error2 = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double diff = static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
        error2 += diff * diff;
        norm2 += static_cast<double>(expected[i]) * static_cast<double>(expected[i]);
    }
    return std::sqrt(error2 / std::max(norm2, 1e-30));
}

inline double max_abs_diff(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) throw std::runtime_error("Vector size mismatch");
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return worst;
}

inline bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

inline void run_ssd_pager_test() {
    std::cout << "  [tier3] SSD pager LRU + prefetch\n";
    constexpr uint64_t kRows = 256;
    constexpr size_t kRowBytes = 512;
    constexpr uint64_t kOffset = 128;
    const auto pattern = [](uint64_t index) { return static_cast<uint8_t>((index * 131u + 17u) & 0xFFu); };
    const auto verify = [&](const std::vector<uint64_t>& ids, const std::vector<uint8_t>& bytes) {
        for (size_t i = 0; i < ids.size(); ++i)
            for (size_t b = 0; b < kRowBytes; ++b) {
                const uint8_t want = pattern(kOffset + ids[i] * kRowBytes + b);
                if (bytes[i * kRowBytes + b] != want)
                    throw std::runtime_error("SsdPager row " + std::to_string(ids[i]) + " byte " +
                                             std::to_string(b) + " did not match the backing file");
            }
    };

    TempFile temp{unique_temp_path("ssd_pager")};
    std::vector<uint8_t> file(kOffset + kRows * kRowBytes);
    for (size_t i = 0; i < kOffset; ++i) file[i] = 0xAA;
    for (size_t i = kOffset; i < file.size(); ++i) file[i] = pattern(i);
    write_bytes(temp.path, file);

    const auto make_config = [&](size_t budget) {
        fusionrt::io::SsdPagerConfig config;
        config.path = as_utf8(temp.path);
        config.data_offset = kOffset;
        config.row_count = kRows;
        config.row_bytes = kRowBytes;
        config.ram_budget_bytes = budget;
        config.io_threads = 3;
        return config;
    };

    {
        fusionrt::io::SsdPager pager(make_config(32 * kRowBytes));

        std::vector<uint64_t> first;
        for (uint64_t i = 0; i < 48; ++i) first.push_back(i);
        std::vector<uint8_t> first_out(first.size() * kRowBytes);
        pager.fetch_rows(first, first_out.data());
        verify(first, first_out);
        const auto cold = pager.stats();
        check(cold.cache_misses == first.size() && cold.cache_hits == 0, "SsdPager cold lookup counts");

        // Warm set of 16 rows fits inside the 32-row budget, so the second
        // fetch issues no reads and must be served entirely from the LRU.
        std::vector<uint64_t> warm(16);
        for (uint64_t i = 0; i < warm.size(); ++i) warm[i] = i;
        std::vector<uint8_t> warm_out(warm.size() * kRowBytes);
        pager.fetch_rows(warm, warm_out.data());
        const auto before_repeat = pager.stats();
        pager.fetch_rows(warm, warm_out.data());
        verify(warm, warm_out);

        const auto stats = pager.stats();
        check(stats.cache_hits - before_repeat.cache_hits == warm.size() &&
              stats.cache_misses == before_repeat.cache_misses, "SsdPager warm lookup counts");
        check(stats.evictions > 0, "SsdPager never evicted with a 32-row budget");
        check(stats.cached_bytes <= 32 * kRowBytes, "SsdPager exceeded the RAM budget");
        check(stats.cached_rows <= 32, "SsdPager cached more rows than the budget allows");
        check(stats.bytes_read_from_disk > 0, "SsdPager reported no disk reads");
        check(stats.ram_budget_bytes == 32 * kRowBytes, "SsdPager reported the wrong budget");

        // A prefetched row may already be cached or still in flight at fetch.
        // Both schedules must return the same bytes.
        std::vector<uint64_t> prefetched;
        for (uint64_t i = 0; i < 16; ++i) prefetched.push_back(200 + i);
        pager.prefetch_rows(prefetched);
        std::vector<uint8_t> prefetched_out(prefetched.size() * kRowBytes);
        pager.fetch_rows(prefetched, prefetched_out.data());
        verify(prefetched, prefetched_out);

        bool threw = false;
        try {
            const std::vector<uint64_t> bad{kRows};
            uint8_t scratch = 0;
            pager.fetch_rows(bad, &scratch);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        check(threw, "SsdPager did not reject an out-of-range row ID");
        pager.close();
    }

    {
        fusionrt::io::SsdPager pager(make_config(0));
        const std::vector<uint64_t> ids{5, 6, 7, 8};
        std::vector<uint8_t> out(ids.size() * kRowBytes);
        pager.fetch_rows(ids, out.data());
        verify(ids, out);
        const auto stats = pager.stats();
        check(stats.cached_rows == 0 && stats.cached_bytes == 0, "Zero-budget pager cached rows");
        check(stats.cache_hits == 0, "Zero-budget pager reported cache hits");
        check(stats.cache_misses == ids.size(), "Zero-budget pager miss count mismatch");
    }

    std::error_code remove_error;
    const bool removed = std::filesystem::remove(temp.path, remove_error);
    check(removed && !remove_error && !std::filesystem::exists(temp.path),
          "Temporary file could not be deleted after SsdPager close");
}

inline void run_ple_fp8_test() {
    TempFile file{unique_temp_path("ple_fp8")};
    std::vector<uint8_t> bytes(256);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i);
    write_bytes(file.path, bytes);
    Qwen4PleConfig cfg;
    cfg.path = as_utf8(file.path);
    cfg.format = NgramRowFormat::FP8_E4M3;
    cfg.row_count = 2;
    cfg.head_dim = 128;
    cfg.ngram_size = 2;
    cfg.heads_per_ngram = 1;
    cfg.head_vocab_sizes = {2};
    cfg.head_offsets = {0};
    cfg.layer_multipliers = {1, 0};
    cfg.ram_budget_bytes = 4096;
    cfg.io_threads = 1;
    std::vector<int32_t> tokens(129);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int32_t>(i % 2);
    for (float scale : {1.f, 0.375f}) {
        cfg.scale = scale;
        Qwen4PleTable table(cfg);
        std::vector<float> ref(256), out(tokens.size() * 128);
        table.lookup_tokens(std::span(tokens).first(2), {}, ref.data());
        table.lookup_tokens(tokens, {}, out.data());
        for (size_t i = 0; i < tokens.size(); ++i)
            check(std::memcmp(ref.data() + (i % 2) * 128, out.data() + i * 128, 128 * sizeof(float)) == 0,
                  "Batched PLE FP8 conversion changed an embedding");
    }
}

inline void encode_test_nvfp4_blocks(const uint8_t* values, const uint8_t* scales, float /*global*/,
                                     uint8_t* dst, size_t first_block, size_t blocks,
                                     size_t block_bytes) noexcept {
    constexpr size_t kDataBytes = 32;
    constexpr size_t kScaleBytes = 4;
    for (size_t i = 0; i < blocks; ++i) {
        const size_t b = first_block + i;
        uint8_t* const out = dst + i * block_bytes;
        std::memcpy(out, scales + b * kScaleBytes, kScaleBytes);
        std::memcpy(out + kScaleBytes, values + b * kDataBytes, kDataBytes);
    }
}

inline void run_ple_nvfp4_packed_test() {
    std::cout << "  [tier3] PLE NVFP4 LUT bit-exact decode + packed_rows pager fast path\n";
    // 64 rows x 64 cols = 64 NVFP4 blocks = 256 16-elem groups: covers every
    // E4M3 scale byte [0..255] (including 127 and 128..255) paired with every
    // FP4 nibble code [0..15] (low nibbles 0..7, high nibbles 8..15).
    constexpr int kRows = 64;
    constexpr int kCols = 64;
    constexpr size_t kBlockBytes = dtype_type_size(DType::NVFP4);
    constexpr size_t kValBytesPerRow = 32;
    constexpr size_t kSclBytesPerRow = 4;
    static_assert(kBlockBytes == kValBytesPerRow + kSclBytesPerRow);

    auto make_packed = [&](int rows) {
        auto mat = std::make_shared<MappedQuantizedMatrix>();
        mat->desc = Tensor::make_contiguous({rows, kCols}, DType::NVFP4, Backend::CPU);
        mat->values = HostTensor::create({rows, kCols / 2}, DType::U8);
        mat->block_scales = HostTensor::create({rows, kCols / 16}, DType::U8);
        mat->encode = encode_test_nvfp4_blocks;
        return mat;
    };

    auto packed = make_packed(kRows);
    for (int r = 0; r < kRows; ++r) {
        for (size_t g = 0; g < kSclBytesPerRow; ++g) {
            packed->block_scales.storage[static_cast<size_t>(r) * kSclBytesPerRow + g] =
                static_cast<uint8_t>(r * 4 + static_cast<int>(g));
            uint8_t* const val_row =
                packed->values.storage.data() + static_cast<size_t>(r) * kValBytesPerRow + g * 8;
            for (int l = 0; l < 8; ++l) {
                val_row[l] = static_cast<uint8_t>(l | ((l + 8) << 4));
            }
        }
    }

    // 1. SsdPager fast path with packed_rows + out-of-order + duplicate IDs.
    {
        io::SsdPagerConfig pager_cfg;
        pager_cfg.row_count = kRows;
        pager_cfg.row_bytes = kBlockBytes;
        pager_cfg.ram_budget_bytes = kRows * kBlockBytes;
        pager_cfg.io_threads = 2;
        io::SsdPagerConfig::FileSegment seg;
        seg.path = "virtual_nvfp4_packed";
        seg.row_start = 0;
        seg.row_count = kRows;
        seg.packed_rows = packed;
        pager_cfg.segments.push_back(std::move(seg));

        io::SsdPager pager(pager_cfg);
        const std::vector<uint64_t> ids{63, 7, 7, 0, 42, 63, 7, 15, 0, 42, 42};
        const size_t unique_count = 5;  // {0, 7, 15, 42, 63}
        std::vector<uint8_t> actual(ids.size() * kBlockBytes, 0xCC);
        pager.fetch_rows(ids, actual.data());

        const auto src = packed->source();
        std::vector<uint8_t> expected(kBlockBytes);
        for (size_t i = 0; i < ids.size(); ++i) {
            src.pack(expected.data(), ids[i] * kBlockBytes, kBlockBytes);
            check(std::memcmp(actual.data() + i * kBlockBytes, expected.data(), kBlockBytes) == 0,
                  "SsdPager packed_rows fetch_rows bytes mismatch");
        }
        const auto cold = pager.stats();
        check(cold.cache_hits == 0, "SsdPager packed_rows cold hits mismatch");
        check(cold.cache_misses == ids.size(), "SsdPager packed_rows cold misses mismatch");
        check(cold.bytes_read_from_disk == unique_count * kBlockBytes,
              "SsdPager packed_rows duplicate rows were read more than once");
        check(cold.cached_rows == unique_count, "SsdPager packed_rows cached_rows mismatch");

        // Second fetch of the exact same IDs must be 100% cache hit.
        std::vector<uint8_t> warm_actual(ids.size() * kBlockBytes, 0xDD);
        pager.fetch_rows(ids, warm_actual.data());
        check(std::memcmp(actual.data(), warm_actual.data(), actual.size()) == 0,
              "SsdPager packed_rows warm fetch bytes mismatch");
        const auto warm = pager.stats();
        check(warm.cache_hits == ids.size(), "SsdPager packed_rows warm hits mismatch");
        check(warm.cache_misses == cold.cache_misses, "SsdPager packed_rows warm misses changed");
        check(warm.bytes_read_from_disk == cold.bytes_read_from_disk,
              "SsdPager packed_rows warm fetch reported extra reads");
    }

    // 2. Mixed mapped_rows + packed_rows segments with duplicates spanning both.
    {
        constexpr int kHalf = kRows / 2;
        auto mapped_storage = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(kHalf) * kBlockBytes);
        const auto src = packed->source();
        src.pack(mapped_storage->data(), 0, mapped_storage->size());
        std::shared_ptr<const uint8_t> mapped_view(mapped_storage, mapped_storage->data());

        auto upper_packed = make_packed(kHalf);
        std::memcpy(upper_packed->values.storage.data(),
                    packed->values.storage.data() + static_cast<size_t>(kHalf) * kValBytesPerRow,
                    static_cast<size_t>(kHalf) * kValBytesPerRow);
        std::memcpy(upper_packed->block_scales.storage.data(),
                    packed->block_scales.storage.data() + static_cast<size_t>(kHalf) * kSclBytesPerRow,
                    static_cast<size_t>(kHalf) * kSclBytesPerRow);

        io::SsdPagerConfig pager_cfg;
        pager_cfg.row_count = kRows;
        pager_cfg.row_bytes = kBlockBytes;
        pager_cfg.ram_budget_bytes = kRows * kBlockBytes;
        pager_cfg.io_threads = 2;
        io::SsdPagerConfig::FileSegment seg0;
        seg0.path = "virtual_mapped_lo";
        seg0.row_start = 0;
        seg0.row_count = kHalf;
        seg0.mapped_rows = mapped_view;
        seg0.mapped_size = mapped_storage->size();
        io::SsdPagerConfig::FileSegment seg1;
        seg1.path = "virtual_packed_hi";
        seg1.row_start = kHalf;
        seg1.row_count = kHalf;
        seg1.packed_rows = upper_packed;
        pager_cfg.segments.push_back(std::move(seg0));
        pager_cfg.segments.push_back(std::move(seg1));

        io::SsdPager pager(pager_cfg);
        const std::vector<uint64_t> ids{60, 2, 32, 31, 60, 2, 32, 31};
        std::vector<uint8_t> actual(ids.size() * kBlockBytes, 0xEE);
        pager.fetch_rows(ids, actual.data());
        std::vector<uint8_t> expected(kBlockBytes);
        for (size_t i = 0; i < ids.size(); ++i) {
            src.pack(expected.data(), ids[i] * kBlockBytes, kBlockBytes);
            check(std::memcmp(actual.data() + i * kBlockBytes, expected.data(), kBlockBytes) == 0,
                  "SsdPager mixed mapped+packed fetch_rows bytes mismatch");
        }
        const auto st = pager.stats();
        check(st.bytes_read_from_disk == 4 * kBlockBytes,
              "SsdPager mixed mapped+packed duplicate count mismatch");
    }

    // 3. Bit-exact NVFP4 LUT decode across all 256 scale codes x 16 FP4 codes.
    std::vector<uint8_t> all_blocks(static_cast<size_t>(kRows) * kBlockBytes);
    packed->source().pack(all_blocks.data(), 0, all_blocks.size());
    std::vector<float> decoded(static_cast<size_t>(kRows) * kCols);
    std::vector<float> ref(static_cast<size_t>(kRows) * kCols);
    for (int r = 0; r < kRows; ++r) {
        const uint8_t* const block_ptr = all_blocks.data() + static_cast<size_t>(r) * kBlockBytes;
        decode_ngram_row(NgramRowFormat::NVFP4, block_ptr, decoded.data() + static_cast<size_t>(r) * kCols, kCols);
        for (int j = 0; j < kCols; ++j) {
            ref[static_cast<size_t>(r) * kCols + static_cast<size_t>(j)] = WeightCodec<DType::NVFP4>::value(block_ptr, j);
        }
    }
    check(same_bits(decoded, ref), "decode_ngram_row(NVFP4) is not bit-exact with WeightCodec<NVFP4>::value");

    // 4. Bit-exact Qwen4PleTable::lookup_tokens for unit and non-power-of-two scales.
    std::vector<int32_t> tokens(kRows);
    for (int r = 0; r < kRows; ++r) tokens[static_cast<size_t>(r)] = r;
    for (float scale : {1.0f, 0.375f, 0.137f}) {
        Qwen4PleConfig cfg;
        cfg.row_count = kRows;
        cfg.head_dim = kCols;
        cfg.ngram_size = 2;
        cfg.heads_per_ngram = 1;
        cfg.head_vocab_sizes = {kRows};
        cfg.head_offsets = {0};
        cfg.layer_multipliers = {1, 0};
        cfg.format = NgramRowFormat::NVFP4;
        cfg.scale = scale;
        cfg.ram_budget_bytes = kRows * kBlockBytes;
        cfg.io_threads = 1;
        io::SsdPagerConfig::FileSegment seg;
        seg.path = "virtual_nvfp4_ple";
        seg.row_start = 0;
        seg.row_count = kRows;
        seg.packed_rows = packed;
        cfg.segments.push_back(std::move(seg));

        Qwen4PleTable table(cfg);
        std::vector<float> out(static_cast<size_t>(kRows) * kCols);
        table.lookup_tokens(tokens, {}, out.data());

        std::vector<float> expected(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            expected[i] = scale != 1.0f ? ref[i] * scale : ref[i];
        }
        check(same_bits(out, expected),
              "Qwen4PleTable::lookup_tokens(NVFP4) is not bit-exact with WeightCodec<NVFP4>::value * scale");
    }
}

inline void run_ngram_table_test() {
    std::cout << "  [tier3] n-gram PLE table + hashing\n";
    constexpr int kBuckets = 128;
    constexpr int kDims = 64;
    constexpr uint64_t kOffset = 64;
    const size_t nf4_row = fusionrt::ngram_row_bytes(fusionrt::NgramRowFormat::NF4, kDims);
    check(nf4_row == 36, "NF4 row bytes for 64 dims must be 36");

    TempFile temp{unique_temp_path("ngram_nf4")};
    std::vector<uint8_t> file(kOffset + static_cast<size_t>(kBuckets) * nf4_row, 0x5A);
    std::vector<std::vector<float>> source(static_cast<size_t>(kBuckets), std::vector<float>(kDims));
    for (int r = 0; r < kBuckets; ++r)
        for (int c = 0; c < kDims; ++c)
            source[static_cast<size_t>(r)][static_cast<size_t>(c)] =
                static_cast<float>(((r * 37 + c * 11) % 101) - 50) / 50.0f;
    for (int r = 0; r < kBuckets; ++r)
        fusionrt::encode_nf4_row(source[static_cast<size_t>(r)].data(),
                                 file.data() + kOffset + static_cast<size_t>(r) * nf4_row, kDims);
    write_bytes(temp.path, file);

    fusionrt::NgramPleConfig config;
    config.path = as_utf8(temp.path);
    config.data_offset = kOffset;
    config.bucket_count = kBuckets;
    config.embed_dim = kDims;
    config.format = fusionrt::NgramRowFormat::NF4;
    config.ram_budget_bytes = size_t{1} << 20;
    fusionrt::NgramPleTable table(config);

    const std::vector<int32_t> tokens{11, 22, 33, 44, 55};
    constexpr int32_t kPrev2 = -1;
    constexpr int32_t kPrev1 = 7;
    table.prefetch_tokens(tokens, kPrev2, kPrev1);
    std::vector<float> actual(tokens.size() * kDims);
    table.lookup_tokens(tokens, kPrev2, kPrev1, actual.data());

    std::vector<float> expected(tokens.size() * kDims);
    std::vector<float> row2(kDims), row3(kDims);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto ids = fusionrt::ngram_row_ids(tokens, kPrev2, kPrev1, i, kBuckets);
        fusionrt::decode_nf4_row(file.data() + kOffset + ids.row_2g * nf4_row, row2.data(), kDims);
        fusionrt::decode_nf4_row(file.data() + kOffset + ids.row_3g * nf4_row, row3.data(), kDims);
        for (int c = 0; c < kDims; ++c)
            expected[i * kDims + static_cast<size_t>(c)] =
                (row2[static_cast<size_t>(c)] + row3[static_cast<size_t>(c)]) * 0.5f;
    }
    check(rel_l2(actual, expected) < 1e-6, "NgramPleTable lookup diverged from direct NF4 decode");

    // Hashes depend only on raw token IDs and are deterministic.
    int two_gram_variations = 0;
    int three_gram_variations = 0;
    for (int32_t t = 0; t < 64; ++t) {
        const uint64_t baseline2 = fusionrt::ngram_hash_2(5, 9, kBuckets);
        const uint64_t baseline3 = fusionrt::ngram_hash_3(1, 5, 9, kBuckets);
        check(fusionrt::ngram_hash_2(5, 9, kBuckets) == baseline2, "ngram_hash_2 is not deterministic");
        check(fusionrt::ngram_hash_3(1, 5, 9, kBuckets) == baseline3, "ngram_hash_3 is not deterministic");
        check(baseline2 < kBuckets && baseline3 < kBuckets, "n-gram bucket index out of range");
        if (fusionrt::ngram_hash_2(5, t, kBuckets) != baseline2) ++two_gram_variations;
        if (fusionrt::ngram_hash_3(1, 5, t, kBuckets) != baseline3) ++three_gram_variations;
    }
    check(two_gram_variations > 0, "ngram_hash_2 ignored the current token");
    check(three_gram_variations > 0, "ngram_hash_3 ignored the current token");
    check(fusionrt::ngram_hash_2(-1, 9, kBuckets) == fusionrt::ngram_hash_2(-1, 9, kBuckets),
          "Sentinel token hashing is not deterministic");

    // F16 rows decode through the same path end to end.
    TempFile f16_temp{unique_temp_path("ngram_f16")};
    const size_t f16_row = fusionrt::ngram_row_bytes(fusionrt::NgramRowFormat::F16, kDims);
    std::vector<uint8_t> f16_file(static_cast<size_t>(kBuckets) * f16_row);
    for (int r = 0; r < kBuckets; ++r)
        for (int c = 0; c < kDims; ++c) {
            const uint16_t bits = fusionrt::fp32_to_fp16(source[static_cast<size_t>(r)][static_cast<size_t>(c)]);
            std::memcpy(f16_file.data() + static_cast<size_t>(r) * f16_row + static_cast<size_t>(c) * 2, &bits,
                        sizeof(bits));
        }
    write_bytes(f16_temp.path, f16_file);
    config.path = as_utf8(f16_temp.path);
    config.data_offset = 0;
    config.format = fusionrt::NgramRowFormat::F16;
    fusionrt::NgramPleTable f16_table(config);
    f16_table.lookup_tokens(tokens, kPrev2, kPrev1, actual.data());
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto ids = fusionrt::ngram_row_ids(tokens, kPrev2, kPrev1, i, kBuckets);
        fusionrt::decode_ngram_row(fusionrt::NgramRowFormat::F16, f16_file.data() + ids.row_2g * f16_row,
                                   row2.data(), kDims);
        fusionrt::decode_ngram_row(fusionrt::NgramRowFormat::F16, f16_file.data() + ids.row_3g * f16_row,
                                   row3.data(), kDims);
        for (int c = 0; c < kDims; ++c)
            expected[i * kDims + static_cast<size_t>(c)] =
                (row2[static_cast<size_t>(c)] + row3[static_cast<size_t>(c)]) * 0.5f;
    }
    check(rel_l2(actual, expected) < 1e-6, "F16 NgramPleTable lookup diverged from direct decode");
}

inline void run_conv_test() {
    std::cout << "  [tier3] dilated causal depthwise conv + checkpoint state\n";
    constexpr int kChannels = 32;
    constexpr int kKernel = 4;
    constexpr int kDilation = 2;
    constexpr int kSteps = 19;
    constexpr int kHistory = (kKernel - 1) * kDilation;

    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> input(kSteps * kChannels), weight(kKernel * kChannels), bias(kChannels);
    std::vector<float> gate(kSteps * kChannels);
    for (auto& value : input) value = dist(rng);
    for (auto& value : weight) value = dist(rng);
    for (auto& value : bias) value = dist(rng);
    for (auto& value : gate) value = dist(rng) * 2.0f;

    std::vector<float> batch(kSteps * kChannels);
    fusionrt::PleConvState batch_state;
    fusionrt::ple_dilated_depthwise_conv1d_f32(input.data(), weight.data(), bias.data(), gate.data(), batch.data(),
                                               batch_state, kSteps, kChannels, kKernel, kDilation);
    check(batch_state.history.size() == static_cast<size_t>(kHistory) * kChannels,
          "PleConvState history has the wrong length");

    std::vector<float> streamed(kSteps * kChannels);
    fusionrt::PleConvState stream_state;
    std::vector<float> step(kChannels);
    for (int t = 0; t < kSteps; ++t) {
        fusionrt::ple_dilated_depthwise_conv1d_f32(
            input.data() + static_cast<size_t>(t) * kChannels, weight.data(), bias.data(),
            gate.data() + static_cast<size_t>(t) * kChannels, step.data(), stream_state, 1, kChannels, kKernel,
            kDilation);
        std::copy(step.begin(), step.end(), streamed.begin() + static_cast<size_t>(t) * kChannels);
    }
    check(max_abs_diff(batch, streamed) < 1e-6, "Batch and streaming conv outputs differ");
    check(same_bits(batch_state.history, stream_state.history), "Batch and streaming conv states differ");

    // Save the state after step 8, finish the sequence, then resume a copy of
    // the checkpoint and require identical continuation.
    std::vector<float> prefix(kSteps * kChannels);
    fusionrt::PleConvState prefix_state;
    for (int t = 0; t < 9; ++t) {
        fusionrt::ple_dilated_depthwise_conv1d_f32(
            input.data() + static_cast<size_t>(t) * kChannels, weight.data(), bias.data(),
            gate.data() + static_cast<size_t>(t) * kChannels, step.data(), prefix_state, 1, kChannels, kKernel,
            kDilation);
        std::copy(step.begin(), step.end(), prefix.begin() + static_cast<size_t>(t) * kChannels);
    }
    fusionrt::PleConvState checkpoint = prefix_state;
    for (int t = 9; t < kSteps; ++t) {
        fusionrt::ple_dilated_depthwise_conv1d_f32(
            input.data() + static_cast<size_t>(t) * kChannels, weight.data(), bias.data(),
            gate.data() + static_cast<size_t>(t) * kChannels, step.data(), prefix_state, 1, kChannels, kKernel,
            kDilation);
        std::copy(step.begin(), step.end(), prefix.begin() + static_cast<size_t>(t) * kChannels);
    }
    check(max_abs_diff(prefix, batch) < 1e-6, "Streaming output diverged from batch");

    fusionrt::PleConvState resumed_state = checkpoint;
    std::vector<float> resumed = prefix;
    for (int t = 9; t < kSteps; ++t) {
        fusionrt::ple_dilated_depthwise_conv1d_f32(
            input.data() + static_cast<size_t>(t) * kChannels, weight.data(), bias.data(),
            gate.data() + static_cast<size_t>(t) * kChannels, step.data(), resumed_state, 1, kChannels, kKernel,
            kDilation);
        std::copy(step.begin(), step.end(), resumed.begin() + static_cast<size_t>(t) * kChannels);
    }
    check(max_abs_diff(resumed, batch) < 1e-6, "Resumed conv output diverged from batch");
    check(same_bits(resumed_state.history, prefix_state.history), "Resumed conv state diverged from checkpoint run");
}

inline void run_sidecar_discovery_test() {
    std::cout << "  [tier3] n-gram sidecar discovery\n";
    TempDir directory{unique_temp_dir("sidecar")};
    const auto sidecar = directory.path / "mymodel.ngram.gguf";
    write_bytes(sidecar, std::vector<uint8_t>{1, 2, 3});

    const std::string model = as_utf8(directory.path / "mymodel.gguf");
    const std::string found = fusionrt::discover_ngram_sidecar(model);
    check(!found.empty(), "Sibling n-gram sidecar was not discovered");
    check(as_utf8(from_utf8(found).filename()) == "mymodel.ngram.gguf", "Discovered the wrong sidecar file");
    check(fusionrt::discover_ngram_sidecar(model, as_utf8(sidecar)) == as_utf8(sidecar),
          "Explicit sidecar path was not returned verbatim");
    check(fusionrt::discover_ngram_sidecar(as_utf8(directory.path / "missing.gguf")).empty(),
          "Sidecar discovery invented a file");

    bool threw = false;
    try {
        fusionrt::discover_ngram_sidecar(model, as_utf8(directory.path / "absent.ngram.gguf"));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "Missing explicit sidecar path was accepted");
}

inline void run_storage_profile_test() {
    std::cout << "  [tier3] DeviceProfile storage section\n";
    TempFile profile{unique_temp_path("device_profile")};
    write_text(profile.path, R"({
  "schema_version": "device_profile.v1",
  "storage": {
    "rand4k_read_us": 73.3,
    "concurrent_read_64k_gbps": null,
    "concurrent_read_256k_gbps": 3.541,
    "probe_bytes": 67108864,
    "direct_io": true
  }
})");
    const auto loaded = fusionrt::DeviceProfile::load(as_utf8(profile.path));
    check(std::fabs(loaded.storage_rand4k_read_us - 73.3) < 1e-12, "storage rand4k latency mismatch");
    check(loaded.storage_read_64k_gbps == 0.0, "null storage metric must decode as zero");
    check(std::fabs(loaded.storage_read_256k_gbps - 3.541) < 1e-12, "storage 256k bandwidth mismatch");
    check(loaded.storage_probe_bytes == 67108864u, "storage probe_bytes mismatch");
    check(loaded.storage_direct_io, "storage direct_io mismatch");
    check(loaded.has_storage_profile, "storage section was not flagged as present");

    TempFile plain{unique_temp_path("device_profile_plain")};
    write_text(plain.path, R"({"schema_version": "device_profile.v1"})");
    const auto plain_loaded = fusionrt::DeviceProfile::load(as_utf8(plain.path));
    check(!plain_loaded.has_storage_profile, "Absent storage section was flagged as present");
    check(plain_loaded.storage_probe_bytes == 0 && plain_loaded.storage_rand4k_read_us == 0.0,
          "Absent storage section left non-default values");

    TempFile invalid{unique_temp_path("device_profile_invalid")};
    write_text(invalid.path, R"({"schema_version": "device_profile.v1", "storage": {"rand4k_read_us": -1.0}})");
    bool threw = false;
    try {
        (void)fusionrt::DeviceProfile::load(as_utf8(invalid.path));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "Negative storage metric was accepted");
}

}  // namespace tier3_detail

inline void test_tier3_ngram() {
    std::cout << "Testing Tier 3 SSD pager, n-gram PLE, and storage profile...\n";
    tier3_detail::run_ssd_pager_test();
    tier3_detail::run_ngram_table_test();
    tier3_detail::run_ple_fp8_test();
    tier3_detail::run_ple_nvfp4_packed_test();
    tier3_detail::run_conv_test();
    tier3_detail::run_sidecar_discovery_test();
    tier3_detail::run_storage_profile_test();
    std::cout << "  [PASS] tier3 n-gram suite\n";
}

}  // namespace fusionrt::test
