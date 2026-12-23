#include "fusionrt/elastic_host_memory.h"
#include "core/elastic_working_set.h"
#include "cuda/qwen4_prefill_policy.h"
#include "fusionrt/nvme_page_store.h"
#include "fusionrt/nvme_blob_store.h"
#include "../src/models/kv_disk_cache.h"
#include "../src/models/kv_archive_page.h"
#include "io/mapped_file.h"
#include "io/packed_weights.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda/sequence/qsa_attention.h"
#include "fusionrt/cuda_backend.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

using namespace fusionrt;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";          \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

static void test_canonical_prompt_scope() {
    using namespace qwen4_prefill;
    CHECK(aligned_checkpoint(17600) && !aligned_checkpoint(17603) && !aligned_checkpoint(0));
    const auto check_mode = [](bool prompt) {
        CHECK(active == prompt && short_rows(4) == prompt);
#ifdef FUSIONRT_ENABLE_CUDA
        // Check the same thread-local mode from the separately compiled CUDA launcher.
        const auto splits = cuda_ops::qsa_sparse_gqa_splits(4, 2, 512, 256, 16);
        CHECK(prompt ? splits == 1 : splits > 1);
#endif
    };
    check_mode(false);
    {
        const ScopedPromptMath prompt(true);
        check_mode(true);
        CHECK(short_rows(2) && short_rows(15));
        CHECK(!short_rows(1) && !short_rows(16));
        {
            const ScopedPromptMath verify(false);
            check_mode(false);
        }
        check_mode(true);
    }
    check_mode(false);
}

static void test_nvme_page_store_roundtrip() {
    const size_t page_bytes = 10000;
    const size_t aligned = ((page_bytes + NvmePageStore::kSectorBytes - 1) / NvmePageStore::kSectorBytes) *
                           NvmePageStore::kSectorBytes;
    NvmePageStore store(page_bytes, aligned * 3);
    CHECK(store.valid());
    CHECK(store.aligned_page_bytes() == aligned);
    CHECK(store.aligned_page_bytes() % NvmePageStore::kSectorBytes == 0);

    std::vector<uint8_t> p0(page_bytes), p1(page_bytes), p2(page_bytes), p3(page_bytes);
    for (size_t i = 0; i < page_bytes; ++i) {
        p0[i] = static_cast<uint8_t>((i * 7 + 13) & 0xFF);
        p1[i] = static_cast<uint8_t>((i * 19 + 5) & 0xFF);
        p2[i] = static_cast<uint8_t>((i * 31 + 97) & 0xFF);
        p3[i] = static_cast<uint8_t>((i * 43 + 3) & 0xFF);
    }

    const int64_t s0 = store.write_page(p0.data(), page_bytes);
    const int64_t s1 = store.write_page(p1.data(), page_bytes);
    const int64_t s2 = store.write_page(p2.data(), page_bytes);
    CHECK(s0 >= 0 && s1 >= 0 && s2 >= 0);
    CHECK(store.active_pages() == 3);
    CHECK(store.active_bytes() == 3 * page_bytes);

    // Budget enforcement: 4th page must fail cleanly.
    CHECK(store.write_page(p3.data(), page_bytes) == -1);

    // Bit-exact reads.
    std::vector<uint8_t> out(page_bytes);
    CHECK(store.read_page(s0, out.data(), page_bytes) && out == p0);
    CHECK(store.read_page(s1, out.data(), page_bytes) && out == p1);
    CHECK(store.read_page(s2, out.data(), page_bytes) && out == p2);

    // Free slot reuse without growing file beyond budget.
    store.free_page(s1);
    CHECK(store.active_pages() == 2);
    const int64_t s3 = store.write_page(p3.data(), page_bytes);
    CHECK(s3 == s1);
    CHECK(store.active_pages() == 3);
    CHECK(store.read_page(s3, out.data(), page_bytes) && out == p3);
    CHECK(store.read_page(s0, out.data(), page_bytes) && out == p0);

    std::cout << "[PASS] NvmePageStore 4KiB-aligned roundtrip, budget cap, and slot reuse (direct_io="
              << (store.direct_io() ? "true" : "false") << ")\n";
}

static void test_elastic_host_memory_reclaim() {
    const size_t wm = elastic_host::free_watermark_bytes();
    CHECK(wm >= (size_t{3} << 30) && wm <= (size_t{6} << 30));

    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec) / "fusionrt_elastic_test.bin";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> buf(256 * 1024, 0x5Au);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    size_t mapped_sz = 0;
    auto view = io_detail::map_readonly_file(tmp, mapped_sz);
    CHECK(mapped_sz == 256 * 1024);
    CHECK(view.get()[0] == 0x5Au && view.get()[mapped_sz - 1] == 0x5Au);

    CHECK(elastic_host::working_set_limit_bytes("256") == (size_t{256} << 20));
    for (const auto* bad : {"", "0", " -2", "1 GiB", "18446744073709551616"})
        CHECK(elastic_host::working_set_limit_bytes(bad) == 0);
    CHECK(elastic_host::trim_registered_working_set(0).sampled_windows == 0);
    // Zero means no targeted scan: either no pressure, or defer to full recovery.
    CHECK(elastic_host::retired_value_slots(120, 20, 10, 10, 4) == 0);
    CHECK(elastic_host::retired_value_slots(119, 20, 10, 10, 4) == 1);
    CHECK(elastic_host::retired_value_slots(91, 20, 10, 10, 4) == 3);
    CHECK(elastic_host::retired_value_slots(9, 20, 10, 10, 4) == 4);
    CHECK(elastic_host::retired_value_slots(9, 20, 10, 0, 4) == 0);
    CHECK(elastic_host::retired_value_slots(9, 20, 10, 10, 0) == 0);
    CHECK(elastic_host::prefetch_deficit(0, 20, 5) == 0);
    CHECK(elastic_host::prefetch_deficit(17, 0, 5) == 0);
    CHECK(elastic_host::prefetch_deficit(17, 20, 0) == 0);
    CHECK(elastic_host::prefetch_deficit(100, 20, 5) == 0);
    CHECK(elastic_host::prefetch_deficit(99, 20, 5) == 1);
    CHECK(elastic_host::prefetch_deficit(79, 20, 5) == 20);
    CHECK(elastic_host::prefetch_deficit(1, ~size_t{0}, 2) == ~size_t{0});
    CHECK(elastic_host::prefill_trim_target(0, 50, 100) == 0);
    CHECK(elastic_host::prefill_trim_target(50, 50, 100) == 0);
    CHECK(elastic_host::prefill_trim_target(60, 50, 100) == 0);
    CHECK(elastic_host::prefill_trim_target(40, 50, 0) == 0);
    CHECK(elastic_host::prefill_trim_target(25, 50, 100) == 0);
    CHECK(elastic_host::prefill_trim_target(1, 50, 10) == 0);
    CHECK(elastic_host::prefill_trim_target(26, 50, 100) == 76);
    CHECK(elastic_host::prefill_trim_target(49, 50, 100) == 99);
#ifdef _WIN32
    // Touch the file-backed pages before testing a narrow, lossless trim.
    const size_t page = 4096;
    for (size_t i = 0; i < mapped_sz; i += page) CHECK(view.get()[i] == 0x5Au);
    const auto narrow = elastic_host::trim_registered_working_set(1, mapped_sz);
    CHECK(narrow.sampled_windows > 0);
    CHECK(narrow.estimated_resident_bytes <= mapped_sz);
    for (size_t i = 0; i < mapped_sz; i += page) CHECK(view.get()[i] == 0x5Au);
#else
    CHECK(elastic_host::trim_registered_working_set(1, mapped_sz).sampled_windows == 0);
#endif

    const uint64_t before = elastic_host::reclaim_count();
    elastic_host::reclaim_if_pressured(/*force=*/true);
    CHECK(elastic_host::reclaim_count() >= before + 1);
    CHECK(view.get()[0] == 0x5Au && view.get()[mapped_sz - 1] == 0x5Au);
    view.reset();
    std::filesystem::remove(tmp, ec);

    std::cout << "[PASS] ElasticHostMemory watermark & lossless working-set reclaim (rss_mib="
              << (elastic_host::process_working_set_bytes() >> 20) << ")\n";
}

static void test_nvme_aligned_batches() {
    const auto root = std::filesystem::temp_directory_path() /
        ("fusionrt-batch-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    constexpr size_t stride = 4096, n = 8;
    std::vector<uint8_t> input((n + 1) * stride), output((n + 1) * stride);
    const auto aligned = [](auto& bytes) {
        const auto addr = reinterpret_cast<uintptr_t>(bytes.data());
        return reinterpret_cast<uint8_t*>((addr + stride - 1) & ~(stride - 1));
    };
    auto* in = aligned(input);
    auto* out = aligned(output);
    for (size_t i = 0; i < n * stride; ++i) in[i] = static_cast<uint8_t>((i * 13 + i / stride * 37) & 255);
    {
        NvmePageStore store(stride - 57, n * stride, root);
        CHECK(store.valid());
        CHECK(std::filesystem::is_directory(root));
        std::vector<int64_t> ids;
        CHECK(!store.write_pages_aligned(in + 1, n, ids));
        CHECK(store.write_pages_aligned(in, n, ids));
        CHECK(ids.size() == n && ids.back() - ids.front() == n - 1);
        auto invalid = ids;
        CHECK(!store.write_pages_aligned(in, 1, invalid) && invalid == ids);
        CHECK(store.read_pages_aligned(ids, out));
        CHECK(std::equal(in, in + n * stride, out));
        store.free_page(ids[0]);
        store.free_page(ids[0]);  // repeated release must not add a duplicate slot
        store.free_page(ids[2]);
        store.free_page(ids[5]);
        CHECK(store.active_pages() == 5);
        CHECK(!store.read_pages_aligned({ids.data(), 1}, out));
        std::vector<int64_t> holes;
        CHECK(store.write_pages_aligned(in, 3, holes));
        CHECK(holes == std::vector<int64_t>({ids[0], ids[2], ids[5]}));
        std::reverse(holes.begin(), holes.end());
        CHECK(store.read_pages_aligned(holes, out));
        CHECK(std::equal(in + 2 * stride, in + 3 * stride, out));
        CHECK(std::equal(in, in + stride, out + 2 * stride));
    }
    CHECK(std::filesystem::is_empty(root));
    std::filesystem::remove(root);
}

static void measure_nvme_aligned_io() {
    constexpr size_t sector = NvmePageStore::kSectorBytes, bytes = 8 * sector, count = 128, total = count * bytes;
    NvmePageStore store(bytes, total);
    CHECK(store.valid());
    std::vector<uint8_t> source(total + sector), destination(total + sector);
    const auto aligned = [](auto& buffer) {
        const auto addr = reinterpret_cast<uintptr_t>(buffer.data());
        return reinterpret_cast<uint8_t*>((addr + sector - 1) & ~(sector - 1));
    };
    auto* input = aligned(source);
    auto* output = aligned(destination);
    for (size_t i = 0; i < total; ++i) input[i] = static_cast<uint8_t>((i * 71 + i / bytes) & 255);
    const auto now = std::chrono::steady_clock::now;
    using Ms = std::chrono::duration<double, std::milli>;
    std::vector<int64_t> pages(count);
    const auto single_start = now();
    for (size_t i = 0; i < count; ++i) {
        pages[i] = store.write_page(input + i * bytes, bytes);
        CHECK(pages[i] >= 0);
    }
    const auto single_read = now();
    for (size_t i = 0; i < count; ++i) CHECK(store.read_page(pages[i], output + i * bytes, bytes));
    const auto single_end = now();
    CHECK(std::equal(input, input + total, output));
    for (const auto page : pages) store.free_page(page);
    const auto batch_start = now();
    CHECK(store.write_pages_aligned(input, count, pages));
    const auto batch_read = now();
    CHECK(store.read_pages_aligned(pages, output));
    const auto batch_end = now();
    CHECK(std::equal(input, input + total, output));
    std::cout << "[CHECK] NVMe 128-page single vs. batch: write "
              << Ms(single_read - single_start).count() << " / " << Ms(batch_read - batch_start).count()
              << " ms, read " << Ms(single_end - single_read).count() << " / "
              << Ms(batch_end - batch_read).count() << " ms\n";
}

static void test_nvme_blob_roundtrip() {
    const auto root = std::filesystem::temp_directory_path() /
        ("fusionrt-blob-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    constexpr size_t mib = 1 << 20;
    constexpr size_t page = 64 << 10;
    NvmeBlobStore store(root);
    std::vector<uint8_t> data(5 * mib + 37), actual(data.size());
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 23 + i / 257) & 255);
    CHECK(!store.write(data, 5 * mib));
    auto blob = store.write(data, 6 * mib);
    const size_t expected_charge = ((data.size() + page - 1) / page) * page;
    CHECK(blob && blob->size() == data.size() && blob->id() >= 0);
    CHECK(store.used_bytes() == expected_charge);
    CHECK(blob->read(actual) && actual == data);
    // Second concurrent blob must share the same backing file (no per-blob handle leak).
    std::vector<uint8_t> small(12000, 0x7Bu), small_got(small.size());
    auto blob2 = store.write(small, mib);
    CHECK(blob2 && blob2->read(small_got) && small_got == small);
    CHECK(store.used_bytes() == expected_charge + page);
    size_t backing_files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        (void)entry;
        ++backing_files;
    }
#ifdef _WIN32
    CHECK(backing_files == 1);
#else
    CHECK(backing_files == 0);  // POSIX unlinks backing file immediately after open()
#endif
    blob2.reset();
    auto lease = blob;
    blob.reset();
    CHECK(store.used_bytes() == expected_charge);
    lease.reset();
    CHECK(store.used_bytes() == 0 && std::filesystem::is_empty(root));
    std::filesystem::remove(root);
}

static void test_kv_archive_tail() {
    constexpr size_t valid = 17;
    const auto check = [&](DType type, bool latent, std::initializer_list<size_t> row_sizes) {
        const int heads = latent ? 1 : 2;
        const int elements = heads * kKvPageTokens * 64;
        const CudaKvView view{nullptr, row_nbytes(kv_key_dtype(type), elements), elements, 1, type, latent};
        std::vector<uint8_t> page(view.page_bytes(), 0x5a);
        clear_kv_archive_tail(page, view, heads, valid);
        size_t pos = 0;
        for (size_t row : row_sizes) {
            for (size_t i = 0; i < row * kKvPageTokens; ++i) {
                CHECK(pos < page.size());
                CHECK(page[pos++] == (i < row * valid ? 0x5a : 0));
            }
        }
        CHECK(pos == page.size());
    };
    check(DType::F16, false, {256, 256});
    check(DType::F16, true, {128});
    check(DType::Q8_0, true, {64, 4});
    check(DType::K8V4, false, {64, 64, 4, 4, 32, 32, 4, 4});
    check(DType::NVFP4, false, {32, 32, 4, 4, 32, 32, 4, 4});
    check(DType::TQ3, false, {24, 24, 4, 4, 24, 24, 4, 4});

    const CudaKvView layer{nullptr, 2 * kKvPageTokens, kKvPageTokens, 1, DType::F16, false};
    const CudaKvView layers[]{layer, {}, layer};
    for (size_t draft_rows : {0u, 1u, 128u}) {
        std::vector<uint8_t> page(2 * layer.page_bytes(), 0x5a);
        clear_kv_archive_page(page, layers, kKvPageTokens, draft_rows, [](size_t) { return 1; });
        for (size_t i = 0; i < page.size(); ++i) {
            const bool keep = i < layer.page_bytes() || (i % layer.plane_bytes) < 2 * draft_rows;
            CHECK(page[i] == (keep ? 0x5a : 0));
        }
    }
}

static void test_host_checkpoint_credit() {
    HostCheckpointBudget budget;
    constexpr size_t page = 4096;
    budget.target = 2 * page;
    const size_t kv = 4 * page + 13;
    const auto capacity = budget.limit(kv, 3 * page);
    CHECK(capacity == budget.target + page + 13);
    CHECK(budget.limit(kv, 5 * page) == budget.target);
    const auto observer = budget;
    CHECK(observer.pending_pins(0, 0, page, 0) == page);
    CHECK(observer.pending_pins(0, 0, 0, 0) == 0);  // A pageable target does not reserve pins.
    {
        auto anchor = budget.reserve(page, capacity);
        CHECK(anchor);
        anchor->pin(page);
        CHECK(observer.pinned() == page && !budget.borrowed());
        CHECK(observer.pending_pins(0, 0, page, 0) == 0);
        // One byte beyond the last spare partial page must not be promised.
        CHECK(!budget.reserve(2 * page + 14, capacity));
        auto prompt = budget.reserve(2 * page + 13, capacity);
        CHECK(prompt && budget.kv_capacity(kv) == 3 * page);
        CHECK(!observer.pending_pins(0, 0, 2 * page, 0));  // No free target for another pin.
        auto in_transit = prompt;
        prompt.reset();
        CHECK(budget.used() == capacity && budget.pinned() == page);
        CHECK(!budget.reserve(1, capacity));
        in_transit.reset();
        CHECK(budget.kv_capacity(kv) == kv && budget.used() == page);
    }
    CHECK(!observer.used() && !observer.pinned());
    budget.target = 0;
    CHECK(!budget.reserve(1, budget.limit(0, 0)));
    budget.target = std::numeric_limits<size_t>::max() - 1;
    CHECK(budget.limit(kv, 0) == std::numeric_limits<size_t>::max());
    CHECK(budget.pending_pins(0, 0, budget.target, page) == std::numeric_limits<size_t>::max());
}

static void test_kv_disk_cache_integrity() {
    const auto root = std::filesystem::temp_directory_path() /
        ("fusionrt-kv-disk-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    constexpr KvDiskCache::Key key{32, 42};
    constexpr size_t bytes = 8192;
    KvDiskCache writer(root, 56000, 4);
    const std::vector<int32_t> tokens{1, 3, 5, 7, 9, 11, 13, 15};
    KvDiskCache::Checkpoint checkpoint;
    checkpoint.tokens = 8;
    checkpoint.pinned = true;
    checkpoint.ssm = 95;
    checkpoint.mtp = 17;
    checkpoint.qsa = 83;
    checkpoint.tail_rope = {{1, 7, 1}};
    checkpoint.payload.resize(195);
    std::iota(checkpoint.payload.begin(), checkpoint.payload.end(), uint8_t{2});
    std::vector<uint8_t> even(bytes, 0x65), odd(bytes, 0x23);
    const auto pages = [&](const auto& send) { return send(even) && send(odd); };
    HostCheckpointBudget credit;
    credit.target = checkpoint.payload.size() - 1;
    {
        std::vector<KvDiskCache::Checkpoint> batch{checkpoint};
        batch.front().host_ticket = credit.reserve(checkpoint.payload.size(), credit.target + 1);
        CHECK(credit.borrowed() == 1);
        CHECK(writer.write_deferred(key, tokens, bytes, 2, 8, std::move(batch), [&](const auto& send) {
            CHECK(credit.borrowed() == 1);
            return pages(send);
        }));
    }
    writer.update_index_after_write(true);
    CHECK(!credit.used());
    KvDiskCache reader(root, 56000, 4);
    reader.scan();
    CHECK(reader.entries().size() == 1);
    const auto entry = reader.entries().front();
    CHECK(entry.tokens == tokens && entry.key == key);
    {
        // Keep both sampled ends identical across an in-place weight update.
        const auto model = root / "updated.gguf";
        const std::string data(3 * 64 * 1024, 'x');
        std::ofstream(model, std::ios::binary).write(data.data(), data.size());
        const auto old_stamp = std::filesystem::last_write_time(model);
        const auto original = KvDiskCache::fingerprint(model);
        CHECK(original != 0);
        {
            std::fstream update(model, std::ios::in | std::ios::out | std::ios::binary);
            update.seekp(static_cast<std::streamoff>(data.size() / 2));
            CHECK(update.put('y'));
        }
        std::filesystem::last_write_time(model, old_stamp - std::chrono::seconds(1));
        const auto changed = KvDiskCache::fingerprint(model);
        CHECK(changed && changed != original);
        CHECK(KvDiskCache::fingerprint_with_sidecar(model, {}) == changed);
        std::filesystem::remove(model);
    }
    {
        const auto table = root / "external-table.gguf";
        const auto primary = KvDiskCache::fingerprint(entry.path);
        CHECK(primary != 0);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, {}) == primary);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, entry.path) == primary);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, table) == 0);
        std::ofstream(table, std::ios::binary) << "first";
        const auto combined = KvDiskCache::fingerprint_with_sidecar(entry.path, table);
        CHECK(combined != 0 && combined != primary);
        const auto utf8 = table.u8string();
        const std::vector<std::string> shards{std::string(utf8.begin(), utf8.end())};
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, {}, shards) == combined);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, table, shards) == combined);
        const auto stamp = std::filesystem::last_write_time(table);
        std::ofstream(table, std::ios::binary) << "other";
        std::filesystem::last_write_time(table, stamp);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, table) != combined);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, {}, shards) != combined);
        std::filesystem::remove(table);
        CHECK(KvDiskCache::fingerprint_with_sidecar(entry.path, {}, shards) == 0);
    }
    {
        // Use the slow bitwise IEEE reference on the actual serialized bytes.
        // A reader/writer round trip alone could miss a format-incompatible CRC.
        std::vector<uint8_t> bytes_on_disk(static_cast<size_t>(entry.bytes));
        std::ifstream raw(entry.path, std::ios::binary);
        CHECK(raw.read(reinterpret_cast<char*>(bytes_on_disk.data()), static_cast<std::streamsize>(bytes_on_disk.size())));
        CHECK(bytes_on_disk.size() > 4);
        const size_t payload_end = bytes_on_disk.size() - 4;
        uint32_t crc = 0xffffffffU;
        for (size_t i = 0; i < payload_end; ++i) {
            crc ^= bytes_on_disk[i];
            for (unsigned bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ ((crc & 1U) ? 0xedb88320U : 0U);
        }
        uint32_t footer_crc = 0;
        for (unsigned i = 0; i < 4; ++i)
            footer_crc |= uint32_t{bytes_on_disk[payload_end + i]} << (8 * i);
        CHECK(footer_crc == ~crc);
    }
    std::vector<KvDiskCache::Checkpoint> decoded;
    {
        const auto reserve = [&](size_t size, size_t tails) {
            CHECK(size == checkpoint.payload.size() && tails == 1);
            return credit.reserve(size, credit.target);
        };
        bool denied = false;
        try {
            (void)reader.read(entry, decoded, [](auto) { return true; }, reserve);
        } catch (const std::runtime_error&) {
            denied = true;
        }
        CHECK(denied && !credit.used() && decoded.empty() && reader.entries().size() == 1);
        credit.target = checkpoint.payload.size();
        CHECK(!reader.read(entry, decoded, [](auto) { return false; }, reserve));
        CHECK(!credit.used());
        CHECK(reader.read(entry, decoded, [](auto) { return true; }, reserve));
        CHECK(credit.used() == checkpoint.payload.size());
        decoded.clear();
        CHECK(!credit.used());
    }
    size_t read = 0;
    CHECK(reader.read(entry, decoded, [&](auto page) {
        return std::ranges::equal(page, read++ == 0 ? even : odd);
    }));
    CHECK(read == 2 && decoded.size() == 1 && decoded.front().payload == checkpoint.payload);
    CHECK(decoded.front().tail_rope.front().offset == 7);
    {
        auto retry = checkpoint;
        retry.tokens = 5;
        retry.pinned = false;
        retry.optional = true;
        retry.logits = 16;
        retry.payload.resize(retry.payload.size() + retry.logits);
        const std::array records{retry, checkpoint};
        // A rejected archive must never start exporting GPU/NVMe pages.
        KvDiskCache small(root, entry.bytes - 1, 4);
        bool exported = false;
        const auto track = [&](const auto& send) {
            exported = true;
            return pages(send);
        };
        const bool accepted = small.write_deferred(key, tokens, bytes, 2, 8, {retry, checkpoint}, track);
        small.update_index_after_write(true);
        CHECK(!exported && !accepted && small.entries().empty());
        KvDiskCache exact(root, entry.bytes, 4);
        auto pinned = retry;
        pinned.pinned = true;
        CHECK(!exact.write_deferred(key, tokens, bytes, 2, 8, {pinned, checkpoint}, track));
        CHECK(!exported);
        CHECK(exact.write_deferred(key, tokens, bytes, 2, 8, {retry, checkpoint}, track));
        exact.update_index_after_write(true);
        CHECK(exported && exact.entries().size() == 1 && exact.entries().front().checkpoint_count == 1);
        CHECK(exact.entries().front().endpoints.front().tokens == 8);
        CHECK(exact.write(key, tokens, bytes, 2, 8, records, pages));
        CHECK(exact.entries().size() == 1 && exact.entries().front().checkpoint_count == 1);
        CHECK(exact.entries().front().endpoints[0].tokens == 8);
        CHECK(writer.write(key, tokens, bytes, 2, 8, records, pages));
        reader.scan();
        CHECK(reader.entries().size() == 1);
        const auto& points = reader.entries().front().endpoints;
        CHECK(points[0].tokens == 5 && points[0].logits == 16 && points[1].tokens == 8);
        CHECK(writer.write(key, tokens, bytes, 2, 8, {&checkpoint, 1}, pages));
    }
    {
        std::ofstream file(entry.path, std::ios::binary | std::ios::app);
        CHECK(file);
        file.put(static_cast<char>(0x11));
        CHECK(file);
    }
    CHECK(!reader.read(entry, decoded, [](auto) { return true; }));
    std::filesystem::resize_file(entry.path, entry.bytes - 1);
    CHECK(!reader.read(entry, decoded, [](auto) { return true; }));
    CHECK(writer.write(key, tokens, bytes, 2, 8, {&checkpoint, 1}, pages));
    CHECK(reader.read(entry, decoded, [](auto) { return true; }));
    auto wrong = entry;
    wrong.key.runtime = 43;
    CHECK(!reader.read(wrong, decoded, [](auto) { return true; }));
    {
        std::fstream file(entry.path, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(file);
        file.seekg(-16, std::ios::end);
        char original = 0;
        file.get(original);
        file.seekp(-16, std::ios::end);
        file.put(static_cast<char>(static_cast<unsigned char>(original) ^ 1U));
    }
    CHECK(!reader.read(entry, decoded, [](auto) { return true; }));
    CHECK(writer.write(key, tokens, bytes, 2, 8, {&checkpoint, 1}, pages));
    reader.scan();
    CHECK(reader.entries().size() == 1 && reader.read(reader.entries().front(), decoded, [](auto) { return true; }));
    const auto keep = reader.entries().front().path;
    std::filesystem::last_write_time(keep, std::filesystem::file_time_type::clock::now() - std::chrono::hours(4));
    for (int32_t i = 2; i < 5; ++i) {
        auto other = tokens;
        other.front() = i;
        CHECK(writer.write(key, other, bytes, 2, 8, {&checkpoint, 1}, pages));
    }
    reader.scan();
    CHECK(reader.entries().size() == 3 && !std::filesystem::exists(keep));
    for (const auto& e : reader.entries()) std::filesystem::remove(e.path);
    CHECK(std::filesystem::is_empty(root));
    std::filesystem::remove(root);
}

#ifdef FUSIONRT_ENABLE_CUDA
static void test_cuda_kv_pool_nvme_multi_batch() {
    CudaContext ctx(0, 64, 64);
    const auto device = ctx.activate();
    constexpr int n = 128, heads = 2, hd = 64;
    const auto elements = int64_t{kKvPageTokens} * heads * hd;
    const auto plane_bytes = row_nbytes(DType::F16, elements);
    const auto bytes = 2 * plane_bytes;
    uint8_t** device_table = nullptr;
    FUSIONRT_CUDA_CHECK(cudaMalloc(&device_table, n * sizeof(uint8_t*)));
    const std::unique_ptr<void, decltype(&cudaFree)> table_guard(device_table, cudaFree);
    const std::array views{CudaKvView{device_table, plane_bytes, static_cast<int>(elements), n, DType::F16, false}};
    CudaKvPool pool;
    pool.set_kv_vram_budget_bytes(n * bytes);
    pool.set_kv_nvme_budget_bytes(n * bytes);
    CudaKvPool::Table table;
    pool.ensure(ctx, views, table, 0, n * kKvPageTokens);
    std::vector<uint8_t*> pointers(n);
    std::vector<uint8_t> expected(bytes), actual(bytes);
    const auto pattern = [&](int page) {
        for (size_t i = 0; i < bytes; ++i) expected[i] = static_cast<uint8_t>((i * 13 + page * 37) & 255);
    };
    FUSIONRT_CUDA_CHECK(cudaMemcpy(pointers.data(), device_table, n * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    for (int page = 0; page < n; ++page) {
        pattern(page);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(pointers[page], expected.data(), bytes, cudaMemcpyHostToDevice));
    }
    const auto start = std::chrono::steady_clock::now();
    CHECK(pool.spill_table_to_host(ctx, table));
    CHECK(pool.nvme_spilled_pages(table, n * kKvPageTokens) == n && pool.pages() == 0);
    const auto spilled = std::chrono::steady_clock::now();
    pool.ensure(ctx, views, table, n * kKvPageTokens, n * kKvPageTokens);
    const auto restored = std::chrono::steady_clock::now();
    CHECK(pool.nvme_pages() == 0);
    FUSIONRT_CUDA_CHECK(cudaMemcpy(pointers.data(), device_table, n * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    for (int page = 0; page < n; ++page) {
        pattern(page);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(actual.data(), pointers[page], bytes, cudaMemcpyDeviceToHost));
        CHECK(actual == expected);
    }
    pool.truncate(table, 0);
    using Milliseconds = std::chrono::duration<double, std::milli>;
    std::cout << "[PASS] 128-page aligned NVMe pipeline: spill " << Milliseconds(spilled-start).count()
              << " ms, restore " << Milliseconds(restored-spilled).count() << " ms\n";
}

static void test_cuda_kv_pool_nvme_tier() {
    CudaContext ctx(0, 64, 64);
    const auto device = ctx.activate();

    // 1 KV layer, 2 KV heads, HD=64, F16 -> 1 page (64 tokens) = 2 planes * 64 * 2 * 64 * 2 B = 32768 B.
    const int heads = 2, hd = 64, max_pages = 8;
    const int64_t page_elems = int64_t{kKvPageTokens} * heads * hd;
    const size_t plane_bytes = row_nbytes(DType::F16, page_elems);
    const size_t page_bytes = 2 * plane_bytes;
    CHECK(page_bytes > 0 && page_bytes % NvmePageStore::kSectorBytes == 0);

    uint8_t** d_pt_a = nullptr;
    uint8_t** d_pt_b = nullptr;
    FUSIONRT_CUDA_CHECK(cudaMalloc(&d_pt_a, max_pages * sizeof(uint8_t*)));
    FUSIONRT_CUDA_CHECK(cudaMalloc(&d_pt_b, max_pages * sizeof(uint8_t*)));

    CudaKvView view_a{d_pt_a, plane_bytes, static_cast<int>(page_elems), max_pages, DType::F16, false};
    CudaKvView view_b{d_pt_b, plane_bytes, static_cast<int>(page_elems), max_pages, DType::F16, false};

    const auto pressured = elastic_host::free_watermark_bytes() - 1;
    CudaKvPool pool([pressured] { return pressured; });
    // Allow 2 pages in VRAM, 1 page in RAM, and 4 pages on Tier-3 NVMe.
    pool.set_kv_vram_budget_bytes(2 * page_bytes);
    pool.set_kv_host_budget_bytes(1 * page_bytes);
    pool.set_kv_nvme_budget_bytes(4 * page_bytes);

    CudaKvPool::Table tab_a, tab_b;
    std::array<CudaKvView, 1> la{view_a};
    std::array<CudaKvView, 1> lb{view_b};

    // Allocate 2 pages in VRAM for table A and fill with deterministic pattern.
    pool.ensure(ctx, la, tab_a, 0, 2 * kKvPageTokens);
    CHECK(pool.pages() == 2 && pool.host_pages() == 0 && pool.nvme_pages() == 0);

    std::vector<uint8_t*> ptrs_a(2, nullptr);
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs_a.data(), d_pt_a, 2 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> pat0(page_bytes), pat1(page_bytes);
    for (size_t i = 0; i < page_bytes; ++i) {
        pat0[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
        pat1[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs_a[0], pat0.data(), page_bytes, cudaMemcpyHostToDevice));
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs_a[1], pat1.data(), page_bytes, cudaMemcpyHostToDevice));

    // Under pressure, snapshot blobs leave room for just one whole page.
    // Both tiers must contribute or this already admitted table cannot park.
    pool.set_nvme_auxiliary_bytes(2 * page_bytes + 1);
    const size_t staging = 2 * (page_bytes + NvmePageStore::kSectorBytes - 1);
    pool.checkpoints().target = page_bytes;
    const auto observer = pool.checkpoints();
    CHECK(!CudaKvPool::cold_nvme_staging_bytes(page_bytes, 0));
    CHECK(!CudaKvPool::cold_nvme_staging_bytes(page_bytes, page_bytes - 1));
    CHECK(CudaKvPool::cold_nvme_staging_bytes(page_bytes, observer.cold_nvme_budget()) ==
          2 * cuda_host_page_span(staging / 2));
    CHECK(observer.pending_pins(page_bytes, 2 * page_bytes, 0, staging) == page_bytes + staging);
    CHECK(observer.pending_pins(page_bytes, 2 * page_bytes, 0, 0, page_bytes + 1) == page_bytes + 1);
    constexpr auto unlimited = std::numeric_limits<size_t>::max();
    CHECK(observer.pending_pins(1, page_bytes, 0, 0, unlimited) == unlimited);
    pool.set_host_reserve_bytes(pressured - staging - page_bytes);
    CHECK(pool.spill_table_to_host(ctx, tab_a));
    CHECK(pool.pages() == 0);
    CHECK(pool.host_pages() == 1 && pool.nvme_pages() == 1);
    CHECK(pool.demote_host_pages_to_nvme() == 0);
    bool rejected = false;
    try {
        pool.set_kv_nvme_budget_bytes(3 * page_bytes);  // One byte short including auxiliary blobs.
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected && pool.nvme_budget_bytes() == 4 * page_bytes);
    const auto check_a = [&] {
        FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs_a.data(), d_pt_a, 2 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> got(page_bytes);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(got.data(), ptrs_a[0], page_bytes, cudaMemcpyDeviceToHost));
        CHECK(got == pat0);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(got.data(), ptrs_a[1], page_bytes, cudaMemcpyDeviceToHost));
        CHECK(got == pat1);
    };
    // Recycle a resident pin for a protected turn. Restore both tiers before
    // demotion, then park again without any new RAM or pin headroom.
    CHECK(!observer.cold_nvme_budget() && !observer.pending_pins(page_bytes, 2 * page_bytes, 0, 0));
    pool.set_host_reserve_bytes(pressured);
    CHECK(pool.reserve_lease_pages(1, page_bytes) && observer.kv_pinned() == page_bytes);
    pool.ensure(ctx, la, tab_a, 2 * kKvPageTokens, 2 * kKvPageTokens);
    check_a();
    CHECK(!pool.host_pages() && !pool.nvme_pages() && observer.kv_pinned() == page_bytes);
    pool.set_kv_host_budget_bytes(2 * page_bytes);
    CHECK(observer.pending_pins(page_bytes, 2 * page_bytes, 0, 0) == page_bytes);
    CHECK(!observer.pending_pins(page_bytes, page_bytes, 0, 0));  // Explicit quota exceeds one window.
    {
        auto loan = observer.reserve(page_bytes + 1, page_bytes + 1);
        CHECK(loan && !observer.pending_pins(page_bytes, 2 * page_bytes, 0, 0));
    }
    CHECK(observer.pending_pins(page_bytes, 2 * page_bytes, 0, 0) == page_bytes);
    CHECK(!pool.reserve_lease_pages(2, page_bytes));
    CHECK(pool.spill_table_to_host(ctx, tab_a));
    CHECK(pool.host_pages() == 1 && pool.nvme_pages() == 1 && observer.kv_pinned() == page_bytes);
    pool.set_nvme_auxiliary_bytes(0);
    CHECK(pool.demote_host_pages_to_nvme() == 0);
    CHECK(pool.reserve_lease_pages(0, page_bytes));
    CHECK(pool.demote_host_pages_to_nvme() == 1);
    CHECK(!observer.kv_pinned());
    CHECK(pool.host_pages() == 0 && pool.nvme_pages() == 2);

    // Allocate 2 pages for table B in VRAM, then restore A from NVMe while spilling B!
    pool.ensure(ctx, lb, tab_b, 0, 2 * kKvPageTokens);
    CHECK(pool.pages() == 2);
    std::array<CudaKvPool::Table*, 1> paused_b{&tab_b};
    pool.ensure(ctx, la, tab_a, 2 * kKvPageTokens, 2 * kKvPageTokens, paused_b);
    CHECK(pool.pages() == 2);

    // Verify table A's restored GPU pages are 100% bit-exact after NVMe round-trip!
    check_a();

    pool.truncate(tab_a, 0);
    pool.truncate(tab_b, 0);
    CHECK(pool.pages() == 0 && pool.host_pages() == 0 && pool.nvme_pages() == 0);

    // A disabled tier, fractional disk space and insufficient staging must
    // all retain the host path. A one-byte shortfall may not modify ownership.
    for (size_t disk : {size_t{0}, page_bytes - 1, 2 * page_bytes}) {
        auto available = pressured;
        CudaKvPool limited([&available] { return available; });
        limited.set_kv_vram_budget_bytes(2 * page_bytes);
        limited.set_kv_host_budget_bytes(2 * page_bytes);
        limited.set_kv_nvme_budget_bytes(disk);
        limited.set_host_reserve_bytes(available - 2 * page_bytes + 1);
        CudaKvPool::Table table;
        limited.ensure(ctx, la, table, 0, 2 * kKvPageTokens);
        CHECK(!limited.spill_table_to_host(ctx, table));
        CHECK(limited.pages() == 2 && !limited.host_pages() && !limited.nvme_pages() && !limited.page_outs());
        ++available;
        CHECK(limited.spill_table_to_host(ctx, table));
        CHECK(limited.pages() == 0 && limited.host_pages() == 2 && limited.nvme_pages() == 0);
        CHECK(limited.demote_host_pages_to_nvme() == 0);
        limited.truncate(table, 0);
    }

    cudaFree(d_pt_a);
    cudaFree(d_pt_b);
    std::cout << "[PASS] CudaKvPool 3-tier VRAM <-> RAM <-> 4KiB NVMe bit-exact spill/demote/restore\n";
}

static void test_cuda_kv_pool_selective_sparse_restore() {
    CudaContext ctx(0, 64, 64);
    const auto device = ctx.activate();

    const int heads = 2, hd = 64, max_pages = 8;
    const int64_t page_elems = int64_t{kKvPageTokens} * heads * hd;
    const size_t plane_bytes = row_nbytes(DType::F16, page_elems);
    const size_t page_bytes = 2 * plane_bytes;

    uint8_t** d_pt = nullptr;
    FUSIONRT_CUDA_CHECK(cudaMalloc(&d_pt, max_pages * sizeof(uint8_t*)));
    CudaKvView view{d_pt, plane_bytes, static_cast<int>(page_elems), max_pages, DType::F16, false};
    std::array<CudaKvView, 1> layers{view};

    CudaKvPool pool([] { return elastic_host::free_watermark_bytes(); });
    pool.set_kv_vram_budget_bytes(4 * page_bytes);
    pool.set_kv_host_budget_bytes(2 * page_bytes);
    pool.set_kv_nvme_budget_bytes(4 * page_bytes);

    CudaKvPool::Table tab;
    pool.ensure(ctx, layers, tab, 0, 4 * kKvPageTokens);
    CHECK(pool.pages() == 4);

    std::vector<uint8_t*> ptrs(4, nullptr);
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs.data(), d_pt, 4 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    std::array<std::vector<uint8_t>, 4> pats;
    for (int p = 0; p < 4; ++p) {
        pats[p].resize(page_bytes);
        for (size_t i = 0; i < page_bytes; ++i)
            pats[p][i] = static_cast<uint8_t>((i * (11 + 6 * p) + 17 * p + 3) & 0xFF);
        FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs[p], pats[p].data(), page_bytes, cudaMemcpyHostToDevice));
    }

    // Spill all 4 pages: 2 land in pinned Host RAM, 2 overflow onto Tier-3 NVMe.
    CHECK(pool.spill_table_to_host(ctx, tab));
    CHECK(pool.pages() == 0);
    CHECK(pool.host_pages() == 2 && pool.nvme_pages() == 2);
    CHECK(pool.spilled_pages(tab, 4 * kKvPageTokens) == 4);

    // Selectively restore pages 0 (RAM) and 3 (NVMe) with overlapped aux_stream transfer.
    const std::array<int, 3> subset1{3, 0, 3};  // unsorted + duplicate must deduplicate cleanly
    CHECK(pool.restore_selected_pages(ctx, tab, subset1, layers) == 2);
    CHECK(pool.pages() == 2);
    CHECK(pool.spilled_pages(tab, 4 * kKvPageTokens) == 2);
    // Restoring already-resident pages is a no-op.
    CHECK(pool.restore_selected_pages(ctx, tab, subset1, layers) == 0);
    CHECK(pool.page_ins() == 2 && pool.page_outs() == 4);

    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs.data(), d_pt, 4 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> got(page_bytes);
    for (int p : {0, 3}) {
        FUSIONRT_CUDA_CHECK(cudaMemcpy(got.data(), ptrs[p], page_bytes, cudaMemcpyDeviceToHost));
        CHECK(got == pats[p]);
    }

    // Restore the remaining 2 pages (1 from RAM, 2 from NVMe) and verify bit-exactness.
    const std::array<int, 2> subset2{1, 2};
    CHECK(pool.restore_selected_pages(ctx, tab, subset2, layers) == 2);
    CHECK(pool.page_ins() == 4 && pool.page_outs() == 4);
    CHECK(pool.pages() == 4 && pool.spilled_pages(tab, 4 * kKvPageTokens) == 0);
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs.data(), d_pt, 4 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    for (int p : {1, 2}) {
        FUSIONRT_CUDA_CHECK(cudaMemcpy(got.data(), ptrs[p], page_bytes, cudaMemcpyDeviceToHost));
        CHECK(got == pats[p]);
    }

    pool.truncate(tab, 0);
    CHECK(pool.pages() == 0 && pool.host_pages() == 0 && pool.nvme_pages() == 0);
    cudaFree(d_pt);
    std::cout << "[PASS] CudaKvPool selective sparse page restore with overlapped RAM + NVMe transfer\n";
}
#endif

#if defined(_WIN32) && defined(_M_X64)
static void test_compiled_weight_cache() {
    namespace fs = std::filesystem;
    using io_detail::MappedReads;
    using io_detail::PackedWeights;
    int features[4]{};
    __cpuid(features, 1);
    if (!(features[2] & (1 << 20))) return;

    const auto root = fs::temp_directory_path() /
        ("fusionrt-weight-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(root));
    const auto source = root / "model.bin", path = root / "cache.bin";
    {
        std::ofstream src(source, std::ios::binary);
        src << std::string(16384, 'a');
    }
    {
        MappedReads reads;
        size_t size = 0;
        auto mapping = io_detail::map_readonly_file(source, size);
        const std::span<const uint8_t> row(mapping.get(), size);
        constexpr size_t bytes = 4376;
        auto write = [&](bool publish) {
            PackedWeights cache(reads, path.c_str());
            CHECK(PackedWeights::current == &cache);
            CHECK(!cache.find(row, 1, 8192, 3, bytes));
            CHECK(cache.capture());
            for (size_t i = 0; i < bytes; ++i) cache.capture()[i] = static_cast<uint8_t>(i);
            cache.append();
            CHECK(!cache.capture());
            if (publish) cache.finish();
        };
        write(false);
        CHECK(!fs::exists(path));
        write(true);
        CHECK(fs::file_size(path) == 2 * MappedReads::alignment);
        {
            PackedWeights cache(reads, path.c_str());
            const auto data = cache.find(row, 1, 8192, 3, bytes);
            CHECK(data);
            for (size_t i = 0; i < bytes; ++i) CHECK(data.get()[i] == static_cast<uint8_t>(i));
        }
        {
            PackedWeights cache(reads, path.c_str());
            CHECK(!cache.find(row.subspan(1), 1, 8192, 3, bytes));
            CHECK(!cache.capture());
        }
        {
            PackedWeights cache(reads, path.c_str());
            CHECK(!cache.find(row, 1, 8192, 4, bytes));
        }
        {
            std::fstream out(path, std::ios::binary | std::ios::in | std::ios::out);
            out.seekp(4096);
            out.put('x');
            CHECK(out.good());
        }
        {
            PackedWeights cache(reads, path.c_str());
            CHECK(!cache.find(row, 1, 8192, 3, bytes));
        }
        fs::resize_file(path, 4);
        {
            PackedWeights cache(reads, path.c_str());
            CHECK(!cache.find(row, 1, 8192, 3, bytes));
            CHECK(reads.available());
        }
        CHECK(fs::file_size(path) == 4);
    }
    CHECK(fs::remove(source));
    CHECK(fs::remove(path));
    CHECK(fs::remove(root));
}
#endif

int main() {
    try {
#if defined(_WIN32) && defined(_M_X64)
        test_compiled_weight_cache();
#endif
        test_nvme_page_store_roundtrip();
        test_nvme_aligned_batches();
        test_nvme_blob_roundtrip();
        test_kv_archive_tail();
        test_host_checkpoint_credit();
        test_kv_disk_cache_integrity();
        measure_nvme_aligned_io();
        test_elastic_host_memory_reclaim();
        test_canonical_prompt_scope();
#ifdef FUSIONRT_ENABLE_CUDA
        test_cuda_kv_pool_nvme_tier();
        test_cuda_kv_pool_selective_sparse_restore();
        test_cuda_kv_pool_nvme_multi_batch();
#endif
        std::cout << "ALL ELASTIC HOST & NVME TIER TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 1;
    }
}
