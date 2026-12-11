#include "fusionrt/elastic_host_memory.h"
#include "fusionrt/nvme_page_store.h"
#include "io/mapped_file.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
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

    const uint64_t before = elastic_host::reclaim_count();
    elastic_host::reclaim_if_pressured(/*force=*/true);
    CHECK(elastic_host::reclaim_count() >= before + 1);
    CHECK(view.get()[0] == 0x5Au && view.get()[mapped_sz - 1] == 0x5Au);
    view.reset();
    std::filesystem::remove(tmp, ec);

    std::cout << "[PASS] ElasticHostMemory watermark & lossless working-set reclaim (rss_mib="
              << (elastic_host::process_working_set_bytes() >> 20) << ")\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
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

    CudaKvPool pool;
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

    // Spill table A: overflows 1-page RAM budget cleanly onto Tier-3 NVMe!
    CHECK(pool.spill_table_to_host(ctx, tab_a));
    CHECK(pool.pages() == 0);
    CHECK(pool.host_pages() + pool.nvme_pages() == 2);
    CHECK(pool.nvme_pages() >= 1);

    // Demote any remaining RAM pages to NVMe -> 0 RAM pages, 2 NVMe pages!
    pool.demote_host_pages_to_nvme();
    CHECK(pool.host_pages() == 0 && pool.nvme_pages() == 2);

    // Allocate 2 pages for table B in VRAM, then restore A from NVMe while spilling B!
    pool.ensure(ctx, lb, tab_b, 0, 2 * kKvPageTokens);
    CHECK(pool.pages() == 2);
    std::array<CudaKvPool::Table*, 1> paused_b{&tab_b};
    pool.ensure(ctx, la, tab_a, 2 * kKvPageTokens, 2 * kKvPageTokens, paused_b);
    CHECK(pool.pages() == 2);

    // Verify table A's restored GPU pages are 100% bit-exact after NVMe round-trip!
    FUSIONRT_CUDA_CHECK(cudaMemcpy(ptrs_a.data(), d_pt_a, 2 * sizeof(uint8_t*), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> got0(page_bytes), got1(page_bytes);
    FUSIONRT_CUDA_CHECK(cudaMemcpy(got0.data(), ptrs_a[0], page_bytes, cudaMemcpyDeviceToHost));
    FUSIONRT_CUDA_CHECK(cudaMemcpy(got1.data(), ptrs_a[1], page_bytes, cudaMemcpyDeviceToHost));
    CHECK(got0 == pat0);
    CHECK(got1 == pat1);

    pool.truncate(tab_a, 0);
    pool.truncate(tab_b, 0);
    CHECK(pool.pages() == 0 && pool.host_pages() == 0 && pool.nvme_pages() == 0);

    cudaFree(d_pt_a);
    cudaFree(d_pt_b);
    std::cout << "[PASS] CudaKvPool 3-tier VRAM <-> RAM <-> 4KiB NVMe bit-exact spill/demote/restore\n";
}
#endif

int main() {
    try {
        test_nvme_page_store_roundtrip();
        test_elastic_host_memory_reclaim();
#ifdef FUSIONRT_ENABLE_CUDA
        test_cuda_kv_pool_nvme_tier();
#endif
        std::cout << "ALL ELASTIC HOST & NVME TIER TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 1;
    }
}
