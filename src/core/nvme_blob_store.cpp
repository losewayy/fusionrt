#include "fusionrt/nvme_blob_store.h"
#include "fusionrt/nvme_page_store.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace fusionrt {
namespace {

// 64 KiB page granularity balances sequential NVMe throughput with low internal
// fragmentation for smaller recurrent-state or snapshot blobs.
constexpr size_t kBlobPage = size_t{64} << 10;
constexpr size_t kAlign = NvmePageStore::kSectorBytes;
constexpr size_t kBatchPages = 64;  // Up to 4 MiB aligned I/O batch
constexpr size_t kBatch = kBatchPages * kBlobPage;
std::atomic<int64_t> next_blob_id{0};

class Buffer {
    std::vector<uint8_t> storage_;
public:
    explicit Buffer(size_t bytes) : storage_(bytes + kAlign - 1) {}
    uint8_t* data() {
        const auto addr = reinterpret_cast<uintptr_t>(storage_.data());
        return reinterpret_cast<uint8_t*>((addr + kAlign - 1) & ~(kAlign - 1));
    }
};

}  // namespace

struct NvmeBlobStore::Accounting {
    std::atomic<size_t> used{0};
    std::mutex store_mu;
    std::weak_ptr<NvmePageStore> shared_store;

    std::shared_ptr<NvmePageStore> acquire_store(const std::filesystem::path& directory) {
        std::lock_guard<std::mutex> lk(store_mu);
        if (auto existing = shared_store.lock(); existing && existing->valid()) return existing;
        // Budget enforcement is handled per-write by `available` and `used`; share a
        // single backing file across concurrent blobs and auto-unlink when the last blob drops.
        constexpr size_t kSharedCap = std::numeric_limits<size_t>::max() / 2;
        auto created = std::make_shared<NvmePageStore>(kBlobPage, kSharedCap, directory);
        if (!created->valid()) return {};
        shared_store = created;
        return created;
    }
};
struct NvmeBlobStore::Blob::Impl {
    std::shared_ptr<Accounting> accounting;
    std::shared_ptr<NvmePageStore> store;
    std::vector<int64_t> slots;
    size_t bytes = 0;
    size_t charge = 0;
    int64_t id = -1;
    ~Impl() {
        if (store) {
            for (const int64_t slot : slots) store->free_page(slot);
            store.reset();
        }
        if (charge) accounting->used.fetch_sub(charge, std::memory_order_relaxed);
    }
};

NvmeBlobStore::Blob::Blob(std::unique_ptr<Impl> impl) : storage_(std::move(impl)) {}
NvmeBlobStore::Blob::~Blob() = default;
size_t NvmeBlobStore::Blob::size() const noexcept { return storage_->bytes; }
int64_t NvmeBlobStore::Blob::id() const noexcept { return storage_->id; }
bool NvmeBlobStore::Blob::read(std::span<uint8_t> out) const {
    if (out.size() != size()) return false;
    const size_t buf_bytes = std::min(kBatch, storage_->slots.size() * kBlobPage);
    Buffer buffer(buf_bytes);
    for (size_t offset = 0, page = 0; offset < out.size(); offset += kBatch, page += kBatchPages) {
        const size_t length = std::min(kBatch, out.size() - offset);
        const size_t count = 1 + (length - 1) / kBlobPage;
        if (!storage_->store->read_pages_aligned(std::span(storage_->slots).subspan(page, count), buffer.data()))
            return false;
        std::memcpy(out.data() + offset, buffer.data(), length);
    }
    return true;
}

NvmeBlobStore::NvmeBlobStore(std::filesystem::path directory)
    : directory_(std::move(directory)), accounting_(std::make_shared<Accounting>()) {}

size_t NvmeBlobStore::used_bytes() const noexcept {
    return accounting_->used.load(std::memory_order_relaxed);
}

std::shared_ptr<const NvmeBlobStore::Blob> NvmeBlobStore::write(std::span<const uint8_t> bytes, size_t available) {
    if (bytes.empty()) return {};
    const size_t pages = 1 + (bytes.size() - 1) / kBlobPage;
    if (pages > available / kBlobPage) return {};
    const size_t charge = pages * kBlobPage;
    auto impl = std::make_unique<Blob::Impl>();
    impl->accounting = accounting_;
    impl->bytes = bytes.size();
    impl->id = next_blob_id.fetch_add(1, std::memory_order_relaxed);
    impl->store = accounting_->acquire_store(directory_);
    if (!impl->store) return {};
    impl->slots.reserve(pages);
    Buffer buffer(std::min(kBatch, charge));
    for (size_t offset = 0; offset < bytes.size(); offset += kBatch) {
        const size_t length = std::min(kBatch, bytes.size() - offset);
        const size_t count = 1 + (length - 1) / kBlobPage;
        std::memcpy(buffer.data(), bytes.data() + offset, length);
        std::memset(buffer.data() + length, 0, count * kBlobPage - length);
        std::vector<int64_t> slots;
        if (!impl->store->write_pages_aligned(buffer.data(), count, slots)) return {};
        impl->slots.insert(impl->slots.end(), slots.begin(), slots.end());
    }
    accounting_->used.fetch_add(charge, std::memory_order_relaxed);
    impl->charge = charge;
    return std::shared_ptr<const Blob>(new Blob(std::move(impl)));
}

}  // namespace fusionrt
