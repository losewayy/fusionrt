#include "fusionrt/nvme_blob_store.h"
#include "fusionrt/nvme_page_store.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <vector>

namespace fusionrt {
namespace {

constexpr size_t kBlobPage = size_t{1} << 20;
constexpr size_t kAlign = NvmePageStore::kSectorBytes;
constexpr size_t kBatchPages = 4;
constexpr size_t kBatch = kBatchPages * kBlobPage;
std::atomic<int64_t> next_blob_id{0};

class Buffer {
    std::vector<uint8_t> storage_{std::vector<uint8_t>(kBatch + kAlign - 1)};
public:
    uint8_t* data() {
        const auto addr = reinterpret_cast<uintptr_t>(storage_.data());
        return reinterpret_cast<uint8_t*>((addr + kAlign - 1) & ~(kAlign - 1));
    }
};

}  // namespace

struct NvmeBlobStore::Accounting { std::atomic<size_t> used{0}; };
struct NvmeBlobStore::Blob::Impl {
    std::shared_ptr<Accounting> accounting;
    std::unique_ptr<NvmePageStore> store;
    std::vector<int64_t> slots;
    size_t bytes = 0;
    size_t charge = 0;
    int64_t id = -1;
    ~Impl() {
        store.reset();
        if (charge) accounting->used.fetch_sub(charge, std::memory_order_relaxed);
    }
};

NvmeBlobStore::Blob::Blob(std::unique_ptr<Impl> impl) : storage_(std::move(impl)) {}
NvmeBlobStore::Blob::~Blob() = default;
size_t NvmeBlobStore::Blob::size() const noexcept { return storage_->bytes; }
int64_t NvmeBlobStore::Blob::id() const noexcept { return storage_->id; }
bool NvmeBlobStore::Blob::read(std::span<uint8_t> out) const {
    if (out.size() != size()) return false;
    Buffer buffer;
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
    impl->store = std::make_unique<NvmePageStore>(kBlobPage, charge, directory_);
    if (!impl->store->valid()) return {};
    impl->slots.reserve(pages);
    Buffer buffer;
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
