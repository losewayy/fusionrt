#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <vector>

namespace fusionrt {

// 4 KiB-aligned direct-I/O temporary NVMe page store for Tier-3 cold KV pages.
// Bypasses the OS page cache (FILE_FLAG_NO_BUFFERING on Windows, O_DIRECT /
// POSIX_FADV_DONTNEED on Linux) so archived or cold KV pages consume 0 bytes of
// GPU VRAM and 0 bytes of persistent system RAM, while preserving bit-exact data.
class NvmePageStore {
public:
    static constexpr size_t kSectorBytes = 4096;

    explicit NvmePageStore(size_t page_bytes, size_t budget_bytes = 0, std::filesystem::path dir = {});
    ~NvmePageStore();

    NvmePageStore(const NvmePageStore&) = delete;
    NvmePageStore& operator=(const NvmePageStore&) = delete;

    bool valid() const noexcept;
    bool direct_io() const noexcept { return direct_io_; }
    size_t page_bytes() const noexcept { return page_bytes_; }
    size_t aligned_page_bytes() const noexcept { return aligned_page_bytes_; }
    size_t budget_bytes() const noexcept;
    void set_budget_bytes(size_t bytes) noexcept;

    size_t active_pages() const noexcept;
    size_t active_bytes() const noexcept;
    size_t extent_bytes() const noexcept;
    bool has_capacity_for(size_t extra_pages = 1) const noexcept;

    // Writes `bytes` (must equal page_bytes()) into a 4 KiB-aligned NVMe slot.
    // Returns slot >= 0 on success, or -1 if budget is exceeded or I/O fails.
    int64_t write_page(const void* src, size_t bytes);

    // Reads exact `bytes` (must equal page_bytes()) back from `slot` into `dst`.
    bool read_page(int64_t slot, void* dst, size_t bytes);

    // Batches use one sector-aligned buffer with aligned_page_bytes() stride.
    bool write_pages_aligned(const void*, size_t count, std::vector<int64_t>& out_slots);
    bool read_pages_aligned(std::span<const int64_t>, void*);

    // Releases the slot for immediate reuse.
    void free_page(int64_t slot) noexcept;

private:
    bool open_backing_file(const std::filesystem::path& dir);
    void close_backing_file() noexcept;
    bool transfer(bool write, void* buffer, uint64_t offset, size_t bytes) noexcept;
    bool capacity_locked(size_t count) const noexcept;

    mutable std::mutex mu_;
    size_t page_bytes_ = 0;
    size_t aligned_page_bytes_ = 0;
    size_t budget_bytes_ = 0;
    bool direct_io_ = false;

    void* bounce_ = nullptr;
    int64_t next_slot_ = 0;
    std::vector<uint8_t> live_;
    std::vector<int64_t> free_slots_;
    size_t active_pages_ = 0;

#ifdef _WIN32
    void* handle_ = nullptr;  // HANDLE (INVALID_HANDLE_VALUE stored as nullptr)
#else
    int fd_ = -1;
#endif
};

}  // namespace fusionrt
