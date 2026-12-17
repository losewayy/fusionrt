#include "fusionrt/nvme_page_store.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <limits>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fusionrt {

namespace {

size_t align_up_sector(size_t bytes) {
    constexpr size_t s = NvmePageStore::kSectorBytes;
    return bytes > std::numeric_limits<size_t>::max() - (s - 1) ? 0 : ((bytes + s - 1) / s) * s;
}

void* alloc_aligned_sector(size_t bytes) {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, NvmePageStore::kSectorBytes);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, NvmePageStore::kSectorBytes, bytes) != 0) return nullptr;
    return ptr;
#endif
}

void free_aligned_sector(void* ptr) noexcept {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

std::atomic<uint64_t> g_nvme_store_seq{0};

}  // namespace

NvmePageStore::NvmePageStore(size_t page_bytes, size_t budget_bytes, std::filesystem::path dir)
    : page_bytes_(page_bytes),
      aligned_page_bytes_(align_up_sector(page_bytes)),
      budget_bytes_(budget_bytes) {
    if (page_bytes_ == 0 || aligned_page_bytes_ == 0) return;
    open_backing_file(dir);
}

NvmePageStore::~NvmePageStore() {
    close_backing_file();
    free_aligned_sector(bounce_);
    bounce_ = nullptr;
}

bool NvmePageStore::valid() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

size_t NvmePageStore::budget_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return budget_bytes_;
}

void NvmePageStore::set_budget_bytes(size_t bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    budget_bytes_ = bytes;
}

size_t NvmePageStore::active_pages() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return active_pages_;
}

size_t NvmePageStore::active_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return active_pages_ * page_bytes_;
}

size_t NvmePageStore::extent_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<size_t>(next_slot_) * aligned_page_bytes_;
}

bool NvmePageStore::has_capacity_for(size_t extra_pages) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return capacity_locked(extra_pages);
}

bool NvmePageStore::capacity_locked(size_t extra_pages) const noexcept {
    if (!valid() || !aligned_page_bytes_) return false;
    const auto cap = budget_bytes_ ? budget_bytes_ / aligned_page_bytes_ : std::numeric_limits<size_t>::max();
    return active_pages_ <= cap && extra_pages <= cap - active_pages_;
}

bool NvmePageStore::open_backing_file(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::path base = dir.empty() ? std::filesystem::temp_directory_path(ec) : dir;
    if (ec || base.empty()) return false;
    std::filesystem::create_directories(base, ec);
    if (ec) return false;
    const uint64_t seq = g_nvme_store_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const DWORD pid = GetCurrentProcessId();
    const std::wstring fname = L"fusionrt_kv_tier3_" + std::to_wstring(pid) + L"_" + std::to_wstring(seq) + L".bin";
    const std::filesystem::path full = base / fname;
    const DWORD base_flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_RANDOM_ACCESS;
    HANDLE h = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                           CREATE_NEW, base_flags | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        handle_ = h;
        direct_io_ = true;
        return true;
    }
    h = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                    CREATE_NEW, base_flags, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        handle_ = h;
        direct_io_ = false;
        std::clog << "NvmePageStore: direct I/O unavailable for " << full.string()
                  << "; falling back to OS-buffered I/O\n";
        return true;
    }
    return false;
#else
    const pid_t pid = getpid();
    const std::string fname = "fusionrt_kv_tier3_" + std::to_string(pid) + "_" + std::to_string(seq) + ".bin";
    const std::filesystem::path full = base / fname;
    int fd = -1;
#ifdef O_DIRECT
    fd = open(full.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
    if (fd >= 0) {
        direct_io_ = true;
    }
#endif
    if (fd < 0) {
        fd = open(full.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        direct_io_ = false;
        if (fd >= 0) {
            std::clog << "NvmePageStore: O_DIRECT unavailable for " << full.string()
                      << "; falling back to OS-buffered I/O\n";
        }
    }
    if (fd < 0) return false;
    (void)unlink(full.c_str());
    fd_ = fd;
    return true;
#endif
}

void NvmePageStore::close_backing_file() noexcept {
#ifdef _WIN32
    if (handle_) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
#endif
}

bool NvmePageStore::transfer(bool write, void* buffer, uint64_t offset, size_t bytes) noexcept {
    auto* ptr = static_cast<uint8_t*>(buffer);
    const auto first = offset;
#ifndef _WIN32
    const auto total = bytes;
#endif
    while (bytes) {
        const auto chunk = std::min(bytes, size_t{1} << 26);
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(offset & 0xffffffffULL);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD n = 0;
        const auto length = static_cast<DWORD>(chunk);
        const bool ok = write ? WriteFile(static_cast<HANDLE>(handle_), ptr, length, &n, &ov)
                              : ReadFile(static_cast<HANDLE>(handle_), ptr, length, &n, &ov);
        if (!ok || n != length) return false;
#else
        const auto at = static_cast<off_t>(offset);
        const auto n = write ? pwrite(fd_, ptr, chunk, at) : pread(fd_, ptr, chunk, at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0 || (static_cast<size_t>(n) != chunk &&
                       direct_io_ && static_cast<size_t>(n) % kSectorBytes)) return false;
#endif
        const auto done = static_cast<size_t>(n);
        ptr += done;
        offset += done;
        bytes -= done;
    }
#ifndef _WIN32
    if (!direct_io_) {
        (void)posix_fadvise(fd_, static_cast<off_t>(first), static_cast<off_t>(total), POSIX_FADV_DONTNEED);
    }
#else
    (void)first;
#endif
    return true;
}

bool NvmePageStore::write_pages_aligned(const void* buffer, size_t count, std::vector<int64_t>& out) {
    if (!count) { out.clear(); return true; }
    if (!buffer || reinterpret_cast<uintptr_t>(buffer) % kSectorBytes) return false;
    auto slots = [&]() -> std::vector<int64_t> {
        std::lock_guard<std::mutex> lk(mu_);
        if (!capacity_locked(count)) return {};
        const auto offset_cap = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / aligned_page_bytes_;
        const auto file_cap = budget_bytes_ ? std::min<uint64_t>(offset_cap, budget_bytes_ / aligned_page_bytes_)
                                            : offset_cap;
        if (count > file_cap || count > std::numeric_limits<size_t>::max() / aligned_page_bytes_) return {};
        std::ranges::sort(free_slots_);
        std::vector<int64_t> selected;
        selected.reserve(count);
        // Prefer one continuous extent. Bounded fragmented files fall back to runs of holes.
        size_t start = 0;
        for (size_t end = 0; end < free_slots_.size(); ++end) {
            if (end && free_slots_[end] != free_slots_[end - 1] + 1) start = end;
            if (end - start + 1 == count) {
                selected.insert(selected.end(), free_slots_.begin() + static_cast<std::ptrdiff_t>(start),
                                free_slots_.begin() + static_cast<std::ptrdiff_t>(end + 1));
                break;
            }
        }
        if (selected.empty() && static_cast<uint64_t>(next_slot_) <= file_cap - count) {
            for (size_t i = 0; i < count; ++i) selected.push_back(next_slot_ + static_cast<int64_t>(i));
        }
        if (selected.empty()) {
            const auto reused = std::min(count, free_slots_.size());
            selected.insert(selected.end(), free_slots_.begin(), free_slots_.begin() + static_cast<std::ptrdiff_t>(reused));
            if (static_cast<uint64_t>(next_slot_) > file_cap - (count - reused)) return {};
            for (size_t i = reused; i < count; ++i) selected.push_back(next_slot_ + static_cast<int64_t>(i - reused));
        }
        const auto next = std::max(next_slot_, selected.back() + 1);
        live_.reserve(static_cast<size_t>(next));
        free_slots_.reserve(static_cast<size_t>(next));  // deallocation and rollback cannot allocate
        auto* input = const_cast<uint8_t*>(static_cast<const uint8_t*>(buffer));
        for (size_t start_run = 0; start_run < count;) {
            size_t end = start_run + 1;
            while (end < count && selected[end] == selected[end - 1] + 1) ++end;
            if (!transfer(true, input + start_run * aligned_page_bytes_,
                          static_cast<uint64_t>(selected[start_run]) * aligned_page_bytes_,
                          (end - start_run) * aligned_page_bytes_)) return {};
            start_run = end;
        }
        live_.resize(static_cast<size_t>(next));
        next_slot_ = next;
        for (auto slot : selected) live_[static_cast<size_t>(slot)] = 1;
        std::erase_if(free_slots_, [&](auto slot) { return live_[static_cast<size_t>(slot)] != 0; });
        active_pages_ += count;
        return selected;
    }();
    if (slots.size() != count) return false;
    out = std::move(slots);
    return true;
}

bool NvmePageStore::read_pages_aligned(std::span<const int64_t> slots, void* buffer) {
    if (slots.empty()) return true;
    if (!buffer || reinterpret_cast<uintptr_t>(buffer) % kSectorBytes) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid() || std::ranges::any_of(slots, [&](auto slot) {
            return slot < 0 || slot >= next_slot_ || !live_[static_cast<size_t>(slot)];
        })) return false;
    auto* output = static_cast<uint8_t*>(buffer);
    for (size_t start = 0; start < slots.size();) {
        size_t end = start + 1;
        while (end < slots.size() && slots[end] == slots[end - 1] + 1) ++end;
        if (!transfer(false, output + start * aligned_page_bytes_,
                      static_cast<uint64_t>(slots[start]) * aligned_page_bytes_,
                      (end - start) * aligned_page_bytes_)) return false;
        start = end;
    }
    return true;
}

int64_t NvmePageStore::write_page(const void* src, size_t bytes) {
    if (!src || bytes != page_bytes_ || !valid()) return -1;
    std::lock_guard<std::mutex> lk(mu_);
    if (!capacity_locked(1)) return -1;
    if (!bounce_) bounce_ = alloc_aligned_sector(aligned_page_bytes_);
    if (!bounce_) return -1;
    std::memcpy(bounce_, src, bytes);
    std::memset(static_cast<uint8_t*>(bounce_) + bytes, 0, aligned_page_bytes_ - bytes);
    int64_t slot = -1;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        slot = next_slot_++;
        live_.push_back(0);
    }
    if (!transfer(true, bounce_, static_cast<uint64_t>(slot) * aligned_page_bytes_, aligned_page_bytes_)) {
        free_slots_.push_back(slot);
        return -1;
    }
    live_[static_cast<size_t>(slot)] = 1;
    ++active_pages_;
    return slot;
}

bool NvmePageStore::read_page(int64_t slot, void* dst, size_t bytes) {
    if (!dst || bytes != page_bytes_ || !valid()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= next_slot_ || !live_[static_cast<size_t>(slot)]) return false;
    if (!bounce_) bounce_ = alloc_aligned_sector(aligned_page_bytes_);
    if (!bounce_) return false;
    if (!transfer(false, bounce_, static_cast<uint64_t>(slot) * aligned_page_bytes_, aligned_page_bytes_)) return false;
    std::memcpy(dst, bounce_, bytes);
    return true;
}

void NvmePageStore::free_page(int64_t slot) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= next_slot_ || !live_[static_cast<size_t>(slot)]) return;
    live_[static_cast<size_t>(slot)] = 0;
    --active_pages_;
    free_slots_.push_back(slot);
}

}  // namespace fusionrt
