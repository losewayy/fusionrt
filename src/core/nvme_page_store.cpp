#include "fusionrt/nvme_page_store.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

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
    return bytes == 0 ? 0 : ((bytes + s - 1) / s) * s;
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
    bounce_ = alloc_aligned_sector(aligned_page_bytes_);
    if (!bounce_) return;
    std::memset(bounce_, 0, aligned_page_bytes_);
    if (!open_backing_file(dir)) {
        free_aligned_sector(bounce_);
        bounce_ = nullptr;
    }
}

NvmePageStore::~NvmePageStore() {
    close_backing_file();
    free_aligned_sector(bounce_);
    bounce_ = nullptr;
}

bool NvmePageStore::valid() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr && bounce_ != nullptr;
#else
    return fd_ >= 0 && bounce_ != nullptr;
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

bool NvmePageStore::has_capacity_for(size_t extra_pages) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid() || page_bytes_ == 0) return false;
    if (budget_bytes_ == 0) return true;
    const size_t max_pages = budget_bytes_ / aligned_page_bytes_;
    return active_pages_ + extra_pages <= max_pages;
}

bool NvmePageStore::open_backing_file(const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::path base = dir.empty() ? std::filesystem::temp_directory_path(ec) : dir;
    if (ec || base.empty()) return false;
    std::filesystem::create_directories(base, ec);
    const uint64_t seq = g_nvme_store_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const DWORD pid = GetCurrentProcessId();
    const std::wstring fname = L"fusionrt_kv_tier3_" + std::to_wstring(pid) + L"_" + std::to_wstring(seq) + L".bin";
    const std::filesystem::path full = base / fname;
    const DWORD base_flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_RANDOM_ACCESS;
    HANDLE h = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                           CREATE_ALWAYS, base_flags | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        handle_ = h;
        direct_io_ = true;
        return true;
    }
    h = CreateFileW(full.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                    CREATE_ALWAYS, base_flags, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        handle_ = h;
        direct_io_ = false;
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

int64_t NvmePageStore::write_page(const void* src, size_t bytes) {
    if (!src || bytes != page_bytes_) return -1;
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid()) return -1;
    if (budget_bytes_ > 0 && (active_pages_ + 1) * aligned_page_bytes_ > budget_bytes_) return -1;

    int64_t slot = -1;
    bool reused = false;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
        reused = true;
    } else {
        slot = next_slot_++;
    }

    std::memcpy(bounce_, src, bytes);
    if (aligned_page_bytes_ > bytes) {
        std::memset(static_cast<uint8_t*>(bounce_) + bytes, 0, aligned_page_bytes_ - bytes);
    }

    const uint64_t offset = static_cast<uint64_t>(slot) * static_cast<uint64_t>(aligned_page_bytes_);
    bool ok = true;
#ifdef _WIN32
    const uint8_t* ptr = static_cast<const uint8_t*>(bounce_);
    size_t remaining = aligned_page_bytes_;
    uint64_t cur_off = offset;
    while (remaining > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, size_t{1} << 26));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD written = 0;
        if (!WriteFile(static_cast<HANDLE>(handle_), ptr, chunk, &written, &ov) || written != chunk) {
            ok = false;
            break;
        }
        ptr += written;
        cur_off += written;
        remaining -= written;
    }
#else
    const uint8_t* ptr = static_cast<const uint8_t*>(bounce_);
    size_t remaining = aligned_page_bytes_;
    off_t cur_off = static_cast<off_t>(offset);
    while (remaining > 0) {
        const ssize_t n = pwrite(fd_, ptr, remaining, cur_off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        ptr += n;
        cur_off += n;
        remaining -= static_cast<size_t>(n);
    }
    if (ok && !direct_io_) {
        (void)posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(aligned_page_bytes_),
                            POSIX_FADV_DONTNEED);
    }
#endif
    if (!ok) {
        if (reused) free_slots_.push_back(slot);
        return -1;
    }
    ++active_pages_;
    return slot;
}

bool NvmePageStore::read_page(int64_t slot, void* dst, size_t bytes) {
    if (!dst || bytes != page_bytes_ || slot < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid() || slot >= next_slot_) return false;

    const uint64_t offset = static_cast<uint64_t>(slot) * static_cast<uint64_t>(aligned_page_bytes_);
    bool ok = true;
#ifdef _WIN32
    uint8_t* ptr = static_cast<uint8_t*>(bounce_);
    size_t remaining = aligned_page_bytes_;
    uint64_t cur_off = offset;
    while (remaining > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, size_t{1} << 26));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD read_n = 0;
        if (!ReadFile(static_cast<HANDLE>(handle_), ptr, chunk, &read_n, &ov) || read_n != chunk) {
            ok = false;
            break;
        }
        ptr += read_n;
        cur_off += read_n;
        remaining -= read_n;
    }
#else
    uint8_t* ptr = static_cast<uint8_t*>(bounce_);
    size_t remaining = aligned_page_bytes_;
    off_t cur_off = static_cast<off_t>(offset);
    while (remaining > 0) {
        const ssize_t n = pread(fd_, ptr, remaining, cur_off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        ptr += n;
        cur_off += n;
        remaining -= static_cast<size_t>(n);
    }
    if (ok && !direct_io_) {
        (void)posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(aligned_page_bytes_),
                            POSIX_FADV_DONTNEED);
    }
#endif
    if (!ok) return false;
    std::memcpy(dst, bounce_, bytes);
    return true;
}

void NvmePageStore::free_page(int64_t slot) noexcept {
    if (slot < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (active_pages_ > 0) --active_pages_;
    free_slots_.push_back(slot);
}

}  // namespace fusionrt
