#pragma once

#include "fusionrt/cost_model.h"
#include "fusionrt/elastic_host_memory.h"
#include "expert_store.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "../core/cpu_moe.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#include <cwchar>
#else
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fusionrt {

// Physical RAM floor for the elastic pinned L2 tier: respect both the OS-scaled
// elastic host comfort watermark and any user-configured --ram-reserve-mib.
inline size_t compute_pin_l2_floor_bytes(int ram_reserve_mib,
                                         size_t os_watermark_bytes = elastic_host::free_watermark_bytes()) noexcept {
    const size_t reserve = static_cast<size_t>(std::max(0, ram_reserve_mib)) << 20;
    return std::max(os_watermark_bytes, reserve);
}

// Physical prefill-borrow tail width: double-buffered prefill borrows up to ~2*E
// slots for its two cold-expert windows plus any transient single-sweep scratch
// and aux tail borrowed from the end of L1.
inline int compute_pin_l2_borrow_cover(int l1_slots, int num_experts,
                                       size_t unit_bytes = 0,
                                       size_t extra_borrow_bytes = 0) noexcept {
    if (l1_slots <= 0) return 0;
    size_t cover_width = static_cast<size_t>(std::max(0, num_experts)) * 2;
    if (unit_bytes > 0 && extra_borrow_bytes > 0) {
        cover_width += (extra_borrow_bytes + unit_bytes - 1) / unit_bytes;
    }
    const size_t slots = static_cast<size_t>(l1_slots);
    return cover_width >= slots ? 0 : static_cast<int>(slots - cover_width);
}

// Page/sector-aligned reusable scratch buffer for OS-cache-bypassing file I/O.
class AlignedBounceBuffer {
public:
    AlignedBounceBuffer() = default;
    ~AlignedBounceBuffer() { reset(); }
    AlignedBounceBuffer(const AlignedBounceBuffer&) = delete;
    AlignedBounceBuffer& operator=(const AlignedBounceBuffer&) = delete;
    AlignedBounceBuffer(AlignedBounceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          capacity_(std::exchange(other.capacity_, 0)),
          alignment_(std::exchange(other.alignment_, 0)) {}
    AlignedBounceBuffer& operator=(AlignedBounceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            capacity_ = std::exchange(other.capacity_, 0);
            alignment_ = std::exchange(other.alignment_, 0);
        }
        return *this;
    }

    uint8_t* ensure(size_t bytes, size_t alignment) noexcept {
        if (bytes == 0) return nullptr;
        const size_t align = std::max<size_t>(alignment, 4096u);
        if ((align & (align - 1)) != 0) return nullptr;
        const size_t gran = std::max<size_t>(align, 65536u);
        if (bytes > std::numeric_limits<size_t>::max() - gran) return nullptr;
        const size_t rounded = (bytes + gran - 1) & ~(gran - 1);
        if (data_ && capacity_ >= rounded && alignment_ >= align) return data_;

        reset();
#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, rounded, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) return nullptr;
        data_ = static_cast<uint8_t*>(p);
        capacity_ = rounded;
        alignment_ = std::max<size_t>(align, 65536u);
#else
        void* p = nullptr;
        if (posix_memalign(&p, align, rounded) != 0 || !p) return nullptr;
        data_ = static_cast<uint8_t*>(p);
        capacity_ = rounded;
        alignment_ = align;
#endif
        return data_;
    }

    void reset() noexcept {
        if (!data_) return;
#ifdef _WIN32
        (void)VirtualFree(data_, 0, MEM_RELEASE);
#else
        std::free(data_);
#endif
        data_ = nullptr;
        capacity_ = 0;
        alignment_ = 0;
    }

    uint8_t* data() const noexcept { return data_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t alignment() const noexcept { return alignment_; }

private:
    uint8_t* data_ = nullptr;
    size_t capacity_ = 0;
    size_t alignment_ = 0;
};

// Resolves read-only mmap weight views to their backing OS files and reads
// requested spans directly without faulting mmap pages into the process
// working set or polluting the OS page cache.
//
// - Windows: CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN |
//   FILE_FLAG_OVERLAPPED) + sector-aligned bounce buffer + positional ReadFile.
// - Linux: pread + posix_fadvise(..., POSIX_FADV_DONTNEED).
//
// Synthetic/in-memory views, partial mappings, or volumes rejecting unbuffered
// I/O return false/nullptr so callers transparently fall back to mapped pack().
class DirectMappedReader {
public:
    struct ThreadScratch {
        AlignedBounceBuffer values_buf;
        AlignedBounceBuffer scales_buf;
#ifdef _WIN32
        HANDLE event = nullptr;
        ThreadScratch() = default;
        ~ThreadScratch() {
            if (event) CloseHandle(event);
        }
        ThreadScratch(const ThreadScratch&) = delete;
        ThreadScratch& operator=(const ThreadScratch&) = delete;
        ThreadScratch(ThreadScratch&& other) noexcept
            : values_buf(std::move(other.values_buf)),
              scales_buf(std::move(other.scales_buf)),
              event(std::exchange(other.event, nullptr)) {}
        ThreadScratch& operator=(ThreadScratch&& other) noexcept {
            if (this != &other) {
                if (event) CloseHandle(event);
                values_buf = std::move(other.values_buf);
                scales_buf = std::move(other.scales_buf);
                event = std::exchange(other.event, nullptr);
            }
            return *this;
        }
#endif
    };

    DirectMappedReader() = default;
    DirectMappedReader(const DirectMappedReader&) = delete;
    DirectMappedReader& operator=(const DirectMappedReader&) = delete;

    const uint8_t* read_view(std::span<const uint8_t> view,
                             AlignedBounceBuffer& buf,
                             ThreadScratch& scratch) {
        if (view.empty()) return nullptr;
        auto entry = resolve_entry(view.data(), view.size());
        if (!entry || entry->failed.load(std::memory_order_relaxed)) return nullptr;

        const auto addr = reinterpret_cast<uintptr_t>(view.data());
        const uint64_t rel = static_cast<uint64_t>(addr - entry->base);
        if (rel > entry->span_size || view.size() > entry->span_size - rel) return nullptr;
        const uint64_t file_offset = entry->map_offset + rel;
        if (file_offset > entry->file_size || view.size() > entry->file_size - file_offset) return nullptr;

#ifdef _WIN32
        const size_t sector = entry->sector_size;
        const uint64_t aligned_offset = file_offset & ~static_cast<uint64_t>(sector - 1);
        const size_t prefix = static_cast<size_t>(file_offset - aligned_offset);
        if (view.size() > std::numeric_limits<size_t>::max() - prefix - sector) return nullptr;
        const size_t total_needed = prefix + view.size();
        const size_t aligned_len = (total_needed + sector - 1) & ~(sector - 1);
        uint8_t* dst = buf.ensure(aligned_len, sector);
        if (!dst) return nullptr;
        if (!scratch.event) scratch.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!scratch.event) return nullptr;

        constexpr size_t kMaxChunk = size_t{4} << 20;
        size_t pos = 0;
        while (pos < total_needed) {
            const size_t chunk_aligned = std::min(kMaxChunk, aligned_len - pos);
            const size_t chunk_needed = std::min(chunk_aligned, total_needed - pos);
            const uint64_t cur_off = aligned_offset + pos;
            if (!ResetEvent(scratch.event)) return nullptr;
            OVERLAPPED ov{};
            ov.hEvent = scratch.event;
            ov.Offset = static_cast<DWORD>(cur_off & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
            const BOOL ok = ReadFile(entry->file, dst + pos, static_cast<DWORD>(chunk_aligned), nullptr, &ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                entry->failed.store(true, std::memory_order_relaxed);
                return nullptr;
            }
            DWORD got = 0;
            if (!GetOverlappedResult(entry->file, &ov, &got, TRUE) || got < chunk_needed) {
                entry->failed.store(true, std::memory_order_relaxed);
                return nullptr;
            }
            pos += chunk_aligned;
        }
        return dst + prefix;
#else
        (void)scratch;
        uint8_t* dst = buf.ensure(view.size(), 4096u);
        if (!dst) return nullptr;
        size_t done = 0;
        while (done < view.size()) {
            const ssize_t n = ::pread(entry->fd, dst + done, view.size() - done,
                                      static_cast<off_t>(file_offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                entry->failed.store(true, std::memory_order_relaxed);
                return nullptr;
            }
            if (n == 0) {
                entry->failed.store(true, std::memory_order_relaxed);
                return nullptr;
            }
            done += static_cast<size_t>(n);
        }
#ifdef POSIX_FADV_DONTNEED
        const long ps = ::sysconf(_SC_PAGESIZE);
        const size_t page = ps > 0 ? static_cast<size_t>(ps) : size_t{4096};
        const uint64_t adv_off = file_offset & ~static_cast<uint64_t>(page - 1);
        const uint64_t adv_end = (file_offset + view.size() + page - 1) & ~static_cast<uint64_t>(page - 1);
        if (adv_end > adv_off) {
            (void)::posix_fadvise(entry->fd, static_cast<off_t>(adv_off),
                                  static_cast<off_t>(adv_end - adv_off), POSIX_FADV_DONTNEED);
        }
#endif
        return dst;
#endif
    }

    bool pack_backing(const ExpertStore::DirectBacking& backing,
                      uint8_t* dst,
                      size_t expected_bytes,
                      ThreadScratch& scratch) {
        if (!dst || expected_bytes == 0 || !backing.file_backed ||
            backing.output_bytes != expected_bytes || backing.values.empty()) {
            return false;
        }
        if (backing.encode) {
            if (backing.block_bytes == 0 || (expected_bytes % backing.block_bytes) != 0) {
                return false;
            }
            const uint8_t* vals = read_view(backing.values, scratch.values_buf, scratch);
            if (!vals) return false;
            const uint8_t* scales = nullptr;
            if (!backing.scales.empty()) {
                scales = read_view(backing.scales, scratch.scales_buf, scratch);
                if (!scales) return false;
            }
            backing.encode(vals, scales, backing.global, dst, 0, expected_bytes / backing.block_bytes);
            return true;
        }
        if (backing.values.size() != expected_bytes) return false;
        const uint8_t* vals = read_view(backing.values, scratch.values_buf, scratch);
        if (!vals) return false;
        std::memcpy(dst, vals, expected_bytes);
        return true;
    }

    bool pack_expert_plane(const ExpertStore& store,
                           size_t plane,
                           int expert_id,
                           uint8_t* dst,
                           size_t expected_bytes,
                           ThreadScratch& scratch) {
        return pack_backing(store.expert_direct_backing(plane, expert_id), dst, expected_bytes, scratch);
    }

    bool pack_expert_plane_or_fallback(const ExpertStore& store,
                                       size_t plane,
                                       int expert_id,
                                       uint8_t* dst,
                                       size_t expected_bytes,
                                       ThreadScratch& scratch) {
        if (pack_expert_plane(store, plane, expert_id, dst, expected_bytes, scratch)) {
            return true;
        }
        store.expert(plane, expert_id).pack(dst, 0, expected_bytes);
        return false;
    }

    size_t cached_file_count() const {
        std::shared_lock lock(mu_);
        size_t count = 0;
        for (const auto& e : entries_) {
            if (!e->failed.load(std::memory_order_relaxed) && e->has_open_handle()) ++count;
        }
        return count;
    }

private:
    struct FileEntry {
        uintptr_t base = 0;
        uint64_t map_offset = 0;
        size_t span_size = 0;
        uint64_t file_size = 0;
        size_t sector_size = 4096;
        std::atomic<bool> failed{false};
#ifdef _WIN32
        HANDLE file = INVALID_HANDLE_VALUE;
        bool has_open_handle() const noexcept { return file != INVALID_HANDLE_VALUE; }
        ~FileEntry() {
            if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        }
#else
        int fd = -1;
        bool has_open_handle() const noexcept { return fd >= 0; }
        ~FileEntry() {
            if (fd >= 0) ::close(fd);
        }
#endif
    };

    std::shared_ptr<FileEntry> find_cached_locked(uintptr_t addr, size_t len, bool& matched) const {
        matched = false;
        for (const auto& e : entries_) {
            if (addr >= e->base && addr - e->base < e->span_size) {
                matched = true;
                if (e->failed.load(std::memory_order_relaxed)) return nullptr;
                if (len <= e->span_size - (addr - e->base)) return e;
                return nullptr;
            }
        }
        return nullptr;
    }

    std::shared_ptr<FileEntry> resolve_entry(const uint8_t* ptr, size_t len) {
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        {
            std::shared_lock lock(mu_);
            bool matched = false;
            auto hit = find_cached_locked(addr, len, matched);
            if (matched) return hit;
        }

#ifdef _WIN32
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(ptr, &mbi, sizeof(mbi)) == 0) return nullptr;
        if (mbi.State != MEM_COMMIT || mbi.Type != MEM_MAPPED || !mbi.AllocationBase) return nullptr;
        const auto alloc_base = reinterpret_cast<uintptr_t>(mbi.AllocationBase);

        std::unique_lock lock(mu_);
        {
            bool matched = false;
            auto hit = find_cached_locked(addr, len, matched);
            if (matched) return hit;
        }

        size_t mapped_span = 0;
        uintptr_t probe = alloc_base;
        while (true) {
            MEMORY_BASIC_INFORMATION seg{};
            if (VirtualQuery(reinterpret_cast<const void*>(probe), &seg, sizeof(seg)) == 0) break;
            if (seg.AllocationBase != mbi.AllocationBase || seg.State != MEM_COMMIT ||
                seg.Type != MEM_MAPPED || seg.RegionSize == 0) {
                break;
            }
            mapped_span += static_cast<size_t>(seg.RegionSize);
            if (probe > std::numeric_limits<uintptr_t>::max() - static_cast<uintptr_t>(seg.RegionSize)) break;
            probe += static_cast<uintptr_t>(seg.RegionSize);
        }

        auto record_failed = [&]() -> std::shared_ptr<FileEntry> {
            auto bad = std::make_shared<FileEntry>();
            bad->base = alloc_base;
            bad->span_size = mapped_span;
            bad->failed.store(true, std::memory_order_relaxed);
            entries_.push_back(bad);
            return nullptr;
        };

        std::wstring device_path;
        size_t name_cap = 1024;
        for (;;) {
            device_path.resize(name_cap);
            const DWORD n = GetMappedFileNameW(GetCurrentProcess(), mbi.AllocationBase,
                                               device_path.data(), static_cast<DWORD>(name_cap));
            if (n == 0) {
                device_path.clear();
                break;
            }
            if (n < name_cap - 1) {
                device_path.resize(n);
                break;
            }
            if (name_cap >= 32768) {
                device_path.clear();
                break;
            }
            name_cap *= 2;
        }
        if (device_path.empty()) return record_failed();

        constexpr DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        constexpr DWORD kFlags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED;

        std::wstring open_path = L"\\\\?\\GLOBALROOT";
        open_path += device_path;
        HANDLE h = CreateFileW(open_path.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING, kFlags, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            wchar_t drives[512]{};
            const DWORD dlen = GetLogicalDriveStringsW(static_cast<DWORD>(std::size(drives) - 1), drives);
            for (const wchar_t* p = drives; p < drives + dlen && *p; p += std::wcslen(p) + 1) {
                wchar_t letter[3] = {p[0], L':', L'\0'};
                wchar_t target[1024]{};
                const DWORD tlen = QueryDosDeviceW(letter, target, static_cast<DWORD>(std::size(target)));
                if (tlen == 0) continue;
                const size_t prefix_len = std::wcslen(target);
                if (prefix_len > 0 && device_path.size() > prefix_len &&
                    device_path.compare(0, prefix_len, target, prefix_len) == 0 &&
                    device_path[prefix_len] == L'\\') {
                    std::wstring dos_path = L"\\\\?\\";
                    dos_path.append(letter, 2);
                    dos_path.append(device_path, prefix_len, std::wstring::npos);
                    h = CreateFileW(dos_path.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING, kFlags, nullptr);
                    if (h != INVALID_HANDLE_VALUE) break;
                }
            }
        }
        if (h == INVALID_HANDLE_VALUE) return record_failed();

        LARGE_INTEGER fsz{};
        // Require a whole-file mapping starting at offset 0 (matching map_readonly_file):
        // mapped_span >= file_size guarantees the view covers the entire file from byte 0.
        if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0 ||
            mapped_span < static_cast<uint64_t>(fsz.QuadPart)) {
            CloseHandle(h);
            return record_failed();
        }

        size_t sector = 4096;
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
        FILE_STORAGE_INFO sinfo{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &sinfo, sizeof(sinfo))) {
            auto consider = [&](DWORD v) {
                if (v > sector && v <= 65536 && (v & (v - 1)) == 0) sector = static_cast<size_t>(v);
            };
            consider(sinfo.LogicalBytesPerSector);
            consider(sinfo.PhysicalBytesPerSectorForAtomicity);
        }
#endif

        auto entry = std::make_shared<FileEntry>();
        entry->base = alloc_base;
        entry->map_offset = 0;
        entry->file_size = static_cast<uint64_t>(fsz.QuadPart);
        entry->span_size = static_cast<size_t>(std::min<uint64_t>(mapped_span, entry->file_size));
        entry->sector_size = sector;
        entry->file = h;
        entries_.push_back(entry);

        if (addr >= entry->base && addr - entry->base < entry->span_size &&
            len <= entry->span_size - (addr - entry->base)) {
            return entry;
        }
        return nullptr;
#else
        std::unique_lock lock(mu_);
        {
            bool matched = false;
            auto hit = find_cached_locked(addr, len, matched);
            if (matched) return hit;
        }

        std::ifstream maps("/proc/self/maps");
        if (!maps) return nullptr;
        std::string line;
        uintptr_t map_start = 0;
        uintptr_t map_end = 0;
        uint64_t map_off = 0;
        std::string pathname;
        bool in_range = false;
        bool file_ok = false;

        while (std::getline(maps, line)) {
            const auto dash = line.find('-');
            if (dash == std::string::npos) continue;
            const auto sp1 = line.find(' ', dash + 1);
            if (sp1 == std::string::npos) continue;
            const uintptr_t s = static_cast<uintptr_t>(std::strtoull(line.c_str(), nullptr, 16));
            const uintptr_t e = static_cast<uintptr_t>(std::strtoull(line.c_str() + dash + 1, nullptr, 16));
            if (addr < s || addr >= e) continue;
            in_range = true;
            map_start = s;
            map_end = e;

            size_t pos = sp1 + 1;
            const auto sp2 = line.find(' ', pos);
            if (sp2 == std::string::npos || line[pos] != 'r') break;
            pos = sp2 + 1;
            const auto sp3 = line.find(' ', pos);
            if (sp3 == std::string::npos) break;
            map_off = static_cast<uint64_t>(std::strtoull(line.c_str() + pos, nullptr, 16));
            pos = sp3 + 1;
            const auto sp4 = line.find(' ', pos);  // dev
            if (sp4 == std::string::npos) break;
            pos = sp4 + 1;
            const auto sp5 = line.find(' ', pos);  // inode
            if (sp5 == std::string::npos) break;
            pos = line.find_first_not_of(" \t", sp5 + 1);
            if (pos == std::string::npos) break;
            pathname = line.substr(pos);
            if (pathname.empty() || pathname[0] != '/') break;
            if (pathname.size() >= 10 &&
                pathname.compare(pathname.size() - 10, 10, " (deleted)") == 0) {
                break;
            }
            file_ok = true;
            break;
        }
        if (!in_range) return nullptr;

        auto record_failed = [&]() -> std::shared_ptr<FileEntry> {
            auto bad = std::make_shared<FileEntry>();
            bad->base = map_start;
            bad->span_size = static_cast<size_t>(map_end - map_start);
            bad->failed.store(true, std::memory_order_relaxed);
            entries_.push_back(bad);
            return nullptr;
        };

        if (!file_ok) return record_failed();

        const int fd = ::open(pathname.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return record_failed();
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            map_off > static_cast<uint64_t>(st.st_size)) {
            ::close(fd);
            return record_failed();
        }
#ifdef POSIX_FADV_SEQUENTIAL
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        auto entry = std::make_shared<FileEntry>();
        entry->base = map_start;
        entry->map_offset = map_off;
        entry->file_size = static_cast<uint64_t>(st.st_size);
        entry->span_size = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(map_end - map_start), entry->file_size - map_off));
        entry->fd = fd;
        entries_.push_back(entry);

        if (addr >= entry->base && addr - entry->base < entry->span_size &&
            len <= entry->span_size - (addr - entry->base)) {
            return entry;
        }
        return nullptr;
#endif
    }

    mutable std::shared_mutex mu_;
    std::vector<std::shared_ptr<FileEntry>> entries_;
};

#ifdef FUSIONRT_ENABLE_CUDA

struct PinL2Candidate {
    int pl = 0;
    int e = 0;
    int tier = 0;   // 0 = cold, 1 = elastic tail, 2 = prefill-borrow tail
    int l1_slot = -1;
    double heat = 0.0;
};

// Non-blocking, OS-pressure-elastic pinned L2 expert slab cache.
//
// Populates pinned host slabs asynchronously on a single background thread so
// model load and cold TTFT pay zero startup stall, preserves all GPU/CPU fast
// paths (ranked_moe, native ModelOptNvfp4 prefill, mapped_rotations, window
// restore), and releases tail slabs back to the OS whenever free RAM dips
// below the comfort floor.
class ElasticPinnedL2 {
public:
    static constexpr int kSlabSlots = 64;
    static constexpr int kTrickleSlabSlots = 16;

    struct Slab {
        int slot_begin = 0;
        int count = 0;
        std::shared_ptr<uint8_t> gate_host;
        std::shared_ptr<uint8_t> up_host;
        std::shared_ptr<uint8_t> down_host;
    };

    ~ElasticPinnedL2() { release(); }

    void start(int device_id,
               int num_layers,
               int num_experts,
               size_t unit_gate,
               size_t unit_up,
               size_t unit_down,
               int pin_l2_gib,
               int ram_reserve_mib,
               std::vector<std::shared_ptr<const ExpertStore>> stores,
               std::vector<PinL2Candidate> candidates) {
        release();
        const size_t unit = unit_gate + unit_up + unit_down;
        if (pin_l2_gib == 0 || num_layers <= 0 || num_experts <= 0 || unit == 0 || candidates.empty()) return;

        // Release clean read-only mmap weight-upload pages back to standby so
        // available RAM reflects real headroom rather than just-uploaded L1 pages.
        (void)elastic_host::reclaim_if_pressured(/*force=*/true);
        const size_t avail = query_host_available_memory_bytes();
        floor_bytes_ = compute_pin_l2_floor_bytes(ram_reserve_mib);
        size_t budget = (avail > floor_bytes_) ? (avail - floor_bytes_) : 0;
        if (pin_l2_gib > 0) {
            const size_t cap = static_cast<size_t>(pin_l2_gib) << 30;
            budget = std::min(budget, cap);
        }
        if (budget < unit) {
            std::clog << "MoE elastic pinned L2: skipped (avail_mib=" << (avail >> 20)
                      << " floor_mib=" << (floor_bytes_ >> 20) << ")\n";
            return;
        }

        // Priority order: cold experts (hottest first), then elastic tail,
        // then prefill-borrow tail (highest L1 slot first, matching borrow order).
        std::sort(candidates.begin(), candidates.end(), [](const PinL2Candidate& a, const PinL2Candidate& b) {
            if (a.tier != b.tier) return a.tier < b.tier;
            if (a.tier > 0 && a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
            if (a.heat != b.heat) return a.heat > b.heat;
            return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
        });

        const size_t target = std::min(candidates.size(), budget / unit);
        if (target == 0) return;
        candidates.resize(target);

        // Preserve heat/tier priority across 256-slot bands while sorting each band
        // by (layer, expert) so NVMe reads become ascending sequential I/O.
        constexpr size_t kLocalityBand = 256;
        for (size_t off = 0; off < candidates.size(); off += kLocalityBand) {
            const size_t end = std::min(candidates.size(), off + kLocalityBand);
            std::sort(candidates.begin() + static_cast<std::ptrdiff_t>(off),
                      candidates.begin() + static_cast<std::ptrdiff_t>(end),
                      [](const PinL2Candidate& a, const PinL2Candidate& b) {
                          return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
                      });
        }

        device_id_ = device_id;
        num_layers_ = num_layers;
        E_ = num_experts;
        unit_gate_ = unit_gate;
        unit_up_ = unit_up;
        unit_down_ = unit_down;
        target_slots_ = static_cast<int>(target);

        const size_t total_gids = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
        map_size_ = total_gids;
        map_ = std::make_unique<std::atomic<int32_t>[]>(total_gids);
        for (size_t i = 0; i < total_gids; ++i) map_[i].store(-1, std::memory_order_relaxed);

        gate_ptrs_.assign(target, nullptr);
        if (unit_up_ > 0) up_ptrs_.assign(target, nullptr);
        down_ptrs_.assign(target, nullptr);
        slot_to_gid_.assign(target, -1);
        ready_slots_.store(0, std::memory_order_relaxed);
        packing_.store(true, std::memory_order_release);
        active_.store(true, std::memory_order_release);

        std::clog << "MoE elastic pinned L2: async target_slots=" << target
                  << " target_mib=" << ((target * unit) >> 20)
                  << " avail_mib=" << (avail >> 20)
                  << " floor_mib=" << (floor_bytes_ >> 20) << '\n';

        // Populate slabs asynchronously on a dedicated low-contention background
        // thread so model load / cold TTFT pay zero stall and inference CPU workers
        // remain 100% uncontended.
        worker_ = std::jthread([this, stores = std::move(stores), cands = std::move(candidates)](std::stop_token stop) {
            populate_loop(stop, stores, cands);
        });
    }

    void release() {
        stop_worker();
        packing_.store(false, std::memory_order_release);
        active_.store(false, std::memory_order_release);
        if (map_) {
            for (size_t i = 0; i < map_size_; ++i) map_[i].store(-1, std::memory_order_relaxed);
        }
        std::lock_guard lock(mu_);
        slabs_.clear();
        gate_ptrs_.clear();
        up_ptrs_.clear();
        down_ptrs_.clear();
        slot_to_gid_.clear();
        map_.reset();
        map_size_ = 0;
        ready_slots_.store(0, std::memory_order_relaxed);
        target_slots_ = 0;
    }

    bool active() const noexcept {
        return active_.load(std::memory_order_acquire) && ready_slots_.load(std::memory_order_acquire) > 0;
    }

    bool enabled() const noexcept { return active_.load(std::memory_order_acquire); }
    bool packing() const noexcept { return packing_.load(std::memory_order_acquire); }
    void begin_foreground() noexcept { foreground_busy_.fetch_add(1, std::memory_order_release); }
    void end_foreground() noexcept { foreground_busy_.fetch_sub(1, std::memory_order_release); }

    // Re-ranks remaining unpacked L2 candidates using freshly observed prefill
    // route heat (e.g., zero-.fprof first launch) so the hottest cold experts
    // jump immediately to the front of the background packing queue.
    void reprioritize_unpacked(std::span<const double> lifetime_heat) {
        if (!packing_.load(std::memory_order_acquire) || lifetime_heat.empty()) return;
        {
            std::lock_guard lock(heat_mu_);
            pending_heat_.assign(lifetime_heat.begin(), lifetime_heat.end());
        }
        heat_dirty_.store(true, std::memory_order_release);
    }
    int ready_slots() const noexcept { return ready_slots_.load(std::memory_order_acquire); }
    int target_slots() const noexcept { return target_slots_; }
    size_t ready_bytes() const noexcept {
        return static_cast<size_t>(std::max(0, ready_slots())) * (unit_gate_ + unit_up_ + unit_down_);
    }
    size_t target_bytes() const noexcept {
        return static_cast<size_t>(std::max(0, target_slots_)) * (unit_gate_ + unit_up_ + unit_down_);
    }

    bool has(int pool_layer, int expert) const noexcept {
        if (!active_.load(std::memory_order_acquire) || !map_ || pool_layer < 0 || expert < 0 || expert >= E_)
            return false;
        const size_t idx = static_cast<size_t>(pool_layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert);
        return idx < map_size_ && map_[idx].load(std::memory_order_acquire) >= 0;
    }

    const uint8_t* ptr(int pool_layer, int expert, size_t plane) const noexcept {
        if (!active_.load(std::memory_order_acquire) || !map_ || pool_layer < 0 || expert < 0 || expert >= E_)
            return nullptr;
        const size_t idx = static_cast<size_t>(pool_layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert);
        if (idx >= map_size_) return nullptr;
        const int32_t slot = map_[idx].load(std::memory_order_acquire);
        if (slot < 0) return nullptr;
        const size_t s = static_cast<size_t>(slot);
        if (plane == 0) return s < gate_ptrs_.size() ? gate_ptrs_[s] : nullptr;
        if (plane == 1) return s < up_ptrs_.size() ? up_ptrs_[s] : nullptr;
        if (plane == 2) return s < down_ptrs_.size() ? down_ptrs_[s] : nullptr;
        return nullptr;
    }

    // Populates `out` for cold routed experts resident in pinned L2.
    // When `allow_partial` is false, requires EVERY cold expert in `routes` to be
    // resident (for callers without per-expert fallback); when `allow_partial` is
    // true (e.g. mapped NVFP4 with per-expert fallback), returns true if at least
    // one cold expert is pinned so pinned hits read locked RAM without faulting mmap.
    bool fill_cpu_slabs(int pool_layer, std::span<const int32_t> routes,
                        const int32_t* mapping, std::span<const int32_t> offloaded,
                        std::vector<int32_t>& scratch_map, CpuMoeL2Slabs& out,
                        bool allow_partial = false) const {
        if (!active() || pool_layer < 0 || pool_layer >= num_layers_ || routes.empty()) return false;
        const size_t base = static_cast<size_t>(pool_layer) * static_cast<size_t>(E_);
        if (base + static_cast<size_t>(E_) > map_size_) return false;
        scratch_map.assign(static_cast<size_t>(E_), -1);
        bool any_hit = false;
        for (const int32_t e : routes) {
            if (e < 0 || e >= E_) continue;
            const bool is_resident = (mapping && mapping[e] >= 0) ||
                                     (!offloaded.empty() && static_cast<size_t>(e) < offloaded.size() &&
                                      offloaded[static_cast<size_t>(e)] >= 0);
            if (is_resident) continue;
            const int32_t s = map_[base + static_cast<size_t>(e)].load(std::memory_order_acquire);
            if (s < 0) {
                if (!allow_partial) return false;
                continue;
            }
            any_hit = true;
            scratch_map[static_cast<size_t>(e)] = s;
        }
        if (!any_hit) return false;
        out.slab_slots = 1;
        out.unit_gate = unit_gate_;
        out.unit_up = unit_up_;
        out.unit_down = unit_down_;
        out.gate_slabs = gate_ptrs_;
        out.up_slabs = up_ptrs_;
        out.down_slabs = down_ptrs_;
        out.expert_to_l2_slot = scratch_map.data();
        out.num_experts = E_;
        return true;
    }

    // Must be called ONLY at quiescent boundaries (after GPU copy streams and
    // CPU MoE workers are synchronized/idle) so no consumer holds slab pointers.
    // Releases lowest-priority tail slabs back to the OS until free RAM recovers
    // above floor_bytes_ (or all slabs are freed).
    size_t trim_if_pressured(size_t simulated_avail_bytes = 0, bool force_simulated = false) {
        if (!enabled()) return 0;
        const size_t avail = force_simulated ? simulated_avail_bytes : query_host_available_memory_bytes();
        if (avail == 0 || avail >= floor_bytes_) return 0;

        // Stop background population before mutating slabs_ so no new slabs are pushed.
        stop_worker();
        packing_.store(false, std::memory_order_release);

        std::lock_guard lock(mu_);
        if (slabs_.empty()) return 0;
        const size_t unit = unit_gate_ + unit_up_ + unit_down_;
        const size_t deficit = floor_bytes_ - avail;
        size_t freed_bytes = 0;
        int freed_slabs = 0;
        while (!slabs_.empty() && freed_bytes < deficit) {
            const Slab& tail = slabs_.back();
            for (int i = 0; i < tail.count; ++i) {
                const size_t s = static_cast<size_t>(tail.slot_begin + i);
                if (s < slot_to_gid_.size() && slot_to_gid_[s] >= 0) {
                    const size_t idx = static_cast<size_t>(slot_to_gid_[s]);
                    if (idx < map_size_) map_[idx].store(-1, std::memory_order_release);
                    slot_to_gid_[s] = -1;
                }
                if (s < gate_ptrs_.size()) gate_ptrs_[s] = nullptr;
                if (s < up_ptrs_.size()) up_ptrs_[s] = nullptr;
                if (s < down_ptrs_.size()) down_ptrs_[s] = nullptr;
            }
            const size_t slab_bytes = static_cast<size_t>(tail.count) * unit;
            ready_slots_.fetch_sub(tail.count, std::memory_order_release);
            slabs_.pop_back();
            freed_bytes += slab_bytes;
            ++freed_slabs;
        }
        if (freed_slabs > 0) {
            std::clog << "MoE elastic pinned L2 trim: freed_slabs=" << freed_slabs
                      << " freed_mib=" << (freed_bytes >> 20)
                      << " remaining_slots=" << ready_slots_.load(std::memory_order_relaxed)
                      << " avail_mib=" << (avail >> 20)
                      << " floor_mib=" << (floor_bytes_ >> 20) << '\n';
        }
        return freed_bytes;
    }

private:
    void stop_worker() {
        if (worker_.joinable()) {
            worker_.request_stop();
            worker_.join();
        }
    }

    static std::shared_ptr<uint8_t> alloc_pinned(size_t bytes) {
        if (bytes == 0) return {};
        void* p = nullptr;
        if (cuda_host_alloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            return {};
        }
        return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* ptr) {
            if (ptr) (void)cuda_host_free(ptr);
        });
    }

    void populate_loop(std::stop_token stop,
                       const std::vector<std::shared_ptr<const ExpertStore>>& stores,
                       std::vector<PinL2Candidate> cands) {
        const auto t0 = std::chrono::steady_clock::now();
        int prev = -1;
        (void)cudaGetDevice(&prev);
        if (device_id_ >= 0) (void)cudaSetDevice(device_id_);

        const size_t unit = unit_gate_ + unit_up_ + unit_down_;
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned pack_threads = std::clamp(hw >= 8 ? hw / 4 : 2u, 1u, 4u);
        DirectMappedReader direct_reader;
        std::vector<DirectMappedReader::ThreadScratch> scratches(pack_threads);
        std::atomic<uint64_t> direct_io_planes{0};
        std::atomic<uint64_t> fallback_planes{0};
        bool low_prio_active = false;
        auto set_worker_low_priority = [&](bool low) {
            if (low == low_prio_active) return;
            low_prio_active = low;
#ifdef _WIN32
            (void)SetThreadPriority(GetCurrentThread(),
                                    low ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
#endif
        };

        // Track continuous foreground busy duration so short bursts / cold prefill get
        // 100% uncontended WDDM + NVMe, while long continuous Agent sessions still make
        // steady low-priority trickle progress instead of starving warmup indefinitely.
        constexpr auto kYieldGrace = std::chrono::milliseconds(1500);
        constexpr auto kTrickleCooldown = std::chrono::milliseconds(120);
        auto busy_since = std::chrono::steady_clock::time_point{};
        bool was_busy = false;

        auto acquire_pack_mode = [&]() -> int {
            // Returns 0 if stopped, 1 for low-priority foreground trickle, 2 for full idle burst.
            while (!stop.stop_requested()) {
                if (foreground_busy_.load(std::memory_order_acquire) <= 0) {
                    was_busy = false;
                    set_worker_low_priority(false);
                    return 2;
                }
                const auto now = std::chrono::steady_clock::now();
                if (!was_busy) {
                    was_busy = true;
                    busy_since = now;
                }
                if (now - busy_since >= kYieldGrace) {
                    set_worker_low_priority(true);
                    return 1;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            return 0;
        };

        size_t cursor = 0;
        while (cursor < cands.size() && !stop.stop_requested()) {
            const int mode = acquire_pack_mode();
            if (mode == 0) break;
            if (heat_dirty_.exchange(false, std::memory_order_acq_rel)) {
                std::vector<double> heat_snap;
                {
                    std::lock_guard lock(heat_mu_);
                    heat_snap.swap(pending_heat_);
                }
                if (!heat_snap.empty()) {
                    for (size_t idx = cursor; idx < cands.size(); ++idx) {
                        auto& c = cands[idx];
                        const size_t gid = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) +
                                           static_cast<size_t>(c.e);
                        if (gid < heat_snap.size() && heat_snap[gid] > c.heat) {
                            c.heat = heat_snap[gid];
                        }
                    }
                    std::sort(cands.begin() + static_cast<std::ptrdiff_t>(cursor), cands.end(),
                              [](const PinL2Candidate& a, const PinL2Candidate& b) {
                                  if (a.tier != b.tier) return a.tier < b.tier;
                                  if (a.heat != b.heat) return a.heat > b.heat;
                                  if (a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
                                  if (a.pl != b.pl) return a.pl < b.pl;
                                  return a.e < b.e;
                              });
                }
            }
            const bool trickle = (mode == 1);

            const int slab_limit = trickle ? kTrickleSlabSlots : kSlabSlots;
            const int cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(slab_limit), cands.size() - cursor));
            const size_t slab_bytes = static_cast<size_t>(cap) * unit;
            size_t avail = query_host_available_memory_bytes();
            if (avail > 0 && (avail <= floor_bytes_ || avail - floor_bytes_ < slab_bytes)) {
                if (trickle) {
                    // Never force a working-set trim while foreground inference is active;
                    // wait briefly for idle headroom or request completion.
                    std::this_thread::sleep_for(kTrickleCooldown);
                    continue;
                }
                // Reclaim clean read-only mmap pages first so file cache does not
                // masquerade as private desktop RAM pressure.
                (void)elastic_host::reclaim_if_pressured(/*force=*/true);
                avail = query_host_available_memory_bytes();
                if (avail > 0 && (avail <= floor_bytes_ || avail - floor_bytes_ < slab_bytes)) {
                    // Genuine desktop RAM headroom limit: pause growth cleanly.
                    break;
                }
            }

            Slab slab;
            slab.slot_begin = static_cast<int>(cursor);
            slab.count = cap;
            slab.gate_host = alloc_pinned(static_cast<size_t>(cap) * unit_gate_);
            if (unit_gate_ > 0 && !slab.gate_host) break;
            if (unit_up_ > 0) {
                slab.up_host = alloc_pinned(static_cast<size_t>(cap) * unit_up_);
                if (!slab.up_host) break;
            }
            slab.down_host = alloc_pinned(static_cast<size_t>(cap) * unit_down_);
            if (unit_down_ > 0 && !slab.down_host) break;

            std::atomic<int> next_i{0};
            std::atomic<bool> aborted{false};
            auto pack_worker = [&](unsigned tid, bool yield_on_fg) {
                auto fg_mid_since = std::chrono::steady_clock::time_point{};
                bool fg_mid_seen = false;
                bool mid_trickle = false;
                while (!aborted.load(std::memory_order_relaxed)) {
                    if (stop.stop_requested()) {
                        aborted.store(true, std::memory_order_relaxed);
                        break;
                    }
                    // In idle burst mode, if a new foreground request arrives mid-slab,
                    // yield for the grace window; if the request continues past grace,
                    // drop helper threads (tid > 0) and let tid 0 finish gently at
                    // low priority so mid-slab work can never starve indefinitely.
                    if (yield_on_fg && foreground_busy_.load(std::memory_order_acquire) > 0) {
                        const auto now = std::chrono::steady_clock::now();
                        if (!fg_mid_seen) {
                            fg_mid_seen = true;
                            fg_mid_since = now;
                        }
                        if (now - fg_mid_since < kYieldGrace) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            continue;
                        }
                        if (tid > 0) break;
                        if (!mid_trickle) {
                            mid_trickle = true;
                            set_worker_low_priority(true);
                        }
                    } else {
                        fg_mid_seen = false;
                    }
                    const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (i >= cap) break;
                    const auto& c = cands[cursor + static_cast<size_t>(i)];
                    if (c.pl < 0 || static_cast<size_t>(c.pl) >= stores.size() || !stores[static_cast<size_t>(c.pl)])
                        continue;
                    const auto& store = *stores[static_cast<size_t>(c.pl)];
                    auto& scratch = scratches[tid];
                    auto pack_plane = [&](size_t plane, uint8_t* dst, size_t unit_bytes) {
                        if (unit_bytes == 0) return;
                        if (direct_reader.pack_expert_plane_or_fallback(store, plane, c.e, dst, unit_bytes, scratch)) {
                            direct_io_planes.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            fallback_planes.fetch_add(1, std::memory_order_relaxed);
                        }
                    };
                    if (unit_gate_ > 0)
                        pack_plane(0, slab.gate_host.get() + static_cast<size_t>(i) * unit_gate_, unit_gate_);
                    if (unit_up_ > 0)
                        pack_plane(1, slab.up_host.get() + static_cast<size_t>(i) * unit_up_, unit_up_);
                    if (unit_down_ > 0)
                        pack_plane(2, slab.down_host.get() + static_cast<size_t>(i) * unit_down_, unit_down_);
                    if (mid_trickle) std::this_thread::sleep_for(std::chrono::milliseconds(8));
                }
            };
            const unsigned n_threads = trickle ? 1u : std::min<unsigned>(pack_threads, static_cast<unsigned>(cap));
            if (n_threads <= 1) {
                pack_worker(0u, /*yield_on_fg=*/!trickle);
            } else {
                std::vector<std::thread> readers;
                readers.reserve(n_threads - 1);
                for (unsigned t = 1; t < n_threads; ++t) readers.emplace_back(pack_worker, t, /*yield_on_fg=*/true);
                pack_worker(0u, /*yield_on_fg=*/true);
                for (auto& th : readers) th.join();
            }
            if (aborted.load(std::memory_order_relaxed)) break;

            // Publish slot pointers BEFORE setting atomic map_ entries with release semantics.
            {
                std::lock_guard lock(mu_);
                for (int i = 0; i < cap; ++i) {
                    const size_t s = cursor + static_cast<size_t>(i);
                    const auto& c = cands[s];
                    if (unit_gate_ > 0) gate_ptrs_[s] = slab.gate_host.get() + static_cast<size_t>(i) * unit_gate_;
                    if (unit_up_ > 0) up_ptrs_[s] = slab.up_host.get() + static_cast<size_t>(i) * unit_up_;
                    if (unit_down_ > 0) down_ptrs_[s] = slab.down_host.get() + static_cast<size_t>(i) * unit_down_;
                    const size_t idx = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) + static_cast<size_t>(c.e);
                    slot_to_gid_[s] = static_cast<int32_t>(idx);
                    map_[idx].store(static_cast<int32_t>(s), std::memory_order_release);
                }
                slabs_.push_back(std::move(slab));
            }
            ready_slots_.fetch_add(cap, std::memory_order_release);
            cursor += static_cast<size_t>(cap);

            if (trickle) {
                // Duty-cycle between micro-slabs during continuous foreground decode;
                // wake early if foreground goes idle so burst mode resumes immediately.
                const auto wake_at = std::chrono::steady_clock::now() + kTrickleCooldown;
                while (!stop.stop_requested() &&
                       foreground_busy_.load(std::memory_order_acquire) > 0 &&
                       std::chrono::steady_clock::now() < wake_at) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
            } else if ((cursor / kSlabSlots) % 8 == 0 &&
                       foreground_busy_.load(std::memory_order_acquire) <= 0) {
                // Periodically trim clean mmap source pages read during idle packing so
                // they do not double-count against our newly pinned slabs.
                (void)elastic_host::reclaim_if_pressured(/*force=*/false);
            }
        }
        set_worker_low_priority(false);
        if (foreground_busy_.load(std::memory_order_acquire) <= 0) {
            (void)elastic_host::reclaim_if_pressured(/*force=*/false);
        }
        if (prev >= 0 && prev != device_id_) (void)cudaSetDevice(prev);
        packing_.store(false, std::memory_order_release);

        if (!stop.stop_requested() && cursor > 0) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::clog << "MoE elastic pinned L2 ready: slots=" << cursor << "/" << cands.size()
                      << " pinned_mib=" << ((cursor * unit) >> 20)
                      << " bg_pack_ms=" << ms
                      << " direct_io_planes=" << direct_io_planes.load(std::memory_order_relaxed)
                      << " fallback_planes=" << fallback_planes.load(std::memory_order_relaxed) << '\n';
        }
    }

    int device_id_ = -1;
    int num_layers_ = 0;
    int E_ = 0;
    size_t unit_gate_ = 0;
    size_t unit_up_ = 0;
    size_t unit_down_ = 0;
    size_t floor_bytes_ = 0;
    int target_slots_ = 0;

    std::atomic<bool> active_{false};
    std::atomic<bool> packing_{false};
    std::atomic<int> foreground_busy_{0};
    std::atomic<int> ready_slots_{0};
    std::unique_ptr<std::atomic<int32_t>[]> map_;
    size_t map_size_ = 0;

    mutable std::mutex mu_;
    mutable std::mutex heat_mu_;
    std::vector<double> pending_heat_;
    std::atomic<bool> heat_dirty_{false};
    std::vector<Slab> slabs_;
    std::vector<const uint8_t*> gate_ptrs_;
    std::vector<const uint8_t*> up_ptrs_;
    std::vector<const uint8_t*> down_ptrs_;
    std::vector<int32_t> slot_to_gid_;
    std::jthread worker_;
};

#endif  // FUSIONRT_ENABLE_CUDA

}  // namespace fusionrt
