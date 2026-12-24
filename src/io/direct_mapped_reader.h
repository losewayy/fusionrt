#pragma once

#include "fusionrt/packed_weight_source.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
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
        HANDLE event2 = nullptr;
        ThreadScratch() = default;
        ~ThreadScratch() {
            if (event) CloseHandle(event);
            if (event2) CloseHandle(event2);
        }
        ThreadScratch(const ThreadScratch&) = delete;
        ThreadScratch& operator=(const ThreadScratch&) = delete;
        ThreadScratch(ThreadScratch&& other) noexcept
            : values_buf(std::move(other.values_buf)),
              scales_buf(std::move(other.scales_buf)),
              event(std::exchange(other.event, nullptr)),
              event2(std::exchange(other.event2, nullptr)) {}
        ThreadScratch& operator=(ThreadScratch&& other) noexcept {
            if (this != &other) {
                if (event) CloseHandle(event);
                if (event2) CloseHandle(event2);
                values_buf = std::move(other.values_buf);
                scales_buf = std::move(other.scales_buf);
                event = std::exchange(other.event, nullptr);
                event2 = std::exchange(other.event2, nullptr);
            }
            return *this;
        }
#endif
    };

    DirectMappedReader() = default;
    DirectMappedReader(const DirectMappedReader&) = delete;
    DirectMappedReader& operator=(const DirectMappedReader&) = delete;

    static constexpr size_t kMaxChunk = size_t{4} << 20;

    const uint8_t* read_view(std::span<const uint8_t> view,
                             AlignedBounceBuffer& buf,
                             ThreadScratch& scratch) {
        std::shared_ptr<FileEntry> entry;
        uint64_t file_offset = 0;
        if (!resolve_span(view, entry, file_offset)) return nullptr;

#ifdef _WIN32
        const size_t sector = entry->sector_size;
        if (sector == 0 || (sector & (sector - 1)) != 0) return nullptr;
        const uint64_t aligned_offset = file_offset & ~static_cast<uint64_t>(sector - 1);
        const size_t prefix = static_cast<size_t>(file_offset - aligned_offset);
        if (view.size() > std::numeric_limits<size_t>::max() - prefix - sector) return nullptr;
        const size_t total_needed = prefix + view.size();
        const size_t aligned_len = (total_needed + sector - 1) & ~(sector - 1);
        uint8_t* dst = buf.ensure(aligned_len, sector);
        if (!dst) return nullptr;
        if (!scratch.event) scratch.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!scratch.event) return nullptr;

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

    // Reads two file-backed spans in parallel using overlapped I/O on Windows
    // when both sector-aligned reads fit within kMaxChunk. Falls back cleanly
    // to sequential read_view() for oversized spans or on non-Windows targets.
    bool read_two_views(std::span<const uint8_t> view_a,
                        AlignedBounceBuffer& buf_a,
                        std::span<const uint8_t> view_b,
                        AlignedBounceBuffer& buf_b,
                        ThreadScratch& scratch,
                        const uint8_t*& out_a,
                        const uint8_t*& out_b) {
        out_a = nullptr;
        out_b = nullptr;
#ifdef _WIN32
        std::shared_ptr<FileEntry> entry_a;
        std::shared_ptr<FileEntry> entry_b;
        uint64_t off_a = 0;
        uint64_t off_b = 0;
        if (!resolve_span(view_a, entry_a, off_a) ||
            !resolve_span(view_b, entry_b, off_b)) {
            return false;
        }

        struct PendingSpan {
            std::shared_ptr<FileEntry> entry;
            uint64_t aligned_offset = 0;
            size_t prefix = 0;
            size_t total_needed = 0;
            size_t aligned_len = 0;
            uint8_t* dst = nullptr;
            OVERLAPPED ov{};
            bool pending = false;
        };
        auto prepare = [](std::shared_ptr<FileEntry> entry,
                          uint64_t file_offset,
                          size_t view_size,
                          PendingSpan& s) -> bool {
            const size_t sector = entry->sector_size;
            if (sector == 0 || (sector & (sector - 1)) != 0) return false;
            const uint64_t aligned_offset = file_offset & ~static_cast<uint64_t>(sector - 1);
            const size_t prefix = static_cast<size_t>(file_offset - aligned_offset);
            if (view_size > std::numeric_limits<size_t>::max() - prefix - sector) return false;
            s.entry = std::move(entry);
            s.aligned_offset = aligned_offset;
            s.prefix = prefix;
            s.total_needed = prefix + view_size;
            s.aligned_len = (s.total_needed + sector - 1) & ~(sector - 1);
            return true;
        };

        PendingSpan a;
        PendingSpan b;
        if (!prepare(std::move(entry_a), off_a, view_a.size(), a) ||
            !prepare(std::move(entry_b), off_b, view_b.size(), b)) {
            return false;
        }

        if (a.aligned_len > kMaxChunk || b.aligned_len > kMaxChunk) {
            out_a = read_view(view_a, buf_a, scratch);
            if (!out_a) return false;
            out_b = read_view(view_b, buf_b, scratch);
            if (!out_b) {
                out_a = nullptr;
                return false;
            }
            return true;
        }

        a.dst = buf_a.ensure(a.aligned_len, a.entry->sector_size);
        b.dst = buf_b.ensure(b.aligned_len, b.entry->sector_size);
        if (!a.dst || !b.dst) return false;
        if (!scratch.event) scratch.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!scratch.event2) scratch.event2 = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!scratch.event || !scratch.event2) return false;

        auto issue = [](PendingSpan& s, HANDLE ev) -> bool {
            if (!ResetEvent(ev)) return false;
            s.ov = OVERLAPPED{};
            s.ov.hEvent = ev;
            s.ov.Offset = static_cast<DWORD>(s.aligned_offset & 0xffffffffull);
            s.ov.OffsetHigh = static_cast<DWORD>(s.aligned_offset >> 32);
            const BOOL res = ReadFile(s.entry->file, s.dst, static_cast<DWORD>(s.aligned_len), nullptr, &s.ov);
            if (res || GetLastError() == ERROR_IO_PENDING) {
                s.pending = true;
                return true;
            }
            s.entry->failed.store(true, std::memory_order_relaxed);
            return false;
        };
        auto wait_one = [](PendingSpan& s) -> bool {
            if (!s.pending) return false;
            DWORD got = 0;
            const BOOL done = GetOverlappedResult(s.entry->file, &s.ov, &got, TRUE);
            s.pending = false;
            if (!done || got < s.total_needed) {
                s.entry->failed.store(true, std::memory_order_relaxed);
                return false;
            }
            return true;
        };
        auto cancel_and_wait = [](PendingSpan& s) noexcept {
            if (!s.pending) return;
            (void)CancelIoEx(s.entry->file, &s.ov);
            DWORD got = 0;
            (void)GetOverlappedResult(s.entry->file, &s.ov, &got, TRUE);
            s.pending = false;
        };

        if (!issue(a, scratch.event)) return false;
        if (!issue(b, scratch.event2)) {
            cancel_and_wait(a);
            return false;
        }
        if (!wait_one(a)) {
            cancel_and_wait(b);
            return false;
        }
        if (!wait_one(b)) return false;

        out_a = a.dst + a.prefix;
        out_b = b.dst + b.prefix;
        return true;
#else
        out_a = read_view(view_a, buf_a, scratch);
        if (!out_a) return false;
        out_b = read_view(view_b, buf_b, scratch);
        if (!out_b) {
            out_a = nullptr;
            return false;
        }
        return true;
#endif
    }

    // Packs a byte slice [offset, offset + length) of a file-backed
    // PackedWeightSource into `dst` via direct I/O. Returns false without
    // modifying `dst` if the source is not file-backed or direct I/O cannot
    // service the span (callers fall back to `src.pack(dst, offset, length)`).
    bool pack_source(const PackedWeightSource& src,
                     uint8_t* dst,
                     size_t offset,
                     size_t length,
                     ThreadScratch& scratch,
                     uint64_t* read_ns = nullptr,
                     uint64_t* encode_ns = nullptr) {
        if (!dst || length == 0 || !src.file_backed || !src.values ||
            offset > src.bytes || length > src.bytes - offset) {
            return false;
        }
        auto add_ns = [](uint64_t* acc, std::chrono::steady_clock::time_point t0) {
            const auto dt = std::chrono::steady_clock::now() - t0;
            if (dt.count() > 0) {
                *acc += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count());
            }
        };
        if (src.planar_concat) {
            if (offset != 0 || length != src.bytes || src.values_bytes == 0 ||
                src.values_bytes > src.bytes || src.scales_bytes > src.bytes - src.values_bytes) {
                return false;
            }
            const uint8_t* vals = nullptr;
            const uint8_t* scales = nullptr;
            if (src.scales && src.scales_bytes > 0) {
                const auto t_read = read_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const bool ok = read_two_views({src.values, src.values_bytes}, scratch.values_buf,
                                               {src.scales, src.scales_bytes}, scratch.scales_buf,
                                               scratch, vals, scales);
                if (read_ns) add_ns(read_ns, t_read);
                if (!ok) return false;
            } else {
                const auto t_read = read_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                vals = read_view({src.values, src.values_bytes}, scratch.values_buf, scratch);
                if (read_ns) add_ns(read_ns, t_read);
                if (!vals) return false;
            }
            const auto t_enc = encode_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            src.pack_from(vals, scales, dst, 0, src.bytes);
            if (encode_ns) add_ns(encode_ns, t_enc);
            return true;
        }
        if (src.encode) {
            if (src.block_bytes == 0 || (src.bytes % src.block_bytes) != 0 ||
                (offset % src.block_bytes) != 0 || (length % src.block_bytes) != 0) {
                return false;
            }
            const size_t total_blocks = src.bytes / src.block_bytes;
            if (total_blocks == 0 || src.values_bytes == 0 || (src.values_bytes % total_blocks) != 0) {
                return false;
            }
            const size_t first_block = offset / src.block_bytes;
            const size_t blocks = length / src.block_bytes;
            const size_t val_stride = src.values_bytes / total_blocks;
            const std::span<const uint8_t> val_view{src.values + first_block * val_stride, blocks * val_stride};
            const uint8_t* vals = nullptr;
            const uint8_t* scales = nullptr;
            if (src.scales && src.scales_bytes > 0) {
                if ((src.scales_bytes % total_blocks) != 0) return false;
                const size_t scale_stride = src.scales_bytes / total_blocks;
                const std::span<const uint8_t> scale_view{src.scales + first_block * scale_stride, blocks * scale_stride};
                const auto t_read = read_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const bool ok = read_two_views(val_view, scratch.values_buf,
                                               scale_view, scratch.scales_buf,
                                               scratch, vals, scales);
                if (read_ns) add_ns(read_ns, t_read);
                if (!ok) return false;
            } else {
                const auto t_read = read_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                vals = read_view(val_view, scratch.values_buf, scratch);
                if (read_ns) add_ns(read_ns, t_read);
                if (!vals) return false;
            }
            const auto t_enc = encode_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            src.encode(vals, scales, src.global, dst, 0, blocks, src.block_bytes);
            if (encode_ns) add_ns(encode_ns, t_enc);
            return true;
        }
        const auto t_read = read_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint8_t* vals = read_view({src.values + offset, length}, scratch.values_buf, scratch);
        if (read_ns) add_ns(read_ns, t_read);
        if (!vals) return false;
        const auto t_enc = encode_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::memcpy(dst, vals, length);
        if (encode_ns) add_ns(encode_ns, t_enc);
        return true;
    }

    bool pack_source_or_fallback(const PackedWeightSource& src,
                                 uint8_t* dst,
                                 size_t offset,
                                 size_t length,
                                 ThreadScratch& scratch,
                                 bool reuse_resident = false,
                                 uint64_t* read_ns = nullptr,
                                 uint64_t* encode_ns = nullptr) {
        auto add_ns = [](uint64_t* acc, std::chrono::steady_clock::time_point t0) {
            const auto dt = std::chrono::steady_clock::now() - t0;
            if (dt.count() > 0) {
                *acc += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count());
            }
        };
        // A shared sweep may have just read both planes. Require the complete
        // backing to be hot; sliced encoded transfers keep the direct path.
        const auto resident = [&] {
            if (!src.encode && !src.planar_concat)
                return resident_pages({src.values + offset, length}, scratch.values_buf);
            return !offset && length == src.bytes && src.values_bytes &&
                (!src.scales || (src.scales_bytes &&
                    resident_pages({src.scales, src.scales_bytes}, scratch.scales_buf))) &&
                resident_pages({src.values, src.values_bytes}, scratch.values_buf);
        };
        if (reuse_resident && src.file_backed && src.values &&
            offset <= src.bytes && length <= src.bytes - offset && resident()) {
            const auto t_enc = encode_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            src.pack(dst, offset, length);
            if (encode_ns) add_ns(encode_ns, t_enc);
            return false;
        }
        if (pack_source(src, dst, offset, length, scratch, read_ns, encode_ns)) return true;
        const auto t_enc = encode_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        src.pack(dst, offset, length);
        if (encode_ns) add_ns(encode_ns, t_enc);
        return false;
    }

    template <typename Store>
    bool pack_expert_plane(const Store& store,
                           size_t plane,
                           int expert_id,
                           uint8_t* dst,
                           size_t expected_bytes,
                           ThreadScratch& scratch) {
        const auto src = store.expert(plane, expert_id);
        if (src.size() != expected_bytes) return false;
        return pack_source(src, dst, 0, expected_bytes, scratch);
    }

    template <typename Store>
    bool pack_expert_plane_or_fallback(const Store& store,
                                       size_t plane,
                                       int expert_id,
                                       uint8_t* dst,
                                       size_t expected_bytes,
                                       ThreadScratch& scratch) {
        const auto src = store.expert(plane, expert_id);
        if (src.size() == expected_bytes && pack_source(src, dst, 0, expected_bytes, scratch)) {
            return true;
        }
        src.pack(dst, 0, expected_bytes);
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
    // A working-set snapshot is a hint only. Eviction after the query can
    // still fault, but the mapping remains valid for the lifetime of the copy.
    static bool resident_pages(std::span<const uint8_t> src, AlignedBounceBuffer& buffer) noexcept {
#ifdef _WIN32
        if (src.empty()) return false;
        static const size_t page = [] {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            return static_cast<size_t>(info.dwPageSize);
        }();
        using Page = PSAPI_WORKING_SET_EX_INFORMATION;
        const auto first = reinterpret_cast<uintptr_t>(src.data()) / page;
        const auto last = reinterpret_cast<uintptr_t>(&src.back()) / page;
        const size_t count = last - first + 1;
        if (count > std::numeric_limits<DWORD>::max() / sizeof(Page)) return false;
        const auto bytes = static_cast<DWORD>(count * sizeof(Page));
        auto* pages = reinterpret_cast<Page*>(buffer.ensure(bytes, alignof(Page)));
        if (!pages) return false;
        for (size_t i = 0; i < count; ++i)
            pages[i].VirtualAddress = reinterpret_cast<void*>((first + i) * page);
        if (!K32QueryWorkingSetEx(GetCurrentProcess(), pages, bytes)) return false;
        return std::all_of(pages, pages + count, [](const Page& p) { return p.VirtualAttributes.Valid != 0; });
#else
        (void)src;
        (void)buffer;
        return false;
#endif
    }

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

    bool resolve_span(std::span<const uint8_t> view,
                      std::shared_ptr<FileEntry>& entry,
                      uint64_t& file_offset) {
        if (view.empty()) return false;
        entry = resolve_entry(view.data(), view.size());
        if (!entry || entry->failed.load(std::memory_order_relaxed)) return false;

        const auto addr = reinterpret_cast<uintptr_t>(view.data());
        const uint64_t rel = static_cast<uint64_t>(addr - entry->base);
        if (rel > entry->span_size || view.size() > entry->span_size - rel) return false;
        file_offset = entry->map_offset + rel;
        if (file_offset > entry->file_size || view.size() > entry->file_size - file_offset) return false;
        return true;
    }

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
            const auto sp4 = line.find(' ', pos);
            if (sp4 == std::string::npos) break;
            pos = sp4 + 1;
            const auto sp5 = line.find(' ', pos);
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

}  // namespace fusionrt
