#pragma once

#ifdef _WIN32
#include "mapped_reads.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_M_X64)
#include <intrin.h>
#endif

namespace fusionrt::io_detail {

// Optional, local derivative of the immutable Safetensors files. Only rows
// that would have been quantized on the device participate. A different
// source, encoding, order or partial read resumes normal loading immediately.
// Never size a transfer or choose a device destination from data on disk.
class PackedWeights {
    static constexpr size_t sector = MappedReads::alignment;
    static constexpr size_t capacity = MappedReads::tile_bytes + 2 * sector;
    // Bump the format for any change to quantization semantics or layout.
    struct Record {
        uint64_t format = 0x46525450574B3031ull;
        MappedReads::Slice slice{};
        uint64_t rows{}, cols{}, type{}, bytes{}, crc{};
        bool operator==(const Record&) const = default;
    };
    static_assert(sizeof(Record) == 12 * sizeof(uint64_t));
    MappedReads& reads_;
    PackedWeights* previous_ = current;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    std::shared_ptr<uint8_t> buffer_;
    bool writing_ = false;
    uint64_t offset_ = 0;
    size_t size_ = 0;
    Record key_{};

    static uint64_t checksum(const uint8_t* data, size_t bytes) noexcept {
#if defined(_M_X64)
        uint64_t crc = ~0u;
        while (bytes >= 8) {
            uint64_t word;
            std::memcpy(&word, data, 8);
            crc = _mm_crc32_u64(crc, word);
            data += 8;
            bytes -= 8;
        }
        while (bytes--) crc = _mm_crc32_u8(static_cast<unsigned>(crc), *data++);
        return crc;
#else
        (void)data;
        (void)bytes;
        return 0; // This cache is disabled on other hosts.
#endif
    }

    bool discard_on_close(bool discard) const noexcept {
        FILE_DISPOSITION_INFO disposition{};
        disposition.DeleteFile = discard ? TRUE : FALSE;
        return SetFileInformationByHandle(file_, FileDispositionInfo, &disposition, sizeof(disposition)) != FALSE;
    }

    void close() noexcept {
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        file_ = INVALID_HANDLE_VALUE;
        size_ = 0;
        buffer_.reset();
        if (current == this) current = nullptr;
    }

public:
    inline static thread_local PackedWeights* current = nullptr;

    explicit PackedWeights(MappedReads& reads, const wchar_t* path = _wgetenv(L"FUSIONRT_CUDA_WEIGHT_CACHE"))
        : reads_(reads) {
        current = nullptr;
        if (!reads.available() || !path || !*path) return;
#if defined(_M_X64)
        int cpu[4]{};
        __cpuid(cpu, 1);
        if (!(cpu[2] & (1 << 20))) return; // SSE4.2 CRC32C
#else
        return;
#endif
        try {
            buffer_.reset(static_cast<uint8_t*>(VirtualAlloc(nullptr, capacity, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)),
                          [](uint8_t* p) { if (p) VirtualFree(p, 0, MEM_RELEASE); });
        } catch (const std::bad_alloc&) {
            return;
        }
        if (!buffer_) return;
        file_ = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, nullptr);
        if (file_ == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND) {
            // Exclusive creation avoids clobbering an unrelated file. A
            // partial build is removed even when the process is interrupted.
            file_ = CreateFileW(path, GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                                FILE_FLAG_NO_BUFFERING, nullptr);
            if (file_ != INVALID_HANDLE_VALUE) {
                writing_ = true;
                if (!discard_on_close(true)) close();
            }
        }
        if (file_ != INVALID_HANDLE_VALUE) current = this;
    }

    PackedWeights(const PackedWeights&) = delete;
    PackedWeights& operator=(const PackedWeights&) = delete;
    ~PackedWeights() { close(); current = previous_; }

    std::shared_ptr<uint8_t> find(std::span<const uint8_t> source, int64_t rows, int64_t cols,
                                  uint64_t type, size_t bytes) noexcept {
        if (file_ == INVALID_HANDLE_VALUE || !bytes || bytes > MappedReads::tile_bytes ||
            !reads_.identify(source, key_.slice)) {
            close();
            return {};
        }
        key_.rows = static_cast<uint64_t>(rows);
        key_.cols = static_cast<uint64_t>(cols);
        key_.type = type;
        key_.bytes = bytes;
        size_ = (sizeof(Record) + bytes + sector - 1) / sector * sector;
        if (writing_) return {};
        auto* slab = buffer_.get();
        if (reads_.read_aligned(file_, offset_, {slab, size_})) {
            Record got;
            std::memcpy(&got, slab, sizeof(got));
            auto* data = slab + sizeof(got);
            key_.crc = got.crc;
            if (got == key_ && got.crc == checksum(data, bytes)) {
                offset_ += size_;
                return {buffer_, data}; // upload_into stages these bytes before the next call
            }
        }
        std::fputs("CUDA weight cache mismatch; using source weights\n", stderr);
        close();
        return {};
    }

    uint8_t* capture() const noexcept {
        return writing_ && size_ ? buffer_.get() + sizeof(Record) : nullptr;
    }

    void append() noexcept {
        if (!capture()) return;
        auto* slab = buffer_.get();
        key_.crc = checksum(capture(), key_.bytes);
        std::memcpy(slab, &key_, sizeof(key_));
        const size_t used = sizeof(key_) + key_.bytes;
        std::memset(slab + used, 0, size_ - used);
        DWORD written = 0;
        if (!WriteFile(file_, slab, static_cast<DWORD>(size_), &written, nullptr) || written != size_) {
            std::fputs("CUDA weight cache write failed; using source weights\n", stderr);
            close();
            return;
        }
        offset_ += size_;
        size_ = 0;
    }

    void finish() noexcept {
        if (file_ == INVALID_HANDLE_VALUE) return;
        if (offset_ && (!writing_ || (!size_ && discard_on_close(false))))
            std::fprintf(stderr, "CUDA weight cache %s: %llu bytes\n", writing_ ? "created" : "reused",
                         static_cast<unsigned long long>(offset_));
        close();
    }
};

}  // namespace fusionrt::io_detail
#endif
