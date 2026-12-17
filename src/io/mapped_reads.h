#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace fusionrt::io_detail {

// Source handles live only during a load. A borrowed tensor must still be
// backed by the same live mapping when a direct read is issued.
class MappedReads {
    using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
    struct Source {
        std::weak_ptr<const uint8_t> mapping;
        size_t size;
        Handle file;
        bool failed = false;
    };
    // Keep the original staging size. Fewer, longer sequential requests
    // avoid paying the Windows I/O submission cost for every MiB.
    static constexpr size_t piece = 4u << 20;
    static constexpr size_t pieces = 2;
    std::vector<Source> sources_;
    std::array<HANDLE, pieces> events_{};
    MappedReads* previous_ = current;
    const uint8_t* requested_ = nullptr;
    bool failed_ = false;

    bool read(HANDLE file, uint64_t offset, uint8_t* dst, size_t bytes) noexcept {
        std::array<OVERLAPPED, pieces> ops{};
        size_t issued = 0;
        bool ok = true;
        const size_t rounded = (bytes + alignment - 1) / alignment * alignment;
        if (!bytes || rounded > piece * ops.size()) return false;
        for (size_t pos = 0; pos < rounded; pos += piece) {
            auto& event = events_[issued];
            if (!event) event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!event || !ResetEvent(event)) { ok = false; break; }
            auto& op = ops[issued];
            op.hEvent = event;
            op.Offset = static_cast<DWORD>(offset + pos);
            op.OffsetHigh = static_cast<DWORD>((offset + pos) >> 32);
            const DWORD size = static_cast<DWORD>(std::min(piece, rounded - pos));
            if (!ReadFile(file, dst + pos, size, nullptr, &op) && GetLastError() != ERROR_IO_PENDING) {
                ok = false;
                break;
            }
            ++issued;
        }
        // Also drain on partial submission. EOF inside the last rounded
        // sector is fine, provided all requested tensor bytes arrived.
        for (size_t i = 0; i < issued; ++i) {
            DWORD got = 0;
            if (!GetOverlappedResult(file, &ops[i], &got, TRUE) || got < std::min(piece, bytes - i * piece))
                ok = false;
        }
        return ok;
    }

public:
    // Unbuffered reads can require a physical sector boundary. Volumes
    // rejecting this alignment transparently fall back to the mapped view.
    static constexpr size_t alignment = 4096;
    static constexpr size_t tile_bytes = piece * pieces - 2 * alignment;
    inline static thread_local MappedReads* current = nullptr;

    MappedReads() { current = this; }
    MappedReads(const MappedReads&) = delete;
    MappedReads& operator=(const MappedReads&) = delete;
    ~MappedReads() {
        current = previous_;
        for (auto event : events_) if (event) CloseHandle(event);
    }

    void disable() { failed_ = true; }
    bool available() const { return !failed_ && !sources_.empty(); }

    // The same thread enters the staging ring from upload_into(). Restrict
    // direct reads to the exact extent requested by the dense uploader.
    class Request {
        MappedReads& reads_;
    public:
        Request(MappedReads& reads, const uint8_t* data) : reads_(reads) { reads_.requested_ = data; }
        Request(const Request&) = delete;
        Request& operator=(const Request&) = delete;
        ~Request() { reads_.requested_ = nullptr; }
    };
    static MappedReads* requested(const uint8_t* data) {
        return current && current->requested_ == data && current->available() ? current : nullptr;
    }

    void attach(HANDLE source, const std::shared_ptr<const uint8_t>& mapping, size_t size) {
        const auto file = ReOpenFile(source, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                     FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
        if (file != INVALID_HANDLE_VALUE)
            sources_.push_back({mapping, size, Handle(file, &CloseHandle)});
    }

    // File-backed dense projections can be reused only for the same slice
    // of the same immutable source. The open handle excludes concurrent writers.
    using Slice = std::array<uint64_t, 6>;
    bool identify(std::span<const uint8_t> view, Slice& id) const noexcept {
        const auto address = reinterpret_cast<uintptr_t>(view.data());
        for (const auto& source : sources_) {
            const auto mapping = source.mapping.lock();
            if (!mapping) continue;
            const auto base = reinterpret_cast<uintptr_t>(mapping.get());
            if (address < base || address - base >= source.size ||
                view.size() > source.size - (address - base)) continue;
            FILE_BASIC_INFO times{};
            BY_HANDLE_FILE_INFORMATION file{};
            if (!GetFileInformationByHandle(source.file.get(), &file) ||
                !GetFileInformationByHandleEx(source.file.get(), FileBasicInfo, &times, sizeof(times))) return false;
            id = {file.dwVolumeSerialNumber, (uint64_t(file.nFileIndexHigh) << 32) | file.nFileIndexLow,
                  source.size, uint64_t(times.ChangeTime.QuadPart), uint64_t(times.LastWriteTime.QuadPart),
                  address - base};
            return id[1] && id[3];
        }
        return false;
    }

    bool read_aligned(HANDLE file, uint64_t offset, std::span<uint8_t> block) noexcept {
        if (offset % alignment || block.size() % alignment ||
            reinterpret_cast<uintptr_t>(block.data()) % alignment) return false;
        return read(file, offset, block.data(), block.size());
    }

    // Always return a pointer into the caller's slab or nullptr for fallback.
    const uint8_t* fill(std::span<const uint8_t> data, std::span<uint8_t> slab) {
        const auto address = reinterpret_cast<uintptr_t>(data.data());
        for (auto& src : sources_) {
            if (src.failed) continue;
            const auto owner = src.mapping.lock();
            if (!owner) continue;
            const auto base = reinterpret_cast<uintptr_t>(owner.get());
            if (address < base || address - base >= src.size ||
                data.size() > src.size - (address - base)) continue;
            const size_t offset = address - base;
            const size_t prefix = offset % alignment;
            const auto skip = (alignment - reinterpret_cast<uintptr_t>(slab.data()) % alignment) % alignment;
            if (slab.size() < skip + alignment ||
                data.size() > (slab.size() - skip) / alignment * alignment - prefix) return nullptr;
            auto* dst = slab.data() + skip;
            if (!read(src.file.get(), offset - prefix, dst, prefix + data.size())) {
                src.failed = true;
                return nullptr;
            }
            return dst + prefix;
        }
        return nullptr;
    }
};

}  // namespace fusionrt::io_detail
#endif
