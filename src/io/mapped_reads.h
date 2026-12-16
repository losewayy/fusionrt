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

// File identities live only during a load. A borrowed tensor must still be
// backed by the same live mapping when a direct read is issued.
class MappedReads {
    using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
    struct Source {
        std::weak_ptr<const uint8_t> mapping;
        size_t size;
        Handle file;
    };
    static constexpr size_t piece = 1u << 20;
    static constexpr size_t pieces = 8;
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

    // Always return a pointer into the caller's slab or nullptr for fallback.
    const uint8_t* fill(std::span<const uint8_t> data, std::span<uint8_t> slab) {
        const auto address = reinterpret_cast<uintptr_t>(data.data());
        for (const auto& src : sources_) {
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
                failed_ = true;
                return nullptr;
            }
            return dst + prefix;
        }
        return nullptr;
    }
};

}  // namespace fusionrt::io_detail
#endif
