#pragma once

#include "fusionrt/elastic_host_memory.h"
#include "mapped_reads.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fusionrt::io_detail {

inline std::shared_ptr<const uint8_t> map_readonly_file(const std::filesystem::path& path, size_t& size) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open file");
    const std::unique_ptr<void, decltype(&CloseHandle)> source(file, &CloseHandle);
    LARGE_INTEGER length{};
    HANDLE mapping = nullptr;
    if (GetFileSizeEx(file, &length) && length.QuadPart > 0 &&
        static_cast<uint64_t>(length.QuadPart) <= std::numeric_limits<size_t>::max()) {
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    }
    if (!mapping) throw std::runtime_error("Cannot create file mapping");
    const auto* data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(mapping);
    if (!data) throw std::runtime_error("Cannot map file");
    size = static_cast<size_t>(length.QuadPart);
    std::shared_ptr<const uint8_t> view(data, [](const uint8_t* ptr) { UnmapViewOfFile(ptr); });
    elastic_host::register_readonly_mapping(view, size);
    if (MappedReads::current) MappedReads::current->attach(file, view, size);
    return view;
#else
    const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) throw std::runtime_error("Cannot open file");
    struct stat statbuf{};
    void* data = MAP_FAILED;
    if (fstat(file, &statbuf) == 0 && statbuf.st_size > 0 &&
        static_cast<uint64_t>(statbuf.st_size) <= std::numeric_limits<size_t>::max()) {
        data = mmap(nullptr, static_cast<size_t>(statbuf.st_size), PROT_READ, MAP_PRIVATE, file, 0);
    }
    close(file);
    if (data == MAP_FAILED) throw std::runtime_error("Cannot map file");
    size = static_cast<size_t>(statbuf.st_size);
    std::shared_ptr<const uint8_t> view(static_cast<const uint8_t*>(data), [size](const uint8_t* ptr) {
        munmap(const_cast<uint8_t*>(ptr), size);
    });
    elastic_host::register_readonly_mapping(view, size);
    return view;
#endif
}

}  // namespace fusionrt::io_detail
