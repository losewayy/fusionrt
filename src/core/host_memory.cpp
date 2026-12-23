#include "fusionrt/cost_hardware.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cstdlib>
#include <fstream>
#include <string>
#endif

namespace fusionrt {

namespace {

size_t host_memory_bytes(bool available) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return 0;
    return available ? static_cast<size_t>(status.ullAvailPhys) : static_cast<size_t>(status.ullTotalPhys);
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    const std::string key = available ? "MemAvailable:" : "MemTotal:";
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.compare(0, key.size(), key) != 0) continue;
        return static_cast<size_t>(std::strtoull(line.c_str() + key.size(), nullptr, 10)) * 1024;
    }
    return 0;
#else
    (void)available;
    return 0;
#endif
}

}  // namespace

size_t query_host_available_memory_bytes() { return host_memory_bytes(true); }
size_t query_host_total_memory_bytes() { return host_memory_bytes(false); }

}  // namespace fusionrt
