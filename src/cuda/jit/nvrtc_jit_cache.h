#pragma once

#include "artifact_store.h"

#include <cuda.h>
#include <map>
#include <mutex>
#include <string>
#include <string_view>

namespace fusionrt::cuda_jit {

struct Program {
    std::string_view signature;
    std::string_view source;
    std::string_view entry;
    std::string_view profile;
    bool native_only = false;
};

struct CacheStats {
    unsigned compiled = 0;
    unsigned disk_cubin = 0;
    unsigned disk_ptx = 0;
    unsigned failed = 0;
    double compile_ms = 0;
    double disk_cubin_ms = 0;
    double disk_ptx_ms = 0;
};

// All operations other than launching the returned function are startup-only.
class NvrtcJitCache {
public:
    NvrtcJitCache(CUcontext, int sm, std::filesystem::path = default_cache_dir());
    ~NvrtcJitCache();
    NvrtcJitCache(const NvrtcJitCache&) = delete;
    NvrtcJitCache& operator=(const NvrtcJitCache&) = delete;

    CUfunction prewarm(const Program&, CUstream);
    Digest key(const Program&) const;
    CacheStats stats() const;

private:
    struct Module {
        CUmodule module = nullptr;
        CUfunction function = nullptr;
    };
    struct Entry {
        std::mutex mutex;
        Module loaded;
    };
    CUcontext context_;
    int sm_;
    int driver_ = 0;
    int nvrtc_major_ = 0;
    int nvrtc_minor_ = 0;
    std::string driver_build_;
    std::filesystem::path root_;
    mutable std::mutex mutex_;
    std::map<Digest, Entry> entries_;
    CacheStats stats_;
};

} // namespace fusionrt::cuda_jit
