#pragma once

#include <cstddef>
#include <vector>

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda.h>
#endif

namespace fusionrt {

// CUDA driver VMM elastic KV cell pool. The full max-context range is reserved
// as virtual address space at startup while only an initial window of cells is
// physically backed; backing grows on demand in granularity-aligned chunks and
// is reclaimed when a conversation's context shrinks. On drivers or devices
// without virtual memory management the pool stays inert and reports
// vmm_supported() == false instead of crashing. No driver symbol is referenced
// outside FUSIONRT_ENABLE_CUDA builds.
class VmmElasticKv {
public:
    struct Config {
        size_t cell_bytes = 64 * 1024;  // one KV cell (e.g. one page)
        int max_cells = 131072;         // virtual capacity (e.g. 131072 / 262144)
        int initial_cells = 4096;       // physically backed at startup
        int fixed_cells = 0;            // optional non-shrinkable base backed as one single handle
        size_t chunk_bytes = 2u << 20;  // minimum physical allocation step for elastic tail
        int device = 0;
    };

    VmmElasticKv() = default;
    explicit VmmElasticKv(const Config& config);
    ~VmmElasticKv();
    VmmElasticKv(const VmmElasticKv&) = delete;
    VmmElasticKv& operator=(const VmmElasticKv&) = delete;

    // Reserves the virtual range and backs min(initial_cells, max_cells) cells.
    // Returns false with a readable status() on unsupported devices, invalid
    // geometry or reservation failure; the object remains safely inert.
    bool init(const Config& config);
    void release();
    static bool is_supported(int device = 0);
    static size_t allocation_granularity(int device);

    bool vmm_supported() const { return supported_; }
    bool initialized() const { return base_ptr_ != nullptr; }
    const char* status() const { return status_; }
    const Config& config() const { return config_; }

    // Device virtual address of cell 0 (nullptr when not initialized).
    void* base() const { return base_ptr_; }
    size_t reserved_bytes() const { return reserve_bytes_; }
    size_t backed_bytes() const { return backed_bytes_; }
    int backed_cells() const;
    // Predict physical commitment without changing mappings. Shrink can only
    // release complete trailing chunks, while growth is granularity-aligned.
    size_t backing_for_cells(int cells) const;
    int max_cells() const { return config_.max_cells; }
    size_t granularity_bytes() const { return granularity_; }
    size_t chunk_allocation_bytes() const { return chunk_bytes_; }
    size_t device_free_bytes() const;

    // Grows physical backing to cover `target_cells`, allocating in
    // granularity-aligned chunks and stopping cleanly before crossing
    // `keep_free_bytes` of free device memory. Returns true when the target is
    // covered; partial growth stays mapped and usable on false.
    bool ensure_cells(int target_cells, size_t keep_free_bytes = 0);
    // Unmaps physical chunks beyond `target_cells` from the tail. Only whole
    // chunks are released; returns true when the retained backing fits the ask.
    bool shrink_to_cells(int target_cells);

private:
    void teardown();

    Config config_{};
    bool supported_ = false;
    const char* status_ = "uninitialized";
    void* base_ptr_ = nullptr;
    size_t reserve_bytes_ = 0;
    size_t backed_bytes_ = 0;
    size_t granularity_ = 0;
    size_t chunk_bytes_ = 0;

#ifdef FUSIONRT_ENABLE_CUDA
    struct Chunk {
        size_t offset = 0;
        size_t bytes = 0;
    };

    CUdevice device_ = 0;
    CUcontext context_ = nullptr;
    bool owns_context_ = false;
    CUdeviceptr va_ = 0;
    CUmemAllocationProp prop_{};
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<Chunk> chunks_;
#endif
};

#ifndef FUSIONRT_ENABLE_CUDA
// CPU-only and Vulkan builds keep the type inert and linkable.
inline VmmElasticKv::VmmElasticKv(const Config& config) { config_ = config; }
inline VmmElasticKv::~VmmElasticKv() {}
inline bool VmmElasticKv::init(const Config& config) {
    config_ = config;
    supported_ = false;
    status_ = "CUDA backend disabled";
    return false;
}
inline void VmmElasticKv::release() {
    supported_ = false;
    status_ = "CUDA backend disabled";
}
inline bool VmmElasticKv::is_supported(int) { return false; }
inline size_t VmmElasticKv::allocation_granularity(int) { return 0; }
inline int VmmElasticKv::backed_cells() const { return 0; }
inline size_t VmmElasticKv::backing_for_cells(int) const { return 0; }
inline size_t VmmElasticKv::device_free_bytes() const { return 0; }
inline bool VmmElasticKv::ensure_cells(int, size_t) { return false; }
inline bool VmmElasticKv::shrink_to_cells(int) { return false; }
inline void VmmElasticKv::teardown() {}
#endif

}  // namespace fusionrt
