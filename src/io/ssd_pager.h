#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fusionrt { struct MappedQuantizedMatrix; }

namespace fusionrt::io {

// Serves fixed-size rows from a backing file with a bounded exact-LRU RAM
// cache and an asynchronous prefetch pool. Read paths never share a file
// pointer, so worker threads are independent.
struct SsdPagerConfig {
    struct FileSegment {
        std::string path;
        uint64_t data_offset = 0;
        uint64_t row_start = 0;
        uint64_t row_count = 0;
        // Optional immutable view starting at row_start, not the file origin.
        std::shared_ptr<const uint8_t> mapped_rows{};
        size_t mapped_size = 0;
        // Split values and scales are interleaved only for rows entering the LRU.
        std::shared_ptr<const MappedQuantizedMatrix> packed_rows{};
    };

    std::string path;
    uint64_t data_offset = 0;                        // byte offset of row 0 in file
    uint64_t row_count = 0;
    size_t row_bytes = 0;                            // bytes per row
    size_t ram_budget_bytes = 256ull * 1024 * 1024;  // default 256 MiB
    int io_threads = 4;                              // clamped to [1, 16]
    std::vector<FileSegment> segments;               // optional multi-file row segments
};

struct SsdPagerStats {
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read_from_disk = 0;
    size_t cached_rows = 0;
    size_t cached_bytes = 0;
    size_t ram_budget_bytes = 0;
};

class SsdPager {
public:
    SsdPager();
    explicit SsdPager(const SsdPagerConfig& config);
    ~SsdPager();

    SsdPager(const SsdPager&) = delete;
    SsdPager& operator=(const SsdPager&) = delete;
    SsdPager(SsdPager&&) = delete;
    SsdPager& operator=(SsdPager&&) = delete;

    // Throws std::invalid_argument for an unusable config and
    // std::runtime_error when the backing file cannot be opened.
    void open(const SsdPagerConfig& config);
    bool is_open() const { return open_; }
    const SsdPagerConfig& config() const { return config_; }
    size_t row_bytes() const { return config_.row_bytes; }

    // Enqueues every uncached, not-yet-in-flight row on the worker pool.
    // Throws std::out_of_range for row IDs past row_count.
    void prefetch_rows(std::span<const uint64_t> row_ids);

    // Fills dst + i * row_bytes with row row_ids[i]. Hits are copied straight
    // from the LRU cache, already-completed prefetches are awaited, and the
    // remaining misses are read in parallel. Throws std::out_of_range for bad
    // row IDs and std::runtime_error on I/O failure.
    void fetch_rows(std::span<const uint64_t> row_ids, uint8_t* dst);

    SsdPagerStats stats() const;

    // Stops and joins workers, then closes the file handle. Safe to call
    // twice and from the destructor; temp files can be deleted afterwards.
    void close();

private:
    struct InFlightRow {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        std::string error;
        std::vector<uint8_t> bytes;
    };

    struct CacheEntry {
        std::list<uint64_t>::iterator lru_it;
        size_t slot = 0;
    };

    void validate_row(uint64_t row_id) const;
    void open_file();
    void close_file();
    void read_row(uint64_t row_id, uint8_t* dst) const;
    void io_worker();
    void enqueue_locked(uint64_t row_id);
    std::shared_ptr<InFlightRow> acquire_inflight(uint64_t row_id, bool& created);

    // All *_locked helpers require cache_mutex_ to be held.
    bool cache_lookup_locked(uint64_t row_id, uint8_t* dst);
    bool cache_contains_locked(uint64_t row_id) const;
    void cache_insert_locked(uint64_t row_id, const uint8_t* src);

    SsdPagerConfig config_{};
    bool open_ = false;

#ifdef _WIN32
    void* file_ = nullptr;  // HANDLE
    std::vector<void*> segment_files_;
#else
    int fd_ = -1;
    std::vector<int> segment_fds_;
#endif
    std::vector<size_t> segment_file_idx_;

    mutable std::mutex cache_mutex_;
    std::list<uint64_t> lru_;  // front = most recently used
    std::unordered_map<uint64_t, CacheEntry> cache_;
    std::vector<size_t> free_slots_;
    std::vector<uint8_t> slab_;
    size_t max_cached_rows_ = 0;
    size_t cached_rows_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t bytes_read_ = 0;

    std::mutex inflight_mutex_;
    std::unordered_map<uint64_t, std::shared_ptr<InFlightRow>> inflight_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<uint64_t> queue_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace fusionrt::io
