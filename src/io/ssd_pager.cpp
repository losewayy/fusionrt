#include "ssd_pager.h"
#include "fusionrt/packed_weight_source.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fusionrt::io {

namespace {

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& text) {
    if (text.empty()) return {};
    if (text.size() > static_cast<size_t>(INT_MAX)) throw std::runtime_error("SsdPager: path is too long");
    const int size = static_cast<int>(text.size());
    const int wide_len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), size, nullptr, 0);
    if (wide_len <= 0) throw std::runtime_error("SsdPager: invalid UTF-8 path");
    std::wstring wide(static_cast<size_t>(wide_len), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), size, wide.data(), wide_len);
    return wide;
}
#endif

[[noreturn]] void throw_io_error(const char* what) { throw std::runtime_error(std::string("SsdPager: ") + what); }

}  // namespace

SsdPager::SsdPager() = default;

SsdPager::SsdPager(const SsdPagerConfig& config) { open(config); }

SsdPager::~SsdPager() { close(); }

void SsdPager::validate_row(uint64_t row_id) const {
    if (row_id >= config_.row_count)
        throw std::out_of_range("SsdPager: row ID " + std::to_string(row_id) + " >= row_count " +
                                std::to_string(config_.row_count));
}

void SsdPager::open(const SsdPagerConfig& config) {
    if (config.path.empty() && config.segments.empty()) throw std::invalid_argument("SsdPager: path is empty");
    if (config.row_bytes == 0) throw std::invalid_argument("SsdPager: row_bytes must be > 0");
    if (config.segments.empty()) {
        if (config.row_count > 0 &&
            (config.row_count > (std::numeric_limits<uint64_t>::max() - config.data_offset) /
                                    static_cast<uint64_t>(config.row_bytes)))
            throw std::invalid_argument("SsdPager: row range overflows the 64-bit file offset space");
    } else {
        uint64_t expected_start = 0;
        for (const auto& seg : config.segments) {
            if (seg.path.empty()) throw std::invalid_argument("SsdPager: segment path is empty");
            if (seg.row_start != expected_start)
                throw std::invalid_argument("SsdPager: segments must be contiguous from row 0");
            if (seg.row_count > 0 &&
                seg.row_count > (std::numeric_limits<uint64_t>::max() - seg.data_offset) /
                                    static_cast<uint64_t>(config.row_bytes))
                throw std::invalid_argument("SsdPager: segment range overflows the 64-bit file offset space");
            if (seg.mapped_rows && seg.row_count > seg.mapped_size / config.row_bytes)
                throw std::invalid_argument("SsdPager: segment range exceeds its mapping");
            if (seg.packed_rows) {
                const auto& desc = seg.packed_rows->desc;
                if (seg.mapped_rows || desc.ndim != 2 || desc.shape[0] != static_cast<int64_t>(seg.row_count) ||
                    row_nbytes(desc.dtype, desc.shape[1]) != config.row_bytes || !seg.packed_rows->encode)
                    throw std::invalid_argument("SsdPager: invalid packed matrix geometry");
            }
            expected_start += seg.row_count;
        }
        if (expected_start != config.row_count)
            throw std::invalid_argument("SsdPager: segment row total disagrees with row_count");
    }

    close();

    config_ = config;
    config_.io_threads = std::clamp(config_.io_threads, 1, 16);

    const size_t rows_by_budget = config_.ram_budget_bytes / config_.row_bytes;
    max_cached_rows_ = std::min<size_t>({rows_by_budget, static_cast<size_t>(
        std::min<uint64_t>(config_.row_count, std::numeric_limits<size_t>::max())),
        std::numeric_limits<size_t>::max() / std::max<size_t>(config_.row_bytes, 1)});
    if (max_cached_rows_ > 0) slab_.resize(max_cached_rows_ * config_.row_bytes);
    free_slots_.reserve(max_cached_rows_);
    for (size_t slot = max_cached_rows_; slot > 0; --slot) free_slots_.push_back(slot - 1);

    open_file();

    {
        std::lock_guard lk(queue_mutex_);
        stop_ = false;
        queue_.clear();
    }
    workers_.reserve(static_cast<size_t>(config_.io_threads));
    try {
        for (int i = 0; i < config_.io_threads; ++i) workers_.emplace_back(&SsdPager::io_worker, this);
    } catch (...) {
        {
            std::lock_guard lk(queue_mutex_);
            stop_ = true;
        }
        queue_cv_.notify_all();
        for (auto& worker : workers_)
            if (worker.joinable()) worker.join();
        workers_.clear();
        close_file();
        throw;
    }
    open_ = true;
}

void SsdPager::open_file() {
    auto open_one = [](const std::string& p) {
#ifdef _WIN32
        const std::wstring wide = utf8_to_wide(p);
        HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("SsdPager: cannot open file: " + p);
        return static_cast<void*>(h);
#else
        const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("SsdPager: cannot open file: " + p);
        return fd;
#endif
    };
    if (config_.segments.empty()) {
#ifdef _WIN32
        file_ = open_one(config_.path);
#else
        fd_ = open_one(config_.path);
#endif
        return;
    }
    std::unordered_map<std::string, size_t> path_map;
    segment_file_idx_.clear();
    segment_file_idx_.reserve(config_.segments.size());
    for (const auto& seg : config_.segments) {
        if (seg.mapped_rows || seg.packed_rows) {
            segment_file_idx_.push_back(0);  // read_row does not use a file handle for a mapped segment.
            continue;
        }
        auto [it, inserted] = path_map.emplace(seg.path, 0);
        if (inserted) {
#ifdef _WIN32
            it->second = segment_files_.size();
            segment_files_.push_back(open_one(seg.path));
#else
            it->second = segment_fds_.size();
            segment_fds_.push_back(open_one(seg.path));
#endif
        }
        segment_file_idx_.push_back(it->second);
    }
}

void SsdPager::close_file() {
#ifdef _WIN32
    if (file_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_));
        file_ = nullptr;
    }
    for (void* h : segment_files_) {
        if (h != nullptr) CloseHandle(static_cast<HANDLE>(h));
    }
    segment_files_.clear();
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    for (int fd : segment_fds_) {
        if (fd >= 0) ::close(fd);
    }
    segment_fds_.clear();
#endif
    segment_file_idx_.clear();
}

void SsdPager::close() {
    {
        std::lock_guard lk(queue_mutex_);
        stop_ = true;
    }
    queue_cv_.notify_all();
    for (auto& worker : workers_)
        if (worker.joinable()) worker.join();
    workers_.clear();

    {
        std::lock_guard lk(queue_mutex_);
        queue_.clear();
        stop_ = false;
    }
    {
        std::lock_guard lk(cache_mutex_);
        lru_.clear();
        cache_.clear();
        free_slots_.clear();
        std::vector<uint8_t>().swap(slab_);
        max_cached_rows_ = 0;
        cached_rows_ = 0;
        cache_hits_ = 0;
        cache_misses_ = 0;
        evictions_ = 0;
        bytes_read_ = 0;
    }
    {
        std::lock_guard lk(inflight_mutex_);
        inflight_.clear();
    }
    close_file();
    for (auto& seg : config_.segments) {
        seg.mapped_rows.reset();
        seg.packed_rows.reset();
    }
    open_ = false;
}

void SsdPager::read_row(uint64_t row_id, uint8_t* dst) const {
    uint64_t offset = 0;
#ifdef _WIN32
    HANDLE handle = static_cast<HANDLE>(file_);
#else
    int rfd = fd_;
#endif
    if (config_.segments.empty()) {
        offset = config_.data_offset + row_id * static_cast<uint64_t>(config_.row_bytes);
    } else {
        auto it = std::upper_bound(config_.segments.begin(), config_.segments.end(), row_id,
                                   [](uint64_t id, const SsdPagerConfig::FileSegment& s) { return id < s.row_start; });
        if (it == config_.segments.begin()) throw std::out_of_range("SsdPager: row outside segments");
        --it;
        const size_t seg_i = static_cast<size_t>(it - config_.segments.begin());
        const auto local_row = row_id - it->row_start;
        if (local_row >= it->row_count) throw std::out_of_range("SsdPager: row outside segment range");
        const auto local_offset = local_row * static_cast<uint64_t>(config_.row_bytes);
        if (it->packed_rows) {
            it->packed_rows->source().pack(dst, local_offset, config_.row_bytes);
            return;
        }
        if (it->mapped_rows) {
            std::memcpy(dst, it->mapped_rows.get() + local_offset, config_.row_bytes);
            return;
        }
        offset = it->data_offset + local_offset;
#ifdef _WIN32
        handle = static_cast<HANDLE>(segment_files_[segment_file_idx_[seg_i]]);
#else
        rfd = segment_fds_[segment_file_idx_[seg_i]];
#endif
    }
    const size_t len = config_.row_bytes;
#ifdef _WIN32
    struct ThreadEvent {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~ThreadEvent() { if (h) CloseHandle(h); }
    };
    static thread_local ThreadEvent ev;
    if (ev.h == nullptr) throw_io_error("CreateEvent failed");
    size_t done = 0;
    while (done < len) {
        const size_t chunk = std::min<size_t>(len - done, size_t{1} << 30);
        ResetEvent(ev.h);
        OVERLAPPED overlapped{};
        overlapped.hEvent = ev.h;
        const uint64_t chunk_offset = offset + done;
        overlapped.Offset = static_cast<DWORD>(chunk_offset & 0xFFFFFFFFull);
        overlapped.OffsetHigh = static_cast<DWORD>(chunk_offset >> 32);
        DWORD got = 0;
        DWORD error = ERROR_SUCCESS;
        if (ReadFile(handle, dst + done, static_cast<DWORD>(chunk), &got, &overlapped) == FALSE) {
            error = GetLastError();
            if (error == ERROR_IO_PENDING) {
                if (GetOverlappedResult(handle, &overlapped, &got, TRUE) == FALSE)
                    error = GetLastError();
                else
                    error = ERROR_SUCCESS;
            }
        }
        if (error != ERROR_SUCCESS) throw_io_error("ReadFile failed");
        if (got == 0) throw_io_error("unexpected end of file");
        done += static_cast<size_t>(got);
    }
#else
    size_t done = 0;
    while (done < len) {
        const ssize_t got = ::pread(rfd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw_io_error("pread failed");
        }
        if (got == 0) throw_io_error("unexpected end of file");
        done += static_cast<size_t>(got);
    }
#endif
}

bool SsdPager::cache_lookup_locked(uint64_t row_id, uint8_t* dst) {
    const auto it = cache_.find(row_id);
    if (it == cache_.end()) {
        ++cache_misses_;
        return false;
    }
    ++cache_hits_;
    lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    std::memcpy(dst, slab_.data() + it->second.slot * config_.row_bytes, config_.row_bytes);
    return true;
}

bool SsdPager::cache_contains_locked(uint64_t row_id) const { return cache_.find(row_id) != cache_.end(); }

void SsdPager::cache_insert_locked(uint64_t row_id, const uint8_t* src) {
    if (max_cached_rows_ == 0) return;
    if (const auto it = cache_.find(row_id); it != cache_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        return;
    }
    size_t slot = 0;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
        ++cached_rows_;
    } else {
        const uint64_t victim = lru_.back();
        const auto victim_it = cache_.find(victim);
        slot = victim_it->second.slot;
        lru_.pop_back();
        cache_.erase(victim_it);
        ++evictions_;
    }
    std::memcpy(slab_.data() + slot * config_.row_bytes, src, config_.row_bytes);
    lru_.push_front(row_id);
    cache_.emplace(row_id, CacheEntry{lru_.begin(), slot});
}

std::shared_ptr<SsdPager::InFlightRow> SsdPager::acquire_inflight(uint64_t row_id, bool& created) {
    std::lock_guard lk(inflight_mutex_);
    const auto it = inflight_.find(row_id);
    if (it != inflight_.end()) {
        created = false;
        return it->second;
    }
    auto row = std::make_shared<InFlightRow>();
    row->bytes.resize(config_.row_bytes);
    inflight_.emplace(row_id, row);
    created = true;
    return row;
}

void SsdPager::enqueue_locked(uint64_t row_id) {
    queue_.push_back(row_id);
    queue_cv_.notify_one();
}

void SsdPager::prefetch_rows(std::span<const uint64_t> row_ids) {
    if (!open_) throw std::runtime_error("SsdPager is not open");
    for (const uint64_t row_id : row_ids) validate_row(row_id);
    for (const uint64_t row_id : row_ids) {
        {
            std::lock_guard lk(cache_mutex_);
            if (cache_contains_locked(row_id)) continue;
        }
        bool created = false;
        acquire_inflight(row_id, created);
        if (created) {
            std::lock_guard lk(queue_mutex_);
            enqueue_locked(row_id);
        }
    }
}

void SsdPager::fetch_rows(std::span<const uint64_t> row_ids, uint8_t* dst) {
    if (!open_) throw std::runtime_error("SsdPager is not open");
    if (!row_ids.empty() && dst == nullptr) throw std::invalid_argument("SsdPager: destination is null");
    for (const uint64_t row_id : row_ids) validate_row(row_id);

    struct Pending {
        size_t index;
        std::shared_ptr<InFlightRow> row;
    };
    std::vector<Pending> pending;
    std::vector<std::pair<uint64_t, size_t>> misses;
    misses.reserve(row_ids.size());
    const size_t stride = config_.row_bytes;
    {
        std::lock_guard lk(cache_mutex_);
        for (size_t i = 0; i < row_ids.size(); ++i) {
            const uint64_t row_id = row_ids[i];
            if (!cache_lookup_locked(row_id, dst + i * stride)) {
                misses.emplace_back(row_id, i);
            }
        }
    }
    if (misses.empty()) return;

    // Sort cache misses by disk order and enqueue under a single lock batch.
    std::sort(misses.begin(), misses.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    // Fast path for memory-mapped and packed-row segments (e.g. 20 GB Qwen4 PLE
    // table on NVMe). On Windows, batch all unique missed ranges into a single
    // PrefetchVirtualMemory syscall so the OS submits concurrent NVMe reads
    // instead of 12 worker threads colliding on 64 KiB read-ahead clusters and
    // section locks. On all platforms, this also avoids per-row InFlightRow
    // heap allocations, queue/mutex/CV churn, and duplicate row packing.
    if (!config_.segments.empty()) {
        bool inflight_empty = false;
        {
            std::lock_guard lk(inflight_mutex_);
            inflight_empty = inflight_.empty();
        }
        if (inflight_empty) {
            struct InMemoryHit {
                uint64_t row_id;
                size_t index;
                const uint8_t* src;
                const MappedQuantizedMatrix* packed;
                uint64_t local_offset;
                bool is_dup;
            };
#ifdef _WIN32
            bool any_packed = false;
            for (const auto& seg : config_.segments) {
                if (seg.packed_rows) {
                    any_packed = true;
                    break;
                }
            }
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(any_packed ? misses.size() * 2 : misses.size());
#endif
            std::vector<InMemoryHit> hits;
            hits.reserve(misses.size());
            bool all_in_memory = true;
            bool has_prev = false;
            uint64_t prev_row = 0;
            for (const auto& [row_id, index] : misses) {
                if (has_prev && row_id == prev_row) {
                    hits.push_back(InMemoryHit{row_id, index, nullptr, nullptr, 0, true});
                    continue;
                }
                has_prev = true;
                prev_row = row_id;
                auto it = std::upper_bound(config_.segments.begin(), config_.segments.end(), row_id,
                                           [](uint64_t id, const SsdPagerConfig::FileSegment& s) {
                                               return id < s.row_start;
                                           });
                if (it == config_.segments.begin()) {
                    all_in_memory = false;
                    break;
                }
                --it;
                const auto local_row = row_id - it->row_start;
                if (local_row >= it->row_count) {
                    all_in_memory = false;
                    break;
                }
                if (it->mapped_rows) {
                    const auto* src = it->mapped_rows.get() + local_row * static_cast<uint64_t>(stride);
                    hits.push_back(InMemoryHit{row_id, index, src, nullptr, 0, false});
#ifdef _WIN32
                    ranges.push_back(WIN32_MEMORY_RANGE_ENTRY{const_cast<uint8_t*>(src), stride});
#endif
                } else if (it->packed_rows) {
                    const auto values = it->packed_rows->values.bytes();
                    const auto scales = it->packed_rows->block_scales.bytes();
                    if (it->row_count == 0 || values.empty() || values.size() % it->row_count != 0 ||
                        (!scales.empty() && scales.size() % it->row_count != 0)) {
                        all_in_memory = false;
                        break;
                    }
                    const auto local_offset = local_row * static_cast<uint64_t>(stride);
                    hits.push_back(InMemoryHit{row_id, index, nullptr, it->packed_rows.get(), local_offset, false});
#ifdef _WIN32
                    const size_t val_row_bytes = values.size() / static_cast<size_t>(it->row_count);
                    const size_t scl_row_bytes =
                        scales.empty() ? 0 : scales.size() / static_cast<size_t>(it->row_count);
                    ranges.push_back(WIN32_MEMORY_RANGE_ENTRY{
                        const_cast<uint8_t*>(values.data() + local_row * static_cast<uint64_t>(val_row_bytes)),
                        val_row_bytes});
                    if (scl_row_bytes > 0) {
                        ranges.push_back(WIN32_MEMORY_RANGE_ENTRY{
                            const_cast<uint8_t*>(scales.data() + local_row * static_cast<uint64_t>(scl_row_bytes)),
                            scl_row_bytes});
                    }
#endif
                } else {
                    all_in_memory = false;
                    break;
                }
            }
            if (all_in_memory && !hits.empty()) {
#ifdef _WIN32
                if (!ranges.empty()) {
                    PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
                }
#endif
                const uint8_t* first_dst = nullptr;
                for (const auto& hit : hits) {
                    uint8_t* const dst_row = dst + hit.index * stride;
                    if (hit.is_dup) {
                        std::memcpy(dst_row, first_dst, stride);
                        continue;
                    }
                    if (hit.src != nullptr) {
                        std::memcpy(dst_row, hit.src, stride);
                    } else {
                        hit.packed->source().pack(dst_row, hit.local_offset, stride);
                    }
                    first_dst = dst_row;
                }
                std::lock_guard lk(cache_mutex_);
                for (const auto& hit : hits) {
                    if (hit.is_dup) continue;
                    bytes_read_ += static_cast<uint64_t>(stride);
                    cache_insert_locked(hit.row_id, dst + hit.index * stride);
                }
                return;
            }
        }
    }
    pending.reserve(misses.size());
    std::vector<uint64_t> to_enqueue;
    to_enqueue.reserve(misses.size());
    {
        std::lock_guard lk(inflight_mutex_);
        for (const auto& [row_id, index] : misses) {
            auto it = inflight_.find(row_id);
            if (it == inflight_.end()) {
                auto row = std::make_shared<InFlightRow>();
                row->bytes.resize(stride);
                it = inflight_.emplace(row_id, std::move(row)).first;
                to_enqueue.push_back(row_id);
            }
            pending.push_back(Pending{index, it->second});
        }
    }
    if (!to_enqueue.empty()) {
        {
            std::lock_guard lk(queue_mutex_);
            for (const uint64_t row_id : to_enqueue) queue_.push_back(row_id);
        }
        queue_cv_.notify_all();
    }

    for (const auto& item : pending) {
        {
            std::unique_lock lk(item.row->mutex);
            item.row->cv.wait(lk, [&] { return item.row->done; });
            if (!item.row->error.empty()) throw std::runtime_error("SsdPager: " + item.row->error);
        }
        std::memcpy(dst + item.index * stride, item.row->bytes.data(), stride);
    }
}

void SsdPager::io_worker() {
    for (;;) {
        uint64_t row_id = 0;
        {
            std::unique_lock lk(queue_mutex_);
            queue_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) return;
                continue;
            }
            row_id = queue_.front();
            queue_.pop_front();
        }
        std::shared_ptr<InFlightRow> row;
        {
            std::lock_guard lk(inflight_mutex_);
            const auto it = inflight_.find(row_id);
            if (it == inflight_.end()) continue;
            row = it->second;
        }
        std::string error;
        try {
            read_row(row_id, row->bytes.data());
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (error.empty()) {
            std::lock_guard lk(cache_mutex_);
            bytes_read_ += static_cast<uint64_t>(config_.row_bytes);
            cache_insert_locked(row_id, row->bytes.data());
        }
        {
            std::lock_guard lk(row->mutex);
            row->error = error;
            row->done = true;
        }
        row->cv.notify_all();
        {
            std::lock_guard lk(inflight_mutex_);
            const auto it = inflight_.find(row_id);
            if (it != inflight_.end() && it->second == row) inflight_.erase(it);
        }
    }
}

SsdPagerStats SsdPager::stats() const {
    SsdPagerStats out;
    {
        std::lock_guard lk(cache_mutex_);
        out.cache_hits = cache_hits_;
        out.cache_misses = cache_misses_;
        out.evictions = evictions_;
        out.bytes_read_from_disk = bytes_read_;
        out.cached_rows = cached_rows_;
        out.cached_bytes = cached_rows_ * config_.row_bytes;
    }
    out.ram_budget_bytes = config_.ram_budget_bytes;
    return out;
}

}  // namespace fusionrt::io
