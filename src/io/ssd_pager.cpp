#include "ssd_pager.h"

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
    if (config.path.empty()) throw std::invalid_argument("SsdPager: path is empty");
    if (config.row_bytes == 0) throw std::invalid_argument("SsdPager: row_bytes must be > 0");
    if (config.row_count > 0 &&
        (config.row_count > (std::numeric_limits<uint64_t>::max() - config.data_offset) /
                                static_cast<uint64_t>(config.row_bytes)))
        throw std::invalid_argument("SsdPager: row range overflows the 64-bit file offset space");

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
#ifdef _WIN32
    const std::wstring wide = utf8_to_wide(config_.path);
    file_ = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) {
        file_ = nullptr;
        throw std::runtime_error("SsdPager: cannot open file: " + config_.path);
    }
#else
    fd_ = ::open(config_.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("SsdPager: cannot open file: " + config_.path);
#endif
}

void SsdPager::close_file() {
#ifdef _WIN32
    if (file_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_));
        file_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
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
    open_ = false;
}

void SsdPager::read_row(uint64_t row_id, uint8_t* dst) const {
    const uint64_t offset = config_.data_offset + row_id * static_cast<uint64_t>(config_.row_bytes);
    const size_t len = config_.row_bytes;
#ifdef _WIN32
    const HANDLE handle = static_cast<HANDLE>(file_);
    size_t done = 0;
    while (done < len) {
        const size_t chunk = std::min<size_t>(len - done, size_t{1} << 30);
        OVERLAPPED overlapped{};
        overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (overlapped.hEvent == nullptr) throw_io_error("CreateEvent failed");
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
        CloseHandle(overlapped.hEvent);
        if (error != ERROR_SUCCESS) throw_io_error("ReadFile failed");
        if (got == 0) throw_io_error("unexpected end of file");
        done += static_cast<size_t>(got);
    }
#else
    size_t done = 0;
    while (done < len) {
        const ssize_t got = ::pread(fd_, dst + done, len - done, static_cast<off_t>(offset + done));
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
    pending.reserve(row_ids.size());
    const size_t stride = config_.row_bytes;
    for (size_t i = 0; i < row_ids.size(); ++i) {
        const uint64_t row_id = row_ids[i];
        uint8_t* const out = dst + i * stride;
        {
            std::lock_guard lk(cache_mutex_);
            if (cache_lookup_locked(row_id, out)) continue;
        }
        bool created = false;
        auto row = acquire_inflight(row_id, created);
        if (created) {
            std::lock_guard lk(queue_mutex_);
            enqueue_locked(row_id);
        }
        pending.push_back(Pending{i, std::move(row)});
    }

    for (const auto& item : pending) {
        {
            std::unique_lock lk(item.row->mutex);
            item.row->cv.wait(lk, [&] { return item.row->done; });
            if (!item.row->error.empty()) throw std::runtime_error("SsdPager: " + item.row->error);
        }
        std::lock_guard lk(cache_mutex_);
        std::memcpy(dst + item.index * stride, item.row->bytes.data(), stride);
        cache_insert_locked(row_ids[item.index], item.row->bytes.data());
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
