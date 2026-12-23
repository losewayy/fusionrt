#include "kv_disk_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <utility>
#include <sstream>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fusionrt {
namespace {
constexpr std::array<uint8_t, 8> kMagic{'F','R','T','K','V','0','0','1'};
constexpr std::array<uint8_t, 8> kFooter{'F','R','T','K','V','E','N','D'};
constexpr size_t kHeaderBytes = 84;
constexpr uint32_t kMaxTokens = 2'000'000;
constexpr uint64_t kMaxPageBytes = 128ULL << 20;
constexpr uint64_t kMaxCheckpoints = 64;
constexpr uint64_t kMaxTailRopes = 4096;
std::atomic<uint64_t> temp_id{0};

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checkpoint_payload_bytes(const KvDiskCache::Checkpoint& c, uint64_t& out) noexcept {
    out = 0;
    return checked_add_u64(out, c.ssm, out) && checked_add_u64(out, c.logits, out) &&
           checked_add_u64(out, c.mtp, out) && checked_add_u64(out, c.qsa, out) &&
           out <= static_cast<uint64_t>(std::numeric_limits<size_t>::max());
}

constexpr std::array<uint32_t, 256> make_crc_table() {
    std::array<uint32_t, 256> t{};
    for (uint32_t j = 0; j < t.size(); ++j) {
        uint32_t x = j;
        for (int k = 0; k < 8; ++k) x = (x >> 1) ^ ((x & 1) ? 0xedb88320U : 0U);
        t[j] = x;
    }
    return t;
}
constexpr auto make_crc_slices() {
    std::array<std::array<uint32_t, 256>, 16> t{};
    t[0] = make_crc_table();
    for (size_t i = 1; i < t.size(); ++i)
        for (size_t j = 0; j < t[i].size(); ++j) {
            const auto n = t[i - 1][j];
            t[i][j] = t[0][n & 255U] ^ (n >> 8);
        }
    return t;
}
constexpr auto kCrc = make_crc_slices();
struct Checksum {
    uint32_t state = 0xffffffffU;
    void add(std::span<const uint8_t> bytes) noexcept {
        size_t i = 0;
        // Slice-by-16 keeps the stored IEEE CRC identical while halving
        // the dependency chain on large persisted checkpoint payloads.
        constexpr auto width = kCrc.size();
        for (; bytes.size() - i >= width; i += width) {
            uint32_t word;
            if constexpr (std::endian::native == std::endian::little) {
                std::memcpy(&word, bytes.data() + i, sizeof(word));
            } else {
                word = uint32_t{bytes[i]} | (uint32_t{bytes[i+1]} << 8) |
                    (uint32_t{bytes[i+2]} << 16) | (uint32_t{bytes[i+3]} << 24);
            }
            const uint32_t x = state ^ word;
            state = kCrc[15][x & 255U] ^ kCrc[14][(x >> 8) & 255U] ^
                kCrc[13][(x >> 16) & 255U] ^ kCrc[12][x >> 24];
            for (size_t byte = 4; byte < width; ++byte)
                state ^= kCrc[width - 1 - byte][bytes[i + byte]];
        }
        for (; i < bytes.size(); ++i) state = kCrc[0][(state ^ bytes[i]) & 255U] ^ (state >> 8);
    }
    uint32_t value() const noexcept { return ~state; }
};

bool read_exact(std::istream& input, std::span<uint8_t> bytes) {
    return bool(input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())));
}

template<class U>
void append(std::vector<uint8_t>& out, U unsigned_word) {
    for (size_t i = 0; i < sizeof(U); ++i)
        out.push_back(static_cast<uint8_t>(unsigned_word >> (8 * i)));
}

template<class U>
U take(std::span<const uint8_t>& input) {
    U value = 0;
    for (size_t i = 0; i < sizeof(U); ++i) value |= static_cast<U>(input[i]) << (8 * i);
    input = input.subspan(sizeof(U));
    return value;
}

struct Header {
    KvDiskCache::Key key;
    uint32_t tokens = 0, pages = 0, checkpoints = 0, mtp_valid = 0;
    uint64_t page_bytes = 0, checkpoint_bytes = 0, created = 0, last_used = 0;
};

std::vector<uint8_t> encode(const Header& h) {
    std::vector<uint8_t> bytes(kMagic.begin(), kMagic.end());
    append(bytes, uint32_t{1});
    append(bytes, h.key.model);
    append(bytes, h.key.runtime);
    append(bytes, h.tokens);
    append(bytes, h.pages);
    append(bytes, h.checkpoints);
    append(bytes, h.mtp_valid);
    append(bytes, h.page_bytes);
    append(bytes, h.checkpoint_bytes);
    append(bytes, h.created);
    append(bytes, h.last_used);
    append(bytes, uint32_t{0});
    Checksum sum;
    sum.add(bytes);
    append(bytes, sum.value());
    return bytes;
}

bool checked_expected_size(const Header& h, uint64_t& out) noexcept {
    uint64_t page_total = 0;
    if (!checked_mul_u64(h.page_bytes, h.pages, page_total)) return false;
    out = kHeaderBytes;
    return checked_add_u64(out, uint64_t{h.tokens} * sizeof(int32_t), out) &&
           checked_add_u64(out, h.checkpoint_bytes, out) &&
           checked_add_u64(out, page_total, out) &&
           checked_add_u64(out, kFooter.size() + sizeof(uint32_t), out);
}

bool valid_header(const Header& h, uint64_t max_bytes = std::numeric_limits<uint64_t>::max()) {
    uint64_t total = 0;
    return h.key.model && h.key.runtime && h.tokens && h.tokens <= kMaxTokens &&
        h.pages <= h.tokens && (h.pages != 0) == (h.page_bytes != 0) && h.page_bytes <= kMaxPageBytes &&
        h.checkpoints <= kMaxCheckpoints && h.mtp_valid <= h.tokens &&
        checked_expected_size(h, total) && total <= max_bytes;
}

bool decode(std::span<const uint8_t> data, Header& h, uint64_t max_bytes = std::numeric_limits<uint64_t>::max()) {
    if (data.size() != kHeaderBytes || !std::ranges::equal(data.first(8), kMagic)) return false;
    Checksum sum;
    sum.add(data.first(data.size()-4));
    auto footer = data.last(4);
    if (take<uint32_t>(footer) != sum.value()) return false;
    data = data.subspan(8);
    if (take<uint32_t>(data) != 1) return false;
    h.key.model = take<uint64_t>(data);
    h.key.runtime = take<uint64_t>(data);
    h.tokens = take<uint32_t>(data);
    h.pages = take<uint32_t>(data);
    h.checkpoints = take<uint32_t>(data);
    h.mtp_valid = take<uint32_t>(data);
    h.page_bytes = take<uint64_t>(data);
    h.checkpoint_bytes = take<uint64_t>(data);
    h.created = take<uint64_t>(data);
    h.last_used = take<uint64_t>(data);
    return valid_header(h, max_bytes);
}

std::vector<uint8_t> checkpoint_meta(const KvDiskCache::Checkpoint& c) {
    std::vector<uint8_t> bytes;
    append(bytes, c.tokens);
    append(bytes, static_cast<uint32_t>(c.pinned));
    append(bytes, c.ssm);
    append(bytes, c.logits);
    append(bytes, c.mtp);
    append(bytes, c.qsa);
    append(bytes, static_cast<uint32_t>(c.tail_rope.size()));
    for (const auto& tail : c.tail_rope) {
        append(bytes, std::bit_cast<uint32_t>(tail.block));
        append(bytes, std::bit_cast<uint32_t>(tail.offset));
        append(bytes, tail.explicit_positions);
    }
    return bytes;
}

bool valid_checkpoint(const KvDiskCache::Checkpoint& c, uint32_t tokens) {
    uint64_t payload = 0;
    return c.tokens > 0 && c.tokens <= tokens && c.tail_rope.size() <= kMaxTailRopes &&
        checkpoint_payload_bytes(c, payload);
}

using TailRecord = std::array<uint8_t, 3 * sizeof(uint32_t)>;
using CheckpointHeader = std::array<uint8_t, 44>;
bool decode_checkpoint(const CheckpointHeader& meta, uint32_t tokens, KvDiskCache::Checkpoint& c, uint32_t& tails) {
    std::span<const uint8_t> m(meta);
    c.tokens = take<uint32_t>(m);
    const auto pinned = take<uint32_t>(m);
    c.pinned = pinned != 0;
    c.ssm = take<uint64_t>(m);
    c.logits = take<uint64_t>(m);
    c.mtp = take<uint64_t>(m);
    c.qsa = take<uint64_t>(m);
    tails = take<uint32_t>(m);
    return pinned <= 1 && tails <= kMaxTailRopes && valid_checkpoint(c, tokens);
}

bool sync_file(const std::filesystem::path& file) {
#ifdef _WIN32
    HANDLE handle = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(handle) != 0;
    CloseHandle(handle);
    return ok;
#else
    const auto fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = fsync(fd) == 0;
    close(fd);
    return ok;
#endif
}

bool replace_file(const std::filesystem::path& src, const std::filesystem::path& dst) {
#ifdef _WIN32
    return MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (ec) return false;
    const auto dir = open(dst.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir >= 0) {
        (void)fsync(dir);
        close(dir);
    }
    return true;
#endif
}
uint64_t epoch_seconds() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

}  // namespace

KvDiskCache::KvDiskCache(std::filesystem::path dir, uint64_t budget, unsigned min_tokens)
    : directory_(std::move(dir)), budget_(budget), min_tokens_(min_tokens) {}

uint64_t KvDiskCache::mix(uint64_t hash, uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) {
        hash ^= value & 0xffU;
        hash *= 1099511628211ULL;
        value >>= 8;
    }
    return hash;
}

uint64_t KvDiskCache::fingerprint(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) return 0;
    const auto n = std::filesystem::file_size(path, ec);
    if (ec || !n || n > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) return 0;
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::vector<uint8_t> bytes(static_cast<size_t>(std::min<uint64_t>(n, 64 * 1024)));
    if (!read_exact(f, bytes)) return 0;
    // Include the write stamp for same-size updates outside the sampled regions.
    const auto stamp = std::filesystem::last_write_time(path, ec);
    if (ec) return 0;
    uint64_t h = mix(14695981039346656037ULL, n);
    h = mix(h, static_cast<uint64_t>(stamp.time_since_epoch().count()));
    for (auto b : bytes) h = (h ^ b) * 1099511628211ULL;
    f.seekg(static_cast<std::streamoff>(n - bytes.size()));
    if (!read_exact(f, bytes)) return 0;
    for (auto b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}

uint64_t KvDiskCache::fingerprint_with_sidecar(const std::filesystem::path& model,
                                               const std::filesystem::path& sidecar,
                                               std::span<const std::string> extra_shards) {
    auto hash = fingerprint(model);
    if (!hash) return 0;
    std::error_code ec;
    const auto append = [&](const std::filesystem::path& path) {
        const auto digest = fingerprint(path);
        if (!digest) return false;
        hash = mix(hash, digest);
        return true;
    };
    bool external = !sidecar.empty() && sidecar != model && !std::filesystem::equivalent(model, sidecar, ec);
    if (ec) return 0;
    for (const auto& name : extra_shards) {
        const std::filesystem::path part(std::u8string(name.begin(), name.end()));
        if (!append(part)) return 0;
        if (part == sidecar) external = false;
    }
    if (external && !append(sidecar)) return 0;
    return hash;
}

void KvDiskCache::scan() {
    entries_.clear();
    if (!enabled()) return;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(directory_, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code skip;
        if (!it->is_regular_file(skip) || it->is_symlink(skip) ||
            it->path().extension() != ".frtkv" || !it->path().filename().string().starts_with("conv_")) continue;
        const auto size = it->file_size(skip);
        if (skip || size > budget_) continue;
        std::ifstream f(it->path(), std::ios::binary);
        Header h;
        std::array<uint8_t, kHeaderBytes> header{};
        uint64_t expected = 0;
        if (!read_exact(f, header) || !decode(header, h, budget_) ||
            !checked_expected_size(h, expected) || expected != size) continue;
        std::vector<uint8_t> ids(size_t{h.tokens} * sizeof(int32_t));
        if (!read_exact(f, ids)) continue;
        Entry entry{it->path(), h.key, {}, h.page_bytes, h.pages, h.mtp_valid, h.checkpoints, size, {}};
        entry.tokens.reserve(h.tokens);
        std::span<const uint8_t> encoded(ids);
        while (!encoded.empty()) entry.tokens.push_back(std::bit_cast<int32_t>(take<uint32_t>(encoded)));
        // Index only the available resume points. The full read still checks
        // the payload and CRC before any cached state can be used.
        uint64_t remaining = h.checkpoint_bytes;
        entry.endpoints.reserve(h.checkpoints);
        uint32_t i = 0;
        for (; i < h.checkpoints; ++i) {
            CheckpointHeader meta{};
            Checkpoint c;
            uint32_t tails = 0;
            uint64_t payload = 0;
            uint64_t skip_bytes = 0;
            if (!read_exact(f, meta) || !decode_checkpoint(meta, h.tokens, c, tails) ||
                !checkpoint_payload_bytes(c, payload) ||
                !checked_add_u64(uint64_t{tails} * sizeof(TailRecord), payload, skip_bytes) ||
                skip_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) break;
            if (meta.size() + skip_bytes > remaining ||
                !f.seekg(static_cast<std::streamoff>(skip_bytes), std::ios::cur)) break;
            remaining -= meta.size() + skip_bytes;
            entry.endpoints.push_back({c.tokens, c.logits});
        }
        if (i != h.checkpoints || remaining) continue;
        entries_.push_back(std::move(entry));
    }
}

void KvDiskCache::update_index_after_write(bool wait) {
    if (!pending_.valid() || (!wait && pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready))
        return;
    if (pending_.get()) scan();
}

std::optional<size_t> KvDiskCache::plan_write(Key key, size_t tokens, uint64_t page_bytes,
    uint32_t page_count, uint32_t mtp_valid, std::span<const Checkpoint> checkpoints) const {
    if (!enabled() || tokens < min_tokens_ || tokens > kMaxTokens || checkpoints.size() > kMaxCheckpoints)
        return std::nullopt;
    Header h{key, static_cast<uint32_t>(tokens), page_count, static_cast<uint32_t>(checkpoints.size()),
             mtp_valid, page_bytes};
    for (const auto& c : checkpoints) {
        uint64_t payload = 0;
        uint64_t entry_bytes = 0;
        if (!valid_checkpoint(c, h.tokens) || !checkpoint_payload_bytes(c, payload) ||
            !checked_add_u64(sizeof(CheckpointHeader) + c.tail_rope.size() * sizeof(TailRecord), payload, entry_bytes) ||
            !checked_add_u64(h.checkpoint_bytes, entry_bytes, h.checkpoint_bytes))
            return std::nullopt;
    }
    uint64_t expected = 0;
    if (!valid_header(h) || !checked_expected_size(h, expected)) return std::nullopt;
    if (expected <= budget_) return 0;
    if (checkpoints.size() == 2 && checkpoints.front().optional && !checkpoints.front().pinned &&
        plan_write(key, tokens, page_bytes, page_count, mtp_valid, checkpoints.subspan(1)))
        return 1;
    return std::nullopt;
}

bool KvDiskCache::write_deferred(Key key, std::span<const int32_t> tokens, uint64_t page_bytes,
    uint32_t page_count, uint32_t mtp_valid, std::vector<Checkpoint> checkpoints, const Pages& source) {
    update_index_after_write(false);
    if (pending_.valid()) return false;
    const auto skip = plan_write(key, tokens.size(), page_bytes, page_count, mtp_valid, checkpoints);
    if (!skip) return false;
    if (*skip) checkpoints.erase(checkpoints.begin());
    struct Transfer {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::vector<uint8_t>> queue;
        size_t bytes = 0;
        bool done = false, cancelled = false, consumer_done = false;
    };
    auto transfer = std::make_shared<Transfer>();
    auto pending = std::async(std::launch::async,
        [transfer, dir = directory_, budget = budget_, threshold = min_tokens_, key, page_bytes, page_count,
         mtp_valid, ids = std::vector<int32_t>(tokens.begin(), tokens.end()), cp = std::move(checkpoints)]() mutable {
            bool result = false;
            try {
                KvDiskCache writer(dir, budget, threshold);
                result = writer.write(key, ids, page_bytes, page_count, mtp_valid, cp, [&](const auto& sink) {
                    for (;;) {
                        std::vector<uint8_t> page;
                        {
                            std::unique_lock lock(transfer->mutex);
                            transfer->changed.wait(lock, [&] {
                                return transfer->cancelled || transfer->done || !transfer->queue.empty();
                            });
                            if (transfer->cancelled) return false;
                            if (transfer->queue.empty()) return transfer->done;
                            page = std::move(transfer->queue.front());
                            transfer->queue.pop_front();
                            transfer->bytes -= page.size();
                        }
                        transfer->changed.notify_all();
                        if (!sink(page)) return false;
                    }
                });
            } catch (const std::exception&) {
                result = false;
            }
            cp.clear();  // The completed future may stay indexed after the writer exits.
            {
                const std::lock_guard lock(transfer->mutex);
                transfer->consumer_done = true;
            }
            transfer->changed.notify_all();
            return result;
        });
    bool ok = false;
    const auto finish = [&] {
        {
            const std::lock_guard lock(transfer->mutex);
            transfer->done = true;
            transfer->cancelled = !ok;
        }
        transfer->changed.notify_all();
    };
    try {
        const size_t limit = std::max<size_t>(size_t{16} << 20, static_cast<size_t>(page_bytes) * 4);
        ok = !page_count || source([&](std::span<const uint8_t> bytes) {
            std::unique_lock lock(transfer->mutex);
            transfer->changed.wait(lock, [&] {
                return transfer->consumer_done || transfer->bytes == 0 ||
                    (bytes.size() <= limit && transfer->bytes <= limit - bytes.size());
            });
            if (transfer->consumer_done) return false;
            transfer->queue.emplace_back(bytes.begin(), bytes.end());
            transfer->bytes += bytes.size();
            lock.unlock();
            transfer->changed.notify_all();
            return true;
        });
    } catch (...) {
        finish();
        throw;
    }
    finish();
    pending_ = std::move(pending);
    return ok;
}

bool KvDiskCache::write(Key key, std::span<const int32_t> tokens, uint64_t page_bytes, uint32_t page_count,
    uint32_t mtp_valid, std::span<const Checkpoint> checkpoints, const Pages& pages) {
    const auto skip = plan_write(key, tokens.size(), page_bytes, page_count, mtp_valid, checkpoints);
    if (!skip) return false;
    checkpoints = checkpoints.subspan(*skip);
    const auto now = epoch_seconds();
    Header h{key, static_cast<uint32_t>(tokens.size()), page_count, static_cast<uint32_t>(checkpoints.size()),
             mtp_valid, page_bytes, 0, now, now};
    std::vector<std::vector<uint8_t>> meta;
    for (const auto& c : checkpoints) {
        uint64_t payload = 0;
        if (!checkpoint_payload_bytes(c, payload) || payload != c.payload.size()) return false;
        meta.push_back(checkpoint_meta(c));
        if (!checked_add_u64(h.checkpoint_bytes, meta.back().size() + c.payload.size(), h.checkpoint_bytes))
            return false;
    }
    auto header = encode(h);
    Header checked;
    if (!decode(header, checked, budget_)) return false;
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
    if (ec) return false;
    uint64_t id = mix(key.model, key.runtime);
    std::vector<uint8_t> ids;
    ids.reserve(tokens.size() * sizeof(int32_t));
    for (int32_t t : tokens) {
        const auto word = std::bit_cast<uint32_t>(t);
        id = mix(id, word);
        append(ids, word);
    }
    std::ostringstream name;
    name << "conv_" << std::hex << std::setw(16) << std::setfill('0') << id;
    const auto path = directory_ / (name.str() + ".frtkv");
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    const auto tmp = directory_ / (name.str() + "_" + std::to_string(pid) + "_" + std::to_string(temp_id++) + ".tmp");
    struct RemoveTemp {
        std::filesystem::path path;
        ~RemoveTemp() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{tmp};
    Checksum sum;
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    const auto write = [&](std::span<const uint8_t> buffer) {
        sum.add(buffer);
        return bool(f.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size())));
    };
    if (!write(header) || !write(ids)) return false;
    for (size_t i = 0; i < meta.size(); ++i)
        if (!write(meta[i]) || !write(checkpoints[i].payload)) return false;
    uint32_t written = 0;
    if (page_count && (!pages([&](std::span<const uint8_t> buffer) {
        if (buffer.size() != h.page_bytes || written >= page_count || !write(buffer)) return false;
        ++written;
        return true;
    }) || written != page_count)) return false;
    if (!write(kFooter)) return false;
    std::vector<uint8_t> crc;
    append(crc, sum.value());
    if (!write(crc)) return false;
    f.close();
    if (f.fail() || !sync_file(tmp) || !replace_file(tmp, path)) return false;
    scan();
    trim();
    return true;
}

bool KvDiskCache::read(const Entry& entry, std::vector<Checkpoint>& checkpoints, const ConsumePage& consume,
                       const ReserveCheckpoint& reserve) const {
#ifdef _WIN32
    // Windows reads the packed checkpoints and pages in order. Hint at
    // sequential access while allowing an atomic cache replacement or eviction.
    struct SequentialRead {
        HANDLE file;
        ~SequentialRead() { if (file != INVALID_HANDLE_VALUE) CloseHandle(file); }
    } f{CreateFileW(entry.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr)};
    if (f.file == INVALID_HANDLE_VALUE) return false;
    const auto read_raw = [&](std::span<uint8_t> b) {
        while (!b.empty()) {
            const auto count = static_cast<DWORD>(std::min<size_t>(b.size(), 16ULL << 20));
            DWORD got = 0;
            if (!ReadFile(f.file, b.data(), count, &got, nullptr) || !got) return false;
            b = b.subspan(got);
        }
        return true;
    };
    const auto eof = [&] {
        uint8_t extra;
        DWORD got = 0;
        return ReadFile(f.file, &extra, 1, &got, nullptr) && got == 0;
    };
#else
    std::ifstream f(entry.path, std::ios::binary);
    const auto read_raw = [&](std::span<uint8_t> b) { return read_exact(f, b); };
    const auto eof = [&] { return f.peek() == std::char_traits<char>::eof(); };
#endif
    Checksum sum;
    auto read = [&](std::span<uint8_t> b) {
        if (!read_raw(b)) return false;
        sum.add(b);
        return true;
    };
    std::array<uint8_t, kHeaderBytes> header{};
    Header h;
    uint64_t expected = 0;
    if (!read(header) || !decode(header, h, budget_) || h.key != entry.key || h.page_bytes != entry.kv_page_bytes ||
        h.tokens != entry.tokens.size() || h.pages != entry.page_count || h.mtp_valid != entry.mtp_valid ||
        h.checkpoints != entry.checkpoint_count || !checked_expected_size(h, expected) || expected != entry.bytes)
        return false;
    std::vector<uint8_t> ids(size_t{h.tokens} * sizeof(int32_t));
    if (!read(ids)) return false;
    std::span<const uint8_t> encoded(ids);
    for (auto t : entry.tokens) if (std::bit_cast<int32_t>(take<uint32_t>(encoded)) != t) return false;
    uint64_t consumed = 0;
    std::vector<Checkpoint> candidate;
    for (uint32_t i = 0; i < h.checkpoints; ++i) {
        CheckpointHeader meta{};
        if (!read(meta)) return false;
        Checkpoint c;
        uint32_t tails = 0;
        uint64_t payload = 0;
        uint64_t entry_bytes = 0;
        if (!decode_checkpoint(meta, h.tokens, c, tails) ||
            !checkpoint_payload_bytes(c, payload) ||
            !checked_add_u64(meta.size() + uint64_t{tails} * sizeof(TailRecord), payload, entry_bytes) ||
            !checked_add_u64(consumed, entry_bytes, consumed)) return false;
        if (consumed > h.checkpoint_bytes) return false;
        if (reserve) {
            c.host_ticket = reserve(static_cast<size_t>(payload), tails);
            // Propagate a resource failure, not a corrupt-file result: keep
            // this entry indexed for the next, less constrained request.
            if (!c.host_ticket) throw std::runtime_error("Insufficient host budget for disk checkpoint");
        }
        c.tail_rope.reserve(tails);
        for (uint32_t j = 0; j < tails; ++j) {
            TailRecord bytes{};
            if (!read(bytes)) return false;
            std::span<const uint8_t> b(bytes);
            const auto block = std::bit_cast<int32_t>(take<uint32_t>(b));
            const auto offset = std::bit_cast<int32_t>(take<uint32_t>(b));
            const auto explicit_positions = take<uint32_t>(b);
            if (block < -1 || explicit_positions > 1) return false;
            c.tail_rope.push_back({block, offset, explicit_positions});
        }
        c.payload.resize(static_cast<size_t>(payload));
        if (!read(c.payload)) return false;
        candidate.push_back(std::move(c));
    }
    if (consumed != h.checkpoint_bytes) return false;
    std::vector<uint8_t> page(static_cast<size_t>(h.page_bytes));
    for (uint32_t i = 0; i < h.pages; ++i) if (!read(page) || !consume(page)) return false;
    std::array<uint8_t, kFooter.size()> footer{};
    std::array<uint8_t, 4> crc{};
    if (!read(footer) || footer != kFooter || !read_raw(crc) || !eof()) return false;
    std::span<const uint8_t> c(crc);
    if (sum.value() != take<uint32_t>(c)) return false;
    checkpoints = std::move(candidate);
    return true;
}

void KvDiskCache::mark_used(const std::filesystem::path& file) {
    std::error_code ec;
    std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now(), ec);
}

void KvDiskCache::forget(const std::filesystem::path& file) {
    std::erase_if(entries_, [&](const auto& e) { return e.path == file; });
}

void KvDiskCache::trim() {
    struct File {
        std::filesystem::file_time_type modified;
        std::filesystem::path path;
        uint64_t bytes;
    };
    std::vector<File> files;
    uint64_t total = 0;
    std::error_code scan_error;
    for (std::filesystem::directory_iterator it(directory_, scan_error), end; !scan_error && it != end;
         it.increment(scan_error)) {
        std::error_code ec;
        if (!it->is_regular_file(ec) || it->is_symlink(ec) || ec) continue;
        const auto name = it->path().filename().string();
        if (name.size() != 27 || !name.starts_with("conv_") || !name.ends_with(".frtkv") ||
            !std::ranges::all_of(std::string_view(name).substr(5, 16), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            })) continue;
        const auto bytes = it->file_size(ec);
        if (ec) continue;
        const auto modified = it->last_write_time(ec);
        if (ec) continue;
        files.push_back({modified, it->path(), bytes});
        total = bytes > std::numeric_limits<uint64_t>::max() - total ? std::numeric_limits<uint64_t>::max()
                                                                     : total + bytes;
    }
    std::ranges::sort(files, {}, &File::modified);
    for (const auto& file : files) {
        if (total <= budget_) break;
        std::error_code ec;
        if (std::filesystem::remove(file.path, ec)) {
            total -= file.bytes;
            forget(file.path);
        }
    }
}

}  // namespace fusionrt
