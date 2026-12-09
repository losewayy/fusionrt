#include "artifact_store.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fusionrt::cuda_jit {
namespace {

constexpr unsigned int constants[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};
static_assert(sizeof(unsigned int) == 4);
constexpr std::array<unsigned char, 8> magic{'F', 'R', 'T', 'J', 'I', 'T', 1, 0};
constexpr size_t max_image = 64 * 1024 * 1024;
constexpr size_t header_size = magic.size() + 1 + 8 + 2 * Digest{}.size();

std::filesystem::path cache_file(const std::filesystem::path& dir, const Digest& key, ImageKind kind) {
    return dir / (hex(key) + (kind == ImageKind::cubin ? ".cubin" : ".ptx"));
}

class ArtifactReader {
public:
    explicit ArtifactReader(const std::filesystem::path& path) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        BY_HANDLE_FILE_INFORMATION info{};
        if (file_ != INVALID_HANDLE_VALUE && GetFileType(file_) == FILE_TYPE_DISK &&
            GetFileInformationByHandle(file_, &info) &&
            !(info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))
            size_ = (uint64_t{info.nFileSizeHigh} << 32) | info.nFileSizeLow;
#else
        file_ = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        struct stat info{};
        if (file_ >= 0 && fstat(file_, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0)
            size_ = static_cast<uint64_t>(info.st_size);
#endif
    }

    ~ArtifactReader() {
#ifdef _WIN32
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
        if (file_ >= 0) close(file_);
#endif
    }
    ArtifactReader(const ArtifactReader&) = delete;
    ArtifactReader& operator=(const ArtifactReader&) = delete;

    uint64_t size() const { return size_; }

    bool read(std::span<unsigned char> bytes) {
        while (!bytes.empty()) {
#ifdef _WIN32
            DWORD count = 0;
            if (!ReadFile(file_, bytes.data(), static_cast<DWORD>(bytes.size()), &count, nullptr)) return false;
#else
            const auto count = ::read(file_, bytes.data(), bytes.size());
            if (count < 0 && errno == EINTR) continue;
#endif
            if (count <= 0) return false;
            bytes = bytes.subspan(static_cast<size_t>(count));
        }
        return true;
    }

private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int file_ = -1;
#endif
    uint64_t size_ = 0;
};

std::string temporary_suffix() {
    static std::atomic<uint64_t> sequence{0};
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    return ".tmp." + std::to_string(pid) + "." +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "." +
           std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
}

} // namespace

Digest sha256(std::span<const unsigned char> bytes) {
    std::array<unsigned int, 8> state{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    const auto compress = [&](const unsigned char* block) {
        unsigned int w[64];
        for (int i = 0; i < 16; ++i) {
            const auto* p = block + i * 4;
            w[i] = (unsigned(p[0]) << 24) | (unsigned(p[1]) << 16) | (unsigned(p[2]) << 8) | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const auto a = w[i - 15], b = w[i - 2];
            const auto s0 = std::rotr(a, 7) ^ std::rotr(a, 18) ^ (a >> 3);
            const auto s1 = std::rotr(b, 17) ^ std::rotr(b, 19) ^ (b >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (int i = 0; i < 64; ++i) {
            const auto s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const auto s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const auto t1 = h + s1 + ((e & f) ^ (~e & g)) + constants[i] + w[i];
            const auto t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        const unsigned int result[]{a, b, c, d, e, f, g, h};
        for (int i = 0; i < 8; ++i) state[i] += result[i];
    };
    const uint64_t bits = static_cast<uint64_t>(bytes.size()) * 8;
    while (bytes.size() >= 64) {
        compress(bytes.data());
        bytes = bytes.subspan(64);
    }
    std::array<unsigned char, 64> tail{};
    std::copy(bytes.begin(), bytes.end(), tail.begin());
    tail[bytes.size()] = 0x80;
    if (bytes.size() >= 56) {
        compress(tail.data());
        tail.fill(0);
    }
    for (int i = 0; i < 8; ++i) tail[63 - i] = static_cast<unsigned char>(bits >> (8 * i));
    compress(tail.data());
    Digest digest{};
    for (size_t i = 0; i < digest.size(); ++i)
        digest[i] = static_cast<unsigned char>(state[i / 4] >> (24 - 8 * (i % 4)));
    return digest;
}

Digest sha256(std::string_view text) {
    return sha256({reinterpret_cast<const unsigned char*>(text.data()), text.size()});
}

std::string hex(const Digest& digest) {
    std::string out;
    out.reserve(2 * digest.size());
    constexpr char digits[] = "0123456789abcdef";
    for (const auto byte : digest) {
        out += digits[byte >> 4];
        out += digits[byte & 15];
    }
    return out;
}

std::filesystem::path default_cache_dir() {
#ifdef _WIN32
    if (const auto* override_dir = _wgetenv(L"FUSIONRT_JIT_CACHE_DIR"); override_dir && *override_dir)
        return override_dir;
    if (const auto* local = _wgetenv(L"LOCALAPPDATA"); local && *local)
        return std::filesystem::path(local) / "fusionrt" / "cubin_cache";
#else
    if (const auto* override_dir = std::getenv("FUSIONRT_JIT_CACHE_DIR"); override_dir && *override_dir)
        return override_dir;
    if (const auto* local = std::getenv("XDG_CACHE_HOME"); local && *local)
        return std::filesystem::path(local) / "fusionrt" / "cubin_cache";
    if (const auto* home = std::getenv("HOME"); home && *home)
        return std::filesystem::path(home) / ".cache" / "fusionrt" / "cubin_cache";
#endif
    return {};
}

std::optional<Image> read_artifact(const std::filesystem::path& dir, const Digest& key, ImageKind kind) {
    if (dir.empty()) return std::nullopt;
    ArtifactReader in(cache_file(dir, key, kind));
    if (in.size() <= header_size || in.size() > header_size + max_image) return std::nullopt;
    std::array<unsigned char, header_size> header{};
    if (!in.read(header) ||
        !std::equal(magic.begin(), magic.end(), header.begin()) ||
        header[8] != static_cast<unsigned char>(kind) ||
        !std::equal(key.begin(), key.end(), header.begin() + 17)) return std::nullopt;
    uint64_t size = 0;
    for (int i = 0; i < 8; ++i) size |= uint64_t{header[9 + i]} << (8 * i);
    if (size != in.size() - header_size) return std::nullopt;
    Image image{kind, std::vector<unsigned char>(static_cast<size_t>(size))};
    if (!in.read(image.bytes)) return std::nullopt;
    const auto digest = sha256(image.bytes);
    if (!std::equal(digest.begin(), digest.end(), header.begin() + 49)) return std::nullopt;
    if (kind == ImageKind::ptx && image.bytes.back() != 0) return std::nullopt;
    return image;
}

void write_artifact(const std::filesystem::path& dir, const Digest& key, const Image& image) {
    if (dir.empty() || image.bytes.empty() || image.bytes.size() > max_image) return;
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) return;
    const auto path = cache_file(dir, key, image.kind);
    auto temp = path;
    temp += temporary_suffix();
    std::array<unsigned char, header_size> header{};
    std::copy(magic.begin(), magic.end(), header.begin());
    header[8] = static_cast<unsigned char>(image.kind);
    for (int i = 0; i < 8; ++i) header[9 + i] = static_cast<unsigned char>(uint64_t{image.bytes.size()} >> (8 * i));
    std::copy(key.begin(), key.end(), header.begin() + 17);
    const auto digest = sha256(image.bytes);
    std::copy(digest.begin(), digest.end(), header.begin() + 49);
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()), header.size());
    out.write(reinterpret_cast<const char*>(image.bytes.data()), image.bytes.size());
    out.close();
    if (out) {
#ifdef _WIN32
        for (const DWORD backoff : {0u, 1u, 2u, 4u, 8u}) {
            if (backoff) {
                Sleep(backoff);
                // Another publisher may already have completed the replacement.
                if (read_artifact(dir, key, image.kind)) break;
            }
            if (MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) return;
            const auto reason = GetLastError();
            if (reason != ERROR_SHARING_VIOLATION && reason != ERROR_LOCK_VIOLATION &&
                reason != ERROR_ACCESS_DENIED) break;
        }
#else
        std::filesystem::rename(temp, path, error);
        if (!error) return;
#endif
    }
    std::filesystem::remove(temp, error);
}

} // namespace fusionrt::cuda_jit
