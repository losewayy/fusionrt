#include "fusionrt/image.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <objbase.h>
#include <wincodec.h>
#endif

namespace fusionrt {
namespace {

constexpr size_t max_encoded = 32 * 1024 * 1024;
using Bytes = std::span<const uint8_t>;

[[noreturn]] void invalid(const char* message) { throw std::invalid_argument(message); }

void validate_dimensions(int64_t width, int64_t height) {
    if (width < 1 || height < 1 || width > 16384 || height > 16384 || width * height > 32LL * 1024 * 1024)
        invalid("Image dimensions exceed the supported limit");
}

Image image(int64_t width, int64_t height) {
    validate_dimensions(width, height);
    return {static_cast<int>(width), static_cast<int>(height), std::vector<uint8_t>(static_cast<size_t>(width * height) * 3)};
}

std::pair<int, int> capped_size(int width, int height) {
    constexpr int max_side = 4096;
    constexpr int64_t max_pixels = 8LL * 1024 * 1024;
    const int64_t pixels = static_cast<int64_t>(width) * height;
    double scale = 1.0;
    if (width > max_side) scale = std::min(scale, static_cast<double>(max_side) / width);
    if (height > max_side) scale = std::min(scale, static_cast<double>(max_side) / height);
    if (pixels > max_pixels) scale = std::min(scale, std::sqrt(static_cast<double>(max_pixels) / pixels));
    return {std::max(1, static_cast<int>(std::floor(width * scale))),
            std::max(1, static_cast<int>(std::floor(height * scale)))};
}

uint32_t integer(Bytes b, size_t offset, size_t count, bool little = false) {
    if (offset > b.size() || count > b.size() - offset) invalid("Truncated image header");
    uint32_t n = 0;
    for (size_t i = 0; i < count; ++i) n = (n << 8) | b[offset + (little ? count - i - 1 : i)];
    return n;
}

Image pnm(Bytes b) {
    const bool gray = b[1] == '2' || b[1] == '5';
    const bool ascii = b[1] == '2' || b[1] == '3';
    size_t pos = 2;
    auto number = [&]() {
        while (pos < b.size()) {
            if (std::isspace(b[pos])) ++pos;
            else if (b[pos] == '#') while (pos < b.size() && b[pos] != '\n') ++pos;
            else break;
        }
        if (pos == b.size() || b[pos] < '0' || b[pos] > '9') invalid("Invalid PPM/PGM header or sample");
        int n = 0;
        while (pos < b.size() && b[pos] >= '0' && b[pos] <= '9') {
            if (n > 65535) invalid("PPM/PGM number too large");
            n = n * 10 + b[pos++] - '0';
        }
        return n;
    };
    const int w = number(), h = number(), max_sample = number();
    validate_dimensions(w, h);
    if (max_sample < 1 || max_sample > 65535) invalid("Invalid PPM/PGM sample range");
    const size_t sample_bytes = max_sample > 255 ? 2 : 1;
    if (!ascii) {
        if (pos >= b.size() || !std::isspace(b[pos])) invalid("Missing PPM/PGM raster delimiter");
        ++pos;
        const size_t need = static_cast<size_t>(w) * h * (gray ? 1 : 3) * sample_bytes;
        if (need > b.size() - pos) invalid("Truncated PPM/PGM raster");
    }
    const auto [width, height] = capped_size(w, h);
    auto out = image(width, height);
    auto sample = [&]() {
        const int v = ascii ? number() : static_cast<int>(integer(b, pos, sample_bytes));
        if (!ascii) pos += sample_bytes;
        if (v > max_sample) invalid("PPM/PGM sample exceeds its range");
        return static_cast<uint8_t>((v * 255 + max_sample / 2) / max_sample);
    };
    int out_y = 0;
    for (int y = 0; y < h; ++y) {
        const bool keep_row = out_y < height && out_y * h / height == y;
        int out_x = 0;
        for (int x = 0; x < w; ++x) {
            const auto r = sample();
            const auto g = gray ? r : sample();
            const auto b = gray ? r : sample();
            if (keep_row && out_x < width && out_x * w / width == x) {
                const size_t offset = (static_cast<size_t>(out_y) * width + out_x++) * 3;
                out.rgb[offset] = r;
                out.rgb[offset + 1] = g;
                out.rgb[offset + 2] = b;
            }
        }
        if (keep_row) ++out_y;
    }
    return out;
}

Image bmp(Bytes b) {
    auto le = [&](size_t offset, size_t count) { return integer(b, offset, count, true); };
    const size_t offset = le(10, 4), dib = le(14, 4);
    const int w = std::bit_cast<int32_t>(le(18, 4)), h = std::bit_cast<int32_t>(le(22, 4));
    const auto bpp = le(28, 2);
    if (dib < 40 || offset > b.size() || offset < 14 || dib > offset - 14 ||
        le(26, 2) != 1 || le(30, 4) != 0 || (bpp != 24 && bpp != 32))
        invalid("Expected an uncompressed 24-bit or 32-bit BMP");
    const int64_t source_height = h < 0 ? -static_cast<int64_t>(h) : h;
    validate_dimensions(w, source_height);
    const size_t pixel = bpp / 8, stride = (w * pixel + 3) & ~size_t{3};
    if (stride * source_height > b.size() - offset) invalid("Truncated BMP raster");
    const auto [width, height] = capped_size(w, static_cast<int>(source_height));
    auto out = image(width, height);
    for (int y = 0; y < height; ++y) {
        const auto sy = y * source_height / height;
        const auto* src = b.data() + offset + stride * (h < 0 ? sy : source_height - 1 - sy);
        auto* dst = out.rgb.data() + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x, dst += 3) {
            const auto* source_pixel = src + (x * w / width) * pixel;
            dst[0] = source_pixel[2];
            dst[1] = source_pixel[1];
            dst[2] = source_pixel[0];
        }
    }
    return out;
}

class Bits {
    Bytes bytes_;
    size_t pos_ = 0;
public:
    explicit Bits(Bytes bytes) : bytes_(bytes) {}
    unsigned get(unsigned n) {
        if (n > bytes_.size() * 8 - pos_) invalid("Truncated PNG deflate stream");
        unsigned value = 0;
        for (unsigned i = 0; i < n; ++i, ++pos_) value |= ((bytes_[pos_ / 8] >> (pos_ % 8)) & 1u) << i;
        return value;
    }
    void align() { pos_ = (pos_ + 7) & ~size_t{7}; }
    bool at_end() const { return (pos_ + 7) / 8 == bytes_.size(); }
};

struct Huffman {
    std::array<unsigned, 16> count{}, first{}, offset{};
    std::vector<unsigned> symbols;
    explicit Huffman(Bytes lengths, bool code_lengths = false) : symbols(lengths.size()) {
        for (auto len : lengths) {
            if (len > 15) invalid("Invalid PNG Huffman length");
            if (len) ++count[len];
        }
        for (unsigned len = 1; len <= 15; ++len) {
            first[len] = (first[len - 1] + count[len - 1]) * 2;
            if (first[len] + count[len] > (1u << len)) invalid("Oversubscribed PNG Huffman tree");
            offset[len] = offset[len - 1] + count[len - 1];
        }
        const unsigned used = offset[15] + count[15];
        if (first[15] + count[15] != (1u << 15) &&
            (code_lengths || (used != 0 && !(used == 1 && count[1] == 1))))
            invalid("Incomplete PNG Huffman tree");
        auto next = offset;
        for (unsigned s = 0; s < lengths.size(); ++s) if (lengths[s]) symbols[next[lengths[s]]++] = s;
    }
    unsigned read(Bits& bits) const {
        unsigned code = 0;
        for (unsigned len = 1; len <= 15; ++len) {
            code = code * 2 + bits.get(1);
            if (code >= first[len] && code - first[len] < count[len]) return symbols[offset[len] + code - first[len]];
        }
        invalid("Invalid PNG Huffman code");
    }
};

void inflate(Bytes b, size_t expected, auto emit) {
    if (b.size() < 6 || (b[0] & 15) != 8 || (b[0] >> 4) > 7 || (b[1] & 32) ||
        (b[0] * 256 + b[1]) % 31 != 0) invalid("Invalid PNG zlib header");
    Bits bits(b.subspan(2, b.size() - 6));
    std::array<uint8_t, 32768> history;
    const unsigned window = 1u << ((b[0] >> 4) + 8);
    const unsigned window_mask = window - 1;
    size_t produced = 0;
    unsigned a = 1, c = 0;
    auto append = [&](unsigned v) {
        if (produced == expected) invalid("PNG deflate stream exceeds image dimensions");
        history[produced++ & window_mask] = static_cast<uint8_t>(v);
        a += v;
        if (a >= 65521) a -= 65521;
        c += a;
        if (c >= 65521) c -= 65521;
        emit(static_cast<uint8_t>(v));
    };
    bool final;
    do {
        final = bits.get(1) != 0;
        const auto type = bits.get(2);
        if (type == 0) {
            bits.align();
            const auto n = bits.get(16);
            if ((n ^ bits.get(16)) != 65535) invalid("Invalid PNG stored deflate block");
            for (unsigned i = 0; i < n; ++i) append(bits.get(8));
            continue;
        }
        std::vector<uint8_t> ll(288), dd(32, 5);
        if (type == 1) {
            for (unsigned i = 0; i < ll.size(); ++i) ll[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        } else if (type == 2) {
            const unsigned nl = bits.get(5) + 257, nd = bits.get(5) + 1, nc = bits.get(4) + 4;
            if (nl > 286) invalid("Invalid PNG Huffman literal count");
            constexpr std::array<unsigned, 19> order{16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
            std::array<uint8_t, 19> lengths{};
            for (unsigned i = 0; i < nc; ++i) lengths[order[i]] = static_cast<uint8_t>(bits.get(3));
            const Huffman code(lengths, true);
            std::vector<uint8_t> all;
            while (all.size() < nl + nd) {
                const auto s = code.read(bits);
                if (s < 16) all.push_back(static_cast<uint8_t>(s));
                else {
                    if (s == 16 && all.empty()) invalid("Invalid PNG Huffman repetition");
                    const unsigned n = s == 16 ? bits.get(2) + 3 : s == 17 ? bits.get(3) + 3 : bits.get(7) + 11;
                    const uint8_t v = s == 16 ? all.back() : 0;
                    if (n > nl + nd - all.size()) invalid("PNG Huffman lengths overflow");
                    all.insert(all.end(), n, v);
                }
            }
            ll.assign(all.begin(), all.begin() + nl);
            dd.assign(all.begin() + nl, all.end());
        } else invalid("Unsupported PNG deflate block");
        if (!ll[256]) invalid("PNG deflate block has no end code");
        const Huffman literal(ll), distance(dd);
        for (;;) {
            const unsigned s = literal.read(bits);
            if (s < 256) { append(s); continue; }
            if (s == 256) break;
            if (s > 285) invalid("Invalid PNG deflate length");
            const unsigned l = s - 257, extra = l < 8 || l == 28 ? 0 : l / 4 - 1;
            const unsigned len = (l == 28 ? 258 : l < 8 ? l + 3 : ((4 + l % 4) << extra) + 3) + bits.get(extra);
            const unsigned d = distance.read(bits);
            if (d > 29) invalid("Invalid PNG deflate distance");
            const unsigned de = d < 2 ? 0 : d / 2 - 1;
            const unsigned dist = (d < 4 ? d + 1 : ((2 + d % 2) << de) + 1) + bits.get(de);
            if (dist > produced || dist > window) invalid("Invalid PNG deflate back-reference");
            for (unsigned i = 0; i < len; ++i) append(history[(produced - dist) & window_mask]);
        }
    } while (!final);
    if (produced != expected || !bits.at_end()) invalid("Incorrect PNG raster length");
    if ((c << 16 | a) != integer(b, b.size() - 4, 4)) invalid("Incorrect PNG zlib checksum");
}

uint32_t crc(Bytes bytes) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> t{};
        for (unsigned i = 0; i < t.size(); ++i) {
            uint32_t n = i;
            for (int j = 0; j < 8; ++j) n = (n >> 1) ^ ((n & 1) ? 0xedb88320u : 0);
            t[i] = n;
        }
        return t;
    }();
    uint32_t n = 0xffffffffu;
    for (auto b : bytes) n = (n >> 8) ^ table[(n ^ b) & 255];
    return ~n;
}

std::optional<Image> png(Bytes b) {
    std::vector<uint8_t> compressed, palette;
    int width = 0, height = 0, channels = 0, color = -1, depth = 0;
    bool interlaced = false, seen_idat = false, closed_idat = false, seen_trns = false, finished = false;
    for (size_t p = 8; p < b.size();) {
        if (b.size() - p < 12) invalid("Truncated PNG chunk");
        const size_t n = integer(b, p, 4);
        if (n > 0x7fffffffu) invalid("Invalid PNG chunk length");
        if (n > b.size() - p - 12) invalid("Truncated PNG chunk data");
        const std::string_view type(reinterpret_cast<const char*>(b.data() + p + 4), 4);
        const auto upper = [](char c) { return c >= 'A' && c <= 'Z'; };
        if (!upper(type[2]) || !std::ranges::all_of(type, [&](char c) { return upper(c) || (c >= 'a' && c <= 'z'); }))
            invalid("Invalid PNG chunk type");
        const auto data = b.subspan(p + 8, n);
        if (crc(b.subspan(p + 4, n + 4)) != integer(b, p + 8 + n, 4)) invalid("Incorrect PNG chunk checksum");
        if (seen_idat && type != "IDAT") closed_idat = true;
        if (type == "IHDR") {
            if (p != 8 || n != 13 || data[10] || data[11] || data[12] > 1) invalid("Invalid PNG IHDR");
            depth = data[8];
            color = data[9];
            const bool low_depth = depth == 1 || depth == 2 || depth == 4;
            channels = color == 0 || color == 3 ? 1 : color == 2 ? 3 : color == 4 ? 2 : color == 6 ? 4 : 0;
            if (!channels || !(depth == 8 || (depth == 16 && color != 3) || (low_depth && (color == 0 || color == 3))))
                invalid("Invalid PNG color type or bit depth");
            const auto w = integer(data, 0, 4), h = integer(data, 4, 4);
            validate_dimensions(w, h);
            width = static_cast<int>(w);
            height = static_cast<int>(h);
            interlaced = data[12] == 1;
        } else if (!channels) invalid("PNG is missing IHDR");
        else if (type == "IDAT") {
            if (closed_idat || (color == 3 && palette.empty())) invalid("Invalid PNG IDAT order");
            seen_idat = true;
            compressed.insert(compressed.end(), data.begin(), data.end());
        } else if (type == "PLTE") {
            if (n == 0 || n % 3 != 0 || n > 768 || seen_idat || seen_trns || !palette.empty() || color == 0 || color == 4 ||
                (color == 3 && n / 3 > (1u << depth))) invalid("Invalid PNG palette");
            palette.assign(data.begin(), data.end());
        } else if (type == "tRNS") {
            if (seen_trns || seen_idat || !((color == 0 && n == 2) || (color == 2 && n == 6) ||
                (color == 3 && n > 0 && n <= palette.size() / 3))) invalid("Invalid PNG transparency chunk");
            seen_trns = true;
        } else if (type == "IEND") {
            if (n != 0 || p + 12 != b.size()) invalid("Invalid PNG end chunk");
            finished = true;
            break;
        } else if (upper(type.front())) invalid("Unknown PNG critical chunk");
        p += n + 12;
    }
    if (!finished || compressed.empty()) invalid("Incomplete PNG image");

    struct Pass { size_t width, height, stride; };
    std::vector<Pass> passes;
    size_t expected = 0;
    const int bits_per_pixel = channels * depth;
    const size_t filter_bpp = (bits_per_pixel + 7) / 8;
    auto add_pass = [&](int x, int y, int dx, int dy) {
        if (x >= width || y >= height) return;
        const size_t w = (width - x + dx - 1) / dx, h = (height - y + dy - 1) / dy;
        const size_t stride = (w * bits_per_pixel + 7) / 8;
        passes.push_back({w, h, stride});
        expected += (stride + 1) * h;
    };
    if (interlaced) {
        // Adam7 passes have independent scanline filters and omit empty passes.
        add_pass(0, 0, 8, 8);
        add_pass(4, 0, 8, 8);
        add_pass(0, 4, 4, 8);
        add_pass(2, 0, 4, 4);
        add_pass(0, 2, 2, 4);
        add_pass(1, 0, 2, 2);
        add_pass(0, 1, 1, 2);
    } else add_pass(0, 0, 1, 1);

    std::optional<Image> out;
    if (!interlaced && depth == 8) {
        const auto [w, h] = capped_size(width, height);
        out = image(w, h);
    }
    // Validate even unsupported rasters before WIC sees them, without retaining a full decoded raster.
    std::vector<uint8_t> row(static_cast<size_t>(width) * filter_bpp), previous(row.size());
    size_t pass_index = 0, column = 0, y = 0;
    int filter = 0, output_y = 0;
    inflate(compressed, expected, [&](uint8_t byte) {
        const auto& pass = passes[pass_index];
        if (column++ == 0) {
            filter = byte;
            if (filter > 4) invalid("Invalid PNG scanline filter");
            return;
        }
        const size_t x = column - 2;
        if (out || color == 3) {
            const int a = x >= filter_bpp ? row[x - filter_bpp] : 0;
            const int b = y ? previous[x] : 0;
            const int c = y && x >= filter_bpp ? previous[x - filter_bpp] : 0;
            const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
            const int add = filter == 0 ? 0 : filter == 1 ? a : filter == 2 ? b :
                            filter == 3 ? (a + b) / 2 : pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
            row[x] = static_cast<uint8_t>(byte + add);
        }
        if (column <= pass.stride) return;
        if (color == 3) {
            for (size_t pixel = 0; pixel < pass.width; ++pixel) {
                const size_t bit = pixel * depth;
                const unsigned index = (row[bit / 8] >> (8 - depth - bit % 8)) & ((1u << depth) - 1);
                if (index >= palette.size() / 3) invalid("PNG palette index out of range");
            }
        }
        if (out && output_y < out->height && static_cast<size_t>(output_y) * height / out->height == y) {
            auto* dst = out->rgb.data() + static_cast<size_t>(output_y++) * out->width * 3;
            for (int pixel = 0; pixel < out->width; ++pixel, dst += 3) {
                const auto* src = row.data() + static_cast<size_t>(pixel) * width / out->width * channels;
                if (color == 3) src = palette.data() + *src * 3;
                if (color == 0 || color == 4) std::fill_n(dst, 3, *src);
                else std::copy_n(src, 3, dst);
            }
        }
        row.swap(previous);
        column = 0;
        if (++y == pass.height) { ++pass_index; y = 0; }
    });
    return out;
}

#ifdef _WIN32
template<class T>
struct ComPtr {
    T* p = nullptr;
    ~ComPtr() { if (p) p->Release(); }
    T** put() { return &p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

WICBitmapTransformOptions image_orientation(IWICBitmapFrameDecode* frame) {
    ComPtr<IWICMetadataQueryReader> reader;
    if (FAILED(frame->GetMetadataQueryReader(reader.put()))) return WICBitmapTransformRotate0;
    // EXIF orientation (IFD tag 274) lives under APP1 in JPEG and directly
    // under the frame in TIFF. Missing and unknown values keep the raster.
    for (const auto path : {L"/app1/ifd/{ushort=274}", L"/ifd/{ushort=274}"}) {
        PROPVARIANT value{};
        const auto hr = reader->GetMetadataByName(path, &value);
        const auto tag = SUCCEEDED(hr) && value.vt == VT_UI2 ? value.uiVal : 0;
        PropVariantClear(&value);
        switch (tag) {
        case 2: return WICBitmapTransformFlipHorizontal;
        case 3: return WICBitmapTransformRotate180;
        case 4: return WICBitmapTransformFlipVertical;
        // WIC applies the flip before the clockwise rotation.
        case 5: return static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate90 | WICBitmapTransformFlipVertical);
        case 6: return WICBitmapTransformRotate90;
        case 7: return static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate90 | WICBitmapTransformFlipHorizontal);
        case 8: return WICBitmapTransformRotate270;
        }
    }
    return WICBitmapTransformRotate0;
}

std::optional<Image> decode_wic(Bytes bytes) {
    if (bytes.size() > static_cast<size_t>(UINT32_MAX)) return std::nullopt;
    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool com_owned = (co_hr == S_OK || co_hr == S_FALSE);
    if (FAILED(co_hr) && co_hr != RPC_E_CHANGED_MODE) return std::nullopt;
    struct ComGuard {
        bool owned;
        ~ComGuard() { if (owned) CoUninitialize(); }
    } guard{com_owned};

    ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(factory.put())))) return std::nullopt;
    ComPtr<IWICStream> stream;
    if (FAILED(factory->CreateStream(stream.put()))) return std::nullopt;
    if (FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()),
                                            static_cast<DWORD>(bytes.size())))) return std::nullopt;
    ComPtr<IWICBitmapDecoder> decoder;
    if (FAILED(factory->CreateDecoderFromStream(stream.p, nullptr, WICDecodeMetadataCacheOnLoad,
                                                decoder.put()))) return std::nullopt;
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(decoder->GetFrame(0, frame.put()))) return std::nullopt;
    UINT w = 0, h = 0;
    if (FAILED(frame->GetSize(&w, &h))) return std::nullopt;
    validate_dimensions(w, h);

    IWICBitmapSource* source = frame.p;
    ComPtr<IWICBitmapScaler> scaler;
    const auto [scaled_width, scaled_height] = capped_size(static_cast<int>(w), static_cast<int>(h));
    const auto scaled_w = static_cast<UINT>(scaled_width), scaled_h = static_cast<UINT>(scaled_height);
    if (w != scaled_w || h != scaled_h) {
        if (FAILED(factory->CreateBitmapScaler(scaler.put())) ||
            FAILED(scaler->Initialize(source, scaled_w, scaled_h, WICBitmapInterpolationModeFant)))
            invalid("Could not scale image with WIC");
        source = scaler.p;
        w = scaled_w;
        h = scaled_h;
    }
    ComPtr<IWICBitmapFlipRotator> oriented;
    if (const auto transform = image_orientation(frame.p); transform != WICBitmapTransformRotate0) {
        if (FAILED(factory->CreateBitmapFlipRotator(oriented.put())) ||
            FAILED(oriented->Initialize(source, transform)) || FAILED(oriented->GetSize(&w, &h)))
            invalid("Could not apply image orientation with WIC");
        source = oriented.p;
    }
    ComPtr<IWICFormatConverter> conv;
    if (FAILED(factory->CreateFormatConverter(conv.put()))) return std::nullopt;
    if (FAILED(conv->Initialize(source, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                                nullptr, 0.0, WICBitmapPaletteTypeCustom))) return std::nullopt;
    Image out{static_cast<int>(w), static_cast<int>(h), std::vector<uint8_t>(static_cast<size_t>(w) * h * 3)};
    const UINT stride = w * 3;
    if (FAILED(conv->CopyPixels(nullptr, stride, static_cast<UINT>(out.rgb.size()), out.rgb.data())))
        return std::nullopt;
    return out;
}
#endif

}  // namespace

Image decode_image(Bytes bytes) {
    constexpr std::array<uint8_t, 8> png_signature{137,80,78,71,13,10,26,10};
    if (bytes.size() < 2 || bytes.size() > max_encoded) invalid("Empty or oversized image");
    const auto png_prefix_size = std::min(bytes.size(), png_signature.size());
    if (std::equal(bytes.begin(), bytes.begin() + png_prefix_size, png_signature.begin())) {
        if (bytes.size() < png_signature.size()) invalid("Truncated PNG signature");
        if (auto decoded = png(bytes)) return std::move(*decoded);
#ifdef _WIN32
        if (auto wic = decode_wic(bytes)) return std::move(*wic);
#endif
        invalid("Unsupported PNG bit depth or interlacing");
    }
    if (bytes[0] == 'B' && bytes[1] == 'M') return bmp(bytes);
    if (bytes[0] == 'P' && (bytes[1] == '2' || bytes[1] == '3' || bytes[1] == '5' || bytes[1] == '6'))
        return pnm(bytes);
#ifdef _WIN32
    if (auto wic = decode_wic(bytes)) return std::move(*wic);
    invalid("Unsupported image format (expected PNG, BMP, PPM, PGM or an installed WIC codec such as JPEG)");
#else
    invalid("Unsupported image format (expected non-interlaced 8-bit PNG, uncompressed BMP, PPM or PGM)");
#endif
}

Image decode_image_base64(std::string_view payload) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (payload.empty() || payload.size() % 4 != 0 || payload.size() > 4 * ((max_encoded + 2) / 3))
        invalid("Invalid or oversized image base64");
    std::vector<uint8_t> decoded;
    decoded.reserve(payload.size() / 4 * 3);
    for (size_t i = 0; i < payload.size(); i += 4) {
        const bool p2 = payload[i + 2] == '=', p3 = payload[i + 3] == '=';
        if ((p2 && !p3) || ((p2 || p3) && i + 4 != payload.size())) invalid("Invalid image base64 padding");
        uint32_t bits = 0;
        for (size_t j = 0; j < 4; ++j) {
            const auto n = (j == 2 && p2) || (j == 3 && p3) ? 0 : alphabet.find(payload[i + j]);
            if (n == std::string_view::npos) invalid("Invalid image base64 character");
            bits = (bits << 6) | static_cast<uint32_t>(n);
        }
        if ((p2 && (bits & 0xffffu)) || (p3 && !p2 && (bits & 0xffu))) invalid("Invalid image base64 trailing bits");
        decoded.push_back(static_cast<uint8_t>(bits >> 16));
        if (!p2) decoded.push_back(static_cast<uint8_t>(bits >> 8));
        if (!p3) decoded.push_back(static_cast<uint8_t>(bits));
    }
    return decode_image(decoded);
}

Image decode_image_data_uri(std::string_view uri) {
    const auto comma = uri.find(',');
    if (!uri.starts_with("data:image/") || comma == std::string_view::npos || !uri.substr(0, comma).ends_with(";base64"))
        invalid("Expected an image data URI with base64 encoding");
    return decode_image_base64(uri.substr(comma + 1));
}

Image load_image(const std::string& path) {
    std::ifstream in(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary | std::ios::ate);
    const auto n = in.tellg();
    if (n <= 0 || static_cast<uint64_t>(n) > max_encoded) invalid("Cannot open image or image file is oversized");
    std::vector<uint8_t> bytes(static_cast<size_t>(n));
    if (!in.seekg(0).read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        invalid("Could not read image file");
    return decode_image(bytes);
}

}  // namespace fusionrt
