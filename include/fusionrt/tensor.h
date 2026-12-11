#pragma once

#include "fusionrt/types.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace fusionrt {

inline int64_t checked_product(std::span<const int64_t> dims, bool allow_empty = false) {
    bool empty = false;
    for (const auto dim : dims) {
        if (dim < 0 || (!allow_empty && dim == 0)) throw std::invalid_argument("Invalid extent");
        empty |= dim == 0;
    }
    if (empty) return 0;
    int64_t product = 1;
    for (const auto dim : dims) {
        if (product > std::numeric_limits<int64_t>::max() / dim) throw std::overflow_error("Shape product overflow");
        product *= dim;
    }
    return product;
}

struct Tensor {
    int ndim = 0;
    std::array<int64_t, 4> shape{1, 1, 1, 1};
    std::array<int64_t, 4> stride{0, 0, 0, 0};  // in elements (for block-quantized, innermost is element stride 1)
    DType dtype = DType::F32;
    Backend backend = Backend::CPU;
    void* data = nullptr;        // CPU host ptr or CUDA device ptr
    uint64_t vk_buffer = 0;      // VkBuffer cast as uint64_t
    uint64_t vk_offset = 0;      // byte offset into VkBuffer
    size_t byte_offset = 0;      // byte offset on CPU/CUDA base pointer
    std::string name;
    float codec_tile_scale = 1.0f;
    const void* mxfp4_panel = nullptr;  // Optional native CUDA layout for the entire matrix.
    int hadamard_block = 0;
    const int8_t* hadamard_signs = nullptr;  // Device vector on uploaded rotated weights.
    int hadamard_head_dim = 0, hadamard_key_heads = 0;

    Tensor() = default;

    static Tensor make_contiguous(std::initializer_list<int64_t> dims, DType dt, Backend b, void* ptr = nullptr) {
        return from_dims(dims, dt, b, ptr);
    }

    static Tensor from_shape(const std::vector<int64_t>& dims, DType dt, Backend b) {
        return from_dims(dims, dt, b, nullptr);
    }

    void recompute_contiguous_strides() {
        const auto dims = dimensions();
        nbytes();
        auto next = stride;
        int64_t acc = 1;
        for (size_t i = dims.size(); i > 0; --i) {
            next[i - 1] = acc;
            const auto dim = dims[i - 1];
            if (dim && acc > std::numeric_limits<int64_t>::max() / dim)
                throw std::overflow_error("Tensor stride overflow");
            acc *= dim;
        }
        stride = next;
    }

    int64_t numel() const {
        if (ndim == 0) return 0;
        const auto dims = dimensions();
        const auto row = checked_product(dims.subspan(1));
        if (dims[0] < 0) throw std::invalid_argument("Invalid tensor extent");
        if (dims[0] > std::numeric_limits<int64_t>::max() / row)
            throw std::overflow_error("Tensor element count overflow");
        return dims[0] * row;
    }

    size_t nbytes() const {
        if (ndim == 0) return 0;
        const auto elements = numel();
        const auto block = dtype_block_size(dtype);
        const auto type_size = dtype_type_size(dtype);
        const auto cols = shape[ndim - 1];
        if (block == 0 || type_size == 0 ||
            (dtype_is_quantized(dtype) && (cols <= 0 || static_cast<uint64_t>(cols) % block != 0)))
            throw std::invalid_argument("Invalid tensor dtype or row layout");
        return byte_count(elements, block, type_size);
    }

    bool is_contiguous() const {
        if (ndim == 0) return true;
        numel();
        int64_t expected = 1;
        for (int i = ndim - 1; i >= 0; --i) {
            if (shape[i] != 1 && stride[i] != expected) return false;
            expected *= shape[i];
        }
        return true;
    }

    template <typename T = void>
    T* ptr() const {
        return data ? reinterpret_cast<T*>(static_cast<uint8_t*>(data) + byte_offset) : nullptr;
    }

    Tensor view(std::initializer_list<int64_t> new_dims) const {
        if (!is_contiguous()) {
            throw std::runtime_error("Cannot view non-contiguous tensor without copy");
        }
        const std::span<const int64_t> dims(new_dims);
        validate_rank(dims.size());
        if (checked_product(dims) != numel())
            throw std::invalid_argument("Tensor view element count mismatch");
        nbytes();
        Tensor v = *this;
        v.set_dimensions(dims);
        v.mxfp4_panel = nullptr;
        return v;
    }

    Tensor slice_dim0(int64_t start, int64_t count) const {
        if (ndim < 1 || !is_contiguous() || start < 0 || count < 0 ||
            start > shape[0] || count > shape[0] - start)
            throw std::invalid_argument("slice_dim0 out of range or non-contiguous");
        if (dtype_is_quantized(dtype) && ndim < 2)
            throw std::invalid_argument("Cannot slice 1D quantized tensor along dim0");
        nbytes();
        const auto bytes_off = byte_count(start * checked_product(dimensions().subspan(1)),
                                          dtype_block_size(dtype), dtype_type_size(dtype));
        if (bytes_off > std::numeric_limits<size_t>::max() - byte_offset ||
            bytes_off > std::numeric_limits<uint64_t>::max() - vk_offset)
            throw std::overflow_error("Tensor slice offset overflow");
        Tensor s = *this;
        s.shape[0] = count;
        s.byte_offset += bytes_off;
        s.mxfp4_panel = nullptr;
        s.vk_offset += bytes_off;
        return s;
    }

    std::span<const int64_t> dimensions() const {
        validate_rank(static_cast<size_t>(ndim));
        return {shape.data(), static_cast<size_t>(ndim)};
    }

    size_t contiguous_bytes() const {
        dimensions();
        if (!is_contiguous()) throw std::invalid_argument("Expected a contiguous tensor");
        return nbytes();
    }

private:
    static void validate_rank(size_t rank) {
        if (rank < 1 || rank > 4) throw std::invalid_argument("Tensor rank must be 1..4");
    }

    static size_t byte_count(int64_t elements, size_t block, size_t type_size) {
        const auto blocks = static_cast<uint64_t>(elements) / block;
        if (blocks > std::numeric_limits<size_t>::max() / type_size)
            throw std::overflow_error("Tensor byte count overflow");
        return static_cast<size_t>(blocks) * type_size;
    }

    void set_dimensions(std::span<const int64_t> dims) {
        ndim = static_cast<int>(dims.size());
        shape.fill(1);
        std::copy(dims.begin(), dims.end(), shape.begin());
        recompute_contiguous_strides();
    }

    static Tensor from_dims(std::span<const int64_t> dims, DType dtype, Backend backend, void* data) {
        validate_rank(dims.size());
        checked_product(dims);
        Tensor t;
        t.dtype = dtype;
        t.backend = backend;
        t.data = data;
        t.set_dimensions(dims);
        return t;
    }
};

// Host tensor with owned storage or a read-only file-backed view.
struct HostTensor {
    Tensor desc;
    std::vector<uint8_t> storage;
    std::shared_ptr<const std::vector<int8_t>> hadamard_signs;

    HostTensor() = default;
    HostTensor(std::initializer_list<int64_t> dims, DType dt) {
        desc = Tensor::make_contiguous(dims, dt, Backend::CPU);
        storage.resize(desc.nbytes(), 0);
        desc.data = storage.data();
    }
    static HostTensor create(const std::vector<int64_t>& dims, DType dt) {
        HostTensor ht;
        ht.desc = Tensor::from_shape(dims, dt, Backend::CPU);
        ht.storage.resize(ht.desc.nbytes(), 0);
        ht.desc.data = ht.storage.data();
        return ht;
    }
    static HostTensor mapped(Tensor desc, std::shared_ptr<const uint8_t> view, size_t size) {
        HostTensor ht;
        if (!view || desc.byte_offset != 0 || desc.contiguous_bytes() > size)
            throw std::invalid_argument("Host tensor view exceeds mapped storage");
        ht.desc = std::move(desc);
        ht.mapped_ = std::move(view);
        ht.mapped_size_ = size;
        return ht;
    }
    // Own an externally allocated buffer (e.g. CUDA page-locked host memory).
    // The shared_ptr carries the deleter, so the tensor frees the buffer when
    // the last owner goes away; `size` bounds the addressable region.
    static HostTensor owned(std::vector<int64_t> dims, DType dt, std::shared_ptr<uint8_t> backing, size_t size) {
        HostTensor ht;
        ht.desc = Tensor::from_shape(dims, dt, Backend::CPU);
        if (!backing || ht.desc.nbytes() > size)
            throw std::invalid_argument("Host tensor backing buffer is too small");
        ht.pinned_ = std::move(backing);
        ht.pinned_size_ = size;
        ht.desc.data = ht.pinned_.get();
        return ht;
    }
    bool is_pinned() const { return static_cast<bool>(pinned_); }
    bool is_file_backed() const { return static_cast<bool>(mapped_); }
    std::span<const uint8_t> bytes() const {
        if (mapped_) return {mapped_.get(), mapped_size_};
        if (pinned_) return {pinned_.get(), pinned_size_};
        return std::span<const uint8_t>(storage);
    }
    // Host backing spans begin at the tensor data. Slices rebase their own spans.
    std::span<const uint8_t> payload() const {
        const auto size = desc.contiguous_bytes();
        const auto backing = bytes();
        if (desc.backend != Backend::CPU || desc.byte_offset != 0 || size > backing.size())
            throw std::invalid_argument("Host tensor layout exceeds its backing storage");
        return backing.first(size);
    }
    HostTensor slice_dim0(int64_t start, int64_t count) const {
        auto slice = desc.slice_dim0(start, count);
        const auto backing = bytes();
        const auto count_bytes = slice.nbytes();
        if (slice.byte_offset > backing.size() || count_bytes > backing.size() - slice.byte_offset)
            throw std::out_of_range("Host tensor slice exceeds backing storage");
        const auto part = backing.subspan(slice.byte_offset, count_bytes);
        slice.byte_offset = 0;
        HostTensor out;
        if (mapped_) {
            out = mapped(std::move(slice), {mapped_, part.data()}, part.size());
        } else if (pinned_) {
            out.desc = std::move(slice);
            out.desc.byte_offset = 0;
            out.desc.data = const_cast<uint8_t*>(part.data());
            out.pinned_ = std::shared_ptr<uint8_t>(pinned_, const_cast<uint8_t*>(part.data()));
            out.pinned_size_ = part.size();
        } else {
            out.desc = std::move(slice);
            out.storage.assign(part.begin(), part.end());
            out.desc.data = out.storage.data();
        }
        out.hadamard_signs = hadamard_signs;
        return out;
    }
    template <typename T>
    T* data() {
        if (mapped_) {
            const auto view = bytes();
            storage.assign(view.begin(), view.end());
            mapped_.reset();
            desc.data = storage.data();
        }
        if (pinned_) return reinterpret_cast<T*>(pinned_.get());
        return reinterpret_cast<T*>(storage.data());
    }
    template <typename T>
    const T* data() const { return reinterpret_cast<const T*>(bytes().data()); }

private:
    std::shared_ptr<const uint8_t> mapped_;
    size_t mapped_size_ = 0;
    std::shared_ptr<uint8_t> pinned_;
    size_t pinned_size_ = 0;
};

// Host quantization / conversion utilities for tests & weight loading
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t cols);
void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, int64_t cols);
void quantize_row_q4_0(const float* src, BlockQ4_0* dst, int64_t cols);
void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, int64_t cols);
void dequantize_row_q4_1(const BlockQ4_1* src, float* dst, int64_t cols);
void quantize_row_q2_k(const float* src, BlockQ2_K* dst, int64_t cols);
void dequantize_row_q2_k(const BlockQ2_K* src, float* dst, int64_t cols);
void dequantize_row_q4_k(const BlockQ4_K* src, float* dst, int64_t cols);
void dequantize_row_q5_k(const BlockQ5_K* src, float* dst, int64_t cols);
void dequantize_row_q5_ka(const BlockQ5_KA* src, float* dst, int64_t cols);
void dequantize_row_q6_k(const BlockQ6_K* src, float* dst, int64_t cols);
void repack_q4_k_to_q4_ka(const BlockQ4_K* src, BlockQ4_KA* dst, int64_t cols);
void repack_q6_k_to_q6_a(const BlockQ6_K* src, BlockQ6_A* dst, int64_t cols);
void quantize_row_q6_a(const float* src, BlockQ6_A* dst, int64_t cols);
void dequantize_row_q4_ka(const BlockQ4_KA* src, float* dst, int64_t cols);
void dequantize_row_q6_a(const BlockQ6_A* src, float* dst, int64_t cols);

void repack_q4_0_to_q4_a(const BlockQ4_0* src, BlockQ4_A* dst, int64_t cols);
void repack_q8_0_to_q8_a(const BlockQ8_0* src, BlockQ8_A* dst, int64_t cols);
void dequantize_row_q4_a(const BlockQ4_A* src, float* dst, int64_t cols);
void dequantize_row_q8_a(const BlockQ8_A* src, float* dst, int64_t cols);

void convert_f32_to_f16(const float* src, uint16_t* dst, int64_t n);
void convert_f16_to_f32(const uint16_t* src, float* dst, int64_t n);
void convert_f32_to_bf16(const float* src, uint16_t* dst, int64_t n);
void convert_bf16_to_f32(const uint16_t* src, float* dst, int64_t n);

}  // namespace fusionrt
