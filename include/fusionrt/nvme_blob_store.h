#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace fusionrt {

class NvmeBlobStore {
    struct Accounting;
public:
    class Blob {
        struct Impl;
        std::unique_ptr<Impl> storage_;
        friend NvmeBlobStore;
        explicit Blob(std::unique_ptr<Impl>);
    public:
        ~Blob();
        size_t size() const noexcept;
        int64_t id() const noexcept;
        bool read(std::span<uint8_t>) const;
    };
    explicit NvmeBlobStore(std::filesystem::path directory = {});
    size_t used_bytes() const noexcept;
    std::shared_ptr<const Blob> write(std::span<const uint8_t>, size_t available_bytes);
private:
    std::filesystem::path directory_;
    std::shared_ptr<Accounting> accounting_;
};

}  // namespace fusionrt
