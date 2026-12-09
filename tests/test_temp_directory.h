#pragma once

#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fusionrt::test {

struct TestTempDirectory {
    const std::filesystem::path dir;

    explicit TestTempDirectory(std::string_view name) : dir(create(name)) {}
    TestTempDirectory(const TestTempDirectory&) = delete;
    TestTempDirectory& operator=(const TestTempDirectory&) = delete;
    ~TestTempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }

private:
    static std::filesystem::path create(std::string_view name) {
        const auto parent = std::filesystem::temp_directory_path();
        std::random_device random;
        const auto prefix = "fusionrt-" + std::string(name) + "-";
        for (int attempt = 0; attempt < 32; ++attempt) {
            auto path = parent / (prefix + std::to_string(random()) + "-" + std::to_string(random()));
            if (std::filesystem::create_directory(path)) return path;
        }
        throw std::runtime_error("Could not create an exclusive test directory: " + std::string(name));
    }
};

}  // namespace fusionrt::test
