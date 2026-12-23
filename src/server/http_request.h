#pragma once

#include "agent.h"
#include <stdexcept>

namespace fusionrt {
struct HybridModelConfig;
struct ModelMemory;
}

namespace fusionrt::http {

inline constexpr size_t max_request_body = 64 * 1024 * 1024;

struct RequestHead {
    std::string method, path;
    size_t content_length = 0;
    bool expect_continue = false;
};

struct PayloadTooLarge : std::invalid_argument {
    static constexpr const char* status = "413 Payload Too Large";
    PayloadTooLarge() : std::invalid_argument("HTTP body exceeds the 64 MiB limit") {}
};

struct RequestBodyBusy : std::runtime_error {
    static constexpr const char* status = "503 Service Unavailable";
    RequestBodyBusy() : std::runtime_error("In-flight HTTP request body budget exhausted") {}
};

std::optional<agent::Protocol> count_protocol(std::string_view path);
RequestHead parse_request_head(std::string_view text, std::optional<agent::Protocol>& protocol);
JsonObject error_body(std::string_view status, const std::string& message, std::optional<agent::Protocol> protocol,
                      std::string_view code = {});
JsonObject health_body(const std::string& model, const HybridModelConfig& cfg, int slots, int max_active_tokens,
                       const ModelMemory& cache);
std::vector<int32_t> encode_prompt(const BpeTokenizer& tokenizer, const std::string& text, std::optional<int> context = {});

}  // namespace fusionrt::http
