#pragma once

#include "fusionrt/json.h"

#include <optional>
#include <string_view>

namespace fusionrt {

struct JsonFormat {
    std::optional<size_t> indent;
    std::string_view item_separator;
    std::string_view key_separator;
    size_t max_bytes = std::string::npos;
};

std::string format_json(const JsonValue& value, const JsonFormat& format);

}  // namespace fusionrt
