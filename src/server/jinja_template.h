#pragma once

#include "fusionrt/json.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace fusionrt::agent {

struct JinjaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Lightweight, sandboxed Jinja2 chat template evaluator operating on JsonObject context.
// Supports Hugging Face chat_template.jinja constructs (set, if/elif/else, for/loop/break/continue,
// macro, namespace, filters, string/dict methods, tojson, raise_exception) with bounded execution.
std::string render_jinja_template(std::string_view source, const JsonObject& context);

}  // namespace fusionrt::agent
