#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace fusionrt::qwen4_prefill {

// Version the arithmetic used for persisted prompt state. Decode and
// speculative verification keep their own tuned dispatch.
inline constexpr int kCheckpointRows = 16;
inline constexpr uint64_t kCacheRecipe = 0x4652544350463031ULL;
inline bool enabled() noexcept {
    static const bool value = [] {
        const char* env = std::getenv("FUSIONRT_CANONICAL_PREFILL");
        return env && std::string_view(env) == "1";
    }();
    return value;
}

inline thread_local bool active = false;
class ScopedPromptMath {
    bool old_;
public:
    explicit ScopedPromptMath(bool begin) noexcept : old_(active) { active = begin; }
    ~ScopedPromptMath() { active = old_; }
    ScopedPromptMath(const ScopedPromptMath&) = delete;
    ScopedPromptMath& operator=(const ScopedPromptMath&) = delete;
};
inline bool short_rows(int rows) noexcept { return active && rows >= 2 && rows < kCheckpointRows; }
inline bool aligned_checkpoint(int tokens) noexcept { return tokens > 0 && tokens % kCheckpointRows == 0; }

}  // namespace fusionrt::qwen4_prefill
