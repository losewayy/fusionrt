#pragma once

namespace fusionrt::qwen4_prefill {

// The QSA launch path only needs the current math mode. Keep checkpoint
// sizing and scratch planning out of the kernel translation units.
inline thread_local bool active = false;
class ScopedPromptMath {
    bool old_;
public:
    explicit ScopedPromptMath(bool begin) noexcept : old_(active) { active = begin; }
    ~ScopedPromptMath() { active = old_; }
    ScopedPromptMath(const ScopedPromptMath&) = delete;
    ScopedPromptMath& operator=(const ScopedPromptMath&) = delete;
};

}  // namespace fusionrt::qwen4_prefill
