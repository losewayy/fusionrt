#pragma once

#include "agent.h"

namespace fusionrt::agent {

struct ReasoningPlan {
    std::string system_instruction;
    std::string_view generation_prefix;
    std::string_view history_prefix;
};

// Resolve once per prompt so rendering, decoding and diagnostics describe the same decision.
ReasoningPlan prepare_reasoning(const AgentRequest& request, const BpeTokenizer& tokenizer, AgentPrompt& prompt,
                                const ServeBehaviorDefaults* server_defaults = nullptr);

}  // namespace fusionrt::agent
