#pragma once

#include <filesystem>
#include <memory>
#include <span>

namespace fusionrt {

class BpeTokenizer;
class SamDraftIndex;

std::shared_ptr<const SamDraftIndex> load_spec_corpus(std::span<const std::filesystem::path> roots,
                                                     const BpeTokenizer&, int vocab_size);

}  // namespace fusionrt
