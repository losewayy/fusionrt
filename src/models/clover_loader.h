#pragma once

#include "fusionrt/gguf.h"

namespace fusionrt::model_io {

struct LoadedModelRaw;

enum class CloverDecay { log, negative_exp };
CloverDecay clover_decay_format(const GgufFile&);
void normalize_clover_decay(HostTensor&, CloverDecay);
void load_clover_preview(const GgufFile&, const std::string& path, LoadedModelRaw&);

}  // namespace fusionrt::model_io
