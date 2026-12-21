#pragma once

#include "model_loader.h"

namespace fusionrt::model_io {

void validate_gdn_layer(const LoadedLayerRaw& layer, int64_t taps, const GatedDeltaNetConfig& cfg,
                        const std::string& prefix, bool allow_missing_norms = false);
double yarn_mscale(double factor, double multiplier = 1.0);
void apply_gqa_yarn_amplitude(LoadedLayerRaw& layer, double amplitude, int head_dim, int rotary_dims);
HostTensor compute_gqa_rope_factors(std::string_view rope_type, double rope_theta, int rot_dim,
                                    double factor, double low_freq_factor, double high_freq_factor,
                                    double original_max_pos, double beta_fast, double beta_slow,
                                    double partial_rotary_factor = 1.0, double yarn_ext = 1.0);
float checkpoint_scale(const HostTensor& tensor);

}  // namespace fusionrt::model_io
