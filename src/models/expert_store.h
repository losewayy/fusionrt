#pragma once

#include "fusionrt/tensor.h"

#include <array>

namespace fusionrt {

// Immutable mapped weight bank for one routed layer. Residency does not
// change these views, including for experts whose GPU copies are evicted.
class ExpertStore {
public:
    ExpertStore(HostTensor gate, HostTensor up, HostTensor down)
        : planes_{std::move(gate), std::move(up), std::move(down)} {
        const int64_t experts = planes_[0].desc.shape[0];
        if (experts <= 0 || planes_[0].bytes().empty() || planes_[2].bytes().empty())
            throw std::invalid_argument("Incomplete expert backing");
        for (size_t i = 0; i < planes_.size(); ++i) {
            const auto& plane = planes_[i];
            if (plane.bytes().empty()) continue;
            if (plane.desc.ndim != 3 || plane.desc.shape[0] != experts || !plane.desc.is_contiguous())
                throw std::invalid_argument("Expert backing requires contiguous planes with matching counts");
            const auto payload = plane.payload();
            if (payload.size() % static_cast<size_t>(experts))
                throw std::invalid_argument("Expert plane is not evenly divisible into experts");
            sizes_[i] = payload.size() / static_cast<size_t>(experts);
        }
    }

    static bool supports_mapped(const HostTensor& gate, const HostTensor& up, const HostTensor& down) {
        return gate.is_file_backed() && down.is_file_backed() && (up.bytes().empty() || up.is_file_backed());
    }

    static std::shared_ptr<const ExpertStore> from_mapped(
        const HostTensor& gate, const HostTensor& up, const HostTensor& down) {
        if (!supports_mapped(gate, up, down)) return {};
        return std::make_shared<const ExpertStore>(gate, up, down);
    }

    const HostTensor& plane(size_t index) const { return planes_.at(index); }
    std::span<const uint8_t> expert(size_t index, int id) const {
        if (id < 0 || id >= planes_[0].desc.shape[0]) throw std::out_of_range("Expert ID exceeds backing");
        const auto stride = sizes_.at(index);
        if (!stride) return {};
        return planes_[index].bytes().subspan(static_cast<size_t>(id) * stride, stride);
    }

private:
    const std::array<HostTensor, 3> planes_;
    std::array<size_t, 3> sizes_{};
};

}  // namespace fusionrt
