#pragma once

#include "fusionrt/packed_weight_source.h"

#include <array>

namespace fusionrt {

class CpuWorkers;
struct CpuMoeWorkspace;
struct CpuMoeL2Slabs;
struct CpuMoeMappedNvfp4;
enum class CpuMoeMode;

// Immutable mapped weight bank for one routed layer. Residency does not
// change these views, including for experts whose GPU copies are evicted.
class ExpertStore {
public:
    using EncodedPlanes = std::array<std::vector<MappedQuantizedMatrix>, 3>;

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

    explicit ExpertStore(EncodedPlanes);

    static bool supports_mapped(const HostTensor& gate, const HostTensor& up, const HostTensor& down) {
        return gate.is_file_backed() && down.is_file_backed() && (up.bytes().empty() || up.is_file_backed());
    }

    static std::shared_ptr<const ExpertStore> from_mapped(
        const HostTensor& gate, const HostTensor& up, const HostTensor& down) {
        if (!supports_mapped(gate, up, down)) return {};
        return std::make_shared<const ExpertStore>(gate, up, down);
    }

    const HostTensor& plane(size_t index) const { return planes_.at(index); }
    size_t expert_bytes(size_t index) const { return sizes_.at(index); }
    bool has_encoded_planes() const { return !encoded_[0].empty(); }
    PackedWeightSource expert(size_t index, int id) const {
        if (id < 0 || id >= planes_[0].desc.shape[0]) throw std::out_of_range("Expert ID exceeds backing");
        const auto stride = sizes_.at(index);
        if (!stride) return {};
        if (has_encoded_planes()) return encoded_[index][static_cast<size_t>(id)].source();
        return planes_[index].bytes().subspan(static_cast<size_t>(id) * stride, stride);
    }

    // Immutable raw backing spans and optional block encoder for one expert
    // plane, allowing OS-cache-bypassing direct-I/O readers to load source
    // bytes without faulting mmap pages while invoking the exact same encoder.
    struct DirectBacking {
        std::span<const uint8_t> values;
        std::span<const uint8_t> scales;
        size_t output_bytes = 0;
        size_t block_bytes = 1;
        float global = 1.f;
        PackedWeightSource::Encode encode = nullptr;
        bool file_backed = false;
    };

    DirectBacking expert_direct_backing(size_t index, int id) const {
        if (id < 0 || id >= planes_[0].desc.shape[0]) throw std::out_of_range("Expert ID exceeds backing");
        const auto stride = sizes_.at(index);
        if (!stride) return {};
        if (has_encoded_planes()) {
            const auto& m = encoded_[index][static_cast<size_t>(id)];
            const bool scales_ok = m.block_scales.bytes().empty() || m.block_scales.is_file_backed();
            return {m.values.bytes(),
                    m.block_scales.bytes(),
                    m.desc.nbytes(),
                    dtype_type_size(m.desc.dtype),
                    m.global,
                    m.encode,
                    m.values.is_file_backed() && scales_ok};
        }
        const auto& p = planes_[index];
        return {p.bytes().subspan(static_cast<size_t>(id) * stride, stride),
                {},
                stride,
                1,
                1.f,
                nullptr,
                p.is_file_backed()};
    }

    // Matrix and scale spans stay owned by the store, including while
    // resident experts are temporarily borrowed for prompt scratch.
    MappedWeightLayout mapped_layout() const noexcept {
        return modelopt_nvfp4_ ? MappedWeightLayout::ModelOptNvfp4 : MappedWeightLayout::Other;
    }
    const MappedQuantizedMatrix& mapped_expert(size_t plane, size_t id) const {
        return encoded_.at(plane).at(id);
    }

    CpuMoeMappedNvfp4 cpu_mapped_nvfp4(CpuMoeMode mode) const;

    // Only the unique experts used by this CPU call are packed into ordinary
    // scratch, never the model's entire cold complement.
    void stage_cold(CpuWorkers*, CpuMoeWorkspace&, std::span<const int32_t> routes,
                    int resident, const int32_t* expert_to_slot,
                    std::span<const int32_t> offloaded, CpuMoeL2Slabs&) const;

    // Issue asynchronous OS read-ahead for file-backed cold experts (host_locations[e] < 0)
    // so sequential NVMe I/O overlaps with GPU compute and PCIe DMA on cold first passes.
    void prefetch_cold(std::span<const int32_t> host_locations) const noexcept;

private:
    std::array<HostTensor, 3> planes_;
    const EncodedPlanes encoded_{};
    std::array<size_t, 3> sizes_{};
    bool modelopt_nvfp4_ = false;
};

}  // namespace fusionrt
