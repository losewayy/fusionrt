#include "expert_store.h"
#include "../core/cpu_moe.h"

#include <limits>
#include <numeric>

namespace fusionrt {

ExpertStore::ExpertStore(EncodedPlanes encoded) : encoded_(std::move(encoded)) {
    const auto experts = static_cast<int64_t>(encoded_[0].size());
    if (!experts || encoded_[2].empty()) throw std::invalid_argument("Incomplete encoded expert bank");
    bool modelopt = true;
    for (size_t p = 0; p < encoded_.size(); ++p) {
        const auto& plane = encoded_[p];
        if (plane.empty()) continue;
        const auto& d = plane.front().desc;
        if (plane.size() != static_cast<size_t>(experts) || d.ndim != 2 || !d.nbytes())
            throw std::invalid_argument("Invalid encoded expert plane");
        for (const auto& expert : plane) {
            if (!expert.values.is_file_backed() ||
                (!expert.block_scales.bytes().empty() && !expert.block_scales.is_file_backed()) ||
                !expert.encode || expert.desc.ndim != 2 || expert.desc.dtype != d.dtype ||
                expert.desc.shape != d.shape || !expert.desc.is_contiguous() ||
                expert.desc.hadamard_block || expert.desc.byte_offset)
                throw std::invalid_argument("Encoded experts must have immutable backing and a common layout");
            const bool native = expert.layout == MappedWeightLayout::ModelOptNvfp4;
            if (native) {
                const auto count = static_cast<size_t>(expert.desc.numel());
                if ((d.dtype != DType::NVFP4 && d.dtype != DType::NVFP4_SCALED) ||
                    d.shape[1] % 64 || expert.values.bytes().size() != count / 2 ||
                    expert.block_scales.bytes().size() != count / 16)
                    throw std::invalid_argument("Invalid ModelOpt NVFP4 expert views");
            }
            modelopt &= native;
        }
        planes_[p].desc = Tensor::make_contiguous({experts, d.shape[0], d.shape[1]}, d.dtype, Backend::CPU);
        sizes_[p] = d.nbytes();
    }
    modelopt_nvfp4_ = modelopt;
}

CpuMoeMappedNvfp4 ExpertStore::cpu_mapped_nvfp4(CpuMoeMode mode) const {
    if (modelopt_nvfp4_) {
        if (const auto dot = cpu_moe_mapped_nvfp4_dot(mode))
            return {encoded_[0], encoded_[1], encoded_[2], dot};
    }
    return {};
}

void ExpertStore::stage_cold(CpuWorkers* workers, CpuMoeWorkspace& ws, std::span<const int32_t> routes,
                            int resident, const int32_t* mapping, std::span<const int32_t> offloaded,
                            CpuMoeL2Slabs& out) const {
    const int experts = static_cast<int>(planes_[0].desc.shape[0]);
    auto& stage = ws.expert_staging;
    stage.slots.assign(static_cast<size_t>(experts), -1);
    stage.ids.clear();
    for (const int e : routes) {
        if (e < 0 || e >= experts || stage.slots[e] >= 0 ||
            (mapping ? mapping[e] >= 0 : e < resident) ||
            (static_cast<size_t>(e) < offloaded.size() && offloaded[e] >= 0)) continue;
        stage.slots[e] = static_cast<int32_t>(stage.ids.size());
        stage.ids.push_back(e);
    }
    const size_t stride = std::accumulate(sizes_.begin(), sizes_.end(), size_t{0});
    if (!stride || stage.ids.size() > std::numeric_limits<size_t>::max() / stride)
        throw std::length_error("CPU expert staging extent overflow");
    stage.data.resize(stride * stage.ids.size());
    std::array<size_t, 3> offsets{};
    size_t offset = 0;
    for (size_t p = 0; p < sizes_.size(); ++p) {
        auto& pointers = stage.planes[p];
        if (!sizes_[p]) { pointers.clear(); continue; }
        offsets[p] = offset;
        pointers.resize(stage.ids.size());
        for (size_t slot = 0; slot < stage.ids.size(); ++slot)
            pointers[slot] = stage.data.data() + slot * stride + offset;
        offset += sizes_[p];
    }
    const auto pack = [&](int64_t begin, int64_t end) {
        for (auto task = begin; task < end; ++task) {
            const size_t p = static_cast<size_t>(task) % sizes_.size();
            const size_t slot = static_cast<size_t>(task) / sizes_.size();
            if (!sizes_[p]) continue;
            const auto source = expert(p, stage.ids[slot]);
            source.pack(stage.data.data() + slot * stride + offsets[p], 0, source.size());
        }
    };
    const auto tasks = static_cast<int64_t>(stage.ids.size() * sizes_.size());
    if (workers && tasks) workers->run(tasks, pack);
    else pack(0, tasks);
    out = {1, sizes_[0], sizes_[1], sizes_[2],
           stage.planes[0], stage.planes[1], stage.planes[2], stage.slots.data(), experts};
}

}  // namespace fusionrt
