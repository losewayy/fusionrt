#include "expert_store.h"
#include "../core/cpu_moe.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace fusionrt {

ExpertStore::ExpertStore(EncodedPlanes encoded) : encoded_(std::move(encoded)) {
    const auto experts = static_cast<int64_t>(encoded_[0].size());
    if (!experts || encoded_[2].empty()) throw std::invalid_argument("Incomplete encoded expert bank");
    bool modelopt = true;
    bool ch_fp8 = true;
    for (size_t p = 0; p < encoded_.size(); ++p) {
        const auto& plane = encoded_[p];
        if (plane.empty()) continue;
        const auto& d = plane.front().desc;
        if (plane.size() != static_cast<size_t>(experts) || d.ndim != 2 || !d.nbytes())
            throw std::invalid_argument("Invalid encoded expert plane");
        bool plane_fp8 = true;
        for (const auto& expert : plane) {
            const bool fp8 = expert.layout == MappedWeightLayout::ChannelFp8;
            if (!expert.values.is_file_backed() ||
                (!expert.block_scales.bytes().empty() && !expert.block_scales.is_file_backed()) ||
                (!expert.encode && !fp8) || expert.desc.ndim != 2 || expert.desc.dtype != d.dtype ||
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
            if (fp8) {
                const auto count = static_cast<size_t>(expert.desc.numel());
                if (d.dtype != DType::F8_E4M3_SCALED || (d.shape[1] % 128) != 0 ||
                    expert.values.bytes().size() != count ||
                    expert.block_scales.bytes().empty() ||
                    expert.block_scales.bytes().size() != static_cast<size_t>(d.shape[0]) * sizeof(float))
                    throw std::invalid_argument("Invalid ChannelFp8 expert views");
            }
            plane_fp8 &= fp8;
            ch_fp8 &= fp8;
        }
        planes_[p].desc = Tensor::make_contiguous({experts, d.shape[0], d.shape[1]}, d.dtype, Backend::CPU);
        sizes_[p] = plane_fp8 ? channel_fp8_planar_bytes(d.shape[0], d.shape[1]) : d.nbytes();
    }
    modelopt_nvfp4_ = modelopt;
    channel_fp8_ = ch_fp8;
}

CpuMoeMappedNvfp4 ExpertStore::cpu_mapped_nvfp4(CpuMoeMode mode) const {
    if (modelopt_nvfp4_) {
        if (const auto dot = cpu_moe_mapped_nvfp4_dot(mode))
            return {encoded_[0], encoded_[1], encoded_[2], dot, cpu_moe_mapped_nvfp4_rows(mode),
                    cpu_moe_mapped_nvfp4_gate_up_chunk(mode), cpu_moe_mapped_nvfp4_down_chunk(mode)};
    }
    return {};
}

CpuMoeMappedFp8 ExpertStore::cpu_mapped_fp8(CpuMoeMode mode) const {
    if (channel_fp8_) {
        if (const auto dot = cpu_moe_mapped_fp8_dot(mode))
            return {encoded_[0], encoded_[1], encoded_[2], dot, cpu_moe_mapped_fp8_rows(mode),
                    cpu_moe_mapped_fp8_gate_up_chunk(mode), cpu_moe_mapped_fp8_down_chunk(mode)};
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

void ExpertStore::prefetch_cold(std::span<const int32_t> host_locations) const noexcept {
    struct Span {
        uintptr_t begin;
        uintptr_t end;
    };
    const int experts = static_cast<int>(planes_[0].desc.shape[0]);
    const int limit = std::min(experts, static_cast<int>(host_locations.size()));
    std::vector<Span> spans;
    spans.reserve(static_cast<size_t>(limit) * 4);
    auto push = [&](std::span<const uint8_t> bytes) {
        if (bytes.empty()) return;
        const auto b = reinterpret_cast<uintptr_t>(bytes.data());
        spans.push_back({b, b + bytes.size()});
    };
    if (has_encoded_planes()) {
        for (size_t p = 0; p < encoded_.size(); ++p) {
            if (encoded_[p].empty()) continue;
            for (int e = 0; e < limit; ++e) {
                if (host_locations[static_cast<size_t>(e)] >= 0) continue;
                const auto& m = encoded_[p][static_cast<size_t>(e)];
                if (m.values.is_file_backed()) push(m.values.bytes());
                if (m.block_scales.is_file_backed()) push(m.block_scales.bytes());
            }
        }
    } else {
        for (size_t p = 0; p < planes_.size(); ++p) {
            if (!sizes_[p] || !planes_[p].is_file_backed()) continue;
            const auto all = planes_[p].bytes();
            for (int e = 0; e < limit; ++e) {
                if (host_locations[static_cast<size_t>(e)] >= 0) continue;
                push(all.subspan(static_cast<size_t>(e) * sizes_[p], sizes_[p]));
            }
        }
    }
    if (spans.empty()) return;
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
    constexpr uintptr_t kCoalesceGap = 128 * 1024;
    size_t merged = 0;
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].begin <= spans[merged].end + kCoalesceGap) {
            spans[merged].end = std::max(spans[merged].end, spans[i].end);
        } else {
            spans[++merged] = spans[i];
        }
    }
    spans.resize(merged + 1);
#ifdef _WIN32
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const PrefetchFn fn = []() -> PrefetchFn {
        if (HMODULE k32 = GetModuleHandleW(L"kernel32.dll")) {
            return reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
        }
        return nullptr;
    }();
    if (!fn) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries(spans.size());
    for (size_t i = 0; i < spans.size(); ++i) {
        entries[i].VirtualAddress = reinterpret_cast<void*>(spans[i].begin);
        entries[i].NumberOfBytes = static_cast<SIZE_T>(spans[i].end - spans[i].begin);
    }
    (void)fn(GetCurrentProcess(), static_cast<ULONG_PTR>(entries.size()), entries.data(), 0);
#else
    for (const auto& s : spans) {
        (void)posix_madvise(reinterpret_cast<void*>(s.begin), static_cast<size_t>(s.end - s.begin), POSIX_MADV_WILLNEED);
    }
#endif
}

}  // namespace fusionrt
