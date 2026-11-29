#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace fusionrt::vulkan_detail {

// glslc emits GLSL readonly SSBOs as single-member structs with NonWritable.
// Leave every other binding writable, including unfamiliar decorations/types.
inline uint32_t readonly_bindings(std::span<const uint32_t> spv) {
    enum { TypeStruct = 30, TypePointer = 32, Variable = 59, Decorate = 71, MemberDecorate = 72,
           GroupDecorate = 74, GroupMemberDecorate = 75 };
    enum { NonWritable = 24, Binding = 33, DescriptorSet = 34 };
    struct Id {
        uint32_t type = 0, binding = 32, set = UINT32_MAX;
        bool single_member = false, readonly = false, readonly_member = false;
    };
    if (spv.size() < 5 || spv[3] == 0 || spv[3] > 0x3fffff) return 0;
    std::vector<Id> ids(spv[3]);
    for (std::size_t i = 5; i < spv.size();) {
        const auto* p = spv.data() + i;
        const uint32_t count = p[0] >> 16;
        if (!count || count > spv.size() - i) return 0;
        if (count < 2 || p[1] >= ids.size()) {
            i += count;
            continue;
        }
        switch (p[0] & 0xffffu) {
            case GroupDecorate: case GroupMemberDecorate: return 0;
            case TypeStruct: ids[p[1]].single_member = count == 3; break;
            case TypePointer: if (count == 4 && p[3] < ids.size()) ids[p[1]].type = p[3]; break;
            case Variable: if (count >= 4 && p[2] < ids.size()) ids[p[2]].type = p[1]; break;
            case Decorate:
                if (count == 4 && p[2] == Binding) ids[p[1]].binding = p[3];
                if (count == 4 && p[2] == DescriptorSet) ids[p[1]].set = p[3];
                if (count == 3 && p[2] == NonWritable) ids[p[1]].readonly = true;
                break;
            case MemberDecorate:
                if (count == 4 && p[2] == 0 && p[3] == NonWritable) ids[p[1]].readonly_member = true;
                break;
        }
        i += count;
    }
    uint32_t readonly = 0, writable = 0;
    for (const auto& id : ids) {
        if (id.binding >= 32 || id.set != 0) continue;
        const auto& block = ids[ids[id.type].type];
        (id.readonly || (block.single_member && block.readonly_member) ? readonly : writable) |= 1u << id.binding;
    }
    return readonly & ~writable;
}

}  // namespace fusionrt::vulkan_detail
