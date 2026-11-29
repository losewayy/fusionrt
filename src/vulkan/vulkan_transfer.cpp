#include "fusionrt/vulkan_backend.h"
#include "vulkan_sync.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace fusionrt {

void VkContext::copy_buffer(VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize bytes) {
    submit_once([&](VkCommandBuffer cmd) {
        memory_barrier(cmd, compute_and_transfer, VK_PIPELINE_STAGE_TRANSFER_BIT, device_writes,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        const VkBufferCopy region{src_off, dst_off, bytes};
        vkCmdCopyBuffer(cmd, src, dst, 1, &region);
        if (dst == staging_arena_.buffer()) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        } else {
            memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, compute_and_transfer,
                           VK_ACCESS_TRANSFER_WRITE_BIT, device_accesses);
        }
    });
}

Tensor VkContext::upload(const HostTensor& ht, bool persistent) {
    VkArena& arena = persistent ? weight_arena_ : scratch_arena_;
    const auto payload = ht.payload();
    const auto dims = ht.desc.dimensions();
    auto rollback = arena.scoped_rewind();
    Tensor dst = arena.alloc_tensor({dims.begin(), dims.end()}, ht.desc.dtype, ht.desc.name);
    const auto nbytes = payload.size();
    VkDeviceSize chunk_cap = std::max<VkDeviceSize>(4096, staging_arena_.capacity());
    for (size_t off = 0; off < nbytes; off += static_cast<size_t>(chunk_cap)) {
        size_t chunk = std::min<size_t>(nbytes - off, static_cast<size_t>(chunk_cap));
        staging_arena_.reset();
        const auto padded = (chunk + 3) & ~size_t{3};
        const auto st_off = staging_arena_.alloc(padded);
        auto* stage = static_cast<uint8_t*>(staging_arena_.mapped()) + st_off;
        std::memcpy(stage, payload.data() + off, chunk);
        std::memset(stage + chunk, 0, padded - chunk);
        copy_buffer(staging_arena_.buffer(), st_off,
                    reinterpret_cast<VkBuffer>(dst.vk_buffer), dst.vk_offset + off, padded);
    }
    rollback.commit();
    return dst;
}

HostTensor VkContext::download(const Tensor& t) {
    const auto nbytes = t.contiguous_bytes();
    if (t.backend != Backend::Vulkan || (nbytes && !t.vk_buffer) ||
        nbytes > std::numeric_limits<VkDeviceSize>::max() - t.vk_offset)
        throw std::invalid_argument("Invalid Vulkan download source");
    const auto dims = t.dimensions();
    HostTensor ht = HostTensor::create({dims.begin(), dims.end()}, t.dtype);
    ht.desc.name = t.name;
    VkDeviceSize chunk_cap = std::max<VkDeviceSize>(4096, staging_arena_.capacity());
    for (size_t off = 0; off < nbytes; off += static_cast<size_t>(chunk_cap)) {
        size_t chunk = std::min<size_t>(nbytes - off, static_cast<size_t>(chunk_cap));
        staging_arena_.reset();
        VkDeviceSize st_off = staging_arena_.alloc(chunk);
        copy_buffer(reinterpret_cast<VkBuffer>(t.vk_buffer), t.vk_offset + off,
                    staging_arena_.buffer(), st_off, chunk);
        std::memcpy(ht.storage.data() + off, static_cast<uint8_t*>(staging_arena_.mapped()) + st_off, chunk);
    }
    return ht;
}

void VkContext::dispatch_readback(std::vector<VkBatchDispatch>& dispatches, const Tensor& source, std::span<int32_t> ids) {
    if (source.dtype != DType::I32 || ids.empty() || source.nbytes() != ids.size_bytes() ||
        ids.size_bytes() > staging_arena_.capacity())
        throw std::invalid_argument("Invalid Vulkan token readback");
    staging_arena_.reset();
    const auto staging = staging_arena_.alloc_tensor({static_cast<int64_t>(ids.size())}, DType::I32);
    dispatches.push_back({"copy", 0, 0, 0, {source, staging}, nullptr, 0, {{0, 0, ids.size_bytes()}}});
    try {
        dispatch_batched(dispatches, false);
    } catch (...) {
        dispatches.pop_back();
        throw;
    }
    dispatches.pop_back();
    std::memcpy(ids.data(), static_cast<const std::byte*>(staging_arena_.mapped()) + staging.vk_offset, ids.size_bytes());
}

void VkContext::zero_buffers(std::span<const Tensor> tensors) {
    if (tensors.empty()) return;

    submit_once([&](VkCommandBuffer cmd) {
        memory_barrier(cmd, compute_and_transfer, VK_PIPELINE_STAGE_TRANSFER_BIT, device_writes, VK_ACCESS_TRANSFER_WRITE_BIT);
        for (const auto& tensor : tensors) {
            const auto bytes = detail::checked_align_up(static_cast<VkDeviceSize>(tensor.nbytes()), VkDeviceSize{4});
            if (bytes) vkCmdFillBuffer(cmd, reinterpret_cast<VkBuffer>(tensor.vk_buffer), tensor.vk_offset, bytes, 0);
        }
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, compute_and_transfer, VK_ACCESS_TRANSFER_WRITE_BIT, device_accesses);
    });
}

}  // namespace fusionrt
