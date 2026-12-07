#include "fusionrt/vulkan_backend.h"
#include "vulkan_sync.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace fusionrt {

Tensor VkContext::update_decode_args(int32_t token, int32_t position) {
    if (!decode_args_.buffer())
        decode_args_.init(device_, phys_, info_.min_storage_offset_align, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          info_.min_storage_offset_align, {}, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    decode_args_.reset();
    auto args = decode_args_.alloc_tensor({2}, DType::I32);
    // Prior submissions have completed; queue submission makes these host writes visible.
    const int32_t values[]{token, position};
    std::memcpy(decode_args_.mapped(), values, sizeof(values));
    return args;
}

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

Tensor VkContext::upload_spans(std::span<const int64_t> shape, DType dtype,
                               std::span<const std::span<const uint8_t>> slices,
                               size_t total_bytes, bool persistent, const std::string& name) {
    VkArena& arena = persistent ? weight_arena_ : scratch_arena_;
    auto rollback = arena.scoped_rewind();
    Tensor dst = arena.alloc_tensor({shape.begin(), shape.end()}, dtype, name);
    if (total_bytes && arena.mapped()) {
        readback_command_.reset();
        // Coherent UMA memory becomes visible to the device at queue submission.
        auto* target = static_cast<std::byte*>(arena.mapped()) + dst.vk_offset;
        size_t off = 0;
        for (const auto slice : slices) {
            if (slice.empty()) continue;
            std::memcpy(target + off, slice.data(), slice.size());
            off += slice.size();
        }
        const auto padded = (total_bytes + 3) & ~size_t{3};
        std::memset(target + total_bytes, 0, padded - total_bytes);
        rollback.commit();
        return dst;
    }
    const size_t chunk_cap = std::max<size_t>(4096, static_cast<size_t>(staging_arena_.capacity()) & ~size_t{3});
    size_t dst_off = 0, st_fill = 0, chunk_limit = 0;
    VkDeviceSize st_off = 0;
    uint8_t* stage = nullptr;
    const auto begin_chunk = [&] {
        staging_arena_.reset();
        chunk_limit = std::min(total_bytes - dst_off, chunk_cap);
        const size_t reserve = (chunk_limit + 3) & ~size_t{3};
        st_off = staging_arena_.alloc(reserve);
        stage = static_cast<uint8_t*>(staging_arena_.mapped()) + st_off;
        st_fill = 0;
    };
    const auto flush_chunk = [&] {
        if (st_fill == 0) return;
        const size_t padded = (st_fill + 3) & ~size_t{3};
        if (padded > st_fill) std::memset(stage + st_fill, 0, padded - st_fill);
        copy_buffer(staging_arena_.buffer(), st_off,
                    reinterpret_cast<VkBuffer>(dst.vk_buffer), dst.vk_offset + dst_off, padded);
        dst_off += st_fill;
        stage = nullptr;
        st_fill = 0;
        chunk_limit = 0;
    };
    for (const auto slice : slices) {
        size_t pos = 0;
        while (pos < slice.size()) {
            if (!stage) begin_chunk();
            const size_t take = std::min(slice.size() - pos, chunk_limit - st_fill);
            std::memcpy(stage + st_fill, slice.data() + pos, take);
            st_fill += take;
            pos += take;
            if (st_fill == chunk_limit) flush_chunk();
        }
    }
    flush_chunk();
    rollback.commit();
    return dst;
}

Tensor VkContext::upload_slices(std::span<const int64_t> shape, DType dtype,
                                std::span<const std::span<const uint8_t>> slices,
                                bool persistent, const std::string& name) {
    const Tensor desc = Tensor::from_shape({shape.begin(), shape.end()}, dtype, Backend::CPU);
    const size_t expected = desc.nbytes();
    size_t total = 0;
    for (const auto slice : slices) {
        if (slice.size() > expected - total)
            throw std::invalid_argument("Vulkan upload slice total exceeds tensor size");
        total += slice.size();
    }
    if (total != expected)
        throw std::invalid_argument("Vulkan upload slice total does not match tensor size");
    return upload_spans(shape, dtype, slices, total, persistent, name);
}

Tensor VkContext::upload(const HostTensor& ht, bool persistent) {
    const auto payload = ht.payload();
    const auto dims = ht.desc.dimensions();
    const std::array<std::span<const uint8_t>, 1> single{payload};
    return upload_spans(dims, ht.desc.dtype, single, payload.size(), persistent, ht.desc.name);
}

void VkContext::write_buffer(const Tensor& target, std::span<const std::byte> bytes) {
    if (bytes.empty() || bytes.size() > target.contiguous_bytes() || bytes.size() > staging_arena_.capacity() ||
        (bytes.size() | target.vk_offset) % 4 || !target.vk_buffer)
        throw std::invalid_argument("Invalid Vulkan buffer update");
    if (target.vk_buffer == reinterpret_cast<uint64_t>(weight_arena_.buffer()) && weight_arena_.mapped()) {
        // Execution is synchronous, with host writes visible on the next queue submission.
        std::memcpy(static_cast<std::byte*>(weight_arena_.mapped()) + target.vk_offset, bytes.data(), bytes.size());
        return;
    }
    staging_arena_.reset();
    const auto offset = staging_arena_.alloc(bytes.size());
    std::memcpy(static_cast<std::byte*>(staging_arena_.mapped()) + offset, bytes.data(), bytes.size());
    copy_buffer(staging_arena_.buffer(), offset, reinterpret_cast<VkBuffer>(target.vk_buffer), target.vk_offset, bytes.size());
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

void VkContext::dispatch_readback(std::vector<VkBatchDispatch>& dispatches, const Tensor& source, std::span<int32_t> ids,
                                  ReadbackReplay* replay) {
    if (source.dtype != DType::I32 || ids.empty() || source.nbytes() != ids.size_bytes() ||
        ids.size_bytes() > staging_arena_.capacity())
        throw std::invalid_argument("Invalid Vulkan token readback");
    dispatch_readback_bytes(dispatches, source, std::as_writable_bytes(ids), replay);
}

std::vector<float> VkContext::dispatch_readback(std::vector<VkBatchDispatch>& dispatches, const Tensor& source,
                                                ReadbackReplay* replay) {
    const auto bytes = source.contiguous_bytes();
    if (source.dtype != DType::F32 || bytes == 0)
        throw std::invalid_argument("Invalid Vulkan logits readback");
    if (bytes > staging_arena_.capacity()) {
        if (replay) replay->command.reset();
        dispatch_batched(dispatches, false);
        const auto host = download(source);
        return {host.data<float>(), host.data<float>() + bytes / sizeof(float)};
    }
    std::vector<float> logits(bytes / sizeof(float));
    dispatch_readback_bytes(dispatches, source, std::as_writable_bytes(std::span(logits)), replay);
    return logits;
}

void VkContext::dispatch_readback_bytes(std::vector<VkBatchDispatch>& dispatches, const Tensor& source,
                                        std::span<std::byte> output, ReadbackReplay* replay) {
    const auto handle = replay ? std::make_shared<VkCommandBuffer>(VK_NULL_HANDLE) : nullptr;
    staging_arena_.reset();
    const auto staging = staging_arena_.alloc_tensor({static_cast<int64_t>(output.size())}, DType::U8);
    dispatches.push_back({"copy", 0, 0, 0, {source, staging}, nullptr, 0, {{0, 0, output.size()}}});
    try {
        dispatch_batched(dispatches, false);
    } catch (...) {
        dispatches.pop_back();
        throw;
    }
    dispatches.pop_back();
    std::memcpy(output.data(), static_cast<const std::byte*>(staging_arena_.mapped()) + staging.vk_offset, output.size());
    if (replay) {
        replay->command.reset();
        if (const auto command = reusable_readback_command()) {
            *handle = command;
            readback_command_ = handle;
            replay->command = handle;
            replay->staging_offset = staging.vk_offset;
            replay->bytes = output.size();
        }
    }
}

bool VkContext::replay_readback(const ReadbackReplay& replay, int32_t token, int32_t position,
                               std::span<std::byte> output) {
    const auto command = replay.command.lock();
    if (!command || command != readback_command_ || op_trace_ || replay.scratch_used != scratch_arena_.used() ||
        replay.bytes != output.size()) return false;
    update_decode_args(token, position);
    last_batch_descriptor_allocs_ = 0;
    last_batch_replay_hit_ = true;
    try {
        submit_recorded(*command);
    } catch (...) {
        readback_command_.reset();
        throw;
    }
    const auto* staging = static_cast<const std::byte*>(staging_arena_.mapped()) + replay.staging_offset;
    std::memcpy(output.data(), staging, output.size());
    return true;
}

void VkContext::validate_batch_copy(const VkBatchDispatch& d) {
    if (d.buffers.size() != 2 || d.copies.size() > UINT32_MAX)
        throw std::invalid_argument("Vulkan batch copy requires source and destination bindings");
    const auto& source = d.buffers[0];
    const auto& target = d.buffers[1];
    const auto checked_end = [](const Tensor& t) {
        const auto bytes = t.contiguous_bytes();
        if (t.backend != Backend::Vulkan || !t.vk_buffer ||
            bytes > std::numeric_limits<VkDeviceSize>::max() - t.vk_offset)
            throw std::invalid_argument("Invalid Vulkan batch copy binding");
        return t.vk_offset + bytes;
    };
    const auto src_end = checked_end(source);
    const auto dst_end = checked_end(target);
    const auto src_size = src_end - source.vk_offset;
    const auto dst_size = dst_end - target.vk_offset;
    for (const auto& region : d.copies) {
        if (!region.size || region.srcOffset > src_size || region.size > src_size - region.srcOffset ||
            region.dstOffset > dst_size || region.size > dst_size - region.dstOffset)
            throw std::out_of_range("Vulkan batch copy exceeds a tensor binding");
    }
    if (source.vk_buffer != target.vk_buffer || source.vk_offset >= dst_end || target.vk_offset >= src_end)
        return;

    using Range = std::pair<VkDeviceSize, VkDeviceSize>;
    std::vector<Range> reads, writes;
    reads.reserve(d.copies.size());
    writes.reserve(d.copies.size());
    for (const auto& region : d.copies) {
        const auto src = source.vk_offset + region.srcOffset;
        const auto dst = target.vk_offset + region.dstOffset;
        reads.emplace_back(src, src + region.size);
        writes.emplace_back(dst, dst + region.size);
    }
    std::sort(reads.begin(), reads.end());
    std::sort(writes.begin(), writes.end());
    auto i = reads.begin(), j = writes.begin();
    while (i != reads.end() && j != writes.end()) {
        if (i->second <= j->first) ++i;
        else if (j->second <= i->first) ++j;
        else throw std::invalid_argument("Vulkan batch copy has overlapping source and destination regions");
    }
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
