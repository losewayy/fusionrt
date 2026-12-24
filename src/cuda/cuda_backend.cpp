#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/elastic_host_memory.h"
#include "fusionrt/nvfp4_ops.h"
#include "fusionrt/transition_profile.h"
#include "fusionrt/weight_codec.h"
#include "../core/cpu_moe.h"
#ifdef _WIN32
#include "../io/mapped_reads.h"
#endif
#ifdef FUSIONRT_HAS_NVRTC
#include "jit/nvrtc_jit_cache.h"
#include <cstdlib>
#include <iostream>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define FUSIONRT_X86_PAUSE 1
#endif

namespace fusionrt {

std::mutex& cuda_graph_submission_mutex() {
    static std::mutex mutex;
    return mutex;
}

static inline void cpu_relax_pause() {
#ifdef FUSIONRT_X86_PAUSE
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << "cuBLAS error at " << file << ":" << line << " (" << expr << "): status="
            << static_cast<int>(status);
        throw std::runtime_error(oss.str());
    }
}
#define FUSIONRT_CUBLAS_CHECK(x) check_cublas((x), #x, __FILE__, __LINE__)

void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
            << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

void check_cu(CUresult err, const char* expr, const char* file, int line) {
    if (err != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(err, &msg);
        std::ostringstream oss;
        oss << "CUDA Driver error at " << file << ":" << line << " (" << expr << "): "
            << (msg ? msg : "unknown");
        throw std::runtime_error(oss.str());
    }
}

CudaDeviceGuard::CudaDeviceGuard(int device) {
    FUSIONRT_CU_CHECK(cuCtxGetCurrent(&previous_));
    FUSIONRT_CUDA_CHECK(cudaSetDevice(device));
    restore_ = true;
}

CudaDeviceGuard::CudaDeviceGuard(CUcontext context) {
    FUSIONRT_CU_CHECK(cuCtxGetCurrent(&previous_));
    if (!context) throw std::invalid_argument("Missing CUDA context");
    if (previous_ != context) {
        FUSIONRT_CU_CHECK(cuCtxSetCurrent(context));
        restore_ = true;
    }
}

CudaDeviceGuard::CudaDeviceGuard(CUcontext context, const std::nothrow_t&) noexcept {
    restore_ = context && cuCtxGetCurrent(&previous_) == CUDA_SUCCESS &&
               previous_ != context && cuCtxSetCurrent(context) == CUDA_SUCCESS;
}

CudaDeviceGuard::~CudaDeviceGuard() {
    if (restore_) (void)cuCtxSetCurrent(previous_);
}

static CUcontext stream_context(cudaStream_t stream) {
    CUcontext context = nullptr;
    if (stream) FUSIONRT_CU_CHECK(cuStreamGetCtx(stream, &context));
    else FUSIONRT_CU_CHECK(cuCtxGetCurrent(&context));
    return context;
}

void CudaContext::set_kv_dtype(std::optional<DType> dtype) {
    if (dtype && !is_kv_dtype(*dtype)) {
        throw std::invalid_argument("CUDA KV cache supports F32, F16, BF16, F8_E4M3, Q8_0, K8V4, K4V4, NVFP4 and TQ3");
    }
    kv_request_ = dtype;
}

CudaKvView make_cuda_kv_view(CudaArena& arena, DType dtype, int max_tokens, int kv_heads, int head_dim,
                             bool latent) {
    if (kv_is_block_quantized(dtype) && head_dim % 32 != 0) {
        throw std::invalid_argument(std::string(dtype_name(dtype)) + " KV requires a head dimension divisible by 32");
    }
    const int pages = 1 + (max_tokens - 1) / kKvPageTokens;
    const int elements = kKvPageTokens * kv_heads * head_dim;
    const size_t plane = row_nbytes(kv_key_dtype(dtype), elements);
    auto* table = static_cast<uint8_t**>(arena.alloc(pages * sizeof(uint8_t*)));
    return {table, plane, elements, pages, dtype, latent};
}

static int kv_pages_for(int tokens) { return tokens > 0 ? 1 + (tokens - 1) / kKvPageTokens : 0; }

CudaKvPool::CudaKvPool() : available_host_(query_host_available_memory_bytes) {}

void CudaKvPool::set_kv_vram_budget_bytes(size_t bytes) {
    if (bytes != 0 && bytes < reserved_bytes()) throw std::invalid_argument("KV VRAM budget is below existing allocation");
    vram_budget_bytes_ = bytes;
}

void CudaKvPool::set_kv_host_budget_bytes(size_t bytes) {
    if (checkpoints_.kv_capacity(bytes) < checkpoints_.kv_pinned() || bytes < checkpoints_.borrowed())
        throw std::invalid_argument("Host KV budget is below existing allocation");
    checkpoints_.set_kv_budget(bytes);
}

size_t CudaKvPool::pin_room(size_t available) const {
    const auto pins = cuda_pinned_host_usage();
    return std::min(available - std::min(available, host_reserve_bytes_),
                    pins.limit_bytes - std::min(pins.limit_bytes, pins.reserved_bytes));
}

void CudaKvPool::update_host_pins() {
    while (!lease_spare_.empty() && host_pages_ + lease_spare_.size() > lease_pages_)
        lease_spare_.pop_back();
    checkpoints_.set_kv_pinned((host_pages_ + lease_spare_.size()) * page_bytes_);
}

// Already resident host pages are reusable backing: when an owner drops the
// last reference, keep the pin if a non-replayable turn still depends on it.
// Do not accept a second such turn on the strength of a RAM estimate alone.
bool CudaKvPool::reserve_lease_pages(size_t count, size_t page_bytes,
                                    const std::function<void()>& return_loan) {
    if (count == lease_pages_) return true;
    if (count > lease_pages_) {
        if (!page_bytes || (page_bytes_ && page_bytes != page_bytes_) ||
            count > (return_loan ? host_budget_bytes() : host_capacity_bytes()) / page_bytes) return false;
        const size_t held = host_pages_ + lease_spare_.size();
        if (count > held && count - held > pin_room(available_host_()) / page_bytes) return false;
        try {
            lease_spare_.reserve(count);  // Subsequent drop() must not allocate.
        } catch (const std::bad_alloc&) {
            return false;
        }
        for (size_t i = held; i < count; ++i) {
            uint8_t* data = nullptr;
            const auto status = cuda_host_alloc(&data, page_bytes);
            if (status != cudaSuccess) {
                update_host_pins();  // Roll back only the uncommitted increase.
                if (status != cudaErrorMemoryAllocation) FUSIONRT_CUDA_CHECK(status);
                (void)cudaGetLastError();
                return false;
            }
            lease_spare_.emplace_back(data, cuda_host_free);
        }
        // Grant the lease only after the real pins exist. A rejected pin
        // must leave every rollback point and the previous lease intact.
        if (return_loan && count > host_capacity_bytes() / page_bytes) {
            try {
                return_loan();
            } catch (...) {
                update_host_pins();
                throw;
            }
            if (count > host_capacity_bytes() / page_bytes) {
                update_host_pins();
                return false;
            }
        }
        page_bytes_ = page_bytes;
    }
    lease_pages_ = count;
    update_host_pins();
    return true;
}

void CudaKvPool::set_kv_nvme_budget_bytes(size_t bytes) {
    if (bytes < nvme_auxiliary_bytes_ || (nvme_pages_ &&
        static_cast<size_t>(nvme_pages_) > (bytes - nvme_auxiliary_bytes_) / nvme_store_->aligned_page_bytes()))
        throw std::invalid_argument("NVMe KV budget is below existing allocation");
    nvme_budget_bytes_ = bytes;
    update_nvme_budget();
}

void CudaKvPool::set_kv_nvme_dir(std::filesystem::path dir) {
    if (dir == nvme_dir_) return;
    if (nvme_pages_) throw std::logic_error("Cannot change the NVMe KV directory while pages are stored");
    nvme_store_.reset();
    nvme_dir_ = std::move(dir);
}

uint8_t* CudaKvPool::aligned_nvme_staging(size_t index) const {
    const auto address = reinterpret_cast<uintptr_t>(nvme_staging_[index].get());
    const auto sector = NvmePageStore::kSectorBytes;
    return reinterpret_cast<uint8_t*>((address + sector - 1) & ~(sector - 1));
}

static size_t nvme_page_stride(size_t bytes) {
    constexpr auto sector = NvmePageStore::kSectorBytes;
    return ((bytes + sector - 1) / sector) * sector;
}

static size_t nvme_batch_target(size_t stride, size_t free_pages) {
    constexpr size_t batch_bytes = size_t{8} << 20;  // Existing NVMe transfer window.
    return std::min(std::max(size_t{1}, batch_bytes / stride), free_pages);
}

size_t CudaKvPool::cold_nvme_staging_bytes(size_t page_bytes, size_t disk_bytes) {
    constexpr auto padding = NvmePageStore::kSectorBytes - 1;
    if (!page_bytes || disk_bytes < page_bytes || page_bytes > std::numeric_limits<size_t>::max() - padding) return 0;
    const auto stride = nvme_page_stride(page_bytes);
    const auto count = nvme_batch_target(stride, disk_bytes / stride);
    if (!count) return 0;
    constexpr auto buffers = std::tuple_size_v<decltype(nvme_staging_)>;
    constexpr auto ceiling = std::numeric_limits<size_t>::max();
    if (count * stride > ceiling / buffers - padding) return ceiling;
    const auto bytes = cuda_host_page_span(count * stride + padding);
    return bytes && bytes <= ceiling / buffers ? buffers * bytes : ceiling;
}

bool CudaKvPool::ensure_nvme_tier(size_t keep_ram_bytes) {
    if (nvme_budget_bytes_ == 0 || page_bytes_ == 0) return false;
    if (!nvme_store_) {
        const auto available = nvme_budget_bytes_ - std::min(nvme_budget_bytes_, nvme_auxiliary_bytes_);
        if (available < nvme_page_stride(page_bytes_)) return false;
        auto store = std::make_unique<NvmePageStore>(page_bytes_, available, nvme_dir_);
        if (!store->valid()) return false;
        nvme_store_ = std::move(store);
    }
    if (!nvme_staging_[0]) {
        const auto stride = nvme_store_->aligned_page_bytes();
        const auto room = pin_room(available_host_());
        const auto per_buffer = (room - std::min(room, keep_ram_bytes)) / nvme_staging_.size();
        const auto padding = NvmePageStore::kSectorBytes - 1;
        const auto fits = (per_buffer - std::min(per_buffer, padding)) / stride;
        const auto count = std::min(nvme_batch_target(stride, nvme_free_pages()), fits);
        if (!count) return false;
        const auto bytes = count * stride + padding;
        std::array<PinnedPage, 2> buffers{PinnedPage{nullptr, cuda_host_free}, PinnedPage{nullptr, cuda_host_free}};
        for (auto& buffer : buffers) {
            uint8_t* ptr = nullptr;
            const auto status = cuda_host_alloc(&ptr, bytes);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            buffer.reset(ptr);
        }
        nvme_staging_ = std::move(buffers);
        checkpoints_.set_cold_nvme_budget(0);
        nvme_batch_pages_ = count;
    }
    return true;
}

size_t CudaKvPool::nvme_free_pages() const {
    if (nvme_budget_bytes_ == 0 || page_bytes_ == 0) return 0;
    const size_t stride = nvme_page_stride(page_bytes_);
    const size_t cap = (nvme_budget_bytes_ - std::min(nvme_budget_bytes_, nvme_auxiliary_bytes_)) / stride;
    return cap > static_cast<size_t>(nvme_pages_) ? cap - static_cast<size_t>(nvme_pages_) : 0;
}

size_t CudaKvPool::ram_free_pages(size_t room) const {
    if (!page_bytes_) return 0;
    const auto capacity = host_capacity_bytes();
    return lease_spare_.size() +
           std::min(capacity - std::min(capacity, checkpoints_.kv_pinned()), room) / page_bytes_;
}

size_t CudaKvPool::total_spill_free_pages() const {
    if (!page_bytes_) return 0;
    const size_t room = pin_room(available_host_());
    const size_t ram = ram_free_pages(room);
    const size_t disk = nvme_free_pages();
    if (!disk || nvme_staging_[0]) return ram + disk;
    // First use needs two aligned staging buffers. Either stay in RAM or
    // reserve at least one page per buffer before promising a mixed spill.
    const size_t staging = nvme_staging_.size() * (nvme_page_stride(page_bytes_) + NvmePageStore::kSectorBytes - 1);
    if (staging > room) return ram;
    return std::max(ram, ram_free_pages(room - staging) + disk);
}

size_t CudaKvPool::demote_host_pages_to_nvme(size_t max_pages) {
    const size_t resident = host_pages_;
    max_pages = std::min(max_pages, resident - std::min(resident, lease_pages_));
    if (!max_pages || !host_pages_ || !nvme_free_pages() || !ensure_nvme_tier()) return 0;
    size_t moved = 0;
    const auto t_demote = TransitionProfiler::Clock::now();
    for (auto& page : host_) {
        if (moved >= max_pages) break;
        if (page.refs == 0 || !page.data || page.nvme_slot >= 0) continue;
        const int64_t slot = nvme_store_->write_page(page.data.get(), page_bytes_);
        if (slot < 0) break;
        page.nvme_slot = slot;
        page.data.reset();
        --host_pages_;
        ++nvme_pages_;
        update_host_pins();
        ++moved;
    }
    if (moved > 0) {
        auto& prof = TransitionProfiler::instance();
        prof.kv_host_demote_ns.fetch_add(TransitionProfiler::elapsed_ns(t_demote), std::memory_order_relaxed);
        prof.kv_host_demote_bytes.fetch_add(static_cast<uint64_t>(moved) * page_bytes_, std::memory_order_relaxed);
    }
    return moved;
}

bool CudaKvPool::grow(int count) {
    if (slabs_.size() == slabs_.capacity()) {
        slabs_.reserve(2 * slabs_.size() + 1);
    }
    const int old_size = static_cast<int>(physical_.size());
    if (physical_.size() + count > physical_.capacity()) {
        physical_.reserve(std::max(2 * physical_.size(), physical_.size() + count));
    }
    void* storage = nullptr;
    const auto status = allocate_(&storage, count * page_bytes_);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return false;
    }
    FUSIONRT_CUDA_CHECK(status);
    auto* data = static_cast<uint8_t*>(storage);
    slabs_.push_back({{data, cudaFree}, count});
    for (int i = 0; i < count; ++i) {
        physical_.push_back({data + i * page_bytes_, 0, i + 1 < count ? old_size + i + 1 : free_});
    }
    free_ = old_size;
    return true;
}

int CudaKvPool::acquire() {
    const int id = free_;
    auto& page = physical_[id];
    free_ = page.next_free;
    page.refs = 1;
    ++pages_;
    return id;
}

void CudaKvPool::drop(int id) {
    if (id < 0) {
        const int index = -id - 1;
        auto& page = host_[index];
        if (--page.refs == 0) {
            if (page.nvme_slot >= 0) {
                if (nvme_store_) nvme_store_->free_page(page.nvme_slot);
                page.nvme_slot = -1;
                --nvme_pages_;
            } else {
                --host_pages_;
                if (host_pages_ + lease_spare_.size() < lease_pages_)
                    lease_spare_.push_back(std::move(page.data));
                else
                    page.data.reset();
                update_host_pins();
            }
            page.next_free = host_free_;
            host_free_ = index;
        }
        return;
    }
    auto& page = physical_[id];
    if (--page.refs == 0) {
        page.next_free = free_;
        free_ = id;
        --pages_;
    }
}

std::vector<CudaKvPool::SpillPage> CudaKvPool::select_spill_pages(std::span<Table* const> paused, int count,
        const Table& active, int first, int requested, size_t host_free) const {
    std::vector<SpillPage> victims;
    std::unordered_map<int, std::vector<SlotPage>> shared;
    std::unordered_set<int> active_writes;
    if (host_free) {
        for (int p = first; p < std::min(requested, static_cast<int>(active.pages_.size())); ++p) {
            const int id = active.pages_[p];
            if (id >= 0 && physical_[id].refs > 1) active_writes.insert(id);
        }
    }
    for (auto* table : paused) {
        for (int p = static_cast<int>(table->pages_.size()) - 1; p >= 0; --p) {
            const int id = table->pages_[p];
            if (id < 0) continue;
            const auto refs = physical_[id].refs;
            if (refs == 1) victims.push_back({id, {{table, p}}});
            else {
                auto& owners = shared[id];
                owners.emplace_back(table, p);
                if (owners.size() == refs) victims.push_back({id, std::move(owners)});
                else if (host_free && owners.size() + 1 == refs && active_writes.contains(id)) {
                    // Save the paused owners' old data, then let the active writer keep its device page.
                    victims.push_back({id, std::move(owners), true});
                    --host_free;
                }
            }
            if (victims.size() == static_cast<size_t>(count)) {
                // A page retained by the active writer needs new host storage, not a tier exchange.
                std::stable_partition(victims.begin(), victims.end(), [](const auto& page) { return page.keep_active; });
                return victims;
            }
        }
    }
    throw KvVramExhausted("KV VRAM exhausted with too few spillable paused or copy-on-write pages");
}

void CudaKvPool::publish_spilled_page(const SpillPage& page, int host_id) {
    ++page_outs_;
    for (const auto& [table, index] : page.owners) {
        table->pages_[index] = -host_id - 1;
        table->published_ = std::min(table->published_, index);
        ++table->spilled_;
    }
}

void CudaKvPool::spill_pages_to_host(CudaContext& ctx, std::span<const SpillPage> victims) {
    if (victims.empty()) return;
    host_.reserve(host_.size() + victims.size());
    const size_t available = available_host_();
    const auto room = pin_room(available);
    const auto prepaid = std::min(victims.size(), lease_spare_.size());
    size_t ram_free = ram_free_pages(room);
    // Pressure changes the preferred tier, not the sum of usable backing.
    // Reserve room on disk only for whole pages left after auxiliary blobs.
    // If the directory/staging is unavailable, keep the real host fallback.
    const auto on_disk = std::min(victims.size() - prepaid, nvme_free_pages());
    const bool pressure = on_disk && available < elastic_host::free_watermark_bytes();
    if (on_disk && (pressure || ram_free < victims.size())) {
        const auto required_ram = victims.size() - on_disk;
        if (required_ram > ram_free)
            throw KvVramExhausted("Not enough host or NVMe KV storage");
        const bool cold = !nvme_staging_[0];
        if (ensure_nvme_tier((required_ram - prepaid) * page_bytes_) && nvme_store_->has_capacity_for(on_disk)) {
            // Do not rely on the OS having already charged fresh pinned pages.
            const auto staging = cold ? nvme_staging_.size() *
                (nvme_batch_pages_ * nvme_store_->aligned_page_bytes() + NvmePageStore::kSectorBytes - 1) : 0;
            ram_free = ram_free_pages(std::min(room - std::min(room, staging), pin_room(available_host_())));
            if (pressure) ram_free = std::min(ram_free, required_ram);
        } else if (ram_free < victims.size()) {
            throw KvVramExhausted("NVMe KV staging is unavailable");
        }
    }

    std::vector<PinnedPage> ram_batch;
    std::vector<size_t> ram_indices;
    std::vector<size_t> nvme_indices;
    ram_batch.reserve(victims.size());
    ram_indices.reserve(victims.size());

    bool tried_ram_alloc = false;
    const auto ram_alloc_t0 = TransitionProfiler::Clock::now();
    for (size_t i = 0; i < victims.size(); ++i) {
        if (i < prepaid) {
            ram_indices.push_back(i);
            --ram_free;
            continue;
        }
        if (ram_free > 0) {
            tried_ram_alloc = true;
            uint8_t* data = nullptr;
            const auto status = cuda_host_alloc(&data, page_bytes_);
            if (status == cudaSuccess) {
                ram_batch.emplace_back(data, cuda_host_free);
                ram_indices.push_back(i);
                --ram_free;
                continue;
            }
            if (status == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                ram_free = 0;
                if (nvme_budget_bytes_ == 0) {
                    throw KvVramExhausted("Unable to allocate pinned host KV memory");
                }
            } else {
                FUSIONRT_CUDA_CHECK(status);
            }
        }
        nvme_indices.push_back(i);
    }
    if (tried_ram_alloc) {
        TransitionProfiler::instance().kv_ram_alloc_ns.fetch_add(
            TransitionProfiler::elapsed_ns(ram_alloc_t0), std::memory_order_relaxed);
    }

    if (!nvme_indices.empty() && (!ensure_nvme_tier() || !nvme_store_->has_capacity_for(nvme_indices.size()))) {
        throw KvVramExhausted("Unable to allocate pinned host or NVMe KV storage");
    }

    auto alloc_host_entry = [&]() -> int {
        int id = host_free_;
        if (id < 0) {
            id = static_cast<int>(host_.size());
            host_.emplace_back();
        } else {
            host_free_ = host_[id].next_free;
        }
        return id;
    };

    if (!ram_indices.empty()) {
        try {
            const auto ram_d2h_t0 = TransitionProfiler::Clock::now();
            for (size_t k = 0; k < ram_indices.size(); ++k) {
                const auto& page = physical_[victims[ram_indices[k]].device_id];
                // Keep preallocated pages in the pool until all IO succeeds.
                auto* dst = k < prepaid ? lease_spare_[lease_spare_.size() - 1 - k].get()
                                        : ram_batch[k - prepaid].get();
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, page.data, page_bytes_,
                                                    cudaMemcpyDeviceToHost, ctx.stream()));
            }
            ctx.synchronize();
            auto& prof = TransitionProfiler::instance();
            prof.kv_ram_d2h_ns.fetch_add(
                TransitionProfiler::elapsed_ns(ram_d2h_t0), std::memory_order_relaxed);
            prof.kv_ram_bytes.fetch_add(
                static_cast<uint64_t>(ram_indices.size()) * page_bytes_, std::memory_order_relaxed);
        } catch (...) {
            (void)cudaStreamSynchronize(ctx.stream());
            throw;
        }
    }

    std::vector<int64_t> nvme_slots;
    if (!nvme_indices.empty()) {
        nvme_slots.reserve(nvme_indices.size());
        try {
            std::array<CudaTimingEvent, 2> ready;
            const size_t stride = nvme_store_->aligned_page_bytes();
            const auto stage = [&](size_t begin, size_t buffer) {
                const auto count = std::min(nvme_batch_pages_, nvme_indices.size() - begin);
                auto* dst = aligned_nvme_staging(buffer);
                for (size_t k = 0; k < count; ++k) {
                    const auto& page = physical_[victims[nvme_indices[begin + k]].device_id];
                    std::memset(dst + k * stride + page_bytes_, 0, stride - page_bytes_);
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst + k * stride, page.data, page_bytes_,
                                                        cudaMemcpyDeviceToHost, ctx.stream()));
                }
                ready[buffer].record(ctx.stream());
            };
            auto t_d2h_wait = TransitionProfiler::Clock::now();
            stage(0, 0);
            for (size_t begin = 0, buffer = 0; begin < nvme_indices.size(); begin += nvme_batch_pages_, buffer ^= 1) {
                const size_t next = begin + nvme_batch_pages_;
                if (next < nvme_indices.size()) stage(next, buffer ^ 1);
                ready[buffer].synchronize();
                auto& prof = TransitionProfiler::instance();
                prof.kv_nvme_d2h_wait_ns.fetch_add(
                    TransitionProfiler::elapsed_ns(t_d2h_wait), std::memory_order_relaxed);
                std::vector<int64_t> slots;
                const size_t batch_pages = std::min(nvme_batch_pages_, nvme_indices.size() - begin);
                const auto t_write = TransitionProfiler::Clock::now();
                const bool ok = nvme_store_->write_pages_aligned(aligned_nvme_staging(buffer), batch_pages, slots);
                const uint64_t write_ns = TransitionProfiler::elapsed_ns(t_write);
                if (!ok)
                    throw KvVramExhausted("Failed to write KV pages to NVMe tier");
                prof.kv_nvme_write_ns.fetch_add(write_ns, std::memory_order_relaxed);
                prof.kv_nvme_write_bytes.fetch_add(static_cast<uint64_t>(batch_pages) * stride, std::memory_order_relaxed);
                prof.kv_nvme_write_batches.fetch_add(1, std::memory_order_relaxed);
                nvme_slots.insert(nvme_slots.end(), slots.begin(), slots.end());
                t_d2h_wait = TransitionProfiler::Clock::now();
            }
        } catch (...) {
            (void)cudaStreamSynchronize(ctx.stream());
            for (const int64_t s : nvme_slots) nvme_store_->free_page(s);
            throw;
        }
    }

    for (size_t k = 0; k < ram_indices.size(); ++k) {
        const auto& victim = victims[ram_indices[k]];
        const int id = alloc_host_entry();
        auto& memory = k < prepaid ? lease_spare_.back() : ram_batch[k - prepaid];
        host_[id] = {std::move(memory), victim.owners.size(), -1, -1};
        if (k < prepaid) lease_spare_.pop_back();
        ++host_pages_;
        for (size_t j = 0; j < victim.owners.size(); ++j) drop(victim.device_id);
        publish_spilled_page(victim, id);
    }
    update_host_pins();
    for (size_t k = 0; k < nvme_indices.size(); ++k) {
        const auto& victim = victims[nvme_indices[k]];
        const int id = alloc_host_entry();
        host_[id] = {{nullptr, cuda_host_free}, victim.owners.size(), -1, nvme_slots[k]};
        ++nvme_pages_;
        for (size_t j = 0; j < victim.owners.size(); ++j) drop(victim.device_id);
        publish_spilled_page(victim, id);
    }
    // Keep new sessions out of newly freed high pages after bulk archival.
    if (slabs_.size() > 1 && free_ > 0) rebuild_free_list();
}

void CudaKvPool::exchange_spilled_pages(CudaContext& ctx, Table& table, int requested,
                                       std::span<const SpillPage> victims) {
    if (victims.empty()) return;
    std::vector<int> incoming;
    const int kept = std::min(requested, static_cast<int>(table.pages_.size()));
    for (int p = 0; p < kept && incoming.size() < victims.size(); ++p) {
        const int id = table.pages_[p];
        if (id < 0 && host_[-id - 1].refs == 1 && host_[-id - 1].nvme_slot < 0) incoming.push_back(p);
    }
    if (incoming.size() != victims.size()) {
        throw KvVramExhausted("KV VRAM exhausted and host KV budget cannot hold the spill");
    }
    // Reuse only incoming pinned pages: a failed in-place NVMe write would
    // invalidate the last copy of the incoming KV state.
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const size_t aligned = detail::checked_align_up(arena.used(), size_t{256});
    const size_t chunk = std::min(page_bytes_, arena.capacity() - std::min(arena.capacity(), aligned));
    if (chunk == 0) throw KvVramExhausted("No CUDA scratch available for a full-tier KV exchange");
    auto* scratch = arena.alloc(chunk);
    try {
        const auto stream = ctx.stream();
        for (size_t i = 0; i < victims.size(); ++i) {
            auto* gpu = physical_[victims[i].device_id].data;
            const int host_id = -table.pages_[incoming[i]] - 1;
            auto& hpage = host_[host_id];
            {
                auto* host = hpage.data.get();
                for (size_t offset = 0; offset < page_bytes_; offset += chunk) {
                    const size_t bytes = std::min(chunk, page_bytes_ - offset);
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(scratch, gpu + offset, bytes, cudaMemcpyDeviceToDevice, stream));
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu + offset, host + offset, bytes, cudaMemcpyHostToDevice, stream));
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(host + offset, scratch, bytes, cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        ctx.synchronize();
    } catch (...) {
        (void)cudaStreamSynchronize(ctx.stream());
        arena.reset(mark);
        throw;
    }
    arena.reset(mark);
    for (size_t i = 0; i < victims.size(); ++i) {
        const auto& victim = victims[i];
        const int host_id = -table.pages_[incoming[i]] - 1;
        table.pages_[incoming[i]] = victim.device_id;
        physical_[victim.device_id].refs = 1;
        host_[host_id].refs = victim.owners.size();
        publish_spilled_page(victim, host_id);
    }
    page_ins_ += incoming.size();
    table.spilled_ -= static_cast<int>(incoming.size());
    table.published_ = std::min(table.published_, incoming.front());
}

int CudaKvPool::spilled_pages(const Table& table, int tokens) const {
    if (!table.spilled_) return 0;
    const auto end = table.pages_.begin() + std::min(kv_pages_for(tokens), static_cast<int>(table.pages_.size()));
    return static_cast<int>(std::count_if(table.pages_.begin(), end, [](int id) { return id < 0; }));
}

size_t CudaKvPool::nvme_auxiliary_capacity() const {
    const size_t pages = nvme_store_ ? nvme_store_->extent_bytes() : 0;
    const size_t page_room = nvme_budget_bytes_ - std::min(nvme_budget_bytes_, pages);
    return page_room - std::min(page_room, nvme_auxiliary_bytes_);
}

void CudaKvPool::set_nvme_auxiliary_bytes(size_t bytes) {
    if (bytes == nvme_auxiliary_bytes_) return;
    nvme_auxiliary_bytes_ = bytes;
    update_nvme_budget();
}

void CudaKvPool::update_nvme_budget() {
    const auto remaining = nvme_budget_bytes_ - std::min(nvme_budget_bytes_, nvme_auxiliary_bytes_);
    checkpoints_.set_cold_nvme_budget(nvme_staging_[0] ? 0 : remaining);
    if (nvme_store_) {
        // NvmePageStore's public zero ceiling means unlimited; use a sub-sector ceiling to disable writes.
        nvme_store_->set_budget_bytes(std::max(size_t{1}, remaining));
    }
}

bool CudaKvPool::export_pages(CudaContext& ctx, const Table& table, int tokens,
                              const std::function<bool(std::span<const uint8_t>)>& consume) {
    if (!page_bytes_) return true;
    const int count = kv_pages_for(tokens);
    if (count > static_cast<int>(table.pages_.size())) return false;
    std::vector<uint8_t> scratch(page_bytes_);
    for (int p = 0; p < count; ++p) {
        const int id = table.pages_[p];
        if (id >= 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(scratch.data(), physical_[id].data, page_bytes_,
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
            if (!consume(scratch)) return false;
        } else {
            const auto& h = host_[-id - 1];
            if (h.nvme_slot >= 0) {
                if (!nvme_store_ || !nvme_store_->read_page(h.nvme_slot, scratch.data(), page_bytes_) ||
                    !consume(scratch)) return false;
            } else if (!consume({h.data.get(), page_bytes_})) return false;
        }
    }
    return true;
}

bool CudaKvPool::import_pages(CudaContext& ctx, std::span<const CudaKvView> layers, Table& table,
    int tokens, const std::function<bool(const std::function<bool(std::span<const uint8_t>)>&)>& read,
    const std::function<void(size_t, bool)>& reclaim) {
    try {
        if (!layers.empty()) ensure(ctx, layers, table, 0, tokens, {}, reclaim);
        const auto count = table.pages_.size();
        size_t page = 0;
        std::array<PinnedPage, 2> staging{PinnedPage{nullptr, cuda_host_free}, PinnedPage{nullptr, cuda_host_free}};
        const size_t batch = count ? std::clamp((size_t{8} << 20) / page_bytes_, size_t{1}, size_t{32}) : 1;
        if (count) for (auto& buffer : staging) {
            uint8_t* p = nullptr;
            if (cuda_host_alloc(&p, batch * page_bytes_) == cudaSuccess) buffer.reset(p);
            else (void)cudaGetLastError();
        }
        const bool pipelined = staging[0] && staging[1];
        std::array<CudaTimingEvent, 2> done;
        size_t staged = 0, buffer = 0;
        std::array<bool, 2> busy{};
        const auto flush = [&] {
            if (!staged) return;
            const size_t first = page - staged;
            for (size_t i = 0; i < staged; ++i)
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(physical_[table.pages_[first + i]].data,
                    staging[buffer].get() + i * page_bytes_, page_bytes_, cudaMemcpyHostToDevice, ctx.stream()));
            done[buffer].record(ctx.stream());
            busy[buffer] = true;
            buffer ^= 1;
            staged = 0;
        };
        bool ok = false;
        try {
            ok = read([&](std::span<const uint8_t> bytes) {
                if (bytes.size() != page_bytes_) return false;
                if (page >= count) return true;  // still consume outer checksum for unneeded suffix
                if (pipelined) {
                    if (!staged && busy[buffer]) {
                        done[buffer].synchronize();
                        busy[buffer] = false;
                    }
                    std::memcpy(staging[buffer].get() + staged * page_bytes_, bytes.data(), page_bytes_);
                    ++staged;
                    ++page;
                    if (staged == batch) flush();
                } else {
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(physical_[table.pages_[page++]].data,
                        bytes.data(), page_bytes_, cudaMemcpyHostToDevice, ctx.stream()));
                    ctx.synchronize();
                }
                return true;
            });
            if (ok) flush();
            ctx.synchronize();
        } catch (...) {
            (void)cudaStreamSynchronize(ctx.stream());  // wait before RAII staging is released
            throw;
        }
        if (ok && page == count) return true;
    } catch (...) {
        truncate(table, 0);
        throw;
    }
    truncate(table, 0);
    return false;
}

int CudaKvPool::nvme_spilled_pages(const Table& table, int tokens) const {
    if (!table.spilled_) return 0;
    const auto end = table.pages_.begin() + std::min(kv_pages_for(tokens), static_cast<int>(table.pages_.size()));
    return static_cast<int>(std::count_if(table.pages_.begin(), end,
        [&](int id) { return id < 0 && host_[-id - 1].nvme_slot >= 0; }));
}

void CudaKvPool::restore_page_batch(CudaContext& ctx, Table& table, std::vector<std::pair<int, int>>& batch) {
    if (batch.empty()) return;
    bool aux_used = false;
    try {
        std::vector<std::pair<int64_t, int>> disk;
        std::vector<std::pair<const uint8_t*, int>> ram;
        for (auto& [index, id] : batch) {
            id = acquire();
            const auto& hpage = host_[-table.pages_[index] - 1];
            if (hpage.nvme_slot >= 0) disk.emplace_back(hpage.nvme_slot, id);
            else ram.emplace_back(hpage.data.get(), id);
        }
        // When both Host RAM and NVMe pages are being restored and an auxiliary
        // stream is available, overlap pinned-RAM H2D on aux_stream with NVMe
        // disk reads + double-buffered H2D staging on the main stream.
        const bool overlap_ram_nvme = !ram.empty() && !disk.empty() && ctx.aux_stream() != nullptr;
        const auto ram_stream = overlap_ram_nvme ? ctx.aux_stream() : ctx.stream();
        if (overlap_ram_nvme) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_fork_event(), ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(ram_stream, ctx.aux_fork_event(), 0));
            aux_used = true;
        }
        for (const auto& [src, id] : ram) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(physical_[id].data, src, page_bytes_,
                                                cudaMemcpyHostToDevice, ram_stream));
        }
        if (aux_used) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_join_event(), ram_stream));
        }
        if (!disk.empty()) {
            if (!nvme_store_ || !nvme_staging_[0])
                throw KvVramExhausted("NVMe KV staging is unavailable");
            std::array<CudaTimingEvent, 2> done;
            std::vector<int64_t> slots;
            slots.reserve(nvme_batch_pages_);
            const auto stride = nvme_store_->aligned_page_bytes();
            for (size_t begin = 0, buffer = 0; begin < disk.size(); begin += nvme_batch_pages_, buffer ^= 1) {
                if (begin >= 2 * nvme_batch_pages_) done[buffer].synchronize();
                const size_t count = std::min(nvme_batch_pages_, disk.size() - begin);
                slots.clear();
                for (size_t k = 0; k < count; ++k) slots.push_back(disk[begin + k].first);
                auto* src = aligned_nvme_staging(buffer);
                const auto t_read = TransitionProfiler::Clock::now();
                const bool ok = nvme_store_->read_pages_aligned(slots, src);
                const uint64_t read_ns = TransitionProfiler::elapsed_ns(t_read);
                if (!ok)
                    throw KvVramExhausted("Failed to restore KV pages from NVMe tier");
                auto& prof = TransitionProfiler::instance();
                prof.kv_nvme_read_ns.fetch_add(read_ns, std::memory_order_relaxed);
                prof.kv_nvme_read_bytes.fetch_add(static_cast<uint64_t>(count) * stride, std::memory_order_relaxed);
                for (size_t k = 0; k < count; ++k) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(physical_[disk[begin + k].second].data,
                        src + k * stride, page_bytes_, cudaMemcpyHostToDevice, ctx.stream()));
                }
                done[buffer].record(ctx.stream());
            }
        }
        if (aux_used) {
            FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ctx.aux_join_event(), 0));
        }
        ctx.synchronize();
    } catch (...) {
        if (aux_used && ctx.aux_stream()) (void)cudaStreamSynchronize(ctx.aux_stream());
        (void)cudaStreamSynchronize(ctx.stream());
        for (const auto& entry : batch) {
            if (entry.second >= 0) drop(entry.second);
        }
        throw;
    }
    int first_changed = batch.front().first;
    for (const auto& [index, id] : batch) {
        first_changed = std::min(first_changed, index);
        drop(table.pages_[index]);
        table.pages_[index] = id;
    }
    page_ins_ += batch.size();
    table.spilled_ -= static_cast<int>(batch.size());
    table.published_ = std::min(table.published_, first_changed);
}

void CudaKvPool::restore_pages_from_host(CudaContext& ctx, Table& table, int requested) {
    std::vector<std::pair<int, int>> batch;
    const int kept = std::min(requested, static_cast<int>(table.pages_.size()));
    for (int p = 0; p < kept; ++p) {
        if (table.pages_[p] < 0) batch.emplace_back(p, -1);
    }
    restore_page_batch(ctx, table, batch);
}

int CudaKvPool::restore_selected_pages(CudaContext& ctx, Table& table, std::span<const int> page_indices,
                                       std::span<const CudaKvView> layers) {
    if (!table.spilled_ || page_indices.empty()) return 0;
    std::vector<int> unique(page_indices.begin(), page_indices.end());
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    std::vector<std::pair<int, int>> batch;
    batch.reserve(unique.size());
    const int total = static_cast<int>(table.pages_.size());
    for (const int p : unique) {
        if (p >= 0 && p < total && table.pages_[p] < 0) batch.emplace_back(p, -1);
    }
    if (batch.empty()) return 0;
    const int free_now = static_cast<int>(physical_.size()) - pages_;
    if (static_cast<int>(batch.size()) > free_now) {
        const int need = static_cast<int>(batch.size()) - free_now;
        if (!grow(need)) {
            throw KvVramExhausted("Insufficient VRAM pages for selective sparse KV restore");
        }
    }
    restore_page_batch(ctx, table, batch);
    if (!layers.empty()) {
        // Publish each restored sparse page pointer directly into the device page
        // tables without forcing untouched spilled pages to be restored.
        std::vector<uint8_t*> host_ptrs(batch.size());
        size_t offset = 0;
        bool pushed = false;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].pages) continue;
            for (size_t k = 0; k < batch.size(); ++k) {
                const int p = batch[k].first;
                if (p < layers[i].max_pages) {
                    host_ptrs[k] = physical_[table.pages_[p]].data + offset;
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                        layers[i].pages + p, &host_ptrs[k], sizeof(uint8_t*),
                        cudaMemcpyHostToDevice, ctx.stream()));
                    pushed = true;
                }
            }
            offset += layers[i].page_bytes();
        }
        if (pushed) ctx.synchronize();
    }
    return static_cast<int>(batch.size());
}

int CudaKvPool::missing_pages(const Table& table, int first, int requested) const {
    const int existing = static_cast<int>(table.pages_.size());
    int needed = std::max(0, requested - existing);
    for (int p = table.spilled_ > 0 ? 0 : first; p < std::min(requested, existing); ++p) {
        const int id = table.pages_[p];
        needed += id < 0 || (p >= first && physical_[id].refs > 1);
    }
    return std::max(0, needed - (static_cast<int>(physical_.size()) - pages_));
}

int CudaKvPool::growable_pages(int missing) const {
    return vram_budget_bytes_ == 0 ? missing : static_cast<int>(
        std::min(static_cast<size_t>(missing), (vram_budget_bytes_ - reserved_bytes()) / page_bytes_));
}

size_t CudaKvPool::pending_growth_bytes(const Table& table, int first_write, int tokens) const {
    if (!page_bytes_ || tokens <= 0) return 0;
    const int requested = kv_pages_for(tokens);
    const int first = first_write < tokens ? first_write / kKvPageTokens : requested;
    return static_cast<size_t>(growable_pages(missing_pages(table, first, requested))) * page_bytes_;
}

void CudaKvPool::ensure(CudaContext& ctx, std::span<const CudaKvView> layers, Table& table,
                        int first_write, int tokens, std::span<Table* const> paused,
                        const std::function<void(size_t, bool)>& reclaim) {
    if (tokens <= 0 || layers.empty()) return;
    const int requested = kv_pages_for(tokens);
    const int existing = static_cast<int>(table.pages_.size());
    const int first = first_write < tokens ? first_write / kKvPageTokens : requested;
    if (requested > layers.front().max_pages) throw std::invalid_argument("KV position exceeds context");
    if (page_bytes_ == 0) {
        for (const auto& layer : layers) page_bytes_ += layer.page_bytes();
    }
    if (vram_budget_bytes_ && static_cast<size_t>(requested) > vram_budget_bytes_ / page_bytes_)
        throw std::invalid_argument("Active KV needs " + std::to_string(requested * page_bytes_) +
            " bytes, exceeding the " + std::to_string(vram_budget_bytes_) + "-byte KV budget");
    const int missing = missing_pages(table, first, requested);
    if (missing > 0) {
        const int growth = growable_pages(missing);
        int to_spill = missing - growth;
        const auto target = reserved_bytes() + growth * page_bytes_;
        if (growth > 0 && reclaim) reclaim(target, false);
        if (growth > 0 && !grow(growth)) {
            int remaining = growth;
            if (reclaim) {
                reclaim(target, true);
                if (grow(growth)) remaining = 0;
            }
            // A single large slab can fail even when smaller allocations still fit.
            for (int chunk = growth / 2; chunk > 0 && remaining > 0; chunk /= 2) {
                while (chunk <= remaining && grow(chunk)) remaining -= chunk;
            }
            to_spill += remaining;
        }
        if (to_spill > 0) {
            const size_t host_free = total_spill_free_pages();
            const auto victims = select_spill_pages(paused, to_spill, table, first, requested, host_free);
            const std::span<const SpillPage> batch(victims);
            const size_t spill = std::min(host_free, batch.size());
            exchange_spilled_pages(ctx, table, requested, batch.subspan(spill));
            spill_pages_to_host(ctx, batch.first(spill));
        }
    }
    if (static_cast<size_t>(requested) > table.pages_.capacity()) {
        table.pages_.reserve(std::max(static_cast<size_t>(requested), 2 * table.pages_.size()));
    }
    if (table.spilled_ > 0) restore_pages_from_host(ctx, table, requested);
    for (int p = std::min(first, existing); p < requested; ++p) {
        const int old = p < existing ? table.pages_[p] : -1;
        if (old >= 0 && physical_[old].refs == 1) continue;
        const int id = acquire();
        auto* data = physical_[id].data;
        if (old >= 0) {
            table.pages_[p] = id;
            table.published_ = std::min(table.published_, p);
            drop(old);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(data, physical_[old].data, page_bytes_,
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
        } else {
            table.pages_.push_back(id);
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(data, 0, page_bytes_, ctx.stream()));
        }
    }
    const int added = requested - table.published_;
    if (added <= 0) return;
    std::vector<uint8_t*> entries(layers.size() * added);
    size_t offset = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!layers[i].pages) continue;  // Shared KV layers have no page table.
        auto* entry = entries.data() + i * added;
        for (int p = 0; p < added; ++p) entry[p] = physical_[table.pages_[table.published_ + p]].data + offset;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layers[i].pages + table.published_, entry, added * sizeof(*entry),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        offset += layers[i].page_bytes();
    }
    ctx.synchronize();
    table.published_ = requested;
}

void CudaKvPool::fork(Table& dst, const Table& src, int tokens) {
    const int kept = std::min(kv_pages_for(tokens), static_cast<int>(src.pages_.size()));
    if (&dst == &src) {
        truncate(dst, tokens);
        return;
    }
    std::vector<int> prefix(src.pages_.begin(), src.pages_.begin() + kept);
    int spilled = 0;
    for (int id : prefix) {
        if (id < 0) {
            ++host_[-id - 1].refs;
            ++spilled;
        } else {
            ++physical_[id].refs;
        }
    }
    truncate(dst, 0);
    dst.pages_ = std::move(prefix);
    dst.spilled_ = spilled;
}

void CudaKvPool::truncate(Table& table, int tokens) {
    const int kept = std::min(kv_pages_for(tokens), static_cast<int>(table.pages_.size()));
    while (table.pages_.size() > static_cast<size_t>(kept)) {
        table.spilled_ -= table.pages_.back() < 0;
        drop(table.pages_.back());
        table.pages_.pop_back();
    }
    table.published_ = std::min(table.published_, kept);
}

bool CudaKvPool::spill_table_to_host(CudaContext& ctx, Table& table) {
    return spill_table_suffix_to_host(ctx, table, 0);
}

// Count only pages whose residency or ownership would actually change.
// Partial prefix pages stay shared until a writer performs copy-on-write.
size_t CudaKvPool::private_device_pages(const Table& table, int keep_prefix_tokens,
                                       std::span<const Table* const> retiring_owners) const {
    const auto begin = std::min(table.pages_.size(), static_cast<size_t>(kv_pages_for(keep_prefix_tokens)));
    // fork() shares a prefix at identical logical page indices. Count the
    // references that disappear on eviction or become archive-only together.
    std::vector<size_t> retiring;
    for (const auto* owner : retiring_owners) {
        const size_t end = std::min(table.pages_.size(), owner->pages_.size());
        if (end <= begin || static_cast<size_t>(owner->spilled_) == owner->pages_.size()) continue;
        if (retiring.empty()) retiring.resize(table.pages_.size() - begin);
        for (size_t p = begin; p < end; ++p)
            if (owner->pages_[p] == table.pages_[p]) ++retiring[p - begin];
    }
    size_t required = 0;
    for (size_t p = begin; p < table.pages_.size(); ++p) {
        const int id = table.pages_[p];
        if (id >= 0 && physical_[id].refs == 1 + (retiring.empty() ? 0 : retiring[p - begin]))
            ++required;
    }
    return required;
}

size_t CudaKvPool::private_spill_pages(const Table& table) const {
    if (!table.spilled_) return 0;
    return static_cast<size_t>(std::count_if(table.pages_.begin(), table.pages_.end(),
        [&](int id) { return id < 0 && host_[-id - 1].refs == 1; }));
}

bool CudaKvPool::spill_table_suffix_to_host(CudaContext& ctx, Table& table, int keep_prefix_tokens) {
    std::vector<SpillPage> victims;
    for (int p = kv_pages_for(keep_prefix_tokens); p < static_cast<int>(table.pages_.size()); ++p) {
        const int id = table.pages_[p];
        if (id >= 0 && physical_[id].refs == 1) victims.push_back({id, {{&table, p}}});
    }
    if (victims.size() > total_spill_free_pages()) return false;
    try {
        spill_pages_to_host(ctx, victims);
        return true;
    } catch (const KvVramExhausted&) {
        return false;
    }
}

bool CudaKvPool::spill_tables_to_host(CudaContext& ctx, std::span<Table* const> tables) {
    return spill_owned_pages(ctx, tables, true);
}

bool CudaKvPool::spill_orphaned_vram_pages(CudaContext& ctx, std::span<Table* const> tables) {
    return spill_owned_pages(ctx, tables, false);
}

bool CudaKvPool::spill_owned_pages(CudaContext& ctx, std::span<Table* const> tables, bool require_all) {
    std::unordered_map<int, std::vector<SlotPage>> grouped;
    for (Table* table : tables) {
        if (!table) continue;
        for (int p = 0; p < static_cast<int>(table->pages_.size()); ++p) {
            const int id = table->pages_[p];
            if (id < 0) continue;
            grouped[id].push_back({table, p});
        }
    }
    if (grouped.empty()) return true;
    if (page_bytes_ == 0) return false;
    std::vector<SpillPage> victims;
    victims.reserve(grouped.size());
    for (auto& [id, owners] : grouped) {
        if (owners.size() != physical_[id].refs) {
            if (require_all) return false;
            continue;
        }
        victims.push_back({id, std::move(owners)});
    }
    std::sort(victims.begin(), victims.end(), [](const SpillPage& a, const SpillPage& b) {
        return a.device_id < b.device_id;
    });
    const size_t host_free = total_spill_free_pages();
    if (victims.size() > host_free) return false;
    try {
        spill_pages_to_host(ctx, victims);
        return true;
    } catch (const KvVramExhausted&) {
        return false;
    }
}

void CudaKvPool::release_unused_tail() {
    const auto prior = physical_.size();
    while (!slabs_.empty()) {
        const int n = slabs_.back().pages;
        if (std::any_of(physical_.end() - n, physical_.end(), [](const auto& p) { return p.refs != 0; }))
            break;
        physical_.resize(physical_.size() - n);
        slabs_.pop_back();
    }
    if (prior == physical_.size()) return;
    rebuild_free_list();
}

// The GPU uses stable addresses. Only the CPU tables need new indices
// when an unused slab sits between two live allocations.
void CudaKvPool::release_empty_slabs(std::span<Table* const> owners) {
    release_unused_tail();
    if (slabs_.size() < 2 || physical_.size() == static_cast<size_t>(pages_)) return;
    std::vector<int> ids(physical_.size(), -1);
    int first = 0, kept = 0;
    for (const auto& slab : slabs_) {
        const auto start = physical_.begin() + first;
        if (std::any_of(start, start + slab.pages, [](const auto& p) { return p.refs != 0; })) {
            for (int i = 0; i < slab.pages; ++i) ids[first + i] = kept++;
        }
        first += slab.pages;
    }
    if (first == kept) return;
    // Do not renumber a shared page if any owner is missing.
    std::vector<size_t> refs(physical_.size());
    for (size_t i = 0; i < owners.size(); ++i) {
        auto* table = owners[i];
        if (!table || std::ranges::find(owners.first(i), table) != owners.first(i).end()) return;
        for (int id : table->pages_) if (id >= 0) ++refs[id];
    }
    for (int i = 0; i < first; ++i) if (refs[i] != physical_[i].refs) return;

    for (auto* table : owners)
        for (int& id : table->pages_) if (id >= 0) id = ids[id];
    for (int i = 0; i < first; ++i)
        if (ids[i] >= 0) physical_[ids[i]] = physical_[i];
    physical_.resize(kept);
    int index = 0;
    for (auto& slab : slabs_) {
        if (ids[index] < 0) slab.data.reset();
        index += slab.pages;
    }
    std::erase_if(slabs_, [](const auto& slab) { return !slab.data; });
    rebuild_free_list();
}

void CudaKvPool::rebuild_free_list() {
    free_ = -1;
    for (int i = static_cast<int>(physical_.size()) - 1; i >= 0; --i) {
        if (physical_[i].refs != 0) continue;
        physical_[i].next_free = free_;
        free_ = i;
    }
}

void CudaKvPool::release() {
    page_ins_ = page_outs_ = 0;
    slabs_.clear();
    physical_.clear();
    pages_ = 0;
    page_bytes_ = 0;
    free_ = -1;
    host_.clear();
    host_pages_ = 0;
    lease_pages_ = 0;
    update_host_pins();
    nvme_pages_ = 0;
    host_free_ = -1;
    nvme_store_.reset();
    for (auto& buffer : nvme_staging_) buffer.reset();
    nvme_batch_pages_ = 0;
    update_nvme_budget();
}

CudaArena::~CudaArena() {
    release();
}

void CudaArena::init(size_t capacity_bytes) {
    release();
    if (capacity_bytes == 0) return;
    FUSIONRT_CUDA_CHECK(cudaMalloc(&base_, capacity_bytes));
    FUSIONRT_CU_CHECK(cuCtxGetCurrent(&context_));
    FUSIONRT_CUDA_CHECK(cudaMemset(base_, 0, capacity_bytes));
    // Uploads use a non-blocking stream and do not wait for the default-stream memset.
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    capacity_ = capacity_bytes;
    offset_ = 0;
}

void CudaArena::release() {
    if (base_) {
        const CudaDeviceGuard device(context_, std::nothrow);
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    context_ = nullptr;
    reset();
}

void* CudaArena::alloc(size_t bytes, size_t alignment) {
    const auto aligned = detail::checked_align_up(offset_, alignment);
    if (aligned > capacity_ || bytes > capacity_ - aligned) {
        std::ostringstream oss;
        oss << "CudaArena OOM: requested " << bytes << " bytes at offset " << aligned
            << " exceeds capacity " << capacity_;
        throw CudaArenaExhausted(oss.str());
    }
    void* ptr = base_ ? static_cast<uint8_t*>(base_) + aligned : nullptr;
    offset_ = aligned + bytes;
    if (track_peak_) peak_ = std::max(peak_, offset_);
    return ptr;
}

Tensor CudaArena::alloc_tensor(const std::vector<int64_t>& shape, DType dt, const std::string& name) {
    Tensor t = Tensor::from_shape(shape, dt, Backend::CUDA);
    t.name = name;
    t.data = alloc(t.nbytes());
    return t;
}

CudaGraphExec::~CudaGraphExec() {
    reset();
}

void CudaGraphExec::reset() {
    const CudaDeviceGuard device(context_, std::nothrow);
    if (exec_) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
    context_ = nullptr;
}

void CudaGraphExec::capture(cudaStream_t stream, const std::function<void()>& fn) {
    const auto context = stream_context(stream);
    if (context_ && context_ != context) throw std::invalid_argument("CUDA graph belongs to a different context");
    const CudaDeviceGuard device(context);
    CudaGraphExec next;
    next.context_ = context;
    const std::lock_guard capture_guard(cuda_graph_submission_mutex());
    const auto end_capture = [stream](cudaGraph_t* graph) {
        const auto status = cudaStreamEndCapture(stream, graph);
        if (status == cudaErrorStreamCaptureInvalidated && cudaPeekAtLastError() == status)
            (void)cudaGetLastError(); // Do not carry a discarded capture's error into eager fallback.
        return status;
    };
    // Use ThreadLocal capture mode so unrelated background threads (e.g. async
    // pinned-L2 packing, MoE prefetch/swap, or HTTP workers) calling cudaHostAlloc
    // or cudaMemcpy on other streams cannot poison graph capture on this thread.
    FUSIONRT_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        fn();
    } catch (...) {
        cudaGraph_t aborted = nullptr;
        (void)end_capture(&aborted);
        if (aborted) cudaGraphDestroy(aborted);
        throw;
    }
    FUSIONRT_CUDA_CHECK(end_capture(&next.graph_));
    FUSIONRT_CUDA_CHECK(instantiate_(&next.exec_, next.graph_));
    std::swap(context_, next.context_);
    std::swap(graph_, next.graph_);
    std::swap(exec_, next.exec_);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
void CudaGraphExec::capture_while(cudaStream_t stream,
                                  const std::function<void(cudaGraphConditionalHandle)>& init_fn,
                                  const std::function<void(cudaGraphConditionalHandle)>& body_fn) {
    const auto context = stream_context(stream);
    if (context_ && context_ != context) throw std::invalid_argument("CUDA graph belongs to a different context");
    const CudaDeviceGuard device(context);
    CudaGraphExec next;
    next.context_ = context;
    const std::lock_guard capture_guard(cuda_graph_submission_mutex());
    const auto end_capture = [stream](cudaGraph_t* graph) {
        const auto status = cudaStreamEndCapture(stream, graph);
        if (status == cudaErrorStreamCaptureInvalidated && cudaPeekAtLastError() == status)
            (void)cudaGetLastError();
        return status;
    };

    FUSIONRT_CUDA_CHECK(cudaGraphCreate(&next.graph_, 0));
    cudaGraphConditionalHandle handle{};
    FUSIONRT_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, next.graph_, 0u, cudaGraphCondAssignDefault));

    // Capture init graph and attach as predecessor of the WHILE conditional node.
    cudaGraph_t init_graph = nullptr;
    FUSIONRT_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        init_fn(handle);
    } catch (...) {
        cudaGraph_t aborted = nullptr;
        (void)end_capture(&aborted);
        if (aborted) cudaGraphDestroy(aborted);
        throw;
    }
    FUSIONRT_CUDA_CHECK(end_capture(&init_graph));
    cudaGraphNode_t init_node = nullptr;
    const cudaError_t add_init_err = cudaGraphAddChildGraphNode(&init_node, next.graph_, nullptr, 0, init_graph);
    cudaGraphDestroy(init_graph);
    FUSIONRT_CUDA_CHECK(add_init_err);

    // Add WHILE conditional node dependent on init_node, then capture body directly into its embedded graph.
    cudaGraphNodeParams cond_params{};
    cond_params.type = cudaGraphNodeTypeConditional;
    cond_params.conditional.handle = handle;
    cond_params.conditional.type = cudaGraphCondTypeWhile;
    cond_params.conditional.size = 1;
    cudaGraphNode_t while_node = nullptr;
#if CUDART_VERSION >= 13000
    FUSIONRT_CUDA_CHECK(cudaGraphAddNode(&while_node, next.graph_, &init_node, nullptr, 1, &cond_params));
#else
    FUSIONRT_CUDA_CHECK(cudaGraphAddNode(&while_node, next.graph_, &init_node, 1, &cond_params));
#endif
    cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];

    FUSIONRT_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
        stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
        body_fn(handle);
    } catch (...) {
        cudaGraph_t aborted = nullptr;
        (void)end_capture(&aborted);
        throw;
    }
    cudaGraph_t captured_body = nullptr;
    FUSIONRT_CUDA_CHECK(end_capture(&captured_body));

    FUSIONRT_CUDA_CHECK(instantiate_(&next.exec_, next.graph_));
    std::swap(context_, next.context_);
    std::swap(graph_, next.graph_);
    std::swap(exec_, next.exec_);
}
#endif

void CudaGraphExec::launch(cudaStream_t stream) {
    if (!exec_) throw std::runtime_error("CudaGraphExec::launch called before capture");
    if (stream_context(stream) != context_) throw std::invalid_argument("CUDA graph belongs to a different context");
    const CudaDeviceGuard device(context_);
    FUSIONRT_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

std::vector<CudaDeviceInfo> CudaContext::enumerate_devices() {
    std::vector<CudaDeviceInfo> out;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return out;
    }
    int driver_ver = 0;
    cudaDriverGetVersion(&driver_ver);
    std::ostringstream drv_ss;
    drv_ss << (driver_ver / 1000) << "." << ((driver_ver % 1000) / 10);

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        CudaDeviceInfo info;
        info.device_id = i;
        info.name = prop.name;
        info.device_uuid = format_device_uuid(prop.uuid.bytes);
#ifdef _WIN32
        info.wddm = !prop.tccDriver;
#endif
        info.sm_major = prop.major;
        info.sm_minor = prop.minor;
        info.total_vram_bytes = prop.totalGlobalMem;
        info.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
        info.multi_processor_count = prop.multiProcessorCount;
        info.shared_mem_per_block = static_cast<int>(prop.sharedMemPerBlock);
        info.shared_mem_per_block_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
        info.shared_mem_per_sm = static_cast<int>(prop.sharedMemPerMultiprocessor);
        info.warp_size = prop.warpSize;
        info.max_threads_per_block = prop.maxThreadsPerBlock;
        info.memory_bus_width_bits = prop.memoryBusWidth;

        int mem_clock_khz = 0;
        int sm_clock_khz = 0;
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i);
        cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, i);
        info.mem_clock_khz = static_cast<double>(mem_clock_khz);
        info.sm_clock_khz = static_cast<double>(sm_clock_khz);
        // DDR/GDDR effective rate = 2 * mem_clock_khz * 1e3 * (bus_width / 8) / 1e9
        info.peak_bandwidth_gbps = 2.0 * info.mem_clock_khz * 1e3 * (info.memory_bus_width_bits / 8.0) / 1e9;
        info.driver_version = drv_ss.str();
        out.push_back(std::move(info));
    }
    return out;
}

CudaContext::CudaContext(int device_id, size_t weight_arena_mb, size_t scratch_arena_mb) {
#ifdef FUSIONRT_HAS_NVRTC
    if (const auto* value = std::getenv("FUSIONRT_NVRTC_JIT"))
        nvrtc_jit_disabled_ = std::string_view(value) == "0";
#endif
    FUSIONRT_CU_CHECK(cuInit(0));
    auto devs = enumerate_devices();
    if (device_id < 0 || device_id >= static_cast<int>(devs.size())) {
        throw std::runtime_error("Invalid CUDA device_id");
    }
    info_ = devs[device_id];
    set_device_profile({});
    constexpr size_t mib = 1024 * 1024;
    if (weight_arena_mb > SIZE_MAX / mib || scratch_arena_mb > SIZE_MAX / mib)
        throw std::overflow_error("CUDA arena size overflow");
    const CudaDeviceGuard device(device_id);
    FUSIONRT_CU_CHECK(cuCtxGetCurrent(&context_));
    static std::atomic<uint64_t> next_id{1};
    instance_id_ = next_id.fetch_add(1, std::memory_order_relaxed);
    try {
        cudaStream_t stream_handle = nullptr;
        FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_handle, cudaStreamNonBlocking));
        stream_.reset(stream_handle);
        cudaStream_t aux_handle = nullptr;
        if (cudaStreamCreateWithFlags(&aux_handle, cudaStreamNonBlocking) == cudaSuccess) {
            aux_stream_.reset(aux_handle);
        } else {
            (void)cudaGetLastError();
        }
        if (aux_stream_) {
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&aux_fork_event_, cudaEventDisableTiming));
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&aux_join_event_, cudaEventDisableTiming));
        }
        cublasHandle_t cublas_handle = nullptr;
        FUSIONRT_CUBLAS_CHECK(cublasCreate(&cublas_handle));
        cublas_.reset(cublas_handle);
        FUSIONRT_CUBLAS_CHECK(cublasSetStream(cublas(), stream()));
        FUSIONRT_CUBLAS_CHECK(cublasSetMathMode(cublas(), CUBLAS_DEFAULT_MATH));
        weight_arena_.init(weight_arena_mb * mib);
        scratch_arena_.init(scratch_arena_mb * mib);

        // One-time cuBLAS heuristic warmup using scratch arena so first prefill pays 0 init cost
        if (scratch_arena_.capacity() >= 4096) {
            auto mark = scratch_arena_.mark();
            void* a = scratch_arena_.alloc(16 * 16 * sizeof(uint16_t));
            void* b = scratch_arena_.alloc(16 * 16 * sizeof(uint16_t));
            void* c = scratch_arena_.alloc(16 * 16 * sizeof(float));
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(a, 0, 512, stream()));
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(b, 0, 512, stream()));
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(cublas(), CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha,
                         a, CUDA_R_16F, 16, b, CUDA_R_16F, 16, &beta, c, CUDA_R_32F, 16,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            scratch_arena_.reset(mark);
        }

        // Allocate L2 flush buffer >= 2x device L2 (or at least 64 MiB)
        l2_flush_bytes_ = std::max<size_t>(info_.l2_cache_bytes * 2, 64ULL * 1024ULL * 1024ULL);
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream()));
    } catch (...) {
        release_device_resources();
        throw;
    }
}

void CudaContext::set_device_profile(const DeviceProfile& profile) {
    device_profile_ = profile.device.matches(device_identity()) ? profile : DeviceProfile{};
    device_profile_.elastic_vram = profile.elastic_vram;
    auto& p = device_profile_;
    if (p.sm_count == 0) p.sm_count = info_.multi_processor_count;
    if (p.vram_total_mb == 0) p.vram_total_mb = static_cast<double>(info_.total_vram_bytes) / (1024 * 1024);
    if (p.reported_l2_bytes == 0) p.reported_l2_bytes = info_.l2_cache_bytes;

    // Dense FP16 FMA throughput per SM cycle. INT8 issues twice as many MACs.
    const int cc = 10 * info_.sm_major + info_.sm_minor;
    int fp16_fmas = 512;
    if (cc == 80 || cc == 89 || cc == 120) fp16_fmas = 1024;
    if (cc == 90 || cc == 100 || cc == 103) fp16_fmas = 2048;
    const double peak_fp16 = 2.0 * fp16_fmas * p.sm_count * info_.sm_clock_khz / 1e9;
    cost_hardware_ = {
        .sm_count = p.sm_count,
        .hbm_bw_gbps = p.measured_hbm_bw_gbps > 0 ? p.measured_hbm_bw_gbps : info_.peak_bandwidth_gbps,
        .int8_tc_tflops = p.measured_int8_tc_tflops > 0 ? p.measured_int8_tc_tflops : 2 * peak_fp16,
        .fp16_tc_tflops = p.measured_fp16_tc_tflops > 0 ? p.measured_fp16_tc_tflops : peak_fp16,
        .l2_bytes = static_cast<size_t>(p.empirical_l2_bytes > 0 ? p.empirical_l2_bytes : p.reported_l2_bytes),
        .cpu_q4_gemv_gbps = p.cpu_q4_gemv_gbps,
        .pcie_h2d_gbps = p.pcie_h2d_gbps,
        .pcie_latency_us = p.pcie_latency_us,
        .l2_bw_gbps = p.measured_l2_bw_gbps,
        .sm_clock_ghz = info_.sm_clock_khz / 1e6,
        .shared_bytes_per_sm = info_.shared_mem_per_sm,
        .shared_bytes_per_block = std::max(info_.shared_mem_per_block_optin, info_.shared_mem_per_block),
    };
    if (!p.device.uuid.empty())
        cost_hardware_.mmq_measurements = p.mmq_measurements;
}

CudaContext::~CudaContext() {
    release_device_resources();
}

void CudaContext::release_device_resources() noexcept {
    const CudaDeviceGuard device(context_, std::nothrow);
    moe_window_.reset();  // drains its copy stream while the compute stream is alive
    if (stream_) (void)cudaStreamSynchronize(stream());
#ifdef FUSIONRT_HAS_NVRTC
    if (nvrtc_jit_cache_) {
        std::clog << "NVRTC JIT host submissions (eager/capture, excludes replays): A=" << nvrtc_jit_launches_[0]
                  << " B=" << nvrtc_jit_launches_[1] << " C=" << nvrtc_jit_launches_[2] << '\n';
    }
    nvrtc_jit_cache_.reset();
#endif
    if (aux_stream_) (void)cudaStreamSynchronize(aux_stream_.get());
    if (aux_fork_event_) { cudaEventDestroy(aux_fork_event_); aux_fork_event_ = nullptr; }
    if (aux_join_event_) { cudaEventDestroy(aux_join_event_); aux_join_event_ = nullptr; }
    aux_stream_.reset();
    if (moe_input_ready_) cudaEventDestroy(moe_input_ready_);
    if (moe_doorbell_host_) { (void)cuda_host_free(moe_doorbell_host_); moe_doorbell_host_ = nullptr; }
    moe_doorbell_dev_ = nullptr;
    moe_doorbell_seq_ = 0;
    if (l2_flush_buf_) cudaFree(l2_flush_buf_);
    scratch_arena_.release();
    weight_arena_.release();
    moe_transfer_.reset();
    if (context_) cuda_ops::release_nvfp4_context();
    cublas_.reset();
    stream_.reset();
}

#ifdef FUSIONRT_HAS_NVRTC
cuda_jit::NvrtcJitCache* CudaContext::nvrtc_jit_cache() {
    static std::mutex creation_mutex;
    const std::lock_guard lock(creation_mutex);
    if (nvrtc_jit_disabled_ || info_.sm_major < 8) return nullptr;
    if (!nvrtc_jit_cache_) {
        try {
            nvrtc_jit_cache_ = std::make_unique<cuda_jit::NvrtcJitCache>(context_, info_.sm_major * 10 + info_.sm_minor);
        } catch (const std::runtime_error& error) {
            nvrtc_jit_disabled_ = true;
            std::clog << "NVRTC JIT unavailable: " << error.what() << '\n';
        }
    }
    return nvrtc_jit_cache_.get();
}
#endif

float* CudaContext::moe_transfer_buffer(size_t bytes) {
    const auto device = activate();
    if (bytes > moe_transfer_bytes_) {
        if (moe_transfer_) synchronize();
        if (!moe_input_ready_) {
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&moe_input_ready_, cudaEventDisableTiming));
        }
        float* data = nullptr;
        FUSIONRT_CUDA_CHECK(cuda_host_alloc(&data, bytes));
        moe_transfer_.reset(data);
        moe_transfer_bytes_ = bytes;
    }
    return moe_transfer_.get();
}

bool CudaContext::grow_scratch_arena(size_t bytes) {
    if (bytes <= scratch_arena_.capacity()) return true;
    if (scratch_arena_.used() != 0) return false;
    const auto device = activate();
    const size_t previous = scratch_arena_.capacity();
    scratch_arena_.release();
    try {
        scratch_arena_.init(bytes);
        return true;
    } catch (const std::exception&) {
        if (previous) scratch_arena_.init(previous);
        return false;
    }
}

bool CudaContext::ensure_moe_doorbell() {
    if (moe_doorbell_host_) return true;
    const auto device = activate();
    (void)device;
    void* host = nullptr;
    if (cuda_host_alloc(&host, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    void* dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess || !dev) {
        (void)cudaGetLastError();
        (void)cuda_host_free(host);
        return false;
    }
    *static_cast<volatile unsigned int*>(host) = 0;
    moe_doorbell_host_ = static_cast<unsigned int*>(host);
    moe_doorbell_dev_ = static_cast<unsigned int*>(dev);
    return true;
}

uint32_t CudaContext::publish_moe_input_ready(cudaStream_t stream) {
    if (!moe_input_ready_)
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&moe_input_ready_, cudaEventDisableTiming));
    FUSIONRT_CUDA_CHECK(cudaEventRecord(moe_input_ready_, stream));
    if (!ensure_moe_doorbell()) return 0;  // 0 => caller falls back to the event
    const uint32_t seq = ++moe_doorbell_seq_;
    cuda_ops::moe_doorbell_signal(moe_doorbell_dev_, seq, stream);
    // Prompt WDDM submission so the doorbell kernel actually starts running.
    (void)cudaStreamQuery(stream);
    return seq;
}

void CudaContext::await_moe_input_ready(uint32_t seq) {
    if (!moe_doorbell_host_ || seq == 0) {
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(moe_input_ready_));
        return;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream(), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        // Never spin while capturing: the recorded event is the safe fallback.
        (void)cudaGetLastError();
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(moe_input_ready_));
        return;
    }
    volatile unsigned int* word = moe_doorbell_host_;
    const auto spin_start = std::chrono::steady_clock::now();
    uint64_t spins = 0;
    while (*word < seq) {
        cpu_relax_pause();
        if ((++spins & 0x3FFu) == 0) {
            (void)cudaStreamQuery(stream());
            if (std::chrono::steady_clock::now() - spin_start > std::chrono::milliseconds(10)) {
                FUSIONRT_CUDA_CHECK(cudaEventSynchronize(moe_input_ready_));
                return;
            }
        }
    }
}

void CudaContext::submit_moe_gpu_work() {
    if (!info_.wddm) return;
    // WDDM batches commands. Query a marker after the GPU branch to prompt
    // submission before the host enters CPU GEMM, without waiting for completion.
    // Reuse the input event: its D2H recording has already been synchronized.
    if (!moe_input_ready_) {
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&moe_input_ready_, cudaEventDisableTiming));
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(moe_input_ready_, stream()));
    const auto status = cudaEventQuery(moe_input_ready_);
    if (status != cudaErrorNotReady) FUSIONRT_CUDA_CHECK(status);
}

Tensor CudaContext::upload(const HostTensor& ht, bool persistent) {
    const auto device = activate();
    CudaArena& arena = persistent ? weight_arena_ : scratch_arena_;
    ht.payload();
    const auto dims = ht.desc.dimensions();
    auto rollback = arena.scoped_rewind();
    Tensor dst = arena.alloc_tensor(
        {dims.begin(), dims.end()},
        ht.desc.dtype, ht.desc.name);
    upload_into(ht, dst);
    rollback.commit();
    return dst;
}

CudaContext::WeightUploadBatch::WeightUploadBatch(CudaContext& ctx) : ctx_(ctx) {
    if (ctx_.weight_upload_batch_) throw std::logic_error("CUDA weight upload batch is already active");
    void* memory = nullptr;
    const auto allocated = cuda_host_alloc(&memory, slab_bytes_ * ready_.size());
    if (allocated == cudaErrorMemoryAllocation || allocated == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        ctx_.weight_upload_batch_ = this;
        return;
    }
    FUSIONRT_CUDA_CHECK(allocated);
    staging_.reset(static_cast<uint8_t*>(memory));
    for (auto& event : ready_) {
        cudaEvent_t handle = nullptr;
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming));
        event.reset(handle);
    }
    ctx_.weight_upload_batch_ = this;
}

CudaContext::WeightUploadBatch::~WeightUploadBatch() {
    if (!finished_) (void)cudaStreamSynchronize(ctx_.stream());
    if (ctx_.weight_upload_batch_ == this) ctx_.weight_upload_batch_ = nullptr;
}

void CudaContext::WeightUploadBatch::enqueue(void* dst, std::span<const uint8_t> bytes) {
    if (bytes.empty()) return;
    if (mirrored_arena_) {
        const auto offset = reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(mirrored_arena_->base());
        if (offset < mirrored_arena_->capacity()) {
            if (offset > mirror_.size() || bytes.size() > mirror_.size() - offset)
                throw std::logic_error("Streamed CUDA weight exceeds its planned host layout");
            std::memcpy(mirror_.data() + offset, bytes.data(), bytes.size());
            return;
        }
    }
    if (!staging_) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, ctx_.stream()));
        ctx_.synchronize();
        return;
    }

#ifdef _WIN32
    auto* reads = io_detail::MappedReads::requested(bytes.data());
    const bool direct = reads && bytes.size() <= slab_bytes_;
    // A sector-aligned read may touch padding on both sides. Never start one
    // in a slab whose previous contents are still in flight.
    if (direct && used_) used_ = slab_bytes_;
#endif
    auto* output = static_cast<uint8_t*>(dst);
    while (!bytes.empty()) {
        if (used_ == slab_bytes_) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(ready_[slot_].get(), ctx_.stream()));
            slot_ = (slot_ + 1) % ready_.size();
            FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ready_[slot_].get()));
            used_ = 0;
        }
        const size_t chunk = std::min(bytes.size(), slab_bytes_ - used_);
        auto* pinned = staging_.get() + slot_ * slab_bytes_ + used_;
#ifdef _WIN32
        if (direct) {
            if (const auto* data = reads->fill(bytes, {pinned, slab_bytes_})) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(output, data, chunk, cudaMemcpyHostToDevice, ctx_.stream()));
                used_ = slab_bytes_;
                return;
            }
        }
#endif
        std::memcpy(pinned, bytes.data(), chunk);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(output, pinned, chunk, cudaMemcpyHostToDevice, ctx_.stream()));
        used_ += chunk;
        output += chunk;
        bytes = bytes.subspan(chunk);
    }
}

void CudaContext::WeightUploadBatch::set_layer_mirror(const CudaArena* arena, std::span<uint8_t> bytes) {
    mirrored_arena_ = arena;
    mirror_ = bytes;
}

void CudaContext::WeightUploadBatch::finish() {
    ctx_.synchronize();
    finished_ = true;
    if (ctx_.weight_upload_batch_ == this) ctx_.weight_upload_batch_ = nullptr;
}

void CudaContext::upload_into(const HostTensor& ht, Tensor& dst) {
    const auto runtime = lock_runtime();
    const auto device = activate();
    const auto packed = ht.payload();
    if (dst.backend != Backend::CUDA || dst.dtype != ht.desc.dtype ||
        packed.size() != dst.contiguous_bytes() || (!packed.empty() && !dst.data)) {
        throw std::runtime_error("upload_into size mismatch");
    }
    dst.codec_tile_scale = 1.f;
    const auto type = ht.desc.dtype;
    if (type == DType::IQ1_M || type == DType::NVFP4_SCALED) {
        visit_weight_codec(type, [&]<class Codec> {
            if constexpr (!Codec::kFloatOnly) {
                float bound = 0.f;
                for (size_t block = 0; block < packed.size(); block += Codec::kBlockBytes) {
                    for (int i = 0; i < Codec::kBlockSize; i += Codec::kMmqScaleSize) {
                        const float d = std::abs(Codec::group_params(packed.data() + block, i).scale);
                        bound = std::max(bound, d);
                    }
                }
                // Keep wide-range weights representable in the temporary FP16 tile.
                if (std::isfinite(bound) && bound > 65504.f / 16)
                    dst.codec_tile_scale = std::exp2(std::ceil(std::log2(bound / (65504.f / 16))));
            }
        });
    } else if (is_weight_codec_dtype(type) && !has_weight_codec_int8(type) && !dtype_is_fp8(type) && type != DType::NVFP4) {
        const size_t stride = dtype_type_size(type);
        const size_t scale_offset = type == DType::Q3_K ? 108 : 0;
        constexpr float coefficient_bound = 2048.f;
        for (size_t block = 0; block < packed.size(); block += stride) {
            uint16_t bits;
            std::memcpy(&bits, packed.data() + block + scale_offset, sizeof(bits));
            if ((bits & 0x7fffu) > fp32_to_fp16(65504.f / coefficient_bound)) {
                dst.codec_tile_scale = coefficient_bound;
                break;
            }
        }
    }
    if (weight_upload_batch_) {
        weight_upload_batch_->enqueue(dst.ptr(), packed);
    } else if (!packed.empty()) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst.ptr(), packed.data(), packed.size(),
                                            cudaMemcpyHostToDevice, stream()));
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream()));
    }
}

HostTensor CudaContext::download(const Tensor& t) {
    const auto device = activate();
    const auto bytes = t.contiguous_bytes();
    if (t.backend != Backend::CUDA || (bytes && !t.data))
        throw std::invalid_argument("Invalid CUDA download source");
    const auto dims = t.dimensions();
    HostTensor ht = HostTensor::create({dims.begin(), dims.end()}, t.dtype);
    ht.desc.name = t.name;
    if (bytes) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ht.storage.data(), t.ptr(), bytes,
                                            cudaMemcpyDeviceToHost, stream()));
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream()));
    }
    return ht;
}

void CudaContext::set_cpu_threads(int threads, bool spread_affinity) {
    if (threads < 0) throw std::invalid_argument("Expected --threads >= 0");
    if (cpu_threads_ != threads || cpu_spread_affinity_ != spread_affinity) {
        cpu_workers_.reset();
        cpu_threads_ = threads;
        cpu_spread_affinity_ = spread_affinity;
    }
}

CpuWorkers& CudaContext::cpu_workers() {
    if (!cpu_workers_) cpu_workers_ = std::make_unique<CpuWorkers>(cpu_threads_, cpu_spread_affinity_);
    return *cpu_workers_;
}

CpuMoeWorkspace& CudaContext::cpu_moe_workspace() {
    if (!cpu_moe_workspace_) cpu_moe_workspace_ = std::make_unique<CpuMoeWorkspace>();
    return *cpu_moe_workspace_;
}

void CudaContext::synchronize() {
    const auto device = activate();
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream()));
}

void CudaContext::flush_l2() {
    const auto device = activate();
    if (!l2_flush_buf_) FUSIONRT_CUDA_CHECK(cudaMalloc(&l2_flush_buf_, l2_flush_bytes_));
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(l2_flush_buf_, 0x5A, l2_flush_bytes_, stream()));
}

CudaMoeTiming::~CudaMoeTiming() {
    for (const auto& layer : layers_) {
        if (layer.gpu_done) cudaEventDestroy(layer.gpu_done);
        if (layer.cpu_done) cudaEventDestroy(layer.cpu_done);
    }
}

void CudaMoeTiming::begin_gap(Layer& layer, cudaStream_t stream) {
    if (!layer.gpu_done) {
        FUSIONRT_CUDA_CHECK(cudaEventCreate(&layer.gpu_done));
        FUSIONRT_CUDA_CHECK(cudaEventCreate(&layer.cpu_done));
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(layer.gpu_done, stream));
}

void CudaMoeTiming::end_gap(Layer& layer, cudaStream_t stream) {
    FUSIONRT_CUDA_CHECK(cudaEventRecord(layer.cpu_done, stream));
    layer.pending = true;
}

void CudaMoeTiming::collect() {
    for (auto& layer : layers_) {
        if (!layer.pending) continue;
        float elapsed = 0;
        FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&elapsed, layer.gpu_done, layer.cpu_done));
        layer.gpu_gap_ms += elapsed;
        layer.pending = false;
    }
}

}  // namespace fusionrt
