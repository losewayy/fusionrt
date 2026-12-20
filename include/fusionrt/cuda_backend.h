#pragma once

#include <mutex>

#include "fusionrt/arena_mark.h"

#include "fusionrt/cost_model.h"
#include "fusionrt/cuda_host_memory.h"
#include "fusionrt/device_profile.h"
#include "fusionrt/nvme_page_store.h"
#include "fusionrt/tensor.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fusionrt {

// Optional background CUDA submissions must not race a global graph capture.
std::mutex& cuda_graph_submission_mutex();

class CpuWorkers;
class MoeRouteTrace;
class CudaMoeWindow;
#ifdef FUSIONRT_HAS_NVRTC
namespace cuda_jit { class NvrtcJitCache; }
#endif
struct CpuMoeWorkspace;

struct CudaDeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    size_t total_vram_bytes = 0;
    size_t l2_cache_bytes = 0;
    int multi_processor_count = 0;
    int shared_mem_per_block = 0;
    int shared_mem_per_block_optin = 0;
    int shared_mem_per_sm = 0;
    int warp_size = 32;
    int max_threads_per_block = 1024;
    double mem_clock_khz = 0.0;
    double sm_clock_khz = 0.0;
    int memory_bus_width_bits = 0;
    double peak_bandwidth_gbps = 0.0;
    std::string driver_version;
    std::string device_uuid{};
    bool wddm = false;
};

class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(int device);
    explicit CudaDeviceGuard(CUcontext context);
    CudaDeviceGuard(CUcontext context, const std::nothrow_t&) noexcept;
    ~CudaDeviceGuard();
    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

private:
    CUcontext previous_ = nullptr;
    bool restore_ = false;
};

class CudaMoeTiming {
public:
    struct Layer {
        size_t hot = 0, cold = 0;
        double input_wait_ms = 0, cpu_ms = 0, gpu_gap_ms = 0;
        cudaEvent_t gpu_done = nullptr, cpu_done = nullptr;
        bool pending = false;
    };
    explicit CudaMoeTiming(int layers) : layers_(layers) {}
    ~CudaMoeTiming();
    CudaMoeTiming(const CudaMoeTiming&) = delete;
    CudaMoeTiming& operator=(const CudaMoeTiming&) = delete;
    Layer& layer(int index) { return layers_[index]; }
    void begin_gap(Layer& layer, cudaStream_t stream);
    void end_gap(Layer& layer, cudaStream_t stream);
    void collect();
    std::span<const Layer> layers() const { return layers_; }

private:
    std::vector<Layer> layers_;
};

// Per-request MoE routing outcomes, accumulated without extra GPU syncs so the
// serving layer and bench can report real VRAM/PCIe/CPU expert hit rates.
struct CudaMoeRouteCounters {
    int64_t total = 0, vram = 0, pcie = 0, cpu = 0;
    int64_t decode_windows = 0;  // decode tokens that spilled to the host tier
    void reset() { total = vram = pcie = cpu = decode_windows = 0; }
};

struct CudaArenaExhausted : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Bump-pointer GPU arena with 256-byte alignment and save/restore scratch watermark.
// Safe for CUDA Graph capture (no cudaMalloc/cudaFree during capture).
class CudaArena {
public:
    CudaArena() = default;
    ~CudaArena();
    CudaArena(const CudaArena&) = delete;
    CudaArena& operator=(const CudaArena&) = delete;

    void init(size_t capacity_bytes);
    void release();

    static constexpr size_t default_alignment = 256;
    void* alloc(size_t bytes, size_t alignment = default_alignment);
    Tensor alloc_tensor(const std::vector<int64_t>& shape, DType dt, const std::string& name = "");

    using Mark = detail::ArenaMarks<size_t>::Mark;
    [[nodiscard]] Mark mark() const { return active_marks_->save(offset_); }
    [[nodiscard]] auto scoped_rewind() { return active_marks_->scoped_rewind(offset_); }
    void reset(const Mark& mark) { offset_ = active_marks_->rewind(mark, offset_, capacity()); }
    void reset() { active_marks_->clear(); offset_ = 0; }
    size_t used() const { return offset_; }
    size_t capacity() const { return capacity_; }
    void track_peak(bool enabled) { track_peak_ = enabled; peak_ = offset_; }
    size_t peak() const { return peak_; }
    void* base() const { return base_; }

    // Temporarily redirects scratch allocations onto a non-owning device slice
    // (e.g. borrowed MoE L1 tail during large single-sweep prefill).
    class BorrowedScope {
    public:
        BorrowedScope() = default;
        BorrowedScope(CudaArena& arena, void* base, size_t capacity_bytes)
            : arena_(&arena), prev_base_(arena.base_), prev_capacity_(arena.capacity_),
              prev_offset_(arena.offset_), prev_marks_(arena.active_marks_),
              prev_track_peak_(arena.track_peak_), prev_peak_(arena.peak_) {
            arena.base_ = base;
            arena.capacity_ = capacity_bytes;
            arena.offset_ = 0;
            arena.active_marks_ = &local_marks_;
            arena.track_peak_ = false;
            arena.peak_ = 0;
        }
        ~BorrowedScope() { release(); }
        BorrowedScope(const BorrowedScope&) = delete;
        BorrowedScope& operator=(const BorrowedScope&) = delete;

        void attach(CudaArena& arena, void* base, size_t capacity_bytes) {
            release();
            arena_ = &arena;
            prev_base_ = arena.base_;
            prev_capacity_ = arena.capacity_;
            prev_offset_ = arena.offset_;
            prev_marks_ = arena.active_marks_;
            prev_track_peak_ = arena.track_peak_;
            prev_peak_ = arena.peak_;
            arena.base_ = base;
            arena.capacity_ = capacity_bytes;
            arena.offset_ = 0;
            arena.active_marks_ = &local_marks_;
            arena.track_peak_ = false;
            arena.peak_ = 0;
        }

        void release() noexcept {
            if (!arena_) return;
            local_marks_.clear();
            arena_->base_ = prev_base_;
            arena_->capacity_ = prev_capacity_;
            arena_->offset_ = prev_offset_;
            arena_->active_marks_ = prev_marks_;
            arena_->track_peak_ = prev_track_peak_;
            arena_->peak_ = prev_peak_;
            arena_ = nullptr;
        }

        explicit operator bool() const noexcept { return arena_ != nullptr; }

    private:
        CudaArena* arena_ = nullptr;
        void* prev_base_ = nullptr;
        size_t prev_capacity_ = 0;
        size_t prev_offset_ = 0;
        detail::ArenaMarks<size_t> local_marks_;
        detail::ArenaMarks<size_t>* prev_marks_ = nullptr;
        bool prev_track_peak_ = false;
        size_t prev_peak_ = 0;
    };

private:
    CUcontext context_ = nullptr;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    detail::ArenaMarks<size_t> marks_;
    detail::ArenaMarks<size_t>* active_marks_ = &marks_;
    bool track_peak_ = false;
    size_t peak_ = 0;
};

class CudaGraphExec {
public:
    CudaGraphExec() = default;
    ~CudaGraphExec();
    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;

    void capture(cudaStream_t stream, const std::function<void()>& fn);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    void capture_while(cudaStream_t stream,
                       const std::function<void(cudaGraphConditionalHandle)>& init_fn,
                       const std::function<void(cudaGraphConditionalHandle)>& body_fn);
#endif
    void launch(cudaStream_t stream);
    void reset();
    bool valid() const { return exec_ != nullptr; }

private:
    friend struct CudaReviewTestAccess;
    cudaError_t (*instantiate_)(cudaGraphExec_t*, cudaGraph_t) = [](cudaGraphExec_t* exec, cudaGraph_t graph) {
        return cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0);
    };
    CUcontext context_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

struct GemvGeometry {
    int warps = 0;
    int rows_per_warp = 0;
};

class CudaContext {
public:
    explicit CudaContext(int device_id = 0, size_t weight_arena_mb = 256, size_t scratch_arena_mb = 256);
    ~CudaContext();
    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    const CudaDeviceInfo& info() const { return info_; }
    [[nodiscard]] CudaDeviceGuard activate() const { return CudaDeviceGuard(context_); }
    [[nodiscard]] auto lock_runtime() const { return std::unique_lock(runtime_mutex_); }
    CUcontext driver_context() const { return context_; }
#ifdef FUSIONRT_HAS_NVRTC
    cuda_jit::NvrtcJitCache* nvrtc_jit_cache();
    void record_nvrtc_jit_launch(unsigned family) { ++nvrtc_jit_launches_[family]; }
#endif
    uint64_t instance_id() const { return instance_id_; }
    cudaStream_t stream() const { return stream_.get(); }
    cudaStream_t aux_stream() const { return aux_stream_.get(); }
    cudaEvent_t aux_fork_event() const { return aux_fork_event_; }
    cudaEvent_t aux_join_event() const { return aux_join_event_; }
    cublasHandle_t cublas() const { return cublas_.get(); }
    int prefill_batch() const { return prefill_batch_; }
    void set_prefill_batch(int rows) { prefill_batch_ = rows; }
    const DeviceProfile& device_profile() const { return device_profile_; }
    const CostHardware& cost_hardware() const { return cost_hardware_; }
    void set_device_profile(const DeviceProfile& profile);
    DeviceIdentity device_identity() const { return {Backend::CUDA, info_.device_id, info_.device_uuid}; }
    int mmq_crossover_m() const { return device_profile_.mmq_crossover_m; }
    void set_mmq_crossover_m(int rows) { device_profile_.mmq_crossover_m = rows; }
    GemvGeometry preferred_gemv_geometry() const {
        return {device_profile_.preferred_gemv_warps, device_profile_.preferred_gemv_rows_per_warp};
    }
    void set_preferred_gemv_geometry(GemvGeometry geometry) {
        device_profile_.preferred_gemv_warps = geometry.warps;
        device_profile_.preferred_gemv_rows_per_warp = geometry.rows_per_warp;
    }
    uint64_t empirical_l2_bytes() const { return device_profile_.empirical_l2_bytes; }
    void set_empirical_l2_bytes(uint64_t bytes) {
        device_profile_.empirical_l2_bytes = bytes;
        set_device_profile(device_profile_);
    }
    DType kv_dtype() const { return kv_request_.value_or(DType::F16); }
    std::optional<DType> requested_kv_dtype() const { return kv_request_; }
    void set_kv_dtype(std::optional<DType> dtype);

    CudaArena& weight_arena() { return weight_arena_; }
    CudaArena& scratch_arena() { return scratch_arena_; }
    bool grow_scratch_arena(size_t bytes);

    Tensor upload(const HostTensor& ht, bool persistent = true);
    void upload_into(const HostTensor& ht, Tensor& dst);
    HostTensor download(const Tensor& t);
    void synchronize();
    float* moe_transfer_buffer(size_t bytes);
    cudaEvent_t moe_input_ready() const { return moe_input_ready_; }
    // WDDM-fast MoE input handoff. publish_moe_input_ready() records the legacy
    // event and, when a host-mapped doorbell is available, launches a 1-thread
    // kernel that publishes a fresh sequence after the stream's D2H copy. The
    // returned sequence is passed to await_moe_input_ready(), which spins on the
    // mapped host word with a CPU pause (falling back to the event after a
    // safety timeout or during graph capture) instead of a kernel-mode event
    // wait on all ~40 layers of every decode token.
    uint32_t publish_moe_input_ready(cudaStream_t stream);
    void await_moe_input_ready(uint32_t seq);
    void submit_moe_gpu_work();
    CudaMoeTiming* moe_timing = nullptr;
    MoeRouteTrace* moe_route_trace = nullptr;
    CudaMoeRouteCounters* moe_route_counters = nullptr;
    void set_cpu_threads(int threads, bool spread_affinity = false);
    void set_cpu_moe_q8(bool enabled) { cpu_moe_q8_ = enabled; }
    bool cpu_moe_q8() const { return cpu_moe_q8_; }
    // Elastic MoE window owned by the placement plan; type-erased deleter keeps
    // the public header free of the src/models implementation.
    CudaMoeWindow* moe_window() const { return moe_window_.get(); }
    void attach_moe_window(std::unique_ptr<CudaMoeWindow, void (*)(CudaMoeWindow*)> window) {
        moe_window_ = std::move(window);
    }
    // Decode dual-bus split: -1 = auto (cost-model gated), 0 = off, else 0..0.5.
    double moe_pcie_frac() const { return moe_pcie_frac_; }
    void set_moe_pcie_frac(double frac) { moe_pcie_frac_ = frac; }
    CpuWorkers& cpu_workers();
    CpuMoeWorkspace& cpu_moe_workspace();

    // L2 cache flush buffer (> 2x device L2) for anti-noise benchmarking
    void flush_l2();

    // Driver API module/device query helpers
    static std::vector<CudaDeviceInfo> enumerate_devices();

    // Pinned double-buffered staging ring for batching host-to-device weight
    // uploads across model loaders, draft heads, and streamed sidecar encoders.
    class WeightUploadBatch {
    public:
        explicit WeightUploadBatch(CudaContext& ctx);
        ~WeightUploadBatch();
        WeightUploadBatch(const WeightUploadBatch&) = delete;
        WeightUploadBatch& operator=(const WeightUploadBatch&) = delete;

        void set_layer_mirror(const CudaArena* arena, std::span<uint8_t> bytes = {});
        void enqueue(void* dst, std::span<const uint8_t> bytes);
        void finish();

    private:
        static constexpr size_t slab_bytes_ = 8 * 1024 * 1024;
        CudaContext& ctx_;
        std::unique_ptr<uint8_t, decltype(&cuda_host_free)> staging_{nullptr, cuda_host_free};
        std::array<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>, 2> ready_{
            {{nullptr, cudaEventDestroy}, {nullptr, cudaEventDestroy}}};
        size_t slot_ = 0;
        size_t used_ = 0;
        const CudaArena* mirrored_arena_ = nullptr;
        std::span<uint8_t> mirror_;
        bool finished_ = false;
    };

private:
    void release_device_resources() noexcept;
    bool ensure_moe_doorbell();
    CUcontext context_ = nullptr;
    uint64_t instance_id_ = 0;
    mutable std::recursive_mutex runtime_mutex_;
    CudaDeviceInfo info_;
    DeviceProfile device_profile_;
    CostHardware cost_hardware_;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> stream_{nullptr, cudaStreamDestroy};
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> aux_stream_{nullptr, cudaStreamDestroy};
    cudaEvent_t aux_fork_event_ = nullptr;
    cudaEvent_t aux_join_event_ = nullptr;
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)> cublas_{nullptr, cublasDestroy};
    friend class CudaModelWeights;
    friend class CudaWeightStaging;
    WeightUploadBatch* weight_upload_batch_ = nullptr;
    std::weak_ptr<int> weight_arena_owner_;
    std::optional<size_t> owned_weight_end_;
    CudaArena weight_arena_;
    CudaArena scratch_arena_;
    void* l2_flush_buf_ = nullptr;
    size_t l2_flush_bytes_ = 0;
    int prefill_batch_ = 512;
    std::optional<DType> kv_request_ = DType::F32;
    std::unique_ptr<float, decltype(&cuda_host_free)> moe_transfer_{nullptr, cuda_host_free};
    size_t moe_transfer_bytes_ = 0;
    cudaEvent_t moe_input_ready_ = nullptr;
    unsigned int* moe_doorbell_host_ = nullptr;  // host-visible mapped word
    unsigned int* moe_doorbell_dev_ = nullptr;   // device alias of the same word
    uint32_t moe_doorbell_seq_ = 0;              // last issued sequence
    std::unique_ptr<CudaMoeWindow, void (*)(CudaMoeWindow*)> moe_window_{nullptr, +[](CudaMoeWindow*) {}};
    double moe_pcie_frac_ = -1.0;
    int cpu_threads_ = 0;
    bool cpu_spread_affinity_ = false;
    bool cpu_moe_q8_ = true;
    std::unique_ptr<CpuWorkers> cpu_workers_;
    std::unique_ptr<CpuMoeWorkspace> cpu_moe_workspace_;
#ifdef FUSIONRT_HAS_NVRTC
    std::unique_ptr<cuda_jit::NvrtcJitCache> nvrtc_jit_cache_;
    bool nvrtc_jit_disabled_ = false;
    std::array<size_t, 3> nvrtc_jit_launches_{};
#endif
};

inline constexpr int kKvPageTokens = 128;

class KvVramExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct CudaKvView {
    uint8_t** pages = nullptr;
    size_t plane_bytes = 0;   // Key plane size and byte offset of the value plane.
    int elements = 0;         // Elements in one plane before quantization.
    int max_pages = 0;
    DType dtype = DType::F32;
    bool latent = false;

    size_t page_bytes() const {
        if (latent) return plane_bytes;
        return plane_bytes + (dtype == DType::K8V4 ? row_nbytes(kv_value_dtype(dtype), elements) : plane_bytes);
    }
};

CudaKvView make_cuda_kv_view(CudaArena& arena, DType dtype, int max_tokens, int kv_heads, int head_dim,
                             bool latent = false);

class CudaKvPool {
public:
    class Table {
    public:
        Table() = default;
        Table(const Table&) = delete;
        Table& operator=(const Table&) = delete;
        Table(Table&& other) noexcept
            : pages_(std::move(other.pages_)),
              published_(std::exchange(other.published_, 0)),
              spilled_(std::exchange(other.spilled_, 0)) {}
        Table& operator=(Table&& other) noexcept {
            if (this != &other) {
                pages_ = std::move(other.pages_);
                published_ = std::exchange(other.published_, 0);
                spilled_ = std::exchange(other.spilled_, 0);
            }
            return *this;
        }

    private:
        friend class CudaKvPool;
        std::vector<int> pages_;
        int published_ = 0;
        int spilled_ = 0;
    };

    void ensure(CudaContext& ctx, std::span<const CudaKvView> layers, Table& table, int first_write, int tokens,
                std::span<Table* const> paused = {}, const std::function<void(size_t, bool)>& reclaim = {});
    void release_unused_tail();
    // Synchronize first. Supply each live table once; device addresses stay stable.
    void release_empty_slabs(std::span<Table* const> owners);
    void fork(Table& dst, const Table& src, int tokens);
    void truncate(Table& table, int tokens);
    bool spill_table_to_host(CudaContext& ctx, Table& table);
    bool spill_table_suffix_to_host(CudaContext&, Table&, int keep_prefix_tokens);
    bool spill_orphaned_vram_pages(CudaContext&, std::span<Table* const>);
private:
    bool spill_owned_pages(CudaContext&, std::span<Table* const>, bool require_all);
public:
    bool spill_tables_to_host(CudaContext& ctx, std::span<Table* const> tables);
    int restore_selected_pages(CudaContext& ctx, Table& table, std::span<const int> page_indices,
                               std::span<const CudaKvView> layers = {});
    void release();
    void set_kv_vram_budget_bytes(size_t bytes);
    void set_kv_host_budget_bytes(size_t bytes);
    void set_kv_nvme_budget_bytes(size_t bytes);
    void set_kv_nvme_dir(std::filesystem::path);
    // Physical pages transferred across the VRAM boundary since pool initialization.
    size_t page_ins() const { return page_ins_; }
    size_t page_outs() const { return page_outs_; }
    size_t vram_budget_bytes() const { return vram_budget_bytes_; }
    size_t host_budget_bytes() const { return host_budget_bytes_; }
    size_t nvme_budget_bytes() const { return nvme_budget_bytes_; }
    size_t bytes() const { return pages_ * page_bytes_; }
    int pages() const { return pages_; }
    size_t reserved_bytes() const { return physical_.size() * page_bytes_; }
    size_t host_bytes() const { return host_pages_ * page_bytes_; }
    int host_pages() const { return host_pages_; }
    size_t nvme_bytes() const { return nvme_pages_ * page_bytes_; }
    int nvme_pages() const { return nvme_pages_; }
    size_t demote_host_pages_to_nvme(size_t max_pages = ~size_t{0});
    int spilled_pages(const Table&, int tokens) const;
    int nvme_spilled_pages(const Table&, int tokens) const;
    size_t nvme_auxiliary_capacity() const;
    void set_nvme_auxiliary_bytes(size_t);
    bool export_pages(CudaContext&, const Table&, int tokens,
                      const std::function<bool(std::span<const uint8_t>)>&);
    bool import_pages(CudaContext&, std::span<const CudaKvView>, Table&, int tokens,
                      const std::function<bool(const std::function<bool(std::span<const uint8_t>)>&)>&,
                      const std::function<void(size_t, bool)>& reclaim = {});
    size_t pending_growth_bytes(const Table&, int first_write, int tokens) const;

private:
    friend struct CudaReviewTestAccess;
    cudaError_t (*allocate_)(void**, size_t) = [](void** data, size_t bytes) { return cudaMalloc(data, bytes); };
    struct Page {
        uint8_t* data;
        size_t refs = 0;
        int next_free = -1;
    };
    using PinnedPage = std::unique_ptr<uint8_t, decltype(&cuda_host_free)>;
    struct HostPage {
        PinnedPage data{nullptr, cuda_host_free};
        size_t refs = 0;
        int next_free = -1;
        int64_t nvme_slot = -1;
    };
    bool ensure_nvme_tier();
    size_t nvme_free_pages() const;
    size_t total_spill_free_pages() const;
    int missing_pages(const Table&, int first_page, int requested) const;
    int growable_pages(int missing) const;
    bool grow(int count);
    void rebuild_free_list();
    int acquire();
    void drop(int id);
    using SlotPage = std::pair<Table*, int>;
    struct SpillPage { int device_id; std::vector<SlotPage> owners; bool keep_active = false; };
    std::vector<SpillPage> select_spill_pages(std::span<Table* const> paused, int count,
        const Table& active, int first, int requested, size_t host_free) const;
    void publish_spilled_page(const SpillPage& page, int host_id);
    void spill_pages_to_host(CudaContext& ctx, std::span<const SpillPage> victims);
    void exchange_spilled_pages(CudaContext& ctx, Table& table, int requested, std::span<const SpillPage> victims);
    void restore_page_batch(CudaContext& ctx, Table& table, std::vector<std::pair<int, int>>& batch);
    void restore_pages_from_host(CudaContext& ctx, Table& table, int requested);

    struct Slab {
        std::unique_ptr<uint8_t, decltype(&cudaFree)> data;
        int pages;
    };
    std::vector<Slab> slabs_;
    std::vector<Page> physical_;
    size_t page_bytes_ = 0;
    int pages_ = 0;
    int free_ = -1;
    size_t vram_budget_bytes_ = 0;
    size_t page_ins_ = 0;
    size_t page_outs_ = 0;
    size_t host_budget_bytes_ = 0;
    size_t nvme_budget_bytes_ = 0;
    std::vector<HostPage> host_;
    int host_pages_ = 0;
    int nvme_pages_ = 0;
    int host_free_ = -1;
    std::unique_ptr<NvmePageStore> nvme_store_;
    std::filesystem::path nvme_dir_;
    size_t nvme_auxiliary_bytes_ = 0;
    std::array<PinnedPage, 2> nvme_staging_{
        PinnedPage{nullptr, cuda_host_free}, PinnedPage{nullptr, cuda_host_free}};
    size_t nvme_batch_pages_ = 0;
    uint8_t* aligned_nvme_staging(size_t index) const;
};

void check_cuda(cudaError_t err, const char* expr, const char* file, int line);
void check_cu(CUresult err, const char* expr, const char* file, int line);

#define FUSIONRT_CUDA_CHECK(expr) ::fusionrt::check_cuda((expr), #expr, __FILE__, __LINE__)
#define FUSIONRT_CU_CHECK(expr) ::fusionrt::check_cu((expr), #expr, __FILE__, __LINE__)

class CudaTimingEvent {
public:
    CudaTimingEvent() { FUSIONRT_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaTimingEvent() { cudaEventDestroy(event_); }
    CudaTimingEvent(const CudaTimingEvent&) = delete;
    CudaTimingEvent& operator=(const CudaTimingEvent&) = delete;

    void record(cudaStream_t stream) { FUSIONRT_CUDA_CHECK(cudaEventRecord(event_, stream)); }
    void synchronize() const { FUSIONRT_CUDA_CHECK(cudaEventSynchronize(event_)); }
    double elapsed_since(const CudaTimingEvent& start) const {
        float ms = 0;
        FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
        return ms;
    }

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace fusionrt
