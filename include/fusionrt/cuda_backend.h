#pragma once

#include "fusionrt/cuda_context.h"
#include "fusionrt/host_checkpoint_budget.h"
#include "fusionrt/nvme_page_store.h"

#include <functional>

namespace fusionrt {

// Kernel code only needs cuda_context.h. Keep page ownership and storage policy here.
class KvVramExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class CudaKvPool {
public:
    CudaKvPool();
    explicit CudaKvPool(std::function<size_t()> available) : available_host_(std::move(available)) {}
    ~CudaKvPool() { checkpoints_.set_kv_pinned(0); }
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
    void set_host_reserve_bytes(size_t bytes) { host_reserve_bytes_ = bytes; }
    void set_kv_nvme_budget_bytes(size_t bytes);
    void set_kv_nvme_dir(std::filesystem::path);
    // Physical pages transferred across the VRAM boundary since pool initialization.
    size_t page_ins() const { return page_ins_; }
    size_t page_outs() const { return page_outs_; }
    size_t vram_budget_bytes() const { return vram_budget_bytes_; }
    size_t host_budget_bytes() const { return checkpoints_.kv_budget(); }
    size_t host_capacity_bytes() const { return checkpoints_.kv_capacity(host_budget_bytes()); }
    size_t host_available_bytes() const { return available_host_(); }
    bool reserve_lease_pages(size_t count, size_t page_bytes,
                             const std::function<void()>& return_loan = {});
    size_t lease_pages() const { return lease_pages_; }
    HostCheckpointBudget& checkpoints() { return checkpoints_; }
    const HostCheckpointBudget& checkpoints() const { return checkpoints_; }
    size_t nvme_budget_bytes() const { return nvme_budget_bytes_; }
    static size_t cold_nvme_staging_bytes(size_t page_bytes, size_t disk_bytes);
    size_t bytes() const { return pages_ * page_bytes_; }
    int pages() const { return pages_; }
    size_t reserved_bytes() const { return physical_.size() * page_bytes_; }
    size_t host_bytes() const { return host_pages_ * page_bytes_; }
    int host_pages() const { return host_pages_; }
    size_t nvme_bytes() const { return nvme_pages_ * page_bytes_; }
    int nvme_pages() const { return nvme_pages_; }
    size_t demote_host_pages_to_nvme(size_t max_pages = ~size_t{0});
    size_t total_spill_free_pages() const;
    size_t spill_capacity_pages() const { return total_spill_free_pages() + host_pages_ + nvme_pages_; }
    size_t private_device_pages(const Table&, int keep_prefix_tokens,
                                std::span<const Table* const> retiring_owners = {}) const;
    size_t private_spill_pages(const Table&) const;
    int spilled_pages(const Table&, int tokens) const;
    int nvme_spilled_pages(const Table&, int tokens) const;
    size_t nvme_restore_batches(size_t pages) const {
        return pages && nvme_batch_pages_ ? 1 + (pages - 1) / nvme_batch_pages_ : pages;
    }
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
    bool ensure_nvme_tier(size_t keep_ram_bytes = 0);
    void update_nvme_budget();
    size_t nvme_free_pages() const;
    size_t ram_free_pages(size_t room) const;
    size_t pin_room(size_t available) const;
    void update_host_pins();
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
    std::function<size_t()> available_host_;
    size_t host_reserve_bytes_ = 0;
    HostCheckpointBudget checkpoints_;
    // Only a deficit not covered by resident pages needs spare backing.
    size_t lease_pages_ = 0;
    std::vector<PinnedPage> lease_spare_;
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

}  // namespace fusionrt
