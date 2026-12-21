#include "cpu_moe_repack.h"
#include "fusionrt/arena_mark.h"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <mutex>
#include <thread>
#include <type_traits>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace fusionrt {
namespace {

struct PhysicalCore {
    unsigned group = 0;
    unsigned number = 0;
};

std::vector<PhysicalCore> visible_physical_cores() {
    std::map<std::string, std::vector<PhysicalCore>> domains;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<uint8_t> records(bytes);
    if (bytes && GetLogicalProcessorInformationEx(RelationProcessorCore,
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(records.data()), &bytes)) {
        USHORT group_count = GetActiveProcessorGroupCount();
        std::vector<USHORT> groups(group_count);
        if (GetProcessGroupAffinity(GetCurrentProcess(), &group_count, groups.data())) {
            DWORD_PTR visible = ~DWORD_PTR{0}, system = 0;
            if (group_count == 1) GetProcessAffinityMask(GetCurrentProcess(), &visible, &system);
            DWORD cache_bytes = 0;
            GetLogicalProcessorInformationEx(RelationCache, nullptr, &cache_bytes);
            std::vector<uint8_t> caches(cache_bytes);
            if (cache_bytes && !GetLogicalProcessorInformationEx(RelationCache,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(caches.data()), &cache_bytes))
                cache_bytes = 0;
            for (DWORD offset = 0; offset < bytes;) {
                const auto& entry = *reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(records.data() + offset);
                for (WORD i = 0; i < entry.Processor.GroupCount; ++i) {
                    const auto& mask = entry.Processor.GroupMask[i];
                    const auto cpus = mask.Mask & (group_count == 1 ? visible : ~DWORD_PTR{0});
                    if (!cpus || std::find(groups.begin(), groups.begin() + group_count, mask.Group) == groups.begin() + group_count)
                        continue;
                    const auto number = static_cast<unsigned>(std::countr_zero(cpus));
                    unsigned level = 0;
                    DWORD cache_id = 0;
                    for (DWORD at = 0; at < cache_bytes;) {
                        const auto& cache = *reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(caches.data() + at);
                        const auto& prop = cache.Cache;
                        if (prop.Level > level && (prop.Type == CacheUnified || prop.Type == CacheData) &&
                            prop.GroupMask.Group == mask.Group && (prop.GroupMask.Mask & (DWORD_PTR{1} << number))) {
                            level = prop.Level;
                            cache_id = at;
                        }
                        at += cache.Size;
                    }
                    domains[std::to_string(mask.Group) + ":" + std::to_string(cache_id)].push_back({mask.Group, number});
                    break;
                }
                offset += entry.Size;
            }
        }
    }
#elif defined(__linux__)
    cpu_set_t visible;
    CPU_ZERO(&visible);
    if (sched_getaffinity(0, sizeof(visible), &visible) == 0) {
        std::set<std::string> siblings;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &visible)) continue;
            const auto id = std::to_string(cpu);
            const std::string path = "/sys/devices/system/cpu/cpu" + id;
            std::ifstream topology(path + "/topology/thread_siblings_list");
            std::string core;
            if (!(topology >> core)) core = "cpu" + id;
            if (!siblings.insert(std::move(core)).second) continue;
            int level = 0;
            std::string domain;
            std::error_code error;
            for (std::filesystem::directory_iterator it(path + "/cache", error), end; !error && it != end; it.increment(error)) {
                std::ifstream depth(it->path() / "level"), type(it->path() / "type"), sharing(it->path() / "shared_cpu_list");
                int candidate;
                std::string kind, shared;
                if (depth >> candidate && candidate > level && type >> kind && (kind == "Unified" || kind == "Data") &&
                    sharing >> shared) {
                    level = candidate;
                    domain = std::move(shared);
                }
            }
            domains[domain].push_back({0, static_cast<unsigned>(cpu)});
        }
    }
#endif
    std::vector<PhysicalCore> cores;
    for (size_t i = 0;; ++i) {
        const size_t before = cores.size();
        for (const auto& entry : domains) {
            if (i < entry.second.size()) cores.push_back(entry.second[i]);
        }
        if (cores.size() == before) return cores;
    }
}

void pin_worker(PhysicalCore core) {
#ifdef _WIN32
    // Give each worker a physical core, without stranding the whole
    // projection behind one ready thread after a file-backed page fault.
    PROCESSOR_NUMBER preferred{};
    preferred.Group = static_cast<WORD>(core.group);
    preferred.Number = static_cast<BYTE>(core.number);
    (void)SetThreadIdealProcessorEx(GetCurrentThread(), &preferred, nullptr);
#elif defined(__linux__)
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(core.number, &affinity);
    pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
#else
    (void)core;
#endif
}

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

}  // namespace

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct CpuWorkers::State {
public:
    // Packed 64-bit completion gate:
    //   bits [0..30]:  active_workers currently inside the published job
    //   bit  31:       closed flag (no additional workers may enter this epoch)
    //   bits [32..63]: 32-bit epoch matching generation_
    static constexpr uint64_t kActiveMask = (uint64_t{1} << 31) - 1;
    static constexpr uint64_t kClosedBit = uint64_t{1} << 31;
    static constexpr int kSpinBatchIters = 4096;

    State(int count, std::span<const PhysicalCore> cores) {
        workers_.reserve(count - 1);
        try {
            for (int i = 1; i < count; ++i) {
                workers_.emplace_back([this, i, count, pin = !cores.empty(),
                                       core = cores.empty() ? PhysicalCore{} : cores[i % cores.size()]] {
                    if (pin) pin_worker(core);
                    uint32_t seen = 0;
                    for (;;) {
                        uint32_t cur = generation_.load(std::memory_order_acquire);
                        if (cur == seen) {
                            // Bridge short inter-layer gaps (~0.3-0.8 ms) without starving
                            // sibling workers under OS oversubscription: check wall clock
                            // every kSpinBatchIters pauses and park immediately if preempted.
                            using Clock = std::chrono::steady_clock;
                            const auto spin_start = Clock::now();
                            auto batch_start = spin_start;
                            constexpr auto kMaxIdleSpin = std::chrono::microseconds(1500);
                            constexpr auto kPreemptSlice = std::chrono::microseconds(300);
                            for (;;) {
                                for (int s = 0; s < kSpinBatchIters; ++s) {
                                    cpu_pause();
                                    cur = generation_.load(std::memory_order_acquire);
                                    if (cur != seen) break;
                                }
                                if (cur != seen) break;
                                const auto now = Clock::now();
                                if (now - batch_start > kPreemptSlice || now - spin_start >= kMaxIdleSpin) break;
                                batch_start = now;
                            }
                        }
                        while (cur == seen) {
                            sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            cur = generation_.load(std::memory_order_acquire);
                            if (cur != seen) {
                                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                                break;
                            }
                            generation_.wait(seen, std::memory_order_acquire);
                            sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                            cur = generation_.load(std::memory_order_acquire);
                        }
                        seen = cur;
                        if (stopping_.load(std::memory_order_acquire)) return;

                        // Enter only if this epoch is still open. Preempted workers that
                        // wake up after active siblings finished all work skip cleanly
                        // without touching job_ or delaying the caller.
                        bool entered = false;
                        uint64_t g = gate_.load(std::memory_order_acquire);
                        for (;;) {
                            if (static_cast<uint32_t>(g >> 32) != cur || (g & kClosedBit) != 0) break;
                            if (gate_.compare_exchange_weak(g, g + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                entered = true;
                                break;
                            }
                        }
                        if (!entered) continue;

                        try {
                            if (dynamic_mode_) {
                                work_(job_, i, count);
                            } else {
                                const int64_t total = rows_;
                                const int64_t chunk = chunk_size_;
                                for (;;) {
                                    const int64_t b = next_row_.fetch_add(chunk, std::memory_order_relaxed);
                                    if (b >= total) break;
                                    work_(job_, b, std::min(b + chunk, total));
                                }
                            }
                        } catch (...) {
                            std::lock_guard exc_lock(exc_mutex_);
                            if (!worker_exc_) {
                                worker_exc_ = std::current_exception();
                                has_worker_exc_.store(true, std::memory_order_release);
                            }
                        }

                        const uint64_t prev = gate_.fetch_sub(1, std::memory_order_acq_rel);
                        if ((prev & kClosedBit) != 0 && (prev & kActiveMask) == 1) {
                            active_done_.store(cur, std::memory_order_release);
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            if (main_sleeping_.load(std::memory_order_acquire))
                                active_done_.notify_one();
                        }
                    }
                });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~State() { stop(); }

    void run(int64_t rows, const void* job, Work work) {
        if (rows <= 0) return;
        if (workers_.empty() || rows == 1) { work(job, 0, rows); return; }
        std::lock_guard dispatch(dispatch_);
        rows_ = rows;
        job_ = job;
        work_ = work;
        dynamic_mode_ = false;
        const int64_t c = count();
        // Keep ~4 dynamic chunks per worker so active threads seamlessly absorb
        // work if any sibling is preempted, while preserving cache locality.
        chunk_size_ = std::max<int64_t>(1, rows / (c * 4));
        next_row_.store(0, std::memory_order_relaxed);
        worker_exc_ = nullptr;
        has_worker_exc_.store(false, std::memory_order_relaxed);
        const uint32_t epoch = publish();
        try {
            for (;;) {
                const int64_t b = next_row_.fetch_add(chunk_size_, std::memory_order_relaxed);
                if (b >= rows) break;
                work(job, b, std::min(b + chunk_size_, rows));
            }
        } catch (...) {
            close_and_wait(epoch);
            worker_exc_ = nullptr;
            has_worker_exc_.store(false, std::memory_order_relaxed);
            throw;
        }
        close_and_wait(epoch);
        rethrow_worker_exception();
    }

    void run_dynamic(const void* job, Work work) {
        if (workers_.empty()) { work(job, 0, 1); return; }
        std::lock_guard dispatch(dispatch_);
        rows_ = count();
        job_ = job;
        work_ = work;
        dynamic_mode_ = true;
        worker_exc_ = nullptr;
        has_worker_exc_.store(false, std::memory_order_relaxed);
        const uint32_t epoch = publish();
        try {
            work(job, 0, count());
        } catch (...) {
            close_and_wait(epoch);
            worker_exc_ = nullptr;
            has_worker_exc_.store(false, std::memory_order_relaxed);
            throw;
        }
        close_and_wait(epoch);
        rethrow_worker_exception();
    }

    int count() const { return static_cast<int>(workers_.size()) + 1; }

private:
    uint32_t publish() {
        uint32_t next = generation_.load(std::memory_order_relaxed) + 1u;
        if (next == 0) next = 1u;
        gate_.store(static_cast<uint64_t>(next) << 32, std::memory_order_release);
        generation_.store(next, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0)
            generation_.notify_all();
        return next;
    }

    void close_and_wait(uint32_t epoch) {
        const uint64_t prev = gate_.fetch_or(kClosedBit, std::memory_order_acq_rel);
        if ((prev & kActiveMask) == 0) return;
        // Time-bounded spin (decoupled from CPU clock / pause latency) before parking.
        using Clock = std::chrono::steady_clock;
        const auto spin_start = Clock::now();
        constexpr auto kMaxMainSpin = std::chrono::microseconds(500);
        for (;;) {
            for (int spin = 0; spin < kSpinBatchIters; ++spin) {
                if ((gate_.load(std::memory_order_acquire) & kActiveMask) == 0) return;
                cpu_pause();
            }
            if (Clock::now() - spin_start >= kMaxMainSpin) break;
        }
        while ((gate_.load(std::memory_order_acquire) & kActiveMask) != 0) {
            main_sleeping_.store(true, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if ((gate_.load(std::memory_order_acquire) & kActiveMask) == 0) {
                main_sleeping_.store(false, std::memory_order_relaxed);
                return;
            }
            const uint32_t seen_done = active_done_.load(std::memory_order_acquire);
            if (seen_done == epoch) {
                main_sleeping_.store(false, std::memory_order_relaxed);
                return;
            }
            active_done_.wait(seen_done, std::memory_order_acquire);
            main_sleeping_.store(false, std::memory_order_relaxed);
        }
    }

    void stop() {
        {
            std::lock_guard dispatch(dispatch_);
            stopping_.store(true, std::memory_order_release);
            uint32_t next = generation_.load(std::memory_order_relaxed) + 1u;
            if (next == 0) next = 1u;
            gate_.store((static_cast<uint64_t>(next) << 32) | kClosedBit, std::memory_order_release);
            generation_.store(next, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            generation_.notify_all();
        }
        for (auto& worker : workers_) worker.join();
    }

    void rethrow_worker_exception() {
        if (has_worker_exc_.load(std::memory_order_acquire)) {
            std::exception_ptr ex;
            std::swap(ex, worker_exc_);
            has_worker_exc_.store(false, std::memory_order_relaxed);
            std::rethrow_exception(ex);
        }
    }

    std::mutex dispatch_;
    std::mutex exc_mutex_;
    std::exception_ptr worker_exc_;
    std::atomic<bool> has_worker_exc_{false};
    const void* job_ = nullptr;
    Work work_ = nullptr;
    int64_t rows_ = 0;
    int64_t chunk_size_ = 1;
    bool dynamic_mode_ = false;
    std::atomic<bool> stopping_{false};
    alignas(64) std::atomic<uint32_t> generation_{0};
    alignas(64) std::atomic<uint64_t> gate_{kClosedBit};
    alignas(64) std::atomic<int64_t> next_row_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<uint32_t> active_done_{0};
    alignas(64) std::atomic<bool> main_sleeping_{false};
    std::vector<std::thread> workers_;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

CpuWorkers::CpuWorkers(int threads, bool spread_affinity) {
    if (threads < 0) throw std::invalid_argument("Expected --threads >= 0");
    const auto cores = threads == 0 || spread_affinity ? visible_physical_cores() : std::vector<PhysicalCore>{};
    const int visible = cores.empty() ? static_cast<int>(std::thread::hardware_concurrency()) : static_cast<int>(cores.size());
    state_ = std::make_unique<State>(threads > 0 ? threads : std::max(1, visible - 1),
                                    spread_affinity ? std::span<const PhysicalCore>(cores) : std::span<const PhysicalCore>());
}

CpuWorkers::~CpuWorkers() = default;
int CpuWorkers::count() const { return state_->count(); }
void CpuWorkers::run_impl(int64_t rows, const void* job, Work work) { state_->run(rows, job, work); }
void CpuWorkers::run_dynamic_impl(const void* job, Work work) { state_->run_dynamic(job, work); }

namespace {

template <DType Type>
float scalar_dense_dot(const uint8_t* row, const float* input, int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        float weight;
        if constexpr (Type == DType::F32) weight = reinterpret_cast<const float*>(row)[i];
        else if constexpr (Type == DType::F16) weight = fp16_to_fp32(reinterpret_cast<const uint16_t*>(row)[i]);
        else weight = bf16_to_fp32(reinterpret_cast<const uint16_t*>(row)[i]);
        sum += input[i] * weight;
    }
    return sum;
}

template <typename Block, int Size, void (*Dequantize)(const Block*, float*, int64_t)>
float scalar_quantized_dot(const uint8_t* row, const float* input, int cols) {
    const auto* blocks = reinterpret_cast<const Block*>(row);
    float sum = 0.0f;
    for (int i = 0; i < cols; i += Size) {
        float values[Size];
        Dequantize(blocks + i / Size, values, Size);
        for (int j = 0; j < Size; ++j) sum += input[i + j] * values[j];
    }
    return sum;
}

#ifdef FUSIONRT_CPU_MOE_AVX2
bool has_avx2_fma() {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    constexpr int mask = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & mask) != mask || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

bool use_avx2() {
    static const bool supported = has_avx2_fma();
    return supported;
}
#endif

#ifdef FUSIONRT_CPU_MOE_AVX512
bool has_avx512_vnni() {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    if (!(regs[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;
    __cpuidex(regs, 7, 0);
    constexpr unsigned mask = (1u << 16) | (1u << 30) | (1u << 31);  // F, BW, VL
    return (static_cast<unsigned>(regs[1]) & mask) == mask && (regs[2] & (1 << 11));
#else
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#endif
}

bool use_avx512_vnni() {
    static const bool supported = has_avx512_vnni();
    return supported;
}

bool use_avx512_vbmi() {
    static const bool supported = [] {
        if (!use_avx512_vnni()) return false;
#if defined(_MSC_VER)
        int regs[4];
        __cpuidex(regs, 7, 0);
        return (regs[2] & (1 << 1)) != 0;
#else
        return __builtin_cpu_supports("avx512vbmi") != 0;
#endif
    }();
    return supported;
}
#endif

template<class Codec>
float codec_dot(const uint8_t* row, const float* x, int cols) {
    float sum = 0;
    for (int i = 0; i < cols; i += Codec::kBlockSize, row += Codec::kBlockBytes)
        sum += Codec::dot_block(row, x + i);
    return sum;
}

template<class Codec>
void codec_dot_rows(const uint8_t* row, const float* const* x, int cols, int count, float* out) {
    std::fill_n(out, count, 0.0f);
    for (int i = 0; i < cols; i += Codec::kBlockSize, row += Codec::kBlockBytes) {
        float values[Codec::kBlockSize];
        Codec::dequant_block(row, values);
        for (int m = 0; m < count; ++m) {
            float sum = 0.0f;
            for (int j = 0; j < Codec::kBlockSize; ++j) sum += values[j] * x[m][i + j];
            out[m] += sum;
        }
    }
}

CpuMoeF32Rows f32_rows(DType type, int rows, CpuMoeMode mode) {
    if (rows <= 1 || mode == CpuMoeMode::Scalar) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) {
        if (const auto dot = cpu_moe_avx2_f32_rows(type)) return dot;
    }
#endif
    if (!is_weight_codec_dtype(type)) return nullptr;
    return visit_weight_codec(type, []<class Codec>() -> CpuMoeF32Rows { return codec_dot_rows<Codec>; });
}

CpuMoeDot row_dot(DType type, CpuMoeMode mode) {
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (mode != CpuMoeMode::Scalar && use_avx2()) {
        if (const auto dot = cpu_moe_avx2_dot(type)) return dot;
    }
#else
    (void)mode;
#endif
    if (is_weight_codec_dtype(type))
        return visit_weight_codec(type, []<class Codec>() -> CpuMoeDot { return codec_dot<Codec>; });
    switch (type) {
        case DType::F32: return scalar_dense_dot<DType::F32>;
        case DType::F16: return scalar_dense_dot<DType::F16>;
        case DType::BF16: return scalar_dense_dot<DType::BF16>;
        case DType::Q4_0: return scalar_quantized_dot<BlockQ4_0, 32, dequantize_row_q4_0>;
        case DType::Q4_1: return scalar_quantized_dot<BlockQ4_1, 32, dequantize_row_q4_1>;
        case DType::Q8_0: return scalar_quantized_dot<BlockQ8_0, 32, dequantize_row_q8_0>;
        case DType::Q2_K: return scalar_quantized_dot<BlockQ2_K, 256, dequantize_row_q2_k>;
        case DType::Q4_K: return scalar_quantized_dot<BlockQ4_K, 256, dequantize_row_q4_k>;
        case DType::Q5_K: return scalar_quantized_dot<BlockQ5_K, 256, dequantize_row_q5_k>;
        case DType::Q6_K: return scalar_quantized_dot<BlockQ6_K, 256, dequantize_row_q6_k>;
        default: throw std::invalid_argument("Unsupported CPU expert weight dtype");
    }
}

template<class Block, class Kernel, size_t N>
Kernel benchmark_kernels(const std::array<Kernel, N>& kernels) {
    const auto first = std::find_if(kernels.begin(), kernels.end(), [](Kernel kernel) { return kernel != nullptr; });
    if (first == kernels.end()) return nullptr;
    if (std::count_if(kernels.begin(), kernels.end(), [](Kernel kernel) { return kernel != nullptr; }) == 1)
        return *first;

    constexpr int blocks = 4, cols = blocks * 256;
    alignas(64) std::array<Block, blocks> weights;
    uint32_t seed = 1;
    auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<uint8_t>(seed >> 24);
    };
    for (auto& block : weights) {
        auto* bytes = reinterpret_cast<uint8_t*>(&block);
        std::generate_n(bytes, sizeof(Block), next);
        block.d = 0x2400;  // Use finite scales with nontrivial packed values.
        if constexpr (!std::is_same_v<Block, BlockQ6_K>) block.dmin = 0x1800;
    }
    alignas(64) std::array<std::array<CpuQ8K, blocks>, 4> activations;
    std::array<const CpuQ8K*, 4> inputs{};
    for (size_t i = 0; i < inputs.size(); ++i) {
        std::array<float, cols> values;
        std::generate(values.begin(), values.end(), [&] { return (static_cast<int>(next()) - 128) / 128.0f; });
        cpu_moe_quantize_q8(values.data(), activations[i].data(), cols);
        inputs[i] = activations[i].data();
    }

    const auto* row = reinterpret_cast<const uint8_t*>(weights.data());
    auto measure = [&](Kernel kernel) {
        const auto start = std::chrono::steady_clock::now();
        float sum = 0.0f;
        for (int i = 0; i < 96; ++i) {
            if constexpr (std::is_same_v<Kernel, CpuMoeQ8Dot>) {
                sum += kernel(row, inputs[i % 4], cols);
            } else {
                float out[4];
                kernel(row, inputs.data(), cols, 2 + i % 3, out);
                sum += out[0];
            }
        }
        volatile float observed = sum;
        (void)observed;
        return std::chrono::steady_clock::now() - start;
    };

    // Warm each candidate and rotate the measurement order to reduce clock and cache bias.
    constexpr size_t rounds = 7;
    using Duration = std::chrono::steady_clock::duration;
    std::array<std::array<Duration, rounds>, N> samples{};
    for (auto kernel : kernels) if (kernel) measure(kernel);
    for (size_t round = 0; round < rounds; ++round) {
        for (size_t i = 0; i < N; ++i) {
            const size_t index = (i + round) % N;
            if (kernels[index]) samples[index][round] = measure(kernels[index]);
        }
    }
    auto best_time = Duration::max();
    Kernel best = *first;
    for (size_t i = 0; i < N; ++i) {
        if (!kernels[i]) continue;
        auto& times = samples[i];
        std::sort(times.begin(), times.end());
        if (times[rounds / 2] < best_time) {
            best_time = times[rounds / 2];
            best = kernels[i];
        }
    }
    return best;
}

template<class Block>
CpuMoeQ8Dot tuned_dot(DType dtype) {
    static const auto selected = benchmark_kernels<Block>(
        std::array{cpu_moe_avx2_integer_dot(dtype), cpu_moe_vnni_dot(dtype), cpu_moe_vnni_dot(dtype, true)});
    return selected;
}

template<class Block>
CpuMoeQ8Rows tuned_rows(DType dtype) {
    static const auto selected = [dtype] {
        CpuMoeQ8Rows avx2 = nullptr, vnni = nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX2
        if (use_avx2()) avx2 = cpu_moe_avx2_q8_rows(dtype);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX512
        if (use_avx512_vnni()) vnni = cpu_moe_avx512_q8_rows(dtype);
#endif
        (void)dtype;
        return benchmark_kernels<Block>(std::array{avx2, vnni});
    }();
    return selected;
}

}  // namespace

CpuMoeQ8Dot cpu_moe_q8_dot(DType dtype) {
    switch (dtype) {
        case DType::Q2_K: return tuned_dot<BlockQ2_K>(dtype);
        case DType::Q4_K: return tuned_dot<BlockQ4_K>(dtype);
        case DType::Q5_K: return tuned_dot<BlockQ5_K>(dtype);
        case DType::Q6_K: return tuned_dot<BlockQ6_K>(dtype);
        default: return nullptr;
    }
}

CpuMoeQ8Dot cpu_moe_avx2_integer_dot(DType dtype) {
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_q8_dot(dtype);
#else
    (void)dtype;
#endif
    return nullptr;
}

CpuMoeQ8Rows cpu_moe_q8_rows(DType dtype) {
    switch (dtype) {
        case DType::Q2_K: return tuned_rows<BlockQ2_K>(dtype);
        case DType::Q4_K: return tuned_rows<BlockQ4_K>(dtype);
        case DType::Q5_K: return tuned_rows<BlockQ5_K>(dtype);
        case DType::Q6_K: return tuned_rows<BlockQ6_K>(dtype);
        default: return nullptr;
    }
}

CpuMoeQ8Dot cpu_moe_vnni_dot(DType dtype, bool wide) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_q8_dot(dtype, wide);
#else
    (void)dtype;
    (void)wide;
#endif
    return nullptr;
}

CpuMoeQ8SmallDot cpu_moe_vnni_small_dot(DType dtype) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vbmi()) {
        if (const auto dot = cpu_moe_vbmi_small_dot(dtype)) return dot;
    }
    if (use_avx512_vnni()) return cpu_moe_avx512_small_dot(dtype);
#else
    (void)dtype;
#endif
    return nullptr;
}

CpuMoeMappedNvfp4::Dot cpu_moe_mapped_nvfp4_dot(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_nvfp4_dot();
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_mapped_nvfp4_dot();
#endif
    return nullptr;
}

CpuMoeMappedNvfp4::Rows cpu_moe_mapped_nvfp4_rows(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_nvfp4_rows();
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_mapped_nvfp4_rows();
#endif
    return nullptr;
}

CpuMoeMappedNvfp4::GateUpChunk cpu_moe_mapped_nvfp4_gate_up_chunk(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_nvfp4_gate_up_chunk();
#endif
    return nullptr;
}

CpuMoeMappedNvfp4::GateUpChunk cpu_moe_ranked_gate_up(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_ranked_gate_up();
#endif
    return nullptr;
}

CpuMoeMappedNvfp4::DownChunk cpu_moe_mapped_nvfp4_down_chunk(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_nvfp4_down_chunk();
#endif
    return nullptr;
}

CpuMoeBlockNvfp4GateUpChunk cpu_moe_block_nvfp4_gate_up_chunk(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_block_nvfp4_gate_up_chunk();
#endif
    return nullptr;
}

CpuMoeBlockNvfp4GateUpChunk cpu_moe_block_nvfp4_ranked_gate_up(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_block_nvfp4_ranked_gate_up();
#endif
    return nullptr;
}

CpuMoeBlockNvfp4DownChunk cpu_moe_block_nvfp4_down_chunk(CpuMoeMode mode) {
    if (mode != CpuMoeMode::ParallelQ8_1) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_block_nvfp4_down_chunk();
#endif
    return nullptr;
}

CpuMoeMappedFp8::Dot cpu_moe_mapped_fp8_dot(CpuMoeMode mode) {
    if (mode == CpuMoeMode::Scalar) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_fp8_dot();
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_mapped_fp8_dot();
#endif
    return nullptr;
}

CpuMoeMappedFp8::Rows cpu_moe_mapped_fp8_rows(CpuMoeMode mode) {
    if (mode == CpuMoeMode::Scalar) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_fp8_rows();
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_mapped_fp8_rows();
#endif
    return nullptr;
}

CpuMoeMappedFp8::GateUpChunk cpu_moe_mapped_fp8_gate_up_chunk(CpuMoeMode mode) {
    if (mode == CpuMoeMode::Scalar) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_fp8_gate_up_chunk();
#endif
    return nullptr;
}

CpuMoeMappedFp8::DownChunk cpu_moe_mapped_fp8_down_chunk(CpuMoeMode mode) {
    if (mode == CpuMoeMode::Scalar) return nullptr;
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vnni()) return cpu_moe_avx512_mapped_fp8_down_chunk();
#endif
    return nullptr;
}

CpuMoeQ8SmallDot cpu_moe_basis_q8_dot(DType dtype) {
    if (const auto vnni = cpu_moe_vnni_small_dot(dtype)) return vnni;
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_basis_q8_dot(dtype);
#endif
    return nullptr;
}

CpuMoeQ8SmallRows cpu_moe_vnni_basis_q8_rows(DType dtype) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (use_avx512_vbmi()) {
        if (const auto rows = cpu_moe_vbmi_basis_q8_rows(dtype)) return rows;
    }
    if (use_avx512_vnni()) return cpu_moe_avx512_basis_q8_rows(dtype);
#else
    (void)dtype;
#endif
    return nullptr;
}

CpuMoeQ8SmallRows cpu_moe_basis_q8_rows(DType dtype) {
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) return cpu_moe_avx2_basis_q8_rows(dtype);
#else
    (void)dtype;
#endif
    return nullptr;
}

CpuMoeQ8SmallDot cpu_moe_repacked_small_dot(DType type, [[maybe_unused]] CpuMoeRepackIsa isa) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (isa != CpuMoeRepackIsa::Avx2 && use_avx512_vnni()) return cpu_moe_repack::vnni_small_dot(type);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (isa != CpuMoeRepackIsa::Vnni && use_avx2()) return cpu_moe_repack::avx2_small_dot(type);
#endif
    return nullptr;
}

CpuMoeQ8Dot cpu_moe_repacked_q8_dot(DType type, [[maybe_unused]] CpuMoeRepackIsa isa) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (isa != CpuMoeRepackIsa::Avx2 && use_avx512_vnni()) return cpu_moe_repack::vnni_q8_dot(type);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (isa != CpuMoeRepackIsa::Vnni && use_avx2()) return cpu_moe_repack::avx2_q8_dot(type);
#endif
    return nullptr;
}

static float finite_activation(float x) { return std::isfinite(x) ? x : 0.0f; }

CpuMoeQ8SmallRows cpu_moe_repacked_small_rows(DType type, [[maybe_unused]] CpuMoeRepackIsa isa) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (isa != CpuMoeRepackIsa::Avx2 && use_avx512_vnni()) return cpu_moe_repack::vnni_small_rows(type);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (isa != CpuMoeRepackIsa::Vnni && use_avx2()) return cpu_moe_repack::avx2_small_rows(type);
#endif
    (void)type;
    return nullptr;
}

CpuMoeQ8Rows cpu_moe_repacked_q8_rows(DType type, [[maybe_unused]] CpuMoeRepackIsa isa) {
#ifdef FUSIONRT_CPU_MOE_AVX512
    if (isa != CpuMoeRepackIsa::Avx2 && use_avx512_vnni()) return cpu_moe_repack::vnni_q8_rows(type);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (isa != CpuMoeRepackIsa::Vnni && use_avx2()) return cpu_moe_repack::avx2_q8_rows(type);
#endif
    (void)type;
    return nullptr;
}

static int8_t quantize_activation(float x, float peak, float inv) {
    const float q = std::isfinite(inv) ? x * inv : (x / peak) * 127.0f;
    return static_cast<int8_t>(std::clamp(std::nearbyint(q), -127.0f, 127.0f));
}

static void quantize_q8_small(const float* input, CpuQ8Small* output, int cols, bool match_q8_1) {
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) {
        cpu_moe_avx2_quantize_q8_small(input, output, cols, match_q8_1);
        return;
    }
#endif
    for (int i = 0; i < cols; i += 32) {
        auto& block = output[i / 32];
        float max = 0.0f;
        for (int j = 0; j < 32; ++j) max = std::max(max, std::abs(finite_activation(input[i + j])));
        block.scale = match_q8_1 ? max * (1.0f / 127.0f) : max / 127.0f;
        const float inv = max > 0.0f ? 127.0f / max : 0.0f;
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            block.values[j] = quantize_activation(finite_activation(input[i + j]), max, inv);
            sum += block.values[j];
        }
        block.sum = static_cast<int16_t>(sum);
    }
}

void cpu_moe_quantize_q8_small(const float* input, CpuQ8Small* output, int cols) {
    quantize_q8_small(input, output, cols, false);
}

void cpu_moe_quantize_q8(const float* input, CpuQ8K* output, int cols) {
#ifdef FUSIONRT_CPU_MOE_AVX2
    if (use_avx2()) {
        cpu_moe_avx2_quantize_q8(input, output, cols);
        return;
    }
#endif
    for (int i = 0; i < cols; i += 256) {
        auto& block = output[i / 256];
        float max = 0.0f;
        for (int j = 0; j < 256; ++j) max = std::max(max, std::abs(finite_activation(input[i + j])));
        block.scale = max / 127.f;
        const float inv = max > 0.f ? 127.f / max : 0.f;
        for (int sub = 0; sub < 16; ++sub) {
            int sum = 0;
            for (int j = sub * 16; j < (sub + 1) * 16; ++j) {
                block.values[j] = quantize_activation(finite_activation(input[i + j]), max, inv);
                sum += block.values[j];
            }
            block.sums[sub] = static_cast<int16_t>(sum);
        }
    }
}

template<DType Type>
static float native_q8_1_dot(const uint8_t* weight, const CpuQ8Small* input, int cols) {
    using Basis = IntegerWeightBasis<Type>;
    float result = 0.0f;
    for (int block = 0; block < cols; block += Basis::kBlockSize, weight += Basis::kBlockBytes) {
        for (int i = 0; i < Basis::kBlockSize; i += Basis::kMmqScaleSize) {
            const auto& x = input[(block + i) / 32];
            int sum = 0;
            for (int j = 0; j < Basis::kMmqScaleSize; ++j)
                sum += Basis::quant(weight, i + j) * x.values[(i + j) % 32];
            const auto p = Basis::group_params(weight, i);
            if constexpr (Basis::kAffine)
                result += x.scale * (p.scale * sum + p.offset * x.sum);
            else
                result += (p.scale * x.scale) * sum;
        }
    }
    return result;
}

template<bool ExpertOps, bool MappedSlots>
static int accumulate_layer(CpuWorkers* workers, CpuMoeWorkspace& scratch,
    const HostTensor& gate, const HostTensor& up, const HostTensor& down,
    const int32_t* indices, const float* weights, int first_cold, int host_first, int rows, int top_k,
    const float* input, float* output, CpuMoeMode mode, bool geglu, const float* gate_scale,
    const float* up_scale, const int32_t* expert_to_slot, const CpuMoePreparedWeights* prepared,
    CpuMoeTraffic* traffic, std::span<const int32_t> offloaded_slots,
    const CpuMoeL2Slabs* l2_slabs, const CpuMoeMappedNvfp4& mapped, std::span<float> rank_output,
    const CpuMoeMappedFp8& mapped_fp8) {
    auto activate = [&](float g, float u, [[maybe_unused]] int route) {
        if constexpr (ExpertOps) {
            const int expert = indices[route];
            if (gate_scale) g *= gate_scale[expert];
            if (up_scale) u *= up_scale[expert];
            if (geglu) return (0.5f * g) * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
        }
        return (g / (1.0f + std::exp(-g))) * u;
    };
    auto& jobs = scratch.jobs;
    jobs.clear();
    jobs.reserve(static_cast<size_t>(rows) * top_k);
    scratch.offsets.resize(static_cast<size_t>(rows) + 1);
    const int hidden = static_cast<int>(down.desc.shape[1]);
    const int inter = static_cast<int>(down.desc.shape[2]);
    // Ranked output and the pipelined tile scheduler share these bounds.
    constexpr int kPipelinedMappedMaxRows = MappedRankWorkspace::rows;
    constexpr int kPipelinedMappedMaxRoutes = MappedRankWorkspace::routes;
    constexpr size_t kPipelinedMappedDotLimit = MappedRankWorkspace::bytes;
    if (!rank_output.empty() &&
        (!mapped || !mapped.rows || !mapped.down_chunk || !workers || workers->count() < 2 ||
         rows < 2 || rows > kPipelinedMappedMaxRows || top_k < 1 || top_k > 8 ||
         rows * top_k > kPipelinedMappedMaxRoutes || hidden <= 0 || inter <= 0 || inter > 16384 ||
         (rows > 8 && rank_output.size_bytes() > kPipelinedMappedDotLimit) ||
         rank_output.size() != static_cast<size_t>(rows * top_k) * hidden))
        throw std::invalid_argument("Invalid mapped MoE rank output");
    const bool use_l2 = l2_slabs && l2_slabs->slab_slots > 0 && l2_slabs->expert_to_l2_slot != nullptr;
    const bool fp8_active = !mapped && static_cast<bool>(mapped_fp8);
    const bool any_mapped = static_cast<bool>(mapped) || fp8_active;
    const bool packed = mapped ? mapped.up.empty() :
        fp8_active ? mapped_fp8.up.empty() :
        use_l2 ? l2_slabs->up_slabs.empty() : up.bytes().empty();
    const bool match_q8_1 = mode == CpuMoeMode::ParallelQ8_1;
    const bool quantize_codecs = mode == CpuMoeMode::ParallelQ8 || match_q8_1;
    const auto native_small = [](DType type) {
        return visit_native_moe_q8_1(type, []<DType Type> { return native_q8_1_dot<Type>; });
    };
    if (!quantize_codecs || use_l2 || any_mapped) prepared = nullptr;
    const auto plane = [&](DType type, const CpuMoeRepackedMatrix CpuMoePreparedWeights::* member) {
        const auto* p = prepared && cpu_moe_can_repack(type, mode) ? &(prepared->*member) : nullptr;
        return p && p->use_packed(rows == 1) ? p : nullptr;
    };
    const auto* repacked_gate = plane(gate.desc.dtype, &CpuMoePreparedWeights::gate);
    const auto* repacked_up = packed ? repacked_gate : plane(up.desc.dtype, &CpuMoePreparedWeights::up);
    const auto* repacked_down = plane(down.desc.dtype, &CpuMoePreparedWeights::down);
    const auto layout = [&](const HostTensor& tensor, int cols, const CpuMoeRepackedMatrix* p) {
        if (mapped) return std::pair{static_cast<const uint8_t*>(nullptr), static_cast<size_t>(cols / 2 + cols / 16)};
        if (fp8_active) return std::pair{static_cast<const uint8_t*>(nullptr), static_cast<size_t>(cols / 128) * 132};
        return p ? std::pair{p->data.get(), p->stride}
                 : std::pair{tensor.bytes().data(), row_nbytes(tensor.desc.dtype, cols)};
    };
    const auto [gate_data, gate_stride] = layout(gate, hidden, repacked_gate);
    const auto [up_data, up_stride] = packed ? std::pair{gate_data, gate_stride} : layout(up, hidden, repacked_up);
    const auto [down_data, down_stride] = layout(down, inter, repacked_down);
    for (int row = 0; row < rows; ++row) {
        scratch.offsets[row] = static_cast<int>(jobs.size());
        for (int k = 0; k < top_k; ++k) {
            const int route = row * top_k + k;
            const int id = indices[route];
            if (id < host_first || static_cast<int64_t>(id) - host_first >= down.desc.shape[0]) continue;
            if (static_cast<size_t>(id) < offloaded_slots.size() && offloaded_slots[id] >= 0) continue;
            if constexpr (MappedSlots) {
                if (expert_to_slot[id] >= 0) continue;
            } else if (id < first_cold) continue;
            if (use_l2) {
                if (id >= 0 && id < l2_slabs->num_experts) {
                    const int32_t l2s = l2_slabs->expert_to_l2_slot[id];
                    if (l2s >= 0) {
                        const size_t slab = static_cast<size_t>(l2s / l2_slabs->slab_slots);
                        const size_t off = static_cast<size_t>(l2s % l2_slabs->slab_slots);
                        const auto* g = l2_slabs->gate_slabs[slab] + off * l2_slabs->unit_gate;
                        const auto* u = packed ? (g + static_cast<size_t>(inter) * gate_stride)
                                               : (l2_slabs->up_slabs[slab] + off * l2_slabs->unit_up);
                        const auto* d = l2_slabs->down_slabs[slab] + off * l2_slabs->unit_down;
                        jobs.push_back({route, g, u, d});
                        continue;
                    }
                }
                if (!any_mapped && !gate_data) continue;
            }
            if (any_mapped) {
                jobs.push_back({route, nullptr, nullptr, nullptr});
                continue;
            }
            const size_t expert = static_cast<size_t>(id - host_first);
            const size_t first = expert * inter;
            const auto* g = gate_data + first * (packed ? 2 : 1) * gate_stride;
            const auto* u = packed ? g + inter * gate_stride : up_data + first * up_stride;
            const auto* d = down_data + expert * hidden * down_stride;
            jobs.push_back({route, g, u, d});
        }
    }
    const int cold = static_cast<int>(jobs.size());
    scratch.offsets[rows] = cold;
    if (traffic) *traffic = {};
    if (cold == 0) return 0;

    if (rows > 1) {
        auto& grouped = scratch.grouped;
        auto& offsets = scratch.expert_offsets;
        grouped.resize(cold);
        offsets.assign(static_cast<size_t>(down.desc.shape[0]), 0);
        const auto expert = [&](const auto& job) { return indices[job.row] - host_first; };
        for (const auto& job : jobs) ++offsets[expert(job)];
        int begin = 0;
        for (auto& count : offsets) {
            const int next = begin + count;
            count = begin;
            begin = next;
        }
        for (int j = 0; j < cold; ++j) grouped[offsets[expert(jobs[j])]++] = j;
    }
    auto& act = scratch.activation;
    act.reserve(static_cast<size_t>(rows) * top_k * inter);
    act.resize(static_cast<size_t>(cold) * inter);
    const auto gate_dot = any_mapped || repacked_gate ? nullptr : row_dot(gate.desc.dtype, mode);
    const auto up_dot = packed ? gate_dot : any_mapped || repacked_up ? nullptr : row_dot(up.desc.dtype, mode);
    const auto down_dot = any_mapped || repacked_down ? nullptr : row_dot(down.desc.dtype, mode);
    const bool integer = !any_mapped && (quantize_codecs || mode == CpuMoeMode::Parallel);
    const auto dot_k = [&](DType type) -> CpuMoeQ8Dot {
        if (match_q8_1 && native_small(type)) return nullptr;
        return integer && (quantize_codecs || type != DType::Q5_K) ? cpu_moe_q8_dot(type) : nullptr;
    };
    const auto dot_small = [&](DType type) -> CpuMoeQ8SmallDot {
        if (!integer) return nullptr;
        if (const auto scalar = native_small(type)) {
            if (!match_q8_1) return nullptr;
            if (const auto simd = cpu_moe_basis_q8_dot(type)) return simd;
            return scalar;
        }
        if (is_weight_codec_dtype(type)) return quantize_codecs ? cpu_moe_basis_q8_dot(type) : nullptr;
        return cpu_moe_vnni_small_dot(type);
    };
    const auto q8_dot = [&](DType type, const CpuMoeRepackedMatrix* p) {
        return p ? cpu_moe_repacked_q8_dot(type, p->isa(rows == 1)) : dot_k(type);
    };
    const auto small_dot = [&](DType type, const CpuMoeRepackedMatrix* p) {
        return p ? cpu_moe_repacked_small_dot(type, p->isa(rows == 1)) : dot_small(type);
    };
    const auto gate_q8 = q8_dot(gate.desc.dtype, repacked_gate);
    const auto up_q8 = packed ? gate_q8 : q8_dot(up.desc.dtype, repacked_up);
    const auto down_q8 = q8_dot(down.desc.dtype, repacked_down);
    const auto gate_small = small_dot(gate.desc.dtype, repacked_gate);
    const auto up_small = packed ? gate_small : small_dot(up.desc.dtype, repacked_up);
    const auto down_small = small_dot(down.desc.dtype, repacked_down);
    const int hidden_blocks = hidden / 256, inter_blocks = inter / 256;
    const int hidden_small_blocks = hidden / 32, inter_small_blocks = inter / 32;
    const auto q8_rows = [rows](DType type, CpuMoeQ8Dot dot, const CpuMoeRepackedMatrix* p) -> CpuMoeQ8Rows {
        if (rows <= 1 || !dot) return nullptr;
        return p ? cpu_moe_repacked_q8_rows(type, p->prefill_isa) : cpu_moe_q8_rows(type);
    };
    const auto gate_rows_q8 = q8_rows(gate.desc.dtype, gate_q8, repacked_gate);
    const auto up_rows_q8 = packed ? gate_rows_q8 : q8_rows(up.desc.dtype, up_q8, repacked_up);
    const auto down_rows_q8 = q8_rows(down.desc.dtype, down_q8, repacked_down);
    const bool quantize_input_q8 = gate_q8 || up_q8;
    const bool quantize_input_small = mapped || gate_small || up_small;
    if (quantize_input_q8 || quantize_input_small) {
        if (quantize_input_q8) scratch.input_q8.resize(static_cast<size_t>(rows) * hidden_blocks);
        if (quantize_input_small) scratch.input_q8_small.resize(static_cast<size_t>(rows) * hidden_small_blocks);
        const auto quantize = [&](int64_t begin, int64_t end) {
            for (auto row = begin; row < end; ++row) {
                if (scratch.offsets[row] == scratch.offsets[row + 1]) continue;
                const auto* x = input + static_cast<size_t>(row) * hidden;
                if (quantize_input_q8) cpu_moe_quantize_q8(x, scratch.input_q8.data() + row * hidden_blocks, hidden);
                if (quantize_input_small)
                    quantize_q8_small(x, scratch.input_q8_small.data() + row * hidden_small_blocks,
                                      hidden, match_q8_1);
            }
        };
        if (workers && rows >= 2LL * workers->count() && int64_t{rows} * hidden >= 2048LL * workers->count())
            workers->run(rows, quantize);
        else quantize(0, rows);
    }
    if (down_q8) scratch.activation_q8.resize(static_cast<size_t>(cold) * inter_blocks);
    const bool quantize_down_small = mapped || down_small;
    if (quantize_down_small) scratch.activation_q8_small.resize(static_cast<size_t>(cold) * inter_small_blocks);
    const auto small_rows = [rows](DType type, CpuMoeQ8SmallDot dot, const CpuMoeRepackedMatrix* p) -> CpuMoeQ8SmallRows {
        if (rows <= 1 || !dot) return nullptr;
        if (p) return cpu_moe_repacked_small_rows(type, p->prefill_isa);
        if (const auto vnni = cpu_moe_vnni_basis_q8_rows(type)) return vnni;
        return cpu_moe_basis_q8_rows(type);
    };
    const auto gate_rows_small = small_rows(gate.desc.dtype, gate_small, repacked_gate);
    const auto up_rows_small = packed ? gate_rows_small : small_rows(up.desc.dtype, up_small, repacked_up);
    const auto down_rows_small = small_rows(down.desc.dtype, down_small, repacked_down);
    const auto gate_codec = any_mapped || gate_q8 || gate_small ? nullptr : f32_rows(gate.desc.dtype, rows, mode);
    const auto up_codec = packed ? gate_codec : any_mapped || up_q8 || up_small ? nullptr : f32_rows(up.desc.dtype, rows, mode);
    const auto down_codec = any_mapped || down_q8 || down_small ? nullptr : f32_rows(down.desc.dtype, rows, mode);
    const bool ranked_glu = !rank_output.empty() ||
        (mapped && mapped.gate_up_chunk && mapped.gate_up_chunk == cpu_moe_ranked_gate_up(mode));
    const auto block_gu_chunk = ((!any_mapped || use_l2) && !repacked_gate && !repacked_up &&
        gate.desc.dtype == DType::NVFP4 && (packed || up.desc.dtype == DType::NVFP4) &&
        hidden <= 16384 && (hidden % 64 == 0))
        ? (ranked_glu ? cpu_moe_block_nvfp4_ranked_gate_up(mode)
                      : cpu_moe_block_nvfp4_gate_up_chunk(mode))
        : nullptr;
    const auto block_dn_chunk = ((!any_mapped || use_l2) && !repacked_down &&
        down.desc.dtype == DType::NVFP4 &&
        inter <= 16384 && (inter % 64 == 0))
        ? cpu_moe_block_nvfp4_down_chunk(mode) : nullptr;
    const bool block_nvfp4_batched = block_gu_chunk && block_dn_chunk && rows > 1;
    const bool mapped_batched = mapped && mapped.rows != nullptr && rows > 1;
    const bool fp8_batched = fp8_active && mapped_fp8.rows != nullptr && rows > 1;
    const bool batched_gate = gate_rows_q8 || up_rows_q8 || gate_rows_small || up_rows_small || gate_codec || up_codec || mapped_batched || fp8_batched || block_nvfp4_batched;
    const bool batched_down = down_rows_q8 || down_rows_small || down_codec || mapped_batched || fp8_batched || block_nvfp4_batched;
    constexpr int tile_rows = cpu_moe_repack::kTileRows;
    constexpr int kMaxMappedTile = 8;
    const int active_tile_rows = (mapped_batched || fp8_batched || block_nvfp4_batched) ? kMaxMappedTile : tile_rows;
    if (batched_gate || batched_down) {
        auto& tiles = scratch.tiles;
        tiles.clear();
        for (int i = 0; i < cold;) {
            const int expert = indices[jobs[scratch.grouped[i]].row];
            tiles.push_back(i);
            const int limit = i + std::min(active_tile_rows, cold - i);
            while (++i < limit && indices[jobs[scratch.grouped[i]].row] == expert) {}
        }
        tiles.push_back(cold);
    }
    if (traffic) {
        const auto tiles = (batched_gate || batched_down) ? scratch.tiles.size() - 1 : static_cast<size_t>(cold);
        const auto passes = [&](bool tiled) { return static_cast<int64_t>(tiled ? tiles : cold); };
        traffic->tile_count = static_cast<int>(tiles);
        traffic->weight_bytes = passes(gate_rows_q8 || gate_rows_small || gate_codec) * inter * gate_stride +
            passes(up_rows_q8 || up_rows_small || up_codec) * inter * up_stride +
            passes(batched_down) * hidden * down_stride;
    }
    auto gate_up_tile = [&](int64_t begin, int64_t end) {
        for (auto idx = begin; idx < end;) {
            const auto tile = static_cast<size_t>(idx / inter);
            const int start = scratch.tiles[tile], count = scratch.tiles[tile + 1] - start;
            const auto first = idx % inter;
            const auto limit = first + std::min<int64_t>(inter - first, end - idx);
            const auto* ids = scratch.grouped.data() + start;
            const auto& job = jobs[ids[0]];
            std::array<const float*, kMaxMappedTile> xs{};
            std::array<const CpuQ8K*, kMaxMappedTile> qx{};
            std::array<const CpuQ8Small*, kMaxMappedTile> sx{};
            for (int m = 0; m < count; ++m) {
                const auto token = static_cast<size_t>(jobs[ids[m]].row / top_k);
                xs[m] = input + token * hidden;
                if (gate_q8 || up_q8) qx[m] = scratch.input_q8.data() + token * hidden_blocks;
                if (quantize_input_small) sx[m] = scratch.input_q8_small.data() + token * hidden_small_blocks;
            }
            if (block_nvfp4_batched && job.gate != nullptr) {
                const int expert = indices[job.row];
                float* act_ptrs[kMaxMappedTile];
                for (int m = 0; m < count; ++m) act_ptrs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                block_gu_chunk(job.gate, job.up, sx.data(), hidden, count,
                               static_cast<int>(first), static_cast<int>(limit),
                               ExpertOps && geglu, gs, us, act_ptrs);
                idx += limit - first;
                continue;
            }
            if (mapped_batched) {
                const int expert = indices[job.row];
                const auto& gm = mapped.gate[expert];
                const auto& um = packed ? mapped.gate[expert] : mapped.up[expert];
                const auto* g_val = gm.values.bytes().data();
                const auto* g_scl = gm.block_scales.bytes().data();
                const float g_glob = gm.desc.dtype == DType::NVFP4_SCALED ? gm.global : 1.f;
                const auto* u_val = um.values.bytes().data();
                const auto* u_scl = um.block_scales.bytes().data();
                const float u_glob = um.desc.dtype == DType::NVFP4_SCALED ? um.global : 1.f;
                const int up_first = packed ? inter : 0;
                const size_t val_stride = static_cast<size_t>(hidden / 2);
                const size_t scl_stride = static_cast<size_t>(hidden / 16);
                if (mapped.gate_up_chunk && hidden <= 16384) {
                    float* act_ptrs[kMaxMappedTile];
                    for (int m = 0; m < count; ++m) act_ptrs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                    const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                    const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                    mapped.gate_up_chunk(g_val, g_scl, g_glob, u_val, u_scl, u_glob,
                                         sx.data(), hidden, count,
                                         static_cast<int>(first), static_cast<int>(limit), up_first,
                                         ExpertOps && geglu, gs, us, act_ptrs);
                    idx += limit - first;
                    continue;
                }
                for (auto row = first; row < limit; ++row) {
                    float g[kMaxMappedTile], u[kMaxMappedTile];
                    const size_t ur = static_cast<size_t>(up_first) + static_cast<size_t>(row);
                    if (count == 1) {
                        g[0] = mapped.dot(g_val + row * val_stride, g_scl + row * scl_stride, g_glob, sx[0], hidden);
                        u[0] = mapped.dot(u_val + ur * val_stride, u_scl + ur * scl_stride, u_glob, sx[0], hidden);
                    } else {
                        mapped.rows(g_val + row * val_stride, g_scl + row * scl_stride, g_glob, sx.data(), hidden, count, g);
                        mapped.rows(u_val + ur * val_stride, u_scl + ur * scl_stride, u_glob, sx.data(), hidden, count, u);
                    }
                    for (int m = 0; m < count; ++m)
                        act[static_cast<size_t>(ids[m]) * inter + row] = activate(g[m], u[m], jobs[ids[m]].row);
                }
                idx += limit - first;
                continue;
            }
            if (fp8_batched) {
                const int expert = indices[job.row];
                const bool blk = job.gate != nullptr;
                const uint8_t* g_val = nullptr;
                const float* g_scl = nullptr;
                const uint8_t* u_val = nullptr;
                const float* u_scl = nullptr;
                int up_first = 0;
                size_t row_stride = 0;
                if (blk) {
                    g_val = job.gate;
                    u_val = job.up;
                    row_stride = gate_stride;
                } else {
                    const auto& gm = mapped_fp8.gate[expert];
                    const auto& um = packed ? mapped_fp8.gate[expert] : mapped_fp8.up[expert];
                    g_val = gm.values.bytes().data();
                    g_scl = reinterpret_cast<const float*>(gm.block_scales.bytes().data());
                    u_val = um.values.bytes().data();
                    u_scl = reinterpret_cast<const float*>(um.block_scales.bytes().data());
                    up_first = packed ? inter : 0;
                    row_stride = static_cast<size_t>(hidden);
                }
                if (mapped_fp8.gate_up_chunk) {
                    float* act_ptrs[kMaxMappedTile];
                    for (int m = 0; m < count; ++m) act_ptrs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                    const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                    const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                    mapped_fp8.gate_up_chunk(g_val, g_scl, u_val, u_scl, xs.data(), hidden, count,
                                             static_cast<int>(first), static_cast<int>(limit), up_first,
                                             ExpertOps && geglu, gs, us, act_ptrs, blk);
                    idx += limit - first;
                    continue;
                }
                for (auto row = first; row < limit; ++row) {
                    float g[kMaxMappedTile], u[kMaxMappedTile];
                    const size_t gr = static_cast<size_t>(row);
                    const size_t ur = static_cast<size_t>(up_first) + gr;
                    if (count == 1) {
                        g[0] = mapped_fp8.dot(g_val + gr * row_stride, g_scl ? g_scl + gr : nullptr, xs[0], hidden, blk);
                        u[0] = mapped_fp8.dot(u_val + ur * row_stride, u_scl ? u_scl + ur : nullptr, xs[0], hidden, blk);
                    } else {
                        mapped_fp8.rows(g_val + gr * row_stride, g_scl ? g_scl + gr : nullptr, xs.data(), hidden, count, g, blk);
                        mapped_fp8.rows(u_val + ur * row_stride, u_scl ? u_scl + ur : nullptr, xs.data(), hidden, count, u, blk);
                    }
                    for (int m = 0; m < count; ++m)
                        act[static_cast<size_t>(ids[m]) * inter + row] = activate(g[m], u[m], jobs[ids[m]].row);
                }
                idx += limit - first;
                continue;
            }
            auto dot = [&](auto batch, auto batch_small, auto codec, auto quantized, auto small, auto scalar,
                           const uint8_t* w, float* out) {
                if (codec && count > 1) codec(w, xs.data(), hidden, count, out);
                else if (batch && count > 1) batch(w, qx.data(), hidden, count, out);
                else if (batch_small && count > 1) batch_small(w, sx.data(), hidden, count, out);
                else for (int m = 0; m < count; ++m)
                    out[m] = quantized ? quantized(w, qx[m], hidden) :
                        small ? small(w, sx[m], hidden) : scalar(w, xs[m], hidden);
            };
            for (auto row = first; row < limit; ++row) {
                float g[tile_rows], u[tile_rows];
                dot(gate_rows_q8, gate_rows_small, gate_codec, gate_q8, gate_small, gate_dot, job.gate + row * gate_stride, g);
                dot(up_rows_q8, up_rows_small, up_codec, up_q8, up_small, up_dot, job.up + row * up_stride, u);
                for (int m = 0; m < count; ++m)
                    act[static_cast<size_t>(ids[m]) * inter + row] = activate(g[m], u[m], jobs[ids[m]].row);
            }
            idx += limit - first;
        }
    };
    auto mapped_project = [&](const MappedQuantizedMatrix& matrix, int cols) {
        const auto* values = matrix.values.bytes().data();
        const auto* scales = matrix.block_scales.bytes().data();
        // Compact NVFP4 still applies its per-projection scale in the same
        // epilogue as the packed path (down's scale is in the route weight).
        const float global = matrix.desc.dtype == DType::NVFP4_SCALED ? matrix.global : 1.f;
        return [=, dot = mapped.dot](size_t row, const CpuQ8Small* x) {
            return dot(values + row * (cols / 2), scales + row * (cols / 16), global, x, cols);
        };
    };
    auto mapped_down = [&](size_t j) {
        const auto projection = mapped_project(mapped.down[indices[jobs[j].row]], inter);
        const auto* x = scratch.activation_q8_small.data() + j * inter_small_blocks;
        return [projection, x](size_t row) { return projection(row, x); };
    };
    auto fp8_down = [&](size_t j) {
        const auto& job = jobs[j];
        const bool blk = job.down != nullptr;
        const uint8_t* d_val = nullptr;
        const float* d_scl = nullptr;
        size_t row_stride = 0;
        if (blk) {
            d_val = job.down;
            row_stride = down_stride;
        } else {
            const auto& dm = mapped_fp8.down[indices[job.row]];
            d_val = dm.values.bytes().data();
            d_scl = reinterpret_cast<const float*>(dm.block_scales.bytes().data());
            row_stride = static_cast<size_t>(inter);
        }
        const auto* x = act.data() + j * inter;
        return [=, dot = mapped_fp8.dot](size_t row) {
            return dot(d_val + row * row_stride, d_scl ? d_scl + row : nullptr, x, inter, blk);
        };
    };
    auto gate_up = [&](int64_t begin, int64_t end) {
        for (auto idx = begin; idx < end;) {
            const int tile = static_cast<int>(idx / inter);
            const auto first = idx % inter;
            const auto limit = first + std::min<int64_t>(inter - first, end - idx);
            const int job_id = rows > 1 ? scratch.grouped[tile] : tile;
            const auto& job = jobs[job_id];
            const auto token = static_cast<size_t>(job.row / top_k);
            const auto* x = input + token * hidden;
            const auto* qx = (gate_q8 || up_q8) ? scratch.input_q8.data() + token * hidden_blocks : nullptr;
            const auto* sx = quantize_input_small ? scratch.input_q8_small.data() + token * hidden_small_blocks : nullptr;
            auto* dst = act.data() + static_cast<size_t>(job_id) * inter;
            if (block_gu_chunk && job.gate != nullptr) {
                const int expert = indices[job.row];
                const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                const CpuQ8Small* in_ptr = sx;
                float* act_ptr = dst;
                block_gu_chunk(job.gate, job.up, &in_ptr, hidden, 1,
                               static_cast<int>(first), static_cast<int>(limit),
                               ExpertOps && geglu, gs, us, &act_ptr);
                idx += limit - first;
                continue;
            }
            if (mapped) {
                const int expert = indices[job.row];
                const auto& gm = mapped.gate[expert];
                const auto& um = packed ? mapped.gate[expert] : mapped.up[expert];
                const int up_first = packed ? inter : 0;
                if (mapped.gate_up_chunk && hidden <= 16384) {
                    const float g_glob = gm.desc.dtype == DType::NVFP4_SCALED ? gm.global : 1.f;
                    const float u_glob = um.desc.dtype == DType::NVFP4_SCALED ? um.global : 1.f;
                    const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                    const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                    const CpuQ8Small* in_ptr = sx;
                    float* act_ptr = dst;
                    mapped.gate_up_chunk(gm.values.bytes().data(), gm.block_scales.bytes().data(), g_glob,
                                         um.values.bytes().data(), um.block_scales.bytes().data(), u_glob,
                                         &in_ptr, hidden, 1,
                                         static_cast<int>(first), static_cast<int>(limit), up_first,
                                         ExpertOps && geglu, gs, us, &act_ptr);
                    idx += limit - first;
                    continue;
                }
                const auto g = mapped_project(gm, hidden);
                const auto u = mapped_project(um, hidden);
                for (auto row = first; row < limit; ++row)
                    dst[row] = activate(g(row, sx), u(up_first + row, sx), job.row);
                idx += limit - first;
                continue;
            }
            if (fp8_active) {
                const int expert = indices[job.row];
                const bool blk = job.gate != nullptr;
                const uint8_t* g_val = nullptr;
                const float* g_scl = nullptr;
                const uint8_t* u_val = nullptr;
                const float* u_scl = nullptr;
                int up_first = 0;
                size_t row_stride = 0;
                if (blk) {
                    g_val = job.gate;
                    u_val = job.up;
                    row_stride = gate_stride;
                } else {
                    const auto& gm = mapped_fp8.gate[expert];
                    const auto& um = packed ? mapped_fp8.gate[expert] : mapped_fp8.up[expert];
                    g_val = gm.values.bytes().data();
                    g_scl = reinterpret_cast<const float*>(gm.block_scales.bytes().data());
                    u_val = um.values.bytes().data();
                    u_scl = reinterpret_cast<const float*>(um.block_scales.bytes().data());
                    up_first = packed ? inter : 0;
                    row_stride = static_cast<size_t>(hidden);
                }
                if (mapped_fp8.gate_up_chunk) {
                    const float gs = (ExpertOps && gate_scale) ? gate_scale[expert] : 1.0f;
                    const float us = (ExpertOps && up_scale) ? up_scale[expert] : 1.0f;
                    const float* in_ptr = x;
                    float* act_ptr = dst;
                    mapped_fp8.gate_up_chunk(g_val, g_scl, u_val, u_scl, &in_ptr, hidden, 1,
                                             static_cast<int>(first), static_cast<int>(limit), up_first,
                                             ExpertOps && geglu, gs, us, &act_ptr, blk);
                    idx += limit - first;
                    continue;
                }
                for (auto row = first; row < limit; ++row) {
                    const size_t gr = static_cast<size_t>(row);
                    const size_t ur = static_cast<size_t>(up_first) + gr;
                    const float g = mapped_fp8.dot(g_val + gr * row_stride, g_scl ? g_scl + gr : nullptr, x, hidden, blk);
                    const float u = mapped_fp8.dot(u_val + ur * row_stride, u_scl ? u_scl + ur : nullptr, x, hidden, blk);
                    dst[row] = activate(g, u, job.row);
                }
                idx += limit - first;
                continue;
            }
            for (auto row = first; row < limit; ++row) {
                const auto* g_row = job.gate + row * gate_stride;
                const auto* u_row = job.up + row * up_stride;
                const float g = gate_q8 ? gate_q8(g_row, qx, hidden) :
                    gate_small ? gate_small(g_row, sx, hidden) : gate_dot(g_row, x, hidden);
                const float u = up_q8 ? up_q8(u_row, qx, hidden) :
                    up_small ? up_small(u_row, sx, hidden) : up_dot(u_row, x, hidden);
                dst[row] = activate(g, u, job.row);
            }
            idx += limit - first;
        }
    };
    auto down_decode = [&](int64_t begin, int64_t end) {
        std::fill(output + begin, output + end, 0.0f);
        // Keep the expert order but stream one matrix at a time through each worker.
        auto project = [&](size_t j, auto dot, const auto* activation) {
            const auto& job = jobs[j];
            const float weight = weights[job.row];
            auto* w = job.down + begin * down_stride;
            for (auto row = begin; row < end; ++row, w += down_stride)
                output[row] += weight * dot(w, activation, inter);
        };
        for (size_t j = 0; j < jobs.size(); ++j) {
            if (mapped) {
                const auto dot = mapped_down(j);
                const float weight = weights[jobs[j].row];
                for (auto row = begin; row < end; ++row) output[row] += weight * dot(row);
            } else if (fp8_active) {
                const auto dot = fp8_down(j);
                const float weight = weights[jobs[j].row];
                for (auto row = begin; row < end; ++row) output[row] += weight * dot(row);
            } else if (down_q8) project(j, down_q8, scratch.activation_q8.data() + j * inter_blocks);
            else if (down_small) project(j, down_small, scratch.activation_q8_small.data() + j * inter_small_blocks);
            else project(j, down_dot, act.data() + j * inter);
        }
    };
    auto down_accumulate = [&](int64_t begin, int64_t end) {
        for (int64_t idx = begin; idx < end; ++idx) {
            const auto token = static_cast<size_t>(idx / hidden);
            const auto row = static_cast<size_t>(idx % hidden);
            float acc = 0.0f;
            for (int j = scratch.offsets[token]; j < scratch.offsets[token + 1]; ++j) {
                const auto& job = jobs[j];
                if (mapped) {
                    acc += weights[job.row] * mapped_down(j)(row);
                    continue;
                }
                if (fp8_active) {
                    acc += weights[job.row] * fp8_down(j)(row);
                    continue;
                }
                const auto* d_row = job.down + row * down_stride;
                const float dot = down_q8 ? down_q8(d_row, scratch.activation_q8.data() + static_cast<size_t>(j) * inter_blocks, inter)
                    : down_small ? down_small(d_row, scratch.activation_q8_small.data() + static_cast<size_t>(j) * inter_small_blocks, inter)
                                          : down_dot(d_row, act.data() + static_cast<size_t>(j) * inter, inter);
                acc += weights[job.row] * dot;
            }
            output[idx] = acc;
        }
    };
    auto quantize_down_rows = [&](int64_t begin, int64_t end) noexcept {
        if (down_q8) {
            for (auto job = begin; job < end; ++job)
                cpu_moe_quantize_q8(act.data() + job * inter, scratch.activation_q8.data() + job * inter_blocks, inter);
        }
        if (quantize_down_small) {
            for (auto job = begin; job < end; ++job)
                quantize_q8_small(act.data() + job * inter,
                    scratch.activation_q8_small.data() + job * inter_small_blocks, inter, match_q8_1);
        }
    };
    auto quantize_down = [&]() noexcept { quantize_down_rows(0, cold); };
    const auto gate_units = static_cast<int64_t>(cold) * inter;
    if (rows == 1 && workers && workers->count() > 1) {
        // One pool wakeup. Each expert becomes available to the down pass as
        // soon as its own gate/up (and activation quantization) is complete.
        constexpr int gate_grain = 64;
        const int down_grain = std::clamp(hidden / workers->count() / 128 * 64, 64, 256);
        const int gate_tiles = (inter - 1) / gate_grain + 1;
        const auto tasks = static_cast<int64_t>(cold) * gate_tiles;
        auto& state = scratch.decode_jobs;
        state.resize(cold);
        for (auto& job : state) job = {gate_tiles, 0, 0, 0};
        auto& dots = scratch.down_dots;
        dots.resize(static_cast<size_t>(cold) * hidden);
        std::atomic<int64_t> gate_cursor{0};
        workers->run_dynamic([&](int64_t, int64_t) {
            for (auto task = gate_cursor.fetch_add(1, std::memory_order_relaxed); task < tasks;
                 task = gate_cursor.fetch_add(1, std::memory_order_relaxed)) {
                const auto job = task / gate_tiles;
                const auto first = task % gate_tiles * gate_grain;
                gate_up(job * inter + first, job * inter + std::min<int64_t>(first + gate_grain, inter));
                if (std::atomic_ref(state[job].pending).fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    quantize_down_rows(job, job + 1);
                    std::atomic_ref ready(state[job].ready);
                    ready.store(1, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (std::atomic_ref(state[job].waiters).load(std::memory_order_acquire) > 0)
                        ready.notify_all();
                }
            }
            for (;;) {
                bool did_work = false;
                int unready = -1;
                for (int j = 0; j < cold; ++j) {
                    std::atomic_ref cursor(state[j].down_cursor);
                    if (cursor.load(std::memory_order_relaxed) >= hidden) continue;
                    if (std::atomic_ref(state[j].ready).load(std::memory_order_acquire) == 0) {
                        if (unready < 0) unready = j;
                        continue;
                    }
                    did_work = true;
                    auto project_rows = [&](auto dot) {
                        auto* dst = dots.data() + static_cast<size_t>(j) * hidden;
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            for (auto row = begin; row < end; ++row) dst[row] = dot(row);
                        }
                    };
                    auto project = [&](auto dot, const auto* x) {
                        const auto* w = jobs[j].down;
                        project_rows([&](auto row) { return dot(w + row * down_stride, x, inter); });
                    };
                    if (block_dn_chunk && jobs[j].down != nullptr) {
                        const CpuQ8Small* x_ptr = scratch.activation_q8_small.data() + static_cast<size_t>(j) * inter_small_blocks;
                        float* dst_ptr = dots.data() + static_cast<size_t>(j) * hidden;
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            float* dst_slice = dst_ptr + begin;
                            block_dn_chunk(jobs[j].down, &x_ptr, inter, 1, static_cast<int>(begin), static_cast<int>(end), &dst_slice);
                        }
                    } else if (mapped && mapped.down_chunk && inter <= 16384) {
                        const int expert = indices[jobs[j].row];
                        const auto& dm = mapped.down[expert];
                        const float d_glob = dm.desc.dtype == DType::NVFP4_SCALED ? dm.global : 1.f;
                        const CpuQ8Small* x_ptr = scratch.activation_q8_small.data() + static_cast<size_t>(j) * inter_small_blocks;
                        float* dst_ptr = dots.data() + static_cast<size_t>(j) * hidden;
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            float* dst_slice = dst_ptr + begin;
                            mapped.down_chunk(dm.values.bytes().data(), dm.block_scales.bytes().data(), d_glob,
                                              &x_ptr, inter, 1, static_cast<int>(begin), static_cast<int>(end), &dst_slice);
                        }
                    } else if (mapped) project_rows(mapped_down(j));
                    else if (fp8_active && mapped_fp8.down_chunk) {
                        const bool blk = jobs[j].down != nullptr;
                        const uint8_t* d_val = nullptr;
                        const float* d_scl = nullptr;
                        if (blk) {
                            d_val = jobs[j].down;
                        } else {
                            const auto& dm = mapped_fp8.down[indices[jobs[j].row]];
                            d_val = dm.values.bytes().data();
                            d_scl = reinterpret_cast<const float*>(dm.block_scales.bytes().data());
                        }
                        const float* x_ptr = act.data() + static_cast<size_t>(j) * inter;
                        float* dst_ptr = dots.data() + static_cast<size_t>(j) * hidden;
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            float* dst_slice = dst_ptr + begin;
                            mapped_fp8.down_chunk(d_val, d_scl, &x_ptr, inter, 1,
                                                  static_cast<int>(begin), static_cast<int>(end), &dst_slice, blk);
                        }
                    } else if (fp8_active) project_rows(fp8_down(j));
                    else if (down_q8) project(down_q8, scratch.activation_q8.data() + static_cast<size_t>(j) * inter_blocks);
                    else if (down_small) project(down_small, scratch.activation_q8_small.data() + static_cast<size_t>(j) * inter_small_blocks);
                    else project(down_dot, act.data() + static_cast<size_t>(j) * inter);
                }
                if (unready < 0) break;
                if (did_work) continue;
                std::atomic_ref ready(state[unready].ready);
                for (int spin = 0; spin < 512 && ready.load(std::memory_order_acquire) == 0; ++spin)
                    cpu_pause();
                if (ready.load(std::memory_order_acquire) == 0) {
                    std::atomic_ref waiters(state[unready].waiters);
                    waiters.fetch_add(1, std::memory_order_acq_rel);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (ready.load(std::memory_order_acquire) == 0)
                        ready.wait(0, std::memory_order_acquire);
                    waiters.fetch_sub(1, std::memory_order_relaxed);
                }
            }
        });
        std::fill_n(output, hidden, 0.f);
        for (int j = 0; j < cold; ++j) {
            const auto* x = dots.data() + static_cast<size_t>(j) * hidden;
            const float weight = weights[jobs[j].row];
            for (int row = 0; row < hidden; ++row) output[row] += weight * x[row];
        }
        return cold;
    }
    // Short resumed prompts can have hundreds of CPU routes. If each worker
    // can own a whole mapped expert tile, keep that tile's weights local through
    // gate/up, activation quantization, and down projection. Keep the striped
    // path for large buffers, and preserve the original router-order reduction.
    const bool pipeline_mapped_tail = workers &&
        ((mapped_batched && mapped.down_chunk) || (fp8_batched && mapped_fp8.down_chunk)) &&
        hidden > 0 && inter > 0 && inter <= 16384 && rows <= kPipelinedMappedMaxRows &&
        cold <= kPipelinedMappedMaxRoutes &&
        static_cast<size_t>(cold) <= kPipelinedMappedDotLimit / sizeof(float) / static_cast<size_t>(hidden) &&
        scratch.tiles.size() > static_cast<size_t>(workers->count());
    if (rows > 1 && batched_gate && batched_down && workers && workers->count() > 1 &&
        (cold <= 64 || pipeline_mapped_tail || !rank_output.empty())) {
        const int num_tiles = static_cast<int>(scratch.tiles.size()) - 1;
        const int nw = workers->count();
        // Schedule heaviest multi-token cold experts first (longest-processing-time-first)
        // to eliminate tail stragglers on both the whole-expert and coarse-split paths.
        std::array<int, kPipelinedMappedMaxRoutes> tile_order;
        for (int ti = 0; ti < num_tiles; ++ti) tile_order[static_cast<size_t>(ti)] = ti;
        std::sort(tile_order.begin(), tile_order.begin() + num_tiles, [&](int a, int b) {
            const int ca = scratch.tiles[a + 1] - scratch.tiles[a];
            const int cb = scratch.tiles[b + 1] - scratch.tiles[b];
            return ca != cb ? ca > cb : a < b;
        });
        auto& dots = scratch.down_dots;
        if (rank_output.empty()) dots.resize(static_cast<size_t>(cold) * hidden);
        // Each job owns a unique router position, even for repeated experts.
        const auto projection = [&](int id) {
            return rank_output.empty() ? dots.data() + static_cast<size_t>(id) * hidden
                                       : rank_output.data() + static_cast<size_t>(jobs[id].row) * hidden;
        };
        if (((mapped_batched && mapped.down_chunk && inter <= 16384) ||
             (fp8_batched && mapped_fp8.down_chunk) || block_nvfp4_batched) && num_tiles >= nw) {
            // Whole-expert lock-free path: each worker owns a full expert
            // (gate_up -> quantize -> down) in L1/L2 cache with zero spin-waits
            // and zero cross-CCD atomic contention on down_cursor.
            std::atomic<int> tile_cursor{0};
            workers->run_dynamic([&](int64_t, int64_t) {
                for (int ord = tile_cursor.fetch_add(1, std::memory_order_relaxed); ord < num_tiles;
                     ord = tile_cursor.fetch_add(1, std::memory_order_relaxed)) {
                    const int tile = tile_order[static_cast<size_t>(ord)];
                    gate_up_tile(static_cast<int64_t>(tile) * inter, static_cast<int64_t>(tile + 1) * inter);
                    const int start = scratch.tiles[tile], end_t = scratch.tiles[tile + 1];
                    const int count = end_t - start;
                    for (int p = start; p < end_t; ++p)
                        quantize_down_rows(scratch.grouped[p], scratch.grouped[p] + 1);
                    const auto* ids = scratch.grouped.data() + start;
                    if (fp8_batched) {
                        const bool blk = jobs[ids[0]].down != nullptr;
                        const uint8_t* d_val = nullptr;
                        const float* d_scl = nullptr;
                        if (blk) {
                            d_val = jobs[ids[0]].down;
                        } else {
                            const int expert = indices[jobs[ids[0]].row];
                            const auto& dm = mapped_fp8.down[expert];
                            d_val = dm.values.bytes().data();
                            d_scl = reinterpret_cast<const float*>(dm.block_scales.bytes().data());
                        }
                        const float* xs[kMaxMappedTile];
                        float* out_ptrs[kMaxMappedTile];
                        for (int m = 0; m < count; ++m) {
                            xs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                            out_ptrs[m] = projection(ids[m]);
                        }
                        mapped_fp8.down_chunk(d_val, d_scl, xs, inter, count, 0, hidden, out_ptrs, blk);
                        continue;
                    }
                    const CpuQ8Small* xs[kMaxMappedTile];
                    float* out_ptrs[kMaxMappedTile];
                    for (int m = 0; m < count; ++m) {
                        xs[m] = scratch.activation_q8_small.data() + static_cast<size_t>(ids[m]) * inter_small_blocks;
                        out_ptrs[m] = projection(ids[m]);
                    }
                    if (block_nvfp4_batched && jobs[ids[0]].down != nullptr) {
                        block_dn_chunk(jobs[ids[0]].down, xs, inter, count, 0, hidden, out_ptrs);
                    } else {
                        const int expert = indices[jobs[ids[0]].row];
                        const auto& dm = mapped.down[expert];
                        const float d_glob = dm.desc.dtype == DType::NVFP4_SCALED ? dm.global : 1.f;
                        mapped.down_chunk(dm.values.bytes().data(), dm.block_scales.bytes().data(), d_glob,
                                          xs, inter, count, 0, hidden, out_ptrs);
                    }
                }
            });
            if (!rank_output.empty()) return cold;
            for (int token = 0; token < rows; ++token) {
                auto* dst = output + static_cast<size_t>(token) * hidden;
                std::fill_n(dst, hidden, 0.f);
                for (int j = scratch.offsets[token]; j < scratch.offsets[token + 1]; ++j) {
                    const float weight = weights[jobs[j].row];
                    const auto* x = dots.data() + static_cast<size_t>(j) * hidden;
                    for (int row = 0; row < hidden; ++row) dst[row] += weight * x[row];
                }
            }
            return cold;
        }
        // Choose coarse per-expert splits (~2x workers total chunks) to minimize
        // cross-CCD atomic contention and redundant activation repacking while
        // keeping all cores saturated when num_tiles < workers.
        const int target_splits = std::clamp((nw * 2 + std::max(1, num_tiles) - 1) / std::max(1, num_tiles), 2, 8);
        const int gate_grain = std::clamp(((inter + target_splits - 1) / target_splits + 63) / 64 * 64, 64, inter);
        const int down_grain = std::clamp(((hidden + target_splits - 1) / target_splits + 127) / 128 * 128, 128, hidden);
        const int gate_tiles = (inter - 1) / gate_grain + 1;
        const auto tasks = static_cast<int64_t>(num_tiles) * gate_tiles;
        auto& state = scratch.decode_jobs;
        state.resize(static_cast<size_t>(num_tiles));
        for (auto& s : state) s = {gate_tiles, 0, 0, 0};
        std::atomic<int64_t> gate_cursor{0};
        workers->run_dynamic([&](int64_t, int64_t) {
            for (auto task = gate_cursor.fetch_add(1, std::memory_order_relaxed); task < tasks;
                 task = gate_cursor.fetch_add(1, std::memory_order_relaxed)) {
                const auto tile = tile_order[static_cast<size_t>(task / gate_tiles)];
                const auto first = (task % gate_tiles) * gate_grain;
                gate_up_tile(static_cast<int64_t>(tile) * inter + first,
                             static_cast<int64_t>(tile) * inter + std::min<int64_t>(first + gate_grain, inter));
                if (std::atomic_ref(state[tile].pending).fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    const int start = scratch.tiles[tile], end_t = scratch.tiles[tile + 1];
                    for (int p = start; p < end_t; ++p)
                        quantize_down_rows(scratch.grouped[p], scratch.grouped[p] + 1);
                    std::atomic_ref ready(state[tile].ready);
                    ready.store(1, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (std::atomic_ref(state[tile].waiters).load(std::memory_order_acquire) > 0)
                        ready.notify_all();
                }
            }
            for (;;) {
                bool did_work = false;
                int unready = -1;
                for (int ord = 0; ord < num_tiles; ++ord) {
                    const int tile = tile_order[static_cast<size_t>(ord)];
                    std::atomic_ref cursor(state[tile].down_cursor);
                    if (cursor.load(std::memory_order_relaxed) >= hidden) continue;
                    if (std::atomic_ref(state[tile].ready).load(std::memory_order_acquire) == 0) {
                        if (unready < 0) unready = tile;
                        continue;
                    }
                    did_work = true;
                    const int start = scratch.tiles[tile], count = scratch.tiles[tile + 1] - start;
                    const auto* ids = scratch.grouped.data() + start;
                    if (block_nvfp4_batched && jobs[ids[0]].down != nullptr) {
                        const CpuQ8Small* xs[kMaxMappedTile];
                        float* out_ptrs[kMaxMappedTile];
                        for (int m = 0; m < count; ++m) {
                            xs[m] = scratch.activation_q8_small.data() + static_cast<size_t>(ids[m]) * inter_small_blocks;
                            out_ptrs[m] = projection(ids[m]);
                        }
                        const auto* d_blk = jobs[ids[0]].down;
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            float* slice_ptrs[kMaxMappedTile];
                            for (int m = 0; m < count; ++m) slice_ptrs[m] = out_ptrs[m] + begin;
                            block_dn_chunk(d_blk, xs, inter, count,
                                           static_cast<int>(begin), static_cast<int>(end), slice_ptrs);
                        }
                    } else if (mapped_batched) {
                        const int expert = indices[jobs[ids[0]].row];
                        const auto& dm = mapped.down[expert];
                        const auto* d_val = dm.values.bytes().data();
                        const auto* d_scl = dm.block_scales.bytes().data();
                        const float d_glob = dm.desc.dtype == DType::NVFP4_SCALED ? dm.global : 1.f;
                        const size_t val_stride = static_cast<size_t>(inter / 2);
                        const size_t scl_stride = static_cast<size_t>(inter / 16);
                        const CpuQ8Small* xs[kMaxMappedTile];
                        float* out_ptrs[kMaxMappedTile];
                        for (int m = 0; m < count; ++m) {
                            xs[m] = scratch.activation_q8_small.data() + static_cast<size_t>(ids[m]) * inter_small_blocks;
                            out_ptrs[m] = projection(ids[m]);
                        }
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            if (mapped.down_chunk && inter <= 16384) {
                                float* slice_ptrs[kMaxMappedTile];
                                for (int m = 0; m < count; ++m) slice_ptrs[m] = out_ptrs[m] + begin;
                                mapped.down_chunk(d_val, d_scl, d_glob, xs, inter, count,
                                                  static_cast<int>(begin), static_cast<int>(end), slice_ptrs);
                            } else {
                                for (auto row = begin; row < end; ++row) {
                                    float dst[kMaxMappedTile];
                                    const size_t r = static_cast<size_t>(row);
                                    if (count == 1)
                                        dst[0] = mapped.dot(d_val + r * val_stride, d_scl + r * scl_stride, d_glob, xs[0], inter);
                                    else
                                        mapped.rows(d_val + r * val_stride, d_scl + r * scl_stride, d_glob, xs, inter, count, dst);
                                    for (int m = 0; m < count; ++m)
                                        out_ptrs[m][r] = dst[m];
                                }
                            }
                        }
                    } else if (fp8_batched) {
                        const bool blk = jobs[ids[0]].down != nullptr;
                        const uint8_t* d_val = nullptr;
                        const float* d_scl = nullptr;
                        size_t row_stride = 0;
                        if (blk) {
                            d_val = jobs[ids[0]].down;
                            row_stride = down_stride;
                        } else {
                            const int expert = indices[jobs[ids[0]].row];
                            const auto& dm = mapped_fp8.down[expert];
                            d_val = dm.values.bytes().data();
                            d_scl = reinterpret_cast<const float*>(dm.block_scales.bytes().data());
                            row_stride = static_cast<size_t>(inter);
                        }
                        const float* xs[kMaxMappedTile];
                        float* out_ptrs[kMaxMappedTile];
                        for (int m = 0; m < count; ++m) {
                            xs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                            out_ptrs[m] = projection(ids[m]);
                        }
                        while (cursor.load(std::memory_order_relaxed) < hidden) {
                            const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                            const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                            if (begin >= end) break;
                            if (mapped_fp8.down_chunk) {
                                float* slice_ptrs[kMaxMappedTile];
                                for (int m = 0; m < count; ++m) slice_ptrs[m] = out_ptrs[m] + begin;
                                mapped_fp8.down_chunk(d_val, d_scl, xs, inter, count,
                                                      static_cast<int>(begin), static_cast<int>(end), slice_ptrs, blk);
                            } else {
                                for (auto row = begin; row < end; ++row) {
                                    float dst[kMaxMappedTile];
                                    const size_t r = static_cast<size_t>(row);
                                    if (count == 1)
                                        dst[0] = mapped_fp8.dot(d_val + r * row_stride, d_scl ? d_scl + r : nullptr, xs[0], inter, blk);
                                    else
                                        mapped_fp8.rows(d_val + r * row_stride, d_scl ? d_scl + r : nullptr, xs, inter, count, dst, blk);
                                    for (int m = 0; m < count; ++m)
                                        out_ptrs[m][r] = dst[m];
                                }
                            }
                        }
                    } else {
                        const auto project = [&](const auto* data, int blocks, auto dot_fn, auto batch_fn) {
                            decltype(data) xs[tile_rows];
                            for (int m = 0; m < count; ++m) xs[m] = data + static_cast<size_t>(ids[m]) * blocks;
                            const auto* base_w = jobs[ids[0]].down;
                            while (cursor.load(std::memory_order_relaxed) < hidden) {
                                const auto begin = cursor.fetch_add(down_grain, std::memory_order_relaxed);
                                const auto end = std::min<int64_t>(int64_t{begin} + down_grain, hidden);
                                if (begin >= end) break;
                                for (auto row = begin; row < end; ++row) {
                                    float dst[tile_rows];
                                    const auto* w = base_w + static_cast<size_t>(row) * down_stride;
                                    if (count == 1) dst[0] = dot_fn(w, xs[0], inter);
                                    else batch_fn(w, xs, inter, count, dst);
                                    for (int m = 0; m < count; ++m)
                                        dots[static_cast<size_t>(ids[m]) * hidden + static_cast<size_t>(row)] = dst[m];
                                }
                            }
                        };
                        if (down_codec) project(act.data(), inter, down_dot, down_codec);
                        else if (down_rows_q8) project(scratch.activation_q8.data(), inter_blocks, down_q8, down_rows_q8);
                        else project(scratch.activation_q8_small.data(), inter_small_blocks, down_small, down_rows_small);
                    }
                }
                if (unready < 0) break;
                if (did_work) continue;
                std::atomic_ref ready(state[unready].ready);
                for (int spin = 0; spin < 512 && ready.load(std::memory_order_acquire) == 0; ++spin)
                    cpu_pause();
                if (ready.load(std::memory_order_acquire) == 0) {
                    std::atomic_ref waiters(state[unready].waiters);
                    waiters.fetch_add(1, std::memory_order_acq_rel);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (ready.load(std::memory_order_acquire) == 0)
                        ready.wait(0, std::memory_order_acquire);
                    waiters.fetch_sub(1, std::memory_order_relaxed);
                }
            }
        });
        if (!rank_output.empty()) return cold;
        for (int token = 0; token < rows; ++token) {
            auto* dst = output + static_cast<size_t>(token) * hidden;
            std::fill_n(dst, hidden, 0.f);
            for (int j = scratch.offsets[token]; j < scratch.offsets[token + 1]; ++j) {
                const float weight = weights[jobs[j].row];
                const auto* x = dots.data() + static_cast<size_t>(j) * hidden;
                for (int row = 0; row < hidden; ++row) dst[row] += weight * x[row];
            }
        }
        return cold;
    }
    const int64_t down_rows = static_cast<int64_t>(rows) * hidden;
    if (batched_gate) {
        const auto units = static_cast<int64_t>(scratch.tiles.size() - 1) * inter;
        if (workers) workers->run(units, gate_up_tile);
        else gate_up_tile(0, units);
    } else {
        if (workers) workers->run(gate_units, gate_up);
        else gate_up(0, gate_units);
    }
    if ((down_q8 || quantize_down_small) && workers && cold >= 2LL * workers->count() &&
        int64_t{cold} * inter >= 2048LL * workers->count())
        workers->run(cold, quantize_down_rows);
    else quantize_down();
    if (batched_down) {
        // Walk several consecutive weight rows before jumping to the next expert tile.
        // Keep the per-worker route scratch small even for long prefill batches.
        constexpr int output_grain = 16;
        const int stripes = (hidden - 1) / output_grain + 1;
        const int lanes = std::min(stripes, workers ? workers->count() : 1);
        const int width = std::clamp((64 * 1024 / static_cast<int>(sizeof(float))) / cold, 1, 8);
        const auto dot_stride = detail::checked_align_up(static_cast<size_t>(cold) * width, size_t{16});
        scratch.down_dots.resize(static_cast<size_t>(lanes) * dot_stride);
        auto down_tile = [&](int64_t begin, int64_t end) {
            for (auto lane = begin; lane < end; ++lane) {
                auto* dots = scratch.down_dots.data() + lane * dot_stride;
                const auto row_begin = lane * stripes / lanes * output_grain;
                const auto row_end = std::min<int64_t>(hidden, (lane + 1) * stripes / lanes * output_grain);
                for (auto row = row_begin; row < row_end; row += width) {
                    const auto channels = std::min<int64_t>(width, row_end - row);
                    for (size_t tile = 1; tile < scratch.tiles.size(); ++tile) {
                        const int start = scratch.tiles[tile - 1], count = scratch.tiles[tile] - start;
                        const auto* ids = scratch.grouped.data() + start;
                        if (block_nvfp4_batched && jobs[ids[0]].down != nullptr) {
                            const CpuQ8Small* xs[kMaxMappedTile];
                            float* out_ptrs[kMaxMappedTile];
                            for (int m = 0; m < count; ++m) {
                                xs[m] = scratch.activation_q8_small.data() + static_cast<size_t>(ids[m]) * inter_small_blocks;
                                out_ptrs[m] = dots + static_cast<size_t>(ids[m]) * width;
                            }
                            block_dn_chunk(jobs[ids[0]].down, xs, inter, count,
                                           static_cast<int>(row), static_cast<int>(row + channels), out_ptrs);
                            continue;
                        }
                        if (mapped_batched) {
                            const int expert = indices[jobs[ids[0]].row];
                            const auto& dm = mapped.down[expert];
                            const auto* d_val = dm.values.bytes().data();
                            const auto* d_scl = dm.block_scales.bytes().data();
                            const float d_glob = dm.desc.dtype == DType::NVFP4_SCALED ? dm.global : 1.f;
                            const size_t val_stride = static_cast<size_t>(inter / 2);
                            const size_t scl_stride = static_cast<size_t>(inter / 16);
                            const CpuQ8Small* xs[kMaxMappedTile];
                            for (int m = 0; m < count; ++m)
                                xs[m] = scratch.activation_q8_small.data() + static_cast<size_t>(ids[m]) * inter_small_blocks;
                            if (mapped.down_chunk && inter <= 16384 && channels <= 8) {
                                float* out_ptrs[kMaxMappedTile];
                                for (int m = 0; m < count; ++m)
                                    out_ptrs[m] = dots + static_cast<size_t>(ids[m]) * width;
                                mapped.down_chunk(d_val, d_scl, d_glob, xs, inter, count,
                                                  static_cast<int>(row), static_cast<int>(row + channels), out_ptrs);
                            } else {
                                for (int c = 0; c < channels; ++c) {
                                    float dst[kMaxMappedTile];
                                    const size_t r = static_cast<size_t>(row + c);
                                    if (count == 1)
                                        dst[0] = mapped.dot(d_val + r * val_stride, d_scl + r * scl_stride, d_glob, xs[0], inter);
                                    else
                                        mapped.rows(d_val + r * val_stride, d_scl + r * scl_stride, d_glob, xs, inter, count, dst);
                                    for (int m = 0; m < count; ++m)
                                        dots[static_cast<size_t>(ids[m]) * width + c] = dst[m];
                                }
                            }
                            continue;
                        }
                        if (fp8_batched) {
                            const bool blk = jobs[ids[0]].down != nullptr;
                            const uint8_t* d_val = nullptr;
                            const float* d_scl = nullptr;
                            size_t row_stride = 0;
                            if (blk) {
                                d_val = jobs[ids[0]].down;
                                row_stride = down_stride;
                            } else {
                                const int expert = indices[jobs[ids[0]].row];
                                const auto& dm = mapped_fp8.down[expert];
                                d_val = dm.values.bytes().data();
                                d_scl = reinterpret_cast<const float*>(dm.block_scales.bytes().data());
                                row_stride = static_cast<size_t>(inter);
                            }
                            const float* xs[kMaxMappedTile];
                            for (int m = 0; m < count; ++m)
                                xs[m] = act.data() + static_cast<size_t>(ids[m]) * inter;
                            if (mapped_fp8.down_chunk && channels <= 8) {
                                float* out_ptrs[kMaxMappedTile];
                                for (int m = 0; m < count; ++m)
                                    out_ptrs[m] = dots + static_cast<size_t>(ids[m]) * width;
                                mapped_fp8.down_chunk(d_val, d_scl, xs, inter, count,
                                                      static_cast<int>(row), static_cast<int>(row + channels), out_ptrs, blk);
                            } else {
                                for (int c = 0; c < channels; ++c) {
                                    float dst[kMaxMappedTile];
                                    const size_t r = static_cast<size_t>(row + c);
                                    if (count == 1)
                                        dst[0] = mapped_fp8.dot(d_val + r * row_stride, d_scl ? d_scl + r : nullptr, xs[0], inter, blk);
                                    else
                                        mapped_fp8.rows(d_val + r * row_stride, d_scl ? d_scl + r : nullptr, xs, inter, count, dst, blk);
                                    for (int m = 0; m < count; ++m)
                                        dots[static_cast<size_t>(ids[m]) * width + c] = dst[m];
                                }
                            }
                            continue;
                        }
                        const auto* w = jobs[ids[0]].down + row * down_stride;
                        const auto project = [&](const auto* data, int blocks, auto dot, auto batch) {
                            decltype(data) xs[tile_rows];
                            for (int m = 0; m < count; ++m) xs[m] = data + static_cast<size_t>(ids[m]) * blocks;
                            for (int c = 0; c < channels; ++c) {
                                float dst[tile_rows];
                                if (count == 1) dst[0] = dot(w + c * down_stride, xs[0], inter);
                                else batch(w + c * down_stride, xs, inter, count, dst);
                                for (int m = 0; m < count; ++m)
                                    dots[static_cast<size_t>(ids[m]) * width + c] = dst[m];
                            }
                        };
                        if (down_codec) project(act.data(), inter, down_dot, down_codec);
                        else if (down_rows_q8) project(scratch.activation_q8.data(), inter_blocks, down_q8, down_rows_q8);
                        else project(scratch.activation_q8_small.data(), inter_small_blocks, down_small, down_rows_small);
                    }
                    // Reduce in router order, not in expert-tile order.
                    for (int token = 0; token < rows; ++token) {
                        auto* dst = output + static_cast<size_t>(token) * hidden + row;
                        std::fill_n(dst, channels, 0.f);
                        for (int j = scratch.offsets[token]; j < scratch.offsets[token + 1]; ++j) {
                            const float weight = weights[jobs[j].row];
                            const auto* x = dots + static_cast<size_t>(j) * width;
                            for (int c = 0; c < channels; ++c) dst[c] += weight * x[c];
                        }
                    }
                }
            }
        };
        if (workers) workers->run(lanes, down_tile);
        else down_tile(0, lanes);
    } else if (rows == 1) {
        if (workers) workers->run(down_rows, down_decode);
        else down_decode(0, down_rows);
    } else if (workers) workers->run(down_rows, down_accumulate);
    else down_accumulate(0, down_rows);
    return cold;
}

int cpu_moe_accumulate_layer(CpuWorkers* workers, CpuMoeWorkspace& scratch,
    const HostTensor& gate, const HostTensor& up, const HostTensor& down,
    const int32_t* indices, const float* weights, int first_cold, int host_first, int rows, int top_k,
    const float* input, float* output, CpuMoeMode mode, bool geglu, const float* gate_scale, const float* up_scale,
    const int32_t* expert_to_slot, const CpuMoePreparedWeights* prepared, CpuMoeTraffic* traffic,
    std::span<const int32_t> offloaded_slots, const CpuMoeL2Slabs* l2_slabs,
    const CpuMoeMappedNvfp4& mapped, std::span<float> rank_output,
    const CpuMoeMappedFp8& mapped_fp8) {
    auto run = [&]<bool MappedSlots>() {
        if (geglu || gate_scale || up_scale)
            return accumulate_layer<true, MappedSlots>(workers, scratch, gate, up, down, indices, weights, first_cold,
                host_first, rows, top_k, input, output, mode, geglu, gate_scale, up_scale, expert_to_slot, prepared,
                traffic, offloaded_slots, l2_slabs, mapped, rank_output, mapped_fp8);
        return accumulate_layer<false, MappedSlots>(workers, scratch, gate, up, down, indices, weights, first_cold,
            host_first, rows, top_k, input, output, mode, false, nullptr, nullptr, expert_to_slot, prepared,
            traffic, offloaded_slots, l2_slabs, mapped, rank_output, mapped_fp8);
    };
    return expert_to_slot ? run.template operator()<true>() : run.template operator()<false>();
}

void cpu_moe_accumulate(const HostTensor& gate, const HostTensor& up, const HostTensor& down,
                        int expert, const float* input, float weight, float* output, CpuMoeMode mode) {
    if (expert < 0 || expert >= down.desc.shape[0]) return;
    thread_local CpuMoeWorkspace workspace;
    thread_local std::vector<float> contribution;
    const int hidden = static_cast<int>(down.desc.shape[1]);
    contribution.resize(hidden);
    CpuWorkers* workers = nullptr;
    if (mode != CpuMoeMode::Scalar) {
        thread_local CpuWorkers pool;
        workers = &pool;
    }
    if (!cpu_moe_accumulate_layer(workers, workspace, gate, up, down, &expert, &weight, 0, 0, 1, 1,
                                  input, contribution.data(), mode)) return;
    for (int i = 0; i < hidden; ++i) output[i] += contribution[i];
}

}  // namespace fusionrt
