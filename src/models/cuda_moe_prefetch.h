#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace fusionrt {

class CudaContext;
class CudaModelWeights;
struct CudaMoePool;

enum class MoePrefetchMode { Off, Auto, Reserve, Enabled };
MoePrefetchMode moe_prefetch_mode();
bool moe_prefetch_allowed(const CudaContext&, MoePrefetchMode, bool readonly_source);

// Owns the copy stream, CPU predictor and the lifetime of temporary L1 slots.
class CudaMoePrefetch {
public:
    static std::shared_ptr<CudaMoePrefetch> prepare(CudaContext&, size_t layer_count, size_t staging_bytes);
    void attach(CudaModelWeights&);
    ~CudaMoePrefetch();

    void begin(CudaMoePool&);
    void finish(CudaMoePool&);
    void drain_l2_source(const CudaMoePool&);
    void begin_sample(cudaStream_t);
    void record_sample(int layer, const int32_t* ids, int rows, int top_k, cudaStream_t);
    void end_sample(cudaStream_t);
    std::string fprof_section() const;

private:
    struct State;
    explicit CudaMoePrefetch(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};

class CudaMoePrefillSample {
public:
    CudaMoePrefillSample(CudaMoePrefetch* prefetch, cudaStream_t stream)
        : prefetch_(prefetch), stream_(stream) {
        if (prefetch_) prefetch_->begin_sample(stream_);
    }
    ~CudaMoePrefillSample() { if (prefetch_) prefetch_->end_sample(stream_); }
    CudaMoePrefillSample(const CudaMoePrefillSample&) = delete;
    CudaMoePrefillSample& operator=(const CudaMoePrefillSample&) = delete;

private:
    CudaMoePrefetch* prefetch_;
    cudaStream_t stream_;
};

}  // namespace fusionrt
