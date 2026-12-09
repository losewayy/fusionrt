#pragma once

#ifdef FUSIONRT_HAS_NVRTC
#include "../cuda/jit/megakernel_jit.h"
#include "fusionrt/cuda_backend.h"

#include <memory>
#include <vector>

namespace fusionrt {

class CudaModelWeights;
class CudaSessionManager;

class CudaMegakernel {
public:
    enum class DecodeResult { rejected, eager, graph };
    static std::unique_ptr<CudaMegakernel> prepare(CudaContext&, const CudaModelWeights&, const CudaSessionManager&);
    bool bind(CudaContext&, const CudaSessionManager&);
    void invalidate();
    void release_workspace();
    cuda_jit::MegakernelStep step(float* hidden, float* logits, int* token, int* pos, int* length,
                                int* invalid = nullptr, int history_capacity = 0, bool greedy = false) const;
    bool launch(CudaContext&, const cuda_jit::MegakernelStep&);
    DecodeResult decode(CudaContext&, const CudaSessionManager&, const cuda_jit::MegakernelStep&,
                        int pos, int kv_end, bool graph);

private:
    friend struct CudaReviewTestAccess;
    bool allocate_workspace(CudaContext&, const CudaSessionManager&);
    cuda_jit::Megakernel kernel_;
    cuda_jit::MegakernelWorkspace workspace_{};
    CudaArena arena_;
    std::vector<cuda_jit::MegakernelLayer> layers_;
    cuda_jit::MegakernelLayer* device_layers_ = nullptr;
    cuda_jit::MegakernelStep fixed_{};
    DType kv_{};
    int context_ = 0;
    float rope_theta_ = 0.f;
    bool bound_ = false;
    bool disabled_ = false;
    bool graph_unsupported_ = false;
    int graph_mode_ = -1;
    CudaGraphExec graph_;
};

} // namespace fusionrt
#endif
