#include "cuda_session.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_weights.h"

#include <algorithm>
#include <iostream>

namespace fusionrt {

int CudaSessionManager::qsa_cells(int tokens) const {
    const int block = weights_.config().qwen4exp.qsa_block_tokens;
    return block > 0 && tokens > 0 ? 1 + (tokens - 1) / block : 0;
}

// Both prefill and checkpoint hydration compete with KV and the same expert
// banks. Price the whole pending index once, even if some planes already grew.
void CudaSessionManager::ensure_qsa_backing(CudaSession& slot, int cells,
                                           const std::function<void(size_t, bool)>& reclaim) {
    if (!cells) return;
    bool checked = false;
    for (const auto& qs : slot.qwen4exp.qsa) {
        const auto& bank = qs.pooled_k_vmm;
        if (!bank || !bank->initialized() || cells <= bank->backed_cells()) continue;
        if (reclaim && !checked) {
            reclaim(cuda_kv_pool_.reserved_bytes(), false);
            checked = true;
        }
        if (!bank->ensure_cells(cells)) {
            if (reclaim) reclaim(cuda_kv_pool_.reserved_bytes(), true);
            if (!bank->ensure_cells(cells))
                throw std::runtime_error("Failed to grow QSA pooled_k VMM backing");
        }
    }
}

// A speculative truncate is temporary. Only call this at a durable boundary:
// the next request's extent is known or the slot has stopped using its tail.
// With no pending context the caller has already drained the stream. The
// virtual addresses and the prefix mappings remain stable for graph replay.
size_t CudaSessionManager::trim_qsa_backing(CudaSession& slot, int keep_tokens, CudaContext* pending) {
    const int cells = qsa_cells(keep_tokens);
    size_t freed = 0;
    for (const auto& qs : slot.qwen4exp.qsa) {
        const auto& bank = qs.pooled_k_vmm;
        if (!bank || !bank->initialized() || cells >= bank->backed_cells()) continue;
        const auto before = bank->backed_bytes();
        const auto target = bank->backing_for_cells(cells);
        if (target >= before) continue;
        if (pending) {
            pending->synchronize();
            pending = nullptr;
        }
        (void)bank->shrink_to_cells(cells);
        freed += before - bank->backed_bytes();
        if (bank->backed_bytes() != target)
            std::clog << "QSA backing retained: " << bank->status() << '\n';
    }
    if (freed) {
        if (slot.qwen4exp.committed_tokens > keep_tokens) slot.qwen4exp.committed_tokens = 0;
        std::clog << "QSA backing returned: keep_tokens=" << keep_tokens << " freed_bytes=" << freed << '\n';
    }
    return freed;
}

void CudaSessionManager::trim_sleeping_qsa(CudaSession& slot) {
    if (slot.qwen4exp.qsa.empty() || slot.leased_pages) return;
    // Do not discard the only copy of an appendable state. Require pooled keys
    // to be backed off-GPU (host or NVMe) in addition to the mutable tail.
    const int tokens = static_cast<int>(slot.cached_tokens.size());
    const bool restorable = tokens && std::ranges::any_of(slot.checkpoints, [&](const GdnCheckpoint& entry) {
        return entry.tokens == tokens &&
            checkpoint_complete(slot, entry, weights_.has_native_mtp() && slot.mtp_kv_valid_len >= tokens,
                                /*from_archive=*/true);
    });
    trim_qsa_backing(slot, restorable ? 0 : std::max(tokens, slot.qwen4exp.committed_tokens));
}

}  // namespace fusionrt
#endif
