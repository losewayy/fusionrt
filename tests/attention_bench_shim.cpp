#include "fusionrt/ops.h"

#ifdef _WIN32
#define FUSIONRT_BENCH_EXPORT __declspec(dllexport)
#else
#define FUSIONRT_BENCH_EXPORT __attribute__((visibility("default")))
#endif

// Keep production fusionrt_ops static; this DLL only exposes it to ctypes.
extern "C" FUSIONRT_BENCH_EXPORT
int bench_workspace(const fusionrt_ops_attention_desc_v1* desc, size_t* bytes) {
    return fusionrt_ops_attention_workspace_bytes_v1(desc, bytes);
}

extern "C" FUSIONRT_BENCH_EXPORT
int bench_attention(const fusionrt_ops_attention_desc_v1* desc, const void* q, const void* k,
                    const void* v, void* out, void* workspace, size_t bytes, void* stream) {
    return fusionrt_ops_attention_noncausal_v1(desc, q, k, v, out, workspace, bytes, stream);
}
