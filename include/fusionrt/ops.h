#ifndef FUSIONRT_OPS_H
#define FUSIONRT_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FUSIONRT_OPS_OK 0
#define FUSIONRT_OPS_INVALID_ARGUMENT 1
#define FUSIONRT_OPS_UNSUPPORTED 2
#define FUSIONRT_OPS_CUDA_ERROR 3

#define FUSIONRT_OPS_F16 0u
#define FUSIONRT_OPS_BF16 1u
#define FUSIONRT_OPS_ATTENTION_NATIVE 0u
#define FUSIONRT_OPS_ATTENTION_INT8_QK 1u

/* Capability bits indicate availability, NOT a performance recommendation. */
#define FUSIONRT_OPS_ATTENTION_CAP_NATIVE (1u << FUSIONRT_OPS_ATTENTION_NATIVE)
#define FUSIONRT_OPS_ATTENTION_CAP_INT8_QK (1u << FUSIONRT_OPS_ATTENTION_INT8_QK)

/* All strides count 16-bit elements, in logical [B,H,L,D] order, with D
 * implicitly contiguous. BHLD, a BLHD transpose/view, and row padding are
 * supported independently for each tensor. Inputs may use zero strides.
 * In the output, each axis stride must cover the full span of the axes with
 * smaller strides (ignoring size-one axes). Active strides must be multiples of 8. */
typedef struct fusionrt_ops_attention_strides_v1 {
    int64_t batch;
    int64_t head;
    int64_t row;
} fusionrt_ops_attention_strides_v1;

typedef struct fusionrt_ops_attention_desc_v1 {
    uint32_t batch, heads, query_len, kv_len;  /* All positive. Same B,H for Q/K/V. */
    uint32_t head_dim;                        /* 64 or 128 */
    uint32_t dtype;                           /* FUSIONRT_OPS_F16 or FUSIONRT_OPS_BF16 */
    uint32_t precision;                       /* FUSIONRT_OPS_ATTENTION_* (not capability bits) */
    float scale;                              /* 0 = 1/sqrt(D); otherwise finite and positive */
    fusionrt_ops_attention_strides_v1 q, k, v, out;
} fusionrt_ops_attention_desc_v1;

/* Returns the number of ABI layout entries. Writes them only when capacity is
 * sufficient: sizes of desc/strides/size_t, descriptor fields' byte offsets,
 * stride fields' byte offsets, dtype/precision values, then status codes. */
size_t fusionrt_ops_attention_layout_v1(uint32_t* entries, size_t capacity);

/* Pass a CUDA device ordinal (or -1 for the current device). A CPU-only build
 * or pre-sm_80 device returns OK with zero capabilities. The CUDA build must
 * also contain an image compatible with the target device. */
int fusionrt_ops_attention_capabilities_v1(int device, uint32_t* capabilities);

/* Host-only query. Native precision needs no workspace. INT8_QK quantizes Q and
 * K with a symmetric scale per row; V and output keep the original dtype. */
int fusionrt_ops_attention_workspace_bytes_v1(const fusionrt_ops_attention_desc_v1* desc, size_t* bytes);

/* Asynchronously enqueue softmax(scale * Q @ K^T) @ V, with no mask or dropout.
 * Q/K/V and out are 16-byte aligned CUDA pointers; workspace (if needed) has
 * the same alignment. Output and workspace must not alias any other buffer.
 * Use the current CUDA device and the supplied cudaStream_t (opaque void*, NULL
 * for the default stream). No internal allocation or synchronization. Keep all
 * device buffers alive until stream completion. Inputs must be finite and the
 * unnormalized GEMM accumulators and logit differences representable in FP32.
 * desc is host memory and is not retained.
 * CUDA_ERROR reports a runtime/launch error, not completion of asynchronous work. */
int fusionrt_ops_attention_noncausal_v1(const fusionrt_ops_attention_desc_v1* desc,
                                      const void* q, const void* k, const void* v, void* out,
                                      void* workspace, size_t workspace_bytes, void* stream);

/* The v2 entry points reuse the v1 descriptor and layout probe. Only v2
 * accepts INT8_QK_FP8_PV: Q/K use rowwise INT8 and PV uses E4M3 with FP32
 * accumulation. The external dtype, stream and buffer contracts are unchanged. */
#define FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV 2u
#define FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV (1u << FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV)
size_t fusionrt_ops_attention_layout_v2(uint32_t* entries, size_t capacity);

int fusionrt_ops_attention_capabilities_v2(int device, uint32_t* capabilities);
int fusionrt_ops_attention_workspace_bytes_v2(const fusionrt_ops_attention_desc_v1* desc, size_t* bytes);
int fusionrt_ops_attention_noncausal_v2(const fusionrt_ops_attention_desc_v1* desc,
                                      const void* q, const void* k, const void* v, void* out,
                                      void* workspace, size_t workspace_bytes, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif
#endif
