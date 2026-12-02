#include "fusionrt/ops.h"
#include "../cuda/sequence/attention_noncausal.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

using fusionrt::cuda_ops::AttentionWorkspace;

bool valid_strides(fusionrt_ops_attention_strides_v1 s, uint32_t b, uint32_t h,
                   uint32_t l, uint32_t d, bool output = false) {
    // Bound all device address calculations, including the last row's D elements.
    constexpr auto limit = static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()) / 2;
    struct Axis { int64_t stride; uint32_t extent; };
    Axis axes[] = {{s.batch, b}, {s.head, h}, {s.row, l}};
    if (output) std::sort(axes, axes + 3, [](Axis a, Axis b) { return a.stride < b.stride; });
    uint64_t span = d;
    for (const auto [stride, extent] : axes) {
        if (stride < 0) return false;
        if (extent == 1) continue;
        const auto step = static_cast<uint64_t>(stride);
        if (step % 8 || (output && step < span) || step > (limit - span) / (extent - 1)) return false;
        span += step * (extent - 1);
    }
    return true;
}

int validate(const fusionrt_ops_attention_desc_v1* d, AttentionWorkspace& layout, size_t& bytes, bool v2 = false) {
    if (!d || !d->batch || !d->heads || !d->query_len || !d->kv_len ||
        !std::isfinite(d->scale) || d->scale < 0.0f) return FUSIONRT_OPS_INVALID_ARGUMENT;
    const bool fp8_pv = v2 && d->precision == FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV;
    if ((d->head_dim != 64 && d->head_dim != 128) ||
        (d->dtype != FUSIONRT_OPS_F16 && d->dtype != FUSIONRT_OPS_BF16) ||
        (d->precision != FUSIONRT_OPS_ATTENTION_NATIVE && d->precision != FUSIONRT_OPS_ATTENTION_INT8_QK && !fp8_pv))
        return FUSIONRT_OPS_UNSUPPORTED;
    const uint32_t b = d->batch, h = d->heads, m = d->query_len, n = d->kv_len, dim = d->head_dim;
    if (!valid_strides(d->q, b, h, m, dim) || !valid_strides(d->k, b, h, n, dim) ||
        !valid_strides(d->v, b, h, n, dim) || !valid_strides(d->out, b, h, m, dim, true))
        return FUSIONRT_OPS_INVALID_ARGUMENT;
    bytes = 0;
    if (d->precision != FUSIONRT_OPS_ATTENTION_NATIVE) {
        const uint64_t bh = uint64_t{b} * h, rows_per_head = uint64_t{m} + n;
        constexpr auto limit = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());
        if (bh > limit / (dim + sizeof(float)) / rows_per_head)
            return FUSIONRT_OPS_INVALID_ARGUMENT;
        layout = {bh * m, bh * rows_per_head, static_cast<size_t>(bh * rows_per_head * dim)};
        bytes = layout.scale_offset + static_cast<size_t>(layout.total_rows) * sizeof(float);
        if (fp8_pv) {
            layout.value_stride = (uint64_t{n} + 31u) & ~uint64_t{31};
            if (bytes > limit - 15) return FUSIONRT_OPS_INVALID_ARGUMENT;
            layout.value_offset = (bytes + 15) & ~size_t{15};
            if (bh > (limit - layout.value_offset) / layout.value_stride / dim)
                return FUSIONRT_OPS_INVALID_ARGUMENT;
            layout.value_scale_offset = layout.value_offset + static_cast<size_t>(bh * layout.value_stride * dim);
            if (bh > (limit - layout.value_scale_offset) / sizeof(float))
                return FUSIONRT_OPS_INVALID_ARGUMENT;
            bytes = layout.value_scale_offset + static_cast<size_t>(bh) * sizeof(float);
        }
    }
    return FUSIONRT_OPS_OK;
}

bool aligned(const void* ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

int enqueue(const fusionrt_ops_attention_desc_v1* desc, const void* q, const void* k, const void* v, void* out,
            void* workspace, size_t workspace_bytes, void* stream, bool v2) {
    AttentionWorkspace layout{};
    size_t need = 0;
    const int status = validate(desc, layout, need, v2);
    if (status != FUSIONRT_OPS_OK) return status;
    if (!aligned(q) || !aligned(k) || !aligned(v) || !aligned(out) || out == q || out == k || out == v ||
        (need && (workspace_bytes < need || !aligned(workspace) || workspace == out ||
                  workspace == q || workspace == k || workspace == v))) return FUSIONRT_OPS_INVALID_ARGUMENT;
#ifdef FUSIONRT_ENABLE_CUDA
    return fusionrt::cuda_ops::noncausal_attention(*desc, q, k, v, out, workspace, layout, stream);
#else
    (void)stream;
    return FUSIONRT_OPS_UNSUPPORTED;
#endif
}

}  // namespace

size_t fusionrt_ops_attention_layout_v1(uint32_t* entries, size_t capacity) {
    using Desc = fusionrt_ops_attention_desc_v1;
    using Strides = fusionrt_ops_attention_strides_v1;
    constexpr uint32_t layout[] = {
        sizeof(Desc), sizeof(Strides), sizeof(size_t),
        offsetof(Desc, batch), offsetof(Desc, heads), offsetof(Desc, query_len), offsetof(Desc, kv_len),
        offsetof(Desc, head_dim), offsetof(Desc, dtype), offsetof(Desc, precision), offsetof(Desc, scale),
        offsetof(Desc, q), offsetof(Desc, k), offsetof(Desc, v), offsetof(Desc, out),
        offsetof(Strides, batch), offsetof(Strides, head), offsetof(Strides, row),
        FUSIONRT_OPS_F16, FUSIONRT_OPS_BF16, FUSIONRT_OPS_ATTENTION_NATIVE, FUSIONRT_OPS_ATTENTION_INT8_QK,
        FUSIONRT_OPS_OK, FUSIONRT_OPS_INVALID_ARGUMENT, FUSIONRT_OPS_UNSUPPORTED, FUSIONRT_OPS_CUDA_ERROR,
    };
    constexpr size_t count = sizeof(layout) / sizeof(layout[0]);
    if (entries && capacity >= count) std::copy_n(layout, count, entries);
    return count;
}

size_t fusionrt_ops_attention_layout_v2(uint32_t* entries, size_t capacity) {
    const size_t base = fusionrt_ops_attention_layout_v1(nullptr, 0);
    if (entries && capacity >= base + 2) {
        fusionrt_ops_attention_layout_v1(entries, base);
        entries[base] = FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV;
        entries[base + 1] = FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV;
    }
    return base + 2;
}

int fusionrt_ops_attention_capabilities_v1(int device, uint32_t* capabilities) {
    if (device < -1 || !capabilities) return FUSIONRT_OPS_INVALID_ARGUMENT;
    *capabilities = 0;
#ifdef FUSIONRT_ENABLE_CUDA
    return fusionrt::cuda_ops::noncausal_attention_capabilities(device, capabilities);
#else
    return FUSIONRT_OPS_OK;
#endif
}

int fusionrt_ops_attention_workspace_bytes_v1(const fusionrt_ops_attention_desc_v1* desc, size_t* bytes) {
    if (!bytes) return FUSIONRT_OPS_INVALID_ARGUMENT;
    *bytes = 0;
    AttentionWorkspace layout{};
    return validate(desc, layout, *bytes);
}

int fusionrt_ops_attention_noncausal_v1(const fusionrt_ops_attention_desc_v1* desc,
                                      const void* q, const void* k, const void* v, void* out,
                                      void* workspace, size_t workspace_bytes, void* stream) {
    return enqueue(desc, q, k, v, out, workspace, workspace_bytes, stream, false);
}

int fusionrt_ops_attention_capabilities_v2(int device, uint32_t* capabilities) {
    const auto status = fusionrt_ops_attention_capabilities_v1(device, capabilities);
#ifdef FUSIONRT_ENABLE_CUDA
    if (status == FUSIONRT_OPS_OK && *capabilities)
        return fusionrt::cuda_ops::noncausal_attention_fp8_pv_capabilities(device, capabilities);
#endif
    return status;
}

int fusionrt_ops_attention_workspace_bytes_v2(const fusionrt_ops_attention_desc_v1* desc, size_t* bytes) {
    if (!bytes) return FUSIONRT_OPS_INVALID_ARGUMENT;
    *bytes = 0;
    AttentionWorkspace layout{};
    return validate(desc, layout, *bytes, true);
}

int fusionrt_ops_attention_noncausal_v2(const fusionrt_ops_attention_desc_v1* desc,
                                      const void* q, const void* k, const void* v, void* out,
                                      void* workspace, size_t workspace_bytes, void* stream) {
    return enqueue(desc, q, k, v, out, workspace, workspace_bytes, stream, true);
}
