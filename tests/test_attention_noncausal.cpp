#include "fusionrt/ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void cuda(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }

struct DeviceAllocation {
    void* ptr = nullptr;
    explicit DeviceAllocation(size_t size) { if (size) cuda(cudaMalloc(&ptr, size)); }
    ~DeviceAllocation() { if (ptr) cuda(cudaFree(ptr)); }
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
};

fusionrt_ops_attention_strides_v1 strides(int h, int l, int d, bool blhd, int pad = 0) {
    d += pad;
    return {int64_t{h} * l * d, blhd ? d : int64_t{l} * d, blhd ? int64_t{h} * d : d};
}

size_t offset(fusionrt_ops_attention_strides_v1 s, int b, int h, int l) {
    return static_cast<size_t>(b * s.batch + h * s.head + l * s.row);
}

template <typename T>
void test_case(int b, int h, int m, int n, int d, bool mixed_layout, float scale, uint32_t caps,
               bool graph = false, bool zero_value = false) {
    constexpr bool bf16 = std::is_same_v<T, __nv_bfloat16>;
    constexpr float sentinel = 31.0f;
    fusionrt_ops_attention_desc_v1 desc{
        uint32_t(b), uint32_t(h), uint32_t(m), uint32_t(n), uint32_t(d),
        bf16 ? FUSIONRT_OPS_BF16 : FUSIONRT_OPS_F16, 0, scale,
        strides(h, m, d, mixed_layout), strides(h, n, d, false, mixed_layout ? 8 : 0),
        strides(h, n, d, mixed_layout), strides(h, m, d, mixed_layout, mixed_layout ? 8 : 0),
    };
    std::mt19937 rng(817);
    std::normal_distribution<float> normal;
    auto input = [&](int64_t batch_stride) {
        std::vector<T> x(size_t(b * batch_stride));
        for (T& v : x) v = T(normal(rng));
        return x;
    };
    auto q = input(desc.q.batch), k = input(desc.k.batch), v = input(desc.v.batch);
    if (zero_value) std::fill(v.begin(), v.end(), T(0.f));
    // Check all-zero rows (including a zero key adjacent to valid tail keys).
    std::fill_n(q.begin(), d, T(0.f));
    std::fill_n(k.begin() + offset(desc.k, b - 1, h - 1, n - 1), d, T(0.f));
    if (mixed_layout) desc.v.batch = 0;  // Broadcast one batch of V.
    std::vector<T> out(size_t(b * desc.out.batch), T(sentinel));
    std::vector<float> reference(out.size(), sentinel), scores(n);
    std::vector<bool> written(out.size(), false);
    const float ref_scale = scale ? scale : 1.f / std::sqrt(float(d));
    for (int bb = 0; bb < b; ++bb) for (int hh = 0; hh < h; ++hh) {
        const auto* qh = q.data() + offset(desc.q, bb, hh, 0);
        const auto* kh = k.data() + offset(desc.k, bb, hh, 0);
        const auto* vh = v.data() + offset(desc.v, bb, hh, 0);
        for (int i = 0; i < m; ++i) {
            const auto* qi = qh + i * desc.q.row;
            float peak = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < n; ++j) {
                const auto* kj = kh + j * desc.k.row;
                float dot = 0;
                for (int t = 0; t < d; ++t) dot += float(qi[t]) * float(kj[t]);
                scores[j] = ref_scale * dot;
                peak = std::max(peak, scores[j]);
            }
            float mass = 0.f;
            for (float& s : scores) { s = std::exp(s - peak); mass += s; }
            const size_t o = offset(desc.out, bb, hh, i);
            std::fill_n(reference.begin() + o, d, 0.f);
            std::fill_n(written.begin() + o, d, true);
            for (int j = 0; j < n; ++j) {
                const float prob = scores[j] / mass;
                const auto* vj = vh + j * desc.v.row;
                for (int t = 0; t < d; ++t) reference[o + t] += prob * float(vj[t]);
            }
        }
    }

    DeviceAllocation dq(q.size() * sizeof(T)), dk(k.size() * sizeof(T)), dv(v.size() * sizeof(T)),
                     dout(out.size() * sizeof(T));
    cudaStream_t stream;
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto upload = [stream](void* dst, const std::vector<T>& x) {
        cuda(cudaMemcpyAsync(dst, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    };
    upload(dq.ptr, q);
    upload(dk.ptr, k);
    upload(dv.ptr, v);
    for (uint32_t mode : {FUSIONRT_OPS_ATTENTION_NATIVE, FUSIONRT_OPS_ATTENTION_INT8_QK,
                          FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV}) {
        if (!(caps & (1u << mode))) continue;
        const bool fp8_pv = mode == FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV;
        const auto workspace_query = fp8_pv ? fusionrt_ops_attention_workspace_bytes_v2
                                            : fusionrt_ops_attention_workspace_bytes_v1;
        const auto enqueue = fp8_pv ? fusionrt_ops_attention_noncausal_v2 : fusionrt_ops_attention_noncausal_v1;
        desc.precision = mode;
        size_t bytes = 0;
        require(workspace_query(&desc, &bytes) == FUSIONRT_OPS_OK, "workspace query failed");
        if (!fp8_pv)
            require(bytes == (mode ? size_t(b) * h * (m + n) * (d + sizeof(float)) : 0), "unexpected workspace size");
        DeviceAllocation workspace(bytes);
        std::fill(out.begin(), out.end(), T(sentinel));
        upload(dout.ptr, out);
        auto launch = [&](size_t size) {
            return enqueue(&desc, dq.ptr, dk.ptr, dv.ptr, dout.ptr, workspace.ptr, size, stream);
        };
        if (bytes) require(launch(bytes - 1) == FUSIONRT_OPS_INVALID_ARGUMENT, "accepted undersized workspace");
        require(launch(bytes) == FUSIONRT_OPS_OK, "attention launch failed");
        cuda(cudaStreamSynchronize(stream));
        if (graph) {
            cudaGraph_t captured;
            cudaGraphExec_t exec;
            upload(dout.ptr, out);
            cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            require(launch(bytes) == FUSIONRT_OPS_OK, "attention capture failed");
            cuda(cudaStreamEndCapture(stream, &captured));
            cuda(cudaGraphInstantiate(&exec, captured, 0));
            cuda(cudaGraphLaunch(exec, stream));
            cuda(cudaStreamSynchronize(stream));
            cuda(cudaGraphExecDestroy(exec));
            cuda(cudaGraphDestroy(captured));
        }
        cuda(cudaMemcpy(out.data(), dout.ptr, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
        double dot = 0, sum_ref = 0, sum_got = 0, sum_err = 0, max_err = 0, max_ref = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            const double actual = float(out[i]), expected = reference[i];
            if (!written[i]) { require(actual == sentinel, "output padding was overwritten"); continue; }
            require(std::isfinite(actual), "nonfinite result");
            const double err = std::abs(actual - expected);
            max_err = std::max(max_err, err);
            max_ref = std::max(max_ref, std::abs(expected));
            sum_err += err * err;
            sum_ref += expected * expected;
            sum_got += actual * actual;
            dot += actual * expected;
        }
        const double rel = sum_ref ? std::sqrt(sum_err / sum_ref) : 0;
        const double cos = sum_ref && sum_got ? dot / std::sqrt(sum_ref * sum_got) : 1;
        std::printf("%s %s B=%d H=%d Lq=%d Lkv=%d D=%d relL2=%.6g maxAbs=%.6g cos=%.9f\n",
                    bf16 ? "bf16" : "fp16", fp8_pv ? "int8_qk_fp8_pv" : mode ? "int8_qk" : "native",
                    b, h, m, n, d, rel, max_err, cos);
        if (!sum_ref || (n == 1 && !fp8_pv)) require(max_err == 0, "exact attention case changed");
        if (fp8_pv) require(cos > 0.9985 && rel < 0.055 && max_err < 0.10 * max_ref + 1e-5,
                            "FP8 PV accuracy exceeded bounds");
        else if (mode) require(cos > 0.995 && rel < 0.02 && max_err < 0.06, "INT8 Q/K accuracy exceeded bounds");
        else if (bf16) require(rel < 0.003 && max_err < 0.010 && cos > 0.999995, "BF16 reference mismatch");
        else require(rel < 0.0006 && max_err < 0.002 && cos > 0.999999, "FP16 reference mismatch");
    }
    cuda(cudaStreamDestroy(stream));
}

void test_api() {
    size_t bytes = 33;
    require(fusionrt_ops_attention_workspace_bytes_v1(nullptr, &bytes) == FUSIONRT_OPS_INVALID_ARGUMENT && bytes == 0,
            "accepted null descriptor");
    require(fusionrt_ops_attention_capabilities_v1(-2, nullptr) == FUSIONRT_OPS_INVALID_ARGUMENT,
            "accepted invalid capability query");
    const auto dense = strides(3, 73, 64, false);
    fusionrt_ops_attention_desc_v1 desc{2, 3, 73, 73, 64, FUSIONRT_OPS_F16, 0, 0, dense, dense, dense, dense};
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_OK && bytes == 0,
            "valid native descriptor rejected");
    desc.head_dim = 80;
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_UNSUPPORTED, "unsupported dim accepted");
    desc.head_dim = 64;
    desc.out.head = 0;
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_INVALID_ARGUMENT, "overlapping output accepted");
    desc.out = dense;
    desc.k.row += 1;
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_INVALID_ARGUMENT, "unaligned row accepted");
    desc.k = dense;
    desc.k.batch = std::numeric_limits<int64_t>::max() - 7;
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_INVALID_ARGUMENT, "stride overflow accepted");
    desc.k = dense;
    require(fusionrt_ops_attention_noncausal_v1(&desc, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr) ==
            FUSIONRT_OPS_INVALID_ARGUMENT, "null tensors accepted");
    desc.precision = FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV;
    require(fusionrt_ops_attention_workspace_bytes_v1(&desc, &bytes) == FUSIONRT_OPS_UNSUPPORTED && bytes == 0,
            "v1 accepted the new mode");
    require(fusionrt_ops_attention_workspace_bytes_v2(&desc, &bytes) == FUSIONRT_OPS_OK && bytes > 0,
            "v2 rejected the new mode");
    const auto count_v1 = fusionrt_ops_attention_layout_v1(nullptr, 0);
    std::vector<uint32_t> layout(count_v1 + 2, 0);
    require(fusionrt_ops_attention_layout_v2(layout.data(), layout.size()) == layout.size() &&
            layout[count_v1] == FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV &&
            layout[count_v1 + 1] == FUSIONRT_OPS_ATTENTION_CAP_INT8_QK_FP8_PV, "v2 layout mismatch");
}

template <typename T>
void test_dtype(uint32_t caps) {
    for (int d : {64, 128}) {
        test_case<T>(2, 3, 73, 513, d, true, 0.f, caps, d == 64);
        test_case<T>(1, 2, 513, 73, d, false, 1.5f / std::sqrt(float(d)), caps);
        test_case<T>(1, 1, 23, 4097, d, true, 0.f, caps);
        test_case<T>(1, 1, 4097, 19, d, false, 0.f, caps);
        test_case<T>(1, 1, 17, 1, d, false, 0.f, caps);
        test_case<T>(1, 1, 64, 128, d, false, 0.f, caps);
        test_case<T>(1, 1, 7, 15, d, false, 0.f, caps, false, true);
    }
}

}  // namespace

int main() {
    test_api();
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !devices)) return 77;
    cuda(status);
    uint32_t caps = 0;
    require(fusionrt_ops_attention_capabilities_v1(-1, &caps) == FUSIONRT_OPS_OK, "capability query failed");
    if (!(caps & FUSIONRT_OPS_ATTENTION_CAP_NATIVE)) return 77;
    require(caps & FUSIONRT_OPS_ATTENTION_CAP_INT8_QK, "missing INT8 Q/K capability");
    uint32_t extended_caps = 0;
    require(fusionrt_ops_attention_capabilities_v2(-1, &extended_caps) == FUSIONRT_OPS_OK &&
            (extended_caps & caps) == caps, "v2 lost a v1 capability");
    test_dtype<half>(extended_caps);
    test_dtype<__nv_bfloat16>(extended_caps);
}
