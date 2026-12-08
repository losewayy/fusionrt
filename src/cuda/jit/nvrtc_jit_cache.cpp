#include "nvrtc_jit_cache.h"

#include "fusionrt/cuda_backend.h"

#include <nvrtc.h>
#ifdef FUSIONRT_HAS_NVML
#include <nvml.h>
#endif

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace fusionrt::cuda_jit {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::string_view options_signature = "--std=c++17;fmad=true;ftz=false;prec-div=true;prec-sqrt=true";
constexpr std::string_view schema = "fusionrt-nvrtc-module-v1";

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Compilation {
    Image image;
    nvrtcResult status;
};

Compilation compile(const Program& request, int arch, ImageKind kind) {
    nvrtcProgram program{};
    const auto source = std::string(request.source);
    auto status = nvrtcCreateProgram(&program, source.c_str(), "fusionrt_jit.cu", 0, nullptr, nullptr);
    Compilation result{{kind, {}}, status};
    if (status != NVRTC_SUCCESS) return result;
    struct Cleanup {
        nvrtcProgram& program;
        ~Cleanup() { nvrtcDestroyProgram(&program); }
    } cleanup{program};
    const std::string gpu = (kind == ImageKind::cubin ? "--gpu-architecture=sm_" : "--gpu-architecture=compute_") +
                            std::to_string(arch);
    const char* options[]{gpu.c_str(), "--std=c++17", "--fmad=true", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"};
    status = nvrtcCompileProgram(program, static_cast<int>(std::size(options)), options);
    if (status != NVRTC_SUCCESS) {
        if (status != NVRTC_ERROR_INVALID_OPTION) {
            size_t bytes = 0;
            if (nvrtcGetProgramLogSize(program, &bytes) == NVRTC_SUCCESS && bytes > 1) {
                std::string log(bytes, '\0');
                if (nvrtcGetProgramLog(program, log.data()) == NVRTC_SUCCESS)
                    std::clog << "NVRTC JIT " << request.signature << ": " << log.c_str();
            }
        }
        result.status = status;
        return result;
    }
    size_t bytes = 0;
    const bool native = kind == ImageKind::cubin;
    if (native) status = nvrtcGetCUBINSize(program, &bytes);
    else status = nvrtcGetPTXSize(program, &bytes);
    if (status == NVRTC_SUCCESS && bytes) {
        result.image.bytes.resize(bytes);
        auto* dst = reinterpret_cast<char*>(result.image.bytes.data());
        status = native ? nvrtcGetCUBIN(program, dst) : nvrtcGetPTX(program, dst);
        if (status != NVRTC_SUCCESS) result.image.bytes.clear();
    }
    result.status = status;
    return result;
}

CUresult finalize(CUfunction function) {
    using Load = CUresult (CUDAAPI*)(CUfunction);
    static const auto load = [] {
        void* address = nullptr;
        CUdriverProcAddressQueryResult query{};
        if (cuGetProcAddress("cuFuncLoad", &address, 13000, CU_GET_PROC_ADDRESS_DEFAULT, &query) != CUDA_SUCCESS)
            return static_cast<Load>(nullptr);
        return reinterpret_cast<Load>(address);
    }();
    if (load) return load(function);
    // Older drivers may not support separate lazy function finalization.
    CUmoduleLoadingMode mode{};
    if (cuModuleGetLoadingMode(&mode) == CUDA_SUCCESS && mode == CU_MODULE_EAGER_LOADING)
        return CUDA_SUCCESS;
    return CUDA_ERROR_NOT_SUPPORTED;
}

int virtual_arch(int sm) {
    int count = 0;
    if (nvrtcGetNumSupportedArchs(&count) != NVRTC_SUCCESS || count <= 0) return 0;
    std::vector<int> arches(static_cast<size_t>(count));
    if (nvrtcGetSupportedArchs(arches.data()) != NVRTC_SUCCESS) return 0;
    int target = 0;
    for (int arch : arches) if (arch <= sm) target = std::max(target, arch);
    return target;
}

} // namespace

NvrtcJitCache::NvrtcJitCache(CUcontext context, int sm, std::filesystem::path root)
    : context_(context), sm_(sm), root_(std::move(root)) {
    if (cuDriverGetVersion(&driver_) != CUDA_SUCCESS ||
        nvrtcVersion(&nvrtc_major_, &nvrtc_minor_) != NVRTC_SUCCESS)
        throw std::runtime_error("could not identify CUDA Driver or NVRTC version");
#ifdef FUSIONRT_HAS_NVML
    if (nvmlInit_v2() == NVML_SUCCESS) {
        char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE]{};
        if (nvmlSystemGetDriverVersion(version, sizeof(version)) == NVML_SUCCESS) driver_build_ = version;
        (void)nvmlShutdown();
    }
#endif
}

NvrtcJitCache::~NvrtcJitCache() {
    const CudaDeviceGuard guard(context_, std::nothrow);
    for (const auto& [key, module] : entries_)
        if (module.module) (void)cuModuleUnload(module.module);
}

Digest NvrtcJitCache::key(const Program& program) const {
    std::string fields;
    const auto append = [&](std::string_view field) {
        const auto length = static_cast<uint64_t>(field.size());
        for (int i = 0; i < 8; ++i) fields += static_cast<char>((length >> (8 * i)) & 255);
        fields.append(field);
    };
    append(schema);
    append(std::to_string(sm_));
    append(std::to_string(driver_));
    append(driver_build_);
    append(std::to_string(nvrtc_major_) + "." + std::to_string(nvrtc_minor_));
    append(options_signature);
    append(program.profile);
    append(program.signature);
    append(program.entry);
    append(hex(sha256(program.source)));
    if (program.native_only) append("native-cubin-only");
    return sha256(fields);
}

CUfunction NvrtcJitCache::prewarm(const Program& request) {
    const CudaDeviceGuard guard(context_);
    const std::lock_guard capture_guard(cuda_graph_submission_mutex());
    const auto digest = key(request);
    if (const auto existing = entries_.find(digest); existing != entries_.end()) return existing->second.function;

    auto& slot = entries_.try_emplace(digest).first->second;
    const auto entry = std::string(request.entry);
    const auto load = [&](const Image& image) {
        Module next;
        auto status = cuModuleLoadDataEx(&next.module, image.bytes.data(), 0, nullptr, nullptr);
        if (status == CUDA_SUCCESS) status = cuModuleGetFunction(&next.function, next.module, entry.c_str());
        if (status == CUDA_SUCCESS) status = finalize(next.function);
        if (status == CUDA_SUCCESS) slot = next;
        else if (next.module) (void)cuModuleUnload(next.module);
        return status;
    };
    const auto from_disk = [&](ImageKind kind) {
        const auto start = Clock::now();
        const auto image = read_artifact(root_, digest, kind);
        if (!image || load(*image) != CUDA_SUCCESS) return false;
        if (kind == ImageKind::cubin) {
            ++stats_.disk_cubin;
            stats_.disk_cubin_ms += elapsed_ms(start);
        } else {
            ++stats_.disk_ptx;
            stats_.disk_ptx_ms += elapsed_ms(start);
        }
        return true;
    };
    const auto compile_image = [&](int arch, ImageKind kind) {
        const auto start = Clock::now();
        auto result = compile(request, arch, kind);
        stats_.compile_ms += elapsed_ms(start);
        ++stats_.compiled;
        return result;
    };
    if (from_disk(ImageKind::cubin) || (!request.native_only && from_disk(ImageKind::ptx))) return slot.function;
    auto native = compile_image(sm_, ImageKind::cubin);
    auto status = CUDA_SUCCESS;
    if (!native.image.bytes.empty()) {
        status = load(native.image);
        if (status == CUDA_SUCCESS) {
            write_artifact(root_, digest, native.image);
            return slot.function;
        }
    }
    const bool unsupported = native.status == NVRTC_ERROR_INVALID_OPTION ||
        (native.status == NVRTC_SUCCESS && native.image.bytes.empty()) ||
        status == CUDA_ERROR_NO_BINARY_FOR_GPU || status == CUDA_ERROR_INVALID_IMAGE;
    if (unsupported && !request.native_only) {
        if (const int arch = virtual_arch(sm_); arch >= 80) {
            auto ptx = compile_image(arch, ImageKind::ptx);
            if (!ptx.image.bytes.empty() && load(ptx.image) == CUDA_SUCCESS) {
                write_artifact(root_, digest, ptx.image);
                return slot.function;
            }
        }
    }
    ++stats_.failed;
    std::clog << "NVRTC JIT fallback: " << request.signature << " nvrtc=" << nvrtcGetErrorString(native.status)
              << " driver=" << static_cast<int>(status) << '\n';
    return nullptr;
}

} // namespace fusionrt::cuda_jit
