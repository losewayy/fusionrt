cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # For multi-architecture releases, pass -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120".
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(fusionrt VERSION 0.2.0 LANGUAGES CXX)

if(MSVC AND CMAKE_GENERATOR MATCHES "^Ninja" AND CMAKE_CL_SHOWINCLUDES_PREFIX MATCHES "[^ -~]")
    # Ninja matches the compiler's raw output. CMake's detected prefix can
    # be corrupted when MSVC writes UTF-8 under a non-UTF-8 Windows code page.
    set(_fusionrt_msvc_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles")
    file(WRITE "${_fusionrt_msvc_probe_dir}/fusionrt_msvc_deps_probe.h" "")
    file(WRITE "${_fusionrt_msvc_probe_dir}/fusionrt_msvc_deps_probe.cpp"
        "#include \"fusionrt_msvc_deps_probe.h\"\n")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /showIncludes /Zs fusionrt_msvc_deps_probe.cpp
        WORKING_DIRECTORY "${_fusionrt_msvc_probe_dir}"
        ENCODING NONE
        RESULT_VARIABLE _fusionrt_msvc_probe_status
        OUTPUT_VARIABLE _fusionrt_msvc_probe_output
        ERROR_QUIET)
    if(_fusionrt_msvc_probe_status EQUAL 0)
        string(REGEX MATCH "(^|[\r\n])([^\r\n]+:[ \t]+)[^\r\n]*fusionrt_msvc_deps_probe[.]h([\r\n]|$)"
            _fusionrt_msvc_probe_match "${_fusionrt_msvc_probe_output}")
        if(_fusionrt_msvc_probe_match)
            set(CMAKE_CL_SHOWINCLUDES_PREFIX "${CMAKE_MATCH_2}")
        endif()
    endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(DEFINED FUSIONRT_GLIBCXX_USE_CXX11_ABI)
    if(NOT FUSIONRT_GLIBCXX_USE_CXX11_ABI MATCHES "^[01]$")
        message(FATAL_ERROR "FUSIONRT_GLIBCXX_USE_CXX11_ABI must be 0 or 1")
    endif()
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${FUSIONRT_GLIBCXX_USE_CXX11_ABI})
endif()

option(FUSIONRT_BUILD_TESTS "Build C++ test suite" ON)
option(FUSIONRT_BUILD_CLI "Build command-line executable" ON)
option(FUSIONRT_BUILD_DASHBOARD "Build and stage the live dashboard alongside the CLI (requires npm ci in webui)" OFF)
option(FUSIONRT_BUILD_OPS_ONLY "Build only the standalone operator library" OFF)
option(FUSIONRT_ENABLE_CUDA "Enable CUDA backend" ON)
option(FUSIONRT_REQUIRE_NVRTC "Fail configuration if CUDA NVRTC JIT is unavailable" OFF)
option(FUSIONRT_ENABLE_VULKAN "Enable Vulkan backend" ON)
option(FUSIONRT_BUILD_ATTENTION_BENCH "Build the ctypes shim for the PyTorch attention benchmark" OFF)
option(FUSIONRT_PORTABLE_WINDOWS "Remove local source paths from Windows release binaries" OFF)

if(FUSIONRT_ENABLE_CUDA)
    foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        if(arch MATCHES "^([0-9]+)(-real|-virtual)?$")
            if(CMAKE_MATCH_1 LESS 80)
                message(FATAL_ERROR "FusionRT CUDA MMQ kernels require sm_80+ (requested architecture: ${arch})")
            endif()
        endif()
    endforeach()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)
        set(FUSIONRT_HAS_NVFP4 0)
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8" AND TARGET CUDA::cublasLt)
            include(CheckSourceCompiles)
            include(CMakePushCheckState)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_LIBRARIES CUDA::cublasLt)
            set(CMAKE_REQUIRED_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
            check_source_compiles(CUDA [[
                #include <cuda_fp4.h>
                #include <cublasLt.h>
                int main() {
                    static_cast<void>(CUDA_R_4F_E2M1);
                    static_cast<void>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
                    return 0;
                }
            ]] FUSIONRT_CUDA_HAS_FP4_HEADERS)
            cmake_pop_check_state()
            if(FUSIONRT_CUDA_HAS_FP4_HEADERS)
                set(FUSIONRT_HAS_NVFP4 1)
            endif()
        endif()
    else()
        message(STATUS "CUDA compiler not found; building without CUDA backend")
        set(FUSIONRT_ENABLE_CUDA OFF)
    endif()
endif()

if(FUSIONRT_REQUIRE_NVRTC AND (NOT FUSIONRT_ENABLE_CUDA OR
    NOT TARGET CUDA::nvrtc OR CUDAToolkit_VERSION VERSION_LESS "12.0"))
    message(FATAL_ERROR "FUSIONRT_REQUIRE_NVRTC requires CUDA 12.0+ with NVRTC development files")
endif()

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3,/EHsc,/utf-8>
    )
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
endif()

if(MSVC AND FUSIONRT_PORTABLE_WINDOWS)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/d1trimfile:${CMAKE_CURRENT_SOURCE_DIR}/>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d1trimfile:${CMAKE_CURRENT_SOURCE_DIR}/>"
    )
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()

add_library(fusionrt_ops STATIC
    src/core/moe_prefetch.cpp
    src/core/attention_ops.cpp
    src/core/tensor.cpp
    src/core/repack.cpp
    src/core/cpu_moe.cpp
    src/core/cpu_moe_repack.cpp
    src/core/json.cpp
    src/core/device_profile.cpp
    src/core/host_memory.cpp
    src/core/ngram_table.cpp
    src/core/sam_draft.cpp
    src/core/global_expert_arena.cpp
    src/core/nvme_page_store.cpp
    src/core/nvme_blob_store.cpp
    src/io/ssd_pager.cpp
)
set_target_properties(fusionrt_ops PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fusionrt_ops PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(fusionrt_ops PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(fusionrt_ops PRIVATE Threads::Threads)

if((MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64") OR
   (NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$"))
    target_sources(fusionrt_ops PRIVATE src/core/cpu_moe_avx2.cpp src/core/cpu_moe_avx512.cpp
        src/core/cpu_moe_avx512_vbmi.cpp)
    set_source_files_properties(src/core/cpu_moe.cpp PROPERTIES COMPILE_DEFINITIONS "FUSIONRT_CPU_MOE_AVX2;FUSIONRT_CPU_MOE_AVX512")
    if(MSVC)
        set_source_files_properties(src/core/cpu_moe_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        set_source_files_properties(src/core/cpu_moe_avx512.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX512)
        set_source_files_properties(src/core/cpu_moe_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX512)
    else()
        # Match the scalar and SIMD reductions even when the compiler's target
        # enables FMA by default. Integer dot epilogues need the same rounding.
        set_source_files_properties(src/core/cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        set_source_files_properties(src/core/cpu_moe_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off")
        set_source_files_properties(src/core/cpu_moe_avx512.cpp PROPERTIES COMPILE_OPTIONS
            "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-ffp-contract=off")
        set_source_files_properties(src/core/cpu_moe_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS
            "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-ffp-contract=off")
    endif()
endif()

if(FUSIONRT_ENABLE_CUDA)
    if(MSVC)
        set_source_files_properties(src/cuda/matmul/moe_device_dispatch.cu PROPERTIES
            COMPILE_OPTIONS "-Xcompiler=/Zc:preprocessor")
    endif()
    target_sources(fusionrt_ops PRIVATE
        src/cuda/cuda_backend.cpp
        src/cuda/cuda_host_memory.cpp
        src/cuda/vmm_elastic_kv.cpp
        src/cuda/cuda_common.cuh
        src/cuda/matmul/weight_tiles.cuh
        src/cuda/matmul/gemv_decode.cu
        src/cuda/matmul/packed_gemv.cu
        src/cuda/matmul/floating_prefill.cu
        src/cuda/matmul/mmq_prefill.cu
        src/cuda/matmul/moe_grouped_mmq.cu
        src/cuda/matmul/moe_device_dispatch.cu
        src/cuda/matmul/fp8_moe_tile.cu
        src/cuda/matmul/ranked_moe.cu
        src/cuda/matmul/moe_router_fast.cu
        src/cuda/matmul/dit_linear_ops.cu
        src/cuda/matmul/quantize_upload.cu
        src/cuda/matmul/nvfp4_gemm.cu
        src/cuda/sequence/flash_attention.cu
        src/cuda/sequence/flash_attention_decode_quant.cu
        src/cuda/sequence/flash_attention_online_fp.cu
        src/cuda/sequence/flash_attention_online_quant8.cu
        src/cuda/sequence/flash_attention_online_quant4.cu
        src/cuda/sequence/dense_attention.cu
        src/cuda/sequence/attention_noncausal.cu
        src/cuda/sequence/mla.cu
        src/cuda/sequence/deepseek_v4.cu
        src/cuda/sequence/linear_recurrence.cu
        src/cuda/sequence/block_diffusion.cu
        src/cuda/sequence/dynamic_grouped_conv.cu
        src/cuda/sequence/dflash2_kernels.cu
        src/cuda/sequence/qsa_indexer.cu
        src/cuda/sequence/qsa_cells.cu
        src/cuda/sequence/qsa_attention.cu
        src/cuda/sequence/qsa_attention_quant8.cu
        src/cuda/sequence/qsa_attention_quant4.cu
        src/cuda/sequence/qsa_attention_tq3.cu
        src/cuda/sequence/qsa_verify.cu
        src/cuda/epilogue/elementwise_ops.cu
        src/cuda/epilogue/hadamard_ops.cu
        src/cuda/epilogue/codec_moe_ops.cu
        src/cuda/epilogue/loop_ops.cu
        src/cuda/epilogue/indexed_moe_q8.cu
        src/cuda/epilogue/gated_residual.cu
    )
    set(nvfp4_architectures ${CMAKE_CUDA_ARCHITECTURES})
    if(nvfp4_architectures STREQUAL "native")
        set(nvfp4_architectures ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
       CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8" AND
       nvfp4_architectures MATCHES "(^|;)(120([af])?(-real|-virtual)?|all(-major)?)(;|$)")
        set_property(SOURCE src/cuda/sequence/attention_noncausal.cu APPEND PROPERTY
            COMPILE_DEFINITIONS FUSIONRT_ATTENTION_FP8_PV)
    endif()
    if(FUSIONRT_HAS_NVFP4 AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
       CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9" AND
       nvfp4_architectures MATCHES "(^|;)(120[af]?(-real)?|all(-major)?)(;|$)")
        # Compile the family cubin separately so the driver cannot bundle-select the
        # generic sm_120 implementation for the native quantizer.
        add_library(fusionrt_nvfp4_sm120 OBJECT
            src/cuda/matmul/nvfp4_sm120.cu
            src/cuda/matmul/nvfp4_moe_tile.cu)
        set_target_properties(fusionrt_nvfp4_sm120 PROPERTIES CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
        target_include_directories(fusionrt_nvfp4_sm120 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_definitions(fusionrt_nvfp4_sm120 PRIVATE FUSIONRT_ENABLE_CUDA=1)
        target_compile_options(fusionrt_nvfp4_sm120 PRIVATE --generate-code=arch=compute_120f,code=sm_120f)
        target_sources(fusionrt_ops PRIVATE $<TARGET_OBJECTS:fusionrt_nvfp4_sm120>)
        target_compile_definitions(fusionrt_ops PUBLIC FUSIONRT_NVFP4_SM120=1)
        set_property(SOURCE src/cuda/matmul/nvfp4_gemm.cu APPEND PROPERTY
            COMPILE_DEFINITIONS FUSIONRT_NVFP4_SM120_QUANT)
    endif()
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
       CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9" AND
       nvfp4_architectures MATCHES "(^|;)(120[af]?(-real)?|all(-major)?)(;|$)")
        add_library(fusionrt_mxfp4_sm120 OBJECT src/cuda/matmul/mxfp4_sm120.cu)
        set_target_properties(fusionrt_mxfp4_sm120 PROPERTIES CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
        target_include_directories(fusionrt_mxfp4_sm120 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_definitions(fusionrt_mxfp4_sm120 PRIVATE FUSIONRT_ENABLE_CUDA=1)
        target_compile_options(fusionrt_mxfp4_sm120 PRIVATE --generate-code=arch=compute_120f,code=sm_120f)
        target_sources(fusionrt_ops PRIVATE $<TARGET_OBJECTS:fusionrt_mxfp4_sm120>)
        set_property(SOURCE src/cuda/matmul/mmq_prefill.cu APPEND PROPERTY
            COMPILE_DEFINITIONS FUSIONRT_MXFP4_SM120)
    endif()
    target_compile_definitions(fusionrt_ops PUBLIC
        FUSIONRT_ENABLE_CUDA=1 FUSIONRT_HAS_NVFP4=${FUSIONRT_HAS_NVFP4})
    target_link_libraries(fusionrt_ops PUBLIC CUDA::cudart CUDA::cuda_driver CUDA::cublas)
    if(TARGET CUDA::nvrtc AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.0")
        target_sources(fusionrt_ops PRIVATE
            src/cuda/jit/artifact_store.cpp
            src/cuda/jit/nvrtc_jit_cache.cpp
            src/cuda/jit/decode_jit.cpp
            src/cuda/jit/decode_source.cpp
            src/cuda/jit/megakernel_jit.cpp
            src/cuda/jit/megakernel_source.cpp)
        target_compile_definitions(fusionrt_ops PUBLIC FUSIONRT_HAS_NVRTC=1)
        target_link_libraries(fusionrt_ops PRIVATE CUDA::nvrtc)
        list(APPEND FUSIONRT_CUDA_JIT_SOURCES src/models/cuda_decode_jit.cpp src/models/cuda_megakernel.cpp)
    endif()
    if(FUSIONRT_HAS_NVFP4)
        target_link_libraries(fusionrt_ops PUBLIC CUDA::cublasLt)
    endif()
    if(TARGET CUDA::nvml)
        target_link_libraries(fusionrt_ops PUBLIC CUDA::nvml)
        target_compile_definitions(fusionrt_ops PUBLIC FUSIONRT_HAS_NVML=1)
    endif()
endif()

if(FUSIONRT_ENABLE_CUDA AND FUSIONRT_BUILD_ATTENTION_BENCH)
    add_library(fusionrt_attention_bench SHARED tests/attention_bench_shim.cpp)
    target_link_libraries(fusionrt_attention_bench PRIVATE fusionrt_ops)
endif()

if(FUSIONRT_BUILD_OPS_ONLY)
    # Consumers linking the static archive outside CMake also need its CUDA dependencies.
    get_target_property(ops_libraries fusionrt_ops LINK_LIBRARIES)
    set(ops_cuda_files "")
    foreach(dep IN LISTS ops_libraries)
        if(dep MATCHES "^CUDA::")
            string(APPEND ops_cuda_files "$<TARGET_FILE:${dep}>\n")
        endif()
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/fusionrt_ops_cuda.txt" CONTENT "${ops_cuda_files}")
    return()
endif()

set(FUSIONRT_SOURCES
    src/server/agent_request.cpp
    src/server/agent_reasoning.cpp
    src/server/agent_template.cpp
    src/server/agent_response.cpp
    src/server/jinja_template.cpp
    src/server/http_request.cpp
    src/server/dashboard.cpp
    src/server/telemetry.cpp
    src/server/http_server.cpp
    src/core/sampler.cpp
    src/core/model_trace.cpp
    src/core/graph_ir.cpp
    src/io/gguf.cpp
    src/io/image.cpp
    src/models/vision.cpp
    src/io/safetensors.cpp
    src/io/tokenizer.cpp
    src/io/spec_corpus.cpp
    src/models/model_loader.cpp
    src/models/gguf_model_loader.cpp
    src/models/safetensors_model_loader.cpp
    src/models/dflash2_weights.cpp
    src/models/dflash2_selector.cpp
    src/models/expert_store.cpp
    src/models/clover_loader.cpp
    src/core/block_diffusion.cpp
    src/models/model_graph.cpp
    src/models/kv_disk_cache.cpp
    src/models/cuda_model.cpp
    src/models/vulkan_model.cpp
    src/bench/bench_runner.cpp
    src/bench/mmq_calibration.cpp
    src/bench/real_bench.cpp
)

if(FUSIONRT_ENABLE_CUDA)
    list(APPEND FUSIONRT_SOURCES
        ${FUSIONRT_CUDA_JIT_SOURCES}
        src/models/cuda_dispatch.cpp
        src/models/cuda_prompt_group.cpp
        src/models/cuda_moe_pool.cpp
        src/models/cuda_elastic_pinned_l2.cpp
        src/models/cuda_moe_async_dispatcher.cpp
        src/models/cuda_memory_budget.cpp
        src/models/cuda_moe_elastic.cpp
        src/models/cuda_moe_prefetch.cpp
        src/models/cuda_expert_cache.cpp
        src/models/cuda_shared_expert_prefill.cpp
        src/models/cuda_moe_window.cpp
        src/models/cuda_loader.cpp
        src/models/cuda_placement.cpp
        src/models/cuda_session.cpp
        src/models/cuda_session_archive_io.cpp
        src/models/cuda_session_index.cpp
        src/models/cuda_ir.cpp
        src/models/cuda_layer_prefill.cpp
        src/models/cuda_qwen4exp.cpp
        src/models/cuda_deepseek_v4.cpp
        src/models/cuda_trace.cpp
        src/models/cuda_executor.cpp
        src/models/cuda_executor_spec.cpp
        src/models/cuda_executor_bench.cpp
        src/models/cuda_eval_ppl.cpp
        src/models/cuda_dflash2.cpp
        src/models/cuda_generate.cpp
        src/models/cuda_serve.cpp
        src/models/cuda_block_diffusion.cpp
    )
endif()

if(FUSIONRT_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    find_program(GLSLC_EXECUTABLE NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    find_program(SPIRV_VAL_EXECUTABLE NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT Vulkan_FOUND OR NOT GLSLC_EXECUTABLE)
        message(STATUS "Vulkan SDK or glslc not found; building without Vulkan backend")
        set(FUSIONRT_ENABLE_VULKAN OFF)
    endif()
endif()

if(FUSIONRT_ENABLE_VULKAN)
    set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    set(SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${SHADER_BIN_DIR}")

    # Share the CPU/CUDA codebooks without requiring shaderInt64 on Vulkan.
    set(SHADER_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/shader_includes")
    set(WEIGHT_CODEBOOKS "${CMAKE_CURRENT_SOURCE_DIR}/include/fusionrt/detail/weight_codebooks.inc")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${WEIGHT_CODEBOOKS}")
    file(READ "${WEIGHT_CODEBOOKS}" WEIGHT_CODEBOOK_GLSL)
    string(REPEAT "[0-9a-fA-F]" 8 CODEBOOK_WORD)
    string(REGEX REPLACE "0x(${CODEBOOK_WORD})(${CODEBOOK_WORD})," "uvec2(0x\\2u, 0x\\1u),"
        WEIGHT_CODEBOOK_GLSL "${WEIGHT_CODEBOOK_GLSL}")
    string(REPLACE "uint64_t" "uvec2" WEIGHT_CODEBOOK_GLSL "${WEIGHT_CODEBOOK_GLSL}")
    string(REPLACE "uint32_t" "uint" WEIGHT_CODEBOOK_GLSL "${WEIGHT_CODEBOOK_GLSL}")
    string(REPLACE "uint8_t" "uint" WEIGHT_CODEBOOK_GLSL "${WEIGHT_CODEBOOK_GLSL}")
    string(REPLACE "int8_t" "int" WEIGHT_CODEBOOK_GLSL "${WEIGHT_CODEBOOK_GLSL}")
    file(CONFIGURE OUTPUT "${SHADER_INCLUDE_DIR}/weight_codebooks.glsl" CONTENT
        "#define FUSIONRT_CODEBOOK(type, name, count) const type name[count] = {\n${WEIGHT_CODEBOOK_GLSL}\n#undef FUSIONRT_CODEBOOK\n" @ONLY)

    set(WEIGHT_TYPES "${CMAKE_CURRENT_SOURCE_DIR}/include/fusionrt/types.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${WEIGHT_TYPES}")
    file(READ "${WEIGHT_TYPES}" WEIGHT_TYPES_SOURCE)
    string(FIND "${WEIGHT_TYPES_SOURCE}" "#define FUSIONRT_GGML_FORMATS" GGML_FORMATS_START)
    string(SUBSTRING "${WEIGHT_TYPES_SOURCE}" 0 ${GGML_FORMATS_START} WEIGHT_TYPES_SOURCE)
    string(REGEX MATCHALL "    X\\([A-Z0-9_]+, *(-?[0-9]+|none), *[0-9]+, *[0-9]+\\)"
        WEIGHT_CODEC_ROWS "${WEIGHT_TYPES_SOURCE}")
    set(CODEC_ENUM 17)
    set(CODEC_CONSTANTS "")
    set(CODEC_CASES "")
    foreach(ROW IN LISTS WEIGHT_CODEC_ROWS)
        if(ROW MATCHES "^    X\\(([A-Z0-9_]+), *(-?[0-9]+|none), *([0-9]+), *([0-9]+)\\)")
            set(NAME "${CMAKE_MATCH_1}")
            set(ELEMENTS "${CMAKE_MATCH_3}")
            set(BYTES "${CMAKE_MATCH_4}")
            if(CODEC_ENUM EQUAL 30)
                # K8V4 is a KV storage policy, not a weight format.
                set(CODEC_ENUM 31)
            elseif(CODEC_ENUM EQUAL 39)
                # Preserve K4V4, I8, Q5_KA and TQ3 IDs shared with types.h.
                set(CODEC_ENUM 43)
            endif()
            string(APPEND CODEC_CONSTANTS "const int DTYPE_${NAME} = ${CODEC_ENUM};\n")
            if(NAME STREQUAL "PTQ1_0")
                string(APPEND CODEC_CONSTANTS "const uvec2 PTQ1_0_LAYOUT = uvec2(${ELEMENTS}, ${BYTES});\n")
            else()
                string(APPEND CODEC_CASES "case DTYPE_${NAME}: return uvec2(${ELEMENTS}, ${BYTES}); ")
            endif()
            math(EXPR CODEC_ENUM "${CODEC_ENUM} + 1")
        endif()
    endforeach()
    string(APPEND CODEC_CONSTANTS "const int DTYPE_K8V4 = 30;\nconst int DTYPE_K4V4 = 39;\n")
    file(CONFIGURE OUTPUT "${SHADER_INCLUDE_DIR}/weight_codec_formats.glsl" CONTENT
        "${CODEC_CONSTANTS}#define FUSIONRT_CODEC_LAYOUT_CASES ${CODEC_CASES}\n" @ONLY)

    file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS
        "${SHADER_SRC_DIR}/*.comp"
        "${SHADER_SRC_DIR}/matmul/*.comp"
        "${SHADER_SRC_DIR}/sequence/*.comp"
        "${SHADER_SRC_DIR}/epilogue/*.comp"
    )
    file(CONFIGURE OUTPUT "${SHADER_INCLUDE_DIR}/coopmat2_probe.comp" CONTENT
        "#version 450\n#extension GL_NV_cooperative_matrix2 : require\n#extension GL_NV_cooperative_matrix_decode_vector : require\nlayout(local_size_x=1) in;\nvoid main() {}\n")
    execute_process(COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3
        "${SHADER_INCLUDE_DIR}/coopmat2_probe.comp" -o "${SHADER_INCLUDE_DIR}/coopmat2_probe.spv"
        RESULT_VARIABLE COOPMAT2_SHADER_RESULT OUTPUT_QUIET ERROR_QUIET)
    if(NOT COOPMAT2_SHADER_RESULT EQUAL 0)
        list(REMOVE_ITEM SHADER_SOURCES "${SHADER_SRC_DIR}/matmul/gemm_tensor_quant.comp"
            "${SHADER_SRC_DIR}/matmul/gemm_tensor_quant_aligned.comp"
            "${SHADER_SRC_DIR}/matmul/gemm_tensor_quant_wide.comp"
            "${SHADER_SRC_DIR}/matmul/gemm_tensor_quant_glu.comp"
            "${SHADER_SRC_DIR}/matmul/gemm_tensor_panel.comp"
            "${SHADER_SRC_DIR}/sequence/flash_attention_prefill_tensor.comp")
    endif()
    file(CONFIGURE OUTPUT "${SHADER_INCLUDE_DIR}/bfloat16_probe.comp" CONTENT
        "#version 450\n#extension GL_EXT_bfloat16 : require\nlayout(local_size_x=1) in;\nvoid main() {}\n")
    execute_process(COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3
        "${SHADER_INCLUDE_DIR}/bfloat16_probe.comp" -o "${SHADER_INCLUDE_DIR}/bfloat16_probe.spv"
        RESULT_VARIABLE BFLOAT16_SHADER_RESULT OUTPUT_QUIET ERROR_QUIET)
    if(NOT COOPMAT2_SHADER_RESULT EQUAL 0 OR NOT BFLOAT16_SHADER_RESULT EQUAL 0)
        list(REMOVE_ITEM SHADER_SOURCES "${SHADER_SRC_DIR}/matmul/gemm_tensor_quant_bf16.comp"
            "${SHADER_SRC_DIR}/sequence/gdn_chunk_bf16.comp")
    endif()
    file(CONFIGURE OUTPUT "${SHADER_INCLUDE_DIR}/packed_dot_probe.comp" CONTENT
        "#version 450\n#extension GL_EXT_integer_dot_product : require\nlayout(local_size_x=1) in;\nvoid main() {}\n")
    execute_process(COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3
        "${SHADER_INCLUDE_DIR}/packed_dot_probe.comp" -o "${SHADER_INCLUDE_DIR}/packed_dot_probe.spv"
        RESULT_VARIABLE PACKED_DOT_SHADER_RESULT OUTPUT_QUIET ERROR_QUIET)
    if(NOT PACKED_DOT_SHADER_RESULT EQUAL 0)
        list(REMOVE_ITEM SHADER_SOURCES "${SHADER_SRC_DIR}/matmul/gemv_codec_dot.comp"
            "${SHADER_SRC_DIR}/matmul/pack_dot_activation.comp" "${SHADER_SRC_DIR}/matmul/repack_ptq_planes.comp")
    endif()
    set(SHADER_SPV_OUTPUTS "")

    foreach(SHADER_SRC ${SHADER_SOURCES})
        file(RELATIVE_PATH SHADER_NAME "${SHADER_SRC_DIR}" "${SHADER_SRC}")
        if(SHADER_NAME MATCHES "/")
            # The orthogonal kernels are loaded as matmul/name.spv or sequence/name.spv.
            string(REGEX REPLACE "[.]comp$" "" SHADER_STEM "${SHADER_NAME}")
        else()
            set(SHADER_STEM "${SHADER_NAME}")
        endif()
        set(SHADER_SPV_VERSION)
        if(SHADER_NAME STREQUAL "sequence/gdn_chunk_and_step.comp" OR SHADER_NAME STREQUAL "gemm_coopmat.comp")
            # Specialize WorkgroupSize without requiring Vulkan maintenance4.
            set(SHADER_SPV_VERSION --target-spv=spv1.5)
        endif()
        set(SHADER_VARIANTS standard)
        if(SHADER_STEM MATCHES "^matmul/gemm_tensor_quant(_aligned|_wide|_glu)?$")
            list(APPEND SHADER_VARIANTS checked_fp16)
        elseif(SHADER_STEM STREQUAL "gemv_vec4.comp")
            list(APPEND SHADER_VARIANTS bf16_weights fp8_e4m3_weights fp8_e5m2_weights)
        elseif(SHADER_STEM STREQUAL "matmul/gemv_quant_k")
            list(APPEND SHADER_VARIANTS storage16 storage16_glu storage16_wide storage16_wide_glu)
        elseif(SHADER_STEM STREQUAL "matmul/gemv_kblock")
            list(APPEND SHADER_VARIANTS kblock_wide kblock_glu kblock_glu_wide)
        elseif(SHADER_STEM MATCHES "^matmul/(gemv_codec_dot|gemm_coopmat_quant|gemm_quant_prefill)$"
               AND PACKED_DOT_SHADER_RESULT EQUAL 0)
            list(APPEND SHADER_VARIANTS ptq_planes)
        elseif(SHADER_STEM STREQUAL "matmul/gemm_tensor_panel")
            list(APPEND SHADER_VARIANTS panel_classic panel_q5 panel_q6 panel_stream panel_q5_stream panel_q6_stream)
        elseif(SHADER_STEM STREQUAL "rmsnorm.comp")
            list(APPEND SHADER_VARIANTS norm_fp16)
        elseif(SHADER_STEM STREQUAL "swiglu.comp")
            list(APPEND SHADER_VARIANTS swiglu_fp16)
        endif()
        if(SHADER_STEM MATCHES "^sequence/(flash_attention_(decode|decode_packed|prefill|prefill_f16|prefill_tensor|prefill_khr)|rope_kv_append_batch|mla_absorb_and_cache)$|^epilogue/(gemma4_ops|store_token_row)$")
            list(APPEND SHADER_VARIANTS paged_kv)
        endif()
        if(SHADER_STEM MATCHES "^sequence/flash_attention_prefill_(f16|tensor|khr)$")
            # Same tiling source with native F16 loads or a specialized packed KV loader.
            list(APPEND SHADER_VARIANTS decoded_kv decoded_paged_kv)
        endif()
        foreach(SHADER_VARIANT IN LISTS SHADER_VARIANTS)
            set(SHADER_OUTPUT_STEM "${SHADER_STEM}")
            set(SHADER_DEFINE)
            if(SHADER_VARIANT STREQUAL "paged_kv")
                string(APPEND SHADER_OUTPUT_STEM "_paged")
                set(SHADER_DEFINE -DFUSIONRT_PAGED_KV)
            elseif(SHADER_VARIANT MATCHES "^decoded_(paged_)?kv$")
                string(APPEND SHADER_OUTPUT_STEM "_decoded")
                set(SHADER_DEFINE -DFUSIONRT_DECODE_KV_TILE)
                if(SHADER_VARIANT STREQUAL "decoded_paged_kv")
                    string(APPEND SHADER_OUTPUT_STEM "_paged")
                    list(APPEND SHADER_DEFINE -DFUSIONRT_PAGED_KV)
                endif()
            elseif(SHADER_VARIANT STREQUAL "checked_fp16")
                string(APPEND SHADER_OUTPUT_STEM "_checked_fp16")
                set(SHADER_DEFINE -DTENSOR_CHECKED_FP16)
            elseif(SHADER_VARIANT STREQUAL "bf16_weights")
                set(SHADER_OUTPUT_STEM "gemv_vec4_bf16")
                set(SHADER_DEFINE -DBF16_WEIGHTS)
            elseif(SHADER_VARIANT MATCHES "^fp8_(e4m3|e5m2)_weights$")
                set(SHADER_OUTPUT_STEM "gemv_vec4_fp8_${CMAKE_MATCH_1}")
                string(TOUPPER "${CMAKE_MATCH_1}" FP8_FORMAT)
                set(SHADER_DEFINE -DFP8_WEIGHTS -DFP8_${FP8_FORMAT}_WEIGHTS)
            elseif(SHADER_VARIANT STREQUAL "storage16")
                string(APPEND SHADER_OUTPUT_STEM "_storage16")
                set(SHADER_DEFINE -DGEMV_STORAGE16)
            elseif(SHADER_VARIANT STREQUAL "storage16_glu")
                string(APPEND SHADER_OUTPUT_STEM "_storage16_glu")
                set(SHADER_DEFINE -DGEMV_STORAGE16 -DFUSIONRT_GATED_GEMV)
            elseif(SHADER_VARIANT MATCHES "^storage16_wide(_glu)?$")
                string(APPEND SHADER_OUTPUT_STEM "_${SHADER_VARIANT}")
                set(SHADER_DEFINE -DGEMV_STORAGE16 -DFUSIONRT_WIDE_Q4_GEMV)
                if(SHADER_VARIANT STREQUAL "storage16_wide_glu")
                    list(APPEND SHADER_DEFINE -DFUSIONRT_GATED_GEMV)
                endif()
            elseif(SHADER_VARIANT STREQUAL "kblock_wide")
                string(APPEND SHADER_OUTPUT_STEM "_wide")
                set(SHADER_DEFINE -DKBLOCK_WIDE)
            elseif(SHADER_VARIANT STREQUAL "kblock_glu")
                string(APPEND SHADER_OUTPUT_STEM "_glu")
                set(SHADER_DEFINE -DFUSIONRT_GATED_GEMV)
            elseif(SHADER_VARIANT STREQUAL "kblock_glu_wide")
                string(APPEND SHADER_OUTPUT_STEM "_glu_wide")
                set(SHADER_DEFINE -DKBLOCK_WIDE -DFUSIONRT_GATED_GEMV)
            elseif(SHADER_VARIANT STREQUAL "ptq_planes")
                string(APPEND SHADER_OUTPUT_STEM "_ptq_planes")
                set(SHADER_DEFINE -DFUSIONRT_PTQ_PLANES)
            elseif(SHADER_VARIANT STREQUAL "panel_classic")
                string(APPEND SHADER_OUTPUT_STEM "_classic")
                set(SHADER_DEFINE -DTENSOR_PANEL_CLASSIC)
            elseif(SHADER_VARIANT STREQUAL "panel_q5")
                string(APPEND SHADER_OUTPUT_STEM "_q5")
                set(SHADER_DEFINE -DTENSOR_PANEL_Q5)
            elseif(SHADER_VARIANT STREQUAL "panel_q6")
                string(APPEND SHADER_OUTPUT_STEM "_q6")
                set(SHADER_DEFINE -DTENSOR_PANEL_Q6)
            elseif(SHADER_VARIANT STREQUAL "panel_stream")
                string(APPEND SHADER_OUTPUT_STEM "_stream")
                set(SHADER_DEFINE -DTENSOR_PANEL_STREAM)
            elseif(SHADER_VARIANT STREQUAL "panel_q5_stream")
                string(APPEND SHADER_OUTPUT_STEM "_q5_stream")
                set(SHADER_DEFINE -DTENSOR_PANEL_Q5 -DTENSOR_PANEL_STREAM)
            elseif(SHADER_VARIANT STREQUAL "panel_q6_stream")
                string(APPEND SHADER_OUTPUT_STEM "_q6_stream")
                set(SHADER_DEFINE -DTENSOR_PANEL_Q6 -DTENSOR_PANEL_STREAM)
            elseif(SHADER_VARIANT STREQUAL "norm_fp16")
                set(SHADER_OUTPUT_STEM "rmsnorm_fp16")
                set(SHADER_DEFINE -DFUSIONRT_NORM_FP16)
            elseif(SHADER_VARIANT STREQUAL "swiglu_fp16")
                set(SHADER_OUTPUT_STEM "swiglu_fp16")
                set(SHADER_DEFINE -DFUSIONRT_SWIGLU_FP16)
            endif()
            set(SHADER_SPV "${SHADER_BIN_DIR}/${SHADER_OUTPUT_STEM}.spv")
            set(SHADER_DEPFILE "${SHADER_INCLUDE_DIR}/${SHADER_OUTPUT_STEM}.d")
            get_filename_component(SHADER_OUTPUT_DIR "${SHADER_SPV}" DIRECTORY)
            get_filename_component(SHADER_DEPFILE_DIR "${SHADER_DEPFILE}" DIRECTORY)
            add_custom_command(
                OUTPUT "${SHADER_SPV}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${SHADER_OUTPUT_DIR}" "${SHADER_DEPFILE_DIR}"
                COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 ${SHADER_SPV_VERSION} ${SHADER_DEFINE} -O
                    -I "${SHADER_INCLUDE_DIR}" -MD -MF "${SHADER_DEPFILE}" "${SHADER_SRC}" -o "${SHADER_SPV}"
                DEPENDS "${SHADER_SRC}"
                DEPFILE "${SHADER_DEPFILE}"
                COMMENT "Compiling Vulkan shader ${SHADER_OUTPUT_STEM}"
                VERBATIM
            )
            list(APPEND SHADER_SPV_OUTPUTS "${SHADER_SPV}")
        endforeach()
    endforeach()

    add_custom_target(fusionrt_shaders ALL DEPENDS ${SHADER_SPV_OUTPUTS})
    list(APPEND FUSIONRT_SOURCES
        src/models/vulkan_weights.cpp
        src/models/vulkan_session.cpp
        src/models/vulkan_executor.cpp
        src/models/vulkan_dispatch.cpp
        src/models/vulkan_vision.cpp
        src/vulkan/vulkan_backend.cpp
        src/vulkan/vulkan_transfer.cpp
        src/vulkan/vulkan_ops.cpp
    )
endif()

add_library(fusionrt_core STATIC ${FUSIONRT_SOURCES})
target_link_libraries(fusionrt_core PUBLIC fusionrt_ops)

if((MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64") OR
   (NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$"))
    target_sources(fusionrt_core PRIVATE src/io/nvfp4_avx2.cpp)
    set_property(SOURCE src/io/safetensors.cpp APPEND PROPERTY COMPILE_DEFINITIONS FUSIONRT_NVFP4_ENCODER_AVX2)
    if(MSVC)
        set_source_files_properties(src/io/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(src/io/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
    endif()
endif()

target_compile_definitions(fusionrt_core PUBLIC
    FUSIONRT_VERSION="0.2.0"
)

if(FUSIONRT_ENABLE_CUDA AND WIN32)
    target_link_libraries(fusionrt_core PRIVATE dxgi)
endif()

if(WIN32)
    target_link_libraries(fusionrt_core PRIVATE ws2_32 windowscodecs ole32)
endif()

if(FUSIONRT_ENABLE_VULKAN)
    add_dependencies(fusionrt_core fusionrt_shaders)
    target_compile_definitions(fusionrt_core PUBLIC FUSIONRT_ENABLE_VULKAN=1)
    if(COOPMAT2_SHADER_RESULT EQUAL 0)
        target_compile_definitions(fusionrt_core PRIVATE FUSIONRT_VULKAN_COOPMAT2=1)
        if(BFLOAT16_SHADER_RESULT EQUAL 0)
            set_property(SOURCE src/vulkan/vulkan_backend.cpp src/vulkan/vulkan_ops.cpp
                APPEND PROPERTY COMPILE_DEFINITIONS FUSIONRT_VULKAN_BFLOAT16=1)
        endif()
    endif()
    if(PACKED_DOT_SHADER_RESULT EQUAL 0)
        target_compile_definitions(fusionrt_core PRIVATE FUSIONRT_VULKAN_PACKED_DOT=1)
    endif()
    target_link_libraries(fusionrt_core PUBLIC Vulkan::Vulkan)
endif()

if(FUSIONRT_BUILD_CLI)
    add_executable(fusionrt src/cli/main.cpp)
    target_link_libraries(fusionrt PRIVATE fusionrt_core)
    if(FUSIONRT_BUILD_DASHBOARD)
        find_program(FUSIONRT_NPM NAMES npm.cmd npm REQUIRED)
        # Stage independently of the link step: UI-only changes must reach serve too.
        add_custom_target(fusionrt_dashboard
            COMMAND "${FUSIONRT_NPM}" run dashboard
            COMMAND "${CMAKE_COMMAND}" -E copy_directory
                "${CMAKE_CURRENT_SOURCE_DIR}/webui/build/dashboard" "$<TARGET_FILE_DIR:fusionrt>/dashboard"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/webui"
            VERBATIM)
        add_dependencies(fusionrt fusionrt_dashboard)
    endif()
    if(FUSIONRT_ENABLE_VULKAN)
        add_custom_command(TARGET fusionrt POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_BIN_DIR}" "$<TARGET_FILE_DIR:fusionrt>/shaders"
        )
    endif()
endif()

if(FUSIONRT_BUILD_TESTS)
    enable_testing()
    if(FUSIONRT_ENABLE_VULKAN AND SPIRV_VAL_EXECUTABLE)
        foreach(SHADER_SPV IN LISTS SHADER_SPV_OUTPUTS)
            file(RELATIVE_PATH SHADER_TEST_NAME "${SHADER_BIN_DIR}" "${SHADER_SPV}")
            add_test(NAME "fusionrt_spirv_${SHADER_TEST_NAME}"
                COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${SHADER_SPV}")
            set_tests_properties("fusionrt_spirv_${SHADER_TEST_NAME}" PROPERTIES LABELS "cpu;shader")
        endforeach()
    endif()
    # Standalone planner tests never link a backend or initialize a device.
    add_executable(fusionrt_fit_tests tests/test_fit_offload.cpp src/core/host_memory.cpp)
    target_include_directories(fusionrt_fit_tests PRIVATE include)
    add_test(NAME fusionrt_fit_cpu COMMAND fusionrt_fit_tests)
    set_tests_properties(fusionrt_fit_cpu PROPERTIES LABELS cpu)

    add_executable(fusionrt_serve_tests tests/test_serve_cb.cpp)
    target_include_directories(fusionrt_serve_tests PRIVATE src/server)
    target_link_libraries(fusionrt_serve_tests PRIVATE fusionrt_core)
    add_test(NAME fusionrt_serve_cpu COMMAND fusionrt_serve_tests)
    set_tests_properties(fusionrt_serve_cpu PROPERTIES LABELS cpu TIMEOUT 35)

    add_executable(fusionrt_cpu_moe_tests tests/test_cpu_moe_repack.cpp)
    target_link_libraries(fusionrt_cpu_moe_tests PRIVATE fusionrt_ops)
    add_test(NAME fusionrt_moe_cpu COMMAND fusionrt_cpu_moe_tests)
    set_tests_properties(fusionrt_moe_cpu PROPERTIES LABELS cpu)

    if(FUSIONRT_ENABLE_CUDA)
        add_executable(fusionrt_bench_cuda_iq EXCLUDE_FROM_ALL tests/bench_cuda_iq.cpp)
        target_link_libraries(fusionrt_bench_cuda_iq PRIVATE fusionrt_ops)

        add_executable(fusionrt_fused_decode_tests tests/test_fused_decode_cuda.cpp)
        target_include_directories(fusionrt_fused_decode_tests PRIVATE src/models)
        target_link_libraries(fusionrt_fused_decode_tests PRIVATE fusionrt_core)
        add_test(NAME fusionrt_cuda_fused_decode COMMAND fusionrt_fused_decode_tests)
        set_tests_properties(fusionrt_cuda_fused_decode PROPERTIES LABELS gpu TIMEOUT 180)
        if(FUSIONRT_CUDA_JIT_SOURCES)
            add_executable(fusionrt_gemv_screen EXCLUDE_FROM_ALL src/bench/gemv_screen.cpp)
            target_include_directories(fusionrt_gemv_screen PRIVATE src)
            target_link_libraries(fusionrt_gemv_screen PRIVATE fusionrt_core)

            add_executable(fusionrt_nvrtc_jit_tests tests/test_nvrtc_jit_cuda.cpp)
            target_include_directories(fusionrt_nvrtc_jit_tests PRIVATE src)
            target_link_libraries(fusionrt_nvrtc_jit_tests PRIVATE fusionrt_core)
            add_test(NAME fusionrt_cuda_nvrtc_jit COMMAND fusionrt_nvrtc_jit_tests
                "${CMAKE_CURRENT_BINARY_DIR}/v2-stage3-logs")
            set_tests_properties(fusionrt_cuda_nvrtc_jit PROPERTIES LABELS gpu TIMEOUT 180)
            add_executable(test_megakernel_cuda tests/test_megakernel_cuda.cpp)
            target_include_directories(test_megakernel_cuda PRIVATE src)
            target_link_libraries(test_megakernel_cuda PRIVATE fusionrt_core)
            add_test(NAME fusionrt_cuda_megakernel COMMAND test_megakernel_cuda
                "${CMAKE_CURRENT_BINARY_DIR}/v2-stage4-logs" parity)
            add_test(NAME fusionrt_cuda_megakernel_warm COMMAND test_megakernel_cuda
                "${CMAKE_CURRENT_BINARY_DIR}/v2-stage4-logs" warm)
            set_tests_properties(fusionrt_cuda_megakernel fusionrt_cuda_megakernel_warm
                PROPERTIES LABELS gpu TIMEOUT 180 SKIP_RETURN_CODE 77)
            set_tests_properties(fusionrt_cuda_megakernel PROPERTIES FIXTURES_SETUP megakernel_cubin)
            set_tests_properties(fusionrt_cuda_megakernel_warm PROPERTIES FIXTURES_REQUIRED megakernel_cubin)
        endif()

        add_executable(fusionrt_attention_tests tests/test_attention_noncausal.cpp)
        target_link_libraries(fusionrt_attention_tests PRIVATE fusionrt_ops)
        add_test(NAME fusionrt_cuda_attention_noncausal COMMAND fusionrt_attention_tests)
        set_tests_properties(fusionrt_cuda_attention_noncausal PROPERTIES LABELS gpu TIMEOUT 180 SKIP_RETURN_CODE 77)

        add_executable(fusionrt_tq3_kv_tests tests/test_tq3_kv_cuda.cpp)
        target_include_directories(fusionrt_tq3_kv_tests PRIVATE src)
        target_link_libraries(fusionrt_tq3_kv_tests PRIVATE fusionrt_core)
        add_test(NAME fusionrt_cuda_tq3_kv COMMAND fusionrt_tq3_kv_tests)
        set_tests_properties(fusionrt_cuda_tq3_kv PROPERTIES LABELS gpu TIMEOUT 180)
    endif()

    add_executable(fusionrt_elastic_nvme_tests tests/test_elastic_nvme_tier.cpp)
    target_include_directories(fusionrt_elastic_nvme_tests PRIVATE src)
    target_link_libraries(fusionrt_elastic_nvme_tests PRIVATE fusionrt_core)
    add_test(NAME fusionrt_elastic_nvme_tier COMMAND fusionrt_elastic_nvme_tests)
    if(FUSIONRT_ENABLE_CUDA)
        set_tests_properties(fusionrt_elastic_nvme_tier PROPERTIES LABELS gpu TIMEOUT 180)
    else()
        set_tests_properties(fusionrt_elastic_nvme_tier PROPERTIES LABELS cpu TIMEOUT 180)
    endif()

    add_executable(fusionrt_tests
        tests/test_main.cpp
        tests/test_quant_codecs.cpp
        tests/test_kernels_cuda.cpp
        tests/test_dense_upload_cuda.cpp
        tests/test_mmq_gated_cuda.cpp
        tests/test_models_moe.cpp
        tests/test_model_state.cpp
        tests/test_block_diffusion.cpp
        tests/test_loop_transformer.cpp
        tests/test_agent_protocols.cpp
        tests/test_spec_and_protocols.cpp
        tests/test_sam_draft.cpp
        tests/test_wave1.cpp
        tests/test_dit_ops.cpp
        tests/test_nvfp4_ops.cpp
    )
    target_include_directories(fusionrt_tests PRIVATE src/server)
    target_link_libraries(fusionrt_tests PRIVATE fusionrt_core)
    if(FUSIONRT_ENABLE_VULKAN)
        add_custom_command(TARGET fusionrt_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_BIN_DIR}" "$<TARGET_FILE_DIR:fusionrt_tests>/shaders"
        )
    endif()
    add_test(NAME fusionrt_cpp_suite COMMAND fusionrt_tests)
    if(FUSIONRT_ENABLE_CUDA OR FUSIONRT_ENABLE_VULKAN)
        set_tests_properties(fusionrt_cpp_suite PROPERTIES LABELS gpu TIMEOUT 300)
    else()
        set_tests_properties(fusionrt_cpp_suite PROPERTIES LABELS cpu TIMEOUT 300)
    endif()
    if(FUSIONRT_ENABLE_CUDA)
        add_test(NAME fusionrt_cuda_session_slots COMMAND fusionrt_tests --cuda-session-slots)
        set_tests_properties(fusionrt_cuda_session_slots PROPERTIES LABELS gpu TIMEOUT 180)
        add_test(NAME fusionrt_qwen4exp_ops COMMAND fusionrt_tests --qwen4exp-ops)
        set_tests_properties(fusionrt_qwen4exp_ops PROPERTIES LABELS gpu RUN_SERIAL TRUE TIMEOUT 180)
    endif()
    if(FUSIONRT_ENABLE_VULKAN)
        add_test(NAME fusionrt_vulkan_q4k_int8 COMMAND fusionrt_tests --vulkan-q4k-int8)
        set_tests_properties(fusionrt_vulkan_q4k_int8 PROPERTIES LABELS gpu RUN_SERIAL TRUE TIMEOUT 180)
        add_test(NAME fusionrt_vulkan_moe_store COMMAND fusionrt_tests --vulkan-moe-store)
        set_tests_properties(fusionrt_vulkan_moe_store PROPERTIES LABELS gpu RUN_SERIAL TRUE TIMEOUT 180)
        add_test(NAME fusionrt_vulkan_moe_prefill COMMAND fusionrt_tests --vulkan-moe-prefill)
        set_tests_properties(fusionrt_vulkan_moe_prefill PROPERTIES LABELS gpu RUN_SERIAL TRUE TIMEOUT 180)
    endif()
endif()
