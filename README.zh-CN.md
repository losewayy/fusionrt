# fusionrt

面向单卡消费级显存的 C++20 / CUDA / Vulkan 大语言模型推理引擎。

[English](README.md) | 简体中文

`fusionrt` 专注在单张消费级显卡（主力在 12 GB RTX 5070 Ti Laptop GPU 上验证）上直接运行稀疏 MoE、GatedDeltaNet 混合注意力、多模态视觉与超长上下文模型——无需把上游 GGUF 或 Hugging Face Safetensors（`FP16`、`BF16`、`FP8`、`NVFP4`）转写成专有打包格式，也能把 35B MoE 模型与 256K 上下文装进 12 GB 显存流畅推理。

## 核心能力

- **原权重直读，零格式转换**：原生支持 `21+` 种 GGUF 量化格式（`Q4_K`、`Q6_K`、`Q8_0`、`IQ*`、`MXFP4`、`PTQ1_0`、`NVFP4` 等）及 Hugging Face Safetensors 目录（`FP16`、`BF16`、`FP8` 及 ModelOpt / compressed-tensors `NVFP4`）。非常见量化统一走 `IntegerWeightBasis` + `Q8ActivationSpec` 契约，一套核函数思路同时覆盖 CUDA MMQ D4、CPU AVX2/AVX-512 与 GLSL `WeightSample`。
- **实测硬件画像驱动调度**：接入 `inferpeak` 生成的硬件画像（`cost_model.h`），统筹按需分页 KV（`F32`、`F16`、`BF16`、`Q8_0`、`FP8`、`K8V4`、`K4V4`）、空闲槽位锁页内存换出、热 GPU / 冷 CPU MoE 专家分层（`moe_residency.h`）、CUDA Graph 解码捕获，以及 WDDM 显存余量感知的 `--fit` 自动分层流式卸载。
- **连续合批、投机解码与完整协议层**：支持融合多槽连续合批（`serve --slots N`）、写时复制前缀复用、多种投机路径（`--spec-ngram`、`--draft-model`、原生 `--spec-mtp`）、多模态视觉输入（`--mmproj` / `--image`）、Clover 块扩散（`--block-diffusion`）、JSON 文法约束与 OpenAI / Anthropic 兼容 HTTP 服务（`/v1/completions`、`/v1/chat/completions`、`/v1/responses`、`/v1/messages`）。
- **独立可复用算子库（`fusionrt_ops`）**：`src/cuda/` 下的量化线性核、`NVFP4` 算子与 [非因果注意力](docs/NONCAUSAL_ATTENTION.md) 可作为静态库脱离 LLM 调度独立链接，供 `ComfyUI-FusionRT` 等扩展直接复用。完整参数见 [命令行与自动调度指南](docs/CLI_GUIDE.md)。

## 快速上手

### 编译构建

需要 CMake 3.24+ 与 C++20 编译器；CUDA（`sm_80`–`sm_120`，Toolkit 12.0+；`sm_120` NVFP4 需 12.8+）与 Vulkan（`VULKAN_SDK` + `glslc`）为可选项。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

多架构 CUDA 联合编译（`sm_80` 至 `sm_120`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFUSIONRT_ENABLE_CUDA=ON -DFUSIONRT_ENABLE_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build -j
```

### 运行与启动服务

```bash
# 查看模型层分布、量化格式与预算分配
./build/fusionrt inspect --model /path/to/model.gguf

# 单次运行（自动分层 + K8V4 量化 KV）
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64

# 启动 OpenAI / Anthropic 兼容本地服务（开启前缀缓存与连续合批）
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768

# 运行 Clover 块扩散模式
./build/fusionrt run --model /path/to/clover.gguf --block-diffusion --chatml --prompt "What is photosynthesis?" --steps 64
```

使用 CUDA 12.9+ 为 `sm_120` 编译时，设置 `FUSIONRT_MXFP4_NATIVE=1` 可在 MXFP4 预填投影中启用原生 FP4 MMA；裁减版 Clover GGUF 需将配套的 `bd_gdn_conv_right_weight.safetensors` 与 `bd_gdn_softmax_scalars.safetensors` 置于模型同级目录。

## 实测表现（RTX 5070 Ti Laptop，12 GB）

以下成绩于 Windows 11（AMD Ryzen 9 8945HX、32 GB DDR5-5600、RTX 5070 Ti Laptop 12 GB、驱动 621.47）在单进程独占显卡、零前缀复用口径下采集。显存峰值为 NVML 全卡 `used` 采样（含桌面占用），主机内存为 Windows `PeakWorkingSetSize`。

### Qwen4-35B-A3B 四引擎横评（CUDA，`tok/s`）

| 引擎 | 16K | 64K | 128K | 256K | Conv | Struct | Prose | 显存峰值 MiB | 主机 RSS 峰值 MiB | 权重格式与配置 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FusionRT (NVFP4) | 3,409.6 | 3,291.7 | 3,051.4 | 2,612.3 | 102.79 | 104.63 | 99.14 | 11,749 | 22,456 | RadixArk NVFP4 原读（`Q8_0` KV） |
| FusionRT (GGUF) | 2,232.4 | 2,251.0 | 2,054.5 | 1,856.6 | 90.58 | 89.24 | 88.40 | 11,383 | 21,648 | 分片 `UD-Q4_K_M` GGUF 原读（`Q8_0` KV） |
| llama.cpp (`b13070`) | 1,639.55 | 1,394.00 | 1,308.51 | 1,079.73 | 50.25 | 51.15 | 50.70 | 12,032 | 22,537 | 同一分片 `UD-Q4_K_M` GGUF（`Q8_0` KV） |
| Basalt (`v0.7.1`) | 6,166.82 | 4,697.25 | 6,054.11 | 5,824.39 | 128.30 | 109.73 | 115.47 | 12,146 | 21,342 | 预打包 `NVFP4.basalt`（`int8` KV，`--spec 8`） |
| Strata (`q4-lite 0.1.77`) | 2,982.98 | 2,878.75 | 2,750.42 | 2,420.95 | 115.51 | 114.55 | 115.06 | 11,928 | 16,211 | `Compact.strata` + `PLE-Q4.gguf`（`int8` KV，`--spec 0`） |

- **同 GGUF 对比 llama.cpp**：直接读取同一套分片 `UD-Q4_K_M` GGUF 时，FusionRT 三域 Decode 达到 `llama.cpp b13070` 的 **1.80× / 1.74× / 1.74×**（`90.58 / 89.24 / 88.40` vs `50.25 / 51.15 / 50.70 tok/s`），256K 预填快 **1.72×**（`1,856.6` vs `1,079.73 tok/s`）。
- **跨格式精度与取舍边界**：FusionRT 直接加载上游 RadixArk NVFP4 权重配合 `Q8_0` KV（相对 BF16 属于有损量化，并非绝对无损）。Basalt 依托专有 `.basalt` 重排专家、低精度 dense/HC 路径及 Decode 阶段 `--spec 8` MTP，在 256K 预填（`5,824.39 tok/s`）与 Conv/Prose 解码保持明显领先；Strata 采用 `Compact` 混合量化 + Q4 PLE 在 GGUF 解码一线稳定在 `115 tok/s` 左右，而 FusionRT NVFP4 在 64K–256K 长文本预填上超越了 Strata q4-lite。

### 13 套本机模型矩阵对比 `llama.cpp b13070`（`pp512 / tg192 / 全卡峰值 MiB`）

Vulkan 测试固定加载 `nv-vk64.json`，确保选中 RTX 5070 Ti 独显而非核显。

| 模型 / 权重 | FusionRT CUDA | FusionRT Vulkan | llama.cpp CUDA | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B Preview · `AD-IQ3_S/IQ3_XXS` | 1,049.12 / 80.22 / 11,224 | OOM | 933.97 / 79.81 / 11,441 | 95.88 / 48.18 / 11,031 |
| Gemma 4 E2B IT · `Q4_K_M` | 23,542.12 / 260.79 / 5,162 | 6,148.77 / 125.48 / 5,054 | 21,999.08 / 237.89 / 3,523 | 23,151.76 / 207.48 / 3,386 |
| Gemma 4 E4B IT · `Q4_K_M` | 10,284.00 / 157.45 / 6,652 | 3,711.24 / 81.63 / 6,529 | 9,644.86 / 135.93 / 5,111 | 9,678.93 / 130.17 / 4,983 |
| Qwen3-0.6B · `Q4_K_M` | 43,714.54 / 756.66 / 2,326 | 21,688.62 / 411.29 / 2,125 | 32,543.59 / 617.49 / 2,965 | 33,971.49 / 499.93 / 2,881 |
| Qwen3-0.6B · `Q6_K` | 36,027.51 / 644.73 / 2,440 | 20,385.35 / 371.97 / 2,215 | 27,446.40 / 539.33 / 3,059 | 30,523.97 / 490.39 / 2,974 |
| Qwen3.5-2B · `Q4_K_M` | 17,036.14 / 358.81 / 3,142 | 不支持 | 15,629.91 / 307.38 / 3,223 | 15,169.38 / 262.55 / 3,161 |
| Qwen3.5-2B · `Q6_K` | 14,467.65 / 296.41 / 3,480 | 不支持 | 13,998.86 / 278.19 / 3,501 | 14,635.32 / 248.89 / 3,437 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 16,497.42 / 338.68 / 3,230 | 不支持 | 15,836.98 / 304.98 / 3,379 | 15,491.40 / 258.31 / 3,217 |
| Qwen3.8-27B CRACK · `IQ2_M` | 1,001.52 / 40.12 / 11,618 | 不支持 | 1,033.87 / 38.15 / 11,121 | 109.94 / 28.62 / 10,635 |
| Qwen3VL-4B Instruct · `Q4_K_M` | 7,455.49 / 200.36 / 4,368 | 不支持 | 8,014.79 / 168.34 / 5,309 | 7,398.07 / 165.29 / 5,765 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 370.42 / 83.56 / 11,383 | 不支持 | 495.45 / 49.35 / 10,921 | 264.93 / 29.46 / 11,383 |
| Qwen4-35B-A3B · `NVFP4` | 268.03 / 101.35 / 11,749 | 不支持 | 不支持 | 不支持 |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,482.95 / 75.11 / 8,626 | 不支持 | 不支持 | 不支持 |

当前短板与兼容范围：
- **短提示词 `pp512`**：FusionRT CUDA 在双方共同支持的全部 11 套模型上 Decode 均领先，但在 `pp512` 上 `Qwen4 UD-Q4_K_M`（`370.42` vs `495.45`）、`Qwen3VL-4B`（`7,455.49` vs `8,014.79`）与 `CRACK IQ2_M`（`1,001.52` vs `1,033.87`）仍低于 `llama.cpp`。
- **Vulkan 后端边界**：小模型（`Gemma 4`、`Qwen3-0.6B`）显著慢于 `llama.cpp Vulkan`；`Clover` 触发 scratch 显存不足 OOM；`Qwen4` 明确限定 CUDA，部分 `M-RoPE` 变体（`Qwen3.5`、`Qwen3VL`、`CRACK`、`Bonsai`）尚未在 Vulkan 下开放。
- **单卡定位与格式差异**：专注单卡调度，不提供多卡张量/流水线并行；`llama.cpp b13070` 当前无法打开 `Bonsai PTQ1_0`（`ggml type 143`）与原始 `NVFP4` Safetensors 目录。

## 模块结构

- `src/io/`：GGUF / Safetensors 读取器、分词器与静态图像解码器（PNG / BMP / PPM / PGM）。
- `src/core/`：张量内存池、`IntegerWeightBasis`、计算图 IR、采样器、`inferpeak` 成本模型与 AVX2/AVX-512 CPU MoE 执行器。
- `src/cuda/`：按 `matmul/`、`sequence/`、`epilogue/` 组织的 CUDA 算子模块（独立产出 `fusionrt_ops`）。
- `src/vulkan/`：Vulkan 运行时与 `shaders/` GLSL 计算着色器。
- `src/models/`：权重切分、分页 KV/GDN 会话管理、CUDA Graph / IR 执行器、Clover 加载器与运行时调度。
- `src/server/`、`src/cli/`、`src/bench/`：HTTP 服务端、命令行入口与基准测试工具。

## 生态项目

- [inferpeak](https://github.com/losewayy/inferpeak)：跨后端硬件显存带宽、缓存拐点与算力画像工具，导出 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT)：基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散加速扩展。
- [fusionrt-ui](https://github.com/losewayy/fusionrt-ui)：精密仪器风本地控制台、实时示波器监控与 Go 单文件启动器。
- [kernprobe](https://github.com/losewayy/kernprobe)：差分数值检验与算子 Roofline 分析工具。

## License

MIT（见 [LICENSE](LICENSE)）
