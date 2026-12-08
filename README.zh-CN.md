# fusionrt

实验性的 C++20 / CUDA / Vulkan 大语言模型推理引擎（WIP）。

[English](README.md) | 简体中文

这是一个聚焦单卡显存量化核函数、分页 KV 缓存与硬件成本模型调度的个人研究项目，主要在 RTX 5070 Ti Laptop（`sm_120`）上测试验证。目前仍在持续开发中，不作为开箱即用的生产替代方案。

CLI 会在适用时自动选择硬件画像、配套视觉投影、CUDA Graph 和 CUDA `--fit` 分层，默认值与覆盖方式见 [参数与自动调度说明书](docs/CLI_GUIDE.md)。CUDA 对兼容请求支持融合连续合批，服务端提供前缀缓存、思维链回传、思考预算和压缩保底。Vulkan 支持协作矩阵预填及七种 KV 格式，具体可用范围和互斥条件见说明书。

## 关联项目（均处于 WIP 开发阶段）

- inferpeak：硬件显存带宽、缓存层级与计算吞吐测试工具，导出 `device_profile.json`。
- kernprobe：差分数值校验、跨引擎对拍与算子 Roofline 分析工具。
- ComfyUI-FusionRT：基于 `fusionrt_ops` 算子库的 ComfyUI 低比特量化与 `NVFP4` DiT 扩展节点。
- `fusionrt-ui`（`fusionrt-web`）：直接请求 `fusionrt serve` 的纯静态本地 Web 对话前端。

## 架构与实现

项目聚焦单卡消费级显存环境，主要围绕这几处结构实现：

- **权重解包与矩阵乘解耦**：不为每种量化格式单独维护一套完整的 CUDA / CPU 乘加与激活流水线。除了少数高频格式（`Q4_0`、`Q8_0`、`Q2_K`、`Q4_K`、`Q5_K`、`Q6_K` 与 `Q4_1`）保留调优路径外，其余格式统一通过 `IntegerWeightBasis` / `WeightCodec` 拆成标准整数元素与缩放/偏移，再由 `Q8ActivationSpec` 显式约定激活排布与分组求和编码，复用到 CUDA MMQ D4、CPU AVX2 和 GLSL `WeightSample` 流水线上。新增格式时不必重写一遍各后端矩阵乘。
- **按实测硬件参数调度**：不依赖单纯手填固定卸载层数来切分模型，而是用 `inferpeak` 测出的真实设备带宽、L2 拐点与计算吞吐（`device_profile.json`）驱动 `cost_model.h`，结合按需增长的分页 KV、锁页内存换出以及热 GPU / 冷 CPU MoE 专家分层（`moe_residency.h`）在可用显存边界内分配计算与存储。
- **算子库可脱离推理循环独立链接（`fusionrt_ops`）**：`src/cuda/` 下的核函数按 `matmul/`、`sequence/`、`epilogue/` 拆层，并独立编成静态库，不与模型会话调度绑死，因此 `ComfyUI-FusionRT` 等外部宿主可以直接链接它的紧致量化线性核与 `NVFP4` 转换路径。

## 实测对比

2026-12-08 在 Windows 11 专业版（26200）、AMD Ryzen 9 8945HX、2×16 GiB DDR5-5600、RTX 5070 Ti Laptop GPU（`sm_120`，12 GB 物理显存，驱动 621.47）上单进程独占实测。

- **FusionRT**：Qwen4 16K–256K、三域 Decode 与 Qwen4 `bench-model` 补测为本地 `main` `4bae0b6`，Qwen4 4K/8K `--ubatch 16384` 基线与其余 11 套 `bench-model` 模型为本地 `main` `44aff7d`（MSVC + CUDA 13.4 + Vulkan SDK Release，`CMAKE_CUDA_ARCHITECTURES=120-real`）。
- **Basalt**：官方 Windows x64 `v0.7.1`（`7f065b409b`），本机 `Qwen4-35B-A3B-NVFP4.basalt`。
- **Strata**：官方 `v0.2.29`（`3f72fa2`）包内 `strata-q4-lite` CUDA 13 `0.1.77`（`84b1e8307f54`），本机 `Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf`（`--spec 0`）。
- **llama.cpp**：官方 Windows 发行版 `b13070`（`b40e0def7`），CUDA 13.5 / Vulkan 包。

### Qwen4-35B-A3B 四引擎横评（CUDA）

吞吐单位为 `tok/s`，均禁用前缀复用。显存为 NVML 采样全卡峰值（`MiB`，含桌面 WDDM 占用），主机内存为 Windows `PeakWorkingSetSize`（`MiB`）。

| 引擎 | 4K | 8K | 16K | 64K | 128K | 256K | Conv | Struct | Prose | 显存峰值 MiB | 主机 RSS 峰值 MiB | 格式 / 权重 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FusionRT (`4bae0b6`) | — | — | 3,409.6 | 3,291.7 | 3,051.4 | 2,612.3 | 102.79 | 104.63 | 99.14 | 11,749 | 22,456 | RadixArk NVFP4 Safetensors 原读（`Q8_0` KV） |
| FusionRT (`4bae0b6`) | — | — | 2,232.4 | 2,251.0 | 2,054.5 | 1,856.6 | 90.58 | 89.24 | 88.40 | 11,383 | 21,648 | 分片 `UD-Q4_K_M` GGUF 原读（`Q8_0` KV） |
| FusionRT (`44aff7d` 基线) | 3,625.84 | 4,054.94 | 4,038.26 | 3,089.75 | 2,283.59 | 1,423.51 | 86.78 | 93.85 | 104.65 | 11,672 | 23,351 | RadixArk NVFP4 Safetensors 原读（`Q8_0` KV） |
| FusionRT (`44aff7d` 基线) | 3,001.85 | 3,709.16 | 3,163.77 | 2,542.39 | 1,962.28 | 1,295.47 | 83.05 | 82.92 | 85.97 | 11,627 | 23,305 | 分片 `UD-Q4_K_M` GGUF 原读（`Q8_0` KV） |
| llama.cpp (`b13070`) | 1,263.24 | 1,608.88 | 1,639.55 | 1,394.00 | 1,308.51 | 1,079.73 | 50.25 | 51.15 | 50.70 | 12,032 | 22,537 | 同一分片 `UD-Q4_K_M` GGUF（`Q8_0` KV） |
| Basalt (`v0.7.1`) | 4,428.59 | 4,889.29 | 6,166.82 | 4,697.25 | 6,054.11 | 5,824.39 | 128.30 | 109.73 | 115.47 | 12,146 | 21,342 | 预打包 `NVFP4.basalt`（`int8` KV） |
| Strata (`q4-lite 0.1.77`) | 2,987.38 | 2,984.23 | 2,982.98 | 2,878.75 | 2,750.42 | 2,420.95 | 115.51 | 114.55 | 115.06 | 11,928 | 16,211 | `Compact.strata` + `PLE-Q4.gguf`（`int8` KV） |

权重格式、量化与精度边界说明：

- **测试口径**：`44aff7d` 的 4K–256K 使用 `bench-real --ubatch 16384 --decode-tokens 8` 首遍 `prefill_tok_s`。`4bae0b6` 的 16K–256K 使用 `bench-real --decode-tokens 1 --graph` 默认 ubatch 下重置状态无前缀命中的第二遍（warm kernel、零前缀复用）Prefill 吞吐（冷进程首遍 256K `prefill_tok_s` 亦分别为 `2,575.35` 与 `1,893.10 tok/s`），显存与 RSS 峰值取自同版本 `bench-model`。
- **同 GGUF 对比 llama.cpp**：直接读取同一套分片 `UD-Q4_K_M` GGUF 时，FusionRT（`4bae0b6`）三域 Decode（`90.58 / 89.24 / 88.40 tok/s`）为 `llama.cpp b13070`（`50.25 / 51.15 / 50.70 tok/s`）的 **1.80× / 1.74× / 1.74×**，256K Prefill 快 **1.72×**（`1,856.6` vs `1,079.73 tok/s`）。同一权重文件仍不代表聊天模板与 KV 实现逐 token 等价。
- **跨格式精度差异（不隐瞒短板）**：Basalt 使用专用 `.basalt` 包（重排专家、低精度 dense/HC、量化 PLE，且 Decode 启用 `--spec 8` MTP），仍是 256K Prefill（`5,824.39 tok/s`）与 Conv/Prose Decode 最快的引擎；Strata 使用 `Compact` 混合低比特量化 + `Q4` PLE，Decode 稳定在 `115 tok/s` 一线。FusionRT 直接原读 RadixArk NVFP4 并配合 `Q8_0` KV（相对 BF16 已有量化，并非绝对无损），在 64K–256K Prefill 上（`3,291.7 / 3,051.4 / 2,612.3 tok/s`）超过 Strata q4-lite，但长文本绝对吞吐仍低于 Basalt 低精度专有路径。

### 本机 13 套文本模型对比 `llama.cpp b13070`（`pp512 / tg192`）

单元格依次为 **pp512 tok/s / tg192 tok/s / NVML 全卡峰值 MiB**（FusionRT `bench-model` 取中位数，`llama-bench` 取两次平均）。Vulkan 测试固定 NVIDIA `nv-vk64.json` 以免误选核显。Qwen4 行于 `4bae0b6` 实测，其余 11 套模型于 `44aff7d` 实测。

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

短板与覆盖边界说明：

- FusionRT CUDA 在双方共同支持的全部 11 套模型上 Decode 均高于 `llama.cpp b13070`，但在短提示词 `pp512` 上，`Qwen4 UD-Q4_K_M`（`370.42` vs `495.45`）、`Qwen3VL-4B`（`7,455.49` vs `8,014.79`）与 `Qwen3.8-27B CRACK IQ2_M`（`1,001.52` vs `1,033.87`）仍落后。
- FusionRT Vulkan 在小模型（`Gemma 4 E2B/E4B`、`Qwen3-0.6B`）显著慢于 `llama.cpp Vulkan`，`Clover` 触发 scratch 显存不足 OOM，`Qwen4` 明确要求 CUDA，测试的 `Qwen3.5`、`Qwen3VL`、`CRACK` 与 `Bonsai` 变体目前受限于 Vulkan 后端 MRoPE 支持。
- `llama.cpp b13070` 不支持本机 `Bonsai PTQ1_0`（`ggml type 143`）与原始 `NVFP4` Safetensors 目录。

### Vulkan KV 缓存

FusionRT `91e51d1`，NVIDIA Vulkan 设备，Qwen3-0.6B Q4_K_M，pp512 / tg64。在硬件和头维满足条件时，Vulkan 分块预填支持全部七种格式。

| KV | 预填 tok/s | 解码 tok/s |
| :--- | ---: | ---: |
| F32 | 20175.95 | 494.08 |
| F16 | 20187.78 | 468.81 |
| BF16 | 19315.65 | 452.58 |
| FP8 | 17562.51 | 413.38 |
| Q8_0 | 17384.11 | 483.16 |
| K8V4 | 17070.55 | 465.95 |
| K4V4 | 17325.86 | 479.71 |

### HTTP 连续合批

FusionRT `91e51d1`，Qwen3-0.6B Q4_K_M，F16 KV。每轮并发提交四个贪心请求，输出上限为 256 token。吞吐取三轮总生成速率的中位数；不一致数以单槽结果为基准。

| 场景 | 总生成 tok/s | 贪心输出不一致数 |
| :--- | ---: | ---: |
| 四槽融合 | 784.60 | 0/12 |
| 四槽交错 | 220.21 | 0/12 |
| 单槽串行 | 729.92 | — |

### Agent 前缀复用

FusionRT `91e51d1`，Ternary-Bonsai PTQ1_0，K8V4，原生 MTP，单槽。客户端回传思维链；压缩场景由客户端用摘要替换旧对话。预填时间来自服务端日志，不是请求的端到端耗时。

| 场景 | 缓存 / 提示词 token | 预填 (ms) |
| :--- | ---: | ---: |
| 首次冷启动 | 0 / 3786 | 3324.13 |
| 多轮思维链回传 | 3881 / 3903 | 73.39 |
| 客户端压缩对话 | 3762 / 3788 | 78.95 |
| 取消流式请求后重试 | 3786 / 3786 | 0.47 |
| 后台请求后恢复主对话 | 3762 / 3812 | 89.82 |

### 早期端到端实测

以下 `run` 和视觉测试已记录于 `dc1028a`，未在 `91e51d1` 上重测。

另用真实 `run` 测试 Gemma E2B：2048 token 重复词提示词、生成 16 token，默认 `row-prune=last` 的预填均值为 6906.24 tok/s，关闭裁剪为 5145.08 tok/s。每次独立加载进程，包含冷启动预填开销，与上表微基准不是同一口径。

原生 MTP 与 AR 使用相同短提示词、生成 128 token，各独立运行三次：Bonsai AR / MTP 为 **73.96 / 75.66 tok/s**，CRACK 为 **8.24 / 9.14 tok/s**。两模型第一轮 AR 与 MTP 输出 token 序列一致。CRACK 的 AR 流式加载 7 层，MTP 流式加载 10 层。Clover（`IQ3_S/IQ3_XXS`）AR / 块扩散分别为 **16.24 / 5.86 tok/s**，各测一次、生成 64 token；专家分布在 CPU 和 GPU，带宽及驻留分布会影响两种模式。

#### 看图问答

每个模型用相同的 128×128 彩色渐变图和问题，各测一次，加载对应视觉投影，输出上限 64 token。预填和解码单位是 token/s，预填不包含视觉编码耗时。表中模型对颜色的描述与图片一致。

| 模型 | 提示词 token | 图像 token | 预填 | 解码 |
| :--- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 99 | 81 | 543.45 | 79.46 |
| Qwen3.5-2B UD-Q4_K_XL | 33 | 16 | 312.2 | 263.57 |
| Qwen3.5-2B Q6_K | 33 | 16 | 445.01 | 243.5 |
| Qwen3VL-4B | 33 | 16 | 449.66 | 163.24 |
| Ternary-Bonsai | 33 | 16 | 198.51 | 68.53 |

Bonsai 在思考内容中描述了颜色，但生成 64 token 后还未给出最终回答。Qwen3.6 也在思考内容中识别出颜色，但生成 512 token 后仍未给出最终回答，两者都不算完整回答。

## 支持范围与当前状态

### 主路径（已在真实权重上验证）

- **模型架构**：Dense GQA（Llama 3、Qwen2 / 2.5 / 3、SmolLM2）、Qwen3.5 GatedDeltaNet 混合架构、Gemma 4 E4B（`head_dim` 512/256、共享 KV、PLE 逐层嵌入），以及稀疏 MoE（已在 `Qwen3-30B-A3B` 真实权重上运行 GPU 热专家 + CPU 冷专家分层调度）。
- **量化格式（21 种 GGUF 格式）**：保留 `Q4_0`、`Q8_0`、`Q2_K`、`Q4_K`、`Q5_K`、`Q6_K`（及 `Q4_1`）调优路径，并通过 `IntegerWeightBasis` / `WeightCodec` 覆盖 `Q3_K`、`IQ2_XXS`、`IQ2_XS`、`IQ2_S`、`IQ3_XXS`、`IQ3_S`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`TQ1_0`、`TQ2_0`、`Q2_0`、`PQ2_0` 与 `PTQ1_0`（14 个通用 codec 均带合成一致性回归）。支持 `PTQ1_0` / `Q2_K` / `IQ2_S` INT8 MMQ 预填、分块 FWHT 直接写入 D4 MMA 瓦片、CPU MoE 卸载路径的 AVX2 整数基权重跨行复用，以及 `fusionrt_ops` 内的 `sm_120f` 原生 `NVFP4` 转换。
- **KV 缓存与调度**：按需增长的分页 `F16`、`Q8_0` 与 `K8V4`（`Q8_0` Key / `Q4_0` Value）KV 缓存、按 head 连续排布的压缩 KV 预填流水线、`--slots N` 写时复制前缀复用、有界 GDN 轮次检查点、闲置槽位的锁页内存 KV 换出（`--kv-vram-mb`、`--host-kv-mb`），活跃请求的 KV 仍须放进显存、CUDA Graph 解码捕获，以及由 `inferpeak` 档案驱动的硬件成本模型（`cost_model.h`）。
- **投机解码与协议层**：支持提示词前缀查表（`--spec-ngram`）、GGUF 草稿模型（`--draft-model`）以及原生 NextN MTP（`--spec-mtp`，支持 Graph 验证与 `--draft-tokens auto`）。内置本地 HTTP 服务，兼容 `/v1/completions`、OpenAI `/v1/chat/completions` 与 `/v1/responses`、Anthropic `/v1/messages`，支持 Qwen XML/JSON 工具调用语法、前缀命中统计与单根 JSON 文法约束。
- **多模态输入（CUDA）**：支持通过 `--mmproj` 与 `--image` / base64 输入图像（仅限非交错 8-bit PNG、24/32-bit 未压缩 BMP、PPM、PGM），已在 Gemma 4 E4B（`gemma4v`）真实权重上验证。

### 实验性 / 未完成边界（WIP）

- **新增权重格式**：GGUF 的 `IQ1_S`、`IQ1_M`、`Q8_K`、`F8_E4M3` 和 `NVFP4` 接入共享权重解码。CUDA 使用通用 GEMV/MMQ 执行压缩的 LLM NVFP4 权重。
- **Hugging Face 权重**：`--model` 可传 Safetensors 单文件、含 `config.json` 和 `tokenizer.json` 的目录，或目录内的 `model.safetensors.index.json`。已支持的模型架构可加载 FP16、BF16、FP8（E4M3/E5M2）和 ModelOpt 或 compressed-tensors 的 NVFP4 权重。附带非平凡缩放系数的 FP8 权重会在加载时展开。
- **KV 缓存类型**：CUDA 和 Vulkan 的 GQA 除 `f32|f16|q8_0|k8v4` 外，也接受 `--kv-dtype bf16|fp8|k4v4`。`fp8` 使用 E4M3。分块量化类型要求头维能被 32 整除。主机内存换出需要 CUDA，Vulkan 支持写时复制前缀槽。
- **Vulkan 后端**：支持紧凑量化解码、协同矩阵预填、分块 GDN、MoE、视觉编码和投机解码（`--backend vulkan`），并已将 GLSL 兜底解码统一为 `WeightSample` 整数合同。Q8 权重的 INT8 协同矩阵预填要求设备支持有符号 INT8 的 16×16×32 形状，不支持时可走 FP16 或标量路径，大模型吞吐仍低于 CUDA。
- **CUDA 预填行裁剪**：默认 `FUSIONRT_PREFILL_ROW_PRUNE=last`，经依赖验证的只读共享 KV 尾部只计算最后一行。`skip` 只跳过不需要输出的块，`off` 关闭裁剪。`last` 改变算子形状，末行 logits 可能不同，但不省略 KV 写入，也不关闭解码 Graph。`bench-model` 在相同 IR 计划可裁剪时使用 eager 预填，实际裁剪后会报告 `row_prune=true`。
- **CUDA 分层卸载（`--fit`）**：根据实际显存余量预留活跃 KV 和运行开销；WDDM 下取 CUDA 空闲显存和 DXGI 进程可用额度的较小值，并保留本地显存余量。权重放不下时保留连续的 GPU 前缀，尾层从主机内存上传。硬件和预算允许时使用双缓冲，让上传与计算重叠，否则使用单缓冲。符合条件的常驻前缀可用 CUDA Graph 回放，尾层仍即时执行；活跃 KV 留在设备上。
- **Clover 块扩散**：CUDA 支持 `run --block-diffusion` 和 `serve --block-diffusion`。`--graph` 捕获全 GPU 预览，或捕获首个冷专家之前的 GPU 前缀；完成的块仍使用因果重放。块扩散只接收新文本提示，不支持图像、投机解码或 JSON 语法约束。
- **多模态与 MLA**：CUDA 上的 Qwen3-VL 和 Qwen3.5 可用匹配的视觉投影和交错 M-RoPE，Qwen3-VL 另外使用 DeepStack。DeepSeek MLA 缓存只存一份 latent KV，支持 F32、F16、Q8_0，Q8_0 要求 latent 宽度能被 32 整除。
- **合成覆盖或部分支持**：DeepSeek MLA 吸收式注意力、以及 `Qwen3.5 MoE` / `Gemma 4 MoE` 加载器目前主要为合成测试覆盖。
- **已知限制**：仅面向单卡环境，不支持多卡张量或流水线并行。模型加载会检查当前设备的可用显存与预留余量，超出容量时会拒绝加载。`MTP` 验证与 `PTQ1_0` 预填路径目前仍有优化空间。

## 模块结构

- `src/io/`：GGUF / Safetensors 读取器、分词器与位图解码器。
- `src/core/`：张量管理、`IntegerWeightBasis`、计算图 IR、采样器、硬件成本模型与 AVX2/AVX-512 CPU MoE 执行器。
- `src/cuda/`：拆分为 `matmul/`、`sequence/`、`epilogue/` 的核函数库（独立产出 `fusionrt_ops` 静态库）。
- `src/vulkan/`：实验性 Vulkan 后端及 `shaders/` 下的 GLSL 计算着色器。
- `src/models/`：权重放置与切分、会话与 KV/GDN 状态、CUDA Graph/IR 执行器、Clover 加载器与 Vulkan 运行时。
- `src/server/`、`src/cli/`、`src/bench/`：HTTP 服务适配层、命令行入口与基准测试工具。

## 编译构建

需要 CMake 3.24+ 与 C++20 编译器。CUDA（`sm_80`–`sm_120`，Toolkit 12.0+；`sm_120` NVFP4 需 12.8+）与 Vulkan（`VULKAN_SDK` 与 `glslc`）为可选项。

用 NVIDIA CUDA 12.9+ 为 `sm_120` 构建后，可在启动 FusionRT 前设置 `FUSIONRT_MXFP4_NATIVE=1`，为支持的 MXFP4 prefill 投影开启原生 FP4 MMA。它会把激活舍入到 FP4，可能改变生成的 token。由 FusionRT 分配 GGUF 权重 arena 时，符合条件的投影会额外保留一份预打包权重，供 prefill 重用。默认情况下，或设备和形状不支持时，MXFP4 仍使用 Q8_1 激活路径。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

多架构 CUDA 联合编译（`sm_80` 到 `sm_120`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFUSIONRT_ENABLE_CUDA=ON -DFUSIONRT_ENABLE_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build -j
```

## 使用示例

完整的参数默认值、开箱即用自动调度规则与覆盖开关见 [参数与自动调度说明书](docs/CLI_GUIDE.md)。

```bash
./build/fusionrt inspect --model /path/to/model.gguf
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768
./build/fusionrt run --model /path/to/clover.gguf --block-diffusion --chatml --prompt "What is photosynthesis?" --steps 64
```

CUDA `serve --slots N`（`N > 1`）会交错推进活跃请求的预填块和自回归解码步。对 dense 或 MoE GQA 模型，2–8 条文本请求就绪时融合执行解码前向，各自保留独立的 KV 页表、位置、采样和停止状态。图像请求、GDN、MLA 等不适合融合的行仍按请求交错推进；`--slots 1`、投机解码、块扩散和 MoE 路由跟踪沿用原有独占路径。可显式设置 `max_tokens` / `max_completion_tokens`，为其他请求留出 KV 预算。`/health` 返回 `continuous_batching`、`scheduler_slots` 和 `fused_decode_enabled`；请求完成日志记录 `fused_decode_steps`。设置 `FUSIONRT_DISABLE_FUSED_CB=1` 可关闭融合前向而保留连续调度。

对于未内嵌预览张量的裁减版 Clover GGUF，请将官方配套的 `bd_gdn_conv_right_weight.safetensors` 和 `bd_gdn_softmax_scalars.safetensors` 放在同级目录下。

## License

MIT（见 [LICENSE](LICENSE)）
