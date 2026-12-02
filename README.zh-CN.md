# fusionrt

实验性的 C++20 / CUDA / Vulkan 大语言模型推理引擎（WIP）。

[English](README.md) | 简体中文

这是一个聚焦单卡显存量化核函数、分页 KV 缓存与硬件成本模型调度的个人研究项目，主要在 RTX 5070 Ti Laptop（`sm_120`）上测试验证。目前仍在持续开发中，不作为开箱即用的生产替代方案。

CLI 会在适用时自动选择硬件画像、配套视觉投影、CUDA Graph、原生 MTP 和 CUDA `--fit` 分层，默认值与覆盖方式见 [参数与自动调度说明书](docs/CLI_GUIDE.md)。CUDA 对兼容请求支持融合连续合批，服务端提供前缀缓存、思维链回传、思考预算和压缩保底。Vulkan 支持协作矩阵预填及七种 KV 格式，具体可用范围和互斥条件见说明书。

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

![单路解码吞吐](docs/benchmarks_decode.svg)

![Vulkan KV 吞吐](docs/benchmarks_prefill_kv.svg)

2026-12-02 在 Windows WDDM、RTX 5070 Ti Laptop GPU（12 GB）上实测，每次只运行一个推理进程。除非另有说明，数字为三次均值，单位为 token/s，使用 F16 KV、ubatch 512。这里的 `bench-model` 预填数据来自旧版 CUDA Graph 微基准，未使用共享 KV 尾部行裁剪，不等同于端到端 `run` 的预填速度。基线使用 `llama-bench` `7874988b4`，Bonsai 使用 PrismML `43f31f4`，两边的提示词和生成长度、KV 类型、ubatch、重复次数一致。CRACK 两边均自动分层，但分层与显存预算不同。

### 整模单路吞吐

| 模型 / 量化 | 提示词 / 生成 | llama.cpp 预填 / 解码 | fusionrt 预填 / 解码 |
| :--- | ---: | ---: | ---: |
| Gemma 4 E2B Q4_K_M | 2048 / 128 | 22156.48 / 218.17 | 9662.64 / 215.28 |
| Gemma 4 E4B Q4_K_M | 2048 / 128 | 9454.31 / 123.43 | 5503.79 / 133.87 |
| Qwen3-0.6B Q4_K_M | 512 / 64 | 27513.50 / 570.39 | 38827.37 / 691.78 |
| Qwen3-0.6B Q6_K | 512 / 64 | 24647.26 / 491.50 | 31471.84 / 587.46 |
| Qwen3.5-2B UD-Q4_K_XL | 512 / 64 | 14542.87 / 271.15 | 14474.70 / 300.86 |
| Qwen3.5-2B Q6_K | 512 / 64 | 12646.81 / 247.37 | 13476.35 / 260.33 |
| Qwen3VL-4B Q4_K_M | 512 / 64 | 6627.89 / 154.18 | 6601.54 / 168.87 |
| Ternary-Bonsai PTQ1_0 | 2048 / 128 | 1387.86 / 71.50 | 1290.98 / 70.04 |
| Qwen3.8-27B CRACK IQ2_M | 512 / 64 | 970.33 / 36.26 | 641.16 / 8.57 |

另用真实 `run` 测试 Gemma E2B：2048 token 重复词提示词、生成 16 token，默认 `row-prune=last` 的预填均值为 6906.24 tok/s，关闭裁剪为 5145.08 tok/s。每次独立加载进程，包含冷启动预填开销，与上表微基准不是同一口径。

原生 MTP 与 AR 使用相同短提示词、生成 128 token，各独立运行三次：Bonsai AR / MTP 为 **73.96 / 75.66 tok/s**，CRACK 为 **8.24 / 9.14 tok/s**。两模型第一轮 AR 与 MTP 输出 token 序列一致。CRACK 的 AR 流式加载 7 层，MTP 流式加载 10 层。Clover（`IQ3_S/IQ3_XXS`）AR / 块扩散分别为 **16.24 / 5.86 tok/s**，各测一次、生成 64 token；专家分布在 CPU 和 GPU，带宽及驻留分布会影响两种模式。

下表是 `bench-model` 的 K8V4 长上下文结果，解码使用 31800 token 前缀。Qwen3.6 的专家混合驻留于 CPU 和 GPU。

| 模型 | pp31800 | 31800 前缀后 tg128 |
| :--- | ---: | ---: |
| Gemma 4 E2B | 3912.1 | 131.31 |
| Ternary-Bonsai | 1107.98 | 50.86 |
| Qwen3.6-35B-A3B | 133.6 | 39.27 |

Qwen3.6 的 `llama-bench` 对照为 **1015.23 / 52.40 tok/s**，分别对应 pp31800 和 31800 token 前缀后的 tg128，使用 Q8_0 Key、Q4_0 Value、ubatch 512、重复三次。其自动分层与 FusionRT 的 CPU/GPU 专家分布不同。

### Vulkan KV 缓存

在硬件和头维满足条件时，Vulkan 分块预填支持全部七种 KV 格式，适用于连续和分页缓存。下表是在非 F16 缓存启用分块预填之前测得的基线。

Qwen3-0.6B Q4_K_M，pp512 / tg64，ubatch 512，三次均值：

| KV | 预填 tok/s | 解码 tok/s |
| :--- | ---: | ---: |
| F32 | 4347.47 | 458.63 |
| F16 | 17748.16 | 447.70 |
| BF16 | 3649.08 | 419.55 |
| FP8 | 3544.25 | 386.34 |
| Q8_0 | 3163.94 | 419.12 |
| K8V4 | 3163.52 | 414.89 |
| K4V4 | 3056.82 | 421.26 |

另一次 F16 KV、pp512 对照中，默认协作矩阵策略的预填为 20339.54 tok/s，关闭两种协作矩阵路径后为 2688.88 tok/s。这组与上面的 KV 表是独立测试。

### 看图问答

每个模型用相同的 128×128 彩色渐变图和问题，各测一次，加载对应视觉投影，输出上限 64 token。预填和解码单位是 token/s，预填不包含视觉编码耗时。表中模型对颜色的描述与图片一致。

| 模型 | 提示词 token | 图像 token | 预填 | 解码 |
| :--- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 99 | 81 | 543.45 | 79.46 |
| Qwen3.5-2B UD-Q4_K_XL | 33 | 16 | 312.2 | 263.57 |
| Qwen3.5-2B Q6_K | 33 | 16 | 445.01 | 243.5 |
| Qwen3VL-4B | 33 | 16 | 449.66 | 163.24 |
| Ternary-Bonsai | 33 | 16 | 198.51 | 68.53 |

Bonsai 在思考内容中描述了颜色，但生成 64 token 后还未给出最终回答。Qwen3.6 也在思考内容中识别出颜色，但生成 512 token 后仍未给出最终回答，两者都不算完整回答。

### HTTP 连续合批

待在允许本机回环连接的环境中实测。HTTP 多请求总吞吐与上面的单路吞吐分开统计。

| 场景 | 总吞吐 | 贪心输出不一致数 |
| :--- | ---: | ---: |
| 四槽融合 / 单槽串行 | 待测 | 待测 |

### Agent 前缀复用

多轮思维链回传、压缩、取消后重试及后台请求的缓存测试尚待完成。缓存命中和预填耗时与上面的吞吐分开统计。

| 场景 | 缓存 token 数 | 预填耗时 |
| :--- | ---: | ---: |
| 多轮思维链回传 | 待测 | 待测 |
| 压缩 | 待测 | 待测 |
| 取消后重试 | 待测 | 待测 |
| 后台请求后恢复主对话 | 待测 | 待测 |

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
