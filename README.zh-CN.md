# fusionrt

基于 C++20、CUDA 与 Vulkan 的单卡量化大模型推理引擎。

[English](README.md) | 简体中文

`fusionrt` 直接读取上游 GGUF 和 Hugging Face Safetensors 权重，无需提前转成私有格式。项目主要面向消费级单卡场景，重点解决 12 GB 显存下运行 35B 稀疏 MoE、混合注意力模型以及 256K 长上下文的问题。

## 主要能力

- **直接加载上游权重**：支持 GGUF（`Q4_K`、`Q6_K`、`Q8_0`、`IQ*`、`MXFP4`、`PTQ1_0`、`NVFP4` 等）以及 Hugging Face 目录（`FP16`、`BF16`、`FP8`、`NVFP4`、原生 `MXFP4`），覆盖 Dense、MoE、MLA/DSA 与混合注意力架构，详情见 [docs/MODEL_COMPATIBILITY.md](docs/MODEL_COMPATIBILITY.md)。
- **显存与分层存储**：支持按需增长的分页量化 KV（`F16`、`Q8_0`、`K8V4`、`K4V4`、`FP8`、`NVFP4`、`TQ3`）、预填充阶段临时借用显存、基于 Direct I/O 的双层弹性主机 L2 专家缓存（DMA 锁页 slab 与面向冷专家的可分页 CPU-L2 层，按冷优先多池切分，均受 `--ram-reserve-mib` 下限约束）与 L1↔L2 换出回收，以及 Windows WDDM 显存预算感知。
- **推理与服务**：提供命令行工具（`run`、`chat`、`bench`、`serve`）和 OpenAI / Anthropic 兼容 HTTP 服务，支持连续合批、前缀复用、DFlash 2、原生 MTP、FastMTP、视觉输入、Clover 块扩散及 JSON 文法约束。
- **模板与采样配置**：内置 C++20 Jinja2 引擎与常见家族模板，自动读取 `generation_config.json` 与 GGUF `general.sampling.*` 采样元数据，并将常见思考强度参数映射到模型原生协议。
- **独立算子库**：`src/cuda/` 可单独编译为 `fusionrt_ops`（量化矩阵乘、`NVFP4` 与 [非因果注意力](docs/NONCAUSAL_ATTENTION.md)），供 [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) 等外部项目复用。

## 编译与使用

需要 CMake 3.24+ 与 C++20 编译器；CUDA 后端需 CUDA 12.0+（`sm_120` NVFP4 核函数需 12.8+），Vulkan 后端可选。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

单次运行（自动分层放置与量化 KV）：

```bash
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64
```

启动 OpenAI / Anthropic 兼容服务（Blackwell 上使用 NVFP4 KV，自动启用锁页二级缓存与模型采样配置）：

```bash
./build/fusionrt serve --model /path/to/model-dir-or.gguf --kv-dtype nvfp4 --max-seq 262144
```

Qwen4-35B-A3B 的分片 GGUF 和 RadixArk NVFP4 Safetensors 都能[搭配匹配的 DFlash 2 草稿](docs/CLI_GUIDE.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2)。

CUDA 可直接加载 [Swift-Qwen4 混合 NVFP4/FP8 权重](docs/MODEL_COMPATIBILITY.md#swift-qwen4)，FP8 专家在融合 Gate+Up+激活 / BF16 down-projection Tensor Core 预填、带 M=2..8 验证去重的硬件 FP8 CUDA 解码、零拷贝 AVX-512/AVX2 CPU 冷专家执行与 L1/L2 缓存间统一采用零膨胀 128 B 对齐平面 `ChannelFp8` 布局，并启用紧致行 PLE `PrefetchVirtualMemory` 去重预取。文本、视觉、工具调用和 RadixArk DFlash 2（短上下文与 14K 上下文均快于自回归解码）已通过；256K 满长上下文质量及与原版 Qwen4 的质量对比尚未验证。下方 Qwen4 性能数据不适用于该版本。

投机解码（`--dflash2`、`--spec-mtp`、`--mtp-model`）、视觉输入（`--mmproj`）与显存调度选项见 [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md)。在支持的 CUDA 模型上，多模态图片输入后同样可以使用原生 MTP 或 DFlash 2。

安装[仪表盘资源](webui/README.md#build-and-install)后，可直接访问服务端口下的 `/dashboard` 查看实时请求状态。`GET /health` 返回预热进度、显存分配方案与思考控制信息，`GET /v1/telemetry/stream` 推送实时请求指标。

CUDA `serve --lazy` 在首个推理请求通过输入解析后才加载权重，首问需等待加载。空闲时可用 `--idle-sleep SEC` 休眠并保留权重，或用 `--idle-unload SEC` 卸载权重。两项默认关闭，都从队列进入空闲时开始计时。查看 `GET /health` 的 `lifecycle` 可区分未加载（`unloaded`）、就绪（`ready`）和休眠（`sleeping`）。

休眠或已卸载时，`GET /health` 返回 HTTP 200 和 `service_ready=false`，仍可发送推理请求。若返回 HTTP 503 且 `lifecycle=fatal_gpu_error`，请记录 `fatal_error` 并重启服务；若停滞看门狗（`FUSIONRT_WATCHDOG_S`，默认 `60` 秒）检测到停滞请求，`GET /health` 也会返回 HTTP 503（`status="stalled"`、`service_ready=false`）。流式请求即使收到 HTTP 200，也要检查[流内错误](docs/CLI_GUIDE.md#健康检查与流式错误)。Chat 和 Completions 在报错后仍可能发送 `[DONE]`。

`--max-seq` 默认为 `4096`（低于模型元数据上下文长度时启动日志会提示）。CUDA 稀疏注意力（QSA）的前沿检查点不包含实时 `pooled_k` 缓冲区，并共享归档备份以减少重复占用。Vulkan 遇到 CUDA 专用参数（KV 预算、CPU 线程、MoE 路由追踪、`--fit`）及 `qwen3vl_merger` 视觉投影会直接报错退出。`device_profile.v1` 画像现已兼容 `inferpeak` 的 `heuristic_l2_bytes`、`pcie_d2h_latency_us`、`pcie_latency_source` 及 `null` 可选上限字段。

CUDA 服务可用 `--kv-cache-dir` 指定私有目录，跨重启复用长文本前缀。关闭服务前等空闲卸载完成，重启后由客户端重新发送完整历史。对比请求前后 `GET /health` 中的 `disk_prefix.hits` 和 `disk_prefix.restored_tokens` 即可确认磁盘恢复。请求日志中的 `cached_tokens` 也包含内存复用。

裁剪会话历史前，可以将文本或图文请求发到 `POST /v1/messages/count_tokens` 或 `POST /v1/responses/input_tokens`。两个接口均返回 `input_tokens`，无需加载模型。缓存用量的核对方法见[生成前计算输入长度](docs/CLI_GUIDE.md#生成前计算输入长度)。

生成中断后，请重新发送完整提示。CUDA 和 Vulkan 可以复用已缓存的文本前缀。若要续写部分回答，请把已收到的内容放回输入。详见[断开生成后重试](docs/CLI_GUIDE.md#断开生成后重试)。

启动 `serve --slots 4` 后，查看 `GET /health` 的 `scheduler_slots` 确认实际并发上限。CUDA 请求按需从共享 KV 池取页。空间不足时，后来的请求可能暂停，让较早的请求先完成。请求日志中的 `fused_decode_steps` 大于零表示该请求参与过融合解码。Vulkan 的额外槽位用于缓存前缀。详见[多槽调度与前缀复用](docs/CLI_GUIDE.md#多槽调度与前缀复用)。

Agent 连续截图时，请把新截图追加在后面，保留历史图片的位置。替换旧图会使从该图起的缓存失效。CUDA 可单独处理图片后的长文本，多槽服务还可在预填分段之间推进其他请求。

使用 `/v1/completions` 时，可从 `usage.prompt_tokens_details.cached_tokens` 查看实际复用的输入 token 数。流式请求加上 `"stream_options":{"include_usage":true}`，即可在 `[DONE]` 前收到 `choices` 为空数组的用量事件。

查看响应或流中带 `finish_reason` 的事件里的 `fusionrt_diagnostics`。只有 `spec_proposed` 大于 0 才能确认草稿实际提出了候选。使用 `--draft-model` 时，查看 `draft_cached_tokens` 和 `draft_prefilled_tokens` 可区分草稿复用量与重算量。Vulkan 主模型即使命中前缀，独立草稿仍可能重算整个提示。耗时与 DFlash 2 窗口字段见[请求级前缀复用](docs/CLI_GUIDE.md#请求级前缀复用)。

复测随机采样时，给 `run` 传 `--seed 42`，或在每个 HTTP 请求体中设置 `"seed": 42`。种子控制随机数序列。DFlash 2 自适应验证和 MoE 动态调度仍可能改变输出。详见[固定种子复测](docs/CLI_GUIDE.md#固定种子复测)。

Clover 预览版 GGUF 默认走自回归解码。CUDA 的 `run` 或 `serve` 加 `--block-diffusion` 可启用块扩散。命令行分别报告预览、采样和回放耗时 `diffusion_preview_ms`、`diffusion_sampling_ms`、`diffusion_replay_ms`。比较耗时前请确认解码模式和采样参数相同。

## 实测数据

2026 年 12 月 24 日，Windows 11，RTX 5070 Ti Laptop 12 GB，驱动 621.47，Ryzen 9 8945HX，32 GB DDR5。同一台机器依次运行，每次一个请求。以下均为实际 **tok/s**，不按频率折算。预填指读入新词元，解码指生成词元。模型加载和离线转换不计入吞吐。

FusionRT [c5cc238](https://github.com/losewayy/fusionrt/commit/c5cc23830355742aa587b5291fba310059a7de40) 对比开测时的 Windows 官方发布包：[llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683)、[Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)、[Strata v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41)（q4-lite 0.1.93）。[历史成绩](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.zh-CN.md#实测数据)和[回归基线](docs/BENCHMARK.md)仍固定在 2ad7e6c。本轮桌面显存占用不同，不能直接用新旧两张表判断回退。

### Qwen4-35B-A3B：长输入与实际生成

![四引擎预填和解码吞吐，按行比较](docs/benchmarks_qwen4_engines.svg)

**预填**，窗口 262,144，列名为实际输入词元数。各档均无前缀复用，使用同类重复长文，前缀和切分方式略有差别。

| 引擎 / 权重 | 16,384 | 65,536 | 131,072 | ≈256K |
| --- | ---: | ---: | ---: | ---: |
| FusionRT · RadixArk NVFP4 | 5,042.8 | 6,546.1 | 6,423.0 | 6,136.0 |
| FusionRT · GGUF | 3,678.1 | 4,477.3 | 4,465.9 | 4,206.3 |
| llama.cpp · GGUF | 1,420.9 | 1,488.0 | 1,458.2 | 1,382.3 |
| Basalt · RadixArk pack | 5,693.0 | 7,245.0 | 7,123.0 | 6,730.0 |
| Strata · GGUF | 3,419.5 | 4,534.3 | 4,332.6 | 3,913.5 |
| FusionRT · ThinkingCap NVFP4 | 5,261.1 | 6,519.8 | 6,434.2 | 6,124.1 |

**解码**，对话、生成 200 项 JSON 数组、英文写作。窗口指可容纳的上限，三题起始输入分别只有 38、98、19 个词元。ThinkingCap 是微调版，单列供参考。

| 引擎 / 权重 | 窗口 | 对话 | JSON | 写作 |
| --- | ---: | ---: | ---: | ---: |
| FusionRT · RadixArk NVFP4 · DFlash 2 | 256K | 179.3 | 450.5 | 143.0 |
| FusionRT · GGUF · DFlash 2 | 256K | 110.3 | 245.3 | 102.1 |
| llama.cpp · GGUF · DFlash 2 | 256K | 48.5 | 112.4 | 43.2 |
| Basalt · RadixArk pack · DFlash 2 | 256K | 150.9 | 411.4 | 153.4 |
| Strata · GGUF · DFlash 2 | 256K | 102.9 | 239.2 | 104.6 |
| FusionRT · ThinkingCap NVFP4 · DFlash 2 | 256K | 158.4 | 420.7 | 157.4 |
| llama.cpp · GGUF · AR | 16K | 58.4 | 65.7 | 64.0 |
| llama.cpp · GGUF · MTP | 16K | 52.9 | 62.8 | 47.2 |
| llama.cpp · GGUF · DFlash 2 | 16K | 49.3 | 121.1 | 44.1 |

最后一档实际输入为 FusionRT 和 llama.cpp 各 262,143，Basalt 262,110，Strata 262,108。JSON 内容正确时长度也可能不同。原版 RadixArk 首次触及 8,192 上限，改用 12,288 上限后完整生成 10,030 个词元，FusionRT GGUF 为 7,230，llama.cpp 手动分配缓存为 7,630。表中两种 HTTP 服务的 JSON 均逐项匹配 200 个对象。Basalt 和 Strata 这里只报告速度。

<details>
<summary>配置、调参和可比范围</summary>

- FusionRT：直接加载 RadixArk NVFP4、ThinkingCap NVFP4 或分片 UD-Q4_K_M，NVFP4 KV，CUDA Graph，弹性显存，全局专家调度，自适应 DFlash 2。原版与 GGUF 使用已有专家画像，ThinkingCap 不加载原版画像。
- llama.cpp：同一份 UD-Q4_K_M，单槽，Flash Attention，直接 I/O，16K 手动启用 `--moe-cache-fit --moe-cache-cpu-share 0.95`。16K 的 DFlash 2 用 `-ncmoe 32 -b 1024 -ub 1024 -fitt 900`、Q8_0 KV、7 个草稿词元。实测小批次缓存命中 38.6%。另测普通解码和原生 MTP，避免把一种配置当成所有任务的最优解。
- llama.cpp 256K：Q4_0 KV。预填用 `-ncmoe 32 -b 2048 -ub 2048 -fitt 690`，自动分配 295 MiB。生成用 `-ncmoe 34 -b 1024 -ub 512 --moe-cache-mib 768` 和 DFlash 2。对照组自动分配加 `-ub 1024` 未留出缓存，三项仅 43.6 / 96.2 / 36.7。16K 普通解码沿用 16K DFlash 2 的分配方式，去掉草稿；MTP 用 `-ncmoe 28 -b 2048 -ub 1024` 和 3 个草稿词元，自动分配未留出缓存。
- Basalt：转换 RadixArk 权重，`basalt-bench -r 1`，NVFP4 KV，直接读取 PLE，DFlash 2。Strata：转换 UD-Q4_K_M，使用随包专家画像，直接读取 PLE，自动专家缓存，INT8 KV，4,096 词元分块，DFlash 2 配 `--spec 7`。设置 `STRATA_KV_AUTO_RESIDENT=0` 并用 `--kv-grow` 后，专家权重可常驻内存，部分锁页。自动将 KV 转到内存时，常驻专家还差 0.75 GiB。本地没有 Strata 要求的 Q8_0 MTP 配套权重。
- 对话与写作温度 0.6，top-p 0.95，top-k 20，最多各 1,200 个词元，JSON 贪心生成。每项展示一次完整测量，输出长度可不同。两种服务器按首词元之后的生成量除以解码时间计算，其他工具采用引擎报告值。不同量化、缓存精度、采样实现和预处理会影响速度，表中数据仅代表列出的实测配置，不能用来判断答案质量。

</details>

### FusionRT 短任务：CUDA 投机解码

16K 窗口，最多生成 512 个词元。代码题为实现 C++ 环形缓冲区，随机代码采样温度 1.0，对话温度 0.6，均用 top-p 0.95、top-k 20。

| 模型 / 草稿 | 代码 · 贪心 | 代码 · 随机 | 对话 · 随机 |
| --- | ---: | ---: | ---: |
| RadixArk · DFlash 2 | 180.1 | 181.5 | 145.6 |
| ThinkingCap · DFlash 2 | 175.6 | 168.6 | 147.5 |
| Bonsai 2.5 · MTP | 130.8 | 129.2 | 100.0 |
| Qwen3.8 · FastMTP | 94.3 | 89.2 | 72.6 |

四组草稿均实际参与生成。FastMTP 因显存余量不足，部分步骤未用上 CUDA Graph。两次代码题有相同前缀，此处只列解码速度。

Clover 预览版，32K 窗口：16K 预填 / 随机代码解码，FusionRT **2,916.9 / 93.8**，llama.cpp **1,176.4 / 76.5**（22 层专家放 CPU，缓存 1,800 MiB）。FusionRT 在同一代码题开块扩散只有 24.9，因此对比采用普通解码。

### 14 套权重：短输入与连续生成

每格为 **预填 512 / 解码 192**，各三次的均值。分别使用 `bench-model` 与 `llama-bench`，独立进程，无外部草稿。CUDA 下 FusionRT 请求开启图执行，llama.cpp 开启 Flash Attention。Vulkan 指定独显。短输入更容易受启动后首次搬运权重影响；这里的 llama-bench 也没有服务器的动态专家缓存选项。长输入与调优后的服务速度见上表。

![14 套权重的短输入预填](docs/benchmarks_prefill_kv.svg)

![14 套权重的解码](docs/benchmarks_decode.svg)

<details>
<summary>精确数值和缺测说明</summary>

| 权重 | FusionRT CUDA | llama.cpp CUDA | FusionRT Vulkan | llama.cpp Vulkan |
| --- | ---: | ---: | ---: | ---: |
| Clover 35B A3B · AD-IQ3_S / IQ3_XXS | 448.3 / 81.0 | 854.6 / 68.1 | — | 346.5 / 43.4 |
| Gemma 4 E2B IT · Q4_K_M | 22,926.6 / 253.8 | 21,036.4 / 241.1 | 5,935.7 / 123.2 | 21,707.8 / 241.8 |
| Gemma 4 E4B IT · Q4_K_M | 9,951.0 / 153.6 | 9,298.8 / 133.1 | 3,797.1 / 78.9 | 9,629.0 / 92.4 |
| Qwen3 0.6B · Q4_K_M | 42,652.4 / 751.4 | 30,669.0 / 671.3 | 21,221.7 / 403.9 | 31,464.6 / 637.1 |
| Qwen3 0.6B · Q6_K | 35,359.5 / 635.2 | 28,401.2 / 592.1 | 19,275.6 / 393.2 | 30,161.5 / 564.8 |
| Qwen3.5 2B · Q4_K_M | 16,674.6 / 344.5 | 16,235.2 / 336.9 | 11,055.9 / 223.1 | 16,155.6 / 300.3 |
| Qwen3.5 2B · Q6_K | 13,976.6 / 287.5 | 14,205.6 / 293.7 | 9,769.1 / 203.0 | 14,428.5 / 265.9 |
| Qwen3.5 2B · UD-Q4_K_XL | 16,091.8 / 319.5 | 16,303.0 / 326.2 | 7,288.6 / 154.2 | 15,162.0 / 286.1 |
| Qwen3.8 27B CRACK · IQ2_M | 1,001.8 / 40.5 | 1,272.8 / 38.0 | — | 449.6 / 5.8 |
| Qwen3 VL 4B · Q4_K_M | 7,316.3 / 190.2 | 7,031.1 / 165.7 | — | 6,865.3 / 164.7 |
| Qwen4 35B A3B · UD-Q4_K_M | 157.1 / 88.5 | 378.7 / 47.0 | — | 261.9 / 35.2 |
| Qwen4 35B A3B · RadixArk NVFP4 | 714.2 / 125.1 | — | — | — |
| Qwen4 ThinkingCap · NVFP4 | 677.8 / 133.0 | — | — | — |
| Bonsai 2.5 27B · PTQ1_0 | 1,474.3 / 73.9 | — | 125.0 / 36.1 | — |

横线表示没有可比结果。llama.cpp 使用 GGUF。PTQ1_0 在两种后端都只放了约 100 MiB 权重到显卡，大部分交给 CPU，因此不列单词元探测值。FusionRT Vulkan 无法运行 Qwen4 和 DeepStack，Qwen3.8 显存不足，Clover 降低批量后仍超时。llama-bench 使用 99 层 GPU 卸载上限，Qwen3.8 Vulkan 为 54 层。Clover、Qwen4 在 CUDA 上分别放 20、30 层专家到 CPU，在 Vulkan 上均为 30 层。多种分配方式完成时，选解码更快的一组，预填也取自同一配置。

</details>

## 相关项目

- [inferpeak](https://github.com/losewayy/inferpeak) — 硬件带宽与算力画像工具，生成 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — 基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散扩展。
- [webui](webui/README.md) — `fusionrt serve` 自带的实时仪表盘，无需另启服务。
- [kernprobe](https://github.com/losewayy/kernprobe) — 差分 logits 校验与算子 Roofline 工具。

## License

MIT（[LICENSE](LICENSE)）
