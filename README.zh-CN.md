# FusionRT

[English](README.md) · **简体中文**　|　[快速开始](#快速开始) · [模型兼容表](docs/MODEL_COMPATIBILITY.zh-CN.md) · [实测数据](#实测数据) · [使用指南](docs/CLI_GUIDE.zh-CN.md)

FusionRT 是一个面向单张消费级显卡的本地大语言模型推理引擎。它直接读取 GGUF 文件或 Hugging Face Safetensors 目录，可以在终端生成文本，也可以为编程助手和聊天客户端提供本地 API。

**模型比显存大时怎么办？** 以混合专家模型（MoE）为例，每个词元只需用到一部分专家。FusionRT 在 CUDA 上把常用专家留在显卡里，其余权重可以放在系统内存中。随着对话变长，引擎会调整专家和上下文缓存各自占用的显存。

例如，在一台配备 12 GB 显存和 32 GB 内存的笔记本上，FusionRT 用 Qwen4-35B-A3B NVFP4 读入 64K 词元时达到 **6,546 tok/s**。另一次短提示对话启用 DFlash 2，生成速度为 **179 tok/s**。[查看测试条件和其他引擎的成绩](#实测数据)

## 快速开始

准备 CMake 3.24+、C++20 编译器和一个[已验证的模型](docs/MODEL_COMPATIBILITY.zh-CN.md#本地实模型验证记录)。按显卡选择后端：

| 后端 | 构建依赖 | 适用场景 |
| --- | --- | --- |
| CUDA | NVIDIA CUDA Toolkit 12.0+，`sm_120` 的 NVFP4 内核需要 12.8+ | 大模型分层加载、专家调度、多请求合批 |
| Vulkan | Vulkan SDK，含 `glslc` | 在支持 Vulkan 的设备上运行兼容模型。显存要能容纳权重和运行时缓冲区，不支持 CUDA 的 `--fit` |

### 1. 编译

已有源码时，跳过前两行，在仓库根目录运行 CMake。检查配置输出，确认目标后端已启用。

```sh
git clone https://github.com/losewayy/fusionrt.git
cd fusionrt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target fusionrt --parallel
```

下文使用 `./build/fusionrt`。Windows 使用 Visual Studio 多配置生成器时，将它替换为 `.\build\Release\fusionrt.exe`。

### 2. 运行一个模型

把 `model.gguf` 换成本地文件路径。[分片 GGUF](docs/MODEL_COMPATIBILITY.zh-CN.md#gguf-分片权重) 放在同一目录，只传第一片。Safetensors 则传包含配置、分词器和权重的目录。

```sh
./build/fusionrt run --model model.gguf --prompt "What is a key-value cache?" --steps 64
```

如果同时编译了两个后端，默认使用 CUDA。要选择 Vulkan，在命令后加 `--backend vulkan`。

### 3. 接入聊天客户端或编程助手

最简启动只需指定模型路径。默认监听 `127.0.0.1:21493`，只允许本机访问。

```sh
./build/fusionrt serve --model model.gguf
```

**上下文要开多大？** 默认是 4,096 个词元，输入和回答共用。系统提示、工具说明和历史消息都占空间。如果输入已经占满窗口，服务会返回 HTTP 400。

长对话或编程助手通常需要更大的窗口。用 `--max-seq` 指定模型和硬件能支持的长度。例如，需要 32K 时，改用下面这条命令启动：

```sh
./build/fusionrt serve --model model.gguf --max-seq 32768
```

如果默认端口已被占用，用 `--port` 指定空闲端口，并同步修改下方地址。

| 客户端设置 | 填写内容 |
| --- | --- |
| OpenAI 兼容接口的基础地址 | `http://127.0.0.1:21493/v1` |
| 模型名称 | 打开 [模型列表](http://127.0.0.1:21493/v1/models)，复制 `data[0].id` |
| Anthropic Messages 接口 | `POST http://127.0.0.1:21493/v1/messages` |

用 [健康检查](http://127.0.0.1:21493/health) 查看加载状态。要实时查看预填、解码和缓存命中率，先[安装仪表盘资源](webui/README.zh-CN.md#构建与安装)，再打开同一端口的 [仪表盘](http://127.0.0.1:21493/dashboard)。

<details>
<summary>示例：在 Blackwell 上用 Qwen4-35B-A3B 和 DFlash 2 加速生成</summary>

这个例子选用 256K 窗口和 NVFP4 缓存，需要支持该精度的显卡和匹配的草稿模型。用下面的命令替换上面的服务命令，两个目录都换成本地实际路径。

```sh
./build/fusionrt serve --model Qwen4-35B-A3B-NVFP4 --dflash2 RadixArk-Qwen4-35B-A3B-Dflash2 --kv-dtype nvfp4 --max-seq 262144
```

`--kv-dtype` 选择上下文缓存精度，不会改动权重。生成后检查响应中的 `fusionrt_diagnostics.spec_proposed`，大于零表示草稿实际参与了生成。[配置说明](docs/CLI_GUIDE.zh-CN.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2)

</details>

## 实测数据

**Qwen4-35B-A3B，RTX 5070 Ti Laptop（12 GB）。** 前四行看读入新内容的速度，后三行看开启 DFlash 2 后的生成速度。256K 是窗口容量，生成测试开始时只输入了 19 到 98 个词元。

![四引擎预填和解码吞吐，按行比较](docs/benchmarks_qwen4_engines.svg)

<details>
<summary>四引擎详细成绩、ThinkingCap 与测试配置</summary>

2026 年 12 月 24 日，Windows 11，RTX 5070 Ti Laptop 12 GB，驱动 621.47，Ryzen 9 8945HX，32 GB DDR5。同一台机器依次运行，每次一个请求。以下均为实际 **tok/s**，不按频率折算。预填指读入新词元，解码指生成词元。模型加载和离线转换不计入吞吐。

FusionRT [c5cc238](https://github.com/losewayy/fusionrt/commit/c5cc23830355742aa587b5291fba310059a7de40) 对比开测时的 Windows 官方发布包：[llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683)、[Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)、[Strata v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41)（q4-lite 0.1.93）。[历史成绩](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.zh-CN.md#实测数据)和[回归基线](docs/BENCHMARK.zh-CN.md)仍固定在 2ad7e6c。本轮桌面显存占用不同，不能直接用新旧两张表判断回退。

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

**引擎配置**

- FusionRT：直接加载 RadixArk NVFP4、ThinkingCap NVFP4 或分片 UD-Q4_K_M，NVFP4 KV，CUDA Graph，弹性显存，全局专家调度，自适应 DFlash 2。原版与 GGUF 使用已有专家画像，ThinkingCap 不加载原版画像。
- llama.cpp：同一份 UD-Q4_K_M，单槽，Flash Attention，直接 I/O，16K 手动启用 `--moe-cache-fit --moe-cache-cpu-share 0.95`。16K 的 DFlash 2 用 `-ncmoe 32 -b 1024 -ub 1024 -fitt 900`、Q8_0 KV、7 个草稿词元。实测小批次缓存命中 38.6%。另测普通解码和原生 MTP，避免把一种配置当成所有任务的最优解。
- llama.cpp 256K：Q4_0 KV。预填用 `-ncmoe 32 -b 2048 -ub 2048 -fitt 690`，自动分配 295 MiB。生成用 `-ncmoe 34 -b 1024 -ub 512 --moe-cache-mib 768` 和 DFlash 2。对照组自动分配加 `-ub 1024` 未留出缓存，三项仅 43.6 / 96.2 / 36.7。16K 普通解码沿用 16K DFlash 2 的分配方式，去掉草稿；MTP 用 `-ncmoe 28 -b 2048 -ub 1024` 和 3 个草稿词元，自动分配未留出缓存。
- Basalt：转换 RadixArk 权重，`basalt-bench -r 1`，NVFP4 KV，直接读取 PLE，DFlash 2。Strata：转换 UD-Q4_K_M，使用随包专家画像，直接读取 PLE，自动专家缓存，INT8 KV，4,096 词元分块，DFlash 2 配 `--spec 7`。设置 `STRATA_KV_AUTO_RESIDENT=0` 并用 `--kv-grow` 后，专家权重可常驻内存，部分锁页。自动将 KV 转到内存时，常驻专家还差 0.75 GiB。本地没有 Strata 要求的 Q8_0 MTP 配套权重。
- 对话与写作温度 0.6，top-p 0.95，top-k 20，最多各 1,200 个词元，JSON 贪心生成。本组 FusionRT 另加 `--graph --adaptive-draft --dflash2-pin-graph`。每项展示一次完整测量，输出长度可不同。两种服务器按首词元之后的生成量除以解码时间计算，其他工具采用引擎报告值。不同量化、缓存精度、采样实现和预处理会影响速度，表中数据仅代表列出的实测配置，不能用来判断答案质量。

</details>

<details>
<summary>FusionRT 短任务：CUDA 投机解码</summary>

16K 窗口，最多生成 512 个词元。代码题为实现 C++ 环形缓冲区，随机代码采样温度 1.0，对话温度 0.6，均用 top-p 0.95、top-k 20。

| 模型 / 草稿 | 代码 · 贪心 | 代码 · 随机 | 对话 · 随机 |
| --- | ---: | ---: | ---: |
| RadixArk · DFlash 2 | 180.1 | 181.5 | 145.6 |
| ThinkingCap · DFlash 2 | 175.6 | 168.6 | 147.5 |
| Bonsai 2.5 · MTP | 130.8 | 129.2 | 100.0 |
| Qwen3.8 · FastMTP | 94.3 | 89.2 | 72.6 |

四组草稿均实际参与生成。FastMTP 因显存余量不足，部分步骤未用上 CUDA Graph。两次代码题有相同前缀，此处只列解码速度。

Clover 预览版，32K 窗口：16K 预填 / 随机代码解码，FusionRT **2,916.9 / 93.8**，llama.cpp **1,176.4 / 76.5**（22 层专家放 CPU，缓存 1,800 MiB）。FusionRT 在同一代码题开块扩散只有 24.9，因此对比采用普通解码。

</details>

<details>
<summary>14 套权重：短输入与连续生成</summary>

每格为 **预填 512 / 解码 192**，各三次的均值。分别使用 `bench-model` 与 `llama-bench`，独立进程，无外部草稿。CUDA 下 FusionRT 请求开启图执行，llama.cpp 开启 Flash Attention。Vulkan 指定独显。短输入更容易受启动后首次搬运权重影响；这里的 llama-bench 也没有服务器的动态专家缓存选项。长输入与调优后的服务速度见上表。

![14 套权重的短输入预填](docs/benchmarks_prefill_kv.svg)

![14 套权重的解码](docs/benchmarks_decode.svg)

**精确数值和缺测说明**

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

## 使用指南

- [按后端和权重格式查模型支持情况](docs/MODEL_COMPATIBILITY.zh-CN.md)
- [启动参数、显存分配、视觉输入与投机解码](docs/CLI_GUIDE.zh-CN.md)
- [工具调用与多轮对话](docs/CLI_GUIDE.zh-CN.md#responses-多轮对话)
- [并发请求与前缀缓存](docs/CLI_GUIDE.zh-CN.md#多槽调度与前缀复用)
- [健康检查与流式错误](docs/CLI_GUIDE.zh-CN.md#健康检查与流式错误)
- [查看缓存复用与草稿接受情况](docs/CLI_GUIDE.zh-CN.md#请求级前缀复用)
- [独立 CUDA 算子库的非因果注意力接口](docs/NONCAUSAL_ATTENTION.zh-CN.md)
- [复测性能与判断回退](docs/BENCHMARK.zh-CN.md)

## 相关项目

- [inferpeak](https://github.com/losewayy/inferpeak/blob/main/README.zh-CN.md)，硬件带宽与算力画像工具，生成 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT/blob/main/README.zh-CN.md)，基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散扩展。
- [kernprobe](https://github.com/losewayy/kernprobe/blob/main/README.zh-CN.md)，差分 logits 校验与算子 Roofline 工具。

## License

MIT（[LICENSE](LICENSE)）
