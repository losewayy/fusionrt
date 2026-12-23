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

Qwen4-35B-A3B 的分片 GGUF 和 RadixArk NVFP4 Safetensors 都能[搭配匹配的 DFlash 2 草稿](docs/CLI_GUIDE.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2)。下方四引擎对比中的 GGUF 成绩采用普通自回归解码。

CUDA 可直接加载 [Swift-Qwen4 混合 NVFP4/FP8 权重](docs/MODEL_COMPATIBILITY.md#swift-qwen4)，FP8 专家在融合 Gate+Up+激活 / BF16 down-projection Tensor Core 预填、带 M=2..8 验证去重的硬件 FP8 CUDA 解码、零拷贝 AVX-512/AVX2 CPU 冷专家执行与 L1/L2 缓存间统一采用零膨胀 128 B 对齐平面 `ChannelFp8` 布局，并启用紧致行 PLE `PrefetchVirtualMemory` 去重预取。文本、视觉、工具调用和 RadixArk DFlash 2（短上下文与 14K 上下文均快于自回归解码）已通过；256K 满长上下文质量及与原版 Qwen4 的质量对比尚未验证。下方 Qwen4 性能数据不适用于该版本。

投机解码（`--dflash2`、`--spec-mtp`、`--mtp-model`）、视觉输入（`--mmproj`）与显存调度选项见 [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md)。在支持的 CUDA 模型上，多模态图片输入后同样可以使用原生 MTP 或 DFlash 2。

把 [webui 资源](webui/README.md#dashboard-without-the-launcher) 放在可执行文件同目录后，可直接访问服务端口下的 `/dashboard` 查看实时请求状态。`GET /health` 返回预热进度、显存分配方案与思考控制信息，`GET /v1/telemetry/stream` 推送实时请求指标。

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

下表记录特定负载下的历史实测。回归测试按[固定对照与 ABBA 验收](docs/BENCHMARK.md)执行。16K 窗口下的解码与 256K 窗口中实际输入 16K 的预填是不同测试。

测试环境为 RTX 5070 Ti Laptop 12 GB（140 W 性能档、混合输出模式）、Ryzen 9 8945HX、32 GB DDR5-5600、Windows 11、驱动 `621.47`。全部结果均为单进程独占、零前缀复用，对比 `llama.cpp`（`b13467`）、`Basalt`（`v0.9.0`）与 `Strata`（`0.1.84` / `v0.2.34`）。

### Qwen4-35B-A3B（256K 上下文）

![Qwen4-35B-A3B 四引擎对比柱状图](docs/benchmarks_qwen4_engines.svg)

各引擎均在 256K 上下文（`--max-seq 262144`）下使用各自最优配置，解码统一使用 Basalt 的 3 组样本（`conv` 1.2K tok `T=0.7`、`struct` 7.2K tok JSON 贪心、`prose` 1.2K tok `T=0.7`）：

- **FusionRT**：直接加载上游 RadixArk `Qwen4-35B-A3B-NVFP4`（`--kv-dtype nvfp4`、`--dflash2`、热态 `pinned_l2`）与分片 `UD-Q4_K_M` GGUF（`--kv-dtype nvfp4`、纯 AR、热态 `pinned_l2`），离线转换耗时 0 秒。
- **llama.cpp（`b13467`）**：同一分片 `UD-Q4_K_M` GGUF（`-fa 1 -ctk q8_0 -ctv q8_0 -ngl 99 -ncmoe 26..34 -b 2048 -ub 2048`，纯 AR；解码取 `-ncmoe 26` 的 `llama-bench tg192`）。
- **Basalt（`v0.9.0`，`e013a79b3a`）**：预打包 23.9 GiB `NVFP4.basalt`（离线转换 291 秒），`--kv nvfp4 --drafter dflash2`，`basalt-bench -r 2` 两轮均值。
- **Strata（`q4-lite 0.1.84`，`v0.2.34`）**：重打包 `UD-Q4_K_M` + Q4_0 DFlash 2 权重包（离线转换 101 秒），配合 `qwen4_strp_ranks.bin`、`--ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --draft dflash2 --spec 7`。

由于各引擎的权重格式与量化实现不同，这组数据反映各自实际最优配置下的吞吐，而非等价精度下的算子对比。

<details>
<summary>展开 Qwen4 256K 精确数值与显存 / RSS 峰值</summary>

| 引擎 | 离线打包 | 16K | 64K | 128K | 256K | Conv (1.2K) | Struct (7.2K) | Prose (1.2K) | 显存峰值 MiB | 主机 RSS 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (`NVFP4` + DFlash 2) | 0 s | 6,774.0 | 7,248.6 | 7,094.1 | 6,628.3 | 117.3 | 379.9 | 100.4 | 10,995 | 15,295 |
| FusionRT (`UD-Q4_K_M`, AR) | 0 s | 2,828.5 | 3,834.7 | 4,080.3 | 4,233.9 | 63.7 | 64.2 | 64.7 | 11,035 | 17,364 |
| llama.cpp (`b13467`, `UD-Q4_K_M`, AR) | 0 s | 1,370.5 | 1,435.8 | 1,438.1 | 1,267.1 | 39.5\* | 39.5\* | 39.5\* | 11,804 | 23,802 |
| Basalt (`v0.9.0`, `.basalt` + DFlash 2) | 291 s | 5,766.0 | 6,930.0 | 6,731.0 | 6,380.0 | 118.0 | 379.3 | 141.6 | 10,894 | 18,838 |
| Strata (`0.1.84`, `UD-Q4_K_M` + DFlash 2) | 101 s | 2,680.1 | 2,781.4 | 2,615.0 | 2,322.9 | 89.8 | 215.8 | 89.4 | 10,149 | 19,848 |

\* `llama.cpp b13467` 解码为 `-ncmoe 26` 下的 `llama-bench -p 0 -n 192`。Basalt RSS 为 `basalt.exe` 进程峰值 WorkingSet。FusionRT `Struct` 两轮分别为 `358.2 / 401.6 tok/s`，均值 `379.9`。

</details>

### 投机解码实测（CUDA）

表中随机采样使用模型推荐参数（`T=1.0, top_p=0.95, top_k=20`）与标准拒绝采样验证。显式设置 `top_k=0` 会取消候选数量限制，改变采样分布和计算成本。复测时请保持相同设置，详见[全词表采样](docs/CLI_GUIDE.md#全词表采样)。

| 模型 / 投机路径 | 场景 | 贪心解码 (tok/s) | 随机采样 (tok/s) | 说明 |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | 代码（512 tok） | 243.5 | 203.3 | 热态 `pinned_l2`，`serve`，`16K` 上下文 |
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | 思考（512 tok） | 178.7 | 148.5 | 热态 `pinned_l2`，`serve`，`16K` 上下文 |
| **Ternary Bonsai 2.5 27B** · `PTQ1_0` + 原生 MTP | 代码 / 数学 / JSON（256 tok） | 90.0 / 98.1 / 95.4 | 76.7 / 84.5 / 87.0 | Conditional `WHILE` Graph，贪心 AR==MTP 一致 |
| **Qwen3.8-27B CRACK** · `IQ2_M` + FastMTP | 代码 / 数学 / JSON（256 tok） | 55.0 / 73.9 / 68.4 | 63.7 / 85.2 / 72.4 | `--mtp-model` 侧挂草稿（对比纯 AR 43.2） |

### 13 模型对比 `llama.cpp b13467`（`pp512 / tg192`）

![13 模型解码吞吐柱状图](docs/benchmarks_decode.svg)

![13 模型短预填吞吐柱状图](docs/benchmarks_prefill_kv.svg)

Vulkan 测试通过 `nv-vk64.json` 固定选用 RTX 5070 Ti 独显，空缺项表示该后端尚未支持或超出显存。`bench-model` 每次单进程冷启动，因此表中 `Qwen4-35B-A3B` 为未预热 `pinned_l2` 的冷态结果（热态 `serve` 成绩见上方四引擎对比）。

<details>
<summary>展开 13 模型完整数据（pp512 / tg192 / NVML 峰值 MiB）</summary>

| 模型 / 权重 | FusionRT CUDA | FusionRT Vulkan | llama.cpp `b13467` CUDA | llama.cpp `b13467` Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B · `AD-IQ3_S/XXS` | 582.77 / 84.16 / 10,715 | OOM | 997.35 / 59.43 / 10,858 | 684.53 / 40.28 / 11,706 |
| Gemma 4 E2B IT · `Q4_K_M` | 15,927.53 / 242.46 / 3,964 | 6,072.86 / 91.21 / 4,017 | 16,000.74 / 222.46 / 2,318 | 12,826.70 / 156.87 / 2,136 |
| Gemma 4 E4B IT · `Q4_K_M` | 6,713.82 / 148.84 / 5,438 | 3,134.79 / 76.22 / 5,492 | 6,315.02 / 121.10 / 3,800 | 6,291.72 / 125.83 / 3,625 |
| Qwen3-0.6B · `Q4_K_M` | 25,959.28 / 509.92 / 1,123 | 13,917.43 / 283.22 / 1,070 | 19,898.85 / 427.82 / 987 | 21,584.28 / 379.14 / 861 |
| Qwen3-0.6B · `Q6_K` | 22,008.44 / 434.04 / 1,237 | 13,159.62 / 286.19 / 1,160 | 18,092.34 / 371.60 / 1,057 | 20,649.12 / 418.57 / 950 |
| Qwen3.5-2B · `Q4_K_M` | 10,613.49 / 287.90 / 1,936 | 不支持 | 9,761.08 / 238.53 / 1,987 | 9,985.13 / 246.29 / 1,883 |
| Qwen3.5-2B · `Q6_K` | 9,310.97 / 279.06 / 2,274 | 不支持 | 8,670.30 / 261.03 / 2,267 | 9,623.73 / 186.15 / 2,157 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 10,655.26 / 293.94 / 2,021 | 不支持 | 10,239.14 / 228.90 / 2,143 | 9,924.78 / 191.61 / 1,938 |
| Qwen3.8-27B CRACK · `IQ2_M` | 971.30 / 43.22 / 10,428 | 不支持 | 941.08 / 37.85 / 9,975 | 920.40 / 29.32 / 9,877 |
| Qwen3VL-4B · `Q4_K_M` | 4,882.57 / 185.39 / 3,165 | 不支持 | 5,986.38 / 159.90 / 3,009 | 4,321.12 / 147.68 / 2,884 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 154.04 / 50.64 / 10,818 | 不支持 | 376.80 / 39.45 / 11,804 | 243.57 / 22.08 / 11,585 |
| Qwen4-35B-A3B · `NVFP4` | 780.05 / 85.51 / 10,715 | 不支持 | 不支持 | 不支持 |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,311.43 / 74.61 / 7,432 | 不支持 | 不支持 | 不支持 |

</details>

## 相关项目

- [inferpeak](https://github.com/losewayy/inferpeak) — 硬件带宽与算力画像工具，生成 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — 基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散扩展。
- [webui](webui/README.md) — 仓库内的桌面界面和 Go 启动器。独立的 `fusionrt-ui` 工作区可能与此版本不同，联调时记录实际使用的启动器和前端资源版本。
- [kernprobe](https://github.com/losewayy/kernprobe) — 差分 logits 校验与算子 Roofline 工具。

## License

MIT（[LICENSE](LICENSE)）
