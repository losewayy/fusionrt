# fusionrt

面向单张消费级显卡的 C++20 / CUDA / Vulkan 大模型推理引擎。

[English](README.md) | 简体中文

`fusionrt` 让你在一张 12 GB 显存的笔记本显卡上，直接加载上游 **GGUF** 或 **Hugging Face Safetensors**（`FP16`、`BF16`、`FP8`、`NVFP4`、原生 `MXFP4`），流畅运行 35B 稀疏 MoE、混合注意力、多模态模型和 256K 超长上下文——无需把权重预先转成专有格式。

## 运行架构

```mermaid
flowchart LR
    W["上游权重<br/>GGUF (21+ 量化) / HF Safetensors"] --> P["inferpeak 硬件画像<br/>(cost_model.h)"]
    P --> S["有界显存调度器<br/>热 GPU L1 专家 · 弹性锁页 L2 · 分页 KV (NVFP4/Q8_0)"]
    S --> B["CUDA Graph / Conditional WHILE · MMQ / NVFP4<br/>或 Vulkan 协同矩阵"]
    B --> O["CLI (run / bench) · OpenAI/Anthropic HTTP (:v1) · WebUI · ComfyUI"]
```

- **原权重直读，广泛架构覆盖**：直接读取 21+ 种 GGUF 量化（`Q4_K`、`Q6_K`、`Q8_0`、`IQ*`、`MXFP4`、`PTQ1_0`、`NVFP4` 等）和 Hugging Face 目录，覆盖 30+ 套经验证的 Dense、MoE、MLA/DSA 与混合注意力架构（见[模型兼容性矩阵](docs/MODEL_COMPATIBILITY.md)）。
- **突破单卡显存容量，不撑爆主机页面缓存**：结合按需分页 KV（`F16`、`Q8_0`、`K8V4`、`K4V4`、`FP8`、Blackwell 原生 `NVFP4`、`TQ3`）、弹性显存借用（`--elastic-vram`）、Direct I/O 弹性主机锁页二级缓存（`--pin-l2`）与 WDDM 感知 `--fit` 自动流式卸载，在 12 GB 显存内稳定装下 35B MoE 与 256K 上下文。
- **统一投机解码与完整服务栈**：支持融合连续合批（`serve --slots N`）、前缀复用、DFlash 2 + ShadowSAM（`--dflash2`，覆盖贪心与无损随机采样自适应宽度）、原生 MTP（`--spec-mtp`，CUDA 12.4+ Conditional `WHILE` Graph 设备侧早停）、FastMTP（`--mtp-model`）、视觉输入（`--mmproj`）、Clover 块扩散及 JSON 文法约束。
- **开箱即用的模型原生行为**：内置 C++20 Jinja2 与家族模板，自动读取 `generation_config.json` / GGUF `general.sampling.*` 推荐采样参数，原生透传思考强度档位（`reasoning_effort` / `reasoning.effort` / `output_config.effort`）。
- **可独立复用算子库（`fusionrt_ops`）**：`src/cuda/` 作为独立静态库导出量化矩阵乘、`NVFP4` 与 [非因果注意力](docs/NONCAUSAL_ATTENTION.md)，直接供 [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) 调用。

## 快速上手

```bash
# 1. 编译与自检（CMake 3.24+，C++20；CUDA 12.0+ / sm_120 NVFP4 需 12.8+，Vulkan 可选）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. 单次生成（自动分层调度 + K8V4 量化 KV）
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64

# 3. 启动 OpenAI / Anthropic 兼容本地服务（Blackwell 原生 NVFP4 KV，自动锁页 L2 与官方采样配置）
./build/fusionrt serve --model /path/to/model-dir-or.gguf --kv-dtype nvfp4 --max-seq 262144
```

完整参数默认值与调度选项见 [命令行与自动调度指南](docs/CLI_GUIDE.md)。

在支持的 CUDA 模型上，`serve` 接收图片后仍可使用原生 MTP 或 DFlash 2。DFlash 2 需要与主模型匹配的草稿权重，候选词元均由主模型验证。配置方式见[命令行指南](docs/CLI_GUIDE.md)。

将[仪表盘资源](webui/README.md#dashboard-without-the-launcher)放到引擎程序旁边后，打开服务端口下的 `/dashboard` 即可实时查看各客户端请求。`GET /health` 返回当前模型的思考档位、预热状态与显存放置方案，`GET /v1/telemetry/stream` 持续推送进度。

## 实测表现（RTX 5070 Ti Laptop，12 GB）

以下全部数据在 Windows 11（Ryzen 9 8945HX、32 GB DDR5-5600、驱动 `621.47`、140 W 高性能电源计划、混合显卡输出模式）单进程独占显卡、**零前缀复用**条件下采集，对比最新上游 Release 版本的 `llama.cpp`（`b13467`）、`Basalt`（`v0.9.0`）与 `Strata`（`0.1.84` / `v0.2.34`），各引擎均采用各自的最优配置。

### Qwen4-35B-A3B 四引擎对比（256K 上下文）

![Qwen4-35B-A3B 四引擎对比柱状图](docs/benchmarks_qwen4_engines.svg)

- **测试配置与权重口径**：Windows 11 单进程独占显卡、零前缀复用、256K 上下文（`--max-seq 262144`），解码全部使用相同的 Basalt 官方 `conv`（1,200 tok，`T=0.7`）、`struct`（7,230 tok JSON，贪心）与 `prose`（1,200 tok，`T=0.7`）测试样例。
  - **FusionRT**：直接加载上游 RadixArk `Qwen4-35B-A3B-NVFP4`（`--kv-dtype nvfp4`、`--dflash2`、热态 `pinned_l2`）与分片 `UD-Q4_K_M` GGUF（`--kv-dtype nvfp4`、纯 AR、热态 `pinned_l2`），**零离线转换（0 秒）**。
  - **llama.cpp（`b13467`）**：加载同一分片 `UD-Q4_K_M` GGUF（`-fa 1 -ctk q8_0 -ctv q8_0 -ngl 99 -ncmoe 26..34 -b 2048 -ub 2048`，纯 AR；解码取最优 `-ncmoe 26` 的 `llama-bench tg192`）。
  - **Basalt（`v0.9.0`，`e013a79b3a`）**：运行预打包 23.9 GiB `NVFP4.basalt`（**离线转换耗时 291 秒**），`--kv nvfp4 --drafter dflash2`，`basalt-bench -r 2` 两轮均值。
  - **Strata（`q4-lite 0.1.84`，`v0.2.34`）**：运行拆分并重打包的 `UD-Q4_K_M` + Q4_0 DFlash 2 权重包（**离线转换耗时 101 秒**），配合官方 `qwen4_strp_ranks.bin`、`--ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --draft dflash2 --spec 7`。
- 不同引擎的权重格式与量化路径各自对应不同配置，吞吐反映各自最优形态，不代表等价精度下的核函数对比。

<details>
<summary>展开 Qwen4 256K 精确数值与显存 / RSS 峰值表</summary>

| 引擎 | 离线打包 | 16K | 64K | 128K | 256K | Conv (1.2K) | Struct (7.2K) | Prose (1.2K) | 显存峰值 MiB | 主机 RSS 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (`NVFP4` + DFlash 2) | 0 s | 4,581.9 | 5,966.4 | 5,534.0 | 4,664.9 | 117.3 | 379.9 | 100.4 | 10,995 | 15,295 |
| FusionRT (`UD-Q4_K_M`，纯 AR) | 0 s | 2,719.6 | 3,783.5 | 3,824.7 | 3,491.2 | 63.7 | 64.2 | 64.7 | 11,035 | 17,364 |
| llama.cpp (`b13467`, `UD-Q4_K_M`, AR) | 0 s | 1,370.5 | 1,435.8 | 1,438.1 | 1,267.1 | 39.5\* | 39.5\* | 39.5\* | 11,804 | 23,802 |
| Basalt (`v0.9.0`, `.basalt` + DFlash 2) | 291 s | 5,766.0 | 6,930.0 | 6,731.0 | 6,380.0 | 118.0 | 379.3 | 141.6 | 10,894 | 18,838 |
| Strata (`0.1.84`, `UD-Q4_K_M` + DFlash 2) | 101 s | 2,680.1 | 2,781.4 | 2,615.0 | 2,322.9 | 89.8 | 215.8 | 89.4 | 10,149 | 19,848 |

\* `llama.cpp b13467` 解码取最优 `-ncmoe 26` 下的 `llama-bench -p 0 -n 192`。Basalt 主机 RSS 为 `basalt.exe` 进程峰值 WorkingSet。FusionRT `Struct` 第 2 轮峰值达 `401.6 tok/s`（两轮 `358.2 / 401.6`，均值 `379.9`）。

</details>

### 投机解码与官方随机采样实测（CUDA）

随机采样均严格使用模型官方推荐参数（`T=1.0, top_p=0.95, top_k=20`）与数学无损验证，不通过降温或截断思考换取速度。

| 模型 / 投机路径 | 负载场景 | 贪心解码 (tok/s) | 官方随机采样 (tok/s) | 说明 |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | 代码编写（512 tok） | 243.5 | 203.3 | 热态 `pinned_l2`，`serve`，`16K` 上下文 |
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | 思考推理（512 tok） | 178.7 | 148.5 | 热态 `pinned_l2`，`serve`，`16K` 上下文 |
| **Ternary Bonsai 2.5 27B** · `PTQ1_0` + 原生 MTP | 代码 / 数学 / JSON（256 tok） | 90.0 / 98.1 / 95.4 | 76.7 / 84.5 / 87.0 | Conditional `WHILE` Graph，3/3 轮 AR==MTP 逐 token 精确一致 |
| **Qwen3.8-27B CRACK** · `IQ2_M` + FastMTP | 代码 / 数学 / JSON（256 tok） | 55.0 / 73.9 / 68.4 | 63.7 / 85.2 / 72.4 | `--mtp-model` 侧挂草稿（对比纯 AR 43.2） |

### 13 套本机模型对比 `llama.cpp b13467`（`pp512 / tg192`）

![13 模型解码吞吐柱状图](docs/benchmarks_decode.svg)

![13 模型短预填吞吐柱状图](docs/benchmarks_prefill_kv.svg)

Vulkan 测试固定加载 `nv-vk64.json` 以选中 RTX 5070 Ti 独显；缺失项对应相应后端尚未支持或超出显存限制的配置。注意 `bench-model` 每次单进程冷启，因此 `Qwen4-35B-A3B` 行为冷态无 `pinned_l2` 预热数据（热态服务吞吐见上方四引擎对比表）。

<details>
<summary>展开 13 模型完整精确数据（pp512 / tg192 / NVML 峰值 MiB）</summary>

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

## 生态项目

- [inferpeak](https://github.com/losewayy/inferpeak) — 跨后端硬件带宽、缓存拐点与算力画像工具，导出 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — 基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散加速扩展。
- [webui](webui/README.md) — 精密仪器风桌面控制台、实时示波器与 Go 单文件启动器（位于 `webui/`）。
- [kernprobe](https://github.com/losewayy/kernprobe) — 差分数值检验与算子 Roofline 分析工具。

## License

MIT（见 [LICENSE](LICENSE)）
