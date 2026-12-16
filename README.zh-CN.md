# fusionrt

面向单张消费级显卡的 C++20 / CUDA / Vulkan 大模型推理引擎。

[English](README.md) | 简体中文

`fusionrt` 让你在一张 12 GB 显存的笔记本显卡上，直接加载上游 **GGUF** 或 **Hugging Face Safetensors**（`FP16`、`BF16`、`FP8`、`NVFP4`），流畅运行 35B 稀疏 MoE、混合注意力、多模态模型和 256K 超长上下文——无需把权重预先转成专有格式。

## 运行架构

```mermaid
flowchart LR
    W["上游权重<br/>GGUF (21+ 量化) / HF Safetensors"] --> P["inferpeak 硬件画像<br/>(cost_model.h)"]
    P --> S["有界显存调度器<br/>热 GPU L1 专家 · 分层主机 MoE · 分页 KV"]
    S --> B["CUDA Graph + MMQ / NVFP4<br/>或 Vulkan 协同矩阵"]
    B --> O["CLI (run / bench) · OpenAI/Anthropic HTTP (:v1) · WebUI · ComfyUI"]
```

- **原权重直读，零转换**：支持 21+ 种 GGUF 量化（`Q4_K`、`Q6_K`、`Q8_0`、`IQ*`、`MXFP4`、`PTQ1_0`、`NVFP4` 等）和 Hugging Face 目录直读。
- **突破单卡显存容量**：结合按需分页 KV（`F16`、`Q8_0`、`K8V4`、`K4V4`、`FP8`）、热 GPU / 冷 CPU MoE 分层驻留与 WDDM 感知 `--fit` 自动流式卸载，在 12 GB 显存内稳定装下 35B MoE 与 256K 上下文。
- **完整推理与服务特性**：支持融合连续合批（`serve --slots N`）、前缀复用、投机解码（`--spec-ngram`、`--draft-model`、`--spec-mtp`、`--dflash2`）、视觉输入（`--mmproj`）、Clover 块扩散及 JSON 文法约束。
- **可独立复用算子库（`fusionrt_ops`）**：`src/cuda/` 作为独立静态库导出量化矩阵乘、`NVFP4` 与 [非因果注意力](docs/NONCAUSAL_ATTENTION.md)，直接供 [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) 调用。

## 快速上手

```bash
# 1. 编译与自检（CMake 3.24+，C++20；CUDA 12.0+ / sm_120 NVFP4 需 12.8+，Vulkan 可选）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. 单次生成（自动分层调度 + K8V4 量化 KV）
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64

# 3. 启动 OpenAI / Anthropic 兼容本地服务
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768
```

完整参数默认值与调度选项见 [命令行与自动调度指南](docs/CLI_GUIDE.md)。

在支持的 CUDA 模型上，`serve` 接收图片后仍可使用原生 MTP 或 DFlash 2。DFlash 2 需要与主模型匹配的草稿权重，候选词元均由主模型验证。配置方式见[命令行指南](docs/CLI_GUIDE.md)。

将[仪表盘资源](webui/README.md#dashboard-without-the-launcher)放到引擎程序旁边后，打开服务端口下的 `/dashboard` 即可实时查看各客户端的请求。`GET /health` 返回当前模型的思考档位，`GET /v1/telemetry/stream` 持续推送进度。

## 实测表现（RTX 5070 Ti Laptop，12 GB）

以下全部数据在 Windows 11（Ryzen 9 8945HX、32 GB DDR5-5600、驱动 621.47）单进程独占显卡、零前缀复用条件下采集。

### Qwen4-35B-A3B 四引擎对比

![Qwen4-35B-A3B 四引擎对比柱状图](docs/benchmarks_qwen4_engines.svg)

- **测试配置与权重口径**：Windows 11 单进程独占显卡、零前缀复用采集。FusionRT 直接加载上游 RadixArk NVFP4（`Q8_0` KV）与分片 `UD-Q4_K_M` GGUF（`Q8_0` KV）；`llama.cpp b13070` 使用同一分片 `UD-Q4_K_M` GGUF（`Q8_0` KV）；Basalt `v0.7.1` 使用预打包 `NVFP4.basalt`（`int8` KV，解码 `--spec 8`）；Strata `q4-lite 0.1.77` 使用 `Compact.strata` + `PLE-Q4.gguf`（`int8` KV，`--spec 0`）。不同权重格式与量化路径各自对应不同配置，不代表等价精度下的核函数对比。

<details>
<summary>展开 Qwen4 精确数值与显存 / RSS 峰值表</summary>

| 引擎 | 16K | 64K | 128K | 256K | Conv | Struct | Prose | 显存峰值 MiB | 主机 RSS 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (NVFP4) | 3,409.6 | 3,291.7 | 3,051.4 | 2,612.3 | 102.79 | 104.63 | 99.14 | 11,749 | 22,456 |
| FusionRT (UD-Q4_K_M) | 2,232.4 | 2,251.0 | 2,054.5 | 1,856.6 | 90.58 | 89.24 | 88.40 | 11,383 | 21,648 |
| llama.cpp (`b13070`) | 1,639.55 | 1,394.00 | 1,308.51 | 1,079.73 | 50.25 | 51.15 | 50.70 | 12,032 | 22,537 |
| Basalt (`v0.7.1`) | 6,166.82 | 4,697.25 | 6,054.11 | 5,824.39 | 128.30 | 109.73 | 115.47 | 12,146 | 21,342 |
| Strata (`q4-lite 0.1.77`) | 2,982.98 | 2,878.75 | 2,750.42 | 2,420.95 | 115.51 | 114.55 | 115.06 | 11,928 | 16,211 |

</details>

### 13 套本机模型对比 `llama.cpp b13070`（`pp512 / tg192`）

![13 模型解码吞吐柱状图](docs/benchmarks_decode.svg)

![13 模型短预填吞吐柱状图](docs/benchmarks_prefill_kv.svg)

Vulkan 测试固定加载 `nv-vk64.json` 以选中 RTX 5070 Ti 独显；缺失项对应相应后端尚未支持或超出显存限制的配置。

<details>
<summary>展开 13 模型完整精确数据（pp512 / tg192 / NVML 峰值 MiB）</summary>

| 模型 / 权重 | FusionRT CUDA | FusionRT Vulkan | llama.cpp CUDA | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B · `AD-IQ3_S/XXS` | 1,049.12 / 80.22 / 11,224 | OOM | 933.97 / 79.81 / 11,441 | 95.88 / 48.18 / 11,031 |
| Gemma 4 E2B IT · `Q4_K_M` | 23,542.12 / 260.79 / 5,162 | 6,148.77 / 125.48 / 5,054 | 21,999.08 / 237.89 / 3,523 | 23,151.76 / 207.48 / 3,386 |
| Gemma 4 E4B IT · `Q4_K_M` | 10,284.00 / 157.45 / 6,652 | 3,711.24 / 81.63 / 6,529 | 9,644.86 / 135.93 / 5,111 | 9,678.93 / 130.17 / 4,983 |
| Qwen3-0.6B · `Q4_K_M` | 43,714.54 / 756.66 / 2,326 | 21,688.62 / 411.29 / 2,125 | 32,543.59 / 617.49 / 2,965 | 33,971.49 / 499.93 / 2,881 |
| Qwen3-0.6B · `Q6_K` | 36,027.51 / 644.73 / 2,440 | 20,385.35 / 371.97 / 2,215 | 27,446.40 / 539.33 / 3,059 | 30,523.97 / 490.39 / 2,974 |
| Qwen3.5-2B · `Q4_K_M` | 17,036.14 / 358.81 / 3,142 | 不支持 | 15,629.91 / 307.38 / 3,223 | 15,169.38 / 262.55 / 3,161 |
| Qwen3.5-2B · `Q6_K` | 14,467.65 / 296.41 / 3,480 | 不支持 | 13,998.86 / 278.19 / 3,501 | 14,635.32 / 248.89 / 3,437 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 16,497.42 / 338.68 / 3,230 | 不支持 | 15,836.98 / 304.98 / 3,379 | 15,491.40 / 258.31 / 3,217 |
| Qwen3.8-27B CRACK · `IQ2_M` | 1,001.52 / 40.12 / 11,618 | 不支持 | 1,033.87 / 38.15 / 11,121 | 109.94 / 28.62 / 10,635 |
| Qwen3VL-4B · `Q4_K_M` | 7,455.49 / 200.36 / 4,368 | 不支持 | 8,014.79 / 168.34 / 5,309 | 7,398.07 / 165.29 / 5,765 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 370.42 / 83.56 / 11,383 | 不支持 | 495.45 / 49.35 / 10,921 | 264.93 / 29.46 / 11,383 |
| Qwen4-35B-A3B · `NVFP4` | 268.03 / 101.35 / 11,749 | 不支持 | 不支持 | 不支持 |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,482.95 / 75.11 / 8,626 | 不支持 | 不支持 | 不支持 |

</details>

## 生态项目

- [inferpeak](https://github.com/losewayy/inferpeak) — 跨后端硬件带宽、缓存拐点与算力画像工具，导出 `device_profile.<backend>.json`。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — 基于 `fusionrt_ops` 的 ComfyUI GGUF 与 `NVFP4` 扩散加速扩展。
- [webui](webui/README.md) — 精密仪器风桌面控制台、实时示波器与 Go 单文件启动器（位于 `webui/`）。
- [kernprobe](https://github.com/losewayy/kernprobe) — 差分数值检验与算子 Roofline 分析工具。

## License

MIT（见 [LICENSE](LICENSE)）
