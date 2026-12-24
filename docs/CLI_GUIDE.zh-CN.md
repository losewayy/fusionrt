# FusionRT 参数与自动调度说明书

[English](CLI_GUIDE.md) · **简体中文**

## 一、默认配置与适用条件

最简启动只需指定模型。将下面的路径换成本地权重路径：

```bash
fusionrt serve --model /path/to/model.gguf
```

未使用预设、也没有显式指定参数时，服务仅监听本机 `127.0.0.1:21493`，上下文窗口为 4,096 个词元，不会自动扩到模型标称长度。输入（含模板、系统提示、历史和工具定义）与生成共用窗口。输入占满窗口时，服务返回 HTTP 400（`context_length_exceeded`）。按模型和设备能力选择 `--max-seq`，并为回答留出空间。端口冲突时用 `--port` 指定空闲端口，同时更新客户端地址。

使用标准分片 GGUF 时，把所有分片放在同一目录，保留原文件名，向 `--model` 传入第一片，例如 `model-00001-of-00003.gguf`。无需合并文件。即使第一片只含元数据，`fusionrt inspect --model` 也会统计所有分片的张量和参数。

FusionRT 根据硬件、权重和可用资源选择默认配置。可以通过下表中的参数手动覆盖。

| 自动启用的能力 | 默认行为 | 如何手动关闭 / 覆盖 |
|---|---|---|
| **硬件画像（`--profile`）** | 先查 `FUSIONRT_DEVICE_PROFILE`，未设置时依次查当前目录、可执行文件目录、`~/.fusionrt/`。每个目录优先选对应后端的 `device_profile.cuda.json` 或 `device_profile.vulkan.json`，缺少时再找 `device_profile.json`。CUDA 以 UUID 匹配，自动发现的画像不匹配时记录原因 | `--profile FILE` 指定文件，不匹配时退出。`--no-profile` 禁用环境变量和自动发现 |
| **CUDA Graph** | 跟随硬件画像推荐；`--fit` 分层时可回放符合条件的 GPU 常驻前缀，Vulkan 不支持 | `--graph` / `--no-graph` |
| **弹性显存（`--elastic-vram`）** | 默认开启。CUDA 下热专家可借用空闲显存；KV 和稀疏注意力索引增长时按实际映射页归还。WDDM 下普通解码和投机验证都检查显存压力；Vulkan 可按显存余量暂停或恢复动态专家缓存准入 | `--no-elastic-vram` |
| **KV Cache 精度（`--kv-dtype`）** | 默认 `auto`，加载时确定格式。前缀能否复用取决于历史和可恢复的状态。取消时若无法恢复检查点，服务会清空该槽位的历史。CUDA 额外支持 `nvfp4`（Blackwell 原生 4-bit）与 `tq3` | `--kv-dtype f16\|bf16\|fp8\|q8_0\|k8v4\|k4v4\|nvfp4\|tq3\|f32` |
| **弹性主机二级缓存（`--pin-l2`）** | CUDA 混合 MoE 默认 `auto`。冷专家优先放入可供 DMA 读取的锁页内存，其余可用普通内存补足。只读专家池会在内存紧张时回收缓存，也会在后续请求或解码过程中尝试补回 | `--pin-l2 GiB`、`--pin-l2 0`、`--no-pin-l2` 或 `--ram-reserve-mib MiB` |
| **MoE 热度表（`--moe-fprof`）** | 自动发现同目录 `<模型名>.fprof` 或 `~/.fusionrt/fprof/<模型名>.fprof`；未命中时按首次预填热度实时重排常驻顺序 | `--moe-fprof FILE`、`--save-moe-fprof FILE` 或 `--no-moe-fprof` |
| **超显存自动分层（`--fit`）** | 默认开启（仅 CUDA）；显存装得下时零开销且保持 CUDA Graph，装不下时自动把溢出层流式卸载到内存 | `--no-fit`（超显存时直接拒载） |
| **混合 MoE 物理核亲和性** | 默认 `auto`（存在 CPU 冷专家时优先分散到不同物理核，减少超线程争抢；全 GPU 模型不启动 CPU 线程池） | `--cpu-affinity none` 或 `--threads N` |
| **采样参数与聊天模板** | 自动读取模型 `generation_config.json` / GGUF `general.sampling.*` 元数据与内置 Jinja2 / 家族模板；客户端未传参数时遵循模型官方推荐配置 | `--temp` / `--top-p` / `--top-k` / `--chat-template` / `--chat-template-file` |
| **原生 MTP / FastMTP 投机解码** | 默认关闭。模型自带原生 MTP / NextN 权重可用 `--spec-mtp`（CUDA 12.4+ 自动启用设备侧 Conditional `WHILE` Graph 早停），也可通过 `--mtp-model GGUF` 挂载外部 FastMTP 权重 | `--draft-tokens N` 固定深度，`--draft-tokens auto` 自适应，`--mtp-draft-head auto\|native\|q4` |
| **多模态视觉投影（`--mmproj`）** | `serve`（非块扩散）、`run --image` 和 `inspect --device-memory` 扫描同目录的 `mmproj*.gguf`，按模型身份和输出宽度匹配。CUDA 还可使用主模型内置的受支持视觉编码器 | `--mmproj PATH` 指定视觉来源，或 `--no-mmproj` 禁用 |
| **IR 融合与共享 KV 尾部裁剪** | 默认全部开启（`row-prune=last`） | `--unfused` / `FUSIONRT_PREFILL_ROW_PRUNE=off` |

每次自动启用硬件画像或伴生 `mmproj` 时，启动日志都会打印一行 `auto-config:` 提示，透明可查。

### Qwen4-35B-A3B 在 Blackwell 上使用 DFlash 2

CUDA 下，`UD-Q4_K_M` 分片 GGUF 和 RadixArk NVFP4 Safetensors 都可以直接使用匹配的 DFlash 2 草稿目录。把示例路径换成本地路径，按权重格式选一条命令。下面的上下文长度和 KV 格式已在 RTX 5070 Ti Laptop 12 GB 上验证。

```sh
fusionrt serve --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --kv-dtype nvfp4 --max-seq 262144 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2
fusionrt serve --model /models/Qwen4-35B-A3B-NVFP4 --kv-dtype nvfp4 --max-seq 262144 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2
```

* 如果原来的启动命令带有 `--spec-ngram 7`，请用 `--dflash2 目录` 替换它。没有草稿权重时仍可单独使用 N-gram。
* 在 `/health` 中确认 `speculative_mode` 为 `dflash2`。再检查单次请求的 `fusionrt_diagnostics.speculative_active`、`spec_proposed` 和 `spec_accepted`，确认实际验证和接受情况。
* 用 `/health` 的 `warmup_state` 查看当前状态。对比首次请求和预热后的表现时，查每条请求自己的 `warmup_at_start`。启用懒加载时，`/v1/telemetry/stream` 会在模型加载、休眠和卸载时发布 `lifecycle`，即使期间没有请求完成。仪表盘据此刷新内存状态。

### Swift-Qwen4 混合量化版

以下命令使用普通自回归解码；追加 `--dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2` 可启用投机解码。指定包含配置、分词器和全部分片的原始目录，`--kv-dtype nvfp4` 只指定 KV 缓存格式。专家层保留各自的 NVFP4 或 FP8 权重，其中 FP8 专家在 CPU、CUDA Tensor Core 与 L1/L2 缓存间统一采用零膨胀 128 B 对齐平面 `ChannelFp8` 布局，并配合双层弹性主机 L2 与 L1↔L2 换出回收。

```sh
fusionrt serve --model /models/Swift-Qwen4-35B-A3B-mixed-NVFP4-FP8-PLE-NVFP4 --kv-dtype nvfp4 --max-seq 262144
```

在 RTX 5070 Ti Laptop 12 GB 上验证了上述上下文配置。该路径已启用融合平面 `ChannelFp8` Gate+Up+激活 / BF16 down-projection Tensor Core 预填、紧致行 PLE `PrefetchVirtualMemory` 去重预取与硬件 FP8 解码加速，基础文本、视觉、工具调用及[多轮缓存回放](#多轮-agent-缓存回归)均已通过；配合 RadixArk DFlash 2 在短上下文与 14K 上下文下实测均快于自回归解码，但 256K 满长任务质量和与原版 Qwen4 的长任务对比尚未验证。详见[权重布局与限制](MODEL_COMPATIBILITY.zh-CN.md#swift-qwen4)。

---

## 二、全参数速查表

### 1. 基础与服务入口

| 参数 | 默认值 | 作用说明 | 边界与注意 |
|---|---|---|---|
| `--model PATH` | 必填 | 主模型路径（`.gguf` 或 Safetensors 目录） | — |
| `--backend cuda\|vulkan` | `cuda`（编译了 CUDA 时） | 选择计算后端 | Vulkan 不支持 `--fit`、`--cpu-affinity`、`--threads`、KV 字节预算和 `--block-diffusion` |
| `--vk-device N` | `0` | 选择 Vulkan 设备编号 | 仅 `--backend vulkan` |
| `--host` / `--port` | `127.0.0.1` / `21493` | `serve` 监听地址与端口 | — |
| `--dashboard-port` | 不额外监听 | 让 `serve` 在单独的本机端口提供只读仪表盘 | 需安装 `dashboard/`，选择与 API 不同的空闲端口 |
| `--preset NAME` / `--preset-file PATH` | 不启用 | 从 `presets.json` 载入已保存参数并前置到命令行 | 默认依次查找 `FUSIONRT_PRESETS_FILE`、`./presets.json`、可执行文件目录、`~/.fusionrt/presets.json`。命令行后传参数覆盖预设；`fusionrt presets` 查看列表 |
| `--max-seq N` | `4096` | 单条上下文最大长度上限 | 低于模型元数据 `context_length` 时启动日志会提示；跑 32K/256K 长上下文时按需调大并搭配压缩 KV |
| `--slots N` | `1` | 请求的槽位数 | CUDA 可同时调度多个请求，Vulkan 用于多槽前缀缓存。开启多槽时不会自动启用单槽 `--spec-mtp` |

Vulkan 服务的 `GET /health` 用 `slots` 表示前缀缓存槽数，`scheduler_slots` 表示同时调度的请求数，目前为 1。`kv_dtype_requested` 保留启动选项，`kv_dtype` 显示加载时确定的格式。无论自动选择还是显式指定，显存压力和会话重置都不会改变已分配的 KV 布局。`kv_pages` 统计分配的物理页数，`kv_bytes` 和 `kv_reserved_bytes` 均为固定 KV 池的字节数，共享层只计一次。`ssm_bytes` 包含递归状态、回滚缓冲和各槽检查点。

#### 多槽调度与前缀复用

启动 `serve --slots 4` 后，用 `GET /health` 检查实际配置。

| 要确认的行为 | 查看位置 |
|---|---|
| 能否同时推进多个请求 | `scheduler_slots` 是调度槽数，大于 1 时 `continuous_batching` 为真。CUDA 开启投机解码、块扩散或 MoE 路由追踪时，服务串行调度。 |
| 哪些请求一起解码了 | `fused_decode_enabled` 表示已加载模型支持融合且服务已启用该路径。懒加载前为假。查看响应的 `fusionrt_diagnostics.fused_decode_steps` 或 `/v1/telemetry` 已完成请求的同名字段，大于 0 表示该请求参与过融合。只有一个请求就绪、带图输入或模型含 GDN 层时，都可能为 0。 |
| 重试时复用了多少 | 对照每次的 `cached_tokens`、`prefilled_tokens` 和 `first_token_ms`。CUDA 在能恢复的前缀中比较节省的预填时间与从主机或磁盘回读的代价。非 MTP 路径优先复用能直接返回完整提示末尾 logits 的检查点。普通注意力模型每槽仅为最近的提示保留一行 logits，缺失时可重算最后一个词元。 |

例如，重复发送同一条提示时，若 `cached_tokens == prompt_tokens` 且 `prefilled_tokens == 0`，说明无需重新预填。恢复状态仍可能花费时间，已完成请求此时会省略 `prefill_tok_s`。只追加少量词元时，固定开销对预填速率影响很大；比较续聊体验时请在相同历史和相同追加内容下看首词耗时。

CUDA 多槽共用一个 KV 池。`--max-seq` 限制每条会话的长度，`--kv-vram-mb` 限制整个池的显存用量。预算自动且权重全部驻留时，引擎可用放置权重后剩余的显存增加池容量，最多为每槽容纳一条完整上下文。启动日志的 `pool_budget_bytes` 是上限，实际按需分配。用 `/health` 的 `kv_vram_budget_bytes` 和 `kv_reserved_bytes` 分别查看当前池的预算与已分配量。预算为零表示没有单独设限或模型尚未加载。

多个请求不必各自预留整条上下文。CUDA 随生成进度按页扩容。空间不足时，较早的请求优先推进；后来的请求可能暂停。引擎会先为无法重算的状态留出后备页，必要时用已有词元重建可回放的文本状态，不会再次采样或向客户端重复发送已生成的内容。并发请求可能轮流推进，只有 `fused_decode_steps` 才能确认共享了解码计算。

即使提示完全命中，切换会话时也可能需要把页搬回显存。`host_kv_pages` 和 `nvme_kv_pages` 是当前页数。要判断期间是否发生换页，可比较同一池两次 `/health` 中的 `kv_page_ins` 和 `kv_page_outs`。两者累计成功换入和换出显存的物理页数，共享页换出一次只计一页，双向交换各计一次。计数在池释放时归零，不统计持久化前缀导入。

在含递归状态的 CUDA 模型上，回退一段再修改提示时，能复用多长取决于还保留着哪些检查点。引擎会在近期和较早的历史之间分配空间；QSA 稀疏索引的 `pooled_k` 留在实时缓冲区而不写入前沿检查点，并共享归档备份以减少重复占用。自动预算下，必要的检查点可使用剩余普通内存，再借用空闲的主机 KV 容量。其他请求确实需要这些页时，引擎可以释放独占的旧检查点。可用空间越少，回退时需要重算的部分可能越多。

Vulkan 的所有槽共享一条上下文大小的 KV 页池，每页 128 个词元。增加 `--slots` 只增加可记录的会话数。若轮流重试时持续未命中，先看 `/health` 的 `kv_pages`。对没有共同前缀的会话，把每条已缓存历史（含生成部分）的词元数分别除以 128，向上取整后相加。共享的完整前缀页只需计一次。

例如，四条独立的 719 词元提示各生成 16 个词元，每条占 6 页，共需 24 页。`--max-seq 2048` 只有 16 页，依次访问四条会话可能每次都要重新预填。若显存和模型上下文允许，`--max-seq 4096` 提供 32 页，足以保留这组历史。

Vulkan 重试相同的纯文本提示时，优先复用原槽，新生成的内容会替换原回答。要沿用原回答，请在下一次请求里带上完整历史。下表说明如何从日志中的 `prefilled_tokens` 判断重算量。

| 重试条件 | 预填行为 |
|---|---|
| 完整提示仍在，普通贪心模式不变 | 可直接复用首选词元 ID，重算 0 个词元。 |
| 完整提示仍在，使用随机采样或 JSON 约束 | 这两种模式每槽最多在主机保存一行原始分数（词表大小 × 4 字节）。命中后按当前参数重新采样或施加约束，换种子也可以重算 0 个词元。 |
| 在普通贪心与需要原始分数的模式之间切换 | 两种记录不能互换。即使全部提示词元相同，也需重算末行。 |
| 模型含 GDN 状态或启用原生 MTP | 不复用上述末行输出。GDN 需要恢复匹配的状态检查点，可能要重算多个词元。 |

CUDA 融合解码时，各请求独立维护采样历史和随机数状态。同一批中有多个请求需要在 CPU 采样时（例如 `top_k=0` 的全词表随机采样），可并行处理这些行。GPU Top-K 和正在执行 JSON 约束的行走各自的路径。

测并发吞吐时，用所有请求实际生成的词元总数除以从发出首个请求到收到最后一个完整响应的时间。各请求的 `decode_ms` 会重叠。复测时固定输入、采样参数和请求顺序，并记录实际 KV 格式、前缀命中长度和融合步数。命中长度改变后，预填批宽也可能改变。即使种子相同，甚至使用贪心解码，后续输出也可能不同。

#### 固定种子复测

`run`、`chat` 和 `bench-real` 接受 `--seed 42`。`serve` 启动时不接受这个选项。请在每个请求体中传 `"seed": 42`。省略 `seed` 或传 `null` 时，服务会为该请求生成新种子。

`bench-real` 默认使用贪心解码（`--temp 0 --top-k 1`）。复测随机采样时需同时指定温度和候选范围。例如，复测 Qwen4-35B-A3B NVFP4 的生成配置可用 `--temp 1 --top-k 20 --top-p 0.95 --seed 42`。仅修改温度仍会保留一个候选。

即使固定种子，调度和计算路径也可能影响生成结果。排查时保持权重、输入词元、采样参数、输出长度和请求顺序一致，分别记录冷启动与前缀命中结果。

在笔记本上切换外接显示器后，先核对各次启动时的实际放置。独显驱动外屏时，桌面也会占用显存。对于 CUDA 稠密模型，查看 `/health` 的 `placement.gpu_resident_layers`、`total_layers` 和 `host_streamed_weight_bytes`。例如，52 层中有 25 层常驻时，前向计算需要分批传入其余 27 层的权重。对于 MoE，还要记录 `gpu_resident_experts` 和锁页缓存的预热状态。按显示配置和实际放置分组比较，避免把常驻层数的变化算作版本收益。

复测预填时，分开记录服务就绪后的首次长请求、连续长请求和长解码后的长请求。即便三者均为零前缀命中，耗时也可能不同。比较相同输入的 `prefill_ms`，再查看客户端收到首个非空片段和首段正文的时间。若生成提前结束，保留实际输出长度，单独报告该条结果。

[bench_regression_suite.py](../scripts/bench_regression_suite.py) 只做快筛。单次配对的 `PASS` 不能替代[固定版本串行 ABBA 验收](BENCHMARK.zh-CN.md)。先用固定对照程序加 `--output base.json` 保存结果，再用候选程序加 `--compare base.json --output candidate.json`。两次都要传 `--bin` 和相同的 `--models-root`，保持模型文件、筛选条件和 `--quick` 设置一致。旧报告若缺少 `args`，需用基线程序重新采集。脚本只比较本次选中的用例，仍需核对两次的用例清单和实际放置。

- `bench-model` 分别比较 `pp` 和 `tg` 的中位吞吐。快速模式跳过 28K 和 64K 用例。256K 长会话需另测。
- `bench-real` 逐项比较各输入的首次预填吞吐，另比较各项热解码吞吐的平均值。查看 JSON 中的 `runs` 可核对具体输入长度和生成长度。
- 排查 CUDA MoE 等待时，设置 `FUSIONRT_MOE_WAIT_PROFILE=1`，正常退出释放专家池后查看 `MoE async wait`。计数按单行和多行分组，累计各层 GPU 等待异步专家结果的纳秒数。它包含调度和计算等待，无法单独推算磁盘或 PCIe 耗时。正式计速前取消诊断变量。

- **DFlash 2** 会根据实测耗时等信息选择验证宽度。宽度改变后，草稿提案和随机抽样的顺序可能变化。可加 `--no-adaptive-draft` 关闭宽度自适应，保留原采样参数，对比 `spec_proposed`、`spec_accepted` 和输出文本。两次文本不同本身不能证明采样分布有偏。
- **动态 MoE** 即使关闭投机，专家在 CPU 和 GPU 上的计算也可能有数值差异。先比较两次普通解码，再比较投机解码。若普通解码已经分叉，用相同输入词元[对照冷热路径的 logits](MODEL_COMPATIBILITY.zh-CN.md#3-检查-cuda-moe-放置)。

#### 断开生成后重试

客户端在生成过程中断开连接后，重试时请重新发送完整提示。若想续写已经收到的部分回答，请把这段内容也放回输入。缓存命中只减少预填工作，每次请求仍按当前参数生成。

- CUDA 会尝试回退到可恢复的提示前缀。需要递归状态的模型依赖完整的检查点。
- Vulkan 分页缓存可以保留已完成预填的纯文本提示，丢弃取消的生成后缀。含 GDN 的模型回退到预填检查点。例如 2428 个提示词元命中 2304 个时，还要重算 124 个。预填中途取消或带图请求不能依赖此行为。

排查时，先在 `GET /v1/telemetry` 的 `recent` 中确认原请求的 `phase` 为 `cancelled`，再查看重试请求的 `cached_tokens` 和 `prefilled_tokens`。如果客户端断开前服务端已经完成生成，记录可能是 `completed`。

启动前设置 `FUSIONRT_TRACE_PREFIX=1` 可查看 CUDA 前缀选择。日志中 `longest_common` 是本次评估的候选里最长的公共前缀，`selected_common` 是选中候选的公共前缀，`restored` 是实际复用量。若公共前缀很长但恢复很短，可结合 `CUDA checkpoint` 日志检查主机预算淘汰、提示滚动替换和槽内数量限制。该诊断只记录长度、来源标志和原因，不记录词元内容。已淘汰的历史不参与比较。

在 `active` 中看到 `phase=prefill` 时，`prefill_progress` 表示这次需要新计算的提示部分完成了多少。若同时有 `prefill_partial=true`，进度还计入了当前块已完成的层。即使进度大于零，`prefilled_tokens` 也可能仍为零。不要用这个百分比预测重试能命中多少词元。

Qwen4 的 CUDA 长提示逐层预填会在层边界检查取消。已经提交的 GPU 工作需要收尾，借用的专家显存也要恢复。以同一条 4155 词元提示为例，预填到约 2.48% 时断开，重试需重新处理全部提示。改在收到首批生成片段后断开，重试命中了全部 4155 个词元。两次都使用 Qwen4-35B-A3B NVFP4 与 DFlash 2，实际命中量还取决于保留的检查点。

#### 全词表采样

温度大于零时，CLI 的 `--top-k 0` 或请求中的 `"top_k": 0` 取消候选数量限制。省略该参数时，模型或服务的默认设置仍可能限制候选数量。`top_p` 和 `min_p` 继续生效。例如 `top_k=20` 时，`top_p` 按前 20 个候选的总权重计算阈值。改为 `top_k=0` 后，阈值按所有可选词元的总权重计算。

核对生效的参数时，Chat、Responses 和 Messages 可查看 `fusionrt_diagnostics.sampling`。使用 `/v1/completions` 时，请查看 `/v1/telemetry/stream` 中对应请求的 `sampling` 字段。

共享 CPU 采样器按分数区间分组，再按原始分数降序、同分词元 ID 升序排序。分组不舍弃候选。排序期间，每个并行处理的全词表行需要额外的主机临时空间。以 64 位 Windows 上 262144 个有效候选为例，候选副本约 4 MiB，分组偏移表约 108 KiB。估算峰值时要考虑同时处理的请求和投机验证行数。

#### Responses 多轮对话

调用 `/v1/responses` 或 `/v1/responses/input_tokens` 时，将要保留的历史消息、工具调用和工具结果按顺序放入 `input`，再追加本轮问题。使用托管模板的客户端需先展开模板，将指令和消息分别传入 `instructions` 和 `input`。本地 KV 缓存只能复用请求中已有的前缀。

服务无法通过 ID 查找外部会话、先前的响应或托管模板。给 `conversation`、`previous_response_id` 或 `prompt` 传入任何非 `null` 的值时，两个接口都会在推理前返回 HTTP 400。可省略这些字段或显式传入 `null`。

#### 生成前计算输入长度

将文本或图文请求发到 `POST /v1/messages/count_tokens` 或 `POST /v1/responses/input_tokens`，读取响应顶层的 `input_tokens`。沿用生成时的系统提示、消息历史、工具定义和思考设置，服务会用本地模型的模板和分词器计算完整提示长度。超过当前上下文也能计数，方便客户端决定要裁掉多少历史。

计数不进入推理队列，不会加载或唤醒模型。配置视觉编码器后，服务在 CPU 上解码图片，按生成时的缩放和合并规则计算图片及边界标记所占的词元，包含预置图片。未配置视觉编码器时，图片请求返回 400。计数包含可复用前缀。核对实际用量时，Responses 直接看 `usage.input_tokens`，Messages 要加上 `usage.cache_read_input_tokens`。

#### 判断输出是否截断

如果工具调用已经完成，后续正文或思考却达到输出上限，流式和非流式响应都会保留该调用。此时 `/v1/chat/completions` 的 `finish_reason` 为 `length`，`/v1/messages` 的 `stop_reason` 为 `max_tokens`。如果最后一个输出块恰好是完整工具调用，这两个字段分别为 `tool_calls` 和 `tool_use`。

当 `/v1/responses` 达到输出上限而文本或思考仍未结束时，响应和末尾输出项的 `status` 都是 `incomplete`，`incomplete_details.reason` 为 `max_output_tokens`。流式客户端收到 `response.output_item.done` 时也要检查 `item.status`。该事件表示此项不会再有增量。先前已完成的工具调用仍为 `completed`，截断的工具参数仅作为文本保留。

回放工具调用时，Chat 的 `tool_calls[].function.arguments` 和 Responses 的 `function_call.arguments` 都可传 JSON 对象或编码该对象的字符串。仍需保留 Chat 的工具调用 `id` 或 Responses 的 `call_id`，用于匹配工具结果。服务返回的 `arguments` 仍为字符串。

#### 并行工具结果的顺序

并行工具可以按完成顺序回传结果。每条结果都要带上对应的调用 ID，即使多个调用使用同一个工具。原生模板会将连续的结果按调用顺序排列，图片和错误信息随对应结果一起移动。即使两次调用之间有推理摘要，或调用分属多条助手消息，仍按调用 ID 匹配原始顺序。中间有用户正文时不会跨正文重排。自定义 Jinja 模板收到原始消息顺序和调用 ID。

在 Responses 流中，按 `item_id` 拼接 `response.function_call_arguments.delta`，它对应输出项的 `id`。用 `call_id` 回传执行结果。思考项也会占用 `output_index`，因此第一个函数调用可能从索引 1 开始。如果只需要完整参数，可以等 `response.completed` 后读取 `response.output`，避免重复执行增量和最终结果。

例如，下面的 Python 代码从已完成的响应中提取两次 `lookup`，用本地示例数据模拟逆序完成。这里 `request` 是使用数组形式 `input` 的原请求，`response` 是完成事件中的 `response` 对象。将 `followup` 发送到 `/v1/responses` 即可继续对话。

```python
import json

codes = {"Paris": "COBALT-731", "Tokyo": "JADE-572"}
results = []
for item in reversed(response["output"]):
    if item["type"] != "function_call":
        continue
    if item["status"] != "completed" or item["name"] != "lookup":
        raise ValueError("Unexpected tool call")
    city = json.loads(item["arguments"])["city"]
    results.append({"type": "function_call_output",
                    "call_id": item["call_id"], "output": codes[city]})

followup = {**request, "tool_choice": "auto",
            "input": request["input"] + response["output"] + results}
```

#### 工具名称与别名

Chat 和 Responses 可通过 `tool_choice` 限制本轮可用的函数。先在 `tools` 中声明函数，再按接口传入以下对象之一。

- Chat 使用 `{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"lookup"}}]}}`。
- Responses 使用 `{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"lookup"}]}`。

`auto` 允许直接回答，`required` 要求调用至少一个允许的函数。仅允许列表内的声明会传给模板，输出必须精确匹配函数名。改变列表可能影响前缀缓存命中。未声明的名称、非函数工具和空的必选列表会返回 400。

未设置 `allowed_tools` 时，解析模型输出先在请求声明的全部工具中查找精确名称。找不到时才尝试恢复别名，且必须唯一匹配。例如，同时声明 `mcp__fs__edit` 和 `mcp_fs_edit` 后，`mcp.fs.edit` 存在歧义，服务不会将它作为工具调用返回。即使 `tool_choice` 指定了前者，后者的参数也不会被转交给前者。

#### 强制工具调用与停止串

要求必须调用工具或指定工具名时，如果生成在首个有效调用完成前自然结束或命中停止串，非流式请求返回 HTTP 500，已开始的流式请求发送错误事件。客户端应检查流中的错误，避免将截断的参数交给工具执行。若触发的是输出词元上限，服务仍按各协议报告长度不足。

Qwen4 在 `tool_choice` 要求调用工具或指定函数名时会关闭该轮思考。检查 `fusionrt_diagnostics.reasoning`，即使 `requested_effort` 是 `high`，也可能看到 `effective_effort` 为 `off`、`source` 为 `forced_tool`。工具返回后若允许直接回答，将下一轮设为 `auto`。思考设置或工具前缀随之变化时，回传全部历史也可能出现零缓存命中。用 `usage.input_tokens_details.cached_tokens` 核对 Responses 的实际复用量。

#### 每轮最多调用一个工具

默认允许模型在一轮里提出多个工具调用。需要按顺序执行时，在 `/v1/chat/completions` 或 `/v1/responses` 请求中设置 `"parallel_tool_calls": false`。`/v1/messages` 使用 `"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}`。

流式和非流式响应都只返回第一个成功解析的调用。自动选择时也可以直接回答。客户端执行工具后，带上调用 ID 和结果继续请求，让模型决定下一步。此设置仅约束当前轮的输出，保留历史中的并行调用。

### 2. 硬件画像、显存与 KV 调度

| 参数 | 默认值 | 作用说明 | 边界与注意 |
|---|---|---|---|
| `--profile FILE` / `--no-profile` | 自动发现 | 加载 `inferpeak` 导出的硬件画像（GPU/CPU/PCIe 实测带宽与 Graph 推荐） | 可用 `inferpeak --backend cuda --device 0 --calibrate --profile-dir ~/.fusionrt` 导出（目录需已存在）；`device_profile.v1` 支持 `heuristic_l2_bytes`、`l2_size_bytes` 回退、`pcie_d2h_latency_us`、`pcie_latency_source` 及可空的可选上限字段 |
| `--graph` / `--no-graph` | 自动开启 | 强制开启或关闭 CUDA Graph | 流式 `--fit` 只回放符合条件的常驻前缀，Vulkan 不支持 |
| `--elastic-vram` / `--no-elastic-vram` | 开启 | CUDA 按实际映射页在多个专家池间分配可借显存。WDDM 下在请求边界、首次解码、跨入新 KV 页及图捕获前检查余量。出现本地显存降级时，优先归还有主机副本的专家占用，避免立即借回刚释放的空间。 | 关闭时保留保守的 WDDM 预留，停用降级反馈 |
| `--kv-dtype` | `auto` | KV Cache 格式：`auto`、`f32`、`f16`、`bf16`、`fp8`、`q8_0`、`k8v4`、`k4v4`；CUDA 额外支持 `nvfp4`、`tq3` | 加载时一次性定死，运行期不切换；Blackwell 跑 256K 长上下文推荐 `nvfp4`，通用显卡推荐 `q8_0` 或 `k8v4` |
| `--fit` / `--no-fit` | 开启（CUDA） | 稠密大模型超显存时自动分层流式卸载 | 显存足够时不流式上传；分层时预算允许则采用双缓冲异步预取，否则使用单缓冲 |
| `--kv-vram-mb` / `--host-kv-mb` | 默认自动（CUDA `serve`） | 显存 KV 池 / 主机 KV 分页的预算，单位 MiB | 省略 `--host-kv-mb` 时，按权重加载方式、可用内存、预留量、上下文和锁页余量规划。递归状态按快照需求分配，必要快照可以借用未占用的自动 KV 预算。显式传值固定主机 KV 预算，`--host-kv-mb 0` 关闭主机 KV 分页，不会关闭前缀缓存 |
| `--nvme-kv-dir PATH` / `--nvme-kv-gb GiB` | 未指定目录 / 自动预算（CUDA） | 指定运行期间 KV 换页目录和整数 GiB 预算，显式传 0 禁用该池的 NVMe 换页 | 目录本身不保证会换页。用 `/health` 的 `nvme_kv_budget_bytes`、`nvme_kv_bytes` 和页计数核对；跨重启复用文本前缀另用 `--kv-cache-dir` |
| `--gdn-state-dtype` | `fp32` | GDN 递归状态存储精度：`fp32`、`bf16` | 仅 CUDA。`bf16` 把递归状态显存砍半（多槽并发收益翻倍）；内部递推仍严格 FP32 累加，仅写回时单次 RNE 舍入。BF16 状态下预填走逐 token 通用路径（chunked 快路径与 r1 寄存器路径自动禁用），与 `--block-diffusion` 互斥。长程数值质量建议先用 `kernprobe quality-diff` 对拍后再启用 |

#### 按需加载和空闲释放（CUDA serve）

```sh
fusionrt serve --model ./model.gguf --lazy --idle-sleep 60 --idle-unload 300
```

`--lazy` 启动时读取模型元数据，首个通过输入解析的推理请求触发权重加载。查询 `GET /health`、发送无效 JSON 或空消息列表都不会唤醒模型。实际可用上下文长度取决于加载后的内存分配，超长请求仍可能触发加载。

示例中，队列连续空闲 60 秒后休眠，空闲满 300 秒后卸载。两个计时器可单独使用，默认均为 0（关闭）。如果卸载时间早于或等于休眠时间，服务直接卸载。正在生成的请求不受空闲计时器限制。

| `GET /health` 中的 `lifecycle` | `loaded` | `sleeping` | 下次推理 |
|---|---|---|---|
| `unloaded` | false | false | 加载权重 |
| `sleeping` | true | true | 唤醒已加载的模型 |
| `ready` | true | false | 使用当前模型 |

#### 健康检查与流式错误

检查 `GET /health` 时，把 HTTP 状态码和 `lifecycle` 一起看。仅凭 `service_ready=false` 重启服务，会打断正常的按需加载流程。

| 观测结果 | 客户端处理 |
|---|---|
| HTTP 200，`unloaded` 或 `sleeping` | 可直接提交推理请求。若使用 `--lazy`，一直轮询等待 `ready` 无法触发首次加载。 |
| HTTP 200，`ready` | 可提交请求。即使 `warmup_state=warming`，服务也可以在后台预热锁页缓存期间推理。 |
| HTTP 503，`fatal_gpu_error` | 停止向该进程发送推理请求，记录 `fatal_error` 并重启服务。触发故障的请求保留原始错误。新请求、排队请求和其他正在生成的非流式请求返回 503。其他已开始的流通过 SSE 报错。 |

推理请求也可能因队列已满收到 503。此时先查 `/health` 确认原因。若 `stalled=true`，`GET /health` 会返回 HTTP 503（`status="stalled"`、`service_ready=false`），可用 `stall_phase`、`stall_detail` 和 `stall_seconds` 定位停滞阶段。停滞告警本身不会终止正在执行的生成。

SSE 已经开始后，HTTP 状态码无法反映后续推理失败。`/v1/completions` 和 `/v1/chat/completions` 的客户端应检查每个 JSON 数据帧的顶层 `error` 字段，收到错误后即使看到 `[DONE]` 也应将本次请求记为失败。`/v1/responses` 和 `/v1/messages` 的客户端应处理 `event: error`。

#### 跨进程复用文本前缀（CUDA）

为 `serve` 或 `run` 指定 `--kv-cache-dir`，下次启动时指向同一目录。示例使用本机私有目录。

```sh
fusionrt serve --model /path/to/model.gguf --max-seq 65536 --kv-dtype nvfp4 --kv-cache-dir ./private-cache --idle-unload 60
```

服务空闲卸载时会尝试写出可恢复的状态。等卸载完成后再结束进程，强制终止可能丢失尚未写完的快照。重启后仍需由客户端发送包含历史的完整请求。检查服务日志中的 `cached_tokens`、`prefilled_tokens` 和 `prefill_ms`，分别确认复用量、重算量和预填耗时。模型加载时间单独计算。

部分稀疏注意力模型还需要 KV 页之外的索引或压缩窗口。当前磁盘快照不保存这些状态。使用 DSA 独立索引的模型只能在原会话槽内复用前缀，使用独立压缩窗口的模型会重新预填。两者都跳过磁盘前缀读写。如果目标或草稿使用无法回滚的压缩窗口，CUDA 会回退到普通解码，诊断原因是 `state_not_rewindable`。对其他模型，新写入的快照会清零主模型和原生 MTP 超出各自有效长度的 KV 行，已有文件不会自动重写。

CUDA 服务加载模型后，可在请求前后对比 `GET /health` 的 `disk_prefix`。其中 `enabled` 表示当前模型是否启用持久化，`attempts` 统计匹配后实际尝试导入的次数，`hits` 和 `restored_tokens` 分别累计成功恢复的次数和复用的前缀长度。内存命中和未匹配的请求不增加计数。每尝试一份快照，`attempts` 增加一次。快照无法读取或校验失败时，服务会保留其他槽和内存归档中仍可用的前缀，只继续尝试能复用更长前缀的磁盘快照。回退到内存前缀不会增加磁盘命中计数。因此单次请求的 `attempts` 可能增加多次，`hits` 只统计成功恢复。计数随缓存重新配置而重置，模型未加载时显示关闭和零值。`nvme_kv_bytes` 仅统计临时换出的 KV 页。

* 默认关闭。启用后，`--kv-cache-gb` 设定磁盘预算（默认 16 GiB，传 0 关闭），`--kv-cache-min-tokens` 设定写入快照和从磁盘恢复时的最短前缀（默认 4096）。恢复时按可直接复用的词元数判断，循环模型取可用检查点位置，稠密模型需要重算末词元时扣除该词元。低于下限时跳过磁盘读取，内存前缀复用不受此限制。
* 复用取决于权重指纹、运行参数、实际 token 前缀与可用检查点。GGUF 与 Safetensors 按加载的文件清单识别，包含分片、外部 MTP 权重和 PLE 表。没有可用快照时回退到重新计算。包含图片的会话不写出。投机草稿的工作窗口可能需要重新积累。
* 模型文件指纹使用文件大小、修改时间和首尾各 64 KiB 的内容。仅修改时间变化也会触发冷算。若替换权重时保留了大小、修改时间和文件首尾，请换用新的缓存目录，以免复用旧状态。升级到这套指纹规则后，旧快照将不再命中。
* 快照含输入 token 和模型状态。只使用可信、访问受限的本地目录。更换同路径权重后建议清空对应缓存，文件指纹仅抽样读取。不要把快照放进仓库或与其他用户共享。

#### 重启后多久能看到回答

分别记录进程启动、`/health` 显示模型就绪、客户端发出请求、收到首个非空 `delta.reasoning_content` 和首个非空 `delta.content` 的时刻。只包含角色的首个 SSE 事件不计入两种输出时间。没有思考片段时只记录正文。对比时每次重启服务，保持模型、参数和请求相同，交替使用空目录和已有快照的目录。

例如，在 RTX 5070 Ti Laptop 12 GB 上，`24b3b6f` 加载 Qwen4-35B-A3B UD-Q4_K_M，使用 CUDA、262144 上下文、NVFP4 KV、4041 个显存专家槽、同一专家热度文件和 N-gram 7。服务就绪后立即提交相同的 21542 词元标记召回请求，默认 high，温度 1，top-p 0.95，top-k 20，min-p 0，无惩罚，seed 42。按空、有、有、空顺序各启动一次，四次都按要求返回三个标记。两次磁盘命中各恢复 21504 个词元，重算 38 个。

| 两次请求的平均等待时间 | 空目录 | 已有快照 |
|---|---:|---:|
| 发出请求到首段思考 | 16.42 秒 | 0.93 秒 |
| 发出请求到首段正文 | 18.07 秒 | 2.70 秒 |
| 启动进程到首段正文 | 28.30 秒 | 11.80 秒 |

此例未计入上次写出快照的时间。恢复后仍要加载模型。排查 CUDA MoE 启动开销时，可在模型卸载日志中查看 `MoE readonly uploads: phase=load`。`mmap_pack_ns` 包含读取与打包，`slot_wait_ns` 记录等待可用上传槽的时间，`submit_ns` 记录主机提交传输的耗时。异步上传可与其他权重加载重叠，不能将这些时间再加到启动耗时上。

#### 请求级前缀复用

CUDA 服务完成一次前缀比较后，`fusionrt_diagnostics` 和 `/v1/telemetry` 的历史请求会报告 `prefix_common_tokens`（比较过的候选中最长的相同前缀）和 `prefix_restore_gap_tokens`（其中未能复用的部分）。例如，输入 1000、相同 990、缓存命中 800 时，有 10 个词元在匹配范围之外，另有 190 个相同词元需要重算。差额可以来自状态检查点、恢复代价或重算末行等因素，单凭它无法确定原因。未测量时省略字段。诊断无需保存提示词。

排查重试延迟时，分别核对主模型和草稿。例如，主模型日志显示 `prompt_tokens=411 cached_tokens=384`，表示仍需预填 27 个词元。若同时看到 `draft_prefilled_tokens=411`，草稿重算了整个提示。若 `spec_proposed=0` 且草稿预填和命中均为零，不能据此认定草稿完整命中。

`/v1/completions` 的 `usage.prompt_tokens_details.cached_tokens` 表示本次请求的复用量，已包含在 `prompt_tokens` 中。流式请求同时设置 `"stream":true` 和 `"stream_options":{"include_usage":true}`，在结束原因之后、`[DONE]` 之前读取 `choices: []` 的用量事件。默认流不发送该事件。

`/health` 的 `graph_enabled` 表示服务配置。查看响应里的 `fusionrt_diagnostics.cuda_graph`，可确认主模型在本次生成中是否至少使用过一次 CUDA Graph。部分层或部分步骤使用图也会返回 `true`。只生成首个 token、使用其他后端或图捕获失败都可能返回 `false`。要确认捕获失败的原因，请查看服务日志。

**多轮截图任务**。用同一组请求依次回放首张图、追加文本、再次加图、再追加文本。固定图片内容与顺序、消息历史、模型、采样和上下文配置。每轮记录以下数据。

| 要区分的情况 | 如何核对 |
|---|---|
| 新增输入和历史重算 | 同时记录 `prompt_tokens`、`cached_tokens` 和 `prefilled_tokens`。例如上一轮输入 1,046，本轮输入 3,763、命中 1,046，说明已复用上一轮全部输入。其余 2,717 个词元还可能包含上轮回复和模板标记。仅看命中百分比无法判断是否丢失历史。 |
| 图片处理与预填 | 在 `/v1/telemetry` 对照 `queue_ms`、`prepare_ms`、`prefill_ms` 和 `first_token_ms`。准备阶段包含模板、分词和可能的视觉编码。首个生成词元可能属于思考或工具调用。追加很短的文本时优先比较首字延迟。 |
| 专家权重传输 | CUDA 分层 MoE 在已有图片位置偏移时也可借用临时空间批量预填。日志中 `MoE single-sweep prefill` 表示已选用该路径。`window_calls` 是窗口调用次数，实际上传量看 `MoE readonly uploads` 中的 `phase=prefill` 和 `bytes`，注意统计范围。 |
| 失败或取消 | 对已进入队列且最终为 `failed` 的请求，查看 `failure_phase` 和 `error_category`。客户端断开可能显示 `cancelled`。进行中的 `prefill_partial` 是部分进度标记，停机前的速度只能作为中间观测。 |

HTTP 响应可能先于遥测入账。自动化回放应按请求 `id` 匹配 `active` 和 `recent` 中的记录，避免直接读取 `recent[0]`。单客户端独占服务时，可以先记录已知请求编号，再等新编号进入 `recent`。若服务为闭合思考而内部续写，日志可能出现第二次预填，遥测仍按一次外部请求统计。比较总耗时前还要核对实际生成长度。

在 CUDA 分层主干上，历史图片留下非零旋转位置偏移时，普通解码和 DFlash 2 验证可分段回放 CUDA Graph。依赖图片位置的 QSA 注意力在图外按当前请求计算。显存余量不足时，某些验证宽度仍可能回退到即时执行。预填日志出现 `MoE single-sweep prefill` 并不保证解码使用 CUDA Graph。可同时核对 `cuda_graph` 和 `spec_proposed`，后者大于零说明草稿仍在提出候选。

投机解码时，查看响应顶层的 `fusionrt_diagnostics`。流式请求在带有 `finish_reason` 的事件中读取它，后面的用量事件不重复发送。主模型命中前缀后，草稿仍可能重算整个提示。

| 要确认的问题 | 读取方式 |
|---|---|
| 处理这条请求时还在预热吗？ | CUDA 启用锁页 L2 时，`warmup_at_start` 在请求出队、模型加载完成后、处理图像和预填前记录一次。`pinned_l2_active` 为真表示当时仍有后台任务在填充缓存或注册锁页。启动时没有空间的只读专家池，后续也能尝试补齐；预热完成后槽位数仍可能变化。用 `pinned_l2_slots` 和 `pinned_l2_target_slots` 查看已填槽位和目标槽位。`progress` 表示预热进度，专家命中率需另查。请求结束后可在 `/v1/telemetry` 的 `recent` 中查看同一快照。 |
| 草稿实际提出了多少候选？ | 查看 `spec_proposed`。大于 0 时才可用 `spec_accepted / spec_proposed` 计算接受率。短请求即使显示 `speculative_active: true`，也可能没有提案。 |
| N-gram 已配置，为什么没有加速？ | 非流式响应的 `fusionrt_diagnostics.speculative_disabled_reason` 为 `no_proposals` 时，后端已启用 N-gram，但本次没有提出候选。若 `spec_proposed` 大于 0 且 `spec_accepted` 为 0，则候选全部被拒绝。 |
| 独立草稿重复算了多少？ | `--draft-model` 文本请求中，`draft_cached_tokens` 和 `draft_prefilled_tokens` 分别是草稿复用和新计算的提示词元数，`draft_prefill_ms` 是草稿预填耗时。CUDA 可复用草稿前缀，Vulkan 会预填完整草稿提示。独立草稿的 `--draft-tokens auto` 在每次请求中先测普通解码，有余量时再用下一步确认耗时，再按追赶、提议和验证的实测成本选择深度。输出空间不足以容纳首词元、校准（仅自动模式）、提议和额外词元时，跳过草稿预填。 |
| DFlash 2 能看到多少历史？ | 预填结束时，`draft_window_tokens` 表示实际可见的词元数，`draft_window_expected_tokens` 取提示长度与滑动窗口大小的较小值。重启后草稿可能只看到重新预填的尾段，后续解码会逐步补充历史。遥测流的 `recent` 也记录这两个字段，未使用草稿窗口时省略。 |

检查图回放时，先按请求匹配遥测。部分版本在完成记录里提供以下可选字段，缺失不代表次数为零：

- `cuda_graph_widths` 按验证宽度列出 `graph_steps`、`eager_steps`、`capture_failed`、`headroom_denied` 和 `recovered`。即使 `cuda_graph` 为真，也要查 `cuda_graph_partial_fallback` 和各宽度的执行次数。曾经回退后恢复与全程回放应分开报告。
- `transition_profile` 记录有活动的状态转换，如 KV 写入 NVMe 的时间和写入字节。区分本次写入量、当前占用与预算。主机等待、复制和计算可能重叠，不能把分项相加当作请求总耗时。
- 当投机接受率或速度异常时，对照同一输入的草稿可见窗口和实际提议数，再看 `cpu_fallback_routes` 与 `total_expert_routes`。只有对齐预热、缓存与输入后才按[性能验收](BENCHMARK.zh-CN.md)比较。

Vulkan 的 GDN 文本模型只能从已保存递归状态的位置恢复。非投机聊天可在系统提示内已有的预填批次边界保存一个共享检查点，短系统提示可能没有这样的边界。投机回滚会覆盖共享检查点。各槽仍保留自己的检查点，相同文本在 CUDA 和 Vulkan 上的复用量可能不同。

### 3. MoE 混合推理调度

| 参数 | 默认值 | 作用说明 | 边界与注意 |
|---|---|---|---|
| `--threads N` | `0`（自动物理核数） | CPU 冷专家计算线程数 | 仅 CUDA 混合 MoE |
| `--cpu-affinity auto\|spread\|none` | `auto`（物理核分散） | Windows 为线程指定首选物理核，繁忙时允许系统调度到其他核；Linux 分散绑定物理核 | `auto` 与 `spread` 等价，日常保持默认即可 |
| `--moe-gpu-experts N` | `-1`（自动规划） | 手动指定每层驻留 GPU 的热专家数量 | 日常交给规划器即可 |
| `--moe-global-arena` / `--no-moe-global-arena` | 开启（CUDA） | 允许兼容的部分驻留 MoE 使用跨层专家池 | 是否启用取决于模型、权重布局和实际放置。比较时同时记录热度表、专家驻留、CPU 回退路数与请求耗时；关闭仅用于受控诊断 |
| `--moe-dynamic-cache` | 关闭 | 运行期按热度动态把冷专家换入 GPU | 未配 `--moe-route-profile` 时会改为各层均衡分配而非前缀全 GPU，按实测决定是否开启 |
| `--moe-pcie-frac auto\|0..1` | `auto` | CUDA 分层专家窗口按本次未命中的专家数、可替换槽位、CPU 计算和上传成本决定搬几个专家。自动模式优先使用 inferpeak 的主机到显卡延迟；缺少方向数据时使用双向档案中的通用延迟 | 显式比例也受可替换槽位限制，0 关闭这一路上传；不控制全局专家池 |
| `--moe-fprof FILE` / `--no-moe-fprof` / `--save-moe-fprof FILE` | 自动发现 | 加载或保存二进制 MoE 热度分布表（`.fprof`），启动时直接按热度排布 GPU L1 与主机 L2 专家 | 默认自动查找模型旁及 `~/.fusionrt/fprof/` 缓存；多桶混合量化共享主机锁页内存预算 |
| `--pin-l2 auto\|0\|GiB` / `--no-pin-l2` | `auto` | 控制 CUDA 混合 MoE 的主机专家缓存。支持 Direct I/O；普通内存可以供 CPU 读取，锁页后可直接传给 GPU | `0` 或 `--no-pin-l2` 关闭。正数是各池共享的容量上限。两层都遵守 `--ram-reserve-mib`；在 WDDM 上，锁页还需为 KV、检查点及换页暂存区留出尚未兑现的额度 |
| `--moe-route-profile FILE` | 空 | 加载离线采集的路由热度表优化专家排布 | 配合 `--trace-moe-routes` 生成 |
| `--trace-moe-routes FILE` | 空 | 导出运行期 MoE 路由轨迹，summary 行含路由熵 `H`、`unique_experts` 与 `expert_coverage` | 仅离线采样用，开启会关闭连续合批。采集热度表务必配合采样解码（`run` 传 `--temp 1.0`，`serve` 请求带 `temperature 1.0`）：默认 greedy（temp 0）会循环复读，制造假高命中率误导 `--moe-route-profile` 排布；temp 0 时 CLI 会打印提示 |

Windows 下，分配新锁页和保留已有缓存使用不同的判断条件。没有系统低内存警报时，短暂跌破锁页分配线会限制新增锁页，各专家池按同一条较低的保留线判断是否要丢弃数据。显式设置的 `--ram-reserve-mib` 始终优先。调试时请区分启动日志中预估的容量和加载后实际分配的锁页；文件映射不计入已锁页内存。

对于同一模型，所有 CUDA 专家池共享一份 `--pin-l2` 额度。加载器同时考虑物理内存预留量和可查询的 WDDM 共享内存预算。双层弹性主机 L2 分别设置预留下限：不可分页 DMA 锁页 slab 下限为总内存的 `1/6`（裁剪至 `3–6 GiB`），独立的可分页 CPU-L2 层下限为总内存的 `1/12`（裁剪至 `2–3 GiB`），仅用于按冷优先多池切分补齐真实冷专家；`--ram-reserve-mib` 同时作为这两层的预留下限。剩余额度为零时跳过专家 L2 缓存，模型仍可按需读取权重。

CUDA 的 MoE 共享双窗口预填会预读未锁页的冷专家。当前专家池完成锁页预热后，如果可用物理内存扣除预留量仍够容纳一个完整窗口，后续层可直接复用文件映射中的原始权重。首层、需要转换编码的权重以及内存余量不足时沿用原上传路径。

在 Windows 上启用锁页缓存后，CUDA 在恢复专家和解码过程中都可以复用已驻留的权重。锁页缓存未命中时，上传前会检查原始权重所在的映射页。整段都在进程工作集内时，直接复制内存中的数据。只要有一页缺失、无法查询驻留状态，或需要转换编码，就沿用原有的 Direct I/O 和映射回退路径。初次加载策略不变。

排查解码期间的磁盘读取时，先确认各专家池是否完成预热。预热完成只表示已填充计划中的锁页槽位，仍可能有专家未被覆盖。只读专家缓存释放时，`MoE readonly uploads` 日志会按阶段汇总非零传输量。可对照 `phase=decode` 的 `bytes`（经该上传路径传输的字节数）和 `direct_io_bytes`（其中通过 Direct I/O 读取的字节数）。两者的差值不代表整机减少的磁盘读取量。

### 4. 多模态、投机解码与块扩散

| 参数 | 默认值 | 作用说明 | 边界与注意 |
|---|---|---|---|
| `--mmproj PATH` / `--no-mmproj` | 自动发现（`serve` 与 `run --image`） | 指定 GGUF 投影文件，CUDA 也接受匹配的 Safetensors 目录 | 与 `--block-diffusion` 互斥 |
| `--image PATH` | 空 | 传入图片路径（可重复） | 各平台支持非交错 8-bit PNG、24/32-bit 未压缩 BMP、PPM、PGM。Windows 还可用 WIC 解码 JPEG、TIFF 等格式，具体取决于已安装的编解码器 |
| `--spec-mtp` / `--mtp-model GGUF` / `--no-spec-mtp` | 默认关闭 | 启用原生 MTP / NextN 或外置 FastMTP 投机解码 | 与 `--spec-ngram`、`--draft-model`、`--block-diffusion` 互斥；`serve` 下开启会退出 `--slots > 1` 连续合批；可选 `--mtp-draft-head auto\|native\|q4`、`--mtp-draft-q2` |
| `--draft-tokens N\|auto` | `run`、`serve` 和 `bench-real` 中，MTP 默认 `auto`，DFlash 2 默认上限 `7`，独立草稿模型默认 `4` | 投机草稿长度，`auto` 为动态深度 | `auto` 支持 `--spec-mtp`、`--mtp-model` 与 `--draft-model` |
| `--dflash2 HF_DIR` | 关闭 | 为支持导出草稿特征的 CUDA 主模型加载匹配的 DFlash 2 权重（协同 ShadowSAM 后缀匹配） | 支持 `run`、`serve`、`bench-real`；与其他投机模式互斥 |
| `--adaptive-draft` / `--no-adaptive-draft` | 满足条件时自动启用 | 根据草稿置信度、接受率与实测耗时调整每轮验证宽度，支持贪心和随机采样 | 仅配合 `--dflash2` 使用。需要部分专家卸载、CUDA Graph、非流式权重加载和 2 至 7 个可用草稿位置。显式开启仍受这些条件约束 |
| `--spec-p-min F` | `0.1` | MTP 草稿概率截断阈值（0–1） | 仅配合 `--spec-mtp` / `--mtp-model` |
| `--draft-model GGUF` / `--spec-ngram K` / `--spec-corpus PATH` | 关闭 | 外挂小模型草稿投机 / SAM 后缀匹配投机（可挂载静态语料目录） | 适用于无原生 MTP 的模型，`--spec-corpus` 默认配 `--spec-ngram 7` |
| `--block-diffusion` | 关闭 | 启用 Clover 预览版 GGUF 块扩散解码 | 仅 CUDA + Clover；与 `--mmproj`、投机解码、路由跟踪、连续合批全互斥 |

Clover 预览版默认使用自回归解码。CUDA `run` 或 `serve` 加 `--block-diffusion` 后，模型先补全整块，再按顺序输出。请为最后一块留足上下文。此模式要求 FP32 GDN 状态，不复用请求前缀，不支持 JSON 语法约束和显式思考预算。可在 `GET /health` 确认 `block_diffusion`。使用 `run` 时，`diffusion_rounds` 是预览次数，`diffusion_preview_ms`、`diffusion_sampling_ms`、`diffusion_replay_ms` 已计入 `decode_ms`，无需重复相加。

Responses 的 `function_call_output.output` 可以是字符串，也可以是按顺序排列的 `input_text` 和 `input_image` 数组。图片用 `{"type":"input_image","image_url":"data:image/png;base64,..."}`，Chat 的工具消息则用 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`。需要已配置的视觉编码器，不下载远程图片，也不解析托管文件 ID。Gemma 4、DeepSeek 和 Mistral 的专用工具结果格式暂不支持图片，遇到带图结果会返回 400。

在 `serve` 中，自定义 Jinja 模板通过字符串 `message.content` 接收图文内容。模板须按原顺序保留每张图片的位置，漏掉、重复或重排图片会返回 400。正文中的字面量 `<image>` 仍按文本处理。预置的 `--image` 放在第一条用户消息开头，带预置图的聊天请求必须包含用户消息。

同一张图在不同模型上可能占用不同数量的词元。Qwen 系列按处理器的像素预算和模型的空间合并尺寸确定网格。排查高清截图的首字延迟时，先对齐网格和图片顺序，再分开看 `prepare_ms`（含读图）和 `prefill_ms`（提示预填充）。CUDA 在显存允许时按查询行分批计算注意力，每行仍能看到完整的键范围。

Windows 的 WIC 解码路径会按 JPEG 和 TIFF 的 EXIF 方向标记旋转或镜像图像。CUDA 服务在主机内存允许时保留最近一次带图请求的视觉特征。调整附件顺序或删掉一张图片后，同一编码器下尺寸和 RGB 完全相同的图片仍可复用特征。文本 KV 则要求前缀顺序一致，`cached_tokens` 不反映视觉编码是否省略。

CUDA 服务可复用包含相同图片的提示前缀；更换图片后，不会复用该图片及其后续 token 的缓存。CUDA 的 `serve` 和 `run --image` 都可在图片预填充后继续使用原生 MTP 或匹配的 DFlash 2。两者共用视觉权重放置逻辑。全局专家池只容纳部分专家时，视觉编码器按层上传，保留 GPU 专家槽位。DFlash 2 使用主模型读图后的特征，每个候选均由主模型验证。带图片位置偏移的验证直接执行，无需为每种图片尺寸捕获 CUDA Graph。独立文本草稿模型（`--draft-model`）和 N-gram 在服务端带图请求中停用，`run --image` 会拒绝这些组合。

多槽 CUDA 服务按完整图片划分调度边界。长文本与图片交替输入时，其他请求可以在分段之间继续生成。单张图片本身仍可能占用一个较长的时间片。排查截图后的延迟时，请同时查看新增词元数、预填耗时和首词耗时。

Qwen 视觉模型会按处理器配置或 GGUF 投影文件中的像素预算缩放图片，再对齐到模型的分块与合并网格。高清截图可能占用更多上下文。发送多图长对话前，可用同一请求体调用 `POST /v1/responses/input_tokens` 估算输入总量；计数包含历史图片，实际需要预填的部分取决于缓存命中。

#### Qwen4-35B-A3B 的 GGUF 主模型搭配内置视觉权重

如果已经有同款模型的完整 NVFP4 Safetensors 目录，CUDA 可从中读取视觉权重，语言模型继续使用 GGUF。将下面的路径换成本机路径，分片 GGUF 指向第一片。

```sh
fusionrt run --backend cuda --chatml --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj /models/Qwen4-35B-A3B-NVFP4 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2 --image red.ppm --image blue.ppm --prompt "Name the solid colors of the two images in order. Reply with only two uppercase English words separated by a comma." --seed 42
```

在两张 448 × 448 的纯色图上，按红蓝和蓝红两种顺序运行，分别得到 `RED, BLUE` 和 `BLUE, RED`，两次都报告 `image_tokens=392`。检查 `spec_proposed` 和 `spec_accepted` 可以确认草稿是否提出候选以及主模型接受了多少。启动 `serve` 时也可用相同的 `--model`、`--mmproj` 和 `--dflash2`，由客户端随请求发送图片。使用 NVFP4 目录本身作为主模型时，可省略 `--mmproj` 让 CUDA 自动发现内置视觉权重。

### 5. 采样与纯调试开关

- **采样与模板参数**：`--temp`、`--top-k`、`--top-p`、`--min-p`、`--repeat-penalty`、`--presence-penalty`、`--seed`、`--json`（JSON 语法约束）、`--reasoning-effort off|low|medium|high|xhigh`、`--enable-thinking` / `--no-thinking`、`--chat-template auto|chatml|qwen35|qwen4|llama3|gemma|gemma4|deepseek|mistral|phi|glm|harmony|jinja|plain`、`--chat-template-file PATH`。
  - CLI 和 HTTP 都要求温度非负、重复惩罚至少为 1、存在惩罚在 `[-2, 2]` 内。需要确定性选词时用 `--temp 0` 或 `"temperature": 0`。关闭重复惩罚用 `--repeat-penalty 1` 或 `"repeat_penalty": 1`。
- **服务循环保护**：`--max-identical-token-run N`（连续输出同一 token 达 `N` 次时主动止损，默认 `256`，`0` 关闭）。流式连接仅在网络持续写阻塞时超时，不再对正常长思考施加固定总时长限制。
- **调试与基准**：`--unfused`（关 IR 融合）、`--cpu-moe-f32`（关 CPU MoE Q8 激活）、`--profile-ops FILE`、`--trace-layers FILE`、`--trace-moe`、`--warmup N`。
  - CUDA 分层解码（如 Qwen4）使用 `run --profile-ops FILE` 时需生成到第二个 token 才有解码事件。标为 `layered_decode_stage` 的行按解码步汇总同类阶段的 CUDA 事件，`calls` 统计步数。未建模的字节数和 FLOPs 记为 0，不能据此计算利用率。追踪会同步并关闭 Graph 回放，测吞吐请另跑不带追踪的请求。
  - 验证 CUDA MoE 预填时，先用 `eval-logits --mode prefill` 在关闭追踪的情况下保留基线。开启 `--trace-layers` 或算子追踪可能使单次预填改成分块执行。即使输入 ID 和专家槽数相同，计算顺序和末位分数也可能变化。核对两侧的 `logical_rows`、`window_calls` 和 `cpu_routes`，定位问题后再关闭追踪复验。`eval-ppl` 只走逐词路径，无法覆盖这个差异。
  - CUDA benchmark 的 `traced_wall_ms` 是额外采样轮次的墙钟时间（包含采集开销），不要用吞吐测试的墙钟时间减去 trace 的 `total_ms` 来反推 CPU 时间。CUDA event 的区间也可能包含 GPU 等待主机提交的空档。

CUDA 下运行 `fusionrt bench --suite mmq --output mmq.json` 可测量 Q5_KA 的生产 INT8 MMQ 候选核。将结果通过 `inferpeak --backend cuda --device 0 --calibrate --mmq-measurements mmq.json --export-profile profile.json` 导入同一张卡的画像。调度器只使用匹配格式、矩阵尺寸和 L2 驻留条件的测量。
  - MoE 的 `moe_host_ms` 分开记录输入等待、冷权重打包和提交、CPU 投影、动态缓存换入。它们可能与 GPU 工作重叠，不应和 event 时间直接相加。`cpu_weight_scans` 按实际布局和 tile 次数估算权重扫描字节，不是 DDR 硬件计数；`routes.cold` 包含 `routes.cpu` 和 `routes.streamed`。
- **`[experimental]` 虚拟循环层（`--experimental-loop-layers`）**：`--experimental-loop-layers START:END[:REPEATS[:LAMBDA[:pin]]]`（默认关闭，仅 CUDA，支持 `run`、`serve`、`eval-ppl` 和 `eval-logits`）。按虚拟执行轨迹额外重复执行物理层 `[START, END]` 共 `REPEATS` 次（总执行 `1 + REPEATS` 次，省略时默认 `1`，`0` 关闭）。重复轮次使用独立的 KV/GDN/QSA 槽位且不覆盖第 0 轮时序状态；`LAMBDA`（有限正数，默认 `1.0`）控制重复块末尾的残差混合系数，可选 `:pin` 在重复轮次复用第 0 轮 MoE 路由。与 `--dflash2`、`--spec-mtp`、`--mtp-model` 和 `--fit` 互斥（需加 `--no-fit`），且所选区间不能包含共享 KV 或被其他层作为 KV 来源。注意：未配合训练好的循环适配器时，对预训练权重直接做零样本循环执行会同时增加延迟并损害真实任务质量，仅用于实验验证。
- **环境变量**：
  - `FUSIONRT_DEVICE_PROFILE`：全局硬件画像路径。
  - `FUSIONRT_PREFILL_ROW_PRUNE=off|skip|last`：共享 KV 尾部裁剪策略（默认 `last`）。
  - `FUSIONRT_DISABLE_FUSED_CB=1`：关闭多请求融合解码但保留连续调度。
  - `FUSIONRT_PRESETS_FILE`：覆盖默认 `presets.json` 查找路径。
  - `FUSIONRT_DFLASH2_PIN_GRAPH=1`：环境变量兜底开关；优先使用 CLI 参数 `--dflash2-pin-graph` / `--no-dflash2-pin-graph`（配合 `--dflash2` 为全部 `2..8` 验证宽度启用分段 CUDA Graph，默认仅在自适应宽度启用或宽度为 `8` 时捕获）。

#### 常用运行与调试环境变量

| 环境变量 | 默认值 | 作用说明 |
|---|---|---|
| `FUSIONRT_WATCHDOG_S` | `60` | 推理停滞看门狗阈值（秒）；`0` 关闭。超过阈值后 `GET /health` 返回 HTTP 503 与 `status="stalled"` |
| `FUSIONRT_SHADER_DIR` | 自动查找 | 覆盖 Vulkan SPIR-V 着色器（`.spv`）搜索目录 |
| `FUSIONRT_HOST_PIN_LIMIT_MIB` | 自动（按物理内存估算） | 限制 Windows CUDA 主机锁页内存上限（MiB） |
| `FUSIONRT_DISABLE_NVME_KV` | `0`（启用） | 设为 `1` 禁用默认 8 GiB 临时 KV NVMe 溢出层 |
| `FUSIONRT_DISABLE_VMM_MOE` | `0`（启用） | 设为 `1` 禁用 CUDA MoE VMM 弹性显存池 |
| `FUSIONRT_VK_DISABLE_COOPMAT` | `0`（启用） | 设为 `1` 禁用 Vulkan `VK_KHR_cooperative_matrix` |
| `FUSIONRT_VK_DISABLE_NV_COOPMAT` | `0`（启用） | 设为 `1` 禁用 Vulkan `VK_NV_cooperative_matrix_2` 路径 |
| `FUSIONRT_SPEC_PROFILE` | 关闭 | 设为 `1` 时在解码结束后向 `stderr` 输出 `[SPEC_PROFILE]` 草稿、专家池与验证宽度统计（详情见下方说明） |
| `FUSIONRT_NVRTC_JIT_EXPERIMENTAL` | `0`（仅白名单） | 实验性开关：设为 `1` 允许 CUDA NVRTC 解码 JIT 对未列入发布白名单的形状进行预热 |
| `FUSIONRT_MEGAKERNEL` | `0`（关闭） | 实验性开关：设为 `1` 启用单槽 CUDA 持久化 megakernel 解码（仅限标准 `qwen3` 稠密模型，无流式/MTP/PLE/MLA/滑动窗口） |

  - `FUSIONRT_SPEC_PROFILE=1` 明细：解码结束后向 `stderr` 输出 `[SPEC_PROFILE]` 草稿、专家池和验证宽度统计。正式计速前请移除。
    - DFlash 2 的 `draft_phases` 跳过首次提议，时间单位为毫秒，按请求累计。锚点上传的主机耗时除以 `anchors`，图回放的主机耗时和设备流跨度分别除以 `graphs`，与草稿并行的目标状态更新跨度除以 `folds`。各项仅在对应计数为正时有意义。
    - `graph_host_ms` 已包含等待主流完成的 `sync_host_ms`。设备端的 `graph_stream_ms` 和 `fold_stream_ms` 可以重叠，包含流上的排队与调度影响。以上分项用于定位等待，不能相加或视作纯内核耗时。
    - 异步专家工作按发起阶段归属。最后一块预填可能在首次解码时才回收，仍排除在这里的池和宽度统计之外。核对等待时，比较各池 `wait_ms` 之和与各宽度 `wait_ms_per_step × (calls + cap)` 之和，留出打印舍入误差。
    - 按验证宽度分别读数。`cap` 是新捕获次数，`calls` 不含新捕获，`graph` 是其中使用图回放的次数。判断某个宽度是否回退到 Eager，要看该宽度的 `graph/calls`（要求 `calls > 0`）。同一请求可以混用两条路径。
    - `mean_ms` 是每次非新捕获验证耗时，`mean_tok` 是对应的平均交付量。`wait_ms_per_step` 按 `calls + cap` 平摊 GPU 等待冷专家的时间，这段等待发生在验证期间，不要再加到验证耗时上。完整解码速度还受草稿、采样和首次捕获影响。
    - Windows 若报告 `insufficient WDDM headroom`，先看后续回放次数。分层投机验证的常用宽度（M=2、4、6、8）因显存不足回退后，会在下次使用该宽度时重试一次。若仍被拒，同一请求进入新的 KV 页后可再检查余量，恢复时仍须通过包含待分配 KV 的完整预算检查。其他捕获错误不会触发此重试。
    - 如需对照，可把日志中的缺口字节数向上取整到 MiB，用 `--vram-reserve-mib N` 试跑。它会减少可供专家常驻的空间。对照时同时记录回放次数、常驻数、接受量、预填时间及请求总耗时。桌面负载会改变缺口，单次测量值不宜作为固定默认值。

---

### 6. 服务监控与思考档位

在 `webui/` 运行 `npm ci`。日常开发可在 CMake 配置时加 `-DFUSIONRT_BUILD_DASHBOARD=ON`，构建 CLI 时会同步仪表盘资源。也可运行 `npm run dashboard`，将生成的 `build/dashboard/` 目录放在引擎可执行文件旁。页面在服务启动时载入。启动 `serve` 后，访问 API 端口的 `/dashboard`。如需额外的只读端口，例如 5190 空闲时，加上 `--dashboard-port 5190` 可用 `http://127.0.0.1:5190/` 查看同一面板。

- `GET /v1/telemetry` 返回活动请求和最近 50 条记录；`GET /v1/telemetry/stream` 通过 SSE 更新，忙时约每 100 毫秒一帧。统计覆盖流式和非流式请求，按响应头 `X-FusionRT-Request-ID` 对应，不包含输入输出正文。
- 历史详情的“非思考 token / 总耗时”用生成量减去报告的思考量，再除以服务端总秒数（含排队、预填和生成）。仍含工具调用和分隔符，不能当成可见文字速度或任务正确率。缺少思考统计时不显示。生成速度只衡量解码阶段，包含思考。CUDA Graph 部分回退时可在同一处核对回退步数。
- 核对跨重启恢复时，先确认 `/health` 中 `disk_prefix.hits` 增加，再检查请求的 `cached_tokens` 和 `prefilled_tokens`。DFlash 2 的草稿窗口需单独核对。例如，21,542 个输入词元中若从磁盘恢复了 21,504 个，主模型只需预填 38 个。此时草稿的 `draft_window_tokens` 可能只有 38，即使 `draft_window_expected_tokens` 为 2,048。
- 核对一次 Chat 请求时，先用响应头里的请求 ID 找到 `recent` 中同一条记录。将 `usage.prompt_tokens`、`usage.completion_tokens`、`usage.completion_tokens_details.reasoning_tokens` 分别与 `prompt_tokens`、`generated_tokens`、`reasoning_tokens` 对照。流式请求需设置 `stream_options.include_usage=true` 才会收到末尾的用量事件。投机接受数和 CUDA Graph 使用情况见带 `finish_reason` 的事件。
- 如果模型在思考中提前输出 EOS，服务可能自动补上思考结束符并续写一次。完成记录保留原始输入和缓存命中数，合并两段的输出用量与投机统计。补入的结束符占用输出预算，计算解码速度时只统计两段实际执行的解码步。
- 预填充只计新增输入。分批处理时，已完成的层折算为带 **≈** 的进度，完整处理的词元单独计数。生成速度按最近约半秒已确认的词元计算，包含思考，排除未采纳的草稿。完成后显示后端整轮均速。
- `GET /health` 的 `reasoning` 给出模板、可选档位和默认档。Chat 请求使用 `reasoning_effort`，Responses 用 `reasoning.effort`，Messages 用 `output_config.effort`。Qwen4 可选 `off / low / high / xhigh`，Qwen3.8 可选 `off / low / medium / xhigh`。Muse Glimmer 1.5 原版模板可选 `low / medium / high / xhigh`，默认 `xhigh`。`minimal` 映射为 `low`，`max` 和 `on` 映射为 `xhigh`。该模板不支持关闭思考或指定思考词元预算。只支持开关的模型显示开关。显式思考预算另行处理，档位不会规定最低思考长度。可在请求详情中核对实际生效的设置。
- Qwen4 默认使用原生模板。显式指定 `--chat-template jinja` 运行已识别的 Qwen4 内置模板时，两条路径均默认使用 `high`，接受 `max` 作为 `xhigh` 的别名。Chat 请求可用 `thinking_budget` 设置思考词元上限。查看响应中的 `fusionrt_diagnostics.reasoning` 核对生效档位和预算，实际用量见 `usage.completion_tokens_details.reasoning_tokens`。通过 `--chat-template-file` 加载的自定义模板不套用这一规则。
- CUDA 服务在主机内存允许时复用上次带图请求中相同位置、尺寸和像素完全一致的图像特征。缓存随编码器休眠或卸载释放。带图请求会自动停用不兼容的草稿解码。

## 三、常用场景示例

每条命令独立使用。下面的窗口、缓存格式和并发数仅为示例。

```bash
# 1. 默认启动（4K 窗口）
fusionrt serve --model /path/to/model.gguf

# 2. 示例：32K 窗口，启动时选定 K8V4 缓存
fusionrt serve --model /path/to/model.gguf --max-seq 32768 --kv-dtype k8v4

# 3. 申请 4 个 CUDA 调度槽，检查 /health 和请求日志确认实际合批情况
fusionrt serve --model /path/to/model.gguf --slots 4

# 4. 进阶用户手动关闭某项自动策略（例如纯 AR 对照、或纯文本不挂视觉）
fusionrt serve --model /path/to/model.gguf --no-spec-mtp --no-mmproj

# 5. 启动前估算 CUDA GGUF 的显存与权重分层
fusionrt serve --model /path/to/model.gguf --max-seq 32768 --kv-dtype k8v4 --preflight
```

`serve --preflight` 用同一套加载配置和 CUDA 放置规划。命令读取模型结构、测量设备显存预算，输出 `fusionrt.placement.v1` JSON 后退出。对支持按层上传视觉权重的 CUDA 服务，`attached_device_bytes` 包含 DFlash 2 的预留量。视觉编码器在主模型放置后才决定常驻或按层上传，因此它的权重不计入该字段。结果反映预检当时的可用显存。加载成功后，`/health` 的 `placement` 字段提供实际采用的初始放置方案。JSON 中的 `host_kv_budget_bytes` 与 `host_checkpoint_budget_bytes` 报告本次采用的主机 KV 溢出与递归状态检查点预算（显式或自适应）。

### 多轮 Agent 缓存回归

单独启动一个全新的本地服务，等待预热完成。下例假设端口为 21493、模型支持图片和工具调用，并且上下文能容纳测试日志。脚本主动断开一次生成连接，请勿在有人使用的服务上运行。

```sh
python scripts/replay_agent.py --port 21493 --vision --rows 128
```

- `--rows` 控制合成日志行数。长上下文可增至 2048 行，实际输入长度看 `prompt_tokens`。去掉 `--vision` 可只走文本路径。
- 固定回传工具调用、思考和助手回复，依次加入两张合成色块图、文本追问和历史分叉。取消测试单独使用无工具的文本请求，收到生成片段即断开，确认服务记录取消后重试。最后通过 Chat Completions、Responses 和 Messages 分别回放闭合思考并重复请求。
- 标准输出每行一条 JSON，含请求体摘要、命中量、准备时间、预填时间和首词延迟。测试检查 API 与遥测的用量、追加轮的前缀、分叉保留的工具历史及取消重试和同协议重发的完整命中。异常时以非零状态退出。不同协议的模板可能不同，跨协议首次命中仅记录。
- 判断缓存是否生效时，先对照 `prompt_tokens`、`cached_tokens` 和 `prefilled_tokens`。例如一轮输入 28,933 个词元，命中 28,880 个，只需预填 53 个。短追加的固定开销占比高，比较同一轮的 `prefill_ms` 和 `first_token_ms` 更能反映等待时间。若 `prefilled_tokens` 仍有数万，另查历史分歧位置和长预填路径。
- 请求使用固定随机采样和短输出以检验服务行为。它不评估回答质量或工具选择能力。对比版本时使用相同模型、配置和行数，按 `case` 核对 `sha256`，取消耗时受断开时机影响。

### CUDA 预填充诊断

设置 `FUSIONRT_PREFILL_PROFILE=1` 后，Qwen4 的非图路径会输出 `PREFILL_PROF` 和 `PREFILL_INNER` 分段时间。符合 CUDA Graph 执行条件的调用跳过同步分段计时，避免打断捕获。日志中的 `PREFILL_GRAPH` 表示该宽度至少成功捕获了一个片段。仍需检查后续是否有捕获失败或回退日志。诊断会改变同步和调度，测端到端速度前请移除该环境变量并重启进程。

排查 Qwen4 的预填数值差异时，可在启动前设 `FUSIONRT_CANONICAL_PREFILL=1`。此模式在共享专家窗口中禁用随驻留和耗时变化的 CPU 分担，可能增加短提示的预填延迟。它使用独立的磁盘缓存版本，旧版该模式的快照需重新生成。比较恢复与重算时仍要保持相同的分段位置，不同长度的计算块可能走不同的内核。

用 `python scripts/compare_logits.py --window-reserves A B -- --model MODEL --prompt TEXT --profile PROFILE` 对照两档显存预留。A、B 是不同的非负 MiB 数，TEXT 需足够长以触发共享专家窗口。工具串行运行两次 CUDA `eval-logits --mode prefill`，保留自动分层与相同的 CPU 分担设置，报告实际规划的专家数、各池计划分担比例和实际 CPU 路由数。若未进入共享窗口、初始常驻总数相同或窗口调用次数不同，对照无效。退出码 0 表示最后一行分数逐位一致，1 表示有差异，2 表示对照无效或执行失败。分数不同本身不能判定答案对错。

### Vulkan Q4_K INT8 预填充对照

`FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL=1` 为符合条件的 Vulkan 文本模型 Q4_K 线性层启用 KHR INT8 候选。设备需支持 16×16×32 的 INT8×INT8→INT32 合作矩阵和 subgroup32 算术。候选覆盖每批 16–512 行、输出宽度至少 32、K 为 256 的倍数的连续矩阵。激活工作区上限为 32 MiB，每个 K32 激活块打包一次，供全部输出 tile 复用。其他形状沿用原有调度。

在同一设备上固定模型、KV 类型和硬件画像，按 ABBA 顺序测量吞吐。另采集 trace 核实候选实际运行。

```powershell
$q4Bench = @('bench-model', '--backend', 'vulkan', '--vk-device', '0',
             '--model', 'model-Q4_K.gguf', '--no-profile', '--kv-dtype', 'f16',
             '--pp', '512', '--tg', '0', '--ubatch', '512')
foreach ($route in @('0', '1', '1', '0')) {
    $env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL = $route
    fusionrt @q4Bench --reps 5
}
foreach ($route in @('0', '1')) {
    $env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL = $route
    fusionrt @q4Bench --reps 1 --profile-ops "q4k-vulkan-$route.json"
}
Remove-Item Env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL
```

核对两份 trace 的 `device_uuid`。候选 trace 应同时含有 `execution` 为 `pack_q4k_int8_activation`、`gemm_q4k_int8_prefill` 的记录，且两者调用次数一致。比较时计入打包耗时，并以无 trace 的预填充吞吐判断收益。

运行 `fusionrt_tests --vulkan-q4k-int8` 单独验证 INT8 候选的精度和尾部 tile。

RTX 5070 Ti Laptop 上用 Qwen3.5-2B Q4_K_M、`pp512 / ubatch512` 做 ABBA 对照。默认路径两轮分别为 9887 和 8758 tok/s，候选为 3292 和 3307 tok/s，约为默认的 35%。按调用记录核实了激活打包和 INT8 GEMM 均实际执行。候选仅通过显式开关启用。

### CUDA 宽 FFN gated MMQ 对照

`FUSIONRT_WIDE_GATED_MMQ=1` 为符合条件的宽 FFN Prefill 启用现有 MiniGraph 融合规则，直接生成 down projection 使用的 Q8_1 激活。默认路径保留原有的 512 列阈值。用 `fusionrt_tests --cuda-gated-mmq` 验证 CUDA Graph 捕获及重放，以及每批省去的 `16 × M × I` 逻辑字节，`I` 为 FFN 中间宽度。

真模对照固定 `--profile`、`--kv-dtype f16 --pp 2048 --tg 0 --ubatch 512 --graph`，交错设置开关为 `0/1/1/0`。可用 `--profile-ops` 另采一轮确认 `cuda_gated_mmq` 命中。RTX 5070 Ti Laptop 上用 Qwen3-VL-4B Q4_K_M 对照，关闭约 6098 tok/s，开启约 5546 tok/s，下降 9.0%。两路单个长提示词的 16 个贪心输出 token ID 一致。当前保留默认关闭。
