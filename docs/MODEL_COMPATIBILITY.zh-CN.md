# FusionRT 模型兼容矩阵

[English](MODEL_COMPATIBILITY.md) · **简体中文**

本文列出 FusionRT 已验证的模型架构、文件格式、执行后端和高性能路径，并随验证进度更新。实模型测试和合成权重的数值验证分开记录。

每条记录只覆盖列明的后端、格式和工作负载。模型通过验证，并不代表任意视觉、投机解码、上下文长度与并发组合都经过测试。配置方法见 [CLI 指南](CLI_GUIDE.zh-CN.md)，性能比较方法见[性能验收规范](BENCHMARK.zh-CN.md)。

### GGUF 分片权重

把所有分片放在同一目录，将第一片（如 `model-00001-of-00003.gguf`）传给 `inspect`、`run` 或 `serve`。FusionRT 从第一片读取模型元数据和分词器。张量索引覆盖全部分片，即使第一片仅含元数据也能正常工作。加载器会在推理前检查分片编号、张量总数和名称是否重复。每个张量通过所在文件的映射读取。CUDA 复用磁盘前缀时也会检查其余权重分片。

## 验证等级

| 等级 | 验证方法 | 可以确认 | 无法确认 |
| :--- | :--- | :--- | :--- |
| **实模型端到端验证** | 在本机加载完整真实权重，测试推理或通过兼容 OpenAI 的 HTTP 服务验证思考与工具调用协议，部分模型两者均测。 | 端到端可用性，真实权重、分词器、模板和协议的行为。 | 未测规模或量化格式下的行为。 |
| **实模型推理 / 配置验证** | 在本机加载完整真实权重，测试推理、协议与采样配置识别中的一项或多项。 | 实际权重的加载、执行以及配置和模板解析。 | 除非特别说明，未覆盖完整的多轮 HTTP Agent 端到端流程。 |
| **真实 HF 布局验证** | 对照 Hugging Face 官方 `config.json`、`model.safetensors.index.json` 和 Safetensors 分片头（张量名称、形状、数据类型、`quantization_config`），再用 `scripts/verify_models.py --scale real_layout` 按实际发布的存储格式做差分验证。例如 MXFP4 的 `*_blocks`/`*_scales`、`F8_E4M3` 配 `F32`/`F8_E8M0` 块缩放因子、`I8` 配 `F8_E8M0` 的 FP4 专家，以及 `language_model.model.*` 外层封装。 | 加载器与官方 HF 数据结构、量化打包和反量化、前向计算的兼容性。 | 完整实模型的内存占用、长上下文稳定性和生成质量。 |
| **微型与真实维度数值验证** | 用 Hugging Face 官方 `transformers` 模型类构造确定性权重，通过 `scripts/verify_models.py --scale all` 与 HF 参考 logits 做差分检查，覆盖 top-1、余弦相似度、KL 散度、预填与逐步解码的一致性、KV 复用。 | 已测加载器、后端、KV 数据类型、权重格式和 MoE 放置方式的组合在用例容差内数值一致。 | 还需通过**真实 HF 布局验证**才能确认官方权重的量化和命名变体兼容性。 |
| **部分支持 / 理论可行** | 共用已验证的基础算子，或仅支持部分格式、后端或特性。 | 基本结构匹配。 | 未验证的路径可能缺少映射或回退机制。 |
| **不支持** | 尚未实现所需的架构基础算子。 | — | 目前无法保证输出准确。 |

> [!NOTE]
> 本地验证环境：RTX 5070 Ti Laptop（12 GB 显存，Blackwell SM 120），Windows 11 与 WSL Linux GCC。

---

## 架构兼容矩阵

| 架构 | GGUF | Safetensors | CUDA Eager | CUDA Graph | Vulkan | 高性能路径 | 验证等级 | 已知限制与说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Llama / Llama 2** (`llama`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MMQ、打包 Q8_1、量化 KV（`F16`/`Q8_0`/`NVFP4`） | **微型与真实维度数值验证** | 已验证 FP32/F16、`Q8_0`、`Q4_0`、`Q8_0` KV、`NVFP4` KV（`head_dim=128, H=1024`）。 |
| **Llama 3 / 3.1 / 3.2 RoPE** (`llama3_rope`) | 是 | 是 | 是 | 是 | 是 | Llama 路径加 RoPE 频率因子 | **微型与真实维度数值验证** | 加载器统一处理 `llama3`、`linear`、`yarn`、`proportional` 四种 RoPE 缩放方式。 |
| **Qwen2 / Qwen2.5** (`qwen2`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MMQ、打包 Q8_1、量化 KV | **微型与真实维度数值验证** | GGUF 和 Safetensors 均支持 QKV 偏置。 |
| **Qwen2-MoE** (`qwen2_moe`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MoE 卸载、共享专家与 sigmoid 门控、Vulkan `ParallelQ8_1` | **微型与真实维度数值验证** | 支持 GGUF `qwen2moe` 映射和混合数据类型共享专家的归一化。 |
| **Qwen3** (`qwen3`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MMQ、打包 Q8_1、量化 KV、QK 归一化 | **实模型推理及微型与真实维度数值验证** | 实模型：`Qwen3-0.6B`（`Q4_K_M`、`Q6_K`）；已验证真实维度 `BF16` Safetensors。 |
| **Qwen3-MoE** (`qwen3_moe`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MoE 卸载（全部放在 GPU 或 CPU/GPU 分担）、共享预填窗口 | **微型与真实维度数值验证** | 已在真实维度 `--moe-gpu-experts 2`（`Q8_0`）下验证全部驻留 GPU 和卸载（`head_dim=128`）两条路径。 |
| **Qwen3.5 / Qwen3.8 Dense** (`qwen35`, `qwen3_5`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、GDN 线性注意力与 Q 门控全注意力、MTP / FastMTP | **实模型推理及微型数值验证** | Vulkan 支持含 MRoPE 分段的文本，图像位置需要 CUDA。实模型包括 `Qwen3.5-2B`、`Qwen3.8-27B`（`IQ2_M` + FastMTP）、`Ternary-Bonsai-2.5-27B`（`PTQ1_0` + MTP）。 |
| **Qwen3.5-MoE** (`qwen35moe`, `qwen3_5_moe`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、GDN、MoE 卸载、共享专家、Q 门控 | **微型数值验证** | GGUF 和 Safetensors 均已对照 HF `Qwen3_5MoeForCausalLM` 验证。 |
| **Qwen3-VL / Qwen3-VL-MoE** (`qwen3vl`, `qwen3vlmoe`) | 是 | 部分 | 是 | 是 | 部分 | IR、Graph、GGUF `mmproj` 视觉编码器 | **实模型推理（GGUF）** | CUDA 支持 `Qwen3VL-4B` 的 GGUF 投影器。Vulkan 拒绝 DeepStack 和 `qwen3vl_merger`。Safetensors 的 `vision.cpp` 缺少 `deepstack_merger_list` 和 Qwen2.5-VL Safetensors 视觉配置支持。 |
| **Qwen4-35B-A3B** (`qwen4exp`) | 是 | 是 | 是 | 是 | 否 | NVFP4 SM120、VMM 弹性池、共享预填窗口、DFlash 2 + ShadowSAM | **实模型端到端验证（OpenCode Agent）** | 仅支持 CUDA（Vulkan 拒绝 `qwen4exp`）；主要基准测试和 Agent 目标（`NVFP4` 与 `UD-Q4_K_M`）。 |
| **Clover-MoE** (`clover_moe`) | 是 | 否 | 是 | 是 | 是 | CUDA 块扩散、AR 解码、MoE 卸载 | **实模型推理（GGUF）** | 实模型：`Clover-35B-A3B-Preview`（`IQ3_S/IQ3_XXS`）；已修复 `inspect_model_config`。 |
| **Mistral / Mistral3** (`mistral`, `mistral3`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、滑动窗口注意力（SWA）KV、MMQ、打包 Q8_1 | **微型数值验证** | 所有架构均已启用滑动窗口注意力（已移除 `!gemma4` 限制）。 |
| **Mixtral** (`mixtral`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、MoE 卸载 | **微型数值验证** | Safetensors 加载器将 `block_sparse_moe.{gate,experts.*.w1/w3/w2}` 映射为统一的 MoE 布局。 |
| **Phi-3 / Phi-4** (`phi3`) | 是 | 是 | 是 | 是 | 部分 | IR、Graph、融合 `qkv_proj` 和 `gate_up_proj` | **微型数值验证（标准 / SWA）** | 尚未实现 `rope.scaling.type == "longrope"`（`short_factor`/`long_factor` 与 mscale）。 |
| **Gemma (v1)** (`gemma`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、GeGLU、`embed_scale`、带 `+1` 单位偏移的 RMSNorm | **微型数值验证** | 已修复 GGUF v1 的 GeGLU 和 `embed_scale=sqrt(H)`，此前存在静默错误，目前 `kl < 1e-8`。 |
| **Gemma 2** (`gemma2`) | 部分 | 部分 | 部分 | 部分 | 部分 | 四处归一化、GeGLU、SWA | **不支持（缺少 Softcap）** | 需要在注意力内核中实现 `attn_logit_softcapping`，目前尚未支持。 |
| **Gemma 3** (`gemma3`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、四处归一化、QK 归一化、双 RoPE（局部 SWA + 全局全注意力）、GeGLU | **微型与真实维度数值验证** | 真实维度 `F16`（`head_dim=128`）已在 CUDA Eager、Graph 及 Vulkan 上验证。 |
| **Gemma 4** (`gemma4`) | 是 | 否 | 是 | 是 | 是 | IR、Graph、PLE、共享 KV、`k_eq_v`、V 归一化、双头维度、GGUF `mmproj` | **实模型端到端验证（GGUF）及微型数值验证** | 实模型：`gemma-4-E2B`（通过完整 HTTP 思考与工具调用端到端验证）、`gemma-4-E4B`。尚未实现 Gemma 4 Safetensors 加载器。 |
| **DeepSeek-V2 / V3** (`deepseek2`) | 是 | 是 | 是 | 是 | 是 | MLA 潜在注意力、交错 RoPE、MoE 与共享专家、`e_score_correction_bias`、分组 top-k | **微型数值验证** | GGUF 和 Safetensors 均已验证（`kl < 1e-12`），`MLA_ATTN_BLOCK` 的批量解码保护逻辑正确。 |
| **DeepSeek-V3.2** (`deepseek_v32`) | — | 是 | 是 | 是 | 否 | MLA、DSA Lightning Indexer（索引器使用非交错 RoPE、K 的 LayerNorm、精确稀疏 top-k）、MoE、FP8 块缩放（`weight_scale_inv`） | **数值验证与真实 HF 数据结构核查** | 已对照 `deepseek-ai/DeepSeek-V3.2`（`F8_E4M3` + `F32` `weight_scale_inv`，块大小 `[128,128]`）核查；CUDA Eager 和 Graph 均达到 `kl=2.76e-13`。加载时按块缩放的 FP8 权重会展开为 F32。 |
| **DeepSeek-V4 (Flash / Pro)** (`deepseek_v4`) | — | 是 | 是 | 否 | 否 | mHC（四流 Sinkhorn-Knopp + HyperHead）、共享 K=V 的 MQA + 注意力汇聚点 + 共轭 RoPE、滑动窗口/HCA/CSA + Lightning Indexer、分组 `o_a_proj`、Hash-MoE（`tid2eid`）+ `sqrtsoftplus` TopK-MoE、原生 `DType::MXFP4` 专家（`I8` + `F8_E8M0`）+ FP8（`F8_E4M3` + `F8_E8M0`）注意力 | **数值验证与真实 HF 布局验证** | 已按 `deepseek-ai/DeepSeek-V4-Flash` 和 `DeepSeek-V4-Pro` 的原生布局（`embed.weight`、`layers.{L}.{attn,ffn}`、`F8_E8M0` 缩放因子、独立的原生 4 位 MXFP4 专家）完成核查与差分验证（`deepseek_v4_real`、`kl=7.06e-13`）。**尚不支持** `DeepSeek-V4.1`（`deepseek_v41` Engram + 视觉语言对齐器）。 |
| **Muse Glimmer 1.5** (`muse_glimmer`) | — | 是 | 是 | 是 | — | 门控注意力、滑动窗口 RoPE 与全局 NoPE、NVFP4 缩放权重 | **微型数值验证与实模型文本冒烟测试** | CUDA Graph 仅验证过微型模型。真实 30B NVFP4 使用 Eager 并从主机流式读取权重。 |
| **GLM-4** (`glm4`) | 是 | 是 | 是 | 是 | 是 | IR、Graph、四处归一化、融合 `gate_up_proj`、QKV 偏置、部分维度交错 RoPE | **微型数值验证** | GGUF 与 Safetensors 均已在 CUDA Eager、Graph 及 Vulkan 上验证。 |
| **GLM-4.5 / 4.7** (`glm4_moe`) | — | 是 | 是 | 是 | 是 | IR、Graph、QK 归一化、部分维度 RoPE、MoE + 共享专家 + `e_score_correction_bias` + 分组 top-k | **数值验证与真实 HF 数据结构核查** | 已对照 `zai-org/GLM-4.5-Air`（`BF16`/`F32`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **GLM-4.7-Flash / GLM-5 Lite** (`glm4_moe_lite`) | — | 是 | 是 | 是 | 是 | MLA 潜在注意力、交错 RoPE、MoE + 共享专家 + `e_score_correction_bias` | **数值验证与真实 HF 数据结构核查** | 已对照 `zai-org/GLM-4.7-Flash`（`BF16`/`F32`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **GLM-5 / 5.2** (`glm_moe_dsa`) | — | 是 | 是 | 是 | 否 | MLA、DSA Lightning Indexer（索引器使用交错 RoPE 和 `"shared"` 索引层）、MoE | **数值验证与真实 HF 数据结构核查** | 已对照 `zai-org/GLM-5`（`BF16`/`F32`，完全匹配）核查，并在 CUDA Eager 和 Graph 上验证（`kl=6.04e-11`）。 |
| **Qwen3-Next** (`qwen3_next`) | — | 是 | 是 | 是 | 是 | GDN 线性注意力（解包 `in_proj_qkvz`/`in_proj_ba`）、Q 门控注意力、MoE、带单位偏移的归一化 | **数值验证与真实 HF 数据结构核查** | 已对照 `Qwen/Qwen3-Next-80B-A3B-Instruct`（`BF16`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **MiniMax-M2 / M2.5** (`minimax_m2`) | — | 是 | 是 | 是 | 是 | IR、Graph、全投影 QK 归一化（`full_qk_norm`）、部分维度 RoPE、sigmoid MoE + FP8 块缩放（`weight_scale_inv`） | **数值验证与真实 HF 数据结构核查** | 已对照 `MiniMaxAI/MiniMax-M2` 和 `M2.5`（`F8_E4M3` + `F32` `weight_scale_inv`、`block_sparse_moe.experts.{E}.w1/w2/w3`）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **Kimi Linear** (`kimi_linear`) | — | 是 | 是 | 是 | 否 | KDA（通道门控 Delta 线性注意力，使用低秩遗忘门和输出门）、NoPE MLA、MoE | **数值验证与真实 HF 布局验证** | 已对照 `moonshotai/Kimi-Linear-48B-A3B-Instruct`（`linear_attn_config`、扁平化的 `self_attn.{A_log,dt_bias,f_a_proj,f_b_proj}`、独立的 `q/k/v_conv1d`）核查并验证（`kimi_linear_real`、`kl=1.62e-11`）。 |
| **GPT-OSS (20B / 120B)** (`gpt_oss`) | — | 是 | 是 | 是 | 否 | 可学习注意力汇聚点、SWA、`o_bias`、路由器 logit 偏置、原生 `DType::MXFP4` 专家（`*_blocks` + `*_scales` 解交错为 17 字节块）及偏置、带截断的 QuickGELU-GLU | **数值验证与真实 HF 布局验证** | 已核查 `openai/gpt-oss-20b` 的原生 MXFP4 权重（`gate_up_proj_blocks`/`scales`、`down_proj_blocks`/`scales`），并在 CUDA Eager 和 Graph 上对照 `transformers.integrations.mxfp4` 参考实现验证（`gpt_oss_mxfp4`、`kl=2.05e-8`）。 |
| **MiMo-V2-Flash** (`mimo_v2_flash`) | — | 是 | 是 | 是 | 否 | 可学习汇聚点（`attention_sink_bias`/`sinks`）、SWA 的 KV 头数翻倍、`v_head_dim != head_dim` 时填充并应用 `attention_value_scale`、`layernorm_epsilon`、FP8 + 按张量并行切分的 `weight_scale_inv` | **数值验证与真实 HF 布局验证** | 已对照 `XiaomiMiMo/MiMo-V2-Flash`（`attention_sink_bias`、`layernorm_epsilon`、FP8 `F8_E4M3` + 按张量并行切分的 `k_proj.weight_scale_inv`）核查，并在 CUDA Eager 和 Graph 上验证（`mimo_v2_flash_fp8`、`kl=4.70e-8`）。 |
| **Llama 4 (Scout / Maverick)** (`llama4`) | — | 是 | 是 | 是 | 否 | 交错 RoPE、NoPE + iRoPE 查询温度调整、分块注意力、仅在 RoPE 层使用无权重 QK 归一化、输入缩放的 BF16 转置 MoE + `language_model.model.*` 多模态封装 | **数值验证与真实 HF 布局验证** | 已对照 `unsloth/Llama-4-Scout-17B-16E-Instruct`（`text_config` + `language_model.model.*` + `language_model.lm_head.weight` + BF16 专家）核查，并在 CUDA Eager 和 Graph 上验证（`llama4_mm`、`kl=3.41e-8`）。 |
| **ERNIE-4.5-MoE** (`ernie4_5_moe`) | — | 是 | 是 | 是 | 是 | 交错 RoPE、MoE + 共享专家 + `mlp.moe_statics.e_score_correction_bias` | **数值验证与真实 HF 布局验证** | 已对照 `baidu/ERNIE-4.5-21B-A3B-PT`（`mlp.moe_statics.e_score_correction_bias`、`tie_word_embeddings=true`）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证（`ernie4_5_real`、`kl=1.26e-8`）。 |
| **OLMo 2 / OLMo 3** (`olmo2`, `olmo3`) | — | 是 | 是 | 是 | 是 | 纯后归一化块（无前归一化）、全投影 QK 归一化、OLMo 3 混合 SWA + 双 theta RoPE | **数值验证与真实 HF 数据结构核查** | 已对照 `allenai/OLMo-2-1124-7B`（`F32`）和 `allenai/Olmo-3-7B-Think`（`BF16`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **Seed-OSS** (`seed_oss`) | — | 是 | 是 | 是 | 是 | IR、Graph、QKV 偏置、标准 GQA + SwiGLU | **数值验证与真实 HF 数据结构核查** | 已对照 `ByteDance-Seed/Seed-OSS-36B-Instruct`（`BF16`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |
| **SmolLM3** (`smollm3`) | — | 是 | 是 | 是 | 是 | IR、Graph、混合 RoPE / NoPE（`no_rope_layers`） | **数值验证与真实 HF 数据结构核查** | 已对照 `HuggingFaceTB/SmolLM3-3B`（`BF16`，完全匹配）核查，并在 CUDA Eager、Graph 和 Vulkan 上验证。 |

### 已知执行与加载限制

1. **`gemma2` 的注意力 logit 软截断**：注意力内核尚未应用 `tanh(score / cap) * cap`，实现前请将 Gemma 2 视为不支持。
2. **`gemma4` Safetensors**：仅支持 GGUF。Safetensors 加载器尚不能解析 Gemma 4 的 PLE 表、共享 KV 层、`attention_k_eq_v`、并行的稠密与 MoE 层或 `layer_scalar`。
3. **`phi3` / `phi4` LongRoPE**：标准和滑动窗口 Phi-3/4 已通过精确数值验证。尚不支持依赖 LongRoPE（`rope_scaling.type == "longrope"`）的权重。
4. **`qwen4exp` Vulkan**：仅支持 CUDA，Vulkan 会明确拒绝 `qwen4exp`。
5. **Safetensors 与 Vulkan 视觉（`qwen3vl`）**：CUDA 的 GGUF `mmproj` 视觉路径可用。Safetensors 视觉加载器缺少 `deepstack_merger_list` 和 Qwen2.5-VL Safetensors 配置解析。Vulkan 明确拒绝 `qwen3vl_merger`（尚未实现二维 M-RoPE 图像网格位置），也拒绝仅适用于 CUDA 的选项（KV 预算、CPU 线程设置、MoE 路由跟踪、`--fit`）。
6. **GGUF MTP 配套权重（`attach_gguf_mtp_sidecar`）**：支持标准稠密 NextN 配套权重（例如 `Qwen3.8-27B-FastMTP`），不支持 Qwen4Exp HC 或 MoE 的 MTP 配套权重。
7. **FP8 块缩放存储（`F8_E4M3` + `weight_scale_inv` / `.scale`）**：`DeepSeek-V3.2`、`DeepSeek-V4` 的注意力权重、`MiMo-V2-Flash`、`MiniMax-M2`、`Qwen3-FP8` 等块缩放 FP8 权重能正确加载和计算。加载时会在主机内存中将按块缩放的 FP8 矩阵反量化为 FP32，设备端不保留其原生形式。MXFP4 `*_blocks`/`*_scales` 和 `I8` + `F8_E8M0` 则直接打包为原生 4 位 `DType::MXFP4`，不会展开为浮点数。
8. **DeepSeek-V4.1（`deepseek_v41`）**：官方 `DeepSeek-V4.1-Flash` 在 `engram.*` 基础上增加了 `ffn.gate.bias_vl` 模块、`vision.*` 和多模态 `aligner.*`/`deepseek_v4` 权重，目前尚未实现。
9. **GGUF MoE 放置**：Qwen4-35B-A3B UD-Q4_K_M 开启 CUDA Graph 和 NVFP4 KV 后，将每层初始常驻专家数从 82 改成 81，短提示的 21 个 top-1 ID 虽然全部一致，但逐步解码的 logits 和预填最后一行都发生了变化。固定 82 个专家并对同一输入重复逐步解码，结果逐位一致。参见[放置检查](#3-检查-cuda-moe-放置)。

---

## 本地实模型验证记录

下表逐一列出本地权重的实际验证范围，不推及未测试的组合：

| 本地模型 | 格式 / 量化 | 架构 | 已验证范围 |
| :--- | :--- | :--- | :--- |
| `ThinkingCap-Qwen4-35B-A3B-NVFP4` | Safetensors NVFP4 | `qwen4exp` | CUDA 和 DFlash 2：文本生成、逐项核对包含 200 个对象的 JSON 回答、预填至 262,143 个词元。未评估长上下文准确性。 |
| `Qwen4-35B-A3B-NVFP4` | Safetensors NVFP4 | `qwen4exp` | 实模型 CUDA 推理、DFlash 2 + ShadowSAM、OpenCode 多轮 Agent 端到端验证、配置与采样及思考设置识别。 |
| [Swift-Qwen4-35B-A3B](#swift-qwen4) | Safetensors NVFP4 + FP8 | `qwen4exp` | CUDA 平面布局 `ChannelFp8` 融合预填与解码、打包行 PLE 预取去重、文本、图片、工具、多轮缓存、DFlash 2 基础冒烟测试（`3/3`）。 |
| `Qwen4-35B-A3B` | GGUF `UD-Q4_K_M` | `qwen4exp` | 实模型 CUDA 推理、配置与模板检查、Jinja2 与 HF 一致性。 |
| `gemma-4-E2B` | GGUF `Q4_K_M` | `gemma4` | **完整 HTTP 服务端到端验证**（思考与工具调用）、实模型 CUDA/Vulkan 推理、Jinja2 与 HF 一致性。 |
| `gemma-4-E4B` | GGUF `Q4_K_M` + `mmproj-F16` | `gemma4` | 实模型推理与配置、协议识别，未完成完整的 HTTP Agent 端到端验证。 |
| `Qwen3.8-27B-CRACK-IQ2_M` + `FastMTP` | GGUF `IQ2_M` | `qwen35` | 实模型 CUDA 推理与 FastMTP 加速、配置与协议识别、Jinja2 与 HF 一致性。 |
| `Ternary-Bonsai-2.5-27B` | GGUF `PTQ1_0` + MTP | `qwen35` | CUDA 原生 MTP、配置与协议识别。Vulkan 预填和解码未使用 MTP。 |
| `Clover-35B-A3B-Preview` | GGUF `IQ3_S/IQ3_XXS` | `clover_moe` | 实模型 CUDA 推理、配置与协议识别、Jinja2 与 HF 一致性。 |
| `Qwen3.5-2B` | GGUF `Q4_K_M` / `Q6_K` / `UD-Q4_K_XL` | `qwen35` | 实模型推理、配置与协议识别、Jinja2 与 HF 一致性。 |
| `Qwen3-0.6B` | GGUF `Q4_K_M` / `Q6_K` | `qwen3` | 实模型推理、配置与协议识别、Jinja2 与 HF 一致性。 |
| `Qwen3VL-4B` | GGUF `Q4_K_M` + `mmproj-F16` | `qwen3vl` | 实模型图文推理、配置与协议识别、Jinja2 与 HF 一致性。 |

在 CUDA 上，Qwen4 分片 GGUF 和 NVFP4 Safetensors 都能使用[匹配的 DFlash 2 草稿模型](CLI_GUIDE.zh-CN.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2)。[四引擎对比](../README.zh-CN.md#实测数据)中的 FusionRT GGUF 生成使用 DFlash 2，独立的短输入测试不使用外部草稿。图片输入后应分别验证纯文本续接和再次输入图片，记录实际请求中草稿可见的窗口、提议数和图执行回退情况。只看到 HTTP 请求完成或生成了固定长度的思考词元，无法判定答案正确。

### Swift-Qwen4

CUDA 可直接加载原版 `primitive-ai/Swift-Qwen4-35B-A3B-mixed-NVFP4-FP8-PLE-NVFP4` Safetensors 目录。40 个主干层中，20 层使用 NVFP4 专家组，20 层使用 FP8 专家组。加载器映射专家矩阵，按需读取分片 NVFP4 PLE 表，预填时按打包行去重 `PrefetchVirtualMemory` 预取请求。

FP8 路径要求权重为 E4M3，每个输出行对应一个有限的 FP32 正乘数（`weight_scale` 的形状为 `[rows, 1]`），投影输入宽度必须能被 128 整除。这种布局与上文按块缩放的 `weight_scale_inv` 不同。模型卡描述了逐词元 FP8 激活，FusionRT 的这条路径未应用逐词元动态 FP8 激活量化，两种方案的 logits 一致性尚未验证。NVFP4/FP8 混合专家组使用统一的浮点分组预填：Tensor Core 预填融合平面布局 `ChannelFp8` 的 Gate、Up 与激活，使用 BF16 下投影；CUDA 解码使用硬件 FP8 并在 M=2..8 的验证中去重；CPU 通过 AVX-512/AVX2 零拷贝执行冷专家。

对跨设备的短调用（1 至 8 行），只读专家缓存能将各路由排名对应的结果保留到最终求和。它要求 gate 和 up 矩阵采用独立平面布局，使用 SiLU、AVX-512 VNNI 的 CPU 分块和直接槽位映射。CPU 与 CUDA 采用相同的 FP32 累加顺序和激活函数。使用 12 GB RTX 5070 Ti Laptop 回放 Swift 的 45 个位置时，启用和禁用 FP8 专家提升得到的 logits 逐位一致。本测试覆盖专家放置变化，其他 CPU 后端和长预填使用不同的内核。

对共享预填窗口之外的短文本融合请求，按路由排名存储结果的混合专家池以不超过 8 行的分块保留路由顺序。兼容的池可以对完整分块共享一次层遍历。在该组内保持专家映射不变，随后各池按分块顺序记录自己的路由历史。这能降低首词元延迟，但可能推迟专家换入换出。不满一个分块时沿用原路径。磁盘缓存会区分按排名求和的混合提示与旧版冷热专家分别求和的结果。图片输入及大规模共享窗口扫描继续沿用原执行路径。

在 12 GB RTX 5070 Ti Laptop 上，服务通过了文本计算、双色图片识别、带整数参数的工具调用、14 次请求的合成 Agent 回放（128 条日志记录、两张图片、取消和重试）以及 RadixArk DFlash 2 基础冒烟测试（`3/3`）。这些测试仅确认基本功能。尚未验证这份权重在完整 256K 上下文下的表现，也未与原版 Qwen4 比较长任务质量。

---

## 原始文本分词

在 `2a05c89` 版本中，`BpeTokenizer::encode(text, false)` 对每个分词器的全部 1,879 个输入都生成了与参考实现相同的词元 ID。用例包括 1,154 个通用与重复文本样例和 725 种 Unicode 文本与相邻字符的组合。后者覆盖组合标记、阿拉伯文、印度文字、表情符号序列、特殊空白以及紧邻聊天标记的文本。

| 分词器来源 | 参考实现 | 对比的词元 ID 数 |
|---|---|---:|
| Qwen3-0.6B GGUF Q4_K_M | llama.cpp b13467 | 187,966 |
| Gemma-4-E2B GGUF Q4_K_M | llama.cpp b13467 | 205,779 |
| Qwen3.5-2B GGUF Q4_K_M | llama.cpp b13467 | 192,500 |
| Qwen4-35B-A3B-NVFP4 `tokenizer-compat/tokenizer.json` | Hugging Face `tokenizers` 0.23.3 | 192,500 |

Muse Glimmer 1.5 30B NVFP4 使用 o200k 切分规则。用同一批 1,879 个输入对比其原始 `tokenizer.json` 和 Hugging Face `tokenizers` 0.23.3，全部 158,793 个 ID 一致。单轮测试中，四个思考强度、默认设置和三个别名的渲染文本与 Transformers 一致，包含 BOS 的 161 个提示 ID 也逐个相同。模板调用了 `strftime_now`，比较时需确保本地日期相同。

排查分词差异时，请在应用聊天模板前对比同一份 UTF-8 字节。启用特殊词元解析并关闭自动插入 BOS。对 GGUF，用管道将不含末尾换行的原始字节传给 `llama-tokenize -m MODEL.gguf --stdin --ids --no-bos --no-escape`。对 JSON，使用 `Tokenizer.from_file(path).encode(text, add_special_tokens=False).ids`。比较完整的 ID 序列；即使词元数相等，合并结果仍可能不同。模板渲染和特殊词元自动插入应分别检查。

---

## Jinja2 聊天模板与 Hugging Face 官方实现的一致性

[Jinja 解释器](../src/server/jinja_template.cpp)渲染工具定义和参数时使用 [Transformers 聊天模板](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py)默认的 JSON 空格规则。模板可通过 `tojson(separators=(',', ':'))` 请求紧凑输出。HTTP 序列化使用自身的格式。

多轮用例包含系统消息、工具定义、含城市名“深圳”的对象参数和工具结果。七个内嵌 GGUF 模板（Qwen3-0.6B、Qwen3.5-2B、Qwen3VL-4B、Qwen4-35B、Qwen3.8-27B、Gemma-4-E2B、Clover-35B）均与 Transformers 5.22.1 逐字节匹配。还用同一用例检查了 Qwen4-35B NVFP4 兼容模板。八个模板在默认设置和 `enable_thinking=false` 下均匹配。两个 Qwen4 模板在 low、high 和 xhigh 强度下也均匹配。比较时两端使用相同的排序后对象键。FusionRT 按键序存储对象，因此 Python 输入中不同的键顺序仍可能改变提示字节。

以上测试覆盖 Jinja 解释器。Qwen4-35B 自动选择模板时使用原生渲染器。对同一工具交互，GGUF UD-Q4_K_M 和 NVFP4 在全部五种设置下得到的原生提示字节和词元 ID 一致。原生渲染器使用紧凑 JSON 表达工具定义，在本例中比内嵌模板少 19 个词元。检查提示一致性时，请记录渲染器并对比实际词元 ID。使用 `--chat-template jinja` 可显式选用内嵌模板。

对两种格式的内嵌 Qwen4 模板，Chat 请求解析器和渲染器在五种设置下也都生成了与参考实现相同的提示字节和词元 ID。另一项 CUDA HTTP 测试给两种格式发送了同一算术题。两者在 `xhigh` 下均报告 12 个思考词元，显式设置 5 个词元预算时均报告 5 个，`off` 时均为 0。这些数值只代表一个固定随机种子的例子。预算限定的是上限。

---

## 如何复测

### 1. 自动差分验证：微型、真实维度与真实布局

用 Hugging Face 官方 `transformers` 配置生成确定性的临时 GGUF 和 Safetensors 模型。覆盖六种真实权重布局：MXFP4 的 `*_blocks`/`*_scales`、DeepSeek-V4 原生 `F8_E4M3`/`I8` + `F8_E8M0`、MiMo-V2-Flash 按张量并行切分的 FP8、Llama-4 `language_model.model.*`、Kimi-Linear 扁平 KDA 与独立 `q/k/v_conv1d`、ERNIE-4.5 `mlp.moe_statics`。将 FusionRT（`eval-logits`）与 HF FP64/FP32 参考 logits 比较，区分量化误差（`q_kl`）和引擎误差（`kl`，参考为反量化权重），并自动清理临时文件：

```powershell
python scripts/verify_models.py --scale all --exe build/next/wg/fusionrt.exe --json-out build/verify-models.json
```

Safetensors 用例 `qwen2_window`、`qwen3_window` 和 `qwen2_moe_window` 测试启用滑动注意力、未显式指定各层类型的精简配置。稠密 Qwen2 和 Qwen3 从第 `max_window_layers` 层开始使用滑动注意力（从 0 编号）。Qwen2-MoE 仅在此边界之前的偶数层使用。显式提供的 `layer_types` 列表优先。

`gemma3_window`、`olmo3_window` 和 `gpt_oss_window` 检查精简 Safetensors 配置中的周期性全注意力。从第 1 层开始计数，Gemma 3 每 `sliding_window_pattern` 层（默认 6 层）、OLMo 3 每 4 层、GPT-OSS 每 2 层使用一次全注意力，其余层使用滑动注意力。显式指定的各层配置优先。GPT-OSS 仅支持 CUDA eager 和 CUDA Graph。

`smollm3_nope` 和 `llama4_nope` 均省略了逐层旋转位置编码掩码和间隔。两者默认每 4 层跳过一次旋转位置编码。启用滑动注意力后，SmolLM3 默认只在跳过旋转位置编码的层使用滑动窗口。Llama 4 默认在使用旋转位置编码的层采用分块注意力，其余层使用全注意力。`llama4_mask` 验证显式指定的注意力类型可以独立覆盖这一模式，不影响旋转位置编码的设置。

对于 [Muse Glimmer 1.5 30B NVFP4](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4)，用 `run --backend cuda --chatml --no-mmproj --kv-dtype f16` 加载原始 Safetensors 分片目录。内置模板按接收方区分消息。文本对话只显示 `user` 和 `commentary` 的消息正文。由于原始 ID 包含私有消息，CUDA `run --chatml` 对此模板不输出原始 ID。小模型与 Transformers 的对照测试跨越了滑动窗口边界。实模型测试在 12 GB 显卡上使用 FusionRT 自身的激活和 KV 路径，检查了短文本补全与 EOS。FusionRT 目前仅加载文本模型。Muse 内置视觉塔混用 MXFP8 与 NVFP4 投影，Safetensors 视觉加载器尚不支持，因此无法输入图片和视频。尚未验证 QAT 数值是否精确一致，也未验证外部草稿模型。

Muse 工具输入测试覆盖初始请求、附带工具结果的回放和嵌套参数样例，模板渲染字节与 token ID 均与 Transformers 一致。使用原始 NVFP4 权重时，流式和非流式 Chat 请求都返回结构化的 `lookup` 调用，城市为 Paris，结束原因为 `tool_calls`。按调用 ID 回放返回的助手消息和模拟工具结果后，输出的天气代码与请求完全一致。解析器接受发给已声明函数的完整 ATEM 调用，公开消息仍保留为文本。本项仅验证了自动选择单个非嵌套工具的情况，未验证延迟加载的命名空间和并行工具调用。

本地文本 API 冒烟测试可使用 `serve --model <directory> --backend cuda --no-mmproj --kv-dtype f16 --max-seq 4096 --spec-ngram 7 --host 127.0.0.1 --port 21493`。在 RTX 5070 Ti Laptop 上，52 层中有 31 层能放进显存，两次图捕获均回退到 eager 执行。用户消息为 “Please answer with the capital of France only.”（请只回答法国首都），temperature 1、top-p 0.95、top-k 64、min-p 0、seed 42、max_tokens 256，流式和非流式 `/v1/chat/completions` 均只返回 `Paris`，以 `stop` 结束。2026-12-21 的第二次请求复用了 161 个提示 token 中的 160 个。两次补全分别使用了 176 和 251 个 token，其中推理 token 分别为 165 和 240 个。此项仅检查可见文本和终止行为，两次请求的流式模式和缓存复用情况均不同。

Safetensors 用例 `glm4_defaults` 和 `glm4_moe_defaults` 都省略了旋转比例和 RMSNorm epsilon。依据 [Glm4Config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm4/configuration_glm4.py) 和 [Glm4MoeConfig](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm4_moe/configuration_glm4_moe.py)，两者都旋转每个注意力头的一半维度。稠密 GLM-4 的 RMSNorm epsilon 默认为 `1.5625e-7`，GLM-4 MoE 默认为 `1e-5`。显式值优先。GLM-4 MoE Lite 使用自己的 MLA 维度。

Safetensors 用例 `qwen3_5_rope`、`qwen3_5_moe_rope` 和 `qwen3_next_rope` 只提供 `rope_theta`，未指定旋转比例。加载器默认将每个注意力头的四分之一维度用于 RoPE，与 Transformers 一致。显式设置 `partial_rotary_factor` 或 `rotary_dim` 可覆盖默认值。

对于 `tiny` 用例的原始权重，验证器在 CPU 上以 FP64 参数和 eager 专家调度运行 Transformers 模型。输出 logits 必须为 FP64，随后才转为 float32 比较。前向执行失败或输出类型不符都会导致参考检查失败。个别模型操作内部仍可能使用较低精度。反量化权重另用 FP32 参考结果。

Safetensors 和 GGUF 各有三个 Llama YaRN 用例，原始上下文为 64 个 token，用 96 个 token 检查默认幅度、显式 `attention_factor` 和 `mscale` / `mscale_all_dim` 比值。对各层统一、覆盖整个注意力头的 RoPE，加载器将两侧幅度并入注意力分数缩放系数。如果只旋转部分维度，或滑动窗口使用独立的 RoPE 参数，加载器会拒绝非 1 的缩放系数。测试覆盖采用默认校正区间取整方式的标准 GQA。GGUF 用例使用缩放元数据，不显式提供 `rope_freqs.weight` 张量。GGUF 的 `rope.scaling.attn_factor` 与计算所得增益相乘，Safetensors 的 `attention_factor` 则直接替换该增益。MLA 使用独立路径。升级后，带 RoPE 因子张量且使用默认注意力缩放的 CUDA 磁盘前缀缓存会有一次未命中，以免复用按旧频率计算的键。

测试套件用余弦相似度和 KL 散度将逐步 logits 与参考结果比较，再用余弦相似度将预填充和前缀复用的最后一行分别与逐步执行的最后一行比较。单个 token 无法拆分前缀，此时报告显示 `kv=n/a`，JSON 写入 `kv_cos: null`。Top-1 一致率单独报告。即使用例通过，Top-1 或个别 float32 数值也可能不同。

如果 logits 含非有限值、缺少必需的余弦分数，或请求的运行配置、JSON 元数据和二进制维度不一致，验证器会判定失败。它会逐行检查报告中的每步 argmax 与二进制对应行是否相符。用例显式选择 Graph 模式或 KV 数据类型时，CLI 必须报告所选设置。Graph 标志仅记录配置，不能证明每一步都回放了捕获的图。仅当显式请求且确认使用 Q8_0 或 NVFP4 KV 时，才采用低位 KV 容差。

要检查验证器本身，在仓库根目录运行 `python -m unittest discover -s tests -p test_verify_models.py`。需要相同的 Python 依赖，无需 GPU。

默认规模为 `tiny`。可用 `--scale all` 组合多个规模。选择为空或显式指定的用例没有匹配的运行配置时，程序以状态码 2 退出。每个命名用例在所选格式和后端配置的每种组合上各跑一次。例如三个 Qwen 窗口用例各用 Safetensors 在 CUDA eager、CUDA Graph 和 Vulkan 上运行一次，共 9 次。

| 规模 | 命名用例数 | 运行次数 |
|---|---:|---:|
| `tiny` | 50 | 192 |
| `realdim` | 5 | 17 |
| `real_layout` | 6 | 12 |
| **合计** | **61** | **221** |

完整运行通过后，在 PowerShell 中检查覆盖范围并列出 Top-1 不一致的用例。

```powershell
$results = Get-Content -Raw build/verify-models.json | ConvertFrom-Json
$results | Group-Object scale | Select-Object Name, @{Name='Cases'; Expression={
    ($_.Group.case | Sort-Object -Unique).Count
}}, Count | Format-Table
$results | Where-Object {
    $hits, $total = $_.eng_top1 -split '/'
    $hits -ne $total
} | Select-Object case, fmt, backend, kv_dtype, eng_top1
```

```powershell
# Only real HF checkpoint wire-layout checks (6 real layouts / 12 runs)
python scripts/verify_models.py --scale real_layout --exe build/next/wg/fusionrt.exe

# Only tiny models, including RoPE and sliding attention variants
python scripts/verify_models.py --scale tiny --exe build/next/wg/fusionrt.exe

# Only real-dimension few-layer checks (head_dim=128, H=1024, Q8_0/Q4_0/BF16/F16/MoE offload/quant KV)
python scripts/verify_models.py --scale realdim --exe build/next/wg/fusionrt.exe

# Compare one-file and three-file GGUF layouts for the same synthetic weights
python scripts/verify_models.py --scale all --check-gguf-shards --exe build/next/wg/fusionrt.exe

# Four real-layout cases, seven backend runs
python scripts/verify_models.py --scale real_layout --cases gpt_oss_mxfp4,deepseek_v4_real,mimo_v2_flash_fp8,llama4_mm --exe build/next/wg/fusionrt.exe
```

可选的 `--check-gguf-shards` 检查只选择 GGUF 用例。每个用例在每个后端运行两次。第一个分片只含元数据，张量交替放入另外两个分片。测试要求每一步的 logits 逐位相等，`eval-logits --mode both` 报告一致，包括预填充和 KV 复用指标。输出文件名可以不同。两次运行匹配时，JSON 记录会增加 `gguf_shard_parity: true`。常规参考容差仍各自生效。

### 2. 查看单个模型的 logits

```powershell
$model = "path/to/model.gguf"  # or a Hugging Face model directory
build/next/wg/fusionrt.exe eval-logits --model $model --token-ids 1,2,3,4 --mode both --backend cuda --graph
```

使用 `--output` 时，`step` 为每个输入 token 写入一行，`prefill` 只写最后一行。`both` 模式下，二进制文件包含逐步执行的各行。JSON 包含最终预填充对照结果，输入至少两个 token 时还会包含前缀复用对照结果。如需保存预填充行，请单独运行 `--mode prefill`。裸模式下的 `eval-ppl` 测量教师强制下的单 token 解码，无法验证批量预填充改动。

### 3. 检查 CUDA MoE 放置

[compare_logits.py](../scripts/compare_logits.py) 依赖 NumPy。脚本依次运行同一模型两次，检查初始放置报告和输入 ID，再逐位比较有限的 float32 值。请根据模型和设备容量选择两种数量。先用相同数量做对照，检查结果能否复现。

```powershell
$shared = @("--model", $model, "--prompt", "What is the capital of Germany?", "--moe-dynamic-cache", "--no-moe-fprof")
python scripts/compare_logits.py --repeat-auto -- @shared
python scripts/compare_logits.py --repeat-auto --mode prefill -- @shared
python scripts/compare_logits.py --experts 82 82 -- @shared
python scripts/compare_logits.py --experts 82 81 -- @shared
python scripts/compare_logits.py --experts 82 81 --mode prefill -- @shared
```

退出码 0 表示逐位相同，1 表示发生漂移，2 表示对照无效或执行出错。计算相对 L2 时以第一次运行为基准。报告中的 argmax 与二进制 logits 不符时，对照无效。

使用 `--repeat-auto` 让引擎在两次启动时自行选择放置方式。两次运行继承相同的环境，包括 `FUSIONRT_PREFILL_CPU_SHARE`。脚本要求两次运行中每层的初始布局和 GPU 槽位数相同，分别通过 `layout` 和 `gpu_experts` 报告。初始槽位总数无法说明运行中迁移了哪些专家。对照时请保持硬件配置文件、图设置、上下文容量和 KV 数据类型一致。

`first_difference` 定位首次比特变化。`first_top1_difference` 给出首个获选 token 不同的行号（从 0 开始）和两个词表 ID。所有行的获选 token 一致时，返回 `null`。预填充模式下，第 0 行代表提示词最后一个位置。

两种模式使用同一输入。如果提示词很少路由到某位专家，只改变这一位专家的放置就可能漏掉问题。请在设备容量允许的范围内再做一次更大幅度的调整，即使 `top1_hits` 等于 `rows`，也要检查 `different_values`。上述 HF 容差检查不能保证不同放置方式下逐位一致。

#### 固定放置方式，对比两个构建版本

对于预期不改变 logits 的改动，只更换可执行文件。安装 NumPy 后，在仓库根目录运行以下命令。将 `$reference` 和 `$candidate` 设为两个可执行文件的路径，将 `$model` 设为第一个 GGUF 分片或 Safetensors 目录，将 `$count` 设为常驻专家数，确保还有部分专家留在 CPU 端。将 `$deviceProfile` 设为共用的硬件配置文件路径，`$context` 设为上下文容量，`$kv` 设为 KV 数据类型。

```powershell
@'
import sys
import tempfile
from pathlib import Path
from scripts.compare_logits import compare, run

reference, candidate, model, count, profile, context, kv = sys.argv[1:]
args = ["--model", model, "--profile", profile, "--max-seq", context, "--kv-dtype", kv,
        "--graph", "--cpu-affinity", "spread", "--moe-global-arena",
        "--moe-dynamic-cache", "--no-moe-fprof", "--prompt", "What is the capital of Germany?"]
drift = False
with tempfile.TemporaryDirectory() as tmp:
    for mode in ("step", "prefill"):
        a, b = [run(exe, args, mode, int(count), Path(tmp) / f"{i}.frlg")
                for i, exe in enumerate((reference, candidate))]
        keys = ("tokens", "model_arch", "weight_dtype", "backend", "kv_dtype", "graph", "fused")
        if a.slots != b.slots or any(a.meta[k] != b.meta[k] for k in keys):
            raise ValueError(f"Inconsistent {mode} comparison")
        result = compare(a.logits, b.logits)
        print(mode, sum(a.slots), result)
        drift |= result["different_values"] != 0
sys.exit(int(drift))
'@ | python - $reference $candidate $model $count $deviceProfile $context $kv
```

对照通过只说明该模型、提示词和初始放置下的结果一致。请再选一种权重格式复测，并单独执行上述放置检查。即便最终 logits 相同，跳过的专家也可能在激活缓冲区留下旧值。CUDA `fusionrt_cpp_suite` 还会直接检查索引式 Q8_1 内核中冷路由和填充路由的激活缓冲区。

#### 检查预填充期间的 CPU 分担情况

提示词要足够长，才能启用 CUDA 共享双窗口。例如，将 `$model` 设为 GGUF MoE 模型的第一个分片，将 `$ids` 设为此前 `eval-logits` 报告中用逗号分隔的输入 ID。

```powershell
python scripts/compare_logits.py --prefill-cpu-share -- --model $model --token-ids $ids --moe-global-arena --moe-dynamic-cache --no-moe-fprof
```

上述命令以自动放置方式运行两次预填充。基准组通过 `FUSIONRT_PREFILL_CPU_SHARE=0` 关闭 CPU 分担，候选组在子进程中清除此变量，使用默认策略。对照要求初始放置、窗口大小和窗口调用次数一致。每次运行都必须报告一份计划和一次已完成的共享预填充阶段。仅候选组必须计划让 CPU 分担并实际执行 CPU 路由。如果缺少证据、计数器不一致或 CPU 分担计划未执行，程序以状态码 2 退出。

`planned_cpu_share` 记录初始策略。`shared_prefill` 数组依次给出基准组和候选组的执行计数。服务日志中的 `MoE shared prefill completed` 也包含这些计数。

| 计数器 | 共享阶段内的统计范围 |
| --- | --- |
| `window_calls` | 已完成的层窗口数。多个分块可能多次访问同一层。 |
| `cpu_calls` | CPU 至少计算了一条冷路由的窗口调用次数。 |
| `cpu_routes` | CPU 实际处理的 token 与专家配对数，包括同一专家的重复使用。 |

这些计数不含解码和共享窗口之外的工作。计数相等也不能证明相同的专家在相同的设备上执行。

检查最后一行整个词表的 `different_values` 和 `max_abs`。出现差异说明结果对执行路径敏感。要判断哪一方更准确，需要独立参考结果。运行 `python -m unittest discover -s tests -p test_compare_logits.py` 可执行对照工具的纯 CPU 测试。

### 4. 接入新架构

各后端（`cuda_loader.cpp`、`vulkan_weights.cpp`、`vulkan_dispatch.cpp`、`model_graph.cpp`）直接读取每层的能力字段（`geglu`、`v_norm`、`attention_scale`、`query_heads`、`kv_heads`、`head_dim`、`rope_theta`、`rotary_dims`、`rope_factors`、`sliding_window`、`gated_q_attn`、`mla`、`post_attn_norm`、`post_ffn_norm`），无需根据 `model_architecture` 字符串选择执行分支。如果新模型由现有基础算子组成，按以下步骤接入：

1. 在 [gguf_model_loader.cpp](../src/models/gguf_model_loader.cpp) 或 [safetensors_model_loader.cpp](../src/models/safetensors_model_loader.cpp) 中映射配置字段和张量名。两个加载器共用 [model_loader.cpp](../src/models/model_loader.cpp) 中的 GDN 校验、RoPE 因子和检查点缩放校验。HF 架构名、单位偏移归一化等格式特有的约定留在对应加载器中。
2. 在 `scripts/verify_models.py` 中添加小模型或真实维度的规格，再运行 `python scripts/verify_models.py --scale all --cases <case_name>`。
3. 根据实际验证等级和仍存在的缺口更新上表。
