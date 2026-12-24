# FusionRT Model Compatibility Matrix

**English** · [简体中文](MODEL_COMPATIBILITY.zh-CN.md)

This document tracks the verified compatibility of model architectures, file formats, execution backends, and high-performance paths in FusionRT. It is updated as verification expands and explicitly separates real-checkpoint tests from synthetic math verification.

Read each entry as evidence for the listed backend, format and workload. A model-level check does not certify every combination of vision, speculation, context length and concurrency. Use the [CLI guide](CLI_GUIDE.md) for configuration and the [benchmark protocol](BENCHMARK.md) for performance comparisons.

### Split GGUF weights

Keep all parts together and pass the first file (for example `model-00001-of-00003.gguf`) to `inspect`, `run` or `serve`. FusionRT reads model metadata and the tokenizer from the first file. The tensor index spans all shards, including checkpoints with a metadata-only first file. The loader checks the split numbers, total tensor count and duplicate names before inference. Each tensor uses its own file mapping. CUDA disk prefix reuse also depends on the additional weight files.

## Verification Tiers

| Tier | Meaning | What It Proves | What It Does **Not** Prove |
| :--- | :--- | :--- | :--- |
| **Real-Weight E2E** (真实模型运行通过) | Real full-weight checkpoint tested on local hardware through inference and/or OpenAI-compatible HTTP serving with thinking & tool-call protocol. | End-to-end usability, real weights, tokenizer/template/protocol behavior. | Behavior on untested model sizes or quantizations. |
| **Real-Weight Inference / Config** (真实模型加载运行) | Real full-weight checkpoint loaded and tested on local hardware for inference and/or protocol & sampling config recognition. | Real-weight loading, execution, and config/template parsing. | Full multi-turn HTTP Agent E2E unless explicitly noted. |
| **Real HF Layout Verified** (真实权重结构兼容) | Audited against official Hugging Face `config.json`, `model.safetensors.index.json`, and Safetensors shard headers (tensor names, shapes, dtypes, `quantization_config`), and differentially verified via `scripts/verify_models.py --scale real_layout` using the exact shipped wire format (e.g., MXFP4 `*_blocks`/`*_scales`, `F8_E4M3` + `F32`/`F8_E8M0` block scales, `I8` + `F8_E8M0` FP4 experts, `language_model.model.*` wrappers). | Exact loader schema, quantization packing/dequantization, and forward math on the official HF wire layout. | Full-scale real-checkpoint memory footprint, long-context stability, or generation quality. |
| **Tiny + Real-Dim Math Verified** (数学验证通过) | Deterministic weights instantiated from official Hugging Face `transformers` model classes and differentially checked via `scripts/verify_models.py --scale all` against HF reference logits (top-1, cosine similarity, KL divergence, prefill-vs-step, KV reuse). | Numerical agreement within case tolerances for the tested combinations of loader, backend, KV dtype, weight format and MoE placement. | Compatibility with official HF checkpoint quantization/naming variants unless also **Real HF Layout Verified**. |
| **Partial / Theoretical** | Shares verified primitives, or supported only on a subset of formats/backends/features. | Basic structural alignment. | Unverified paths may have missing mappings or fallbacks. |
| **Unsupported** | Required architectural primitive is not implemented yet. | — | Cannot produce accurate output yet. |

> [!NOTE]
> Local verification hardware: RTX 5070 Ti Laptop (12 GB VRAM, Blackwell SM 120), Windows 11 + WSL Linux GCC.

---

## Architecture Matrix

| Architecture | GGUF | Safetensors | CUDA Eager | CUDA Graph | Vulkan | High-Perf Paths | Verification Tier | Known Gaps / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Llama / Llama 2** (`llama`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MMQ, Packed Q8_1, Quant KV (`F16`/`Q8_0`/`NVFP4`) | **Tiny + Real-Dim Math Verified** | Verified on FP32/F16, `Q8_0`, `Q4_0`, `Q8_0` KV, `NVFP4` KV (`head_dim=128, H=1024`). |
| **Llama 3 / 3.1 / 3.2 RoPE** (`llama3_rope`) | Yes | Yes | Yes | Yes | Yes | Same as Llama + RoPE frequency factors | **Tiny + Real-Dim Math Verified** | `llama3`, `linear`, `yarn`, `proportional` RoPE scaling unified in loader. |
| **Qwen2 / Qwen2.5** (`qwen2`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MMQ, Packed Q8_1, Quant KV | **Tiny + Real-Dim Math Verified** | QKV bias supported in GGUF & ST. |
| **Qwen2-MoE** (`qwen2_moe`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MoE offload, shared expert + sigmoid gate, Vulkan `ParallelQ8_1` | **Tiny + Real-Dim Math Verified** | Added GGUF `qwen2moe` mapping and mixed-dtype shared expert normalization. |
| **Qwen3** (`qwen3`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MMQ, Packed Q8_1, Quant KV, QK-norm | **Real-Weight Inference + Tiny/Real-Dim Math Verified** | Real checkpoint: `Qwen3-0.6B` (`Q4_K_M`, `Q6_K`); real-dim `BF16` ST verified. |
| **Qwen3-MoE** (`qwen3_moe`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MoE offload (all-GPU & split CPU/GPU), shared prefill window | **Tiny + Real-Dim Math Verified** | Verified all-GPU & offload (`--moe-gpu-experts 2`) on real-dim `Q8_0` (`head_dim=128`). |
| **Qwen3.5 / Qwen3.8 Dense** (`qwen35`, `qwen3_5`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GDN linear attention + gated-Q full attention, MTP / FastMTP | **Real-Weight Inference + Tiny Math Verified** | Vulkan supports text with MRoPE sections. Image positions require CUDA. Real checkpoints include `Qwen3.5-2B`, `Qwen3.8-27B` (`IQ2_M` + FastMTP), `Ternary-Bonsai-2.5-27B` (`PTQ1_0` + MTP). |
| **Qwen3.5-MoE** (`qwen35moe`, `qwen3_5_moe`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GDN + MoE offload + shared expert + gated-Q | **Tiny Math Verified** | Both GGUF and Safetensors verified against HF `Qwen3_5MoeForCausalLM`. |
| **Qwen3-VL / Qwen3-VL-MoE** (`qwen3vl`, `qwen3vlmoe`) | Yes | Partial | Yes | Yes | Partial | IR, Graph, GGUF `mmproj` vision encoder | **Real-Weight Inference (GGUF)** | CUDA supports the GGUF projector for `Qwen3VL-4B`. Vulkan rejects DeepStack and `qwen3vl_merger`; Safetensors `vision.cpp` lacks `deepstack_merger_list` and Qwen2.5-VL ST vision config. |
| **Qwen4-35B-A3B** (`qwen4exp`) | Yes | Yes | Yes | Yes | No | NVFP4 SM120, VMM Elastic Pool, Shared Prefill Window, DFlash 2 + ShadowSAM | **Real-Weight E2E (OpenCode Agent)** | CUDA-only (Vulkan rejects `qwen4exp`); primary benchmark & Agent target (`NVFP4` & `UD-Q4_K_M`). |
| **Clover-MoE** (`clover_moe`) | Yes | No | Yes | Yes | Yes | CUDA block diffusion, AR decode, MoE offload | **Real-Weight Inference (GGUF)** | Real checkpoint: `Clover-35B-A3B-Preview` (`IQ3_S/IQ3_XXS`); `inspect_model_config` fixed. |
| **Mistral / Mistral3** (`mistral`, `mistral3`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, SWA KV, MMQ, Packed Q8_1 | **Tiny Math Verified** | Sliding window attention enabled for all architectures (removed `!gemma4` restriction). |
| **Mixtral** (`mixtral`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MoE offload | **Tiny Math Verified** | ST loader maps `block_sparse_moe.{gate,experts.*.w1/w3/w2}` into unified MoE layout. |
| **Phi-3 / Phi-4** (`phi3`) | Yes | Yes | Yes | Yes | Partial | IR, Graph, fused `qkv_proj` & `gate_up_proj` | **Tiny Math Verified (Standard / SWA)** | `rope.scaling.type == "longrope"` (`short_factor`/`long_factor` + mscale) is not implemented yet. |
| **Gemma (v1)** (`gemma`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GeGLU, `embed_scale`, `+1` unit-offset RMSNorm | **Tiny Math Verified** | Fixed GGUF v1 GeGLU & `embed_scale=sqrt(H)` (was silently wrong, now `kl < 1e-8`). |
| **Gemma 2** (`gemma2`) | Partial | Partial | Partial | Partial | Partial | 4-norm, GeGLU, SWA | **Unsupported (Softcap Missing)** | Requires `attn_logit_softcapping` inside attention kernels; not implemented yet. |
| **Gemma 3** (`gemma3`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, 4-norm, QK-norm, dual-RoPE (local SWA + global full), GeGLU | **Tiny + Real-Dim Math Verified** | Verified on real-dim `F16` (`head_dim=128`) across CUDA eager, Graph, and Vulkan. |
| **Gemma 4** (`gemma4`) | Yes | No | Yes | Yes | Yes | IR, Graph, PLE, shared KV, `k_eq_v`, V-norm, dual-head-dim, GGUF `mmproj` | **Real-Weight E2E (GGUF) + Tiny Math Verified** | Real checkpoints: `gemma-4-E2B` (full HTTP thinking+tool E2E), `gemma-4-E4B`. Safetensors Gemma4 loader not implemented yet. |
| **DeepSeek-V2 / V3** (`deepseek2`) | Yes | Yes | Yes | Yes | Yes | MLA latent attention, interleaved RoPE, MoE + shared experts, `e_score_correction_bias`, group top-k | **Tiny Math Verified** | Both GGUF and Safetensors verified (`kl < 1e-12`); `MLA_ATTN_BLOCK` decode-batch correctly guarded. |
| **DeepSeek-V3.2** (`deepseek_v32`) | — | Yes | Yes | Yes | No | MLA + DSA Lightning Indexer (non-interleaved indexer RoPE, LayerNorm K, exact sparse top-k) + MoE + FP8 block-scale (`weight_scale_inv`) | **Math Verified + Real HF Schema Audited** | Audited against `deepseek-ai/DeepSeek-V3.2` (`F8_E4M3` + `F32` `weight_scale_inv`, `[128,128]` blocks); CUDA eager & Graph (`kl=2.76e-13`). Note: FP8 blockwise weights expand to F32 at load time. |
| **DeepSeek-V4 (Flash / Pro)** (`deepseek_v4`) | — | Yes | Yes | No | No | mHC (4-stream Sinkhorn-Knopp + HyperHead), Shared K=V MQA + sinks + conjugate RoPE, Sliding/HCA/CSA + Lightning Indexer, grouped `o_a_proj`, Hash-MoE (`tid2eid`) + `sqrtsoftplus` TopK-MoE, native `DType::MXFP4` experts (`I8`+`F8_E8M0`) + FP8 (`F8_E4M3`+`F8_E8M0`) attn | **Math Verified + Real HF Layout Verified** | Audited & differentially verified (`deepseek_v4_real`, `kl=7.06e-13`) against `deepseek-ai/DeepSeek-V4-Flash` & `DeepSeek-V4-Pro` native layout (`embed.weight`, `layers.{L}.{attn,ffn}`, `F8_E8M0` scales, native 4-bit MXFP4 separate experts). `DeepSeek-V4.1` (`deepseek_v41` Engram + VL aligner) is **not yet supported**. |
| **Muse Glimmer 1.5** (`muse_glimmer`) | — | Yes | Yes | Yes | — | Gated attention, sliding RoPE + global NoPE, NVFP4 scaled weights | **Tiny Math Verified + Real Text Smoke** | CUDA Graph tested on tiny only. Real 30B NVFP4 used eager with host streaming. |
| **GLM-4** (`glm4`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, 4-norm, fused `gate_up_proj`, QKV bias, partial interleaved RoPE | **Tiny Math Verified** | Both GGUF and Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **GLM-4.5 / 4.7** (`glm4_moe`) | — | Yes | Yes | Yes | Yes | IR, Graph, QK-norm, partial RoPE, MoE + shared experts + `e_score_correction_bias` + group top-k | **Math Verified + Real HF Schema Audited** | Audited against `zai-org/GLM-4.5-Air` (`BF16`/`F32`, exact match); CUDA eager, Graph, Vulkan verified. |
| **GLM-4.7-Flash / GLM-5 Lite** (`glm4_moe_lite`) | — | Yes | Yes | Yes | Yes | MLA latent attention, interleaved RoPE, MoE + shared experts + `e_score_correction_bias` | **Math Verified + Real HF Schema Audited** | Audited against `zai-org/GLM-4.7-Flash` (`BF16`/`F32`, exact match); CUDA eager, Graph, Vulkan verified. |
| **GLM-5 / 5.2** (`glm_moe_dsa`) | — | Yes | Yes | Yes | No | MLA + DSA Lightning Indexer (interleaved indexer RoPE + `"shared"` indexer layers) + MoE | **Math Verified + Real HF Schema Audited** | Audited against `zai-org/GLM-5` (`BF16`/`F32`, exact match); CUDA eager & Graph verified (`kl=6.04e-11`). |
| **Qwen3-Next** (`qwen3_next`) | — | Yes | Yes | Yes | Yes | GDN linear attention (`in_proj_qkvz`/`in_proj_ba` unpack) + gated-Q attention + MoE + unit-offset norms | **Math Verified + Real HF Schema Audited** | Audited against `Qwen/Qwen3-Next-80B-A3B-Instruct` (`BF16`, exact match); CUDA eager, Graph, Vulkan verified. |
| **MiniMax-M2 / M2.5** (`minimax_m2`) | — | Yes | Yes | Yes | Yes | IR, Graph, full-projection QK-norm (`full_qk_norm`), partial RoPE, sigmoid MoE + FP8 block-scale (`weight_scale_inv`) | **Math Verified + Real HF Schema Audited** | Audited against `MiniMaxAI/MiniMax-M2` & `M2.5` (`F8_E4M3` + `F32` `weight_scale_inv`, `block_sparse_moe.experts.{E}.w1/w2/w3`); CUDA eager, Graph, Vulkan verified. |
| **Kimi Linear** (`kimi_linear`) | — | Yes | Yes | Yes | No | KDA (channel-gated Delta linear attention with low-rank forget/output gates) + NoPE MLA + MoE | **Math Verified + Real HF Layout Verified** | Audited & verified (`kimi_linear_real`, `kl=1.62e-11`) against `moonshotai/Kimi-Linear-48B-A3B-Instruct` (`linear_attn_config`, flat `self_attn.{A_log,dt_bias,f_a_proj,f_b_proj}`, separate `q/k/v_conv1d`). |
| **GPT-OSS (20B / 120B)** (`gpt_oss`) | — | Yes | Yes | Yes | No | Learnable attention sinks, SWA, `o_bias`, router logit bias, native `DType::MXFP4` experts (`*_blocks`+`*_scales` de-interleaved into 17B blocks) + biases & clamped QuickGELU-GLU | **Math Verified + Real HF Layout Verified** | Audited & verified (`gpt_oss_mxfp4`, `kl=2.05e-8`) against `openai/gpt-oss-20b` native MXFP4 checkpoint (`gate_up_proj_blocks`/`scales`, `down_proj_blocks`/`scales`) vs `transformers.integrations.mxfp4` reference on CUDA eager & Graph. |
| **MiMo-V2-Flash** (`mimo_v2_flash`) | — | Yes | Yes | Yes | No | Learnable sinks (`attention_sink_bias`/`sinks`), SWA KV head doubling, `v_head_dim != head_dim` padding + `attention_value_scale`, `layernorm_epsilon`, FP8 + TP-sharded `weight_scale_inv` | **Math Verified + Real HF Layout Verified** | Audited & verified (`mimo_v2_flash_fp8`, `kl=4.70e-8`) against `XiaomiMiMo/MiMo-V2-Flash` (`attention_sink_bias`, `layernorm_epsilon`, FP8 `F8_E4M3` + TP-sharded `k_proj.weight_scale_inv`) on CUDA eager & Graph. |
| **Llama 4 (Scout / Maverick)** (`llama4`) | — | Yes | Yes | Yes | No | Interleaved RoPE, NoPE + iRoPE query temperature tuning, chunked attention, RoPE-only unweighted QK-norm, input-scaled BF16 transposed MoE + `language_model.model.*` multimodal wrapper | **Math Verified + Real HF Layout Verified** | Audited & verified (`llama4_mm`, `kl=3.41e-8`) against `unsloth/Llama-4-Scout-17B-16E-Instruct` (`text_config` + `language_model.model.*` + `language_model.lm_head.weight` + BF16 experts) on CUDA eager & Graph. |
| **ERNIE-4.5-MoE** (`ernie4_5_moe`) | — | Yes | Yes | Yes | Yes | Interleaved RoPE, MoE + shared experts + `mlp.moe_statics.e_score_correction_bias` | **Math Verified + Real HF Layout Verified** | Audited & verified (`ernie4_5_real`, `kl=1.26e-8`) against `baidu/ERNIE-4.5-21B-A3B-PT` (`mlp.moe_statics.e_score_correction_bias`, `tie_word_embeddings=true`) on CUDA eager, Graph, Vulkan. |
| **OLMo 2 / OLMo 3** (`olmo2`, `olmo3`) | — | Yes | Yes | Yes | Yes | Pure Post-Norm blocks (no pre-norm), full-projection QK-norm, OLMo 3 hybrid SWA + dual-theta RoPE | **Math Verified + Real HF Schema Audited** | Audited against `allenai/OLMo-2-1124-7B` (`F32`) & `allenai/Olmo-3-7B-Think` (`BF16`, exact match); CUDA eager, Graph, Vulkan verified. |
| **Seed-OSS** (`seed_oss`) | — | Yes | Yes | Yes | Yes | IR, Graph, QKV bias, standard GQA + SwiGLU | **Math Verified + Real HF Schema Audited** | Audited against `ByteDance-Seed/Seed-OSS-36B-Instruct` (`BF16`, exact match); CUDA eager, Graph, Vulkan verified. |
| **SmolLM3** (`smollm3`) | — | Yes | Yes | Yes | Yes | IR, Graph, hybrid RoPE / NoPE (`no_rope_layers`) | **Math Verified + Real HF Schema Audited** | Audited against `HuggingFaceTB/SmolLM3-3B` (`BF16`, exact match); CUDA eager, Graph, Vulkan verified. |

### Known Execution / Loader Boundaries

1. **`gemma2` attention logit softcapping**: Attention kernels do not yet apply `tanh(score / cap) * cap`; Gemma 2 should be treated as unsupported until added.
2. **`gemma4` Safetensors**: Supported via GGUF only (Safetensors loader does not yet parse Gemma 4 PLE tables, shared KV layers, `attention_k_eq_v`, parallel dense+MoE, or `layer_scalar`).
3. **`phi3` / `phi4` LongRoPE**: Standard and sliding-window Phi-3/4 pass exact math verification; checkpoints requiring LongRoPE (`rope_scaling.type == "longrope"`) are not yet supported.
4. **`qwen4exp` Vulkan**: Supported on CUDA only; Vulkan explicitly rejects `qwen4exp`.
5. **Safetensors & Vulkan Vision (`qwen3vl`)**: CUDA GGUF `mmproj` vision works; Safetensors vision loader lacks `deepstack_merger_list` and Qwen2.5-VL ST config parsing. Vulkan explicitly rejects `qwen3vl_merger` (2D M-RoPE image grid positions are not implemented on Vulkan) and CUDA-only flags (KV budgets, CPU thread settings, MoE route tracing, `--fit`).
6. **GGUF MTP Sidecar (`attach_gguf_mtp_sidecar`)**: Supports standard dense NextN sidecars (e.g. `Qwen3.8-27B-FastMTP`), not Qwen4Exp HC or MoE MTP sidecars.
7. **FP8 Block-Scaled Storage (`F8_E4M3` + `weight_scale_inv` / `.scale`)**: Block-scaled FP8 checkpoints (`DeepSeek-V3.2`, `DeepSeek-V4` attention, `MiMo-V2-Flash`, `MiniMax-M2`, `Qwen3-FP8`) load and compute accurately, but currently dequantize blockwise FP8 matrices to FP32 in host memory during loading rather than keeping native block-scaled FP8 weights on device. (By contrast, MXFP4 `*_blocks`/`*_scales` and `I8`+`F8_E8M0` pack directly into native 4-bit `DType::MXFP4` with no float expansion.)
8. **DeepSeek-V4.1 (`deepseek_v41`)**: Official `DeepSeek-V4.1-Flash` adds `engram.*` modules, `ffn.gate.bias_vl`, and multimodal `vision.*`/`aligner.*` weights beyond `deepseek_v4`; not yet implemented.
9. **GGUF MoE placement**. On Qwen4-35B-A3B UD-Q4_K_M with CUDA Graph and NVFP4 KV, changing initial residency from 82 to 81 experts per layer changed step logits even though all 21 top-1 IDs matched in a short prompt. The final prefill row also changed. A repeated 82-expert step run matched bit for bit on that input. See [the placement check](#3-check-cuda-moe-placement).

---

## Local Real-Checkpoint Validation Status

To avoid overstating coverage, the table below records what was actually tested on each local checkpoint:

| Local Checkpoint | Format / Quant | Architecture | Verified Scope |
| :--- | :--- | :--- | :--- |
| `ThinkingCap-Qwen4-35B-A3B-NVFP4` | Safetensors NVFP4 | `qwen4exp` | CUDA with DFlash 2: text generation, a checked 200-object JSON response and prefill up to 262,143 tokens. Long-context accuracy was not evaluated. |
| `Qwen4-35B-A3B-NVFP4` | Safetensors NVFP4 | `qwen4exp` | Real-weight CUDA inference, DFlash 2 + ShadowSAM, OpenCode multi-turn Agent E2E, config/sampling/reasoning recognition. |
| [Swift-Qwen4-35B-A3B](#swift-qwen4) | Safetensors NVFP4 + FP8 | `qwen4exp` | CUDA fused planar `ChannelFp8` prefill/decode, packed-row PLE prefetch dedup, text, image, tool, multi-turn cache, and basic DFlash 2 smoke (`3/3`) checks. |
| `Qwen4-35B-A3B` | GGUF `UD-Q4_K_M` | `qwen4exp` | Real-weight CUDA inference, config/template check, Jinja2 parity vs HF. |
| `gemma-4-E2B` | GGUF `Q4_K_M` | `gemma4` | **Full HTTP server E2E** (thinking + tool calling), real-weight CUDA/Vulkan inference, Jinja2 parity vs HF. |
| `gemma-4-E4B` | GGUF `Q4_K_M` + `mmproj-F16` | `gemma4` | Real-weight inference & config/protocol recognition (not full HTTP Agent E2E). |
| `Qwen3.8-27B-CRACK-IQ2_M` + `FastMTP` | GGUF `IQ2_M` | `qwen35` | Real-weight CUDA inference + FastMTP acceleration, config/protocol recognition, Jinja2 parity vs HF. |
| `Ternary-Bonsai-2.5-27B` | GGUF `PTQ1_0` + MTP | `qwen35` | CUDA with native MTP and config/protocol recognition. Vulkan: prefill and decode without MTP. |
| `Clover-35B-A3B-Preview` | GGUF `IQ3_S/IQ3_XXS` | `clover_moe` | Real-weight CUDA inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3.5-2B` | GGUF `Q4_K_M` / `Q6_K` / `UD-Q4_K_XL` | `qwen35` | Real-weight inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3-0.6B` | GGUF `Q4_K_M` / `Q6_K` | `qwen3` | Real-weight inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3VL-4B` | GGUF `Q4_K_M` + `mmproj-F16` | `qwen3vl` | Real-weight vision+text inference, config/protocol recognition, Jinja2 parity vs HF. |

For Qwen4 on CUDA, both split GGUF and NVFP4 Safetensors can use a [matching DFlash 2 draft](CLI_GUIDE.md#qwen4-35b-a3b-with-dflash-2-on-blackwell). The [four-engine comparison](../README.md#benchmarks) uses DFlash 2 for FusionRT GGUF generation. The separate short-input suite runs without an external draft. For image continuations, validate a text follow-up and a second image separately. Record the visible draft window, proposal counts and any graph fallback for the actual request. A completed HTTP request or a fixed-length reasoning trace alone cannot establish answer correctness.

### Swift-Qwen4

CUDA can load the original `primitive-ai/Swift-Qwen4-35B-A3B-mixed-NVFP4-FP8-PLE-NVFP4` Safetensors directory directly. Its 40 backbone layers use 20 NVFP4 expert banks and 20 FP8 banks. The loader maps the expert matrices and reads the sharded NVFP4 PLE table on demand with packed-row `PrefetchVirtualMemory` deduplication during prefill.

The FP8 path requires E4M3 weights, one finite positive FP32 multiplier per output row (`weight_scale` shaped `[rows, 1]`), and projection input widths divisible by 128. This layout differs from block-scaled `weight_scale_inv` above. The model card describes per-token FP8 activations. FusionRT does not apply dynamic per-token FP8 activation quantization on this path. Logit parity with that recipe remains unverified. Mixed NVFP4/FP8 banks now execute through unified float grouped prefill with fused planar `ChannelFp8` Gate+Up+activation / BF16 down-projection Tensor Core prefill, hardware FP8 CUDA decode with M=2..8 verify dedup, and zero-copy AVX-512/AVX2 CPU cold-expert execution.

For short mixed-device calls (1–8 rows), the read-only expert cache can retain each router rank until the final sum. This requires separate planar gate and up matrices, SiLU, the AVX-512 VNNI CPU chunks and a direct slot map. CPU and CUDA use the same FP32 accumulation order and activation. On the 12 GB RTX 5070 Ti Laptop, a 45-position Swift replay produced bit-identical logits with FP8 promotion enabled and disabled. This check covers changes in expert placement; other CPU backends and long prefill use different kernels.

For short fused text prompts outside the shared prefill window, mixed expert pools with rank storage preserve router order in tiles of up to eight rows. Compatible pools can share a layer traversal across full tiles. The expert map stays fixed during the group, then each pool records its own routing history in tile order. This can reduce time to first token at the cost of delaying expert swaps. Partial tiles keep the original path. The disk cache separates ranked mixed prompts from older builds that summed hot and cold experts separately. Image inputs and large shared-window sweeps retain their existing execution paths.

On an RTX 5070 Ti Laptop with 12 GB VRAM, serving passed a text calculation, a two-color image check, a tool call with an integer argument, a 14-request synthetic agent replay (128 log records, two images, cancellation and retry), and a basic RadixArk DFlash 2 smoke check (`3/3`). These checks establish basic functionality. Full 256K context and long-task quality comparison against original Qwen4 remain unverified for this checkpoint.

---

## Raw text tokenization

At `2a05c89`, `BpeTokenizer::encode(text, false)` matched the reference token IDs on all 1,879 inputs per tokenizer. The set included 1,154 general and repetition cases plus 725 combinations of Unicode text and surrounding characters. The latter covered combining marks, Arabic, Indic scripts, emoji sequences, unusual whitespace and text next to chat markers.

| Tokenizer source | Reference | Token IDs compared |
|---|---|---:|
| Qwen3-0.6B GGUF Q4_K_M | llama.cpp b13467 | 187,966 |
| Gemma-4-E2B GGUF Q4_K_M | llama.cpp b13467 | 205,779 |
| Qwen3.5-2B GGUF Q4_K_M | llama.cpp b13467 | 192,500 |
| Qwen4-35B-A3B-NVFP4 `tokenizer-compat/tokenizer.json` | Hugging Face `tokenizers` 0.23.3 | 192,500 |

Muse Glimmer 1.5 30B NVFP4 uses the o200k split pattern. Its original `tokenizer.json` matched Hugging Face `tokenizers` 0.23.3 on the same 1,879 inputs (158,793 IDs). A single-turn check against Transformers matched the rendered text and all 161 prompt IDs including BOS for each of the four effort levels, the default and three aliases. Compare on the same local date because the template calls `strftime_now`.

To isolate a tokenizer mismatch, compare the same UTF-8 bytes before chat formatting. Keep special-token parsing enabled and disable automatic BOS insertion. For GGUF, pipe the exact bytes without a trailing newline to `llama-tokenize -m MODEL.gguf --stdin --ids --no-bos --no-escape`. For JSON, use `Tokenizer.from_file(path).encode(text, add_special_tokens=False).ids`. Compare the full ID sequence. Equal token counts alone can hide different merges. Check template rendering and automatic special-token insertion separately.

---

## Jinja2 Chat Template Parity vs Official Hugging Face

The [Jinja evaluator](../src/server/jinja_template.cpp) uses the [Transformers chat template](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py) default JSON spacing for tool definitions and arguments. Templates can request compact output with `tojson(separators=(',', ':'))`. HTTP serialization keeps its own formatting.

A multi-turn fixture with a system message, a tool schema, an object argument containing the city name 深圳 and a tool result matched Transformers 5.22.1 byte for byte on seven embedded GGUF templates (Qwen3-0.6B, Qwen3.5-2B, Qwen3VL-4B, Qwen4-35B, Qwen3.8-27B, Gemma-4-E2B and Clover-35B). The same check covered the Qwen4-35B NVFP4 compatibility template. All eight templates matched with the default settings and with `enable_thinking=false`. Both Qwen4 templates also matched at low, high and xhigh effort. The comparison used the same sorted object keys on both sides. FusionRT stores objects in key order, so different input key ordering in Python can still change prompt bytes.

These checks exercise the Jinja interpreter. For Qwen4-35B, automatic template selection uses the native renderer. On the same tool exchange, GGUF UD-Q4_K_M and NVFP4 produced identical native prompt bytes and token IDs at all five settings. The native renderer used compact JSON for the tool schema, which removed 19 tokens compared with the embedded templates in this example. For prompt parity checks, record the renderer and compare the actual token IDs. Use `--chat-template jinja` to select the embedded template explicitly.

With the embedded Qwen4 templates, the Chat request parser and renderer also matched the reference prompt bytes and token IDs at all five settings in both formats. A separate CUDA HTTP check used the same arithmetic question with each format. Both reported 12 reasoning tokens at `xhigh`, 5 with an explicit five-token budget and 0 at `off`. These counts describe one seeded example. The budget is an upper bound.

---

## How to Re-Run Verification

### 1. Automated Tiny + Real-Dim + Real-Layout Differential Suite

Generates deterministic temporary GGUF and Safetensors models from official Hugging Face `transformers` configs (including 6 real-checkpoint wire layouts: MXFP4 `*_blocks`/`*_scales`, DeepSeek-V4 native `F8_E4M3`/`I8`+`F8_E8M0`, MiMo-V2-Flash TP-sharded FP8, Llama-4 `language_model.model.*`, Kimi-Linear flat KDA + separate `q/k/v_conv1d`, and ERNIE-4.5 `mlp.moe_statics`), compares FusionRT (`eval-logits`) against HF FP64/FP32 reference logits, separates quantization error (`q_kl`) from engine error (`kl` against dequantized weights), and cleans up temporary files automatically:

```powershell
python scripts/verify_models.py --scale all --exe build/next/wg/fusionrt.exe --json-out build/verify-models.json
```

The Safetensors cases `qwen2_window`, `qwen3_window` and `qwen2_moe_window` test compact configurations with sliding attention enabled and no explicit layer schedule. Dense Qwen2 and Qwen3 use sliding attention starting at the zero-based layer `max_window_layers`. Qwen2-MoE uses it on even-numbered layers below that boundary. An explicit `layer_types` list takes precedence.

The `gemma3_window`, `olmo3_window` and `gpt_oss_window` cases cover periodic full attention in compact Safetensors configs. Counting from layer one, Gemma 3 uses full attention every `sliding_window_pattern` layers (default 6), OLMo 3 every fourth layer and GPT-OSS every second layer. The remaining layers use sliding attention. Explicit layer schedules take precedence. GPT-OSS runs on CUDA eager and Graph only.

The `smollm3_nope` and `llama4_nope` cases omit the per-layer rotary mask and its interval. Both default to skipping rotary embeddings every fourth layer. With sliding attention enabled, SmolLM3 defaults to windowing only those layers. Llama 4 defaults to chunked attention on rotary layers and full attention elsewhere. The `llama4_mask` case verifies that explicit attention types can override this pattern independently of rotary embeddings.

For [Muse Glimmer 1.5 30B NVFP4](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4), load the original sharded Safetensors directory with `run --backend cuda --chatml --no-mmproj --kv-dtype f16`. The embedded template selects recipient-addressed messages. In text chat, only `user` and `commentary` message bodies are displayed. CUDA `run --chatml` omits the raw ID dump for this template because it includes private messages. The tiny Transformers comparison crosses the sliding window. The real test checked a short text completion and EOS on a 12 GB GPU. It used FusionRT's activation and KV paths. FusionRT currently loads the text model only. Its Safetensors vision loader cannot use the embedded Muse tower, which mixes MXFP8 and NVFP4 projections. Image and video inputs are unsupported. Exact QAT numerics and external drafts remain unverified.

For Muse tool inputs, the initial request, a replay with a tool result and a nested argument fixture matched Transformers in both rendered bytes and token IDs. With the original NVFP4 weights, streaming and non-streaming Chat requests both returned a structured `lookup` call with the city Paris and finished with `tool_calls`. Replaying the returned assistant message and a simulated tool result by call ID yielded the exact requested weather code. The parser accepts a complete ATEM invocation addressed to the declared function. Public messages remain text. This check covered one flat tool with automatic selection. Deferred namespaces and parallel tool workflows remain unverified.

For a local text API smoke test, use `serve --model <directory> --backend cuda --no-mmproj --kv-dtype f16 --max-seq 4096 --spec-ngram 7 --host 127.0.0.1 --port 21493`. On the RTX 5070 Ti Laptop, 31 of 52 layers fit on the GPU and both graph captures fell back to eager execution. With the user message "Please answer with the capital of France only.", temperature 1, top-p 0.95, top-k 64, min-p 0, seed 42 and max_tokens 256, streaming and non-streaming `/v1/chat/completions` both returned only `Paris` and finished with `stop`. On 2026-12-21 the second request reused 160 of 161 prompt tokens. The two completions used 176 and 251 tokens respectively, including 165 and 240 reasoning tokens. This checks visible text and termination only. Both streaming mode and cache reuse differed between requests.

The Safetensors cases `glm4_defaults` and `glm4_moe_defaults` omit both the rotary fraction and RMSNorm epsilon. Following [Glm4Config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm4/configuration_glm4.py) and [Glm4MoeConfig](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm4_moe/configuration_glm4_moe.py), both rotate half of each head. RMSNorm defaults to `1.5625e-7` for dense GLM-4 and `1e-5` for GLM-4 MoE. Explicit values take precedence. GLM-4 MoE Lite uses its own MLA dimensions.

The `qwen3_5_rope`, `qwen3_5_moe_rope` and `qwen3_next_rope` Safetensors cases supply `rope_theta` without a rotation fraction. The loader uses one quarter of each attention head for RoPE, matching the Transformers default. An explicit `partial_rotary_factor` or `rotary_dim` overrides this default.

For the original weights in `tiny` cases, the verifier runs the Transformers model on CPU with FP64 parameters and eager expert dispatch. It requires FP64 output logits before conversion to float32 for comparison. A failed forward or a different output dtype fails the reference check. Individual model operations may still use lower precision internally. The separate reference for dequantized weights uses FP32.

The three Llama YaRN cases in both Safetensors and GGUF check default amplitude, explicit `attention_factor` and the `mscale` / `mscale_all_dim` ratio over 96 tokens with an original context of 64. For uniform full-head RoPE the loader folds both amplitudes into the attention score scale. It rejects non-unit scaling on partial heads or distinct sliding-window RoPE parameters. These checks cover standard GQA with the default correction range rounding. The GGUF cases use scaling metadata without an explicit `rope_freqs.weight` tensor. GGUF `rope.scaling.attn_factor` multiplies the computed gain. Safetensors `attention_factor` replaces it. MLA uses a separate path. CUDA disk prefixes with a RoPE factor tensor and default attention scale will miss once on upgrade to avoid reusing keys computed with old frequency settings.

The suite checks step logits against the reference using cosine similarity and KL divergence. It also checks the final prefill and prefix-reuse rows against the final step row using cosine similarity. A single token has no prefix split, so the report shows `kv=n/a` and writes `kv_cos: null` in JSON. Top-1 agreement is reported separately. A passing case can still differ in top-1 or in individual float32 values.

The verifier rejects non-finite logits, missing required cosine scores, and mismatches between the requested run, JSON metadata and binary dimensions. It checks each reported step argmax against the corresponding binary row. When a case explicitly selects a Graph setting or KV dtype, the CLI must report that setting. The Graph flag records the configured mode and cannot prove that every step replayed a captured graph. Only explicitly requested and confirmed Q8_0 or NVFP4 KV runs use the low-bit KV tolerances.

To check the verifier itself with the same Python dependencies and no GPU, run `python -m unittest discover -s tests -p test_verify_models.py` from the repository root.

The default scale is `tiny`. Use `--scale all` to mix scales. An empty selection or an explicitly requested case with no matching runs exits with code 2. Each named case runs once per selected format and backend configuration. For example, each of the three Qwen window cases runs on CUDA eager, CUDA Graph and Vulkan with Safetensors, adding nine runs.

| Scale | Named cases | Runs |
|---|---:|---:|
| `tiny` | 50 | 192 |
| `realdim` | 5 | 17 |
| `real_layout` | 6 | 12 |
| **All** | **61** | **221** |

After a successful full run, check coverage and list any top-1 disagreements in PowerShell.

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

The optional `--check-gguf-shards` check selects GGUF cases only. Each case runs twice per backend. The first shard contains only metadata and the other two alternate tensors. The test requires bitwise equality of every step logit and matching `eval-logits --mode both` reports, including prefill and KV reuse metrics. The output filenames may differ. A successful pair adds `gguf_shard_parity: true` to the JSON record. The usual reference tolerances still apply independently.

### 2. Inspect Logits on Any Single Model

```powershell
$model = "path/to/model.gguf"  # or a Hugging Face model directory
build/next/wg/fusionrt.exe eval-logits --model $model --token-ids 1,2,3,4 --mode both --backend cuda --graph
```

With `--output`, `step` writes a row for every input token and `prefill` writes only the last row. In `both` mode the binary contains the step rows. The JSON includes the final prefill comparison and, for two or more tokens, the prefix-reuse comparison. Use a separate `--mode prefill` run to save the prefill row. `eval-ppl` in bare mode measures teacher-forced single-token decoding and cannot validate a bulk prefill change.

### 3. Check CUDA MoE Placement

[compare_logits.py](../scripts/compare_logits.py) needs NumPy. It runs the same model twice in sequence, checks the initial placement report and input IDs, then compares finite float32 values bit for bit. Choose two counts that fit the model and device. Start with a same-count control to check repeatability.

```powershell
$shared = @("--model", $model, "--prompt", "What is the capital of Germany?", "--moe-dynamic-cache", "--no-moe-fprof")
python scripts/compare_logits.py --repeat-auto -- @shared
python scripts/compare_logits.py --repeat-auto --mode prefill -- @shared
python scripts/compare_logits.py --experts 82 82 -- @shared
python scripts/compare_logits.py --experts 82 81 -- @shared
python scripts/compare_logits.py --experts 82 81 --mode prefill -- @shared
```

Exit codes are 0 for identical bits, 1 for drift and 2 for an invalid comparison or execution error. The first run is the reference for relative L2. A mismatch between the reported argmax and binary logits invalidates the comparison.

Use `--repeat-auto` to let the engine choose placement on both launches. Both inherit the same environment, including `FUSIONRT_PREFILL_CPU_SHARE`. The script requires the same initial layout and GPU slot count in each layer. It reports these as `layout` and `gpu_experts`. The initial slot totals cannot establish which experts migrated during execution. Keep the same profile, graph settings, context capacity and KV dtype across comparisons.

`first_difference` locates the first bitwise change. `first_top1_difference` gives the first zero-based row with a different winning token and both vocabulary IDs, or `null` if all winners agree. In prefill mode row 0 represents the final prompt position.

Run both modes on the same input. A one-expert change can miss the problem if the prompt rarely routes to that expert. Include a wider placement change that fits the device and check `different_values` even when `top1_hits` equals `rows`. The HF tolerance checks above do not guarantee bitwise equality across placements.

#### Compare two builds at fixed placement

For a change that should preserve logits, keep the executable as the only variable. Run from the repository root with NumPy installed. Set `$reference` and `$candidate` to the two executable paths, `$model` to the first GGUF shard or a Safetensors directory, and `$count` to a resident expert count that leaves some experts on the CPU. Set `$deviceProfile` to the shared profile path, `$context` to the context capacity and `$kv` to the KV dtype.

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

A passing pair establishes parity for that model, prompt and initial placement. Repeat on another weight format and run the placement checks above separately. A skipped expert can leave stale values in the activation buffer even when the final logits match. The CUDA `fusionrt_cpp_suite` also checks this buffer directly for cold and padded routes in the indexed Q8_1 kernels.

#### Check CPU sharing during prefill

Use a long enough prompt to activate the CUDA shared double window. For example, set `$model` to the first shard of a GGUF MoE model and `$ids` to the comma-separated input IDs from an earlier `eval-logits` report.

```powershell
python scripts/compare_logits.py --prefill-cpu-share -- --model $model --token-ids $ids --moe-global-arena --moe-dynamic-cache --no-moe-fprof
```

This runs prefill twice with automatic placement. The reference disables CPU sharing via `FUSIONRT_PREFILL_CPU_SHARE=0`. The candidate clears that variable in the child process to request the default policy. The comparison requires matching initial placement, window sizes and window call counts. Each run must report one plan and one completed shared prefill phase. Only the candidate must plan CPU sharing and actually execute CPU routes. Missing evidence, inconsistent counters or an unused CPU plan produce exit code 2.

`planned_cpu_share` records the initial policy. The `shared_prefill` array contains the reference and candidate execution counters in that order. The same counters appear in the server log under `MoE shared prefill completed`.

| Counter | Scope within the shared phase |
| --- | --- |
| `window_calls` | Retired layer windows. Multiple chunks can visit the same layer more than once. |
| `cpu_calls` | Window calls in which the CPU computed at least one cold route. |
| `cpu_routes` | Token and expert pairs actually processed by the CPU, including repeated uses of an expert. |

The counters exclude decode and work outside the shared window. Equal counts do not establish that the same experts ran on the same devices.

Check `different_values` and `max_abs` across the final vocabulary row. A difference establishes sensitivity to the execution path. Determining which result is more accurate requires an independent reference. Run the comparison tool's CPU-only tests with `python -m unittest discover -s tests -p test_compare_logits.py`.

### 4. Onboarding a New Architecture

Backends (`cuda_loader.cpp`, `vulkan_weights.cpp`, `vulkan_dispatch.cpp`, `model_graph.cpp`) now read explicit per-layer capabilities (`geglu`, `v_norm`, `attention_scale`, `query_heads`, `kv_heads`, `head_dim`, `rope_theta`, `rotary_dims`, `rope_factors`, `sliding_window`, `gated_q_attn`, `mla`, `post_attn_norm`, `post_ffn_norm`) instead of switching on `model_architecture` strings. To onboard a new model built from existing primitives:

1. Map config fields and tensor names in [gguf_model_loader.cpp](../src/models/gguf_model_loader.cpp) or [safetensors_model_loader.cpp](../src/models/safetensors_model_loader.cpp). Both loaders share GDN validation, RoPE factors and checkpoint scale checks in [model_loader.cpp](../src/models/model_loader.cpp). Keep format-specific conventions such as HF architecture names and unit-offset norms in the corresponding loader.
2. Add a tiny/real-dim spec in `scripts/verify_models.py` and run `python scripts/verify_models.py --scale all --cases <case_name>`.
3. Update the table above with the actual verification tier and any remaining gaps.
