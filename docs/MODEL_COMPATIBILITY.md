# FusionRT Model Compatibility Matrix

This document tracks the verified compatibility of model architectures, file formats, execution backends, and high-performance paths in FusionRT. It is updated as verification expands and explicitly separates real-checkpoint tests from synthetic math verification.

## Verification Tiers

| Tier | Meaning | What It Proves | What It Does **Not** Prove |
| :--- | :--- | :--- | :--- |
| **Real-Weight E2E** | Real checkpoint tested on local hardware through inference and/or OpenAI-compatible HTTP serving with thinking & tool-call protocol. | End-to-end usability, real weights, tokenizer/template/protocol behavior. | Behavior on untested model sizes or quantizations. |
| **Real-Weight Inference / Config** | Real checkpoint loaded and tested on local hardware for inference and/or protocol & sampling config recognition. | Real-weight loading, execution, and config/template parsing. | Full multi-turn HTTP Agent E2E unless explicitly noted. |
| **Tiny + Real-Dim Math Verified** | Deterministic weights instantiated from official Hugging Face `transformers` model classes and differentially checked via `scripts/verify_models.py --scale all` against HF reference logits (top-1, cosine similarity, KL divergence, prefill-vs-step, KV reuse). | Exact forward math, loader mapping, CUDA eager, CUDA Graph, Vulkan, quantized KV/weights, and MoE offload parity. | Real-checkpoint quality, real-scale throughput, or long-context stability. |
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
| **Qwen3.5 / Qwen3.8 Dense** (`qwen35`, `qwen3_5`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GDN linear attention + gated-Q full attention, MTP / FastMTP | **Real-Weight Inference + Tiny Math Verified** | Real checkpoints: `Qwen3.5-2B`, `Qwen3.8-27B` (`IQ2_M` + FastMTP), `Ternary-Bonsai-2.5-27B` (`PTQ1_0` + MTP). |
| **Qwen3.5-MoE** (`qwen35moe`, `qwen3_5_moe`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GDN + MoE offload + shared expert + gated-Q | **Tiny Math Verified** | Both GGUF and Safetensors verified against HF `Qwen3_5MoeForCausalLM`. |
| **Qwen3-VL / Qwen3-VL-MoE** (`qwen3vl`, `qwen3vlmoe`) | Yes | Partial | Yes | Yes | Yes | IR, Graph, GGUF `mmproj` vision encoder | **Real-Weight Inference (GGUF)** | GGUF `mmproj` works (`Qwen3VL-4B`); Safetensors `vision.cpp` lacks `deepstack_merger_list` and Qwen2.5-VL ST vision config. |
| **Qwen4-35B-A3B** (`qwen4exp`) | Yes | Yes | Yes | Yes | No | NVFP4 SM120, VMM Elastic Pool, Shared Prefill Window, DFlash 2 + ShadowSAM | **Real-Weight E2E (OpenCode Agent)** | CUDA-only (Vulkan rejects `qwen4exp`); primary benchmark & Agent target (`NVFP4` & `UD-Q4_K_M`). |
| **Clover-MoE** (`clover_moe`) | Yes | No | Yes | Yes | Yes | Block diffusion + AR decode, MoE offload | **Real-Weight Inference (GGUF)** | Real checkpoint: `Clover-35B-A3B-Preview` (`IQ3_S/IQ3_XXS`); `inspect_model_config` fixed. |
| **Mistral / Mistral3** (`mistral`, `mistral3`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, SWA KV, MMQ, Packed Q8_1 | **Tiny Math Verified** | Sliding window attention enabled for all architectures (removed `!gemma4` restriction). |
| **Mixtral** (`mixtral`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, MoE offload | **Tiny Math Verified** | ST loader maps `block_sparse_moe.{gate,experts.*.w1/w3/w2}` into unified MoE layout. |
| **Phi-3 / Phi-4** (`phi3`) | Yes | Yes | Yes | Yes | Partial | IR, Graph, fused `qkv_proj` & `gate_up_proj` | **Tiny Math Verified (Standard / SWA)** | `rope.scaling.type == "longrope"` (`short_factor`/`long_factor` + mscale) is not implemented yet. |
| **Gemma (v1)** (`gemma`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, GeGLU, `embed_scale`, `+1` unit-offset RMSNorm | **Tiny Math Verified** | Fixed GGUF v1 GeGLU & `embed_scale=sqrt(H)` (was silently wrong, now `kl < 1e-8`). |
| **Gemma 2** (`gemma2`) | Partial | Partial | Partial | Partial | Partial | 4-norm, GeGLU, SWA | **Unsupported (Softcap Missing)** | Requires `attn_logit_softcapping` inside attention kernels; not implemented yet. |
| **Gemma 3** (`gemma3`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, 4-norm, QK-norm, dual-RoPE (local SWA + global full), GeGLU | **Tiny + Real-Dim Math Verified** | Verified on real-dim `F16` (`head_dim=128`) across CUDA eager, Graph, and Vulkan. |
| **Gemma 4** (`gemma4`) | Yes | No | Yes | Yes | Yes | IR, Graph, PLE, shared KV, `k_eq_v`, V-norm, dual-head-dim, GGUF `mmproj` | **Real-Weight E2E (GGUF) + Tiny Math Verified** | Real checkpoints: `gemma-4-E2B` (full HTTP thinking+tool E2E), `gemma-4-E4B`. Safetensors Gemma4 loader not implemented yet. |
| **DeepSeek-V2 / V3** (`deepseek2`) | Yes | Yes | Yes | Yes | Yes | MLA latent attention, interleaved RoPE, MoE + shared experts, `e_score_correction_bias`, group top-k | **Tiny Math Verified** | Both GGUF and Safetensors verified (`kl < 1e-12`); `MLA_ATTN_BLOCK` decode-batch correctly guarded. |
| **DeepSeek-V3.2** (`deepseek_v32`) | — | Yes | Yes | Yes | No | MLA + DSA Lightning Indexer (non-interleaved indexer RoPE, LayerNorm K, exact sparse top-k) + MoE | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`index_topk=3 < 8`, `kl=2.76e-13`). |
| **DeepSeek-V4 / V4.1** (`deepseek_v4`) | — | Yes | Yes | No | No | mHC (4-stream Sinkhorn-Knopp + HyperHead), Shared K=V MQA + sinks + conjugate RoPE, Sliding/HCA/CSA compressors & Lightning Indexer, grouped `o_a_proj`, Hash-MoE (`tid2eid`) + `sqrtsoftplus` TopK-MoE + clamped SwiGLU | **Tiny Math Verified** | Safetensors verified on CUDA eager covering all 3 attention types + both MoE types (`kl=2.60e-13`, `pf=1.00000`, `kv=1.00000`). |
| **GLM-4** (`glm4`) | Yes | Yes | Yes | Yes | Yes | IR, Graph, 4-norm, fused `gate_up_proj`, QKV bias, partial interleaved RoPE | **Tiny Math Verified** | Both GGUF and Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **GLM-4.5 / 4.7** (`glm4_moe`) | — | Yes | Yes | Yes | Yes | IR, Graph, QK-norm, partial RoPE, MoE + shared experts + `e_score_correction_bias` + group top-k | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **GLM-5 Lite** (`glm4_moe_lite`) | — | Yes | Yes | Yes | Yes | MLA latent attention, interleaved RoPE, MoE + shared experts + `e_score_correction_bias` | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **GLM-5 / 5.2** (`glm_moe_dsa`) | — | Yes | Yes | Yes | No | MLA + DSA Lightning Indexer (interleaved indexer RoPE + `"shared"` indexer layers) + MoE | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`indexer_types=["full","shared"]`, `index_topk=3 < 8`, `kl=6.04e-11`). |
| **Qwen3-Next** (`qwen3_next`) | — | Yes | Yes | Yes | Yes | GDN linear attention (`in_proj_qkvz`/`in_proj_ba` unpack) + gated-Q attention + MoE + unit-offset norms | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **MiniMax-M2** (`minimax_m2`) | — | Yes | Yes | Yes | Yes | IR, Graph, full-projection QK-norm (`full_qk_norm`), partial RoPE, sigmoid MoE | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **Kimi Linear** (`kimi_linear`) | — | Yes | Yes | Yes | No | KDA (channel-gated Delta linear attention with low-rank forget/output gates) + NoPE MLA + MoE | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`kl=1.02e-11`, `pf=1.00000`, `kv=1.00000`). |
| **GPT-OSS (20B / 120B)** (`gpt_oss`) | — | Yes | Yes | Yes | No | Learnable attention sinks, SWA, `o_bias`, router logit bias, transposed interleaved experts with gate/up/down biases & clamped QuickGELU-GLU (`alpha=1.702, limit=7, up+1`) | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`kl=3.96e-8`). |
| **MiMo-V2-Flash** (`mimo_v2_flash`) | — | Yes | Yes | Yes | No | Learnable sinks on SWA, per-layer KV head doubling, `v_head_dim != head_dim` padding + `attention_value_scale` folding, `partial_rotary_factor=0.334`, sigmoid group MoE | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`kl=8.72e-8`). |
| **Llama 4 (Scout / Maverick)** (`llama4`) | — | Yes | Yes | Yes | No | Interleaved RoPE, NoPE layers + iRoPE query temperature tuning, chunked attention, RoPE-only unweighted QK-norm, input-scaled MoE + shared expert | **Tiny Math Verified** | Safetensors verified on CUDA eager & Graph (`kl=3.44e-8`). |
| **ERNIE-4.5-MoE** (`ernie4_5_moe`) | — | Yes | Yes | Yes | Yes | Interleaved RoPE, MoE + shared experts + `moe_statics.e_score_correction_bias` | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **OLMo 2 / OLMo 3** (`olmo2`, `olmo3`) | — | Yes | Yes | Yes | Yes | Pure Post-Norm blocks (no pre-norm), full-projection QK-norm, OLMo 3 hybrid SWA + dual-theta RoPE | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **Seed-OSS** (`seed_oss`) | — | Yes | Yes | Yes | Yes | IR, Graph, QKV bias, standard GQA + SwiGLU | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |
| **SmolLM3** (`smollm3`) | — | Yes | Yes | Yes | Yes | IR, Graph, hybrid RoPE / NoPE (`no_rope_layers`) | **Tiny Math Verified** | Safetensors verified across CUDA eager, Graph, and Vulkan. |

### Known Execution / Loader Boundaries

1. **`gemma2` attention logit softcapping**: Attention kernels do not yet apply `tanh(score / cap) * cap`; Gemma 2 should be treated as unsupported until added.
2. **`gemma4` Safetensors**: Supported via GGUF only (Safetensors loader does not yet parse Gemma 4 PLE tables, shared KV layers, `attention_k_eq_v`, parallel dense+MoE, or `layer_scalar`).
3. **`phi3` / `phi4` LongRoPE**: Standard and sliding-window Phi-3/4 pass exact math verification; checkpoints requiring LongRoPE (`rope_scaling.type == "longrope"`) are not yet supported.
4. **`qwen4exp` Vulkan**: Supported on CUDA only; Vulkan explicitly rejects `qwen4exp`.
5. **Safetensors Vision (`qwen3vl`)**: GGUF `mmproj` vision works; Safetensors vision loader lacks `deepstack_merger_list` and Qwen2.5-VL ST config parsing.
6. **GGUF MTP Sidecar (`attach_gguf_mtp_sidecar`)**: Supports standard dense NextN sidecars (e.g. `Qwen3.8-27B-FastMTP`), not Qwen4Exp HC or MoE MTP sidecars.

---

## Local Real-Checkpoint Validation Status (`D:\Models`)

To avoid overstating coverage, the table below records what was actually tested on each local checkpoint:

| Local Checkpoint | Format / Quant | Architecture | Verified Scope |
| :--- | :--- | :--- | :--- |
| `Qwen4-35B-A3B-NVFP4` | Safetensors NVFP4 | `qwen4exp` | Real-weight CUDA inference, DFlash 2 + ShadowSAM, OpenCode multi-turn Agent E2E, config/sampling/reasoning recognition. |
| `Qwen4-35B-A3B` | GGUF `UD-Q4_K_M` | `qwen4exp` | Real-weight CUDA inference, config/template check, Jinja2 parity vs HF. |
| `gemma-4-E2B` | GGUF `Q4_K_M` | `gemma4` | **Full HTTP server E2E** (thinking + tool calling), real-weight CUDA/Vulkan inference, Jinja2 parity vs HF. |
| `gemma-4-E4B` | GGUF `Q4_K_M` + `mmproj-F16` | `gemma4` | Real-weight inference & config/protocol recognition (not full HTTP Agent E2E). |
| `Qwen3.8-27B-CRACK-IQ2_M` + `FastMTP` | GGUF `IQ2_M` | `qwen35` | Real-weight CUDA inference + FastMTP acceleration, config/protocol recognition, Jinja2 parity vs HF. |
| `Ternary-Bonsai-2.5-27B` | GGUF `PTQ1_0` + MTP | `qwen35` | Real-weight CUDA inference + native MTP, config/protocol recognition. |
| `Clover-35B-A3B-Preview` | GGUF `IQ3_S/IQ3_XXS` | `clover_moe` | Real-weight CUDA inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3.5-2B` | GGUF `Q4_K_M` / `Q6_K` | `qwen35` | Real-weight inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3-0.6B` | GGUF `Q4_K_M` / `Q6_K` | `qwen3` | Real-weight inference, config/protocol recognition, Jinja2 parity vs HF. |
| `Qwen3VL-4B` | GGUF `Q4_K_M` + `mmproj-F16` | `qwen3vl` | Real-weight vision+text inference, config/protocol recognition, Jinja2 parity vs HF. |

---

## Jinja2 Chat Template Parity vs Official Hugging Face

FusionRT's sandboxed C++20 Jinja2 engine ([jinja_template.cpp](../src/server/jinja_template.cpp)) was cross-checked directly against `transformers.utils.chat_template_utils.render_jinja_template` on multi-turn conversations containing system prompts, tool definitions, assistant reasoning, tool calls, and tool responses using the embedded templates extracted from 7 local checkpoints:

- `gemma-4-E2B` (18.6 KB template with macros): exact byte-for-byte match.
- `Qwen3-0.6B`, `Qwen3.5-2B`, `Qwen3.8-27B`, `Qwen3VL-4B`, `Clover-35B`, `Qwen4-35B`: structurally identical (every special token, role boundary, `<think>`, `<tools>`, `<tool_call>`, `<tool_response>` matches byte-for-byte; only `|tojson` compact vs spaced JSON key ordering differs).

---

## How to Re-Run Verification

### 1. Automated Tiny + Real-Dim Differential Suite (150 Cases across 32 Architectures)

Generates deterministic temporary GGUF and Safetensors models from official Hugging Face `transformers` configs, compares FusionRT (`eval-logits`) against HF FP64/FP32 reference logits, separates quantization error (`q_kl`) from engine error (`kl` against dequantized weights), and cleans up temporary files automatically:

```powershell
python scripts/verify_models.py --scale all --exe build/next/wg/fusionrt.exe
```

Useful subsets:

```powershell
# Only tiny full-architecture checks (32 architectures)
python scripts/verify_models.py --scale tiny --exe build/next/wg/fusionrt.exe

# Only real-dimension few-layer checks (head_dim=128, H=1024, Q8_0/Q4_0/BF16/F16/MoE offload/quant KV)
python scripts/verify_models.py --scale realdim --exe build/next/wg/fusionrt.exe

# Single architecture filter
python scripts/verify_models.py --cases deepseek_v4,deepseek_v32,glm_moe_dsa,kimi_linear --exe build/next/wg/fusionrt.exe
```

### 2. Inspect Logits on Any Single Model

```powershell
build/next/wg/fusionrt.exe eval-logits <model.gguf|hf_dir> --token-ids 1,2,3,4 --mode both --backend cuda --graph
```

### 3. Onboarding a New Architecture

Backends (`cuda_loader.cpp`, `vulkan_weights.cpp`, `vulkan_dispatch.cpp`, `model_graph.cpp`) now read explicit per-layer capabilities (`geglu`, `v_norm`, `attention_scale`, `query_heads`, `kv_heads`, `head_dim`, `rope_theta`, `rotary_dims`, `rope_factors`, `sliding_window`, `gated_q_attn`, `mla`, `post_attn_norm`, `post_ffn_norm`) instead of switching on `model_architecture` strings. To onboard a new model built from existing primitives:

1. Map its config fields and tensor names in `src/models/model_loader.cpp` (reusing `unit_offset_norm_host`, `compute_gqa_rope_factors`, and `normalize_hf_model_arch`).
2. Add a tiny/real-dim spec in `scripts/verify_models.py` and run `--arch <new_arch>`.
3. Update the table above with the actual verification tier and any remaining gaps.
