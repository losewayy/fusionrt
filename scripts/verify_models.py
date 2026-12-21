#!/usr/bin/env python3
"""Lightweight differential math verifier for FusionRT against official Hugging Face Transformers.

Builds deterministic tiny full-architecture models AND real-dimension few-layer models
directly from official `transformers` model classes, exports the exact same weights to
GGUF v3 and/or Safetensors, runs `fusionrt eval-logits` across CUDA (eager / Graph /
unfused / quantized KV / MoE offload) and Vulkan, and compares full float32 logits,
probability distributions (KL divergence, cosine, rel L2, max abs, top-1/top-5),
prefill-vs-step parity, and KV prefix reuse parity.

Temporary model files live in a TemporaryDirectory and are deleted automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

if __package__:
    from .compare_logits import read_logits_binary
else:
    from compare_logits import read_logits_binary

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors

# Ensure official HF Transformers uses its pure-PyTorch reference ops on CPU (no Triton GPU-only hooks)
sys.modules.setdefault("fla", None)  # type: ignore[arg-type]
sys.modules.setdefault("causal_conv1d", None)  # type: ignore[arg-type]
import transformers as tf


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 writer (F32, F16, BF16, Q8_0, Q4_0) + exact dequantizer
# ---------------------------------------------------------------------------

GGUF_TYPE_UINT16 = 2
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(k: str, v: Any) -> bytes:
    out = _gguf_str(k)
    if isinstance(v, np.uint16):
        return out + struct.pack("<IH", GGUF_TYPE_UINT16, v)
    if isinstance(v, np.int32):
        return out + struct.pack("<Ii", GGUF_TYPE_INT32, v)
    if isinstance(v, bool):
        return out + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if v else 0)
    if isinstance(v, int):
        if v < 0:
            return out + struct.pack("<Ii", GGUF_TYPE_INT32, v)
        return out + struct.pack("<II", GGUF_TYPE_UINT32, v)
    if isinstance(v, float):
        return out + struct.pack("<If", GGUF_TYPE_FLOAT32, v)
    if isinstance(v, str):
        return out + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(v)
    if isinstance(v, (list, tuple)):
        if not v:
            return out + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, 0)
        first = v[0]
        if isinstance(first, bool):
            elem_t, body = GGUF_TYPE_BOOL, b"".join(struct.pack("<B", 1 if x else 0) for x in v)
        elif isinstance(first, int):
            if any(x < 0 for x in v):
                elem_t, body = GGUF_TYPE_INT32, b"".join(struct.pack("<i", int(x)) for x in v)
            else:
                elem_t, body = GGUF_TYPE_UINT32, b"".join(struct.pack("<I", int(x)) for x in v)
        elif isinstance(first, float):
            elem_t, body = GGUF_TYPE_FLOAT32, b"".join(struct.pack("<f", float(x)) for x in v)
        elif isinstance(first, str):
            elem_t, body = GGUF_TYPE_STRING, b"".join(_gguf_str(x) for x in v)
        else:
            raise TypeError(f"Unsupported GGUF array element type for {k}: {type(first)}")
        return out + struct.pack("<IIQ", GGUF_TYPE_ARRAY, elem_t, len(v)) + body
    raise TypeError(f"Unsupported GGUF metadata type for {k}: {type(v)}")


def quantize_q8_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize float32 array (last dim % 32 == 0) to GGML Q8_0; return (raw_bytes, dequant_f32)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    shape = f32.shape
    assert shape[-1] % 32 == 0, f"Q8_0 requires cols % 32 == 0, got {shape}"
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype(np.float16)
    d = d_f16.astype(np.float32)
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    # Pack 2-byte fp16 scale + 32 int8 bytes per block
    n_blocks = blocks.shape[0]
    buf = np.empty((n_blocks, 34), dtype=np.uint8)
    buf[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    buf[:, 2:] = qs.view(np.uint8)
    dequant = (qs.astype(np.float32) * d).reshape(shape)
    return buf.tobytes(), dequant


def quantize_q4_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize float32 array (last dim % 32 == 0) to GGML Q4_0; return (raw_bytes, dequant_f32)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    shape = f32.shape
    assert shape[-1] % 32 == 0, f"Q4_0 requires cols % 32 == 0, got {shape}"
    blocks = f32.reshape(-1, 32)
    # GGML Q4_0 chooses signed max abs element so scale = max_elem / -8
    idx = np.argmax(np.abs(blocks), axis=1)
    max_signed = blocks[np.arange(blocks.shape[0]), idx][:, None]
    d_f16 = (max_signed / -8.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(blocks * inv_d + 8.5), 0, 15).astype(np.uint8)
    lo = q[:, :16]
    hi = q[:, 16:]
    packed = lo | (hi << 4)
    n_blocks = blocks.shape[0]
    buf = np.empty((n_blocks, 18), dtype=np.uint8)
    buf[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    buf[:, 2:] = packed
    dequant_q = np.concatenate([lo.astype(np.float32) - 8.0, hi.astype(np.float32) - 8.0], axis=1)
    dequant = (dequant_q * d).reshape(shape)
    return buf.tobytes(), dequant


def encode_gguf_tensor(arr: np.ndarray, dtype: str) -> tuple[int, bytes, np.ndarray]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if dtype == "F32":
        return GGML_TYPE_F32, f32.tobytes(), f32
    if dtype == "F16":
        f16 = f32.astype(np.float16)
        return GGML_TYPE_F16, f16.tobytes(), f16.astype(np.float32)
    if dtype == "BF16":
        t = torch.from_numpy(f32).to(torch.bfloat16)
        return GGML_TYPE_BF16, t.view(torch.uint16).numpy().tobytes(), t.to(torch.float32).numpy()
    if dtype == "Q8_0":
        raw, dq = quantize_q8_0(f32)
        return GGML_TYPE_Q8_0, raw, dq
    if dtype == "Q4_0":
        raw, dq = quantize_q4_0(f32)
        return GGML_TYPE_Q4_0, raw, dq
    raise ValueError(f"Unsupported GGUF dtype: {dtype}")


def write_gguf_v3(
    path: Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, np.ndarray, str]],
) -> dict[str, np.ndarray]:
    """Write GGUF v3 file; returns dict of dequantized float32 tensors for reference comparison."""
    align = 32
    kv_bytes = b"".join(_gguf_kv(k, v) for k, v in metadata.items())
    encoded: list[tuple[str, tuple[int, ...], int, bytes]] = []
    dequant_map: dict[str, np.ndarray] = {}
    for name, arr, dt in tensors:
        ggml_t, payload, dq = encode_gguf_tensor(arr, dt)
        encoded.append((name, tuple(arr.shape), ggml_t, payload))
        dequant_map[name] = dq

    offset = 0
    tinfo = bytearray()
    for name, shape, ggml_t, payload in encoded:
        # GGUF stores dims reversed (ne0 = innermost)
        dims = list(reversed(shape))
        tinfo += _gguf_str(name)
        tinfo += struct.pack("<I", len(dims))
        for d in dims:
            tinfo += struct.pack("<Q", int(d))
        tinfo += struct.pack("<IQ", ggml_t, offset)
        offset += len(payload)
        pad = (align - (offset % align)) % align
        offset += pad

    header = struct.pack("<4sIQQ", b"GGUF", 3, len(encoded), len(metadata)) + kv_bytes + bytes(tinfo)
    header_pad = (align - (len(header) % align)) % align
    with open(path, "wb") as f:
        f.write(header)
        if header_pad:
            f.write(b"\x00" * header_pad)
        pos = 0
        for _, _, _, payload in encoded:
            f.write(payload)
            pos += len(payload)
            pad = (align - (pos % align)) % align
            if pad:
                f.write(b"\x00" * pad)
                pos += pad
    return dequant_map


def write_split_gguf(path: Path, metadata: dict, tensors: list) -> Path:
    # A metadata-only first file forces all tensor reads onto secondary mappings.
    # Interleave projections so a single layer can span multiple files.
    parts = ([], tensors[::2], tensors[1::2])
    files = [path.with_name(f"{path.stem}-{n + 1:05d}-of-{len(parts):05d}.gguf") for n in range(len(parts))]
    for index, (file, weights) in enumerate(zip(files, parts)):
        fields = dict(metadata) if index == 0 else {}
        fields.update({"split.no": np.uint16(index), "split.count": np.uint16(len(parts)),
                       "split.tensors.count": np.int32(len(tensors))})
        write_gguf_v3(file, fields, weights)
    return files[0]


def check_shard_parity(meta: dict, logits: np.ndarray, split_meta: dict, split_logits: np.ndarray) -> None:
    if logits.shape != split_logits.shape or not np.array_equal(logits.view("<u4"), split_logits.view("<u4")):
        raise ValueError("Split GGUF step logits differ from the single file")
    for key in sorted((meta.keys() | split_meta.keys()) - {"output"}):
        if key not in meta or key not in split_meta or meta[key] != split_meta[key]:
            raise ValueError(f"Split GGUF eval-logits mismatch in {key}")


def permute_rope_interleaved(w: np.ndarray, n_heads: int, head_dim: int, rope_dim: int | None = None) -> np.ndarray:
    """Convert HF half-split RoPE rows [n_heads * head_dim, ...] -> llama.cpp interleaved RoPE rows."""
    rdim = head_dim if rope_dim is None else rope_dim
    tail_shape = w.shape[1:]
    v = w.reshape(n_heads, head_dim, *tail_shape)
    if rdim == head_dim:
        rot = v.reshape(n_heads, 2, head_dim // 2, *tail_shape).transpose(0, 2, 1, *range(3, 3 + len(tail_shape)))
        return rot.reshape(n_heads * head_dim, *tail_shape).copy()
    # Partial RoPE: permute only first rdim channels
    rot = v[:, :rdim].reshape(n_heads, 2, rdim // 2, *tail_shape).transpose(0, 2, 1, *range(3, 3 + len(tail_shape)))
    rot = rot.reshape(n_heads, rdim, *tail_shape)
    out = np.concatenate([rot, v[:, rdim:]], axis=1)
    return out.reshape(n_heads * head_dim, *tail_shape).copy()


def hf_to_gguf_standard(
    model: torch.nn.Module,
    arch: str,
    meta: dict[str, Any],
    weight_dtype: str = "F32",
    rope_interleaved: bool = False,
    unit_offset_norms: bool = False,
    q_heads: int = 0,
    kv_heads: int = 0,
    head_dim: int = 0,
    rope_dim: int | None = None,
    tie_embeddings: bool = False,
) -> tuple[list[tuple[str, np.ndarray, str]], dict[str, np.ndarray]]:
    """Map standard HF CausalLM state_dict -> GGUF tensors (supports dense, GQA, QK-norm, QKV bias,
    4-norm Gemma/GLM, fused Phi3 QKV/GateUp, Mixtral/Qwen2/Qwen3 MoE, GDN, DeepSeek2 MLA)."""
    sd = {k: v.detach().cpu().to(torch.float32).numpy() for k, v in model.state_dict().items()}
    tensors: list[tuple[str, np.ndarray, str]] = []
    # Also build a mapping from GGUF name back to HF state_dict key(s) for dequantized-weight verification
    hf_dequant_override: dict[str, Any] = {}

    def mat_dt(arr: np.ndarray, force_f32: bool = False) -> str:
        if force_f32 or arr.ndim < 2 or weight_dtype == "F32":
            return "F32"
        if weight_dtype in ("Q8_0", "Q4_0") and (arr.shape[-1] % 32 != 0):
            return "F16"
        return weight_dtype

    def norm_arr(key: str) -> np.ndarray:
        a = sd[key].copy()
        if unit_offset_norms:
            a = a + 1.0
        return a

    def add(gguf_name: str, arr: np.ndarray, dt: str):
        tensors.append((gguf_name, np.ascontiguousarray(arr, dtype=np.float32), dt))

    # Embeddings & head
    emb = sd["model.embed_tokens.weight"]
    add("token_embd.weight", emb, mat_dt(emb, force_f32=(weight_dtype in ("Q8_0", "Q4_0") and emb.shape[-1] % 32 != 0)))
    add("output_norm.weight", norm_arr("model.norm.weight"), "F32")
    if not tie_embeddings and "lm_head.weight" in sd:
        add("output.weight", sd["lm_head.weight"], mat_dt(sd["lm_head.weight"]))

    # Discover layer count
    n_layers = int(meta[f"{arch}.block_count"])
    for i in range(n_layers):
        hp = f"model.layers.{i}."
        gp = f"blk.{i}."

        # Pre-attention norm
        add(gp + "attn_norm.weight", norm_arr(hp + "input_layernorm.weight"), "F32")

        # Attention or Linear Attention (GDN)
        if hp + "linear_attn.conv1d.weight" in sd:
            # Qwen3.5 GDN layer
            qkv = sd[hp + "linear_attn.in_proj_qkv.weight"]
            z = sd[hp + "linear_attn.in_proj_z.weight"]
            a = sd[hp + "linear_attn.in_proj_a.weight"]
            b = sd[hp + "linear_attn.in_proj_b.weight"]
            # Qwen3.5 GGUF tiles value heads [r * nk + kh] vs HF grouped [kh * ratio + r]
            cfg = model.config
            nk = getattr(cfg, "linear_num_key_heads", kv_heads)
            nv = getattr(cfg, "linear_num_value_heads", q_heads)
            dk = getattr(cfg, "linear_key_head_dim", head_dim)
            dv = getattr(cfg, "linear_value_head_dim", head_dim)
            ratio = nv // nk
            perm = [r * nk + kh for r in range(ratio) for kh in range(nk)]
            inv_perm_v = [kh * ratio + r for r in range(ratio) for kh in range(nk)]
            # Wait: GGUF index g = r*nk + kh should hold HF head (kh*ratio + r)!
            # So gguf_v[g] = hf_v[inv_perm_v[g]]
            k_part = 2 * nk * dk
            qkv_k = qkv[:k_part]
            qkv_v = qkv[k_part:].reshape(nv, dv, -1)[inv_perm_v].reshape(nv * dv, -1)
            z_t = z.reshape(nv, dv, -1)[inv_perm_v].reshape(nv * dv, -1)
            a_t = a[inv_perm_v]
            b_t = b[inv_perm_v]
            conv_w = sd[hp + "linear_attn.conv1d.weight"]
            if conv_w.ndim == 3:
                conv_w = conv_w[:, 0, :]
            conv_k = conv_w[:k_part]
            conv_v = conv_w[k_part:].reshape(nv, dv, -1)[inv_perm_v].reshape(nv * dv, -1)
            conv_t = np.concatenate([conv_k, conv_v], axis=0)
            a_log = sd[hp + "linear_attn.A_log"][inv_perm_v]
            # llama.cpp GGUF stores ssm_a = -exp(A_log) (always negative)
            ssm_a = -np.exp(a_log)
            dt_bias = sd[hp + "linear_attn.dt_bias"][inv_perm_v]
            gdn_norm = sd[hp + "linear_attn.norm.weight"]
            out_w = sd[hp + "linear_attn.out_proj.weight"]
            out_w_t = out_w.reshape(out_w.shape[0], nv, dv)[:, inv_perm_v, :].reshape(out_w.shape[0], nv * dv)

            add(gp + "attn_qkv.weight", np.concatenate([qkv_k, qkv_v], axis=0), mat_dt(qkv))
            add(gp + "attn_gate.weight", z_t, mat_dt(z_t))
            add(gp + "ssm_alpha.weight", a_t, "F32")
            add(gp + "ssm_beta.weight", b_t, "F32")
            add(gp + "ssm_conv1d.weight", conv_t, "F32")
            add(gp + "ssm_a", ssm_a, "F32")
            add(gp + "ssm_dt.bias", dt_bias, "F32")
            add(gp + "ssm_norm.weight", gdn_norm, "F32")
            add(gp + "ssm_out.weight", out_w_t, mat_dt(out_w_t))
        elif hp + "self_attn.kv_a_proj_with_mqa.weight" in sd:
            # DeepSeek2 MLA
            cfg = model.config
            nq_l = cfg.num_attention_heads
            nope = cfg.qk_nope_head_dim
            rdim = cfg.qk_rope_head_dim
            dv = cfg.v_head_dim
            q_rank = getattr(cfg, "q_lora_rank", None) or 0
            if q_rank > 0:
                add(gp + "attn_q_a.weight", sd[hp + "self_attn.q_a_proj.weight"], mat_dt(sd[hp + "self_attn.q_a_proj.weight"]))
                add(gp + "attn_q_a_norm.weight", sd[hp + "self_attn.q_a_layernorm.weight"], "F32")
                qb = sd[hp + "self_attn.q_b_proj.weight"]
                add(gp + "attn_q_b.weight", qb, mat_dt(qb))
            else:
                q = sd[hp + "self_attn.q_proj.weight"]
                add(gp + "attn_q.weight", q, mat_dt(q))
            kv_a = sd[hp + "self_attn.kv_a_proj_with_mqa.weight"]
            add(gp + "attn_kv_a_mqa.weight", kv_a, mat_dt(kv_a))
            add(gp + "attn_kv_a_norm.weight", sd[hp + "self_attn.kv_a_layernorm.weight"], "F32")
            add(gp + "attn_kv_b.weight", sd[hp + "self_attn.kv_b_proj.weight"], mat_dt(sd[hp + "self_attn.kv_b_proj.weight"]))
            add(gp + "attn_output.weight", sd[hp + "self_attn.o_proj.weight"], mat_dt(sd[hp + "self_attn.o_proj.weight"]))
        elif hp + "self_attn.qkv_proj.weight" in sd:
            # Phi-3 fused QKV
            add(gp + "attn_qkv.weight", sd[hp + "self_attn.qkv_proj.weight"], mat_dt(sd[hp + "self_attn.qkv_proj.weight"]))
            add(gp + "attn_output.weight", sd[hp + "self_attn.o_proj.weight"], mat_dt(sd[hp + "self_attn.o_proj.weight"]))
        else:
            # Standard GQA (or Gemma4 shared KV / Qwen3.5 gated Q)
            q = sd[hp + "self_attn.q_proj.weight"]
            l_hd = head_dim
            if hp + "self_attn.q_norm.weight" in sd:
                l_hd = sd[hp + "self_attn.q_norm.weight"].shape[0]
            l_nq = q_heads
            l_nkv = kv_heads
            if hp + "self_attn.k_proj.weight" in sd:
                l_nkv = sd[hp + "self_attn.k_proj.weight"].shape[0] // l_hd
            if rope_interleaved:
                q = permute_rope_interleaved(q, l_nq, l_hd, rope_dim)
            add(gp + "attn_q.weight", q, mat_dt(q))
            if hp + "self_attn.k_proj.weight" in sd:
                k = sd[hp + "self_attn.k_proj.weight"]
                if rope_interleaved:
                    k = permute_rope_interleaved(k, l_nkv, l_hd, rope_dim)
                add(gp + "attn_k.weight", k, mat_dt(k))
            if hp + "self_attn.v_proj.weight" in sd:
                v = sd[hp + "self_attn.v_proj.weight"]
                add(gp + "attn_v.weight", v, mat_dt(v))
            if hp + "self_attn.q_proj.bias" in sd:
                qb = sd[hp + "self_attn.q_proj.bias"]
                if rope_interleaved:
                    qb = permute_rope_interleaved(qb, l_nq, l_hd, rope_dim)
                add(gp + "attn_q.bias", qb, "F32")
            if hp + "self_attn.k_proj.bias" in sd:
                kb = sd[hp + "self_attn.k_proj.bias"]
                if rope_interleaved:
                    kb = permute_rope_interleaved(kb, l_nkv, l_hd, rope_dim)
                add(gp + "attn_k.bias", kb, "F32")
            if hp + "self_attn.v_proj.bias" in sd:
                add(gp + "attn_v.bias", sd[hp + "self_attn.v_proj.bias"], "F32")
            if hp + "self_attn.q_norm.weight" in sd:
                add(gp + "attn_q_norm.weight", norm_arr(hp + "self_attn.q_norm.weight"), "F32")
            if hp + "self_attn.k_norm.weight" in sd:
                add(gp + "attn_k_norm.weight", norm_arr(hp + "self_attn.k_norm.weight"), "F32")
            add(gp + "attn_output.weight", sd[hp + "self_attn.o_proj.weight"], mat_dt(sd[hp + "self_attn.o_proj.weight"]))

        # Post-attention / pre-FFN / post-FFN norms
        if hp + "pre_feedforward_layernorm.weight" in sd:
            # Gemma 2/3/4 4-norm layout
            add(gp + "post_attention_norm.weight", norm_arr(hp + "post_attention_layernorm.weight"), "F32")
            add(gp + "ffn_norm.weight", norm_arr(hp + "pre_feedforward_layernorm.weight"), "F32")
            add(gp + "post_ffw_norm.weight", norm_arr(hp + "post_feedforward_layernorm.weight"), "F32")
        elif hp + "post_self_attn_layernorm.weight" in sd:
            # GLM-4 4-norm layout
            add(gp + "post_attention_norm.weight", norm_arr(hp + "post_self_attn_layernorm.weight"), "F32")
            add(gp + "ffn_norm.weight", norm_arr(hp + "post_attention_layernorm.weight"), "F32")
            add(gp + "post_ffw_norm.weight", norm_arr(hp + "post_mlp_layernorm.weight"), "F32")
        else:
            add(gp + "ffn_norm.weight", norm_arr(hp + "post_attention_layernorm.weight"), "F32")

        if hp + "layer_scalar" in sd:
            add(gp + "layer_output_scale.weight", sd[hp + "layer_scalar"].reshape(1), "F32")

        # FFN or MoE
        if hp + "mlp.gate.weight" in sd or hp + "block_sparse_moe.gate.weight" in sd or hp + "mlp.router.proj.weight" in sd:
            if hp + "block_sparse_moe.gate.weight" in sd:
                # Mixtral
                router = sd[hp + "block_sparse_moe.gate.weight"]
                add(gp + "ffn_gate_inp.weight", router, "F32")
                E = router.shape[0]
                if hp + "block_sparse_moe.experts.gate_up_proj" in sd:
                    gu = sd[hp + "block_sparse_moe.experts.gate_up_proj"]
                    dn = sd[hp + "block_sparse_moe.experts.down_proj"]
                    add(gp + "ffn_gate_up_exps.weight", gu, mat_dt(gu))
                    add(gp + "ffn_down_exps.weight", dn, mat_dt(dn))
                else:
                    gs = np.stack([sd[f"{hp}block_sparse_moe.experts.{e}.w1.weight"] for e in range(E)], axis=0)
                    us = np.stack([sd[f"{hp}block_sparse_moe.experts.{e}.w3.weight"] for e in range(E)], axis=0)
                    ds = np.stack([sd[f"{hp}block_sparse_moe.experts.{e}.w2.weight"] for e in range(E)], axis=0)
                    add(gp + "ffn_gate_exps.weight", gs, mat_dt(gs))
                    add(gp + "ffn_up_exps.weight", us, mat_dt(us))
                    add(gp + "ffn_down_exps.weight", ds, mat_dt(ds))
            else:
                router = sd[hp + "mlp.gate.weight"]
                add(gp + "ffn_gate_inp.weight", router, "F32")
                E = router.shape[0]
                if hp + "mlp.experts.gate_up_proj" in sd:
                    gu = sd[hp + "mlp.experts.gate_up_proj"]
                    dn = sd[hp + "mlp.experts.down_proj"]
                    add(gp + "ffn_gate_up_exps.weight", gu, mat_dt(gu))
                    add(gp + "ffn_down_exps.weight", dn, mat_dt(dn))
                else:
                    gs = np.stack([sd[f"{hp}mlp.experts.{e}.gate_proj.weight"] for e in range(E)], axis=0)
                    us = np.stack([sd[f"{hp}mlp.experts.{e}.up_proj.weight"] for e in range(E)], axis=0)
                    ds = np.stack([sd[f"{hp}mlp.experts.{e}.down_proj.weight"] for e in range(E)], axis=0)
                    add(gp + "ffn_gate_exps.weight", gs, mat_dt(gs))
                    add(gp + "ffn_up_exps.weight", us, mat_dt(us))
                    add(gp + "ffn_down_exps.weight", ds, mat_dt(ds))
                if hp + "mlp.shared_expert.gate_proj.weight" in sd:
                    add(gp + "ffn_gate_shexp.weight", sd[hp + "mlp.shared_expert.gate_proj.weight"], mat_dt(sd[hp + "mlp.shared_expert.gate_proj.weight"]))
                    add(gp + "ffn_up_shexp.weight", sd[hp + "mlp.shared_expert.up_proj.weight"], mat_dt(sd[hp + "mlp.shared_expert.up_proj.weight"]))
                    add(gp + "ffn_down_shexp.weight", sd[hp + "mlp.shared_expert.down_proj.weight"], mat_dt(sd[hp + "mlp.shared_expert.down_proj.weight"]))
                elif hp + "mlp.shared_experts.gate_proj.weight" in sd:
                    add(gp + "ffn_gate_shexp.weight", sd[hp + "mlp.shared_experts.gate_proj.weight"], mat_dt(sd[hp + "mlp.shared_experts.gate_proj.weight"]))
                    add(gp + "ffn_up_shexp.weight", sd[hp + "mlp.shared_experts.up_proj.weight"], mat_dt(sd[hp + "mlp.shared_experts.up_proj.weight"]))
                    add(gp + "ffn_down_shexp.weight", sd[hp + "mlp.shared_experts.down_proj.weight"], mat_dt(sd[hp + "mlp.shared_experts.down_proj.weight"]))
                if hp + "mlp.shared_expert_gate.weight" in sd:
                    add(gp + "ffn_gate_inp_shexp.weight", sd[hp + "mlp.shared_expert_gate.weight"].reshape(-1), "F32")
        elif hp + "mlp.gate_up_proj.weight" in sd:
            # Phi-3 fused gate_up_proj -> stored as ffn_up.weight [2*inter, H] in llama.cpp Phi3 GGUF
            add(gp + "ffn_up.weight", sd[hp + "mlp.gate_up_proj.weight"], mat_dt(sd[hp + "mlp.gate_up_proj.weight"]))
            add(gp + "ffn_down.weight", sd[hp + "mlp.down_proj.weight"], mat_dt(sd[hp + "mlp.down_proj.weight"]))
        else:
            add(gp + "ffn_gate.weight", sd[hp + "mlp.gate_proj.weight"], mat_dt(sd[hp + "mlp.gate_proj.weight"]))
            add(gp + "ffn_up.weight", sd[hp + "mlp.up_proj.weight"], mat_dt(sd[hp + "mlp.up_proj.weight"]))
            add(gp + "ffn_down.weight", sd[hp + "mlp.down_proj.weight"], mat_dt(sd[hp + "mlp.down_proj.weight"]))

    return tensors, hf_dequant_override


# ---------------------------------------------------------------------------
# Deterministic weight initialization & Hugging Face reference runner
# ---------------------------------------------------------------------------

def init_deterministic_weights(model: torch.nn.Module, seed: int = 1234, unit_offset_norms: bool = False) -> None:
    """Give every parameter well-conditioned, non-trivial deterministic values."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            lname = name.lower()
            if "norm" in lname and p.ndim == 1:
                if unit_offset_norms:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.1)
                else:
                    p.copy_(1.0 + torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.1)
            elif "a_log" in lname:
                p.copy_(torch.empty(p.shape, dtype=torch.float32).uniform_(-2.0, -0.3, generator=gen))
            elif "dt_bias" in lname:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.2)
            elif "layer_scalar" in lname:
                p.fill_(0.85)
            elif "bias" in lname:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.05)
            elif p.ndim >= 2:
                fan_in = max(1, p.shape[-1])
                std = min(0.12, 0.8 / math.sqrt(fan_in))
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * std)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.05)


def _patch_triton_cpu_fallbacks(model: torch.nn.Module) -> None:
    """Replace Triton-only fla.modules.FusedRMSNormGated with identical pure-PyTorch norm so CPU FP64 works."""
    import torch.nn.functional as F

    class _PureRmsNormGated(torch.nn.Module):
        def __init__(self, orig: torch.nn.Module):
            super().__init__()
            self.weight = orig.weight
            self.eps = float(getattr(orig, "eps", 1e-6))

        def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            dt = x.dtype
            xf = x.to(torch.float64 if dt == torch.float64 else torch.float32)
            gf = gate.to(xf.dtype)
            wf = self.weight.to(xf.dtype)
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * wf
            return (y * F.silu(gf)).to(dt)

    for mod in model.modules():
        if hasattr(mod, "norm") and mod.norm.__class__.__name__ == "FusedRMSNormGated":
            mod.norm = _PureRmsNormGated(mod.norm)


def run_hf_reference(model: torch.nn.Module, token_ids: list[int], use_fp64: bool = False) -> np.ndarray:
    """Run official HF Transformers forward pass on CPU -> [T, vocab] float32 logits."""
    model.eval()
    _patch_triton_cpu_fallbacks(model)
    inp = torch.tensor([token_ids], dtype=torch.long)
    if use_fp64:
        # HF grouped_mm does not accept double inputs. Keep the original model
        # settings for the subsequent weight export and quantized reference.
        config = model.config
        experts = config._experts_implementation
        dtype = model.dtype
        try:
            config._experts_implementation = "eager"
            model.to(dtype=torch.float64)
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=False)
            if out.logits.dtype != torch.float64:
                raise ValueError(f"Expected FP64 reference logits, got {out.logits.dtype}")
        finally:
            config._experts_implementation = experts
            model.to(dtype=dtype)
    else:
        with torch.no_grad():
            out = model(input_ids=inp, use_cache=False)
    return out.logits[0].to(torch.float32).cpu().numpy()


def apply_quant_roundtrip_to_model(model: torch.nn.Module, weight_dtype: str) -> torch.nn.Module:
    """Clone model and replace 2D/3D linear weights with exact quantized-then-dequantized values
    so PyTorch isolates pure engine math error from quantization error."""
    import copy
    qmodel = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in qmodel.named_parameters():
            if not p.is_floating_point() or p.ndim < 2:
                continue
            if "norm" in name.lower() or "gate.weight" in name or "conv1d" in name or "a_log" in name:
                continue
            if "embed_tokens" in name and weight_dtype in ("Q8_0", "Q4_0") and p.shape[-1] % 32 != 0:
                continue
            arr = p.detach().cpu().to(torch.float32).numpy()
            dt = weight_dtype
            if dt in ("Q8_0", "Q4_0") and arr.shape[-1] % 32 != 0:
                dt = "F16"
            _, _, dq = encode_gguf_tensor(arr, dt)
            p.copy_(torch.from_numpy(dq))
    return qmodel


# ---------------------------------------------------------------------------
# FusionRT runner & numeric comparison metrics
# ---------------------------------------------------------------------------

def run_fusionrt_eval_logits(
    exe: Path,
    model_path: Path,
    token_ids: list[int],
    backend: str = "cuda",
    extra_args: list[str] | None = None,
    vk_icd: str | None = None,
) -> tuple[dict[str, Any] | None, np.ndarray | None, str]:
    with tempfile.NamedTemporaryFile(suffix=".frlg", delete=False) as tf_out:
        out_bin = Path(tf_out.name)
    try:
        cmd = [
            str(exe), "eval-logits",
            "--model", str(model_path),
            "--backend", backend,
            "--token-ids", ",".join(str(x) for x in token_ids),
            "--mode", "both",
            "--no-profile",
            "--output", str(out_bin),
        ]
        if extra_args:
            cmd.extend(extra_args)
        env = os.environ.copy()
        if vk_icd and backend == "vulkan":
            env["VK_ICD_FILENAMES"] = vk_icd
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        if proc.returncode != 0:
            err = (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}").splitlines()
            short_err = " | ".join(err[-3:])
            return None, None, short_err
        # Parse last JSON line on stdout
        json_line = ""
        for line in reversed(proc.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                json_line = s
                break
        if not json_line:
            return None, None, f"No JSON on stdout: {proc.stdout[:200]}"
        meta = json.loads(json_line)
        logits = read_logits_binary(out_bin)
        validate_eval_result(meta, logits, token_ids, backend, extra_args)
        return meta, logits, ""
    except ValueError as exc:
        return None, None, str(exc)
    finally:
        out_bin.unlink(missing_ok=True)


def validate_eval_result(meta: dict[str, Any], logits: np.ndarray, tokens: list[int], backend: str,
                         extra_args: list[str] | None = None) -> None:
    expected = {"mode": "both", "backend": backend, "tokens": tokens,
                "step_rows": len(tokens), "vocab_size": logits.shape[1]}
    args = extra_args or []
    if "--graph" in args or "--no-graph" in args:
        expected["graph"] = "--graph" in args
    if "--kv-dtype" in args:
        expected["kv_dtype"] = args[args.index("--kv-dtype") + 1].upper()
    for key, value in expected.items():
        if type(meta.get(key)) is not type(value) or meta[key] != value:
            raise ValueError(f"Unexpected eval-logits {key}: {meta.get(key)!r}, expected {value!r}")
    if logits.shape[0] != len(tokens):
        raise ValueError(f"Expected {len(tokens)} step rows, got {logits.shape[0]}")
    if meta.get("step_argmax") != logits.argmax(axis=1).tolist():
        raise ValueError("Unexpected eval-logits step_argmax for the binary step rows")
    # The CLI only tests a prefix split when there are at least two tokens.
    for key in ("prefill_vs_step_cos", "kv_reuse_cos"):
        if key == "kv_reuse_cos" and len(tokens) == 1:
            continue
        value = meta.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid eval-logits {key}: {value!r}")


def compare_logits(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    if ref.shape != got.shape or ref.ndim != 2 or not ref.size:
        raise ValueError(f"Invalid logits shapes: ref={ref.shape} vs got={got.shape}")
    for label, matrix in (("reference", ref), ("candidate", got)):
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite {label} logits")
    T, V = ref.shape
    diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    max_abs = float(np.max(diff))
    rel_l2 = float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-12))

    min_cos = 1.0
    max_kl = 0.0
    top1_hits = 0
    top5_hits = 0
    for t in range(T):
        a = ref[t].astype(np.float64)
        b = got[t].astype(np.float64)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos = float(np.dot(a, b) / max(na * nb, 1e-12))
        min_cos = min(min_cos, cos)
        # KL(p_ref || p_got)
        a_s = a - np.max(a)
        b_s = b - np.max(b)
        log_pa = a_s - np.log(np.sum(np.exp(a_s)))
        log_pb = b_s - np.log(np.sum(np.exp(b_s)))
        pa = np.exp(log_pa)
        kl = float(np.sum(pa * (log_pa - log_pb)))
        max_kl = max(max_kl, max(0.0, kl))
        if int(np.argmax(a)) == int(np.argmax(b)):
            top1_hits += 1
        k = min(5, V)
        ref_top1 = int(np.argmax(a))
        got_topk = set(np.argsort(b)[-k:].tolist())
        if ref_top1 in got_topk:
            top5_hits += 1
    return {
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "min_cos": min_cos,
        "max_kl": max_kl,
        "top1": f"{top1_hits}/{T}",
        "top1_ok": top1_hits == T,
        "top5": f"{top5_hits}/{T}",
    }


# ---------------------------------------------------------------------------
# Model case definitions (Tiny full-arch + Real-dim few-layer)
# ---------------------------------------------------------------------------

@dataclass
class CaseSpec:
    name: str
    scale: str  # "tiny", "realdim" or "real_layout"
    formats: list[str]  # ["gguf", "st"]
    weight_dtype: str = "F32"
    builder: Callable[[], dict[str, Any]] = None  # type: ignore
    backends: list[tuple[str, str, list[str]]] = field(default_factory=list)
    # Tolerances against exact (or dequantized) reference
    max_kl_tol: float = 1e-3
    min_cos_tol: float = 0.999


def _save_st_case(out_dir: Path, model: torch.nn.Module, extra_cfg: dict[str, Any] | None = None,
                  st_dtype: torch.dtype = torch.float32, *, omit_cfg: tuple[str, ...] = ()) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = model.config.to_dict()
    for key in omit_cfg:
        cfg.pop(key, None)
    if extra_cfg:
        cfg.update(extra_cfg)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    sd = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            # Keep 1D norms/biases in F32 if desired or match st_dtype
            sd[k] = v.detach().cpu().to(st_dtype).contiguous()
        else:
            sd[k] = v.detach().cpu().contiguous()
    # Handle tied weights cleanly
    if cfg.get("tie_word_embeddings", False) and "lm_head.weight" in sd and "model.embed_tokens.weight" in sd:
        del sd["lm_head.weight"]
    save_safetensors(sd, str(out_dir / "model.safetensors"))
    return out_dir


def build_llama(realdim: bool = False, rope_llama3: bool = False, weight_dtype: str = "F32",
                yarn: dict[str, float] | None = None) -> dict[str, Any]:
    if realdim:
        H, L, nq, nkv, hd, inter, V = 1024, 2, 8, 2, 128, 2048, 256
    else:
        H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    rope_params = {"rope_type": "default", "rope_theta": 500000.0 if rope_llama3 else 10000.0}
    if rope_llama3:
        rope_params = {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 128,
        }
    if yarn is not None:
        rope_params.update(rope_type="yarn", factor=4.0, original_max_position_embeddings=64, **yarn)
    cfg = tf.LlamaConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters=rope_params,
    )
    model = tf.LlamaForCausalLM(cfg)
    init_deterministic_weights(model, seed=101 if not rope_llama3 else 102)
    meta: dict[str, Any] = {
        "general.architecture": "llama",
        "llama.block_count": L,
        "llama.context_length": 256,
        "llama.embedding_length": H,
        "llama.feed_forward_length": inter,
        "llama.attention.head_count": nq,
        "llama.attention.head_count_kv": nkv,
        "llama.attention.key_length": hd,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": float(rope_params["rope_theta"]),
        "llama.rope.dimension_count": hd,
    }
    if yarn is not None:
        # GGUF applies attn_factor on top of its YaRN gain. HF attention_factor replaces it.
        gain = 0.1 * math.log(rope_params["factor"])
        meta["llama.rope.scaling.type"] = "yarn"
        meta["llama.rope.scaling.factor"] = rope_params["factor"]
        meta["llama.rope.scaling.original_context_length"] = rope_params["original_max_position_embeddings"]
        if "attention_factor" in yarn:
            meta["llama.rope.scaling.attn_factor"] = yarn["attention_factor"] / (1.0 + gain)
        elif "mscale_all_dim" in yarn:
            meta["llama.rope.scaling.yarn_log_multiplier"] = yarn["mscale_all_dim"]
            meta["llama.rope.scaling.attn_factor"] = (1.0 + yarn["mscale"] * gain) / (1.0 + gain)
    tensors, _ = hf_to_gguf_standard(model, "llama", meta, weight_dtype=weight_dtype,
                                     rope_interleaved=True, q_heads=nq, kv_heads=nkv, head_dim=hd)
    if rope_llama3:
        # Compute llama3 rope_freqs.weight divisors (matching llama.cpp convert_hf_to_gguf.py)
        inv_freq = 1.0 / (500000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        wavelen = 2.0 * math.pi / inv_freq
        low_wl = 128.0 / 1.0
        high_wl = 128.0 / 4.0
        factors = np.ones(hd // 2, dtype=np.float32)
        for i in range(hd // 2):
            if wavelen[i] > low_wl:
                factors[i] = 8.0
            elif wavelen[i] > high_wl:
                smooth = (128.0 / wavelen[i] - 1.0) / (4.0 - 1.0)
                new_freq = (1.0 - smooth) * inv_freq[i] / 8.0 + smooth * inv_freq[i]
                factors[i] = float(inv_freq[i] / new_freq)
        tensors.append(("rope_freqs.weight", factors, "F32"))
    return {
        "model": model, "arch": "llama", "gguf_meta": meta, "gguf_tensors": tensors,
        # Cross the original 64-position context for YaRN.
        "tokens": list(range(64)) + list(range(32)) if yarn is not None else [1, 5, 12, 3, 27, 8],
        "weight_dtype": weight_dtype,
    }


def build_qwen_window(model_type: str) -> dict[str, Any]:
    # Transformers expands the compact config into layer_types. Leave the
    # expansion to FusionRT on disk, but keep it in the reference model.
    moe = dict(moe_intermediate_size=32, shared_expert_intermediate_size=48,
               num_experts=4, num_experts_per_tok=2) if model_type == "qwen2_moe" else {}
    cfg = tf.AutoConfig.for_model(
        model_type, vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        use_sliding_window=True, sliding_window=3, max_window_layers=2,
        tie_word_embeddings=False, rms_norm_eps=1e-6, **moe,
    )
    model = tf.AutoModelForCausalLM.from_config(cfg)
    init_deterministic_weights(model, seed=103)
    return {"model": model, "arch": model_type, "tokens": [2, 9, 14, 1, 31, 7, 3, 28, 17],
            "st_saver": lambda path: _save_st_case(path, model, {"layer_types": None})}


def build_qwen2() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.Qwen2Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, max_position_embeddings=256,
        rms_norm_eps=1e-6, tie_word_embeddings=False, use_sliding_window=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    model = tf.Qwen2ForCausalLM(cfg)
    init_deterministic_weights(model, seed=103)
    meta = {
        "general.architecture": "qwen2",
        "qwen2.block_count": L,
        "qwen2.context_length": 256,
        "qwen2.embedding_length": H,
        "qwen2.feed_forward_length": inter,
        "qwen2.attention.head_count": nq,
        "qwen2.attention.head_count_kv": nkv,
        "qwen2.attention.key_length": hd,
        "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen2.rope.freq_base": 1000000.0,
        "qwen2.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen2", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "qwen2", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 9, 14, 1, 31, 7]}


def build_qwen3(realdim: bool = False) -> dict[str, Any]:
    if realdim:
        H, L, nq, nkv, hd, inter, V = 1024, 2, 8, 2, 128, 2048, 256
    else:
        # Deliberately test head_dim (32) != H // nq (16) like real Qwen3-0.6B/4B!
        H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 32, 128, 64
    cfg = tf.Qwen3Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    model = tf.Qwen3ForCausalLM(cfg)
    init_deterministic_weights(model, seed=104)
    meta = {
        "general.architecture": "qwen3",
        "qwen3.block_count": L,
        "qwen3.context_length": 256,
        "qwen3.embedding_length": H,
        "qwen3.feed_forward_length": inter,
        "qwen3.attention.head_count": nq,
        "qwen3.attention.head_count_kv": nkv,
        "qwen3.attention.key_length": hd,
        "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3.rope.freq_base": 1000000.0,
        "qwen3.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen3", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {
        "model": model, "arch": "qwen3", "gguf_meta": meta, "gguf_tensors": tensors,
        "tokens": [3, 11, 22, 4, 19, 6], "st_dtype": torch.bfloat16 if realdim else torch.float32,
    }


def build_qwen3_moe(realdim: bool = False, weight_dtype: str = "F32") -> dict[str, Any]:
    if realdim:
        H, L, nq, nkv, hd, inter, moe_i, E, K, V = 1024, 2, 8, 2, 128, 2048, 512, 8, 2, 256
    else:
        H, L, nq, nkv, hd, inter, moe_i, E, K, V = 64, 2, 4, 2, 16, 128, 32, 4, 2, 64
    cfg = tf.Qwen3MoeConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_experts=E, num_experts_per_tok=K, norm_topk_prob=True,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    model = tf.Qwen3MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=105)
    meta = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": L,
        "qwen3moe.context_length": 256,
        "qwen3moe.embedding_length": H,
        "qwen3moe.feed_forward_length": inter,
        "qwen3moe.expert_feed_forward_length": moe_i,
        "qwen3moe.expert_count": E,
        "qwen3moe.expert_used_count": K,
        "qwen3moe.norm_topk_prob": True,
        "qwen3moe.attention.head_count": nq,
        "qwen3moe.attention.head_count_kv": nkv,
        "qwen3moe.attention.key_length": hd,
        "qwen3moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3moe.rope.freq_base": 1000000.0,
        "qwen3moe.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen3moe", meta, weight_dtype=weight_dtype,
                                     rope_interleaved=False, q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {
        "model": model, "arch": "qwen3moe", "gguf_meta": meta, "gguf_tensors": tensors,
        "tokens": [1, 7, 15, 2, 29, 10], "weight_dtype": weight_dtype,
    }


def build_qwen2_moe() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, moe_i, sh_i, E, K, V = 64, 2, 4, 2, 16, 128, 32, 48, 4, 2, 64
    cfg = tf.Qwen2MoeConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        shared_expert_intermediate_size=sh_i, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv,
        num_experts=E, num_experts_per_tok=K, norm_topk_prob=False,
        use_sliding_window=False, max_position_embeddings=256, rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    model = tf.Qwen2MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=106)
    meta = {
        "general.architecture": "qwen2moe",
        "qwen2moe.block_count": L,
        "qwen2moe.context_length": 256,
        "qwen2moe.embedding_length": H,
        "qwen2moe.feed_forward_length": inter,
        "qwen2moe.expert_feed_forward_length": moe_i,
        "qwen2moe.expert_shared_feed_forward_length": sh_i,
        "qwen2moe.expert_count": E,
        "qwen2moe.expert_used_count": K,
        "qwen2moe.expert_weights_norm": False,
        "qwen2moe.attention.head_count": nq,
        "qwen2moe.attention.head_count_kv": nkv,
        "qwen2moe.attention.key_length": hd,
        "qwen2moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen2moe.rope.freq_base": 1000000.0,
        "qwen2moe.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen2moe", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "qwen2moe", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [4, 13, 21, 5, 8, 17]}


def build_qwen3_5() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 32, 128, 64
    nk, nv, dk, dv = 2, 4, 16, 16
    rot_dim = 16
    cfg = tf.Qwen3_5TextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        linear_conv_kernel_dim=4, linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_num_key_heads=nk, linear_num_value_heads=nv,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.Qwen3_5ForCausalLM(cfg)
    init_deterministic_weights(model, seed=107, unit_offset_norms=True)
    # GDN norm in Qwen3.5 is standard weight (NOT +1), restore around 1.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "linear_attn.norm.weight" in name:
                p.add_(1.0)
    meta = {
        "general.architecture": "qwen35",
        "qwen35.block_count": L,
        "qwen35.context_length": 256,
        "qwen35.embedding_length": H,
        "qwen35.feed_forward_length": inter,
        "qwen35.attention.head_count": nq,
        "qwen35.attention.head_count_kv": nkv,
        "qwen35.attention.key_length": hd,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.rope.freq_base": 1000000.0,
        "qwen35.rope.dimension_count": rot_dim,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.state_size": dk,
        "qwen35.ssm.group_count": nk,
        "qwen35.ssm.time_step_rank": nv,
        "qwen35.ssm.inner_size": nv * dv,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen35", meta, rope_interleaved=False,
                                     unit_offset_norms=True, q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "qwen35", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [1, 8, 19, 3, 25, 11]}


def build_qwen3_5_moe() -> dict[str, Any]:
    H, L, nq, nkv, hd, moe_i, sh_i, E, K, V = 64, 2, 4, 2, 32, 32, 48, 4, 2, 64
    nk, nv, dk, dv = 2, 4, 16, 16
    rot_dim = 16
    cfg = tf.Qwen3_5MoeTextConfig(
        vocab_size=V, hidden_size=H, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        linear_conv_kernel_dim=4, linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_num_key_heads=nk, linear_num_value_heads=nv,
        moe_intermediate_size=moe_i, shared_expert_intermediate_size=sh_i,
        num_experts=E, num_experts_per_tok=K,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.Qwen3_5MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=108, unit_offset_norms=True)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "linear_attn.norm.weight" in name:
                p.add_(1.0)
    meta = {
        "general.architecture": "qwen35moe",
        "qwen35moe.block_count": L,
        "qwen35moe.context_length": 256,
        "qwen35moe.embedding_length": H,
        "qwen35moe.feed_forward_length": sh_i,
        "qwen35moe.expert_feed_forward_length": moe_i,
        "qwen35moe.expert_shared_feed_forward_length": sh_i,
        "qwen35moe.expert_count": E,
        "qwen35moe.expert_used_count": K,
        "qwen35moe.attention.head_count": nq,
        "qwen35moe.attention.head_count_kv": nkv,
        "qwen35moe.attention.key_length": hd,
        "qwen35moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35moe.rope.freq_base": 1000000.0,
        "qwen35moe.rope.dimension_count": rot_dim,
        "qwen35moe.ssm.conv_kernel": 4,
        "qwen35moe.ssm.state_size": dk,
        "qwen35moe.ssm.group_count": nk,
        "qwen35moe.ssm.time_step_rank": nv,
        "qwen35moe.ssm.inner_size": nv * dv,
    }
    tensors, _ = hf_to_gguf_standard(model, "qwen35moe", meta, rope_interleaved=False,
                                     unit_offset_norms=True, q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "qwen35moe", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 6, 17, 9, 28, 4]}


def build_mistral() -> dict[str, Any]:
    # Sliding window = 4, prompt length = 8 so window masking is genuinely exercised!
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.MistralConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        sliding_window=4, max_position_embeddings=256, rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.MistralForCausalLM(cfg)
    init_deterministic_weights(model, seed=109)
    meta = {
        "general.architecture": "mistral",
        "mistral.block_count": L,
        "mistral.context_length": 256,
        "mistral.embedding_length": H,
        "mistral.feed_forward_length": inter,
        "mistral.attention.head_count": nq,
        "mistral.attention.head_count_kv": nkv,
        "mistral.attention.key_length": hd,
        "mistral.attention.sliding_window": 4,
        "mistral.attention.layer_norm_rms_epsilon": 1e-5,
        "mistral.rope.freq_base": 10000.0,
        "mistral.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "mistral", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "mistral", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [1, 4, 9, 16, 25, 36, 7, 13]}


def build_mixtral() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, E, K, V = 64, 2, 4, 2, 16, 64, 4, 2, 64
    cfg = tf.MixtralConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K,
        sliding_window=None, max_position_embeddings=256, rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    model = tf.MixtralForCausalLM(cfg)
    init_deterministic_weights(model, seed=110)
    # llama.cpp stores Mixtral under arch="llama"
    meta = {
        "general.architecture": "llama",
        "llama.block_count": L,
        "llama.context_length": 256,
        "llama.embedding_length": H,
        "llama.feed_forward_length": inter,
        "llama.expert_feed_forward_length": inter,
        "llama.expert_count": E,
        "llama.expert_used_count": K,
        "llama.attention.head_count": nq,
        "llama.attention.head_count_kv": nkv,
        "llama.attention.key_length": hd,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": 1000000.0,
        "llama.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "llama", meta, rope_interleaved=True,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "mixtral", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 8, 15, 22, 5, 11]}


def build_phi3() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.Phi3Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv,
        sliding_window=4, max_position_embeddings=256, original_max_position_embeddings=256,
        rms_norm_eps=1e-5, tie_word_embeddings=False,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.Phi3ForCausalLM(cfg)
    init_deterministic_weights(model, seed=111)
    meta = {
        "general.architecture": "phi3",
        "phi3.block_count": L,
        "phi3.context_length": 256,
        "phi3.embedding_length": H,
        "phi3.feed_forward_length": inter,
        "phi3.attention.head_count": nq,
        "phi3.attention.head_count_kv": nkv,
        "phi3.attention.key_length": hd,
        "phi3.attention.sliding_window": 4,
        "phi3.attention.layer_norm_rms_epsilon": 1e-5,
        "phi3.rope.freq_base": 10000.0,
        "phi3.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "phi3", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd)
    return {"model": model, "arch": "phi3", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [1, 3, 7, 14, 23, 5, 18, 9]}


def build_gemma() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.GemmaConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        hidden_act="gelu_pytorch_tanh", max_position_embeddings=256,
        rms_norm_eps=1e-6, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.GemmaForCausalLM(cfg)
    init_deterministic_weights(model, seed=112, unit_offset_norms=True)
    meta = {
        "general.architecture": "gemma",
        "gemma.block_count": L,
        "gemma.context_length": 256,
        "gemma.embedding_length": H,
        "gemma.feed_forward_length": inter,
        "gemma.attention.head_count": nq,
        "gemma.attention.head_count_kv": nkv,
        "gemma.attention.key_length": hd,
        "gemma.attention.layer_norm_rms_epsilon": 1e-6,
        "gemma.rope.freq_base": 10000.0,
        "gemma.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "gemma", meta, rope_interleaved=False,
                                     unit_offset_norms=True, q_heads=nq, kv_heads=nkv, head_dim=hd,
                                     tie_embeddings=True)
    return {"model": model, "arch": "gemma", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 5, 11, 19, 3, 27]}


def build_gemma3(realdim: bool = False, weight_dtype: str = "F32") -> dict[str, Any]:
    if realdim:
        H, L, nq, nkv, hd, inter, V = 1024, 2, 8, 2, 128, 2048, 256
    else:
        H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 32, 128, 64
    cfg = tf.Gemma3TextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        hidden_activation="gelu_pytorch_tanh", max_position_embeddings=256,
        rms_norm_eps=1e-6, tie_word_embeddings=True,
        query_pre_attn_scalar=hd, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    )
    model = tf.Gemma3ForCausalLM(cfg)
    init_deterministic_weights(model, seed=113, unit_offset_norms=True)
    meta = {
        "general.architecture": "gemma3",
        "gemma3.block_count": L,
        "gemma3.context_length": 256,
        "gemma3.embedding_length": H,
        "gemma3.feed_forward_length": inter,
        "gemma3.attention.head_count": nq,
        "gemma3.attention.head_count_kv": nkv,
        "gemma3.attention.key_length": hd,
        "gemma3.attention.sliding_window": 4,
        "gemma3.attention.sliding_window_pattern": [1, 0],
        "gemma3.attention.layer_norm_rms_epsilon": 1e-6,
        "gemma3.rope.freq_base": 1000000.0,
        "gemma3.rope.freq_base_swa": 10000.0,
        "gemma3.rope.dimension_count": hd,
    }
    tensors, _ = hf_to_gguf_standard(model, "gemma3", meta, weight_dtype=weight_dtype,
                                     rope_interleaved=False, unit_offset_norms=True,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd, tie_embeddings=True)
    return {
        "model": model, "arch": "gemma3", "gguf_meta": meta, "gguf_tensors": tensors,
        "tokens": [2, 6, 13, 21, 31, 4, 15, 9], "weight_dtype": weight_dtype,
    }


def build_gemma4() -> dict[str, Any]:
    H, L, nq, nkv, hd_swa, hd_full, inter, V = 64, 4, 4, 2, 32, 64, 128, 64
    cfg = tf.Gemma4TextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd_swa, global_head_dim=hd_full,
        hidden_activation="gelu_pytorch_tanh", max_position_embeddings=256,
        rms_norm_eps=1e-6, tie_word_embeddings=True,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=2,
        attention_k_eq_v=False,
        enable_moe_block=False,
        rope_parameters={
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    )
    model = tf.Gemma4ForCausalLM(cfg)
    init_deterministic_weights(model, seed=114, unit_offset_norms=False)
    # Gemma 4 proportional RoPE encodes full_dim/2 factors with +inf on unrotated upper half
    rope_factors = np.full(hd_full // 2, np.inf, dtype=np.float32)
    rope_factors[: hd_full // 4] = 1.0
    meta = {
        "general.architecture": "gemma4",
        "gemma4.block_count": L,
        "gemma4.context_length": 256,
        "gemma4.embedding_length": H,
        "gemma4.feed_forward_length": inter,
        "gemma4.attention.head_count": nq,
        "gemma4.attention.head_count_kv": nkv,
        "gemma4.attention.key_length": hd_full,
        "gemma4.attention.key_length_swa": hd_swa,
        "gemma4.attention.sliding_window": 4,
        "gemma4.attention.sliding_window_pattern": [1, 0, 1, 0],
        "gemma4.attention.shared_kv_layers": 2,
        "gemma4.attention.layer_norm_rms_epsilon": 1e-6,
        "gemma4.final_logit_softcapping": 30.0,
        "gemma4.rope.freq_base": 1000000.0,
        "gemma4.rope.freq_base_swa": 10000.0,
        "gemma4.rope.dimension_count": hd_full,
        "gemma4.rope.dimension_count_swa": hd_swa,
    }
    tensors, _ = hf_to_gguf_standard(model, "gemma4", meta, rope_interleaved=False,
                                     unit_offset_norms=False, q_heads=nq, kv_heads=nkv, head_dim=hd_swa,
                                     tie_embeddings=True)
    tensors.append(("rope_freqs.weight", rope_factors, "F32"))
    return {"model": model, "arch": "gemma4", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 5, 10, 18, 29, 7, 14, 3]}


def build_deepseek_v2() -> dict[str, Any]:
    H, L, nq, inter, moe_i, E, K, V = 64, 2, 4, 128, 32, 4, 2, 64
    q_rank, kv_rank, nope, rope_d, v_dim = 32, 24, 16, 16, 16
    cfg = tf.DeepseekV2Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        first_k_dense_replace=1, q_lora_rank=q_rank, kv_lora_rank=kv_rank,
        qk_nope_head_dim=nope, qk_rope_head_dim=rope_d, v_head_dim=v_dim,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        routed_scaling_factor=1.5, norm_topk_prob=False,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.DeepseekV2ForCausalLM(cfg)
    init_deterministic_weights(model, seed=115)
    meta = {
        "general.architecture": "deepseek2",
        "deepseek2.block_count": L,
        "deepseek2.context_length": 256,
        "deepseek2.embedding_length": H,
        "deepseek2.feed_forward_length": inter,
        "deepseek2.leading_dense_block_count": 1,
        "deepseek2.expert_feed_forward_length": moe_i,
        "deepseek2.expert_count": E,
        "deepseek2.expert_used_count": K,
        "deepseek2.expert_shared_count": 1,
        "deepseek2.expert_gating_func": 1,
        "deepseek2.expert_weights_scale": 1.5,
        "deepseek2.expert_weights_norm": False,
        "deepseek2.attention.head_count": nq,
        "deepseek2.attention.head_count_kv": nq,
        "deepseek2.attention.q_lora_rank": q_rank,
        "deepseek2.attention.kv_lora_rank": kv_rank,
        "deepseek2.attention.key_length_mla": nope + rope_d,
        "deepseek2.attention.value_length_mla": v_dim,
        "deepseek2.attention.layer_norm_rms_epsilon": 1e-6,
        "deepseek2.rope.freq_base": 10000.0,
        "deepseek2.rope.dimension_count": rope_d,
    }
    tensors, _ = hf_to_gguf_standard(model, "deepseek2", meta, rope_interleaved=True,
                                     q_heads=nq, kv_heads=nq, head_dim=nope + rope_d)
    return {"model": model, "arch": "deepseek2", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [1, 6, 14, 21, 9, 3]}


def build_muse_glimmer() -> dict[str, Any]:
    text = dict(vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=4,
                max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                layer_rope_theta=[500000., 10000., 500000., 0.])
    vision = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4)
    cfg = tf.MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=64, projector_hidden_size=64)
    model = tf.MuseGlimmerForConditionalGeneration(cfg)
    init_deterministic_weights(model, seed=137)
    return {"model": model, "arch": "muse_glimmer", "tokens": [2, 9, 17, 4, 22, 11, 33, 8, 13]}


def build_glm4() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.Glm4Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        attention_bias=True, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.Glm4ForCausalLM(cfg)
    init_deterministic_weights(model, seed=116)
    meta = {
        "general.architecture": "glm4",
        "glm4.block_count": L,
        "glm4.context_length": 256,
        "glm4.embedding_length": H,
        "glm4.feed_forward_length": inter,
        "glm4.attention.head_count": nq,
        "glm4.attention.head_count_kv": nkv,
        "glm4.attention.key_length": hd,
        "glm4.attention.layer_norm_rms_epsilon": 1e-5,
        "glm4.rope.freq_base": 10000.0,
        "glm4.rope.dimension_count": hd // 2,
    }
    tensors, _ = hf_to_gguf_standard(model, "glm4", meta, rope_interleaved=False,
                                     q_heads=nq, kv_heads=nkv, head_dim=hd, rope_dim=hd // 2)
    return {"model": model, "arch": "glm4", "gguf_meta": meta, "gguf_tensors": tensors, "tokens": [2, 9, 17, 4, 22, 11]}


def build_glm4_moe() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, moe_i, E, K, V = 64, 2, 4, 2, 16, 128, 64, 4, 2, 64
    cfg = tf.Glm4MoeConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, first_k_dense_replace=1,
        norm_topk_prob=True, routed_scaling_factor=1.5, use_qk_norm=True,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.Glm4MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=201)
    return {"model": model, "arch": "glm4_moe", "tokens": [2, 7, 13, 21, 5, 19]}


def build_glm4_moe_lite() -> dict[str, Any]:
    H, L, nq, nope, rdim, dv, kv_r, q_r, inter, moe_i, E, K, V = 64, 2, 4, 8, 8, 16, 16, 24, 128, 64, 4, 2, 64
    cfg = tf.Glm4MoeLiteConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        q_lora_rank=q_r, kv_lora_rank=kv_r, qk_nope_head_dim=nope, qk_rope_head_dim=rdim, v_head_dim=dv,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=1.8,
        rope_interleave=True, max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.Glm4MoeLiteForCausalLM(cfg)
    init_deterministic_weights(model, seed=202)
    return {"model": model, "arch": "glm4_moe_lite", "tokens": [3, 9, 15, 22, 6, 11]}


def build_qwen3_next() -> dict[str, Any]:
    H, L, nq, nkv, hd, moe_i, sh_i, E, K, V = 64, 2, 4, 2, 16, 64, 64, 4, 2, 64
    nk, nv, dk, dv = 2, 4, 16, 16
    cfg = tf.Qwen3NextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=128, moe_intermediate_size=moe_i,
        shared_expert_intermediate_size=sh_i, num_experts=E, num_experts_per_tok=K,
        norm_topk_prob=True, num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv,
        head_dim=hd, linear_conv_kernel_dim=4, linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_num_key_heads=nk, linear_num_value_heads=nv,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.Qwen3NextForCausalLM(cfg)
    init_deterministic_weights(model, seed=203, unit_offset_norms=True)
    return {"model": model, "arch": "qwen3_next", "tokens": [2, 6, 14, 23, 8, 17]}


def build_partial_rope(builder: Callable, *, omit_eps: bool = False) -> dict[str, Any]:
    # Rebuild the rotary buffers from the HF default, keeping the same weights.
    case = builder()
    original = case["model"]
    cfg = original.config.to_dict()
    rope = cfg.pop("rope_parameters")
    rope.pop("partial_rotary_factor")
    omitted = ("rope_parameters", "partial_rotary_factor")
    if omit_eps:
        cfg.pop("rms_norm_eps")
        omitted += ("rms_norm_eps",)
    cfg["rope_theta"] = rope["rope_theta"]
    config = type(original.config).from_dict(cfg)
    model = type(original)(config)
    model.load_state_dict(original.state_dict())
    return {"model": model, "arch": case["arch"], "tokens": case["tokens"],
            "st_saver": lambda path: _save_st_case(path, model, {"rope_theta": rope["rope_theta"]},
                                                   omit_cfg=omitted)}


def build_minimax_m2() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, E, K, V = 64, 2, 4, 2, 16, 64, 4, 2, 64
    cfg = tf.MiniMaxM2Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "partial_rotary_factor": 0.5},
    )
    model = tf.MiniMaxM2ForCausalLM(cfg)
    init_deterministic_weights(model, seed=204)
    return {"model": model, "arch": "minimax_m2", "tokens": [1, 8, 19, 27, 4, 12]}


def build_seed_oss() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.SeedOssConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        attention_bias=True, attention_out_bias=False, mlp_bias=False,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.SeedOssForCausalLM(cfg)
    init_deterministic_weights(model, seed=205)
    return {"model": model, "arch": "seed_oss", "tokens": [2, 5, 11, 23, 7, 16]}


def build_olmo2() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.Olmo2Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.Olmo2ForCausalLM(cfg)
    init_deterministic_weights(model, seed=206)
    return {"model": model, "arch": "olmo2", "tokens": [3, 10, 18, 25, 6, 14]}


def build_olmo3(compact: bool = False) -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 4 if compact else 2, 4, 2, 16, 128, 64
    cfg = tf.Olmo3Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv,
        sliding_window=4, layer_types=None if compact else ["sliding_attention", "full_attention"],
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
    )
    model = tf.Olmo3ForCausalLM(cfg)
    init_deterministic_weights(model, seed=207)
    return {"model": model, "arch": "olmo3", "tokens": [2, 9, 17, 24, 5, 13, 31, 7]}


def build_ernie4_5_moe() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, moe_i, E, K, V = 64, 2, 4, 2, 16, 128, 64, 4, 2, 64
    cfg = tf.Ernie4_5_MoeConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv,
        moe_num_experts=E, moe_k=K, moe_num_shared_experts=1,
        moe_layer_start_index=1, moe_layer_end_index=1, moe_layer_interval=1,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    model = tf.Ernie4_5_MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=208)
    return {"model": model, "arch": "ernie4_5_moe", "tokens": [2, 6, 15, 29, 4, 18]}


def build_smollm3() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, V = 64, 2, 4, 2, 16, 128, 64
    cfg = tf.SmolLM3Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv,
        no_rope_layer_interval=2, no_rope_layers=[1, 0],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 2000000.0},
    )
    model = tf.SmolLM3ForCausalLM(cfg)
    init_deterministic_weights(model, seed=209)
    return {"model": model, "arch": "smollm3", "tokens": [1, 7, 14, 22, 9, 30]}


def build_gpt_oss() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, E, K, V = 64, 2, 4, 2, 16, 64, 4, 2, 64
    cfg = tf.GptOssConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K,
        sliding_window=4, layer_types=["sliding_attention", "full_attention"],
        attention_bias=True, swiglu_alpha=1.702, swiglu_limit=7.0,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 150000.0},
    )
    model = tf.GptOssForCausalLM(cfg)
    init_deterministic_weights(model, seed=210)
    return {"model": model, "arch": "gpt_oss", "tokens": [2, 5, 11, 19, 27, 8, 14, 31]}


def build_periodic_window(arch: str) -> dict[str, Any]:
    # Keep the expanded Transformers reference and serialize only the period.
    case = {"gemma3": build_gemma3, "olmo3": lambda: build_olmo3(compact=True), "gpt_oss": build_gpt_oss}[arch]()
    model = case["model"]
    config: dict[str, Any] = {"layer_types": None}
    if arch == "gemma3":
        config["sliding_window_pattern"] = 2
    case["st_saver"] = lambda path: _save_st_case(path, model, config)
    return case


def build_mimo_v2_flash() -> dict[str, Any]:
    H, L, nq, nkv, hd, vhd, inter, moe_i, E, K, V = 64, 2, 4, 1, 24, 16, 128, 32, 4, 2, 64
    cfg = tf.MiMoV2FlashConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv,
        head_dim=hd, v_head_dim=vhd, attention_value_scale=0.707,
        sliding_window=4, layer_types=["sliding_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
        n_routed_experts=E, num_experts_per_tok=K, n_group=2, topk_group=1,
        norm_topk_prob=True, routed_scaling_factor=1.5,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
    )
    model = tf.MiMoV2FlashForCausalLM(cfg)
    init_deterministic_weights(model, seed=211)
    return {"model": model, "arch": "mimo_v2_flash", "tokens": [1, 6, 13, 21, 28, 9, 17, 4]}


def build_llama4() -> dict[str, Any]:
    H, L, nq, nkv, hd, inter, mlp_inter, E, K, V = 64, 2, 4, 2, 16, 32, 96, 4, 2, 64
    cfg = tf.Llama4TextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, intermediate_size_mlp=mlp_inter,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K,
        interleave_moe_layer_step=2, moe_layers=[1],
        no_rope_layers=[1, 0], attention_chunk_size=4,
        use_qk_norm=True, attn_temperature_tuning=True, floor_scale=4, attn_scale=0.1,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    model = tf.Llama4ForCausalLM(cfg)
    init_deterministic_weights(model, seed=212)
    return {"model": model, "arch": "llama4", "tokens": [3, 9, 16, 22, 5, 12, 29, 7]}


def build_nope_schedule(arch: str, explicit: bool = False) -> dict[str, Any]:
    # Let Transformers expand the same compact configuration the loader sees.
    cfg = dict(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
               pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
               rope_parameters={"rope_type": "default", "rope_theta": 500000.0})
    if arch == "smollm3":
        config = tf.SmolLM3Config(**cfg, use_sliding_window=True, sliding_window=3)
        model = tf.SmolLM3ForCausalLM(config)
    else:
        layers = ["full_attention", "chunked_attention"] * 2 if explicit else None
        config = tf.Llama4TextConfig(**cfg, intermediate_size_mlp=96, num_local_experts=4,
                                     num_experts_per_tok=2, moe_layers=[1, 3], attention_chunk_size=4,
                                     layer_types=layers, floor_scale=4)
        model = tf.Llama4ForCausalLM(config)
    init_deterministic_weights(model, seed=212)
    omit = () if explicit else ("layer_types", "no_rope_layers", "no_rope_layer_interval",
                                  "use_qk_norm", "attn_temperature_tuning")
    return {"model": model, "arch": arch, "tokens": [3, 9, 16, 22, 5, 12, 29, 7, 11],
            "st_saver": lambda path: _save_st_case(path, model, omit_cfg=omit)}


def build_deepseek_v32() -> dict[str, Any]:
    H, L, nq, q_r, kv_r, nope, rdim, dv, inter, moe_i, E, K, V = 64, 2, 4, 32, 24, 16, 16, 16, 128, 32, 4, 2, 64
    cfg = tf.DeepseekV32Config(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        q_lora_rank=q_r, kv_lora_rank=kv_r, qk_nope_head_dim=nope, qk_rope_head_dim=rdim, v_head_dim=dv,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        first_k_dense_replace=1, mlp_layer_types=["dense", "sparse"],
        index_n_heads=4, index_head_dim=32, index_topk=3,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.DeepseekV32ForCausalLM(cfg)
    init_deterministic_weights(model, seed=213)
    return {"model": model, "arch": "deepseek_v32", "tokens": [1, 7, 14, 23, 30, 5, 19, 11]}


def build_glm_moe_dsa() -> dict[str, Any]:
    H, L, nq, q_r, kv_r, nope, rdim, dv, inter, moe_i, E, K, V = 64, 2, 4, 32, 24, 16, 16, 16, 128, 32, 4, 2, 64
    cfg = tf.GlmMoeDsaConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        q_lora_rank=q_r, kv_lora_rank=kv_r, qk_nope_head_dim=nope, qk_rope_head_dim=rdim, v_head_dim=dv,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        first_k_dense_replace=1, mlp_layer_types=["dense", "sparse"],
        index_n_heads=4, index_head_dim=32, index_topk=3,
        indexer_types=["full", "shared"],
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = tf.GlmMoeDsaForCausalLM(cfg)
    init_deterministic_weights(model, seed=214)
    return {"model": model, "arch": "glm_moe_dsa", "tokens": [2, 8, 15, 24, 31, 6, 20, 12]}


def build_kimi_linear() -> dict[str, Any]:
    H, L, nq, kv_r, nope, rdim, dv, inter, moe_i, E, K, V = 64, 2, 4, 24, 16, 16, 16, 128, 32, 4, 2, 64
    cfg = tf.KimiLinearConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        kv_lora_rank=kv_r, q_lora_rank=None, qk_nope_head_dim=nope, qk_rope_head_dim=rdim, v_head_dim=dv,
        linear_num_heads=4, linear_head_dim=16, linear_conv_kernel_dim=4,
        num_local_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.446,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
    )
    model = tf.KimiLinearForCausalLM(cfg)
    init_deterministic_weights(model, seed=215)
    return {"model": model, "arch": "kimi_linear", "tokens": [1, 5, 13, 21, 29, 8, 16, 4]}


def build_deepseek_v4() -> dict[str, Any]:
    H, L, nq, hd, q_r, o_grp, o_r, moe_i, E, K, V = 64, 3, 4, 32, 32, 2, 16, 32, 4, 2, 64
    cfg = tf.DeepseekV4Config(
        vocab_size=V, hidden_size=H, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=1,
        head_dim=hd, q_lora_rank=q_r, o_groups=o_grp, o_lora_rank=o_r,
        partial_rotary_factor=0.5,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        scoring_func="sqrtsoftplus", norm_topk_prob=True, routed_scaling_factor=1.5,
        swiglu_limit=10.0, sliding_window=4,
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        layer_types=["sliding_attention", "heavily_compressed_attention", "compressed_sparse_attention"],
        compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        mlp_layer_types=["hash_moe", "moe", "moe"],
        index_n_heads=4, index_head_dim=32, index_topk=2,
        rope_theta=10000.0, compress_rope_theta=160000.0,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
    )
    model = tf.DeepseekV4ForCausalLM(cfg)
    init_deterministic_weights(model, seed=216)
    # Populate deterministic non-trivial Hash-MoE tid2eid lookup table on layer 0
    with torch.no_grad():
        tid2eid = torch.stack([
            (torch.arange(V) * 3 + 1) % E,
            (torch.arange(V) * 3 + 2) % E,
        ], dim=-1).to(torch.long)
        model.model.layers[0].mlp.gate.tid2eid.copy_(tid2eid)
    return {"model": model, "arch": "deepseek_v4", "tokens": [1, 7, 14, 21, 28, 5, 19, 11]}


def _quantize_mxfp4_from_f32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a [..., rows, cols] float tensor into exact HF/OpenAI/DeepSeek MXFP4
    adjacent-nibble U8 blocks [..., rows, cols//32, 16] and E8M0 U8 scales [..., rows, cols//32],
    returning (blocks_u8, scales_u8, dequant_f32)."""
    assert w.shape[-1] % 32 == 0
    fp4_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    prefix = w.shape[:-1]
    nb = w.shape[-1] // 32
    wf = w.detach().to(torch.float32).reshape(*prefix, nb, 32)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
    exp_unbiased = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32).clamp(-126, 126)
    scales_u8 = (exp_unbiased + 127).to(torch.uint8)
    scale_f32 = torch.ldexp(torch.ones_like(amax), exp_unbiased).unsqueeze(-1)
    scaled = wf / scale_f32
    # Nearest E2M1 grid index (0..15)
    diffs = (scaled.unsqueeze(-1) - fp4_lut).abs()
    nib = diffs.argmin(dim=-1).to(torch.uint8)
    lo = nib[..., 0::2]
    hi = nib[..., 1::2]
    blocks_u8 = (lo | (hi << 4)).contiguous()
    dq = (fp4_lut[nib.to(torch.long)] * scale_f32).reshape(w.shape)
    return blocks_u8, scales_u8.contiguous(), dq


def _quantize_fp8_blockwise(
    w: torch.Tensor, row_block: int, col_block: int, *, use_e8m0: bool = False, row_shards: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D [rows, cols] tensor into F8_E4M3 + block scale (F32 or F8_E8M0),
    optionally using TP-sharded row_shards (e.g. MiMo-V2-Flash k_proj 4x192 -> 8 scale rows).
    Returns (weight_fp8, scale_tensor, dequant_f32)."""
    wf = w.detach().to(torch.float32)
    rows, cols = wf.shape
    cs = (cols + col_block - 1) // col_block
    shard_rows = rows // row_shards
    shard_rs = (shard_rows + row_block - 1) // row_block
    rs_total = row_shards * shard_rs
    scales_f32 = torch.ones((rs_total, cs), dtype=torch.float32)
    scales_e8m0 = torch.full((rs_total, cs), 127, dtype=torch.uint8)
    q_fp8 = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    dq = torch.zeros((rows, cols), dtype=torch.float32)
    for g in range(row_shards):
        r_base = g * shard_rows
        for rb in range(shard_rs):
            r0 = r_base + rb * row_block
            r1 = min(r_base + shard_rows, r0 + row_block)
            sr = g * shard_rs + rb
            for cb in range(cs):
                c0 = cb * col_block
                c1 = min(cols, c0 + col_block)
                blk = wf[r0:r1, c0:c1]
                amax = float(blk.abs().max().item())
                if amax < 1e-12:
                    s = 1.0
                    e8 = 127
                elif use_e8m0:
                    exp = int(math.ceil(math.log2(amax / 448.0)))
                    exp = max(-126, min(126, exp))
                    e8 = exp + 127
                    s = math.ldexp(1.0, exp)
                else:
                    s = amax / 448.0
                    e8 = 127
                scales_f32[sr, cb] = s
                scales_e8m0[sr, cb] = e8
                qb = (blk / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                q_fp8[r0:r1, c0:c1] = qb
                dq[r0:r1, c0:c1] = qb.to(torch.float32) * s
    scale_out = scales_e8m0.view(torch.float8_e8m0fnu) if use_e8m0 else scales_f32
    return q_fp8.contiguous(), scale_out.contiguous(), dq


def build_gpt_oss_mxfp4() -> dict[str, Any]:
    """Exact real openai/gpt-oss-20b Safetensors layout: BF16 attn + MXFP4 *_blocks/*_scales experts."""
    from transformers.integrations.mxfp4 import _convert_moe_packed_tensors
    H, L, nq, nkv, hd, inter, E, K, V = 64, 2, 4, 2, 16, 64, 4, 2, 64
    cfg = tf.GptOssConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, num_hidden_layers=L,
        num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K,
        layer_types=["sliding_attention", "full_attention"], sliding_window=4,
        swiglu_limit=7.0, max_position_embeddings=256, initial_context_length=256,
        rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 150000.0},
    )
    model = tf.GptOssForCausalLM(cfg)
    init_deterministic_weights(model, seed=301)
    # Build real MXFP4 blocks/scales in [E, out, in/32, 16] and overwrite model with official HF dequant!
    st_tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            if name.endswith(".experts.gate_up_proj") or name.endswith(".experts.down_proj"):
                # HF GptOss stores transposed [E, in, out]; real checkpoint stores [E, out, in/32, 16]
                w_eoi = p.transpose(1, 2).contiguous()
                blks, scls, _ = _quantize_mxfp4_from_f32(w_eoi)
                st_tensors[name + "_blocks"] = blks
                st_tensors[name + "_scales"] = scls
                # Verify exact match against official transformers MXFP4 dequantizer!
                dq_hf = _convert_moe_packed_tensors(blks, scls, dtype=torch.float32)
                p.copy_(dq_hf)
            elif p.is_floating_point():
                bf = p.to(torch.bfloat16)
                st_tensors[name] = bf.contiguous()
                p.copy_(bf.to(torch.float32))
            else:
                st_tensors[name] = p.contiguous()

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        cdict = cfg.to_dict()
        cdict["quantization_config"] = {
            "quant_method": "mxfp4",
            "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"],
        }
        (out_dir / "config.json").write_text(json.dumps(cdict, indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "gpt_oss", "tokens": [1, 6, 15, 22, 31, 4, 19, 8], "st_saver": saver}


def build_llama4_mm() -> dict[str, Any]:
    """Exact real Llama-4 multimodal checkpoint layout: top-level text_config + language_model.model.* + BF16."""
    H, L, nq, nkv, hd, inter, inter_mlp, E, K, V = 64, 2, 4, 2, 16, 32, 64, 4, 1, 64
    tcfg = tf.Llama4TextConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, intermediate_size_mlp=inter_mlp,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv, head_dim=hd,
        num_local_experts=E, num_experts_per_tok=K, interleave_moe_layer_step=1,
        attention_chunk_size=4, no_rope_layers=[1, 0],
        use_qk_norm=True, attn_temperature_tuning=True, attn_scale=0.1, floor_scale=8,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    model = tf.Llama4ForCausalLM(tcfg)
    init_deterministic_weights(model, seed=302)
    st_tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            bf = p.to(torch.bfloat16) if p.is_floating_point() else p
            if p.is_floating_point():
                p.copy_(bf.to(torch.float32))
            st_tensors["language_model." + name] = bf.contiguous()

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        top_cfg = {
            "architectures": ["Llama4ForConditionalGeneration"],
            "model_type": "llama4",
            "tie_word_embeddings": False,
            "text_config": tcfg.to_dict(),
        }
        (out_dir / "config.json").write_text(json.dumps(top_cfg, indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "llama4", "tokens": [2, 5, 11, 18, 25, 33, 9, 14], "st_saver": saver}


def build_kimi_linear_real() -> dict[str, Any]:
    """Exact real moonshotai/Kimi-Linear checkpoint layout: linear_attn_config + flat self_attn.A_log + q/k/v_conv1d."""
    H, L, nq, kv_r, nope, rdim, dv, inter, moe_i, E, K, V = 64, 2, 4, 24, 16, 16, 16, 128, 32, 4, 2, 64
    cfg = tf.KimiLinearConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nq,
        kv_lora_rank=kv_r, q_lora_rank=None, qk_nope_head_dim=nope, qk_rope_head_dim=rdim, v_head_dim=dv,
        linear_num_heads=4, linear_head_dim=16, linear_conv_kernel_dim=4,
        num_local_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.446,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False,
    )
    model = tf.KimiLinearForCausalLM(cfg)
    init_deterministic_weights(model, seed=303)
    st_tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            t = p.detach().contiguous()
            if name.endswith(".self_attn.conv1d.weight"):
                qkv_h = t.shape[0] // 3
                pref = name[:-len("conv1d.weight")]
                st_tensors[pref + "q_conv1d.weight"] = t[0:qkv_h].contiguous()
                st_tensors[pref + "k_conv1d.weight"] = t[qkv_h:2 * qkv_h].contiguous()
                st_tensors[pref + "v_conv1d.weight"] = t[2 * qkv_h:3 * qkv_h].contiguous()
            elif ".self_attn.forget_gate." in name:
                flat_name = name.replace(".self_attn.forget_gate.", ".self_attn.")
                if flat_name.endswith(".A_log"):
                    t = t.reshape(1, 1, -1, 1).contiguous()
                st_tensors[flat_name] = t
            else:
                st_tensors[name] = t

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        cdict = cfg.to_dict()
        # Use real moonshotai/Kimi-Linear nested linear_attn_config instead of flat linear_* keys
        for k in ("linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim"):
            cdict.pop(k, None)
        cdict["linear_attn_config"] = {"num_heads": 4, "head_dim": 16, "short_conv_kernel_size": 4}
        (out_dir / "config.json").write_text(json.dumps(cdict, indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "kimi_linear", "tokens": [1, 5, 13, 21, 29, 8, 16, 4], "st_saver": saver}


def build_mimo_v2_flash_fp8() -> dict[str, Any]:
    """Exact real XiaomiMiMo/MiMo-V2-Flash checkpoint layout: layernorm_epsilon, attention_sink_bias,
    and FP8 F8_E4M3 + F32 weight_scale_inv including TP=4 sharded k_proj (4x48=192 with block=32 -> 8 scale rows)."""
    H, L, nq, nkv, hd, vhd, inter, moe_i, E, K, V = 128, 2, 8, 4, 48, 32, 128, 64, 4, 2, 64
    # k_proj on layer 0 (full_attention) is [4*48=192, 128]; with row_block=32, 48/32 -> ceil=2 -> 4*2=8 scale rows!
    cfg = tf.MiMoV2FlashConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv,
        head_dim=hd, v_head_dim=vhd, swa_head_dim=hd, swa_v_head_dim=vhd,
        swa_num_attention_heads=nq, swa_num_key_value_heads=nkv * 2,
        n_routed_experts=E, num_experts_per_tok=K, norm_topk_prob=True,
        hybrid_layer_pattern=[0, 1], sliding_window_size=4,
        attention_value_scale=0.707, partial_rotary_factor=0.334,
        max_position_embeddings=256, layernorm_epsilon=1e-5, tie_word_embeddings=False,
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 5000000.0, "partial_rotary_factor": 0.334},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.334},
        },
    )
    model = tf.MiMoV2FlashForCausalLM(cfg)
    init_deterministic_weights(model, seed=304)
    st_tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in model.state_dict().items():
            out_name = name.replace(".self_attn.sinks", ".self_attn.attention_sink_bias")
            if p.ndim == 2 and name.endswith(".weight") and any(
                tag in name for tag in (".q_proj.", ".k_proj.", ".v_proj.", ".gate_proj.", ".up_proj.", ".down_proj.")
            ):
                # Exercise TP=4 sharded k_proj scale grid on layer 0 full_attention (192 rows, 4x48 -> 8 scale rows for blk=32)
                shards = 4 if name == "model.layers.0.self_attn.k_proj.weight" else 1
                q8, sc, dq = _quantize_fp8_blockwise(p, 32, 32, use_e8m0=False, row_shards=shards)
                st_tensors[out_name] = q8
                st_tensors[out_name + "_scale_inv"] = sc
                p.copy_(dq)
            else:
                st_tensors[out_name] = p.detach().contiguous()

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        cdict = cfg.to_dict()
        cdict.pop("rms_norm_eps", None)
        cdict["layernorm_epsilon"] = 1e-5
        cdict["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
        }
        (out_dir / "config.json").write_text(json.dumps(cdict, indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "mimo_v2_flash", "tokens": [1, 9, 17, 25, 3, 12, 20, 28], "st_saver": saver}


def build_ernie4_5_real() -> dict[str, Any]:
    """Exact real baidu/ERNIE-4.5-21B-A3B-PT checkpoint layout: mlp.moe_statics.e_score_correction_bias."""
    H, L, nq, nkv, hd, inter, moe_i, E, K, V = 64, 2, 4, 2, 16, 128, 32, 4, 2, 64
    cfg = tf.Ernie4_5_MoeConfig(
        vocab_size=V, hidden_size=H, intermediate_size=inter, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=nkv,
        moe_num_experts=E, moe_k=K, moe_num_shared_experts=1, moe_layer_start_index=1,
        max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    model = tf.Ernie4_5_MoeForCausalLM(cfg)
    init_deterministic_weights(model, seed=305)
    # Set non-zero e_score_correction_bias so dropping it would immediately fail top1/cos!
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if "e_score_correction_bias" in name:
                buf.copy_(torch.tensor([[0.8, -0.6, 0.4, -0.3]], dtype=buf.dtype))
    st_tensors: dict[str, torch.Tensor] = {}
    for name, p in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        out_name = name.replace(".mlp.gate.moe_statics.e_score_correction_bias", ".mlp.moe_statics.e_score_correction_bias")
        st_tensors[out_name] = p.detach().contiguous()

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "ernie4_5_moe", "tokens": [2, 9, 17, 25, 3, 12], "st_saver": saver}


def build_deepseek_v4_real() -> dict[str, Any]:
    """Exact real deepseek-ai/DeepSeek-V4-Flash native checkpoint:
    embed.weight/head.weight/layers.{L}.{attn,ffn}, F8_E4M3+F8_E8M0 attention & shared experts,
    and I8+F8_E8M0 MXFP4 separate routed experts (w1/w2/w3), compress_ratios + num_hash_layers."""
    H, L, nq, hd, q_r, o_grp, o_r, moe_i, E, K, V = 64, 3, 4, 32, 32, 2, 16, 32, 4, 2, 64
    cfg = tf.DeepseekV4Config(
        vocab_size=V, hidden_size=H, moe_intermediate_size=moe_i,
        num_hidden_layers=L, num_attention_heads=nq, num_key_value_heads=1,
        head_dim=hd, q_lora_rank=q_r, o_groups=o_grp, o_lora_rank=o_r,
        partial_rotary_factor=0.5,
        n_routed_experts=E, num_experts_per_tok=K, n_shared_experts=1,
        scoring_func="sqrtsoftplus", norm_topk_prob=True, routed_scaling_factor=1.5,
        swiglu_limit=10.0, sliding_window=4,
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        layer_types=["sliding_attention", "heavily_compressed_attention", "compressed_sparse_attention"],
        compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        mlp_layer_types=["hash_moe", "moe", "moe"],
        index_n_heads=4, index_head_dim=32, index_topk=2,
        rope_theta=10000.0, compress_rope_theta=160000.0,
        max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
    )
    model = tf.DeepseekV4ForCausalLM(cfg)
    init_deterministic_weights(model, seed=306)
    with torch.no_grad():
        tid2eid = torch.stack([
            (torch.arange(V) * 3 + 1) % E,
            (torch.arange(V) * 3 + 2) % E,
        ], dim=-1).to(torch.long)
        model.model.layers[0].mlp.gate.tid2eid.copy_(tid2eid)
        for li in (1, 2):
            model.model.layers[li].mlp.gate.e_score_correction_bias.copy_(
                torch.tensor([0.3, -0.2, 0.15, -0.25], dtype=torch.float32)
            )

    st_tensors: dict[str, torch.Tensor] = {}
    sd = model.state_dict()

    def save_fp8_e8m0(dst_stem: str, p: torch.Tensor) -> None:
        q8, sc, dq = _quantize_fp8_blockwise(p, 32, 32, use_e8m0=True)
        st_tensors[dst_stem + ".weight"] = q8
        st_tensors[dst_stem + ".scale"] = sc
        p.copy_(dq)

    with torch.no_grad():
        st_tensors["embed.weight"] = sd["model.embed_tokens.weight"].contiguous()
        st_tensors["head.weight"] = sd["lm_head.weight"].contiguous()
        st_tensors["norm.weight"] = sd["model.norm.weight"].contiguous()
        st_tensors["hc_head_fn"] = sd["model.hc_head.hc_fn"].contiguous()
        st_tensors["hc_head_base"] = sd["model.hc_head.hc_base"].contiguous()
        st_tensors["hc_head_scale"] = sd["model.hc_head.hc_scale"].contiguous()

        for li in range(L):
            sp = f"model.layers.{li}."
            dp = f"layers.{li}."
            st_tensors[dp + "attn_norm.weight"] = sd[sp + "input_layernorm.weight"].contiguous()
            st_tensors[dp + "ffn_norm.weight"] = sd[sp + "post_attention_layernorm.weight"].contiguous()
            for tag in ("attn", "ffn"):
                st_tensors[dp + f"hc_{tag}_fn"] = sd[sp + f"{tag}_hc.fn"].contiguous()
                st_tensors[dp + f"hc_{tag}_base"] = sd[sp + f"{tag}_hc.base"].contiguous()
                st_tensors[dp + f"hc_{tag}_scale"] = sd[sp + f"{tag}_hc.scale"].contiguous()

            # FP8 + F8_E8M0 attention linear weights
            save_fp8_e8m0(dp + "attn.wq_a", sd[sp + "self_attn.q_a_proj.weight"])
            save_fp8_e8m0(dp + "attn.wq_b", sd[sp + "self_attn.q_b_proj.weight"])
            save_fp8_e8m0(dp + "attn.wkv", sd[sp + "self_attn.kv_proj.weight"])
            save_fp8_e8m0(dp + "attn.wo_a", sd[sp + "self_attn.o_a_proj.weight"])
            save_fp8_e8m0(dp + "attn.wo_b", sd[sp + "self_attn.o_b_proj.weight"])
            st_tensors[dp + "attn.q_norm.weight"] = sd[sp + "self_attn.q_a_norm.weight"].contiguous()
            st_tensors[dp + "attn.kv_norm.weight"] = sd[sp + "self_attn.kv_norm.weight"].contiguous()
            st_tensors[dp + "attn.attn_sink"] = sd[sp + "self_attn.sinks"].contiguous()

            if li in (1, 2):
                st_tensors[dp + "attn.compressor.wkv.weight"] = sd[sp + "self_attn.compressor.kv_proj.weight"].contiguous()
                st_tensors[dp + "attn.compressor.wgate.weight"] = sd[sp + "self_attn.compressor.gate_proj.weight"].contiguous()
                st_tensors[dp + "attn.compressor.ape"] = sd[sp + "self_attn.compressor.position_bias"].contiguous()
                st_tensors[dp + "attn.compressor.norm.weight"] = sd[sp + "self_attn.compressor.kv_norm.weight"].contiguous()
            if li == 2:
                st_tensors[dp + "attn.indexer.compressor.wkv.weight"] = sd[sp + "self_attn.compressor.indexer.kv_proj.weight"].contiguous()
                st_tensors[dp + "attn.indexer.compressor.wgate.weight"] = sd[sp + "self_attn.compressor.indexer.gate_proj.weight"].contiguous()
                st_tensors[dp + "attn.indexer.compressor.ape"] = sd[sp + "self_attn.compressor.indexer.position_bias"].contiguous()
                st_tensors[dp + "attn.indexer.compressor.norm.weight"] = sd[sp + "self_attn.compressor.indexer.kv_norm.weight"].contiguous()
                save_fp8_e8m0(dp + "attn.indexer.wq_b", sd[sp + "self_attn.compressor.indexer.q_b_proj.weight"])
                st_tensors[dp + "attn.indexer.weights_proj.weight"] = sd[sp + "self_attn.compressor.indexer.scorer.weights_proj.weight"].contiguous()

            # Router + Hash-MoE tid2eid or gate.bias
            st_tensors[dp + "ffn.gate.weight"] = sd[sp + "mlp.gate.weight"].contiguous()
            if li == 0:
                st_tensors[dp + "ffn.gate.tid2eid"] = sd[sp + "mlp.gate.tid2eid"].contiguous()
            else:
                st_tensors[dp + "ffn.gate.bias"] = sd[sp + "mlp.gate.e_score_correction_bias"].contiguous()

            # Routed experts: real I8 + F8_E8M0 MXFP4 separate w1/w2/w3!
            gu_param = sd[sp + "mlp.experts.gate_up_proj"]
            dn_param = sd[sp + "mlp.experts.down_proj"]
            for e in range(E):
                g_b, g_s, g_dq = _quantize_mxfp4_from_f32(gu_param[e, :moe_i, :])
                u_b, u_s, u_dq = _quantize_mxfp4_from_f32(gu_param[e, moe_i:, :])
                d_b, d_s, d_dq = _quantize_mxfp4_from_f32(dn_param[e])
                gu_param[e, :moe_i, :].copy_(g_dq)
                gu_param[e, moe_i:, :].copy_(u_dq)
                dn_param[e].copy_(d_dq)
                ep = f"{dp}ffn.experts.{e}."
                st_tensors[ep + "w1.weight"] = g_b.reshape(moe_i, H // 2).view(torch.int8).contiguous()
                st_tensors[ep + "w1.scale"] = g_s.view(torch.float8_e8m0fnu).contiguous()
                st_tensors[ep + "w3.weight"] = u_b.reshape(moe_i, H // 2).view(torch.int8).contiguous()
                st_tensors[ep + "w3.scale"] = u_s.view(torch.float8_e8m0fnu).contiguous()
                st_tensors[ep + "w2.weight"] = d_b.reshape(H, moe_i // 2).view(torch.int8).contiguous()
                st_tensors[ep + "w2.scale"] = d_s.view(torch.float8_e8m0fnu).contiguous()

            # Shared experts: FP8 + F8_E8M0 w1/w2/w3
            save_fp8_e8m0(dp + "ffn.shared_experts.w1", sd[sp + "mlp.shared_experts.gate_proj.weight"])
            save_fp8_e8m0(dp + "ffn.shared_experts.w3", sd[sp + "mlp.shared_experts.up_proj.weight"])
            save_fp8_e8m0(dp + "ffn.shared_experts.w2", sd[sp + "mlp.shared_experts.down_proj.weight"])

    def saver(out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Emit real deepseek-ai/DeepSeek-V4-Flash config fields (compress_ratios, num_hash_layers, qk_rope_head_dim)
        cdict = {
            "architectures": ["DeepseekV4ForCausalLM"],
            "model_type": "deepseek_v4",
            "vocab_size": V, "hidden_size": H, "moe_intermediate_size": moe_i,
            "num_hidden_layers": L, "num_attention_heads": nq, "num_key_value_heads": 1,
            "head_dim": hd, "q_lora_rank": q_r, "o_groups": o_grp, "o_lora_rank": o_r,
            "qk_rope_head_dim": 16, "n_routed_experts": E, "num_experts_per_tok": K,
            "n_shared_experts": 1, "num_hash_layers": 1, "compress_ratios": [0, 2, 2],
            "scoring_func": "sqrtsoftplus", "norm_topk_prob": True, "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0, "sliding_window": 4, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "index_n_heads": 4, "index_head_dim": 32, "index_topk": 2,
            "rope_theta": 10000.0, "compress_rope_theta": 160000.0,
            "max_position_embeddings": 256, "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
            "expert_dtype": "fp4",
            "quantization_config": {
                "activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                "scale_fmt": "ue8m0", "weight_block_size": [32, 32],
            },
        }
        (out_dir / "config.json").write_text(json.dumps(cdict, indent=2), encoding="utf-8")
        save_safetensors(st_tensors, str(out_dir / "model.safetensors"))
        return out_dir

    return {"model": model, "arch": "deepseek_v4", "tokens": [1, 7, 14, 21, 28, 5, 19, 11], "st_saver": saver}


def discover_vk_icd() -> str | None:
    if os.environ.get("VK_ICD_FILENAMES"):
        return os.environ["VK_ICD_FILENAMES"]
    repo = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if repo.exists():
        hits = sorted(repo.glob("nv*/nv-vk64.json"))
        if hits:
            return str(hits[-1])
    return None


def make_cases() -> list[CaseSpec]:
    std_backends = [
        ("cuda-eager", "cuda", ["--no-graph"]),
        ("cuda-graph", "cuda", ["--graph"]),
        ("vulkan", "vulkan", []),
    ]
    cuda_backends = [
        ("cuda-eager", "cuda", ["--no-graph"]),
        ("cuda-graph", "cuda", ["--graph"]),
    ]
    return [
        # --- Tiny full-architecture cases ---
        CaseSpec("llama", "tiny", ["gguf", "st"], "F32", lambda: build_llama(False, False), std_backends),
        CaseSpec("llama_yarn", "tiny", ["gguf", "st"], "F32", lambda: build_llama(yarn={}), std_backends),
        CaseSpec("llama_yarn_explicit", "tiny", ["gguf", "st"], "F32",
                 lambda: build_llama(yarn={"attention_factor": 1.5}), std_backends),
        CaseSpec("llama_yarn_ratio", "tiny", ["gguf", "st"], "F32",
                 lambda: build_llama(yarn={"mscale": 2.0, "mscale_all_dim": 0.5}), std_backends),
        CaseSpec("llama3_rope", "tiny", ["gguf", "st"], "F32", lambda: build_llama(False, True), std_backends),
        *[CaseSpec(f"{arch}_window", "tiny", ["st"], "F32",
                   lambda arch=arch: build_qwen_window(arch), std_backends)
          for arch in ("qwen2", "qwen3", "qwen2_moe")],
        *[CaseSpec(f"{arch}_window", "tiny", ["st"], "F32",
                   lambda arch=arch: build_periodic_window(arch), cuda_backends if arch == "gpt_oss" else std_backends)
          for arch in ("gemma3", "olmo3", "gpt_oss")],
        CaseSpec("qwen2", "tiny", ["gguf", "st"], "F32", build_qwen2, std_backends),
        CaseSpec("qwen2_moe", "tiny", ["gguf", "st"], "F32", build_qwen2_moe, std_backends),
        CaseSpec("qwen3", "tiny", ["gguf", "st"], "F32", lambda: build_qwen3(False), std_backends),
        CaseSpec("qwen3_moe", "tiny", ["gguf", "st"], "F32", lambda: build_qwen3_moe(False), std_backends),
        CaseSpec("qwen3_5", "tiny", ["gguf", "st"], "F32", build_qwen3_5, std_backends),
        CaseSpec("qwen3_5_moe", "tiny", ["gguf", "st"], "F32", build_qwen3_5_moe, std_backends),
        CaseSpec("mistral", "tiny", ["gguf", "st"], "F32", build_mistral, std_backends),
        CaseSpec("mixtral", "tiny", ["gguf", "st"], "F32", build_mixtral, std_backends),
        CaseSpec("phi3", "tiny", ["gguf", "st"], "F32", build_phi3, std_backends),
        CaseSpec("gemma", "tiny", ["gguf", "st"], "F32", build_gemma, std_backends),
        CaseSpec("gemma3", "tiny", ["gguf", "st"], "F32", lambda: build_gemma3(False), std_backends),
        CaseSpec("gemma4", "tiny", ["gguf"], "F32", build_gemma4, std_backends),
        CaseSpec("deepseek_v2", "tiny", ["gguf", "st"], "F32", build_deepseek_v2, std_backends),
        CaseSpec("muse_glimmer", "tiny", ["st"], "F32", build_muse_glimmer, cuda_backends),
        CaseSpec("glm4", "tiny", ["gguf", "st"], "F32", build_glm4, std_backends),
        # --- 2026 Wave A architectures ---
        CaseSpec("glm4_moe", "tiny", ["st"], "F32", build_glm4_moe, std_backends),
        CaseSpec("glm4_defaults", "tiny", ["st"], "F32", lambda: build_partial_rope(build_glm4, omit_eps=True), std_backends),
        CaseSpec("glm4_moe_defaults", "tiny", ["st"], "F32", lambda: build_partial_rope(build_glm4_moe, omit_eps=True), std_backends),
        CaseSpec("glm4_moe_lite", "tiny", ["st"], "F32", build_glm4_moe_lite, std_backends),
        CaseSpec("qwen3_next", "tiny", ["st"], "F32", build_qwen3_next, std_backends),
        CaseSpec("qwen3_5_rope", "tiny", ["st"], "F32", lambda: build_partial_rope(build_qwen3_5), std_backends),
        CaseSpec("qwen3_5_moe_rope", "tiny", ["st"], "F32", lambda: build_partial_rope(build_qwen3_5_moe), std_backends),
        CaseSpec("qwen3_next_rope", "tiny", ["st"], "F32", lambda: build_partial_rope(build_qwen3_next), std_backends),
        CaseSpec("minimax_m2", "tiny", ["st"], "F32", build_minimax_m2, std_backends),
        CaseSpec("seed_oss", "tiny", ["st"], "F32", build_seed_oss, std_backends),
        CaseSpec("olmo2", "tiny", ["st"], "F32", build_olmo2, std_backends),
        CaseSpec("olmo3", "tiny", ["st"], "F32", build_olmo3, std_backends),
        CaseSpec("ernie4_5_moe", "tiny", ["st"], "F32", build_ernie4_5_moe, std_backends),
        CaseSpec("smollm3", "tiny", ["st"], "F32", build_smollm3, std_backends),
        # --- 2026 Wave B architectures (sinks, chunked attn, iRoPE, MoE biases/QuickGELU-GLU/input-scale) ---
        CaseSpec("gpt_oss", "tiny", ["st"], "F32", build_gpt_oss, cuda_backends),
        CaseSpec("mimo_v2_flash", "tiny", ["st"], "F32", build_mimo_v2_flash, cuda_backends),
        CaseSpec("smollm3_nope", "tiny", ["st"], "F32", lambda: build_nope_schedule("smollm3"), std_backends),
        CaseSpec("llama4_nope", "tiny", ["st"], "F32", lambda: build_nope_schedule("llama4"), cuda_backends),
        CaseSpec("llama4_mask", "tiny", ["st"], "F32", lambda: build_nope_schedule("llama4", True), cuda_backends),
        CaseSpec("llama4", "tiny", ["st"], "F32", build_llama4, cuda_backends),
        # --- 2026 Wave C architectures (DSA Lightning Indexer + MLA) ---
        CaseSpec("deepseek_v32", "tiny", ["st"], "F32", build_deepseek_v32, cuda_backends),
        CaseSpec("glm_moe_dsa", "tiny", ["st"], "F32", build_glm_moe_dsa, cuda_backends),
        # --- 2026 Wave E architecture (KDA channel-gated linear attention + NoPE MLA + MoE) ---
        CaseSpec("kimi_linear", "tiny", ["st"], "F32", build_kimi_linear, cuda_backends),
        # --- 2026 Wave D architecture (DeepSeek-V4: mHC + Sliding/HCA/CSA + Shared K=V MQA + Hash-MoE) ---
        CaseSpec("deepseek_v4", "tiny", ["st"], "F32", build_deepseek_v4, [("cuda-eager", "cuda", ["--no-graph"])]),
        # --- Real HF checkpoint wire-layout cases (native MXFP4/FP8+E8M0/multimodal prefixes/real tensor names) ---
        CaseSpec("gpt_oss_mxfp4", "real_layout", ["st"], "MXFP4", build_gpt_oss_mxfp4, cuda_backends, max_kl_tol=1e-3, min_cos_tol=0.999),
        CaseSpec("llama4_mm", "real_layout", ["st"], "BF16", build_llama4_mm, cuda_backends, max_kl_tol=1e-3, min_cos_tol=0.999),
        CaseSpec("kimi_linear_real", "real_layout", ["st"], "F32", build_kimi_linear_real, cuda_backends),
        CaseSpec("mimo_v2_flash_fp8", "real_layout", ["st"], "F8_E4M3", build_mimo_v2_flash_fp8, cuda_backends, max_kl_tol=1e-3, min_cos_tol=0.999),
        CaseSpec("ernie4_5_real", "real_layout", ["st"], "F32", build_ernie4_5_real, std_backends),
        CaseSpec("deepseek_v4_real", "real_layout", ["st"], "MXFP4", build_deepseek_v4_real, [("cuda-eager", "cuda", ["--no-graph"])], max_kl_tol=1e-3, min_cos_tol=0.999),
        # --- Real-dimension few-layer cases (head_dim=128, hidden=1024, quant/KV/offload kernels) ---
        CaseSpec(
            "llama_rd_q8_0", "realdim", ["gguf"], "Q8_0",
            lambda: build_llama(True, False, "Q8_0"),
            [
                ("cuda-eager-f16kv", "cuda", ["--no-graph", "--kv-dtype", "f16"]),
                ("cuda-graph-f16kv", "cuda", ["--graph", "--kv-dtype", "f16"]),
                ("cuda-graph-q8kv", "cuda", ["--graph", "--kv-dtype", "q8_0"]),
                ("cuda-graph-nvfp4kv", "cuda", ["--graph", "--kv-dtype", "nvfp4"]),
                ("vulkan", "vulkan", []),
            ],
            max_kl_tol=5e-3, min_cos_tol=0.995,
        ),
        CaseSpec(
            "llama_rd_q4_0", "realdim", ["gguf"], "Q4_0",
            lambda: build_llama(True, False, "Q4_0"),
            [
                ("cuda-eager", "cuda", ["--no-graph", "--kv-dtype", "f16"]),
                ("cuda-graph", "cuda", ["--graph", "--kv-dtype", "f16"]),
                ("vulkan", "vulkan", []),
            ],
            max_kl_tol=5e-3, min_cos_tol=0.995,
        ),
        CaseSpec(
            "qwen3_rd_bf16", "realdim", ["st"], "BF16",
            lambda: build_qwen3(True),
            [
                ("cuda-eager", "cuda", ["--no-graph", "--kv-dtype", "bf16"]),
                ("cuda-graph", "cuda", ["--graph", "--kv-dtype", "bf16"]),
                ("vulkan", "vulkan", []),
            ],
            max_kl_tol=5e-3, min_cos_tol=0.995,
        ),
        CaseSpec(
            "qwen3_moe_rd_q8_0", "realdim", ["gguf"], "Q8_0",
            lambda: build_qwen3_moe(True, "Q8_0"),
            [
                ("cuda-allgpu", "cuda", ["--no-graph", "--kv-dtype", "f16"]),
                ("cuda-offload2", "cuda", ["--no-graph", "--kv-dtype", "f16", "--moe-gpu-experts", "2"]),
                ("vulkan", "vulkan", []),
            ],
            max_kl_tol=5e-3, min_cos_tol=0.995,
        ),
        CaseSpec(
            "gemma3_rd_f16", "realdim", ["gguf"], "F16",
            lambda: build_gemma3(True, "F16"),
            [
                ("cuda-eager", "cuda", ["--no-graph", "--kv-dtype", "f16"]),
                ("cuda-graph", "cuda", ["--graph", "--kv-dtype", "f16"]),
                ("vulkan", "vulkan", []),
            ],
            max_kl_tol=5e-3, min_cos_tol=0.995,
        ),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="FusionRT HF-Transformers differential math verifier")
    ap.add_argument("--exe", default="build/next/wg/fusionrt.exe", help="Path to fusionrt executable")
    ap.add_argument("--scale", choices=["tiny", "realdim", "real_layout", "all"], default="tiny")
    ap.add_argument("--cases", default="", help="Comma-separated case names filter")
    ap.add_argument("--formats", default="gguf,st", help="Comma-separated formats filter (gguf,st)")
    ap.add_argument("--backends", default="", help="Comma-separated backend label substrings filter")
    ap.add_argument("--check-gguf-shards", action="store_true",
                    help="Select only GGUF cases and compare each with the same weights in three shards")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print(f"ERROR: fusionrt executable not found at {exe}", file=sys.stderr)
        return 2

    vk_icd = discover_vk_icd()
    case_filter = {c.strip() for c in args.cases.split(",") if c.strip()}
    fmt_filter = {f.strip() for f in args.formats.split(",") if f.strip()}
    if args.check_gguf_shards:
        fmt_filter &= {"gguf"}
    be_filter = [b.strip() for b in args.backends.split(",") if b.strip()]

    # Resolve the full selection before building any reference weights.
    cases = []
    for spec in make_cases():
        if args.scale != "all" and spec.scale != args.scale:
            continue
        if case_filter and spec.name not in case_filter:
            continue
        spec.formats = [fmt for fmt in spec.formats if fmt in fmt_filter]
        if be_filter:
            spec.backends = [
                entry for entry in spec.backends
                if any(f in entry[0] or f == entry[1] for f in be_filter)
            ]
        if spec.formats and spec.backends:
            cases.append(spec)
    missing = case_filter - {spec.name for spec in cases}
    if missing:
        ap.error(f"No runs selected for {', '.join(sorted(missing))}. "
                 f"Check case names, --scale (currently {args.scale}), --formats and --backends.")
    if not cases:
        ap.error("No runs selected. Check --scale, --formats and --backends.")

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="fusionrt_verify_") as tmp_str:
        tmp = Path(tmp_str)
        for spec in cases:
            try:
                built = spec.builder()
            except Exception as e:
                print(f"[BUILD_ERR] {spec.name}: {e}")
                results.append({"case": spec.name, "status": "BUILD_ERR", "error": str(e)})
                continue

            model: torch.nn.Module = built["model"]
            tokens: list[int] = built["tokens"]
            wdt: str = built.get("weight_dtype", spec.weight_dtype)

            # Tiny models require FP64 logits. Quantized cases also use a dequantized-weight reference.
            try:
                ref_fp = run_hf_reference(model, tokens, use_fp64=(spec.scale == "tiny"))
                ref_dq = None
                if wdt in ("Q8_0", "Q4_0", "F16", "BF16") and "st_saver" not in built:
                    dq_model = apply_quant_roundtrip_to_model(model, wdt)
                    ref_dq = run_hf_reference(dq_model, tokens, use_fp64=False)
                    quant_err = compare_logits(ref_fp, ref_dq)
                else:
                    quant_err = None
            except Exception as e:
                print(f"[REF_ERR]   {spec.name}: {e}")
                results.append({"case": spec.name, "status": "BUILD_ERR", "error": f"ref: {e}"})
                continue

            for fmt in spec.formats:
                if fmt == "gguf":
                    model_path = tmp / f"{spec.name}.gguf"
                    write_gguf_v3(model_path, built["gguf_meta"], built["gguf_tensors"])
                    if args.check_gguf_shards:
                        split_path = write_split_gguf(model_path, built["gguf_meta"], built["gguf_tensors"])
                elif fmt == "st":
                    if "st_saver" in built:
                        model_path = built["st_saver"](tmp / f"{spec.name}_st")
                    else:
                        model_path = _save_st_case(
                            tmp / f"{spec.name}_st", model,
                            st_dtype=built.get("st_dtype", torch.float32),
                        )
                else:
                    continue

                for be_label, backend, extra in spec.backends:
                    meta, got, err = run_fusionrt_eval_logits(exe, model_path, tokens, backend, extra, vk_icd)
                    rec: dict[str, Any] = {
                        "case": spec.name, "scale": spec.scale, "fmt": fmt,
                        "weight_dtype": wdt, "backend": be_label,
                    }
                    if err or got is None or meta is None:
                        rec["status"] = "LOAD_ERR"
                        rec["error"] = err
                        print(f"[LOAD_ERR] {spec.name:18s} {fmt:4s} {be_label:18s} | {err}")
                        results.append(rec)
                        continue

                    # Compare against dequantized-weight ref (isolates engine math!) when quantized
                    cmp_target = ref_dq if (ref_dq is not None and fmt == "gguf") else (
                        ref_dq if (ref_dq is not None and built.get("st_dtype") == torch.bfloat16) else ref_fp
                    )
                    try:
                        if args.check_gguf_shards:
                            split_meta, split_logits, error = run_fusionrt_eval_logits(
                                exe, split_path, tokens, backend, extra, vk_icd)
                            if error or split_meta is None or split_logits is None:
                                raise ValueError(f"Split GGUF evaluation failed: {error}")
                            check_shard_parity(meta, got, split_meta, split_logits)
                            rec["gguf_shard_parity"] = True
                        m_eng = compare_logits(cmp_target, got)
                        m_fp = compare_logits(ref_fp, got) if cmp_target is not ref_fp else m_eng
                    except ValueError as exc:
                        rec.update(status="FAIL", error=str(exc))
                        print(f"[FAIL]     {spec.name:18s} {fmt:4s} {be_label:18s} | {exc}")
                        results.append(rec)
                        continue

                    # Relax tolerance slightly for low-bit KV cache (q8_0 / nvfp4)
                    low_bit_kv = "--kv-dtype" in extra and meta["kv_dtype"] in ("NVFP4", "Q8_0")
                    kl_tol = 0.08 if low_bit_kv else spec.max_kl_tol
                    cos_tol = 0.98 if low_bit_kv else spec.min_cos_tol
                    pf_cos = meta["prefill_vs_step_cos"]
                    kv_cos = meta["kv_reuse_cos"] if len(tokens) >= 2 else None
                    ok = (
                        m_eng["min_cos"] >= cos_tol
                        and m_eng["max_kl"] <= kl_tol
                        and pf_cos >= cos_tol
                        and (kv_cos is None or kv_cos >= cos_tol)
                    )
                    rec.update({
                        "status": "PASS" if ok else "FAIL",
                        "eng_max_abs": m_eng["max_abs"],
                        "eng_cos": m_eng["min_cos"],
                        "eng_kl": m_eng["max_kl"],
                        "eng_top1": m_eng["top1"],
                        "fp_cos": m_fp["min_cos"],
                        "fp_kl": m_fp["max_kl"],
                        "pf_cos": pf_cos,
                        "kv_cos": kv_cos,
                        "kv_dtype": meta.get("kv_dtype", ""),
                    })
                    if quant_err is not None:
                        rec["quant_only_kl"] = quant_err["max_kl"]
                    tag = "PASS" if ok else "FAIL"
                    kv_text = f"{kv_cos:.5f}" if kv_cos is not None else "n/a"
                    extra_q = f" (fp_kl={m_fp['max_kl']:.2e}, q_kl={quant_err['max_kl']:.2e})" if quant_err else ""
                    print(
                        f"[{tag:4s}]     {spec.name:18s} {fmt:4s} {be_label:18s} | "
                        f"top1={m_eng['top1']} cos={m_eng['min_cos']:.6f} kl={m_eng['max_kl']:.2e} "
                        f"max={m_eng['max_abs']:.2e} pf={pf_cos:.5f} kv={kv_text}{extra_q}"
                    )
                    results.append(rec)

    elapsed = time.perf_counter() - t0
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    lerr = sum(1 for r in results if r["status"] == "LOAD_ERR")
    berr = sum(1 for r in results if r["status"] == "BUILD_ERR")
    print(f"\nSummary ({elapsed:.1f}s): total={len(results)} PASS={passed} FAIL={failed} LOAD_ERR={lerr} BUILD_ERR={berr}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if (failed == 0 and lerr == 0 and berr == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
