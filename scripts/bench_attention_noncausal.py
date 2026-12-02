#!/usr/bin/env python3
"""Benchmark fusionrt_ops against PyTorch's default CUDA SDPA on identical Q/K/V.

Build with -DFUSIONRT_BUILD_ATTENTION_BENCH=ON and pass the resulting shared library.
Timings include input quantization, excluding allocation of caller-owned buffers.
"""

import argparse
import ctypes as C
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F


class Strides(C.Structure):
    _fields_ = [(axis, C.c_int64) for axis in ("batch", "head", "row")]


class Descriptor(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in
                ("batch", "heads", "query_len", "kv_len", "head_dim", "dtype", "precision")] + [
                    ("scale", C.c_float), *((name, Strides) for name in ("q", "k", "v", "out"))]


def load_shim(path, fp8_pv=False):
    dll_dirs = []
    if os.name == "nt" and (cuda_path := os.environ.get("CUDA_PATH")):
        for name in ("bin/x64", "bin"):
            directory = Path(cuda_path) / name
            if directory.is_dir():
                dll_dirs.append(os.add_dll_directory(str(directory)))
    try:
        lib = C.CDLL(str(path.resolve(strict=True)))
    finally:
        for directory in dll_dirs:
            directory.close()
    for version in ("", "_v2") if fp8_pv else ("",):
        workspace = getattr(lib, f"bench_workspace{version}")
        enqueue = getattr(lib, f"bench_attention{version}")
        workspace.argtypes = (C.POINTER(Descriptor), C.POINTER(C.c_size_t))
        workspace.restype = C.c_int
        enqueue.argtypes = (C.POINTER(Descriptor), *([C.c_void_p] * 5), C.c_size_t, C.c_void_p)
        enqueue.restype = C.c_int
    if fp8_pv:
        caps = C.c_uint32()
        lib.bench_attention_capabilities_v2.argtypes = (C.c_int, C.POINTER(C.c_uint32))
        lib.bench_attention_capabilities_v2.restype = C.c_int
        require_success(lib.bench_attention_capabilities_v2(torch.cuda.current_device(), C.byref(caps)))
        if not caps.value & (1 << 2):
            raise RuntimeError("INT8 Q/K + FP8 P/V is unavailable on this build and device")
    return lib


def require_success(status):
    if status:
        raise RuntimeError(f"fusionrt_ops status {status}")


def fusionrt(lib, q, k, v, scale, mode):
    b, h, l, d = q.shape
    out = torch.empty_like(q)
    desc = Descriptor(b, h, l, k.size(2), d, int(q.dtype == torch.bfloat16), mode, scale,
                      *(Strides(*t.stride()[:3]) for t in (q, k, v, out)))
    size = C.c_size_t()
    workspace_query, enqueue = ((lib.bench_workspace_v2, lib.bench_attention_v2) if mode == 2
                                else (lib.bench_workspace, lib.bench_attention))
    require_success(workspace_query(C.byref(desc), C.byref(size)))
    workspace = torch.empty(size.value, dtype=torch.uint8, device=q.device) if size.value else None
    args = (C.byref(desc), q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
            workspace.data_ptr() if workspace is not None else None, size.value)

    def run():
        require_success(enqueue(*args, torch.cuda.current_stream().cuda_stream))
        return out, workspace

    return run


def errors_against_fp32(q, k, v, scale, outputs):
    # Chunk the query axis so even the 22K case does not materialize H*L*L.
    q, k, v = (x[0].float().contiguous() for x in (q, k, v))
    stats = torch.zeros((len(outputs), 5), device=q.device, dtype=torch.float64)
    for begin in range(0, q.size(1), 128):
        end = begin + 128
        prob = torch.bmm(q[:, begin:end], k.transpose(-1, -2)).mul_(scale).softmax(-1)
        ref = torch.bmm(prob, v)
        ref2 = (ref * ref).sum()
        for i, out in enumerate(outputs):
            got = out[0, :, begin:end].float()
            err = got - ref
            stats[i, :4].add_(torch.stack(((err * err).sum(), ref2, (got * got).sum(), (ref * got).sum())))
            stats[i, 4] = torch.maximum(stats[i, 4], err.abs().amax())
    return [(math.sqrt(err2 / ref2), max_abs, dot / math.sqrt(ref2 * got2))
            for err2, ref2, got2, dot, max_abs in stats.tolist()]


def benchmark_case(lib, h, l, d, dtype, warmup, samples, accuracy, layout, fp8_pv=False):
    rng = torch.Generator(device="cuda").manual_seed(817)
    shape = (1, l, h, d) if layout == "blhd" else (1, h, l, d)
    q, k, v = (torch.randn(shape, device="cuda", dtype=dtype, generator=rng) for _ in range(3))
    if layout == "blhd":
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    scale = 1 / math.sqrt(d)
    backend = torch.nn.attention.SDPBackend(torch._fused_sdp_choice(q, k, v, scale=scale)).name
    print(f"B=1 H={h} Lq=Lkv={l} D={d} {dtype} layout={layout} default SDPA={backend}", flush=True)
    methods = {
        "PyTorch SDPA": lambda: (F.scaled_dot_product_attention(q, k, v, scale=scale), None),
        "FusionRT native": fusionrt(lib, q, k, v, scale, 0),
        "FusionRT INT8 Q/K": fusionrt(lib, q, k, v, scale, 1),
    }
    if fp8_pv:
        methods["FusionRT INT8 Q/K + FP8 P/V"] = fusionrt(lib, q, k, v, scale, 2)
    times = {name: ([], []) for name in methods}
    last = {}
    for _ in range(warmup):
        for name, run in methods.items():
            last[name] = run()[0]
        torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for sample in range(samples):
        # Rotate first place so each backend sees varied boost/thermal state.
        entries = list(methods.items())
        pos = sample % len(entries)
        for name, run in entries[pos:] + entries[:pos]:
            wall_start = time.perf_counter()
            start.record()
            last[name] = run()[0]
            stop.record()
            stop.synchronize()
            times[name][0].append((time.perf_counter() - wall_start) * 1e3)
            times[name][1].append(start.elapsed_time(stop))
    comparisons = errors_against_fp32(q, k, v, scale, [last[m] for m in methods]) if accuracy else [None] * len(methods)
    flops = 4 * h * l * l * d  # Effective QK + PV FLOPs even when Q/K execute as integer ops.
    print("| Backend | Wall ms | CUDA ms | Effective TFLOP/s (wall) | rel L2 | max abs | cosine |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for (name, (wall, event)), metrics in zip(times.items(), comparisons):
        ms = statistics.median(wall)
        err = " | ".join(f"{x:.9g}" for x in metrics) if metrics is not None else "— | — | —"
        print(f"| {name} | {ms:.3f} | {statistics.median(event):.3f} | {flops / (ms * 1e9):.3f} | {err} |")
    print(flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shim", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--layout", choices=("bhld", "blhd"), default="blhd")
    parser.add_argument("--skip-fp32", action="store_true", help="time kernels only (for tuning)")
    parser.add_argument("--fp8-pv", action="store_true", help="include experimental INT8 Q/K + FP8 P/V")
    args = parser.parse_args()
    if args.warmup < 0 or args.samples <= 0:
        parser.error("require warmup >= 0 and samples > 0")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    print(f"PyTorch {torch.__version__} / CUDA {torch.version.cuda} / {torch.cuda.get_device_name()} "
          f"{torch.cuda.get_device_capability()}; {args.warmup} warmups, {args.samples} timed samples", flush=True)
    lib = load_shim(args.shim, args.fp8_pv)
    for case in ((56, 22000, 128, torch.bfloat16), (32, 8000, 64, torch.float16)):
        benchmark_case(lib, *case, args.warmup, args.samples, not args.skip_fp32, args.layout, args.fp8_pv)


if __name__ == "__main__":
    main()
