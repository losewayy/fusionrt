# Non-causal attention in `fusionrt_ops`

**English** · [简体中文](NONCAUSAL_ATTENTION.zh-CN.md)

Link the `fusionrt_ops` static target and include [`fusionrt/ops.h`](../include/fusionrt/ops.h). The `_v1` symbols are a C ABI and the header does not require CUDA or C++. `FUSIONRT_BUILD_OPS_ONLY=ON` builds the library without the runtime, CLI, or Vulkan backend.

Foreign-function bindings can call `fusionrt_ops_attention_layout_v1` to check descriptor and stride sizes, field offsets, and enum values before launching. The `fusionrt_attention_bench` library exposes the corresponding probe and versioned entry points for `ctypes` clients.

## Integration

1. Query `fusionrt_ops_attention_capabilities_v1(device, &caps)`. Test the bit for the requested mode. The CUDA build needs an image for the active device (`sm_80` or later); a CPU-only build reports no modes.
2. Fill `fusionrt_ops_attention_desc_v1` from the **logical** `[B,H,L,D]` sizes and element strides of Q, K, V, and the preallocated output. Q and output have length `Lq`; K and V have length `Lkv`. For a contiguous BHLD tensor, strides are `(H*L*D, L*D, D)`. For a BHLD view made by transposing BLHD storage, use `(L*H*D, D, H*D)`. Each tensor can have a different layout. `stride(-1)` must be 1 and addresses must be 16-byte aligned. All four tensors have the same FP16 or BF16 dtype; `D` is 64 or 128.
3. Use `fusionrt_ops_attention_workspace_bytes_v1` to size caller-owned CUDA scratch. `NATIVE` needs none. `INT8_QK` needs `B*H*(Lq + Lkv)*(D + 4)` bytes; this holds packed Q/K rows and their FP32 scales. A zero `scale` selects `1/sqrt(D)`.
4. Pass the guarded device's current stream to `fusionrt_ops_attention_noncausal_v1`. It only enqueues work, including quantization when requested. Keep the output and scratch disjoint and all buffers alive through completion. CUDA Graph capture is supported. A framework binding should route masks, dropout, grouped-query attention (unequal head counts), other dtypes/dimensions and incompatible layouts to its existing attention implementation rather than copying tensors for this operator.

The native kernel uses `mma.sync` for QK and PV, FP32 accumulators and online softmax, and two `cp.async`-buffered shared-memory K/V stages. It never allocates an `Lq × Lkv` score tensor. The opt-in INT8 mode quantizes Q and K symmetrically per row and dequantizes their INT32 dot products before softmax. V, the probability fragments used by PV, and the final output stay in the original 16-bit format. Neither mode promises bitwise equality to an FP32 softmax or to another reduction order.

## Experimental INT8 QK + FP8 PV

`fusionrt_ops_attention_*_v2` reuses the v1 descriptor and adds `FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV`. Query the v2 capability bit and size scratch with the v2 workspace query before enqueueing. The v1 entry points retain their original modes and capability bits. The v2 layout probe appends the new enum and bit to the v1 entries. CUDA 12.8 or later and an SM 120 image are required for this mode.

Q/K retain the v1 rowwise INT8 scheme. V is reduced to a per-head scale and packed as transposed E4M3, and the unnormalized softmax weights in each tile are multiplied by 448 before E4M3 rounding. The online softmax maximum and mass, the PV accumulator and the final unscale use FP32. Keep Q/K/V finite when evaluating this approximation. Head-wide outliers can make much smaller V elements round to zero, and small relative probability weights may also round to zero. Use independent synthetic and workflow-level quality checks before changing a default.

The additional scratch is `B*H*(D*round_up(Lkv, 32) + 4)` bytes after 16-byte alignment of the INT8 Q/K workspace. That adds about 150.5 MiB on the 22K case and 15.6 MiB on the 8K case below. Packing and the V reduction run on the caller's stream and are included in `--fp8-pv` timings.

## Reproduce the measurements

From a VS 2026 x64 Build Tools prompt (MSVC 19.51, CUDA 13.4, Ninja):

```bat
cmake -S . -B build/attention -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DFUSIONRT_BUILD_ATTENTION_BENCH=ON
cmake --build build/attention
ctest --test-dir build/attention --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 build\attention\fusionrt_attention_tests.exe
python scripts\bench_attention_noncausal.py build\attention\fusionrt_attention_bench.dll
```

The benchmark DLL is only a ctypes shim for the static library. The benchmark uses identical seeded normal Q/K/V tensors in BLHD storage viewed as BHLD. It rotates backend order and reports median synchronized wall time, CUDA event time, and effective `(4·B·H·Lq·Lkv·D) / wall_time` TFLOP/s. INT8 timings include Q/K quantization every call. Error metrics compare the full output with a chunked FP32 reference with TF32 disabled. These are operator timings, not full ComfyUI step times or a validation of generated videos.

## RTX 5070 Ti Laptop GPU (`sm_120`)

Windows WDDM, CUDA Toolkit 13.4.59, driver 621.24. PyTorch `2.11.0+cu130` from the ComfyUI venv selected `EFFICIENT_ATTENTION` for both cases; its Flash SDPA backend was unavailable. This run used `--warmup 1 --samples 2`.

| Shape (B,H,L,D) | Backend | Wall ms | CUDA ms | Effective TFLOP/s (wall) | rel L2 | max abs | cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| (1,56,22000,128) BF16 | PyTorch SDPA | 653.437 | 652.966 | 21.237 | 0.00231072793 | 0.000471934676 | 0.999997339 |
| | FusionRT native | 306.758 | 306.510 | 45.238 | 0.00230976108 | 0.000471934676 | 0.999997334 |
| | FusionRT INT8 Q/K | 210.725 | 210.535 | 65.855 | 0.00958809412 | 0.00159463286 | 0.999954048 |
| (1,32,8000,64) FP16 | PyTorch SDPA | 22.544 | 22.078 | 23.256 | 0.000286579991 | 0.0000642836094 | 0.999999969 |
| | FusionRT native | 13.337 | 13.211 | 39.311 | 0.000286144176 | 0.0000642836094 | 0.999999961 |
| | FusionRT INT8 Q/K | 10.043 | 9.920 | 52.205 | 0.00863862555 | 0.00242203474 | 0.999962692 |

A separate timing-only check (two warmups, five samples) preserved the same backend ordering on both shapes. Use native as the default for matching unmasked attention on this setup. INT8 Q/K was the fastest mode in both measured workloads and exceeded 0.995 cosine; offer it as an explicit opt-in after checking model quality and available scratch (310.18 MiB and 33.20 MiB for the two shapes). The capability bits must not be used as a speed heuristic for other shapes or GPUs.

The CUDA + Vulkan build passed all 102 CTest cases across the initial run and a retry of the CUDA Graph suite after WDDM headroom recovered. Compute Sanitizer reported zero memcheck errors and zero racecheck hazards for the attention test.

### INT8 QK + FP8 PV experiment on the same GPU

With `--fp8-pv --warmup 2 --samples 5` on the same GPU and a single build for both paths:

| Synthetic shape | INT8 QK CUDA ms | INT8 QK + FP8 PV CUDA ms | Speedup | FP8 PV rel L2 | FP8 PV cosine |
|---|---:|---:|---:|---:|---:|
| (1,56,22000,128) BF16 | 213.322 | 166.979 | 1.28× | 0.03822 | 0.999269 |
| (1,32,8000,64) FP16 | 9.281 | 8.553 | 1.09× | 0.03759 | 0.999293 |

This result measures Attention only. The FP8 PV path stays opt-in pending video quality, end-to-end speed and memory headroom checks.
