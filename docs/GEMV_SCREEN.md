# Screening CUDA decode GEMV kernels

**English** · [简体中文](GEMV_SCREEN.zh-CN.md)

Build the optional probe in a CUDA build with tests and NVRTC enabled.

```sh
cmake --build build --target fusionrt_gemv_screen --config Release
```

Use the resulting executable from the build directory. The example runs a single
Q8_A projection with 248320 outputs and 2048 input columns.

```sh
fusionrt_gemv_screen profile.json Q8_A 248320 2048 head.bin hidden.f32 1 4 > quick.csv
fusionrt_gemv_screen profile.json Q8_A 248320 2048 head.bin hidden.f32 7 16 > repeat.csv
```

The last two numbers are the number of ABBA passes and graph launches per timing
sample. Choose them for the variation you observe. The probe loads one projection
per process. Use the same device profile, weights and activations for every arm.

## Replay inputs

Use a real single-row projection at the entry to `dispatch_linear`. Save the
contiguous device weight bytes in their **runtime** format and the corresponding
FP32 input row before Q8_1 quantization. Copy on the execution stream outside
graph capture and synchronize before writing. Exclude projections requiring an
additional basis transform. Keep both files private in an ignored build directory.
These files are for the probe only. Normal model loading is unchanged.

* The weight file contains exactly N times `row_nbytes(type, K)` bytes, without
  a header. Supported formats are Q4_K, Q4_KA, Q6_K, Q6_A, Q4_A and Q8_A.
* The activation file contains K little-endian FP32 values. K must be a multiple
  of 256 for the decode JIT.
* The probe uses the existing NVRTC cache. Changing the geometry requires no
  rebuild of the engine. A change to the probe source rebuilds its own object
  and executable when the linked libraries are current.

## Reading the CSV

A uses the profile-selected static GEMV. B uses the listed static or JIT launch
geometry. Both consume the same quantized row. The probe checks the complete
output byte for byte before timing. A rejected row has `exact=0` and empty timing
fields. Append `--negative-control` to corrupt one output byte in every candidate
after download. All candidates must then be rejected and the program exits 3.

Each accepted pass reports four CUDA event times in microseconds per launch.
Compare the median of the paired ratios `(a1_us+a2_us)/(b1_us+b2_us)` across
passes. `prepare_ms` includes graph capture and any candidate compilation or cache
load. It is repeated for each pass of the same arm. Quantization, file access,
and output comparison are outside the timed region.

Check the static arm matching the baseline for measurement drift. Retest
promising changes with real requests and token parity before changing dispatch.
The probe never changes the engine's selected geometry.
