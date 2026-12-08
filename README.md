# FusionRT WebUI

Precision Instrument desktop console, local model launcher, and streaming workbench for [fusionrt](https://github.com/losewayy/fusionrt).

## Overview

`fusionrt-ui` packages a compiled Svelte frontend into a single Go launcher executable (`fusionrt-launcher.exe`). The launcher supervises one local `fusionrt serve` worker at a fixed origin (`http://127.0.0.1:5190/`) and exposes an OpenAI-compatible `/v1` API alongside the browser workspace, restarting the underlying worker seamlessly when switching models or runtime parameters.

## Highlights

- **Precision Instrument UI & Dual Themes**: Clean technical console designed with warm paper light (`#F3F2EC` canvas / `#E84A27` accent) and warm charcoal dark (`#121210` canvas / `#FF5D38` accent) themes.
- **Telemetry / Dashboard**:
  - **Real-Time Oscilloscope**: 500 ms live telemetry waveform (40-sample sliding window) tracking Decode speed, Prefill throughput, and L1/host cache hit rates.
  - **Hardware Envelope**: Displays live VRAM & Expert Residency allocation, host memory & Tier 3 KV/offload headroom, and NVMe/storage streaming bandwidth (`storage_read_256k_gbps`).
  - **Expert Residency Map**: Visualizes per-layer L1 VRAM vs host Tier 2/3 MoE expert placement.
  - **Request Trace Ledger & Runtime Logs**: Per-request latency/throughput ledger synced with live engine diagnostics.
- **Streaming Playground**: Interactive generation console featuring prompt presets (`Quick Test`), context occupancy ring, Live Engine Pulse (`Current Speed`, `TTFT`, `L1 Expert Hit`, `Tokens Emitted`), runtime parameter controls, image attachment support, and reasoning toggle.

## Build & Run

Requires Node.js and Go 1.23+.

```sh
npm ci
npm run check
npm run build
npm run bundle
```

`npm run bundle` compiles the Svelte assets and builds `build/fusionrt-launcher.exe` with the frontend embedded inside. Place `build/fusionrt-launcher.exe` alongside your GPU-enabled `fusionrt.exe` (or point to it with `--engine <path>` / `FUSIONRT_BIN`) and open `http://127.0.0.1:5190/`.

Configure model directories and `inferpeak` calibration profiles under **Settings**, or pass `--models-dir`, `--profile`, `--data-dir`, `--port`, and `--no-browser` directly for automated setups. Browser state (conversations and theme) persists in browser storage, while launcher profiles and verified launch presets persist in your OS user configuration directory.
