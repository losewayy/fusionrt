# FusionRT WebUI

Precision Instrument desktop console, model launcher, and streaming workbench for FusionRT. The Go launcher serves the embedded Svelte assets and manages one local `fusionrt serve` worker over `http://127.0.0.1:5190/` and `/v1`. The worker can be replaced when changing models or launch parameters while the launcher address stays fixed.

## Interface overview

- **Themes & visual system**: Supports two calibrated themes—warm paper light (`#F3F2EC` canvas / `#E84A27` accent) and warm charcoal dark (`#121210` canvas / `#FF5D38` accent).
- **Telemetry / Dashboard**:
  - **Real-Time Oscilloscope**: Live 500 ms sampling over a 40-sample window tracking Decode speed, Prefill speed, and L1/host cache hit channels.
  - **Hardware Envelope**: Displays VRAM & Expert Residency breakdown, Host Memory & Tier 3 offload/KV metrics, and storage read throughput (`storage_read_256k_gbps`).
  - **Expert Residency Map**: Visualizes L1 VRAM vs L2/host MoE slot residency across layers.
  - **Request Trace Ledger & Runtime Logs**: Per-request telemetry ledger alongside live runtime diagnostics.
- **Playground (Streaming Console)**: Interactive streaming verification with prompt presets (`Quick Test`), context capacity ring, live engine pulse (`Current Speed`, `TTFT`, `L1 Expert Hit`, `Tokens Emitted`), runtime parameter controls, image attachments, and reasoning toggle.

## Build

```sh
npm ci
npm run check
npm run bundle
```

The build needs Node.js and Go 1.23 or newer. On Windows, place
`build/fusionrt-launcher.exe` beside the GPU-enabled `fusionrt.exe` and its
runtime files. Double-click the launcher to open the UI. The browser and engine
are the only external runtimes.

To keep the engine in another directory, use the launcher flag
`--engine <path-to-fusionrt>` or the `FUSIONRT_BIN` environment variable. Add
model directories and an inferpeak profile from **Settings**. The launcher also
accepts `--models-dir`, `--profile`, `--data-dir`, `--port` and `--no-browser`
for local scripts.

The default UI is at `http://127.0.0.1:5190/`. The OpenAI-compatible API is at
`/v1` on the same address. The UI stores conversations and appearance
preferences in that browser. The launcher stores model paths and successful
launch configurations in the operating system’s user configuration directory.
