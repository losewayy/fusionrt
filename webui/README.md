# FusionRT WebUI

Precision Instrument desktop console, local model launcher, and streaming workbench for [fusionrt](https://github.com/losewayy/fusionrt).

```mermaid
flowchart LR
    UI["Browser Console (:5190)<br/>Telemetry Dashboard · Streaming Playground"] <--> L["fusionrt-launcher.exe (Go)<br/>Single binary · Embedded assets · Auto-restart worker"]
    L <--> W["fusionrt serve<br/>OpenAI-compatible /v1 + live telemetry"]
```

## Key Views

- **Telemetry Dashboard**: Live 500 ms **Oscilloscope** (40-sample Decode, Prefill & Cache Hit traces), **Hardware Envelope** (VRAM, Tier 2/3 host offload & `storage_read_256k_gbps`), **Expert Residency Map** across layers, and **Request Trace Ledger** + **Runtime Logs**.
- **Streaming Playground**: Prompt presets (`Quick Test`), context capacity ring, **Live Engine Pulse** (`Current Speed`, `TTFT`, `L1 Expert Hit`, `Tokens Emitted`), runtime parameter tuning, image input, and reasoning toggle.
- **Calibrated Dual Themes**: Switch cleanly between **Warm Paper Light** (`#F3F2EC` / `#E84A27`) and **Warm Charcoal Dark** (`#121210` / `#FF5D38`).

## Quick Start

Requires Node.js and Go 1.23+.

```sh
cd webui
npm ci
npm run check
npm run bundle
```

`npm run bundle` compiles the Svelte app into `dist/` and builds the single-file launcher at `build/fusionrt-launcher.exe`. Place it alongside `fusionrt.exe` (or pass `--engine <path>` / `FUSIONRT_BIN`) and launch to open `http://127.0.0.1:5190/`.

For headless or automated setups, configure model directories and `inferpeak` profiles in **Settings** or via `--models-dir`, `--profile`, `--data-dir`, `--port`, and `--no-browser`.
