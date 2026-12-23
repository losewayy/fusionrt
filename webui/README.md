# FusionRT WebUI

Precision Instrument desktop console, local model launcher, and streaming workbench for [fusionrt](https://github.com/losewayy/fusionrt).

```mermaid
flowchart LR
    UI["Browser Console (:5190)<br/>Telemetry Dashboard · Streaming Playground"] <--> L["fusionrt-launcher.exe (Go)<br/>Single binary · Embedded assets · Auto-restart worker"]
    L <--> W["fusionrt serve<br/>OpenAI-compatible /v1 + live telemetry"]
```

## Key Views

- **Dashboard**: Tracks requests from any client, including non-streaming clients. It shows prefill and decode as they run, queue time, time to first token, cached input and the effective reasoning setting. Switch between active requests or expand one of the last 50 results. Each chart retains up to 120 samples received in this tab. Reloading restores summaries only.
- **Launcher**: Adds model controls, logs and a Playground with images, sampling controls and the reasoning choices advertised by the loaded model. The Playground follows its own request ID when multiple clients are connected.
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

## Dashboard without the launcher

Run `npm run dashboard` (also included in `npm run bundle`). Copy the resulting `build/dashboard/` directory next to the engine executable. Start `fusionrt serve` as usual, then open `/dashboard` on its HTTP port. To use a second read-only loopback port, add `--dashboard-port 5190` and open `http://127.0.0.1:5190/`. Pick a free port distinct from the API and launcher. The page runs in the engine process and requires no separate web server.

The page reads `/health`, plus `/v1/telemetry/stream` (server-sent events). Use `/v1/telemetry` for a snapshot. The stream sends active counters about every 100 ms and summaries when requests finish. It contains no prompts, attachments, generated text or reasoning text. Prefill excludes cached tokens; **≈** marks progress estimated from completed layers within a batch. Decode counts confirmed tokens, including reasoning, over a recent window. Finished requests show backend averages. Draft guesses and network packet counts do not contribute to the live rate.

For headless or automated setups, configure model directories and `inferpeak` profiles in **Settings** or via `--models-dir`, `--profile`, `--data-dir`, `--port`, and `--no-browser`.

## CUDA draft and expert placement

In the model panel, use one slot, leave native MTP on Auto or Off, and paste the absolute path to a matching DFlash 2 checkpoint directory (containing `config.json` and the draft weights). Clear this field to use the MTP setting. The launcher passes `--dflash2` and `--adaptive-draft`; the engine decides when adaptive verification is available. Check the live speculative mode and proposal/acceptance counters on a multi-token request. A draft directory is not a vision projector.

Advanced settings accept an optional per-model MoE heat file (`.fprof`). This is separate from the inferpeak device profile in Settings. Use a profile calibrated for the active GPU and backend. Switching to Vulkan clears CUDA-only paths. An empty draft field keeps existing presets compatible.
