# FusionRT dashboard

**English** · [简体中文](README.zh-CN.md)

The dashboard shows live requests from any client connected to `fusionrt serve`, including clients that do not stream responses. Switch between active requests, inspect recent requests, or view engine status and memory placement.

## Build and install

Use Node.js 22.18+ with npm. From the repository root:

```sh
cd webui
npm ci
npm run check
npm test
npm run dashboard
```

`npm run build` produces the same files. Copy the entire `build/dashboard/` directory next to the FusionRT executable, including the licenses. For ongoing development, run `npm ci` in `webui/` once and configure CMake with `-DFUSIONRT_BUILD_DASHBOARD=ON`. Building the CLI will also refresh the dashboard, even when the binary is already up to date. The server loads the files at startup. Start or restart `fusionrt serve --model model.gguf` with your own model path. Open [the dashboard](http://127.0.0.1:21493/dashboard) on the default API port. If you set `--port`, use that port in the URL.

An extra read-only loopback port is optional. For example, if 5190 is free, add `--dashboard-port 5190` to the serve command and open `http://127.0.0.1:5190/`. Choose a free port distinct from the API port. See the [CLI guide](../docs/CLI_GUIDE.md) for server options.

## Live telemetry

The page reads `/health` and subscribes to `/v1/telemetry/stream` (server-sent events). The stream reports timing and token counts without prompts, attachments, generated text or reasoning text. A snapshot is available at `/v1/telemetry`.

Expand a request to compare matched prefix tokens with the number of matched tokens that still required recomputation. These counts appear only when the server reports them.

Prefill excludes cached tokens. The ≈ symbol marks progress estimated from completed layers within a batch. Live decode rates count confirmed tokens, including reasoning, over a recent window. Finished requests show backend averages. The dashboard keeps up to 600 samples per phase in this tab. Reloading restores recent summaries, without the live curves.
