# FusionRT WebUI

Desktop model launcher and chat UI for FusionRT. The launcher serves the built
Svelte assets and runs one local `fusionrt serve` worker. The worker can be
replaced when changing models or launch parameters. The launcher address stays
fixed.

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
