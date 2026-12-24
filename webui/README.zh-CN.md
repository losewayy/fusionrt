# FusionRT 仪表盘

[English](README.md) · **简体中文**

仪表盘显示连接到 `fusionrt serve` 的所有客户端的请求，包括非流式请求。可以切换正在执行的请求、查看最近的请求、检查引擎状态和内存分配。

## 构建与安装

需要 Node.js 22.18 或更高版本及 npm。从仓库根目录开始：

```sh
cd webui
npm ci
npm run check
npm test
npm run dashboard
```

`npm run build` 会生成相同的文件。把 `webui/build/dashboard/` 整个目录（含许可证）复制到 FusionRT 可执行文件旁。日常开发也可以在 `webui/` 中运行一次 `npm ci`，然后配置 CMake 时加 `-DFUSIONRT_BUILD_DASHBOARD=ON`。之后每次构建 CLI 都会刷新仪表盘，即使程序本身没有变化。

服务在启动时加载页面。将 `model.gguf` 换成实际模型路径，运行 `fusionrt serve --model model.gguf` 或重启已有服务。默认访问 [本机仪表盘](http://127.0.0.1:21493/dashboard)。若指定了 `--port`，请把网址改成对应端口。

默认无需额外端口。如需单独的本机只读入口，可选择一个与 API 不同的空闲端口。例如，5190 空闲时，可加 `--dashboard-port 5190`，再打开 `http://127.0.0.1:5190/`。更多选项见 [CLI 指南](../docs/CLI_GUIDE.zh-CN.md)。

## 实时指标

页面读取 `/health`，通过服务器发送事件（SSE）订阅 `/v1/telemetry/stream`。事件包含耗时和词元数，不含提示词、附件、生成正文或思考文本。`/v1/telemetry` 提供当前快照。

展开请求可比较匹配前缀的词元数和其中仍需重新计算的词元数。仅当服务报告这些指标时才显示。

预填量不计入已复用的词元。≈ 表示根据当前批次已完成的层数估算进度。实时解码速度统计最近一段时间内已确认的词元，包括思考词元；请求结束后显示后端记录的平均速度。当前标签页为每个阶段保留最多 600 个采样点。刷新后可恢复近期摘要，实时曲线不会恢复。
