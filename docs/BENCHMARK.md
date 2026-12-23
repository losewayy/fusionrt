# FusionRT 性能验收

固定对照：`main @ 2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01`。以该提交的 [README](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.md) 为历史记录，离线用 `git show 2ad7e6c:README.md`。不要用分支当前指向、最近一次实验或更低的复测值替换。

更新对照前，须在相同测试条件下证明候选版本更快、关键负载无回退，并经项目维护者确认。更新时同步修改本文和[检查脚本](../scripts/check_perf_baseline.py)中的固定提交号。

## 先分清在回答哪个问题

| 问题 | 比较依据 | 不能推出 |
|---|---|---|
| 历史成绩是否复现？ | 原始设备状态、输入、采样、窗口和执行路径下的记录与复测 | 同类题、同样长度就等于原题 |
| 改动有没有回退？ | 固定提交 A 与候选 B，同机串行 A1、B1、B2、A2 | B 快于上个 dev 就超过 A |
| 哪次改动影响了速度？ | 同一负载逐提交二分、单项开关、分段计时、路径证据 | 诊断开关或特殊资源条件可以替代正式成绩 |

固定提交不支持的能力单列。原始输入找不到时写“历史成绩未复现”，可另做同机同题对照。未完成有效对照写“对 main 未验证”。二者可以同时成立。

## 选用例

- **常规解码**：历史 Qwen4 NVFP4 + DFlash 2 的 Code 与 Thinking 是 16K **窗口**、热态 `pinned_l2`、512 输出。贪心和推荐随机采样各自成组。README 未给出完整请求时，不要由成绩反推提示词。
- **常规预填**：256K 窗口中的 16K、64K、128K、256K **输入**分开记。依据实际 token 数预留输出，确认零前缀复用。历史四引擎 JSON 是 7.2K 输出，不能用 2,048 输出替代。
- **长短切换**：同一短输入分别测常规窗口与大窗口，再测长输入、重复、首次切短、再次短请求、长会话回访。记录前缀准备、实际重算、归档 I/O、驻留及端到端耗时。恢复率不能替代绝对速度；缩短的试验不能验证完整长窗。
- **真实任务**：覆盖受影响的格式、后端、分叉、图片、工具、取消与多槽路径。用 [Agent 回放](CLI_GUIDE.md#多轮-agent-缓存回归) 和独立答案判据；先验证任务成功，再比较完成时间。随机输出长度或缓存工作量不同时另报差异，不计算等长提速。

## 采集与复核

1. 用干净的固定提交和相同工具链、构建选项生成 A，保留源码提交、构建日志、二进制 SHA-256。B 同样留档；工作区未提交时记录 HEAD、代码差异和实际二进制哈希。不能把 HEAD 当成未提交候选的唯一身份。
2. 事先锁定非敏感请求或可重建脚本、顺序、模型和草稿权重、采样和思考参数、KV、并发、画像、热度表、预热和缓存策略。哈希能核对输入，不能重建输入。记录功耗档、显示负载、可用显存、内存、实际专家分布和锁页预热状态。出现明显不对称时先查明原因。
3. 单卡串行，按实际执行顺序留存所有样本，含慢样本、失败和回退。用请求 ID 关联日志与遥测；核对草稿历史、提议和接受、图回放、CPU 回退和前缀复用。详见[请求级诊断](CLI_GUIDE.md#请求级前缀复用)。开追踪可能改变切分，关闭后复验。
4. 等工作量下预填速度用实际预填量除以预填耗时；逐词解码从首词之后计，单输出不报解码速度。分别列首字、预填、解码、客户端总耗时和缓存情况。用总量除以总耗时汇总吞吐。不要用主频归一化、恢复比例、峰值或跨任务平均抵消退化。
5. 逐项报告请求成功、所选路径、完整性、可见答案或工具调用、答案正确性、性能可比性。仅有思考或截断不能算任务正确。未评价写明，缺字段不可填零。新增复杂度的纯性能改动还须证明端到端收益稳定且至少为 3%；这不是退化容忍度。

## 任务是否完成，花了多久？

从实际客户端发出首个请求开始，计到取得可用结果为止，包括排队、思考、工具往返和重试。用预先约定的判据验收，例如代码通过指定测试、工具参数正确且执行成功、结构化结果完整且字段正确。保留日用采样、思考预算和缓存策略，报告所有尝试的成功数、总数及耗时。固定词元探针能测引擎吞吐，不能回答用户多久拿到结果。若探针截断，另开同题对照，给双方同样充足的预算并允许自然结束；保留原始记录，历史复现仍按原题原设置验收。

有序 JSON 对象数组可直接离线复核。准备原始请求字节、按题意独立生成的完整答案（UTF-8 非空对象数组），以及每次运行目录中的非流式 `/v1/completions` 响应和 `evidence.json`：

```sh
python -B scripts/check_json_task.py --request build/items.request.json --expected build/items.expected.json build/A1/items.reply.json build/B1/items.reply.json build/B2/items.reply.json build/A2/items.reply.json
python -B -m unittest discover -s tests -p test_json_task.py -v
```

每份证据含唯一 `run_id` 和 `rows`。用文件名中的任务名（例中为 `items`）及原始请求的 `body_sha256` 匹配唯一一行，核对请求 `id`、`phase=completed`、`status`（自然结束为 `completed`，触顶为 `length`）、`prompt_tokens`、`generated_tokens`，计时取客户端 `wall_ms`。建议采集时一并记录原始回复文件的 `reply_sha256`，旧记录缺此字段时无法证明回复文件未被替换。

逐项检查顺序、键序、类型、数字写法和字符串值，忽略字符串外的 JSON 空白。仅完整匹配且自然结束才报 `completion_ms`。截断或违规时只数第一个错误前的完整正确对象，`prefix_objects_per_wall_s` 为该数量除以本次墙钟秒数，多次汇总用总量除以总时间。排版会改变同样词元预算能写多少对象；即使前缀全对，未闭合的数组仍不可交付。退出码 0 表示全部完成，1 表示有截断或错误，2 表示证据不合规。该检查不验证 ABBA 可比性，也不替代下方固定基线检查。

## 固定工作量的离线检查

安装带 `request-replay` 的 [kernprobe](https://github.com/losewayy/kernprobe)，或将其源码根目录加入当前进程的 `PYTHONPATH`。在仓库根目录运行：

```sh
python -B scripts/check_perf_baseline.py --reference-exe build/reference/fusionrt.exe build/a1.json build/b1.json build/b2.json build/a2.json
python -B -m unittest discover -s tests -p test_perf_baseline.py -v
```

四个输入沿用 kernprobe 的请求记录格式。每份文件包括：

- 顶层：唯一 `run_id`、实际 `exe_sha256`、完整 `source_commit`、含预热的 `expected_requests`、`config` 和按顺序排列的 `rows`。A 两次的提交必须等于固定 SHA，程序另算给定 A 二进制的哈希。保留可核对的构建来源；单凭自报提交和文件哈希不能证明源码来源。
- `config`：`model_sha256`、`profile_sha256`、`heat_sha256`、`spec_policy`、`draft_sha256`（无独立草稿填 `none`）、`device`、`kv_dtype`、`max_seq`、`slots`、`warmup_policy`。其他影响运行的设置一并记录，四份必须完全一致。无画像或热度文件时可对明确标注其缺失的配置清单取摘要。
- 每行含 `name`、`body_sha256`、`status`、`generated_tokens`、`spec_active`。第一行 `warmup` 不计时，可省略 `spec_active`，但四轮结束状态和实际生成数须相同。可用 `kernprobe.request_replay.request_row` 从原始请求字节、响应和遥测构造。摘要用小写十六进制。
- 正式行要求 `status=length`、`expected_tokens` 等于实际生成数，补充 `prompt_tokens`、`prefilled_tokens`、`first_token_ms`、`wall_ms`。有预填时提供 `prefill_ms`，多于一词时提供 `decode_ms`。只生成一个词元的预填探针不提供解码成绩。解码计时必须从首词后开始，包含首词的批量生成计时不适用。自然结束、工作量有变的任务另做质量与端到端分析，不伪造字段以通过检查。

退出码 **2** 表示证据缺失或不可比，**1** 表示存在耗时均值上升的阶段，需复测归因，**0** 仅表示该组证据合规且未观察到阶段均值上升。检查不证明统计显著性、答案质量、套件覆盖或历史成绩复现。单独的 `kernprobe request-replay` 核对请求、配置和完成条件；`bench_regression_suite.py` 仅作快筛，`spec_regression_gate.py` 仅作投机诊断，按实测解码速度逐项比较，频率只供解释；缺计时、任务或工作量不一致时不放行。

## 报告格式

首行列固定 SHA、候选 SHA/二进制哈希、负载。每项分列历史值、A1/A2、B1/B2、差值、原始证据、可比性与质量结论。先列退化、未测项和复现障碍，再列收益。原始输入与结果留在受保护的本地目录，不提交模型、私有提示或机器路径。
