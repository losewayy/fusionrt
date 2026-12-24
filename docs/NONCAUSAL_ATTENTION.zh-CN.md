# `fusionrt_ops` 非因果注意力

[English](NONCAUSAL_ATTENTION.md) · **简体中文**

链接静态目标 `fusionrt_ops`，并包含 [`fusionrt/ops.h`](../include/fusionrt/ops.h)。`_v1` 符号使用 C ABI，头文件不依赖 CUDA 或 C++。设置 `FUSIONRT_BUILD_OPS_ONLY=ON` 可以单独构建该库，跳过运行时、命令行和 Vulkan 后端。

其他语言的绑定可先调用 `fusionrt_ops_attention_layout_v1`，核对描述符和步长结构的大小、字段偏移及枚举值。`fusionrt_attention_bench` 库为 `ctypes` 调用方提供对应的布局查询和带版本号的入口。

## 接入步骤

1. 调用 `fusionrt_ops_attention_capabilities_v1(device, &caps)`，检查目标模式对应的标志位。CUDA 构建必须包含当前设备的内核镜像（`sm_80` 或更新架构）。纯 CPU 构建不支持任何模式。
2. 按 Q、K、V 和预分配输出的**逻辑**形状 `[B,H,L,D]` 与以元素计的步长填写 `fusionrt_ops_attention_desc_v1`。Q 和输出的长度是 `Lq`，K 和 V 的长度是 `Lkv`。连续 BHLD 张量的步长为 `(H*L*D, L*D, D)`，BLHD 存储转置得到的 BHLD 视图用 `(L*H*D, D, H*D)`。四个张量的布局可以不同，但 `stride(-1)` 必须为 1，地址须按 16 字节对齐，数据类型须统一为 FP16 或 BF16，`D` 为 64 或 128。
3. 用 `fusionrt_ops_attention_workspace_bytes_v1` 查询调用方应分配的 CUDA 临时空间。`NATIVE` 无需临时空间，`INT8_QK` 需要 `B*H*(Lq + Lkv)*(D + 4)` 字节来存放打包后的 Q/K 行及其 FP32 缩放因子。`scale` 为零时使用 `1/sqrt(D)`。
4. 将当前选定设备的当前流传给 `fusionrt_ops_attention_noncausal_v1`。该函数仅将计算和所需的量化操作入队。输出与临时空间不可重叠，所有缓冲区都要保留至执行结束。支持 CUDA Graph 捕获。遇到掩码、dropout、分组查询注意力（头数不同）、其他类型或维度、布局不兼容时，框架绑定应调用已有实现，避免为适配本算子复制张量。

原生内核用 `mma.sync` 计算 QK 和 PV，用 FP32 累加并在线计算 softmax，借助 `cp.async` 在共享内存中双缓冲 K/V，无需分配 `Lq × Lkv` 分数矩阵。可选的 INT8 模式逐行对称量化 Q 和 K，在 softmax 前反量化 INT32 点积。V、PV 使用的概率片段和最终输出仍为原来的 16 位格式。两种模式均不保证与 FP32 softmax 或其他归约顺序逐位一致。

## 实验模式：INT8 QK + FP8 PV

`fusionrt_ops_attention_*_v2` 复用 v1 描述符，新增 `FUSIONRT_OPS_ATTENTION_INT8_QK_FP8_PV`。入队前查询 v2 能力位和临时空间大小。v1 入口保留原有模式及能力位。v2 布局查询在原有条目后追加新枚举和标志位。此模式需要 CUDA 12.8 或更高版本和 SM 120 内核镜像。

Q/K 沿用 v1 逐行 INT8 量化。V 按头计算缩放因子，以转置的 E4M3 格式打包。每个分块中未归一化的 softmax 权重先乘以 448，再舍入到 E4M3。在线 softmax 的最大值和权重和、PV 累加及最终还原缩放均使用 FP32。评估时确保 Q/K/V 均为有限值。某个头中的离群值可能让较小的 V 元素舍入到零，较小的相对概率权重也可能归零。更改默认模式前应分别检查合成输入的误差和真实流程的质量。

将 INT8 Q/K 临时空间按 16 字节对齐后，额外分配 `B*H*(D*round_up(Lkv, 32) + 4)` 字节。下方 22K 和 8K 用例分别增加约 150.5 MiB 和 15.6 MiB。打包与 V 归约在调用方的流上执行，已计入 `--fp8-pv` 耗时。

## 复现实测

在 VS 2026 x64 Build Tools 命令行中运行（MSVC 19.51、CUDA 13.4、Ninja）：

```bat
cmake -S . -B build/attention -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DFUSIONRT_BUILD_ATTENTION_BENCH=ON
cmake --build build/attention
ctest --test-dir build/attention --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 build\attention\fusionrt_attention_tests.exe
python scripts\bench_attention_noncausal.py build\attention\fusionrt_attention_bench.dll
```

测试 DLL 仅为静态库提供 ctypes 绑定。各后端使用同一种子生成的正态分布 Q/K/V，按 BLHD 存储并以 BHLD 视图读取。测试轮换后端顺序，报告同步后实际耗时和 CUDA 事件耗时的中位数，以及有效吞吐 `(4·B·H·Lq·Lkv·D) / wall_time` TFLOP/s。INT8 每次均计入 Q/K 量化。误差以关闭 TF32 的分块 FP32 实现为参考，比较完整输出。结果只反映算子性能，不能代表 ComfyUI 整步耗时或视频质量。

## RTX 5070 Ti Laptop GPU (`sm_120`)

Windows WDDM，CUDA Toolkit 13.4.59，驱动 621.24。ComfyUI 虚拟环境中的 PyTorch `2.11.0+cu130` 在两组形状下均选择 `EFFICIENT_ATTENTION`，Flash SDPA 后端不可用。测试参数为 `--warmup 1 --samples 2`。

| 形状 (B,H,L,D) | 后端 | 实际耗时 ms | CUDA ms | 有效 TFLOP/s（实际耗时） | 相对 L2 | 最大绝对误差 | 余弦相似度 |
|---|---|---:|---:|---:|---:|---:|---:|
| (1,56,22000,128) BF16 | PyTorch SDPA | 653.437 | 652.966 | 21.237 | 0.00231072793 | 0.000471934676 | 0.999997339 |
| | FusionRT native | 306.758 | 306.510 | 45.238 | 0.00230976108 | 0.000471934676 | 0.999997334 |
| | FusionRT INT8 Q/K | 210.725 | 210.535 | 65.855 | 0.00958809412 | 0.00159463286 | 0.999954048 |
| (1,32,8000,64) FP16 | PyTorch SDPA | 22.544 | 22.078 | 23.256 | 0.000286579991 | 0.0000642836094 | 0.999999969 |
| | FusionRT native | 13.337 | 13.211 | 39.311 | 0.000286144176 | 0.0000642836094 | 0.999999961 |
| | FusionRT INT8 Q/K | 10.043 | 9.920 | 52.205 | 0.00863862555 | 0.00242203474 | 0.999962692 |

另一次纯计时测试（预热两次，采样五次）中，两组形状的后端排名均未变。在该环境下，符合条件的无掩码注意力默认推荐原生模式。INT8 Q/K 在两组实测中最快，余弦相似度均超过 0.995。确认模型质量及可用临时空间（分别为 310.18 MiB 和 33.20 MiB）后再手动启用。能力位只说明支持情况，不能预测其他形状或 GPU 上的速度。

CUDA + Vulkan 构建初测后，待 WDDM 显存余量恢复再重跑 CUDA Graph 套件，合计通过 102 项 CTest。注意力测试的 Compute Sanitizer 检查中，memcheck 错误和 racecheck 风险均为零。

### 同一块 GPU 上的 INT8 QK + FP8 PV 实验

两个路径使用同一构建，参数为 `--fp8-pv --warmup 2 --samples 5`：

| 合成形状 | INT8 QK CUDA ms | INT8 QK + FP8 PV CUDA ms | 加速比 | FP8 PV 相对 L2 | FP8 PV 余弦相似度 |
|---|---:|---:|---:|---:|---:|
| (1,56,22000,128) BF16 | 213.322 | 166.979 | 1.28× | 0.03822 | 0.999269 |
| (1,32,8000,64) FP16 | 9.281 | 8.553 | 1.09× | 0.03759 | 0.999293 |

以上仅测量注意力算子。在完成视频质量、端到端速度和显存余量验证前，FP8 PV 保持手动启用。
