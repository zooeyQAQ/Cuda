# RTX PRO 5000 72 GB 与 RTX 6000D 84 GB 的 Qwen3.6-35B-A3B-FP8 对照

2026-12-04。两台均使用物理 GPU0。下文以 156 和 ser558 分别标记 PRO 5000 与 6000D。数值数据、GPU-only trace、代码和复测步骤见下方索引。真实审核请求正文、模型响应及内部发流器未进入公开归档。

## 1. 显存带宽实机复核

NVML 的 `nvmlDeviceGetMemoryBusWidth` 与 CUDA 属性查询分别确认两台卡为 384／448 bit。以驱动报告的最高显存时钟折算理论峰值，公式为 `时钟 GHz × 2 × 位宽 / 8`，单位 GB/s（十进制）。结果与显卡规格一致。1,568 GB/s 对应 448 bit 接口按 28 Gbps 每引脚换算，本次 ser558 的驱动最高档折算为 24.962 Gbps。

| 指标 | 156 PRO 5000 | ser558 6000D | 6000D 相对 156 |
|---|---:|---:|---:|
| 显存 | 72 GB GDDR7 | 84 GB GDDR7 | |
| 实机接口位宽 | 384 bit | 448 bit | |
| 驱动最高显存时钟 | 14,001 MHz | 12,481 MHz | |
| **理论峰值** | **1,344.096 GB/s** | **1,397.872 GB/s** | **+4.0%** |
| 初测 D2D，读写合计 | 1,108.16 GB/s | 1,279.56 GB/s | +15.5% |
| 复测 D2D，全 1 字节 | 1,107.58 GB/s | 1,281.19 GB/s | +15.7% |
| 复测 D2D，随机字节 | 1,107.96 GB/s | 1,279.90 GB/s | +15.5% |

复测每种输入各测三轮，交错顺序，取三轮中位数。P5000 计时窗口的活跃显存时钟采样为 13,365 MHz，6000D 为 12,481 MHz。按这两个时钟折算的带宽约为 1,283 和 1,398 GB/s，相差约 9%，仍与特定复制操作的有效吞吐有差别。采样时钟用于解释运行状态，带宽以 CUDA Event 计时计算。

[PRO 5000 规格](https://www.pny.com/en-eu/nvidia-rtx-pro-5000-72gb-blackwell) · [6000D 规格](https://www.hpe.com/psnow/generateDDS/NVIDIA%20RTX%20PRO%206000D%2084GB%20PCIe%20Accelerator%20for%20HPE%20data%20sheet-PSN1014927525HKEN.pdf?cc=HK&lc=EN&oid=1014927525) · [CUDA 带宽计算](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#theoretical-bandwidth-calculation) · [156 复测](data/components/156/d2d-recheck.json) · [6000D 复测](data/components/ser558/d2d-recheck.json)

## 2. 35B FP8 端到端性能

同一 Qwen3.6-35B-A3B-FP8、本机回环、零附加 RTT、真实审核输入、输出上限 103、关闭思考、TP1、Radix Cache。稳态窗口 75 秒。表中 QPS 按完成时刻统计。

| 场景 | 156 | 6000D | 6000D 相对 156 |
|---|---:|---:|---:|
| C1，两边运行上限 57 | 1.87 | 1.84 | −1.6% |
| C128，原上限 41／57 | 15.68 | 19.35 | +23.4% |
| C128，两边运行上限 41 | 15.68 | 15.85 | +1.1% |
| C128，两边运行上限 57 | 18.72 | 19.35 | +3.35% |

容量拉齐后，C128 的差距明显缩小。真实审核 C128 trace 各取 22 个 BS57、平均 KV 长度约 1,664 的步骤。6000D 的整步 GPU 中位数为 22.400 ms，156 为 22.744 ms。主要差项是 GDN 递推 **5.117 → 4.197 ms/步**。同一批次中，156 的 MoE 专家 GEMM 和 CUTLASS GEMM 更快。

在固定形状的独立 Prefill BS4 测试中，4,624 个新 token 的整步为 137.51／126.00 ms，最大差项为 FP8 MoE 专家 GEMM。使用 256 专家、Top-8、固定均匀路由的合成专家组件复放后，结果为 1.225／1.236 ms。这将服务内的差距定位到了 MoE，同时留下真实专家分布和相邻算子运行历史的影响。

## 3. GDN 状态访存组件

同一个 Triton packed decode kernel，BS57，匹配 QKV、gate、slot 和 launch。两张卡只改变连续 replay 是复用同一份状态，还是轮换八份状态。每个配置统计九组 CUDA Event 样本。

| 配置 | 156（µs/层） | 6000D（µs/层） |
|---|---:|---:|
| BF16，复用状态 | 27.14 | 26.30 |
| BF16，轮换八份 | 107.74 | 92.96 |
| FP32，轮换八份 | 216.49 | 187.61 |

轮换 FP32 状态的优势约为 29 µs/层，按 30 层为 **0.87 ms/步**，与真实流量中约 **0.92 ms/步** 同量级。组件记录逻辑读写量，物理 DRAM 字节量受缓存、布局和缓存策略影响。

两卡同用 BF16 状态进行 FlashInfer GDN A/B 时，156 的 C128 为 21.17 → 20.90 QPS，6000D 为 21.97 → 22.77 QPS。每个后端仅一个 30 秒稳态窗口。两个固定 BS57 的 GDN 分项均略慢，6000D 的单次端到端改善无法归给大批 GDN 加速。两卡各有 4/6 条合成输出完全一致，随机合成请求上的 token 分歧另行记录。

## 历史性能基线

此前的 Qwen3-4B BF16 本机对照中，156 和 ser558 在 60/C1 为 53.96／54.46 QPS，在 60/C16 为 277.11／213.55 QPS，在 1024/C32 为 24.18／17.33 QPS。历史固定批以及 Chat C16 的配对 trace 使用 156 和另一台 6000D（ser552）。早期的 Qwen3.6-35B FP8 合成回放也随历史数据归档。

[历史端到端数据、Prefill 算子汇总和 8 份 GPU-only trace](history/README.md)

## 归档索引

| 内容 | 入口 |
|---|---|
| 测试矩阵、发流和采集步骤 | [METHOD.md](METHOD.md) |
| 历史 4B 和早期 35B 对照 | [历史归档](history/) |
| 同容量 C1/C8/C64/C128 全量统计 | [capacity-41-57.json](data/capacity-41-57.json) |
| 89、103 token 上限与 RTT 校准 | [RTT 回放](data/rtt-replay/) |
| 实际审核 C1、C128 的 GPU-only trace、逐步与对照 JSON | [真实负载 profile](data/real-profile/) |
| 固定 Prefill 和 Decode 的 GPU-only trace、计数及对照 JSON | [固定形状 profile](data/fixed-profile/) |
| BF16-state Triton/FlashInfer A/B 指标与结果 | [GDN 后端 A/B](data/gdn-backend-ab/) |
| GDN、MoE、D2D 组件样本 | [组件指标](data/components/) |
| 运行、抓取和复算脚本 | [scripts](scripts/) |
