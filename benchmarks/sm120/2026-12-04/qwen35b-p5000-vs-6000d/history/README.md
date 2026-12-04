# 156 与 6000D 的历史端到端和 trace 对照

## Qwen3-4B BF16，2026-11-27

同一 BF16 checkpoint、SGLang 0.5.21、TP1、FlashInfer Attention、默认 PyTorch/cuBLAS BF16 线性层、关闭 Radix Cache。本机回环 Chat API，seed 42，输出 1 token。156、6000D ser552 和 6000D ser558 各有 13 档、5,950 条正式请求，零失败。156 和 ser558 的这轮主对照使用各自的 GPU7，均为独立的端到端测试。

| 输入 / 并发 | 156 QPS | 6000D ser552 QPS | 6000D ser558 QPS |
|---|---:|---:|---:|
| 60 / 1 | 53.96 | 54.16 | 54.46 |
| 60 / 8 | 203.22 | 173.75 | 172.82 |
| 60 / 16 | 277.11 | 214.58 | 213.55 |
| 190 / 16 | 114.24 | 84.80 | 84.15 |
| 1024 / 32 | 24.18 | 17.31 | 17.33 |

[13 档 CSV，包括 QPS、TTFT、E2E、输出 TPS](qwen3-4b-bf16/e2e-loopback.csv) · [逐档 JSON](qwen3-4b-bf16/e2e-loopback.json) · [输入和并发矩阵](qwen3-4b-bf16/matrix.json) · [原平台与本机对照](../../../2026-11-27/qwen3-4b.csv)

### 配对 Prefill trace

这组 trace 使用 **156 GPU1 和 ser552 GPU1**。固定批使用预编码输入，每条 68 token，输出 1 token。每档每机 20 次无 profiler 回放和 8 批独立采样。另在真实 Chat C16 各抓 36 个调度步。使用 `step[EXTEND]` GPU 标注计算 Prefill，算子时间单位为毫秒。QPS 来自无 profiler 的独立运行。

| 固定批 | 156 Prefill GPU span | ser552 Prefill GPU span | 156 / ser552 矩阵乘 |
|---|---:|---:|---:|
| 1 条 / 68 token | 9.96 | 9.91 | 7.82 / 7.60 |
| 5 条 / 340 token | 18.62 | 22.48 | 15.75 / 19.77 |
| 7 条 / 476 token | 21.71 | 29.88 | 18.62 / 26.52 |

固定 7 条时，GPU span 相差 8.17 ms，矩阵乘相差 7.90 ms，约占差值的 97%。四组线性投影的累计差值分别为 QKV +2.19、O +1.67、Gate/Up +2.19、Down +1.94 ms。真实 Chat C16 中，同形状 7 条的 Prefill GPU span 为 22.08 / 29.72 ms，样本分别为 2 / 9 批。同为 8 条时为 25.38 / 33.25 ms，两边各 7 批。

| GPU-only trace | 156 | 6000D ser552 |
|---|---|---|
| 固定 BS1 | [打开](qwen3-4b-bf16/156/bs1.gpu.json.gz) | [打开](qwen3-4b-bf16/ser552/bs1.gpu.json.gz) |
| 固定 BS5 | [打开](qwen3-4b-bf16/156/bs5.gpu.json.gz) | [打开](qwen3-4b-bf16/ser552/bs5.gpu.json.gz) |
| 固定 BS7 | [打开](qwen3-4b-bf16/156/bs7.gpu.json.gz) | [打开](qwen3-4b-bf16/ser552/bs7.gpu.json.gz) |
| 真实 Chat C16 | [打开](qwen3-4b-bf16/156/chat-c16.gpu.json.gz) | [打开](qwen3-4b-bf16/ser552/chat-c16.gpu.json.gz) |

[每层投影、形状与两轮回放数据](qwen3-4b-bf16/prefill-trace-summary.json) · [Gate/Up 长尾归因](qwen3-4b-bf16/gate-up-tail-summary.json) · [原 trace 性能报告](../../../2026-11-27/rtx-6000d/short-requests.md) · [CTA 和 PC 后续对照](../../../2026-11-28/rtx-6000d-gate-up/README.md)

## 早期 Qwen3.6-35B FP8 合成回放，2026-12-04

156 GPU0 和 ser558 GPU0 运行相同 Qwen3.6-35B-A3B-FP8、SGLang 0.5.21、TP1、Radix Cache。每条 1,540 个输入 token、固定输出 89 token，前 1,024 token 共享，实测缓存命中 66.49%。闭环每档 90 秒，前 15 秒预热。两卡原运行上限分别为 41 和 57。

| 口径 | 客户端并发 | 156 QPS | ser558 QPS |
|---|---:|---:|---:|
| 首轮本机回环，零附加 RTT | 1 | 2.07 | 2.04 |
| 首轮本机回环，零附加 RTT | 64 | 19.73 | 23.15 |
| 按 C1 吞吐目标校准的人工 RTT | 1 | 1.41 | 1.69 |
| 按 C1 吞吐目标校准的人工 RTT | 64 | 19.20 | 22.40 |
| 相同人工 RTT 的 C64 复测 | 64 | 19.20 | 22.40 |

校准后的附加 RTT 为 156 的 224 ms 和 ser558 的 101 ms。这些数值描述客户端注入的延迟，与后续真实审核数据、92.7% 缓存命中及 103 token 上限属于不同跑次。两边均设 41 或 57 条的硬件对照使用后续的零附加 RTT 实验。

[两台合成代理回放的完整汇总](qwen35b-synthetic-replay.json) · [后续真实审核和同容量结果](../README.md#2-35b-fp8-端到端性能) · [后续 35B 真实审核 trace](../data/real-profile/)
