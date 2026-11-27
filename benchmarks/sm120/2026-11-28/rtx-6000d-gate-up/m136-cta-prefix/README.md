# RTX 6000D-A 单条 136-token 请求的 Gate/Up 前序 CTA

复用 Qwen3-4B BF16、TP1、FlashInfer Attention、cuBLAS GEMM、关闭 Radix Cache 的 Prefill trace。每批为一条 136-token 请求、一次 Breakable CUDA Graph Prefill。24 批来自与两条 68-token 请求交错运行的同一服务。此处归档单请求对照。

24 批从第 1 层 QKV 到第 26 层 Gate/Up，**逐位置的完整 kernel 名和三维 grid 均一致**。目标 Gate/Up 之前有 **385 个 kernel、181,706 个逻辑 CTA**。目标一次有 456 个 CTA，单独标记，未计入前序。

| 第 26 层 Gate/Up | 批数 | 前序 CTA | 前序 GPU 忙碌时间 P50 | 前序无 kernel 时间 P50 | Gate/Up P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| <500 µs | 14 | 181,706 | 7.026 ms | 0.536 ms | 309.4 µs |
| ≥500 µs | 10 | 181,706 | 6.818 ms | 0.540 ms | 576.6 µs |

相同的累计逻辑 CTA 数对应两种结果，单独用它无法预测哪一批会出现长尾。这里的逻辑 CTA 是实际 trace 中各 kernel 的 `grid_x × grid_y × grid_z` 之和。GPU 忙碌时间按可见 kernel 的执行区间计算，空档是目标启动前没有可见 kernel 运行的时间。它们不直接测量硬件内部的 CTA 派发节奏。

- [逐 kernel CSV（gzip）](./1x136-kernels.csv.gz) 含 9,264 行。保留原批号、批内顺序、完整 kernel 名、三维 grid、开始和结束时间。每批以首个 QKV 启动为 0 ns。`is_layer26_gate_up=1` 标记每批最后一行的目标调用。
- [逐批汇总 CSV](./1x136-batches.csv) 含 24 行，可复核前序 CTA、忙碌和空档时间、最长空档及目标耗时。 [原 M=476 CTA 和 PC 实验](../README.md)
