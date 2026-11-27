# RTX 6000D BF16 与 Qwen3-4B 短请求

2026-11-27。沿用 [SM120 对照](../README.md) 的匿名代号。6000D-A 在同一张 GPU1 上完成以下三轮。

- [BF16 微测](./bf16.md)　6000D 在持续 16384 方阵约 143 TFLOP/s，比两台 P5K 低约 30%。8192 方阵有间隔的突发可到约 204 TFLOP/s。
- [持续频率与功耗](./clock-stability.md)　16384 方阵连续约 44 秒，SM 时钟稳定在约 2.42 GHz，峰值采样功耗 449 W。软件功耗和硬件热限制计数均未增长。
- [60 token 短请求 C16 分析](./short-requests.md)　两次回放中，6000D-A 约 212 QPS，P5K-B 约 274 QPS。固定每批 7 条、总 476 个新 token 时，两卡 Prefill GPU 时长相差 8.17 ms，其中 7.90 ms 来自 BF16 矩阵乘。相同形状的真实 Chat trace 复现了差距。

仓库保存测试口径、逐形状或逐轮数据、功耗与频率分桶，以及可以直接阅读的图表。

后续在两张 6000D 上复现了 Gate/Up 的 CTA 拖尾，并验证了实载 SASS 与 PC 的对齐。 [CTA 与 PC 采样](../../2026-11-28/rtx-6000d-gate-up/README.md)
