# Qwen3-4B 短请求在 C16 时的吞吐差异

2026-11-27，对比 P5K-B GPU1 与 6000D-A GPU1。均为 SGLang 0.5.21、Qwen3-4B BF16、TP1、默认 FlashInfer Attention、默认 PyTorch/cuBLAS BF16 线性层、关闭 Radix Cache。复用既有 P5K 服务，在 6000D-A 启动短测实例，测后释放 GPU1。

## 端到端复现

本机 Chat API 发流，seed 42、输入目标 60 token、输出 1 token。C1 各 100 条正式请求，C16 各两轮、每轮 800 条，零失败。服务端日志显示 C1 平均 67.86 个新 token，含 chat 模板。

| 档位 | P5K-B QPS | 6000D QPS | P5K-B 平均 TTFT | 6000D 平均 TTFT |
|---|---:|---:|---:|---:|
| C1 | 54.40 | 54.71 | 17.99 ms | 17.93 ms |
| C16 第 1 轮 | 274.11 | 213.99 | 57.02 ms | 73.53 ms |
| C16 第 2 轮 | 273.54 | 210.61 | 57.25 ms | 74.81 ms |

C16 下，6000D 相对 156 吞吐低 **22.5%**。P5K 两轮分别执行 152、151 个 Prefill 批，6000D 分别执行 151、150 个。每批平均新 token 分别为 P5K 357–360、6000D 360–362。两边的批大小分布有区别。总批次数和平均 token 数接近，固定批进一步检验了这一差异能否独立于动态组批重现。

两轮 C16 中，6000D 的 SM 时钟中位数为 2272、2340 MHz，采样板卡功耗最高为 401.02 W，距离 600 W 上限有余量，软件功耗限制累计计数增量为 0。P5K 的 SM 中位频率为 2287、2280 MHz。50 ms 采样用来判断整档时钟和功耗，单 kernel 的频率仍未测量。

## 固定批次与真实 Chat trace

固定批通过 `/generate` 每次提交整批已编码的 token IDs。两边使用相同输入，每请求精确 68 token，输出 1 token。每档 20 个无 profiler HTTP 调用及 8 个独立 trace 批次。日志核对了每个批次的实际序列数、新 token 数和零缓存命中。Kineto 的 `step[EXTEND]` GPU 标注用于划定 Prefill 区间。固定批路径每批还有一个 `DECODE` 标注，以下表格仅使用 EXTEND。初次空 trace 由于控制端解析无 Content-Type 的响应而中断，结束旧窗口后重抓。

| 固定 Prefill 形状 | P5K GPU span | 6000D GPU span | P5K / 6000D 矩阵乘 | 多出的 GPU span / 矩阵乘 |
|---|---:|---:|---:|---:|
| 1 条 / 68 tokens | 9.96 ms | 9.91 ms | 7.82 / 7.60 ms | −0.05 / −0.22 ms |
| 5 条 / 340 tokens | 18.62 ms | 22.48 ms | 15.75 / 19.77 ms | +3.86 / +4.02 ms |
| 7 条 / 476 tokens | 21.71 ms | 29.88 ms | 18.62 / 26.52 ms | +8.17 / +7.90 ms |

表内为各批次中位数，矩阵乘含 GEMM/GEMV。七请求批中，矩阵乘解释约 **97% 的 Prefill span 差值**，FlashInfer Attention 仅约 **0.36 → 0.65 ms**。无 profiler 的固定批七请求调用延迟中位数为 **31.89 → 38.84 ms**。C1 固定调用则为 **18.40 → 18.28 ms**。

真实 Chat API C16 各抓 36 个调度步，两个窗口全部为 EXTEND。按相同序列数及总新 token 比较，7 条 / 476 tokens 的 GPU span 为 **22.08 / 29.72 ms**（P5K 2 批，6000D 9 批），8 条 / 544 tokens 为 **25.38 / 33.25 ms**（两边各 7 批）。Profiler 开销拉低了该轮的整档吞吐，性能结论取上面的无 profiler 数据。逐形状数据记录了样本数、矩阵乘时长和 launch grid。

## 慢在什么地方

按照模型的 36 层、每层 QKV → O projection → Gate/Up → Down 的投影顺序，对每个 EXTEND 的 145 个矩阵乘（含 LM Head）定位。在 7 条 / 476 tokens 的固定批，四组中位耗时如下。

| 36 层累计 | P5K-B | 6000D | 增量 |
|---|---:|---:|---:|
| QKV projection | 2.80 ms | 4.99 ms | +2.19 ms |
| O projection | 2.05 ms | 3.72 ms | +1.67 ms |
| FFN Gate/Up | 8.40 ms | 10.59 ms | +2.19 ms |
| FFN Down | 4.70 ms | 6.64 ms | +1.94 ms |
| LM Head | 0.67 ms | 0.63 ms | −0.04 ms |

QKV 和 O projection 的 cuBLAS kernel 不同。FFN Gate/Up 和 Down 在该形状下的 kernel 名称及 launch grid 一致，对应 GPU 耗时仍高。因此服务层的直接瓶颈是数百 token 合批后的 BF16 投影，且覆盖了 Attention 的线性投影及 FFN。现有 trace 还无法区分同名 kernel 在两张卡上的每周期执行效率、数据供应和其他硬件行为。

[逐形状统计与两轮回放结果](./short-request-summary.json) · [持续频率测量](./clock-stability.md)
