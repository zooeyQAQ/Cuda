# RTX 6000D 持续 BF16 的频率稳定性

6000D-A GPU1，自动调频，600 W 执行功耗上限。复用此前 PyTorch BF16 输入、权重和输出的 CUDA Graph GEMM，方阵关闭 reduced-precision reduction。16384 与 8192 分别覆盖约 44 和 22 秒的连续测量。时钟和功耗通过约 20 ms 的 NVML 采样及 1 kHz 的 Nsight Systems GPC 硬件采样记录，并按 CUDA Event 测量窗口对齐。GPU1 在测试结束后显存占用 0 MiB，利用率 0%。

| 形状 | 连续观测 | SM P10 / P50 / P90（MHz） | GPC P50（MHz） | 功耗 P50 / 最大（W） | BF16 P50（TFLOP/s） |
|---|---:|---:|---:|---:|---:|
| 16384 方阵 | 44.2 s | 2370 / 2422 / 2422 | 2429.0 | 421.7 / 449.4 | 143.32 |
| 8192 方阵 | 21.8 s | 2422 / 2422 / 2422 | 2428.9 | 418.0 / 434.4 | 142.06 |

16384 在前几秒从约 2.30 GHz 升到接近标称最大值 2.43 GHz，最后 10 秒 SM 和 GPC 中位数仍为 2422 和 2429 MHz。板卡报告温度从约 39°C 升至 56°C，前五个计时段中位数为 142.71 TFLOP/s，最后五个为 143.33 TFLOP/s。8192 的所有 NVML 样本都在 2.4 GHz 以上。两个窗口的软件功耗限制和硬件热限制计数均未增长。

16384 的 Tensor Active 约 91%，代表 Tensor 管线活跃周期比例。这个计数无法量化每个活跃周期实际执行的 BF16 运算数。当前对照显示持续算力差仍出现在时钟稳定、板卡功耗低于上限的区间。P5K 与 6000D 为该形状选择了不同的 Tensor Core kernel，具体原因仍需区分 kernel 调度和硬件执行。 [前一轮 kernel 和算力对照](./bf16.md) · [NVIDIA GPC 和 Tensor Active 定义](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

![持续算力、功耗和时钟](./steady-clocks.png)

## 与 Qwen3-4B 本机回环结果对应

| 输入 token / 并发 | P5K 两台平均 QPS | 6000D 两台平均 QPS | 6000D 相对 P5K |
|---|---:|---:|---:|
| 60 / 1 | 48.73 | 54.31 | +11.5% |
| 60 / 4 | 116.54 | 117.87 | +1.1% |
| 60 / 8 | 180.83 | 173.29 | −4.2% |
| 60 / 16 | 248.25 | 214.07 | −13.8% |
| 1024 / 32 | 24.03 | 17.32 | −27.9% |

60/C1 下，较快的 P5K-B 已达 53.96 QPS，两台 6000D 为 54.16、54.46 QPS，仅快 0.4–0.9%。短请求在低并发下的大小和权重搬运开销与大方阵差异很大。6000D 的小 M Gate/Up 接近 P5K-B，显存内复制高 16–22%。这些结果提供了短请求表现接近的线索。长输入或增大并发时，有机会在更大的矩阵中重用相同权重，持续计算的表现更重要。长输入的服务排序与持续方阵的排序一致。短请求涉及多种算子，例如同一轮小 M Down 上 6000D 更慢，因此当前证据没有量化哪一个服务阶段解释了短请求 TTFT 的全部差距。 [本机端到端逐档结果](../qwen3-4b.csv) · [NVIDIA 算术强度说明](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)

[统计 JSON](./clock-stability.json) · [200 ms 分桶时钟与功耗](./clock-stability-200ms.csv)
