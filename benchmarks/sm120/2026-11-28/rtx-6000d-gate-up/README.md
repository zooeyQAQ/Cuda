# RTX 6000D 的 BF16 Gate/Up 长尾与 PC 采样

2026-11-27 至 2026-11-28。延续短请求对照，使用 BF16 Qwen3-4B、TP1、默认 cuBLAS GEMM、FlashInfer Attention、关闭 Radix Cache。固定每个 Prefill 批次为 7 条、每条 68 个新 token。目标 Gate/Up 为 `M=476, N=19456, K=2560`，tile `64x256_32x4`，grid `[16,38,1]`，block `[128,1,1]`，一次调用共 608 个 CTA。 [前一轮短请求对照](../../2026-11-27/rtx-6000d/short-requests.md)

## 慢调用的额外耗时

6000D-A 的 48 批中，采用同卡、同层、同形状的快调用作参照，Gate/Up 每批额外耗时中位数为 **2.96 ms**。完整的尾部低活动采样格占 **2.55 ms/批**。为快调用可能漏采的短尾留出时间后，保守估计为 **1.96 ms/批**。按保守口径，48 批中有 45 批的尾部超过该批额外耗时的一半。这些数字衡量同卡快慢差异，端到端跨卡吞吐有独立的测量口径。

## 两台 6000D 的 CTA 完成计数

两台各执行相同的 16 批，采 12 µs 的 CUPTI GR 完成计数。用已知 CTA 数的 CUDA Graph 校准，结合 CUDA kernel 时间线，只统计完整落在目标 kernel 内且没有可见重叠 kernel 的采样格。以下剩余数用 `608 − 中点前已确认完成数` 计算，是上界。

| GPU | 慢 Gate/Up（≥500 µs） | 中点剩余 CTA 上界 P50 | 中点剩余 CTA 上界最大值 |
| --- | ---: | ---: | ---: |
| 6000D-A | 79/576（13.7%） | 2 | 8 |
| 6000D-B | 69/576（12.0%） | 3 | 6 |

单独在 6000D-A 以 30 µs 同时采 SM 启动和 GR 完成。7 次慢调用中有 **6 次**在启动后 +175 µs 至结束前的有效采样内没有新启动，而在 +350 µs 后仍有 CTA 完成。对齐前后偏移 30 µs 后，仍有 5–6 次符合这个条件。代表性 1,159 µs 调用在 +953 µs 左右仍有 CTA 完成。这支持少数已经启动的 CTA 拉长了调用。采样窗口边界仍有不确定性，CTA ID、SM 和 tile 尚未定位。 [两台逐调用完成数](./cta-midpoint.csv) · [同次启动与完成对照](./cta-same-call.csv)

## 实载 SASS 与 PC 采样

用 Qwen3-4B 真实 BF16 权重独立回放相同的 `F.linear`，在 6000D-A 上用 CUPTI 模块加载回调取得实际 `sm_120` cubin。activity trace 核验函数、grid 和 block，`cuobjdump` 生成反汇编，ELF 目标 `.text` 字节与反汇编编码逐条匹配。目标 `.text` 为 **68,736 字节**，SHA256 为 `c97cc352a70dcc99bd53a955f4bc39d9169f02b9b259943e8aca190100fea7c7`。P5K-B 原实验留有同名函数及启动形状。该机当前的 CUDA 12.9 环境与原实验的 CUDA 13.0 环境不同，原运行的 `.text` 尚无可对比副本。 [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)

用 CUPTI 13.3 在第一次 `F.linear` 加载模块前启用 PC Sampling，四次 CUDA Graph 和四次 eager 共采到 **118,722 个可归属 PC 样本**，均能匹配函数、模块 CRC 与 SASS 偏移，没有 dropped samples。模块加载后才启用的对照均落入 `nonUsrKernelsTotalSamples`。这 8 次单层回放均约 **189–192 µs**。例如快调用也在 `0x2200` 的 `BAR.SYNC` PC 采到 `long_scoreboard`，相邻前一条为 `DEPBAR`，可作为后续对照。原服务长尾的逐调用 PC 和停顿原因仍待测，现有数据无法判断硬件侧的 warp 发射控制。 [PC 计数与代码指纹](./pc-sampling-summary.json) · [CUPTI PC Sampling](https://docs.nvidia.com/cupti/api/group__CUPTI__PCSAMPLING__API.html)
