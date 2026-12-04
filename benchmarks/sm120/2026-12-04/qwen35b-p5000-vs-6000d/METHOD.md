# 实验方法与复核步骤

## 服务和负载

- 两台分别为 RTX PRO 5000 72 GB 与 RTX 6000D 84 GB，均使用物理 GPU0。没有人工锁 GPU 核心时钟或显存时钟。
- 模型为 Qwen3.6-35B-A3B-FP8，SGLang 0.5.21，同一源代码树 `8d05d8ad2cdc2afa947445d28537eddb16093eb8`，FlashInfer 0.6.18。TP1、context length 8192、静态显存比例 0.85、Radix Cache、FlashInfer 全注意力。
- [serve.sh](scripts/serve.sh) 提供单卡启动参数，`MODEL_PATH` 指向本地模型。常规 FP32-state 复现实验使用 `SSM_STATE_DTYPE=float32 MAMBA_SLOTS=289 GDN_DECODE_BACKEND=triton`。BF16-state 后端对照将两边都设为 `SSM_STATE_DTYPE=bfloat16`，只在每台机器内交替选择 `triton` 和 `flashinfer`。两种状态精度分别对照。
- 客户端都对 `127.0.0.1:8051` 闭环发流。客户端并发是 1、8、64、128。历史源请求已转换成固定请求体并冻结顺序，每档使用同一个起始位置。原档 C1/C8/C64/C128 分别从索引 0/1024/4096/8192 起播，完成一条即补发下一条。压测关闭思考，固定 `max_tokens`，允许 EOS。
- 稳态运行窗口为 90 秒，前 15 秒预热，按后 75 秒内成功完成数计算 QPS，输出 TPS 用该窗口成功请求的输出 token 数。停止发流后排空，请求维度耗时包含客户端及服务开销。开始每档前排空本轮专用进程并调用 `/flush_cache`。计算 input-cache hit 用采样窗内 cached token 和 prompt token 计数的增量比。
- 156 原 Mamba 池 209 槽，实际运行上限 41。将池调整为 289 槽后上限为 57，同时记录 KV 容量由 739,828 变为 488,308。6000D 原本就是 57；41 档在保留原池、权重和已捕获图的情况下，经排空后在本机调试实例通过 `POST /set_internal_state` 将 `server_args.pp_max_micro_batch_size` 设为 41。用 `/get_server_info` 的 effective limit 与 `/metrics` 的实际 peak running 双重核对。
- 正式跨卡结论使用零附加 RTT。RTT 校准是另一组敏感性实验。按 `max(0, 1 / 目标 C1 QPS - 本机零 RTT C1 平均 E2E)` 给每条请求加延时，分别在发送前与接收后各加一半，C1 验证后将同机值用于其他并发。89 和 103 的输出上限分别校准。归档保留两卡的零 RTT、旧 RTT 与新校准数值。

业务请求体及真实响应只用于原测试，公开归档提供长度分布、请求数、RTT 设置、时延和吞吐。合成固定形状路径可以独立复跑。

## 两类 trace

1. 实际审核流量用运行上限 57。C1 固定同样三条预热后的输入进行采样。C128 在至少 9 秒热身后确认运行数已到 56–57 并有排队，通过 `/start_profile` 采 80 个 forward。各侧匹配 BS57、每请求平均 KV 长度在 1656–1672 token 的样本。相同形状的 GDN 递推在两边均每步 30 次，grid 为 `[4,1824,1]`，block 为 32 个线程。
2. 合成固定批使用预先生成的 1,540 个输入 token ID。Prefill 只输出首 token，分别看 BS1 与 BS4 的 EXTEND。BS4 的逻辑输入 6,160 token，其中 1,536 token 已命中缓存，实际新算 4,624。Decode 用 103 个固定输出并设置 ignore EOS，等待 57 条进入运行。单独采 BS1、BS57 各 38 个 forward，按相同 batch 和逐步 KV 范围匹配。独立 Nsight 计数样本用 10 kHz 的 GB20x 集合，按物理 PCI 地址确定设备。Prefill 此处是独立未命中缓存的 BS4，Decode 是固定 BS57。
3. GDN 后端 A/B 每个变体启动一次。同一 BF16 Mamba state、57 上限、同输入、零附加 RTT。先校验六条合成生成，再运行固定 BS1/BS57，以及实际审核 C128 的 10 秒预热和 30 秒稳态。两台机器采用相反顺序。启动日志记录实际 dispatcher，GPU trace 又核对每步 30 次 GDN kernel 的名称。
4. `gpu.json.gz` 仅保留 GPU kernel 事件、forward 形状标签及 launch 统计。可在 Perfetto 加载。整步以 GPU 标注跨度中位数统计，分项为 group kernel 累计均值。不同 stream 可能重叠。

合成固定批可以复制 `capture.py`、`export.py`、`nsys_phase.py` 到独立工作目录。用 `serve.sh` 起好 57 上限实例，设置相同的 `MODEL_PATH`，再在该目录运行 `python capture.py` 和 `python export.py`。原始计数所用的 `nsys profile --trace=none --sample=none --cpuctxsw=none --gpu-metrics-set=gb20x --gpu-metrics-frequency=10000 --export=sqlite` 需加上按 PCI 核对的 `--gpu-metrics-devices`，分别以 `python nsys_phase.py run prefill-bs4` 或 `python nsys_phase.py run decode-bs57` 负载采样。之后用 `python nsys_phase.py summarize 对应阶段` 从 sqlite 汇总。

## 组件与显存复测

在 GPU0 空闲时使用上述镜像。组件无需加载权重。先运行 `python scripts/probe.py` 得到 GDN 的 BS1/32/57、FP32/BF16、状态复用/轮换与第一轮 D2D。可指定同模型配置的目录，运行 `MODEL_PATH=... python scripts/probe_moe.py` 重测同布局 FP8 专家合成组件。 `python scripts/recheck_d2d.py` 查询 NVML 并复测 D2D。

- GDN 固定 Q/K 16 头、V 32 头、K/V dim 128。每层更新状态 `[B,32,128,128]`。轮换 8 份池和复用一份池采用同一组 QKV、同状态精度、同 kernel。每次计算的逻辑状态访问有一次读和一次写。
- 大块复制每个 graph replay 包含四对 256 MiB 的 device 张量复制。用 CUDA Events 对 12 次 replay 计时，每轮取九个样本的中位数。GB/s 为 `2 × 256 × 2^20 / 单次复制秒数 / 10^9`，前面的 2 分别计源读取和目标写入。复测对全 1 与随机字节各做三轮，交错顺序；计时区间以 NVML 伴随采样显存时钟。
- 理论带宽以 NVML 最大显存时钟和实机接口位宽计算，运行期间时钟和复制吞吐分别归档。数值中出现偶发空闲档 405 MHz，活跃时钟采用窗口内主要档位。

用 `python scripts/recompute.py` 可从归档重算带宽和各比较指标。三个 profile 目录中的 `compare.py` 分别负责真实负载、固定形状和 GDN 后端的更细汇总。
