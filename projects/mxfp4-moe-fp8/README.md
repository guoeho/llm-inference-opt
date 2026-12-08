# MI325X 上的 MXFP4 MoE 优化：双路径接入 FP8 MFMA 与 H200 跨平台对比

AMD MI325X（gfx942）没有原生 FP4 矩阵乘指令（MFMA），直接运行 `DeepSeek-V4.1-Flash` 的 MXFP4 路由专家只能退回 BF16 计算（峰值算力仅为 FP8 的一半）。本项目在 **MI325X** 上实现并评测了两条保持 4-bit 权重压缩存储、接入 FP8 MFMA 的路径，并在同样缺少原生 FP4 Tensor Core 的 **NVIDIA H200** 上做跨平台对照：

- **MI325X 端到端吞吐**（2×MI325X，TP2/EP2，8K/1K，C16–C64）：相对调优强基线 `MXFP4-W4A16 (tuned)`，重量化路径 `INT4-W4A8` 提升 **+45.2% – +52.8%**；零重量化路径 `MXFP4-W4A8` 无新增权重误差与常驻显存开销，提升 **+19.7% – +23.2%**。
- **质量与输出一致性**：六项评测集（含长思维链 GPQA）均未出现质量退化或死循环重复；40 层逐层对照（Teacher-Forcing）与逐题翻转一致表明，零重量化 `MXFP4-W4A8` 更贴近原权重（`INT4-W4A8` 的词表 KL 是其 **5.83×**）。
- **H200 跨平台反转**（4×H200，TP4/EP4，8K/1K）：C16 同卡对照中，原生保留 K32 scale 的 `MXFP4-W4A8 (Humming)` 相对基线 `MXFP4-W4A16 (Marlin)` 提速 **+15.2%**，而 `INT4-W4A8 (CUTLASS)` 反而 **−2.2%**——说明重量化收益取决于平台算子生态，并非跨硬件通解。

![MI325X E2E Throughput and Mean TPOT](results/fig1_mi325x_e2e_throughput_tpot.svg)

---

## 1. 核心瓶颈与方案取舍

MI325X 的 FP8 MFMA 峰值算力是 BF16 的 2 倍，但 MXFP4 权重无法直接进入普通 FP8 MFMA。对单行点积 $`Z[m,n] = \sum_k A[m,k] W[n,k]`$，激活侧逐 token 动态量化产生的 $`s_A[m]`$ 不随 `k` 变化，可以提到求和号外统一乘回；权重侧由 4-bit E2M1 数值与每 32 个 K 元素共享的 E8M0 块级 scale $`s_b = 2^{e_b - 127}`$ 组成，普通 MFMA 在整条 K 维累加结束后无法再分别乘回各块 $`s_b`$。以 `K = 128`（4 个 K32 块，每块未缩放乘积和记为 `P0..P3`）为例：

```text
No block scale:   Z[m,n] =    P0 +    P1 +    P2 +    P3
MXFP4 K32 scale:  Z[m,n] = s0·P0 + s1·P1 + s2·P2 + s3·P3
```

要让 MXFP4 权重用上 FP8 MFMA，必须在加载期或计算期处理掉 K32 块级 scale。下文统一按 **`<HBM 存储格式>-<计算精度>`** 命名，对比了四条路线（BF16 基线、一条淘汰路线与两条保持 4-bit 存储的 FP8 核心路线）：

| 路径（`<HBM 存储>-<计算精度>`） | K32 scale 处理与 HBM 存储 | 计算精度 | MI325X / H200 后端 | 新增权重误差 | MI325X E2E 结论 |
|---|---|---|---|---|---|
| **`MXFP4-W4A16`**（基线） | 保留原 MXFP4 + K32 E8M0；K-loop 逐块解成 BF16 | BF16 MFMA / TC | AITER Triton / Marlin | 无 | 调优 tile 后的基线（较默认配置提速 17.0%–26.8%） |
| **`FP8-W8A8`**（淘汰） | 加载期直接展开为常驻 FP8 | FP8 MFMA | AITER FP8 / — | 无 | 淘汰（显存与小 M 访存受限，见下） |
| **`INT4-W4A8`**（重量化） | 加载期压成逐通道单 scale + 对称 INT4；原生 CK 不支持 `swiglu_limit=10`，通过 C++ 补丁融进 GEMM1 epilogue | FP8 MFMA / TC | AITER CK / CUTLASS | 有（W13 相对 L2 12.91%） | **+45.2% – +52.8%**（吞吐最高；[机制详解](docs/mechanism-int4-w4a8.md)） |
| **`MXFP4-W4A8`**（零重量化） | 保留原 MXFP4，加载期将 K32 scale 转为指数偏移字节 `base` 并释放原 scale；K-loop 将偏移直接加进 FP8 指数域 | FP8 MFMA / TC | 自研 Triton SWAR / Humming | **无** | **+19.7% – +23.2%**（可用 KV 与基线持平；[机制详解](docs/mechanism-mxfp4-w4a8.md)） |

其中，加载期直接展开的 `FP8-W8A8` 很快被淘汰：在 TP4/EP4 下单卡多占 **59.47 GiB** 权重显存（4 卡合计约 **238 GiB**，2 卡部署放不下）；同时在访存受限的 decode 阶段，权重体积翻倍抵消了省去解包的收益，TPOT 变化仅为 **−0.99% 至 +0.43%**（详见 [docs/mi325x-baselines.md](docs/mi325x-baselines.md)）。

剩下的两条 4-bit 路径则分别取舍速度与保真：`INT4-W4A8` 把每行 160 个 K32 scale 压成 1 个逐通道 scale，换取最简洁的 K-loop 解码；`MXFP4-W4A8` 则把整行 scale 拆成“公共缩放因子 + 块级相对指数偏移”直接加进 FP8 的 4 bit 指数域——这要求每行 E8M0 scale 的最大最小差值不超过 11，而扫描 `DeepSeek-V4.1-Flash` 全 40 层权重（约 1.49 亿行）的结果显示 W13 行内最大跨度为 6、W2 为 7，100% 满足无损条件（具体推导见 [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md)）。

下图对比保持 4-bit 存储的三条路径在加载期准备、HBM 存储、K-loop 解码与 epilogue 缩放上的差异：

![MI325X Three MXFP4 MoE GEMM Paths Dataflow](results/fig7_moe_three_paths_dataflow.svg)

---

## 2. MI325X 性能验证：单层算子 → Serving Profiling → 端到端吞吐

确定两条 W4A8 路径后，先说明模型结构、基线调优与实验配置，再按“单层算子 → Serving Profiling → 端到端吞吐”逐层验证加速来源。

- **模型结构与维度**：`DeepSeek-V4.1-Flash` 共 40 层 MoE，每层含 384 个 MXFP4 路由专家（top-6 路由），隐藏层维度 `H = 5120`、单专家中间维度 `I = 2304`，激活函数采用带上限截断的 SwiGLU（`swiglu_limit = 10`）。后文 E384 / E192 分别指单卡承载全部 384 个专家与 EP2 下每卡承载 192 个专家。
- **基线先调优（`default` → `tuned`）**：vLLM 原生 `MXFP4-W4A16 (default)` 在 `BM ≥ 64` 下 tile 配置偏保守。在不改计算逻辑的前提下，将 `BM ≥ 64` 的 tile 改为 `BN=128, BK=128`，使基线在 TP2/EP2（C16–C64）吞吐先提升 **+17.0% – +26.8%**，作为强基线 **`MXFP4-W4A16 (tuned)`**，详见 [docs/mi325x-baselines.md](docs/mi325x-baselines.md)。后文未标注 `(default)` 的 `MXFP4-W4A16` 均指该强基线。
- **MI325X 实验配置与测量口径**：2×MI325X，TP2/DP1/EP2，vLLM `0.34.0+rocm100` / AITER `0.1.28.post1`，开启 Engram（DeepSeek-V4.1 查表记忆模块）CPU offload，输入 8192 / 输出 1024，C16–C64 每档 1 预热 + 3 正式零失败。公共口径见 [methodology](../../docs/methodology.md)。

### 2.1 单卡单层 MoE 扫描与 `rocprofv3` 硬件计数器

先剥离注意力、共享专家与跨卡通信，在单卡上用第 0 层全部 384 个专家（E384，top-6 路由），测量单层路由 MoE 一次前向计算的耗时（覆盖 `top-k 路由 → 排序分桶 → W13 + SwiGLU → W2 + 加权累加`，两条 W4A8 路径含激活 FP8 量化；HIP Graph replay 5 轮均值，数据见 [mi325x_roofline_timing_6m.csv](results/mi325x_roofline_timing_6m.csv)）。

按峰值 dense 算力（1,307 / 2,615 TFLOPS）与 6 TB/s HBM 带宽计算，MI325X 理论 Roofline 拐点为 BF16 约 **218 FLOPs/B**、FP8 约 **436 FLOPs/B**。在 E384 下每专家平均分到 $`m_e = 6M / 384 = M / 64`$ 个 token：**`M = 4096`**（$`m_e = 64`$）踩上 BF16 拐点，**`M = 8192`**（$`m_e = 128`$）逼近 FP8 拐点（推算明细见 [mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md#41-全形状-roofline-与硬件计数器单卡-e384)）。以下沿 `M = 16 → 8192` 扫描六档，并在访存受限端（`M = 16`）与算力受限端（`M = 8192`）采集 `rocprofv3` 硬件计数器：

| 输入 Token 数 `M`（每专家平均 $`m_e`$） | `MXFP4-W4A16` (μs) | `MXFP4-W4A8` (μs / 加速) | `INT4-W4A8` (μs / 加速) | 区间与现象 |
|---|---:|---:|---:|---|
| 16（0.25） | 632.80 | **438.77 (1.44×)** | 447.63 (1.41×) | 深度访存受限，两条 W4A8 均加速 ~1.4× |
| 64（1.0） | 1682.33 | **1158.77 (1.45×)** | 1948.78 (0.86×) | `MXFP4-W4A8` 稳定 1.45×；`INT4-W4A8` 因 CK 默认 `tile selection` 慢于基线 |
| 256（4.0） | 2576.55 | **1806.72 (1.43×)** | 3001.24 (0.86×) | `MXFP4-W4A8` 稳定 1.43×；`INT4-W4A8` 同上 |
| 1024（16） | 3759.22 | **2621.94 (1.43×)** | 3179.40 (1.18×) | 填满 `BM=16`，`INT4-W4A8` 反超基线 |
| 4096（64） | 6115.00 | 4177.42 (1.46×) | **3633.30 (1.68×)** | 踩上 BF16 拐点；基线命中 `BM ≥ 64` 调优 |
| 8192（128） | 10519.57 | 6095.05 (1.73×) | **5530.00 (1.90×)** | 逼近 FP8 拐点，FP8 MFMA 拉开差距 |

`rocprofv3` 硬件计数器（[mi325x_roofline_pmc.csv](results/mi325x_roofline_pmc.csv)）解释了两端（`M = 16` 与 `M = 8192`）的表现：

- **`M = 16`（深度访存受限）**：即使算上 `BM = 16` 分块补零，硬件实测算术强度也只有 60–126 FLOPs/B，仍远低于 BF16 拐点（218）。`MXFP4-W4A16` 在 BF16 解包上耗费了 253M 条 VALU 指令，约为两条 W4A8 路径（137M / 111M）的 **2 倍**，把有效 HBM 带宽压在 **2.65 TB/s**（峰值的 44.2%）；`MXFP4-W4A8` 与 `INT4-W4A8` 分别将其提升至 **3.83 TB/s**（63.9%）与 **3.57 TB/s**（59.5%）。
- **`M = 8192`（算力受限）**：三组 MFMA 浮点计算量相同（5,200.3 GFLOPs），两条 W4A8 实测算术强度为 372–425 FLOPs/B。FP8 MFMA 将有效算力由 **494 TFLOPS** 提升至 **853 / 940 TFLOPS**；`MXFP4-W4A8` 慢于 `INT4-W4A8` 约 10%，源于 K-loop SWAR 解码使 `VALU/MFMA` 高出 21%（4.58 vs 3.78）。

![MI325X Single-Layer E384 Speedup and rocprofv3 Hardware Counters](results/fig3a_mi325x_roofline_pmc.svg)

*图注：左图为单卡 E384 六档加速比曲线；右图为 `rocprofv3` 实测的 `M = 16` 有效 HBM 带宽与 `M = 8192` 有效算力归因。*

**自研 `MXFP4-W4A8` kernel 的优化与编译器限制**：上表中 `MXFP4-W4A8` 在 `M = 16` 下的 438.77 μs 来自一轮 ISA 与硬件计数器驱动的迭代。初版 Triton 实现的解码 VALU 指令数是 CK 的 3.4 倍，单层耗时达 **616.09 μs**；依次改为 `v_perm_b32` 内联汇编 4 路并行查表（SWAR）、去掉完整 tile 的无效 load 掩码、把查表常量提到 K-loop 之外，并在加载期预计算 K32 `base` 字节（每步保证输出逐位一致），同批对照耗时压到 **441.53 μs**（上表独立 6 档重测为 438.77 μs）。

压低解码指令后，下一步原本想开启 Triton 的两级软件流水（把 `num_stages` 从 1 调到 2），让下一块 HBM 权重预取与当前计算重叠。但 Triton 编译器会把解包后的 FP8 权重（而不是压缩的 4-bit 权重）放进 LDS，导致 LDS 占用从 16 KiB 涨到 36 KiB、VGPR 从约 100 涨到 160 以上，完整 MoE 耗时反而**慢了 54%–55%**，只能退回 `num_stages=1`。为了验证绕开 Triton 编译器能否进一步提速，同步用 CK 写了一版保留原 MXFP4 权重的解码后端；实测它只在 `M = 1024` 追平 Triton（2613.6 vs 2616.5 μs），在更小的 `M = 16–64` 仍慢 2.0%–4.3%，因此端到端服务选用了 Triton 版（完整迭代记录见 [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md)）。

### 2.2 两卡 Serving Profiling：Prefill 与 Decode 单步耗时拆解

单层扫描剥离了注意力、Dense 线性层和跨卡通信，而且是在单卡 384 专家（E384）下测的。放到真实双卡 EP2 服务（每卡 192 专家，E192）后，需要确认两件事：一是 MoE 占单个 step（vLLM continuous batching 调度的单步）的比重有多大，二是单卡 E384 在 `M = 64/256` 下出现的 CK 变慢现象在真实 EP2 路由下是否还会发生。在同一卡对（GPU 4–5）上用 `/start_profile` 分别抓取了纯 Prefill step 与稳态纯 Decode step 的 trace（数据见 [mi325x_trace_per_step.csv](results/mi325x_trace_per_step.csv)）：

| 测试阶段（单 step） | `MXFP4-W4A16` 耗时 / MoE 占比 | `MXFP4-W4A8` 耗时 / MoE 占比 | `INT4-W4A8` 耗时 / MoE 占比 |
|---|---|---|---|
| **纯 8K Prefill** | 625.98 ms / 44.5% | 530.86 ms (1.18×) / 35.3% | **452.60 ms (1.38×)** / 20.4% |
| **C32 稳态 Decode** | 31.52 ms / 54.3% | 27.16 ms (1.16×) / 46.9% | **22.97 ms (1.37×)** / 37.5% |
| **C64 稳态 Decode** | 43.41 ms / 54.9% | 36.70 ms (1.18×) / 46.8% | **33.29 ms (1.30×)** / 41.0% |

从各阶段占比看，基线服务中 MLA 注意力、Dense 线性层与通信等非 MoE 部分约占单个 step 的一半，因此单层最高 1.90× 的加速传导到整步后收窄为 **1.30× – 1.38×**。同时，下左图 Decode C64 中 `INT4-W4A8` 的红色 `MoE W13+W2` 耗时从基线的 22.94 ms 降到 12.31 ms，说明单卡 E384 `M = 64` 下的性能回退在 EP2（每卡 192 专家）场景下没有出现。下右图进一步拆解了 `MXFP4-W4A8` 相对 `INT4-W4A8` 多出的单步耗时（Prefill +78.27 ms、Decode C32/C64 分别为 +4.19 / +3.42 ms）：差距几乎全来自 `W13` 与 `W2` GEMM 本身，Decode 激活量化仅差 0.03 ms（通信差为负表示 `INT4-W4A8` 通信等待略长）。

![MI325X TP2/EP2 Serving Step Breakdown and W4A8 Gap Attribution](results/fig3b_mi325x_serving_trace.svg)

*图注：左图以各窗口 `MXFP4-W4A16` 耗时为 100% 缩放展示阶段占比（右侧标注实际毫秒）；右图拆解 `MXFP4-W4A8 − INT4-W4A8` 的单步耗时差（向右为 `MXFP4-W4A8` 更慢；橙色为 Prefill 8K，蓝色为 Decode C32，青绿色为 Decode C64）。*

### 2.3 两卡端到端吞吐（TP2/DP1/EP2，8K/1K）

在完整 8K/1K 混合负载下测三条路径的端到端表现（固定 GPU 0–1、CPU 0–31、NUMA 0 顺序执行，共 27 轮正式压测、4,032 个请求全部成功，轮间波动 CV 0.13%–0.97%；数据见 [mi325x_e2e_three_arm.csv](results/mi325x_e2e_three_arm.csv)）：

| 并发 | `MXFP4-W4A16 (tuned)` 吞吐 / 平均 TPOT | `MXFP4-W4A8` 吞吐（较基线）/ 平均 TPOT | `INT4-W4A8` 吞吐（较基线）/ 平均 TPOT |
|---:|---:|---:|---:|
| C16 | 441.53 tok/s / 31.98 ms | 528.47 (**+19.69%**) / 26.78 ms | **641.01 (+45.18%)** / **21.92 ms** |
| C32 | 573.67 tok/s / 50.25 ms | 698.18 (**+21.70%**) / 41.04 ms | **876.80 (+52.84%)** / **32.68 ms** |
| C64 | 699.20 tok/s / 82.98 ms | 861.20 (**+23.17%**) / 67.17 ms | **1029.76 (+47.28%)** / **56.38 ms** |

此外还有三项补充实验（详细数据见文末专题索引）：

- **两条 W4A8 路径的 tile 调优**：上表对比中仅基线做了 `BM ≥ 64` 调优，两条 W4A8 均沿用默认 tile；若同样在 EP2 上为两条 W4A8 搜索最优 tile，`MXFP4-W4A8` 吞吐再提 +1.6%–+2.3%，`INT4-W4A8` 变化 −0.2% 至 +5.2%，三条路径的吞吐排名仍保持 `INT4-W4A8 > MXFP4-W4A8 > MXFP4-W4A16`。
- **显存与可用 KV**：`MXFP4-W4A8` 加载期算完 `base` 后立即释放原 E8M0 scale（共省 8.44 GiB/卡），可用 KV 达 **79.87 GiB/卡**，与基线（79.92 GiB/卡）持平且吞吐无损失。
- **关闭 EP 时的多卡扩展（TP2–TP8）**：`INT4-W4A8` 在每卡中间维尾部 zero-padding 至 256 对齐后，跑通了 EP-off TP2/TP4/TP8 完整 E2E；8 卡 TP8 相对 `MXFP4-W4A16 (default)` 提速 +12.0%–+21.1%，C16 平均 TPOT 降至 **14.63 ms**（EP-off 未另测 `(tuned)` 基线）。

---

## 3. 精度代价验证：模型质量与输出一致性

`INT4-W4A8` 吞吐最高，但在 `W13` 上把每行 160 个 K32 scale 压成 1 个，引入了 **12.91%** 的权重重构相对 L2 误差（$`\|\hat{W}-W\|_2 / \|W\|_2`$）；零重量化的 `MXFP4-W4A8` 权重无损，误差只来自输入激活的动态 FP8 量化。以下先在固定输入下逐层检查误差累积，再在六项评测集上验证任务得分与逐题一致性（完整数据与误差分析见 [docs/quality-analysis.md](docs/quality-analysis.md)）。

**固定输入逐层对照（Teacher-Forcing）**（[数据](results/mi325x_teacher_forcing_summary.csv)）：取 16 条相同前缀（统一长度 `1×352`），三条路径只做单次前向计算，以基线 `MXFP4-W4A16` 为参考逐层比对每层 hidden state、top-6 专家路由与最终词表概率分布（KL 散度，0 表示与基线分布完全一致）：

- **基线两次运行一致**：`MXFP4-W4A16` 两次运行结果完全一致（`KL = 0`，top-1 16/16）。
- **首层稀释与路由漂移**：本项目只改路由专家计算、未改动 router，因此第 0 层（L0）输入相同时三条路径的 top-6 路由重合率均为 **100%**；单层 MoE 输出的相对 L2 误差（约 4.2% / 19.4%）经残差连接加回 hidden state 后，在首层即被稀释 3.2×–6.3×（L0 输出相对 L2 降至 1.31% / 3.09%）。从 L1 起，hidden state 中的累积误差改变后续 router 的输入，引发**逐层累积的路由漂移**。
- **40 层累积误差（`MXFP4-W4A8` vs `INT4-W4A8`，均为默认逐 token 激活量化）**：第 39 层 hidden state 相对 L2 为 **8.44% vs 17.64%**；40 层平均 top-6 路由重合率为 **95.57% vs 91.22%**；最终词表 KL 为 **0.0044 vs 0.0257**（`INT4-W4A8` 是前者的 **5.83×**，两者 top-1 一致均为 15/16）。
- **激活量化粒度消融（group-128）**：既然 `MXFP4-W4A8` 权重无损，残留的 `0.0044` KL 主要来自逐 token 激活量化（每 token 1 个 FP8 scale）。将激活切至更细的 **group-128**（每 128 维 1 个 scale）后，词表 KL 再降 20.4% 至 **0.0035**，top-1 恢复 **16/16**（见下图青色虚线 `MXFP4-W4A8 (group-128 act)`）。

![MI325X 40-Layer Residual L2, Top-6 Route Overlap, and Final Logits KL](results/fig4_mi325x_teacher_forcing.svg)

*图注：左图为 L0→L39 各层 hidden state 相对基线的 L2 误差；右图上方为各层 top-6 路由重合率，下方为最终 next-token 词表分布的 KL 散度与 top-1 一致数。*

六项评测集结果如下：

| 评测集（条件） | `MXFP4-W4A16` | `MXFP4-W4A8` | `INT4-W4A8` | 对比基线逐题翻转数（`MXFP4-W4A8` vs `INT4-W4A8`） |
|---|---:|---:|---:|---|
| **GPQA Diamond**（198 题，T=0，5 轮无 judge） | **78.59% ± 0.85%** | 75.96% ± 2.04% | 76.77% ± 1.96% | **23** vs 26 |
| **GPQA `thinking=on`**（198 题 × 3 轮，T=1.0，32K） | 89.06% ± 0.77% | 88.72% ± 1.77% | 89.06% ± 1.54% | 36 vs **28** |
| **AA-Omniscience v1.1**（300 题，T=1.0） | Index 0.00（Acc 20.0%） | Index 2.67（Acc 20.3%） | Index 0.67（Acc 22.0%） | **3** vs 10（对↔错） |
| **AA-Omniscience v1.0**（600 题，T=0） | Index 11.83 | Index 10.83 | Index 10.83 | **9** vs 28（对↔错） |
| **AA-LCR v1.1**（100 题长文档，T=1.0，C16） | 53.00% | 59.00% | 61.00% | **16** vs 26 |
| **HLE 文本题**（2,158 题，T=1.0；`MXFP4-W4A8` C64，其余两条 C16） | 12.00%（259） | 11.91%（257） | 12.09%（261） | 286 vs **280** |

*注：AA-Omniscience 为四分类评测（正确 / 错误 / 部分回答 / 未作答），表中仅统计“正确 ↔ 错误”直接互翻的题数。此外，在 `T = 0` 下基线自身重跑也会因并发 dynamic batching 的浮点累加顺序差异出现翻转（GPQA Diamond 5 轮中位数 23.5 题、AA-Omniscience v1.0 对↔错 5 题），说明 `MXFP4-W4A8` 的单轮翻转已接近服务自身噪声。*

在 5 轮 GPQA 上，如果把 `MXFP4-W4A8` 的激活量化改成 **group-128**，准确率均值可以从 75.96% 提到 **77.68% ± 2.12%**（+1.72 pp，[数据](results/mi325x_group128_gpqa_summary.csv)）；但同卡端到端吞吐会下降 **22.08% – 24.23%**（已低于 `MXFP4-W4A16` 基线），所以默认还是用逐 token 激活量化。

**小结**：六项评测集均未出现质量退化或死循环重复，主要原因在于单层 MoE 误差经残差连接加回 hidden state 后被大幅稀释，且模型预测下一个 token 时第 1 名与第 2 名候选词的 logit 差值（margin）平均有 **8.10**，小幅数值扰动很少改变最终选词。不过，从 40 层逐层对照的 KL 散度和各评测集的逐题一致性来看，零重量化的 `MXFP4-W4A8` 比 `INT4-W4A8` 更接近原模型。

---

## 4. 换到 H200 还成立吗？跨平台对比与反转

在 MI325X 上，重量化 `INT4-W4A8` 的端到端吞吐最高。将相同的三条路径迁移到同样缺少原生 FP4 Tensor Core 的 **NVIDIA H200（Hopper / SM90）**——分别对应基线 `MXFP4-W4A16 (Marlin)`、零重量化 `MXFP4-W4A8 (Humming)` 与重量化 `INT4-W4A8 (CUTLASS)`——结论发生反转（完整数据与 `ncu` 拆解见 [docs/h200-cross-platform.md](docs/h200-cross-platform.md)）：

![H200 Cross-Platform Comparison](results/fig2_h200_cross_platform.svg)

*图注：左图为 4×H200 TP4/EP4 三档并发相对同卡组基线 `MXFP4-W4A16 (Marlin)` 的端到端吞吐变化（C16 三路径同卡；C32/C64 各自配对同卡组 Marlin）；右图为单卡 EP4（96 个专家）六档 CUDA Graph 加速比。*

如上图所示，`MXFP4-W4A8 (Humming)` 在四卡端到端（**+15.2% – +25.8%**）和单卡全部 6 个档位（**1.19× – 2.57×**）均最快；而 `INT4-W4A8 (CUTLASS)` 在小 M（`M = 16–192`）反而慢于基线 `MXFP4-W4A16 (Marlin)`（0.80×–0.91×），导致四卡 C16 虽然 Prefill 省下 530 ms，但 1,023 个 decode 步累计多花 960 ms，整体吞吐反降 **2.20%**。单卡 `ncu` 拆解直接定位了小 M 与大 M 的差距来源：

| 规模（单卡 96 专家） | `INT4-W4A8 (CUTLASS)` | `MXFP4-W4A8 (Humming)` | 差距来源 |
|---|---|---|---|
| **小 M（`M = 16`）** | 19 个 kernel；有效 HBM 带宽 **39.1%** | 14 个 kernel；有效 HBM 带宽 **54.9%**（W13 达 77.3%） | CUTLASS kernel 拆得过碎，辅助开销拉低小 M 带宽 |
| **大 M（`M = 8192`）** | W13+W2 耗时 1,231 μs；SwiGLU 与 FP8 量化拆成两个独立 kernel，耗 **580 μs / 1.01 GB** | W13+W2 耗时 1,242 μs；将 SwiGLU 与 FP8 量化融合成单个 kernel，仅耗 **118 μs / 140 MB** | 两者 GEMM 基本持平，差距几乎全在非 GEMM 融合 |

**跨平台结论**：同样缺少原生 FP4 硬件指令，两个平台排序反转的原因很直接——**H200 上 vLLM 已有现成且高效的原生 `MXFP4-W4A8 (Humming)` 后端**，直接支持原始 MXFP4 权重与 K32 scale，小 M 带宽高、大 M 又把 SwiGLU 与 FP8 量化融进单个 kernel；而 vLLM 原生 `INT4-W4A8 (CUTLASS)` 的辅助 kernel 拆分过多、SwiGLU 与量化未融合，在 H200 上既承担了重量化误差又跑得更慢。反观 MI325X，两条 W4A8 路径都已融合 `swiglu_limit=10`，但缺少像 Humming 那样带手写多级流水的现成原生 `MXFP4-W4A8` 后端（当前 Triton 版受限于 `num_stages=1`，且保留 K32 scale 在 K-loop 多出 21% VALU 指令），因此依托手写 C++ 模板与 13 条指令硬件解包的 `INT4-W4A8 (CK)` 吞吐最高。

---

## 5. 工程选型与实测局限

- **MI325X**：追求最高端到端吞吐且可接受逐通道重量化误差，选 **`INT4-W4A8`**；要求不修改原权重（零重量化误差）与最高输出一致性，选 **`MXFP4-W4A8`**（可用 KV 与基线持平）。
- **H200**：直接选原生 **`MXFP4-W4A8 (Humming)`**，在性能与权重保真上同时占优。
- **已知局限（详见 [ROADMAP.md](../../ROADMAP.md)）**：
  - MI325X 的 EP-off TP2/TP4/TP8 扩展对照均配对 `MXFP4-W4A16 (default)`，未另测 `(tuned)` 基线，不外推为相对强基线的收益；
  - H200 的 C32/C64 为两套卡组各自配对对照，且 H200 仅完成第 0 层相对 FP32 的数值精度校验，未跑端到端质量评测。

---

## 6. 工作范围、专题索引与复现

- **上游已有实现**：vLLM / AITER 原生 MoE 路由框架、`triton_mxfp4_bf16` W4A16 路径、AITER CK `INT4-W4A8` 两阶段执行流程，以及 H200 的 Marlin / Humming / CUTLASS `CutlassExpertsW4A8Fp8` GEMM。
- **本人改动与工作**：
  - `MXFP4-W4A8`：全 40 层 E8M0 跨度检查与指数拆分无损推导、基于 AITER 接口的 Triton SWAR 解码 kernel 与加载期 scale 释放（[src/mi325x_exact_fp8/](src/mi325x_exact_fp8/)）；
  - 基线与 `INT4-W4A8`：`MXFP4-W4A16` tile 调优适配器（[src/mi325x_strong_a16/](src/mi325x_strong_a16/)）、CK `swiglu_limit=10` 融合补丁（[patches/](patches/)）、MI325X/H200 加载插件（[src/mi325x_packed_int4/](src/mi325x_packed_int4/)、[src/h200_packed_int4/](src/h200_packed_int4/)）；
  - 端到端与算子性能剖析（`rocprofv3` / `ncu` / 服务 Trace）与六项质量评测。

| 模块 | 文档 / 脚本 | 核心内容 |
|---|---|---|
| **`MXFP4-W4A8` 机制详解** | [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md) | E2M1 / E4M3FNUZ / E8M0 编码、指数拆分与跨度 `≤ 11` 推导、SWAR 消借位与 16 条 `v_perm_b32` 汇编逐位手推 |
| **`INT4-W4A8` 机制详解** | [docs/mechanism-int4-w4a8.md](docs/mechanism-int4-w4a8.md) | 逐通道 MSE 重量化、`[16, 32]` MFMA tile 重排与字内预排、CK 13 条指令寄存器解包（含 `1/16` 补偿）与两阶段执行流程 |
| **基线与淘汰路径** | [docs/mi325x-baselines.md](docs/mi325x-baselines.md) | `MXFP4-W4A16 (default)` vs `(tuned)`；`FP8-W8A8` 淘汰分析（TP4/EP4 +59.47 GiB/卡、Roofline 访存受限） |
| **`MXFP4-W4A8` 实测专题** | [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md) | 40 层指数跨度检查、616→441 μs ISA/计数器迭代、`num_stages=2` 负结果、Triton vs CK 后端选型、Roofline 与 scale 释放 |
| **`INT4-W4A8` 实测专题** | [docs/mi325x-int4-w4a8.md](docs/mi325x-int4-w4a8.md) | 加载适配与 CK `swiglu_limit=10` 融合补丁、EP2 性能对照与 tile 调优、Expert TP1–TP8 扩展分析 |
| **质量与机制专题** | [docs/quality-analysis.md](docs/quality-analysis.md) | 固定前缀 Logits 与 40 层逐层对照、GPQA 五轮与三轮 `thinking=on`、AA-Omniscience v1.1/v1.0、AA-LCR / HLE 与机制解释 |
| **H200 跨平台专题** | [docs/h200-cross-platform.md](docs/h200-cross-platform.md) | 四卡 C16/32/64 对照（Marlin / CUTLASS / Humming）、单卡 EP4 六档 Graph 延迟与 `ncu` 逐 kernel 拆解 |
| **统一启动与复现** | [scripts/reproduce.md](scripts/reproduce.md) | 通过 `MOE_MODE=strong_a16\|exact_fp8\|packed_int4` 加载本仓库 `src/` 的原生 `vllm serve`、压测、评测与 profiling 命令 |

```bash
# 容器内加载本仓库 src/ 启动任一 MI325X 路径（默认 TP2/EP2，8K/1K 压测配置）
MOE_MODE=strong_a16  bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A16 (tuned)
MOE_MODE=exact_fp8   bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A8
MOE_MODE=packed_int4 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # INT4-W4A8
```
