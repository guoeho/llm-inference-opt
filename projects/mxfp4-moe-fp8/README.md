# MI325X 上的 MXFP4 MoE 优化：双路径接入 FP8 MFMA 与 H200 跨平台对比

AMD MI325X（gfx942）没有原生 FP4 矩阵乘指令（MFMA），直接运行 `DeepSeek-V4.1-Flash` 的 MXFP4 路由专家只能退回 BF16 计算（峰值算力仅为 FP8 的一半）。本项目聚焦 **MI325X**，在保持 4-bit 权重压缩存储的前提下，实现并评测了两条将 MXFP4 MoE 接入 FP8 MFMA 的路径，并在同样缺少原生 FP4 Tensor Core 的 **NVIDIA H200** 上做跨平台对照，检验结论是否依赖硬件生态：

- **MI325X 端到端收益（2×MI325X，TP2/EP2，8K/1K，C16–C64）**：相对调优后的强基线 `MXFP4-W4A16 (tuned)`，重量化路径 `INT4-W4A8` 吞吐提升 **+45.2% – +52.8%**；零重量化路径 `MXFP4-W4A8` 无新增权重误差与常驻显存开销，吞吐提升 **+19.7% – +23.2%**（见下图）。
- **质量与输出一致性**：六项评测集（含长思维链 GPQA）均未出现质量退化或周期重复；40 层 Teacher-Forcing 追踪与逐题翻转一致表明，零重量化 `MXFP4-W4A8` 更贴近原权重（`INT4-W4A8` 的词表 KL 是其 **5.83×**）。
- **H200 跨平台反转**：在 4×H200（TP4/EP4，8K/1K）对照同样三条路径，C16 同卡下原生保留 K32 scale 的 `MXFP4-W4A8 (Humming)` 相对基线 `MXFP4-W4A16 (Marlin)` 提速 **+15.2%**，而 `INT4-W4A8 (CUTLASS)` 反而 **−2.2%**——小 M decode 被 19 个拆分 kernel 拖慢，大 M Prefill 又因 SwiGLU 与 FP8 量化未融合多出 1.01 GB 中间读写，全档落后于 Humming。

![MI325X E2E Throughput and Mean TPOT](results/fig1_mi325x_e2e_throughput_tpot.svg)

---

## 1. 核心瓶颈与方案取舍

MI325X 的 FP8 MFMA 峰值算力是 BF16 的 2 倍，但 MXFP4 权重无法直接走普通 FP8 MFMA。对单行点积 $`Z[m,n] = \sum_k A[m,k] W[n,k]`$，MXFP4 权重由 4-bit E2M1 数值与每 32 个 K 元素共享的 E8M0 块级 scale $`s_b = 2^{e_b - 127}`$ 组成：激活侧动态逐 token 量化产生的 $`s_A[m]`$ 不随 `k` 变化，可以提到求和号外统一乘回；权重侧的 $`s_b`$ 每 32 项一变，普通 MFMA 无法在整条 K 维累加结束后再分别乘回各块 $`s_b`$。以 `K = 128`（4 个 K32 块，每块未缩放乘积和记为 `P0..P3`）为例：

```text
No block scale:   Z[m,n] =    P0 +    P1 +    P2 +    P3
MXFP4 K32 scale:  Z[m,n] = s0·P0 + s1·P1 + s2·P2 + s3·P3
```

本文统一按 **`<HBM 存储格式>-<计算精度>`** 命名各路径。围绕如何突破 BF16 基线瓶颈，在 MI325X 上评估了 4 条路径——原生 BF16 基线、直接展开成 FP8 的淘汰路径，以及保持 4-bit 存储接入 FP8 MFMA 的两条核心路径：

| 路径（`<HBM 存储>-<计算精度>`） | HBM 权重存储与 K32 scale 处理 | 计算精度 | MI325X / H200 后端 | 新增权重误差 | MI325X E2E 结论 |
|---|---|---|---|---|---|
| **`MXFP4-W4A16`**（基线） | 原 MXFP4 + K32 E8M0；在 K-loop 逐块解成 BF16 | BF16 MFMA / TC | AITER Triton / Marlin | 无 | 主基线（`BM ≥ 64` 调优 tile，较默认提速 17.0%–26.8%） |
| **`FP8-W8A8`**（淘汰） | 加载期直接展开为常驻 FP8 | FP8 MFMA | AITER FP8 / — | 无 | TP4/EP4 单卡多占 **59.47 GiB**（4 卡合计约 **238 GiB**，2 卡放不下）；8K/1K decode TPOT 仅 −0.99% 至 +0.43%，淘汰 |
| **`INT4-W4A8`**（重量化） | 加载期将整行 K32 scale 压成逐通道单 scale + 对称 INT4；CK GEMM1 epilogue 融合 `swiglu_limit=10` | FP8 MFMA / TC | AITER CK / CUTLASS | 有（W13 权重相对 L2 12.91%） | 2×MI325X **+45.2% – +52.8%**（吞吐最高；[机制详解](docs/mechanism-int4-w4a8.md)） |
| **`MXFP4-W4A8`**（零重量化） | 原 MXFP4 + K32 `base`（释放原 scale）；块内差折进 FP8 指数域 | FP8 MFMA / TC | 自研 Triton SWAR / Humming | **无** | 2×MI325X **+19.7% – +23.2%**（可用 KV 与基线持平；[机制详解](docs/mechanism-mxfp4-w4a8.md)） |

下图对比保持 4-bit 存储的三条路径在加载期准备、HBM 存储、K-loop 解码与 epilogue 缩放上的差异（两条 W4A8 路径的底层推导分别见 [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md) 与 [docs/mechanism-int4-w4a8.md](docs/mechanism-int4-w4a8.md)）：

![MI325X Three MXFP4 MoE GEMM Paths Dataflow](results/fig7_moe_three_paths_dataflow.svg)

---

## 2. MI325X 性能验证：单层算子 → 真实服务单步 → 端到端吞吐

确定两条 W4A8 路径后，性能评测前先锁定公平对照基线与统一口径，再按“单层算子极限 → 真实服务单步占比 → 整机端到端吞吐”逐层验证加速来源，避免把局部算子收益误当成端到端结论。

> **基线先调优（`default` → `tuned`）**：排查发现 vLLM 原生 `MXFP4-W4A16` 的默认 tile 配置（`default`）在 `BM ≥ 64` 下偏保守。为避免拿弱基线作对照，先在不改算子计算逻辑的前提下为 `BM ≥ 64` 覆写更优 tile（`BN=128, BK=128`），使基线自身在 TP2/EP2（C16–C64）吞吐先提升 **+17.0% – +26.8%**，以此作为强基线 **`MXFP4-W4A16 (tuned)`**（详见 [docs/mi325x-baselines.md](docs/mi325x-baselines.md)）。**后文凡未特别标注 `(default)` 的 `MXFP4-W4A16`，均指该强基线 `(tuned)`。**
>
> **MI325X 主对照口径**：2×MI325X，vLLM `0.34.0+rocm100` / AITER `0.1.28.post1`，TP2/DP1/EP2，开启 Engram（DeepSeek-V4.1 查表记忆模块）CPU offload，输入 8192 / 输出 1024，C16–C64 每档 1 预热 + 3 正式零失败；E384 / E192 分别指单卡 384 与 EP2 每卡 192 专家。公共口径见 [methodology](../../docs/methodology.md)。

### 2.1 单卡单层 MoE 扫描与 `rocprofv3` 硬件计数器

不含注意力、共享专家与跨卡通信，先在单卡上用第 0 层全部 384 个真实专家（E384，top-6 路由）测量**完整单层路由 MoE 一次前向**的耗时（覆盖 `top-k 路由 → 排序分桶 → W13 + SwiGLU → W2 + 加权累加`，两条 W4A8 路径含激活 FP8 量化；HIP Graph replay 5 轮均值，原始数据：[mi325x_roofline_timing_6m.csv](results/mi325x_roofline_timing_6m.csv)）。

按额定 dense 算力 1,307 / 2,615 TFLOPS 与 6 TB/s HBM 计，MI325X 理论 Roofline 拐点为 BF16 约 218 FLOPs/B、FP8 约 436 FLOPs/B。对 E384（top-6、4-bit 权重含 K32 scale 约 `0.531 B/param`），每专家平均分到 $`m_e = 6M / 384 = M / 64`$ 个 token，逻辑算术强度约 $`2 m_e / 0.531 \approx 3.76\,m_e`$（计入激活读写略低，推算明细见 [mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md#41-全形状-roofline-与硬件计数器单卡-e384)）：因此 **`M = 4096`**（$`m_e = 64`$）刚好踩上 BF16 拐点，**`M = 8192`**（$`m_e = 128`$）逼近 FP8 拐点。以下沿 `M = 16 → 8192` 扫描六档，并在两端（`M = 16`、`M = 8192`）用 `rocprofv3` 采集硬件性能计数器：

| 输入 Token 数 `M`（每专家平均 $`m_e`$） | `MXFP4-W4A16` 单层耗时 (μs) | `MXFP4-W4A8` (μs / 加速) | `INT4-W4A8` (μs / 加速) | 区间与现象 |
|---|---:|---:|---:|---|
| 16（0.25） | 632.80 | **438.77 (1.44×)** | 447.63 (1.41×) | 深度访存受限，两条 W4A8 均加速 ~1.4× |
| 64（1.0） | 1682.33 | **1158.77 (1.45×)** | 1948.78 (0.86×) | E384 中小 M 下 CK 默认 tile 回退 |
| 256（4.0） | 2576.55 | **1806.72 (1.43×)** | 3001.24 (0.86×) | 同上，`MXFP4-W4A8` 全形状零回退 |
| 1024（16） | 3759.22 | **2621.94 (1.43×)** | 3179.40 (1.18×) | 填满 `BM=16`，`INT4-W4A8` 走出回退并反超基线 |
| 4096（64） | 6115.00 | 4177.42 (1.46×) | **3633.30 (1.68×)** | 踩上 BF16 理论拐点；基线命中 `BM ≥ 64` 调优 |
| 8192（128） | 10519.57 | 6095.05 (1.73×) | **5530.00 (1.90×)** | 逼近 FP8 理论拐点，FP8 MFMA 拉开差距 |

`rocprofv3` 硬件计数器（[mi325x_roofline_pmc.csv](results/mi325x_roofline_pmc.csv)）解释了两端表现：
- **`M = 16`（深度访存受限；因 `BM=16` 分块补零，硬件实测算术强度 60–126 FLOPs/B）**：`MXFP4-W4A16` 总 VALU 指令数高达 253M（为两条 W4A8 路径的 1.8×–2.3×），BF16 解包开销将有效 HBM 带宽压在 **2.65 TB/s（44.2%）**；两条 W4A8 路径将其提升至 **3.83 TB/s（63.9%）** 与 **3.57 TB/s（59.5%）**。
- **`M = 8192`（算力受限，两条 W4A8 实测 372–425 FLOPs/B）**：三组 MFMA 浮点量相同（5,200.3 GFLOPs），FP8 MFMA 将有效算力由 **494 TFLOPS** 提升至 **853 / 940 TFLOPS（1.73×–1.90×）**；`MXFP4-W4A8` 慢于 `INT4-W4A8` 约 10%，对应 K-loop SWAR 解码多出的 +21% `VALU/MFMA` 占比（4.58 vs 3.78）。

![MI325X Single-Layer E384 Speedup and rocprofv3 Hardware Counters](results/fig3a_mi325x_roofline_pmc.svg)

*图注：左图为单卡 E384 六档加速比曲线；右图为 `rocprofv3` 硬件计数器实测的 `M = 16` 有效 HBM 带宽与 `M = 8192` 有效算力归因。*

### 2.2 两卡真实服务单步拆解（纯 Prefill 与稳态 Decode）

单层测出两个待确认问题：① 放进含注意力与通信的真实服务里，MoE 究竟占整步多大比例？② 上表 `M = 64/256` 中 `INT4-W4A8` 的 0.86× 回退，在真实 EP2（每卡 192 专家）Decode 下会发生吗？为此，在同一卡对（GPU 4–5）上用 `/start_profile` 抓取三个单阶段窗口（不混跑 Prefill 与 Decode，原始表：[mi325x_trace_per_step.csv](results/mi325x_trace_per_step.csv)）：

| 测试窗口 | 单步 Wall：`MXFP4-W4A16` → `MXFP4-W4A8` → `INT4-W4A8` (ms) | MoE 占 Wall 比例 | `MXFP4-W4A8 − INT4-W4A8` 步长差主要分项 |
|---|---|---|---|
| **纯 8K Prefill** | 625.98 → 530.86 (1.18×) → **452.60 (1.38×)** | 44.5% → 35.3% → 20.4% | **+78.27 ms**：`W13 +46.61`、`W2 +44.23`、量化 +2.38、通信 −18.11 ms |
| **C32 稳态 Decode** | 31.52 → 27.16 (1.16×) → **22.97 (1.37×)** | 54.3% → 46.9% → 37.5% | **+4.19 ms**：`W13 +3.13`、`W2 +1.11`、量化 +0.03、通信 −0.52 ms |
| **C64 稳态 Decode** | 43.41 → 36.70 (1.18×) → **33.29 (1.30×)** | 54.9% → 46.8% → 41.0% | **+3.42 ms**：`W13 +2.87`、`W2 +0.71`、量化 +0.03、通信 −0.76 ms |

- **回答①（MoE 占比）**：基线服务中 MoE 占纯 8K Prefill **44.5%**、稳态 Decode **54%–55%**，其余耗时来自 MLA 注意力、Dense 线性层与通信——这解释了为何单层近 1.9× 的加速传导到整步约为 1.3×–1.4×。
- **回答②（回退与两路径差距）**：单卡 E384 `M = 64` 上 CK 的回退在真实 EP2（E192）C64 路由下并未发生——相对 `MXFP4-W4A16`，`INT4-W4A8` 的 `W13 + W2` 耗时从 22.94 降至 12.31 ms。两条 W4A8 路径的步长差几乎全来自 **`W13` 与 `W2` GEMM 本身**，C32/C64 激活量化仅差 0.03 ms（表中通信差为负，反映 `INT4-W4A8` 通信等待更长；其余微小差额来自路由与非 MoE 项）。

![MI325X TP2/EP2 Serving Step Breakdown and W4A8 Gap Attribution](results/fig3b_mi325x_serving_trace.svg)

*图注：左图为两卡 EP2 三个单阶段窗口（纯 8K Prefill 与稳态 Decode）的归一化单步耗时拆解；右图为 `MXFP4-W4A8 − INT4-W4A8` 的步长差归因（正值表示 `MXFP4-W4A8` 更慢）。*

### 2.3 两卡端到端吞吐与三项补充核验（TP2/DP1/EP2，8K/1K）

最后进入完整的 8K/1K 混合负载 E2E 对照（固定 GPU 0–1、CPU 0–31、NUMA 0 顺序执行，27 正式轮共 4,032 请求零失败，轮间 CV 0.13%–0.97%；原始表：[mi325x_e2e_three_arm.csv](results/mi325x_e2e_three_arm.csv)）：

| 并发 | `MXFP4-W4A16 (tuned)` (tok/s) | `MXFP4-W4A8` (tok/s) | 相对基线提升 | `INT4-W4A8` (tok/s) | 相对基线提升 | 平均 TPOT：`MXFP4-W4A16` → `MXFP4-W4A8` → `INT4-W4A8` (ms) |
|---:|---:|---:|---:|---:|---:|---|
| C16 | 441.53 | 528.47 | **+19.69%** | 641.01 | **+45.18%** | 31.98 → 26.78 → 21.92 |
| C32 | 573.67 | 698.18 | **+21.70%** | 876.80 | **+52.84%** | 50.25 → 41.04 → 32.68 |
| C64 | 699.20 | 861.20 | **+23.17%** | 1029.76 | **+47.28%** | 82.98 → 67.17 → 56.38 |

围绕上述主表，进一步核验了三个关键工程问题：
- **对称 Tile 调优（排除调优不公平）**：对两条 W4A8 路径在 EP2（E192）上补做对称调优后，C16 / C32 / C64 吞吐变化：`MXFP4-W4A8` 再提 **+2.29% / +1.62% / +2.14%**（[e2e](results/mi325x_bonus1_exact_fp8_e2e.csv)），`INT4-W4A8` 为 **+0.90% / −0.15% / +5.24%**（[e2e](results/mi325x_bonus1_ck_e2e.csv)），主表排序不变。
- **释放原 scale（消除 `MXFP4-W4A8` 显存冗余）**：加载期预计算 `base` 后立即释放原 E8M0 scale（张量占 7.91 GiB/卡，连同分配器开销共降 8.44 GiB/卡），可用 KV 由 71.41 恢复至 **79.87 GiB/卡**，与基线（79.92 GiB/卡）持平且 C64/C96 吞吐无损失（−0.65% / +0.06%，见 [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md)）。
- **Expert TP 扩展（EP2 → EP-off TP2/TP4/TP8）**：`INT4-W4A8` 的 256 对齐分片在 EP-off TP2/TP4/TP8 跑通完整 E2E；8 卡 TP8 相对 `MXFP4-W4A16 (default)` 提速 **+12.0%–+21.1%**，C16 平均 TPOT 降至 **14.63 ms**（EP-off TP2–TP8 未另测 `tuned` 基线，详见 [docs/mi325x-int4-w4a8.md](docs/mi325x-int4-w4a8.md)）。

---

## 3. 精度代价验证：模型质量与输出一致性

第 2 节证明了 `INT4-W4A8` 速度最快，但它在 `W13` 上把每行 160 个 K32 scale 压成 1 个，带来了 **12.91%** 的权重重构相对 L2 误差。这笔误差放到 40 层大模型和真实评测集里影响多大？零重量化的 `MXFP4-W4A8` 又是否真的更保真？完整逐层曲线与三层机制解释见 [docs/quality-analysis.md](docs/quality-analysis.md)。

- **微观 40 层 Teacher-Forcing 追踪**（[teacher-forcing 数据](results/mi325x_teacher_forcing_summary.csv)）：16 条固定前缀下 `MXFP4-W4A16` 自比零抖动（`KL = 0`，top-1 16/16 一致）。相对该参考，`MXFP4-W4A8` 的词表 KL 为 **0.0044**、L39 残差相对 L2 为 **8.44%**、40 层平均路由重合 **95.57%**；而 `INT4-W4A8` 的 KL 升至 **0.0257**（**5.83×**）、L39 残差相对 L2 达 **17.64%**、路由重合降至 **91.22%**。

![MI325X 40-Layer Residual L2, Top-6 Route Overlap, and Final Logits KL](results/fig4_mi325x_teacher_forcing.svg)

*图注：左图为 40 层残差相对 L2 演化（首层即稀释至 1.3% / 3.1%，末层 8.4% vs 17.6%）；右图为逐层 Top-6 专家路由重合率与最终词表 KL 对比。*

六项真实下游评测集结果如下：

| 评测集（条件） | `MXFP4-W4A16` | `MXFP4-W4A8` | `INT4-W4A8` | 输出一致性与长链检查 |
|---|---:|---:|---:|---|
| **GPQA Diamond**（198 题，T=0，5 轮无 judge） | **78.59% ± 0.85%** | 75.96% ± 2.04%（group128: 77.68%，见下） | 76.77% ± 1.96% | 相对基线中位翻转：`MXFP4-W4A8` **23** vs `INT4-W4A8` 26 题（基线组内自重跑 23.5 题） |
| **GPQA `thinking=on`**（198 题 × 3 轮，T=1.0，32K 上限） | 89.06% ± 0.77% | 88.72% ± 1.77% | 89.06% ± 1.54% | 三路径极差 0.34 pp；32K 截断 33 / 26 / 32（/594）；1,782 响应周期重复全为 **0** |
| **AA-Omniscience v1.1**（300 题，T=1.0） | Index 0.00（Acc 20.0%） | Index 2.67（Acc 20.3%） | Index 0.67（Acc 22.0%） | 幻觉率 25.0% / **22.2%** / 27.4%；极端对↔错翻转 `MXFP4-W4A8` **3** vs `INT4-W4A8` 10 题 |
| **AA-Omniscience v1.0**（600 题，T=0） | Index 11.83 | Index 10.83 | Index 10.83 | 逐字一致 26.2% vs 17.7%，极端翻转 **9** vs 28 题（基线重跑逐字 51.8%，极端翻转 5 题） |
| **AA-LCR v1.1**（100 题长文档，T=1.0，C16） | 53.00% | 59.00% | 61.00% | 单轮高方差；相对基线翻转：`MXFP4-W4A8` 16 vs `INT4-W4A8` 26 题 |
| **HLE 文本题**（2,158 题，T=1.0；MXFP4-W4A8 C64/余 C16） | 12.00%（259） | 11.91%（257） | 12.09%（261） | 三组极差 0.19 pp；`MXFP4-W4A8` 相对基线 142 错→对 / 144 对→错 |

- **`group128` 激活粒度消融**（[group128 数据](results/mi325x_group128_gpqa_summary.csv)）：将 `MXFP4-W4A8` 切至 `ACT_GROUP=128` 后，词表 KL 再降 20.4%（`0.0035`，top-1 16/16 一致），GPQA 五轮均值由 75.96% 升至 **77.68% ± 2.12%**（+1.72 pp）；但同卡 E2E 吞吐下降 **22.08%–24.23%**（低于基线），因此默认维持逐 token 量化（`ACT_GROUP=0`）。

**结论**：单层 MoE 误差并入残差主干后在首层即被稀释 3.2×–6.3×，叠加平均 8.1 的 logits margin，六项评测集均未出现质量退化或周期重复；但 `INT4-W4A8` 的词表 KL 是 `MXFP4-W4A8` 的 **5.83×**，结合路由重合率（95.6% vs 91.2%）和多套评测集的极端翻转数，**零重量化 `MXFP4-W4A8` 更贴近原权重**。

---

## 4. 换到 H200 还成立吗？跨平台对比与反转

在 MI325X 上，重量化 `INT4-W4A8` 的端到端吞吐最高。那么把完全相同的三条格式路径迁移到同样没有原生 FP4 Tensor Core 的 **NVIDIA H200（Hopper / SM90）**，重量化 INT4 是否依然划算？答案发生了**反转**（完整四卡对照与 `ncu` 拆解见 [docs/h200-cross-platform.md](docs/h200-cross-platform.md)）：

![H200 Cross-Platform Comparison](results/fig2_h200_cross_platform.svg)

*图注：左图为 4×H200 TP4/EP4 三档并发相对同卡组 Marlin 的端到端增益；右图为单卡 EP4（96 专家）六档 CUDA Graph 加速比。*

- **四卡 E2E（TP4/EP4，8K/1K）**：
  - C16 同卡三方对照中，原生保留 K32 scale 的 **`MXFP4-W4A8 (Humming)`** 相对 `MXFP4-W4A16 (Marlin)` 提速 **+15.24%**；而 `INT4-W4A8 (CUTLASS)` 反而 **−2.20%**（Prefill Mean TTFT 虽省 530 ms、p90 降 28.6%，但 1,023 个 decode 步平均每步慢 0.94 ms、累计多花 960 ms，拖低整体吞吐）。
  - C32/C64 下两条路径各自与同卡组 Marlin 对照：`MXFP4-W4A8 (Humming)` 在 GPU 4–7 达 **+18.32% / +25.77%**，`INT4-W4A8 (CUTLASS)` 在 GPU 0–3 为 +4.81% / +12.92%（该组 GPU 2 降频至 1500 MHz，故仅与各自同卡组 Marlin 比较，不做跨卡组绝对值对比）。
- **单卡 EP4 六档 Graph 计时与 `ncu` 归因（96 本地专家）**：
  - **CUDA Graph（21 轮中位）**：`M = 16–8192` 下 Humming 相对 Marlin 全档最快（**1.19×–2.57×**），`M = 8192` 比 CUTLASS 快 **310 μs**。
  - **`ncu` 单次调用拆解（与 Graph 计时口径不同）**：
    - **小 M（`M = 16`）**：Humming 有效 HBM 带宽达 **54.9%**（峰值 4.8 TB/s；W13 达 77.3%），而 CUTLASS 被 19 个拆分 kernel 拖低到 39.1%。
    - **大 M（`M = 8192`）**：两者的 W13 + W2 GEMM 耗时基本持平（1,231 vs 1,242 μs），**426 μs** 总差几乎全来自非 GEMM 阶段——CUTLASS 拆分执行 `act_and_mul` 与 FP8 量化耗去 **580 μs / 1.01 GB**，而 Humming 将其融进 `process_input`，仅耗 **118 μs / 140 MB**。
- **跨平台结论**：`INT4-W4A8` 并非跨硬件通解，是否划算取决于目标平台原生 `MXFP4-W4A8` 算子的成熟度与周边融合质量。MI325X 缺成熟原生 `MXFP4-W4A8` 后端，故融合了 `swiglu_limit=10` 的 `INT4-W4A8 (CK)` 收益突出；Hopper 上应优先选 `MXFP4-W4A8 (Humming)`，无需承担有损重量化。

---

## 5. 工作范围、专题索引与复现

- **上游已有实现**：vLLM / AITER 原生 MoE 路由框架、`triton_mxfp4_bf16` W4A16 路径、AITER CK `INT4-W4A8` 两阶段执行流程，以及 H200 的 Marlin / Humming / CUTLASS `CutlassExpertsW4A8Fp8` GEMM。
- **本人改动与工作**：
  - `MXFP4-W4A8`：全 40 层 E8M0 跨度审计与无损折入推导、基于 AITER 接口的 Triton SWAR 解码 kernel 与加载期 scale 释放（[src/mi325x_exact_fp8/](src/mi325x_exact_fp8/)）；
  - 基线与 `INT4-W4A8`：`MXFP4-W4A16` tile 调优适配器（[src/mi325x_strong_a16/](src/mi325x_strong_a16/)）、CK `swiglu_limit=10` 融合补丁（[patches/](patches/)）、MI325X/H200 加载插件（[src/mi325x_packed_int4/](src/mi325x_packed_int4/)、[src/h200_packed_int4/](src/h200_packed_int4/)）；
  - 全链路性能剖析（`rocprofv3` / `ncu` / 服务 Trace）与六项质量评测。

| 模块 | 文档 / 脚本 | 核心内容 |
|---|---|---|
| **`MXFP4-W4A8` 机制详解** | [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md) | E2M1 / E4M3FNUZ / E8M0 编码、指数拆分与跨度 `≤ 11` 推导、SWAR 消借位与 16 条 `v_perm_b32` 汇编逐位手推 |
| **`INT4-W4A8` 机制详解** | [docs/mechanism-int4-w4a8.md](docs/mechanism-int4-w4a8.md) | 逐通道 MSE 重量化、`[16, 32]` MFMA tile 重排与字内预排、CK 13 条指令寄存器解包（含 `1/16` 补偿）与两阶段执行流程 |
| **基线与淘汰路径** | [docs/mi325x-baselines.md](docs/mi325x-baselines.md) | `MXFP4-W4A16 (default)` vs `(tuned)`；`FP8-W8A8` 淘汰分析（TP4/EP4 +59.47 GiB/卡、Roofline 访存受限） |
| **`MXFP4-W4A8` 实测专题** | [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md) | 40 层指数跨度审计、616→441 μs ISA/计数器迭代、`num_stages=2` 负结果、Triton vs CK 后端选型、Roofline 与 scale 释放 |
| **`INT4-W4A8` 实测专题** | [docs/mi325x-int4-w4a8.md](docs/mi325x-int4-w4a8.md) | 加载适配与 CK `swiglu_limit=10` 融合补丁、EP2 主对照与对称调优、Expert TP1–TP8 扩展分析 |
| **质量与机制专题** | [docs/quality-analysis.md](docs/quality-analysis.md) | 固定前缀 Logits 与 40 层追踪、GPQA 五轮与三轮 `thinking=on`、AA-Omniscience v1.1/v1.0、AA-LCR / HLE 与机制解释 |
| **H200 跨平台专题** | [docs/h200-cross-platform.md](docs/h200-cross-platform.md) | 四卡 C16/32/64 对照（Marlin / CUTLASS / Humming）、单卡 EP4 六档 Graph 延迟与 `ncu` 逐 kernel 拆解 |
| **统一启动与复现** | [scripts/reproduce.md](scripts/reproduce.md) | 通过 `MOE_MODE=strong_a16\|exact_fp8\|packed_int4` 加载本仓库 `src/` 的原生 `vllm serve`、压测、评测与 profiling 命令 |

```bash
# 容器内加载本仓库 src/ 启动任一 MI325X 路径（默认 TP2/EP2，8K/1K 压测配置）
MOE_MODE=strong_a16  bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A16 (tuned)
MOE_MODE=exact_fp8   bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A8
MOE_MODE=packed_int4 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # INT4-W4A8
```

已知局限与后续方向见 [ROADMAP.md](../../ROADMAP.md)。
