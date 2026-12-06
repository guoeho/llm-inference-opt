# 非 FP4 硬件上的 MXFP4 MoE 优化：MI325X 双路径实现与 H200 跨平台对比

AMD MI325X 与 NVIDIA H200 均没有原生 FP4 矩阵指令，直接运行 `DeepSeek-V4.1-Flash` 的 MXFP4 路由专家只能退回 BF16 计算（峰值算力仅为 FP8 的一半）。本项目在保持 4-bit 压缩存储的前提下，探索将 MXFP4 MoE 接入 FP8 矩阵单元的两条路线，并在 MI325X 与 H200 上完成性能、硬件剖析与质量对照：

- **MI325X 双路径收益（2×MI325X，TP2/EP2，8K/1K）**：重量化路线 `INT4-W4A8` 吞吐 **+45.2% – +52.8%**；零重量化路线 `MXFP4-W4A8` 保持 0 新增权重误差与同等可用 KV，吞吐 **+19.7% – +23.2%**（均相对 `MXFP4-W4A16 (tuned)`）。
- **质量与一致性验证**：六项评测集（含长思维链 GPQA）均未出现退化或循环输出；逐层追踪与配对翻转一致表明零重量化 `MXFP4-W4A8` 更贴近原权重（词表 KL 为 `INT4-W4A8` 的 1/5.8）。
- **H200 跨平台反转**：在 Hopper 上同样三条格式组合中，原生保留 K32 scale 的 `MXFP4-W4A8 (Humming)` 最快（**+15.2%**），而 `INT4-W4A8 (CUTLASS)` 反落后基线 2.2%，瓶颈定位在非 GEMM 中间拆分开销。

![MI325X E2E Throughput and Mean TPOT](results/fig1_mi325x_e2e_throughput_tpot.svg)

---

## 1. 核心瓶颈与方案对比（4 种实现路径）

MI325X（gfx942）无原生 FP4 MFMA，dense FP8 MFMA 峰值是 BF16 的 2 倍。本文按 **`<HBM 权重存储格式>-<计算精度>`** 统一命名各路径（涉及基线调优区分时记为 **`MXFP4-W4A16 (default)`** 与 **`MXFP4-W4A16 (tuned)`**）。

**为什么 MXFP4 不能直接走普通 FP8 MFMA**：MXFP4 权重由 4-bit E2M1 与每 32 个 K 元素共享的 E8M0 块级 scale $`s_b = 2^{e_b - 127}`$ 组成。激活侧动态逐 token 量化产生的 $`s_A[m]`$ 不随 `k` 变化，可以提到 $`\sum_k`$ 外面；而权重侧的 $`s_b`$ 每 32 项一变，普通 MFMA 无法在 K 维连续累加结束后再分别乘回各块 $`s_b`$：

```text
No block scale:   Z[m,n] =    P0 +    P1 +    P2 +    P3
MXFP4 K32 scale:  Z[m,n] = s0·P0 + s1·P1 + s2·P2 + s3·P3
```

围绕“如何在保持 4-bit 压缩存储的同时处理 $`s_b`$ 并用上 FP8 MFMA”，评估了 4 条路径（两条 W4A8 路线的底层机制详解分别见 [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md) 与 [docs/mechanism-int4-w4a8.md](docs/mechanism-int4-w4a8.md)）：

![MI325X Three MXFP4 MoE GEMM Paths Dataflow](results/fig7_moe_three_paths_dataflow.svg)

| 路径（`<HBM 存储>-<计算精度>`） | HBM 权重存储与 K32 scale 处理 | 计算精度 | MI325X / H200 后端 | 新增权重误差 | MI325X 结论 |
|---|---|---|---|---|---|
| **`MXFP4-W4A16`**（基线） | 原 MXFP4 + K32 E8M0；留在 K-loop 逐块解成 BF16 | BF16 MFMA / TC | AITER Triton `(tuned)` / Marlin | 无 | 唯一主基线（`BM≥64` 覆写 BN128/BK128，区别于未调优 `default`） |
| **`FP8-W8A8`**（淘汰） | 加载期常驻展开为 FP8 | FP8 MFMA | AITER FP8 / — | 无 | 单卡多占 **59.47 GiB**，小 M 读字节翻倍，decode TPOT 变化 −0.99% 至 +0.43%，淘汰 |
| **`INT4-W4A8`**（重量化） | 加载期将整行 K32 scale 压成逐通道单 scale + 对称 INT4 | FP8 MFMA / TC | AITER CK / CUTLASS | 有（W13 12.91% L2） | **+45.2% – +52.8%**（吞吐最高；[机制详解](docs/mechanism-int4-w4a8.md)） |
| **`MXFP4-W4A8`**（零重量化） | 原 MXFP4 + K32 `base`（释放原 scale）；块内差折进 FP8 指数域 | FP8 MFMA / TC | 自研 Triton SWAR / Humming | **无**（激活仍为 FP8） | **+19.7% – +23.2%**（可用 KV 与基线持平；[机制详解](docs/mechanism-mxfp4-w4a8.md)） |

---

## 2. MI325X 性能实测：单层 Roofline、服务 Trace 与端到端吞吐

> **MI325X 主对照口径**：2×MI325X，vLLM `0.34.0+rocm100` / AITER `0.1.28.post1`，TP2/DP1/EP2，开启 Engram（DeepSeek-V4.1 查表记忆模块）CPU offload，输入 8192 / 输出 1024，C16–C64 每档 1 预热 + 3 正式零失败；E384 / E192 分别指单卡 384 与 EP2 每卡 192 专家。公共口径见 [methodology](../../docs/methodology.md)。

### 2.1 单卡六档 Roofline 与 `rocprofv3` 硬件计数器（真实第 0 层 E384）

同卡同批实测（原始数据：[mi325x_roofline_timing_6m.csv](results/mi325x_roofline_timing_6m.csv)、[mi325x_roofline_pmc.csv](results/mi325x_roofline_pmc.csv)）：

| 全局 M | `MXFP4-W4A16` (μs) | `MXFP4-W4A8` (μs / 加速) | `INT4-W4A8` (μs / 加速) | 关键硬件计数器（`rocprofv3` 4-pass） |
|---:|---:|---:|---:|---|
| 16 | 632.80 | **438.77 (1.44×)** | 447.63 (1.41×) | 有效 HBM 带宽：**2.65 (44.2%) → 3.83 (63.9%) / 3.57 TB/s (59.5%)** |
| 64 | 1682.33 | **1158.77 (1.45×)** | 1948.78 (0.86×) | E384 中小 M 上 CK 默认 tile 回退 |
| 256 | 2576.55 | **1806.72 (1.43×)** | 3001.24 (0.86×) | 同上，`MXFP4-W4A8` 全形状零回退 |
| 1024 | 3759.22 | **2621.94 (1.43×)** | 3179.40 (1.18×) | 进入算力过渡区，`INT4-W4A8` 反超基线 |
| 4096 | 6115.00 | 4177.42 (1.46×) | **3633.30 (1.68×)** | `MXFP4-W4A16` 走 `BM=64` 调优配置 |
| 8192 | 10519.57 | 6095.05 (1.73×) | **5530.00 (1.90×)** | 三组 MFMA 均为 5200.3 GFLOPs；有效算力 **494 → 853 / 940 TFLOPS**，`VALU/MFMA` **3.81 / 4.58 / 3.78** |

计数器解释了两端表现：
- **`M=16`（访存受限）**：`MXFP4-W4A16` 因 253M 条 BF16 解包 VALU 把有效带宽压在 **44.2%**，两条 W4A8 路径将其推高至 **59.5%–63.9%**。
- **`M=8192`（算力受限）**：FP8 MFMA 将有效算力推升至 **1.73×–1.90×**；`MXFP4-W4A8` 落后 `INT4-W4A8` 约 10%，对应 K-loop SWAR 解码带来的 +21% `VALU/MFMA` 占比（4.58 vs 3.78）。

![MI325X Roofline and Serving Step Breakdown](results/fig3_mi325x_roofline_and_trace.svg)

### 2.2 两卡纯净服务短 Trace（Prefill / Decode 分离，TP2/EP2）

同卡对（GPU 4–5）通过 `/start_profile` 分别抓取三个纯净窗口（原始表：[mi325x_trace_per_step.csv](results/mi325x_trace_per_step.csv)）：

| 纯净窗口 | 单步 Wall：`MXFP4-W4A16` → `MXFP4-W4A8` → `INT4-W4A8` (ms) | MoE 占 Wall 比例 | `MXFP4-W4A8 − INT4-W4A8` 步长差拆解 |
|---|---|---|---|
| **纯 8K Prefill** | 625.98 → 530.86 (1.18×) → **452.60 (1.38×)** | 44.5% → 35.3% → 20.4% | **+78.27 ms**：`W13 +46.61`、`W2 +44.23`、量化 +2.38、通信 −18.11 ms |
| **C32 稳态 Decode** | 31.52 → 27.16 (1.16×) → **22.97 (1.37×)** | 54.3% → 46.9% → 37.5% | **+4.19 ms**：`W13 +3.13`、`W2 +1.11`、量化 +0.03、通信 −0.52 ms |
| **C64 稳态 Decode** | 43.41 → 36.70 (1.18×) → **33.29 (1.30×)** | 54.9% → 46.8% → 41.0% | **+3.42 ms**：`W13 +2.87`、`W2 +0.71`、量化 +0.03、通信 −0.76 ms |

- **MoE 耗时占比**：在 `MXFP4-W4A16` 服务中，MoE 占纯 8K Prefill **44.5%**、稳态 Decode **54%–55%**，其余 ~45%–55% 为 MLA 注意力、Dense 线性层与通信。8K/1K 混合 E2E 增幅（如 `INT4-W4A8` C32 为 1.53×）高于孤立 C32 Decode 步长增幅（1.37×），差额来自混合步中的 8K Prefill 段与实际 batch 构成差异。
- **两路径差距定位**：两卡 EP2（每卡 192 专家）真实服务下，两条 W4A8 路径的步长差几乎全部来自 **`W13` 与 `W2` 投影本身**（C32/C64 激活量化差仅 0.03 ms）；单卡 E384 `M=64` 上 CK 的回退在 EP2（E192）C64 真实路由下并未发生（`W13+W2` 从 22.94 降至 12.31 ms）。

### 2.3 同资源三组 E2E 吞吐（TP2/DP1/EP2，8K/1K）

固定 GPU 0–1、CPU 0–31、NUMA 0 顺序执行，共 27 正式轮、4,032 请求零失败，sample CV 0.13%–0.97%（原始表：[mi325x_e2e_three_arm.csv](results/mi325x_e2e_three_arm.csv)）：

| 并发 | `MXFP4-W4A16 (tuned)` (tok/s) | `MXFP4-W4A8` (tok/s) | 提升 | `INT4-W4A8` (tok/s) | 提升 | 平均 TPOT：W4A16 → MXFP4-W4A8 → INT4-W4A8 (ms) |
|---:|---:|---:|---:|---:|---:|---|
| C16 | 441.53 | 528.47 | **+19.69%** | 641.01 | **+45.18%** | 31.98 → 26.78 → 21.92 |
| C32 | 573.67 | 698.18 | **+21.70%** | 876.80 | **+52.84%** | 50.25 → 41.04 → 32.68 |
| C64 | 699.20 | 861.20 | **+23.17%** | 1029.76 | **+47.28%** | 82.98 → 67.17 → 56.38 |

三项补充核验：
- **EP2 E192 对称 Tile 调优**：分别对两边补做对称调优后，`MXFP4-W4A8` 在 C16/32/64 再提 **+2.29% / +1.62% / +2.14%**（[e2e](results/mi325x_bonus1_exact_fp8_e2e.csv)），`INT4-W4A8` 变化 **+0.90% / −0.15% / +5.24%**（C64 中位 TPOT 降 5.50%，[e2e](results/mi325x_bonus1_ck_e2e.csv)），不改变主表排序。
- **释放原 scale 消除显存冗余**：`MXFP4-W4A8` 在加载期释放原 E8M0 scale（7.91 GiB/卡）后，可用 KV 预算由 71.41 恢复至 **79.87 GiB/卡**，与 `MXFP4-W4A16`（79.92 GiB/卡）持平，C64/C96 吞吐变化 −0.65% / +0.06%（详见 [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md)）。
- **Expert TP1–TP8 扩展验证**：`INT4-W4A8` 的 256 对齐分片已在 EP-off TP2/TP4/TP8 跑通完整 E2E，其中 8 卡 TP8 相对 `MXFP4-W4A16 (default)` 提速 **+12.0%–+21.1%**、C16 TPOT 降至 **14.63 ms**（详见 [docs/mi325x-int4-w4a8.md](docs/mi325x-int4-w4a8.md)）。

---

## 3. 模型质量与输出一致性

完整逐层曲线、激活粒度权衡、配对翻转表与机制分析见 [docs/quality-analysis.md](docs/quality-analysis.md)。

- **固定前缀 Teacher-Forcing（40 层追踪）**（[tf](results/mi325x_teacher_forcing_summary.csv)）：`MXFP4-W4A16` 两次自比零抖动（`KL=0`、`16/16`）；`MXFP4-W4A8` 平均 `KL=0.0044`（`15/16`）、L0/L39 residual 相对 L2 `1.31% / 8.44%`、路由重合 `95.57%`；`INT4-W4A8` 平均 `KL=0.0257`（`MXFP4-W4A8` 的 **5.83×**）、L0/L39 L2 `3.09% / 17.64%`、路由重合 `91.22%`。
- **`group128` 激活粒度消融**（[g128](results/mi325x_group128_gpqa_summary.csv)）：将 `MXFP4-W4A8` 切至 `MXFP4_FP8_ACT_GROUP=128` 后，KL 再降 20.4%（`0.0035`、`16/16`），GPQA 5 轮均值升至 **77.68% ± 2.12%**（+1.72 pp，约 1.3σ），但同卡 E2E 吞吐下降 **22.08%–24.23%**（低于基线），因此默认维持逐 token 量化（`ACT_GROUP=0`）。

| 评测集（条件） | `MXFP4-W4A16` | `MXFP4-W4A8` | `INT4-W4A8` | 输出一致性与长链检查 |
|---|---:|---:|---:|---|
| **GPQA Diamond**（198 题，T=0，5 轮无 judge） | **78.59% ± 0.85%** | 75.96% ± 2.04%（G128: 77.68%） | 76.77% ± 1.96% | 跨路径中位翻转：`MXFP4-W4A8` **23** vs `INT4-W4A8` 26 题 |
| **GPQA `thinking=on`**（198 题 × 3 轮，T=1.0，32K 上限） | 89.06% ± 0.77% | 88.72% ± 1.77% | 89.06% ± 1.54% | 三路径极差 0.34 pp；32K 截断 33 / 26 / 32（/594）；1,782 响应周期重复全为 **0** |
| **AA-Omniscience v1.1**（300 题，T=1.0） | Index 0.00（Acc 20.0%） | Index 2.67（幻觉率 22.2%） | Index 0.67（Acc 22.0%） | 极端对↔错翻转：`MXFP4-W4A8` **3** vs `INT4-W4A8` 10 题 |
| **AA-Omniscience v1.0**（600 题，T=0） | Index 11.83 | Index 10.83 | Index 10.83 | 逐字一致 26.2% vs 17.7%；极端翻转 **9** vs 28 题 |
| **AA-LCR v1.1**（100 题长文档，T=1.0，C16） | 53.00% | 59.00% | 61.00% | 单轮高方差；相对基线翻转：`MXFP4-W4A8` 16 vs `INT4-W4A8` 26 题 |
| **HLE 文本题**（2,158 题，T=1.0；MXFP4-W4A8 C64/余 C16） | 12.00%（259） | 11.91%（257） | 12.09%（261） | 三组极差 0.19 pp；`MXFP4-W4A8` 相对基线 142 进 / 144 退 |

**结论**：六项评测集均未出现质量崩塌或循环输出；单步词表 KL（5.83×）、40 层路由重合率（95.6% vs 91.2%）与多套评测集的极端翻转数均一致表明 **`MXFP4-W4A8` 更贴近 `MXFP4-W4A16`**。

---

## 4. H200 跨平台对比摘要

完整四卡对照、单卡 EP4 六档与 `ncu` 逐 kernel 剖析见 [docs/h200-cross-platform.md](docs/h200-cross-platform.md)：

- **四卡 E2E（TP4/EP4，8K/1K）**：
  - C16 同卡三方对照中，`INT4-W4A8 (CUTLASS)` 相对 `MXFP4-W4A16 (Marlin)` 吞吐 **−2.20%**（显存省 3.63 GiB/卡，p90 TTFT 降 28.6%，p90 TPOT 升 3.6%）；原生保留 K32 scale 的 **`MXFP4-W4A8 (Humming)`** 达 **+15.24%**。
  - C32/C64 两组不同卡组各自对比本组 Marlin：`INT4-W4A8 (CUTLASS)` 为 +4.81% / +12.92%（所在 GPU 0–3 中 GPU 2 降频至 1500 MHz），`MXFP4-W4A8 (Humming)` 为 +18.32% / +25.77%（GPU 4–7）。
- **单卡 EP4 六档 Graph 计时与 `ncu` 拆解**：
  - `M=16–8192` 下 Humming 全档最快（Graph **1.19×–2.57×**，M=8192 比 CUTLASS 快 310 μs）。
  - `ncu` 单次采样显示：`M=16` Humming 有效带宽达 **54.9%**（W13 达 77.3% 峰值，CUTLASS 受 19 个拆分 kernel 拖累仅 39.1%）；`M=8192` 下两者两个 GEMM 耗时持平（1,231 vs 1,242 μs），总差 426 μs 主要来自非 GEMM 阶段差 437 μs（CUTLASS 拆分 `act_and_mul` + FP8 量化 580 μs / 1.01 GB vs Humming `process_input` 118 μs / 140 MB）。
- **结论**：`INT4-W4A8` 的收益取决于目标平台的原生 `MXFP4-W4A8` 算子成熟度与中间阶段融合质量——MI325X 缺成熟原生 `MXFP4-W4A8` 算子故 `INT4-W4A8 (CK)` 收益突出，Hopper 上应优先使用 `MXFP4-W4A8 (Humming)`。

---

## 5. 工作范围、延伸阅读与复现

- **上游已有实现**：vLLM / AITER 原生 MoE 路由框架、`triton_mxfp4_bf16` W4A16 路径、AITER CK INT4-W4A8 两阶段流水线，以及 H200 的 Marlin / Humming / CUTLASS `CutlassExpertsW4A8Fp8` GEMM。
- **本人改动与工作**：全 40 层 E8M0 跨度审计与无损折入推导、基于 AITER MoE 路由接口编写的 `MXFP4-W4A8` Triton SWAR 解码内核与加载期 scale 释放（`src/mi325x_exact_fp8/`）、`MXFP4-W4A16` tile 调优适配器（`src/mi325x_strong_a16/`）、CK `swiglu_limit=10` 融合补丁（`patches/`）、MI325X/H200 `INT4-W4A8` 加载插件（`src/mi325x_packed_int4/`、`src/h200_packed_int4/`），以及全部性能剖析与质量评测。

| 模块 | 文档 / 脚本 | 核心内容 |
|---|---|---|
| **`MXFP4-W4A8` 机制详解** | [docs/mechanism-mxfp4-w4a8.md](docs/mechanism-mxfp4-w4a8.md) | E2M1 / E4M3FNUZ / E8M0 编码、指数拆分与跨度 `≤ 11` 推导、SWAR 消借位与 16 条 `v_perm_b32` 汇编逐位手推 |
| **`INT4-W4A8` 机制详解** | [docs/mechanism-int4-w4a8.md](docs/mechanism-int4-w4a8.md) | 逐通道 MSE 重量化、`[16, 32]` MFMA 分块与字内预排、CK 13 条指令寄存器解包（含 `1/16` 补偿）与两阶段融合数据流 |
| **基线与淘汰路径** | [docs/mi325x-baselines.md](docs/mi325x-baselines.md) | `MXFP4-W4A16 (default)` vs `(tuned)`；`FP8-W8A8` 淘汰分析（+59.47 GiB/卡、Roofline 访存受限） |
| **`MXFP4-W4A8` 实测专题** | [docs/mi325x-mxfp4-w4a8.md](docs/mi325x-mxfp4-w4a8.md) | 40 层指数跨度审计、616→441 μs ISA/计数器迭代、NS2 负结果、Triton vs CK 后端选型、Roofline 与 scale 释放 |
| **`INT4-W4A8` 实测专题** | [docs/mi325x-int4-w4a8.md](docs/mi325x-int4-w4a8.md) | 加载适配与 CK `swiglu_limit=10` 融合补丁、EP2 主基线与对称调优、Expert TP1–TP8 扩展分析 |
| **质量与机制专题** | [docs/quality-analysis.md](docs/quality-analysis.md) | 固定前缀 Logits 与 40 层追踪、GPQA 五轮与三轮 `thinking=on`、Omni v1.1/v1.0、AA-LCR / HLE 与机制解释 |
| **H200 跨平台专题** | [docs/h200-cross-platform.md](docs/h200-cross-platform.md) | 四卡 C16/32/64 对照（Marlin / CUTLASS / Humming）、单卡 EP4 六档 Graph 延迟与 `ncu` 逐 kernel 拆解 |
| **统一启动与复现** | [scripts/reproduce.md](scripts/reproduce.md) | 通过 `MOE_MODE=strong_a16\|exact_fp8\|packed_int4` 加载本仓库 `src/` 的原生 `vllm serve`、压测、评测与 profiling 命令 |

```bash
# 容器内加载本仓库 src/ 启动任一 MI325X 路径（默认 TP2/EP2，8K/1K 压测配置）
MOE_MODE=strong_a16  bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A16 (tuned)
MOE_MODE=exact_fp8   bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # MXFP4-W4A8
MOE_MODE=packed_int4 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000  # INT4-W4A8
```

已知局限与后续方向见 [ROADMAP.md](../../ROADMAP.md)。
