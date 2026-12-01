# H200 跨平台对比（Hopper / SM90）

本专题在 NVIDIA H200（Hopper / SM90）上对比与 MI325X 完全对应的三条格式路径，验证 MI325X 的 `INT4-W4A8` 重量化思路迁移到 Hopper 生态后是否仍然划算。三组均用后端原生实现，未加自定义融合：

- **`MXFP4-W4A16 (Marlin)`（基线）**：vLLM 内置后端，保留原始 MXFP4 专家权重 + BF16 激活。
- **`MXFP4-W4A8 (Humming)`**：vLLM 内置后端，保留原始 MXFP4 权重及 K32 scale + group-128 动态 FP8 激活（实测命中 `grouped_contiguous`）。
- **`INT4-W4A8 (CUTLASS)`**：复用 vLLM 内置 `CutlassExpertsW4A8Fp8` GEMM，通过本人编写的加载插件 [dsv41_cutlass.py](../src/h200_packed_int4/dsv41_cutlass.py) 将 DeepSeek MXFP4 权重在加载期重量化为逐输出通道 INT4 并打包重排。

原始数据：[h200_e2e_rounds.csv](../results/h200_e2e_rounds.csv)、[h200_ep4_three_way_timing.csv](../results/h200_ep4_three_way_timing.csv)、[h200_ep4_three_way_ncu.csv](../results/h200_ep4_three_way_ncu.csv)。

![H200 Cross-Platform Comparison](../results/fig2_h200_cross_platform.svg)

---

## 1. 四卡端到端对照（TP4 / EP4，8K 输入 / 1K 输出）

条件：4×H200，vLLM `0.34.0`（`62d4bc3c7`），TP4/DP1/EP4/PP1，专家权重常驻显存，仅 Engram CPU offload，`FULL_DECODE_ONLY`，每档 1 预热 + 3 正式零失败，吞吐与 p90 均为三轮算术均值。

| 并发 | GPU 卡组 | `MXFP4-W4A16` (Marlin, tok/s) | `INT4-W4A8` (CUTLASS, tok/s) | `MXFP4-W4A8` (Humming, tok/s) |
|---|---|---:|---:|---:|
| **C16** | 0–3（同卡三组） | 852.20 | 833.44 (**−2.20%**) | **982.04 (+15.24%)** |
| **C32** | 0–3 | 1164.52 | 1220.54 (**+4.81%**) | — |
| **C32** | 4–7 | 1342.09 | — | 1587.99 (**+18.32%**) |
| **C64** | 0–3 | 1500.85 | 1694.76 (**+12.92%**) | — |
| **C64** | 4–7 | 1742.61 | — | 2191.62 (**+25.77%**) |

- 每行均以同卡组 Marlin 为分母。C32/C64 的 CUTLASS 与 Humming 处于不同卡组，未做同卡直接对比；且 CUTLASS 所在的 GPU 0–3 中 GPU 2 降频至 1500 MHz（其余 1980 MHz），导致 GPU 4–7 的 Marlin 比 GPU 0–3 快 15.3%，因此不做跨卡组绝对值比较。
- **C16 同卡明细（GPU 0–3 三轮均值）**：`INT4-W4A8 (CUTLASS)` 比 Marlin 少占 **3.63 GiB/卡**（67.52 vs 71.15 GiB），mean TTFT 从 1,698 降至 **1,168 ms**（省 530 ms；p90 TTFT 3.04 → 2.17 s，−28.6%），但 mean TPOT 从 17.11 升至 **18.05 ms**（1,023 个 decode 步累计多花 **960 ms**；p90 TPOT 17.82 → 18.47 ms，+3.6%）；`MXFP4-W4A8 (Humming)` 的 mean TTFT 为 1,292 ms（p90 2.22 s）、mean TPOT 低至 **15.02 ms**（p90 15.54 ms，−12.8%）。

---

## 2. 单卡 EP4 六档 CUDA Graph 对照与数值核验（96 本地专家）

在单张满频 H200（GPU 0，绑定本地 NUMA 0，空闲 1980 MHz）上使用真实 DeepSeek-V4.1-Flash 第 0 层专家 0–95（`H=5120, I=2304`）、相同 BF16 输入与 384 专家 top-6 路由（`M=8192` 含 12,320 条本地路由，均值 128.33 条/本地专家），三组均使用正式后端并保持 `swiglu_limit=10`。采用 21 轮循环轮换顺序的 CUDA Graph replay（每轮 8 次局部 MoE 调用），计时涵盖路由重排/对齐、所需激活量化、W13、SwiGLU、W2 与加权归约，排除全局 top-k、跨 rank 通信、共享专家及权重转换；允许自然 boost 调频（[h200_ep4_three_way_timing.csv](../results/h200_ep4_three_way_timing.csv)）：

| 全局 M | `MXFP4-W4A16` Marlin (μs) | `INT4-W4A8` CUTLASS (μs / 加速) | `MXFP4-W4A8` Humming (μs / 加速) | 轮间 SM 频率中位 (MHz) |
|---:|---:|---:|---:|---|
| **16** | 169.59 | 211.66 (**0.80×**) | **142.47 (1.19×)** | 1980 / 1980 / 1980 |
| **64** | 462.79 | 510.82 (**0.91×**) | **337.12 (1.37×)** | 1980 / 1980 / 1980 |
| **192** | 650.42 | 719.98 (**0.90×**) | **471.18 (1.38×)** | 1980 / 1980 / 1980 |
| **1024** | 1,041.95 | 822.23 (**1.27×**) | **651.37 (1.60×)** | 1980 / 1980 / 1980 |
| **4096** | 2,557.33 | 1,612.22 (**1.59×**) | **1,035.62 (2.47×)** | 1950 / 1950 / 1950 |
| **8192** | 4,226.07 | 1,954.85 (**2.16×**) | **1,644.78 (2.57×)** | 1890 / 1935 / 1965 |

- **数值门禁（前 8 行相对 FP32 参考，`M = 64`）**：相对原始 MXFP4 FP32 参考的相对 L2 依次为 **0.439%（Marlin）**、**20.342%（CUTLASS）**、**4.300%（Humming）**；CUTLASS 相对同一重构 INT4 权重的 FP32 参考为 **4.516%**（其余约 16% 来自逐通道 INT4 重量化误差，与 MI325X 侧测量完全吻合）。
- **曲线规律**：`MXFP4-W4A8 (Humming)` 在全部 6 档均最快（Graph **1.19× – 2.57×**，M=8192 比 CUTLASS 快 **310 μs**）；`INT4-W4A8 (CUTLASS)` 在 `M = 16–192` 慢于 Marlin（0.80×–0.91×），直到 `M ≥ 1024` 才反超（1.27×–2.16×）。这与上节四卡 C16 实测吻合：CUTLASS 在 Prefill（大 M）省下 530 ms，但 1,023 个小 M decode 步累计多花 960 ms，总吞吐反降 2.20%。

---

## 3. Nsight Compute（`M = 16 / 8192`）逐 Kernel 拆解与硬件归因

使用 NCU 2025.2.1（`--clock-control none --cache-control none`）在预热后对单次普通 MoE 调用采样（单次 profile 耗时与 CUDA Graph replay 口径不同，不直接混比；有效 HBM 带宽按实测 DRAM 总读写字节除以 kernel 总耗时，额定峰值取 H200 4.8 TB/s；有效 TFLOPS 按逻辑 GEMM FLOPs `6 × 5120 × 2304 × 本地路由数` 除以同一总耗时；[h200_ep4_three_way_ncu.csv](../results/h200_ep4_three_way_ncu.csv)）：

| M / 路径（后端） | Kernel 数 | W13 (μs) | W2 (μs) | 其余 Kernel 合计 (μs) | 总耗时 (μs) | 有效 HBM 带宽 (GB/s / 峰值) | Tensor 活跃度 / 有效算力 | 整段算术强度 (FLOPs/B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **16 · `MXFP4-W4A16` (Marlin)** | 7 | 104.00 | 56.77 | **17.44** | 178.21 | 2,276.6（47.4%） | 10.5% / 11.1 TF | 4.88 |
| **16 · `INT4-W4A8` (CUTLASS)** | 19 | 104.90 | 66.02 | 58.43 | 229.34 | 1,876.5（39.1%） | 5.4% / 8.6 TF | 4.60 |
| **16 · `MXFP4-W4A8` (Humming)** | 14 | **73.15** | **40.42** | 39.78 | **153.34** | **2,635.4（54.9%）** | 4.0% / 12.9 TF | 4.90 |
| **8192 · `MXFP4-W4A16` (Marlin)** | 7 | 2,496.93 | 1,360.96 | **192.86** | 4,050.75 | 790.3（16.5%） | 40.7% / 215.3 TF | 272.4 |
| **8192 · `INT4-W4A8` (CUTLASS)** | 22 | **782.24** | 449.09 | 800.29 | 2,031.62 | 1,831.6（38.2%） | **46.0%** / 429.2 TF | 234.3 |
| **8192 · `MXFP4-W4A8` (Humming)** | 17 | 816.93 | **425.44** | 363.42 | **1,605.79** | 1,719.9（35.8%） | 34.9% / **543.0 TF** | **315.7** |

![H200 NCU Kernel Breakdown at M=16 and M=8192](../results/fig6_h200_ncu_breakdown.svg)

逐 kernel 拆解给出三项关键机理：
1. **小 M（`M = 16`）为什么 CUTLASS 落后而 Humming 全面领先**：三组总 DRAM 流量几乎相同（404–430 MB），但 Humming 的两个 GEMM 实测有效带宽分别高达 **3,710 GB/s（W13，77.3% 峰值）** 与 **3,270 GB/s（W2，68.1% 峰值）**，整体耗时仅 153.34 μs；Marlin 虽单 GEMM 带宽偏低（54.5% / 49.0%），但整套仅 7 个 kernel、非 GEMM 仅 17.44 μs；CUTLASS 的 W13/W2 本身已略慢于 Marlin（170.9 vs 160.8 μs），叠加 19 个拆分 kernel 带来的 **58.43 μs** 辅助开销（Marlin 的 3.35×），直接把整段有效带宽拖低至 39.1%。
2. **大 M（`M = 8192`）CUTLASS 与 Humming 的差距不在 GEMM，而在中间非 GEMM 阶段**：单看两个 GEMM 耗时之和，CUTLASS（**1,231.33 μs**，W13/W2 Tensor 活跃度高达 78.8% / 68.6%）甚至略快于 Humming（**1,242.37 μs**）；总耗时落后 **425.8 μs** 几乎全部来自非 GEMM kernel（**800.29 vs 363.42 μs**）——其中 CUTLASS 拆分执行 `act_and_mul_kernel`（**320.83 μs**，DRAM 读写 669.4 MB）与 `dynamic_per_token_scaled_fp8_quant`（**259.62 μs**，DRAM 读写 339.9 MB）两步合计 **580.45 μs、1.01 GB**，而 Humming 将中间处理合并进 `process_input_kernel`（**117.66 μs**，仅 140.4 MB DRAM）。不过两条路径同时在路由布局与激活量化粒度（逐 token vs group-128）上存在差异，整段差值并非单一改动所致。
3. **Roofline 拐点与实测算术强度**：对照 H200 额定规格（4.8 TB/s HBM3E，dense BF16 989 / FP8 1,979 TFLOPS，对应理论 Roofline 拐点约 **206 / 412 FLOPs/B**），按实测 DRAM 读写字节计算，`M = 8192` 整段局部 MoE 算术强度为 **272 / 234 / 316 FLOPs/B**（Marlin / CUTLASS / Humming，CUTLASS 因多出约 1 GB 中间流量被拉低至 234 FLOPs/B）；仅看 W13 / W2 GEMM 本身，CUTLASS 为 **392 / 363 FLOPs/B**，Humming 为 **407 / 384 FLOPs/B**，刚好落在 FP8 理论拐点附近。叠加自然 boost 频率随负载变化（1890–1965 MHz）与大块非 GEMM 访存，整段 `M = 8192` 局部 MoE 并非纯算力受限区间。

---

## 4. 跨平台工程结论

`INT4-W4A8` 不是跨硬件通解，收益取决于目标平台的原生 `MXFP4-W4A8` 算子成熟度与周边融合质量：
- **MI325X**：缺少成熟的高效原生 `MXFP4-W4A8` 算子，`MXFP4-W4A16 (AITER)` 在小 M 有效带宽仅 44.2%、大 M 算力 494 TFLOPS，因此 CK 融合了 `swiglu_limit=10` 的 `INT4-W4A8` 拿到 **+45.2%–52.8%** 全链路收益。
- **H200**：`MXFP4-W4A16 (Marlin)` 在小 M 已有 47.4% 有效带宽且非 GEMM 极轻量（17.44 μs）；而原生保留 MXFP4 K32 scale 的 **`MXFP4-W4A8 (Humming)`** 在小 M（W13 达 77.3% HBM 峰值）和大 M（合并中间激活与量化，非 GEMM 仅 363 μs）同时占优，单层全档 **1.19×–2.57×**、四卡 E2E **+15.2%–25.8%**，Hopper 上应优先使用 `MXFP4-W4A8 (Humming)`，无需做有损 INT4 重量化。
