# H200 跨平台对比（Hopper / SM90）

本专题在同样缺少原生 FP4 Tensor Core 的 NVIDIA H200（Hopper / SM90）上对比与 MI325X 完全对应的三条路径，验证 MI325X 的 `INT4-W4A8` 重量化思路迁移到 Hopper 生态后是否仍然划算。三条路径均使用对应后端的原生实现，未加自定义融合：

- **`MXFP4-W4A16 (Marlin)`（基线）**：vLLM 内置后端，保留原始 MXFP4 专家权重 + BF16 激活。
- **`MXFP4-W4A8 (Humming)`**：vLLM 内置后端，保留原始 MXFP4 权重及 K32 scale + group-128 动态 FP8 激活（实测命中 `grouped_contiguous`）。
- **`INT4-W4A8 (CUTLASS)`**：复用 vLLM 内置 `CutlassExpertsW4A8Fp8` GEMM，通过本人编写的加载插件 [dsv41_cutlass.py](../src/h200_packed_int4/dsv41_cutlass.py) 在加载期将 DeepSeek MXFP4 权重重量化为逐输出通道 INT4 并打包重排。

原始数据：[h200_e2e_rounds.csv](../results/h200_e2e_rounds.csv)、[h200_ep4_three_way_timing.csv](../results/h200_ep4_three_way_timing.csv)、[h200_ep4_three_way_ncu.csv](../results/h200_ep4_three_way_ncu.csv)。

---

## 1. 四卡端到端对照（TP4 / EP4，8K 输入 / 1K 输出）

实验条件：4×H200，vLLM `0.34.0`（`62d4bc3c7`），TP4/DP1/EP4/PP1，专家权重常驻显存，仅开启 Engram CPU offload，CUDA Graph 模式为 `FULL_DECODE_ONLY`，每档 1 预热 + 3 正式零失败，吞吐与 p90 均为三轮算术均值。

| 并发 | GPU 卡组 | `MXFP4-W4A16` (Marlin, tok/s) | `INT4-W4A8` (CUTLASS, tok/s) | `MXFP4-W4A8` (Humming, tok/s) |
|---|---|---:|---:|---:|
| **C16** | GPU 0–3（三路径同卡） | 852.20 | 833.44 (**−2.20%**) | **982.04 (+15.24%)** |
| **C32** | GPU 0–3 | 1,164.52 | 1,220.54 (**+4.81%**) | — |
| **C32** | GPU 4–7 | 1,342.09 | — | 1,587.99 (**+18.32%**) |
| **C64** | GPU 0–3 | 1,500.85 | 1,694.76 (**+12.92%**) | — |
| **C64** | GPU 4–7 | 1,742.61 | — | 2,191.62 (**+25.77%**) |

- **分母与卡组说明**：每一行均以同卡组的 Marlin 为分母。C32 与 C64 下 CUTLASS 和 Humming 分别运行在 GPU 0–3 与 GPU 4–7，不做跨卡组绝对值比较（GPU 0–3 中 GPU 2 降频至 1500 MHz，其余为 1980 MHz，导致 GPU 4–7 上的 Marlin 比 GPU 0–3 快 15.3%）。
- **C16 同卡明细（GPU 0–3 三轮均值）**：CUTLASS 虽然在 Prefill 省下 **530 ms**，但 1,023 个 Decode step 每步慢 0.94 ms、累计多花 **960 ms**，整机吞吐反而比 Marlin 下降 2.20%：

| C16 同卡路径（GPU 0–3） | 单卡显存 (GiB) | Mean / p90 TTFT（括号为 p90 较 Marlin） | Mean / p90 TPOT (ms)（括号为 p90 较 Marlin） |
|---|---:|---:|---:|
| `MXFP4-W4A16` (Marlin) | 71.15 | 1,698 ms / 3.04 s | 17.11 / 17.82 |
| `INT4-W4A8` (CUTLASS) | **67.52**（−3.63） | **1,168 ms / 2.17 s**（−28.6%） | 18.05 / 18.47（+3.6%） |
| `MXFP4-W4A8` (Humming) | — | 1,292 ms / 2.22 s（−27.0%） | **15.02 / 15.54**（−12.8%） |

---

## 2. 单卡 EP4 六档 CUDA Graph 对照与数值校验（单卡 96 专家）

为定位 C16 上 CUTLASS 在 Decode 阶段变慢的原因，在单张满频 H200（GPU 0，NUMA 0 绑定，空闲 1980 MHz）上取真实 `DeepSeek-V4.1-Flash` 第 0 层前 96 个专家（`H = 5120, I = 2304`），使用相同的 BF16 输入与 384 专家 top-6 路由（`M = 8192` 含 12,320 次单卡路由命中，平均每专家 128.33 个 token），三条路径均走正式后端并保持 `swiglu_limit=10`。

计时采用 21 轮轮换顺序的 CUDA Graph replay（每轮 8 次单层路由 MoE 调用，允许自然 boost 调频；[h200_ep4_three_way_timing.csv](../results/h200_ep4_three_way_timing.csv)），覆盖路由重排/对齐、激活量化、W13、SwiGLU、W2 与加权累加，不含全局 top-k、跨 rank 通信、共享专家与权重转换：

| 全局 M | `MXFP4-W4A16` Marlin (μs) | `INT4-W4A8` CUTLASS (μs / 加速) | `MXFP4-W4A8` Humming (μs / 加速) | 轮间 SM 频率中位 (MHz) |
|---:|---:|---:|---:|---|
| **16** | 169.59 | 211.66 (**0.80×**) | **142.47 (1.19×)** | 1980 / 1980 / 1980 |
| **64** | 462.79 | 510.82 (**0.91×**) | **337.12 (1.37×)** | 1980 / 1980 / 1980 |
| **192** | 650.42 | 719.98 (**0.90×**) | **471.18 (1.38×)** | 1980 / 1980 / 1980 |
| **1024** | 1,041.95 | 822.23 (**1.27×**) | **651.37 (1.60×)** | 1980 / 1980 / 1980 |
| **4096** | 2,557.33 | 1,612.22 (**1.59×**) | **1,035.62 (2.47×)** | 1950 / 1950 / 1950 |
| **8192** | 4,226.07 | 1,954.85 (**2.16×**) | **1,644.78 (2.57×)** | 1890 / 1935 / 1965 |

- **数值精度校验（前 8 行相对 FP32 参考，`M = 64`）**：相对原始 MXFP4 FP32 参考的相对 L2 依次为 **0.439%（Marlin）**、**20.342%（CUTLASS）**、**4.300%（Humming）**；CUTLASS 相对自身重构后 INT4 权重的 FP32 参考为 **4.516%**，其余主要来自逐通道 INT4 重量化误差（总相对 L2 约 20%，与 MI325X 侧的 ~19.4% 吻合）。
- **曲线规律**：`MXFP4-W4A8 (Humming)` 在全部 6 个档位均最快（Graph **1.19× – 2.57×**，`M = 8192` 比 CUTLASS 快 **310 μs**）；`INT4-W4A8 (CUTLASS)` 在小 M（`M = 16–192`）反而慢于 Marlin（0.80×–0.91×），直到 `M ≥ 1024` 才反超（1.27×–2.16×）。这直接解释了上节四卡 C16 的表现：CUTLASS 在大 M Prefill 省下 530 ms，但在 1,023 个小 M Decode step 累计多花 960 ms，导致端到端吞吐反降 2.20%。

下图汇总了四卡端到端收益与单卡 EP4 六档加速比曲线：

![H200 Cross-Platform Comparison](../results/fig2_h200_cross_platform.svg)

*图注：左图为 4×H200 TP4/EP4 三档并发相对同卡组 `MXFP4-W4A16 (Marlin)` 的端到端吞吐变化（C16 三路径同卡，C32/C64 各自配对同卡组 Marlin）；右图为单卡 EP4（96 专家）六档 CUDA Graph 加速比与 `ncu` 拆解摘要。*

---

## 3. Nsight Compute（`M = 16 / 8192`）逐 Kernel 拆解与硬件归因

为了进一步定位 CUTLASS 在小 M 慢于 Marlin、在大 M 又落后 Humming 310 μs 的硬件根因，使用 NCU 2025.2.1（`--clock-control none --cache-control none`）在预热后对单次常规前向调用采样（不含 Graph replay，耗时绝对值不与上节混比；原始数据见 [h200_ep4_three_way_ncu.csv](../results/h200_ep4_three_way_ncu.csv)）。有效带宽按实测 DRAM 总读写字节除以总耗时（H200 额定峰值 4.8 TB/s），有效算力按逻辑 FLOPs `6 × 5120 × 2304 × 单卡路由命中次数` 除以同一总耗时：

| M / 路径（后端） | Kernel 数 | W13 (μs) | W2 (μs) | 其余 Kernel 合计 (μs) | 总耗时 (μs) | 有效 HBM 带宽 (GB/s / 峰值) | Tensor 活跃度 / 有效算力 | 整段算术强度 (FLOPs/B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **16 · `MXFP4-W4A16` (Marlin)** | 7 | 104.00 | 56.77 | **17.44** | 178.21 | 2,276.6（47.4%） | 10.5% / 11.1 TFLOPS | 4.88 |
| **16 · `INT4-W4A8` (CUTLASS)** | 19 | 104.90 | 66.02 | 58.43 | 229.34 | 1,876.5（39.1%） | 5.4% / 8.6 TFLOPS | 4.60 |
| **16 · `MXFP4-W4A8` (Humming)** | 14 | **73.15** | **40.42** | 39.78 | **153.34** | **2,635.4（54.9%）** | 4.0% / 12.9 TFLOPS | 4.90 |
| **8192 · `MXFP4-W4A16` (Marlin)** | 7 | 2,496.93 | 1,360.96 | **192.86** | 4,050.75 | 790.3（16.5%） | 40.7% / 215.3 TFLOPS | 272.4 |
| **8192 · `INT4-W4A8` (CUTLASS)** | 22 | **782.24** | 449.09 | 800.29 | 2,031.62 | 1,831.6（38.2%） | **46.0%** / 429.2 TFLOPS | 234.3 |
| **8192 · `MXFP4-W4A8` (Humming)** | 17 | 816.93 | **425.44** | 363.42 | **1,605.79** | 1,719.9（35.8%） | 34.9% / **543.0 TFLOPS** | **315.7** |

![H200 NCU Kernel Breakdown at M=16 and M=8192](../results/fig6_h200_ncu_breakdown.svg)

*图注：单卡 EP4（96 专家）在 `M = 16`（左）与 `M = 8192`（右）下的 NCU 单次前向 kernel 耗时拆解，按 W13 GEMM、W2 GEMM、中间激活与量化（Mid Act + Quant）及路由/前后处理四段着色。*

逐 kernel 拆解给出三项直接原因：

1. **小 M（`M = 16`）：CUTLASS 输在 kernel 拆得太碎且 GEMM 带宽偏低**。三组总 DRAM 流量几乎一致（404–430 MB）。Humming 两个 GEMM 的有效带宽达到 **3,710 GB/s（W13，77.3% 峰值）** 与 **3,270 GB/s（W2，68.1% 峰值）**，整体最快；Marlin 虽单 GEMM 带宽偏低（54.5% / 49.0%），但整套只有 7 个 kernel、辅助耗时仅 17.44 μs；CUTLASS 两个 GEMM 本身已略慢于 Marlin，又叠加 19 个拆分 kernel 带来的 **58.43 μs** 辅助开销，整段有效带宽落到 39.1%。
2. **大 M（`M = 8192`）：差距不在 GEMM，而在中间非 GEMM 融合**。两个 GEMM 耗时之和，CUTLASS（**1,231.33 μs**，W13/W2 Tensor 活跃度 78.8% / 68.6%）甚至略快于 Humming（**1,242.37 μs**）。总耗时落后的 **425.8 μs** 几乎全来自非 GEMM 阶段：CUTLASS 把 `act_and_mul_kernel`（**320.83 μs / 669.4 MB**）与 `dynamic_per_token_scaled_fp8_quant`（**259.62 μs / 339.9 MB**）拆成两个独立 kernel，合计 **580.45 μs、1.01 GB**；Humming 将 SwiGLU 与 FP8 量化融进单个 `process_input_kernel`，只耗 **117.66 μs、140.4 MB**。（需注意两条路径同时在路由布局与激活量化粒度上不同，整段差值并非单一改动所致。）
3. **Roofline 算术强度**：H200 理论 Roofline 拐点约为 **206 FLOPs/B（BF16）** 与 **412 FLOPs/B（FP8）**。单看 `M = 8192` 的 W13 / W2 GEMM 本身，CUTLASS（392 / 363 FLOPs/B）与 Humming（407 / 384 FLOPs/B）都落在 FP8 拐点附近；但算上整段非 GEMM 流量后，CUTLASS 因多出约 1 GB 读写被拉低到 **234 FLOPs/B**。再叠加自然 boost 降频（1890–1965 MHz），整段 `M = 8192` 仍未进入纯算力受限区。

---

## 4. 跨平台工程结论

`INT4-W4A8` 并不是跨硬件通解，重量化是否划算取决于目标平台原生 `MXFP4-W4A8` 算子的成熟度与周边融合质量：

- **MI325X**：两条 W4A8 路径都已融合 `swiglu_limit=10`，但缺少像 Humming 那样带手写多级流水的现成原生 `MXFP4-W4A8` 后端（当前 Triton 版受限于 `num_stages=1`，且保留 K32 scale 在 K-loop 多出 21% VALU 指令），因此依托手写 C++ 模板与 13 条指令硬件解包的 `INT4-W4A8 (CK)` 拿到 **+45.2% – +52.8%** 最高端到端吞吐。
- **H200**：vLLM 已有成熟高效的原生 **`MXFP4-W4A8 (Humming)`** 后端，直接支持原始 MXFP4 权重与 K32 scale，在小 M（W13 达 77.3% HBM 峰值）和大 M（把 SwiGLU 与 FP8 量化融进单个 kernel，非 GEMM 仅 363 μs）同时占优，单层全档 **1.19× – 2.57×**、四卡 E2E **+15.2% – +25.8%**；Hopper 上应直接选用 `MXFP4-W4A8 (Humming)`，无需承担有损 INT4 重量化。
