# MI325X `INT4-W4A8`（AITER CK，重量化、吞吐优先）

核心源码：[dsv41_packed_int4.py](../src/mi325x_packed_int4/dsv41_packed_int4.py) · 底层补丁：[aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch) · 启动入口：`MOE_MODE=packed_int4`（见 [scripts/reproduce.md](../scripts/reproduce.md)）。加载期 MSE 搜索、`[16, 32]` tile 重排与字内预排、CK 13 条指令寄存器解包及两阶段执行流程详见 [mechanism-int4-w4a8.md](mechanism-int4-w4a8.md)。

---

## 1. 核心机制与三处改造

AITER Composable Kernel（CK）在 gfx942 上已有成熟的 `INT4-W4A8` 两阶段 MoE 执行流程，但要求**逐输出通道 FP32 scale**，不支持 MXFP4 的 K32 块级 E8M0 scale。本路径在加载期完成格式转换，并补齐模型语义与多卡支持：

1. **加载期 MSE 裁剪搜索与重排**：
   - 仅拦截 `RoutedExperts`，普通线性层沿用原生 `DeepseekV4FP8Config` 路径。
   - 逐专家将 MXFP4 解码为 FP32，沿输出通道在裁剪比例 `r ∈ {1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7}` 上网格搜索最小 MSE 的对称 INT4（`[-7, 7]`），将 K32 块级 scale 压成整行单 scale（代价：第 0 层 W13 权重重构相对 L2 为 **12.91%**，W2 为 **8.93%–11.62%**）。
   - 执行 AITER `shuffle_weight(..., (16, 16), use_int4=True)` 与 8×INT4→`uint32` 打包预排；运行时激活采用动态逐 token FP8 量化。
2. **CK GEMM1 Epilogue 融合 `swiglu_limit=10`**：
   - 原版 CK Stage 1 仅支持普通 SiLU 或 `swiglu_oai`（`alpha=1.702, limit=7`），不处理 DeepSeek-V4.1 的 `swiglu_limit=10`。
   - 通过 [aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch) 在 `gridwise_moe_gemm.hpp` 与代码生成链中新增 `silu_clamp_and_mul`（`gate = min(gate, 10)`，`up = clamp(up, -10, 10)`），融进 GEMM1 epilogue，省去先把 `[gate, up]` 写回 HBM 再单独跑 SwiGLU kernel 的开销。
3. **Expert TP1/2/4/8 分片与 256 对齐 Padding**：
   - 保留原生 checkpoint 的无 padding 切分，仅在加载期对每卡分片的中间维 `I` 尾部做 zero-padding 对齐到 256 的倍数（满足 CK Stage 2 `KPerBlock = 128` 整除约束，并与原生 `MXFP4-W4A16` 基线的 256 对齐宽度一致），复用 vLLM 原生 TP SUM 累加：

| Expert TP | 每卡逻辑中间维 `I` | Padding 后宽度（256 对齐） | Padding 额外计算 | 验证状态 |
|---:|---:|---:|---:|---|
| 1（EP2 / DP2+EP2） | 2304 | 2304 | **0.0%** | 对 `MXFP4-W4A16 (tuned)` **+45.2%–52.8%**（对 `(default)` +71.7%–88.5%）+ 六项质量评测 |
| 2（EP-off TP2） | 1152 | 1280 | +11.1% | 完整 E2E（对 `MXFP4-W4A16 (default)` +39.4%–49.6%）+ GSM128 `126→126/128` |
| 4（EP-off TP4） | 576 | 768 | +33.3% | 完整 E2E（对 `MXFP4-W4A16 (default)` +13.4%–20.9%）+ GSM128 `126→125/128` |
| 8（EP-off TP8） | 288 | 512 | **+77.8%** | 完整 E2E（对 `MXFP4-W4A16 (default)` **+12.0%–21.1%**）+ GSM128 `126→125/128` + 8-rank 算子门禁 |

---

## 2. EP2 主对照性能与对称调优（对 `MXFP4-W4A16 (tuned)`）

### 2.1 同资源主对照 E2E（TP2 / DP1 / EP2，8K/1K）

C16 / C32 / C64 输出吞吐达 **641.01 / 876.80 / 1029.76 tok/s**，相对 `MXFP4-W4A16 (tuned)` 提升 **+45.18% / +52.84% / +47.28%**，平均 TPOT 降至 **21.92 / 32.68 / 56.38 ms**。

### 2.2 单层 Roofline 与两卡服务 Trace 拆解

- **单卡六档 Roofline（第 0 层 E384，[mi325x_roofline_timing_6m.csv](../results/mi325x_roofline_timing_6m.csv)）**：
  - `M = 16` 有效 HBM 带宽达 **3.57 TB/s（59.5%，1.41×）**；
  - `M = 64 / 256` 因 E384 下 CK 默认启发式选块回退至 **0.86×**；
  - `M ≥ 4096` 进入算力受限区，`M = 4096` 提速 **1.68×**，`M = 8192` 达 **1.90×**（940.4 TFLOPS，`VALU/MFMA = 3.779`）。
- **两卡 EP2 单阶段服务 Trace（每卡 192 专家，[mi325x_trace_per_step.csv](../results/mi325x_trace_per_step.csv)）**：E384 `M = 64` 的回退在 EP2 C64 真实路由下并未发生；8K Prefill / C32 Decode / C64 Decode 单步分别提速 **1.38× / 1.37× / 1.30×**，MoE 耗时占比降至 **20.4% / 37.5% / 41.0%**。

### 2.3 EP2 E192 对称 Tile 调优核验

上述主表全程设 `AITER_BYPASS_TUNE_CONFIG=1` 沿用默认 CK 启发式选块。为验证结论不依赖调优不对称，对 EP2（E192）补做了对称调优（单卡 E192 搜索后在 M64 / M4096 降延迟 14.24% / 6.56%；原始数据：[e2e](../results/mi325x_bonus1_ck_e2e.csv)）：
- 独立同卡对照批次下，两卡 E2E（C16 / C32 / C64）输出吞吐中位数从 `635.37 / 871.89 / 1025.45` 变为 `641.08 / 870.62 / 1079.15 tok/s`（**+0.90% / −0.15% / +5.24%**），C64 中位 TPOT 降 **5.50%**（`59.59 → 56.31 ms`）。
- 这与 `MXFP4-W4A8` 同条件对称调优（+1.62%–2.29%）一致，主表排序不变。

---

## 3. Expert TP1–TP8 扩展实测（对 `MXFP4-W4A16 (default)`）

![MI325X Expert TP1-TP8 Scaling](../results/fig8_mi325x_expert_tp_scaling.svg)

为验证 256 对齐分片在关闭 EP 下的扩展表现，在单节点独占 8×MI325X 上补齐了 **TP8 / DP1 / EP-off 完整 E2E**（Slurm 独占 + 逐 rank NUMA 绑定，8K/1K，每档 1 预热 + 3 正式，18 轮共 2,688 请求零失败；两组均触及 PPT 功耗限制、无温度限频；原始数据：[逐轮](../results/mi325x_tp8_epoff_rounds.csv)、[四档汇总](../results/mi325x_expert_tp_scaling.csv)）：

| 并发（TP8 / EP-off） | `MXFP4-W4A16 (default)` (tok/s) | `INT4-W4A8` (tok/s) | 输出吞吐变化 | Mean TTFT 变化 | Mean TPOT (ms) |
|---:|---:|---:|---:|---:|---|
| **C16** | 886.27 ± 2.54 | **992.49 ± 1.89** | **+11.99%** | **−21.36%**（1,942 → 1,527 ms） | 16.16 → **14.63**（−9.46%） |
| **C32** | 1,223.98 ± 6.76 | **1,451.22 ± 1.33** | **+18.57%** | **−19.18%**（2,700 → 2,182 ms） | 23.50 → **19.91**（−15.26%） |
| **C64** | 1,570.58 ± 5.88 | **1,901.34 ± 1.97** | **+21.06%** | **−20.20%**（3,951 → 3,153 ms） | 36.85 → **30.55**（−17.11%） |

- **显存与粗筛**：两组加载显存均为 **64.41 GiB/卡**（8 rank 一致），TP0 可用 KV 从 **155.91** 略增至 **156.37 GiB**（61.30M → 61.82M tokens）；GSM8K-128 为 `126/128 → 125/128`。
- **四档扩展规律**：
  1. **TP8 77.8% padding 未抵消相对 `(default)` 的收益**：两条路径共用相同的 256 对齐宽度（`288 → 512`，显存占用一致），因此相对 `(default)` 的收益在 TP4（+13.4%–20.9%）后没有继续衰减，在 TP8 维持在 **+12.0%–+21.1%**，Mean TTFT 降 19.2%–21.4%。
  2. **维度切碎与 TP AllReduce 压低单卡扩展效率**：不含通信的单卡算子对照（39 组规模）中，`INT4-W4A8` 相对 `(default)` 的最大延迟降幅在 TP1/TP2 为 **77.8% / 76.7%**，到 TP4 骤降至 **37.2%**；端到端叠加每层全量 TP AllReduce 后，C64 单卡吞吐从 EP2 的 **507**（`(default)` 配对扩展序列，1,014 / 2）降至 TP4 **390**、TP8 **238 tok/s/卡**。
  3. **部署取舍**：追求单卡吞吐效率选 **EP-on（Expert TP1）**；追求极低延迟（C16 Mean TPOT **14.63 ms**）与大 KV 容量（**156.37 GiB/卡**）可选 **TP8 EP-off**。
- **基线口径限制**：TP1–TP8 扩展序列全部以 **`MXFP4-W4A16 (default)`** 为分母（TP1/TP2/TP4 为直接 Docker，TP8 为独占 Slurm + 逐 rank NUMA 绑定），未对 EP-off TP2/TP4/TP8 另测 `(tuned)`。参照 EP2 上 `BM ≥ 64` 调优使基线吞吐提升 **17%–27%** 的幅度（见 [mi325x-baselines.md](mi325x-baselines.md)），若对 TP4/TP8 基线做同类调优，Prefill 与整机吞吐差距会进一步收窄——**本节不推论 TP4/TP8 下 `INT4-W4A8` 仍领先于 `MXFP4-W4A16 (tuned)`**（仅 `BM < 64` 小 M Decode 区间不受该大 `BM` 调优影响）。
