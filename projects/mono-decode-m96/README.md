# Mono Decode 扩容：Persistent Kernel 从 M≤42 到 M≤96

在原版 gfx942 persistent decode megakernel（mono，准入上限 M≤42）基础上，重新设计 LDS 分时复用布局、压缩路由表、引入有界两轮 shared 调度与高 M 双 down slot，将准入范围扩展到 **M≤96**（最终版 `SDL304`）；并面向 **PD 分离 Decode-only 节点**释放 `weights942` 构建后不再使用的 **93.23 GiB/卡**原权重存储。在 4×MI325X / 8×MI325X（TP4）下实测：

- **Decode-only 显存去重与逐位校验**：释放 93.23 GiB/卡冗余原权重后，可用 KV 预算达 **145.31 GiB/卡**，比关闭 mono 的常规 TP4（122.51 GiB）多 **+22.80 GiB/卡（+18.6%）**；M42 / M80 / M96（304 CTA）四 rank 词表 logits 与采样层 hidden **全部逐位一致（KL = 0）**。
- **纯 Decode-only 满载与长上下文扩展（`DecodeBenchConnector`，98 正式轮 22,368 请求零失败）**：8K/512 下 C80/C96 100% 命中 M84/M96（304 CTA），同卡相对原版 mono 在 C48/C80/C96 输出吞吐提升 **+34.22% / +24.57% / +18.09%**，相对关闭 mono 全档提升 **+22.67% – +43.15%**；固定 C96 将输入扩至 **32K–544K**，同内核去重前后（C vs `B_sdl304`）吞吐差 **−0.01% 至 +0.02%**（零开销、256 Ki KV 峰值 81.32%→29.79%），相对常规 TP4（A）的收益随上下文增长扩大至 **+20.60% → +26.79%**（544 Ki 引擎 TPOT 68.39→47.90 ms，**−29.95%**）。
- **单机 1P1D（P/D 各 TP4，Mooncake TCP）**：320 Ki 输入 / 8 Ki 输出 C96 压力档（96/96 零失败、100% 远端命中）中，去重 C（145.31 GiB KV，KV 峰值 37.53%，0 抢占）输出 **1,863.58 tok/s**、引擎 TPOT **31.15 ms**，相对常规 TP4（A，1,515.28 tok/s）提升 **+22.99%**、相对原版 Stock B（1,585.55 tok/s，48.7% Mono 命中，KV 触顶 99.9957% 且触发 1 次抢占）提升 **+17.54%**；普通 8K/512 下 D 端 P99 TPOT 降 **49.5%**（49.23→24.85 ms）。
- **PD 聚合端到端对照**：8K/512 四档扫描在 C48 消除 M42 悬崖（**+17.98%** 吞吐 / **−19.49%** 中位 TPOT），C80 / C96 分别 **+12.14% / +8.51%**；8K/1K C96 输出吞吐 **+10.22%**（1733.96 → 1911.15 tok/s）、平均 TPOT **−10.18%**。
- **底层硬件、K2 内核探索与质量验证**：编译实测 M96 K2（304 CTA）LDS 精确 **65,536 B**、**0 VGPR spill / 0 B scratch**，335 次 SGPR spill 全部位于热 K32 循环之外；保逐位一致下 A1 位重排 + Down-late 使 M96 FFN 提速 **+3.71%**（未合入线上主线）。固定 prefill 显示 M96 288 vs 304 CTA 逐位一致（KL = 0）；C96 **GPQA Diamond（198 题，T=0）** SDL304 单轮 **153/198（77.27%）**，原版 **149/198（75.25%）**，差异落在 T=0 自重跑翻转噪声内，未见质量退化。

> **工作范围**：原版 mono 的基础架构、W4A8 软件 FP4→FP8 MFMA 路径与 M≤42 实现非本人编写；本人工作是 M42→M96 的约束定位、LDS 字节级重设计、路由压缩、调度扩容、Decode-only 冗余原权重释放、跨卡门禁与 PD 分离压测验证（M42→M96 核心改动 9 个文件，见 [mono-m42-to-m96.patch](patches/mono-m42-to-m96.patch)）。完整 LDS 账本、时延口径对照与底层剖析见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)。

> 环境与缩写：4× / 8×MI325X（gfx942，每卡 304 CU），TP4，vLLM `0.32.1rc1.dev117+gdf3bd094a` ROCm nightly，全部对照均在同一镜像与同卡组完成。`FRESH96` / `SDL288` / `SDL304` 依次为 M96 单 slot（288 CTA）、紧凑路由双 slot（288 CTA）与 304 CTA 最终版；`B_sdl304` 指运行 `SDL304` 但保留原权重的双份常驻对照；`ratio=0` 指单层合成压测下仅测解码步（不混入 prefill token）。公共口径见 [methodology](../../docs/methodology.md)。

![Mono Decode-Only Weight Deduplication and Pure Decode Throughput](results/fig3_mono_dedup_and_decode_only.svg)

---

## 1. 问题与瓶颈定位

Mono 将 decoder layer 的 attention、FFN seam、MoE 与 TP peer 通信组织为两个 persistent kernel launch（K1 / K2）。M 是含 Graph padding 的单次 kernel 行数，C 是请求并发。原版在 gfx942 上只接收 **M≤42** 的 decode step，更大的 batch 回退到常规路径。

**卡在 M42 的原因不是 MFMA 指令限制，而是单轮 CTA 任务数上限。** TP4 下 shared expert 每 rank 中间宽度为 `2304 / 4 = 576`，每个任务处理 16 列，每个 6 行 token tile 产生 36 个 shared 任务：

```text
shared_units(M) = 36 × ceil(M / 6)
M42: 36 × 7  = 252  ≤ 256 CTA（原版单轮上限）
M43: 36 × 8  = 288  > 256 CTA（无法容纳）
M80: 36 × 14 = 504  ≤ 2 × 256 = 512 CTA
M96: 36 × 16 = 576  ≤ 2 × 304 = 608 CTA
```

独立路径核验使用 C96、输入 8192 / 输出 256，每个 rank 观测 32 个纯 decode step，平均每步 GPU kernel 跨度为 **25.73 ms**（累计 K1 4.08 ms、K2 19.73 ms，单次 K2 均值约 **493 μs**；[profile-summary.json](results/profile-summary.json)）。下文 8K/1K 聚合服务的平均 TPOT 为 **45.53 ms**，差额来自聚合场景中并发请求的 chunked prefill 穿插停顿与 host 调度；剥离 prefill 后的纯 `DecodeBenchConnector` C96 平均 TPOT 为 **36.45 ms**。全部五套 K2/FFN 单层压测与服务时延口径对照见 [TECHNICAL_REPORT.md §6.2](TECHNICAL_REPORT.md#62-k2-与-ffn-时延口径对照)。

---

## 2. 硬件硬约束与核心设计

单靠把 CTA 轮数加倍不够，扩容同时受 **64 KiB（65,536 B）LDS 上限**、persistent CTA 驻留死锁和 Int16 索引范围制约：

1. **64 KiB LDS 字节级精算与 Union 分时复用**：
   - **K2 Seam 精确触顶**：`red (16,384 B) + rl (256M) + fl (12,288 B) + pl (128M) = 28,672 + 384M`。M96 恰好为 **65,536 B**；M97 为 65,920 B 超限，确定了当前布局（512 线程 / 6 行 tile）下的上限就是 M96。
   - **MoE Stage 同步触顶 65,536 B**：在 `red (8,192 B) + tab (9,808 B) + pair (384 B) + stage (47,136 B) + tls/pad (16 B)` 下装满。其中 `stage` 通过 union 在 shared / UG / down 之间按非重叠生命周期复用，高 M down workspace 为 `4,128 + 448M = 47,136 B`（支撑双 slot contribution `384M` + 双 slot shared-down SDL `64M`）。
2. **路由表压缩与数值保真**：将原路由元数据压缩为 Int16 紧凑 `pick / slot / prefix / tile index`（逐项证明 sentinel 与值域不溢出）及 3-word 专家位图，同时保留 BF16 暂存与有效列 FP32 reduction，不改变原数学精度。
3. **有界两轮 Shared 调度 + 高 M 恢复双 Down Slot**：用两轮 304 CTA（容量 608）覆盖 M96 所需的 576 个 shared 任务；相比 M>80 单 down slot 的 `FRESH96`，`SDL288 / SDL304` 通过压缩路由索引腾出第二个 down slot 所需的 LDS。
4. **Placement 与同步约束（K1 / K2 不能统一改 grid）**：persistent kernel 中盲目扩大 grid 会导致消费者占满 CU 而阻挡未驻留的生产者，引发死锁。改动严格隔离 K1（固定 256 CTA）与 K2（M>80 扩至 304 CTA），并同步扩展 host runner、graph scratch 与 peer epoch 容量。

![Mono M96 LDS Budget and Ablation](results/fig1_mono_m96_summary.svg)

---

## 3. 代码改动清单（相对原版 9 个文件）

补丁以 vLLM `0.32.1rc1.dev117+gdf3bd094a` 实验环境中的 stock M42 AMD 源码为基线（source digest `768f45bd4334668556415d11a1bbe248d1b3a23fff5f553534a5d8c1a1080a47`）。本目录包含完整补丁、改动源码、去重模块与无 GPU 复核脚本（集群 Slurm 启动脚本依赖内部路径，未打包）。[完整 diff](patches/mono-m42-to-m96.patch) · [原版与候选汇总](results/metrics.csv)

| 模块 | 文件 | 核心改动 |
|---|---|---|
| 入口与图容量 | [mono_decode.py](src/amd/mono_decode.py)、[layer.py](src/amd/mono/layer.py)、[runner.py](src/amd/mono/runner.py) | 放宽 M≤96 准入、扩展 runner/scratch/peer 容量与 K2 grid 派发 |
| 计划与注意力 | [plan.py](src/amd/mono/common/plan.py)、[back.py](src/amd/mono/attention/back.py)、[device.py](src/amd/mono/attention/device.py) | 304 CTA 两轮调度计划与 K2 attention-back 适配 |
| Seam 与 MoE | [seam.py](src/amd/mono/stages/seam.py)、[moe.py](src/amd/mono/stages/moe.py)、[moe_shape.py](src/amd/mono/stages/moe_shape.py) | 65,536 B LDS union 布局、Int16 紧凑路由、3-word 位图、双 down slot |
| Decode-only 去重 | [mono_release.py](src/dedup/mono_release.py)、[install_release.py](src/dedup/install_release.py) | 启动探测后校验零别名并释放 640 项原存储（93.23 GiB/卡），同时对常规回退路径加硬断言门禁 |

---

## 4. 实测结果、并发扫描与硬件剖析

### 4.1 PD 聚合服务对照（4×MI325X，TP4，8K/512 与 8K/1K）

#### （1）并发阈值扫描（8K/512，C42–C96）

同一组四卡交叉测量原版 mono（M≤42）与 SDL304（M≤96），输入 8,192 / 输出 512，M 为含 Graph padding 的实际 kernel 行数（C80 满载 80 条逻辑请求对应 kernel M84；原始表：[mono_threshold_summary.csv](results/mono_threshold_summary.csv)）：

| 并发 | 路线 | M 均值 / P95 / 最大 | Mono 命中率 | M>80 且 304 CTA 步数 | 中位 / 均值 TPOT (ms) | 输出吞吐 (tok/s) | 总吞吐 (tok/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **C42** | 原版 / SDL304 | 41.75 / 42 / 42 | 100.0% → **100.0%** | 0 / 0 | 31.65 → 31.61 (**−0.12%**) | 1096.65 → 1102.65 (**+0.55%**) | 18651.54 → 18753.71 |
| **C48** | 原版 / SDL304 | 47.68 / 48 / 48 | 1.31% → **100.0%** | 0 / 0 | 45.73 → **36.82 (−19.49%)** | 951.82 → **1122.98 (+17.98%)** | 16188.36 → 19099.42 |
| **C80** | 原版 / SDL304 | 83.02 / 84 / 84 | 1.27% → **100.0%** | 0 / **6,646** | 71.73 → **62.66 (−12.64%)** | 1045.64 → **1172.54 (+12.14%)** | 17784.11 → 19942.26 |
| **C96** | 原版 / SDL304 | 94.69 / 96 / 96 | 1.36% → **100.0%** | 0 / **4,692** | 79.11 → **72.05 (−8.93%)** | 1145.60 → **1243.07 (+8.51%)** | 19484.12 → 21141.86 |

C42 内两者均走 mono，无低并发回归；跨过 M42 到 **C48** 时，原版 98.7% 的 decode step 回退常规路径，吞吐跌破 C42 水平（1096.65 → 951.82 tok/s），SDL304 消除悬崖并取得最大单档收益（+17.98% 吞吐 / −19.49% 中位 TPOT）；C80 与 C96 全量命中 304 CTA 路径，维持 +12.14% / +8.51% 优势（C96 均值 TPOT 73.85 → 67.01 ms，−9.26%）。

#### （2）长输出高并发聚合对照（8K/1K，C96）

随机输入 8,192 / 输出 1,024，每组预热 192 请求 + 正式 3×384 请求零失败（逐轮明细与 `FRESH96 / SDL288` 演进配对见 [TECHNICAL_REPORT.md §6.3](TECHNICAL_REPORT.md#63-standalone-ffn-消融与演进配对服务结果)，原始汇总：[metrics.csv](results/metrics.csv)）：

| 指标（8K/1K，C96） | 原版 mono ON（M≤42） | M96 / SDL304 | 变化 |
|---|---:|---:|---:|
| 输出吞吐（tok/s） | 1733.96 | **1911.15** | **+10.22%** |
| Mean TPOT（ms） | 50.69 | **45.53** | **−10.18%** |
| P90 / P99 TPOT（ms，合池） | 55.58 / 55.93 | **49.56 / 50.06** | **−10.82% / −10.49%** |
| Mean TTFT（ms） | 4752.56 | 4776.67 | +0.51% |

![Mono Threshold Sweep and K2 Stage Breakdown](results/fig2_mono_threshold_and_k2.svg)

### 4.2 PD 分离 Decode-only（显存去重、纯 Decode 满载与单机 1P1D）

在 CDNA3（gfx942）上，`mono/weights942.py` 将 384 专家重排为 `fp4_tile_major`（无 padding 576 宽度）并将 Dense 层重建为 FNUZ FP8 副本。聚合部署因 Prefill 与超阈值回退离不开原权重，导致双份常驻；在 **PD 分离的 Decode-only 节点**中，M42→M96 扩容配合 `max_num_seqs ≤ 96` 达成 100% 命中、零回退，加载探测完成后即可安全释放原权重存储。

#### （1）同镜像三组显存与 KV 预算（4×MI325X，TP4，TP0 实测）

原始表：[mono_dedup_memory_kv.csv](results/mono_dedup_memory_kv.csv) · [逐类释放明细](results/mono_dedup_released_by_category.csv) · [逐位门禁](results/mono_dedup_bitwise_gate.csv)：

| 组别（同 vLLM 0.32 nightly 镜像） | 加载后模型占用 (GiB) | weights + non-torch (GiB) | 可用 KV 预算 (GiB) | 引擎 KV 容量 (tokens) |
|---|---:|---:|---:|---:|
| **A · 关闭 Mono**（常规 TP4） | 96.30 | 102.75 | 122.51 | 50,005,312 |
| **B · SDL304 保留原权重**（双份常驻） | 165.81 | 172.07 | 53.24 | 21,725,989 |
| **C · SDL304 Decode-only 释放原权重** | **72.08** | **80.00** | **145.31（+18.6% vs A / 2.73× vs B）** | **59,310,557（+18.6% vs A）** |

C 组每卡释放 640 项原存储共 **93.23 GiB**（`routed_mxfp4 84.38` + `routed_scale 5.27` + `dense_bf16 3.53` + `dense_scale 0.06 GiB`）。因为去掉了 A 组里反量化成 BF16 的 Dense 权重与 640-padded 专家列，可用 KV 不仅消除双份常驻冗余（53.24→145.31 GiB，+172.94%），还比关闭 Mono 的常规 TP4 净多 **+22.80 GiB/卡（+18.6%）**。固定 prefill 后，M42（256 CTA）、M80（256 CTA）与 M96（304 CTA）四个 TP rank 的采样层 hidden 与词表 logits 全部 **逐位一致（max_abs_diff = 0、KL = 0、top-1 = 100%）**。

> KV token 容量口径注：上表独立显存校准与下文 1P1D / DecodeBench 使用相同 GiB 预算（122.51 / 53.22 / 145.31 GiB），但后者启用 `fp8_ds_mla` 与 PD 连接器 KV block 配置，因此总 token 容量为 `58.96M / 25.61M / 69.94M`（GiB 口径一致，见 [methodology](../../docs/methodology.md)）。

#### （2）纯 Decode-only 满载与长上下文扩展（`DecodeBenchConnector`）

剥离 1P1D 中单 P 节点喂料与传输限制，采用 8 卡两波同 NUMA 交叉配对，分别完成 **8K/512 四档并发扫描**（48 正式轮、12,768 请求零失败；[comparisons](results/mono_decodebench_comparisons.csv) · [arm_summary](results/mono_decodebench_arm_summary.csv)）与 **C96 长上下文扩展（32K–544K，输出 512）**（50 正式轮、9,600 请求零失败；[longctx_comparisons](results/mono_decodebench_longctx_comparisons.csv) · [longctx_summary](results/mono_decodebench_longctx_summary.csv)）：

| 8K/512 并发 | 同 NUMA 0 · 原版 B → 去重 C 吞吐 (tok/s) | 平均 TPOT (ms) | 同 NUMA 1 · 关闭 Mono A → 去重 C 吞吐 (tok/s) | 平均 TPOT (ms) | C 组 304 CTA 步数 |
|---:|---:|---:|---:|---:|---:|
| **C42** | 1891.04 → 1895.87 (**+0.26%**) | 21.76 → 21.68 (−0.36%) | 1307.64 → 1871.87 (**+43.15%**) | 31.59 → 21.97 (**−30.46%**) | 0 |
| **C48** | 1505.84 → **2021.13 (+34.22%)** | 31.34 → **23.22 (−25.93%)** | 1428.71 → **1992.72 (+39.48%)** | 33.00 → **23.54 (−28.66%)** | 0 |
| **C80** | 1906.21 → **2374.65 (+24.57%)** | 41.08 → **32.86 (−20.02%)** | 1811.70 → **2342.85 (+29.32%)** | 43.25 → **33.29 (−23.02%)** | **6,015 / 6,019** |
| **C96** | 2170.47 → **2563.16 (+18.09%)** | 43.19 → **36.45 (−15.62%)** | 2062.11 → **2529.59 (+22.67%)** | 45.50 → **36.96 (−18.77%)** | **6,062 / 6,068** |

固定 `C96`、输出 512，在 NUMA 0 隔离测试“同 M96 内核仅去重”（`B_sdl304` vs `C`），在 NUMA 1 测试“关闭 Mono vs 去重 M96”（`A` vs `C`，所有轮次均零等待、零抢占、零 SWA prefill）：

| C96 输入长度 | 同 NUMA 0 · `B_sdl304` → 去重 C 吞吐 (tok/s) | KV 峰值（`B_sdl304` → C） | 同 NUMA 1 · 关闭 Mono A → 去重 C 吞吐 (tok/s) | 引擎 TPOT（A → C, ms） |
|---:|---:|---:|---:|---:|
| **32 Ki** | 2502.80 → 2502.79 (**≈0.00%**) | 10.92% → 4.00% | 2039.23 → **2459.36 (+20.60%)** | 44.23 → **35.91 (−18.81%)** |
| **64 Ki** | 2353.22 → 2353.61 (**+0.02%**) | 20.98% → 7.68% | 1904.50 → **2319.44 (+21.79%)** | 46.31 → **37.18 (−19.73%)** |
| **128 Ki** | 2078.19 → 2078.04 (**−0.01%**) | 41.09% → 15.05% | 1662.99 → **2057.31 (+23.71%)** | 49.71 → **39.01 (−21.53%)** |
| **256 Ki** | 1703.74 → 1703.58 (**−0.01%**) | **81.32% → 29.79%** | 1340.87 → **1687.21 (+25.83%)** | 56.08 → **41.75 (−25.55%)** |
| **544 Ki** | —（超出 `B_sdl304` 25.6M 上限） | — | 969.95 → **1229.80 (+26.79%)** | 68.39 → **47.90 (−29.95%)** |

在未撞 KV 上限区间，`C vs B_sdl304` 吞吐差仅 **−0.01% 至 +0.02%**（去重零计算开销），同时把 256 Ki 的 KV 峰值从 **81.32% 压降至 29.79%**，并撑下 `B_sdl304` 无法装载的 544 Ki 档。在 `32K → 544K` 扩展中，去重 C 相对常规 TP4（A）的吞吐优势从 **+20.60% 持续扩至 +26.79%**（TPOT 降幅由 −18.81% 扩至 **−29.95%**）。去重 C 在 NUMA 1 的绝对吞吐比 NUMA 0 低 0.96%–1.74%，所有百分比均严格在同 NUMA 内计算。

#### （3）真实单机 1P1D PD 分离对照（P/D 各 TP4，Mooncake TCP 实传 `fp8_ds_mla`）

前 4 卡固定为同一 Prefill 实例（关闭 mono），后 4 卡依次切换常规 TP4（A）、原版 mono（Stock B）与 SDL304 去重（C），全部组远端 KV 命中率均为 **100%**、零传输错误（[8K/512 汇总](results/mono_pd_8k512_summary.csv) · [320 Ki 三方汇总](results/mono_pd_320k_pressure_summary.csv) · [三方对照](results/mono_pd_320k_pressure_comparisons.csv)）：

| 320 Ki / 8 Ki · C96（96/96 零失败） | 可用 KV (GiB) | KV 峰值 | 容量等待峰值 / 抢占 | Mono 命中率 / M>80 步占比 | D 输出吞吐 (tok/s) | 引擎平均 TPOT (ms) | 客户端 P50 / P99 TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A · 关闭 Mono（常规 TP4）** | 122.51 | 44.83% | 0 / 0 | 0% / 0% | 1,515.28 | 49.68 | 50.01 / 50.96 |
| **B · Stock Mono（M≤42）** | 53.22 | **99.9957%** | **3 / 1** | 48.7% / 0% | 1,585.55 | 43.77 | 44.80 / 46.66 |
| **C · SDL304 去重（M≤96）** | **145.31** | **37.53%** | **0 / 0** | **100% / 16.2%**（2,684/16,531） | **1,863.58**（**+22.99% vs A / +17.54% vs B**） | **31.15**（**−37.30% / −28.84%**） | **31.84 / 33.99** |

- **320 Ki 归因**：受单 P 实例喂料限制，C 组 16,531 个 decode 步中 M>80 占 **16.2%**（含 1,286 步 M96 304 CTA），多数时间处于 M43–M80；B 组 KV 峰值触顶（99.9957%）但仅触发 1 次抢占（容量等待峰值 3），Mono 命中率 48.7%。因此这一档 C 相对 B 的 **+17.54%** 收益主要来自 M>42 准入扩容，去重则保证在 145.31 GiB KV 下零抢占（KV 峰值 37.53%）；纯显存扩容的价值由上节 `DecodeBenchConnector` 256 Ki 档（81.32%→29.79%）与 544 Ki 档（超出 B 上限）验证。表格“容量等待峰值”仅计 KV 容量不足引起的等待（不含远端 KV 传输中请求：A/B/C 的 `d_waiting_peak` 分别为 15/12/37）。
- **普通 8K/512 档（C32–C96，24 轮 6,144 请求零失败零抢占）**：受单 P 喂料限制（C96 时 D 实测最大 M=48），C32 零回归（D 平均 TPOT 17.00 → 17.00 ms），C80 / C96 下 D 端平均 TPOT 降 **18.3% / 17.7%**（25.08 → 20.64 ms），P99 TPOT 从 49.23 降至 24.85 ms（**−49.5%**）。

### 4.3 硬件剖析与 K2 内核优化边界（探索归因，未合入主线）

针对 M96 K2（304 CTA），我们在单层合成输入（TP4、`ratio=0`）上完成了全局时间戳分阶段拆分、编译资源账本、`rocprofv3` 硬件计数器、9,728 CTA MoE 子阶段诊断、热循环反汇编与四类优化杠杆消融（完整数据表与逐口径解释见 [TECHNICAL_REPORT.md §6.2–§6.5](TECHNICAL_REPORT.md#62-k2-与-ffn-时延口径对照)）。核心结论如下，均未合入线上主线 `SDL304`：

- **硬件与编译定位**：M96 K2 实测 LDS 精确 **65,536 B**、**0 VGPR spill / 0 B scratch**；`rocprofv3` 测得有效带宽代理 **2,030.78 GB/s（33.85% 峰值）**、`VALU/MFMA = 23.66`、有效算力 133.14 TFLOPS。反汇编核验全部 **335 次 SGPR spill 均位于热 K32 循环之外**，真正耗时的子阶段是 `Routed UG`（CTA 中位/最慢 241.84 / 256.80 μs）与 `Routed Down` 跨轮路由拖尾（138.16 / 194.16 μs，**+40.5%**），静态额外 tile 重分配无法消除随机拖尾。
- **E8M0 预折入存储拖慢（−15.56%）**：将 4-bit 权重预先折入 E8M0 并以 FP8 存储虽把 `VALU/MFMA` 从 24.73 砍半至 12.51，但权重读量激增 **+81.84%**，在访存受限的 persistent decode 中拖慢 **15.56%**（与[项目 1](../mxfp4-moe-fp8/README.md)淘汰 `FP8-W8A8` 的内存带宽约束一致）。
- **精度与结构边界**：改为逐 token FP8 激活以实现链式 `mfma_fp8(..., acc)`（A2）后，固定 prefill 首步 192 对 logits 平均 KL 达 **0.2826**（全链式）/ **0.0345 nat**（仅 UG），超过 0.001 nat 门槛，表明 Mono 保留 MXFP8 块级激活有精度必要。在保持当前 LDS 布局与四 rank 逐位一致约束下，最佳单点组合 **A1 位重排 + B Down-late** 在 M64/M80/M96 单层 FFN 分别提速 **+3.72% / +4.28% / +3.71%**（M96 616.69 → 594.64 μs、`VALU/MFMA −7.52%`），单点内核改动收益 ≤ 4%，主线因此维持简洁的 `SDL304`。

![Mono C96 Long-Context Scaling and K2 Optimization Ablation](results/fig4_mono_longctx_and_k2_optim.svg)

---

## 5. 正确性与高 M 质量验证

1. **四 Rank 合成功能门禁与单层 K2（逐元素通过）**：以分块到 M≤42 的参考输出作为真值，验证完整 M96（含边界 M、路由 payload、3-word 位图与 304 CTA 调度）及 100 次交替 Graph replay 一致性（[gate-audit-3876.json](results/gate-audit-3876.json)）；K2 单层同输入对照（M64 / M96）全部轮次逐元素一致。
2. **高 M 首步 Decode 根因定位（固定统一 96×128-token prefill）**（[mono_equal_prefill_first_decode.csv](results/mono_equal_prefill_first_decode.csv)）：

   | 首步 Decode 对照 | 样本行 | 平均 KL | 平均余弦 | Top-1 一致 | L0 / L19 / L39 相对 L2 |
   |---|---:|---:|---:|---:|---:|
   | **M96 · 288 CTA vs 304 CTA** | 192 | **0.000000** | **1.000000** | **192/192** | **0 / 0 / 0** |
   | **SDL304 · M42 vs M96** | 84 | 0.000065 | 0.999848 | **84/84** | 0 / 0 / 0.24% |
   | **SDL304 · M80 vs M96** | 160 | 0.000798 | 0.999352 | **160/160** | 0 / 1.04% / 1.10% |
   | **Stock M96（常规）vs SDL304 M96（mono）** | 192 | 0.027903 | 0.994446 | 180/192 | 2.15% / 12.31% / 11.52% |

   288 扩到 304 CTA 在 192 对完整词表 logits 与 L0/L19/L39 hidden 上**完全逐位一致**，SDL304 跨 M42/80/96 首步 top-1 100% 一致（M42 vs M96 `KL = 6.5×10⁻⁵`）。表末行的 `KL = 0.0279` 是上游 gfx942 Mono（W4A8/MXFP8 融合路径）与常规 BF16 回退路径从 L0 起即存在的跨路径数值差，并非 M42→M96 扩容引入；C96 短 greedy（12×96 tokens，[questions](results/mono_greedy_c96_questions.csv)）4.95% 的同位置匹配率正源于该跨路径数值差经自回归逐步分叉。

3. **C96 真实模型任务质量对照（GPQA Diamond 198 题，T=0，thinking off）**（[summary](results/mono_gpqa_c96_summary.csv) · [flips](results/mono_gpqa_c96_flips.csv)）：
   - **原版（stock，M>42 回退常规路径）**：**149/198（75.25%）**（7 题截断）。
   - **SDL304（790 步 M>80 全命中 304 CTA，含 664 步 M96 / 529 步逻辑 C96）**：单轮 **153/198（77.27%）**（6 题截断；9 题仅原版对、13 题仅 SDL304 对，27 题选项变化），差异落在 T=0 自重跑翻转噪声内，未见质量退化。

---

## 6. 架构约束与使用前提

- **M96 布局约束**：在当前布局（512 线程 / 6 行 tile / 两轮调度）下，M97 同时触及四项约束：K2 seam LDS（65,536 B）、MoE LDS（65,536 B）、两轮 304 CTA 容量（608）与 K1 placement guard；继续扩容需修改 tile 行数或改为三轮调度。M96 K2 实测 0 VGPR spill（M64 中间档有 8 VGPR spill / 36 B/lane scratch，各 K2 specialization 含 249–335 SGPR spill）。
- **聚合部署 vs PD 分离适用场景**：聚合部署因需兼顾常规 Prefill 必须保留双份权重（165.81 GiB/卡，可用 KV 53.24 GiB）；Decode-only 去重方案释放 93.23 GiB/卡（可用 KV 145.31 GiB）适用于无大 batch 常规 Prefill 的 PD 分离 D 节点，且原生加载阶段仍需短暂峰值 165.81 GiB 以完成 `weights942` 构建与探测。
- **底层推导**：完整 LDS 字节账本、Int16 路由值域证明、时延口径对照与 K2 详细消融表见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)。

## 7. 无 GPU 指标复核

本目录自带原始逐请求数据与 CPU 校验脚本，可在无 GPU 机器上独立重算本文 E2E 与 FFN 指标：

```bash
cd projects/mono-decode-m96
python3 tools/check-results.py
python3 tools/inspect-resources.py --rows 42,80,96,97
python3 results/plot_charts.py
```
