# Mono Decode 扩容：Persistent Kernel 从 M≤42 到 M≤96

MI325X 上的 persistent decode megakernel（mono）原版仅支持 **M≤42**，超过阈值即回退常规路径导致吞吐悬崖；且聚合部署必须双份常驻权重，挤压可用 KV 空间。本项目在 64 KiB LDS 硬上限内将 mono 扩容至 **M≤96**（最终版 `SDL304`），并面向 PD 分离 Decode-only 节点释放 **93.23 GiB/卡**冗余原权重：

- **M42 → M96 扩容与聚合收益**：重排 65,536 B LDS 分时复用布局并引入两轮 304 CTA 调度；聚合服务在 C48 消除回退悬崖（**+17.98%** 吞吐 / **−19.49%** 中位 TPOT），8K/1K C96 吞吐 **+10.22%**。
- **Decode-only 显存去重与长上下文优势**：释放 93.23 GiB/卡原权重后可用 KV 达 **145.31 GiB/卡**（较常规 TP4 **+18.6%**、较双份常驻 **2.73×**），纯 Decode 满载相对原版 mono 提速 **+18.1% – +34.2%**，32K→544K 长上下文相对常规 TP4 收益扩至 **+26.8%**（TPOT **−30.0%**），真实 1P1D 320 Ki 压力档零抢占且输出 **+17.5% / +23.0%**。
- **正确性与硬件极限**：去重前后四 rank 词表 logits 与采样层 hidden **逐位一致（KL = 0）**，C96 GPQA Diamond 无退化（153 vs 149 / 198）；M96 K2 实测 **0 VGPR spill / 0 B scratch**，M97 同时触及四项硬件边界。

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

时延口径拆解（[profile-summary.json](results/profile-summary.json)，完整五套口径对照见 [TECHNICAL_REPORT.md §6.2](TECHNICAL_REPORT.md#62-k2-与-ffn-时延口径对照)）：
- **纯 GPU 步长**：C96（8192/256）32 个纯 decode step 均值 **25.73 ms**（累计 K1 4.08 ms、K2 19.73 ms，单次 K2 均值约 **493 μs**）。
- **服务级 TPOT 差额**：纯 `DecodeBenchConnector` C96 平均 TPOT 为 **36.45 ms**；8K/1K 聚合服务为 **45.53 ms**，差额来自 chunked prefill 穿插停顿与 host 调度。

---

## 2. 硬件硬约束与核心设计

单靠把 CTA 轮数加倍不够，扩容同时受 **64 KiB（65,536 B）LDS 上限**、persistent CTA 驻留死锁和 Int16 索引范围制约：

1. **64 KiB LDS 字节级精算与 Union 分时复用**：
   - **K2 Seam 精确触顶**：`red (16,384 B) + rl (256M) + fl (12,288 B) + pl (128M) = 28,672 + 384M`。M96 恰好为 **65,536 B**；M97 为 65,920 B 超限，确定了当前布局（512 线程 / 6 行 tile）的上限就是 M96。
   - **MoE Stage 同步触顶 65,536 B**：在 `red (8,192 B) + tab (9,808 B) + pair (384 B) + stage (47,136 B) + tls/pad (16 B)` 下装满。`stage` 通过 union 在 shared / UG / down 之间按非重叠生命周期复用，高 M down workspace 为 `4,128 + 448M = 47,136 B`（支撑双 slot contribution `384M` + 双 slot shared-down SDL `64M`）。
2. **路由表压缩与数值保真**：将原路由元数据压缩为 Int16 紧凑 `pick / slot / prefix / tile index`（逐项证明 sentinel 与值域不溢出）及 3-word 专家位图，同时保留 BF16 暂存与有效列 FP32 reduction，不改变原数学精度。
3. **有界两轮 Shared 调度 + 高 M 恢复双 Down Slot**：用两轮 304 CTA（容量 608）覆盖 M96 所需的 576 个 shared 任务；相比 M>80 单 down slot 的 `FRESH96`，`SDL288 / SDL304` 通过压缩路由索引腾出第二个 down slot 所需的 LDS。
4. **Placement 与同步约束（K1 / K2 不能统一改 grid）**：persistent kernel 中盲目扩大 grid 会导致消费者占满 CU 而阻挡未驻留的生产者，引发死锁。改动严格隔离 K1（固定 256 CTA）与 K2（M>80 扩至 304 CTA），并同步扩展 host runner、graph scratch 与 peer epoch 容量。

![Mono M96 LDS Budget and Ablation](results/fig1_mono_m96_summary.svg)

---

## 3. 代码改动清单（相对原版 9 个文件）

补丁以 vLLM `0.32.1rc1.dev117+gdf3bd094a` 中的 stock M42 AMD 源码为基线（source digest `768f45bd4334668556415d11a1bbe248d1b3a23fff5f553534a5d8c1a1080a47`；[完整 diff](patches/mono-m42-to-m96.patch) · [汇总数据](results/metrics.csv)）：

| 模块 | 文件 | 核心改动 |
|---|---|---|
| 入口与图容量 | [mono_decode.py](src/amd/mono_decode.py)、[layer.py](src/amd/mono/layer.py)、[runner.py](src/amd/mono/runner.py) | 放宽 M≤96 准入、扩展 runner/scratch/peer 容量与 K2 grid 派发 |
| 计划与注意力 | [plan.py](src/amd/mono/common/plan.py)、[back.py](src/amd/mono/attention/back.py)、[device.py](src/amd/mono/attention/device.py) | 304 CTA 两轮调度计划与 K2 attention-back 适配 |
| Seam 与 MoE | [seam.py](src/amd/mono/stages/seam.py)、[moe.py](src/amd/mono/stages/moe.py)、[moe_shape.py](src/amd/mono/stages/moe_shape.py) | 65,536 B LDS union 布局、Int16 紧凑路由、3-word 位图、双 down slot |
| Decode-only 去重 | [mono_release.py](src/dedup/mono_release.py)、[install_release.py](src/dedup/install_release.py) | 启动探测后校验零别名并释放 640 项原存储（93.23 GiB/卡），同时对常规回退路径加硬断言门禁 |

---

## 4. 实测结果、并发扫描与硬件剖析

> **实验环境与缩写**：4× / 8×MI325X（gfx942，每卡 304 CU），TP4，vLLM `0.32.1rc1.dev117+gdf3bd094a` ROCm nightly，全部对照均在同镜像、同卡组完成。`FRESH96` / `SDL288` / `SDL304` 依次为 M96 单 slot（288 CTA）、双 slot（288 CTA）与 304 CTA 最终版；`B_sdl304` 指运行 `SDL304` 但保留原权重的双份常驻对照；`ratio=0` 指单层合成压测仅测解码步。公共口径见 [methodology](../../docs/methodology.md)。

### 4.1 PD 聚合服务对照（4×MI325X，TP4，8K/512 与 8K/1K）

#### （1）并发阈值扫描（8K/512，C42–C96）

同一组四卡交叉测量原版 mono（M≤42）与 SDL304（M≤96），输入 8,192 / 输出 512，M 为含 Graph padding 的实际 kernel 行数（C80 满载 80 条逻辑请求对应 kernel M84；原始表：[mono_threshold_summary.csv](results/mono_threshold_summary.csv)）：

| 并发 | 路线 | M 均值 / P95 / 最大 | Mono 命中率 | M>80 且 304 CTA 步数 | 中位 / 均值 TPOT (ms) | 输出吞吐 (tok/s) | 总吞吐 (tok/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **C42** | 原版 / SDL304 | 41.75 / 42 / 42 | 100.0% → **100.0%** | 0 / 0 | 31.65 → 31.61 (**−0.12%**) | 1096.65 → 1102.65 (**+0.55%**) | 18651.54 → 18753.71 |
| **C48** | 原版 / SDL304 | 47.68 / 48 / 48 | 1.31% → **100.0%** | 0 / 0 | 45.73 → **36.82 (−19.49%)** | 951.82 → **1122.98 (+17.98%)** | 16188.36 → 19099.42 |
| **C80** | 原版 / SDL304 | 83.02 / 84 / 84 | 1.27% → **100.0%** | 0 / **6,646** | 71.73 → **62.66 (−12.64%)** | 1045.64 → **1172.54 (+12.14%)** | 17784.11 → 19942.26 |
| **C96** | 原版 / SDL304 | 94.69 / 96 / 96 | 1.36% → **100.0%** | 0 / **4,692** | 79.11 → **72.05 (−8.93%)** | 1145.60 → **1243.07 (+8.51%)** | 19484.12 → 21141.86 |

- **C42 零回归，C48 消除悬崖**：跨过 M42 到 C48 时，原版 98.7% 的 decode step 回退常规路径，吞吐跌破 C42 水平（1096.65 → 951.82 tok/s）；SDL304 取得最大单档收益（**+17.98%** 吞吐 / **−19.49%** 中位 TPOT）。
- **高并发全命中 304 CTA**：C80 与 C96 全量走 304 CTA 路径，维持 **+12.14% / +8.51%** 优势（C96 均值 TPOT 73.85 → 67.01 ms，−9.26%）。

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

在 CDNA3（gfx942）上，`mono/weights942.py` 将 384 专家重排为 `fp4_tile_major`（无 padding 576 宽度）并将 Dense 层重建为 FNUZ FP8 副本。聚合部署因 Prefill 与超阈值回退离不开原权重，导致双份常驻；在 **PD 分离 Decode-only 节点**中，M42→M96 扩容配合 `max_num_seqs ≤ 96` 达成 100% 命中、零回退，启动探测后即可安全释放原权重。

#### （1）同镜像三组显存与 KV 预算（4×MI325X，TP4，TP0 实测）

原始表：[mono_dedup_memory_kv.csv](results/mono_dedup_memory_kv.csv) · [逐类释放明细](results/mono_dedup_released_by_category.csv) · [逐位门禁](results/mono_dedup_bitwise_gate.csv)：

| 组别（同 vLLM 0.32 nightly 镜像） | 加载后模型占用 (GiB) | weights + non-torch (GiB) | 可用 KV 预算 (GiB) | 引擎 KV 容量 (tokens) |
|---|---:|---:|---:|---:|
| **A · 关闭 Mono**（常规 TP4） | 96.30 | 102.75 | 122.51 | 50,005,312 |
| **B · SDL304 保留原权重**（双份常驻） | 165.81 | 172.07 | 53.24 | 21,725,989 |
| **C · SDL304 Decode-only 释放原权重** | **72.08** | **80.00** | **145.31（+18.6% vs A / 2.73× vs B）** | **59,310,557（+18.6% vs A）** |

- **释放构成**：C 组每卡释放 640 项原存储共 **93.23 GiB**（`routed_mxfp4 84.38` + `routed_scale 5.27` + `dense_bf16 3.53` + `dense_scale 0.06 GiB`）。去掉了 A 组里反量化成 BF16 的 Dense 权重与 640-padded 专家列后，可用 KV 比关闭 Mono 的常规 TP4 净多 **+22.80 GiB/卡（+18.6%）**。
- **逐位等价门禁**：固定 prefill 后，M42（256 CTA）、M80（256 CTA）与 M96（304 CTA）四个 TP rank 的采样层 hidden 与词表 logits 全部 **逐位一致（`max_abs_diff = 0`、`KL = 0`、top-1 = 100%）**。

> KV token 容量口径注：上表独立显存校准与下文 1P1D / DecodeBench 使用相同 GiB 预算（122.51 / 53.22 / 145.31 GiB），但后者启用 `fp8_ds_mla` 与 PD 连接器 KV block 配置，因此总 token 容量为 `58.96M / 25.61M / 69.94M`（GiB 口径一致，见 [methodology](../../docs/methodology.md)）。

#### （2）纯 Decode-only 满载与长上下文扩展（`DecodeBenchConnector`）

剥离 1P1D 单 P 喂料限制，用 8 卡两波同 NUMA 交叉配对，完成 **8K/512 四档扫描**（48 正式轮、12,768 请求零失败；[comparisons](results/mono_decodebench_comparisons.csv) · [arm_summary](results/mono_decodebench_arm_summary.csv)）与 **C96 长上下文扩展（32K–544K，输出 512）**（50 正式轮、9,600 请求零失败；[longctx_comparisons](results/mono_decodebench_longctx_comparisons.csv) · [longctx_summary](results/mono_decodebench_longctx_summary.csv)）：

| 8K/512 并发 | 同 NUMA 0 · 原版 B → 去重 C 吞吐 (tok/s) | 平均 TPOT (ms) | 同 NUMA 1 · 关闭 Mono A → 去重 C 吞吐 (tok/s) | 平均 TPOT (ms) | C 组 304 CTA 步数 |
|---:|---:|---:|---:|---:|---:|
| **C42** | 1891.04 → 1895.87 (**+0.26%**) | 21.76 → 21.68 (−0.36%) | 1307.64 → 1871.87 (**+43.15%**) | 31.59 → 21.97 (**−30.46%**) | 0 |
| **C48** | 1505.84 → **2021.13 (+34.22%)** | 31.34 → **23.22 (−25.93%)** | 1428.71 → **1992.72 (+39.48%)** | 33.00 → **23.54 (−28.66%)** | 0 |
| **C80** | 1906.21 → **2374.65 (+24.57%)** | 41.08 → **32.86 (−20.02%)** | 1811.70 → **2342.85 (+29.32%)** | 43.25 → **33.29 (−23.02%)** | **6,015 / 6,019** |
| **C96** | 2170.47 → **2563.16 (+18.09%)** | 43.19 → **36.45 (−15.62%)** | 2062.11 → **2529.59 (+22.67%)** | 45.50 → **36.96 (−18.77%)** | **6,062 / 6,068** |

固定 `C96`、输出 512，在 NUMA 0 隔离测试同内核仅去重（`B_sdl304` vs `C`），在 NUMA 1 测试关闭 Mono vs 去重 M96（`A` vs `C`，所有轮次零等待、零抢占、零 SWA prefill）：

| C96 输入长度 | 同 NUMA 0 · `B_sdl304` → 去重 C 吞吐 (tok/s) | KV 峰值（`B_sdl304` → C） | 同 NUMA 1 · 关闭 Mono A → 去重 C 吞吐 (tok/s) | 引擎 TPOT（A → C, ms） |
|---:|---:|---:|---:|---:|
| **32 Ki** | 2502.80 → 2502.79 (**≈0.00%**) | 10.92% → 4.00% | 2039.23 → **2459.36 (+20.60%)** | 44.23 → **35.91 (−18.81%)** |
| **64 Ki** | 2353.22 → 2353.61 (**+0.02%**) | 20.98% → 7.68% | 1904.50 → **2319.44 (+21.79%)** | 46.31 → **37.18 (−19.73%)** |
| **128 Ki** | 2078.19 → 2078.04 (**−0.01%**) | 41.09% → 15.05% | 1662.99 → **2057.31 (+23.71%)** | 49.71 → **39.01 (−21.53%)** |
| **256 Ki** | 1703.74 → 1703.58 (**−0.01%**) | **81.32% → 29.79%** | 1340.87 → **1687.21 (+25.83%)** | 56.08 → **41.75 (−25.55%)** |
| **544 Ki** | —（超出 `B_sdl304` 25.6M 上限） | — | 969.95 → **1229.80 (+26.79%)** | 68.39 → **47.90 (−29.95%)** |

- **去重零计算开销**：未撞 KV 上限区间内，`C vs B_sdl304` 吞吐差仅 **−0.01% 至 +0.02%**，同时将 256 Ki 的 KV 峰值从 **81.32% 压降至 29.79%**，并撑下 `B_sdl304` 装不下的 544 Ki 档。
- **长上下文收益扩大**：`32K → 544K` 下去重 C 相对常规 TP4（A）的吞吐优势由 **+20.60% 扩至 +26.79%**，TPOT 降幅由 −18.81% 扩至 **−29.95%**（NUMA 1 绝对吞吐比 NUMA 0 低 0.96%–1.74%，全部增幅均在同 NUMA 内计算）。

#### （3）真实单机 1P1D PD 分离对照（P/D 各 TP4，Mooncake TCP 实传 `fp8_ds_mla`）

前 4 卡固定为同一 Prefill 实例（关闭 mono），后 4 卡依次切换常规 TP4（A）、原版 mono（Stock B）与 SDL304 去重（C），全部组远端 KV 命中率 **100%**、零传输错误（[8K/512 汇总](results/mono_pd_8k512_summary.csv) · [320 Ki 三方汇总](results/mono_pd_320k_pressure_summary.csv) · [三方对照](results/mono_pd_320k_pressure_comparisons.csv)）：

| 320 Ki / 8 Ki · C96（96/96 零失败） | 可用 KV (GiB) | KV 峰值 | 容量等待峰值 / 抢占 | Mono 命中率 / M>80 步占比 | D 输出吞吐 (tok/s) | 引擎平均 TPOT (ms) | 客户端 P50 / P99 TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A · 关闭 Mono（常规 TP4）** | 122.51 | 44.83% | 0 / 0 | 0% / 0% | 1,515.28 | 49.68 | 50.01 / 50.96 |
| **B · Stock Mono（M≤42）** | 53.22 | **99.9957%** | **3 / 1** | 48.7% / 0% | 1,585.55 | 43.77 | 44.80 / 46.66 |
| **C · SDL304 去重（M≤96）** | **145.31** | **37.53%** | **0 / 0** | **100% / 16.2%**（2,684/16,531） | **1,863.58**（**+22.99% vs A / +17.54% vs B**） | **31.15**（**−37.30% / −28.84%**） | **31.84 / 33.99** |

- **320 Ki 归因**：受单 P 实例喂料限制，C 组 16,531 步中 M>80 占 **16.2%**（含 1,286 步 M96 304 CTA）；B 组 KV 触顶（99.9957%）触发 1 次抢占且 Mono 命中率仅 48.7%。因此 C 相对 B 的 **+17.54%** 收益主要来自 M>42 准入扩容，去重则保证 145.31 GiB KV 下零抢占（表格“容量等待峰值”不含远端 KV 传输中请求：A/B/C 的 `d_waiting_peak` 分别为 15/12/37）。
- **普通 8K/512 档（C32–C96，24 轮 6,144 请求零失败）**：受单 P 喂料限制（C96 时 D 最大 M=48），C32 零回归（17.00 ms），C80 / C96 下 D 平均 TPOT 降 **18.3% / 17.7%**（25.08 → 20.64 ms），P99 TPOT 从 49.23 降至 **24.85 ms（−49.5%）**。

### 4.3 硬件剖析与 K2 内核优化边界（探索归因，未合入主线）

针对 M96 K2（304 CTA），在单层合成输入（TP4、`ratio=0`）上完成了时间戳拆分、资源账本、`rocprofv3` 计数器、9,728 CTA 子阶段诊断与四类优化消融（完整数据见 [TECHNICAL_REPORT.md §6.2–§6.5](TECHNICAL_REPORT.md#62-k2-与-ffn-时延口径对照)），以下探索均未合入线上主线 `SDL304`：

- **热点定位**：M96 K2 LDS 精确 **65,536 B**、**0 VGPR spill / 0 B scratch**，有效带宽代理 **2,030.78 GB/s（33.85% 峰值）**、`VALU/MFMA = 23.66`、有效算力 133.14 TFLOPS；全部 **335 次 SGPR spill 均在热 K32 循环外**。主要热点为 `Routed UG`（CTA 中位/最慢 241.84 / 256.80 μs）与 `Routed Down` 跨轮路由拖尾（138.16 / 194.16 μs，**+40.5%**），静态 tile 重分配无法消除随机拖尾。
- **预折入 FP8 存储拖慢（−15.56%）**：将 4-bit 权重预折入 E8M0 并以 FP8 存储虽将 `VALU/MFMA` 从 24.73 砍半至 12.51，但权重读量增 **+81.84%**，在访存受限 decode 中拖慢 **15.56%**（与[项目 1](../mxfp4-moe-fp8/README.md)淘汰 `FP8-W8A8` 一致）。
- **激活精度与单点收益上限**：改逐 token FP8 激活以链式调用 `mfma_fp8`（A2）后，固定 prefill 首步 logits 平均 KL 达 **0.2826**（全链式）/ **0.0345 nat**（仅 UG），超过 0.001 nat 门槛，证明保留 MXFP8 块级激活有精度必要。在保持现有 LDS 与四 rank 逐位一致约束下，最佳单点组合 **A1 位重排 + B Down-late** 在 M64/M80/M96 FFN 仅提速 **+3.72% / +4.28% / +3.71%**（M96 616.69 → 594.64 μs），收益 ≤ 4%，主线故维持简洁的 `SDL304`。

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

   288 扩到 304 CTA 在 192 对完整词表 logits 与 L0/L19/L39 hidden 上**完全逐位一致**，SDL304 跨 M42/80/96 首步 top-1 100% 一致（M42 vs M96 `KL = 6.5×10⁻⁵`）。表末行的 `KL = 0.0279` 是上游 Mono（W4A8/MXFP8 融合路径）与常规 BF16 回退路径从 L0 起即存在的跨路径数值差，并非 M42→M96 扩容引入；C96 短 greedy（12×96 tokens，[questions](results/mono_greedy_c96_questions.csv)）4.95% 的同位置匹配率正源于该跨路径数值差经自回归逐步分叉。

3. **C96 真实模型任务质量对照（GPQA Diamond 198 题，T=0，thinking off）**（[summary](results/mono_gpqa_c96_summary.csv) · [flips](results/mono_gpqa_c96_flips.csv)）：
   - **原版（stock，M>42 回退常规路径）**：**149/198（75.25%）**（7 题截断）。
   - **SDL304（790 步 M>80 全命中 304 CTA，含 664 步 M96 / 529 步逻辑 C96）**：单轮 **153/198（77.27%）**（6 题截断；9 题仅原版对、13 题仅 SDL304 对，27 题选项变化），差异落在 T=0 自重跑翻转噪声内，未见质量退化。

---

## 6. 架构约束、工作范围与复现

- **M96 布局约束**：当前布局（512 线程 / 6 行 tile / 两轮调度）下，M97 同时触及 K2 seam LDS（65,536 B）、MoE LDS（65,536 B）、两轮 304 CTA 容量（608）与 K1 placement guard；继续扩容需改 tile 行数或三轮调度。M96 K2 实测 0 VGPR spill（M64 中间档有 8 VGPR spill / 36 B/lane scratch，各 K2 specialization 含 249–335 SGPR spill）。
- **部署适用场景**：聚合部署需兼顾常规 Prefill，必须保留双份权重（165.81 GiB/卡，可用 KV 53.24 GiB）；Decode-only 去重释放 93.23 GiB/卡（可用 KV 145.31 GiB）适用于无大 batch 常规 Prefill 的 PD 分离 D 节点，且原生加载阶段仍需短暂峰值 165.81 GiB 完成 `weights942` 构建与探测。
- **工作范围**：原版 mono 基础架构、W4A8 软件 FP4→FP8 MFMA 路径与 M≤42 实现为上游已有；本人工作是 M42→M96 约束定位、LDS 字节级重设计、路由压缩、调度扩容、Decode-only 冗余原权重释放、跨卡门禁与 PD 分离压测验证。完整底层推导见 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)。
- **无 GPU 指标复核**（原始逐请求数据与 CPU 校验脚本均在本目录）：

```bash
cd projects/mono-decode-m96
python3 tools/check-results.py
python3 tools/inspect-resources.py --rows 42,80,96,97
python3 results/plot_charts.py
```
