# Mono M96 实测明细、质量验证与 K2 底层剖析

本文完整展开 [README.md](../README.md) 中为控制篇幅而外链的评测数据、统计口径与原始记录入口，按“端到端服务与去重明细 → 正确性与精度验证 → 时延口径与 FFN 消融 → K2 硬件剖析与优化消融”顺序组织。上游 `mono` 结构背景与本人 M≤96 扩展/去重设计统一见 [机制详解](mechanism-m96-kernel.md)，公共测量口径见 [methodology](../../../docs/methodology.md)。

---

## 1. 端到端服务与 Decode-only 去重明细

### 1.1 Aggregated Serving 演进配对与逐轮数据（4×MI325X，TP4）

#### （1）8K/512 并发阈值扫描（C42–C96）统计口径说明

主报告 §3 的 4 档并发均在同一组四卡交叉测量（[`mono_threshold_summary.csv`](../results/mono_threshold_summary.csv)），其中两处统计口径在此补充说明：
- **轮次差异**：C42、C48、C80 各为 3 轮正式压测（504 / 576 / 960 请求），**C96 为 2 轮正式压测**（768 请求，零失败）。
- **实际 kernel `M` 均值**：受 Graph padding 影响，C80 逻辑 80 并发对应 kernel `M = 84`（原版 / `SDL304` 均值分别为 `83.02 / 83.02`）；C96 下原版与 `SDL304` 的 `M` 均值分别为 `94.63 / 94.72`（P95 与最大均为 96）。

#### （2）8K/1K 演进配对与 `SDL304` C96 逐轮明细

在输入 8,192 / 输出 1,024、T=0、每组 1 轮预热（192 请求）+ 3 轮正式（3×384 请求，零失败）下，三个演进版本各自与同批 `Stock M42`（原版 `--monokernel` 开启，下称 `Stock M42`）配对（[`metrics.csv`](../results/metrics.csv)）：

| Job ID | 并发 | 候选版本 | 同批 `Stock M42` 输出吞吐 (tok/s) | 候选输出吞吐 (tok/s) | 变化 | `Stock M42` → 候选 Mean TPOT (ms) |
|---|---:|---|---:|---:|---:|---:|
| 3870 | C80 | `FRESH96` | 1,649.31 | 1,811.08 | +9.81% | 44.31 → 40.08 |
| 3873 | C80 | `SDL288` | 1,640.52 | 1,800.96 | +9.78% | 44.67 → 40.15 |
| 3873 | C96 | `SDL288` | 1,751.80 | 1,876.22 | +7.10% | 50.13 → 46.56 |
| **3877** | **C96** | **`SDL304`** | **1,733.96** | **1,911.15** | **+10.22%** | **50.69 → 45.53** |

最终版 `SDL304`（Job 3877，C96）三轮正式明细如下（原始逐请求记录见 [`requests.json`](../results/requests.json)，可由 [`tools/check-results.py`](../tools/check-results.py) 重算复核）：

| 正式轮次 / Seed | `Stock M42` 吞吐 (tok/s) | `SDL304` 吞吐 (tok/s) | `Stock M42` Mean TPOT (ms) | `SDL304` Mean TPOT (ms) |
|---|---:|---:|---:|---:|
| Round 1 / 25 | 1,708.90 | 1,897.41 | 51.493 | 45.739 |
| Round 2 / 26 | 1,723.09 | 1,899.76 | 51.061 | 45.922 |
| Round 3 / 27 | 1,769.88 | 1,936.29 | 49.528 | 44.940 |
| **三轮均值** | **1,733.96** | **1,911.15 (+10.22%)** | **50.694** | **45.534 (−10.18%)** |

三轮合并统计（共 1,152 请求）的 P90 / P99 TPOT 分别从 `55.577 / 55.925 ms` 降至 **`49.563 / 50.057 ms`**（**−10.82% / −10.49%**）；Mean TTFT 为 `4,752.56 → 4,776.67 ms`（+0.51%）。

### 1.2 Decode-only 显存释放明细与 KV 容量口径

四卡每 rank 释放 640 个默认非融合路径原始存储项，耗时约 **1.02–1.05 s/rank**（[`mono_dedup_memory_kv.csv`](../results/mono_dedup_memory_kv.csv) · [`mono_dedup_released_by_category.csv`](../results/mono_dedup_released_by_category.csv)）：

| 释放类别 | 每卡字节数 (B) | 每卡释放量 (GiB) | 说明 |
|---|---:|---:|---|
| `routed_mxfp4_weight` | 90,596,966,400 | 84.38 | 40 层 384 路由专家原权重（含 640-padded 列） |
| `routed_e8m0_scale` | 5,662,310,400 | 5.27 | 路由专家原 E8M0 scale |
| `dense_bf16_weight` | 3,790,602,240 | 3.53 | 注意力与 shared expert 的 BF16 原权重 |
| `dense_e8m0_scale` | 59,228,160 | 0.06 | Dense 层原 E8M0 scale |
| **合计（640 项存储）** | **100,109,107,200** | **93.23** | 实际 allocator 下降 `93.73 GiB`（含缓存视图） |

**不同配置下 KV token 容量的差异说明**：在独立显存校准（[`mono_dedup_memory_kv.csv`](../results/mono_dedup_memory_kv.csv)）与后续 `DecodeBenchConnector` / 真实 1P1D 运行中，三组的**可用 KV 预算（GiB）完全一致**（`No Mono` `122.51 GiB` / `Dual Weights` `53.22–53.24 GiB` / `Dedup` `145.31 GiB`）。在独立显存校准口径下，这三组对应的总 KV token 容量依次为 `50.01M / 21.73M / 59.31M`；在 `DecodeBenchConnector` 与 1P1D 运行中，因启用了 `fp8_ds_mla` 与 PD 连接器 block 配置，同一 GiB 预算对应的总 token 容量变为 `58.96M / 25.61M / 69.94M`。不同配置之间统一用 GiB 比较。

### 1.3 纯 Decode-only（`DecodeBenchConnector`）交叉配对与轮次说明

为排除 1P1D 中单个 Prefill 实例的吞吐瓶颈，本节用 `DecodeBenchConnector` 测纯 Decode-only 性能（不含 Prefill 干扰，绝对吞吐不与下文 1.4 节的真实 1P1D 直接横比）。在 8×MI325X 上分两批做同 NUMA 交叉配对：
- **NUMA 0 与 NUMA 1 的固有差异**：同配置的去重版 `SDL304 Dedup` 在 NUMA 1 上吞吐稳定比 NUMA 0 低 **0.96%–1.74%**（8K 档 −1.27% 至 −1.41%；32K–256K 档 −0.96% 至 −1.74%）。因此本节所有相对增幅均在同一个 NUMA 内计算，不拿跨 NUMA 的绝对吞吐直接比较（[`mono_decodebench_comparisons.csv`](../results/mono_decodebench_comparisons.csv) · [`mono_decodebench_longctx_comparisons.csv`](../results/mono_decodebench_longctx_comparisons.csv)）。
- **轮次与样本量**：
  - 8K/512 四档（C42/C48/C80/C96）：共 48 轮正式（每档每组 3 轮）、12,768 请求零失败，C80 与 C96 全部命中 304 CTA（`6,015–6,068` 步）。
  - C96 长上下文（32K–544K，输出 512）：共 50 轮正式、9,600 请求零失败；其中 **32K–256K 每组 3 轮正式（576 请求），544K 档每组 1 轮正式（192 请求）**（[`mono_decodebench_longctx_summary.csv`](../results/mono_decodebench_longctx_summary.csv)）。双份权重 `SDL304 (Dual Weights)` 的 KV 上限仅 25.61M tokens，放不下 C96 并发、544K 上下文所需的 53.53M tokens，因此 544K 档仅在 NUMA 1 对比 `No Mono` 与 `SDL304 Dedup`。

### 1.4 真实单机 1P1D：8K/512 全四档与 320 Ki 等待队列拆解

前 4 卡固定为 `No Mono` Prefill 实例，后 4 卡为 Decode 实例，经 Mooncake TCP 实传 `fp8_ds_mla` KV，全部轮次远端 KV 命中率 **100%**、零传输错误、零失败。

#### （1）8K/512 四档（Stock M42 vs `SDL304 Dedup`，24 轮 6,144 请求，[`mono_pd_8k512_summary.csv`](../results/mono_pd_8k512_summary.csv)）

| 并发 | 路线 | Decode 最大 M | Mono 命中率 | Decode 平均 TPOT (ms) | 客户端 P99 TPOT (ms) | Decode throughput (tok/s) |
|---:|---|---:|---:|---:|---:|---:|
| **C32** | Stock M42 → Dedup | 32 → 32 | 100.0% → 100.0% | 16.99 → 17.00 (+0.0%) | 18.08 → 18.25 (+1.0%) | 1,439.2 → 1,437.2 (−0.1%) |
| **C48** | Stock M42 → Dedup | 48 → 42 | 98.1% → 100.0% | 20.27 → 19.72 (−2.7%) | 25.67 → 21.57 (−16.0%) | 1,624.9 → 1,647.5 (+1.4%) |
| **C80** | Stock M42 → Dedup | 80 → 48 | 82.5% → 100.0% | 25.02 → **20.44 (−18.3%)** | 38.95 → **21.66 (−44.4%)** | 1,684.3 → 1,742.3 (+3.4%) |
| **C96** | Stock M42 → Dedup | 80 → 48 | 81.8% → 100.0% | 25.08 → **20.64 (−17.7%)** | 39.22 → **21.91 (−44.1%)** | 1,700.8 → 1,767.2 (+3.9%) |

*注：上表 P99 采用与 320 Ki 压力表同口径的**客户端实测 `client_p99_tpot_ms`**；vLLM 引擎导出的 Prometheus 直方图分桶估算值（`decode_p99_tpot_histogram_ms`）在分桶边界较粗（C32–C96 去重组均落入 24.85 ms 分桶），故不作为主口径。此外，由于单个 Prefill 实例吞吐有限，8K/512 下去重组 Decode 实例最大实际 batch 仅达 `M = 48`，端到端吞吐受限于 Prefill 实例速率（仅 +3.9%），但消除了 C80/C96 时 `Stock M42` 因突发 fallback 带来的长尾 TPOT 抖动。*

#### （2）320 Ki / 8 Ki 压力档等待队列组成说明（[`mono_pd_320k_pressure_summary.csv`](../results/mono_pd_320k_pressure_summary.csv) · [`comparisons`](../results/mono_pd_320k_pressure_comparisons.csv)）

320 Ki 压力档主表已在 [README.md §4.3](../README.md#43-真实单机-1p1d-pd-分离对照320-ki-压力档与-8k512) 给出。此处补充等待队列的两类统计指标：
- **`d_capacity_waiting_peak`（因 KV 不足排队的峰值请求数）**：`No Mono` 为 0、`Stock M42` 为 **3**（同时触发 **1 次抢占**，KV 峰值 99.9957%）、`SDL304 Dedup` 为 **0**（零抢占，KV 峰值 37.53%）。
- **`d_waiting_peak`（包含正在等待远端 KV 传输的请求）**：三组依次为 15 / 12 / 37，这部分等待属于远端 KV 尚未拉取就绪（`d_deferred_waiting_peak` 分别为 15 / 12 / 37），并非 KV 容量不足。

---

## 2. 功能门禁与高 M 质量验证明细

### 2.1 四 Rank 合成功能门禁与去重逐位门禁

1. **M96 合成功能与路由 Payload 门禁（[`gate-audit-3876.json`](../results/gate-audit-3876.json)）**：
   - 先将输入切分为 `M ≤ 42` 的小块，用原版合法路径算出参考输出并拼接为真值；在真实 TP4 下覆盖随机路由（`normal`）与全 token 集中命中同一组 6 个专家的极端热点路由（`hot6`，专门压测第 3 个 32-bit 位图 word 与长队列）。
   - `hot6` 下从设备路由 payload 独立重建的专家位图在 M80 为 `[ffffffff, ffffffff, 0000ffff]`，在 M96 为 `[ffffffff, ffffffff, ffffffff]`。
   - 归档覆盖 **480 个输出张量**的独立字节比对、**952 份路由 payload** 重建（含 104 份高 M `hot6` 第三 word 校验），以及 **100 次交替 Graph replay** 的 epoch 推进检查（均通过）。
2. **Decode-only 去重前后逐位等价门禁（[`mono_dedup_bitwise_gate.csv`](../results/mono_dedup_bitwise_gate.csv)）**：
   - 固定相同 prefill（`96 × 128` tokens，逐位恢复冻结 KV Cache 2.00 GiB）后，对比释放原权重前后的 M42（256 CTA）、M80（256 CTA）与 M96（304 CTA）全部四个 TP rank：全部 12 组（3 档 M × 4 rank）的最终输出 `hidden state` 与 `logits` 均满足 **`max_abs_diff = 0.0`、`KL = 0.0`、top-1 一致率 100%**。

### 2.2 高 M 首步 Decode 完整对照与短 Greedy 分叉定位

固定相同的 `96 × 128-token` prefill，对比 5 组首步 Decode 的词表 logits，以及 L0 / L19 / L39 的 hidden state（[`mono_equal_prefill_first_decode.csv`](../results/mono_equal_prefill_first_decode.csv)）：

| 首步 Decode 对照 | 样本行 | 平均 KL | 最大 KL | 平均余弦 | Top-1 一致 | L0 / L19 / L39 相对 L2 |
|---|---:|---:|---:|---:|---:|---:|
| **`SDL288` M96 vs `SDL304` M96** | 192 | **0.000000** | **0.000000** | **1.000000** | **192/192** | **0 / 0 / 0** |
| `SDL304` M42 vs M96 | 84 | 0.000065 | 0.002747 | 0.999848 | **84/84** | 0 / 0 / 0.24% |
| `SDL304` M42 vs M80 | 84 | 0.000448 | 0.012407 | 0.998987 | **84/84** | 0 / 0.93% / 1.47% |
| `SDL304` M80 vs M96 | 160 | 0.000798 | 0.015218 | 0.999352 | **160/160** | 0 / 1.04% / 1.10% |
| Stock M96（fallback 至非融合）vs `SDL304` M96（mono） | 192 | 0.027903 | 0.187604 | 0.994446 | 180/192 | 2.15% / 12.31% / 11.52% |

从上述对照可以看清误差来源：
- Grid 从 288 扩到 304 CTA 在 192 对完整词表 logits 和逐层 hidden state 上**逐位一致**；
- `SDL304` 在 M42 / M80 / M96 之间切换时，首步 top-1 全部 100% 一致，L0 相对 L2 误差为 0，仅在深层因不同 batch 形状的浮点累加顺序出现极小差异（M42 vs M96 `KL = 6.5 × 10⁻⁵`）；
- 末行 `KL = 0.0279` 是**上游 `mono`（W4A8 / MXFP8 融合路径）与默认非融合 BF16 路径**从 L0 起即存在的跨路径数值差（L0 相对 L2 已达 2.15%），并非 M42→M96 改动引入。在 C96 短 greedy 自由生成（12 题 × 96 tokens，[`mono_greedy_c96_questions.csv`](../results/mono_greedy_c96_questions.csv)）中，按输出位置逐一比对的 top-1 相同比例为 `57 / 1,152 = 4.95%`（12 题中有 7 题在第 2 个 token 即出现首次分叉，中位首次分叉位置为第 2 token，范围第 2–22 token），与该跨路径数值差经自回归逐步放大的现象一致。

### 2.3 C96 真实模型任务评测（GPQA Diamond 198 题）

在 C96 并发（用于触发 `M > 80` 与 `M = 96` 路径）、T=0、关闭 thinking 条件下完整对比 `Stock M42` 与 `SDL304`（[`mono_gpqa_c96_summary.csv`](../results/mono_gpqa_c96_summary.csv) · [`mono_gpqa_c96_flips.csv`](../results/mono_gpqa_c96_flips.csv)）：

| 路线 | 正确数 / 题数 | 准确率 | 截断 / 空答 | 总 Decode 步数 | M>80 步数 / 304 CTA 命中 | M96 满批步数 |
|---|---:|---:|---:|---:|---:|---:|
| Stock M42（M>42 fallback 至非融合） | 149 / 198 | 75.25% | 7 / 0 | 8,523 | 778 / 0 | 681 |
| **`SDL304`（M≤96）** | **153 / 198** | **77.27%** | **6 / 0** | 8,535 | **790 / 790** | **664** |

逐题翻转统计：171 题选项完全相同，27 题选项变化，其中 9 题仅 `Stock M42` 答对、13 题仅 `SDL304` 答对（双向翻转合计 22 题）。参照同模型在 T=0 并发 dynamic batching 下的自重跑翻转噪声（参见 [项目 1 质量分析](../../mxfp4-moe-fp8/docs/quality-analysis.md)），未见精度下降。

---

## 3. K2 / FFN 时延口径对照与 Standalone FFN 消融

### 3.1 五套单层口径与三套整步口径对照

本项目中不同实验报告的 M96 “单层耗时”分布在 493 μs 到 805 μs 之间，“整步耗时”分布在 25.73 ms 到 45.53 ms 之间。**这些差异完全来自测量入口范围、路由局部性与插桩方式，而非 kernel 本身变慢**：

| 单层指标（M96 / 304 CTA） | 测量入口 | 含 Attention? | 路由分布 / `ratio` | 与其他口径差异的原因 |
|---|---|:---:|---|---|
| **~493 μs**（单层 K2 均值） | 真实服务 40 层 profile（8K/256，32 步） | 是（完整 K2） | 真实模型路由 | 真实模型专家局部性强，活跃专家数远少于均匀随机合成路由，且无 PMC 多 pass 开销 |
| **765.04 / 773.07 μs**（正式 / 插桩 K2） | 单层合成 Graph（4 rank 最大中位数） | 是（完整 K2） | 均匀随机（`ratio=0`） | 均匀随机路由让 576 picks 几乎打满 384 个专家，冷权重读量远高于真实服务 |
| **805.20 μs**（慢 rank 中位 K2） | 单层合成 + `rocprofv3` 五 pass PMC | 是（完整 K2） | 均匀随机（`ratio=0`） | 多 pass 硬件计数器采集与非 Graph dispatch 较正式 Graph 高约 5% |
| **616.22–633.52 μs**（消融基线） | 单层独立 FFN-only 入口（NUMA 0 / 1） | 否 | 均匀随机（`ratio=0`） | 比完整合成 K2 少 `attention_back`（~101 μs）与对应同步；NUMA 0 约 616 μs、NUMA 1 约 628–634 μs |
| **621.36 μs**（Standalone FFN） | 单层独立 FFN-only（10 窗 × 50 replay） | 否 | 均匀随机（`ratio=0`） | 同上 FFN-only 入口；高于真实服务完整 K2（493 μs）同样因均匀随机路由拉高冷权重读量 |

对应地，C96 整步时延三套口径的工作范围如下：

| 整步指标（M96 / C96） | 实测值 | 覆盖的工作范围 |
|---|---:|---|
| 8K/256 纯 decode step GPU 跨度（[`profile-summary.json`](../results/profile-summary.json)） | **25.73 ms** | 仅 40 层纯 decode GPU kernel 跨度（累计 K1 `4.08 ms` + K2 `19.73 ms` + 外部模块 `1.87 ms`，活跃并集 `25.65 ms`，加 kernel 间空闲间隔 `no_kernel_in_span` `0.08 ms` 合计 `25.73 ms`），不含 host 调度与 prefill |
| `DecodeBenchConnector` C96 平均 TPOT（8K/512，NUMA 0） | **36.45 ms** | 全栈单步 decode（GPU 步 + host 调度/采样/流式返回），零 chunked prefill 干扰 |
| Aggregated Serving 8K/1K C96 平均 TPOT（[`metrics.csv`](../results/metrics.csv)） | **45.53 ms** | 全栈 decode + 同卡并发请求穿插的 chunked prefill 停顿 |

### 3.2 Standalone FFN 消融（`FRESH96 → SDL288 → SDL304`）

在同卡合成输入、关闭 `timeline`、10 窗 × 50 次 Graph replay 下，每窗口取四 rank 最大耗时（[`ffn-records.json`](../results/ffn-records.json)，所有同 M 对照输出 SHA-256 逐位一致）：

| 配置 | M / 实际 Grid | Mean (μs) | Median (μs) | P90 (μs) | 相对前档中位变化 |
|---|---|---:|---:|---:|---:|
| `FRESH96`（双 slot） | 80 / 256 | 573.94 | 573.70 | 577.10 | — |
| `SDL288`（双 slot） | 80 / 256 | 573.66 | 572.41 | 577.58 | −0.22%（M80 等价） |
| `FRESH96`（M>80 单 slot） | 96 / 288 | 695.19 | 694.92 | 697.39 | — |
| `SDL288`（Int16 路由 + 双 slot） | 96 / 288 | 624.98 | 625.19 | 626.48 | **−10.03%** |
| **`SDL304`（同源码，304 CTA）** | 96 / 304 | **621.24** | **621.36** | **623.41** | **−0.61%** |

M96 单层 FFN 中，Int16 紧凑路由腾出第二个 down slot 贡献了绝大部分加速（**−10.03%**）；同源码下仅将 grid 从 288 扩至 304 CTA 在 FFN-only 上再降 **0.61%**（625.19 → 621.36 μs）。端到端 8K/1K C96 服务中，`SDL288`（Job 3873）与 `SDL304`（Job 3877）相对各自同批 `Stock M42` 的吞吐增幅分别为 `+7.10%` 与 `+10.22%`；由于二者分属两次独立配对批次（同批 `Stock M42` 基线分别为 `1,751.80` 与 `1,733.96 tok/s`），该差值不能单独归因于 304 CTA。

---

## 4. K2 硬件剖析与四类内核优化方向消融

为了判断 `SDL304` 在 M96 下是否还有明显的单内核优化空间，在单层合成输入（TP4、`ratio = 0`）上完成了阶段时间戳拆分、编译资源盘点、`rocprofv3` PMC 采集、9,728 CTA 子阶段剖析与四类方向的消融测试。以下探索仅用于硬件归因，**均未合入主线 `SDL304`**。

### 4.1 K2 内部阶段拆分、编译资源与 `rocprofv3` 硬件计数器

#### （1）K2 内部阶段拆分（304 CTA 全局时间戳插桩）

按「正式 → 插桩 → 插桩 → 正式」交错各采 80 次，以四 rank 最大总时长对齐校准（[`mono_k2_stages.csv`](../results/mono_k2_stages.csv) · [`mono_k2_rounds.csv`](../results/mono_k2_rounds.csv)）：

| M / Grid | Attention back (μs) | FFN seam (μs) | MoE inclusive (μs) | Peer poll · Attn / MoE (μs) | 正式 / 插桩 K2 总时长 (μs) | 插桩前后耗时差 |
|---|---:|---:|---:|---:|---:|---:|
| **M64 / 256 CTA** | 73.80 | 47.16 | 418.08 | 9.00 / 41.40 | 614.82 / 608.80 | −0.98% |
| **M96 / 304 CTA** | 100.76 | 67.68 | **492.40** | 18.64 / 26.72 | 765.04 / 773.07 | +1.05% |

各阶段列为 CTA 中位数；`peer poll` 是执行 `TP All-Reduce` 的 CTA 内 lane 0 轮询 mailbox 的等待时长（已包含在所属阶段内）；CTA 并发执行，各列不可相加。插桩前后耗时差在 1% 左右，小于正式轮次约 2% 的自身波动，且全部轮次输出与首轮正式版逐元素一致。M64→M96 时 `attention_back`（+36.5%）与 `ffn_seam`（+43.5%）增速快于 MoE（+17.8%），而 `moe_peer_poll` 随 304 CTA 负载均衡从 41.40 降至 26.72 μs。

#### （2）全部关键 Specialization 的编译资源

核对全部已编译产物（[`mono_compiler_resources.csv`](../results/mono_compiler_resources.csv)）：

| M / Kernel / Grid | VGPR | SGPR | VGPR / SGPR Spill | Scratch (B/lane) | 实测 LDS (B) | 理论 Occupancy |
|---|---:|---:|---:|---:|---:|---:|
| M42 · K1 / 256 CTA | 208 | 104 | 0 / 0 | 0 | 50,176 | 25% |
| M42 · K2 / 256 CTA | 218 | 104 | 0 / 272 | 0 | 64,224 | 25% |
| M64 · K1 / 256 CTA | 256 | 106 | 2 / 2 | 12 | 45,056 | 25% |
| M64 · K2 / 256 CTA | 256 | 104 | 8 / 249 | 36 | 65,376 | 25% |
| M80 · K1 / 256 CTA | 168 | 106 | 0 / 4 | 0 | 49,152 | 25% |
| M80 · K2 / 256 CTA | 212 | 104 | 0 / 302 | 0 | 64,256 | 25% |
| M96 · K1 / 256 CTA | 169 | 104 | 0 / 2 | 0 | 53,248 | 25% |
| **M96 · K2 / 304 CTA** | **213** | **104** | **0** / 335 | **0** | **65,536** | **25%** |

*注：M64 档同时在 K1（2 VGPR spill / 12 B/lane）和 K2（256 CTA 下 8 VGPR spill / 36 B/lane；未默认派发的 304 CTA 编译产物为 11 VGPR spill / 48 B/lane）存在少量 VGPR spill；M80 与 M96 的 K1/K2 均回到 **0 VGPR spill、0 B/lane scratch**，且 M96 K2 实测 LDS 精确等于 65,536 B，与 [机制详解 §2](mechanism-m96-kernel.md#2-64-kib-lds-布局与分阶段复用) 字节模型完全吻合。*

#### （3）`rocprofv3` 硬件利用率（四 rank 合并，[`mono_k2_pmc_summary.csv`](../results/mono_k2_pmc_summary.csv)）

有效带宽基于 TCC EA 读写字节估算（后文简称带宽代理 / 流量代理），包含跨卡 peer 流量（[`mono_k2_pmc_by_rank.csv`](../results/mono_k2_pmc_by_rank.csv) 归档了逐 rank 明细）：

| K2 配置 | 慢 rank 中位延迟 (μs) | FETCH / WRITE (KiB) | 估算有效带宽 (GB/s / 峰值) | VALU / MFMA | MFMA 有效算力 (TFLOPS) |
|---|---:|---:|---:|---:|---:|
| M64 / 256 CTA | 607.86 | 1,219,941 / 35,984 | **2,115.74**（35.26%） | 22.47 | 133.85 |
| M96 / 304 CTA | 805.20 | 1,546,751 / 50,101 | **2,030.78**（33.85%） | 23.66 | 133.14 |

### 4.2 M96 MoE 9,728 CTA 子阶段与 K32 热循环反汇编

针对 `VALU/MFMA = 23.66`、335 次 SGPR spill 与 33.85% 带宽利用率，进一步拆分 492 μs MoE 内部子阶段（[`mono_k2_cta_stages.csv`](../results/mono_k2_cta_stages.csv)）：

| MoE 子阶段（9,728 CTA 样本） | CTA 中位耗时 (μs) | CTA 最大耗时 (μs) | 单次 launch 最慢 CTA 中位数 (μs) | 尾延迟特征 |
|---|---:|---:|---:|---|
| **`Routed UG`** | **241.84** | **256.80** | 249.48 | 占比最大，CTA 间较均衡（+6.2%） |
| **`Routed Down`** | **138.16** | **194.16** | 189.30 | **跨轮路由拖尾达 +40.5%** |
| `Shared UG + Down` | 34.72 | 51.96 | 51.16 | 两轮 304 CTA 覆盖 |
| `Route sort + Down barrier` | 19.48 | 44.92 | 40.20 | 含同步等待 |
| `Down combine`（独立拆分） | 17.40 | 30.76 | 28.84 | — |

对热循环反汇编（[`mono_k2_k32_isa.csv`](../results/mono_k2_k32_isa.csv)）的结果直接排除了 SGPR spill 嫌疑：
- **`Routed UG` 热 K32 循环**：每 K32 块包含 `41.125 VALU / 1.0 VMEM / 2.0 MFMA / 1.375 s_waitcnt / 0.75 LDS`。
- **`Routed Down` 算术区**：VMEM 提前预取，算术区内每 K32 块包含 `18.28–19.56 VALU / 0 VMEM / 1.0 MFMA / 0.56–0.67 s_waitcnt`。
- **全部 335 次 SGPR spill 均在热循环外**（热循环内 `sgpr_spill_saves = 0`、`sgpr_spill_reloads = 0`），说明它们不是主要性能瓶颈。

### 4.3 四类内核优化方向的消融测试

围绕上述热点，设计了四类优化方向并在同 NUMA M96 FFN-only 入口上配对测试（[`mono_k2_ablation.csv`](../results/mono_k2_ablation.csv) · [`mono_k2_a2_quality_gates.csv`](../results/mono_k2_a2_quality_gates.csv)）：
- **A1（4-bit 权重解码与存储布局）**：测试位重排（`a1-pack`）、`v_perm` SWAR 解码（`a1-perm`），以及在加载期预先将 E8M0 scale 乘进权重并以 FP8 存储（`a1-fold`）。
- **A2（逐 token FP8 激活与链式 `mfma_fp8`）**：尝试去掉块级 MXFP8 激活缩放以减少解码开销（全链式 `a2-tokenwise` 与仅 UG 链式 `a2-ug-only`）。
- **B（预取与执行顺序微调）**：测试推迟 down 阶段执行（`b-down-late`）、调整 UG 预取深度/轮数/K-slice/cache 提示等 7 组变体。
- **C（`Routed Down` 静态额外 tile 重分配）**：尝试让空闲 CTA 在 shared 后（`c-down-after-shared`）或首轮 down 后（`c-down-after-first`）静态再领一块 down 任务，试图缓解 +40.5% 拖尾。

主要候选在 M96 FFN 上的实测对比如下（表中总读写流量变化由 CSV 的 `effective_hbm_proxy_GB_per_s × trace_slowest_rank_median_us` 直接复算）：

| 候选方案（同 NUMA M96 FFN 对照） | 延迟：SDL304 → 候选 (μs) | 算子加速 | 正确性与 `rocprofv3` 硬件归因 |
|---|---:|---:|---|
| **`A1` 位重排 + `B` Down-late（最佳组合）** | 616.69 → **594.64** | **+3.71%** | M42/64/80/96 四 rank **逐位一致**（M64/M80 +3.72% / +4.28%）；`VALU/MFMA −7.52%`，总读写流量代理 −0.025%，PMC trace 四卡最慢 rank 中位耗时降 2.40%（664.72 → 648.80 μs） |
| `A1` 位重排（单独，`a1-pack`） | 616.22 → 600.29 | +2.65% | 逐位一致；`VALU/MFMA` 24.73 → 23.56（−4.71%） |
| `B` Down-late（单独，`b-down-late`） | 627.54 → 626.90 | +0.10% | 逐位一致；PMC trace 有效带宽代理 2,150 → 2,332 GB/s |
| `C` 额外 tile 重分配（`after-shared` / `after-first`） | 633.52 → 643.04 / 684.80 | −1.48% / −7.49% | 逐位一致；跨轮随机路由拖尾无法靠静态二次领单消除 |
| `A1` `v_perm` SWAR（`a1-perm`） | 616.22 → 626.10 | −1.58% | 逐位一致；`VALU/MFMA +4.02%`，反而不如原生位重排 |
| `A1` E8M0 预乘权重存 FP8（`a1-fold`） | 616.22 → 729.80 | **−15.56%** | 逐位一致；`VALU/MFMA` 24.73 → **12.51（−49.4%）**，但 4-bit 扩为 FP8 使总读写流量代理激增 **+79.5%**（与[项目 1](../../mxfp4-moe-fp8/README.md)淘汰 `FP8-W8A8` 结论一致） |
| `A2` 链式 MFMA（`tokenwise` / `ug-only`） | 未过质量门禁 | — | 单层相对 L2 4.58%–4.66%，固定 prefill 首步 KL 达 **0.2826 / 0.0345 nat**（超 0.001 nat 门槛），证明保留 MXFP8 块级激活有精度必要 |

*注：其余 B 类变体中，`b-ug-round16` 因触发 39 VGPR spill（160 B/lane scratch）被编译资源门禁直接拒收；`b-down-stagger`、`b-k-slices4`、`b-ug-ahead1`、`b-ug-ahead3`、`b-ug-round4`、`b-weight-cache` 实测分别慢 0.84%–2.93%（完整 18 行记录见 [`mono_k2_ablation.csv`](../results/mono_k2_ablation.csv)）。*

![K2 Internal Stage Breakdown and M96 FFN Kernel Optimization Ablation](../results/fig5_mono_k2_profiling_and_ablation.svg)

**归因结论**：在保持现有 64 KiB LDS 布局与四 rank 逐位一致约束的前提下，局部内核调优在单层 M96 FFN 上最高仅加速 **3.71%**，放到端到端服务中收益更小却会增加代码复杂度；剩余主要损耗是 `Routed Down` 跨轮随机路由造成的 CTA 尾延迟（最慢 CTA 194.16 μs 较中位 138.16 μs 高 **40.5%**），需要改成动态任务队列（work stealing）一类的调度改动才能解决，因此上述局部调优未合入主线，线上方案仍采用 `SDL304`。

---

## 5. 无 GPU 本地核验命令

```bash
cd projects/mono-decode-m96
python3 tools/check-results.py                          # 从逐请求与逐窗口记录重算并断言 8K/1K 与 FFN 全部指标
python3 tools/inspect-resources.py --rows 42,80,96,97   # 核算各行数下的 LDS、shared 任务数与 placement 约束
python3 results/plot_charts.py                          # 重新生成全部 5 张 SVG 图表
```
