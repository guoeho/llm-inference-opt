# MI325X 上 Persistent Decode Megakernel（mono）：扩展 batch size 上限（M≤42 → M≤96）与显存去重

在 AMD MI325X（gfx942，TP4）上运行 `DeepSeek-V4.1-Flash` 时，vLLM 提供了通算融合的 [**Persistent Decode Megakernel**](docs/mechanism-m96-kernel.md#1-上游原版-mono-的执行结构形状切分与两道瓶颈非本人改动)（`mono`，参数 `--monokernel`）来加速单层 Decode。但原版（`Stock M42`）单步 decode 的 batch size 上限卡在 `M ≤ 42`；同时因为 Prefill 与 `M > 42` 的 fallback 路径仍需读取原始权重，显存中只能同时保留两份权重（`Dual Weights`），把可用 KV Cache 空间压得很小。

本项目先将 `mono` 的 batch size 上限扩展至 **M≤96**（最终版 `SDL304`），再在 PD 分离式部署（Disaggregated Serving）的 Decode-only 节点上释放 **93.23 GiB/卡**原始权重（`SDL304 Dedup`）。核心结果如下：

> **专题文档**：[mono 机制与 M≤96 扩展详解](docs/mechanism-m96-kernel.md)（含上游背景与本人改动） · [完整实测与底层剖析](docs/evaluation-and-profiling.md)

- **扩展 batch size 上限至 M≤96（Aggregated Serving，4×MI325X TP4）**：通过重构 LDS 布局与两轮调度得到 `SDL304`；相对 `Stock M42`，8K/512 C48 输出吞吐提升 **17.98%**（中位 TPOT **−19.49%**），8K/1K C96 输出吞吐提升 **10.22%**。
- **去掉双份权重（Disaggregated Serving，Decode-only）**：释放 93.23 GiB/卡原始权重后，可用 KV Cache 增至 **145.31 GiB/卡**（比默认非融合 `No Mono` 多 **18.6%**，是 `Dual Weights` 的 **2.73×**）；Decode-only 测试下输出吞吐相对 `Stock M42` 提升 **18.1% – 34.2%**，544K 长上下文下输出吞吐相对 `No Mono` 提升 **26.8%**（TPOT **−30.0%**）；真实单机 1P1D（320 Ki 压力档）零抢占，Decode throughput 较 `Stock M42` / `No Mono` 分别提升 **17.5% / 23.0%**。
- **精度验证**：`SDL304 Dedup` 释放原始权重前后，最终输出的 `hidden state` 与 `logits` 完全**逐位一致**（`KL = 0`）；在 GPQA Diamond（198 题，触发 `M = 96` 路径）评测中，`SDL304` 正确率为 **77.27%**（153/198），相比 `Stock M42`（75.25%，149/198）未见精度下降。
- **进一步 kernel 优化分析**：对 M96 的 K2 做硬件 profiling 与四类局部优化消融后确认，K2 已无 VGPR spill，剩余主要耗时来自 MoE 随机路由造成的 CTA 负载不均；在不改为动态任务调度的前提下，各类局部 kernel 调优在单层 M96 FFN 上最高仅加速 **3.71%**，放到端到端服务中收益更小却会增加代码复杂度，因此未合入主线，最终方案仍采用 `SDL304`。

![Mono Decode-Only Weight Deduplication and Pure Decode Throughput](results/fig3_mono_dedup_and_decode_only.svg)

*图注：左图展示同镜像 TP4 下的单卡显存、可用 KV Cache 预算及 1P1D 320 Ki 压力结果；其中 `No Mono` 为关闭 `mono` 的默认非融合路径，`Dual Weights` 为保留双份权重的 `SDL304`，`Dedup` 为 Decode-only 释放原权重版。右图展示排除 Prefill 吞吐瓶颈后的 Decode-only 输出吞吐（同 NUMA 0，`Stock M42` 为原版 M≤42 实现）。*

---

## 1. 背景与问题定位：为什么用 Megakernel，又为什么卡在 M≤42

### 1.1 默认非融合路径（`No Mono`）vs Persistent Decode Megakernel（`mono`）

在 `DeepSeek-V4.1-Flash`（40 层 MoE，每层 384 路由专家、top-6 路由）的 TP4 解码阶段，关闭 `mono` 的默认非融合路径（`No Mono`）在每一层都要依次 launch 数十个独立 kernel（RMSNorm、QKV、Attention、O-proj、Router、Shared/Routed MoE 等）并穿插两次独立 RCCL `All-Reduce`。并发不高时，kernel launch 开销、中间激活反复写回 HBM，以及单独执行通信同步，占据了大量耗时。

`mono` 把单个 decoder layer 的 Attention、MoE 计算和两次跨卡 `TP All-Reduce` 融进 **2 个常驻 GPU 的 persistent kernel（K1 / K2）**：原版固定启动 256 个 CTA 常驻在 MI325X 的 304 个 CU 上（本项目在 `M > 80` 时将 K2 扩至 304 个 CTA），通过片上 LDS 传递中间数据，并在 K2 内通过 GPU peer memory 直接完成 `TP All-Reduce`（完整 `K1/K2` 划分与 MoE 并行数据流见 [mechanism-m96-kernel.md §1.1](docs/mechanism-m96-kernel.md#11-k1--k2-划分与-moe-并行数据流)）：

```text
Default Non-Fused TP4 (No Mono):
  [Norm] -> [QKV] -> [Attn] -> [O-proj] -> [RCCL AllReduce] -> [Norm] -> [Router/TopK] -> [Shared+Routed MoE] -> [RCCL AllReduce]
   (dozens of kernel launches/layer, repeated HBM activation round-trips, separate RCCL sync)

Persistent Decode Megakernel (mono, 256 resident CTAs; K2 -> 304 for M>80):
  [K1: Attention front] ---> [K2: Attention back + Peer AllReduce + Shared/Routed MoE + Peer AllReduce]
   (2 persistent launches/layer, on-chip LDS reuse, in-kernel peer AllReduce -> +43.1% output tok/s at C42)
```

在 C42 的 Decode-only 测试中（M=42 不触发 fallback，且后文去重几乎没有计算开销，计算路径等同原版 `mono`），只靠这套融合执行就能让输出吞吐相对同 NUMA 1 的 `No Mono` 提升 **43.1%**（1,307.6 → 1,871.9 tok/s，TPOT 从 31.6 ms 降至 22.0 ms，见 [§4.2](#42-decode-only-吞吐与长上下文扩展decodebenchconnector)）。

### 1.2 原版 `mono` 的两个问题与硬件根因

下文 `M` 指单个 decode step 经过 Graph padding 之后的 batch size，`C` 指请求并发数。原版 `mono`（`Stock M42`）在 MI325X 上难以覆盖高并发、长上下文服务，存在两个相互关联的问题：

1. **batch size 上限卡在 M≤42（超过即 fallback 到默认非融合路径）**：根因在于 **shared expert 的单轮任务数超过了原版 256 CTA 的容量**。TP4 下每卡 shared expert 的 `gate_proj` / `up_proj` 矩阵乘为 **`[M, 5120] × [576, 5120]^T → [M, 576]`**（`576 = 2304 / 4` 为每卡输出通道维 `N`，输入维 `K = 5120`）。`mono` 将输出矩阵按 `M` 维每 **6 个 token** 切一块、`N` 维每 **16 个输出通道**切一个任务（每个任务内部完整遍历 `K = 5120`，共 `576 / 16 = 36` 个任务），原版要求单轮内每个 CTA 最多跑 1 个任务：

   ```text
   shared_units(M) = 36 * ceil(M / 6)
   M42: 36 *  7 = 252 <= 256 CTA           (stock 1-pass ceiling)
   M43: 36 *  8 = 288 >  256 CTA           (overflows 1 pass -> fallback to No Mono)
   M80: 36 * 14 = 504 <= 2 * 256 = 512 CTA (2 passes on 256 CTA)
   M96: 36 * 16 = 576 <= 2 * 304 = 608 CTA (2 passes on 304 CTA)
   ```

   只要并发跨过 42（哪怕到 C48），98.7% 的 decode step 就会 fallback 到默认非融合路径，输出吞吐不升反降。

2. **显存中只能保留双份权重（`Dual Weights`），大幅压缩可用 KV Cache 空间**：MI325X（gfx942）没有原生 FP4 矩阵指令，加载模型时 `mono` 必须把权重重排并转出一份适配 gfx942 FP8 矩阵指令的**专用权重**（具体布局与原因见 [mechanism-m96-kernel.md §1.2](docs/mechanism-m96-kernel.md#12-原版的两道瓶颈为什么卡在-m--42又为什么保留双份权重)）。这份专用权重只给 `mono` 的 Decode 路径使用；而 **Prefill 阶段**，以及 Decode 在 **`M > 42` 时 fallback 到默认非融合路径**，都还要读取**原始权重**。因此两种部署都释放不了原始权重：Aggregated Serving 要处理 Prefill，而 Disaggregated Serving 的 Decode-only 节点在 `Stock M42` 下仍会因 `M > 42` 触发 fallback。结果每卡模型常驻 **165.81 GiB**，可用 KV Cache 从 `No Mono` 的 122.51 GiB 降到 **53.24 GiB**。

```text
Runtime Dispatch & Weight Dependency (TP4):

  Prefill step ---------------------------------------> [No Mono (non-fused)]   <-- Original Weights
                                                                 ^
  Decode step (Stock M42):                                       |
    |-- M >  42 (fallback) --------------------------------------+
    +-- M <= 42 --------------------------------------> [mono K1/K2 (256 CTA)]  <-- Mono Weights

  Decode step (SDL304 Dedup, Disaggregated Decode-only, max_num_seqs <= 96):
    |-- No Prefill on this node
    +-- M <= 96 (100% hit, 0 fallback) ---------------> [mono K1/K2 (256/304)]  <-- Mono Weights only
                                                        (Original Weights unused -> free 93.23 GiB/GPU)
```

因此本项目分两步解决这两个问题：先在第 2–3 节把 `mono` 支持的 batch size 上限扩展至 **M≤96**（`SDL304`），让常见并发下的 Decode 不再触发 fallback；再在第 4 节利用 `M ≤ 96` 下不再触发 fallback 的条件，在 Disaggregated Serving 的 Decode-only 节点上释放原始权重，腾出更多可用 KV Cache 空间。

---

## 2. 核心设计：在 64 KiB LDS 与 304 CU 内扩到 M96

为在 gfx942（512 threads / 8 waves、6 行 tile）下将 `mono` 支持的 batch size 上限无损扩到 `M ≤ 96`，核心改动围绕四个限制条件展开（逐字节布局表、ASCII 内存生命周期图与同步协议见 [docs/mechanism-m96-kernel.md](docs/mechanism-m96-kernel.md)）：

1. **64 KiB LDS 精确布局与无损 BF16 压缩**：残差暂存 `rl`（K2 Seam）与 shared-down 暂存 `sdl`（MoE）在写回前已完成 `bf16_round`，因此在 `M > 48` 时把二者从原版 FP32 改成 BF16 存放；同时在 `M > 64` 时裁去 UG reduction 中无用的 10 列，将 `red` 砍半至 8,192 B（有效 6 列仍保持 FP32 累加，逐位等价）。重构后，M96 的 K2 Seam 与 MoE Stage 均精确占满 **65,536 B**。
2. **紧凑路由表，并借用 `red` 放 3 个 word 的位图**：M65–96 将专家 token 位图扩为 3 个 32-bit word，把仅在 `load_route` 阶段用到的位图与 `expert_slots` 临时放入空闲的 `red` 缓冲（阶段末过 CTA barrier 后归还）；同时删去后续阶段不会读取的 `pick→slot` 表，将四个小范围索引表压为每 word 两个 Int16（最大索引 ≤ 576，远低于 32,767），把 `tab` 压到 **9,808 B**，为 M96 腾出第二个 down task slot 所需的全部 LDS。
3. **抑制 VGPR spill 与两轮 304 CTA 调度**：shared 阶段用两次显式调用替代动态循环，seam 阶段在 `M > 64` 时通过 `slice_rounds_fresh` / `fresh(tid)` 限制 LLVM 地址 CSE 生命周期，使 M96 K2 稳定在 **213 VGPR、0 VGPR spill**。
4. **K1 / K2 Grid 隔离与同步缓冲扩展**：如果盲目扩大 persistent kernel 的 grid，负责消费的 CTA 可能先占满全部 CU，导致负责生产的 CTA 无法启动而引发死锁；且 K1 的任务分工绑定 256 CTA。改动严格固定 `K1 = 256 CTA`，仅在 `M > 80` 时将 K2/FFN 扩至 `304 CTA`（启动前强制校验 GPU ≥ 304 CU），并同步扩展 host runner、graph scratch 与跨 rank 奇偶交替 epoch 缓冲。

方案从原版演进至 `SDL304` 的四个版本对照如下（单层合成 M96 FFN 消融与端到端配对明细见 [evaluation-and-profiling.md §1.1 & §3.2](docs/evaluation-and-profiling.md#32-standalone-ffn-消融fresh96--sdl288--sdl304)）：

| 版本 | 核心改动 | K1 / 高 M K2 Grid | 单层合成 M96 FFN 中位耗时 |
|---|---|---|---:|
| `Stock M42`（原版） | 准入 `M ≤ 42`，超过即 fallback 到 `No Mono` | 256 / 256 | —（不原生支持 M96） |
| `FRESH96` | 3-word 位图、裁剪 `red`、两轮显式 shared、`fresh(tid)` 防 spill；`M > 80` 退化为单 down slot | 256 / 288 | 694.9 μs |
| `SDL288` | 引入 `M > 80` Int16 紧凑路由 + 借 `red` 放 `expert_slots`，恢复双 down slot | 256 / 288 | **625.2 μs**（较 `FRESH96` **−10.03%**） |
| **`SDL304`（最终版）** | 内核源码与 `SDL288` 完全一致，仅在 caller 中对 `M > 80` 派发 304 CTA | 256 / **304** | **621.4 μs**（FFN-only 同源码 **−0.61%**） |

![M96 LDS Exact Ceiling and Standalone FFN Ablation](results/fig1_mono_m96_lds_and_ffn.svg)

**为什么上限停在 M96（区分硬件限制与实现约束）**：在当前 `512 threads / 6 行 tile / 两轮调度` 下，推到 M97 时 K2 Seam（65,920 B）与 MoE（66,048 B）双双超出 gfx942 **64 KiB LDS 硬件限制**，shared 任务数（612）也超出 MI325X **304 CU 两轮 608 的物理容量**；同时触及 K1 固定 256 CTA 的**软件 placement 约束**（`160 + 2M ≤ 352`）。继续提高 `M` 上限需要改 tile 行数或改用三轮调度；此外中间档 M64 在 K1/K2 存在轻量 VGPR spill（2 / 8 次），M80 与 M96 均归零（后续方向见 [ROADMAP.md](../../ROADMAP.md#mono)）。

---

## 3. Aggregated Serving 实测：避免 M>42 fallback，但受限于双份权重

> **实验环境**：4× / 8×MI325X（gfx942，每卡 304 CU），TP4，vLLM `0.32.1rc1.dev117+gdf3bd094a` ROCm nightly，全部对照同镜像、同卡组、同 NUMA 配对；公共测量口径见 [docs/methodology.md](../../docs/methodology.md)。

首先在同一组四卡上做 **8K/512 并发阈值扫描（C42–C96）**，交叉对比 `Stock M42` 与 `SDL304`（输入 8,192 / 输出 512，C42/C48/C80 各 3 轮正式、**C96 为 2 轮正式**，零失败；完整明细见 [mono_threshold_summary.csv](results/mono_threshold_summary.csv)）：

| 并发 | `SDL304` 实际 M（均值 / 最大） | Mono 命中率（`Stock M42` → `SDL304`） | `SDL304` 304 CTA 步数 | 中位 TPOT（ms） | 输出吞吐（tok/s） |
|---:|---:|---:|---:|---:|---:|
| **C42** | 41.75 / 42 | 100.0% → **100.0%** | 0 | 31.65 → 31.61 (**−0.12%**) | 1,096.65 → 1,102.65 (**+0.55%**) |
| **C48** | 47.67 / 48 | 1.31% → **100.0%** | 0 | 45.73 → **36.82 (−19.49%)** | 951.82 → **1,122.98 (+17.98%)** |
| **C80** | 83.02 / 84 | 1.27% → **100.0%** | **6,646** | 71.73 → **62.66 (−12.64%)** | 1,045.64 → **1,172.54 (+12.14%)** |
| **C96** | 94.72 / 96 | 1.36% → **100.0%** | **4,692** | 79.11 → **72.05 (−8.93%)** | 1,145.60 → **1,243.07 (+8.51%)** |

跨过 M42 到 C48 时，`Stock M42` 有 98.7% 的 decode step 会 fallback 到默认非融合路径，输出吞吐从 1,096.65 跌至 951.82 tok/s；`SDL304` 在 C42 保持无性能下降，在 C48 取得最大单档收益（**+17.98%**），C80 / C96 全部命中 304 CTA 并维持 **+12.14% / +8.51%** 领先（C96 均值 TPOT 由 73.85 降至 67.01 ms，−9.26%）。

进一步在长输出高并发 **8K/1K、C96**（1 轮预热 192 请求 + 3 轮正式 1,152 请求零失败；演进配对与逐轮明细见 [evaluation-and-profiling.md §1.1](docs/evaluation-and-profiling.md#11-aggregated-serving-演进配对与逐轮数据4mi325xtp4)）下配对验证：

| 指标（8K/1K，C96） | `Stock M42` | `SDL304` | 变化 |
|---|---:|---:|---:|
| 输出吞吐（tok/s） | 1,733.96 | **1,911.15** | **+10.22%** |
| Mean TPOT（ms） | 50.69 | **45.53** | **−10.18%** |
| P90 / P99 TPOT（ms，合并统计） | 55.58 / 55.93 | **49.56 / 50.06** | **−10.82% / −10.49%** |
| Mean TTFT（ms） | 4,752.56 | 4,776.67 | +0.51% |

![Aggregated 8K/512 Threshold Sweep and 8K/1K C96 Results](results/fig2_mono_aggregated_serving.svg)

**Aggregated Serving 的显存瓶颈**：虽然 `SDL304` 避免了 `M > 42` 后的 fallback，但 Aggregated 实例既要处理 Prefill，又要保留 fallback 路径，无法释放原权重，只能让两份权重同时常驻显存（165.81 GiB/卡），单卡可用 KV Cache 仅剩 **53.24 GiB**——在高并发长上下文下很快触及 KV 容量上限。下文第 4 节切换到 Disaggregated Serving 的 Decode-only 场景，不含 Prefill 干扰，绝对吞吐不与本节直接横比。

---

## 4. Disaggregated Serving（Decode-only）：显存去重、Decode-only 吞吐与 1P1D

在 **Disaggregated Serving 的 Decode-only 节点**上，Prefill 由独立节点完成；Decode 节点采用 `SDL304` 并将 `max_num_seqs` 限制在 96 以内后，所有 decode step 都会命中 `mono`，不再触发 fallback。因此在启动探测完成后、KV Cache 分配前，在确认全 40 层待释放原存储与 Mono 副本无共享底层存储后即可释放原权重，并在 fallback 入口加上断言防止误走 fallback 路径（实现见 [mechanism-m96-kernel.md §6](docs/mechanism-m96-kernel.md#6-decode-only-原权重释放与-fallback-断言)）。

### 4.1 显存去重与可用 KV Cache 预算（4×MI325X，TP4，TP0 实测）

| 组别（同 vLLM 0.32 nightly 镜像） | 加载后模型占用 (GiB) | Weights + Non-Torch (GiB) | 可用 KV 预算 (GiB) | 引擎 KV 容量 (tokens) |
|---|---:|---:|---:|---:|
| **`No Mono`**（默认非融合 TP4） | 96.30 | 102.75 | 122.51 | 50.01M |
| **`SDL304 (Dual Weights)`**（保留双份权重） | 165.81 | 172.07 | 53.24 | 21.73M |
| **`SDL304 Dedup`**（释放原权重） | **72.08** | **80.00** | **145.31**（**+18.6%** vs `No Mono` / **2.73×** vs `Dual Weights`） | **59.31M** |

去重共释放每卡 640 个原始存储项，合计 **93.23 GiB**（精确字节数 `100,109,107,200 B`；按两位小数四舍五入的分项为路由权重 `84.38` + 路由 scale `5.27` + Dense BF16 `3.53` + Dense scale `0.06 GiB`，释放耗时 ~1.03 s）。上表中“加载后模型占用”仅计权重张量，“Weights + Non-Torch”还计入 ROCm/NCCL 等非 Torch 常驻显存。因为不再保留 `No Mono` 中反量化成 BF16 的 Dense 权重以及补齐到 640 列的专家权重，去重后的可用 KV Cache 反而比 `No Mono` 多出 **22.80 GiB/卡（+18.6%）**。固定 prefill 后，M42 / M80 / M96 全部四个 TP rank 在释放原权重前后的最终输出 `hidden state` 与 `logits` 全部**逐位一致**（`max_abs_diff = 0`、`KL = 0`）（[mono_dedup_bitwise_gate.csv](results/mono_dedup_bitwise_gate.csv)）。

*注：下文 `DecodeBenchConnector` 与 1P1D 使用完全相同的 GiB 预算（122.51 / 53.22 / 145.31 GiB），因启用 `fp8_ds_mla` 与 PD 连接器 block 配置，总 token 容量为 `58.96M / 25.61M / 69.94M`。*

### 4.2 Decode-only 吞吐与长上下文扩展（`DecodeBenchConnector`）

单机 1P1D 中单个 Prefill 实例会成为吞吐瓶颈。为排除这项干扰，在 8×MI325X 上分两批做同 NUMA 交叉配对：第一批做 **8K/512 四档并发扫描**（48 轮、12,768 请求零失败；[comparisons](results/mono_decodebench_comparisons.csv)），第二批做 **C96 长上下文扩展（32K–544K，输出 512）**（50 轮、9,600 请求零失败，其中 32K–256K 各 3 轮、**544K 为 1 轮**；[longctx_comparisons](results/mono_decodebench_longctx_comparisons.csv)）：

| 8K/512 并发 | NUMA 0 · `Stock M42` → `Dedup` 吞吐 (tok/s) | 平均 TPOT (ms) | NUMA 1 · `No Mono` → `Dedup` 吞吐 (tok/s) | 平均 TPOT (ms) |
|---:|---:|---:|---:|---:|
| **C42** | 1,891.04 → 1,895.87 (**+0.26%**) | 21.76 → 21.68 (−0.36%) | 1,307.64 → 1,871.87 (**+43.15%**) | 31.59 → 21.97 (**−30.46%**) |
| **C48** | 1,505.84 → **2,021.13 (+34.22%)** | 31.34 → **23.22 (−25.93%)** | 1,428.71 → **1,992.72 (+39.48%)** | 33.00 → **23.54 (−28.66%)** |
| **C80** | 1,906.21 → **2,374.65 (+24.57%)** | 41.08 → **32.86 (−20.02%)** | 1,811.70 → **2,342.85 (+29.32%)** | 43.25 → **33.29 (−23.02%)** |
| **C96** | 2,170.47 → **2,563.16 (+18.09%)** | 43.19 → **36.45 (−15.62%)** | 2,062.11 → **2,529.59 (+22.67%)** | 45.50 → **36.96 (−18.77%)** |

下表固定 `C96`、输出 512（全程零等待、零抢占、零 SWA prefill）：左侧两列在 NUMA 0 上单独隔离去重本身的影响（`Dual Weights` vs `Dedup`），右侧两列在 NUMA 1 上对比长上下文相对 `No Mono` 的吞吐收益：

| C96 输入长度 | NUMA 0 · `Dual` → `Dedup` 吞吐变化 | KV 峰值（`Dual` → `Dedup`） | NUMA 1 · `No Mono` → `Dedup` 吞吐 (tok/s) | 引擎平均 TPOT (ms) |
|---:|---:|---:|---:|---:|
| **32K** | 2,502.80 → 2,502.79 (**−0.00%**) | 10.92% → 4.00% | 2,039.23 → **2,459.36 (+20.60%)** | 44.23 → **35.91 (−18.81%)** |
| **64K** | 2,353.22 → 2,353.61 (**+0.02%**) | 20.98% → 7.68% | 1,904.50 → **2,319.44 (+21.79%)** | 46.31 → **37.18 (−19.73%)** |
| **128K** | 2,078.19 → 2,078.04 (**−0.01%**) | 41.09% → 15.05% | 1,662.99 → **2,057.31 (+23.71%)** | 49.71 → **39.01 (−21.53%)** |
| **256K** | 1,703.74 → 1,703.58 (**−0.01%**) | **81.32% → 29.79%** | 1,340.87 → **1,687.21 (+25.83%)** | 56.08 → **41.75 (−25.55%)** |
| **544K**（1 轮） | 超出双份 25.61M KV 上限 | — → **62.94%** | 969.95 → **1,229.80 (+26.79%)** | 68.39 → **47.90 (−29.95%)** |

去重本身几乎没有计算开销（同内核吞吐差仅 −0.01% 至 +0.02%），同时将 256K 档的 KV 峰值占用从 **81.32% 降到 29.79%**，并能跑下 `Dual Weights` 放不下的 544K 档；从 32K 到 544K，`SDL304 Dedup` 相对 `No Mono` 的输出吞吐提升从 **20.60% 增至 26.79%**，TPOT 降幅达 **29.95%**（NUMA 1 的绝对吞吐比 NUMA 0 固定低 0.96%–1.74%，因此上表所有相对增幅均在同一个 NUMA 内计算）。

![C96 Pure Decode Context Scaling and Weight-Dedup Isolation](results/fig4_mono_longctx_and_dedup.svg)

### 4.3 真实单机 1P1D PD 分离对照（320 Ki 压力档与 8K/512）

前 4 卡固定为 `No Mono` Prefill 实例，后 4 卡依次切换三组 Decode 实例，经 Mooncake TCP 实传 `fp8_ds_mla` KV，全部轮次远端 KV 命中率 **100%**、零传输错误（[320 Ki 汇总](results/mono_pd_320k_pressure_summary.csv) · [8K/512 汇总](results/mono_pd_8k512_summary.csv)）：

| 320 Ki / 8 Ki · C96（96/96 零失败） | 可用 KV / 峰值 | 因 KV 不足排队 / 抢占 | Mono 命中率 | Decode throughput (tok/s) | Decode 平均 TPOT (ms) | 客户端 P99 TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`No Mono`**（默认非融合 TP4） | 122.51 GiB / 44.83% | 0 / 0 | 0% | 1,515.28 | 49.68 | 50.96 |
| **`Stock M42`**（`Dual Weights`） | 53.22 GiB / **99.9957%** | **3 / 1** | 48.7% | 1,585.55 | 43.77 | 46.66 |
| **`SDL304 Dedup`**（M≤96） | **145.31 GiB / 37.53%** | **0 / 0** | **100%**（M>80 占 16.2%） | **1,863.58**（+22.99% / +17.54%） | **31.15**（−37.3% / −28.8%） | **33.99**（−33.3% / −27.2%） |

*注：`SDL304 Dedup` 行括号内的两个百分比依次为相对 `No Mono` / `Stock M42` 的变化幅度。*

320 Ki 档下，`Stock M42` 因 KV 用满触发 1 次抢占且 Mono 命中率跌至 48.7%；`SDL304 Dedup` 凭借 M≤96 的支持取得 **17.54%** Decode throughput 提升，并靠去重在 145.31 GiB KV 下保持零抢占（受单个 Prefill 实例吞吐限制，M>80 步占 16.2%，含 1,286 步 M96 304 CTA）。在普通 **8K/512 档**（C32–C96，24 轮 6,144 请求）下，受单个 Prefill 实例吞吐限制，去重组最大实际 `M = 48`，C32 无性能下降，C80 / C96 的 Decode 平均 TPOT 分别降 **18.3% / 17.7%**（C96 从 25.08 降至 20.64 ms），客户端实测 P99 TPOT 从 39.22 降至 **21.91 ms（−44.1%）**（完整四档表见 [evaluation-and-profiling.md §1.4](docs/evaluation-and-profiling.md#14-真实单机-1p1d8k512-全四档与-320-ki-等待队列拆解)）。

---

## 5. 正确性验证与 K2 进一步优化分析

### 5.1 合成门禁、首步 Decode KL 归因与 GPQA Diamond

- **四 rank 合成功能门禁**：先将输入切分为 `M ≤ 42` 的小块，用原版路径算出参考输出并拼接为真值；覆盖随机与极端 `hot6` 路由（压测第 3 个 32-bit 位图 word）及 100 次交替 Graph replay，480 个输出张量字节比对与 952 份路由 payload 重建全部通过（[gate-audit-3876.json](results/gate-audit-3876.json)）。
- **固定 96×128-token prefill 首步 Decode 对照**（[mono_equal_prefill_first_decode.csv](results/mono_equal_prefill_first_decode.csv)）：

| 首步 Decode 对照 | 样本行 | 平均 KL | 平均余弦 | Top-1 一致 | L0 / L19 / L39 相对 L2 |
|---|---:|---:|---:|---:|---:|
| **`SDL288` M96 vs `SDL304` M96** | 192 | **0.000000** | **1.000000** | **192/192** | **0 / 0 / 0** |
| `SDL304` M42 vs M96 | 84 | 0.000065 | 0.999848 | **84/84** | 0 / 0 / 0.24% |
| `SDL304` M80 vs M96 | 160 | 0.000798 | 0.999352 | **160/160** | 0 / 1.04% / 1.10% |
| `Stock M96`（fallback 至非融合）vs `SDL304` M96（mono） | 192 | 0.027903 | 0.994446 | 180/192 | 2.15% / 12.31% / 11.52% |

288 扩到 304 CTA 完全**逐位一致**，跨 M42/80/96 首步 top-1 100% 一致；末行 `KL = 0.0279` 源于上游 `mono`（W4A8 / MXFP8 融合路径）与默认非融合 BF16 路径从 L0 起即存在的跨路径数值差，而非 M42→M96 改动引入。
- **任务精度对照（GPQA Diamond 198 题，T=0，thinking off，以 C96 并发触发 `M = 96` 路径）**（[summary](results/mono_gpqa_c96_summary.csv) · [flips](results/mono_gpqa_c96_flips.csv)）：`Stock M42` 正确率为 **75.25%**（149/198，7 题截断）；`SDL304`（790 步 M>80 全部命中 304 CTA、含 664 步 M96）正确率为 **77.27%**（153/198，6 题截断），双向翻转 9 vs 13 题（27 题选项变化），处于 T=0 并发重跑波动范围内，未见精度下降。

### 5.2 探索性分析：K2 硬件剖析与局部优化消融（未合入主线）

针对 M96 K2（304 CTA），完成了全网与单层不同口径下的耗时对齐（8K/256 纯 decode GPU 步长 **25.73 ms** / 单层 K2 均值 **~493 μs**；纯 Decode 引擎 TPOT **36.45 ms**；Aggregated Serving **45.53 ms**）、阶段时间戳拆分、`rocprofv3` PMC、9,728 CTA 子阶段反汇编及四类内核优化方向消融（完整数据与 `fig5` 见 [evaluation-and-profiling.md §3–§4](docs/evaluation-and-profiling.md#3-k2--ffn-时延口径对照与-standalone-ffn-消融)）：

- **热点定位**：M96 K2 实测 LDS 正好 **65,536 B**，没有 VGPR spill，lane scratch 为 **0 B**；按 TCC EA 读写字节估算，有效带宽为 **2,030.78 GB/s（33.85% 峰值，含跨卡 peer 流量）**、`VALU/MFMA = 23.66`；反汇编确认**全部 335 次 SGPR spill 均在热 K32 循环外**。主要耗时落在 `Routed UG`（CTA 中位/最慢 241.84 / 256.80 μs）与 `Routed Down` 跨轮随机路由拖尾（最慢 CTA 194.16 μs 较中位 138.16 μs 高 **40.5%**），静态额外 tile 重分配无法消除随机拖尾（−1.48% / −7.49%）。
- **访存与精度反例**：加载期把 E8M0 scale 预先乘进权重并以 FP8 存储，虽然把 `VALU/MFMA` 降到 12.51（−49.4%），但估算总读写流量增加了 **79.5%**，在访存受限的 decode 阶段反而慢了 **15.56%**（与[项目 1](../mxfp4-moe-fp8/README.md)淘汰 `FP8-W8A8` 一致）；去掉块级 MXFP8 激活改用逐 token 链式 `mfma_fp8` 后，固定 prefill 首步 KL 达 **0.2826 / 0.0345 nat**（超 0.001 nat 门槛）被质量门禁拒收。
- **主线取舍**：保持现有 LDS 与逐位一致约束下，最佳局部组合（4-bit 权重位重排 + 推迟 down 阶段执行）在单层 M96 FFN 上仅加速 **3.71%**（616.69 → 594.64 μs），放到端到端服务中收益更小却会增加 kernel 实现复杂度，因此未合入主线，最终方案仍采用 `SDL304`。

---

## 6. 部署条件、源码归属与复现

### 6.1 部署前提与约束

- **Aggregated Serving**：因需处理 Prefill 与 fallback，必须保留双份权重（可用 KV Cache 53.24 GiB）。
- **Disaggregated Serving（Decode-only 去重）**：释放 93.23 GiB/卡仅适用于不处理 Prefill 的 Decode-only 节点，要求启用 `use_v2_model_runner`、`max_num_seqs ≤ 96`、`FULL_DECODE_ONLY` 且关闭投机解码；启动加载期仍需短暂峰值 **165.81 GiB/卡**，释放后不支持在线 `reload_weights`（需重启）。

### 6.2 上游能力与本人工作范围

- **上游已有**（基线 vLLM `0.32.1rc1.dev117+gdf3bd094a`）：原版 `mono` 基础架构、W4A8 软件 FP4→FP8 MFMA 路径、gfx942 BF16 `contrib` 打包与 `M ≤ 42` 实现。
- **本人工作**：
  - 定位 M42→M96 的四项限制，重构 64 KiB LDS 布局并将 `rl` / `sdl` 改存 BF16；
  - 设计 Int16 紧凑路由表、借用 `red` 放 3-word 位图与 `expert_slots`，并用 `fresh(tid)` 消除高 M VGPR spill；
  - 实现 K1（256 CTA）/ K2（304 CTA）grid 隔离与同步缓冲扩展；
  - 实现 Decode-only 无共享存储校验的原权重释放与 fallback 断言，并完成跨卡验证与 PD 分离压测剖析。

| 模块 | 文档 / 核心文件 | 核心内容 |
|---|---|---|
| **机制与 M≤96 扩展详解** | [docs/mechanism-m96-kernel.md](docs/mechanism-m96-kernel.md) | `§1` 上游 `mono` 结构、MoE 并行数据流与两道瓶颈；`§2–§6` 64 KiB LDS 重构、Int16 紧凑路由、`fresh(tid)` 防 spill、K1/K2 grid 隔离与 Decode-only 去重 |
| **实测与剖析** | [docs/evaluation-and-profiling.md](docs/evaluation-and-profiling.md) | 8K/1K 演进与逐轮明细、1P1D 全四档、合成/KL/GPQA 精度详情、五套时延口径、编译资源、`rocprofv3` PMC 与四类消融（含 `fig5`） |
| **M≤96 内核源码（9 文件）** | [`patches/mono-m42-to-m96.patch`](patches/mono-m42-to-m96.patch) · [`src/amd/`](src/amd/) | 准入/runner（`mono_decode.py`、`layer.py`、`runner.py`）、计划/attention（`plan.py`、`back.py`、`device.py`）、Seam/MoE（`seam.py`、`moe.py`、`moe_shape.py`） |
| **Decode-only 去重源码** | [`src/dedup/mono_release.py`](src/dedup/mono_release.py) · [`install_release.py`](src/dedup/install_release.py) | 启动探测后无共享存储校验与 640 项原存储释放（93.23 GiB/卡），并在 fallback 入口加断言 |

### 6.3 无 GPU 复算与绘图

```bash
cd projects/mono-decode-m96
python3 tools/check-results.py
python3 tools/inspect-resources.py --rows 42,80,96,97
python3 results/plot_charts.py
```
