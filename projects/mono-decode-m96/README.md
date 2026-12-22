# 在 MI325X 上把 mono decode 的单步上限从 42 行扩到 96 行

在 4 张 MI325X 上用张量并行（TP4）运行 DeepSeek-V4.1-Flash，vLLM 原版 `mono`（Stock M42）每步最多处理 42 行，超过就 fallback 到常规路径。我调整了 workgroup 的任务分配和片上共享存储（LDS）布局，把单步上限扩到 96 行（SDL304）。对只做 decode 的实例，我还在启动时检查并释放常规路径独占的权重和 scale（SDL304 Dedup），每卡释放 **93.23 GiB**。

- **Aggregated Serving** 同时处理 prefill 和 decode。输入 8K、输出 512、并发 48 时，SDL304 的输出吞吐比原版高 **17.98%**，每个输出 token 的中位耗时（TPOT）降低 **19.49%**。8K/1K、并发 96 时输出吞吐提高 **10.22%**。
- **只测 decode** 时，固定 8K/512，在 NUMA 0 上同组配对。并发 48、80、96 三档中，Dedup 的输出吞吐比原版高 **18.1%–34.2%**。每卡可用 KV Cache 达 **145.31 GiB**，是保留两套权重时的 **2.73 倍**。
- **单机 1P1D** 用两个 TP4 实例分别做 prefill 和 decode。320 Ki/8 Ki、并发 96 时，Dedup 零抢占，decode 吞吐比原版高 **17.5%**，比关闭 `mono` 高 **23.0%**。
- **固定 prefill 和行数**时，释放权重前后的最终 hidden state 和 logits 逐位一致。M96 下比较原版 fallback 和 SDL304，首步 top-1 有 180/192 行一致。GPQA Diamond 共 198 题，原版答对 149 题（75.25%），SDL304 答对 153 题（77.27%）。

上游 `mono` 把每层 decode 的主要计算和两次跨卡求和放进两个常驻 kernel。图中 C 是请求并发数，M 是 Graph padding 后交给 kernel 的行数。SDL304 中的 304 指 `M > 80` 时第二个 kernel 在每张卡上启动的 workgroup 数（图中写作 CTA）。Dual Weights 表示 SDL304 保留两套权重，No Mono（A）表示关闭 `mono`。

左图取 TP rank 0 的模型与非 Torch 显存、KV 预算和 1P1D 的 decode 端（D）指标。右图用 DecodeBenchConnector 模拟 KV 已就绪，排除 prefill。柱顶与原版在 NUMA 0 配对，柱底的 `vs A` 与 No Mono 在 NUMA 1 配对。304 组的使用比例只统计 `M > 80` 的 step。

![权重占用、KV 容量、单机 1P1D 压力测试与只测 decode 时的输出吞吐](results/fig3_mono_dedup_and_decode_only.svg)

[M96 扩容](docs/mechanism-m96-kernel.md)解释 42 行上限和 96 行的资源预算。[MoE 路由表](docs/mechanism-moe-routing.md)用 7 个 token 演示建表和查表。[实测分析](docs/evaluation-and-profiling.md)分别验证调度、释放权重和单层调优的效果。

---

## 1. 并发从 42 增到 48，为什么输出吞吐反而下降

在同一组四卡上，输入 8192、输出 512 个 token，原版从 C42 增加到 C48 时，输出吞吐由 1,096.65 降到 951.82 tok/s。查看[每步执行记录的汇总](results/mono_threshold_summary.csv)，C42 的 6,999 步全部运行 `mono`。C48 的 6,946 步中只有 91 步运行 `mono`，其余 **98.7%** 都 fallback 到常规路径。

### 1.1 上游已经融合了哪些计算

一次 decode step 中，调度器把一批请求交给模型。普通 decode 不做投机解码，每个参与本步的请求贡献一个 token，占一行。用 Graph replay 时，框架还会把行数补到已捕获的形状。比如这次[并发扫描](results/mono_threshold_summary.csv)中，C80 最多有 80 个真实 token，M 却能达到 84。**原版的 42 行限制检查的是 M**，服务仍然可以同时接收更多请求。

每一步都要经过 40 层。常规路径分多个 kernel 完成每层的 Attention 和 MoE，O-proj 和专家的 down 投影各要做一次 All-Reduce，把四张卡的 partial sum 逐元素相加。小 batch 下，单个 kernel 能分给 GPU 的工作有限，算子之间还要传递中间结果、等待通信。

上游 vLLM 的 `--monokernel` 选项启用 [persistent decode megakernel（mono）](docs/mechanism-m96-kernel.md#11-一层里的工作怎样分给两个-kernel)。K1 准备 Query 和 KV，K2 完成注意力、前馈网络（FFN）和两次 All-Reduce。每次 launch 内，同一批 workgroup 接连执行多个任务，各卡直接把 partial sum 写入对端显存。需要筛选历史 KV 的层还会在两次 launch 之间运行外部模块。

[只测 decode 的 8K/512 对照](#42-只测-decode-的吞吐与长上下文)中，C42 时原版和扩展版都能运行 `mono`。在 NUMA 1 上，Dedup 的输出吞吐比关闭 `mono` 高 43.15%。在 NUMA 0 上，Dedup 比原版只高 0.26%。要看扩展行数上限的作用，得看原版开始 fallback 之后的表现。

### 1.2 第 43 行需要多出 36 个任务

每个 token 都经过 1 个 shared expert，还会从 384 个 routed expert 中选出 6 个。TP4 把各专家的中间维从 2304 切到每卡 576。shared expert 的 gate/up 在每张卡上各计算 `[M, 5120] × [576, 5120]ᵀ → [M, 576]`。

上游把 gate 和 up 中对应的 6 行、16 列交给同一个 workgroup，算作一个 shared 任务。每 6 行分出 `576 / 16 = 36` 个任务。最后一组即使只有一行，也要覆盖全部 576 列。原版一次启动 256 组，每组最多做一个 shared 任务。

```text
M42      7 x 36 = 252 tasks     256 available       4 unused
M43      8 x 36 = 288 tasks     256 available      32 short
```

这就解释了 C48 的结果。M43 到 M48 都需要 288 个任务，原版只能在 M 降到 42 及以下时重新使用 `mono`。返回常规路径后，请求仍然正常生成，变化的是每一步执行的 kernel。

### 1.3 fallback 为什么还会占用显存

MI325X 没有原生 FP4 矩阵指令。上游 `mono` 在加载时为 Attention 和 shared expert 准备 FP8 权重，为 routed expert 去掉 padding 并重排 MXFP4 权重。常规路径仍使用原来的权重。只要实例还会跑 prefill，或者 decode 需要 fallback，两套权重就都得保留。

```text
prefill ------------------+
                          +--> conventional path --> original weights
decode outside mono ------+
decode admitted by mono -----> K1 + K2 ------------> mono weights
```

扩到 M96 可以先解决并发增加时的 fallback。要进一步释放原始权重，还得让 prefill 在别的实例上运行。下面分别验证这两项改动。

---

## 2. 在 64 KiB LDS 内处理 96 行

MI325X（gfx942）有 304 个 CU，每个 CU 有 64 KiB 片上共享存储（LDS）。一个 workgroup 有 512 个线程，即 8 个 wavefront。K2 每组占用超过一半的 LDS，组间还会自旋等待数据，所以要让所有组都能同时驻留。直接把 M96 所需的 576 个任务各分给一组，超出了这张卡的驻留容量。

### 2.1 将 shared 任务分两轮计算

让同一个 workgroup 做完第一个任务，再检查有没有第二个。M48 只需 32 组各多做一个任务，M80 的 504 个任务也能用 256 组算完。M96 需要 576 个任务，两轮至少要 `576 / 2 = 288` 组。

最终版保留 K1 的 256 组，K2 和单独运行 FFN 的入口按 M 选组数。**从 M81 起改用 304 组**。这时 shared 仍然只有 504 个任务，先超过限制的是 FFN 之前的残差更新和归一化等计算。它们需要 [322 个任务，超过了 256 组时当前实现允许的 320 个](docs/mechanism-m96-kernel.md#21-先确定哪些任务可以绕回第-0-组)。增加的组还能分担后面的 down 投影。

两次调用在代码中分开写，等第一轮用完权重再加载第二轮的权重。超过 64 行时，每批预取都重新计算读残差的地址，减少长期占用的向量寄存器（VGPR）。M96 的 K2 编译后使用 213 个 VGPR，VGPR spill 为 0。M64 仍有少量 spill，K1 为 2 次，K2 为 8 次。M80 和 M96 的两个 kernel 均为 0。

### 2.2 给 down 留出第二个任务槽

down 将每卡 576 维的中间结果投影回 5120 维。每 16 列一个任务，一共 320 个任务。用 288 组时，有 32 组要各做两个任务。增加到 304 组，仍有 16 组要做两个。

如果 LDS 里只够存一个任务的结果，这些组就得先算完一份，再遍历一次活跃专家。留出两个位置（下称任务槽），就能在读入一份中间激活后，接连计算两组不同的输出列。每组的 LDS 都按最多两个任务分配。

K2 的各阶段分时复用同一块 LDS。FFN 前的残差更新和归一化（FFN seam）、MoE 都要各自放进 64 KiB。随着 M 增大，有三处需要换布局。

- **从 49 行起**，用 BF16 暂存新残差和 shared down 结果。上游写入前已舍入到 BF16，换容器不改变数值。建路由表用的位图也从这时起[和 gate/up 的 reduction 共用一块空间](docs/mechanism-m96-kernel.md#41-建表和-reduction-如何共用一块-lds)。
- **从 65 行起**，每个专家的 token 位图扩到 3 个 32-bit word。gate/up 的 reduction 只保存 16 列中有效的 6 列，仍用 FP32 累加。与其他阶段共用的缓冲区由 16,384 B 减到 8,192 B。
- **从 81 行起**，把 4 张索引表改存 Int16，最大索引值为 576。再移走建表时临时用的专家索引，删掉后续不读的映射，M96 的路由表就能缩到 9,808 B，刚好能保留两个 down 任务槽。

[单层 FFN 对照](docs/evaluation-and-profiling.md#32-单层-ffn-的两次配对)在同一组四卡上使用相同的 M96 合成输入，关闭内置时间戳，各版本输出逐位一致。每个窗口做 50 次 Graph replay，取四卡最慢值，再取 10 个窗口的中位数。

下图右侧列出两组对照。固定 288 组，从一个 down 任务槽（FRESH96）改为压缩路由表并保留两个槽（SDL288），单层 FFN 中位耗时降低 **10.03%**。沿用同一份 kernel，只把组数从 288 增到 304（SDL304），耗时再降 **0.61%**。图中的 `+3.1 pp` 是[两次独立服务实验](docs/evaluation-and-profiling.md#11-同一批次内比较服务吞吐)相对各自原版的吞吐增幅之差，不能据此估算增加 16 个 workgroup 的端到端收益。

左图标注了源码字段。`red` 暂存 partial sum，`rl`、`fl`、`pl` 依次存残差、投影权重和 Attention 输出。MoE 的 `tab` 为路由表，`stage` 为各阶段共用的工作区，`pair` 用于量化和合并，`tls` 为时间戳占位。[逐字节布局](docs/mechanism-m96-kernel.md#42-四张索引表中最大的数是多少)给出各字段的起点。

![M96 下两个阶段各占 64 KiB，右图对照任务槽数量和 workgroup 数对单层 FFN 耗时的影响](results/fig1_mono_m96_lds_and_ffn.svg)

M97 在当前布局下需要 65,920 B 的 FFN seam 和 66,048 B 的 MoE 空间，分别超过 65,536 B 的硬件上限。shared 的 612 个任务超过两轮的 608 个位置，K1 的残差更新、归一化和系数计算共需 354 个任务，也超过当前允许的 352 个。后两项取决于调度设计，详见[第 97 行的推算](docs/mechanism-m96-kernel.md#5-编译结果与第-97-行)。

---

## 3. Aggregated Serving 中的 fallback 和吞吐

实验使用 vLLM `0.32.1rc1.dev117+gdf3bd094a` ROCm nightly，同一镜像、同卡组、同 NUMA 配对。每个实例使用 4 张 MI325X，双实例测试共用 8 张。公共口径见[测量方法](../../docs/methodology.md)。下文长度按 token 计，K 和 Ki 都表示 1024。

先固定输入 8K、输出 512。C42、C48、C80 各测 3 轮，C96 测 2 轮，零失败。表中箭头从 Stock M42 指向 SDL304，涨跌均以原版为分母。命中率是运行 `mono` 的步数占全部 decode step 的比例。

| 并发 | SDL304 的 M（均值 / 最大） | mono 命中率 | SDL304 用 304 组的步数 | 中位 TPOT（ms） | 输出吞吐（tok/s） |
|---:|---:|---:|---:|---:|---:|
| **C42** | 41.75 / 42 | 100.0% → **100.0%** | 0 | 31.65 → 31.61 (**−0.12%**) | 1,096.65 → 1,102.65 (**+0.55%**) |
| **C48** | 47.67 / 48 | 1.31% → **100.0%** | 0 | 45.73 → **36.82 (−19.49%)** | 951.82 → **1,122.98 (+17.98%)** |
| **C80** | 83.02 / 84 | 1.27% → **100.0%** | **6,646** | 71.73 → **62.66 (−12.64%)** | 1,045.64 → **1,172.54 (+12.14%)** |
| **C96** | 94.72 / 96 | 1.36% → **100.0%** | **4,692** | 79.11 → **72.05 (−8.93%)** | 1,145.60 → **1,243.07 (+8.51%)** |

C48 的吞吐增幅最大。这一档仍然用 256 组，让 shared 任务分两轮执行后，全部 step 都能运行 `mono`。C80 和 C96 中所有超过 80 行的 step 都用了 304 组。C96 的平均 TPOT 也从 73.85 降到 67.01 ms（−9.26%）。

再把输出延长到 1024，固定 C96。每个版本预热 192 个请求，正式测 3 轮，共 1,152 个请求，零失败。P90 和 P99 合并三轮请求计算。TTFT 指首个 token 的等待时间。

| 指标（8K/1K，C96） | `Stock M42` | `SDL304` | 变化 |
|---|---:|---:|---:|
| 输出吞吐（tok/s） | 1,733.96 | **1,911.15** | **+10.22%** |
| 平均 TPOT（ms） | 50.69 | **45.53** | **−10.18%** |
| P90 / P99 TPOT（ms，三轮合并统计） | 55.58 / 55.93 | **49.56 / 50.06** | **−10.82% / −10.49%** |
| 平均 TTFT（ms） | 4,752.56 | 4,776.67 | +0.51% |

图中 Stock Mono 指 Stock M42。输出吞吐和 TPOT 都有改善，平均 TTFT 略有增加。此时 prefill 仍在同一实例运行，原始权重不能释放。[独立显存测试](results/mono_dedup_memory_kv.csv)中，保留两套权重时每卡模型占 165.81 GiB，可用 KV Cache 为 53.24 GiB。

![左侧为 8K/512 并发扫描，右侧为 8K/1K、C96 的 TPOT 分布](results/fig2_mono_aggregated_serving.svg)

---

## 4. PD 分离后，释放原始权重能改变什么

### 4.1 每卡的 KV 预算

Disaggregated Serving 把 prefill 和 decode 分到两个实例。decode 端只接收符合 `mono` 条件的请求，限制 `max_num_seqs ≤ 96`。启动探测后、分配 KV Cache 前，[检查全部 40 层的存储归属](docs/mechanism-m96-kernel.md#6-哪些原始权重可以释放)，只释放常规路径独占的权重和 scale。释放后，意外进入 fallback 会直接报错。

下表取独立显存测试中 TP rank 0 的结果。Dedup 的模型占用在释放原始权重后统计。“权重与非 Torch 显存”还包括 Torch 分配器之外的显存开销。容量中的 M 表示百万。

| 配置 | 模型占用（GiB） | 权重与非 Torch 显存（GiB） | 可用 KV 预算（GiB） | KV 容量（token） |
|---|---:|---:|---:|---:|
| No Mono | 96.30 | 102.75 | 122.51 | 50.01M |
| SDL304（Dual Weights） | 165.81 | 172.07 | 53.24 | 21.73M |
| **SDL304 Dedup** | **72.08** | **80.00** | **145.31** | **59.31M** |

每卡释放 640 块底层存储，共 100,109,107,200 B（93.23 GiB），rank 0 耗时约 1.03 s。模型占用按分配器记录下降 93.73 GiB。扣除非 Torch 等开销的变化后，KV 预算增加 92.07 GiB。三个数字分别对应存储大小、分配器统计和实际可用空间。

为什么 Dedup 比 No Mono 还多出 **22.80 GiB** 的 KV 预算（+18.6%）？常规路径为 Attention 和 shared expert 保留 BF16 权重，routed expert 的中间维在本次后端[从 576 补到 768](docs/mechanism-m96-kernel.md#6-哪些原始权重可以释放)。Dedup 留下的专用副本用 FP8 存前两类权重，routed expert 也只存实际用到的 576 维。

下文测试使用 `fp8_ds_mla` 和连接器的 KV block 配置，每 GiB 可存的 token 数与独立显存测试不同。两套容量及[各类权重的释放量](docs/evaluation-and-profiling.md#12-释放了多少权重能多存多少-token)按配置列出。

### 4.2 只测 decode 的吞吐与长上下文

单个 prefill 实例供应请求的速度会限制 decode 端的实际 batch。先用 DecodeBenchConnector 模拟已就绪的 KV，只测 decode。下表使用引擎的生成窗口吞吐和平均 TPOT。相同的 Dedup 配置在 NUMA 1 上比 NUMA 0 低 0.96%–1.74%，因此各列都只与本卡组的起始版本比较。

[8K/512 测试](results/mono_decodebench_arm_summary.csv)共 48 轮、12,768 个请求，零失败。左侧以原版为基线，右侧以关闭 `mono` 为基线。

| 并发 | NUMA 0，Stock M42 → Dedup（tok/s） | 平均 TPOT（ms） | NUMA 1，No Mono → Dedup（tok/s） | 平均 TPOT（ms） |
|---:|---:|---:|---:|---:|
| **C42** | 1,891.04 → 1,895.87 (**+0.26%**) | 21.76 → 21.68 (−0.36%) | 1,307.64 → 1,871.87 (**+43.15%**) | 31.59 → 21.97 (**−30.46%**) |
| **C48** | 1,505.84 → **2,021.13 (+34.22%)** | 31.34 → **23.22 (−25.93%)** | 1,428.71 → **1,992.72 (+39.48%)** | 33.00 → **23.54 (−28.66%)** |
| **C80** | 1,906.21 → **2,374.65 (+24.57%)** | 41.08 → **32.86 (−20.02%)** | 1,811.70 → **2,342.85 (+29.32%)** | 43.25 → **33.29 (−23.02%)** |
| **C96** | 2,170.47 → **2,563.16 (+18.09%)** | 43.19 → **36.45 (−15.62%)** | 2,062.11 → **2,529.59 (+22.67%)** | 45.50 → **36.96 (−18.77%)** |

上表左侧同时改了行数上限和权重占用，右侧还把常规路径换成了 `mono`。要单独测释放权重的影响，下一组在 NUMA 0 上固定为 SDL304，对比保留两套权重（Dual）和释放原始权重（Dedup）。NUMA 1 仍与 No Mono 比较。[长上下文测试](results/mono_decodebench_longctx_summary.csv)固定 C96、输出 512，共 50 轮、9,600 个请求，零失败、零等待、零抢占，没有滑动窗口 prefill。32K–256K 每组 3 轮，544K 每组只测 1 轮。

| 输入长度 | NUMA 0，Dual → Dedup（tok/s） | KV 峰值占各自预算的比例 | NUMA 1，No Mono → Dedup（tok/s） | 平均 TPOT（ms） |
|---:|---:|---:|---:|---:|
| **32K** | 2,502.80 → 2,502.79 (**−0.00%**) | 10.92% → 4.00% | 2,039.23 → **2,459.36 (+20.60%)** | 44.23 → **35.91 (−18.81%)** |
| **64K** | 2,353.22 → 2,353.61 (**+0.02%**) | 20.98% → 7.68% | 1,904.50 → **2,319.44 (+21.79%)** | 46.31 → **37.18 (−19.73%)** |
| **128K** | 2,078.19 → 2,078.04 (**−0.01%**) | 41.09% → 15.05% | 1,662.99 → **2,057.31 (+23.71%)** | 49.71 → **39.01 (−21.53%)** |
| **256K** | 1,703.74 → 1,703.58 (**−0.01%**) | **81.32% → 29.79%** | 1,340.87 → **1,687.21 (+25.83%)** | 56.08 → **41.75 (−25.55%)** |
| **544K**（1 轮） | 超出 Dual 的 25,618,980 token 上限 | **62.94%**（NUMA 1） | 969.95 → **1,229.80 (+26.79%)** | 68.39 → **47.90 (−29.95%)** |

在 32K–256K 四档，释放权重后，NUMA 0 的吞吐变化只有 −0.01% 至 +0.02%。差别在于 **KV 容量**。到 544K 时，96 个请求需要容纳 53.53M 个 token，双份权重配置已经放不下。NUMA 1 上，Dedup 比 No Mono 的吞吐高 26.8%，引擎平均 TPOT 低 30.0%。

图中的 Dual OOM 来自容量推算，62.94% 来自 NUMA 1 上的 Dedup 实测。图中 `Δtps` 只比较 NUMA 0 上能配对的四档。

![C96 下随上下文长度变化的吞吐与 KV 峰值，544K 只在 NUMA 1 测试](results/fig4_mono_longctx_and_dedup.svg)

### 4.3 真实单机 1P1D 的吞吐和抢占

前 4 卡固定运行 No Mono 做 prefill，后 4 卡依次运行不同的 decode 版本。两端通过 Mooncake TCP 传输 `fp8_ds_mla` KV。全部轮次远端 KV 命中率 100%，没有传输错误。

先看[输入 320 Ki、输出 8 Ki 的压力测试](results/mono_pd_320k_pressure_summary.csv)。C96 下每组完成 96/96 个请求。吞吐按 decode 端生成窗口计算，排队只统计因 KV 容量不足而等待的峰值请求数。Dedup 行的两个变化百分比依次以 No Mono 和 Stock M42 为分母。

| decode 版本 | KV 预算 / 峰值占比 | 排队峰值 / 抢占次数 | mono 命中率 | decode 吞吐（tok/s） | 引擎平均 TPOT（ms） | 客户端 P99 TPOT（ms） |
|---|---:|---:|---:|---:|---:|---:|
| No Mono | 122.51 GiB / 44.83% | 0 / 0 | 0% | 1,515.28 | 49.68 | 50.96 |
| Stock M42（双份权重） | 53.22 GiB / **99.9957%** | **3 / 1** | 48.7% | 1,585.55 | 43.77 | 46.66 |
| **SDL304 Dedup** | **145.31 GiB / 37.53%** | **0 / 0** | **100%**（M>80 占 16.2%） | **1,863.58**（+22.99% / +17.54%） | **31.15**（−37.3% / −28.8%） | **33.99**（−33.3% / −27.2%） |

原版 KV 接近用满，出现 1 次抢占。Dedup 的 KV 峰值只占预算的 37.53%。这组对照同时改变了行数上限和权重占用，不能把 17.54% 的吞吐增幅单独归给其中一项。即使在这个压力下，Dedup 超过 80 行的步数也只占 16.2%，其中 1,286 步经 Graph padding 补到 M96，全部用 304 组。实际每步最多有 94 个请求，没有一步在 padding 前达到 96 行。

换成[8K/512 的四档并发](docs/evaluation-and-profiling.md#14-单机-1p1d-的吞吐和排队)，24 轮共 6,144 个请求。受单个 prefill 实例限制，Dedup 最大只到 M48。C32 时两版吞吐接近，C80 和 C96 的引擎平均 TPOT 比原版低 18.3% 和 17.7%。C96 从 25.08 降到 20.64 ms，客户端 P99 从 39.22 降到 21.91 ms（−44.1%）。

---

## 5. 正确性和进一步调优的取舍

### 5.1 哪些结果逐位一致

[四卡合成测试](docs/evaluation-and-profiling.md#21-分开验证调度和权重释放)把输入拆成不超过 42 行的小批，拼接各小批的输出作为参考，再与扩展版一次算完整批的结果比较。测试覆盖随机路由和所有 token 选同一组 6 个专家的情况。480 个输出张量的字节比对和 952 份路由记录重建均通过。单独检查权重释放时，固定 prefill，在 M42、M80、M96 下，4 个 rank 的最终 hidden state 和 logits 都逐位一致。

扩容还会改变实际服务中的执行路径。对 96 个请求分别固定 128 个 token 的 prefill 输入，再做[首步 decode 对照](docs/evaluation-and-profiling.md#22-首步误差与自由生成的分叉)。在 M96 下只把 SDL288 换成 SDL304，192 行 logits 完全相同。固定 SDL304、改变 M 时，首步 top-1 仍全部一致，深层 hidden state 已有差异。比较 M96 下的原版 fallback 和 SDL304，则只有 **180/192** 行的 top-1 相同。两条路径的权重表示、激活量化和累加方式都不同，无法单独归因。

[GPQA Diamond 逐题对照](docs/evaluation-and-profiling.md#23-gpqa-diamond-的逐题变化)固定 C96、温度 0，关闭 thinking。198 题中，9 题仅原版答对，13 题仅 SDL304 答对。缺少相同配置下的重复测试，无法判断净增的 4 题是否超出基线波动。

### 5.2 K2 还有哪些开销

[真实模型的 GPU 记录](docs/evaluation-and-profiling.md#31-从一次-decode-step-到单层-k2)中，输入 8K、输出 256、M96 时，一个纯 decode step 从首个 kernel 开始到最后一个结束共用 25.73 ms。40 层的 K2 累计耗时就有 19.73 ms，因此进一步检查了 K2 的寄存器使用和各阶段耗时。

在单层合成输入上，M96 K2 每个 lane 的 scratch 为 0 B。反汇编在 K 每次前进 32 维的热循环内没有发现保存或恢复标量寄存器的指令。9,728 个 workgroup 样本中，routed gate/up 中位耗时最长，down 各组之间的耗时差距更大。两种静态重分配方案都让单层 FFN 变慢。

[四类消融](docs/evaluation-and-profiling.md#44-哪些改动值得保留)中，加载时预乘 scale 虽然减少了解码指令，却让估算的读写量增加 79.5%，单层 FFN 反而变慢。效果最好的是重排权重的位顺序，配合推迟 down。M96 单层 FFN 从 616.69 降到 594.64 μs，按基线耗时除以候选耗时计算，加速 3.71%。这需要维护额外的权重布局和调度逻辑，尚无端到端配对结果，因此主线保留 SDL304。

---

## 6. 部署条件与复算

- **Aggregated Serving** 保留两套权重。只做 decode 且**需要释放权重**时，要开启第二代 model runner，采用 `FULL_DECODE_ONLY`、`max_num_seqs ≤ 96` 和自动 KV 预算，关闭投机解码。启动探测期间仍需容纳 165.81 GiB/卡的模型，释放后更新权重要重启进程。其他限制见 [ROADMAP](../../ROADMAP.md#mono)。
- **上游实现**在 gfx942 上支持 42 行，已包含每层两次常驻 launch 和跨卡求和。routed expert 的 MXFP4 权重解包、FP8 MFMA 和 down 阶段对 BF16 partial sum 的打包也都来自上游。
- **本人改动**包括 [shared 两轮调度](src/amd/mono/stages/moe.py#L2152-L2186)、[分别设置 K1 和 K2 的组数](src/amd/mono_decode.py#L115-L129)、[残差暂存与寄存器控制](src/amd/mono/stages/seam.py#L151-L216)、[MoE 暂存](src/amd/mono/stages/moe.py#L1995-L2059)、[路由表压缩](src/amd/mono/stages/moe_shape.py#L192-L241)和[同步缓冲区扩展](src/amd/mono/layer.py#L51-L62)。可逐项对照[九个核心文件](src/amd/)和[上游差异](patches/mono-m42-to-m96.patch)。只做 decode 的实例另有[原始权重释放](src/dedup/mono_release.py#L128-L185)和 [fallback 检查](src/dedup/install_release.py#L17-L37)。

按[无 GPU 复算步骤](docs/evaluation-and-profiling.md#5-无-gpu-复算)可以核对 8K/1K 的逐请求记录和单层 FFN 耗时，并检查不同 M 下的 LDS 占用与任务分配。
