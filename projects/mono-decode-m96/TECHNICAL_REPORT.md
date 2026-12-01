# Mono M96 扩容设计详述：LDS 账本、紧凑路由、跨卡同步与底层剖析

**平台：4× / 8×MI325X（gfx942）/ TP4　最终实现：SDL304**

本文是 [README.md](README.md) 的底层补充材料，完整展开 M42 → M96 扩容中的硬件约束推导、64 KiB LDS 逐字节账本、Int16 路由压缩、两轮有界 shared 调度、三层同步协议、K2/FFN 时延口径对照及内核级剖析与消融数据。修改后的 9 个核心文件位于 `src/amd/`，相对原版完整 diff 见 [patches/mono-m42-to-m96.patch](patches/mono-m42-to-m96.patch)。

---

## 1. 执行结构与四类空间约束

### 1.1 两个主要 Persistent Launch

Mono 将一个 decoder layer 的多个阶段组织到 persistent kernel 中，以带 epoch 的 mailbox 传递依赖（其中 `mHC` 为残差分支混合模块，`Engram` 为外部卸载查表模块）：

```mermaid
flowchart TD
    A["Residual / mHC 输入"] --> B["K1：seam、norm、quant、attention front"]
    B --> C["需要时执行外部 compressor / indexer / Engram"]
    C --> D["K2：attention back、TP reduce、FFN seam、router、MoE、TP reduce"]
    D --> E["下一层输入"]
```

不满足完整 attention 融合条件时，另有仅融合 FFN 的入口（独立 FFN microbench 测的是该入口，不含 K2 attention 工作）。主要入口为 [mono_decode.py](src/amd/mono_decode.py)，运行器为 [runner.py](src/amd/mono/runner.py)，kernel builder 与阶段组合见 [layer.py](src/amd/mono/layer.py)。

最终版本将 caller 准入扩为 `M ≤ 96`，K1 保持 256 CTA，K2/FFN 在 `M ≤ 80` 使用 256 CTA、`M > 80` 使用 304 CTA。

### 1.2 四类空间分开核算

| 空间 | 本实现中的内容 | 扩容时的约束 |
|---|---|---|
| 寄存器 | MFMA accumulator、预取权重、地址和轮询状态 | 活跃集膨胀引起 VGPR/SGPR spill 或降低驻留 |
| LDS | reduction、route table、输入 tile、contribution、SDL 暂存 | 64 KiB 上限、16 B 对齐、bank conflict、union 生命周期 |
| 本卡 global scratch | 量化输入、router logits、MID、mailbox、队列 | 按 M 分配完整性、capture 前分配、宽度切换无越界 |
| 跨 rank peer buffer | TP partial、tagged payload、交替 epoch 区域 | system scope 可见性、防止提前覆盖未读双缓冲 |

---

## 2. 硬件约束与原版 M42 上限

每个 CTA 固定为 512 线程（8 wave）。persistent 调度要求所有等待中的消费者不能阻挡未驻留的生产者，因此最终 caller 强制检查设备至少有 304 CU，并按 **64 KiB = 65,536 B** 核算 LDS 预算。

| 约束 | 设计检查 | 原因 |
|---|---|---|
| ISA 与数据格式 | gfx942 FNUZ FP8 路径、软件 FP4 解码与对应 MFMA | 不能照搬 gfx950 原生 scaled MFMA |
| Workgroup | 固定 512 线程 / 8 wave | 改线程数会破坏既有 lane/component 和 reduction 映射 |
| LDS | 逐 member 字节数、16 B 对齐与 union 最大值 | 数组大小直接相加不等于真实 union 布局 |
| Persistent 驻留 | K1 / K2 各自 grid 与生产者/消费者拓扑 | 盲目扩 grid 会造成驻留死锁 |
| 整数范围 | pick、slot、prefix、tile index、tag | Int16 压缩必须逐一核实正值上限与 sentinel |
| Host/runner 容量 | q、kt、klen、residual、peer、epoch、scratch | 只改 kernel 上限会留下 host 侧越界或派发错误 |

**原版卡在 M42 的根因**：TP4 时 shared expert 每 rank 中间宽度为 `2304 / 4 = 576`，每任务处理 16 列，每个 6 行 token tile 需要 36 个 shared task：

```text
shared_units(M) = 36 × ceil(M / 6)
M42：36 × 7  = 252  ≤ 256 CTA（单轮可容）
M43：36 × 8  = 288  > 256 CTA（超出单轮上限）
M80：36 × 14 = 504  ≤ 2 × 256 = 512 CTA
M96：36 × 16 = 576  ≤ 2 × 304 = 608 CTA
```

---

## 3. 64 KiB LDS 逐字节账本

### 3.1 K2 Seam：M96 精确达到 65,536 B

K2/FFN 的 `_seam_lds(M)`（见 [seam.py](src/amd/mono/stages/seam.py)，`WAVES=8`、`KT=128`、`MIX=24`、`COLS=32`）：

| 数组 | 元素和类型 | 高 M 字节公式 | M96 字节数 |
|---|---|---:|---:|
| `red` | `8×2×64×4` 个 FP32 | 16,384 | 16,384 |
| `rl` | `M×128` 个 BF16（M>48） | `256M` | 24,576 |
| `fl` | `24×128` 个 FP32 | 12,288 | 12,288 |
| `pl` | `M×32` 个 FP32 | `128M` | 12,288 |
| **合计** | 各段满足 16 B 对齐 | `28,672 + 384M` | **65,536** |

M97 沿用同布局即达 65,920 B，超出 64 KiB。K1 seam 不含 `pl`，在 M96 为 53,248 B，再与 K1 attention front member 取 union 最大值。

### 3.2 MoE Stage：M96 同样精确达到 65,536 B

[moe.py](src/amd/mono/stages/moe.py) 在 gfx942、TP4、target384/top6、M96、`timeline=False` 下的完整布局：

| Member | 起始偏移 (B) | 大小 (B) | 用途 |
|---|---:|---:|---|
| `red` | 0 | 8,192 | router/shared reduction 与 UG 有效列 reduction |
| `tab` | 8,192 | 9,808 | raw route、union、紧凑 Int16 pick/slot/prefix/tile index |
| `pair` | 18,000 | 384 | `6×16` 个 FP32，单次 token tile 暂存 |
| `stage` | 18,384 | 47,136 | shared / UG / down 三阶段分时复用最大值 |
| `tls` | 65,520 | 8 | `timeline=False` 保留 1 个 Int64 |
| 尾部 padding | 65,528 | 8 | 结构体按 16 B 边界对齐 |
| **合计** | — | **65,536** | **恰好用满 64 KiB** |

其中 `stage` 在 shared/UG 输入 tile（34,752 B）与 down 阶段之间按非重叠生命周期复用。M96 的 down workspace 为：

```text
shared 输入 tile + scale：4,128 B（含每行 4×Int32 bank-conflict padding 与尾部保护）
双 slot contribution：2 × (6M picks) × 16 BF16 = 384M B
双 slot shared-down SDL：2 × M × 16 BF16 = 64M B
M96 down workspace：4,128 + 448 × 96 = 47,136 B
```

### 3.3 路由表 Int16 压缩与 3-Word 位图

M96 有 `P = 6M = 576` 个 picks，最大专家并集 `U = min(P, 384) = 384`，最大 pick tiles 为 `min(P, U + floor(P/6)) = 480`。高 M 布局保留 raw ID/weight 与 union 为 Int32，将 `first / queue / tile_first / tile_slot` 压为每 word 两个 Int16，并移除已无后续读者的 `pick→slot` 表（以 Int32 word 计）：

```text
order0       = 2P + 1 + U                      = 1537
first0       = order0 + ceil(P/2)              = 1825
queue0       = first0 + ceil((U+1)/2)          = 2018
tile_first0  = queue0 + 1                      = 2019
tile_slot0   = tile_first0 + ceil((U+1)/2)     = 2212
tab_words    = tile_slot0 + ceil(max_tiles/2)  = 2452  ->  2452 × 4 = 9,808 B
```

所有有效索引远低于有符号 Int16 上限（32,767），读出后显式扩回 Int32 计算偏移。token 位图按 token 编号组织，M65–96 扩为 **3 个 32-bit word**；临时 bitmap/prefix 借用 `red` 空间，在最后读者完成 CTA barrier 后再进入下一阶段。

### 3.4 CPU 布局模型核验

通过 [tools/inspect-resources.py](tools/inspect-resources.py) 可核算各行数下的布局边界：

| M | K2 seam (B) | MoE (B) | shared units / 两轮容量 | K1 guard | K2 guard |
|---:|---:|---:|---|---|---|
| 80 | 59,392 | 64,256 | 504 / 512 | 320 ≤ 352 | 320 ≤ 320 |
| 96 | **65,536** | **65,536** | 576 / 608 | **352 ≤ 352** | 352 ≤ 368 |
| 97（外推） | 65,920（超限） | 66,048（超限） | 612 / 608（超限） | 354 > 352（超限） | 354 ≤ 368 |

在当前布局（512 线程 / 6 行 tile / 两轮调度）下，M97 同时触及 K2 seam LDS、MoE LDS、两轮 304 CTA 容量与 K1 placement guard 四项约束；继续扩容需修改 tile 行数或改为三轮调度。

---

## 4. 关键实现细节

1. **只压缩已完成 BF16 舍入的暂存，保留有效列 FP32 累加**：routed contribution 与 shared-down 输出在原数学中已完成 BF16 舍入，故打包为每 Int32 word 两个 BF16；而 UG 累加暂存 `red` 保持 FP32，仅裁去 16 列 MFMA 输出中无效的 10 列（gfx942 token tile 有效宽度为 6），同步调整读写 lane/component 映射，数学逐位等价。
2. **有界两轮显式调用替代动态循环**：用两次显式 `stage_shared_unit_942` 调用（`unit` 与 `unit + blocks`）代替运行时任务循环，避免编译器跨轮预取扩大寄存器活跃集引发 spill，并在两轮间强制 CTA barrier 后再复用 LDS tile。
3. **高 M 恢复双 Down Task Slot**：FFN down 共 `5120 / 16 = 320` 个任务，grid 288 / 304 时分别有 32 / 16 个 CTA 要承担第 2 个 down task。中间版 `FRESH96` 在 M>80 时使用单 slot；`SDL288 / SDL304` 通过 Int16 路由压缩腾出第二个 slot 所需的 LDS。

| 演进版本 | 核心改动 | K1 / 高 M K2 Grid |
|---|---|---|
| 原版 ON | 准入 M≤42，超出回退常规路径 | 256 / 256 |
| FRESH96 | 3-word bitmap、紧凑 FP32 RED、两轮 shared；M>80 单 down slot | 256 / 288 |
| SDL288 | 高 M Int16 路由压缩，恢复双 down slot | 256 / 288 |
| **SDL304（最终版）** | 内核与 SDL288 相同；caller 对 M>80 派发 304 CTA | 256 / **304** |

---

## 5. Placement 与三层同步

### 5.1 为什么 K1 与 K2 不能统一改 Grid

K1 包含 160 个 slice 任务 + `M` 个 norm + `M` 个 gate，且 512 个 WQB 任务依赖 `512 // 256 = 2` 的整除映射；全局把 256 改为 304 会破坏 K1 分工。冻结 placement guard 为：

```text
K1：160 + 2M <= 256 + 96   （M96 时 352 <= 352 恰好取等）
K2：160 + 2M <= blocks + 64
```

因此最终实现固定 `K1 = 256`，仅在 `M > 80` 时将 K2/FFN 扩至 `304`。

### 5.2 三层同步职责

| 层次 | 同步原语 | 保证范围 |
|---|---|---|
| CTA 内 | CTA barrier + 非重叠 LDS 生命周期 | 同 CTA 内 8 个 wave 的共享内存读写安全 |
| 同卡跨 CTA | `s_waitcnt(vmcnt=0)` + CTA barrier + device-scope tagged flag | 本卡 producer → consumer 数据可见性 |
| 跨 TP rank | system-scope peer 写入 + 奇偶交替 epoch tag（`2e+1` / `2e+2`） | 四卡间 partial 发布与归约顺序，防止覆盖未读区 |

Runner 在 graph capture 前为 q、key table、klen、residual 及 peer 缓冲区分配空间。正式 SDL304 caller 在 M>80 时显式拒绝 `timeline=True`，紧凑路由也禁止在 MoE 的 LDS 中增加时间戳。完整 K2 另有按 CTA 向全局缓冲写时间戳的独立诊断路径，实测见第 6.4 节。[Caller](src/amd/mono_decode.py) · [Runner](src/amd/mono/runner.py) · [K2 时间戳](src/amd/mono/layer.py) · [MoE LDS](src/amd/mono/stages/moe.py)

---

## 6. 功能门禁、口径对照、底层剖析与验证索引

### 6.1 四 Rank 功能与路由 Payload 门禁

以分块到 `M ≤ 42` 的合法参考输出拼接作为真值，在真实 TP4 下覆盖 `normal`（随机路由）与 `hot6`（全 token 集中命中同一组 6 个专家，专门压测第 3 个 32-bit bitmap word 与热点队列），导出并重建全部 8 份路由副本的 epoch tag、专家 ID、权重和与 pick tiles：
- `hot6` 下 M80 重建位图为 `[ffffffff, ffffffff, 0000ffff]`，M96 为 `[ffffffff, ffffffff, ffffffff]`。
- [gate-audit-3876.json](results/gate-audit-3876.json) 归档了 480 个输出张量的独立字节复核、952 份路由 payload 重建（含 104 份高 M `hot6` 第三 word 检查）及 100 次交替 Graph replay 的 epoch 推进检查。

### 6.2 K2 与 FFN 时延口径对照

本项目中 M96 单层时延与整步时延来自不同入口与负载，数值差异源于工作量与路由分布，彼此对应关系如下：

| 指标与实测值（M96 / 304 CTA） | 测量入口 | 含 Attention? | 路由分布 / `ratio` | 与其他口径差异的原因 |
|---|---|:---:|---|---|
| **~493 μs**（单层 K2 均值） | 真实服务 40 层全网 profile（8K/256，32 步） | 是（完整 K2） | 真实模型路由（专家聚集、活跃专家数低于均匀随机） | 真实模型路由局部性强，被激活专家数远少于均匀随机合成负载，且不含 `rocprofv3` 多 pass 开销 |
| **765.04 / 773.07 μs**（正式 / 插桩 K2） | 单层合成 Graph（4 rank 最大中位数） | 是（完整 K2） | 均匀随机路由（`ratio=0` 纯 decode） | 均匀随机路由使 576 picks 几乎打满全部 384 专家（冷权重读量远高于真实服务） |
| **805.20 μs**（慢 rank 中位 K2） | 单层合成 + `rocprofv3` 五 pass PMC | 是（完整 K2） | 均匀随机路由（`ratio=0`） | 硬件计数器采集与非 Graph dispatch 较正式 Graph（765 μs）高约 5% |
| **616.22 – 633.52 μs**（K2 消融 SDL304 基线） | 单层独立 FFN-only 入口（NUMA 0 / NUMA 1） | 否（无 Attention） | 均匀随机路由（`ratio=0`） | 比完整合成 K2（765 μs）少 `attention_back`（~101 μs）与对应 sync；NUMA 0 约 616 μs、NUMA 1 约 628–634 μs，各候选均严格同 NUMA 配对 |
| **621.36 μs**（Standalone FFN microbench） | 单层独立 FFN-only 入口（10 窗 × 50 Graph replay） | 否（无 Attention） | 均匀随机路由（`ratio=0`） | 与上行同一 FFN-only 入口；仍高于真实服务完整 K2（493 μs）的原因同样是均匀随机路由激活了接近全量 384 专家 |

同理，端到端每步时延在三种测试口径下也对应不同工作范围：

| 整步指标（M96 / C96） | 实测值 | 包含的工作量 |
|---|---:|---|
| 独立 8K/256 decode step GPU 跨度（[profile-summary.json](results/profile-summary.json)） | **25.73 ms** | 仅 40 层纯 decode GPU kernel（K1 4.08 ms + K2 19.73 ms + 外部模块），不含 host 调度与并发 prefill |
| 纯 Decode `DecodeBenchConnector` C96 平均 TPOT（8K/512） | **36.45 ms** | 全栈单步 decode（GPU 步 + host 调度/采样/流式返回），零 chunked prefill 干扰 |
| PD 聚合 8K/1K C96 平均 TPOT（[metrics.csv](results/metrics.csv)） | **45.53 ms** | 全栈 decode + 同卡并发请求穿插的 chunked prefill 停顿 |

### 6.3 Standalone FFN 消融与演进配对服务结果

同卡合成输入、关闭 timeline、10 窗 × 50 次 Graph replay，每窗口取四 rank 最大耗时（原始数据：[ffn-records.json](results/ffn-records.json)）：

| 配置 | M / 实际 Grid | Mean (μs) | Median (μs) | P90 (μs) |
|---|---|---:|---:|---:|
| FRESH96（双 slot） | 80 / 256 | 573.94 | 573.70 | 577.10 |
| SDL288（双 slot） | 80 / 256 | 573.66 | 572.41 | 577.58 |
| FRESH96（M>80 单 slot） | 96 / 288 | 695.19 | 694.92 | 697.39 |
| SDL288（紧凑路由 + 双 slot） | 96 / 288 | 624.98 | 625.19 | 626.48 |
| **SDL304（同源码，304 CTA）** | 96 / 304 | **621.24** | **621.36** | **623.41** |

M96 下，从 FRESH96 到 SDL288（固定 288 CTA，引入 Int16 紧凑路由 + 双 down slot）降低中位延迟 **10.034%**；再仅将 grid 扩到 304 CTA（SDL304）继续降低 **0.613%**。

演进期同批配对服务对照（8K/1K，各行仅与同批原版 ON 比较；原始汇总：[metrics.csv](results/metrics.csv)）：
- C80：FRESH96 **+9.81%**（1649.31 → 1811.08 tok/s）、SDL288 **+9.78%**。
- C96：SDL288 **+7.10%**（1751.80 → 1876.22 tok/s），最终版 SDL304 **+10.22%**。

SDL304 C96 正式服务逐轮明细（8K/1K，T=0，预热 192 + 正式 3×384 请求零失败；[requests.json](results/requests.json)）：

| 正式轮次 / Seed | 原版 ON (tok/s) | SDL304 (tok/s) | 原版 ON Mean TPOT (ms) | SDL304 Mean TPOT (ms) |
|---|---:|---:|---:|---:|
| Round 1 / 25 | 1708.90 | 1897.41 | 51.493 | 45.739 |
| Round 2 / 26 | 1723.09 | 1899.76 | 51.061 | 45.922 |
| Round 3 / 27 | 1769.88 | 1936.29 | 49.528 | 44.940 |
| **三轮均值** | **1733.96** | **1911.15 (+10.22%)** | **50.694** | **45.534 (−10.18%)** |

合池 P90 / P99 TPOT 分别从 55.577 / 55.925 ms 降至 49.563 / 50.057 ms（−10.82% / −10.49%）。

### 6.4 K2 阶段拆分、编译资源账本与 `rocprofv3` 硬件计数器

#### （1）K2 内部阶段拆分（TP4 单层合成，`ratio=0`，304 CTA 全局时间戳插桩）

按「正式 → 插桩 → 插桩 → 正式」交错各采 80 次，以四 rank 最大总时长对齐校准（[mono_k2_stages.csv](results/mono_k2_stages.csv) · [mono_k2_rounds.csv](results/mono_k2_rounds.csv)）：

| M / Grid | Attention back (μs) | FFN seam (μs) | MoE inclusive (μs) | Peer poll · Attn / MoE (μs) | 正式 / 插桩 K2 总时长 (μs) | 总时长观测差 |
|---|---:|---:|---:|---:|---:|---:|
| **M64 / 256 CTA** | 73.80 | 47.16 | 418.08 | 9.00 / 41.40 | 614.82 / 608.80 | −0.98% |
| **M96 / 304 CTA** | 100.76 | 67.68 | **492.40** | 18.64 / 26.72 | 765.04 / 773.07 | +1.05% |

阶段列为 CTA 中位数；peer poll 是执行归约的 CTA 中线程 0 的 mailbox 轮询等待（已计入所属阶段）；CTA 并发执行，各列不可相加。观测差均小于正式轮次自身波动（约 2%），全部轮次输出与首轮正式版逐元素一致。M64→M96 时 `attention_back`（+36.5%）与 `ffn_seam`（+43.5%）增速高于 MoE（+17.8%），`moe_peer_poll` 随 304 CTA 负载均衡从 41.40 降至 26.72 μs。

#### （2）编译资源账本

全部合法 specialization 的真实编译产物资源（[mono_compiler_resources.csv](results/mono_compiler_resources.csv)）：

| M / Kernel / Grid | VGPR | SGPR | VGPR / SGPR Spill | Scratch (B/lane) | 实测 LDS (B) | 理论 Occupancy |
|---|---:|---:|---:|---:|---:|---:|
| **M42 · K1 / 256 CTA** | 208 | 104 | 0 / 0 | 0 | 50,176 | 25% |
| **M42 · K2 / 256 CTA** | 218 | 104 | 0 / 272 | 0 | 64,224 | 25% |
| **M64 · K2 / 256 CTA** | 256 | 104 | 8 / 249 | 36 | 65,376 | 25% |
| **M80 · K2 / 256 CTA** | 212 | 104 | 0 / 302 | 0 | 64,256 | 25% |
| **M96 · K1 / 256 CTA** | 169 | 104 | 0 / 2 | 0 | 53,248 | 25% |
| **M96 · K2 / 304 CTA** | **213** | 104 | **0** / 335 | **0** | **65,536** | 25% |

M96 K2（304 CTA）编译器实测 LDS 精确为 **65,536 B**，与第 3 节 CPU 字节模型完全吻合，且保持 0 VGPR spill、0 B/线程 scratch。

#### （3）`rocprofv3` 硬件利用率（单层合成 `ratio=0`，四 rank 合并）

带宽代理基于 TCC EA 计数，包含跨卡 peer 流量（[mono_k2_pmc_summary.csv](results/mono_k2_pmc_summary.csv) · [mono_k2_pmc_by_rank.csv](results/mono_k2_pmc_by_rank.csv)）：

| K2 配置 | 慢 rank 中位延迟 (μs) | FETCH / WRITE (KiB) | 有效带宽代理 (GB/s / 峰值) | VALU / MFMA | MFMA 有效算力 (TFLOPS) |
|---|---:|---:|---:|---:|---:|
| **M64 / 256 CTA** | 607.86 | 1,219,941 / 35,984 | **2,115.74**（35.26%） | 22.47 | 133.85 |
| **M96 / 304 CTA** | 805.20 | 1,546,751 / 50,101 | **2,030.78**（33.85%） | 23.66 | 133.14 |

### 6.5 M96 MoE 子阶段、热循环 ISA 诊断与多杠杆内核优化消融

为判断 `VALU/MFMA = 23.66`、335 次 SGPR spill 与 33.85% 有效带宽代理的优化空间，对 492 μs MoE 做了 9,728 CTA 子阶段拆分、热循环反汇编与四类杠杆消融（原始表：[CTA 分段](results/mono_k2_cta_stages.csv) · [K32 ISA](results/mono_k2_k32_isa.csv) · [多杠杆消融](results/mono_k2_ablation.csv) · [A2 质量门禁](results/mono_k2_a2_quality_gates.csv)）：

- **子阶段与热循环 ISA**：`Routed UG`（CTA 中位/最慢 **241.84 / 256.80 μs**）与 `Routed Down`（**138.16 / 194.16 μs**，跨轮路由拖尾 **+40.5%**；`Shared UG+Down` 34.72 / 51.96 μs、`Route sort + Down barrier` 19.48 / 44.92 μs）占主导。反汇编显示 `Routed UG` 每 K32 块为 `41.125 VALU / 1 VMEM / 2 MFMA / 1.375 s_waitcnt`，`Routed Down` 算术区为 `18.278–19.556 VALU / 0 VMEM / 1 MFMA / 0.556–0.667 s_waitcnt`（VMEM 提前预取），**全部 335 次 SGPR spill 均在热循环外**。
- **多杠杆消融（同 NUMA M96 FFN 对照，均未合入线上主线 `SDL304`）**：

| 候选方案（同 NUMA M96 FFN 对照） | M96 延迟：SDL304 → 候选 (μs) | 提速 | 正确性与 `rocprofv3` 硬件归因 |
|---|---:|---:|---|
| **A1 位重排 + B Down-late（最佳组合）** | 616.69 → **594.64** | **+3.71%** | M42/64/80/96 四 rank **逐位一致**（M64/M80 +3.72% / +4.28%）；`VALU/MFMA −7.52%`，读量 −0.026%，独立 dispatch 降 2.40% |
| A1 位重排（单独） | 616.22 → 600.29 | +2.65% | 逐位一致；`VALU/MFMA` 24.73 → 23.56 |
| B Down-late（单独） | 627.54 → 626.90 | +0.10% | 逐位一致；独立 dispatch 带宽代理 2,150 → 2,332 GB/s |
| A1 `v_perm` SWAR | 616.22 → 626.10 | −1.58% | 逐位一致；`VALU/MFMA +4.02%`（不如原生位重排） |
| C Routed Down 额外 tile 重分配（两版） | 633.52 → 643.04 / 684.80 | −1.48% / −7.49% | 逐位一致；跨轮随机路由拖尾无法靠静态二次领单消除 |
| A1 E8M0 预折入权重（FP8 存储） | 616.22 → 729.80 | **−15.56%** | 逐位一致；`VALU/MFMA` 24.73 → **12.51**，但 4-bit 扩成 FP8 使读量激增 **+81.84%**（与项目 1 淘汰 `FP8-W8A8` 同理） |
| A2 链式 MFMA（逐 token FP8 激活） | 未过质量门禁 | — | 单层相对 L2 4.58%–4.66%，固定 prefill 首步 KL **0.2826 / 0.0345 nat**（> 0.001 nat 门槛） |

在保持当前 LDS 布局与逐位一致约束下，单点内核改动收益 ≤ 4%；主要剩余损耗为 `Routed Down` 跨轮路由拖尾（+40.5%），需要动态领单（work stealing）类结构改动，主线因此保留 `SDL304`。

### 6.6 并发扫描、Decode-only 去重与单机 1P1D 数据索引

以下端到端服务表格与分析已完整列于 [README.md §4.1–§4.2](README.md#4-实测结果并发扫描与硬件剖析) 与 [§5](README.md#5-正确性与高-m-质量验证)，此处保留源码与原始数据索引：

- **Decode-only 去重实现**：[src/dedup/mono_release.py](src/dedup/mono_release.py)（全 40 层零别名校验、640 项 `UntypedStorage` 弱引用到期断言与 93.23 GiB/卡释放）与 [src/dedup/install_release.py](src/dedup/install_release.py)（`gpu_worker.py` 启动探测后、KV 分配前触发释放，并在 `mono_decode.py` / `model.py` 拒绝意外回退常规路径）。
- **并发扫描与高 M 质量**：[mono_threshold_summary.csv](results/mono_threshold_summary.csv) · [mono_equal_prefill_first_decode.csv](results/mono_equal_prefill_first_decode.csv) · [mono_greedy_c96_questions.csv](results/mono_greedy_c96_questions.csv) · [mono_gpqa_c96_summary.csv](results/mono_gpqa_c96_summary.csv) · [mono_gpqa_c96_flips.csv](results/mono_gpqa_c96_flips.csv)。
- **去重显存、纯 Decode 与单机 1P1D（P/D 各 TP4，Mooncake TCP）**：[mono_dedup_memory_kv.csv](results/mono_dedup_memory_kv.csv) · [mono_dedup_released_by_category.csv](results/mono_dedup_released_by_category.csv) · [mono_dedup_bitwise_gate.csv](results/mono_dedup_bitwise_gate.csv) · [mono_decodebench_comparisons.csv](results/mono_decodebench_comparisons.csv) · [mono_decodebench_longctx_comparisons.csv](results/mono_decodebench_longctx_comparisons.csv) · [mono_pd_8k512_summary.csv](results/mono_pd_8k512_summary.csv) · [mono_pd_320k_pressure_summary.csv](results/mono_pd_320k_pressure_summary.csv)。

---

## 7. 本地核验命令

```bash
cd projects/mono-decode-m96
python3 tools/check-results.py                  # 从逐请求与逐窗口记录重算并断言全部指标
python3 tools/inspect-resources.py --rows 42,80,96,97   # 核算 LDS 与任务容量上限
```
