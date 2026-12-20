<!--
TODO(codex):
- 补充站内 frontmatter（title / date / tags / summary）与目录配置。
- 可与站内既有文章（如 amd-cdna3-tiled-gemm）在“wave / SIMD / LDS / MFMA”处互链，并与姊妹篇《DeepSeek-V4.1-Flash 单层 Decode 数据流》及后续 mono M96 实战博文互链。
- 本文定位：跨平台通用的 Persistent Megakernel 执行范式，MI325X 与 vLLM `mono` 仅作具体落地案例；不展开 M96 的逐项改动细节（如 Int16 紧凑路由、fresh(tid) 等）。
-->

# Persistent Decode Megakernel 通用原理（以 MI325X 为例）：气泡消除、异步交接、Union 复用与 P2P 通信

大矩阵算子（比如 Prefill 阶段的 GEMM）通常不需要 persistent kernel，因为单个 kernel 就能把整张卡的算力单元吃满。但在 **小 batch size（小 `M`）Decode** 下，情况完全反过来了：模型每层的数据流明明很简单（参见姊妹篇《DeepSeek-V4.1-Flash 单层 Decode 数据流》），按默认方式逐算子执行时，GPU 却把大量时间花在了“算子之间的缝隙”里。

本文提炼 **Persistent Decode Megakernel** 背后跨平台通用的设计原理，并用 **AMD MI325X（gfx942，TP4）+ vLLM `mono`** 作为具体案例（括号内附上 NVIDIA 对应概念，方便对照）：

1. 为什么小 `M` Decode 需要常驻 kernel（三类开销）；
2. kernel 不退出时，同卡不同 CTA 之间怎么交接数据，以及由此推出的死锁约束；
3. 有限的片上共享内存怎么加上“时间维度”复用（`union` 的 `max` 规则）；
4. 为什么融合直写 `Peer Memory` 能避开独立 RCCL/NCCL 通信协议；
5. 极小矩阵乘为什么需要在片上共享内存做 Split-K `reduction`；
6. 什么时候**不值得**做整层 Megakernel。

### AMD ↔ NVIDIA 常见概念速查

| 本文用词（AMD MI325X） | NVIDIA 对应概念 | 说明 |
|---|---|---|
| `CU`（Compute Unit，MI325X 共 304 个） | `SM` | GPU 上调度并执行 CTA 的基本计算单元 |
| `CTA` / workgroup | `CTA` / thread block | 一组协作线程；本文 `mono` 固定 `512 threads` |
| `wavefront` / `wave`（64 lanes） | `warp`（32 threads） | 硬件锁步执行单元；`512 / 64 = 8 waves` |
| `LDS`（Local Data Share，64 KiB/CU） | Shared Memory | 同 CTA 内各 wave 共享的片上低延迟内存 |
| `VGPR`（Vector GPR，每 lane 上限 256） | Register File | 向量寄存器；溢出后落入慢速 scratch/global |
| `XGMI`（Infinity Fabric） | `NVLink` | GPU 间高速直连互联（不走 PCIe） |
| `RCCL` | `NCCL` | 通用多卡集合通信库 |
| `s_waitcnt(vmcnt=0)` + `CM_DEV` | `fence` / bypass L2 load | 确保访存落盘并对其他 SM/CU 可见 |

---

## 1. 为什么小 `M` Decode 要用常驻 Kernel

硬件调度器把一个 CTA 塞进空闲 CU 的动作本身只要纳秒级。默认非融合路径（`No Mono`）之所以慢，不是因为单次硬件派发慢，而是因为 `DeepSeek-V4.1-Flash`（40 层）在 TP4 下会被拆成 **1,000+ 个独立 kernel launch** 外加 **80 次独立 RCCL `All-Reduce`**，累加起来有三笔开销：

1. **纵向空转气泡（Bubble）**：上一个 kernel 必须等最慢的那个 CTA 彻底退出、GPU 命令处理器收尾后，才能启动下一个 kernel；80 次独立 RCCL 还会打断计算流、做通信协议握手。
2. **横向空转气泡（Bubble）**：小 `M` 下算单个小专家或小投影时，有效 tile 数远少于 304 个 CU，大批 CU 处于闲置状态。
3. **退出 kernel 导致的 HBM 往返**：每次 kernel 退出都会释放寄存器（VGPR）与片上共享内存（LDS），中间激活被迫写回显存（HBM），下一个 kernel 启动后再重新读回。

**Persistent Megakernel 的核心思路**：一次性只启动不超过 CU 上限的固定数量 CTA（`mono` 原版为 256 个 CTA 常驻在 MI325X 的 304 个 CU 上，高 `M` 时 `K2` 扩至 304 个），**中途不退出 kernel**，用代码里的循环依次推进整层各阶段。

在 `MI325X` 的 TP4 实测中（`C = 42`、Decode-only、`NUMA 1`，对比 `No Mono` 与计算路径等同原版 `mono` 的 `SDL304 Dedup`，因 `M = 42` 不触发 fallback 且去重几乎无计算开销），仅靠把逐算子与 RCCL 收进常驻 kernel，单 token 平均生成延迟（TPOT）就从 **`31.6 ms` 降至 `22.0 ms`**，输出吞吐提升 **43.1%**（`1,307.6 → 1,871.9 tok/s`）。

> **工程上的常见切分方式**：现实模型里不一定能 100% 把整层焊成单个 kernel。以 `mono` 为例，由于 Attention 的“准备阶段”（`QKV`、`RoPE`、写 KV、建键表）与“读 KV 算注意力阶段”（`Flash-Decoding`、`wo_a/wo_b`）之间有时需要插入不融合的可选外部模块（`compressor / indexer / Engram`），上游就在这里切了一刀，分成两个先后启动的常驻 kernel（**`K1` 与 `K2`**，指 Kernel 1 / Kernel 2，与 Attention 里的 Key 无关）。即使未启用可选模块，`K1` 和 `K2` 仍分两次 launch，但 40 层里已经省掉了绝大部分小算子边界。

---

## 2. 同卡跨 CTA 交接：“微观并行、宏观串行”与死锁约束

常驻 kernel 不再靠“退出 kernel”作为隐式同步点，这就立刻撞上一条 GPU 编程铁律：**`__syncthreads()`（`gpu.barrier()`）只能同步同一个 CTA 内部的线程**。运行在不同 CU 上的 CTA 0 和 CTA 1 彼此看不到对方的 LDS，也无法互相等对方过 barrier。

因此 Persistent Megakernel 的内部执行模型是“**微观并行、宏观串行**”：
- **微观（同一阶段内）**：几百个 CTA 并行计算各自的矩阵 tile；
- **宏观（有数据依赖的上下游阶段之间）**：改用 **HBM 全局显存里的 tagged `mailbox`（信箱）+ `while` 自旋等待（spin-wait）** 做点对点交接。

```cpp
// HBM (global memory) mailbox: 8 B per slot = (4 B value, 4 B monotonic tag)
// Let e be the per-layer epoch counter: K1 writes tag = 2e+1, K2 writes tag = 2e+2.
// Monotonic tags avoid clearing every flag back to 0 between layers.

// === Producer CTA (e.g., CTA 0 finishing stage A) ===
// 1. Store payload to HBM (or peer GPU HBM across ranks)
// 2. s_waitcnt(vmcnt=0) / fence so payload is visible before tag update
// 3. Store expected_tag to mailbox[slot].tag

// === Consumer CTA (e.g., CTA 1 starting stage B) ===
while (load_bypass_L2(&mailbox[slot].tag) != expected_tag) {
    // Keep occupying the CU; bypass local L2 (CM_DEV on AMD) to poll latest HBM value
}
float val = mailbox[slot].value;  // Tag matched: consume payload and move on
```

`producer` 与 `consumer` 只是上下游角色，不是固定某批 CTA——同一个 CTA 在阶段 A 写完结果是 producer，进入阶段 B 等上游数据时就是 consumer。`mono` 的 `K2` 里有三个典型场景：

1. **多对多（`ug → down`）**：`ug` 把路由专家中间激活 `MID [M, 576]` 沿 `576` 列每 64 列切成 `9` 份并行算；进入 `down` 时 `576` 变成累加维 `K`，每个 `down` CTA 必须等齐这 9 个 `ug` CTA 的 `tag`。
2. **多汇一（`router → route`）**：384 个专家按每 16 个切 24 组，再沿 `K = 5120` 做 4 份 split-K，单个 token 的打分由 `24 × 4 = 96` 个 CTA 写入 `LOGIT`；负责挑 Top-6 的 1 个 `route` CTA 须等齐这 96 份 `tag`。
3. **当事人兼职 consumer（`shared` 奇偶配对量化）**：偶数 CTA 算 `0..15` 列、奇数 CTA 算 `16..31` 列，但 FP8 量化要求每 32 列共用一个 scale。让**奇数 CTA**直接兼职 consumer——它自己的 16 列本来就留在本地 LDS，只需从 HBM 信箱读偶数 CTA 的 16 列，比找第三方 CTA 少读一半 HBM。

### 由此直接推出的硬约束：为什么 `grid` 不能超过可常驻 CTA 上限

普通 kernel 的 CTA 互不等待，`grid` 远超 CU 数时硬件排完一批再跑下一批即可。但在 **persistent 自旋模型**下，如果满足以下四个条件同时成立，就会形成死锁：
1. `grid` 大于单卡可同时常驻的 CTA 上限（MI325X 每 CTA 占满 1 个 CU 时上限为 `304`）；
2. consumer CTA 在拿到 `tag` 前不退出，一直自旋占用 CU；
3. 运行时不会抢占换出正在自旋的 consumer；
4. 首批调度占满全部 CU 的恰好都是 consumer，导致负责写 `tag` 的 producer 被挡在硬件队列外无法启动。

因此所有采用自旋等待的 persistent megakernel（无论是 ROCm 还是 CUDA 平台）都必须保证 **`grid ≤ 可同时常驻的 CTA 数`**。

---

## 3. 加上“时间维度”：片上内存的 `Union` 复用与 `max` 规则

Persistent kernel 把十几个阶段焊进同一个 kernel 后，单个 CU 的片上共享内存（MI325X 为 **64 KiB = 65,536 B**，CUDA 侧对应 Shared Memory）很快就会捉襟见肘。

解法很朴素：**引入时间维度**——同一个时间点里 64 KiB 放不下所有阶段的结构体，但对**同一个 CTA 自身**而言，各阶段是按时间先后串行执行的。只要把互不重叠生命周期的阶段结构体放进同一个 **`union`**（FlyDSL 中为 `@fx.union`），并在阶段切换前执行一次 CTA 内 `gpu.barrier()` 确保旧数据已不再使用，下一阶段就可以从地址 `0` 开始直接覆盖同一块 64 KiB：

```text
     0 KiB                                                     64 KiB
     |<---------------------- 65,536 B (one CTA) -------------------->|
t1   |[ SplitLds (split) ]                                            | K2 back
     |---- gpu.barrier(): old data dead, reuse from addr 0 -----------|
t2   |[ GemvLds (wo_a / wo_b) ]                                       | K2 back
     |---- gpu.barrier(): old data dead, reuse from addr 0 -----------|
t3   |[ red (16 KiB) ][     rl (24 KiB)      ][fl (12KiB)][pl (12KiB)]| SeamLds
     |---- gpu.barrier(): old data dead, reuse from addr 0 -----------|
t4   |[red 8K][tab+pair][               stage (46 KiB)               ]| MoeLds

Without union : total = Split + Gemv + Seam + Moe   (>> 64 KiB, fails!)
With @fx.union: total = max(Split, Gemv, Seam, Moe) (= 65,536 B at M=96)
```

*（注：图中 `t1 / t2` 为示意宽度；`t3 / t4` 按 `mono` `M = 96` 实测比例绘制，1 字符 = 1 KiB；`MoeLds` 尾部另有 `tls 8 B` 与对齐填充。）*

使用 `union` 时有两条容易忽视的规律：
- **只能单 CTA 内部按时间复用，不能跨 CTA 传数据**：两个不同 CTA 之间仍需走 HBM `mailbox`。
- **总占用看 `max(所有分支)`，且必须以实际编译结果为准**（编译器可能额外做对齐补齐）。以 `mono` 在 MI325X 上从 `M = 42` 扩到 `M = 96` 的编译记录为例（已启用 `M > 48` 布局压缩，来源：`mono_compiler_resources.csv`）：

| `M` | `SeamLds`（公式） | `MoeLds`（公式） | 实际编译 `K2 lds_bytes` | 主导分支 |
|---:|---:|---:|---:|---|
| 42 | 55,552 B | **64,224 B** | **64,224 B** | `MoeLds` |
| 64 | 53,248 B | **65,376 B** | **65,376 B** | `MoeLds` |
| 80 | 59,392 B | **64,256 B** | **64,256 B** | `MoeLds` |
| **96** | **65,536 B** | **65,536 B** | **65,536 B** | **两者打平，顶满 64 KiB** |
| 97（推算） | 65,920 B | 66,048 B | —（超 64 KiB） | **两者均溢出** |

这张表直观说明：不能凭直觉只盯某一个分支（在 `M = 42..80` 时 `MoeLds` 反而大于 `SeamLds`，`M = 96` 时两者同时顶满上限）；而另外两个分支 `SplitLds`、`GemvLds` 从未顶高编译后的 `lds_bytes`，证明它们在该范围内始终 `≤ max(SeamLds, MoeLds)`。

---

## 4. 跨卡通信：直写 `Peer Memory` 替代独立集合通信

在传统推理框架里，每张卡算完 `O-proj` 或 `MoE down` 局部和后会退出计算 kernel，再启动一次独立的 `RCCL / NCCL All-Reduce`。但多卡服务器 GPU 之间通常有高速点对点直连（NVIDIA 的 `NVLink`，AMD 的 `XGMI / Infinity Fabric`）。

以本文实测机器 `mi325-1` 的 `amd-smi topology` 为例：
- 8 张 MI325X 为 **1-hop 全互联 `XGMI`**（完全不走 PCIe）；
- 单条链路 **64 GB/s 单向 / 128 GB/s 双向**，每卡 7 条直连链路合计 **896 GB/s 双向互联带宽**；
- 硬件表显示全互联均支持**缓存一致性**（`C`）与跨卡 **32/64-bit 原子操作**（`64,32`）。

`RCCL` 底层走的也是这根 `XGMI` 线，多出来的延迟来自**独立启动通信 kernel、协议握手以及额外的 HBM 读写**。而 **Peer Memory（P2P 对等显存）** 机制在初始化时把对端 GPU 的 HBM 地址映射进本卡虚拟地址空间——计算 kernel 在 `O-proj` 与 `down` 末尾直接用 **`system-scope` 写指令**（告诉内存子系统穿透本地缓存，直接推送跨卡）把局部和写入全部 4 张卡的 HBM，紧接着下一个阶段就在本地把 4 份局部和相加。

### 如何防止快卡提前覆写慢卡还没读完的 Peer Buffer？

仅靠本卡末尾递增 `epoch` 并不足以保证跨卡安全。完整的防覆写机制依赖三件事同时成立（也是所有 P2P kernel 常用的双缓冲模式）：
1. **奇偶双缓冲（`parity = e % 2`）**：第 `e` 层写 `parity = 0` 的槽位，第 `e + 1` 层写 `parity = 1` 的槽位，避免相邻两层踩同一块地址；
2. **各卡执行相同的 `launch` 序列**：确保 4 张卡的 `epoch e` 始终一致，且每份写入都带单调递增版本号（如 `2e + 2`）；
3. **隐式栅栏**：每层两次 `All-Reduce` 都要求本卡**收齐全部 4 张卡的局部和**才能继续往后算——只要还有任何一张卡卡在第 `e` 层读取 `parity = 0`，别的卡就不可能跑完第 `e + 1` 层再进入第 `e + 2` 层去覆写 `parity = 0`。

---

## 5. 小矩阵乘为什么要在片上共享内存做 Split-K `reduction`

常见的困惑是：“大 GEMM 都在寄存器里累加完直接写输出，怎么 megakernel 的 LDS 里老有一个巨大的 `red`（reduction）缓冲？”

原因是 **矩阵太小，沿输出维分不出足够的并行度给所有 wave**。以 `mono` `FFN Seam` 中计算 24 个门控的投影为例，单次矩阵乘形状只有 **`[24, 128] × [n, 128]^T → [24, n]`**（`n ≤ 6`）。

在 MI325X（cdna3）上：
- 每条 `MFMA 16×16×4` 指令覆盖 `16×16` 输出块，因此 24 行输出总共只需要 **`h = 2` 个 tile**；
- 每个 CU 有 **4 个 SIMD**（每 SIMD 最多 8 个 wave，共 32 个），`mono` 固定每 CTA `8 waves` 正好均摊为 **每 SIMD 2 个 wave**；
- 为了不让 6 个 wave 闲着，实现只能沿累加维 **`K = 128` 切 8 段**（Split-K，每 wave 算 16）。

但这 8 个 wave 分布在 4 个不同的 SIMD 上，读不到彼此的寄存器（VGPR）。每个 `16×16` tile 的 256 个 FP32 输出由 64 个 lane 均分（每 lane 4 个），所以 8 个 wave 只能先把各自的部分和写入片上 LDS 的 **`red[8][2][64][4]`**（`8 × 2 × 64 × 4 × 4 B = 16,384 B`），过一次 `gpu.barrier()` 后再汇总相加。

> **通用规律**：只要在常驻 kernel 里碰上“输出 tile 少于 wave 数”的小矩阵乘（如 MoE `ug` 或 `seam` 投影），通常都要靠 Split-K + 片上 LDS `red` 缓冲把所有 wave 拉起来并行；代价是 `red` 会直接挤占本就紧张的 64 KiB LDS。

---

## 6. 工程边界与取舍：什么时候不该写整层 Megakernel

Persistent Megakernel 并不是银弹，它把多个独立算子强绑在一起后，会引入显而易见的工程代价：
- **硬件与编译约束收紧**：单个 kernel 的寄存器活跃集极易膨胀引发 VGPR spill，且必须同时塞进 `grid ≤ CU 数` 与 `LDS ≤ 64 KiB`（这也是 `mono` 原版被卡在 `M ≤ 42` 的根因）；
- **边界维护成本高**：每当模型多一个可选模块或换一种量化格式，都可能要重切 `K1/K2` 或重排 LDS `union`；
- **收益区间集中在小 `M` Decode**：一旦进入 Prefill 或大 batch 计算受限区间，kernel launch 和协议握手的占比自然下降，普通分立 kernel 反而更好调度、更好调优。

因此，如果目标只是拿走**通信侧的大头收益**而不想背整层 Megakernel 的维护包袱，一条更轻量的实用路线是：**保留常规计算算子，只把通用 RCCL/NCCL 换成 P2P Custom All-Reduce，并顺手融掉紧随其后的残差相加与 RMSNorm**。整层 Persistent Megakernel 更适合部署量大、延迟敏感且硬件拓扑固定的旗舰模型甜点区。

---

## 下一步：看懂具体项目 `mono` 的 M96 扩展

有了本文的 5 块积木（气泡消除、`mailbox` 自旋与死锁、`union` `max` 规则、P2P `Peer Memory`、Split-K `red`），再去读 `llm-inference-opt/projects/mono-decode-m96/` 就非常顺畅了——仓库只保留本项目真正依赖的事实：
- 上游 `mono` 的具体任务切分（`shared` 36 任务/tile、`ug` 动态队列、`down` 320 任务与双 slot）与双份权重（`Dual Weights`）；
- 本人改动：如何把 batch size 上限从 **`M ≤ 42` 扩到 `M ≤ 96`（`SDL304`）** 并在 Decode-only 节点释放 `93.23 GiB/卡` 原始权重。
