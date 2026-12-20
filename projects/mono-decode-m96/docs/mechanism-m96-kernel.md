# Persistent Decode Megakernel（mono）机制与 M≤96 扩展详解

**适用平台**：AMD MI325X（gfx942，304 CU，每 CU 64 KiB LDS，每 CTA 512 threads / 8 waves），TP4，最终实现 `SDL304`（在 `M > 80` 时启用 304 CTA 与双份 down slot 的版本）。

> **阅读边界**：**第 1 节**介绍上游原版 `mono`（`Stock M42`）自身的执行结构、任务切分与两道瓶颈，**非本人改动**；**第 2–6 节**按因果顺序展开本人如何把 batch size 上限扩展至 `M ≤ 96`，并在 Decode-only 节点上释放原始权重。端到端服务、精度验证与 K2 硬件剖析见 [实测与底层剖析](evaluation-and-profiling.md)；修改后的 9 个核心文件位于 [`src/amd/`](../src/amd/)，完整 diff 见 [`patches/mono-m42-to-m96.patch`](../patches/mono-m42-to-m96.patch)。
>
> *通用前置概念（`DeepSeek-V4.1-Flash` 四路 `mHC` 残差、`Seam`、TP4 矩阵切分，以及 Persistent Megakernel 的气泡消除、`mailbox` 自旋、`grid ≤ 304` 死锁前提与 P2P 显存访问）不在本文展开科普。*

---

## 1. 上游原版 `mono` 的执行结构、形状切分与两道瓶颈（非本人改动）

### 1.1 `K1 / K2` 划分与 `MoE` 并行数据流

`DeepSeek-V4.1-Flash` 单层隐藏维为 `H = 5120`，包含 1 个 shared expert 与 384 个路由专家（top-6 路由），每个专家的中间维都是 `I = 2304`。在 TP4 下，每张卡持有全部专家但只切分中间维，即每卡中间维 `576 = 2304 / 4`。

`mono` 用 FlyDSL 把单个 decoder layer 收进 **2 个先后启动的常驻 GPU persistent kernel（`K1` 与 `K2`）**。计算到 `O-proj` 和 `down` 末尾时，kernel 直接把本卡算出的 `[M, 5120]` 局部和写进 4 张卡的 **peer memory**（其他 TP 卡映射进本卡地址空间的显存），省掉两次独立的 RCCL `All-Reduce`（核心拼装见 [`layer.py` L1–L15](../src/amd/mono/layer.py#L1-L15)）：

```text
Residual / mHC input (from previous layer)
  |
  v
+-------------------------------------------------------------------------+
| K1 (Stock: 256 CTAs, 512 threads / 8 waves per CTA)                     |
|   1. Attention seam : mHC fold + Sinkhorn gate + RMSNorm -> MXFP8       |
|   2. Attention front: QKV proj + RoPE + KV write + key table build      |
+-------------------------------------------------------------------------+
  |  (optional non-fused ops: compressor / indexer / CPU-offloaded Engram)
  v
+-------------------------------------------------------------------------+
| K2 (Stock: 256 CTAs, 512 threads / 8 waves per CTA)                     |
|   1. Attention back : Flash-Decoding (split/combine) + wo_a/wo_b -> peer|
|   2. FFN seam       : sum 4-rank ATTN (All-Reduce #1) + mHC + RMSNorm   |
|   3. MoE (7 stages) : xq -> router/route -> shared -> ug -> down ->     |
|                       peer FFN partial -> reduce (All-Reduce #2)        |
+-------------------------------------------------------------------------+
  |
  v
Next decoder layer input
```

*(注：`Attention seam` 与 `FFN seam` 是衔接 4 路 `mHC` 残差与单路子层主线的融合层，输出归一化激活；`key table` 是本 token 需要读取的压缩 KV 索引表；`wo_a / wo_b` 是两段式 `O-proj`。当某一层的 Attention 主体与 `O-proj` 由 vLLM 常规算子执行时，`mono` 走独立的 **FFN-only 入口** `build_mono_ffn`：跳过 K2 里的 `Attention back`，只用 `seam.stage_push` 把本卡算好的 `O-proj` 局部和推送到 4 张卡 peer memory，再接进同一套 `FFN seam` 与 MoE。)*

进入 K2 内的 MoE 后，执行顺序并非单线串联。先跑完三个前置小阶段（总览见 [`moe.py` L15–L44](../src/amd/mono/stages/moe.py#L15-L44)）：
- **`xq`**：把归一化输入 `x_norm2 [M, 5120]` 分别量化为两份 8-bit 激活：给 shared expert 用的 `X8`（FP8），以及给路由专家用的 `X8R`（MXFP8）。二者分开量化，是因为计算缩放系数时绝对值最大值（`amax`）的下限不同（分别为 `1e-4` 与 `1e-10`）。
- **`router`**：TP4 下 router 权重每卡完整复制，通过 BF16 GEMV `[M, 5120] × [384, 5120]^T` 计算每个 token 对 384 个专家的打分（沿 K 维切 4 份做 `split-K`）。
- **`route`**：汇总打分后为每个 token 选出 Top-6 专家，得到总计 **`P = 6M` 个选中项**（`picks`）以及去重后的**活跃专家集合 `U`**（未被任何 token 选中的专家直接跳过）。

随后进入 **`shared`、`ug`、`down` 三个主计算阶段**。注意 **`shared` 和 `ug` 只是数据依赖上并列**（谁也不读谁的输出，都读 `x_norm2`、都喂给 `down`）；在 **CTA 上它们按时间先后接力，复用同一批 256 / 304 个 CTA**（所有 CTA 先跑 `shared`，谁先空出来谁就接着进 `ug`，中间没有全局跨 CTA barrier）：

```text
                       x_norm2 [M, 5120] (after xq)
                                    |
                 +------------------+------------------+
                 | X8 (FP8)                            | X8R (MXFP8)
                 v                                     v
+----------------------------------+    +----------------------------------+
| (1) shared (1 shared expert)     |    | (2) ug (active routed experts U) |
|     [M, 5120] x [576, 5120]^T    |    |     [1..6, 5120] x [576, 5120]^T |
|     BM=6, BN=16 -> 36 tasks/tile |    |     BN=64 -> 9 tasks (576/64)    |
|     out: SMQ / SMC (FP8)         |    |     out: MID (MXFP8) + flag ugf  |
+----------------------------------+    +----------------------------------+
                 | (same 256/304 CTAs: shared -> ug)   |
                 +------------------+------------------+
                                    |
                                    v
          +---------------------------------------------------+
          | (3) down (shared + top-6 routed down_proj)        |
          |     [M, 576] x [5120, 576]^T -> [M, 5120]         |
          |     BN=16 -> 5120 / 16 = 320 tasks (2 slots/CTA)  |
          |     write 4-rank peer -> reduce (All-Reduce #2)   |
          +---------------------------------------------------+
```

*(源码里的几个短变量名：`SMID / SMQ / SMC` 是 shared 专家的全局中间缓冲 / 量化后 FP8 数据 / 缩放系数；`MID / ugf / ugq` 是路由专家的 MXFP8 中间缓冲 / 通知 `down` 的完成标记 / `ug` 动态任务队列。)*

这三个阶段的任务切分，直接引出了后续 M96 改动的全部约束：

- **`shared`（CTA 级二维分块：`36` 个任务 / token tile）**：在 TP4 已把权重切到每卡 `[576, 5120]` 之后，单卡内部把输出矩阵 `[M, 576]` 切成小方块分发给各个 CTA。沿 token 维 `M` 每 **`6` 行**切一块（`TILE = 6`），沿输出维 `N = 576` 每 **`16` 列**切一块（`ROWS = 16`，对齐 gfx942 `MFMA` 的 `16×16` 输出宽）。**`BM / BN` 决定切出多少个 CTA 任务；`K = 5120` 不会拆给多个 CTA，而是在单个 CTA 内以 `BK = 32` 循环完**（gfx942 上 FP8 `MFMA` 指令形状为 **`16 × 16 × 32`**，不是 `16 × 16 × 16`）：

```text
Shared Output on ONE GPU: [M, 576]  (BM x BN = 6 x 16 per CTA task)
               N = 576 (36 tasks, each BN = 16 cols)
               0..15  16..31  32..47  ...  560..575
             +------+-------+-------+-----+--------+
M:   0.. 5   |  t0  |  t1   |  t2   | ... |  t35   |  tile 0 (6 tokens)
M:   6..11   | t36  | t37   | t38   | ... |  t71   |  tile 1 (6 tokens)
...          | ...  |  ...  |  ...  | ... |  ...   |
M:  36..41   | t216 | t217  | t218  | ... |  t251  |  tile 6 (6 tokens)
             +------+-------+-------+-----+--------+
```

  单个 `shared` 任务同时算对应 16 列的 `gate` 和 `up`，算完就地在寄存器里做 `SiLU(gate) * up`。因为下游 FP8 量化要求每 **`32`** 个元素共用 1 个 scale，相邻两个任务里，后半段会等前半段把 `16` 个结果写进 `SMID`，与自己留在 LDS `pair` 里的 `16` 个拼成 `32` 个完成量化，写回 `SMQ / SMC`，省得 `down` 阶段重复量化（[`moe.py` L641–L700](../src/amd/mono/stages/moe.py#L641-L700)）。

- **`ug`（路由专家的 `up + gate`）**：只计算活跃专家集合 `U`（某个活跃专家的选中项超过 6 个时，按每 `TILE = 6` 个切成多个 `pick tile`）。**CTA 级**沿输出维 `N = 576` 按 **`BN = 64`** 切分（`576 / 64 = 9` 个任务/专家 tile），并把这 `64` 列对应的 `gate` 和 `up` 放进**同一个 CTA 任务**里算，算完就能直接在寄存器里做 `SiLU(gate) * up` 并量化写回显存 `MID`（不用写回 LDS）。**CTA 内部**，`8` 个 wave 这样分工（源码见 [`moe.py` L985–L1165](../src/amd/mono/stages/moe.py#L985-L1165)）：

```text
Level 1: One active routed expert (after TP4: W_gate, W_up each [576, 5120])
         Same output cols cut by BN=64 -> 9 CTA tasks (576 / 64 = 9)

  Output N:     0..63   | 64..127 | 128..191 | ... | 512..575
              +---------+---------+----------+-----+----------+
  W_gate rows |  0..63  | 64..127 | 128..191 | ... | 512..575 |
  W_up   rows |  0..63  | 64..127 | 128..191 | ... | 512..575 |  (paired)
              +---------+---------+----------+-----+----------+
              | task 0  | task 1  |  task 2  | ... |  task 8  |  (9 CTA tasks)
              +---------+---------+----------+-----+----------+
                   |
                   v  zoom into task 0 (64 gate + 64 up rows, full K = 5120)

Level 2: Inside task 0 -> 8 waves in a 2 x 4 grid (K-half x 16-col slice)

                    N=0..15     N=16..31    N=32..47    N=48..63
                    (16g+16u)   (16g+16u)   (16g+16u)   (16g+16u)
                  +-----------+-----------+-----------+-----------+
  K half 0 (2560) |  wave 0   |  wave 1   |  wave 4   |  wave 5   |
  K half 1 (2560) |  wave 2   |  wave 3   |  wave 6   |  wave 7   |
                  +-----------+-----------+-----------+-----------+

  1. Each wave loops K/2=2560 (BK=32) in VGPRs -> writes once to LDS `red`
  2. gpu.barrier() -> add top+bottom waves -> SiLU(gate)*up -> quant -> `MID`
```

  *(图中注记：`16g+16u` 指该 wave 同时算同一批 `16` 个输出列的 `gate` 行与 `up` 行，物理权重 `w13` 按每 16 行交错存放；`K half 0 / 1` 是把 `K = 5120` 按每 1024 维交错拆给上下两行 wave：第 0、2 块及第 4 块前半共 2560 归 `K half 0`，第 1、3 块及第 4 块后半共 2560 归 `K half 1`，相加即完整 `5120`，见 [`ug_rounds`](../src/amd/mono/stages/moe.py#L775-L793)。)*

  当总任务数超过常驻 CTA 数 `blocks` 时，每个 CTA 先跑 1 个静态任务，结束后去动态队列 `ugq` 领取下一个剩余任务（先空出来的 CTA 多领），算完写 `MID` 并置位 `ugf` 通知 `down` 读取。

- **`down`（固定 `320` 个任务与双 slot）**：`down_proj`（TP4 后每卡 `[5120, 576]`）沿输出维 `5120` 按每 `16` 列切分，始终产生 **`5120 / 16 = 320`** 个任务，多于常驻 CTA 数（256 或 304）。因此让最先结束 `ug` 的前 `320 - blocks` 个 CTA 通过计数器 `dq` **多领 1 个任务**，在同一遍遍历里**一起处理 2 个任务**：因为它们乘的是同一份 **`576` 维中间激活 `MID`**（`ug` 的输出），代码**只读一遍 `MID`**，分别算完后存进 LDS 的**两套结果区（双 down slot）**，最后统一写出 4 卡 peer memory 并由 `reduce` 完成 `All-Reduce #2`（[`stage_down_942`](../src/amd/mono/stages/moe.py#L1560-L1601)）。

### 1.2 原版的两道瓶颈：为什么卡在 `M ≤ 42`，又为什么保留双份权重

1. **batch size 上限卡在 `M ≤ 42`**：由上面的 `shared` 棋盘格直接算出单步总任务数 `shared_units(M) = 36 × ceil(M / 6)`：

```text
shared_units(M) = 36 * ceil(M / 6)

M = 42:  36 *  7 = 252 <= 256 CTA           (stock 1-pass ceiling)
M = 43:  36 *  8 = 288 >  256 CTA           (overflows 1 pass -> fallback)
M = 80:  36 * 14 = 504 <= 2 * 256 = 512 CTA (2 passes on 256 CTA)
M = 96:  36 * 16 = 576 <= 2 * 304 = 608 CTA (2 passes on 304 CTA)
M = 97:  36 * 17 = 612 >  2 * 304 = 608 CTA (overflows 2 passes on 304 CTA)
```

   上游源码在 [`moe.py` L2152–L2157](../src/amd/mono/stages/moe.py#L2152-L2157) 中强制要求 `shared_units ≤ blocks`（单轮内每个 CTA 最多跑 1 个 `shared` 任务）。源码注释指出，如果改写成动态多轮循环，编译器难以把地址、权重预取和累加器的寄存器活跃区间压进单任务范围，在内核本就逼近 256 VGPR 上限时容易触发 VGPR spill（寄存器溢出到慢速显存）。

2. **显存被迫保留双份权重（`Dual Weights`）**：
   - **专供 `mono` 的副本**：gfx942 没有原生 FP4 矩阵指令，`mono` 在 K-loop 里用 FlyDSL 内联把 4-bit MXFP4 解包成 FP8，每 32 维 K 块以零累加器跑一次 `mfma_fp8` 后用 `fma` 乘回该块 scale（不调用 `aiter` 现成的 W4A8 算子，见 [`moe.py` L1278–L1291](../src/amd/mono/stages/moe.py#L1278-L1291)）。为此，加载期 `weights942.py` 会把路由专家权重重排成匹配解包顺序的 `fp4_tile_major` 布局，并去掉常规路径为对齐补的 padding（每卡中间维从 640 降回真实的 `576`）；同时为让 Attention 与 shared expert 也走 FP8 MFMA，额外构建一份 gfx942 原生 **FNUZ FP8** 副本。
   - **无法释放的原权重**：**Prefill 阶段**以及 Decode 在 **`M > 42` 触发 fallback** 时，仍走默认非融合路径读取原始权重。TP4 实测中，仅保留原权重的 `No Mono` 模型占用 `96.30 GiB/卡`（可用 KV Cache `122.51 GiB/卡`）；同时保留双份权重后模型占用增至 **`165.81 GiB/卡`**（可用 KV Cache 降至 **`53.24 GiB/卡`**）。

要把上限从 `M ≤ 42` 扩到 `M ≤ 96` 并解锁原权重释放，最直接的思路是把 `shared` 改成两轮调度，并在高 `M` 时把 K2 扩到 MI325X 满卡 `304 CTA`。但实际提高 `M` 时立刻遇到三道约束：**64 KiB LDS 硬件上限**、**高 `M` 寄存器活跃集膨胀**，以及 **`K1 / K2` 不同的 CTA 分工与同步缓冲扩展**。下面依次展开最终版 `SDL304` 的解法。

---

## 2. 64 KiB LDS 布局与分阶段复用

在 K2 内，4 个主要阶段各有一份片上共享内存（LDS）结构体：`SplitLds`（`Flash-Decoding`）、`GemvLds`（`wo_a / wo_b`）、`SeamLds`（`FFN seam`）和 `MoeLds`（MoE）。由于同一个 CTA 按先后顺序执行这 4 个阶段、生命周期互不重叠，[`layer.py` L700–L705](../src/amd/mono/layer.py#L700-L705) 把它们放进同一个 `@fx.union`（类似 C 语言的 `union`，从地址 `0` 开始分时复用同一块空间）。最终占用取四者最大值，并按 **实际编译结果 `lds_bytes`** 与 65,536 B 比对（每个字段按 16 B 边界对齐）：

`K2 LDS = max(SplitLds, GemvLds, SeamLds, MoeLds) ≤ 65,536 B (64 KiB)`

对照 `tools/inspect-resources.py` 与实际编译记录 [`mono_compiler_resources.csv`](../results/mono_compiler_resources.csv)：启用本节压缩后，`M = 42 / 64 / 80` 下编译出的 `K2 lds_bytes` 分别是 `64,224 / 65,376 / 64,256 B`，均精确等于 `MoeLds`（大于同期 `SeamLds` 的 `55,552 / 53,248 / 59,392 B`）；到 `M = 96` 时，`SeamLds` 和 `MoeLds` **双双正好等于 `65,536 B`**，实际编译结果也恰为 `65,536 B`。这也直接说明 `SplitLds` 和 `GemvLds` 在该范围内始终未超过 `max(SeamLds, MoeLds)`，因此只需改动 **`SeamLds`** 与 **`MoeLds`** 两个分支。

改动遵循同一条原则：**只压缩在原始计算中已完成 BF16 舍入的暂存数组，所有有效列仍保留 FP32 累加，保证数值逐位一致。**

### 2.1 `K2 Seam`：把 `rl` 改存 BF16，M96 正好用满 65,536 B

K2/FFN 的 `Seam` 共享内存结构体 `_seam_lds(M)` 位于 [`layer.py`](../src/amd/mono/layer.py#L520-L532)，每个 CTA 负责隐藏维 32 列 × 4 路残差 = `128` 列（`COLS = 32`、`KT = 128`、`MIX = 24`、`WAVES = 8`）。原版把残差暂存 `rl` 存为 FP32（`512M` B），在 `M > 48` 时即超出 64 KiB LDS。

核对 [`seam.py`](../src/amd/mono/stages/seam.py#L147-L175) 可以把“输入格式、计算类型、存储容器”区分开：显存中的旧残差 `res_in` 与待合并输出 `pend` 本身就是 **BF16**（读入时转 FP32），门控权重 `comb_in / post_in / pre_in` 是 **FP32**；新残差 `R_new` 在 **FP32 寄存器**中算出后，为对齐上游 ROCm 算子库 `aiter` 和 BF16 显存输出，写入前已经做了 `bf16_round`（低 16 位尾数全为 0）。原版只是为了省去读回时的类型转换，直接用 **FP32 容器**存放这些 BF16 精度的值，白白多占一倍空间。

因此本次改动在 `M > 48` 时把 `rl` 改为 **BF16 容器**（`256M` B），读回时再转 FP32 参与后续计算，数值逐位一致：

| 数组 | 用途 | 元素与存储类型 | `M > 48` 字节公式 | M96 字节数 |
|---|---|---|---:|---:|
| `red` | 8 个 wave 做 Split-K 累加的缓冲 | `8 × 2 × 64 × 4` 个 FP32 | `16,384` | 16,384 |
| `rl` | 4 路新残差 `R_new`（**本次改动**） | `M × 128` 个 BF16（原版 FP32） | `256M` | 24,576 |
| `fl` | 24 维门控投影的权重切片 `hc_fn` | `24 × 128` 个 FP32 | `12,288` | 12,288 |
| `pl` | 待折叠的单路增量 `attn_out` | `M × 32` 个 FP32 | `128M` | 12,288 |
| **合计** | 各数组均按 16 B 对齐 | — | `28,672 + 384M` | **65,536** |

`M = 96` 正好用满 65,536 B；若推到 `M = 97`，仅 `K2 Seam` 就需要 `65,920 B`，直接超出硬件 64 KiB 上限。`K1 Seam` 不含 `pl`，在 `M = 96` 占 `53,248 B`（实际编译值同样是 `53,248 B`），高于 K1 的 `Attention front` 分支。

### 2.2 `MoE Stage`：裁剪 `red` 无效列、分阶段复用与 `sdl` 改存 BF16

接下来看 `M = 96` 下同样顶满 65,536 B 的 `MoeLds`（gfx942、TP4、384 专家、top-6、`timeline = False`，定义见 [`moe.py`](../src/amd/mono/stages/moe.py#L1995-L2065)）：

```text
Offset (B)  Size (B)   Member    Lifetime / Reuse across MoE phases
----------  --------   ------    -----------------------------------------------------
     0        8,192    red       [load_route]  64w prefix + 3*384w bitmap + 384w slots
                                               (1,600 <= 2,048 words) -- CTA barrier!
                                 [router/sh.]  2,048w FP32 reduction
                                 [routed UG]   1,536w FP32 (6 valid cols, drop 10 pad)
 8,192        9,808    tab       [all phases]  raw route + union (Int32) +
                                               compact order/first/tile_* (Int16 pairs)
18,000          384    pair      [shared/down] 6 * 16 FP32 token-tile scratch
18,384       47,136    stage     Union across non-overlapping phases:
                                   - shared/UG input tile : 34,752 B (x8 + x8_scale)
                                   - down workspace       : 47,136 B =
                                       4,128 B (shared input tile + bank-conflict pad)
                                     + 36,864 B (2-slot routed contrib, 384M, stock BF16)
                                     +  6,144 B (2-slot shared-down sdl, 64M, new BF16)
65,520            8    tls       1 * Int64 placeholder (timeline=False)
65,528            8    (pad)     16 B struct tail alignment
----------  --------   ------    -----------------------------------------------------
Total:       65,536 B  (exact 64 KiB ceiling)
```

其中四处设计分别区分了上游已有结构与本次新增改动：

1. **裁剪 `ug` reduction 无效列（本次新增，`M > 64`）**：原版 `red` 占 `16,384 B`（4,096 个 FP32），包含 `16` 个 MFMA 输出槽位（8 个 wave × 每 wave 2 个 tile），每个槽位按 `16×16` 输出分布在 64 个 lane 上保存 **`[4 行组][16 token 列][4 个 FP32/lane]`** = `256` 个 FP32。但 gfx942 的 token tile 有效宽度只有 `TILE = 6`，后 10 列并不写入 `MID`。因此 `M > 64` 时只保留 `lane % 16 < 6` 的 6 列有效数据，将每个槽位从 `[4][16][4]` 压成 `[4][6][4]`（共 `16 × 96 = 1,536` 个 FP32）。它与 `router / shared` GEMV 所需的 `2,048` 个 FP32 分阶段复用，取最大值 `max(2,048, 1,536) = 2,048 words`，让 `red` 整体砍半为 **8,192 B**，同时所有有效列仍为 FP32 累加、逐位一致（[`moe.py` diff](../patches/mono-m42-to-m96.patch#L659-L691)）。
2. **`stage` 按生命周期复用（沿用上游 `@fx.union`，本次仅重算 `down workspace` 大小）**：`shared / ug` 的输入激活 tile（`34,752 B`）只在算完 `gate/up` 前有效，进入 `down` 阶段后整块 `stage` 全部交给 `down workspace`。
3. **把 shared 暂存 `sdl` 改存 BF16（本次新增，`M > 48`）**：按 [§1.1](#11-k1--k2-划分与-moe-并行数据流) 所述，为了在 288 / 304 CTA 上合并跑完 320 个 `down` 任务，`down workspace` 需要保留两套槽位：路由专家局部贡献 `contrib` 和 shared expert `down` 暂存 `sdl`。其中 `contrib` 在上游原版 gfx942 中**已经**每 32-bit word 打包 2 个 BF16（`2 × 6M × 8 words = 384M` B，见 [`mono-m42-to-m96.patch` L737](../patches/mono-m42-to-m96.patch#L737)）；但原版 `sdl` 仍把做完 `bf16_round` 的结果放进 32-bit 容器里（低 16 位尾数已全为 0，`128M` B）。本次在 `M > 48` 时新增 `sdl16` 视图改存 BF16（`64M` B），在 `M = 96` 省下 `6,144 B`，让双 slot 的 `down workspace` 正好收在 `4,128 + 448 × 96 = 47,136 B`（[`moe.py` diff](../patches/mono-m42-to-m96.patch#L697-L712)）。
4. **给路由表 `tab` 只剩 `9,808 B`**：即使砍半 `red` 并压掉 `sdl`，`M = 96` 下 `red (8,192) + pair (384) + stage (47,136) + tls/pad (16)` 已占去 **55,728 B**，留给路由表 `tab` 的空间只剩 **`9,808 B`**（2,452 个 32-bit word）。要保住双 down slot，就必须把 `tab` 压进这个预算，这直接引出第 3 节。

---

## 3. 紧凑路由表：借用空闲 `red` 与 Int16 压缩

在 `M = 96`、top-6 路由下，单步共有 `P = 6M = 576` 个选中项（`picks`），活跃专家并集上限为 `U = min(P, 384) = 384`。按每个活跃专家每 `TILE = 6` 个 picks 切成一个 `pick tile`：每个专家最多多出 1 个不满 6 的尾块（最多 `U` 个），加上全部整块（不超过 `floor(P / 6)`），且每块至少含 1 个 pick，因此最大 tile 数 `T = min(P, U + floor(P / 6)) = 480`。同时，用来记录“每个专家被 `M` 个 token 中哪几个选中”的位图，在 `M > 64` 时必须从 2 个 32-bit word 扩成 **3 个 32-bit word**（`mask_words = max(2, ceil(M / 32))`，覆盖 `M = 65..96`）。

原版把位图、临时表 `expert_slots`（记录 384 个专家各自落在活跃集 `U` 中的槽位号）、后续无人读取的 `pick → slot` 表，以及所有索引都按 Int32 放进 `tab`，在 `M = 80` 时就膨胀到了 `15,696 B`。[`moe_shape.py`](../src/amd/mono/stages/moe_shape.py#L148-L250) 与 [`moe.py`](../src/amd/mono/stages/moe.py#L481-L640) 通过两步将其无损压到 **`9,808 B`**：

1. **把短生命周期数组临时搬进空闲的 `red`**：专家位图（`3 × 384 = 1,152 words`）和 `expert_slots`（`384 words`）只在 `load_route` 建表阶段使用。此时 `ug` reduction 还没开始，`red`（2,048 words）除前 64 words 用于前缀和外全部空闲。因此将位图放在 `red + 64`，在 `compact_route`（`M > 80`）下将 `expert_slots` 紧接放在 `red + 64 + 1152`（合计 `1,600 ≤ 2,048 words`），并在 `load_route` 末尾过一次 CTA barrier 结束后再归还 `red`。
2. **删除无用表，并将 4 个小值域索引表按 Int16 成对打包**：删掉后续阶段不再读取的 `pick → slot` 表，保留原始路由（专家 ID 与 FP32 权重）和活跃专家并集为 Int32。其余 4 个小范围索引表按每 word 两个 Int16 存放，写入时打包、读出后显式扩回 Int32：
   - `order`：重排后的 pick 编号；
   - `first`：每个活跃专家在 `order` 中的起始偏移；
   - `tile_first`：每个活跃专家在 tile 列表中的起始偏移；
   - `tile_slot`：每个 tile 所属的活跃专家槽位。

```text
M = 96 (P = 576, U = 384, max_tiles = 480), in 32-bit words:
  raw route + count + union : 2*P + 1 + U               = 1,537
  order  (P x Int16)        : ceil(576 / 2)             =   288  -> first0      = 1,825
  first  ((U+1) x Int16)    : ceil(385 / 2)             =   193  -> queue0      = 2,018
  ug queue counter          : 1                         =     1  -> tile_first0 = 2,019
  tile_first ((U+1) x Int16): ceil(385 / 2)             =   193  -> tile_slot0  = 2,212
  tile_slot  (T x Int16)    : ceil(480 / 2)             =   240  -> tab_words   = 2,452
                                                        2,452 * 4 = 9,808 B (exact fit!)
```

值域核验：四张压缩表的最大正值分别是 `order < 576`、`first ≤ 576`、`tile_first ≤ 480`、`tile_slot < 384`，全部远低于有符号 Int16 上限 `32,767`，不会溢出，也不会与 `-1` 等占位值冲突。

---

## 4. 避免寄存器 Spill、两轮调度与布局上限

LDS 装下（并保住双 down slot）之后，下一个约束来自 **LLVM 寄存器分配**。在每 CTA `512 threads（8 waves）` 与 64 KiB LDS 下，每个 CU 只驻留 1 个 CTA（gfx942 每 CU 最多驻留 32 waves，理论 occupancy 为 `8 / 32 = 25%`）。同时每个 lane 最多只有 `256` 个 VGPR，一旦寄存器活跃集过大，就会触发 VGPR spill 并写入慢速 scratch 内存。通过以下三项措施，M96 K2 编译后稳定在 **213 个 VGPR、0 VGPR spill、0 B/lane scratch**：

1. **两轮显式调用替代 `shared` 动态循环**（[`moe.py` diff](../patches/mono-m42-to-m96.patch#L618-L637)）：当 `shared_units > blocks` 时，不写 `for/while` 动态循环，而是显式调用两次 `stage_shared_unit_942(c, unit)` 与 `stage_shared_unit_942(c, unit + blocks)`，并在第一轮末尾过 CTA barrier 后再进第二轮，避免编译器把两轮的 tile 地址与权重预取挤进同一段寄存器活跃区间。
2. **用 `slice_rounds_fresh` 与 `fresh(tid)` 阻断跨批次地址合并**（[`seam.py` diff](../patches/mono-m42-to-m96.patch#L1086-L1170)）：`M > 64` 时，Seam 的 `stage_slice`、`stage_reduce` 和 `stage_push` 行数增多，LLVM 默认的公共子表达式消除（CSE）会把所有预取批次共用的地址偏移提成贯穿整段循环的长生命周期 VGPR，直接诱发 spill。将 `batched_rounds` 换成 `slice_rounds_fresh`，并在每批开始时用 `fresh(tid)` 重新生成线程编号 `tid`，使地址合并被限制在单组 `batch = 4` 内，从而消除高 `M` Seam 阶段的 VGPR 膨胀（这也是中间版本 **`FRESH96`** 名称的由来）。
3. **从单 slot 演进到双 down slot 与 304 CTA**：

| 演进版本 | 核心改动 | K1 / 高 M K2 Grid |
|---|---|---|
| `Stock M42`（原版） | 准入 `M ≤ 42`，超过则 fallback 到默认非融合路径（`No Mono`） | 256 / 256 |
| `FRESH96` | 3-word 位图、裁剪 `red`、两轮显式 `shared`、`fresh(tid)` 防 spill；`M > 80` 退回单 down slot | 256 / 288 |
| `SDL288` | 新增 `M > 80` Int16 紧凑路由 + 借用 `red` 放 `expert_slots`，恢复双 down slot | 256 / 288 |
| **`SDL304`（最终版）** | kernel 源码与 `SDL288` 完全一致，仅在 host 派发侧对 `M > 80` 启动 304 CTA | 256 / **304** |

### 为什么上限停在 M96（硬件限制 vs 实现约束）

运行无 GPU 布局模型 [`tools/inspect-resources.py --rows 42,80,96,97`](../tools/inspect-resources.py) 可核验各行数的空间与容量（表中 K1 / K2 任务放置约束的来源见 [§5.1](#51-为什么-k1-必须固定-256-cta不能和-k2-一起改-304)）：

| M | K2 Seam LDS (B) | MoE LDS (B) | Shared 任务 / 两轮容量 | K1 软件约束 (`160+2M ≤ 352`) | K2 软件约束 (`160+2M ≤ blocks+64`) |
|---:|---:|---:|---|---|---|
| 42 | 55,552 | 64,224 | 252 / 512（单轮可放） | 244 ≤ 352 | 244 ≤ 320 |
| 80 | 59,392 | 64,256 | 504 / 512 | 320 ≤ 352 | 320 ≤ 320 |
| **96** | **65,536** | **65,536** | **576 / 608** | **352 ≤ 352** | **352 ≤ 368** |
| 97（外推） | 65,920（超 64 KiB） | 66,048（超 64 KiB） | 612 / 608（超两轮） | 354 > 352（超约束） | 354 ≤ 368 |

这里需要如实区分两类限制：
- **硬件限制**：gfx942 单 CU **64 KiB（65,536 B）LDS** 与 MI325X **304 CU** 物理规模。在当前 `TILE = 6`、双 down slot 布局下，`M = 97` 的 `K2 Seam` 与 `MoE` 均超出 64 KiB LDS，且 `shared` 任务跳到 `612`，超出 304 CU 两轮 `608` 的物理容量。
- **实现约束**：表中的 K1 约束 `160 + 2M ≤ 352`（[`layer.py` L247](../src/amd/mono/layer.py#L247)）是固定 `K1 = 256 CTA` 后的软件断言（见 §5.1），并非硅片硬件限制。若未来要继续支持 `M > 96`，须放弃当前的 6 行 tile 或改为三轮调度并重做 LDS 布局。

---

## 5. K1 / K2 任务放置隔离与三层同步协议

### 5.1 为什么 K1 必须固定 256 CTA，不能和 K2 一起改 304

上游 `mono` 对各阶段采用静态循环偏移 [`first_task(bid, base, blocks) = (bid - base % blocks + blocks) % blocks`](../src/amd/mono/common/plan.py#L32-L36) 分配初始任务（如 `NORM0 = 160`、`GATE0 = 160 + M`），避免相邻阶段的起始任务都挤在低编号 CTA 上。K1 包含 `160` 个 `slice` 任务（按隐藏维 32 列切分）、`M` 个 `norm` 任务和 `M` 个 `gate` 任务，且下游 `QKV` 投影相关任务（`wqkv / wqb`）的映射依赖上游按 256 CTA 设计的固定分工。如果把 K1 一并改成 304 CTA，就会破坏既有任务映射；而在保持 `K1 = 256` 下：
- 当 `M ≤ 96` 时，`160 + M ≤ 256`，全部 `norm` 任务恰好落在 CTA `160..255` 上，不会回绕到正在执行 `slice` 的 CTA `0..159`；只有超出 256 的 `gate` 任务会回绕到 `slice` CTA 上，且在对应 `slice` 完成后才执行。
- 一旦 `M = 97`，第 97 个 `norm` 任务就会回绕落到 CTA `0` 上，与 `slice` 发生重叠。

因此最终实现保持 `K1 = 256`，仅在 `M > 80` 时通过派发策略类 `TargetGrid304` 将 K2/FFN 扩至 `304 CTA`，并在启动前校验 GPU CU 数 `≥ 304`（[`mono_decode.py` diff](../patches/mono-m42-to-m96.patch#L1200-L1220)）：

```text
K1 (fixed 256 CTA): 160 + 2M <= 256 + 96   (M = 96: 352 <= 352)
K2 (256 or 304 CTA): 160 + 2M <= blocks + 64
```

### 5.2 三层同步原语、奇偶双缓冲与诊断路径隔离

| 层次 | 同步原语 | 保证范围 |
|---|---|---|
| CTA 内 | `gpu.barrier()` + 非重叠 LDS 生命周期 | 同 CTA 内 8 个 wave 的 LDS 读写安全（如 `load_route` 归还 `red`） |
| 同卡跨 CTA | `s_waitcnt(vmcnt=0)` + 全局信箱（`CM_DEV` 绕过 L2，`tag = 2e+1 / 2e+2`）+ 同卡可见原子操作（`ugq / dq`） | 本卡上游写、下游读的数据可见性与动态任务互斥 |
| 跨 TP rank | 穿透缓存直写对端 GPU peer memory + 奇偶交替 epoch 双缓冲（`e % 2`） | 四卡间局部和发布与汇总顺序 |

跨卡奇偶双缓冲能防止快卡提前覆写未读数据，靠的是一条隐式栅栏（[`layer.py` L11–L14、L671–L678](../src/amd/mono/layer.py#L11-L14) · [`back.py` L801–L838](../src/amd/mono/attention/back.py#L801-L838)）：4 张卡执行完全相同的 K1 / K2 启动序列，各卡的层计数 `epoch e` 始终一致；而每层两次 `All-Reduce` 都要求本卡**收齐全部 4 张卡的局部和**才能继续。只要还有任何一张卡仍在读第 `e` 层（偶数槽位 `parity = 0`）的 peer 缓冲，其他卡就不可能先跑完第 `e + 1` 层（奇数槽位 `parity = 1`）并进入第 `e + 2` 层去覆写 `parity = 0`。每轮 K2 末尾通过 `epoch_begin / epoch_end` 确认本卡全部 CTA 完成后，由 CTA 0 清零超前 128 轮的旧 counter 槽位并递增 `epoch`。

[`runner.py`](../src/amd/mono/runner.py) 在 CUDA/HIP Graph capture 之前按 `MAX_TOKENS = 96` 与 `MAX_BLOCKS = 304` 预分配所有 `q / kt / klen / residual / peer / epoch` 缓冲（[`layer.py` diff](../patches/mono-m42-to-m96.patch#L176) 将 `EPOCH_COUNTERS` 同步按 `MAX_BLOCKS = 304` 对齐）。

此外，`M = 96` 下 `MoE LDS` 已正好用满 65,536 B，放不下内置的 `timeline` 时间戳记录结构体，因此 `SDL304` 在 `M > 80` 时显式拒绝 `timeline = True`（[`mono_decode.py` diff](../patches/mono-m42-to-m96.patch#L1209) 与 [`moe.py` diff](../patches/mono-m42-to-m96.patch#L720)）。后续剖析 K2 内部阶段耗时时，改由独立诊断路径让各 CTA 直接写全局内存时间戳（结果见 [实测与底层剖析 §4.1](evaluation-and-profiling.md#41-k2-内部阶段拆分编译资源与-rocprofv3-硬件计数器)）。

---

## 6. Decode-only 原权重释放与 fallback 断言

### 6.1 为什么扩展到 M≤96 后才能在 Decode-only 节点释放原始权重

如 [§1.2](#12-原版的两道瓶颈为什么卡在-m--42又为什么保留双份权重) 所述，gfx942 上 `mono` 在加载期会另建一套专用权重，而原始权重服务于 **Prefill** 和 **`M > 42` fallback** 两类路径：

- **Aggregated Serving**：同一实例必须处理 Prefill，无法释放原始权重，每卡模型常驻 **165.81 GiB**（`Dual Weights`），可用 KV Cache 仅剩 **53.24 GiB**。
- **Disaggregated Serving（Decode-only 节点）**：虽然不再处理 Prefill，但原版 `Stock M42` 在 `M > 42` 时仍会 fallback 读取原始权重，依然无法释放。只有将上限扩展到 `M ≤ 96` 并配以 `max_num_seqs ≤ 96` 后，全部 decode step 才能 100% 命中 `mono`、不再触发 fallback，原始权重在启动显存探测完成后就不再被任何算子读取。

### 6.2 无共享存储校验、显存回收与 fallback 断言设计

去重逻辑独立封装在 [`src/dedup/mono_release.py`](../src/dedup/mono_release.py) 与 [`src/dedup/install_release.py`](../src/dedup/install_release.py) 中，不改动 `mono` kernel 本身，按四步执行：

1. **启动条件校验（[`install_release.py` L48–L55](../src/dedup/install_release.py#L48-L55)）**：仅在 Decode-only、关闭投机解码且由引擎自动核算 KV 显存时才允许启用；启动前校验以下 5 项条件，任一不满足直接报错退出：
   - 开启 `use_v2_model_runner`；
   - `max_num_seqs ≤ 96`；
   - `cudagraph_mode == FULL_DECODE_ONLY`；
   - `kv_cache_memory_bytes is None`（若显式指定 KV 字节数，释放出来的 93.23 GiB 不会自动计入 KV 预算，因此强制由引擎按释放后的空闲显存自动分配）；
   - `speculative_config is None`（关闭投机解码）。
2. **原生启动探测后再释放（[`install_release.py` L59–L90](../src/dedup/install_release.py#L59-L90)）**：vLLM 原生启动探测会用原权重跑一次混合/prefill 空跑以估算激活显存余量。待探测结束、KV Cache 分配前，调用 `release_model_originals` 回收原权重，再刷新 `model_memory_usage` 与 `profile_result.total_consumed`，让多出的 **93.23 GiB/卡**直接进入 KV Cache 预算；同时用包装钩子跳过后续会触发非融合路径的 `warmup_sizes` 与 JIT warmup。
3. **全 40 层无共享底层存储与弱引用失效校验（[`mono_release.py` L64–L186](../src/dedup/mono_release.py#L64-L186)）**：
   - 遍历全部 40 层，确认每层都是完整 384 专家 `fp8_ds_mla` Mono 层，收集 640 个待释放的原始存储项（每层 4 项路由权重/scale + 12 项 Dense BF16 权重/scale）；
   - 检查每个待释放 `UntypedStorage` 的底层地址 `_cdata`，确认它与全部 Mono 副本以及模型其余 `named_parameters` / `named_buffers` 均不共享底层存储（无别名）；
   - 置空原引用并执行 `gc.collect()` 与 `torch.cuda.empty_cache()` 后，确认 **640/640 个 `UntypedStorage` 的弱引用全部失效**且 `allocated_drop_bytes ≥ released_storage_bytes`，确保显存真实归还。
4. **fallback 入口断言与工程限制（[`install_release.py` L17–L37、L102–L103](../src/dedup/install_release.py#L17-L37)）**：
   - 在 `mono_decode.py` 的 `_skip` 和 `model.py` 的非融合解码/KV replay 入口注入断言：一旦 `originals_released == True`，任何意外滑入非融合路径的步都会立刻 `raise RuntimeError`，防止程序误走非融合路径后读到已释放的内存；
   - **已知工程约束**：加载与启动探测期仍需短暂峰值 **165.81 GiB/卡**来完成 `weights942` 构建；释放后不支持在线热更新权重（`reload_weights`，须重启进程）。
