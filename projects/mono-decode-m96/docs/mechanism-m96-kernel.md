# mono 的调度与 LDS 布局如何从 42 行扩到 96 行

在 4 张 MI325X 上以 TP4 运行 DeepSeek-V4.1-Flash 时，vLLM 原版 `mono` 每个 decode step 最多处理 42 行。计算 shared expert 的 gate/up 时，256 个 workgroup 里还有 4 个空闲；一旦增至 43 行，任务数立刻缺了 32 个，整个 step 只能回退到常规路径。

根源在于 shared 任务按每 6 行切分。前 42 行刚好排满，第 43 行却要再覆盖全部输出列。要让同一批 workgroup 承接更多任务，核心问题是两条：**哪些任务能交给同一个 workgroup 先后执行？哪些中间结果必须同时留在片上共享存储（LDS）里？**

第 1 节拆解上游 vLLM `df3bd094a` 的分工与 42 行上限，第 2–5 节推导如何把单步上限扩到 96 行，第 6 节说明专做 decode 的实例在什么条件下可以释放原始权重。端到端数据见[实测与正确性](evaluation-and-profiling.md)，各处代码位置汇总在文末[源码索引](#源码索引)。

---

## 1. 上游 mono 为什么只能处理 42 行

### 1.1 一层里的工作怎样分给两个 kernel

普通 decode step 中，每个请求贡献一个 token（占一行），Graph replay 会把输入补齐到已捕获的形状。下文用 `M` 表示补齐后交给 kernel 的行数，M96 即 `M = 96`。

本项目采用四卡张量并行（TP4），每张 MI325X（`gfx942`）对应一个 rank。开启 `--monokernel` 后，vLLM 用 FlyDSL 实现的常驻 decode megakernel（`mono`）把每层的主要计算拆成先后启动的 **K1** 和 **K2**。这里的“常驻”指同一批 workgroup（源码中写作 CTA）在一次 launch 内连续完成多个阶段；进入下一层时仍会重新 launch K1 和 K2。

![K1 准备 Query 并写 KV，部分层还需压缩或筛选 KV。K2 从注意力算到 MoE，完成两次跨卡求和。](figures/layer-launches.svg)

K1 负责注意力前的 `seam`（更新残差、计算混合系数与 RMSNorm）、QKV 投影、RoPE 和写 KV Cache。64 个 Query 头均分到四张卡，每卡 16 个；需要筛选或压缩历史 KV 的层会在两次 launch 之间执行外部模块。

K2 从读 KV、分段算注意力一直做到 MoE，中间包含两次 TP4 All-Reduce：

- **O-proj 与第一次 All-Reduce**：本卡 16 个头分为两组，每 8 个头的 `8 × 512 = 4096` 维先投影到 1024 维，拼成 2048 维后再做如下投影。四张卡各自算出全部 5120 列的 partial sum，逐元素相加得到完整 Attention 输出。

$$
[M,\, 2048] \times [5120,\, 2048]^{\mathsf{T}} \longrightarrow [M,\, 5120]
$$

- **FFN seam 与跨层传递**：模型的多路残差（mHC）为每个 token 保留 4 路完整的 `[M, 4, 5120]` 残差。K1 随激活一并传入每个 token 的 24 个混合系数，用途如下：

| 每个 token 的系数 | FFN seam 执行的计算 |
|---|---|
| 16 个（排成 `4 × 4` 矩阵） | 对旧的四路残差做加权混合，得到 4 个中间流 |
| 4 个（每路 1 个） | 将 Attention 输出按权重加回 4 个中间流，得到新残差 |
| 4 个（每路 1 个） | 将新残差加权合成一路并做 RMSNorm，生成 MoE 输入 `X` |

同一份新残差还要用来计算下一组 24 个系数，因此 K2 在第二次 All-Reduce 后会把 MoE 输出、新残差和系数一并交给下一层 K1。

<details>
<summary>哪些层会走不同的入口</summary>

每层入口会检查行数、本步是否只含 decode、执行模式（eager 或完整 Graph）以及 KV 索引等输入是否可用；任一条件不满足就 fallback 到常规路径。四个 rank 必须做出相同选择，否则进入 `mono` 的卡收不齐其他卡的 partial sum。

第一层用 embedding 初始化四路残差；带 Engram 的层在 K1 前已更新残差，K1 会跳过该步。若某层由常规算子完成注意力和 O-proj，独立的 FFN 入口会接收 O-proj 的 partial sum，直接从第一次 All-Reduce 往后执行，下文 MoE 调度同样适用。

</details>

### 1.2 shared expert 的 gate/up 怎样切分

FFN seam 输出 BF16 激活 `X`（形状 `[M, 5120]`），四张卡上内容完全相同。shared expert 处理全部 `M` 行；router 直接用 BF16 的 `X` 给 384 个 routed expert 打分，每行选出 top-6。

两类专家都先经 gate、up 把 5120 维投影到 2304 维，再经 SwiGLU 压回中间激活，最后由 down 投影回 5120 维。**TP4 切分的是中间维**：每张卡持有全部专家的权重分片，只算自己负责的 $`2304 / 4 = 576`$ 维。

![每卡先量化 5120 维的 X 供 gate 和 up 使用，再量化 576 维的 SwiGLU 输出供 down 使用。shared 处理 M 行，routed 合计处理 6M 行。每卡按 token 合并两路结果，再做 TP4 All-Reduce。](figures/moe-tp4.svg)

图中两路专家都用 FP32 累加，各有两次 BF16→MXFP8 激活量化（每行 32 个元素共享一个 scale）：gate 和 up 共用量化后的 `X`，down 使用量化后的 SwiGLU 输出。两者互不依赖，在同一批 workgroup 上先后执行，做完 shared 任务的组可以直接去算 routed。42 行上限就卡在 shared 这一路。

#### 一张卡上有多少个输出 tile

单卡上 shared 的 gate 和 up 各算一次 `[M, 5120] × [5120, 576] → [M, 576]`。上游沿 `M`、`N` 维度切成 `BM = 6`、`BN = 16` 的 tile，让**一个 workgroup 先算一个 `6 × 16` 的 gate tile，再算同位置的 up tile**，合称一个 shared 任务。

> `BM = 6` 源自 DSpark 投机解码：验证 5 个候选 token 时需带入上一个已确认 token，单请求占 `1 + 5 = 6` 行。普通 decode 沿用同一切法（6 行可来自 6 个请求），与 router 的 top-6 无关。

单卡沿输出列切成 $`576 / 16 = 36`$ 份。原版 K2 固定启动 256 个 workgroup（MI325X 共 304 个 CU），且每组最多做 1 个 shared 任务，因此上限为：

$$
36 \cdot \left\lceil \frac{M}{6} \right\rceil \le 256 \implies \left\lceil \frac{M}{6} \right\rceil \le 7 \implies M \le 42
$$

![M42 时 7×36=252 个任务刚好放进 256 个 workgroup，剩 4 个空闲；M43 起进入第 8 排，任务数跃升到 288，缺少 32 个 workgroup。](figures/shared-grid-m42-m48.svg)

#### 一个 workgroup 如何算完一个输出 tile

以左上角任务 `#0`（token 0–5、通道 0–15）为例，该 workgroup 要计算 `[6, 5120] × [5120, 16] → [6, 16]`：

1. **激活整行进 LDS**：6 行 FP8 激活和 scale 一次读入 LDS，每行保留完整 5120 维供 gate 和 up 复用。若按 16 行加载，仅 FP8 数据就要 $`16 \times 5120 = 81{,}920\text{ B}`$，超过单个 CU 的 64 KiB LDS。
2. **权重沿 K 分段读**：加载模型时，上游把权重重排为 `[16, 128]` 的 tile（每块 2,048 B，分两次各读 1 KiB）。取 `BK = 128`，整条内积切成 $`5120 / 128 = 40`$ 个 K-step，每段算一次 `[6, 128] × [128, 16]`。

**切 M、N 得到不同的输出 tile，切 K 得到同一输出 tile 的 partial sum。**

#### 一个 K-step 需要几条 MFMA

`gfx942` 上的 FP8 矩阵指令（MFMA）形状为 `16 × 16 × 32`：列宽 16 正好匹配 `BN = 16`，沿 K 每次算 32 个元素，因此一个 K-step 需 $`128 / 32 = 4`$ 条 MFMA。沿 token 维不足 16 行，需要做 padding：

| 计算范围 | 逻辑乘法 | `X` padding 后送入 MFMA 的乘法 | 累加方式 |
|---|---|---|---|
| 一个 gate 输出 tile | `[6, 5120] × [5120, 16]` | `[16, 5120] × [5120, 16]` | 保留有效 `[6, 16]` |
| 一个 K-step | `[6, 128] × [128, 16]` | `[16, 128] × [128, 16]` | 4 条 MFMA 累加进同一 `[16, 16]` |
| 一条 MFMA | `[6, 32] × [32, 16]` | `[16, 32] × [32, 16]` | 输出 `[16, 16]` partial sum |

padding 出的 10 行都重复读取第 6 行（token 5）的数据和 scale，不增加 LDS 占用，但只有 $`6 / 16 = 37.5\%`$ 的乘加是有效计算。由于相邻 32 元素块的 scale 可以不同（`X` 每行 1 个 scale，权重按 `32 × 32` 分块共用 1 个 scale），每条 MFMA 都从零开始算，再用 FP32 FMA 乘回激活与权重各自的 scale 并累加。

#### 合并 40 个 K-step 的结果与复用 LDS

每个 workgroup 配置 512 个线程，即 $`512 / 64 = 8`$ 个 wavefront（简称 wave），驻留在同一 CU 的 4 个 SIMD 上。40 个 K-step 按 wave 编号交错分配，每个 wave 固定算 $`40 / 8 = 5`$ 段，中途始终累加在自己的 VGPR 里。

算完后，不同 wave 无法直接读取彼此的 VGPR，只能各自把完整的 `[16, 16]` FP32 partial sum（64 个 lane 各存 4 个数）写入 LDS：

$$
\text{LDS}_{\text{red}} = 8 \text{ waves} \times (16 \times 16 \times 4\text{ B}) = 8 \times 1{,}024\text{ B} = 8{,}192\text{ B}
$$

![每个 wave 把 5 个 K-step 的结果累加到 VGPR 中，再把一份 16 × 16 的 FP32 partial sum 写到 LDS。8 个 wave 各占 1,024 B。](figures/shared-gate-lds.svg)

同步等 8 个 wave 全部写完后，前 $`6 \times 16 = 96`$ 个线程各负责一个有效输出元素，按 wave 0→7 的顺序做 FP32 累加（跳过 padding 的 10 行）。结果留在各自的 VGPR 中；再同步一次确认 96 个线程读完，**up 即可直接覆写同一块 8,192 B LDS**。

![8 个 wave 写完 gate 的 partial sum，96 个线程才能读。等它们都读完，up 才能复用同一块 LDS。每个线程保留自己的 gate 值，算出对应的 up 值后直接做 SwiGLU。](figures/shared-wave-reduction.svg)

SwiGLU 逐元素计算 `SiLU(gate) × up`：两次 reduction 的 FP32 结果先舍入到 BF16，gate 上限截断为 10，up 截断在 `[-10, 10]`；SiLU 与乘法用 FP32 计算，`SiLU(gate)` 先舍入到 BF16 再乘 up，乘积也舍入到 BF16。

#### 两个 workgroup 怎样凑齐 32 列做 MXFP8 量化

shared down 要求输入为 MXFP8，**每行连续 32 列共用一个 scale**，而单个 workgroup 只算出了 16 列。上游把同一排输出 tile 从左到右两两配对（A 负责 0–15 列，B 负责 16–31 列），由右侧的 B 完成量化。由于 A、B 在不同 CU 上，A 把结果写入本组 LDS 的同时，也按输出坐标附带本轮标记写入显存缓冲区（Mailbox）。

![A 把第 0–15 列写入显存。B 读出这 16 列，和本组 LDS 中的第 16–31 列逐行拼在一起。每行 32 个数共用一个 scale，6 行得到 6 个 scale。](figures/shared-mxfp8.svg)

B 的 6 个线程各负责一行：确认 Mailbox 标记匹配本轮后读入 A 的 16 个数（FP32 容器中存着已舍入的 BF16 值），拼上本组 LDS 的 16 个数，按该行 32 个数的最大绝对值算出 scale 并量化为 FP8。576 列共 $`576 / 32 = 18`$ 组 scale，写回显存后供全部 down 任务直接复用。

### 1.3 routed expert 的 gate/up 怎样切分和调度

与处理全部 `M` 行的 shared 不同，routed expert 只处理选中它的那 `R` 行。四张卡各自用 BF16 的 `X` 算 `[M, 5120] × [384, 5120]ᵀ → [M, 384]`（split-K 分 4 段 FP32 累加），得到完全一致的 top-6 专家编号与路由权重。`M` 个 token 合计产生 `6M` 次选择，分布极不均匀（例如 M96 时平均每专家仅 1.5 行，但可能有的专家收到 7 行、有的为 0 行）。

#### 把 gate 和 up 交错拼成一次矩阵乘

单卡上同一个 routed expert 的 gate 和 up 共用选出的 `R` 行，各自算 `[R, 5120] × [5120, 576]`。把两份权重沿输出列交错拼接成 `[5120, 1152]`（加载期按通道重排权重与 scale），就能合并成一次矩阵乘，且让相邻两列正好是一对 `(G_c, U_c)`。

![两份权重各有 576 列。直接拼接时 G0 和 U0 在第 0 和 576 列，交错拼接后它们在第 0 和 1 列。](figures/routed-weights.svg)

这样连续取 128 列就能拿齐 64 对 gate/up，在 workgroup 内部直接完成 SwiGLU，无须跨两段权重读取或把 `[R, 1152]` 写回显存。

#### 一个 workgroup 怎样算完 128 列

沿拼接后的 `N = 1152` 切分 `BM = 6`、`BN = 128` 的 tile，每排固定 $`1152 / 128 = 9`$ 个 routed 任务。单个专家共需 $`\lceil R / 6 \rceil \times 9`$ 个任务（`R = 0` 为 0，`R = 7` 为 `2 × 9 = 18`）。

组内 8 个 wave 分为 4 对，每对负责 32 列（16 对 gate/up），对内两个 wave 再沿 `K = 5120` 平分内积，各算 2560 维。

![一个专家收到 7 行时，拼接后的输出有两排，每排 9 个任务。一个 workgroup 负责 128 列，组内 4 对 wave 各算 32 列，每对沿 K 分摊内积。](figures/routed-gate-up.svg)

| 计算范围 | 激活 | 交错权重 | 输出 / partial sum |
|---|---|---|---|
| 单个专家（单卡） | `[R, 5120]` | `[5120, 1152]` | `[R, 1152]` |
| 一个 workgroup | `[6, 5120]` | `[5120, 128]` | `[6, 128]` |
| 一对 wave | `[6, 5120]` | `[5120, 32]` | `[6, 32]` |
| 单个 wave | `[6, 2560]` | `[2560, 32]` | `[6, 32]` partial sum |

MI325X 没有原生 FP4 矩阵指令，上游把 MXFP4 权重解包为 FP8，仍用 `16 × 16 × 32` 的 FP8 MFMA。每个 wave 要算 $`2560 / 32 = 80`$ 段 K；每段 32 列权重拆成两条 MFMA，**共用同一次从 LDS 读出的激活和 scale**。

![同一段激活供两条 MFMA 使用。第一条取权重列 0–15，算通道 0–7 的 gate 和 up。第二条取权重列 16–31，算通道 8–15 的 gate 和 up。](figures/routed-mfma.svg)

每条 MFMA 同时算出 8 对 gate/up 的 partial sum，同样逐段用 FP32 FMA 乘回 scale 并累加。80 段结束后，每对 wave（如 wave 0 和 wave 2）各向 LDS 写入两块 `[16, 16]` FP32 partial sum；组内同步后累加同一通道的 `G` 和 `U`、做 SwiGLU 并舍入 BF16，**`[6, 128]` 压成 `[6, 64]`**。由于 64 列正好是 2 组 32 列，本组直接算出每行 2 个 MXFP8 scale 并连同 FP8 数据写入显存，发布就绪标记，无需像 shared 那样等相邻组。

<details>
<summary>补充说明 · shared 和 routed 为什么各存一份 MXFP8 输入</summary>

上游对 `X` 每 32 个元素求一次最大绝对值（`amax`），但按两路各自的需求单独量化：routed 需要让激活元素顺序与 MXFP4 权重解包后对齐。

| 输入 | 每 8 个数的顺序 | `amax` 下限 |
|---|---|---|
| shared | `0 1 2 3 4 5 6 7` | FP32 最小正规正数，约 $`1.18 \times 10^{-38}`$ |
| routed | `0 2 4 6 1 3 5 7` | `1e-10` |

计算 scale 时把 `amax` 钳制在各自下限以上，除以 224 后向上取到 2 的整数次幂；仅在整组绝对值都小于 `1e-10` 时才会产生差别。

</details>

#### 256 个 workgroup 怎样动态领完 routed 任务

shared 任务数在启动前即可算出，routed 却取决于本轮路由表——两个专家即使各只收到 1 行，权重不同也得各占一排 9 个任务。以 `M = 7`（共 `7 × 6 = 42` 次选择）为例：

| `M = 7` 的路由分布 | 每专家排数 | routed 任务总数 | 第一轮（256 组）后剩余 |
|---|---|---:|---:|
| 集中落在同一组 6 个专家 | 2 排（7 行） | `6 × 2 × 9 = 108` | 0 |
| 分散在 42 个不同专家 | 1 排（1 行） | `42 × 1 × 9 = 378` | `378 − 256 = 122` |

`M > 6` 时，各组做完 router 和 shared 的时间不一致，静态分配剩下 122 个任务会让早空闲的组白等慢组。因此上游只按组号分配前 256 个任务，后续由显存中一个从 0 开始的原子计数器动态发号：取到 `t` 的组领走任务 `256 + t`，直到超出总数便转入 down。

解码任务编号 `id` 时，用 `divmod(id, 9)` 直接定位：商是全卡统一的排号（查路由表得到专家 ID 和输入行），余数是该排的 tile 序号（起始权重列 `tile × 128`，SwiGLU 写出列 `tile × 64`）。`M ≤ 6` 时全部行可放进一个组的 LDS，直接按组号分配，跳过队列。

### 1.4 down 怎样算出每个 token 的 5120 维输出

SwiGLU 量化完成后，本卡显存中已有 shared 的 `[M, 576]` 和 routed 的 `[6M, 576]` MXFP8 中间激活。down 阶段沿中间维 `K` 做 TP4 切分：每个专家只算自己 `576` 项的 partial sum，投影回全部 5120 列。

| 单卡上的 down | 显存中 SwiGLU 激活 | 该专家 down 权重 | 本卡输出 |
|---|---|---|---|
| shared expert | `[M, 576]` | `[576, 5120]` | `[M, 5120]` |
| 单个 routed expert | `[R, 576]` | `[576, 5120]` | `[R, 5120]` |

#### 沿输出列切分，在组内完成 top-6 合并

每个 token 最终要把 1 份 shared 输出和 6 份加权 routed 输出逐元素相加。如果按专家分给 7 个 workgroup，各组无法互读 LDS，只能先写显存再同步读回。**改成把所有专家的同一段 16 列交给同一个 workgroup**，就能在 LDS 里一次性凑齐这 7 份结果。全卡 `N = 5120` 因而切成 $`5120 / 16 = 320`$ 个 down 任务。

![单卡沿输出列划分 320 个 down 任务。第一个任务分别算出 shared 的 M 行、专家 A 的 7 行、专家 B 的 2 行和其他活跃专家的对应列，按 token 合并为 M 行 16 列。](figures/down-columns.svg)

同一组 8 个 wave 在一个 down 任务内切换两种分工方式：

| 第 0–15 列的计算 | shared | routed |
|---|---|---|
| **8 个 wave 如何分工** | 全组协作算同一批 token | 每 wave 独立算 1 个专家（每轮最多 8 个） |
| **内积归约位置** | 沿 K 分段，跨 wave 在 LDS 中 reduction | 单 wave 在 VGPR 里累加完 `576 / 32 = 18` 段 |
| **每批最多行数** | 整个 workgroup 6 行（受 LDS 输入缓冲限制） | 单 wave 16 行（直接受 MFMA 形状限制） |
| **激活读取路径** | 先搬入 LDS，各 wave 再取各自 K 段 | 直接从显存加载到 VGPR（仍走缓存） |
| **写入 LDS 的结果** | `[M, 16]`，舍入 BF16 | `[R, 16]`，逐行乘路由权重后舍入 BF16 |

shared down 的 K-step 仍为 128：`576 = 4 × 128 + 64`，wave 0–3 各算 128 项，wave 4 算 64 项，wave 5–7 贡献为 0。routed down 无需等其他专家，只要某专家的 `R` 行 576 列全部就绪就能直接开算。

#### 按固定顺序合并与跨卡 All-Reduce

因为每次相加都要舍入到 BF16，累加顺序会影响数值。上游不让各 wave 用原子加直接抢写同一个 `[M, 16]`，而是先分开存入 LDS 的 **shared `[M, 16]`** 和 **routed `[6M, 16]`**。同步等所有 wave 写完后，再按 `Pick 0 → Pick 5 → Shared` 的固定顺序逐元素累加。

![token 4 的同一段 16 列，先把 6 份 routed 加权结果按顺序相加，再加 shared。合并结果短暂存入 LDS，随后发往包括本卡在内的四张卡。](figures/down-combine.svg)

合并结果分批（每批最多 6 行）经右侧临时区打包成 BF16 写进包括本卡在内的四张卡的 peer buffer。随后每张卡按 rank 0→3 的顺序用 FP32 累加 4 份 partial sum、转回 BF16，完成本层第二次 All-Reduce。

#### 为什么一个 workgroup 要留两个 down 任务槽

原版 K2 用 256 组做 320 个 down 任务，先到达 down 的 $`320 - 256 = 64`$ 个组要各多领 1 个任务。如果做完一个再做第二个，就得把所有活跃专家的中间激活重读一遍。上游让这批组**每读入一批激活，连续乘两块 `[576, 16]` 权重**，合并前的结果同时占住两个任务槽（每槽保存一份 shared `[M, 16]` 和一份 routed `[6M, 16]`），合并时轮流复用 `[6, 16]` 临时区。

由于同一次 launch 内每个 workgroup 分配的 LDS 大小相同，只要有任意一个组需要双槽，**所有组都必须按两个槽预留 LDS**。

---

## 2. 让一个 workgroup 最多做两次 shared 任务

回到 42 行上限：若仍坚持每组最多 1 个 shared 任务，M96 需要 $`(96 / 6) \times 36 = 576`$ 组。但 K2 每组 LDS 超过单个 CU 容量的一半，MI325X 的 304 个 CU 最多同时驻留 304 组；一旦所有驻留组都在等未驻留组写数据，kernel 就会死锁。

因此改为**让已驻留的组再做第二轮**。设 K2 启动 `G` 个 workgroup：做完任务 `i` 后，若 `i + G` 仍在范围内就接着算。shared 任务数仅由 `M` 决定，启动前即可静态确定，无需原子队列（代价是先做完的组不能帮慢组代算）。

以 M48（`G = 256`）为例，任务 `256–287` 绕回 `WG 0–31`。关键边界在于 §1.2 中配对量化的 A、B 两组：**B 还没读完 A 的 Task 0，A 能否覆写 LDS 去算 Task 256？**

![M48 时，横向看 A 和 B 各自复用 LDS，纵向看 B 如何读取 A 的结果。A 的两次写入分别落在显存缓冲区的第 0–5 行和第 42–47 行。](figures/shared-two-passes.svg)

答案是可以，无需整个 grid 同步：B 读的是 A 写入显存 Mailbox 的副本，A 组内同步后即可复用 LDS；且每排 36 个 tile 两两配对，`G` 为偶数保证了 `i + G` 仍然配对，两次写入的显存行坐标（0–5 vs 42–47）互不重叠。

### 2.1 先确定哪些任务可以绕回第 0 组

256 组分两轮最多算 512 个 shared 任务，可覆盖到 M80（504 个）；M96（576 个）至少需要 288 组。但要决定**从哪一行开始增加组数**，还得先检查进入 MoE 之前的 seam 阶段。

#### seam 的三类任务与依赖方向

以 FFN seam 为例，先沿 5120 列切分，每组负责全部 `M` 行的 32 列，共 $`5120 / 32 = 160`$ 个残差更新任务。每个 token 产生 128 个新残差值，分别流向两类按 token 汇总的任务：RMSNorm（需收齐 160 组合成的 32 列）和系数计算（需收齐 160 组各算出的 24 个投影 partial sum 和 1 个平方和）。这两类任务彼此独立，各有 `M` 个。

![每个组更新四路残差的 32 列。合成的 32 列交给 RMSNorm，24 个投影的 partial sum 和残差平方和交给系数计算。两个任务各汇总 160 组的数据。](figures/seam-dependencies.svg)

K1 的 Attention seam 结构相同。上游要求每组最多做 1 个 seam 任务：

$$
160 + 2M \le 256 \implies M \le 48
$$

只改 shared，卡点会立刻移到 M49（258 个 seam 任务）。**合法的绕回顺序只能是：先让 0–159 组写出残差，再由其中部分组在第二轮执行按行汇总任务**（反过来会死锁）。我沿用连续编号、`task_id % G` 分配，但 K1 和 K2 的顺序和组数不同：

![M96 下 K1（256 组）与 K2（304 组）的 seam 任务排布与第二轮绕回方式。](figures/seam-grid-wrap.svg)

- **K1 保持 256 组**：随后的 Query 投影有 $`16 \times 512 / 16 = 512`$ 个任务，当前实现要求均分，`256` 刚好每组 2 个（`304` 除不尽）。QKV 投影要等 RMSNorm，因此 RMSNorm 占 160–255，让 96 个系数计算任务绕回 0–95，排布上限为 $`160 + 2M \le 256 + 96 = 352`$（M96 刚好卡满）。
- **K2 在 `M > 80` 时增至 304 组**：K2 沿用上游顺序（先系数、后 RMSNorm），当前实现允许最多 64 个 RMSNorm 任务绕回，即 $`160 + 2M \le G + 64`$。在 M81 时，先越界的不是 shared，而是 seam：

| `M` | seam 任务数（`G = 256` 时上限 320） | shared 任务数（`G = 256` 两轮上限 512） |
|---:|---:|---:|
| 80 | 320 | 504 |
| **81** | **322（超出 2 个）** | 504 |
| 85 | 330 | 540（超出 28 个） |

runner 在 `M > 80` 时默认选 288 组；考虑到 MI325X 仍有 16 个空闲 CU，我在 vLLM 入口将 K2 和独立 FFN 改为 **304 组**（即 **SDL304**），`M ≤ 80` 仍用 256 组。这让 down 中需要双槽的 workgroup 从 $`320 - 288 = 32`$ 降到 $`320 - 304 = 16`$ 个。组数改变后，K2 内所有按组号步进的阶段（如 O-proj 最后 320 个投影任务）都按实际 grid 计算步长，runner 也按组数缓存编译好的 kernel。

### 2.2 哪些缓冲区跟着 grid 改，哪些跟着 M 改

上游给每对 K1/K2 维护一个轮次编号 `e`（K1 用标记 `2e + 1`，K2 用 `2e + 2`）。同一次 K2 内的两轮 shared 任务共用同一个标记，靠不同地址区分。为防止第 0 组过早推进 `e`，每个组读过 `e` 后要在自己的记录槽写下 `e + 1`，第 0 组收齐后才能推进。

而 routed 动态队列和 down 到达序号两个计数器属于**全 grid 共用**，即便启动 304 组也只用 1 个槽；上游让它们按 `e % 256` 轮换，提前 128 轮清空尚未使用的槽（例如第 256 轮清空 128 号槽，直到第 384 轮才会被用到）。

| 显存记录内容 | 索引方式 | 扩到 M96 时的调整 |
|---|---|---|
| 各组是否已读到本轮编号 `e` | workgroup 编号 | 256 项扩到 **304 项**（启动时检查至少 304 个 CU） |
| routed 取号、down 到达顺序 | `e % 256` | 保留 **256 个槽**不变 |
| Query、KV 行索引、残差与 peer partial sum | token 行号 | 初始化按最多 **96 行**分配 |

<details>
<summary>标记写在哪里，为什么临时区要按 M 分开分配</summary>

shared 通过显存 Mailbox 传递 16 列，每个 32 位值配一个 32 位标记；routed 的 64 列中间激活共用一个标记（各 wave 等显存写入完成、组内同步后由单线程发布）。由于不同 `M` 的缓冲区布局不同，同一地址在一种布局下是数据、在另一种下可能是标记，混用会误判就绪，因此 runner 为每种 `M` 单独分配临时区并在 Graph capture 时沿用原地址。

</details>

TP4 All-Reduce 则使用双缓冲（偶数轮写 A、奇数轮写 B）避免快卡覆盖慢卡尚未读完的旧数据：

![rank 0 先读完 A，但下一轮要等 rank 1 写入 B。rank 1 读完 A 之后才能写 B，因此 A 不会提前被覆盖。](figures/peer-buffers.svg)

---

## 3. 96 行怎样放进 64 KiB LDS

增加 workgroup 能分摊输出 tile，却分不走每个组都要保留的 per-token 数据。MI325X 每个 CU 的 LDS 固定为 $`64\text{ KiB} = 65{,}536\text{ B}`$。K2 的注意力分段计算、O-proj、FFN seam 和 MoE 四个阶段**分时复用**同一块 LDS：总分配取四者最大值，同一阶段内同时存活的数组才相加。扩到 M96 时，**FFN seam** 和 **MoE** 同时顶满 65,536 B。

### 3.1 先看 FFN seam 中已经舍入的残差

回到 §2.1 中负责 32 列的残差更新组。它同时持有两项随 `M` 增长的数组，以及两项与 `M` 无关的系数投影数组（`[M, 128] × [128, 24]`，投影权重共用、partial sum 按批复用）。

上游把已舍入到 BF16 的新残差仍存进 FP32 容器（每行 `128 × 4 = 512 B`），导致总公式为 $`28{,}672 + 640M`$ B——**M58 即超过 64 KiB**，M96 高达 90,112 B（溢出 24,576 B）。

从 M49 起（实现切换点），我改为 **BF16 暂存新残差、读回转 FP32**，舍入位置和累加精度完全不变，每行立刻省下 256 B：

$$
\text{LDS}_{\text{FFN seam}}(M > 48) = 28{,}672 + 384M \implies \text{M96 时为 } 28{,}672 + 36{,}864 = 65{,}536\text{ B}
$$

| FFN seam 数组（起点均按 16 B 对齐） | 元素与存储类型 | `M > 48` 公式 | M96（B） |
|---|---|---:|---:|
| 8 个 wave 的投影 partial sum | `8 × 2 × 64 × 4` FP32 | 16,384 | 16,384 |
| 更新后的 4 路残差 | `M × 128` BF16（原 FP32） | `256M` | 24,576 |
| 24 个系数的投影权重 | `24 × 128` FP32 | 12,288 | 12,288 |
| All-Reduce 后的 Attention 输出 | `M × 32` FP32 | `128M` | 12,288 |
| **合计** | | **`28,672 + 384M`** | **65,536** |

最后一项 Attention 输出虽也已舍入到 BF16，但本次沿用 FP32 存储；K1 的 Attention seam 不含这一项，M96 占 `53,248 B`。

### 3.2 MoE 的 reduction 要保留多少列

进入 MoE 后，同一块 64 KiB LDS 切分成四块独立区域，各阶段按时间复用：

![M96 下 MoE 的四块 LDS 区域（red、stage、tab、pair）在五个计算阶段之间的复用关系与各自字节数。](figures/moe-lds-reuse.svg)

先看蓝色行 **`red`（reduction 缓冲区）**。shared 和 routed gate/up 不同时写入，按较大者分配即可。routed 每个 wave 要同时写出两块 `[16, 16]` FP32 tile（对应 32 列交错权重，见 §1.3），上游写满 16 个 token 列共占 $`8 \times 2 \times 16 \times 16 \times 4 = 16{,}384\text{ B}`$。

但在 MFMA 输出的寄存器布局中，**每个 token 占一列，16 列里最多只有前 6 列有效**，后 10 列全是 padding。图中每个 lane 持有同一列连续 4 个 FP32：

![一个 MFMA 输出 tile 有 64 个 lane。每排 16 个 lane 中，只有前 6 个对应要保留的 token 列，共 24 个 lane 需要写入 LDS。](figures/mfma-lanes.svg)

从 M65 起，我只让 `lane % 16 < 6` 的 24 个 lane 紧挨着写 LDS，reduction 时按相同布局读出并用 FP32 累加。MFMA 本身仍算满 16 列，省下的是 padding 存储空间：

| routed gate/up partial sum | 每块 tile FP32 数 | 8 waves × 2 tiles | `red` 用量 |
|---|---:|---:|---:|
| 上游写满 16 列 | `64 × 4 = 256` | 4,096 | 16,384 B |
| 只写前 6 列（`M ≥ 65`） | `24 × 4 = 96` | 1,536 | **6,144 B** |

那为什么不继续把 shared gate/up 也压成 6 列？下表对比了共用 `red` 区域的全部阶段：**router 和 shared down 仍需 8,192 B**，单改 shared gate/up 并不能让整块区域再缩小：

| 共用 `red` 区域的阶段 | 当前实现（B） | 假设 shared gate/up 也压到 6 列（B） |
|---|---:|---:|
| router | 8,192 | 8,192 |
| shared gate/up | 8,192 | 3,072 |
| 建路由表临时空间（§4.1） | 6,400 | 6,400 |
| routed gate/up | 6,144 | 6,144 |
| shared down | 8,192 | 8,192 |
| **分配上限（取最大值）** | **8,192** | **8,192** |

因此我保留了 shared gate/up 原有布局（它单次可少写 5,120 B 到 LDS，但能否省耗时未单独测）。

### 3.3 为两个 down 任务槽留出空间

再看绿色行 **`stage`**。M96 用 304 组做 320 个 down 任务，16 个最先到达的组需要双槽。routed 合并前结果已按两个 BF16 打包进 1 个 32 位 word（2 B/元素）；shared 原先用 4 B/元素，我从 M49 起也改为 BF16（2 B/元素，M96 双槽省 6,144 B）。两组输出列共用同一份 shared down 输入 tile（4,128 B），因此 down 阶段的 `stage` 需求为：

$$
\text{LDS}_{\text{stage, down}}(M) = 4{,}128 + \underbrace{2 \times 6M \times 16 \times 2}_{\text{routed: } 384M} + \underbrace{2 \times M \times 16 \times 2}_{\text{shared: } 64M} = 4{,}128 + 448M
$$

gate/up 阶段用 `stage` 存 6 行 `X` 和 scale，固定占 `34,752 B`。两者分时复用，取最大值：M68 时 down 为 34,592 B 仍未超过；**从 M69 起 down 反超，每多 1 行增加 448 B**，到 M96 达到 **47,136 B**。

<details>
<summary>两种输入 tile 的 34,752 B 和 4,128 B 怎么算</summary>

以 32 位 word 计（4 个 FP8 = 1 word，每 32 列的 scale = 1 word，每行输入和 scale 各加 4 word padding）：

- **gate/up**（5120 维，6 行）：$`6 \times (1280 + 4 + 160 + 4) \times 4 = 34{,}752\text{ B}`$
- **shared down**（576 维，6 行，末行另留 12 word 向量读取余量）：$`[6 \times (144 + 4 + 18 + 4) + 12] \times 4 = 4{,}128\text{ B}`$

</details>

再加上 `pair`（shared 量化与 down 合并共用的 `6 × 16` FP32 数组，384 B）、关闭时间戳后的 8 B 占位和 8 B 对齐，M96 的 MoE 在存路由表之前已占用：

$$
47{,}136 + 8{,}192 + 384 + 16 = 55{,}728\text{ B} \implies \text{留给路由表 } \text{tab} \text{ 的空间只剩 } 65{,}536 - 55{,}728 = 9{,}808\text{ B}
$$

把 FFN seam 和 MoE 优化前后的字节占用画在同一比例尺下，可以直观看到 64 KiB 上限如何刚好被两处同时贴满：

![M96 下 FFN seam 与 MoE 在优化前后相对于 65,536 B 硬件上限的字节占比及最终精确偏移。](figures/lds-m96-budget.svg)

---

## 4. 怎样把 M96 的路由表放进剩下的 9,808 B

M96 若沿用未压缩的 32 位路由表 `tab`，需要 17,296 B，整体超出 64 KiB 上限 **7,488 B**。压缩的思路很直接：区分**建表期临时数据**（排完序即可丢弃）、**死字段**（后续无人读取）和**数值范围很小的常驻索引**（无需 32 位）。

### 4.1 建表和 reduction 如何共用一块 LDS

router 按 token 顺序给出 `6M` 次选择（全局编号 `token × 6 + pick`），gate/up 和 down 却需要按专家聚合。下图以 token 4 的第 3 个选择（编号 `26`，选了专家 7）为例：**重排后位置变了，存的编号仍是 `26`**。用 `divmod(26, 6)` 得到 `(token=4, pick=2)`，gate/up 据此读 `X` 的第 4 行，down 据此取对应权重并写回 token 4 的第 3 个槽位。

![token 4 的第三个选择是专家 7。按专家重排后，编号 26 位于专家 7 的第二格。gate/up 据此读 token 4，down 把加权结果写入 token 4 的第三格。](figures/route-order.svg)

各 workgroup 在自己 LDS 里独立建表，靠每个专家一张位图（每个 token 占 1 bit）和两次计数（前缀和确定专家起点、位图内 popcount 确定行内偏移），就能无通信地排出完全一致的顺序。

建表阶段恰好处于前一次 reduction 结束、routed gate/up 尚未开始之间，`red` 缓冲区（8,192 B = 2,048 word）正处于空闲状态。因此：

- **M49 起**：把位图移入 `red`（若留在 `tab`，M49 就会因多出 3,072 B 溢出 32 B）。M65–M96 每专家位图占 $`\max(2, \lceil M/32 \rceil) = 3`$ 个 word，384 个专家共 1,152 word。
- **M81 起**：把只在建表期用到的 384 项活跃专家临时索引一并移入 `red`，连同 64 word 前缀和共占 **1,600 word（6,400 B）**，放进 2,048 word 的 `red` 仍有余量。组内 barrier 后即可覆盖。

![建表期临时数组借用 8,192 B（2,048 word）的 red 缓冲区，以及常驻路由表 tab 从 17,296 B 压缩到 9,808 B 的三项拆解。](figures/route-table-compact.svg)

### 4.2 四张索引表中最大的数是多少

M80 已经移走了位图，因此从 M96 的 17,296 B 往下减时，还要同时做两步：**删除 576 项后续无人读取的“活跃专家序号”映射**（2,304 B），以及**将剩余 4 张常驻索引表打包成 Int16**（每 32 位 word 存 2 项，读取时扩回 Int32）。

其中“排号”表的容量上界是这么算的：M96 共有 `6M = 576` 次选择、最多 384 个专家，每个专家至多有一排不满 6 行，排满的至多 `576 / 6 = 96` 排，因此分配时取保守上界：

$$
\text{tiles}_{\max} = \min\!\left(6M,\; 384 + \left\lfloor \frac{6M}{6} \right\rfloor\right) = \min(576,\, 480) = 480
$$

即使加上两张起点表的末尾哨兵，四张表的最大值也不超过 `576`，远低于有符号 Int16 上限（32,767），也能表达 `-1` 占位值。

| M96 保留的四张索引表 | 取值上界 | 原 32 位（word） | Int16 打包后（word） |
|---|---:|---:|---:|
| 按专家重排后的选择编号 | 575 | 576 | 288 |
| 各专家的选择起点（含末尾哨兵） | 576 | 385 | 193 |
| 各专家的起始排号（含末尾哨兵） | 480 | 385 | 193 |
| 每一排所属的活跃专家序号 | 383 | 480 | 240 |
| **合计** | | **1,826** | **914** |

三项改动合计正好省下 $`1{,}536 + 2{,}304 + 3{,}648 = 7{,}488\text{ B}`$，把 `tab` 从 17,296 B 压到 **9,808 B（2,452 word）**，加回 §3.3 的 55,728 B 正好贴满 **65,536 B**。完整的 byte 偏移图已在 §3.3 给出。

<details>
<summary>逐项核对 M96 路由表的 2,452 个 word</summary>

| 路由表内容 | 取值范围 / 类型 | 占 word 数 | 累计 word 数 |
|---|---|---:|---:|
| 576 对专家 ID 与权重、活跃专家数及列表 | 保持 32 位 | `2×576 + 1 + 384` | 1,537 |
| 按专家重排后的选择编号 | 0–575（Int16） | 288 | 1,825 |
| 各专家的选择起点 | 0–576（Int16） | 193 | 2,018 |
| 当前组从 gate/up 队列取得的编号 | 保持 32 位 | 1 | 2,019 |
| 各专家的起始排号 | 0–480（Int16） | 193 | 2,212 |
| 每一排所属的活跃专家序号 | 0–383（Int16） | 240 | **2,452** |

</details>

---

## 5. 编译结果与第 97 行

### 5.1 为什么要分批计算残差的读取地址

LDS 卡在 65,536 B 只是片上共享存储，权重、未写出的 partial sum 和访存地址同样要争用寄存器。

M96 更新残差时，每个 workgroup 要处理 `96 × 128 = 12,288` 个元素，512 个线程分 $`12{,}288 / 512 = 24`$ 轮，上游每批预取 4 轮（共 6 批）。虽然读取分了批，但各批地址都从同一个线程编号推算——LLVM 容易把重复的地址计算提到前面复用，结果这些偏移量在整个循环里常驻寄存器，推高了压力。

从 M65 起，我在每批开头插入一条寄存器移动指令复制线程编号：对 GPU 来说数值没变，对 LLVM 来说切断了跨批复用地址的依赖，保持原有加载与使用顺序。合成子层输入、汇总 Attention 输出和独立 FFN 写 peer partial sum 这几处也按轮做了同样处理。

同时，在需要两轮 shared 任务时，我把两次调用拆开写，避免第一轮主动预取第二轮权重。编译结果显示：**M96、304 组的 K2 使用 213 个 VGPR，VGPR spill 为 0，scratch 为 0 B/lane**；仍报告 335 次标量寄存器（SGPR）spill。M64 的 K1、K2 则仍有少量 VGPR spill（详见[编译记录与硬件计数器](evaluation-and-profiling.md#42-编译资源和硬件计数器)）。

由于 M96 K2 占满 64 KiB LDS，每个 CU 只能驻留 1 个 workgroup（8 个 wave）。按 `gfx942` 每 CU 最多驻留 32 个 wave 计，理论 occupancy 固定为：

$$
\text{occupancy} = \frac{8}{32} = 25\%
$$

### 5.2 多一行，哪些条件会先失效

下面两张曲线由 [inspect-resources.py](../tools/inspect-resources.py) 直接计算，展示了 `M = 40..98` 期间 LDS 占用（左）和各阶段任务数占各自上限的比例（右）：

![M40 到 M98 期间 FFN seam 与 MoE 的 LDS 字节占用（左）以及 shared、K1 seam、K2 seam 任务数占各自容量上限的比例（右）。](figures/m-limit-dashboard.svg)

行数变大时 MoE 反而出现了两次阶梯下降：**M65** 得益于 `red` 只存 6 列（−8,192 B），**M81** 得益于路由表压缩。关键节点汇总如下（M97 为外推，空缺表示无对应编译记录）：

| `M` | FFN seam (B) | MoE (B) | K2 编译值 (B) | shared / 两轮容量 | K1 seam 排布 | K2 seam 排布 |
|---:|---:|---:|---:|---:|---|---|
| 42 | 55,552 | 64,224 | 64,224 | 252 / 512 | `244 ≤ 352` | `244 ≤ 320` |
| 43 | 56,192 | 64,416 | — | 288 / 512 | `246 ≤ 352` | `246 ≤ 320` |
| 64 | 53,248 | 65,376 | 65,376 | 396 / 512 | `288 ≤ 352` | `288 ≤ 320` |
| 80 | 59,392 | 64,256 | 64,256 | 504 / 512 | `320 ≤ 352` | `320 ≤ 320` |
| 81 | 59,776 | 57,888 | — | 504 / 608 | `322 ≤ 352` | `322 ≤ 368` |
| **96** | **65,536** | **65,536** | **65,536** | **576 / 608** | **`352 ≤ 352`** | **`352 ≤ 368`** |
| 97 | 65,920 | 66,048 | — | 612 / 608 | **`354 > 352`** | `354 ≤ 368` |

M96 时，同样是让一个 workgroup 承担两份任务，shared 和 down 的取舍正好相反：

| M96、304 组 | 哪些组多做一个任务 | 两个任务如何复用数据或空间 |
|---|---|---|
| shared gate/up | 按编号分配，$`576 - 304 = 272`$ 组做第二轮 | 第一轮结束后直接复用 LDS |
| down | 按到达顺序，最先到达的 $`320 - 304 = 16`$ 组 | 一次读取激活，同时占住两个任务槽 |

[单层 FFN 两次配对实验](evaluation-and-profiling.md#32-单层-ffn-的两次配对)对比了三个版本：288 组单槽的 `FRESH96`、288 组双槽压缩路由表的 `SDL288`（两者同时改了索引和槽数，不能把耗时差全归于一项），以及仅把组数升到 304 的 `SDL304`。

> **第 97 行同时触发了四道上限**：shared 多出一排 36 个任务（612 > 两轮容量 608）、K1 seam 排布超出 2 个（354 > 352）、FFN seam 溢出 384 B（65,920 B），以及 MoE 溢出 512 B（66,048 B）。304 个 CU 和每 CU 64 KiB LDS 是 MI325X 硬件规格，96 行则是当前调度与存储布局共同决定的上限。超过 80 行时内置时间戳数组已放不下，诊断时改写显存。

---

## 6. 哪些原始权重可以释放

到这里，SDL304 已能覆盖 M96。下面这项可选改动面向 **PD 分离部署中只做 decode 的实例（Dedup）**，目标是释放常规路径独占的权重，把显存腾给 KV Cache。

### 6.1 同一层为什么有两套权重

常规路径（prefill 或 fallback）与 `mono` 需要不同的权重布局甚至数值格式。上游在加载模型时就为 `mono` 额外准备好了专用副本：

| 权重类别 | 本次部署的常规路径 | `gfx942` 上的 `mono` 专用副本 |
|---|---|---|
| Attention 与 shared expert | BF16 权重 + E8M0 scale | 重建 FP8 权重（FNUZ 格式） |
| routed expert | MXFP4，中间维 padding 到 768 | 校验 padding 为零后只保留实际 **576** 维并重排 |

原版上限 42 行时，即便 prefill 拆到别的机器，并发 48 的 decode 实例也会频繁 fallback，离不开原始权重。扩到 M96 后，满足 §1.1 条件的 decode step 都能走 `mono`，只要部署端保证不再接收 prefill，原始权重就能在运行时释放。

<details>
<summary>常规路径为什么要存 768 维，以及字节数复算</summary>

TP4 下每卡实际中间维为 576，但本次使用的 AITER Triton MXFP4/BF16 后端在 ROCm 上按 256 对齐，因此存 768 维（入口注释中的 640 对应 128 对齐）。40 层、每层 384 个 routed expert、gate/up/down 共 3 个矩阵：

- MXFP4 权重：$`40 \times 384 \times 3 \times 5120 \times 768 / 2 = 90{,}596{,}966{,}400\text{ B}`$
- E8M0 scale：$`40 \times 384 \times 3 \times 5120 \times 768 / 32 = 5{,}662{,}310{,}400\text{ B}`$

两项均与[四张卡的实际释放记录](../results/mono_dedup_released_by_category.csv)完全吻合。

</details>

### 6.2 在启动探测之后、分配 KV Cache 之前释放

即使上线后只跑 decode，vLLM 启动探测时仍会跑一次 prefill 或混合批次估算激活开销：释放太早会探测失败，释放太晚又赶不上 KV 预算计算。因此 Dedup **保留原生启动探测，探测完立刻审计并释放权重，再重算 KV 预算**——探测期峰值仍需容纳两套权重。

![Dedup 在启动探测后、分配 KV Cache 前释放 640 个存储，以及 rank 0 独立显存测试下模型占用与可用 KV 预算的对比。](figures/dedup-lifecycle.svg)

释放前，启动检查会确认环境满足以下硬约束：

| 检查项 | 本次支持的配置 |
|---|---|
| 设备与模型 | `gfx942`、TP4、40 层，全部使用完整 384 专家 `mono`，上限 96 行 |
| 后端 | KV 格式 `fp8_ds_mla`，专家后端 AITER Triton MXFP4/BF16 |
| 调度与 Graph | 开启 `use_v2_model_runner`、`max_num_seqs ≤ 96`、`FULL_DECODE_ONLY`、关闭投机解码 |
| KV 预算 | `kv_cache_memory_bytes = None`，由引擎按释放后的空闲显存计算 |

随后逐层审计准备释放的 4 项 routed 权重/scale 和 12 项 Attention/shared 权重/scale：比较底层存储标识，确保待释放项之间、以及与 `mono` 保留副本之间均无共享存储。清除引用并 GC 后，确认全部 $`40 \times (4 + 12) = 640`$ 个弱引用均已失效，且分配器下降量不低于总字节数。

在独立显存测试（[rank 0 记录](../results/mono_dedup_memory_kv.csv)）中，四个 rank 各释放 **93.23 GiB** 原始存储；分配器记录的模型占用下降 $`165.81 - 72.08 = 93.73\text{ GiB}`$；计入非 Torch 显存等开销变化后，rank 0 的可用 KV 预算实际净增 $`145.31 - 53.24 = 92.07\text{ GiB}`$（为双份权重时的 **2.73 倍**）。释放完成后，任何触发 fallback 的 step 或常规 KV replay 都会在入口直接报错，更新权重需重启进程。

---

## 源码索引

<details>
<summary>按章节查看上游实现、M96 改动与复算入口</summary>

上游链接固定到 vLLM `df3bd094a`。仓内源码对应 SDL304，完整改动见 [M42 到 M96 的 diff](../patches/mono-m42-to-m96.patch)。

| 正文 | 核对位置 |
|---|---|
| §1.1 两次 launch | [上游分工](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/layer.py#L1-L24) · [调用条件](../src/amd/mono_decode.py#L626-L702) · [独立 FFN 入口](../src/amd/mono/layer.py#L1002-L1022) |
| §1.2 硬件与分工 | [MI325X 规格](https://rocm.docs.amd.com/en/docs-7.0.0/reference/gpu-arch-specs.html) · [CU 与 SIMD](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.0.1/conceptual/pipeline-descriptions.html) · [每组的线程数和 wave 数](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/plan.py#L21-L24) |
| §1.2 shared 任务 | [6 行与 DSpark 的关系](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L34-L42) · [上游单轮限制](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/moe.py#L2066-L2086) · [按块读权重、padding 和 4 条 MFMA](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L140-L211) |
| §1.2 读取激活和权重 | [整行激活与 scale 读入 LDS](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/moe.py#L1059-L1084) · [按 16 行、128 列重排权重](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/weights942.py#L47-L72) |
| §1.2 FP8 内积 | [输入量化](../src/amd/mono/stages/moe.py#L247-L274) · [两类专家的权重与 scale](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/runner.py#L160-L179) · [逐段乘回 scale 并累加](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/gfx942.py#L84-L88) |
| §1.2 组内分工 | [交错分配 K step](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L272-L284) · [写入 partial sum](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L330-L339) · [按 wave 顺序相加](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/ops.py#L217-L224) · [gate 和 up 复用 LDS、SwiGLU 舍入](../src/amd/mono/stages/moe.py#L631-L665) |
| §1.2 SwiGLU 之后 | [两个 workgroup 的读写和量化](../src/amd/mono/stages/moe.py#L660-L700) · [计算 scale](../src/amd/mono/stages/moe.py#L312-L322) · [shared down 读取量化结果](../src/amd/mono/stages/moe.py#L1946-L1968) · [计算 shared down](../src/amd/mono/stages/moe.py#L1817-L1843) |
| §1.3 任务分配 | [第一轮分工与队列](../src/amd/mono/stages/moe.py#L2188-L2214) · [原子取号](../src/amd/mono/stages/moe.py#L947-L960) · [从编号查专家、输入行和列范围](../src/amd/mono/stages/moe.py#L1011-L1047) |
| §1.3 组内分工 | [交错排列权重与 scale](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/weights942.py#L98-L131) · [wave 配对](../src/amd/mono/stages/moe.py#L985-L996) · [两条 MFMA 共用一段激活](../src/amd/mono/stages/moe.py#L1278-L1367) · [读回两份 partial sum](../src/amd/mono/stages/moe.py#L1370-L1391) |
| §1.3 两次量化 | [同一份输入的两种排布](../src/amd/mono/stages/moe.py#L247-L342) · [SwiGLU 和量化](../src/amd/mono/stages/moe.py#L1160-L1202) · [gfx942 的量化上限和 scale](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/mx.py#L20-L46) · [FP4 解包和 FNUZ 格式](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/gfx942.py#L103-L116) |
| §1.4 down 投影 | [6 行和 16 行的由来](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L34-L57) · [shared 分批读取](../src/amd/mono/stages/moe.py#L1946-L1968) · [K step 在 wave 间的分配](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/gemv.py#L272-L284) · [routed 读激活、累加与加权](../src/amd/mono/stages/moe.py#L1475-L1545) · [分配专家、复用激活](../src/amd/mono/stages/moe.py#L1560-L1600) |
| §1.4 合并与分工 | [按 top-6 顺序合并并写给各卡](../src/amd/mono/stages/moe.py#L1847-L1885) · [跨卡求和](../src/amd/mono/stages/moe.py#L1971-L1993) · [LDS 临时区](../src/amd/mono/stages/moe.py#L2005-L2015) · [额外任务的分配](../src/amd/mono/stages/moe.py#L2221-L2232) |
| §2 两轮调度 | [原版 42 行限制](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono_decode.py#L58-L65) · [上游对任务循环和 spill 的说明](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/moe.py#L2067-L2071) · [两次 shared 调用](../src/amd/mono/stages/moe.py#L2152-L2186) · [上游的 Query 投影](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/attention/front.py#L557-L565) |
| §2.1 组数与行数 | [K1 排布](../src/amd/mono/layer.py#L237-L247) · [K2 排布](../src/amd/mono/layer.py#L683-L705) · [runner 默认值](../src/amd/mono/runner.py#L283-L316) · [服务入口](../src/amd/mono_decode.py#L115-L129) |
| §2.2 同步与存储 | [记录区和计数器](../src/amd/mono/layer.py#L57-L62) · [各组读取轮次编号](../src/amd/mono/attention/back.py#L800-L837) · [计数器复用](../src/amd/mono/layer.py#L671-L678) · [双缓冲与临时区](../src/amd/mono/runner.py#L227-L274) |
| §3.1 残差 | [舍入和暂存](../src/amd/mono/stages/seam.py#L143-L175) · [系数投影](../src/amd/mono/stages/seam.py#L239-L278) · [Attention 输出](../src/amd/mono/stages/seam.py#L395-L424) · [FFN seam 布局](../src/amd/mono/layer.py#L520-L532) |
| §3.2–3.3 MoE | [写入两块 tile 和保留 6 列](../src/amd/mono/stages/moe.py#L1092-L1110) · [交错的 gate/up 读回](../src/amd/mono/stages/moe.py#L1370-L1391) · [LDS 分配](../src/amd/mono/stages/moe.py#L1995-L2059) |
| §3.2 共用的 reduction 缓冲区 | [router 写入 partial sum](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/router.py#L81-L86) · [router 的 reduction](../src/amd/mono/stages/moe.py#L356-L387) · [shared down 的 reduction](../src/amd/mono/stages/moe.py#L1818-L1843) |
| §4 路由表 | [建表过程](../src/amd/mono/stages/moe.py#L481-L618) · [索引的布局与读写](../src/amd/mono/stages/moe_shape.py#L163-L279) |
| §5 寄存器与编译结果 | [上游每批预取 4 轮](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/ops.py#L191-L207) · [分批计算地址](../src/amd/mono/stages/seam.py#L177-L216) · [上游寄存器移动指令](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/ops.py#L87-L100) · [资源复算](../tools/inspect-resources.py) |
| §6 权重格式 | [上游专用副本](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/weights942.py#L83-L134) · [按后端对齐](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L847-L877) · [常规路径权重和 scale](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/model_executor/layers/quantization/mxfp4.py#L682-L731) |
| §6 释放权重 | [启动与 fallback 检查](../src/dedup/install_release.py#L17-L105) · [存储归属](../src/dedup/mono_release.py#L21-L100) · [释放和核对](../src/dedup/mono_release.py#L128-L185) |

</details>
