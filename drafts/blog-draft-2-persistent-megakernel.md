# Persistent Megakernel 如何让不同的 Workgroup 协作

假设第一个 kernel 算出一行数据，第二个 kernel 每 32 列算一个 scale，再用它把这 32 个数一起量化。把两个 kernel 放在同一条 stream 上依次执行，等到第二个 kernel 开始时，这一行已经可以读了。

现在把两步合进同一个 kernel。负责量化的 workgroup 算完了自己的 16 列，还要用到旁边那个 workgroup 的 16 列。它怎么知道对方已经写完？如果对方还没被派发，一直等下去会怎样？

把同步交给 kernel 自己处理，除了要知道数据什么时候能读，还得保证写数据的 workgroup 有机会执行。等到把跨卡通信也放进来，还要考虑什么时候才能覆盖上一轮的数据。

下文以 AMD Instinct MI325X（CDNA3，gfx942）上 vLLM 的 [`mono`](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/README.md) 为例。它用于 DeepSeek-V4.1-Flash 的 decode。文中沿用[《AMD CDNA3 如何执行 Tiled GEMM》](https://guoeho.github.io/posts/amd-cdna3-tiled-gemm/)的术语。一个 **workgroup** 对应 HIP 的一个 thread block，源码里也写作 CTA。这里只讨论这份实现采用的同步方式。

---

## 1. 一组线程可以接着算下一个任务

做 Tiled GEMM 时，常见的分工是一个 workgroup 算一个输出 tile。沿用《AMD CDNA3 如何执行 Tiled GEMM》里的例子，输出分成 768 个 tile，就启动 768 个 workgroup。GPU 先派发其中一部分，等有计算单元（CU）释放资源再派发其余的。

也可以只启动 256 个 workgroup。让编号为 0 的那一组依次计算 tile 0、256 和 512，编号为 1 的那一组计算 tile 1、257 和 513，依此类推。任务数不变，每组线程在退出前可以连续处理多个任务。这就是 **persistent kernel** 的一种写法。任务耗时相差较大时，还可以让先完成的组从队列里领取下一个任务。

再向前走一步。如果一组线程算完矩阵乘，还接着做量化、路由和下一次矩阵乘，原来分属多个算子的工作就进入了同一个 kernel。把许多不同的算子合在一起，通常称为 **megakernel**。persistent 说的是一组线程怎样反复取任务，megakernel 说的是一个 kernel 覆盖多少种计算。

### 1.1 小 batch 的 decode 能省下什么

一层 decoder 中，小投影能切出的 tile 有时还没有 CU 多。按算子逐个启动时，前一个 kernel 只剩几个 workgroup 在执行，后一个 kernel 即使只需要已经写好的那部分数据，也得等同一条 stream 上的前一个 kernel 结束。跨 kernel 复用的中间结果还得写入全局内存，不能直接留在寄存器或片上共享存储（LDS）里。

以 40 层、四卡张量并行（TP4）为例。每层的 Attention 和 MoE 末尾各有一次 All-Reduce，一步 decode 就要做 80 次。计算 kernel 的启动次数取决于算子融合的程度。按层数估算，平均每层只要超过 25 次 kernel launch，一步就会超过 1,000 次。用 Graph replay 可以减少 host 提交工作的开销，图中相邻 kernel 的数据依赖仍然存在。

把相邻阶段放在一起，除了减少 launch，还能让每个 workgroup 只等自己要读的数据。同一组接着用的数据可以留在片上。需要别的组读取的结果，仍然要找一个双方都能访问的地方。

### 1.2 一层拆成两个常驻 kernel

在 [MI325X 的 304 个 CU](https://rocm.docs.amd.com/en/docs-6.3.2/reference/gpu-arch-specs.html) 上，原版 `mono` 每次启动 256 个 workgroup。一次 launch 启动的全部 workgroup 称为一个 grid。每组 512 个线程，按 64 个 lane 一个 wavefront（下文简称 wave）分成 8 个 wave。它们常驻的时间只覆盖这一次 launch。

[一层的主要计算](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/layer.py#L1-L15)分成两个 kernel，分别记作 K1 和 K2。K1 准备 query，应用旋转位置编码并写入 KV Cache。K2 读取 KV，计算注意力，完成 O-proj 和前馈网络，还负责两次跨卡求和。

切在这里是因为有些层需要用当前的 query 信息筛选历史 KV。压缩和索引模块可以在两次 launch 之间运行，把选中的行交给 K2。其他层也沿用这两个入口。下面只跟踪 K2 内部的任务。

---

## 2. 一个 workgroup 怎样读到另一个的结果

回到开头的量化。MoE 里的 shared expert 处理所有 token，routed expert 只处理选中它的 token。两者都先做 gate 和 up 两次投影，经 SwiGLU 得到中间激活，量化后再交给 down 投影。

设这一步有 `M` 行。shared expert 在每张卡上的 gate 和 up 各计算 `[M, 5120] × [576, 5120]ᵀ → [M, 576]`。逐元素计算 SwiGLU 后，每行还有 576 列。一个任务只算其中 16 列，而这份实现每 32 列共用一个 FP8 scale。

先看一行的前两个任务。第一个任务算出第 0 至 15 列，第二个任务算出第 16 至 31 列。让负责第二个任务的 workgroup 顺便做量化，它就可以把自己的 16 列留在 LDS，只需从全局内存读回另外 16 列。图中 A 把每个值（value）和本轮的标记（tag）一起写出，B 看到标记匹配后才使用这个值。

```text
workgroup A                          workgroup B
columns 0..15                        columns 16..31
     |                                    |
     v                                    v
global memory: [value, tag]          local LDS: 16 values
     |                                    |
     +---- read when tag matches -------->+
                                          |
                                          v
                              32 values -> one scale
                                          |
                                          v
                              FP8 values and scale
```

两个 workgroup 各有自己的 LDS。一次 `gpu.barrier()` 只能让同组的线程互相等待，B 无法用它判断 A 的进度。把标记和数据一起放在全局内存里，B 就能自己检查。

### 2.1 把标记和数据放在一起

假设同一个地址在上一层留下了数值 7，这一层恰好也要写 7。B 光看数值就没法知道它读到的是哪一轮。为此，`mono` 给每对 K1、K2 分配一个轮次编号 `e`（epoch），K1 使用标记 `2e + 1`，K2 使用 `2e + 2`。

[信箱（mailbox）](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/sync.py#L61-L165)把 4 B 数据和 4 B 标记作为一个 8 B 的单元写出。B 每次把两者一起读回来，标记不符就重读，匹配时使用同一次读取的数据。比如 `e = 5` 时，B 要等的是 K2 的标记 12。

```text
                     data (4 B)     tag (4 B)
                    +------------+------------+
first read          |     7      |     10     |   retry
                    +------------+------------+
second read         |     7      |     12     |   use 7
                    +------------+------------+
```

[shared expert 的相邻任务](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/moe.py#L612-L671)就是这样交接的。标记随轮次变化，下一层可以沿用这块地址，无须在每次启动前把整个信箱清零。

### 2.2 一整块数据共用一个完成标记

如果每 4 B 数据都要附带一个 4 B 标记，传 1 KiB 有效数据就要读写 2 KiB。对于下游总是一起读取的数据，还可以先连续写完一块，再单独发布一个完成标记。

例如 routed expert 的 gate/up 沿 576 列每 64 列切一个任务。对同一个专家，每组最多 6 个 token，需要 `576 / 64 = 9` 个任务。down 计算内积时要读齐这 576 列，因此要等这组任务的 9 个标记。如果专家接收的 token 分了多组，相应的标记也要分组检查。

此时写数据和发标记分成了两步，必须保证接收方看到标记时，先前写入的数据已经可见。[`publish`](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/sync.py#L168-L177) 先让各 wave 用 `s_waitcnt vmcnt(0)` 等待向量访存完成，再让整个 workgroup 同步，最后由指定线程发布标记。读写还要配合相应的内存访问范围，同卡交接使用 device scope，跨卡交接使用 system scope。

选专家时，等待的方向又变了。router 要给 384 个专家打分，每 16 个专家一组，再把长度为 5120 的内积分成 4 段。对一个 token，选出得分最高的 6 个专家之前，需要收齐 `(384 / 16) × 4 = 96` 份计算结果。这里用的是第一种办法，每个部分和都带有自己的标记。

### 2.3 如果写数据的 workgroup 还没开始执行

现在把 GPU 缩小到只有两个 CU，假设每个 CU 只能驻留一个 workgroup。A、B 要写数据，C、D 分别等它们的结果。如果硬件恰好先派发了 C 和 D，会发生什么？

```text
CU 0   C waits for A  -------------------------------> ...
CU 1   D waits for B  -------------------------------> ...

queue  [ A ][ B ]     no free CU
```

只要 C 和 D 自旋时一直占着资源，又没有机制把它们换下去，A 和 B 就没有机会运行。即使所有访存顺序都正确，也等不到新标记。

`mono` 为此做了两层安排。先按每组的 LDS、寄存器和线程数核算能同时驻留多少组，让整个 grid 有条件同时驻留。再检查等待关系，确保需要的结果能由更早的任务产生。例如前面两个相邻任务中，A 写完就能继续执行，不会反过来等 B 量化完才写。

> 即使 A、B、C、D 都已驻留，如果 A 等 C 先读完，C 又等 A 先写完，它们也会互相等下去。除了核算驻留数量，还要检查等待关系中有没有环。

这里每组用掉了一个 CU 一半以上的 LDS，所以 304 个 CU 最多同时驻留 304 组。换一种每个 CU 能驻留多组的 kernel，或采用不依赖其他组自旋等待的任务队列，grid 的选择也会变。

---

## 3. 为什么一个小投影就要用掉 16 KiB LDS

为了算出能驻留多少个 workgroup，先从一笔具体的开销算起。K2 在 Attention 和 MoE 之间要为每个 token 计算 24 个残差混合系数。投影矩阵有 24 行，输入有 `4 × 5120 = 20,480` 维，整个投影可以写成 `[24, 20480] × [M, 20480]ᵀ → [24, M]`。

先在 workgroup 之间切分内积。每组取四路残差各 32 列，合计 128 维。整条内积分给 `20,480 / 128 = 160` 组。再从 `M` 个 token 里取出至多 6 个，记作 `n`。这样，单个 workgroup 当前要算的是 `[24, 128] × [n, 128]ᵀ → [24, n]` 的部分和。

### 3.1 把 128 维内积交给 8 个 wave

这里使用 FP32 矩阵乘加指令 MFMA，一条 `16 × 16 × 4` 指令更新一个 `16 × 16` 的输出 tile。24 行、至多 6 列，只需两个 tile。若一个 tile 交给一个 wave，其余 6 个 wave 就没有这部分工作可做。

[这段投影](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/stages/seam.py#L217-L248)沿内积维继续切分，也就是 split-K。每个 wave 负责其中 16 维，同时算两个 tile。

```text
                K range       rows 0..15       rows 16..23
wave 0           0..15          partial           partial
wave 1          16..31          partial           partial
  ...              ...            ...               ...
wave 7         112..127         partial           partial
                                   |                 |
                                   v                 v
                              sum 8 waves       sum 8 waves
```

一个 CU 有 4 个 SIMD 单元，每个 SIMD 最多驻留 8 个 wave。本例每个 CU 只驻留一个 workgroup，平均每个 SIMD 分到 2 个 wave。一个 wave 无法直接读出另一个 wave 的向量寄存器（VGPR）。所以各 wave 先把部分和写进本组的 LDS，同步后再分工相加，完成这次 reduction。

虽然只有 `24 × n` 个有效输出，暂存时却保留了两个完整 tile。每个 tile 的 256 个 FP32 元素分给 64 个 lane，每个 lane 有 4 个数。因此，8 个 wave 需要 `8 × 2 × 64 × 4 × 4 B = 16,384 B`。让更多 wave 参与计算，代价就是这 16 KiB 空间和额外的同步。

### 3.2 算完以后，下一阶段可以从同一个地址开始

MI325X 每个 CU 有 64 KiB LDS。仅上面一处 reduction 就占了四分之一。把注意力、O-proj、残差更新和 MoE 用到的空间全部加起来，很快就会超过 64 KiB。

关键在于，别的 workgroup 还在做注意力时，本组已经用完的注意力临时数组就可以覆盖了。只须确认本组所有 wave 都已结束对旧数组的访问，后续阶段就能从同一地址开始写。FlyDSL 用 `@fx.union` 描述这种复用。

下面只画一个 workgroup。注意力分段计算和 O-proj 的宽度是示意。后两行取扩展到 `M = 96` 的实际布局，FFN seam 指前馈网络之前的残差更新和归一化。

```text
time       address 0                                      64 KiB
 |         |                                                   |
 |         [ attention split ... ]
 |         [ O-proj ... ]
 |         [ reduction | residual | weights | attention output ]
 |            16 KiB     24 KiB     12 KiB        12 KiB
 |         [ reduce | routing + scratch |    MoE workspace     ]
 v           8 KiB                         47,136 B
```

图中 MoE 工作区约 46 KiB，其后还有 16 B 用于占位和对齐。分时复用后，整组需要的空间取各阶段对齐后的最大值。对照[布局计算](../projects/mono-decode-m96/tools/inspect-resources.py)与[编译记录](../projects/mono-decode-m96/results/mono_compiler_resources.csv)，就能看出哪个阶段决定了 K2 的最终用量。下表使用项目中支持 96 行的扩展版布局，超过 48 行时换用更小的残差存储格式，超过 64 行时又缩小了 MoE 的 reduction 缓冲区。因此，行数增加时用量也会下降。除行数外，各列单位均为字节。

| M | FFN seam | MoE（含末尾占位和对齐） | K2 编译值 |
|---:|---:|---:|---:|
| 42 | 55,552 | 64,224 | 64,224 |
| 64 | 53,248 | 65,376 | 65,376 |
| 80 | 59,392 | 64,256 | 64,256 |
| 96 | 65,536 | 65,536 | 65,536 |
| 97（按当前布局推算） | 65,920 | 66,048 | 超出容量，未编译 |

在 `M = 80` 时，只缩小 FFN seam 并不会减少 K2 的 LDS 用量。到 `M = 96` 时，两者各自都需要完整的 64 KiB。若想再多放一行，两个阶段都要改。

---

## 4. 把信箱放到另一张卡上

前面 B 读 A 的结果时，两组都在一张卡上。现在换成 TP4 下的 O-proj。每张卡算出 `[M, 5120]` 的部分和，要把 4 份结果逐元素相加，并让每张卡都拿到总和。

可以在计算 kernel 结束后调用 RCCL 的 All-Reduce。也可以在[初始化时映射其他卡上的一段显存](https://github.com/vllm-project/vllm/blob/df3bd094a/vllm/models/deepseek_v41/amd/mono/common/peer_memory.py#L43-L94)（peer memory），让计算 kernel 直接把部分和发过去。

测试机上的 8 张 MI325X 通过 XGMI 两两一跳直连，每张卡有 7 条链路通向另外 7 张卡。按[每条链路标称单向 64 GB/s、双向 128 GB/s](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html) 计算，整卡合计[双向 896 GB/s](https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x/platform.html)。TP4 只用其中 4 张卡。

### 4.1 每张卡都在本地求和

固定一个输出位置，假设四张卡分别算出 2、3、5、7。每张卡都把自己的数连同标记写到四张卡上，按来源卡号分开存放，以免多个写入者改同一个位置。

```text
                   destination
source          GPU 0   GPU 1   GPU 2   GPU 3
  GPU 0           2       2       2       2
  GPU 1           3       3       3       3
  GPU 2           5       5       5       5
  GPU 3           7       7       7       7
                 --      --      --      --
local sum        17      17      17      17
```

按列读图，每张卡都能在本地等齐 4 份数据，按相同顺序相加。虽然测试机的拓扑记录还标有缓存一致性和跨卡 32/64 位原子操作支持，这里的求和并不需要让四张卡对同一个地址做原子加。

这样省掉了单独的通信 kernel，跨卡数据传输和等待仍然存在。如果 GPU 0 先算完，它怎样知道 GPU 3 是否已经读过自己写入的 2？

### 4.2 标记只能识别旧数据，不能阻止覆盖

假设所有轮次共用同一个地址。慢卡还在等第 4 轮的标记，快卡已经把它改成了第 5 轮。慢卡即使能认出标记不对，也找不回第 4 轮的数据了。

`mono` 按轮次奇偶使用两块缓冲区。第 4 轮写偶数槽，第 5 轮写奇数槽，第 6 轮才会再次写偶数槽。两块够用，靠的是各卡按相同顺序执行，而且每轮都要收齐所有卡的部分和。

```text
                     epoch 4          epoch 5          epoch 6
buffer                 even             odd              even

slow rank           reading 4   -->   publish 5
                                          |
fast rank           finished 4  -->   wait for 5   -->   reuse even
```

只要慢卡还没读完第 4 轮，它就没有进入第 5 轮，也就发不出第 5 轮的部分和。快卡收不齐第 5 轮的数据，便不能进入第 6 轮。这个推导允许各卡进度不同。如果有一轮跳过了跨卡依赖，就得重新检查两块缓冲区是否够用。

---

## 5. 怎样判断值得融合到哪一步

在 MI325X TP4 上固定输入 8192、输出 512、并发 42，用同一 NUMA 1 卡组只测 decode。关闭 `mono` 时，引擎平均每个输出 token 的耗时（TPOT）为 31.6 ms，输出吞吐为 1,307.6 tok/s。使用项目中扩展后的 `mono` 并释放闲置权重（`SDL304 Dedup`），平均 TPOT 为 22.0 ms，输出吞吐为 1,871.9 tok/s，比关闭 `mono` 高 **43.1%**。

这组[实测](../projects/mono-decode-m96/results/mono_decodebench_arm_summary.csv)比较了两条完整路径。并发 42 时原版也能处理全部 decode step。在 NUMA 0 上同组配对，扩展版的输出吞吐只比原版高 0.26%。因此不能把前面的 43.1% 算成扩大 batch 上限的收益，也不能单独归给省下的通信 kernel。

到了 prefill 或大 batch，如果单个 GEMM 已经能分出足够多的 tile，计算又占了大部分时间，少做几次 kernel launch 对总耗时的影响就会变小。决定融合到哪一步，可以先从 trace 里找出等待最久的那条依赖。如果主要开销在独立通信和紧随其后的残差更新，可以先试自定义 All-Reduce，连同残差相加和 RMSNorm 一起计算。若要把整段 decode 都放进同一个 kernel，还得检查所有阶段的 LDS、寄存器用量和等待关系。

以 CDNA3 为例，每个 wave 最多使用 256 个通用向量寄存器（ArchVGPR），另有最多 256 个累加寄存器（AccVGPR）。同时保留太多中间结果会增加寄存器压力，出现 spill 后还会多出访存。换一个 tile 大小，就要重新核算能驻留的组数。

原版 `mono` 有一个具体的例子。它让每个 workgroup 至多做一个 shared expert 任务。每 6 行有 36 个任务，42 行共 252 个，能分给 256 个 workgroup。多一行就要再加 36 个任务。如何让同一张卡处理 96 行，并在只做 decode 的实例上每卡释放 93.23 GiB 原始权重，见[`mono` 的 M96 扩展](../projects/mono-decode-m96/docs/mechanism-m96-kernel.md)。
