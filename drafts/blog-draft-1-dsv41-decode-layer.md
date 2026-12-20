<!--
TODO(codex):
- 补充站内 frontmatter（title / date / tags / summary）与目录配置。
- 如需要，与站内既有文章（如 amd-cdna3-tiled-gemm、后续 mxfp4-moe 与 persistent-megakernel 博文）建立互链。
- 本文定位：纯模型结构与张量形状数据流（不绑定特定 GPU 或 megakernel 实现）；硬件/常驻 kernel 机制见姊妹篇《Persistent Decode Megakernel 通用原理》。
-->

# 从张量形状看懂 DeepSeek-V4.1-Flash 单层 Decode 数据流：mHC 四路残差、MLA 与 MoE TP4 切分

读懂一个推理优化 kernel 之前，最容易让人卡壳的往往不是汇编或指令，而是**模型这一层到底在算什么、每一步的张量形状怎么变化、多卡之间为什么必须做某种通信**。

以 `DeepSeek-V4.1-Flash`（40 层 MoE，隐藏维 `5120`，每层 1 个 Shared Expert + 384 个 Routed Experts、top-6 路由）为例，本文只聚焦**模型与并行切分的数据流**，不涉及 CUDA/ROCm、LDS 或 persistent kernel。沿着单个 decode step（batch size 记作 `M`）从第 `L-1` 层流到第 `L+1` 层，依次拆解三件事：

1. **整体骨架**：普通单路残差 Transformer 与 `DeepSeek-V4.1` 四路 `mHC` 残差的区别；
2. **`Seam` 衔接层**：4 路残差与 1 路子层主线之间如何合并、压平并动态生成 24 个门控权重；
3. **TP4 并行切分**：为什么 `MoE` 和 `Attention` 都把维度平分到 4 张卡，前半段零通信、末尾却必须把 4 份同形状结果**相加**（`All-Reduce`）而不是拼接。

> **尺寸记号**：全文用 `M` 表示单步 decode 的 token 数（batch size），`H = 5120` 表示隐藏维，`I = 2304` 表示单个专家的中间维（TP4 下每卡 `I_local = 2304 / 4 = 576`）。为让矩阵的“横行竖列”最直观，分块矩阵示意图默认按 **`X × W`** 不转置写法给出，并在对应处附注与 PyTorch `X × W^T` 写法的对照。

---

## 1. 单层全局数据流：普通单路残差 vs 四路 `mHC` 残差

普通 Transformer 的一层 decoder，可以压缩成一条直线：

```text
[上层残差 + 上层 FFN 输出] -> RMSNorm -> Attention -> 残差相加 + RMSNorm -> FFN/MoE -> (交下一层)
```

`DeepSeek-V4.1-Flash` 的 Attention 和 MoE 本身**依然是输入 `[M, 5120]`、输出 `[M, 5120]` 的纯单路模块**。与普通 Transformer 相比，它只在**残差通道**上多了两样东西：

1. **4 路并行残差（`mHC`）**：跨层传递的残差张量从 1 条 `[M, 5120]` 拓宽成 **4 条并行残差 `R [M, 4, 5120]`**。因此在 Attention 与 MoE 进出的衔接处，多了一个 **`Seam` 衔接层**，负责“4 路 ↔ 1 路”的转换（注：正文沿用 `vLLM` 实现代码里的 `Seam` 命名）。
2. **24 个动态门控权重（记作 `G0 / G1 / G2`）**：4 路旧残差怎么混合、子层输出按多大比重加回、以及 4 路新残差怎么压回 1 路，系数不是固定的 `1`，而是由每个 `Seam` 根据当前残差动态算出来的 24 个数（`pre` 4 个 + `post` 4 个 + `comb` `4×4 = 16` 个）。

此外，为了少做一次显存读写，每层 MoE 算完产出 `moe_out [M, 5120]` 后**不在本层末尾立刻加回残差**，而是连同 4 路残差和 24 个门控一起交给**下一层开头的 `Attention Seam`** 顺手合并。

把一个 decoder layer 的 4 个站点连起来看（**实线**表示主线 `[M, 5120]` 激活与子层输出，**虚线**表示绕过子层的 4 路残差 `R` 与 24 个门控 `G`）：

```mermaid
flowchart TD
    subgraph IN["来自第 L-1 层的三份输入"]
        R_in["4 路残差 R_in [M, 4, 5120]"]
        P_in["上层 MoE 输出 prev_moe_out [M, 5120]"]
        G0["上层 FFN Seam 算出的 24 个门控 G0 (pre/post/comb)"]
    end

    subgraph S1["第 1 站：Attention Seam（4↔1 衔接层，详见 §2）"]
        A1["1. 合并更新：用 G0 里的 post/comb 把 prev_moe_out 折入 R_in → R_new [M, 4, 5120]"]
        A2["2. 压平 + 归一化：用 G0 里的 pre 把 R_new 压成 1 条并做 RMSNorm → x_norm [M, 5120]"]
        A3["3. 计算新门控：根据 R_new 算出下一站用的 24 个门控 G1 (pre/post/comb)"]
        A1 --> A2
        A1 --> A3
    end

    R_in -.-> A1
    P_in --> A1
    G0 -.-> A1
    G0 -.-> A2

    subgraph ATTN["第 2 站：MLA Attention（TP4，详见 §4）"]
        AT1["前半段：QKV 投影、位置编码与写入压缩 KV Cache"]
        AT2["后半段：读 KV Cache 计算注意力与两段 O-proj"]
        AT3["All-Reduce #1：4 卡局部和相加 → attn_out [M, 5120]"]
        AT1 --> AT2 --> AT3
    end

    A2 -->|"x_norm [M, 5120]"| AT1

    subgraph S2["第 3 站：FFN Seam（与 Attention Seam 同一套逻辑）"]
        F1["1. 合并更新：用 G1 里的 post/comb 把 attn_out 折入 R_new → R_new2 [M, 4, 5120]"]
        F2["2. 压平 + 归一化：用 G1 里的 pre 把 R_new2 压成 1 条并做 RMSNorm → x_norm2 [M, 5120]"]
        F3["3. 计算新门控：根据 R_new2 算出下一层用的 24 个门控 G2 (pre/post/comb)"]
        F1 --> F2
        F1 --> F3
    end

    A1 -.->|"R_new 绕过 Attention"| F1
    A3 -.->|"G1 专供 FFN Seam"| F1
    A3 -.->|"G1 里的 pre"| F2
    AT3 -->|"attn_out [M, 5120]"| F1

    subgraph MOE["第 4 站：MoE 层（TP4，详见 §3）"]
        M1["Router 选 Top-6 + Shared Expert + Routed Experts + Down Proj"]
        M2["All-Reduce #2：4 卡局部和相加 → moe_out [M, 5120]"]
        M1 --> M2
    end

    F2 -->|"x_norm2 [M, 5120]"| M1

    subgraph OUT["传给第 L+1 层 Attention Seam 的三份输出"]
        R_out["R_new2（成为下一层的 R_in）"]
        P_out["moe_out（成为下一层的 prev_moe_out）"]
        G_out["G2（成为下一层的 G0）"]
    end

    F1 -.->|"R_new2 绕过 MoE"| R_out
    F3 -.->|"G2 专供下一层"| G_out
    M2 -->|"moe_out [M, 5120]"| P_out
```

顺着图只需抓住两条核心规律：
- **Attention 与 MoE 内部看不到 4 路残差，也看不到动态门控**——它们只吃 `[M, 5120]`、吐 `[M, 5120]`。
- **24 个动态门控是“接力”使用的**：`Attention Seam` 消费 `G0`、产出 `G1` 给本层的 `FFN Seam`；`FFN Seam` 消费 `G1`、产出 `G2` 给下一层的 `Attention Seam`。

---

## 2. `Seam` 衔接层：4 路残差公式与算法并行维度

`Attention Seam` 与 `FFN Seam` 是同一套计算逻辑，唯一差别是 `FFN Seam` 入口多一步把 4 张卡的 Attention 局部输出相加（即 `All-Reduce #1`）。把旧残差统一记为 `R_in`，把上一子层刚算完的增量输出（`prev_moe_out` 或 `attn_out`）统一记为 `pend`，对比单路与 4 路残差就一目了然：

```text
Single-stream Transformer (fixed weights = 1):
  R_in [M, 5120]  ---+
                     +--(+)--> R_new = R_in + pend --> RMSNorm --> Attn/MoE
  pend [M, 5120]  ---+

DeepSeek-V4.1 4-stream Seam (dynamic weights from prev Seam):
  R_in [M,4,5120] ---+
                     +--(comb_in, post_in)--> R_new [M, 4, 5120]
  pend [M,5120]   ---+                               |
                     +--(pre_in: 4 -> 1)-------------+--> RMSNorm -> Attn/MoE
                     +--(x hc_fn [24, 20480]^T)------+--> 24 gates (G_out)
```

对单个 token、单个隐藏列来说，三步公式非常直接：

- **单路合并**：`R_new = 1 · R_in + 1 · pend`
- **4 路合并**：`R_new[1, 4] = R_in[1, 4] × comb_in[4, 4] + pend · post_in[1, 4]`（`comb_in` 决定 4 路旧残差怎么按比例混合，`post_in` 决定增量 `pend` 按多大比重折入 4 路新残差）
- **4 压 1**：`x_collapse = Σ_{h=0..3} pre_in[h] · R_new[h]`，随后对 `x_collapse [M, 5120]` 做标准 `RMSNorm`

### 为什么 `Seam` 天然拆成“按列”和“按 token”两种并行？

看清数据依赖就会发现，`Seam` 的三步计算具有截然不同的并行轴（`vLLM` 的 `mono` 源码里将其命名为 `stage_slice`、`stage_norm` 与 `stage_gate`，沿隐藏维每 `COLS = 32` 列切 1 份，即 `5120 / 32 = 160` 份；每份含 4 路残差共 `4 × 32 = 128` 列）：

```mermaid
flowchart TD
    subgraph S_IN["单个 Seam 的三份输入"]
        SR["旧残差 R_in [M, 4, 5120]"]
        SP["子层增量 pend [M, 5120]"]
        SG["上一站 24 个门控 (pre_in[4], post_in[4], comb_in[4,4])"]
    end

    subgraph SLICE["第 1 步（按隐藏列切 160 份，每份 32 列 × 4 路 = 128 列）"]
        SL1["合并更新 4 路残差：R_new [M, 4, 32]"]
        SL2["4 路压 1 路：x_collapse [M, 32] → 写入缓冲 lin"]
        SL3["门控局部投影：R_new[M,128] × hc_fn[24,128]^T + 局部平方和 sq → 写入缓冲 pmix"]
        SL1 --> SL2
        SL1 --> SL3
    end

    SR -.-> SL1
    SP --> SL1
    SG -.-> SL1
    SG -.-> SL2

    subgraph REST["第 2 & 3 步（按 token 切 M 份，每份收齐单个 token 的全 5120 列）"]
        NORM["RMSNorm：收齐 160 份 lin → [M, 5120] → x_norm [M, 5120]"]
        GATE["新门控：收齐 160 份 pmix → 汇总 24 维投影与总平方和 sq → 输出 24 个门控"]
    end

    SL2 -->|"lin: 160 × [M, 32]"| NORM
    SL3 -.->|"pmix: 160 × [M, 25]"| GATE

    subgraph S_OUT["单个 Seam 的三份输出"]
        OUT_R["写回显存 R_new [M, 4, 5120]"]
        OUT_X["x_norm [M, 5120]"]
        OUT_G["新 24 个门控 (pre_out / post_out / comb_out)"]
    end

    SL1 -.->|"R_new 绕过下一站"| OUT_R
    NORM -->|"Attention 用 MXFP8；MoE 用 BF16"| OUT_X
    GATE -.->|"即图 1 的 G1 或 G2"| OUT_G
```

图里有三个在读实现时很有用的数值细节：
1. **多出的第 25 个数 `sq`**：计算 24 个门控前，需要先对整条 `R_new`（`4 × 5120 = 20,480` 个元素）做 RMS 归一化。按列切分的第 1 步顺手算出自己 128 列的平方和 `sq` 并附在 `pmix` 末尾（`24 + 1 = 25` 个数），第 3 步只需把 160 份 `sq` 相加即可得到总平方和，省掉重扫一遍 `R_new`。
2. **20 步 Sinkhorn 迭代**：第 3 步用 `rsqrt(sq / 20480 + eps)` 归一化 24 维投影并做缩放偏置后，前 4 个经 `sigmoid` 得到 `pre_out`，中 4 个经 `2 · sigmoid` 得到 `post_out`，后 16 个排成 `4×4` 矩阵经 `exp` 与 **20 步 Sinkhorn 迭代**（交替按行除行和、按列除列和，压制 40 层叠加后的数值发散）得到 `comb_out`。
3. **`R_new` 的数值表示 vs 计算精度**：显存里的 `R_in` 和 `pend` 本身是 **BF16**，门控系数是 **FP32**，`R_new` 在 FP32 中算出后会立刻执行 `bf16_round`（低 16 位尾数已全为 0）再存回 BF16 显存。区分清楚“实际精度只有 BF16”和“临时用什么容器存”，在后续压缩 GPU 片上共享内存（见姊妹篇）时会非常关键。

---

## 3. `MoE` 层与 TP4 `All-Reduce`：为什么都切 `2304`，一个零通信、一个要相加

`DeepSeek-V4.1-Flash` 每层包含 **1 个 Shared Expert（每个 token 必算）+ 384 个 Routed Experts（每个 token 经 router 选 Top-6）**。在 **TP4** 下，**并不是把 384 个专家分给 4 张卡，而是每张卡都保存全部 384 个专家和 1 个 Shared Expert，只把每个专家的中间维 `I = 2304` 平分到 4 张卡（每卡 `2304 / 4 = 576`）**。

单卡不切分时，一个 SwiGLU 专家的公式如下（按直观的 `X × W` 不转置写法）：
- `G = X × W_gate`，`U = X × W_up`，形状都是 `[M, 5120] × [5120, 2304] = [M, 2304]`，再逐元素算 `H = SiLU(G) ⊙ U`（`[M, 2304]`）。
- `Y = H × W_down`，形状是 `[M, 2304] × [2304, 5120] = [M, 5120]`。

> **关键区分**：同样是 **`2304`**，在第 1 步里是权重矩阵的**输出列数（N 维）**，切开后各卡各算各的列；在第 2 步里是矩阵乘法**沿之求和的内积维度（K 维）**，切开后每张卡只能算出 `2304` 项中的 1/4（`576` 项），所以结果天然是 4 份同形状 `[M, 5120]` 的局部和**相加**。

把两步写成**分块矩阵乘法**（`W1` 代表 `W_gate` 或 `W_up`，`Z` 对应 `G` 或 `U`，`W2` 代表 `W_down`）：

**① `Column-Parallel`（竖切 `W1` 的列：输出切成 4 段独立切片，零通信）**

```text
X [M, 5120]  x  [ W1_0 | W1_1 | W1_2 | W1_3 ]  =  [ Z_0 | Z_1 | Z_2 | Z_3 ]
                  5120 x 576   (each GPU)           M x 576   (each GPU)
```

每张卡 `r`（`r = 0..3`）都拿着完整的 `X [M, 5120]` 和自己那竖条 `W_gate,r / W_up,r [5120, 576]`，独立算出 `H_r = SiLU(X × W_gate,r) ⊙ (X × W_up,r)`（`[M, 576]`）。`SiLU` 与 `⊙` 都是逐元素运算，无需跨卡通信；且第 2 步会直接在各自卡上消费 `H_r`，也不用先拼接（`All-Gather`）。

**② `Row-Parallel`（横切 `W2` 的行：内积求和拆成 4 份，末尾必须相加）**

```text
                                  [ W2_0 ]  576 x 5120  (GPU 0)
                                  [------]
[ H_0 | H_1 | H_2 | H_3 ]   x     [ W2_1 ]  576 x 5120  (GPU 1)
  M x 576  (each GPU)             [------]
                                  [ W2_2 ]  576 x 5120  (GPU 2)
                                  [------]
                                  [ W2_3 ]  576 x 5120  (GPU 3)

=  H_0 x W2_0  +  H_1 x W2_1  +  H_2 x W2_2  +  H_3 x W2_3
=     Y_0      +     Y_1      +     Y_2      +     Y_3
```

每张卡 `r` 算出的 `Y_r = H_r × W2_r` **形状已经是完整的 `[M, 5120]`，不是 `[M, 576]`**。对任意元素 `Y[m, k]`：

`Y[m, k] = Σ_{i=0..2303} H[m, i] · W_down[i, k] = Y_0[m, k] + Y_1[m, k] + Y_2[m, k] + Y_3[m, k]`

因此恢复完整 `Y [M, 5120]` 只有一种做法：4 张卡把各自的 `Y_r` 逐元素**相加**（`All-Reduce (Sum)`），并让每张卡都拿到同一份完整 `Y [M, 5120]`，供下一层 `Attention Seam` 和下一个 `Column-Parallel` 使用。

*与 PyTorch / 推理源码的转置对照：线性层权重通常按 `[out, in]` 存储并写成 `X × W^T`。此时第 1 步写为 `[M, 5120] × [576, 5120]^T → [M, 576]`，第 2 步写为 `[M, 576] × [5120, 576]^T → [M, 5120]`——只是存储转置了，切 `2304` 的含义不变。*

```mermaid
flowchart TD
    X["输入 x_norm2 [M, 5120]（每卡持有完整副本）"]

    subgraph STEP1["第 1 步：Column-Parallel（竖切 W_gate 与 W_up，零通信）"]
        G0_1["GPU 0：gate/up [5120,576] → H0 [M, 576]"]
        G1_1["GPU 1：gate/up [5120,576] → H1 [M, 576]"]
        G2_1["GPU 2：gate/up [5120,576] → H2 [M, 576]"]
        G3_1["GPU 3：gate/up [5120,576] → H3 [M, 576]"]
    end

    X --> G0_1
    X --> G1_1
    X --> G2_1
    X --> G3_1

    subgraph STEP2["第 2 步：Row-Parallel（横切 W_down，各卡原地算局部和）"]
        G0_2["GPU 0：H0 × W2_0 [576,5120] → Y0 [M, 5120]"]
        G1_2["GPU 1：H1 × W2_1 [576,5120] → Y1 [M, 5120]"]
        G2_2["GPU 2：H2 × W2_2 [576,5120] → Y2 [M, 5120]"]
        G3_2["GPU 3：H3 × W2_3 [576,5120] → Y3 [M, 5120]"]
    end

    G0_1 -->|"留在本卡"| G0_2
    G1_1 -->|"留在本卡"| G1_2
    G2_1 -->|"留在本卡"| G2_2
    G3_1 -->|"留在本卡"| G3_2

    AR["All-Reduce (Sum)：Y = Y0 + Y1 + Y2 + Y3 → [M, 5120]"]
    G0_2 --> AR
    G1_2 --> AR
    G2_2 --> AR
    G3_2 --> AR

    OUT["4 张卡各自拿到同一份完整 Y [M, 5120]"]
    AR --> OUT
```

> **顺手区分三个易混术语**：
> - **`All-Reduce`**：跨多张 GPU 把同形状局部和**相加**，并让**每张卡**都拿到总和。
> - **`All-Gather`**：跨多张 GPU 把不同切片**拼接**起来（上述路径没有用到）。
> - **`reduction`**：在 GPU kernel 语境下，通常指**单张卡内部**（如一个 CTA 里的多个 wave）把拆分累加的部分和相加。

### MoE 内部的 7 个逻辑子步

在 `DeepSeek-V4.1-Flash` 的量化推理实现（`mono` `moe.py`）中，从 `x_norm2 [M, 5120]` 到 `moe_out [M, 5120]` 细分为 7 步：

| 顺序 | 名称 | 输入 → 输出 | 作用与原因 |
|---:|---|---|---|
| 1 | `xq` | `x_norm2` → `X8R`（MXFP8）+ `X8`（FP8） | 路由专家与共享专家的 `amax` 下限不同（`1e-10` vs `1e-4`），分开量化以对齐原精度 |
| 2 | `router` | `[M, 5120] × [384, 5120]^T` → `LOGIT` | 每卡完整复制 router 权重，给每个 token 对 384 个专家打分 |
| 3 | `route` | 汇总 `LOGIT` → Top-6 与活跃专家集 `U` | 共 `P = 6M` 个 `(token, expert)` 选择；去重得 `\|U\| ≤ min(6M, 384)`，未命中专家直接跳过 |
| 4 | `shared` | `[M, 5120] × [576, 5120]^T` → `SMID / SMQ` | Shared Expert 每个 token 必算，按每 32 个元素量化供 `down` 使用 |
| 5 | `ug` | 仅对活跃集 `U` 算 `gate/up` → `MID` | `up/gate` 缩写；权重为 4-bit MXFP4，算完 `SiLU(gate)⊙up` 量化为 MXFP8 |
| 6 | `down` | `MID + SMQ` → 4 份局部和 `[M, 5120]` | 将命中的 6 个路由专家（乘路由权重）与 Shared Expert 的 `down_proj` 相加，按 Row-Parallel 输出本卡局部和 |
| 7 | `reduce` | 4 卡局部和相加 → `moe_out [M, 5120]` | 完成 `All-Reduce #2`，留给下一层 `Attention Seam` 合并 |

---

## 4. `Attention` 回顾：标准 MHA 切分与 MLA 两处差异

Attention 的 `QKV → O-proj` 与 MoE 是同一个镜像结构——把“中间维 `2304`”换成“注意力头总宽度 `N_h × d_h`”就行。

先用**标准 MHA + 示意数字**（假设 `H = 5120`，共 `N_h = 32` 头、每头 `d_h = 128`、总头宽 `D_all = 4096`；**非 `DeepSeek-V4.1` 真实头数**）展开 TP4 切分（每卡分 `8` 个头、`D_local = 1024`）：

1. **`QKV` 投影 = `Column-Parallel`（按输出头竖切，零通信）**：

```text
X [M, 5120]  x  [ W_Q,0 | W_Q,1 | W_Q,2 | W_Q,3 ]  =  [ Q_0 | Q_1 | Q_2 | Q_3 ]
                  5120 x 1024  (each GPU)              M x 1024  (8 heads/GPU)
```

   `W_K / W_V` 同理竖切；Decode 时新算出的 `K_r, V_r` 直接写入本卡 KV Cache，零通信。

2. **Attention 计算（按头完全独立，零通信）**：对本卡任意头 `h`，当前 token 的 `q [1, 128]` 只与本卡 KV Cache 中该头历史长度 `L` 的 `K_h, V_h [L, 128]` 交互：
   - 打分：`q [1, 128] × K_h^T [128, L]` → `[1, L]`
   - 加权求和：`Softmax(score / √128) [1, L] × V_h [L, 128]` → `[1, 128]`
   32 个头互不交互，每卡拼好自己的 8 个头得到 `O_r [M, 1024]`，依然零通信。

3. **`O-proj` = `Row-Parallel`（按输入头维横切，末尾必须相加）**：

```text
                                  [ W_O,0 ]  1024 x 5120  (GPU 0)
                                  [-------]
[ O_0 | O_1 | O_2 | O_3 ]   x     [ W_O,1 ]  1024 x 5120  (GPU 1)
  M x 1024  (each GPU)            [-------]
                                  [ W_O,2 ]  1024 x 5120  (GPU 2)
                                  [-------]
                                  [ W_O,3 ]  1024 x 5120  (GPU 3)

=  O_0 x W_O,0  +  O_1 x W_O,1  +  O_2 x W_O,2  +  O_3 x W_O,3
=      Y_0      +      Y_1      +      Y_2      +      Y_3   (each [M, 5120])
```

   末尾同样通过 `All-Reduce (Sum)` 得到完整 `Y [M, 5120]`（即 `All-Reduce #1`）。

| 环节 | MoE | 标准 MHA Attention | 跨卡通信 |
|---|---|---|---|
| 第 1 步（`Column-Parallel`） | 竖切 `W_gate / W_up`（`2304 → 576`） | 竖切 `W_Q / W_K / W_V`（`32 头 → 8 头`） | 否 |
| 中间计算 | 逐元素 `SiLU(G) ⊙ U` | 按头独立 `Softmax(QK^T/√d)·V` | 否 |
| 第 2 步（`Row-Parallel`） | 横切 `W_down`（`2304 → 576`） | 横切 `W_O`（`4096 → 1024`） | 否（局部和） |
| 末尾汇总 | 4 份 `[M, 5120]` 相加（`All-Reduce #2`） | 4 份 `[M, 5120]` 相加（`All-Reduce #1`） | 是 |

**`DeepSeek-V4.1-Flash`（MLA）的两处差异**（依据 `vLLM` `amd/mono/attention/back.py`）：
- **压缩 KV Cache**：不像标准 MHA 为每个头单独存一整份 `K/V`，而是把历史键/值压进共享的压缩表示（前置准备阶段构建包含 top-k 压缩行与窗口行的 key table，计算注意力时各卡按本卡头读取并反量化）。
- **两段式 `O-proj`（`wo_a → wo_b`）**：各头经 `combine` 汇总成 `XO` 后，先乘 `wo_a` 压到中间缓冲 `X8B`，再乘 `wo_b` 映射到本卡局部和 `out [M, 5120]`。

尽管多了压缩和两段投影，TP4 的通信规律没有变：头与头之间在各卡本地算完，`wo_b` 末尾仍然靠 `All-Reduce #1` 相加还原完整 `[M, 5120]`。

---

## 5. 往下看：当这些计算落到 GPU 上

单从模型数学看，一层 `DeepSeek-V4.1-Flash` 只有清晰的一条流水：`Attention Seam → MLA Attention → FFN Seam → MoE`，中间夹着两次 `All-Reduce`。但如果按默认方式逐算子启动 GPU kernel，小 `M` Decode 下 40 层会被拆成 1,000+ 次 kernel launch 和 80 次独立通信，GPU 大量时间都耗在空转气泡与显存往返上。

下一篇《Persistent Decode Megakernel 通用原理（以 MI325X 为例）》会从通用 GPU 体系结构出发，拆解如何把这样一张计算图塞进常驻 kernel 并融合跨卡通信。
