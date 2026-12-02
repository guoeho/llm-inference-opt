# 三条 MXFP4 MoE GEMM 路径的数值与数据流机制

本文用同一条数学主线说明 MI325X（gfx942）上三条 MXFP4 MoE 路径的底层原理（按 **`<HBM 权重存储格式>-<计算精度>`** 命名：`MXFP4-W4A16`、`MXFP4-W4A8`、`INT4-W4A8`）：MXFP4 的块级 scale 为何无法直接进普通 MFMA、三条路径各自如何处理 scale、`MXFP4-W4A8` 的逐位映射如何推导，以及 `INT4-W4A8` 加载期重排为何减少热循环指令。实测性能与迭代记录见 [mi325x-exact-fp8.md](mi325x-exact-fp8.md) 与 [mi325x-packed-int4.md](mi325x-packed-int4.md)。

![MI325X Three MXFP4 MoE GEMM Paths Dataflow](../results/fig7_moe_three_paths_dataflow.svg)

---

## 1. 核心瓶颈：K32 块级 Scale 与普通 MFMA 的矛盾

对单个路由专家，MoE 由两次投影组成（DeepSeek-V4.1-Flash：`H = 5120`、`I = 2304`，路由 top-6）：
- **GEMM1**：$`x_{[M,H]} \times W_{13,[2I,H]}^\top \to [\text{gate}, \text{up}]`$，经 $`\text{SiLU}(\min(\text{gate}, 10)) \times \text{clamp}(\text{up}, -10, 10)`$ 得中间激活 $`h_{[M,I]}`$；
- **GEMM2**：$`h_{[M,I]} \times W_{2,[H,I]}^\top \to o_{[M,H]}`$，乘路由权重后按 token 求和输出 BF16。

将任一次专家投影统记为 $`Z[m,n] = \sum_{k=0}^{K-1} A[m,k] W[n,k]`$。MXFP4 权重由 **4-bit E2M1 浮点值** 与 **每 32 个 K 元素共享 1 个 E8M0 scale**（纯 2 的幂 $`2^{e_b - 127}`$）组成：

$$
W[n,k] = s_{MX}[n, \lfloor k/32 \rfloor] \cdot Q_{\text{FP4}}[n,k]
$$

以 `K = 128`（4 个 K32 块，块内未缩放乘积和记为 $`P_0, P_1, P_2, P_3`$）为例：

```text
普通无块级 scale：  Z[m,n] =     P0 +     P1 +     P2 +     P3
MXFP4 块级 scale：  Z[m,n] = s0·P0 + s1·P1 + s2·P2 + s3·P3
```

**硬件约束**：MI325X（gfx942）没有原生 MXFP4 scaled MFMA，只有普通 BF16 和 FP8 MFMA（dense FP8 峰值是 BF16 的 2×）。普通 MFMA 将所有乘积累入同一个 FP32 累加器，无法在 `K` 维累加结束后再分别乘回每 32 项一变的 $`s_b`$。

两条 W4A8 路径在执行每次 GEMM 前，均先对输入激活做**动态逐 token FP8 量化**：$`A[m,k] \approx s_A[m] Q_A[m,k]`$。因为 $`s_A[m]`$ 不随 `k` 变化，可直接提到 $`\sum_k`$ 外面在输出阶段乘回；真正挡住 FP8 MFMA 的只有随 `k` 变化的权重块级 scale $`s_b`$。三条路径的分叉，正对应三种处理 $`s_b`$ 的方式：

| 路径 | 处理 K32 scale 的方式 | 有效点积形式 | 权重误差 | 计算指令 |
|---|---|---|---|---|
| **`MXFP4-W4A16`**（基线） | 留在 K-loop 内：逐块解码为 BF16 并乘 $`s_b`$ | $`\sum_k A_{\text{BF16}} \cdot \text{BF16}(s_b Q_{\text{FP4}})`$ | **0** | BF16 MFMA（1×） |
| **`MXFP4-W4A8`**（Triton，零重量化） | 按行提出公共 $`2^{\text{ref}}`$；块内剩余 $`2^{\Delta_b}`$ 折进 FP8 指数域 | $`s_A[m]\,2^{\text{ref}[n]} \sum_k Q_A \cdot \text{FP8}(2^{\Delta_b} Q_{\text{FP4}})`$ | **0** | FP8 MFMA（2×） |
| **`INT4-W4A8`**（CK，加载期重量化） | 加载期将整行 160 个 $`s_b`$ 重定量压成 1 个 $`s_W[n]`$ | $`s_A[m]\,s_W[n] \sum_k Q_A \cdot \text{FP8}(Q_{\text{INT4}})`$ | W13 12.91% L2 | FP8 MFMA（2×） |

`MXFP4-W4A16` 逻辑最直接，但既受限于 1× BF16 算力，又因 K-loop 内大量 BF16 解包指令把小 M 有效带宽压在 44.2%。下面展开两条 W4A8 路径的底层实现。

---

## 2. `MXFP4-W4A8`（自研 Triton SWAR，零重量化）

这条路径的目标是**既不重量化原权重，也不在 K-loop 中做浮点乘法**，直接把 MXFP4 权重解码为精确 FP8 喂给 FP8 MFMA。

### 2.1 指数拆分：把块级 Scale 折进 FP8 指数位

由于 MXFP4 的块 scale 是纯 2 的幂（$`s_b = 2^{e_b - 127}`$），对输出通道 `n` 的整行权重，可以先提取一个整行共享的参考指数 `ref`，把每块 scale 拆成「行尾公共缩放」与「块内残差位移」两部分：

$$
s_b \cdot Q_{\text{FP4}} = 2^{\text{ref}} \cdot \bigl(2^{\Delta_b} \cdot Q_{\text{FP4}}\bigr), \qquad \Delta_b = (e_b - 127) - \text{ref}
$$

$`2^{\text{ref}}`$ 不依赖 `k`，可以提到 $`\sum_k`$ 外面与 $`s_A[m]`$ 在 epilogue 一次乘回；剩下的 $`2^{\Delta_b} \cdot Q_{\text{FP4}}`$ 则在寄存器里直接表示成一个 **CDNA3 FP8（E4M3FNUZ）** 数。要使这种表示对整行所有非零元素**完全无损且不落入 subnormal**，只需比对两种格式的动态范围：

- **E4M3FNUZ 编码**：`[S(1) | E(4, bias=8) | M(3)]`，normal 指数为 `E = 1..15`（对应 $`2^{-7} \dots 2^{7}`$），最大有限值为 240，最小正 normal 为 $`2^{-7}`$；`0x80` 保留为 NaN（无 `-0`）。
- **E2M1 非零幅值**：最小为 $`0.5 = 2^{-1}`$，最大为 $`6.0 = 1.5 \times 2^{2}`$，尾数仅 1 bit（远小于 E4M3 的 3 bit，零尾数舍入）。
- **推导 $`\Delta_b`$ 合法区间**：
  - 上界：最大幅值缩放后需满足 $`6.0 \times 2^{\Delta_b} \le 240 \implies \Delta_b \le 5`$（此时最大为 192）；
  - 下界：最小非零值缩放后需保持 normal，即 $`0.5 \times 2^{\Delta_b} \ge 2^{-7} \implies \Delta_b \ge -6`$。

因此，只要令 $`\text{ref} = \max(e_b) - 127 - 5`$（把行内最大块锚定在 $`\Delta_{\max} = +5`$），整行所有块落入 `[-6, 5]` 的充要条件就是**行内 E8M0 指数跨度满足**：

$$
\max(e_b) - \min(e_b) \le 5 - (-6) = 11
$$

对 DeepSeek-V4.1-Flash 全部 40 层（169.9 亿个 E8M0 scale）的只读审计确认：W13 最大行内跨度为 **6**、W2 为 **7**，全部远小于 11 且无 NaN 码 255（见 [mxfp4_fp8.py](../src/mi325x_exact_fp8/mxfp4_fp8.py#L44-L54)）。因此全模型 100% 的权重行均可无损折入 E4M3FNUZ normal 表示。

### 2.2 寄存器合成：8 项 LUT、无进位加法与逐位手推

对一个 E4M3FNUZ normal 字节，将其数值乘以 $`2^{\Delta_b}`$ 等价于在 4-bit 指数域（位于 `bits[6:3]`）上加 $`\Delta_b`$，即对整个字节做整数加法 **`+ (delta_b << 3)`**。

基于这一点，我们把每个 E2M1 幅值码（`mag = code & 7`）在 $`\Delta_b = 0`$ 时的 E4M3FNUZ 编码拆成**公共基值 `0x38`**（即 $`0.5 = 2^{-1}`$ 的编码 `0b0_0111_000`）加上一个固定 8 字节偏移表（LUT）：

| `mag` | E2M1 值 | $`\Delta = 0`$ 时的 E4M3FNUZ | 相对 `0x38` 的 LUT 偏移 | 零值掩码 |
|---:|---:|---:|---:|---:|
| `0` | `0.0` | `0x00` | `0x00` | **`0x00`**（将 `-0` 清零，防 FNUZ NaN `0x80`） |
| `1` | `0.5` | `0x38` | `0x00` | `0xff` |
| `2` | `1.0` | `0x40` | `0x08` | `0xff` |
| `3` | `1.5` | `0x44` | `0x0c` | `0xff` |
| `4` | `2.0` | `0x48` | `0x10` | `0xff` |
| `5` | `3.0` | `0x4c` | `0x14` | `0xff` |
| `6` | `4.0` | `0x50` | `0x18` | `0xff` |
| `7` | `6.0` | `0x54` | `0x1c` | `0xff` |

加载期将每块的 $`\Delta_b`$ 预先折成 1 字节的 **`base_b = 0x38 + (delta_b << 3)`**（随后即可释放原 E8M0 scale 存储，每卡省 7.91 GiB）。推理时对任一权重，只需 `LUT[mag] + base_b` 再贴符号位。

**逐位手推示例**：设原权重 `code = 0b1011`（`-1.5`，`sign = 1, mag = 3`），所在块 `e_b = 129`（$`s_b = 2^{129-127} = 4`$，真实权重 = −1.5 × 4 = **−6.0**），该行最大指数 `hi = 131`：
1. **加载期**：`ref = 131 - 127 - 5 = -1`（行尾公共因子 $`2^{-1} = 0.5`$）；`delta_b = (129 - 127) - (-1) = +3`；`base_b = 0x38 + (3 << 3) = 0x50`。
2. **K-loop 寄存器合成**（[aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py#L105-L129)）：
   - 用 `v_perm_b32` 查 8 字节 LUT（常量 `$8 = 0x1c181410`、`$9 = 0x0c080000`），`mag = 3` 取出 **`0x0c`**；
   - 用 `v_add_u32` 加 `base_b`：`0x0c + 0x50 = 0x5c`（`0b0_1011_100` → $`2^{11-8} \times 1.5 = 12.0`$）；
   - 贴入符号位 `0x80` 并与零值掩码相与 → **`0xdc`**（E4M3FNUZ 中的 **−12.0**），直接送入 FP8 MFMA。
3. **Epilogue 乘回**：乘上行尾 $`2^{\text{ref}} = 0.5`$，−12.0 × 0.5 = **−6.0**，与原权重**逐位一致**。

**SWAR 4 字节并行无进位保证**：因为 $`\Delta_b \in [-6, 5]`$ 锁定 `base_b ∈ [0x08, 0x60]`，加上 `LUT ∈ [0x00, 0x1c]` 后每个字节严格位于 `[0x08, 0x7c] < 0x80`——既不覆盖符号位，也**绝不向高位相邻字节产生进位**。把 K 维相邻 4 个 packed 字节拼成一个 `uint32`，16 条向量指令即可成对解出 8 个精确 FP8 权重（4 个低 nibble + 4 个高 nibble）。

---

## 3. `INT4-W4A8`（AITER CK）：加载期重定量与布局预排

`INT4-W4A8` 走的是另一条思路：在模型加载期将每个专家权重转换为**逐输出通道单 scale 的对称 INT4**（见 [dsv41_packed_int4.py](../src/mi325x_packed_int4/dsv41_packed_int4.py)）。以 GEMM1（`K = 5120`）为例，整行 160 个 E8M0 block scale 被压缩为 1 个 FP32 `sW[n]`，从而把权重 scale 彻底移到 $`\sum_k`$ 外面。

### 3.1 加载期重定量：逐行 MSE Clipping 搜索

先将 MXFP4 解码回临时 FP32 行向量 `w = W[n, :]`，记 `amax = max(|w|)`，在 7 个裁剪比例上搜索最小均方误差的对称 INT4 刻度（整数取 `[-7, 7]`）：

```text
对每个候选 r ∈ {1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70}：
    s = amax * r / 7
    Q = clamp(round(w / s), -7, 7)
    error = sum_k((s * Q[k] - w[k])²)
保留 error 最小的 Q 与 sW[n] = s
```

`r` 越小，相邻刻度间距 `s` 越密（舍入误差降）但截断范围 `[-7s, 7s]` 越窄（截断误差升）；网格搜索逐行取两者的 MSE 平衡。代价是整行共用 1 个刻度必然引入重构误差（第 0 层 W13 相对 L2 为 12.91%）。

### 3.2 加载期布局适配：Tile 重排与字内元素预排

量化完成后，加载期调用上游 AITER 工具按 CK kernel 的读取约定重排存储，把布局转换开销移出推理热循环：
1. **Tile 重排（`shuffle_weight`）**：按 `[16, 32]`（N×K）分块连续存放，对齐 MFMA warp 访存（[ROCm AITER `shuffle.py`](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/ops/shuffle.py#L194)）。
2. **8×INT4 打包与字内预排（`rearrange_4bit_elements`）**：每 8 个 4-bit 权重装入 1 个 `uint32`（4 字节）。CK 汇编解包固定将 **`byte0` 与 `byte2` 配对、`byte1` 与 `byte3` 配对**，先取两字节低 4 位写入低 16 bit、再右移 4 位取高 4 位写入高 16 bit，最终输出两个各含 4 个 FP8 的向量寄存器（[ROCm CK `amd_inline_asm.hpp`](https://github.com/ROCm/composable_kernel/blob/96afae1d54fc79c26857de7e1683b0dde1ff3c6f/include/ck/utility/amd_inline_asm.hpp#L59)）：

```text
顺序打包：  byte0=[a,b] byte1=[c,d] byte2=[e,f] byte3=[g,h]
  → byte0+byte2 低/高4位 => reg0 = [a, e, b, f]（顺序错乱）

加载期预排：byte0=[a,c] byte1=[e,g] byte2=[b,d] byte3=[f,h]
  → byte0+byte2 低/高4位 => reg0 = [a, b, c, d]（直接就位）
  → byte1+byte3 低/高4位 => reg1 = [e, f, g, h]（直接就位）
```

由于重排已在加载期完成，CK 在热 K-loop 中无需额外 shuffle，使 `M = 8192` 下 `INT4-W4A8` 的 `VALU/MFMA`（3.78）低于 `MXFP4-W4A8`（4.58），大 M 算力领先约 10%。

---

## 4. 三条路径核心取舍速查

| 维度 | `MXFP4-W4A16`（基线） | `MXFP4-W4A8`（Triton） | `INT4-W4A8`（CK） |
|---|---|---|---|
| **权重误差 / 可用 KV** | 0 误差 · 79.92 GiB | **0 误差** · 79.87 GiB（释放原 scale 后持平） | W13 12.91% L2 · 78.63 GiB |
| **M=16 带宽 / M=8192 算力** | 44.2% / 494 TFLOPS | **63.9%** / 853 TFLOPS（1.73×） | 59.5% / **940 TFLOPS（1.90×）** |
| **MI325X E2E 吞吐（8K/1K）** | 1.00× | **+19.7% – +23.2%** | **+45.2% – +52.8%** |
| **适用场景** | 参考基线 | 要求保留原 MXFP4 权重数值 | 追求最高吞吐且可接受逐通道重量化 |
