# MI325X 上的 MXFP4 → 逐通道 INT4 转换与 CK A8W4 执行机制

本文聚焦 MI325X（gfx942）上的 **`INT4-W4A8`** 路径（用于 MoE 专家的 `W13` / `W2` GEMM）：如何在保持 4-bit 权重压缩存储的前提下，将 MXFP4 权重在加载期转为逐通道 INT4 并按 AITER / CK 约定预排，再在寄存器中快速解包为 **E4M3FNUZ** 送入 FP8 MFMA。

核心加载适配见 [dsv41_packed_int4.py](../src/mi325x_packed_int4/dsv41_packed_int4.py)，GEMM1 Epilogue 的 `swiglu_limit=10` 融合补丁见 [aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch)，性能实测与 Expert TP 扩展分析见 [mi325x-int4-w4a8.md](mi325x-int4-w4a8.md)。

---

## 0. 问题背景：把权重 Scale 从 K 维求和内部移到外部

MI325X 上 FP8 矩阵乘（FP8 MFMA）的峰值算力是 BF16 的 2 倍，但硬件没有原生 MXFP4 scaled MFMA。

对单个专家的一次 GEMM $`Z[m,n] = \sum_{k=0}^{K-1} A[m,k] W[n,k]`$，MXFP4 权重的每个真实值由 4-bit E2M1 浮点值与每 32 个 K 元素共享的 E8M0 块级 scale 相乘得到（记块号 $`b = \lfloor k/32 \rfloor`$，固定输出通道 `n` 时将 $`s[n,b]`$ 简记为 $`s_b`$）：

$$
W[n,k] = s_b \cdot Q_{\text{FP4}}[n,k]
$$

- 激活侧经动态逐 token FP8 量化后，$`A[m,k] \approx s_A[m] \cdot Q_A[m,k]`$；$`s_A[m]`$ 不随 `k` 变化，可以提到 $`\sum_k`$ 外面统一乘回。
- 权重侧的 $`s_b`$ 每 32 个 K 元素变化一次。以 `K = 128`（4 个 K32 块，块内未缩放乘积和记为 $`P_0, P_1, P_2, P_3`$）为例：

```text
No block scale:   Z[m,n] =    P0 +    P1 +    P2 +    P3
MXFP4 K32 scale:  Z[m,n] = s0·P0 + s1·P1 + s2·P2 + s3·P3
```

普通 FP8 MFMA 将所有乘积连续累入同一个 FP32 累加器，无法在 K 维累加结束后再分别乘回各块 $`s_b`$。因此，**`INT4-W4A8` 的核心思路非常直接：在模型加载期把整行权重重量化为逐输出通道单 scale 的 INT4**——让权重侧 scale 也彻底不再依赖 `k`，把推理热循环（K-loop）化简为纯粹的“读 4-bit → 转 FP8 → 做 FP8 MFMA”。

沿着这条思路落地，需要依次解决三个层面的问题：
1. **数学与加载期重量化**：如何把带 K32 scale 的 MXFP4 权重压成逐输出通道 INT4，同时尽量压低重构误差；
2. **寄存器内解包**：在 K-loop 里，如何用最少指令把 INT4 权重展开为 FP8 送入 FP8 MFMA；
3. **加载期布局预排与两阶段执行**：如何按硬件指令的取数习惯与 MFMA 访存规律在加载期把权重排好，并串起 MoE 的两次专家 GEMM。

---

## 1. 数值约定与等价点积：为什么 Scale 可以提到求和号外面

AITER 的 CK A8W4 路径约定：**权重以 packed INT4 保存，每个输出通道整行共享一个 FP32 scale**。与原始 MXFP4 的 scale 共享范围对照如下：

| 数据表示 | 谁共享一个 scale | 单专家单次 GEMM 的 scale 形状 | `W13`（`K = 5120`）每行 scale 数 |
| --- | --- | --- | ---: |
| MXFP4 权重 | 每输出通道内连续 32 个 K 元素 | `[N, K/32]`（E8M0 `uint8`） | **160** |
| CK A8W4 的 INT4 权重 | 每输出通道整行 K 个元素 | `[N, 1]`（`FP32`） | **1** |

这样，权重和激活沿 K 维都只剩整行共享的 1 个 scale：
- **权重侧（加载期静态逐通道）**：对输出通道 `n`，整行权重近似为 $`W[n,k] \approx s_W[n] \cdot Q_W[n,k]`$，其中 $`Q_W[n,k]`$ 为 INT4 权重，通道 scale $`s_W[n]`$ 不随 `k` 变化。
- **激活侧（推理期动态逐 token）**：每次 GEMM 前由 [AITER 动态量化](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/ops/quant.py#L84) 将 BF16 激活 $`A`$（`[M, K]`）逐行转为 E4M3FNUZ 激活 $`Q_A`$（`[M, K]`）与 FP32 行 scale $`s_A`$（`[M, 1]`），即 $`A[m,k] \approx s_A[m] \cdot Q_A[m,k]`$，$`s_A[m]`$ 同样不随 `k` 变化。

执行时，CK kernel 在寄存器中将 INT4 权重 $`Q_W`$ 解包转换为 FP8，再与 FP8 激活 $`Q_A`$ 做 FP8 × FP8 MFMA。把两者代入点积 $`Z[m,n] = \sum_k A[m,k] W[n,k]`$，由于 $`s_A[m]`$ 和 $`s_W[n]`$ 都与求和下标 `k` 无关，可以双双提到 $`\sum_k`$ 外面，留到 epilogue 统一乘回：

$$
Z[m,n] \approx s_A[m] \cdot s_W[n] \cdot \sum_{k=0}^{K-1} Q_A[m,k] \cdot \text{FP8}\bigl(Q_W[n,k]\bigr)
$$

---

## 2. 加载期重量化：从 MXFP4 到逐通道 INT4

确定了逐通道 INT4 的目标表示，第一步是在模型加载期把 checkpoint 里的 MXFP4 权重转换成 INT4 权重 $`Q_W`$ 与逐通道 scale $`s_W`$。这一步只依赖静态权重，在加载完成时执行一次即可，推理阶段不再触碰原 MXFP4 数据。

### 2.1 先解码回 FP32：消除块间 Scale 差异

原始 MXFP4 checkpoint 以 `uint8 [N, K/2]` 打包保存权重（每字节低/高 4 位各存 1 个 FP4），以 `uint8 [N, K/32]` 保存 E8M0 scale。由于同一行内每 32 个元素各自乘着不同的块级 scale $`s_b = 2^{e_b - 127}`$，无法直接在 4-bit 编码上做整行统一量化，因此加载代码（[`dequant_mxfp4`](../src/mi325x_packed_int4/dsv41_packed_int4.py#L90-L100)）先按专家逐个解包并乘回各自块的 scale，恢复真实权重：

```text
Q_FP4  = e2m1_lut[unpack_nibble(w_uint8)]   # FP32 [N, K]
s      = 2 ** (scale_uint8.float() - 127)   # FP32 [N, K/32]
W[n,k] = s[n, k // 32] * Q_FP4[n, k]        # FP32 [N, K]
```

这里的 FP32 权重只是单个专家转换期间的临时缓冲，量化并打包完成后立即释放，不会常驻显存。

### 2.2 逐输出通道对称 INT4 量化与 MSE 裁剪搜索

接下来，[`int4_per_channel`](../src/mi325x_packed_int4/dsv41_packed_int4.py#L60-L75) 对每一行已恢复的 FP32 权重 `w = W[n, :]` 执行[逐通道对称均匀量化](https://huggingface.co/docs/transformers/main/quantization/concept_guide#map-values-to-fewer-bits)，求解该行的 INT4 权重 $`Q_W[n, :]`$ 与通道 scale $`s_W[n]`$（本节固定单行时简记为 `Q` 与 `s`，使 `w ≈ s · Q`）。为保持正负对称，实现从 INT4 范围 `[-8, 7]` 中选用 `[-7, 7]`，因此重构值 `s · Q` 只能落在均匀刻度 `-7s, -6s, ..., 0, ..., +7s` 上，其中 `s` 就是相邻刻度的量化步长。

最朴素的做法是按整行最大幅值 `amax = max(|w|)`，将 `[-amax, amax]` 直接映射到 `[-7, 7]`，设 `s = amax / 7`。但只要行内存在少数极大值，`amax` 偏大会使刻度间距 `s` 整体变大，行内其余大部分权重与最近刻度 `s · Q` 的偏差随之放大。

因此，实现引入裁剪比例（clipping ratio）`r ∈ (0, 1]`，主动把原权重裁剪到 `[-r·amax, r·amax]`（将超出的极大值截断在边界），再把这段区间映射到 `[-7, 7]`，得到更小的步长 `s = r·amax / 7`：减小 `r` 可以缩小间距 `s`，让区间内权重更贴近 `s · Q`（舍入误差下降），但被截断在 `±7s` 上的超界权重增多（截断误差上升）。加载代码在 7 个候选 `r` 上逐行网格搜索，保留整行重构平方误差（等价于均方误差 MSE）最小的 `(Q, s)`：

```text
amax = max(|w|)
for r in {1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70}:
    s = amax * r / 7
    Q = clamp(round(w / s), -7, 7)
    error = sum_k((s * Q[k] - w[k])^2)
keep (Q, s) with minimum error
```

这一步输出的 INT4 量化值尚未做 4-bit 打包，而是暂存在 `int8 [N, K]` 中（每个 `int8` 存 1 个 `[-7, 7]` 权重），连同 `FP32 [N, 1]` 通道 scale 交给加载期后续步骤压入 `uint32`（每 8 个权重占 1 个 `uint32`，保住 0.5 字节/权重的存储与带宽优势）。代价也很明确：把 160 个 K32 块 scale 压成整行 1 个 scale 后，权重必然产生重构误差（DeepSeek-V4.1-Flash 第 0 层实测：W13 相对 L2 为 **12.91%**，W2 为 **8.93%–11.62%**）。

---

## 3. 寄存器内 INT4 → FP8 解包：13 条指令与 `1/16` 硬件缩放

有了 INT4 权重，接下来进入 K-loop 最核心的问题：每条 lane 从 HBM 读入 **1 个 `uint32`（打包着 8 个 INT4）**，需要将其展开为 **8 个 E4M3FNUZ 字节（2 个 32 位 VGPR）** 直接喂给 FP8 MFMA。

如果按常规思路逐个解包：移位提取 4-bit、做符号扩展、转 FP32 再转 FP8，8 个权重会消耗大量标量与位运算 VALU 指令，拖垮大 M 计算效率。Composable Kernel（CK）在 [`amd_inline_asm.hpp`](https://github.com/ROCm/composable_kernel/blob/96afae1d54fc79c26857de7e1683b0dde1ff3c6f/include/ck/utility/amd_inline_asm.hpp#L59) 中利用 CDNA3 的两条原生转换指令，仅用 **13 条向量指令**就完成了 8 个 INT4 到 8 个 FP8 的全部转换。

### 3.1 CDNA3 的两条核心指令：`v_cvt_off_f32_i4` 与 `v_cvt_pk_fp8_f32`

1. **单周期按字节读取 4-bit 补码转 FP32**（`v_cvt_off_f32_i4`）

   CDNA3 没有把 4-bit 整数直接转成 FP8 的单条指令；若手动移位、符号扩展再转浮点，开销很高。CK 借用了 ISA 中唯一能单周期把 4-bit 有符号补码直接转成 FP32 的指令 `v_cvt_off_f32_i4`：
   - **为什么快（零移位、零掩码）**：配合字节选择修饰符 `src0_sel:BYTE_k`（`k = 0..3`，AMDGCN 的子字寻址 SDWA 特性），该指令可以直接从 32 位寄存器 `src` 的任意一个字节中取出**低 4 位**并自动忽略高 4 位。因此处理 4 个字节各自的低 4 位时零移位、零掩码；将 `src` 整体右移 4 位一次后，原高 4 位落入低 4 位槽位，同样零掩码直接转换。
   - **需要注意的硬件定义（输出自带 `1/16` 缩放）**：按 CDNA3 ISA 定义，`v_cvt_off_f32_i4` 将 4-bit 补码解释为有符号整数 $`Q \in [-8, 7]`$ 后，输出的 FP32 值并非 $`Q`$ 本身，而是缩小了 16 倍的 $`Q / 16`$（例如 `0x7` 即 `+7` 输出 `+0.4375`，`0x0` 输出 `0.0`，`0x9` 即 `-7` 输出 `-0.4375`，`0x8` 即 `-8` 输出 `-0.5`）。

   这个自带的 `1/16` 缩放并不会带来精度或性能代价，原因有两点：
   - **后续转 FP8 零舍入误差**：E4M3FNUZ 的 normal 数按 `1.M × 2^e` 编码（尾数 `M` 占 3 位，指数范围 $`2^{-7} \dots 2^7`$）。对 INT4 的非零幅值 $`|Q| \in \{1..7\}`$，写成二进制科学计数法从最小 `1 = 1.0₂ × 2⁰` 到最大 `7 = 1.11₂ × 2²`，小数点后最多 2 位，可直接装进 E4M3FNUZ 的 3 位尾数 `M`（如 `1.110₂`），无需舍入；而 INT4 对应的指数（$`2^0 \dots 2^2`$）除以 16（$`2^4`$）后平移到 $`2^{-4} \dots 2^{-2}`$，仍落在 E4M3FNUZ 的 normal 指数范围（$`2^{-7} \dots 2^7`$）内，因此每个 $`Q / 16`$ 都能精确表示。
   - **无需在 K-loop 里乘回 16**：所有权重统一缩小 16 倍后，FP8 MFMA 累加出的点积只是整体缩小了 16 倍。K-loop 内部零额外开销，只需在 **epilogue 乘回常数 `16`** 即可精确抵消——第 1 节的等价点积在硬件落地时便成为：

   $$
   Z[m,n] \approx s_A[m] \cdot s_W[n] \cdot 16 \cdot \sum_{k=0}^{K-1} Q_A[m,k] \cdot \text{FP8}\!\left(\frac{Q_W[n,k]}{16}\right)
   $$

2. **单周期将两个 FP32 打包写入 2 个 FP8 字节**（`v_cvt_pk_fp8_f32`）

   第 1 步得到的中间结果是单个 FP32 标量，还需要转成 E4M3FNUZ 并紧凑装进 32 位 VGPR（1 个 VGPR 恰好装 4 个 FP8 字节）。`v_cvt_pk_fp8_f32` 每次接收两个 FP32，转为 2 个 FP8 字节写入目标寄存器 `dst`：默认写入低 16 bit，带上修饰符 `op_sel:[0,0,1]` 则写入高 16 bit 且保留低 16 bit 不变。因此两条指令就能把 4 个 FP32（`f0..f3`）紧凑填满 1 个 VGPR：

   ```text
   dst (32-bit VGPR):       [ byte3 ][ byte2 ] | [ byte1 ][ byte0 ]
                            <--- high 16b --->   <--- low  16b --->

   call 1 (default):                             [FP8(f1)][FP8(f0)]
   call 2 (op_sel:[0,0,1]): [FP8(f3)][FP8(f2)]
   ----------------------------------------------------------------
   result dst (4x FP8):     [FP8(f3)][FP8(f2)] | [FP8(f1)][FP8(f0)]
   ```

### 3.2 完整 13 条内联汇编与输出顺序错位

在 K-loop 的每次权重解包中，CK 调用 `amd_assembly_i4_to_fp8x8` 把上面两条指令组合起来，用 13 条向量指令一次将 `v_src` 中的 8 个 INT4 转为 8 个 FP8（存入 `v_dst_0` 与 `v_dst_1` 两个 VGPR）。

用 `a..h` 表示逻辑顺序连续的 8 个 INT4 权重，先假设它们按自然顺序打包进输入 `v_src`（按低位到高位排列，每字节 `[低4位, 高4位]`）：

```text
v_src (uint32):  byte0=[a, b]  byte1=[c, d]  byte2=[e, f]  byte3=[g, h]
```

下面顺着 13 条汇编逐行追踪这 8 个元素的去向。这段指令固定将 `byte0` 与 `byte2` 配对写入 `v_dst_0`、`byte1` 与 `byte3` 配对写入 `v_dst_1`（这一配对方式的原因见 [4.1 节](#41-字内-4-bit-预排逆向抵消-ck-的字节配对)）：

```asm
; 输入：v_src = [byte0=[a,b], byte1=[c,d], byte2=[e,f], byte3=[g,h]]
; 输出：v_dst_0 / v_dst_1 各存 4 个 FP8（共 8 个）
; 临时：v_tmp_0 / v_tmp_1 = FP32 中间值，v_tmp_2 = 右移 4 位后的字

; --- 第 1 轮：直接取 4 个字节的低 4 位（a, c, e, g），写入目标寄存器低 16 bit ---
v_cvt_off_f32_i4 v_tmp_0, v_src                              ; byte0 低4位 -> a/16
v_cvt_off_f32_i4 v_tmp_1, v_src, src0_sel:BYTE_2             ; byte2 低4位 -> e/16
v_cvt_pk_fp8_f32 v_dst_0, v_tmp_0, v_tmp_1                   ; v_dst_0 低16位 = [a, e]

v_cvt_off_f32_i4 v_tmp_0, v_src, src0_sel:BYTE_1             ; byte1 低4位 -> c/16
v_cvt_off_f32_i4 v_tmp_1, v_src, src0_sel:BYTE_3             ; byte3 低4位 -> g/16
v_cvt_pk_fp8_f32 v_dst_1, v_tmp_0, v_tmp_1                   ; v_dst_1 低16位 = [c, g]

; --- 整体右移 4 位，原高 4 位（b, d, f, h）落入各字节低 4 位槽 ---
v_lshrrev_b32    v_tmp_2, 4, v_src

; --- 第 2 轮：取原高 4 位（b, d, f, h），写入目标寄存器高 16 bit ---
v_cvt_off_f32_i4 v_tmp_0, v_tmp_2                            ; byte0 原高4位 -> b/16
v_cvt_off_f32_i4 v_tmp_1, v_tmp_2, src0_sel:BYTE_2           ; byte2 原高4位 -> f/16
v_cvt_pk_fp8_f32 v_dst_0, v_tmp_0, v_tmp_1, op_sel:[0, 0, 1] ; v_dst_0 = [a, e, b, f]

v_cvt_off_f32_i4 v_tmp_0, v_tmp_2, src0_sel:BYTE_1           ; byte1 原高4位 -> d/16
v_cvt_off_f32_i4 v_tmp_1, v_tmp_2, src0_sel:BYTE_3           ; byte3 原高4位 -> h/16
v_cvt_pk_fp8_f32 v_dst_1, v_tmp_0, v_tmp_1, op_sel:[0, 0, 1] ; v_dst_1 = [c, g, d, h]
```

跑完这 13 条指令，立刻就能看到一个实际问题：**输出顺序错位**。我们需要的是逻辑连续的 `v_dst_0 = [a, b, c, d]` 和 `v_dst_1 = [e, f, g, h]`，但按自然顺序打包解出来却是交错的 `[a, e, b, f]` 与 `[c, g, d, h]`。如果在 K-loop 每次解包后都补额外指令重排，就会直接增加 K-loop 内的 VALU 开销。

---

## 4. 加载期布局预排：把重排开销移出 K-loop

权重在推理期是静态不变的，因此可以把重排工作全部前移到模型加载期一次性完成。加载代码 [`pack_int4`](../src/mi325x_packed_int4/dsv41_packed_int4.py#L78-L87) 对权重做了两项预排：一是在单个 `uint32` 内调整 8 个元素的顺序，解决第 3 节的解包错位；二是在矩阵层面按 MFMA 的 tile 形状重排存储，使 K-loop 读取并解包后即可直接参与计算，无需额外重排。

### 4.1 字内 4-bit 预排：逆向抵消 CK 的字节配对

为消除 3.2 节的顺序错位，加载期在把 `int8 [N, K]` 权重打包成 `uint32` 时会逆向调整字内顺序：
- **8×INT4 压缩打包**（[`convert_int8_to_uint32_int4`](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/int4_utils.py#L21)）：每个 `int8` 只装着 1 个 `[-7, 7]` 权重（高 4 位是多余的符号扩展），对其取低 4 位补码（`& 0x0F`），将连续 8 个权重压入 1 个 `uint32`（形状由 `[N, K]` 变为 `[N, K/8]`），正好对应 3.2 节 13 条指令的输入 `v_src`；
- **字内 4-bit 预排**（[`rearrange_4bit_elements`](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/int4_utils.py#L42)）：既然 `amd_assembly_i4_to_fp8x8` 固定从 `byte0+byte2` 拼 `v_dst_0`、从 `byte1+byte3` 拼 `v_dst_1`，再把每个 `uint32` 内的 `[a, b, c, d, e, f, g, h]` 预排成 `[a, c, e, g, b, d, f, h]`，抵消解包时的顺序错位。

预排前后送入同一段 13 条指令的对照一目了然：

```text
顺序打包:  [a b c d e f g h]  -> byte0=[a,b] byte1=[c,d] byte2=[e,f] byte3=[g,h]
           --13 条指令-->  v_dst_0 = [a, e, b, f],  v_dst_1 = [c, g, d, h]  (顺序错乱)

加载预排:  [a c e g b d f h]  -> byte0=[a,c] byte1=[e,g] byte2=[b,d] byte3=[f,h]
           --13 条指令-->  v_dst_0 = [a, b, c, d],  v_dst_1 = [e, f, g, h]  (直接就位)
```

> **为什么 CK 选 `byte0 + byte2` 配对，而不是 `byte0 + byte1`？**
> 单看 [3.2 节](#32-完整-13-条内联汇编与输出顺序错位) 的 `INT4 → FP8` 13 条指令，两种配对的指令数和效率完全一样；CK 固定采用 `byte0 + byte2` 配对，是为了与同套 packed INT4 权重下的 **`INT4 → FP16`** 路径共用一份布局（[CK `ck.hpp`](https://github.com/ROCm/composable_kernel/blob/96afae1d54fc79c26857de7e1683b0dde1ff3c6f/include/ck/ck.hpp#L255)）。
>
> `INT4 → FP16` 读入的同样是打包着 8 个 INT4（`a..h`）的 32 位 `v_src`。但每个 4-bit 权重扩成 16-bit FP16 后都要占满 2 字节，受限于 32 位 VGPR 位宽，单条指令一次只能就地展开 **2 个** INT4（`byte0..1` 与 `byte2..3` 各占 16 bit）。若 `a`、`b` 紧挨在 `byte0` 内，展开时必须移位把 `b` 搬到 `byte2` 才能给 `a` 腾出 16 bit；而按 `[a, c, e, g, b, d, f, h]` 预排后，`a`、`b` 本就分别位于 `byte0` 和 `byte2` 的低 4 位，一条掩码 `v_src & 0x000f000f` 清掉其余 6 个权重后，两者无需移位就已经各占一个 16-bit 槽位：
>
> ```text
> rearranged v_src:    byte0=[a, c]  byte1=[e, g] | byte2=[b, d]  byte3=[f, h]
>                      <----- FP16_0 (16b) ----->   <----- FP16_1 (16b) ----->
> v_src & 0x000f000f:        [a, 0]        [0, 0] |       [b, 0]        [0, 0]
> ```
>
> FP8 路径顺沿这套布局没有任何额外开销，即可零代价复用。

### 4.2 矩阵级 `[16, 32]` Tile 重排：对齐 CDNA3 FP8 MFMA 访存

4.1 节解决了单个 `uint32` 内部 8 个元素的排列顺序；把视角放大到整个 `[N, K]` 权重矩阵，还需要按 MFMA 的访存方式调整各数据块在 HBM 中的存放顺序。

CDNA3 的 `16×16×32` FP8 MFMA 指令由一个 64-lane wavefront 协同执行，单条指令一次计算 `M = 16、N = 16、K = 32` 的矩阵乘，其中权重侧输入为一个 `[16, 32]`（N×K，共 512 个元素）的 tile：
- 64 条 lane 按 `16（N）× 4（K）` 分工，每条 lane 负责 1 个输出通道上连续的 `32 / 4 = 8` 个权重；
- 这 8 个权重压缩成 INT4 后正好是 **1 个 `uint32`（4 字节）**，经 3.2 节 13 条指令解包后变成 **2 个 VGPR（8 个 FP8）**，刚好装满该 lane 单次 FP8 MFMA 所需的权重寄存器。

如果权重仍按普通行优先 `[N, K]` 存放在 HBM，同一个 `[16, 32]` tile 里的 16 个输出通道在内存里各自相隔整整一行，地址分散。因此加载期在打包之前，先调用 [`shuffle_weight(..., (16, 16), use_int4=True)`](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/ops/shuffle.py#L194) 将权重切成连续存放的 **`[16, 32]`（N×K）tile**，使一个 wavefront 单次 MFMA 所需的 64 个 `uint32`（256 字节）在 HBM 中连续排布，再在 tile 内执行 4.1 节的打包与字内预排。

### 4.3 加载期完整转换流程总览

把第 2 节的重量化与第 4 节的布局预排串起来，整个加载与转换过程分两步：先复用 vLLM 原生 loader 将磁盘上的 MXFP4 按原格式读入 HBM，再由 [`process_weights_after_loading`](../src/mi325x_packed_int4/dsv41_packed_int4.py#L168-L203) 在 GPU 上逐层、逐专家原地转换并释放原 MXFP4（临时 FP32 与 `int8` 缓冲仅按单专家分配、用完即放，最终常驻 HBM 的只有 packed `uint32` 与 FP32 scale）：

| 项目 | Checkpoint（MXFP4） | CK A8W4 常驻格式 |
| --- | --- | --- |
| 权重数值表示 | E2M1 FP4 + K32 block scale | 对称 INT4（`[-7, 7]`）+ 逐输出通道 scale |
| 权重存储容器 | `uint8 [N, K/2]`（每字节 2 个 FP4） | `uint32 [N, K/8]`（每字 8 个 INT4，已完成 tile 重排与字内预排） |
| scale 存储容器 | `uint8 [N, K/32]`（E8M0 编码） | `FP32 [N, 1]` |

```text
[Disk] Checkpoint safetensors
  |
  v  vLLM native loader (keep original MXFP4 format)
  |
[HBM]  Raw MXFP4: uint8 [E, N, K/2] + E8M0 scale uint8 [E, N, K/32]
  |
  +--- [ GPU: process_weights_after_loading (per layer, 1 expert at a time) ]
  |  2.1 dequant_mxfp4       -> temp FP32 W [N, K]
  |  2.2 int4_per_channel    -> temp int8 Q_W [N, K] + FP32 s_W [N, 1]
  |  4.2 shuffle_weight      -> [16, 32] tiled int8 [N, K]
  |  4.1 pack + rearrange    -> uint32 [N, K/8]  (temp FP32/int8 freed)
  +--------------------------------------------------------------------------
  |
  v  replace_parameter (release raw MXFP4 & E8M0 scales)
  |
[HBM]  Resident CK A8W4: packed INT4 uint32 [E, N, K/8] + FP32 s_W [E, N, 1]
```

> **多卡 TP 切分时的 padding**：CK `a8w4` kernel 不支持运行期动态 padding，Stage 2 要求 `K` 维能被 `KPerBlock = 128` 整除，因此每个专家的中间维度 `I` 必须是 128 的倍数。DeepSeek-V4.1-Flash 单专家 `I = 2304`，EP 模式下每卡保存完整专家，天然满足；若用多卡 TP 切分专家（TP2 / TP4 / TP8 下每卡为 `1152 / 576 / 288`），TP4 与 TP8 便不满足 128 对齐，需在加载期对 `I` 维末尾做 zero-padding。当前实现 [`expert_tp_layout`](../src/mi325x_packed_int4/dsv41_packed_int4.py#L51-L57) 统一 pad 到了 **256 的倍数**（`1280 / 768 / 512`），纯粹是为了与原生 MXFP4 路径保持相同的权重形状和显存占用；仅就 CK `a8w4` 本身而言，按 128 对齐（TP2 无需 padding，TP4 / TP8 只需 pad 到 `640 / 384`）即可，256 对齐会额外引入一部分无效计算，属于当前实现为对齐基线留下的保守取舍。

---

## 5. 串起完整推理：CK 两阶段 MoE 执行流程

前面四节只看单次 GEMM 的权重转换与 K-loop 解包。放回完整的一层 MoE FFN（`W13` gate/up → SwiGLU → `W2` down → top-k 加权求和），CK 通过 **2-Stage 融合 kernel**（[AITER `fused_moe.py`](https://github.com/ROCm/aiter/blob/84077b3c0461dac1f0f3f8b9590a9282e2035a2f/aiter/fused_moe.py#L4982)）把两次 GEMM、动态 FP8 激活量化、13 条指令解包、epilogue 里的 `× 16` 补偿以及激活和求和串成如下执行流程：

```text
x: BF16 [M, H]
  |
  v  AITER dynamic per-token FP8 quant -> Q_x + s_x [M, 1]
  |
  +--- [ Stage 1: GEMM1 (x @ W13^T) ] ----------------------------------
  |  W13 [E, 2I, H/8] --([16,32] load + 13-inst unpack)--> FP8(Q_W13/16)
  |  FP8 x FP8 MFMA (FP32 acc) -> acc_gate, acc_up
  |  Epilogue: * s_x * s_W13 * 16  -->  SiLU(min(gate, 10)) * clamp(up, -10, 10)
  +---------------------------------------------------------------------
  |
  v  write BF16 intermediate h [M, topk, I]
  |
  v  AITER dynamic per-row FP8 quant -> Q_h + s_h [M, topk, 1]
  |
  +--- [ Stage 2: GEMM2 (h @ W2^T) ] -----------------------------------
  |  W2 [E, H, I/8] --([16,32] load + 13-inst unpack)--> FP8(Q_W2/16)
  |  FP8 x FP8 MFMA (FP32 acc) -> acc_o
  |  Epilogue: * s_h * s_W2 * p * 16  -->  AtomicAdd into y[M, H]
  +---------------------------------------------------------------------
  |
  v
y: BF16 [M, H]
```

有三个实现细节值得注意：

1. **Stage 1 Epilogue**：`× 16` 必须赶在 `clamp` 和 `SiLU` 之前做（见 [aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch#L202-L210)）——这两步都是非线性的，带着缩小 16 倍的值进去会算错。把 `swiglu_limit = 10` 融进 epilogue，也省去了先把 `[gate, up]` 写回 HBM、再单独跑一次 SwiGLU kernel 的开销。
2. **两阶段之间**：CK 2-Stage 不是单 kernel 融合到底。Stage 1 会把 BF16 中间结果 $`h`$ 写回 HBM，再做一次动态 FP8 量化送入 Stage 2，因此每层 MoE 共有两次激活量化。
3. **Stage 2 Epilogue**：[CK Stage 2 kernel](https://github.com/ROCm/composable_kernel/blob/96afae1d54fc79c26857de7e1683b0dde1ff3c6f/include/ck/tensor_operation/gpu/grid/gridwise_moe_gemm.hpp#L1577) 乘完 scale、top-k 权重 $`p`$ 和 `16` 后，直接用 `AtomicAdd` 累加到输出 $`y`$，省去了先写出各专家结果、再单独做 reduce 的 HBM 读写。

---

## 6. 完整 8 元素逐位手推示例

最后用 1 个 `uint32` 里的 8 个 INT4 权重（涵盖正数、负数和 0），把加载期预排、K-loop 13 条指令解包和 epilogue 的 `× 16` 补偿从头到尾手推一遍：

$$
Q_W = [\text{+7},\; \text{-3},\; \text{+2},\; \text{0},\; \text{-7},\; \text{+1},\; \text{-1},\; \text{+4}]
$$

设该输出通道的 scale 为 $`s_W = 0.05`$（例如第 0 个权重的目标近似值为 $`+7 \times 0.05 = +0.35`$，第 4 个为 $`-7 \times 0.05 = -0.35`$）。

1. **加载期（只算一次）：4-bit 补码打包与字内预排**
   - 8 个 INT4 权重取低 4 位二进制补码：`[0x7, 0xd, 0x2, 0x0, 0x9, 0x1, 0xf, 0x4]`。
   - 顺序打包为 `uint32`（小端，第 0 项在最低 4 位）：`t = 0x4f1902d7`。
   - 经 `rearrange_4bit_elements` 预排后得到 **`v_src = 0x410df927`**，按 4 个字节展开（每字节 `[low4, high4]`）：
     - `BYTE_0 = 0x27`：`low4 = 0x7 (+7)`，`high4 = 0x2 (+2)`
     - `BYTE_1 = 0xf9`：`low4 = 0x9 (-7)`，`high4 = 0xf (-1)`
     - `BYTE_2 = 0x0d`：`low4 = 0xd (-3)`，`high4 = 0x0 ( 0)`
     - `BYTE_3 = 0x41`：`low4 = 0x1 (+1)`，`high4 = 0x4 (+4)`

2. **K-loop（13 条指令，零重排）：寄存器解包为 8 个 E4M3FNUZ**
   - **第 1 轮（各字节低 4 位）**：
     - `BYTE_0`（`+7 → +7/16 = +0.4375 → 0x36`）与 `BYTE_2`（`-3 → -3/16 = -0.1875 → 0xac`）打包写入 `v_dst_0[15:0] = [0x36, 0xac]`；
     - `BYTE_1`（`-7 → -7/16 = -0.4375 → 0xb6`）与 `BYTE_3`（`+1 → +1/16 = +0.0625 → 0x20`）打包写入 `v_dst_1[15:0] = [0xb6, 0x20]`。
   - **右移 4 位**：`v_tmp_2 = 0x410df927 >> 4 = 0x0410df92`（4 个字节的低 4 位依次变为 `0x2, 0xf, 0x0, 0x4`）。
   - **第 2 轮（原高 4 位，`op_sel:[0,0,1]`）**：
     - `BYTE_0`（`+2 → +2/16 = +0.1250 → 0x28`）与 `BYTE_2`（`0 → 0.0 → 0x00`）打包写入 `v_dst_0[31:16] = [0x28, 0x00]`；
     - `BYTE_1`（`-1 → -1/16 = -0.0625 → 0xa0`）与 `BYTE_3`（`+4 → +4/16 = +0.2500 → 0x30`）打包写入 `v_dst_1[31:16] = [0xa0, 0x30]`。
   - **最终产出（直接送入 FP8 MFMA）**：
     - `v_dst_0 = 0x0028ac36` → 依次为 **`[+7/16, -3/16, +2/16, 0.0]`**
     - `v_dst_1 = 0x30a020b6` → 依次为 **`[-7/16, +1/16, -1/16, +4/16]`**

3. **Epilogue 乘回**：
   - 在 epilogue 对点积累加结果统一乘回 $`s_A[m] \cdot s_W[n] \cdot 16`$，等效于把每个权重还原为 $`(Q_W / 16) \times 16 \times s_W`$：对第 0 个元素，$`(+7/16) \times 16 \times 0.05 = +0.35`$；对第 4 个元素，$`(-7/16) \times 16 \times 0.05 = -0.35`$，精确抵消 `v_cvt_off_f32_i4` 的 `1/16` 硬件缩放。
