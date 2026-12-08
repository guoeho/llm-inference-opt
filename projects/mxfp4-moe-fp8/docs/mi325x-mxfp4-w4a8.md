# MI325X `MXFP4-W4A8`（Triton SWAR，零重量化）

核心源码：[mxfp4_fp8.py](../src/mi325x_exact_fp8/mxfp4_fp8.py)、[aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) · 启动入口：`MOE_MODE=exact_fp8`（见 [scripts/reproduce.md](../scripts/reproduce.md)）。指数拆分推导、SWAR 无进位证明与 16 条 AMDGCN 汇编逐位详解见 [mechanism-mxfp4-w4a8.md](mechanism-mxfp4-w4a8.md)。

---

## 1. 机制摘要与全 40 层 E8M0 跨度检查

该路径利用 MXFP4 块级 E8M0 scale 是纯 2 的整数次幂的性质，把行内指数跨度满足 `max(e) - min(e) ≤ 11` 的每一行拆成整行公共缩放因子 $`2^{\text{ref}}`$ 与块级相对指数 $`\Delta_b \in [-6, 5]`$。加载期预计算 `base_b` 后，K-loop 用 16 条 SWAR 向量指令（`v_perm_b32` + `v_add_u32`）直接解码为精确 E4M3FNUZ 送入 FP8 MFMA，**对原 MXFP4 checkpoint 不引入任何新增权重误差**（完整推导见 [mechanism-mxfp4-w4a8.md](mechanism-mxfp4-w4a8.md)）。

扫描 `DeepSeek-V4.1-Flash` 全部 **40 层、149,422,080 行、16,986,931,200 个 E8M0 scale** 的结果如下：
- **W13**（70,778,880 行）：行内最大指数跨度为 **6**（100% ≤ 11，NaN 码 255 计数为 0）。
- **W2**（78,643,200 行）：行内最大指数跨度为 **7**（100% ≤ 11，NaN 码 255 计数为 0）。

---

## 2. 从初版 616 μs 到终版 441 μs：ISA 与硬件计数器驱动迭代

确认全模型满足无损条件后，首先用 Triton 实现了第一版寄存器内解码 kernel，但实测第 0 层 E384 `M = 16` 耗时长达 **616.09 μs**。随后以同权重 CK INT4 为参照，借助编译后的 ISA 与硬件计数器逐轮压低解码开销。每一步改动均先通过**输出逐位一致（bitwise identical）校验**，再用真实第 0 层 E384 的 HIP Graph replay 测耗时（本节与第 3 节为同批次迭代对照，终版 M16 为 441.53 μs；第 4.1 节为最终三路径 6 档独立重测，M16 为 438.77 μs，批次偏差 < 1%）：

| 迭代阶段 | Profiling 发现 | 改动 | 真实第 0 层实测效果 |
|---|---|---|---|
| **瓶颈定位（同权重 CK INT4 对照）** | M16 下 GEMM 占单层 MoE 耗时的 94%–97%；早期 Triton 的 VALU 指令数是 CK 的 **3.4×**（340.97M vs 100.53M） | 聚焦降低 K-loop 解码 VALU 与供数开销 | 明确主优化目标为解码指令密度 |
| **1. SWAR 查表 + AITER 集成** | 通用标量分支解码开销过重 | 改用 `v_perm_b32` 内联汇编 4 路并行查表并接入 AITER 路由 | M16 从初版 **616.09 μs** 降到 ~492.6 μs |
| **2. 完整 tile 去掉无效 load 掩码** | 查编译后的 ISA：已是 128-bit load，但仍带 4 组边界 EXEC 分支与紧邻 `vmcnt(0)` | 对完整 tile 去掉无效 load 掩码 | 边界分支归零，M16–1024 降 **4.26% – 5.22%**（M16 → 466.9 μs），逐位一致 |
| **3. LUT 常量外提** | 查表常量在 K-loop 内反复构造 | 将 4 个 `uint32` LUT 常量提到循环外 | M16–1024 再降 **2.21% – 3.42%**（20/20 轮更快），逐位一致 |
| **4. 预计算 K32 `base` 字节** | TTGIR 显示 K-loop 内反复加载行级 reference 并做布局转换 | 加载期预计算 K32 FP8 `base_b` 字节，按 word 广播 | 每 K-tile 少 18 条向量指令，动态 VALU −5.00%、VMEM −4.20%；再降 **1.91% – 2.31%**（M16 → **441.53 μs**），逐位一致 |
| **负结果：尝试 `num_stages=2`** | 想靠两级软件流水隐藏访存延迟 | 将 `num_stages` 从 1 改为 2 | 编译器把展开后的 FP8 权重放进 LDS，两个 GEMM 的 VGPR 从 108/98 涨到 162/168、LDS 从 16 KiB 涨到 36 KiB、动态 LDS 指令 +59.4%，完整 MoE 反而**慢 54%–55%**，固定回 `num_stages=1` |

---

## 3. 后端选型：为什么端到端选 Triton 而不是 CK

由于 Triton 编译器无法在不撑爆 LDS 的前提下为 4-bit 权重开启多级软件流水，同步用 CK 实现了一版同样保留原 MXFP4 权重的成对 4-bit 解码后端，将每两个 K-tile 的非 MFMA VALU 压到了 734 条。但在包含排序、两次量化与加权累加的完整单层路由 MoE（单卡 E384）同卡对照中，CK 版本只在 `M = 1024` 追平 Triton，在更小的 `M = 16–64` 仍慢 **2.0%–4.3%**，因此端到端服务选定了 Triton 版本（CK 小 M 调度与多级流水优化方向见 [ROADMAP.md](../../../ROADMAP.md)）：

| 完整单层路由 MoE（单卡 E384，μs） | M16 | M32 | M64 | M1024 |
|---|---:|---:|---:|---:|
| **选定 `MXFP4-W4A8 (Triton)`**（`num_stages=1`） | **441.53** | **781.24** | **1178.45** | 2616.45 |
| `MXFP4-W4A8 (CK)`（成对 4-bit 解码） | 460.34 (+4.26%) | 804.25 (+2.95%) | 1201.50 (+1.96%) | **2613.59** (−0.11%) |
| 同轮 `MXFP4-W4A16`（`BM = 16`） | 640.21 | 1143.14 | 1702.42 | 3793.75 |

---

## 4. 六档单层 Roofline、显存优化与调优分析

选定 Triton 版本后，下面依次从单层六档 Roofline、两卡 EP2 服务差距与 tile 调优、激活量化粒度权衡，以及加载期原 scale 释放四个维度做完整性能剖析。

### 4.1 全形状 Roofline 与硬件计数器（单卡 E384）

MI325X 按额定 dense 算力（1,307 / 2,615 TFLOPS）与 6 TB/s HBM 带宽计，理论 Roofline 拐点为 BF16 约 **218 FLOPs/B**、FP8 约 **436 FLOPs/B**。单卡 E384 下（384 专家、top-6 路由、4-bit 权重含 K32 scale 约 `0.531 B/param`），每专家平均分到 $`m_e = 6M / 384 = M / 64`$ 个 token，加载一次专家权重复用 $`m_e`$ 个 token 的逻辑算术强度近似为 $`2 m_e / 0.531 \approx 3.76\,m_e`$（计入激活读写后略低）：

| 全局 `M` | 每专家平均 $`m_e`$ | 含激活理论逻辑 AI（W4A16 / W4A8，FLOPs/B） | `MXFP4-W4A8` 相对基线加速 | 所处 Roofline 位置 |
|---:|---:|---:|---:|---|
| 16 | 0.25 | ~1 / ~1 | **1.44×** | 深度访存受限（`BM = 16` 补零后硬件实测 60） |
| 64 | 1.0 | 3.8 / 3.8 | **1.45×** | 深度访存受限 |
| 256 | 4.0 | 14.9 / 15.0 | **1.43×** | 访存受限 |
| 1024 | 16.0 | 58.5 / 59.4 | **1.43×** | 仍远低于 BF16 拐点（218），填满 `BM = 16` |
| 4096 | 64.0 | 215.7 / 227.6 | **1.46×** | 踩上 BF16 拐点（218），进入 BF16 → FP8 过渡区 |
| 8192 | 128.0 | 390.6 / 431.5 | **1.73×** | 跨过 BF16 拐点、逼近 FP8 拐点（436；实测 424.9） |

`MXFP4-W4A8` 在全部 6 个档位稳定提速 **1.43× – 1.73×**，无任何回退（原始数据：[timing](../results/mi325x_roofline_timing_6m.csv)、[pmc](../results/mi325x_roofline_pmc.csv)）：

- **小 M（`M = 16`，深度访存受限）**：由于 `BM = 16` 分块会将只命中约 1 个 token 的专家补零算满 16 行，`rocprofv3` 统计的硬件 MFMA 浮点计算量除以 HBM 流量为 `60 FLOPs/B`（$`2 \times 16 / 0.531`$），有效逻辑算术强度更低。在该区间，`MXFP4-W4A16` 在 BF16 解包上耗费 253M 条 VALU 指令，拖慢了访存供数，有效 HBM 带宽被压在 2.65 TB/s（峰值的 44.2%）；`MXFP4-W4A8` 将总 VALU 降到 137M，有效 HBM 带宽提到 **3.83 TB/s（63.9%）**。
- **大 M（`M = 8192`，算力受限）**：有效算力达到 **853.2 TFLOPS**（FP8 峰值的 32.6%）。由于 K-loop SWAR 解码使 `VALU/MFMA` 升至 **4.582**（对比 `INT4-W4A8` 的 3.779），大 M 下比 `INT4-W4A8` 慢约 10%。

### 4.2 两卡 EP2 服务差距拆解与 Tile 调优

放到真实双卡 EP2 服务中，单阶段 Trace（[mi325x_trace_per_step.csv](../results/mi325x_trace_per_step.csv)）拆解了 `MXFP4-W4A8` 相对 `INT4-W4A8` 的单步耗时差（正值表示 `MXFP4-W4A8` 更慢）：

- **8K Prefill**：整步慢 **+78.27 ms**，其中 `W13 + W2` GEMM 慢 +90.84 ms（部分被 `INT4-W4A8` 多出的 18.11 ms 通信等待抵消）。
- **C32 / C64 稳态 Decode**：整步分别慢 **+4.19 ms** 与 **+3.42 ms**，其中 `W13 + W2` GEMM 分别占 +4.24 ms 与 +3.58 ms，两次激活量化仅差 0.03 ms。

为了检验默认 tile 配置是否限制了 `MXFP4-W4A8` 的表现，在真实 EP2（E192）形状下为 `W13` / `W2` 独立搜索最优 tile（`M = 16/32/64` 将 `BN` 从 128 缩至 64，`M = 4096` 从 256 缩至 128；原始数据：[tiles](../results/mi325x_bonus1_exact_fp8_tiles.csv)、[graph](../results/mi325x_bonus1_exact_fp8_graph.csv)、[e2e](../results/mi325x_bonus1_exact_fp8_e2e.csv)）：
- 双 rank 双 seed 输出一致，单层 MoE Graph 在 `M = 16/32/64/4096` 降延迟 **6.16% – 8.97%**；
- 在独立同卡对照批次中，两卡 8K/1K 端到端吞吐小幅再提：C16 从 530.61 升至 **542.75 tok/s（+2.29%）**，C32 从 698.97 升至 **710.28 tok/s（+1.62%）**，C64 从 853.57 升至 **871.80 tok/s（+2.14%）**，平均 TPOT 降低 2.09%–2.36%，整体排序不变。

### 4.3 激活组量化（`ACT_GROUP=128`）代价实测

在质量评测中，将 `MXFP4-W4A8` 的激活量化从默认逐 token（`ACT_GROUP=0`）细化到每 128 维共享一个 scale（`ACT_GROUP=128`）可将单步词表 KL 再降 20.4%、GPQA 五轮均值提高 +1.72 pp。以下在独立同卡对照批次中实测这一改动的真实性能代价（原始数据：[timing](../results/mi325x_group128_roofline_timing.csv)、[pmc](../results/mi325x_group128_roofline_pmc.csv)、[e2e](../results/mi325x_group128_e2e_8k1k.csv)）：

| 测试维度 | `ACT_GROUP=0`（默认逐 token） | `ACT_GROUP=128`（group-128） | 变化与原因 |
|---|---:|---:|---|
| 单卡 6 档 Graph 延迟 | 基准 | **+17.64% – +66.40%** | M16 `FETCH` 从 1.64 涨到 3.02 GB；M8192 `VALU/MFMA` 从 4.58 涨到 7.73、有效算力从 850.4 降到 511.1 TFLOPS |
| 两卡 E2E · C16（tok/s） | 531.1 | **413.8** | 吞吐 **−22.08%**，平均 TPOT +29.58% |
| 两卡 E2E · C32（tok/s） | 700.7 | **531.0** | 吞吐 **−24.23%**，平均 TPOT +33.03% |
| 两卡 E2E · C64（tok/s） | 861.4 | **659.2** | 吞吐 **−23.48%**，平均 TPOT +31.25% |

由于 `ACT_GROUP=128` 会让端到端吞吐跌破 `MXFP4-W4A16` 基线，因此默认仍使用逐 token 激活量化（`ACT_GROUP=0`）。

### 4.4 释放原 E8M0 scale 消除显存冗余

除了计算吞吐，加载期预计算 K32 `base` 字节后如果同时保留原始 E8M0 scale，会在两卡部署下多占约 8 GiB/卡显存并挤压 KV Cache。为此在 [aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) 中实现了加载期原 scale 释放，并在启动脚本 [serve-mi325x.sh](../scripts/serve-mi325x.sh) 中默认启用 `MXFP4_FP8_RELEASE_SCALE=1`（原始数据：[memory](../results/mi325x_bonus2_scale_release_memory.csv)、[e2e](../results/mi325x_bonus2_scale_release_e2e.csv)）：

- **显存与可用 KV**：全 40 层释放原 E8M0 scale 张量 **7.91 GiB/卡**，连同分配器开销使 `weights + non-torch` 从 157.10 降到 **148.66 GiB/卡**（−8.44 GiB/卡）；可用 KV 从 71.41 恢复到 **79.87 GiB/卡**（16.60M tokens），与基线 `MXFP4-W4A16`（79.92 GiB/卡）基本持平。
- **正确性与高并发吞吐**：双 EP2 rank 在 `M = 16/64/4096/8192` 的 eager 与 Graph 输出逐位一致；两卡 8K/1K（各 1 预热 + 2 正式零失败）下，C64 吞吐从 866.72 变为 861.08 tok/s（−0.65%），C96 从 947.48 变为 948.09 tok/s（+0.06%），没有吞吐损失。
