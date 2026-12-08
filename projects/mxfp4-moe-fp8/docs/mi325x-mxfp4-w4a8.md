# MI325X `MXFP4-W4A8`（Triton SWAR，零重量化）

核心源码：[mxfp4_fp8.py](../src/mi325x_exact_fp8/mxfp4_fp8.py)、[aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) · 启动入口：`MOE_MODE=exact_fp8`（见 [scripts/reproduce.md](../scripts/reproduce.md)）。指数拆分推导、SWAR 无进位证明与 16 条 AMDGCN 汇编逐位详解见 [mechanism-mxfp4-w4a8.md](mechanism-mxfp4-w4a8.md)。

---

## 1. 机制摘要与全 40 层审计

该路径利用 MXFP4 块级 E8M0 scale 为纯 2 的整数次幂的性质，将行内指数跨度满足 `max(e) - min(e) ≤ 11` 的每一行拆为整行公共缩放因子 $`2^{\text{ref}}`$ 与块级相对指数 $`\Delta_b \in [-6, 5]`$，在加载期预计算 `base_b` 后，K-loop 中用 16 条 SWAR 向量指令（`v_perm_b32` + `v_add_u32`）直接解码为精确 E4M3FNUZ 送入 FP8 MFMA，**对原 MXFP4 checkpoint 零新增重量化误差**（完整推导见 [mechanism-mxfp4-w4a8.md](mechanism-mxfp4-w4a8.md)）。

对 DeepSeek-V4.1-Flash 全部 **40 层、149,422,080 行、16,986,931,200 个 E8M0 scale** 的只读审计结果：
- **W13**（70,778,880 行）：最大行内指数跨度 **6**（100% ≤ 11，NaN 码 255 计数为 0）。
- **W2**（78,643,200 行）：最大行内指数跨度 **7**（100% ≤ 11，NaN 码 255 计数为 0）。

---

## 2. 从初版 616 μs 到终版 441 μs：ISA 与硬件计数器驱动迭代

每一步迭代均先过**输出逐位一致（bitwise identical）门禁**，再用真实第 0 层 E384 Graph replay 测量（本节与第 3 节为迭代同批对照，终版 M16 为 441.53 μs；第 4.1 节为最终三路径 6 档独立重测，M16 为 438.77 μs，批次偏差 < 1%）：

| 迭代阶段 | Profiling 发现 | 改动 | 真实第 0 层实测效果 |
|---|---|---|---|
| **瓶颈定位（同数值权重 CK INT4 对照）** | 在 M16 下，GEMM 占局部 MoE 94%–97%；早期 Triton 的 VALU 指令数是 CK 的 **3.4×**（340.97M vs 100.53M） | 聚焦 K-loop 解码与加载指令密度 | 确定主优化目标为解码 VALU 与供数 |
| **1. SWAR 查表 + AITER 集成** | 通用标量分支解码过重 | 切入 `v_perm_b32` 内联汇编与 AITER 路由 | M16 从初版 **616.09 μs** 降至 ~492.6 μs |
| **2. Full-tile 去无效掩码** | 查实际编译 ISA：已是 128-bit load，但含 4 组边界 EXEC 分支与紧邻 `vmcnt(0)` | 对完整 tile 去掉无效 load 掩码 | 分支归零，M16–1024 降 **4.26% – 5.22%**（M16 → 466.9 μs），逐位一致 |
| **3. LUT 常量外提** | 查表常量在 K-loop 内反复构造 | 将 4 个 `uint32` LUT 常量外提至循环外 | M16–1024 再降 **2.21% – 3.42%**（20/20 轮更快），逐位一致 |
| **4. K32 base 预计算** | TTGIR 显示 K-loop 内反复加载 row reference 并做布局转换 | 加载期预计算 K32 FP8 `base_b` 字节，按 word 广播 | 每 K-tile 少 18 条向量指令，动态 VALU −5.00%、VMEM −4.20%；再降 **1.91% – 2.31%**（M16 → **441.53 μs**），逐位一致 |
| **负结果：`num_stages=2`** | 尝试自动两级软件流水掩盖访存 | `num_stages` 1→2 | 编译器为展开 FP8 B 分配 LDS，VGPR 108/98→162/168、LDS 16→36 KiB、动态 LDS 指令 +59.4%，完整 MoE **慢 54%–55%**，淘汰 |

---

## 3. 后端选型：为什么 `MXFP4-W4A8` 选 Triton 而非 CK

同步实现了同样保留 MXFP4 权重的 **`MXFP4-W4A8 (CK)` 成对 4-bit 解码后端**，将每两 K-tile 的非 MFMA VALU 压至 734。但在包含排序、两次量化与累加的完整 local MoE（E384 TP1）同卡对照中，CK 后端在小 M 仍慢于选定 Triton，因此 E2E 选定 Triton：

| 完整 local MoE（E384 TP1，μs） | M16 | M32 | M64 | M1024 |
|---|---:|---:|---:|---:|
| **选定 `MXFP4-W4A8 (Triton)`**（`num_stages=1` fulltile + LUT + base） | **441.53** | **781.24** | **1178.45** | 2616.45 |
| `MXFP4-W4A8 (CK)`（成对 4-bit 解码） | 460.34 (+4.26%) | 804.25 (+2.95%) | 1201.50 (+1.96%) | **2613.59** (−0.11%) |
| 同轮 `MXFP4-W4A16`（`BM=16`） | 640.21 | 1143.14 | 1702.42 | 3793.75 |

---

## 4. 六档单层 Roofline、显存优化与调优分析

### 4.1 全形状 Roofline 与硬件计数器（单卡 E384）

MI325X 按额定 dense 算力（1,307 / 2,615 TFLOPS）与 6 TB/s HBM 计，理论 Roofline 拐点为 BF16 约 **218 FLOPs/B**、FP8 约 **436 FLOPs/B**。在单卡 E384（384 专家、top-6 路由、4-bit 权重含 K32 scale 约 `0.531 B/param`）下，每专家平均分到 $`m_e = 6M / 384 = M / 64`$ 个 token，加载一次专家权重复用 $`m_e`$ 个 token 的逻辑算术强度近似为 $`2 m_e / 0.531 \approx 3.76\,m_e`$（计入激活读写略低）：

| 全局 `M` | 每专家平均 $`m_e`$ | 含激活理论逻辑 AI（W4A16 / W4A8，FLOPs/B） | `MXFP4-W4A8` 相对基线加速 | 所处 Roofline 位置 |
|---:|---:|---:|---:|---|
| 16 | 0.25 | ~1 / ~1 | **1.44×** | 深度访存受限（`BM=16` 补零后硬件实测 60） |
| 64 | 1.0 | 3.8 / 3.8 | **1.45×** | 深度访存受限 |
| 256 | 4.0 | 14.9 / 15.0 | **1.43×** | 访存受限 |
| 1024 | 16.0 | 58.5 / 59.4 | **1.43×** | 仍远低于 BF16 拐点（218），填满 `BM=16` |
| 4096 | 64.0 | 215.7 / 227.6 | **1.46×** | 踩上 BF16 拐点（218），进入 BF16→FP8 过渡区 |
| 8192 | 128.0 | 390.6 / 431.5 | **1.73×** | 跨过 BF16 拐点、逼近 FP8 拐点（436；实测 424.9） |

`MXFP4-W4A8` 在全六档稳定加速 **1.43×–1.73×**，全形状零回退（原始数据：[timing](../results/mi325x_roofline_timing_6m.csv)、[pmc](../results/mi325x_roofline_pmc.csv)）：
- **小 M（`M = 16`，深度访存受限）**：由于 `BM = 16` 分块会将命中专家（仅约 1 个 token）补零算满 16 行，`rocprofv3` 统计的硬件 MFMA 浮点量除以 HBM 流量为 `60 FLOPs/B`（$`2 \times 16 / 0.531`$），有效逻辑计算密度更低。此区间 `MXFP4-W4A16` 因 253M 条总 VALU 解包指令拖慢供数，有效 HBM 带宽被压在 2.65 TB/s（44.2%）；`MXFP4-W4A8` 将总 VALU 降至 137M，有效 HBM 带宽提升至 **3.83 TB/s（63.9%）**。
- **大 M（`M = 8192`，算力受限）**：有效算力达 **853.2 TFLOPS**（32.6% FP8 峰值）。由于 K-loop SWAR 解码使 `VALU/MFMA` 升至 **4.582**（对比 `INT4-W4A8` 的 3.779），大 M 比 `INT4-W4A8` 慢约 10%。

### 4.2 两卡 EP2 服务差距定位与对称 Tile 调优

两卡单阶段服务 Trace（[mi325x_trace_per_step.csv](../results/mi325x_trace_per_step.csv)）表明，`MXFP4-W4A8` 在 8K Prefill / C32 Decode / C64 Decode 分别比 `INT4-W4A8` 慢 `+78.27 / +4.19 / +3.42 ms`。其中 `W13 + W2` GEMM 贡献了 `+90.84 / +4.24 / +3.58 ms`（Prefill 阶段部分被 `INT4-W4A8` 多出的 18.11 ms 通信等待抵消），两次激活量化在 Decode 下仅差 `0.03 ms`。

按真实 EP2（E192）为 `W13` / `W2` 独立搜索 tile 后（M16/32/64 将 `BN` 从 128 缩至 64，M4096 从 256 缩至 128；原始数据：[tiles](../results/mi325x_bonus1_exact_fp8_tiles.csv)、[graph](../results/mi325x_bonus1_exact_fp8_graph.csv)、[e2e](../results/mi325x_bonus1_exact_fp8_e2e.csv)）：
- 双 rank 双 seed 输出一致，完整 MoE Graph 在 M16/32/64/4096 降延迟 **6.16%–8.97%**；
- 独立同卡对照批次中，两卡 E2E（C16 / C32 / C64）输出吞吐再提 **+2.29% / +1.62% / +2.14%**（`530.61→542.75 / 698.97→710.28 / 853.57→871.80 tok/s`），平均 TPOT 降 2.09%–2.36%。

### 4.3 激活组量化（`ACT_GROUP=128`）代价实测

独立同卡对照批次下对比逐 token（`ACT_GROUP=0`）与 `ACT_GROUP=128`（原始数据：[timing](../results/mi325x_group128_roofline_timing.csv)、[pmc](../results/mi325x_group128_roofline_pmc.csv)、[e2e](../results/mi325x_group128_e2e_8k1k.csv)）：

| 维度 | `ACT_GROUP=0`（默认） | `ACT_GROUP=128` | 变化与根因 |
|---|---:|---:|---|
| 单卡 6 档 Graph 延迟 | 基准 | **+17.64% – +66.40%** | M16 `FETCH` `1.64→3.02 GB`；M8192 `VALU/MFMA` `4.58→7.73`、算力 `850.4→511.1 TFLOPS` |
| 两卡 E2E（C16 / C32 / C64，tok/s） | 531.1 / 700.7 / 861.4 | **413.8 / 531.0 / 659.2** | 吞吐降 **22.08% / 24.23% / 23.48%**，平均 TPOT 增 29.58%–33.03% |

尽管 `ACT_GROUP=128` 将 GPQA 五轮均值提升至 77.68%（+1.72 pp），但 E2E 吞吐已低于 `MXFP4-W4A16` 基线，因此默认主线维持 `ACT_GROUP=0`。

### 4.4 释放原 E8M0 scale 消除显存冗余

加载期预计算 K32 `base` 副表后立即释放原 E8M0 scale 存储，避免双份常驻（已合入 [aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) 默认启用；原始数据：[memory](../results/mi325x_bonus2_scale_release_memory.csv)、[e2e](../results/mi325x_bonus2_scale_release_e2e.csv)）：
- **显存与 KV**：全 40 层释放原 E8M0 scale 张量 **7.91 GiB/卡**，连同分配器开销使 `weights + non-torch` 从 157.10 降至 **148.66 GiB/卡**（−8.44 GiB/卡），可用 KV 由 71.41 恢复至 **79.87 GiB/卡**（16.60M tokens），与 `MXFP4-W4A16`（79.92 GiB/卡）基本持平。
- **正确性与高并发吞吐**：双 EP2 rank 在 M16/64/4096/8192 的 eager 与 Graph 输出逐位一致；两卡 8K/1K（C64 / C96，各 1 预热 + 2 正式零失败）吞吐变化 **−0.65% / +0.06%**（`866.72→861.08 / 947.48→948.09 tok/s`），无吞吐损失。
