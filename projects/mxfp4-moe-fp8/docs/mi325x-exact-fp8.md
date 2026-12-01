# MI325X `MXFP4-W4A8`（Triton SWAR，零重量化）

核心源码：[mxfp4_fp8.py](../src/mi325x_exact_fp8/mxfp4_fp8.py)、[aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) · 启动入口：`MOE_MODE=exact_fp8`（见 [scripts/reproduce.md](../scripts/reproduce.md)）。逐位原理推导见 [moe-gemm-mechanisms.md](moe-gemm-mechanisms.md)。

---

## 1. 数学条件与全 40 层审计

MXFP4 权重由 4-bit E2M1 值与每 32 个权重共享的 E8M0（纯 2 的整数幂）block scale 组成。若同一输出通道内所有 K32 块的指数跨度满足 `max(e) - min(e) ≤ 11`，则可提取逐行公共参考指数：

```text
ref   = max(e) - 127 - 5
delta = e - 127 - ref        # 落在 [-6, 5]
base  = 0x38 + (delta << 3)  # 预计算为 E4M3FNUZ 指数基字节
```

此时每个 E2M1×scale 都能**无损映射为 FP8 E4M3FNUZ normal 数**（最大幅值 6.0×2⁵ = 192 ≤ 240），公共 `2^ref` 留在输出 epilogue 一次性乘回，**对原 MXFP4 checkpoint 零新增重量化误差**（运行时激活仍采用动态逐 token FP8 量化）。

对 DeepSeek-V4.1-Flash 全部 **40 层、149,422,080 行、16,986,931,200 个 E8M0 scale** 的只读审计结果：
- **W13**（70,778,880 行）：最大行内指数跨度 **6**（100% ≤ 11，NaN 码 255 计数为 0）。
- **W2**（78,643,200 行）：最大行内指数跨度 **7**（100% ≤ 11，NaN 码 255 计数为 0）。

---

## 2. SWAR 成对 Nibble 解码（AMDGCN `v_perm_b32`）

将 K 维相邻 4 个 packed 字节拼成一个 `uint32`（含 8 个 FP4 权重），利用外提的 8-byte 尾数表（`0x1c181410 : 0x0c080000`）与预计算并广播的 `packed_base`，以 16 条向量指令同时解码 8 个 E4M3FNUZ 字节（节选自 [aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py#L105-L123)）：

```asm
v_and_b32     $2, 0x07070707, $6      // 4×低 nibble 幅值码
v_lshrrev_b32 $3, 4, $6
v_and_b32     $3, 0x07070707, $3      // 4×高 nibble 幅值码
v_perm_b32    $0, $8, $9, $2          // 查表得到低 nibble E4M3 尾数+偏置
v_perm_b32    $1, $8, $9, $3          // 查表得到高 nibble E4M3 尾数+偏置
v_add_u32     $0, $0, $7              // 叠加预计算 K32 base 字节（无字节进位）
v_add_u32     $1, $1, $7
v_perm_b32    $2, $10, $11, $2        // 零值掩码（mag==0 -> 0x00, else 0xff）
v_perm_b32    $3, $10, $11, $3
// 合并符号位 (0x08<<4 / 0x80) 并与零值掩码相与，直接产出 8 个 E4M3FNUZ 字节
```

---

## 3. 从初版 616 μs 到终版 441 μs：ISA 与硬件计数器驱动迭代

每一步迭代均先过**输出逐位一致（bitwise identical）门禁**，再用真实第 0 层 E384 Graph replay 测量：

| 迭代阶段 | Profiling 发现 | 改动 | 真实第 0 层实测效果 |
|---|---|---|---|
| **瓶颈定位（同值 INT4 控制）** | M16 下投影占局部 MoE 94%–97%；早期 Triton VALU 指令数是 CK 的 **3.4×**（340.97M vs 100.53M） | 聚焦 K-loop 解码与加载指令密度 | 确定主优化目标为解码 VALU 与供数 |
| **1. SWAR 查表 + AITER 集成** | 通用标量分支解码过重 | 切入 `v_perm_b32` 内联汇编与 AITER 路由 | M16 从初版 **616.09 μs** 降至 ~492.6 μs |
| **2. Full-tile 去无效掩码** | 查实际编译 ISA：已是 128-bit load，但含 4 组边界 EXEC 分支与紧邻 `vmcnt(0)` | 对完整 tile 去掉无效 load 掩码 | 分支归零，M16–1024 降 **4.26% – 5.22%**（M16 → 466.9 μs），逐位一致 |
| **3. LUT 常量外提** | 查表常量在 K-loop 内反复构造 | 将 4 个 `uint32` LUT 常量外提至循环外 | M16–1024 再降 **2.21% – 3.42%**（20/20 轮更快），逐位一致 |
| **4. K32 base 预计算** | TTGIR 显示 K-loop 内反复加载 row reference 并做布局转换 | 加载期预计算 K32 FP8 base 字节，按 word 广播 | 每 K-tile 少 18 条向量指令，动态 VALU −5.00%、VMEM −4.20%；再降 **1.91% – 2.31%**（M16 → **441.53 μs**），逐位一致 |
| **负结果：`num_stages=2`** | 尝试自动两级流水线掩盖访存 | `num_stages` 1→2 | 编译器为展开 FP8 B 分配 LDS，VGPR 108/98→162/168、LDS 16→36 KiB、动态 LDS 指令 +59.4%，完整 MoE **慢 54%–55%**，淘汰 |

---

## 4. 后端选型：为什么 `MXFP4-W4A8` 选 Triton 而非 CK

同步实现了同样保留 MXFP4 权重的 **`MXFP4-W4A8 (CK)` 成对 nibble 解码后端**（将两 K-tile 非 MFMA VALU 从 1214 降至 734，单投影较上一版 CK 降 19.5%–22.7%）。但在包含排序、两次量化与归约的完整 local MoE（E384 TP1）同卡对照中，CK 后端小 M 仍慢于选定 Triton，因此 E2E 选定 Triton：

| 完整 local MoE（E384 TP1，μs） | M16 | M32 | M64 | M1024 |
|---|---:|---:|---:|---:|
| **选定 `MXFP4-W4A8 (Triton)`**（NS1 fulltile + LUT + base） | **441.53** | **781.24** | **1178.45** | 2616.45 |
| `MXFP4-W4A8 (CK)`（成对 nibble 解码） | 460.34 (+4.26%) | 804.25 (+2.95%) | 1201.50 (+1.96%) | **2613.59** (−0.11%) |
| 同轮 `MXFP4-W4A16`（BM16 路由） | 640.21 | 1143.14 | 1702.42 | 3793.75 |

---

## 5. 六档单层 Roofline、显存优化与调优分析

- **全形状性能与硬件计数器（单卡 E384，见 [mi325x_roofline_timing_6m.csv](../results/mi325x_roofline_timing_6m.csv)）**：在 `M = 16 / 64 / 256 / 1024 / 4096 / 8192` 全六档稳定加速 **1.44× / 1.45× / 1.43× / 1.43× / 1.46× / 1.73×**（零回退）。`M=16` 将有效 HBM 带宽从 `MXFP4-W4A16` 的 2.65 TB/s（44.2%）推升至 **3.83 TB/s（63.9%）**；`M=8192` 达 **853.2 TFLOPS**（32.6% FP8 峰值），因 K-loop SWAR 解码使 `VALU/MFMA` 升至 **4.582**（对比 `INT4-W4A8` 的 3.779），对应大 M 落后 10% 的主要原因。
- **两卡 EP2 服务差距定位与对称 Tile 调优**：纯净服务短 Trace（[mi325x_trace_per_step.csv](../results/mi325x_trace_per_step.csv)）显示，`MXFP4-W4A8` 在 8K Prefill / C32 Decode / C64 Decode 分别比 `INT4-W4A8` 慢 `+78.27 / +4.19 / +3.42 ms`，其中 `W13 + W2` 投影贡献了 `+90.84 / +4.24 / +3.58 ms`（激活量化仅差 `0.03 ms`）。按真实 EP2（E192）分投影独立搜索 tile 后（M16/32/64 将 BN 从 128 缩至 64，M4096 从 256 缩至 128；[tiles](../results/mi325x_bonus1_exact_fp8_tiles.csv)、[graph](../results/mi325x_bonus1_exact_fp8_graph.csv)、[e2e](../results/mi325x_bonus1_exact_fp8_e2e.csv)），双 rank 双 seed 逐元素一致，完整 MoE Graph 在 M16/32/64/4096 降延迟 **6.16%–8.97%**，2 卡 E2E（C16/C32/C64）输出吞吐再提 **+2.29% / +1.62% / +2.14%**（`530.61→542.75 / 698.97→710.28 / 853.57→871.80 tok/s`），平均 TPOT 降 2.09%–2.36%。
- **激活组量化（`ACT_GROUP=128`）代价实测**：同卡对比 `ACT_GROUP=0`（逐 token）与 `ACT_GROUP=128`（[timing](../results/mi325x_group128_roofline_timing.csv)、[pmc](../results/mi325x_group128_roofline_pmc.csv)、[e2e](../results/mi325x_group128_e2e_8k1k.csv)）：单卡 6 档 Graph 延迟增加 **17.64%–66.40%**（M16 因 `BK=128` 与逐组 scale 读取使 `FETCH` 从 1.64 增至 3.02 GB；M8192 因 K-loop 逐组缩放使 `VALU/MFMA` 从 4.58 升至 **7.73**、有效算力从 850.4 降至 **511.1 TFLOPS**）；2 卡 E2E（C16/C32/C64）输出吞吐下降 **22.08% / 24.23% / 23.48%**（`531.1→413.8 / 700.7→531.0 / 861.4→659.2 tok/s`），平均 TPOT 增加 29.58%–33.03%。尽管 GPQA 五轮均值升至 77.68%（+1.72 pp），吞吐已低于 `MXFP4-W4A16`，故默认主线保持 `ACT_GROUP=0`。
- **释放原 E8M0 scale 消除显存冗余**：加载期预计算 K32 base 副表后释放原 E8M0 scale storage（不再双份常驻，已合入 [aiter_fp8_adapter.py](../src/mi325x_exact_fp8/aiter_fp8_adapter.py) 默认启用；[memory](../results/mi325x_bonus2_scale_release_memory.csv)、[e2e](../results/mi325x_bonus2_scale_release_e2e.csv)），双 EP2 rank 在 M16/64/4096/8192 的 eager 与 Graph 输出逐位一致，全 40 层释放 **7.91 GiB/卡**（weights + non-torch 从 157.10 降至 **148.66 GiB/卡**），可用 KV 预算由双份常驻的 71.41 恢复至 **79.87 GiB/卡**（16.60M tokens），与 `MXFP4-W4A16` 基线（79.92 GiB/卡）基本持平；2 卡 8K/1K 高并发（C64 / C96，各 1 预热 + 2 正式零失败）输出吞吐变化 **−0.65% / +0.06%**（`866.72→861.08 / 947.48→948.09 tok/s`），无吞吐损失。
