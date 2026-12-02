# MI325X `INT4-W4A8`（AITER CK，重量化、吞吐优先）

核心源码：[dsv41_packed_int4.py](../src/mi325x_packed_int4/dsv41_packed_int4.py) · 底层补丁：[aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch) · 启动入口：`MOE_MODE=packed_int4`（见 [scripts/reproduce.md](../scripts/reproduce.md)）。加载期 MSE 搜索与字内重排原理见 [moe-gemm-mechanisms.md](moe-gemm-mechanisms.md)。

---

## 1. 核心机制与三处改造

AITER Composable Kernel（CK）在 gfx942 上已有成熟的 INT4 权重 × FP8 激活（`INT4-W4A8`）两阶段 MoE 流水线，但要求**逐输出通道 FP32 scale**，不支持 MXFP4 的 K32 块级 E8M0 scale。本路径在加载期完成格式转换并补齐模型语义与分布式支持：

1. **加载期 MSE 裁剪搜索与重排**：
   - 仅拦截 `RoutedExperts`，普通线性层保留原生 `DeepseekV4FP8Config` 路径。
   - 逐专家将 MXFP4 解码为 FP32，沿输出通道在裁剪比例 `r ∈ {1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7}` 上网格搜索最小 MSE 的对称 INT4（`[-7, 7]`），将 K32 块缩放压成整行单 scale（代价：第 0 层 W13 权重重构相对 L2 为 **12.91%**，W2 为 **8.93%–11.62%**）。
   - 执行 AITER `shuffle_weight(..., (16, 16), use_int4=True)` 与 8×INT4→`uint32` 重排打包；运行时激活采用动态逐 token FP8 量化。
2. **CK GEMM1 Epilogue 融合 `swiglu_limit=10`**：
   - 原版 CK stage1 仅支持普通 SiLU 或 `swiglu_oai`（`alpha=1.702, limit=7`），不消费 DeepSeek-V4.1 的 `swiglu_limit=10`。
   - 通过 [aiter-0.1.28-ck-swiglu-clamp.patch](../patches/aiter-0.1.28-ck-swiglu-clamp.patch) 在 `gridwise_moe_gemm.hpp` 与代码生成链中新增 `silu_clamp_and_mul`（`gate = min(gate, 10)`，`up = clamp(up, -10, 10)`），与 GEMM1 融合，避免额外写回再激活的带宽浪费。
3. **Expert TP1/2/4/8 分片与 256 对齐 Padding**：
   - 保留原生 checkpoint 的无 padding 切分偏移，仅将本地专家中间维向上对齐到 CK 要求的 256 宽度（尾部补零），复用 vLLM 原生 TP SUM 归约：

| Expert TP | 每卡逻辑中间宽度 | 每卡物理宽度（256 对齐） | 补零浪费 | 验证状态 |
|---:|---:|---:|---:|---|
| 1（EP2 / DP2+EP2） | 2304 | 2304 | **0.0%** | 调优/默认基线完整 E2E + 质量评测通过 |
| 2（EP-off TP2） | 1152 | 1280 | +11.1% | 完整 E2E（相对默认 `MXFP4-W4A16` +39.4%–49.6%）+ GSM128 126/128 |
| 4（EP-off TP4） | 576 | 768 | **+33.3%** | 完整 E2E（相对默认 `MXFP4-W4A16` +13.4%–20.9%）+ GSM128 125/128 |
| 8（EP-off TP8） | 288 | 512 | **+77.8%** | 8-rank 真实 SUM 归约算子门禁通过（完整模型 E2E 未测） |

**为什么 EP-on 收益率远高于 EP-off（TP2 / TP4 / TP8）**：
1. **256 对齐补零开销随 Expert TP 放大**：EP-on（Expert TP1）物理宽度 2304 无补零；TP4 补零达 33.3%（W13 多算 1/3 零列、W2 多读 1/3 零行），TP8 更高达 77.8%，结构上不适合生产关闭 EP 跑 Expert TP8。
2. **维度切碎拉低单层算子加速上限**：在不含通信的单卡 E384 真实第 0 层算子对照（39 组规模）中，`INT4-W4A8 (CK)` 相对默认 `MXFP4-W4A16` 的 Graph 延迟最高降幅在 TP1 为 **77.8%**、TP2 为 **76.7%**，到 TP4 骤降至 **37.2%**——W13 输出列与 W2 归约维 `K` 缩小 4 倍叠加 33.3% 补零后，CK 固定 tile 利用率明显下降。
3. **专家碎片与 TP AllReduce 稀释**：EP-off TP4 下每卡仍保留全部 384 个极小分片专家，且每层引入 4 卡全量 TP AllReduce，MoE 计算占整步耗时比例低于 EP2，压缩端到端收益。

---

## 2. 性能与调优空间

- **同资源主基线 E2E（TP2/DP1/EP2，8K/1K，C16/C32/C64）**：输出吞吐 **641.01 / 876.80 / 1029.76 tok/s**，相对调优 `MXFP4-W4A16` 提升 **+45.18% / +52.84% / +47.28%**，平均 TPOT 降至 **21.92 / 32.68 / 56.38 ms**。
- **单层六档 Roofline 与两卡 EP2 表现**：在单卡第 0 层 E384 同批测量（[mi325x_roofline_timing_6m.csv](../results/mi325x_roofline_timing_6m.csv)）中，`M=16` 有效 HBM 带宽达 **3.57 TB/s（59.5%，1.41×）**；`M=64 / 256` 因 E384 下 CK 默认启发式选块回退至 **0.86×**；`M≥4096` 进入算力受限区，加速比升至 `M=4096` **1.68×**、`M=8192` **1.90×（940.4 TFLOPS，`VALU/MFMA=3.779`）**。在两卡 EP2（每卡 192 专家）纯净服务 Trace（[mi325x_trace_per_step.csv](../results/mi325x_trace_per_step.csv)）中，E384 M64 的回退并未在 EP2 C64 发生，8K Prefill / C32 Decode / C64 Decode 单步分别提速 **1.38× / 1.37× / 1.30×**，MoE 耗时占比压降至 **20.4% / 37.5% / 41.0%**。
- **EP2 E192 对称 Tile 调优验证**：上述主表全程设 `AITER_BYPASS_TUNE_CONFIG=1` 沿用默认 CK 启发式选块。补充 EP2（E192）对称调优后（单卡 BM32 在 M64 降 14.24%、BM64 在 M4096 降 6.56%，附加 K tile 最高完整 Graph 收益 2.80%；[e2e](../results/mi325x_bonus1_ck_e2e.csv)），2 卡 E2E（8K/1K，C16/C32/C64）输出吞吐中位数由 `635.37 / 871.89 / 1025.45` 变为 `641.08 / 870.62 / 1079.15 tok/s`（**+0.90% / −0.15% / +5.24%**），C64 中位 TPOT 降 **5.50%**（`59.59 → 56.31 ms`）。与 `MXFP4-W4A8` 同条件对称调优（+1.62%–2.29%）结果一致，主结论不依赖调优不对称。
