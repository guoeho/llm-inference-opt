# LLM Inference Optimizations

三个 DeepSeek-V4 / V4.1-Flash 推理优化项目，纵向覆盖 **算子与量化内核 → Persistent Megakernel 执行融合 → 多机无 NVLink 集群 PD 分离与投机解码调优**：

| 项目 | 层次 | 硬件与负载 | 核心实测结果 | 报告 |
|---|---|---|---|---|
| **MXFP4 MoE 走 FP8 MFMA** | 数值格式 / 算子 / 跨平台 | 2×MI325X（TP2/EP2）+ 4×H200（TP4/EP4），8K/1K | MI325X C16–64，相对同卡调优 W4A16：保权 FP8 输出吞吐 **+19.7%–+23.2%**，Packed INT4 **+45.2%–+52.8%** | [mxfp4-moe-fp8](projects/mxfp4-moe-fp8/README.md) |
| **Mono Decode M42 → M96** | Persistent Kernel / LDS / PD 分离 | 4×MI325X（TP4）+ 单机 1P1D（P/D 各 TP4） | 纯 Decode（8K/512）C48 / C96 相对原版 mono **+34.2% / +18.1%**；Decode-only 可用 KV 比常规 TP4 **+22.8 GiB（+18.6%）** | [mono-decode-m96](projects/mono-decode-m96/README.md) |
| **RTX 6000D 跨机 PD 分离** | 集群互联 / PD 拓扑 / SLO 调优 | 32×RTX 6000D（PCIe + 8×400G RoCE），16K/1K & 24K/2K，K5 | 24 卡 4P2D 优工作点 **4,482 tok/s**（Mean TTFT 8.0 s；P8200+PHB 同并发 TTFT **−23.7%**）；16 卡 3P1D **3,409 tok/s** | [rtx6000d-pd-serving](projects/rtx6000d-pd-serving/README.md) |

公共测量口径见 [docs/methodology.md](docs/methodology.md)，已知局限与后续方向见 [ROADMAP.md](ROADMAP.md)。

![MI325X TP2/EP2 输出吞吐与平均 TPOT 对照（8K/1K）](projects/mxfp4-moe-fp8/results/fig1_mi325x_e2e_throughput_tpot.svg)

## 核心技术要点

- **精确 MXFP4→FP8（保权路线）**：审计全模型 40 层 169.9 亿个 E8M0 scale（行内指数跨度 ≤ 7，满足无损折入 E4M3FNUZ），通过 AMDGCN `v_perm_b32` SWAR 在寄存器内解码，单卡 M16 有效 HBM 带宽由 44.2% 提至 63.9%；加载期释放原 scale（7.91 GiB/卡）后可用 KV 与强 W4A16 持平（79.87 vs 79.92 GiB/卡）。
- **Packed INT4 与 H200 跨平台对比**：MI325X 上补齐 CK `swiglu_limit=10` 融合与 Expert TP 分片，取得最高吞吐（对称调优后不改排序）；迁移至 H200 后，C16 同卡三方对照中 CUTLASS Packed INT4（−2.20%）落后于原生保留 K32 scale 的 Humming W4A8（+15.24%），单卡 EP4 与 `ncu` 拆解显示 Hopper 上应优先使用 Humming。
- **Mono M42→M96 扩容**：定位原版 M42 上限来自 shared expert 任务数 `36×ceil(M/6)` 超出单轮 256 CTA；在 64 KiB LDS 内重排 union 布局（M96 精确 65,536 B、0 VGPR spill）并改为两轮 304 CTA 调度，消除 C48 回退悬崖（聚合 +17.98%），M96 288 与 304 CTA 首步 logits 逐位一致。
- **Decode-only 去重与长上下文扩展**：PD 分离 Decode-only 节点释放 `weights942` 构建后不再使用的原权重（93.23 GiB/卡，M42/80/96 逐位一致），可用 KV 达 145.31 GiB/卡（较常规 TP4 +18.6%），同内核去重零计算开销；C96 输入扩至 32K–544K 时，相对常规 TP4 吞吐优势从 +20.6% 扩大至 +26.8%。
- **无 NVLink 32 卡互联与跨机 PD 调优**：实测机内 PCIe PXB/NODE/SYS 带宽阶梯与跨机 8 口 RoCEv2（300–303 GB/s、3P→1D 汇聚降 24.3%）；在 24 卡 4P2D 上将 P 预算调至 `8200`（避开 8192 JIT）并仅对 P 侧启用 `NCCL_P2P_LEVEL=PHB`（跨近邻卡对由 `SHM/direct` 切 `P2P/CUMEM`），同并发 C144 吞吐 +4.0% / Mean TTFT −23.7%。
- **跨机 PD 耦合排队与拓扑诊断**：验证了固定并发下 D 侧启用 `FULL_AND_PIECEWISE` Graph 虽压低 TPOT 34.5%，却提前把请求冲入 P 队列导致 goodput 跌 91.3%（3.537→0.309 req/s）；16 卡 3P1D 对照确认 D 侧 DP2 较 PP2 吞吐高 +15.9%–+28.3%，并归档 v0.30 DSpark 草稿 MXFP4 补丁与 NIXL/Mooncake 代理。

## 仓库结构

```text
LICENSE      Apache-2.0 开源协议
docs/        公共测量口径（methodology.md）与项目报告模板（report-template.md）
projects/    三个项目的主报告、专题文档、核心源码/补丁、复算工具、数据与 SVG 图表
ROADMAP.md   已知局限与后续方向
AGENTS.md    技术报告组织、审阅与写作规范
```
