# RTX 6000D 多机互联剖析与跨节点 PD 分离调优

在 32×RTX 6000D（4 节点、无 NVLink 的 PCIe Gen5 架构 + 8×400 Gb/s RoCEv2）上，针对 `DeepSeek-V4-Flash-0731-NVFP4` 与 DSpark K5 投机解码，完成了全集群单机/跨机通信实测、24 卡 4P2D（16K/1K）与 16 卡 3P1D（24K/2K）跨机分离式推理（NIXL/UCX 与 Mooncake）拓扑选型及参数调优：

- **32 卡 PCIe/RoCE 互联画像**：无 NVLink 机内呈两两 PXB 近邻（单向 53.6 GB/s、双向 79.2 GB/s、0.94 μs），跨 PCI 主桥（NODE）降至 32.5 GB/s、跨 NUMA（SYS）降至 28.9 GB/s；跨机 8 口 RoCEv2 GPUDirect RDMA 稳定 **300–303 GB/s**（64 MiB 峰值 **335.9 GB/s**），但 **3P→1D 同步汇聚出现 −24.3% 衰减**（305.0 → 230.9 GB/s）。
- **24 卡 4P2D（真实 GovReport 16K/1K，DSpark K5）**：确定四卡 `TP2×DP2`（EP on）+ 双四卡 D 优于 5P1D（−16.2%）与单八卡 D（−8.5%）；通过 **P 调度预算 `16640→8200`**（规避 8192 JIT）与 **P 侧 `NCCL_P2P_LEVEL=PHB`**（跨近邻卡对从 `SHM/direct` 主机内存中转切为 `P2P/CUMEM` PCIe 直访，EP combine 降 22%–28%），同并发 C144 吞吐 **+4.0%**（4,121→4,287 tok/s）、Mean TTFT **−23.7%**（9.19→7.01 s）；最终优工作点 **C160 达 4,482.2 ± 28.2 tok/s**（Mean TTFT 7.995 s、Mean TPOT 25.45 ms、goodput 3.550 req/s）。
- **16 卡 3P1D（真实 GovReport 24K/2K，DSpark K5）**：同套 P 侧优化在 **C112 达 3,409.3 ± 26.5 tok/s**（Mean TTFT 9.342 s、Mean TPOT 25.97 ms、goodput 1.315 req/s）。
- **反直觉负结果与拓扑诊断**：D 侧开启 `FULL_AND_PIECEWISE` Graph 使 Mean TPOT 降 **34.5%**（25.41→16.64 ms），但固定并发下提前补发请求冲垮 P 队列，Mean TTFT 恶化至 **14.97 s**、goodput 从 3.537 跌至 **0.309 req/s**（−91.3%）；16 卡 3P1D 对照中，D 采用 DP2 较 PP2 吞吐高 **+15.9%**（16K C128）至 **+28.3%**（24K C80 全 DP2）。

> **工作范围**：vLLM 0.30.0 引擎、FlashInfer/DeepGEMM 算子与 NIXL/Mooncake 传输库为上游组件；本人工作是 32 卡互联测试与拓扑分析、24 卡/16 卡 PD 分离实验设计与端到端调优，以及自研 [v0.30 DSpark 草稿 MXFP4 分派补丁](patches/v030-dspark-mxfp4/README.md)、[NIXL Least-Inflight PD 代理](tools/pd_proxy.py)、[Mooncake PD 代理与计数观测 hook](patches/v030-pd-mooncake/README.md) 及 [GovReport 精确长度压测工具](tools/jsonl_dataset.py)（含 5 项离线单测）。

> 环境：4 节点 × 8 RTX 6000D（单卡 83.64 GiB，PCIe Gen5，8×400 Gb/s RoCEv2），双 Xeon Gold 6530（128 逻辑 CPU，4 NUMA），`vllm/vllm-openai:v0.30.0`（`DeepSeek-V4-Flash-0731-NVFP4`，FP8 KV，关闭本地 prefix cache）。每档 2C 完整请求预热 + 3 轮 × 4C 正式请求，均值 SLO 为三轮 Mean TTFT ≤ 10 s 且 Mean TPOT ≤ 50 ms。公共口径见 [methodology](../../docs/methodology.md)。

![RTX 6000D 24-GPU 4P2D and 16-GPU 3P1D Scaling and SLO Curves](results/fig1_pd_scaling_slo.svg)

---

## 1. 集群互联画像与拓扑约束

四台 RTX 6000D 服务器无 NVLink，机内按 PCIe 距离分为四个近邻卡对（`[0,1]`、`[2,3]` 归 NUMA 0，`[4,5]`、`[6,7]` 归 NUMA 2），每对直连两口 400 Gb/s RoCE 网卡。

| 通信层级 | 代表链路 | 实测带宽 / 延迟 | 对并行拓扑的约束 |
|---|---|---:|---|
| 机内近邻 PXB | GPU 0↔1 / 2↔3 / 4↔5 / 6↔7 | 单向 **53.56 GB/s** · 双向 **79.24 GB/s** · **0.94 μs** | TP2 通信最优（256 MiB AllReduce 7.26 ms） |
| 机内同 NUMA NODE | GPU 0↔2 / 4↔6（跨 PCI 主桥） | 单向 **32.5 GB/s** · 双向 **50.5 GB/s** · **1.57 μs** | TP4 256 MiB AllReduce 增至 15.65 ms；NCCL 默认对跨近邻卡对走 `SHM/direct` |
| 机内跨 NUMA SYS | GPU 0↔4 等 | 单向 **28.9 GB/s** · 双向 **39.2–43.6 GB/s** · **1.64 μs** | PP2 四对并发每对仅 11.5 GB/s，跨 NUMA 建单八卡代价高 |
| 跨机 8 口 RoCEv2 | 任意两节点 8×256 MiB | **300.0–302.9 GB/s**（64 MiB 峰值 **335.9 GB/s**） | 支撑跨机 PD KV 传输；单口仅 48.0 GB/s，须启用多口 GDRDMA |
| 跨机多 P 汇聚 | 1P / 2P / 3P → 同 1 个 D | 300.4 / 305.0 → **230.9 GB/s（−24.3%）** | 3P 同步打满同一 D 会触发汇聚衰减，需关注接收排队 |

![RTX 6000D Intra-Node PCIe and Inter-Node RoCEv2 Interconnect](results/fig2_interconnect_and_incast.svg)

---

## 2. 跨机 PD 选型与两项核心优化

1. **为什么选 4P2D 与双四卡 `TP2×DP2`（EP on，K5）**：
   - 8 卡 decode-only 筛选（共享 16K 前缀，C128）：双独立四卡 `TP2×DP2`（**4,874 ± 139 tok/s**）高于单八卡 `TP2×DP4`（4,242 tok/s）与 `TP4×DP2`（3,920 tok/s）。
   - 24 卡 16K/1K（C144）整机配比：4P2D 双四卡 D（**4,121 tok/s**）高于 5P1D（3,453 tok/s，**−16.2%**）与 4P + 单八卡 D（3,769 tok/s，**−8.5%**）。
   - 四卡 prefill-only（16K/1，C32）：保留 EP 较关闭 EP 高约 **+23%**（1.187 vs 0.962 req/s）。
2. **P 侧两项同并发实测收益（24 卡 4P2D，16K/1K，C144）**：

| 配置（P budget / P 通信） | 输出吞吐 (tok/s) | Mean / P95 TTFT (s) | Mean TPOT (ms) | Goodput (req/s) | 归因 |
|---|---:|---:|---:|---:|---|
| 原始 4P2D（`16640` / 默认） | 4,121.0 ± 8.8 | 9.190 / 26.510 | 23.52 | 3.167 | 大 chunk 排队偏长 |
| 缩小 P 预算（`8200` / 默认） | 4,216.6 ± 23.2 | 7.866 / 26.074 | 24.16 | 3.305 | 改善 chunked prefill 排队；`8192` 触发正式 JIT，`8196` 预热对齐报错 |
| **P8200 + P 侧 PHB（`8200` / `PHB`）** | **4,286.5 ± 30.8** | **7.010 / 24.357** | 24.36 | **3.437** | 同 NUMA 跨近邻卡对由 `SHM/direct` 切为 `P2P/CUMEM`，EP combine 降 22%–28% |

> **关键机制澄清**：`NCCL_P2P_LEVEL=PHB` 优化的是 **P 实例内部四卡间**经 PCI 主桥的 GPU 显存直访（绕开 `SHM/direct` 主机内存中转），既不是关闭/开启 RDMA，也未更换跨节点 P→D 的 NIXL/UCX 协议。D 侧加 PHB 在 C160 仅 +0.38%（落在轮间波动内），故仅对 P 侧开启。

---

## 3. 最终工作点、反直觉负结果与拓扑对照

### 3.1 最优配置并发扫描摘要

完整逐轮原始数据见 [pd_24gpu_16k_1k.csv](results/pd_24gpu_16k_1k.csv)（33 轮）与 [pd_16gpu_24k_2k.csv](results/pd_16gpu_24k_2k.csv)（24 轮）：

| 规模与负载 | 档位 | 输出吞吐 (tok/s) | Mean / P95 TTFT (s) | Mean TPOT (ms) | Goodput (req/s) | 联合达标率 | SLO 判断 |
|---|---:|---:|---:|---:|---:|---:|---|
| **24 卡 4P2D · 16K/1K** | C144 | 4,289.3 ± 43.8 | 7.012 / 24.355 | 24.36 | 3.430 | 81.9% | 通过 |
| **24 卡 4P2D · 16K/1K** | **C160** | **4,482.2 ± 28.2** | **7.995 / 26.879** | **25.45** | **3.550** | **81.1%** | **通过（优先）** |
| 24 卡 4P2D · 16K/1K | C176 | 4,563.2 ± 36.1 | 9.940 / 29.471 | 26.11 | 3.428 | 76.9% | 三轮两轮越 10s 线 |
| **16 卡 3P1D · 24K/2K** | **C112** | **3,409.3 ± 26.5** | **9.342 / 37.836** | **25.97** | **1.315** | **79.0%** | **通过（优先）** |
| 16 卡 3P1D · 24K/2K | C120 | 3,542.6 ± 20.3 | 9.912 / 40.362 | 26.71 | 1.362 | 78.8% | 余量仅 88 ms |
| 16 卡 3P1D · 24K/2K | C128 | 3,674.2 ± 37.6 | 10.477 / 43.231 | 27.21 | 1.404 | 78.3% | TTFT 越线 |

*边界说明*：均值 SLO 不等于 95% 逐请求达标——固定并发压测下突发首批请求会推高 P95 TTFT（C144 对照中首批 144 请求仅 41 条达标，后续 432 请求 100% 联合达标）；若线上要求严格逐请求 P95 TTFT，仍需引入 P 侧准入控制。

### 3.2 D Graph 加速反而摧毁 Goodput（未采用）

在 24 卡 4P2D（P8200 + PHB）上，将 D 的 Graph 模式从 `FULL_DECODE_ONLY` 改为 `FULL_AND_PIECEWISE` 后，C160 的 D 侧 TPOT 下降 **34.5%**（25.41 → 16.64 ms），但固定并发下更快的 D 完成节奏把请求提前推回 P 队列（P waiting 均值 16.93 → 48.15），导致 **Mean TTFT 从 8.07 s 恶化至 14.97 s，goodput 暴跌 91.3%（3.537 → 0.309 req/s）**；降并发到 C128 虽恢复均值 SLO，吞吐（4,454 tok/s）仍未超过原 C160。这是典型的 PD 耦合排队现象：单侧 decode 加速在 P 侧受限时不能自动转化为整机 SLO 收益。

### 3.3 16 卡 3P1D PP2 vs DP2 拓扑诊断

在 16 卡 3P1D 诊断（v0.30 服务端 + v0.29 客户端，[pd_pp2_dp2_topology.csv](results/pd_pp2_dp2_topology.csv)）中，保持 P=PP2 与 Mooncake 不变、仅将 D 从 PP2 改为 DP2，16K/1K C128 吞吐提升 **+15.9%**（2,643 → 3,064 tok/s，TPOT 36.44 → 29.38 ms），与全 DP2+NIXL（3,092 tok/s）接近；24K/2K C32–C80 四档全 DP2 全面领先全 PP2（C80：2,760 vs 2,152 tok/s，**+28.3%**）。同四卡 decode-only 验证（v0.30，C128）复现了 DP2 > PP2 的解码优势（3,570 vs 3,088 tok/s）。

![RTX 6000D P-Side Tuning, D-Graph Tradeoff, and PP2 vs DP2 Topology](results/fig3_tuning_and_topology.svg)

---

## 4. 补丁、工具与专题文档索引

| 模块 / 文档 | 内容 |
|---|---|
| [docs/interconnect.md](docs/interconnect.md) | 32 卡 RTX 6000D 单机 PCIe 带宽/延迟矩阵、TP/PP 集合通信、跨机 RoCEv2 与多 P 汇聚实测 |
| [docs/pd-disagg-tuning.md](docs/pd-disagg-tuning.md) | 24 卡 4P2D（16K/1K）与 16 卡 3P1D（24K/2K）完整选型、PHB/SHM 机制、D Graph 反直觉实验与全并发扫描表 |
| [docs/topology-pp2-dp2.md](docs/topology-pp2-dp2.md) | 16 卡 3P1D PP2/DP2 拓扑对照（NIXL vs Mooncake）与单侧 decode-only 诊断 |
| [docs/reproduce.md](docs/reproduce.md) | 固定镜像、GovReport 精确数据制备、补丁准备、NIXL 代理与脱敏启动/压测命令 |
| [patches/v030-dspark-mxfp4/](patches/v030-dspark-mxfp4/README.md) | vLLM 0.30 DSpark 草稿 MXFP4 分派修复 hook + 3 项离线单测 |
| [patches/v030-pd-mooncake/](patches/v030-pd-mooncake/README.md) | PP2 PD Mooncake 代理与传输计数观测 hook + 2 项离线单测 |
| [tools/](tools/pd_proxy.py) | [pd_proxy.py](tools/pd_proxy.py)（NIXL 代理）、[jsonl_dataset.py](tools/jsonl_dataset.py)（精确长度压测适配）、[prepare_govreport.py](tools/prepare_govreport.py)（GovReport 制备） |

---

## 5. 已知限制与图表复现

- **已知限制**：未与 vLLM 0.30.0 同负载聚合式服务配对；均值 SLO 不等价于逐请求 P95 TTFT 达标；PP2/DP2 对照同时改变了传输后端（Mooncake vs NIXL）与客户端版本（v0.29）。完整范围说明见 [ROADMAP.md](../../ROADMAP.md#rtx6000d)。
- **无 GPU 图表复现**：

```bash
cd projects/rtx6000d-pd-serving
python3 results/plot_charts.py
```
