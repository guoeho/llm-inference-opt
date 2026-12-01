# 公共测量口径

所有项目共用。项目报告只写与本页不同的局部条件。

## 1. 硬件与软件栈

- **AMD MI325X（gfx942，304 CU，256 GiB HBM3E，峰值 6 TB/s）**：无原生 FP4 MFMA；dense FP8 MFMA 峰值约为 BF16 的 2 倍（[AMD MI325X Datasheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/instinct-mi325x-datasheet.pdf)）。
  - MoE 项目：vLLM `0.34.0+rocm100`、AITER `0.1.28.post1`、PyTorch `2.13.0+rocm10.0.0`。
  - Mono 项目：vLLM `0.32.1rc1.dev117+gdf3bd094a` ROCm nightly（含 Mooncake TCP KV 传输与 `DecodeBenchConnector`）。
- **NVIDIA H200（Hopper / SM90，141 GiB HBM3E，峰值 4.8 TB/s）**：vLLM `0.34.0`（`62d4bc3c7`）、`humming-kernels 0.1.19`、Hopper CUTLASS grouped W4A8、Nsight Compute `2025.2.1`。
- **NVIDIA RTX 6000D（4 节点 × 8 卡，单卡 83.64 GiB，PCIe Gen5 无 NVLink，8×400 Gb/s RoCEv2）**：vLLM `0.30.0`、`DeepSeek-V4-Flash-0731-NVFP4`（DSpark K5 投机解码）、NIXL/UCX 与 Mooncake KV 传输、真实互异 GovReport 精确长度语料。

## 2. 基线与调优对称性

- MoE 主表以同卡组、同 NUMA 的调优 `MXFP4-W4A16`（MI325X AITER 或 H200 Marlin）作分母；Mono 聚合对照以同组四卡原版 mono（准入 M≤42）作分母，Decode-only 对照同时覆盖同 NUMA 原版 mono 与关闭 mono 的常规 TP4。
- **调优状态说明**：若候选与基线调优程度不同，必须在项目报告中单列调优状态对比，不将未对齐调优或弱基线的数字混入主表。

## 3. 服务测量（聚合与 PD 分离）

- **聚合服务（Colocated E2E）**：使用 `vllm bench serve`，随机输入目标 8,192 tokens、固定输出 1,024 或 512 tokens，关闭前缀缓存、推测解码与 thinking；每档 1 轮预热 + 3 轮正式，吞吐与平均延迟取 3 轮均值，失败请求必须为 0。分位数口径在各表注写明（MoE 与 H200 表采用每轮 P90 再取均值，Mono 表采用三轮正式请求合池后算 P90/P99）。聚合指标混合 Prefill、Decode 与排空阶段，不等同于固定 `M` 的纯 Decode 延迟。
- **纯 Decode-only 满载（`DecodeBenchConnector`）**：用于剥离 Prefill 喂料与跨节点传输瓶颈，独立测量 Decode 节点稳态吞吐与 TPOT。每轮须同时核验满批门禁（实际 kernel `M` 的均值/P95/峰值、目标路径命中率、目标 CTA 步数、零 SWA prefill、零失败、零抢占）；双 NUMA 八卡并行测试时采用同卡组交叉配对，涨幅严格在同 NUMA 内计算。
- **真实 PD 分离（单机 1P1D 与跨机多节点 PD）**：单机 1P1D（P/D 各 TP4 + Mooncake TCP）固定同一组 Prefill 实例，仅切换 Decode 实例，确认远端 KV 命中率 100% 且无传输超时，记录 KV 利用率峰值、容量等待峰值、抢占次数与 D 端输出吞吐/TPOT。跨机多节点 PD（RTX 6000D 4P2D / 3P1D + NIXL/Mooncake）经代理统计完整客户端窗口（2C 预热 + 3 轮 × 4C 正式），严格区分「均值 SLO」（三轮 Mean TTFT ≤ 10 s 且 Mean TPOT ≤ 50 ms）与「逐请求联合达标率 / goodput」。
- **显存与 KV 预算核算**：在同一镜像与相同 `gpu_memory_utilization` 下记录加载后模型显存、`weights + non-torch`、可用 KV 预算（GiB）和引擎 KV token 容量（token 容量随 `max_model_len` / block 分配配置变化，跨配置比较以 GiB 为准）；涉及加载期权重或 scale 释放的方案，同时注明释放明细与加载期短暂显存峰值。

## 4. 资源绑定

- 按 GPU→NUMA 拓扑选卡，CPU 物理核与宿主机内存绑定到本地 NUMA 节点，SMT 同胞线程归同一组。
- 同组对照固定物理 GPU、CPU 集合与内存节点；如发现单卡频率异常（如 H200 GPU 2 降频至 1500 MHz）或跨 NUMA 基线存在系统偏差（如 1%–1.5%），只做同卡组、同 NUMA 内部配对比较，不做跨组绝对值对比。

## 5. 算子、Trace 与硬件计数器

- 单层算子对照使用真实模型权重（如第 0 层全部本地专家）配合合成激活与路由，显式注明 Graph replay 或 eager、输入形状、采样方式及计时范围（是否含 top-k 排序、激活量化、两次 GEMM、本地归约、跨卡通信）。
- `rocprofv3` 多 pass PMC 汇总须标明有效带宽代理口径（TCC EA 读写字节，以及是否含跨卡 peer 流量）与延迟口径（独立无插桩或慢 rank 中位）；`ncu` 单次调用采样须与 CUDA Graph replay 区分口径，并标明是否保留自然 boost 频率（`--clock-control none`）；服务短 Trace 在纯净窗口采集，并核对单步总耗时与常规压测的一致性。

## 6. 正确性与精度

- **数值与逐位门禁**：相对 L2 = `100 × ||test − ref||₂ / ||ref||₂`，标明参考对象（FP32 原权重或 FP32 同量化权重）。重构权重布局、显存去重或调整调度 grid 后，在固定相同 prefill 的前提下核对各 TP rank 的采样层 hidden 与词表 logits 逐位一致（`max_abs_diff = 0`、`KL = 0`）。
- **固定前缀诊断**：在相同 token 前缀上对比词表 logits 的 KL、top-1 一致率、前两名分差及逐层残差/路由重合率，用于在自由生成分叉前定位误差来源。
- **任务评测与统计口径**：标明评测集版本、题数、采样配置、参评路线与评分模型。对同批题统计回答文本是否一致、四分类标签变化及“对↔错”双向翻转，并辅以基线同配置重跑作为噪声参照；多轮评测给出均值与样本标准差，当组间差值落在 1σ–1.5σ 或 T=0 自重跑翻转噪声内时，不将其表述为确定性优势。
