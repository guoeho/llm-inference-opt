# 已知局限与后续方向

三个项目在 MI325X、H200 与 RTX 6000D 上的既定实验均已归档。以下列出当前实测范围之外的已知局限与后续探索方向：

<a id="moe-quality"></a>
<a id="moe-performance"></a>
<a id="rtx6000d"></a>

## 1. MXFP4 MoE（MI325X + H200）

- **EP-off TP2/TP4/TP8 未测 `MXFP4-W4A16 (tuned)`**：Expert TP2/TP4/TP8（EP-off）扩展实测均配对 `MXFP4-W4A16 (default)`，未对 EP-off 拓扑另扫调优基线；参照 EP2 上 `BM≥64` 调优使基线提升 17%–27% 的幅度，不能将 TP4/TP8 相对 `(default)` 的 +12%–+21% 外推为相对 `(tuned)` 的收益。
- **H200 跨平台实测范围**：H200 C32 / C64 阶段 CUTLASS（GPU 0–3，GPU 2 降频至 1500 MHz）与 Humming（GPU 4–7）各自与本组 Marlin 配对，未做同卡直接对比；H200 未跑端到端质量评测（仅完成第 0 层相对 FP32 数值门禁）。
- **MI325X `MXFP4-W4A8` kernel 深度优化空间（对照 Humming 与 AITER CK）**：当前 Triton 实现虽已融合 `swiglu_limit=10` 且在全形状稳定领先 `MXFP4-W4A16 (tuned)`，但与手写 C++ 模板的 `INT4-W4A8 (CK)` 及 Hopper 上成熟的 `MXFP4-W4A8 (Humming)` 相比，仍有三块明确的优化空间：
  1. **突破 Triton `num_stages=1` 的软件流水限制**：当前 Triton 开启 `num_stages=2` 时，编译器会把解包后的 FP8 权重放进 LDS（VGPR 108/98 → 162/168、LDS 16 → 36 KiB、完整 MoE 慢 54%），只能停在 `num_stages=1` 无法隐藏访存延迟。后续可参照 Humming（4-bit 权重在共享内存做多级预取，仅在进 MMA 前于寄存器解包为 FP8）与 AITER CK 的手写 C++ 模板，把双缓冲严格限制在 **4-bit 压缩权重 + K32 `base`** 上，在寄存器内再做 SWAR 解码，避免撑爆 LDS 与 VGPR。
  2. **优化 `MXFP4-W4A8 (CK)` 小 M 调度或按 `M` 阈值分段切换**：已实现的 `MXFP4-W4A8 (CK)` 成对解码后端在大 M（`M = 1024`）已追平 Triton（2613.6 vs 2616.5 μs），但小 M（`M = 16/32/64`）仍慢 2.0%–4.3%。后续可针对小 M 优化 CK 的 tile 与访存流水（类似 Humming 按小/大 M 切换不同执行策略），或先评估按 `M` 阈值在小 M 走 Triton、大 M 切 CK。
  3. **交错指令调度与 W13 epilogue 融合激活量化**：大 M 下 `MXFP4-W4A8` 比 `INT4-W4A8 (CK)` 慢约 10%，对应 `VALU/MFMA` 高出 21%（4.58 vs 3.78）；可在 C++/汇编层将 `v_perm_b32` / `v_add_u32` 解码与 MFMA 发射更紧密地穿插以掩盖解码延迟，并在 W13 epilogue（已融合 `swiglu_limit=10`）中进一步融合 W2 所需的动态 FP8 激活量化，省去 W13 到 W2 之间的 BF16 中间写回（对标 Humming 的 SwiGLU + 量化融合）。

<a id="mono"></a>

## 2. Mono Decode M96（MI325X）

- **单机 1P1D 的负载**受单个 prefill 实例的吞吐限制。两端各用 TP4，8K/512 下 SDL304 Dedup 最大只到 M48。320 Ki/8 Ki、并发 96 时，超过 80 行的步数占 16.2%，没有一步在 padding 前达到 96 行。未测多机多 prefill 实例，也未用 `DecodeBenchConnector` 测原版 Stock M42 的长上下文吞吐。
- **继续增加行数**时，按 6 行一个 tile 切分，304 个 workgroup 分两轮也做不完全部 shared 任务。除了改 tile 大小或调度轮数，还要重新检查 K1 的任务排布和 LDS 布局。按[当前布局推算](projects/mono-decode-m96/docs/mechanism-m96-kernel.md#5-编译结果与第-97-行)，M97 时两个阶段都会超过每个 CU 的 65,536 B 上限。
- **单层调优**中，M96 的 routed down 最大耗时比 9,728 个 workgroup 样本的中位数高 40.5%。两种静态重分配都让 FFN 变慢，可继续测试动态分配。重排权重位并推迟 down 的组合尚无端到端对照，消融表也未收录该组合在 M42 的逐位检查记录。
- **GPQA Diamond** 缺少相同配置下重复评测原版的记录，无法判断[多答对的 4 题](projects/mono-decode-m96/docs/evaluation-and-profiling.md#23-gpqa-diamond-的逐题变化)是否超出基线波动。
- **下一代架构迁移（gfx950 / MI355X）**：gfx950 具备更大 LDS（160 KiB）与原生 FP4 / scaled MFMA，本项目的 64 KiB LDS 精算与软件 FP4→FP8 解码路径属于 gfx942 架构特化设计，迁移到新架构需重新评估调度与访存瓶颈。

## 3. RTX 6000D 跨机 PD 分离（32 卡集群，已结项归档）

32 卡集群实验已全部归档（硬件环境不再可用），以下为已测范围与已知限制：

- **未与同版本聚合式服务配对**：24 卡 4P2D（16K/1K）与 16 卡 3P1D（24K/2K）仅比较了已测 PD 拓扑与参数配置，未在 vLLM 0.30.0 同负载下配对测量 24 卡/16 卡聚合式部署。
- **逐请求尾延迟与 P 侧准入控制**：最终工作点（C160 / C112）满足三轮均值 SLO，但固定并发下的突发首批请求使 P95 TTFT 高于 10 s（联合达标率 81.1% / 79.0%）；线上严卡逐请求 P95 TTFT 需引入 P 侧准入与限流。
- **单侧变量隔离与网络调优**：PP2 vs DP2 对照中 PP2 使用 Mooncake、DP2 使用 NIXL，且压测客户端为 v0.29；此外 4P2D/3P1D 的前四卡槽未按 NUMA 拆分 `mlx5_0–3` 网卡，3P→1D 汇聚 −24.3% 衰减的底层交换机/PCIe 根因未定位。
