# LLM Inference Optimizations

LLM 推理性能优化实践记录。每个项目独立包含源码或补丁、原始数据、图表与硬件级剖析报告。

## 项目列表

- **[MXFP4 MoE 走 FP8 MFMA](projects/mxfp4-moe-fp8/README.md)** · `MI325X / H200` · 量化与算子<br>
  在非 FP4 硬件上让 MXFP4 MoE 用上 FP8 矩阵指令：MI325X 相对 `MXFP4-W4A16 (tuned)`，`MXFP4-W4A8`（零重量化）**+19.7%–+23.2%**、`INT4-W4A8`（CK）**+45.2%–+52.8%**；H200 上 `MXFP4-W4A8`（Humming）**+15.2%**。

- **[Persistent Decode Megakernel（mono）：M42 → M96 与显存去重](projects/mono-decode-m96/README.md)** · `MI325X` · Persistent Megakernel / PD 分离<br>
  在 64 KiB LDS 内将 Persistent Decode Megakernel（`mono`）的 step batch 上限从 M≤42 扩至 M≤96（纯 Decode C48/C96 **+34.2% / +18.1%**），并在 PD 分离式 Decode-only 节点释放 93.23 GiB/卡冗余原权重（可用 KV Cache 较默认非融合 TP4 多 **+18.6%**）。

- **[RTX 6000D 跨机 PD 分离](projects/rtx6000d-pd-serving/README.md)** · `32×RTX 6000D` · 集群互联 / 分布式部署<br>
  32 卡无 NVLink + 8×400G RoCE 互联实测，以及 24 卡 4P2D（**4,482 tok/s**，P8200+PHB 使同并发 TTFT **−23.7%**）与 16 卡 3P1D（**3,409 tok/s**）跨机 PD 调优。

## 公共约定与目录结构

- 公共测量口径：[docs/methodology.md](docs/methodology.md)
- 已知局限与后续方向：[ROADMAP.md](ROADMAP.md)
- 开源协议：[LICENSE](LICENSE)（Apache-2.0）

```text
docs/        公共测量口径（methodology.md）与项目报告模板（report-template.md）
projects/    各独立项目（主报告、专题文档、核心源码/补丁、复算脚本、原始数据与 SVG 图表）
ROADMAP.md   各项目实测范围与后续方向
AGENTS.md    技术报告组织与写作规范
```
