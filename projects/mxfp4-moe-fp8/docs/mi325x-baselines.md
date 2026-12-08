# MI325X 基线调优（`MXFP4-W4A16`）与常驻展开（`FP8-W8A8`）淘汰分析

本文记录两条关键前置研究：① 为什么必须先调优原生 `MXFP4-W4A16` 作为主基线；② 为什么加载期直接展开 FP8 权重（`FP8-W8A8`）不可行，必须维持 4-bit 压缩存储并在寄存器内解码。

---

## 1. `MXFP4-W4A16 (default)` vs `MXFP4-W4A16 (tuned)`

MI325X（gfx942）无原生 FP4 MFMA。vLLM 原生 `aiter_triton_mxfp4_bf16` 路径在计算期将 MXFP4 解码为 BF16 并执行 BF16 MFMA。`MXFP4-W4A16 (default)` 与 `(tuned)` 使用同一套 kernel 实现，仅 Triton tile 配置不同：

- **`MXFP4-W4A16 (default)`**：vLLM / AITER 原生默认 tile 配置。在该默认基线下，`INT4-W4A8` 相对 `MXFP4-W4A16 (default)` 提升 **+71.7% – +88.5%**（TP2/EP2，C16/C32/C64：`377.29 / 464.21 / 551.34 → 647.87 / 875.17 / 1014.08 tok/s`）。
- **`MXFP4-W4A16 (tuned)`**：排查发现原生配置在大 `block_m` 下偏保守。通过 [native_tune_adapter.py](../src/mi325x_strong_a16/native_tune_adapter.py) 在不改算子计算逻辑的前提下，仅对 `BM ≥ 64` 覆写配置：

```text
BN = 128, BK = 128, num_warps = 4, num_stages = 1, kpack = 2
（BM=16 / 32 沿用原生路由配置，不改路由 block_m）
```

在同资源基线（统一 `max-num-batched-tokens=8192`、默认 Graph 与同卡 NUMA 绑定）下，`MXFP4-W4A16 (tuned)` 吞吐升至 **441.53 / 573.67 / 699.20 tok/s**，相对 `(default)` 提升 **+17.0% / +23.6% / +26.8%**。同一条件下 `INT4-W4A8` 绝对吞吐基本不变（`641.01 / 876.80 / 1029.76 tok/s`），相对收益随之收敛到 **+45.18% – +52.84%**。

本仓库所有主对照均以 `MXFP4-W4A16 (tuned)` 为唯一分母；仅 Expert TP1–TP8 扩展对照（见 [mi325x-int4-w4a8.md](mi325x-int4-w4a8.md) §3）配对 `MXFP4-W4A16 (default)` 并单独标注。

---

## 2. `FP8-W8A8` 的淘汰原因（显存 + Roofline 访存分析）

在进入寄存器内解码之前，先验证了一个最直接的思路：**既然全 40 层 MXFP4 权重都能无损转为逐行 scale + FP8 E4M3FNUZ，直接在模型加载期全部展开常驻显存（`FP8-W8A8`），省去运行时解包开销，收益如何？**

四卡 TP4/DP1/EP4（8K 输入 / 1K 输出，每档 1 预热 + 3 正式，1344 请求零失败）实测如下：

| 并发 | `MXFP4-W4A16 (tuned)` (GPU 0–3 / NUMA 0) | `FP8-W8A8` (GPU 4–7 / NUMA 1) | 观察吞吐变化 |
|---:|---:|---:|---:|
| C16 | 489.87 tok/s | 500.15 tok/s | +2.10% |
| C32 | 653.18 tok/s | 658.70 tok/s | +0.84% |
| C64 | 815.36 tok/s | 833.02 tok/s | +2.17% |

两组物理卡组与测量时段不同，1%–2% 的差异同时包含卡组波动。但两项硬性指标直接淘汰了该方案：

1. **显存代价过高**：TP4/EP4 下每卡路由专家权重与 scale 相关存储从 **67.24 GiB 增至 126.70 GiB**（单卡净增 **+59.47 GiB**，4 卡合计净增约 **238 GiB**，两卡部署放不下或严重挤压 KV Cache）。
2. **Roofline 访存受限**：展开后权重体积翻倍（0.5 → 1 Byte/param）。Prefill 阶段（算力受限）首 token 延迟确实下降了 11.7%–12.7%；但在 1,023 步小 M decode 阶段（访存受限），翻倍的 HBM 读取量抵消了省掉解包的收益，TPOT 变化仅为 **−0.99% 至 +0.43%**。

**设计结论**：在 8K/1K 服务负载下，不能用翻倍显存和翻倍 HBM 读取量换省掉解包。有效路径必须**保持 4-bit 压缩存储，在计算期寄存器内解码进 FP8 MFMA**。
