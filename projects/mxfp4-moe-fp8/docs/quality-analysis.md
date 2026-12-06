# 模型质量与输出一致性专题分析

本文汇总 MI325X 上三条路径（`MXFP4-W4A16`、`MXFP4-W4A8`、`INT4-W4A8`）的完整质量评测数据：固定前缀 Teacher-Forcing Logits 与 40 层逐层追踪、无 judge 噪声多轮 GPQA Diamond（含 `thinking=on`）、AA-Omniscience v1.1 与 v1.0、长上下文 AA-LCR v1.1 与 HLE 文本题三路径全量结果，以及单层向量误差与任务分数脱钩的机制解释。

### 误差口径速查（相对原始 MXFP4 参考）

| 层级 | `MXFP4-W4A8`（逐 token） | `INT4-W4A8`（逐通道） | 说明 |
|---|---:|---:|---|
| 权重本身重构（第 0 层相对 L2） | **0.00%** | W13 12.91% / W2 8.93%–11.62% | 离线权重格式转换引入的静态误差 |
| 单层 MoE 输出（第 0 层相对 L2） | ~4.2% | MI325X ~19.4% / H200 20.34% | 含激活 FP8 量化与权重误差（INT4 对自身权重 FP32 参考为 4.52%） |
| 整模型残差与词表 Logits（16 题） | L0 1.31% / L39 8.44% · KL 0.0044 | L0 3.09% / L39 17.64% · KL 0.0257 | 并入 mHC（多分支残差连接）主干后的端到端偏差 |

---

## 1. 固定前缀 Teacher-Forcing Logits 与 40 层逐层误差（激活量化消融）

同一对 MI325X（TP2/DP1/EP2）上选取 16 条 GPQA Diamond 真实长前缀（含 `doc 57`、`doc 59` 及 11 条稳定答对对照），冻结为完全一致的 `1×352` 输入形状，以 `MXFP4-W4A16` 第一次运行的完整词表 next-token logits、40 层末 token settled mHC residual 与 MoE 实际 top-6 专家 ID 为参考（原始数据：[summary](../results/mi325x_teacher_forcing_summary.csv)、[questions](../results/mi325x_teacher_forcing_questions.csv)、[layers](../results/mi325x_teacher_forcing_layers.csv)）：

| 配置 | 平均 KL | 最大 KL | 平均余弦 | Top-1 一致 | 平均 Margin | L0 / L39 Residual 相对 L2 | 40 层平均 Top-6 重合率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`MXFP4-W4A16` 第二次（自比底噪）** | **0.000000** | 0.000000 | **1.0000** | **16/16** | 8.098 | 0.00% / 0.00% | **100.00%** |
| **`MXFP4-W4A8`（逐 token）** | 0.004411 | 0.019645 | 0.9961 | 15/16 | 8.113 | 1.31% / 8.44% | 95.57% |
| **`MXFP4-W4A8`（group128）** | **0.003509** | **0.017761** | **0.9962** | **16/16** | 8.070 | **1.26%** / 8.59% | 95.39% |
| **`INT4-W4A8`** | 0.025719 | 0.163313 | 0.9843 | 15/16 | 7.805 | 3.09% / 17.64% | 91.22% |

![MI325X 40-Layer Residual L2, Top-6 Route Overlap, and Final Logits KL](../results/fig4_mi325x_teacher_forcing.svg)

四项实测结论：
1. **固定 batch 下基线零抖动**：`MXFP4-W4A16` 两次执行的 40 层 hidden state、top-6 路由与词表 logits 逐值一致（KL = 0），证实多轮 GPQA 服务测试中约 12% 的同实例翻转来自并发 dynamic batching 的归约顺序变化，而非单次前向非确定性。
2. **权重误差主导单步词表 KL**：`INT4-W4A8` 的平均 KL（`0.025719`）是 `MXFP4-W4A8` 逐 token（`0.004411`）的 **5.83×**（最大 KL 为 8.31×），第 39 层 residual 相对 L2 为 **17.64% vs 8.44%**（2.09×），全 40 层平均路由重合率降至 **91.22%**（在 `doc 59` 上 33/40 层偏离，平均重合率仅 63.3%）。
3. **残差流稀释作用得到实测验证**：第 0 层真实激活上，单层 MoE 自身输出误差（`MXFP4-W4A8` ~4.2%、`INT4-W4A8` ~19.4%）并入残差主干后，L0 residual 相对 L2 分别被稀释至 **1.31%（3.2× 稀释）** 与 **3.09%（6.3× 稀释）**。
4. **激活组量化压低单步 logits 误差**：将 `MXFP4-W4A8` 切换为 `MXFP4_FP8_ACT_GROUP=128`（沿用随组大小变化的 BK 选择）后，平均 KL 再降 **20.4%**（`0.004411 → 0.003509`），并消除逐 token FP8 在参考 margin = `0.0` 样本（`doc 14`，第 38 层首次路由偏移）上的 top-1 翻转，恢复 **16/16**。`INT4-W4A8` 则在参考 margin = `0.5` 的 `doc 20` 发生翻转（第 4 层首次路由偏移）；`doc 57` 与 `doc 59` 上三路径均维持 top-1（`doc 57` 三路径首次路由变化均在第 1 层，层号从 0 计）。该固定前缀测试用于度量当前部署配置的逐层与单步 logits 误差，不直接拆分多步自回归全量 GPQA 分差的独立占比。

---

## 2. 无 Judge 噪声多轮对照：GPQA Diamond（198 题，T=0，5 轮同实例）

三条路径在各自同一已加载服务实例上连续 5 轮回答相同 198 题（TP2/EP2、C16、T=0、seed 0、thinking off、规则提取 A–D 选项、无 LLM judge；原始表：[mi325x_gpqa_five_rounds.csv](../results/mi325x_gpqa_five_rounds.csv)）：

| 路径 | 第 1–5 轮答对题数（/198） | 五轮平均准确率（± std） | 组内中位翻转（范围） | 相对 `MXFP4-W4A16` 中位翻转 |
|---|---|---:|---:|---:|
| **`MXFP4-W4A16`** | 155、153、157、157、156 | **78.59% ± 0.85%** | 23.5 题（21–32） | — |
| **`MXFP4-W4A8`（逐 token）** | 156、151、146、152、147 | 75.96% ± 2.04% | 26.0 题（19–31） | **23 题**（19–32，始终错 0 题） |
| **`MXFP4-W4A8`（group128）** | 五轮均值（同口径复跑） | **77.68% ± 2.12%** | — | **23 题**（相对逐 token 为 24 题） |
| **`INT4-W4A8`** | 149、157、155、148、151 | 76.77% ± 1.96% | 24.5 题（14–28） | 26 题（18–35） |

- 关闭随机采样（T=0）后，同一实例自身复跑仍有 ~12% 题目翻转，单轮评测不足以裁决 1–2 pp 差异。
- **激活粒度消融（per-token vs group128）**：切换 `MXFP4_FP8_ACT_GROUP=128` 后，`MXFP4-W4A8` 五轮 GPQA 均值从 75.96% 升至 77.68% ± 2.12%（+1.72 pp，约 1.3σ；[汇总](../results/mi325x_group128_gpqa_summary.csv)），方向与固定前缀 KL 下降一致，但单凭 5 轮差值本身不足以定论。同时同卡 E2E 吞吐（C16/C32/C64）下降 **22.08% / 24.23% / 23.48%**（低于 `MXFP4-W4A16`，详见 [mi325x-mxfp4-w4a8.md](mi325x-mxfp4-w4a8.md#4-六档单层-roofline显存优化与调优分析)），因此默认主线保持 `ACT_GROUP=0`。
- 逐题一致性仍偏向 `MXFP4-W4A8`：相对 `MXFP4-W4A16` 的跨路径中位翻转更低（23 vs 26 题），在重点追踪题 `doc 57` 上保持 4/5（`MXFP4-W4A16` 5/5、`INT4-W4A8` 1/5）。

![MI325X Precision-Throughput Pareto and GPQA Thinking-On](../results/fig5_mi325x_group128_and_thinking.svg)

### 2.1 长链思考模式：GPQA Diamond `thinking=on`（198 题 × 3 轮，T=1.0，32K 上限）

验证长思维链自回归下低比特路径是否发生发散或死循环（TP2/DP1/EP2，C32，官方 T=1.0、top_p=1.0、三轮对齐基础 seed `0 / 1000 / 2000`、`max_tokens=32768`、`MAX_MODEL_LEN=131072`，共 1,782 条响应，规则提取选项；[summary](../results/mi325x_gpqa_thinking_summary.csv)、[rounds](../results/mi325x_gpqa_thinking_rounds.csv)、[pairwise](../results/mi325x_gpqa_thinking_pairwise.csv)）：

| 路径 | 第 1–3 轮答对数（/198） | 三轮均值（± std） | 32K 截断合计（/594） | 三轮平均 completion tokens | 精确周期重复 |
|---|---|---:|---:|---:|---:|
| **`MXFP4-W4A16`** | 175、178、176 | **89.06% ± 0.77%** | 33（12 / 10 / 11） | 6,175 | **0** |
| **`MXFP4-W4A8`** | 179、176、172 | 88.72% ± 1.77% | **26**（9 / 7 / 10） | **6,136** | **0** |
| **`INT4-W4A8`** | 173、179、177 | **89.06% ± 1.54%** | 32（13 / 8 / 11） | 6,157 | **0** |

三条路径均 594/594 正常产出 reasoning，1,782 条响应精确 token 周期重复检测全为 0；三轮均值均落在 **88.72%–89.06%**（极差 0.34 pp，处于 T=1.0 轮间波动内），无截断异常或循环输出。三轮 594 题配对翻转中，`MXFP4-W4A16` vs `MXFP4-W4A8` 翻转 36 题（19/17）、`MXFP4-W4A16` vs `INT4-W4A8` 翻转 28 题（14/14）、`MXFP4-W4A8` vs `INT4-W4A8` 翻转 30 题（14/16）。

---

## 3. 开放知识评测：AA-Omniscience v1.1 与 v1.0

### 3.1 AA-Omniscience Public v1.1（300 题，T=1.0）

冻结 revision `1f9cbcec472000b28f9782205f1ef9498b45bd21`，三路径各 300/300 题完整生成与评分（TP2/DP1/EP2，官方采样 T=1.0、top_p=1.0、thinking off、C16、seed 0 派生逐题 seed、输出预算 262,144、judge `gpt-6-luna` medium；原始数据：[summary](../results/mi325x_omniscience_v11_summary.csv)、[confusion](../results/mi325x_omniscience_v11_confusion.csv)、[questions](../results/mi325x_omniscience_v11_questions.csv)）：

| 路径 | 正确 | 错误 | 部分回答 | 未作答 | Accuracy | Hallucination Rate | Omniscience Index | 相对 `MXFP4-W4A16` 翻转（四分类 / 极端对↔错） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MXFP4-W4A16`** | 60 | 60 | 8 | 172 | 20.00% | 25.00% | 0.00 | — |
| **`MXFP4-W4A8`** | 61 | 53 | 17 | 169 | 20.33% | **22.18%** | **2.67** | **33/300** · **3 题**（2 退 / 1 进） |
| **`INT4-W4A8`** | 66 | 64 | 7 | 163 | **22.00%** | 27.35% | 0.67 | 47/300 · 10 题（4 退 / 6 进） |

*口径*：Accuracy = 正确 / 300，Hallucination Rate = 错误 / (300 − 正确)，Index = `100 × (正确 − 错误) / 300`。本轮单次评测中，`INT4-W4A8` 正确数最高（22.00%），`MXFP4-W4A8` 幻觉率最低（22.18%）且 Index 最高（2.67）；逐题行为上，`MXFP4-W4A8` 相对 `MXFP4-W4A16` 的极端对↔错翻转仅 3 题，明显少于 `INT4-W4A8` 的 10 题。

### 3.2 AA-Omniscience Public v1.0（600 题，T=0）

公开题集 revision `e4883edb`（600 题，T=0、top_p=1、seed=0、C16、thinking off、`gpt-6-luna` medium，并附一组 `MXFP4-W4A16` 同配置重跑作逐字匹配参考；[mi325x_omni600_stability.csv](../results/mi325x_omni600_stability.csv)）。因题集与温度均不同于 v1.1，两组各自独立比较：

| 配对比较（均相对 `MXFP4-W4A16`） | 单层 MoE 相对 L2 | 逐字完全一致 (/600) | 四分类标签翻转 (/600) | 极端翻转（对↔错） | 净 Index 差 |
|---|---:|---:|---:|---:|---:|
| **`MXFP4-W4A16` 同配置两次重跑** | — | **311 (51.8%)** | **33 (5.5%)** | **5 题**（5 退 / 0 进） | −2.67 |
| **`MXFP4-W4A8`** | ~4.2% | **157 (26.2%)** | **54 (9.0%)** | **9 题**（5 退 / 4 进） | −1.00 |
| **`INT4-W4A8`** | ~19.4% | **106 (17.7%)** | **85 (14.2%)** | **28 题**（15 退 / 13 进） | −1.00 |

两条候选在 v1.0 上总分均为 **10.83**（基线 11.83，直接配对差 `0.00`，95% CI `[−4.17, +4.17]`），其中极端翻转分布为 `INT4-W4A8` 独有 25 题、`MXFP4-W4A8` 独有 6 题、两者共有 3 题。v1.0 与 v1.1 在不同题集和温度下呈现一致的逐题一致性排序：**`MXFP4-W4A8` 更贴近 `MXFP4-W4A16`**。

---

## 4. 长上下文与难题三路径全量对照：AA-LCR v1.1 & HLE 文本题（T=1.0）

两项均采用官方 T=1.0、top_p=1.0、thinking off 与 `gpt-6-luna` 评分（AA-LCR 保留原生设置，HLE 使用 medium）：
- **AA-LCR v1.1**：revision `9a77ef56b717057ade24ceab4d273712a0b4f19e`，100 题完整文档不裁剪，三路径统一 C16、输出预算 65,536、seed 0 派生（[summary](../results/mi325x_aa_lcr_v11_summary.csv)、[flips](../results/mi325x_aa_lcr_v11_flips.csv)、[questions](../results/mi325x_aa_lcr_v11_questions.csv)）。
- **HLE 文本题**：revision `5a81a4c7271a2a2a312b9a690f0c2fde837e4c29`，2,158 题原生提示与 evaluator，输出预算 262,144、未固定 seed；`MXFP4-W4A8` 配置并发上限为 **C64**，另两条路径为 **C16**（[summary](../results/mi325x_hle_text_summary.csv)、[flips](../results/mi325x_hle_text_flips.csv)、[questions](../results/mi325x_hle_text_questions.csv)）。

| 评测集 | 题数 | `MXFP4-W4A16` | `MXFP4-W4A8` | `INT4-W4A8` |
|---|---:|---:|---:|---:|
| **AA-LCR v1.1**（全 C16，单轮 T=1.0） | 100 | 53/100（53.00%） | 59/100（59.00%） | 61/100（61.00%） |
| **HLE 文本题**（`MXFP4-W4A8` 为 C64，余为 C16） | 2,158 | 259/2,158（12.00%） | 257/2,158（11.91%） | 261/2,158（12.09%） |

配对翻转统计（以 `MXFP4-W4A8` 为候选）：

| 比较对象 | 错→对 | 对→错 | 总翻转 | 准确率差 |
|---|---:|---:|---:|---:|
| AA-LCR · 相对 `MXFP4-W4A16` | 11 | 5 | 16 | +6.00 pp |
| AA-LCR · 相对 `INT4-W4A8` | 11 | 13 | 24 | −2.00 pp |
| HLE · 相对 `MXFP4-W4A16` | 142 | 144 | 286 | −0.09 pp |
| HLE · 相对 `INT4-W4A8` | 146 | 150 | 296 | −0.19 pp |

在长文档（AA-LCR）与 2,158 题难题集（HLE）上，三条路径未出现崩塌式退化：AA-LCR 中 `MXFP4-W4A8` 相对基线翻转 16 题（少于 `INT4-W4A8` 的 26 题），HLE 三路径总分极差仅 0.19 pp、正负翻转大致对称（142 进 / 144 退）。

---

## 5. 为什么 ~19% 单层输出 L2 未造成任务总分明显下降？

结合第 1 节 40 层实测数据，单层 MoE 近 19.4% 的向量误差未造成下游评测崩塌由三层机制共同决定：

1. **残差主干与非线性截断的直接稀释**：实测第 0 层真实激活并入 `x + y_shared + Σ p_i y_i` 后，单层 MoE 误差立即被稀释 **3.2×–6.3×**（`MXFP4-W4A8` 4.2%→1.31%，`INT4-W4A8` 19.4%→3.09%），且 `swiglu_limit=10` 抑制了激活异常值放大。
2. **权重 Frobenius 误差与真实激活主方向不等价**：对线性投影 $`y = Wx`$，输出均方误差为 $`\mathbb{E}[\|\Delta y\|_2^2] = \operatorname{tr}(\Delta W \Sigma_x \Delta W^\top)`$。离线 MSE 裁剪搜索抑制了大权重误差，使 40 层末 `INT4-W4A8` 词表余弦仍保持 **0.9843**（`MXFP4-W4A8` **0.9961**）。
3. **离散 argmax 冗余与正负翻转抵消**：在平均 top-1/top-2 margin 达 **8.10** 的 logits 分布上，多数样本未跨过 argmax 切换点（16 题中 `INT4-W4A8` 与逐 token `MXFP4-W4A8` 均为 15/16 一致）；少数跨界样本在开放题集上正负抵消（HLE 142 进 / 144 退、Omni v1.1 `INT4-W4A8` 6 进 / 4 退），仅在无 judge 的 5 轮 GPQA 均值中稳定显露出相对 `MXFP4-W4A16` 约 1.8–2.6 pp 的真实差距。
