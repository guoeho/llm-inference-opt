# 复现与实验命令手册（MI325X）

本页汇总加载本仓库 `src/` 启动服务、吞吐压测、质量评测、单卡 Roofline 与 Profiling 的原生命令（不含 Slurm 调度脚本）。

固定镜像环境：MI325X（gfx942），vLLM `0.34.0+rocm100`，AITER `0.1.28.post1`，PyTorch `2.13.0+rocm10.0.0`。

---

## 1. 启动三条路线的 vLLM 服务（统一入口）

[serve-mi325x.sh](serve-mi325x.sh) 通过 [sitecustomize.py](sitecustomize.py) 直接从本仓库 `src/` 注入对应路径，通过单个环境变量 `MOE_MODE` 切换三条路线。

**前提（仅 `packed_int4` 需要一次）**：在容器内将 CK `swiglu_limit=10` 补丁打到 AITER 安装目录：

```bash
SITE_PKGS=$(python3 -c 'import aiter, pathlib; print(pathlib.Path(aiter.__file__).resolve().parents[1])')
patch -d "$SITE_PKGS" -p1 < projects/mxfp4-moe-fp8/patches/aiter-0.1.28-ck-swiglu-clamp.patch
```

**启动任一路径（默认 TP2/EP2、`max-num-seqs=64`、`max-num-batched-tokens=8192`，客户端压测默认 `thinking=off`、`T=0`）**：

```bash
# 1) 强 W4A16 基线（注入 src/mi325x_strong_a16/native_tune_adapter.py）
MOE_MODE=strong_a16 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000

# 2) 精确 MXFP4 -> 寄存器 FP8（注入 src/mi325x_exact_fp8/aiter_fp8_adapter.py）
MOE_MODE=exact_fp8 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000

# 3) Packed INT4 + CK A8W4（注入 src/mi325x_packed_int4/dsv41_packed_int4.py）
MOE_MODE=packed_int4 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000

# 预览完整命令而不启动
DRY_RUN=1 MOE_MODE=exact_fp8 bash projects/mxfp4-moe-fp8/scripts/serve-mi325x.sh /models 8000
```

如需关闭 EP（测 Expert TP2 / TP4），传 `EP_ENABLE=0 TP_SIZE=2` 或 `EP_ENABLE=0 TP_SIZE=4`；如需切换采样温度与长上下文（如 Omni v1.1 / HLE 的 `524288` 上下文、官方 `T=1.0`），传 `TEMP=1 TOP_P=1 MAX_MODEL_LEN=524288`；如需在 `exact_fp8` 上启用 128 组激活量化，传 `MXFP4_FP8_ACT_GROUP=128`。`exact_fp8` 默认启用 `MXFP4_FP8_RELEASE_SCALE=1`（加载期释放原 E8M0 scale，省 7.91 GiB/卡，设 `0` 可保留原双份常驻）。

---

## 2. E2E 吞吐压测（`vllm bench serve`）

服务就绪后，每档并发先跑 1 轮预热（`2×C` 请求），再跑 3 轮正式（`4×C` 请求，固定 seed、8192 输入 / 1024 输出）：

```bash
for C in 16 32 64; do
  # 预热 1 轮
  vllm bench serve \
    --backend openai-chat --endpoint /v1/chat/completions \
    --base-url http://127.0.0.1:8000 \
    --model deepseek-v4.1-flash --tokenizer /models \
    --dataset-name random --random-input-len 8192 --random-output-len 1024 \
    --random-range-ratio 0 --ignore-eos --temperature 0 \
    --max-concurrency "$C" --num-prompts $((C * 2)) --seed 0

  # 正式 3 轮
  for R in 1 2 3; do
    vllm bench serve \
      --backend openai-chat --endpoint /v1/chat/completions \
      --base-url http://127.0.0.1:8000 \
      --model deepseek-v4.1-flash --tokenizer /models \
      --dataset-name random --random-input-len 8192 --random-output-len 1024 \
      --random-range-ratio 0 --ignore-eos --temperature 0 \
      --max-concurrency "$C" --num-prompts $((C * 4)) --seed "$R" \
      --save-result --result-dir "./out/c${C}" --result-filename "round-${R}.json"
  done
done
```

---

## 3. 质量评测命令

### GPQA Diamond（198 题，T=0，5 轮同实例复跑，规则提取选项、零 judge 噪声）

服务以默认 `TEMP=0 TOP_P=1` 启动后，使用 OpenAI 兼容评测客户端（如 `bench` / `lm-eval`）向 `http://127.0.0.1:8000/v1/chat/completions` 连续跑 5 轮，固定 `seed=0`、`max_tokens=8192`、`concurrency=16`，按 A–D 选项规则提取计分并记录每题 5 轮对错。

### AA-Omniscience（生成与判分分离）

```bash
# 阶段 1：生成（以 v1.0 T=0 为例；v1.1 按官方建议改为 --temperature 1 --top-p 1）
bench aa-omniscience \
  --phase generate --concurrency 16 --seed 0 \
  --model deepseek-v4.1-flash \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --tokenizer-path /models \
  --temperature 0 --top-p 1 --max-output-tokens 8192 \
  --result-dir ./out/omniscience

# 阶段 2：独立 judge 判分（固定 grader 提示与 judge 模型，如 gpt-6-luna）
BENCH_JUDGE_ENDPOINT="http://<judge-host>/v1/chat/completions" \
BENCH_JUDGE_MODEL="gpt-6-luna" \
bench aa-omniscience --phase score --result-dir ./out/omniscience
```

---

## 4. 单卡三组算子门禁、Roofline 扫描与 Profiling

```bash
# 单卡三组数值门禁（相对 FP32 原权重）+ 多档 M Graph/Eager 计时
python3 projects/mxfp4-moe-fp8/bench/bench_mi325x_three_arm.py \
  --model /models \
  --output-dir /tmp/mi325x_roofline \
  --experts 384 \
  --arms a16w4 int4_a8w4 mxfp4_fp8 \
  --tokens 16 64 256 1024 4096 8192

# 采集 M=16（HBM 有效带宽）与 M=8192（MFMA 利用率 / VALU 占比）硬件计数器示例
rocprofv3 --pmc SQ_INSTS_VALU SQ_INSTS_MFMA TCC_EA_RDREQ_32B TCC_EA_RDREQ_64B \
  -- python3 projects/mxfp4-moe-fp8/bench/bench_mi325x_three_arm.py \
  --model /models --output-dir /tmp/mi325x_pmc --experts 384 \
  --arms a16w4 int4_a8w4 mxfp4_fp8 --tokens 16 8192 --rounds 1
```

## 5. 本地无 GPU 重画图表与未收录脚本说明

```bash
python3 projects/mxfp4-moe-fp8/results/plot_charts.py
```

*注*：H200 单卡 EP4 计时/`ncu` 采集脚本与集群评测外层编排脚本运行于独立节点环境，未收录于本仓库，对应结果均归档于 `results/`。
