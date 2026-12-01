# 复现指南：数据制备、补丁挂载与跨机 PD 启动

本页整理 24 卡 4P2D（16K/1K）与 16 卡 3P1D（24K/2K）最优配置的完整复现前提与脱敏命令，不包含实验编排与自动监控脚本。

---

## 1. 固定环境与前提

- **服务与客户端镜像**：`vllm/vllm-openai:v0.30.0`（image ID `sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90`）。
- **权重与 tokenizer**：[nvidia/DeepSeek-V4-Flash-0731-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4-Flash-0731-NVFP4)。
- **必备加载补丁**：原版 v0.30.0 镜像需挂载 [patches/v030-dspark-mxfp4](../patches/v030-dspark-mxfp4/README.md)（保持 target NVFP4 不变，将 DSpark 草稿 MoE 正确分派到 MXFP4 并核验全部 3 个草稿模块）。将 `sitecustomize.py`、`dspark_native_mxfp4.py`、`manifest.json` 放入各服务独立缓存目录的 `dsv4-v030-mxfp4/` 子目录，通过 `PYTHONPATH` 加载。

---

## 2. 精确长度 GovReport 数据制备

从 [ccdv/govreport-summarization](https://huggingface.co/datasets/ccdv/govreport-summarization/tree/4e21184e01ae8017e2c036e180fe5e541fef60a0/document)（revision `4e21184e01ae8017e2c036e180fe5e541fef60a0`，CC BY 4.0）下载 `document/train-00000-of-00002.parquet` 与 `train-00001-of-00002.parquet` 至 `SOURCE_DIR`，用 [tools/prepare_govreport.py](../tools/prepare_govreport.py) 结合模型 tokenizer（无需加载权重）生成精确输入长度的 JSONL（本地生成、不入库）：

```bash
PROJECT_DIR="/path/to/projects/rtx6000d-pd-serving"
SOURCE_DIR="/path/to/govreport/document"
MODEL_DIR="/path/to/DeepSeek-V4-Flash-0731-NVFP4"
OUT_DIR="/path/to/local-datasets"

for spec in "8192 1024" "16384 1024" "24576 512"; do
  read -r isl count <<< "$spec"
  python3 "$PROJECT_DIR/tools/prepare_govreport.py" \
    --source-dir "$SOURCE_DIR" --model-dir "$MODEL_DIR" \
    --output-dir "$OUT_DIR" --isl "$isl" --count "$count" --seed 0
done
```

---

## 3. 节点拓扑映射

24 卡 4P2D 使用 Node 1/2 各运行 2×四卡 P、Node 3 运行 2×四卡 D；16 卡 3P1D 使用 Node 1 运行 2×P、Node 2 运行 1×P、Node 3 运行 1×D；Node 0 运行代理（CPU 16–19 / NUMA 1）与客户端（CPU 20–23 / NUMA 1）。

| 实例槽位 | GPU | CPU / NUMA | HTTP / NIXL 基数 / DP RPC 端口 |
|---|---|---|---|
| 后四卡槽（P0 / P1 / D0） | `4,5,6,7` | `32-47` / NUMA 2 | `31449` / `29300` / `29600` |
| 前四卡槽（P2 / P3 / D1） | `0,1,2,3` | `0-15` / NUMA 0 | `31450` / `29320` / `29620` |

> 说明：实测中前后四卡槽均保留 `UCX_NET_DEVICES=mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1`（未按 NUMA 分割 NIC）；迁移到其他集群时需按本机 `ibdev2netdev` 与 PCIe 拓扑重新核对网卡与 GID。

---

## 4. P / D 服务启动命令（最优配置）

按槽位替换 `ROLE`（`P` / `D`）、`HOST_IP`、`GPUS`、`CPUS`、`NUMA` 与端口：

```bash
ROLE=P; NAME=pd24-p0; HOST_IP="<NODE1_IP>"
GPUS=4,5,6,7; CPUS=32-47; NUMA=2
HTTP_PORT=31449; NIXL_PORT=29300; RPC_PORT=29600
PROJECT_DIR="/path/to/projects/rtx6000d-pd-serving"
MODEL_DIR="/path/to/DeepSeek-V4-Flash-0731-NVFP4"
CACHE_DIR="$HOME/.cache/dsv4-pd/$NAME"
PATCH_DIR="$PROJECT_DIR/patches/v030-dspark-mxfp4"
IMAGE_ID="sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90"

P_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[5,6,10,12,20,24,40,48,60,72,80,96,120,144,160,192],"max_cudagraph_capture_size":192}'
D_GRAPH='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[5,6,10,12,20,24,40,48,60,72,80,96,120,144,160,192,200,240,280,288,320,336,384],"max_cudagraph_capture_size":384}'
if [[ "$ROLE" == P ]]; then
  SEQS=32; BUDGET=8200; KV_ROLE=kv_producer; GRAPH="$P_GRAPH"
  ROLE_ENV=(-e NCCL_P2P_LEVEL=PHB -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,P2P,SHM,NET)
else
  SEQS=64; BUDGET=16384; KV_ROLE=kv_consumer; GRAPH="$D_GRAPH"
  ROLE_ENV=(-e NCCL_DEBUG=WARN)
fi

docker run -d --pull never --name "$NAME" \
  --network host --ipc host --gpus "\"device=$GPUS\"" \
  --cpuset-cpus "$CPUS" --cpuset-mems "$NUMA" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  --cap-add SYS_NICE --device /dev/infiniband \
  -v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR:/root/.cache:rw" \
  -v "$PATCH_DIR:/loader-fix:ro" -e PYTHONPATH=/loader-fix \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR=/root/.cache/triton -e TILELANG_CACHE_DIR=/root/.cache/tilelang \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_NIXL_SIDE_CHANNEL_HOST="$HOST_IP" -e VLLM_NIXL_SIDE_CHANNEL_PORT="$NIXL_PORT" \
  -e UCX_NET_DEVICES=mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1 \
  -e UCX_TLS=rc,cuda_copy,cuda_ipc,sm,self -e UCX_IB_GID_INDEX=3 \
  "${ROLE_ENV[@]}" --entrypoint vllm "$IMAGE_ID" serve /model \
  --served-model-name deepseek-v4-flash --host 0.0.0.0 --port "$HTTP_PORT" \
  --trust-remote-code --enable-auto-tool-choice \
  --no-enable-prefix-caching --enable-expert-parallel --enable-chunked-prefill \
  --jit-monitor-verbose --async-scheduling \
  --tensor-parallel-size 2 --pipeline-parallel-size 1 \
  --data-parallel-size 2 --data-parallel-size-local 2 \
  --data-parallel-rpc-port "$RPC_PORT" --distributed-executor-backend mp \
  --max-model-len 32768 --max-num-seqs "$SEQS" \
  --max-num-batched-tokens "$BUDGET" --gpu-memory-utilization 0.9 \
  --kv-cache-dtype fp8_e4m3 --block-size 256 \
  --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV4","indexer_kv_dtype":"auto"}' \
  --moe-backend auto --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --kernel-config '{"enable_flashinfer_autotune":false}' \
  --compilation-config "$GRAPH" --seed 0 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy","rejection_sample_method":"standard","enable_adaptive_verification":false}' \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$KV_ROLE\",\"kv_buffer_device\":\"cuda\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"backends\":[\"UCX\"],\"enforce_handshake_compat\":true}}"
```

---

## 5. NIXL PD 代理与压测命令（Node 0）

代理 [tools/pd_proxy.py](../tools/pd_proxy.py) 按 least-inflight 分别预留 P/D，向 P 发 `max_tokens=1` 获取远端 KV 元数据再转发 D，不隐式重试也不回退本地整段重算：

```bash
PROJECT_DIR="/path/to/projects/rtx6000d-pd-serving"
IMAGE_ID="sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90"

# 启动代理（4P2D 示例；3P1D 按实际实例列表删减 1 个 P 和 1 个 D）
docker run -d --pull never --name pd-proxy --network host \
  --cpuset-cpus 16-19 --cpuset-mems 1 \
  -v "$PROJECT_DIR/tools/pd_proxy.py:/pd_proxy.py:ro" \
  --entrypoint python3 "$IMAGE_ID" /pd_proxy.py \
  --host 127.0.0.1 --port 31580 --timeout 1200 \
  --prefill "http://<NODE1_IP>:31449" "http://<NODE1_IP>:31450" \
            "http://<NODE2_IP>:31449" "http://<NODE2_IP>:31450" \
  --decode  "http://<NODE3_IP>:31449" "http://<NODE3_IP>:31450"
```

使用 [tools/jsonl_dataset.py](../tools/jsonl_dataset.py) 逐条核对精确 token 长度（24 卡 16K/1K 取 `ISL=16384 OSL=1024 C=160`；16 卡 24K/2K 取 `ISL=24576 OSL=2048 C=112`；预热设 `N=$((2*C))`，三轮正式设 `N=$((4*C))`）：

```bash
ISL=16384; OSL=1024; C=160; N=$((4*C))
DATASET="$OUT_DIR/govreport-isl${ISL}-exact-n1024.jsonl"
RESULT_DIR="/path/to/result-dir"
mkdir -p "$RESULT_DIR"

docker run --rm --pull never --network host \
  --cpuset-cpus 20-23 --cpuset-mems 1 \
  -v "$MODEL_DIR:/model:ro" -v "$DATASET:/dataset.jsonl:ro" \
  -v "$PROJECT_DIR/tools/jsonl_dataset.py:/jsonl_dataset.py:ro" \
  -v "$RESULT_DIR:/results:rw" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --entrypoint python3 "$IMAGE_ID" -c "
import runpy
from pathlib import Path
import vllm.benchmarks.serve as serve
runpy.run_path('/jsonl_dataset.py')['install'](serve, {
    'max_input_tokens': ${ISL}, 'output_tokens': ${OSL}
}, Path('/results'), 0, 1)
from vllm.benchmarks.serve import add_cli_args, main
from vllm.utils.argparse_utils import FlexibleArgumentParser
p = FlexibleArgumentParser(); add_cli_args(p); main(p.parse_args())" \
  --backend vllm --base-url http://127.0.0.1:31580 \
  --endpoint /v1/completions --model /model --tokenizer /model \
  --served-model-name deepseek-v4-flash \
  --dataset-name custom --dataset-path /dataset.jsonl \
  --custom-output-len "$OSL" --skip-chat-template \
  --disable-shuffle --no-oversample --ignore-eos --trust-remote-code \
  --num-prompts "$N" --max-concurrency "$C" --request-rate inf \
  --num-warmups 0 --seed 0 --temperature 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --goodput ttft:10000 tpot:50 --save-result --save-detailed \
  --result-dir /results --result-filename raw.json
```
