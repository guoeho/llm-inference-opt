#!/usr/bin/env bash
# Unified MI325X vLLM launcher for all three MoE arms (no Slurm wrapper).
#
# Usage:
#   MOE_MODE=strong_a16  bash scripts/serve-mi325x.sh /path/to/DeepSeek-V4.1-Flash-1017 8000
#   MOE_MODE=exact_fp8   bash scripts/serve-mi325x.sh /path/to/DeepSeek-V4.1-Flash-1017 8000
#   MOE_MODE=packed_int4 bash scripts/serve-mi325x.sh /path/to/DeepSeek-V4.1-Flash-1017 8000
#
# Optional env overrides:
#   TP_SIZE=2 EP_ENABLE=1 MAX_SEQS=64 MAX_BATCHED_TOKENS=8192 MAX_MODEL_LEN=131072
#   TEMP=0 TOP_P=1 MXFP4_FP8_ACT_GROUP=0 (128 for group-128 activation quant)
#   MXFP4_FP8_RELEASE_SCALE=1 (release original E8M0 scales after K32 base prep, saves 7.91 GiB/rank)
#   DRY_RUN=1 (print resolved env & vllm serve command without launching)

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
MODEL_PATH=${1:?Usage: MOE_MODE=strong_a16|exact_fp8|packed_int4 bash serve-mi325x.sh MODEL_PATH [PORT]}
PORT=${2:-8000}
MOE_MODE=${MOE_MODE:?Set MOE_MODE to strong_a16, exact_fp8, or packed_int4}

TP_SIZE=${TP_SIZE:-2}
EP_ENABLE=${EP_ENABLE:-1}
MAX_SEQS=${MAX_SEQS:-64}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
TEMP=${TEMP:-0}
TOP_P=${TOP_P:-1}

# Common ROCm / AITER runtime settings (MI325X / gfx942, vLLM 0.34.0, AITER 0.1.28.post1)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_MOE=1
export AITER_TRITON_LOG_LEVEL=ERROR
export VLLM_USE_RUST_FRONTEND=0
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT6
export GPU_ARCHS=gfx942
export HSA_XNACK=0
export AITER_BYPASS_TUNE_CONFIG=1
export MOE_MODE
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

case "$MOE_MODE" in
  strong_a16)
    MOE_BACKEND=aiter_triton_mxfp4_bf16
    export NATIVE_A16_BLOCK_N=${NATIVE_A16_BLOCK_N:-128}
    export NATIVE_A16_BLOCK_K=${NATIVE_A16_BLOCK_K:-128}
    export NATIVE_A16_NUM_WARPS=${NATIVE_A16_NUM_WARPS:-4}
    export NATIVE_A16_NUM_STAGES=${NATIVE_A16_NUM_STAGES:-1}
    export NATIVE_A16_KPACK=${NATIVE_A16_KPACK:-2}
    ;;
  exact_fp8)
    MOE_BACKEND=aiter_triton_mxfp4_bf16
    export MXFP4_FP8_PROJECTIONS=${MXFP4_FP8_PROJECTIONS:-both}
    export MXFP4_FP8_ACT_GROUP=${MXFP4_FP8_ACT_GROUP:-0}
    export MXFP4_FP8_RELEASE_SCALE=${MXFP4_FP8_RELEASE_SCALE:-1}
    export MXFP4_FP8_AUTO_TILES=${MXFP4_FP8_AUTO_TILES:-1}
    export MXFP4_FP8_NUM_WARPS=${MXFP4_FP8_NUM_WARPS:-4}
    export MXFP4_FP8_NUM_STAGES=${MXFP4_FP8_NUM_STAGES:-1}
    unset MXFP4_FP8_BLOCK_N MXFP4_FP8_BLOCK_K
    ;;
  packed_int4)
    # Requires patches/aiter-0.1.28-ck-swiglu-clamp.patch applied to site-packages/aiter.
    MOE_BACKEND=aiter
    export AITER_MOE_CK_SILU_CLAMP=1
    ;;
  *)
    printf 'Unsupported MOE_MODE=%s (expected strong_a16, exact_fp8, packed_int4)\n' "$MOE_MODE" >&2
    exit 2
    ;;
esac

CMD=(
  vllm serve "$MODEL_PATH"
  --served-model-name deepseek-v4.1-flash
  --host 127.0.0.1 --port "$PORT"
  --trust-remote-code --tokenizer-mode deepseek_v41
  --tensor-parallel-size "$TP_SIZE" --data-parallel-size 1
  --gpu-memory-utilization 0.9
  --moe-backend "$MOE_BACKEND"
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'
  --no-swa-bounded-replay
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --max-num-seqs "$MAX_SEQS"
  --max-model-len "$MAX_MODEL_LEN"
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice
  --reasoning-parser deepseek_v41
  --mm-encoder-tp-mode data
  --no-enable-prefix-caching
  --generation-config vllm
  --override-generation-config "{\"temperature\":${TEMP},\"top_p\":${TOP_P}}"
  --default-chat-template-kwargs '{"thinking":false,"enable_thinking":false}'
)

if [[ "$EP_ENABLE" == "1" ]]; then
  CMD+=(--enable-expert-parallel)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'MOE_MODE=%s PYTHONPATH=%s' "$MOE_MODE" "$PYTHONPATH"
  if [[ "$MOE_MODE" == "exact_fp8" ]]; then
    printf ' MXFP4_FP8_ACT_GROUP=%s MXFP4_FP8_RELEASE_SCALE=%s' "$MXFP4_FP8_ACT_GROUP" "$MXFP4_FP8_RELEASE_SCALE"
  fi
  printf '\n'
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
