#!/usr/bin/env bash
# ==============================================================================
# End-to-End DFlash Pipeline for GPT-OSS-20B (Harmony / sft_train.parquet)
#
# Phase 1: Infer & cache target hidden states from sft_train.parquet
# Phase 2: Train DFlash draft model (5 layers) on cached features
# Phase 3: Export standalone draft checkpoint (safetensors + config.json)
# ==============================================================================

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON:-${FAST_INFER_PYTHON:-python3}}"
CONFIG="${CONFIG:-$ROOT/src/Finetuning/configs/gpt_oss_20b.yaml}"

TARGET_MODEL_PATH="${TARGET_MODEL_PATH:-/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v8/summ_agent_rl/checkpoints/summ-think-gptoss-monthly/month-2026-11-think_gptoss_20b_all_v2_vn-full/global_step_20/hf}"
TRAIN_INPUT="${TRAIN_INPUT:-/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v9/summ_agent_rl/data_mix/2026-11-v2_vn/sft_train.parquet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/storage-shared/nlp/users/phuctd8/phuc_projects/outputs/gpt_oss_20b_dflash}"

GPU_IDS="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
CAPTURE_BACKEND="${CAPTURE_BACKEND:-hf}" # hf | sglang
MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
EPOCHS="${EPOCHS:-6}"
MAX_STEPS="${MAX_STEPS:-}"
PHASE="${PHASE:-all}" # all | cache | train | export
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --gpus) GPU_IDS="$2"; shift 2 ;;
    --capture-backend) CAPTURE_BACKEND="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    --max-length) MAX_LENGTH="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --train-input) TRAIN_INPUT="$2"; shift 2 ;;
    --target-model-path) TARGET_MODEL_PATH="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--phase all|cache|train|export] [--gpus 0,1] [--capture-backend hf|sglang] [--max-samples N] [--max-length 8192] [--epochs 6] [--max-steps N] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -n "$GPU_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_IDS"
fi

FEATURES_DIR="$OUTPUT_ROOT/features_train"
CKPT_DIR="$OUTPUT_ROOT/checkpoints"
EXPORT_DIR="$OUTPUT_ROOT/draft_export"

NPROC=1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
  NPROC="${#_DEVS[@]}"
fi

run_cmd() {
  echo ">>> $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

if [[ "$PHASE" == "all" || "$PHASE" == "cache" ]]; then
  CACHE_ARGS=(
    -m Finetuning.capture_features
    --input "$TRAIN_INPUT"
    --output "$FEATURES_DIR"
    --target-model-path "$TARGET_MODEL_PATH"
    --max-length "$MAX_LENGTH"
    --max-source-tokens 6144
    --max-summary-tokens 2048
    --chat-template harmony
    --torch-dtype bfloat16
    --num-draft-layers 5
    --capture-backend "$CAPTURE_BACKEND"
    --trust-remote-code
    --adaptive-batch-size
    --target-memory-fraction 0.90
  )
  if [[ -n "$MAX_SAMPLES" ]]; then
    CACHE_ARGS+=(--max-samples "$MAX_SAMPLES")
  fi
  if [[ "$NPROC" -gt 1 && "$CAPTURE_BACKEND" == "hf" ]]; then
    run_cmd "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "${CACHE_ARGS[@]}"
  else
    run_cmd "$PYTHON_BIN" "${CACHE_ARGS[@]}"
  fi
fi

if [[ "$PHASE" == "all" || "$PHASE" == "train" ]]; then
  TRAIN_ARGS=(
    -m Finetuning.run_train
    --config "$CONFIG"
    --target-model-path "$TARGET_MODEL_PATH"
    --hidden-states-path "$FEATURES_DIR"
    --output-dir "$CKPT_DIR"
    --max-length "$MAX_LENGTH"
    --num-epochs "$EPOCHS"
  )
  if [[ -n "$MAX_STEPS" ]]; then
    TRAIN_ARGS+=(--max-steps "$MAX_STEPS")
  fi
  if [[ "$NPROC" -gt 1 ]]; then
    run_cmd "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "${TRAIN_ARGS[@]}"
  else
    run_cmd "$PYTHON_BIN" "${TRAIN_ARGS[@]}"
  fi
fi

if [[ "$PHASE" == "all" || "$PHASE" == "export" ]]; then
  run_cmd "$PYTHON_BIN" "$ROOT/scripts/export_trained_checkpoint.py" \
    --checkpoint "$CKPT_DIR" \
    --target-model "$TARGET_MODEL_PATH" \
    --output-dir "$EXPORT_DIR" \
    --block-size 16 \
    --num-draft-layers 5 \
    --mask-token-id 199999 \
    --draft-intermediate-size 9728 \
    --dtype bfloat16
fi
