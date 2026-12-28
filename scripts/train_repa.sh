#!/usr/bin/env bash
# Post-train InL (W(t) + temporary shortcuts D1, D2 at 1:1 LR) on a frozen pretrained REPA-SiT backbone.
# Supports either raw ImageNet train/ (DATA_PATH, encoded with sd-vae-ft-mse, no horizontal flip)
# or REPA's precomputed dataset directory (DATA_DIR).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

abspath() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        ./*) printf '%s/%s\n' "$(pwd -P)" "${1#./}" ;;
        *)  printf '%s/%s\n' "$(pwd -P)" "$1" ;;
    esac
}

NGPUS="${NGPUS:-4}"
if ! [[ "${NGPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: NGPUS must be a positive integer, got '${NGPUS}'." >&2
    exit 1
fi
MASTER_PORT="${MASTER_PORT:-29500}"
DATA_PATH="${DATA_PATH:-}"
DATA_DIR="${DATA_DIR:-}"
if [[ -z "${DATA_PATH}" && -z "${DATA_DIR}" ]]; then
    echo "Error: set DATA_PATH (raw ImageNet train/) or DATA_DIR (precomputed REPA dataset)." >&2
    exit 1
fi
if [[ -n "${DATA_PATH}" && -n "${DATA_DIR}" ]]; then
    echo "Error: set only one of DATA_PATH or DATA_DIR, not both." >&2
    exit 1
fi

MODEL="${MODEL:-SiT-XL/2}"
RESOLUTION="${RESOLUTION:-256}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/REPA/exps}"
EXP_NAME="${EXP_NAME:-inl-repa-xl2}"
REPORT_TO="${REPORT_TO:-none}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
BATCH_SIZE="${BATCH_SIZE:-256}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LR="${LR:-3e-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-10000}"
CKPT_EVERY="${CKPT_EVERY:-2000}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FEATURE_BLOCK="${FEATURE_BLOCK:-}"
SHORTCUT_BLOCK="${SHORTCUT_BLOCK:-}"

[[ -n "${DATA_PATH}" ]] && DATA_PATH="$(abspath "${DATA_PATH}")"
[[ -n "${DATA_DIR}" ]] && DATA_DIR="$(abspath "${DATA_DIR}")"
OUTPUT_DIR="$(abspath "${OUTPUT_DIR}")"
[[ -n "${PRETRAINED_CKPT}" ]] && PRETRAINED_CKPT="$(abspath "${PRETRAINED_CKPT}")"

LAUNCH_ARGS=(
    --num_processes "${NGPUS}"
    --main_process_port "${MASTER_PORT}"
    --mixed_precision "${MIXED_PRECISION}"
)
if (( NGPUS > 1 )); then
    LAUNCH_ARGS=(--multi_gpu "${LAUNCH_ARGS[@]}")
fi

ARGS=(
    --inl
    --model "${MODEL}"
    --resolution "${RESOLUTION}"
    --exp-name "${EXP_NAME}"
    --output-dir "${OUTPUT_DIR}"
    --report-to "${REPORT_TO}"
    --mixed-precision "${MIXED_PRECISION}"
    --batch-size "${BATCH_SIZE}"
    --gradient-accumulation-steps "${GRAD_ACCUM}"
    --learning-rate "${LR}"
    --max-train-steps "${MAX_TRAIN_STEPS}"
    --checkpointing-steps "${CKPT_EVERY}"
    --seed "${SEED}"
    --num-workers "${NUM_WORKERS}"
    --allow-tf32
)
[[ -n "${DATA_PATH}" ]] && ARGS+=(--data-path "${DATA_PATH}")
[[ -n "${DATA_DIR}" ]] && ARGS+=(--data-dir "${DATA_DIR}")
[[ -n "${PRETRAINED_CKPT}" ]] && ARGS+=(--pretrained-ckpt "${PRETRAINED_CKPT}")
[[ -n "${FEATURE_BLOCK}" ]] && ARGS+=(--feature-block "${FEATURE_BLOCK}")
[[ -n "${SHORTCUT_BLOCK}" ]] && ARGS+=(--shortcut-block "${SHORTCUT_BLOCK}")

cd "${REPO_ROOT}/REPA"
accelerate launch "${LAUNCH_ARGS[@]}" train.py "${ARGS[@]}" "$@"
