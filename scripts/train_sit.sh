#!/usr/bin/env bash
# Post-train InL (W(t) + temporary shortcuts D1, D2 at 1:1 LR) on a frozen pretrained SiT backbone.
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
DATA_PATH="${DATA_PATH:?Set DATA_PATH to the ImageNet train/ directory}"
MODEL="${MODEL:-SiT-XL/2}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/SiT/results}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
LR="${LR:-3e-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-10000}"
CKPT_EVERY="${CKPT_EVERY:-2000}"
SEED="${SEED:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FEATURE_BLOCK="${FEATURE_BLOCK:-}"
SHORTCUT_BLOCK="${SHORTCUT_BLOCK:-}"

DATA_PATH="$(abspath "${DATA_PATH}")"
RESULTS_DIR="$(abspath "${RESULTS_DIR}")"
[[ -n "${PRETRAINED_CKPT}" ]] && PRETRAINED_CKPT="$(abspath "${PRETRAINED_CKPT}")"

ARGS=(
    --inl
    --data-path "${DATA_PATH}"
    --model "${MODEL}"
    --image-size "${IMAGE_SIZE}"
    --vae ema
    --path-type Linear
    --prediction velocity
    --results-dir "${RESULTS_DIR}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --lr "${LR}"
    --max-train-steps "${MAX_TRAIN_STEPS}"
    --ckpt-every "${CKPT_EVERY}"
    --global-seed "${SEED}"
    --num-workers "${NUM_WORKERS}"
    --bf16
)
[[ -n "${PRETRAINED_CKPT}" ]] && ARGS+=(--pretrained-ckpt "${PRETRAINED_CKPT}")
[[ -n "${FEATURE_BLOCK}" ]] && ARGS+=(--feature-block "${FEATURE_BLOCK}")
[[ -n "${SHORTCUT_BLOCK}" ]] && ARGS+=(--shortcut-block "${SHORTCUT_BLOCK}")

cd "${REPO_ROOT}/SiT"
torchrun --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="${MASTER_PORT}" \
    train.py "${ARGS[@]}" "$@"
