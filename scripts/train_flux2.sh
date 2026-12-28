#!/usr/bin/env bash
# Post-train InL (W(t) + temporary shortcuts D1, D2 at 1:1 LR) on frozen FLUX.2-klein-base-4B.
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
LATENTS_DIR="${LATENTS_DIR:?Set LATENTS_DIR to the pre-encoded CC12M latents directory}"
MODEL_ID="${MODEL_ID:-black-forest-labs/FLUX.2-klein-base-4B}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/FLUX2/results}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
LR="${LR:-3e-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-6000}"
CKPT_EVERY="${CKPT_EVERY:-2000}"
SEED="${SEED:-0}"
FEATURE_BLOCK="${FEATURE_BLOCK:-20}"
SHORTCUT_BLOCK="${SHORTCUT_BLOCK:-14}"
BOTTLENECK_DIM="${BOTTLENECK_DIM:-256}"
TIMESTEP_MU="${TIMESTEP_MU:-0.80}"
TIMESTEP_SIGMA="${TIMESTEP_SIGMA:-1.0}"

LATENTS_DIR="$(abspath "${LATENTS_DIR}")"
RESULTS_DIR="$(abspath "${RESULTS_DIR}")"
[[ -d "${MODEL_ID}" ]] && MODEL_ID="$(abspath "${MODEL_ID}")"

ARGS=(
    --latents-dir "${LATENTS_DIR}"
    --model-id "${MODEL_ID}"
    --results-dir "${RESULTS_DIR}"
    --image-size "${IMAGE_SIZE}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --micro-batch-size "${MICRO_BATCH_SIZE}"
    --lr "${LR}"
    --max-train-steps "${MAX_TRAIN_STEPS}"
    --ckpt-every "${CKPT_EVERY}"
    --global-seed "${SEED}"
    --feature-block "${FEATURE_BLOCK}"
    --shortcut-block "${SHORTCUT_BLOCK}"
    --bottleneck-dim "${BOTTLENECK_DIM}"
    --timestep-mu "${TIMESTEP_MU}"
    --timestep-sigma "${TIMESTEP_SIGMA}"
)

cd "${REPO_ROOT}/FLUX2"
torchrun --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="${MASTER_PORT}" \
    train.py "${ARGS[@]}" "$@"
