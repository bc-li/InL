#!/usr/bin/env bash
# Zero-shot evaluation of InL on frozen FLUX.2-klein-base-4B without guidance (MS-COCO val2017, GenEval, DPG-Bench).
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
MASTER_PORT="${MASTER_PORT:-29501}"
INL_CKPT="${INL_CKPT:?Set INL_CKPT to a trained InL FLUX.2 checkpoint (.pt)}"
MODEL_ID="${MODEL_ID:-black-forest-labs/FLUX.2-klein-base-4B}"
BENCH="${BENCH:-coco_val2017}"
STEPS="${STEPS:-32}"
if [[ -z "${ALPHA:-}" ]]; then
    if [[ "${STEPS}" =~ ^[0-9]+$ ]] && (( STEPS <= 16 )); then
        ALPHA="0.50"
    else
        case "${BENCH}" in
            geneval|dpg_bench) ALPHA="0.65" ;;
            *) ALPHA="0.35" ;;
        esac
    fi
fi
S_D="${S_D:-0.0}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
PER_PROC_BS="${PER_PROC_BS:-16}"
SEED="${SEED:-2026}"
SAMPLE_DIR="${SAMPLE_DIR:-${REPO_ROOT}/FLUX2/samples}"
COCO_CAPTIONS_JSON="${COCO_CAPTIONS_JSON:-}"
GENEVAL_JSONL="${GENEVAL_JSONL:-}"
DPG_CSV="${DPG_CSV:-}"
ADM_EVALUATOR="${ADM_EVALUATOR:-}"
ADM_REF_NPZ="${ADM_REF_NPZ:-}"
PYTHON_BIN="${PYTHON_BIN:-}"

INL_CKPT="$(abspath "${INL_CKPT}")"
SAMPLE_DIR="$(abspath "${SAMPLE_DIR}")"
[[ -d "${MODEL_ID}" ]] && MODEL_ID="$(abspath "${MODEL_ID}")"
[[ -n "${COCO_CAPTIONS_JSON}" ]] && COCO_CAPTIONS_JSON="$(abspath "${COCO_CAPTIONS_JSON}")"
[[ -n "${GENEVAL_JSONL}" ]] && GENEVAL_JSONL="$(abspath "${GENEVAL_JSONL}")"
[[ -n "${DPG_CSV}" ]] && DPG_CSV="$(abspath "${DPG_CSV}")"
[[ -n "${ADM_EVALUATOR}" ]] && ADM_EVALUATOR="$(abspath "${ADM_EVALUATOR}")"
[[ -n "${ADM_REF_NPZ}" ]] && ADM_REF_NPZ="$(abspath "${ADM_REF_NPZ}")"

if [[ ! -f "${INL_CKPT}" ]]; then
    echo "Error: INL_CKPT not found: ${INL_CKPT}" >&2
    exit 1
fi

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="$(abspath "${TMP_BASE}")"
MANIFEST="$(mktemp "${TMP_BASE}/inl_flux2_npz.XXXXXX")"
trap 'rm -f "${MANIFEST}" "${MANIFEST}.tmp"' EXIT

ARGS=(
    --bench "${BENCH}"
    --model-id "${MODEL_ID}"
    --inl-ckpt "${INL_CKPT}"
    --inl-alpha "${ALPHA}"
    --inl-s-d "${S_D}"
    --num-sampling-steps "${STEPS}"
    --image-size "${IMAGE_SIZE}"
    --per-proc-batch-size "${PER_PROC_BS}"
    --seed "${SEED}"
    --sample-dir "${SAMPLE_DIR}"
    --npz-manifest "${MANIFEST}"
)
[[ -n "${COCO_CAPTIONS_JSON}" ]] && ARGS+=(--coco-captions-json "${COCO_CAPTIONS_JSON}")
[[ -n "${GENEVAL_JSONL}" ]] && ARGS+=(--geneval-jsonl "${GENEVAL_JSONL}")
[[ -n "${DPG_CSV}" ]] && ARGS+=(--dpg-csv "${DPG_CSV}")

cd "${REPO_ROOT}/FLUX2"
torchrun --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="${MASTER_PORT}" \
    eval.py "${ARGS[@]}" "$@"

if [[ "${BENCH}" == "coco_val2017" && -n "${ADM_EVALUATOR}" ]]; then
    NPZ_PATH="$(cat "${MANIFEST}")"
    PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"
    "${PYTHON_BIN}" "${ADM_EVALUATOR}" "${ADM_REF_NPZ}" "${NPZ_PATH}"
fi
