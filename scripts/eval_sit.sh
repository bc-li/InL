#!/usr/bin/env bash
# Generate 50K samples with InL on frozen SiT without guidance (N steps = N NFE) and optionally run ADM evaluation.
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
INL_CKPT="${INL_CKPT:?Set INL_CKPT to a trained InL SiT checkpoint (.pt)}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-}"
MODEL="${MODEL:-SiT-XL/2}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
VAE="${VAE:-ema}"
MODE="${MODE:-SDE}"
METHOD="${METHOD:-}"
STEPS="${STEPS:-250}"
if [[ -z "${ALPHA:-}" ]]; then
    case "${MODEL}" in
        SiT-B/*|SiT-L/*) ALPHA="1.00" ;;
        *)
            if [[ "${MODE}" == "ODE" && "${STEPS}" =~ ^[0-9]+$ ]] && (( STEPS <= 64 )); then
                ALPHA="1.00"
            else
                ALPHA="0.85"
            fi
            ;;
    esac
fi
S_D="${S_D:-0.0}"
NUM_SAMPLES="${NUM_SAMPLES:-50000}"
PER_PROC_BS="${PER_PROC_BS:-32}"
SEED="${SEED:-0}"
BF16="${BF16:-1}"
SAMPLE_DIR="${SAMPLE_DIR:-${REPO_ROOT}/SiT/samples}"
ADM_EVALUATOR="${ADM_EVALUATOR:-}"
ADM_REF_NPZ="${ADM_REF_NPZ:-}"
PYTHON_BIN="${PYTHON_BIN:-}"

if [[ -n "${ADM_EVALUATOR}" && -z "${ADM_REF_NPZ}" ]] || [[ -z "${ADM_EVALUATOR}" && -n "${ADM_REF_NPZ}" ]]; then
    echo "Error: ADM_EVALUATOR and ADM_REF_NPZ must both be set or both be empty." >&2
    exit 1
fi

case "${MODE}" in
    SDE)
        METHOD="${METHOD:-Euler}"
        MODE_ARGS=(--sampling-method "${METHOD}" --diffusion-form sigma --last-step Mean)
        ;;
    ODE)
        METHOD="${METHOD:-ab2}"
        MODE_ARGS=(--sampling-method "${METHOD}")
        ;;
    *)
        echo "Error: MODE must be SDE or ODE, got '${MODE}'." >&2
        exit 1
        ;;
esac

INL_CKPT="$(abspath "${INL_CKPT}")"
SAMPLE_DIR="$(abspath "${SAMPLE_DIR}")"
[[ -n "${PRETRAINED_CKPT}" ]] && PRETRAINED_CKPT="$(abspath "${PRETRAINED_CKPT}")"
[[ -n "${ADM_EVALUATOR}" ]] && ADM_EVALUATOR="$(abspath "${ADM_EVALUATOR}")"
[[ -n "${ADM_REF_NPZ}" ]] && ADM_REF_NPZ="$(abspath "${ADM_REF_NPZ}")"
if [[ -n "${PYTHON_BIN}" && "${PYTHON_BIN}" == */* ]]; then
    PYTHON_BIN="$(abspath "${PYTHON_BIN}")"
fi

if [[ ! -f "${INL_CKPT}" ]]; then
    echo "Error: INL_CKPT not found: ${INL_CKPT}" >&2
    exit 1
fi
if [[ -n "${PRETRAINED_CKPT}" && ! -f "${PRETRAINED_CKPT}" ]]; then
    echo "Error: PRETRAINED_CKPT not found: ${PRETRAINED_CKPT}" >&2
    exit 1
fi
if [[ -n "${ADM_EVALUATOR}" ]]; then
    if [[ ! -f "${ADM_EVALUATOR}" ]]; then
        echo "Error: ADM_EVALUATOR not found: ${ADM_EVALUATOR}" >&2
        exit 1
    fi
    if [[ ! -f "${ADM_REF_NPZ}" ]]; then
        echo "Error: ADM_REF_NPZ not found: ${ADM_REF_NPZ}" >&2
        exit 1
    fi
    PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
    if [[ -z "${PYTHON_BIN}" ]]; then
        echo "Error: no Python interpreter found for ADM evaluation." >&2
        exit 1
    fi
    if [[ "${PYTHON_BIN}" == */* ]]; then
        if [[ ! -f "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
            echo "Error: PYTHON_BIN must be an executable file: ${PYTHON_BIN}" >&2
            exit 1
        fi
    else
        RESOLVED_PY="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
        if [[ -z "${RESOLVED_PY}" || ! -f "${RESOLVED_PY}" || ! -x "${RESOLVED_PY}" ]]; then
            echo "Error: PYTHON_BIN is not an executable file: ${PYTHON_BIN}" >&2
            exit 1
        fi
    fi
fi

TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="$(abspath "${TMP_BASE}")"
MANIFEST="$(mktemp "${TMP_BASE}/inl_sit_npz.XXXXXX")"
trap 'rm -f "${MANIFEST}" "${MANIFEST}.tmp"' EXIT

ARGS=(
    "${MODE}"
    --model "${MODEL}"
    --image-size "${IMAGE_SIZE}"
    --vae "${VAE}"
    --path-type Linear
    --prediction velocity
    --cfg-scale 1.0
    "${MODE_ARGS[@]}"
    --num-sampling-steps "${STEPS}"
    --inl-ckpt "${INL_CKPT}"
    --inl-alpha "${ALPHA}"
    --inl-s-d "${S_D}"
    --num-fid-samples "${NUM_SAMPLES}"
    --per-proc-batch-size "${PER_PROC_BS}"
    --global-seed "${SEED}"
    --sample-dir "${SAMPLE_DIR}"
    --npz-manifest "${MANIFEST}"
)
[[ -n "${PRETRAINED_CKPT}" ]] && ARGS+=(--ckpt "${PRETRAINED_CKPT}")
if [[ "${BF16}" == "1" ]]; then
    ARGS+=(--bf16)
elif [[ "${BF16}" == "0" ]]; then
    ARGS+=(--no-bf16)
else
    echo "Error: BF16 must be 0 or 1, got '${BF16}'." >&2
    exit 1
fi

cd "${REPO_ROOT}/SiT"
torchrun --nnodes=1 --nproc_per_node="${NGPUS}" --master_port="${MASTER_PORT}" \
    sample_ddp.py "${ARGS[@]}" "$@"

if [[ ! -s "${MANIFEST}" ]]; then
    echo "Error: sample_ddp.py did not record an NPZ path in ${MANIFEST}." >&2
    exit 1
fi
NPZ_PATH="$(cat "${MANIFEST}")"
if [[ ! -f "${NPZ_PATH}" ]]; then
    echo "Error: generated NPZ file not found: ${NPZ_PATH}" >&2
    exit 1
fi
echo "Generated NPZ: ${NPZ_PATH}"

if [[ -n "${ADM_EVALUATOR}" ]]; then
    "${PYTHON_BIN}" "${ADM_EVALUATOR}" "${ADM_REF_NPZ}" "${NPZ_PATH}"
fi
