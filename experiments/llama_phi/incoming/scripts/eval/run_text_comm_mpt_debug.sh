#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[run_text_comm_mpt_debug.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

DEFAULT_VALIDATION_INPUT="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl"
DEFAULT_TRAIN_INPUT="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl"
DEFAULT_OUTPUT="${PROJECT_ROOT}/artifacts/results/baselines/text_comm_mpt_debug.jsonl"
DEFAULT_PREVIEW_COUNT="2"
DEFAULT_MAX_INPUT_LENGTH="4096"
DEFAULT_MAX_NEW_TOKENS="128"

if [[ $# -ge 1 ]]; then
  INPUT_PATH="$1"
else
  if [[ -f "${DEFAULT_VALIDATION_INPUT}" ]]; then
    INPUT_PATH="${DEFAULT_VALIDATION_INPUT}"
  else
    INPUT_PATH="${DEFAULT_TRAIN_INPUT}"
  fi
fi

if [[ $# -ge 2 ]]; then
  MODEL_NAME_OR_PATH="$2"
else
  MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-REPLACE_WITH_MPT_MODEL_NAME}"
fi

if [[ $# -ge 3 ]]; then
  PREVIEW_COUNT="$3"
else
  PREVIEW_COUNT="${PREVIEW_COUNT:-${DEFAULT_PREVIEW_COUNT}}"
fi

if [[ $# -ge 4 ]]; then
  OUTPUT_PATH="$4"
else
  OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT}}"
fi

DEVICE="${DEVICE:-auto}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-${DEFAULT_MAX_INPUT_LENGTH}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-${DEFAULT_MAX_NEW_TOKENS}}"
CHECK_ONLY="${CHECK_ONLY:-0}"

log "Project root: ${PROJECT_ROOT}"
log "Python: ${PYTHON_EXEC}"
log "Input file: ${INPUT_PATH}"
log "Receiver model: ${MODEL_NAME_OR_PATH}"
log "Preview count: ${PREVIEW_COUNT}"
log "Device: ${DEVICE}"
log "Output path: ${OUTPUT_PATH}"

CMD=(
  "${PYTHON_EXEC}"
  "${PROJECT_ROOT}/cpmb/src/cpmb/eval/text_comm_mpt_runner.py"
  --input_path "${INPUT_PATH}"
  --model_name_or_path "${MODEL_NAME_OR_PATH}"
  --preview_count "${PREVIEW_COUNT}"
  --max_input_length "${MAX_INPUT_LENGTH}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --device "${DEVICE}"
  --output_path "${OUTPUT_PATH}"
)

if [[ "${CHECK_ONLY}" == "1" ]]; then
  CMD+=(--check_only)
fi

"${CMD[@]}"

log "Done."
