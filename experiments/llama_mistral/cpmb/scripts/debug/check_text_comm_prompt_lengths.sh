#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[check_text_comm_prompt_lengths.sh] %s\n' "$*"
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
DEFAULT_MODEL="meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_PREVIEW_COUNT="5"
DEFAULT_MAX_INPUT_LENGTH="4096"
DEFAULT_OUTPUT="${PROJECT_ROOT}/artifacts/results/baselines/text_comm_prompt_check.jsonl"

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
  MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${DEFAULT_MODEL}}"
fi

if [[ $# -ge 3 ]]; then
  PREVIEW_COUNT="$3"
else
  PREVIEW_COUNT="${PREVIEW_COUNT:-${DEFAULT_PREVIEW_COUNT}}"
fi

MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-${DEFAULT_MAX_INPUT_LENGTH}}"
OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT}}"

log "Project root: ${PROJECT_ROOT}"
log "Python: ${PYTHON_EXEC}"
log "Input file: ${INPUT_PATH}"
log "Model/tokenizer: ${MODEL_NAME_OR_PATH}"
log "Preview count: ${PREVIEW_COUNT}"
log "Max input length: ${MAX_INPUT_LENGTH}"

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/text_comm_runner.py" \
  --input_path "${INPUT_PATH}" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --preview_count "${PREVIEW_COUNT}" \
  --max_input_length "${MAX_INPUT_LENGTH}" \
  --max_new_tokens 1 \
  --device cpu \
  --output_path "${OUTPUT_PATH}" \
  --check_only

log "Done."
