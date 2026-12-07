#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[token_length_stats.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_SMALL="${PROJECT_ROOT}/artifacts/data/splits/qasper_train_small.jsonl"
DEFAULT_FULL="${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl"
DEFAULT_TOKENIZER="meta-llama/Llama-3.1-8B-Instruct"

if [[ $# -ge 1 ]]; then
  INPUT_PATH="$1"
else
  if [[ -f "${DEFAULT_SMALL}" ]]; then
    INPUT_PATH="${DEFAULT_SMALL}"
  else
    INPUT_PATH="${DEFAULT_FULL}"
  fi
fi

if [[ $# -ge 2 ]]; then
  TOKENIZER_NAME="$2"
else
  TOKENIZER_NAME="${TOKENIZER_NAME:-${DEFAULT_TOKENIZER}}"
fi

MAX_RECORDS="${MAX_RECORDS:-}"

log "Project root: ${PROJECT_ROOT}"
log "Input file: ${INPUT_PATH}"
log "Tokenizer: ${TOKENIZER_NAME}"

CMD=(
  "${PYTHON_BIN}"
  "${PROJECT_ROOT}/cpmb/src/cpmb/data/token_length_stats.py"
  --input_path "${INPUT_PATH}"
  --tokenizer_name "${TOKENIZER_NAME}"
  --pretty
)

if [[ -n "${MAX_RECORDS}" ]]; then
  CMD+=(--max_records "${MAX_RECORDS}")
fi

"${CMD[@]}"

log "Done."
