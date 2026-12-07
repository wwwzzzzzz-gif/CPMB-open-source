#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[truncate_contexts.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_INPUT="${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl"
DEFAULT_OUTPUT="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl"
DEFAULT_TOKENIZER="meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_MAX_TOTAL_TOKENS="4096"

if [[ $# -ge 1 ]]; then
  INPUT_PATH="$1"
else
  INPUT_PATH="${INPUT_PATH:-${DEFAULT_INPUT}}"
fi

if [[ $# -ge 2 ]]; then
  OUTPUT_PATH="$2"
else
  OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT}}"
fi

if [[ $# -ge 3 ]]; then
  TOKENIZER_NAME="$3"
else
  TOKENIZER_NAME="${TOKENIZER_NAME:-${DEFAULT_TOKENIZER}}"
fi

if [[ $# -ge 4 ]]; then
  MAX_TOTAL_TOKENS="$4"
else
  MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-${DEFAULT_MAX_TOTAL_TOKENS}}"
fi

MAX_RECORDS="${MAX_RECORDS:-}"

log "Project root: ${PROJECT_ROOT}"
log "Input file: ${INPUT_PATH}"
log "Output file: ${OUTPUT_PATH}"
log "Tokenizer: ${TOKENIZER_NAME}"
log "Max total tokens: ${MAX_TOTAL_TOKENS}"

CMD=(
  "${PYTHON_BIN}"
  "${PROJECT_ROOT}/cpmb/src/cpmb/data/truncate_contexts.py"
  --input_path "${INPUT_PATH}"
  --output_path "${OUTPUT_PATH}"
  --tokenizer_name "${TOKENIZER_NAME}"
  --max_total_tokens "${MAX_TOTAL_TOKENS}"
  --pretty
)

if [[ -n "${MAX_RECORDS}" ]]; then
  CMD+=(--max_records "${MAX_RECORDS}")
fi

"${CMD[@]}"

log "Done."
