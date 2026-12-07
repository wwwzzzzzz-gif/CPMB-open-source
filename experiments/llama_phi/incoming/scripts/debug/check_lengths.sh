#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[check_lengths.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_SMALL="${PROJECT_ROOT}/artifacts/data/splits/qasper_train_small.jsonl"
DEFAULT_FULL="${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl"

if [[ $# -ge 1 ]]; then
  INPUT_PATH="$1"
else
  if [[ -f "${DEFAULT_SMALL}" ]]; then
    INPUT_PATH="${DEFAULT_SMALL}"
  else
    INPUT_PATH="${DEFAULT_FULL}"
  fi
fi

log "Project root: ${PROJECT_ROOT}"
log "Checking lengths for: ${INPUT_PATH}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/cpmb/src/cpmb/data/check_lengths.py" \
  --input_path "${INPUT_PATH}" \
  --pretty

log "Done."
