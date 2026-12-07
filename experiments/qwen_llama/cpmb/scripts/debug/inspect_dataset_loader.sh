#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[inspect_dataset_loader.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_SPLIT="${PROJECT_ROOT}/artifacts/data/splits/qasper_train_small.jsonl"
DEFAULT_TRUNCATED="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl"
DEFAULT_PROCESSED="${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl"

if [[ $# -ge 1 ]]; then
  INPUT_PATH="$1"
else
  if [[ -f "${DEFAULT_SPLIT}" ]]; then
    INPUT_PATH="${DEFAULT_SPLIT}"
  elif [[ -f "${DEFAULT_TRUNCATED}" ]]; then
    INPUT_PATH="${DEFAULT_TRUNCATED}"
  else
    INPUT_PATH="${DEFAULT_PROCESSED}"
  fi
fi

if [[ $# -ge 2 ]]; then
  PREVIEW_COUNT="$2"
else
  PREVIEW_COUNT="${PREVIEW_COUNT:-2}"
fi

log "Project root: ${PROJECT_ROOT}"
log "Inspecting dataset: ${INPUT_PATH}"
log "Preview count: ${PREVIEW_COUNT}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/cpmb/src/cpmb/data/dataset_loader.py" \
  --input_path "${INPUT_PATH}" \
  --preview_count "${PREVIEW_COUNT}"

log "Done."
