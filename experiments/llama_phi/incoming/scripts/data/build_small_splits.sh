#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[build_small_splits.sh] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

TRAIN_INPUT="${TRAIN_INPUT:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl}"
VALIDATION_INPUT="${VALIDATION_INPUT:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_validation.jsonl}"
TEST_INPUT="${TEST_INPUT:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_test.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/data/splits}"

TRAIN_SIZE="${TRAIN_SIZE:-100}"
VALIDATION_SIZE="${VALIDATION_SIZE:-20}"
TEST_SIZE="${TEST_SIZE:-20}"

log "Project root: ${PROJECT_ROOT}"
log "Writing small splits to: ${OUTPUT_DIR}"

"${PYTHON_BIN}" "${PROJECT_ROOT}/cpmb/src/cpmb/data/build_small_splits.py" \
  --train_input "${TRAIN_INPUT}" \
  --validation_input "${VALIDATION_INPUT}" \
  --test_input "${TEST_INPUT}" \
  --output_dir "${OUTPUT_DIR}" \
  --train_size "${TRAIN_SIZE}" \
  --validation_size "${VALIDATION_SIZE}" \
  --test_size "${TEST_SIZE}"

log "Done."
