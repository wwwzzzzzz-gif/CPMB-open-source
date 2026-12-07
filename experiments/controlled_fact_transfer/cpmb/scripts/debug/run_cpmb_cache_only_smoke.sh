#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[run_cpmb_cache_only_smoke.sh] %s\n' "$*"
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

TRAIN_INPUT_PATH="${1:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl}"
VALIDATION_INPUT_PATH="${2:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl}"
RECEIVER_MODEL_NAME_OR_PATH="${3:-}"
PACKET_CACHE_DIR="${4:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_train}"
OUTPUT_DIR="${5:-${PROJECT_ROOT}/artifacts/checkpoints/train/cpmb_smoke_cache_only}"

if [[ -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'receiver_model_name_or_path is required.\n' >&2
  printf 'Usage: %s [train_input_path] [validation_input_path] RECEIVER_MODEL_NAME_OR_PATH [packet_cache_dir] [output_dir]\n' "$0" >&2
  exit 1
fi

log "Python: ${PYTHON_EXEC}"
log "Train input: ${TRAIN_INPUT_PATH}"
log "Validation input: ${VALIDATION_INPUT_PATH}"
log "Receiver model: ${RECEIVER_MODEL_NAME_OR_PATH}"
log "Packet cache dir: ${PACKET_CACHE_DIR}"
log "Output dir: ${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}"
STDOUT_LOG="${OUTPUT_DIR}/smoke_stdout.log"

USE_SENDER_CACHE_ONLY=1 \
MAX_STEPS="${MAX_STEPS:-2}" \
EPOCHS="${EPOCHS:-1}" \
BATCH_SIZE="${BATCH_SIZE:-1}" \
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}" \
LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-1}" \
CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-0}" \
VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-0}" \
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-2}" \
MAX_VALIDATION_SAMPLES="${MAX_VALIDATION_SAMPLES:-2}" \
  "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
  "${TRAIN_INPUT_PATH}" \
  "${VALIDATION_INPUT_PATH}" \
  "meta-llama/Llama-3.1-8B-Instruct" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PACKET_CACHE_DIR}" \
  "${OUTPUT_DIR}" 2>&1 | tee "${STDOUT_LOG}"

if ! grep -q '"sender_model_loaded": false' "${STDOUT_LOG}"; then
  printf 'cache-only smoke check failed: sender_model_loaded=false was not found in %s\n' "${STDOUT_LOG}" >&2
  exit 1
fi

if ! grep -q "\"packet_cache_dir\": \"${PACKET_CACHE_DIR//\//\\/}\"" "${STDOUT_LOG}"; then
  printf 'cache-only smoke check failed: packet_cache_dir was not reported in %s\n' "${STDOUT_LOG}" >&2
  exit 1
fi

log "Smoke checks passed. sender model was skipped and cache-only mode was reported."
