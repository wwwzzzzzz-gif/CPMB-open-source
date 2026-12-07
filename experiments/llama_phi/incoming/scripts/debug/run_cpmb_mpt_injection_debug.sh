#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[run_cpmb_mpt_injection_debug.sh] %s\n' "$*"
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
DEFAULT_OUTPUT="${PROJECT_ROOT}/artifacts/results/ablations/cpmb_mpt_injection_debug.jsonl"
DEFAULT_PREVIEW_COUNT="2"
DEFAULT_PACKET_LENGTH="32"
DEFAULT_SENDER_MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"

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
  PREVIEW_COUNT="$2"
else
  PREVIEW_COUNT="${PREVIEW_COUNT:-${DEFAULT_PREVIEW_COUNT}}"
fi

if [[ $# -ge 3 ]]; then
  PACKET_LENGTH="$3"
else
  PACKET_LENGTH="${PACKET_LENGTH:-${DEFAULT_PACKET_LENGTH}}"
fi

if [[ $# -ge 4 ]]; then
  SENDER_MODEL_NAME_OR_PATH="$4"
else
  SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-${DEFAULT_SENDER_MODEL_NAME}}"
fi

if [[ $# -ge 5 ]]; then
  RECEIVER_MODEL_NAME_OR_PATH="$5"
else
  RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-}"
fi

if [[ -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'receiver_model_name_or_path is required.\n' >&2
  printf 'Usage: %s [input_path] [preview_count] [packet_length] [sender_model_name_or_path] RECEIVER_MODEL_NAME_OR_PATH [inject_layer_index] [output_path]\n' "$0" >&2
  exit 1
fi

if [[ $# -ge 6 ]]; then
  INJECT_LAYER_INDEX="$6"
else
  INJECT_LAYER_INDEX="${INJECT_LAYER_INDEX:--1}"
fi

if [[ $# -ge 7 ]]; then
  OUTPUT_PATH="$7"
else
  OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT}}"
fi

DEVICE="${DEVICE:-auto}"
MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"

CHECK_ONLY_FLAG=()
if [[ "${CHECK_ONLY:-1}" == "1" ]]; then
  CHECK_ONLY_FLAG=(--check_only)
fi

log "Project root: ${PROJECT_ROOT}"
log "Python: ${PYTHON_EXEC}"
log "Input file: ${INPUT_PATH}"
log "Preview count: ${PREVIEW_COUNT}"
log "Packet length: ${PACKET_LENGTH}"
log "Sender model: ${SENDER_MODEL_NAME_OR_PATH}"
log "Receiver model: ${RECEIVER_MODEL_NAME_OR_PATH}"
log "Inject layer index: ${INJECT_LAYER_INDEX}"
log "Device: ${DEVICE}"
log "Max sender input length: ${MAX_SENDER_INPUT_LENGTH}"
log "Max receiver input length: ${MAX_RECEIVER_INPUT_LENGTH}"
log "Max new tokens: ${MAX_NEW_TOKENS}"
log "Check only: ${CHECK_ONLY:-1}"
log "Output path: ${OUTPUT_PATH}"

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/cpmb_mpt_injection_debug.py" \
  --input_path "${INPUT_PATH}" \
  --preview_count "${PREVIEW_COUNT}" \
  --packet_length "${PACKET_LENGTH}" \
  --sender_model_name_or_path "${SENDER_MODEL_NAME_OR_PATH}" \
  --receiver_model_name_or_path "${RECEIVER_MODEL_NAME_OR_PATH}" \
  --inject_layer_index "${INJECT_LAYER_INDEX}" \
  --max_sender_input_length "${MAX_SENDER_INPUT_LENGTH}" \
  --max_receiver_input_length "${MAX_RECEIVER_INPUT_LENGTH}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --device "${DEVICE}" \
  --output_path "${OUTPUT_PATH}" \
  "${CHECK_ONLY_FLAG[@]}"

log "Done."
