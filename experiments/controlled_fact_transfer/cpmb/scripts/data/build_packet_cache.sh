#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

INPUT_PATH="${1:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl}"
SENDER_MODEL_NAME_OR_PATH="${2:-meta-llama/Llama-3.1-8B-Instruct}"
OUTPUT_DIR="${3:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_train}"

if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${SENDER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[build_packet_cache.sh] offline mode is enabled; sender model is not a local path: %s\n' "${SENDER_MODEL_NAME_OR_PATH}" >&2
fi

ARGS=(
  --input_path "${INPUT_PATH}"
  --sender_model_name_or_path "${SENDER_MODEL_NAME_OR_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --sender_layer_indices "${SENDER_LAYER_INDICES:-18,22,26,30}"
  --max_sender_input_length "${MAX_SENDER_INPUT_LENGTH:-4096}"
  --device "${DEVICE:-auto}"
)

if [[ -n "${MAX_SAMPLES:-}" ]]; then
  ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

if [[ "${OVERWRITE:-0}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/data/packet_cache.py" "${ARGS[@]}"
