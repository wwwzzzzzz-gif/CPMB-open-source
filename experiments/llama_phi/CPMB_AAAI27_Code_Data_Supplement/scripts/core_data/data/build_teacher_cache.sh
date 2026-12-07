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
TEACHER_MODEL_NAME_OR_PATH="${2:-}"
OUTPUT_DIR="${3:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_train}"

if [[ -z "${TEACHER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'teacher_model_name_or_path is required.\n' >&2
  exit 1
fi

if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${TEACHER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[build_teacher_cache.sh] offline mode is enabled; teacher model is not a local path: %s\n' "${TEACHER_MODEL_NAME_OR_PATH}" >&2
fi

ARGS=(
  --input_path "${INPUT_PATH}"
  --teacher_model_name_or_path "${TEACHER_MODEL_NAME_OR_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --device "${DEVICE:-auto}"
  --teacher_max_input_length "${TEACHER_MAX_INPUT_LENGTH:-${MAX_INPUT_LENGTH:-2048}}"
  --top_k "${TOP_K:-64}"
  --teacher_temperature "${TEACHER_TEMPERATURE:-2.0}"
)

if [[ -n "${MAX_SAMPLES:-}" ]]; then
  ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

if [[ "${OVERWRITE:-0}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/train/build_teacher_cache.py" "${ARGS[@]}"
