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

BASELINE_KIND="${1:-text_comm}"
INPUT_PATH="${2:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl}"
MODEL_NAME_OR_PATH="${3:-}"
OUTPUT_PATH="${4:-${PROJECT_ROOT}/artifacts/results/test/baseline_${BASELINE_KIND}/predictions.jsonl}"
SUMMARY_OUTPUT_PATH="${5:-${PROJECT_ROOT}/artifacts/results/test/baseline_${BASELINE_KIND}/predictions_summary.json}"

if [[ -z "${MODEL_NAME_OR_PATH}" ]]; then
  printf 'model_name_or_path is required.\n' >&2
  exit 1
fi

if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${MODEL_NAME_OR_PATH}" ]]; then
  printf '[run_baseline_eval.sh] offline mode is enabled; baseline model is not a local path: %s\n' "${MODEL_NAME_OR_PATH}" >&2
fi

ARGS=(
  --baseline_kind "${BASELINE_KIND}"
  --experiment_name "${EXPERIMENT_NAME:-baseline_${BASELINE_KIND}}"
  --seed "${SEED:-42}"
  --input_path "${INPUT_PATH}"
  --model_name_or_path "${MODEL_NAME_OR_PATH}"
  --output_path "${OUTPUT_PATH}"
  --summary_output_path "${SUMMARY_OUTPUT_PATH}"
  --device "${DEVICE:-auto}"
  --baseline_max_input_length "${BASELINE_MAX_INPUT_LENGTH:-${MAX_INPUT_LENGTH:-2048}}"
  --max_new_tokens "${MAX_NEW_TOKENS:-64}"
)

if [[ -n "${MAX_SAMPLES:-}" ]]; then
  ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/eval_baseline.py" "${ARGS[@]}"
