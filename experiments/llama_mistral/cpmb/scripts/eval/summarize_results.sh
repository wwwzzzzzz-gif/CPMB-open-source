#!/usr/bin/env bash

set -euo pipefail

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

CE_SUMMARY_PATH="${CE_SUMMARY_PATH:-${PROJECT_ROOT}/artifacts/results/test/cpmb_ce/predictions_summary.json}"
CE_KD_SUMMARY_PATH="${CE_KD_SUMMARY_PATH:-${PROJECT_ROOT}/artifacts/results/test/cpmb_ce_kd/predictions_summary.json}"
TEXT_COMM_SUMMARY_PATH="${TEXT_COMM_SUMMARY_PATH:-${PROJECT_ROOT}/artifacts/results/test/baseline_text_comm/predictions_summary.json}"
NO_COMM_SUMMARY_PATH="${NO_COMM_SUMMARY_PATH:-${PROJECT_ROOT}/artifacts/results/test/baseline_no_comm/predictions_summary.json}"
OUTPUT_JSON="${1:-${PROJECT_ROOT}/artifacts/results/final/summary_bundle.json}"
OUTPUT_CSV="${2:-${PROJECT_ROOT}/artifacts/results/final/summary_bundle.csv}"

SUMMARY_PATHS=()
for summary_path in \
  "${CE_SUMMARY_PATH}" \
  "${CE_KD_SUMMARY_PATH}" \
  "${TEXT_COMM_SUMMARY_PATH}" \
  "${NO_COMM_SUMMARY_PATH}"; do
  if [[ -f "${summary_path}" ]]; then
    SUMMARY_PATHS+=("${summary_path}")
  fi
done

if [[ ${#SUMMARY_PATHS[@]} -eq 0 ]]; then
  printf 'no summary files were found; set CE_SUMMARY_PATH/CE_KD_SUMMARY_PATH/TEXT_COMM_SUMMARY_PATH/NO_COMM_SUMMARY_PATH.\n' >&2
  exit 1
fi

ARGS=(
  --summary_paths "${SUMMARY_PATHS[@]}"
  --output_json "${OUTPUT_JSON}"
  --output_csv "${OUTPUT_CSV}"
)

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/summarize_results.py" "${ARGS[@]}"
