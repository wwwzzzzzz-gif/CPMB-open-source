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

MANIFEST_PATH="${1:-${PROJECT_ROOT}/artifacts/results/manifests/llama_mistral_v03_matrix_manifest.csv}"
OUTPUT_PREFIX="${2:-${PROJECT_ROOT}/artifacts/results/final/llama_mistral_v03_matrix_status}"
EXPORT_PATH="${3:-}"

ARGS=(
  --manifest_path "${MANIFEST_PATH}"
  --output_prefix "${OUTPUT_PREFIX}"
)

if [[ -n "${EXPORT_PATH}" ]]; then
  ARGS+=(--export_path "${EXPORT_PATH}")
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/check_experiment_status.py" "${ARGS[@]}"
