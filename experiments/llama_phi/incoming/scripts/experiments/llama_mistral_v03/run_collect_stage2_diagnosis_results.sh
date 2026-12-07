#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXPERIMENT_PREFIX="${1:-${EXPERIMENT_PREFIX:-llama_mistral_v03_stage2_diag}}"
DIAGNOSIS_RESULTS_ROOT="${DIAGNOSIS_RESULTS_ROOT:-${PROJECT_ROOT}/artifacts/results/diagnosis/${EXPERIMENT_PREFIX}}"
DIAGNOSIS_CHECKPOINT_ROOT="${DIAGNOSIS_CHECKPOINT_ROOT:-${PROJECT_ROOT}/artifacts/checkpoints/train/${EXPERIMENT_PREFIX}}"
MANIFEST_PATH="${MANIFEST_PATH:-${DIAGNOSIS_RESULTS_ROOT}/manifest.csv}"
OUTPUT_PREFIX="${2:-${DIAGNOSIS_RESULTS_ROOT}/diagnosis_summary}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

ARGS=(
  --results_root "${DIAGNOSIS_RESULTS_ROOT}"
  --checkpoint_root "${DIAGNOSIS_CHECKPOINT_ROOT}"
  --manifest_path "${MANIFEST_PATH}"
  --output_prefix "${OUTPUT_PREFIX}"
)

if [[ "${INCLUDE_EXTRA_PATHS:-0}" == "1" ]]; then
  ARGS+=(--include_extra_paths)
fi

run_or_echo "${PYTHON_EXEC}" \
  "${PROJECT_ROOT}/cpmb/src/cpmb/analysis/collect_diagnosis_results.py" \
  "${ARGS[@]}"
