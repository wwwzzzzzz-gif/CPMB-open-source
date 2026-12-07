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

OUTPUT_PREFIX="${1:-${PROJECT_ROOT}/artifacts/results/final/summary_bundle}"
shift || true

ARGS=(
  --output_prefix "${OUTPUT_PREFIX}"
)

if [[ "${NO_RECURSIVE:-0}" == "1" ]]; then
  ARGS+=(--no_recursive)
else
  ARGS+=(--recursive)
fi

if [[ "${INCLUDE_TRAIN_RUNS:-0}" == "1" ]]; then
  ARGS+=(--include_train_runs)
fi

if [[ -n "${RUN_NAME_CONTAINS:-}" ]]; then
  ARGS+=(--run_name_contains "${RUN_NAME_CONTAINS}")
fi

if [[ -n "${EXPERIMENT_PREFIX:-}" ]]; then
  ARGS+=(--experiment_prefix "${EXPERIMENT_PREFIX}")
fi

if [[ -n "${GROUP_BY:-}" ]]; then
  ARGS+=(--group_by "${GROUP_BY}")
fi

if [[ $# -gt 0 ]]; then
  ARGS+=(--input_roots "$@")
else
  ARGS+=(--input_roots
    "${PROJECT_ROOT}/artifacts/results"
    "${PROJECT_ROOT}/artifacts/checkpoints/train"
  )
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/summarize_results.py" "${ARGS[@]}"
