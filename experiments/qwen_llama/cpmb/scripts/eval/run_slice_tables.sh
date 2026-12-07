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

INPUT_PATH="${1:-${PROJECT_ROOT}/artifacts/results/final/summary_bundle_aggregated.json}"
OUTPUT_DIR="${2:-${PROJECT_ROOT}/artifacts/results/final/tables}"

ARGS=(
  --input_path "${INPUT_PATH}"
  --output_dir "${OUTPUT_DIR}"
)

if [[ -n "${TABLES:-}" ]]; then
  ARGS+=(--tables "${TABLES}")
fi

if [[ -n "${SPLIT:-}" ]]; then
  ARGS+=(--split "${SPLIT}")
fi

if [[ -n "${PREFER_CONTEXT_LENGTH:-}" ]]; then
  ARGS+=(--prefer_context_length "${PREFER_CONTEXT_LENGTH}")
fi

if [[ -n "${PREFER_PACKET_LENGTH:-}" ]]; then
  ARGS+=(--prefer_packet_length "${PREFER_PACKET_LENGTH}")
fi

if [[ -n "${PREFER_METHOD_LABEL:-}" ]]; then
  ARGS+=(--prefer_method_label "${PREFER_METHOD_LABEL}")
fi

if [[ -n "${PREFER_OBJECTIVE_LABEL:-}" ]]; then
  ARGS+=(--prefer_objective_label "${PREFER_OBJECTIVE_LABEL}")
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/slice_tables.py" "${ARGS[@]}"
