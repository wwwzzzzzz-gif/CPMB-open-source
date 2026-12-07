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

CACHE_TYPE="${1:-sender}"
CACHE_DIR="${2:-}"

if [[ -z "${CACHE_DIR}" ]]; then
  printf 'usage: %s <sender|teacher> <cache_dir>\n' "$0" >&2
  exit 1
fi

ARGS=(
  --cache_type "${CACHE_TYPE}"
  --cache_dir "${CACHE_DIR}"
)

if [[ -n "${MAX_FILES:-}" ]]; then
  ARGS+=(--max_files "${MAX_FILES}")
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/data/check_cache_integrity.py" "${ARGS[@]}"
