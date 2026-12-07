#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

PYTHON_EXEC="$(resolve_python_exec)"
ARGS=(
  --input_dir "${ARC_DATA_DIR}"
  --output_dir "${ARC_PROCESSED_DIR}"
)

if [[ -n "${SPLITS:-}" ]]; then
  read -r -a SPLIT_ARGS <<< "${SPLITS}"
  ARGS+=(--splits "${SPLIT_ARGS[@]}")
fi

if [[ -n "${MAX_SAMPLES:-}" ]]; then
  ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

if [[ "${OVERWRITE:-1}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  ARGS+=(--dry_run)
fi

log_arc "prepare_data input=${ARC_DATA_DIR} output=${ARC_PROCESSED_DIR} prompt_style=${CPMB_PROMPT_STYLE}"
"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/data/prepare_arc_challenge_fact_hint.py" "${ARGS[@]}"
