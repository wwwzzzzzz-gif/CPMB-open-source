#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXPERIMENT_PREFIX="${1:-${EXPERIMENT_PREFIX:-llama_mistral_v03}}"
OUTPUT_PREFIX="${2:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}}"

log_lm_v03 "collect_results prefix=${EXPERIMENT_PREFIX} output=${OUTPUT_PREFIX}"

run_or_echo env \
  EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX}" \
  RUN_NAME_CONTAINS="${RUN_NAME_CONTAINS:-}" \
  INCLUDE_TRAIN_RUNS="${INCLUDE_TRAIN_RUNS:-1}" \
  GROUP_BY="${GROUP_BY:-}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_collect_results.sh" \
  "${OUTPUT_PREFIX}" \
  "${PROJECT_ROOT}/artifacts/results" \
  "${PROJECT_ROOT}/artifacts/checkpoints/train"
