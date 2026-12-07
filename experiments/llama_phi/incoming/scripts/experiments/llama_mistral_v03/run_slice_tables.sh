#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXPERIMENT_PREFIX="${1:-${EXPERIMENT_PREFIX:-llama_mistral_v03}}"
INPUT_PATH="${2:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}_aggregated.json}"
OUTPUT_DIR="${3:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}_tables}"

log_lm_v03 "slice_tables prefix=${EXPERIMENT_PREFIX} input=${INPUT_PATH} output=${OUTPUT_DIR}"

run_or_echo env \
  TABLES="${TABLES:-}" \
  SPLIT="${SPLIT:-test}" \
  PREFER_CONTEXT_LENGTH="${PREFER_CONTEXT_LENGTH:-16384}" \
  PREFER_PACKET_LENGTH="${PREFER_PACKET_LENGTH:-32}" \
  PREFER_METHOD_LABEL="${PREFER_METHOD_LABEL:-final_v2+final_v2}" \
  PREFER_OBJECTIVE_LABEL="${PREFER_OBJECTIVE_LABEL:-ce_kd_budget}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_slice_tables.sh" \
  "${INPUT_PATH}" \
  "${OUTPUT_DIR}"
