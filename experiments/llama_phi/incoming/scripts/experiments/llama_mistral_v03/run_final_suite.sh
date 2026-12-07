#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXPERIMENT_PREFIX="${1:-${EXPERIMENT_PREFIX:-llama_mistral_v03_matrix}}"
COLLECT_OUTPUT_PREFIX="${2:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}}"
TABLE_OUTPUT_DIR="${3:-${COLLECT_OUTPUT_PREFIX}_tables}"
PLOT_OUTPUT_DIR="${4:-${COLLECT_OUTPUT_PREFIX}_plots}"
STATUS_OUTPUT_PREFIX="${5:-${COLLECT_OUTPUT_PREFIX}_status}"
MANIFEST_PATH="${MANIFEST_PATH:-${PROJECT_ROOT}/artifacts/results/manifests/${EXPERIMENT_PREFIX}_manifest.csv}"

log_lm_v03 "final_suite prefix=${EXPERIMENT_PREFIX}"

run_or_echo "${SCRIPT_DIR}/run_collect_results.sh" \
  "${EXPERIMENT_PREFIX}" \
  "${COLLECT_OUTPUT_PREFIX}"

run_or_echo "${SCRIPT_DIR}/run_slice_tables.sh" \
  "${EXPERIMENT_PREFIX}" \
  "${COLLECT_OUTPUT_PREFIX}_aggregated.json" \
  "${TABLE_OUTPUT_DIR}"

run_or_echo "${SCRIPT_DIR}/run_plot_results.sh" \
  "${EXPERIMENT_PREFIX}" \
  "${COLLECT_OUTPUT_PREFIX}_aggregated.json" \
  "${PLOT_OUTPUT_DIR}"

run_or_echo "${SCRIPT_DIR}/run_check_experiment_status.sh" \
  "${EXPERIMENT_PREFIX}" \
  "${MANIFEST_PATH}" \
  "${STATUS_OUTPUT_PREFIX}" \
  "${COLLECT_OUTPUT_PREFIX}.json"
