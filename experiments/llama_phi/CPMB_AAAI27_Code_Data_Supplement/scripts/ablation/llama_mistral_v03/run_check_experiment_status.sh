#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

EXPERIMENT_PREFIX="${1:-${EXPERIMENT_PREFIX:-llama_mistral_v03_matrix}}"
MANIFEST_PATH="${2:-${PROJECT_ROOT}/artifacts/results/manifests/${EXPERIMENT_PREFIX}_manifest.csv}"
OUTPUT_PREFIX="${3:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}_status}"
EXPORT_PATH="${4:-${PROJECT_ROOT}/artifacts/results/final/${EXPERIMENT_PREFIX}.json}"

log_lm_v03 "check_status prefix=${EXPERIMENT_PREFIX} manifest=${MANIFEST_PATH}"

run_or_echo "${PROJECT_ROOT}/cpmb/scripts/eval/run_check_experiment_status.sh" \
  "${MANIFEST_PATH}" \
  "${OUTPUT_PREFIX}" \
  "${EXPORT_PATH}"
