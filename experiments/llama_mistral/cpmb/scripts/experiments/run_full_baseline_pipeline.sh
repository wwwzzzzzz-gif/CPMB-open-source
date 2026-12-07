#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

log() {
  printf '[run_full_baseline_pipeline.sh] %s\n' "$*"
}

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

MODEL_NAME_OR_PATH="${1:-}"
EXPERIMENT_PREFIX="${2:-baseline}"

if [[ -z "${MODEL_NAME_OR_PATH}" ]]; then
  printf 'usage: %s <model_name_or_path> [experiment_prefix]\n' "$0" >&2
  exit 1
fi

INPUT_PATH="${INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl}"

TEXT_COMM_OUTPUT_DIR="${TEXT_COMM_OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_PREFIX}_text_comm}"
NO_COMM_OUTPUT_DIR="${NO_COMM_OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_PREFIX}_no_comm}"

log "running text communication baseline"
EXPERIMENT_NAME="${EXPERIMENT_PREFIX}_text_comm" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_baseline_eval.sh" \
  text_comm \
  "${INPUT_PATH}" \
  "${MODEL_NAME_OR_PATH}" \
  "${TEXT_COMM_OUTPUT_DIR}/predictions.jsonl" \
  "${TEXT_COMM_OUTPUT_DIR}/predictions_summary.json"

log "running no-communication baseline"
EXPERIMENT_NAME="${EXPERIMENT_PREFIX}_no_comm" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_baseline_eval.sh" \
  no_comm \
  "${INPUT_PATH}" \
  "${MODEL_NAME_OR_PATH}" \
  "${NO_COMM_OUTPUT_DIR}/predictions.jsonl" \
  "${NO_COMM_OUTPUT_DIR}/predictions_summary.json"

log "done"
