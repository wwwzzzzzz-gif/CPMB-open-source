#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

RECEIVER_MODEL_NAME_OR_PATH="${1:-}"
OUTPUT_DIR="${2:-${PROJECT_ROOT}/artifacts/results/test/llama_mistral_v03_no_comm}"

require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"

TEST_INPUT_PATH="${TEST_INPUT_PATH:-$(resolve_split_input_path test)}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-${OUTPUT_DIR}/predictions.jsonl}"
SUMMARY_PATH="${SUMMARY_PATH:-${OUTPUT_DIR}/summary.json}"

log_lm_v03 "run_eval_no_comm output=${OUTPUT_DIR}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-$(basename "${OUTPUT_DIR}")}" \
SEED="${SEED:-${LLAMA_MISTRAL_V03_SEED}}" \
MAX_NEW_TOKENS="${LLAMA_MISTRAL_V03_MAX_EVAL_NEW_TOKENS}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_baseline_eval.sh" \
  no_comm \
  "${TEST_INPUT_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PREDICTIONS_PATH}" \
  "${SUMMARY_PATH}"
