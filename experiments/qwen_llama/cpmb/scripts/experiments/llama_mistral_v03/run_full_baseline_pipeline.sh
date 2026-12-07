#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

RECEIVER_MODEL_NAME_OR_PATH="${1:-}"
EXPERIMENT_PREFIX="${2:-llama_mistral_v03}"

require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"

"${SCRIPT_DIR}/run_eval_text_comm.sh" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_PREFIX}_text_comm"
"${SCRIPT_DIR}/run_eval_no_comm.sh" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_PREFIX}_no_comm"
