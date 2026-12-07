#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
TEACHER_MODEL_NAME_OR_PATH="${3:-${RECEIVER_MODEL_NAME_OR_PATH}}"
EXPERIMENT_NAME="${4:-llama_mistral_v03_ce_kd}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"
require_non_empty_arg "${TEACHER_MODEL_NAME_OR_PATH}" "teacher_model_name_or_path"

"${SCRIPT_DIR}/build_sender_cache.sh" train "${SENDER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/build_sender_cache.sh" validation "${SENDER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/build_sender_cache.sh" test "${SENDER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/build_teacher_cache.sh" train "${TEACHER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/build_teacher_cache.sh" validation "${TEACHER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/build_teacher_cache.sh" test "${TEACHER_MODEL_NAME_OR_PATH}"
"${SCRIPT_DIR}/run_train_ce_kd.sh" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PROJECT_ROOT}/artifacts/checkpoints/train/${EXPERIMENT_NAME}"
"${SCRIPT_DIR}/run_eval_cpmb.sh" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${PROJECT_ROOT}/artifacts/checkpoints/train/${EXPERIMENT_NAME}/checkpoint_best.pt" \
  "${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_NAME}"
