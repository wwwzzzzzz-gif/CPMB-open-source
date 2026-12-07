#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
OBJECTIVE_VARIANT="${3:-${OBJECTIVE_VARIANT:-ce_kd_static}}"
EXPERIMENT_PREFIX="${4:-llama_mistral_v03_context}"
CONTEXT_LENGTHS="${CONTEXT_LENGTHS:-4096 8192 16384}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"

for context_length in ${CONTEXT_LENGTHS}; do
  context_tag="$(format_context_tag "${context_length}")"
  train_input_path="$(resolve_context_split_input_path train "${context_length}")"
  validation_input_path="$(resolve_context_split_input_path validation "${context_length}")"
  test_input_path="$(resolve_context_split_input_path test "${context_length}")"
  train_sender_cache_dir="$(resolve_context_sender_cache_dir train "${context_length}")"
  validation_sender_cache_dir="$(resolve_context_sender_cache_dir validation "${context_length}")"
  test_sender_cache_dir="$(resolve_context_sender_cache_dir test "${context_length}")"
  train_teacher_cache_dir="$(resolve_context_teacher_cache_dir train "${context_length}")"
  validation_teacher_cache_dir="$(resolve_context_teacher_cache_dir validation "${context_length}")"
  test_teacher_cache_dir="$(resolve_context_teacher_cache_dir test "${context_length}")"

  log_lm_v03 "ablation context prepare context=${context_length}"
  run_or_echo env \
    TRAIN_INPUT_PATH="${train_input_path}" \
    TRAIN_SENDER_CACHE_DIR="${train_sender_cache_dir}" \
    STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}" \
    "${SCRIPT_DIR}/build_sender_cache.sh" train "${SENDER_MODEL_NAME_OR_PATH}"
  run_or_echo env \
    VALIDATION_INPUT_PATH="${validation_input_path}" \
    VALIDATION_SENDER_CACHE_DIR="${validation_sender_cache_dir}" \
    STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}" \
    "${SCRIPT_DIR}/build_sender_cache.sh" validation "${SENDER_MODEL_NAME_OR_PATH}"
  run_or_echo env \
    TEST_INPUT_PATH="${test_input_path}" \
    TEST_SENDER_CACHE_DIR="${test_sender_cache_dir}" \
    STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}" \
    "${SCRIPT_DIR}/build_sender_cache.sh" test "${SENDER_MODEL_NAME_OR_PATH}"

  if [[ "${OBJECTIVE_VARIANT}" != "ce" ]]; then
    run_or_echo env \
      TRAIN_INPUT_PATH="${train_input_path}" \
      TRAIN_TEACHER_CACHE_DIR="${train_teacher_cache_dir}" \
      TEACHER_MAX_INPUT_LENGTH="${context_length}" \
      "${SCRIPT_DIR}/build_teacher_cache.sh" train "${RECEIVER_MODEL_NAME_OR_PATH}"
    run_or_echo env \
      VALIDATION_INPUT_PATH="${validation_input_path}" \
      VALIDATION_TEACHER_CACHE_DIR="${validation_teacher_cache_dir}" \
      TEACHER_MAX_INPUT_LENGTH="${context_length}" \
      "${SCRIPT_DIR}/build_teacher_cache.sh" validation "${RECEIVER_MODEL_NAME_OR_PATH}"
    run_or_echo env \
      TEST_INPUT_PATH="${test_input_path}" \
      TEST_TEACHER_CACHE_DIR="${test_teacher_cache_dir}" \
      TEACHER_MAX_INPUT_LENGTH="${context_length}" \
      "${SCRIPT_DIR}/build_teacher_cache.sh" test "${RECEIVER_MODEL_NAME_OR_PATH}"
  fi

  for seed in ${LLAMA_MISTRAL_V03_SEEDS}; do
    run_name="$(normalize_run_name "${EXPERIMENT_PREFIX}_tc${context_tag}" "${seed}")"
    checkpoint_dir="${PROJECT_ROOT}/artifacts/checkpoints/train/${run_name}"
    results_dir="${PROJECT_ROOT}/artifacts/results/test/${run_name}"
    log_lm_v03 "ablation context run=${run_name} objective=${OBJECTIVE_VARIANT}"
    (
      export SEED="${seed}"
      export EXPERIMENT_NAME="${run_name}"
      export TRAIN_INPUT_PATH="${train_input_path}"
      export VALIDATION_INPUT_PATH="${validation_input_path}"
      export TEST_INPUT_PATH="${test_input_path}"
      export TRAIN_SENDER_CACHE_DIR="${train_sender_cache_dir}"
      export VALIDATION_SENDER_CACHE_DIR="${validation_sender_cache_dir}"
      export TEST_SENDER_CACHE_DIR="${test_sender_cache_dir}"
      export TRAIN_TEACHER_CACHE_DIR="${train_teacher_cache_dir}"
      export VALIDATION_TEACHER_CACHE_DIR="${validation_teacher_cache_dir}"
      export TEST_TEACHER_CACHE_DIR="${test_teacher_cache_dir}"
      export STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}"
      export TEACHER_MAX_INPUT_LENGTH="${context_length}"
      run_cpmb_objective_train "${OBJECTIVE_VARIANT}" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_dir}"
    )
    (
      export SEED="${seed}"
      export EXPERIMENT_NAME="${run_name}"
      export TEST_INPUT_PATH="${test_input_path}"
      export TEST_SENDER_CACHE_DIR="${test_sender_cache_dir}"
      export TEST_TEACHER_CACHE_DIR="${test_teacher_cache_dir}"
      export STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}"
      export TEACHER_MAX_INPUT_LENGTH="${context_length}"
      run_cpmb_objective_eval "${OBJECTIVE_VARIANT}" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_dir}/checkpoint_best.pt" \
        "${results_dir}"
    )
  done
done
