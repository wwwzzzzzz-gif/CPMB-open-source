#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
TEACHER_MODEL_NAME_OR_PATH="${3:-${RECEIVER_MODEL_NAME_OR_PATH}}"
EXPERIMENT_PREFIX="${4:-llama_mistral_v03_matrix}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"
require_non_empty_arg "${TEACHER_MODEL_NAME_OR_PATH}" "teacher_model_name_or_path"

OBJECTIVE_VARIANTS="${OBJECTIVE_VARIANTS:-ce ce_kd_static ce_kd_schedule ce_kd_budget}"
PATH_VARIANTS="${PATH_VARIANTS:-simplified final_v2_legacy final_v2_final_v2}"
PACKET_LENGTHS="${PACKET_LENGTHS:-16 32 64}"
CONTEXT_LENGTHS="${CONTEXT_LENGTHS:-4096 8192 16384}"
SEED_LIST="${SEEDS:-${LLAMA_MISTRAL_V03_SEEDS}}"
INCLUDE_BASELINES="${INCLUDE_BASELINES:-0}"
SKIP_CACHE_BUILD="${SKIP_CACHE_BUILD:-0}"
TRAIN_ONLY="${TRAIN_ONLY:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"

MANIFEST_DIR="${PROJECT_ROOT}/artifacts/results/manifests"
MANIFEST_PATH="${MANIFEST_PATH:-${MANIFEST_DIR}/${EXPERIMENT_PREFIX}_manifest.csv}"
initialize_matrix_manifest "${MANIFEST_PATH}"

need_teacher_cache=0
for objective_variant in ${OBJECTIVE_VARIANTS}; do
  if objective_requires_teacher_cache "${objective_variant}"; then
    need_teacher_cache=1
    break
  fi
done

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

  if [[ "${SKIP_CACHE_BUILD}" != "1" ]]; then
    log_lm_v03 "matrix prepare context=${context_length}"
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

    if [[ "${need_teacher_cache}" == "1" ]]; then
      run_or_echo env \
        TRAIN_INPUT_PATH="${train_input_path}" \
        TRAIN_TEACHER_CACHE_DIR="${train_teacher_cache_dir}" \
        TEACHER_MAX_INPUT_LENGTH="${context_length}" \
        "${SCRIPT_DIR}/build_teacher_cache.sh" train "${TEACHER_MODEL_NAME_OR_PATH}"
      run_or_echo env \
        VALIDATION_INPUT_PATH="${validation_input_path}" \
        VALIDATION_TEACHER_CACHE_DIR="${validation_teacher_cache_dir}" \
        TEACHER_MAX_INPUT_LENGTH="${context_length}" \
        "${SCRIPT_DIR}/build_teacher_cache.sh" validation "${TEACHER_MODEL_NAME_OR_PATH}"
      run_or_echo env \
        TEST_INPUT_PATH="${test_input_path}" \
        TEST_TEACHER_CACHE_DIR="${test_teacher_cache_dir}" \
        TEACHER_MAX_INPUT_LENGTH="${context_length}" \
        "${SCRIPT_DIR}/build_teacher_cache.sh" test "${TEACHER_MODEL_NAME_OR_PATH}"
    fi
  fi

  for path_variant in ${PATH_VARIANTS}; do
    sender_path="$(resolve_path_variant_sender_path "${path_variant}")"
    reader_path="$(resolve_path_variant_reader_path "${path_variant}")"
    for objective_variant in ${OBJECTIVE_VARIANTS}; do
      for packet_length in ${PACKET_LENGTHS}; do
        experiment_group="${EXPERIMENT_PREFIX}_${objective_variant}_${path_variant}_ms${packet_length}_tc${context_tag}"
        for seed in ${SEED_LIST}; do
          run_name="$(normalize_run_name "${experiment_group}" "${seed}")"
          checkpoint_dir="${PROJECT_ROOT}/artifacts/checkpoints/train/${run_name}"
          checkpoint_path="${checkpoint_dir}/checkpoint_best.pt"
          results_dir="${PROJECT_ROOT}/artifacts/results/test/${run_name}"
          summary_path="${results_dir}/summary.json"
          append_matrix_manifest_row \
            "${MANIFEST_PATH}" \
            "${experiment_group}" \
            "${run_name}" \
            "cpmb_eval" \
            "${objective_variant}" \
            "${path_variant}" \
            "${sender_path}" \
            "${reader_path}" \
            "${packet_length}" \
            "${context_length}" \
            "${seed}" \
            "${checkpoint_dir}" \
            "${checkpoint_path}" \
            "${results_dir}" \
            "${summary_path}"
          log_lm_v03 "matrix run=${run_name}"
          if [[ "${EVAL_ONLY}" != "1" ]]; then
            (
              export SEED="${seed}"
              export EXPERIMENT_NAME="${run_name}"
              export SENDER_PATH="${sender_path}"
              export READER_PATH="${reader_path}"
              export PACKET_LENGTH="${packet_length}"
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
              run_cpmb_objective_train "${objective_variant}" \
                "${SENDER_MODEL_NAME_OR_PATH}" \
                "${RECEIVER_MODEL_NAME_OR_PATH}" \
                "${checkpoint_dir}"
            )
          fi
          if [[ "${TRAIN_ONLY}" != "1" ]]; then
            (
              export SEED="${seed}"
              export EXPERIMENT_NAME="${run_name}"
              export SENDER_PATH="${sender_path}"
              export READER_PATH="${reader_path}"
              export PACKET_LENGTH="${packet_length}"
              export TEST_INPUT_PATH="${test_input_path}"
              export TEST_SENDER_CACHE_DIR="${test_sender_cache_dir}"
              export TEST_TEACHER_CACHE_DIR="${test_teacher_cache_dir}"
              export STUDENT_MAX_SENDER_INPUT_LENGTH="${context_length}"
              export TEACHER_MAX_INPUT_LENGTH="${context_length}"
              run_cpmb_objective_eval "${objective_variant}" \
                "${SENDER_MODEL_NAME_OR_PATH}" \
                "${RECEIVER_MODEL_NAME_OR_PATH}" \
                "${checkpoint_path}" \
                "${results_dir}"
            )
          fi
        done
      done
    done
  done

  if [[ "${INCLUDE_BASELINES}" == "1" ]]; then
    for baseline_kind in text_comm no_comm; do
      experiment_group="${EXPERIMENT_PREFIX}_${baseline_kind}_tc${context_tag}"
      for seed in ${SEED_LIST}; do
        run_name="$(normalize_run_name "${experiment_group}" "${seed}")"
        results_dir="${PROJECT_ROOT}/artifacts/results/test/${run_name}"
        summary_path="${results_dir}/summary.json"
        append_matrix_manifest_row \
          "${MANIFEST_PATH}" \
          "${experiment_group}" \
          "${run_name}" \
          "baseline_eval" \
          "baseline" \
          "${baseline_kind}" \
          "" \
          "" \
          "" \
          "${context_length}" \
          "${seed}" \
          "" \
          "" \
          "${results_dir}" \
          "${summary_path}"
        if [[ "${TRAIN_ONLY}" == "1" ]]; then
          continue
        fi
        if [[ "${baseline_kind}" == "text_comm" ]]; then
          run_or_echo env \
            SEED="${seed}" \
            EXPERIMENT_NAME="${run_name}" \
            TEST_INPUT_PATH="${test_input_path}" \
            BASELINE_MAX_INPUT_LENGTH="${context_length}" \
            "${SCRIPT_DIR}/run_eval_text_comm.sh" \
            "${RECEIVER_MODEL_NAME_OR_PATH}" \
            "${results_dir}"
        else
          run_or_echo env \
            SEED="${seed}" \
            EXPERIMENT_NAME="${run_name}" \
            TEST_INPUT_PATH="${test_input_path}" \
            "${SCRIPT_DIR}/run_eval_no_comm.sh" \
            "${RECEIVER_MODEL_NAME_OR_PATH}" \
            "${results_dir}"
        fi
      done
    done
  fi
done

log_lm_v03 "matrix manifest=${MANIFEST_PATH}"
