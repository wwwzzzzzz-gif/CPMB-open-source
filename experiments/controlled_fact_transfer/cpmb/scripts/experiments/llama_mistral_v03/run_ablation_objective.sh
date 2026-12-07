#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
EXPERIMENT_PREFIX="${3:-llama_mistral_v03_objective}"
OBJECTIVE_VARIANTS="${OBJECTIVE_VARIANTS:-ce ce_kd_static ce_kd_schedule ce_kd_budget}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"

run_or_echo "${SCRIPT_DIR}/build_sender_cache.sh" train "${SENDER_MODEL_NAME_OR_PATH}"
run_or_echo "${SCRIPT_DIR}/build_sender_cache.sh" validation "${SENDER_MODEL_NAME_OR_PATH}"
run_or_echo "${SCRIPT_DIR}/build_sender_cache.sh" test "${SENDER_MODEL_NAME_OR_PATH}"
run_or_echo "${SCRIPT_DIR}/build_teacher_cache.sh" train "${RECEIVER_MODEL_NAME_OR_PATH}"
run_or_echo "${SCRIPT_DIR}/build_teacher_cache.sh" validation "${RECEIVER_MODEL_NAME_OR_PATH}"
run_or_echo "${SCRIPT_DIR}/build_teacher_cache.sh" test "${RECEIVER_MODEL_NAME_OR_PATH}"

for objective_variant in ${OBJECTIVE_VARIANTS}; do
  for seed in ${LLAMA_MISTRAL_V03_SEEDS}; do
    run_name="$(normalize_run_name "${EXPERIMENT_PREFIX}_${objective_variant}" "${seed}")"
    checkpoint_dir="${PROJECT_ROOT}/artifacts/checkpoints/train/${run_name}"
    results_dir="${PROJECT_ROOT}/artifacts/results/test/${run_name}"
    log_lm_v03 "ablation objective run=${run_name}"
    (
      export SEED="${seed}"
      export EXPERIMENT_NAME="${run_name}"
      run_cpmb_objective_train "${objective_variant}" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_dir}"
    )
    (
      export SEED="${seed}"
      export EXPERIMENT_NAME="${run_name}"
      run_cpmb_objective_eval "${objective_variant}" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_dir}/checkpoint_best.pt" \
        "${results_dir}"
    )
  done
done
