#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
RUN_SELECTOR="${3:-${DIAGNOSIS_RUNS:-all}}"
EXPERIMENT_PREFIX="${4:-${EXPERIMENT_PREFIX:-llama_mistral_v03_stage2_diag}}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"

DIAGNOSIS_RESULTS_ROOT="${DIAGNOSIS_RESULTS_ROOT:-${PROJECT_ROOT}/artifacts/results/diagnosis/${EXPERIMENT_PREFIX}}"
DIAGNOSIS_CHECKPOINT_ROOT="${DIAGNOSIS_CHECKPOINT_ROOT:-${PROJECT_ROOT}/artifacts/checkpoints/train/${EXPERIMENT_PREFIX}}"
MANIFEST_PATH="${MANIFEST_PATH:-${DIAGNOSIS_RESULTS_ROOT}/manifest.csv}"

BASE_SENDER_PATH="${SENDER_PATH:-${LLAMA_MISTRAL_V03_SENDER_PATH}}"
BASE_READER_PATH="${READER_PATH:-${LLAMA_MISTRAL_V03_READER_PATH}}"
BASE_RECEIVER_LAYERS="${RECEIVER_INJECT_LAYER_INDICES:-${LLAMA_MISTRAL_V03_RECEIVER_LAYERS}}"
BASE_PACKET_LENGTH="${PACKET_LENGTH:-${LLAMA_MISTRAL_V03_PACKET_LENGTH}}"
BASE_PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-${LLAMA_MISTRAL_V03_PACKET_PROJ_DIM}}"
BASE_T_SEL="${T_SEL:-${LLAMA_MISTRAL_V03_T_SEL}}"
BASE_T_CAND="${T_CAND:-${LLAMA_MISTRAL_V03_T_CAND}}"
BASE_KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}"
BASE_KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-linear_warmup}"
BASE_KD_LAMBDA_START="${KD_LAMBDA_START:-0.0}"
BASE_KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}"
BASE_KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-500}"
BASE_BUDGET_WEIGHT="${BUDGET_WEIGHT:-0.1}"
BASE_BUDGET_MODE="${BUDGET_MODE:-gate_mean_packet_rms}"
BASE_BUDGET_GATE_TARGET="${BUDGET_GATE_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_GATE_TARGET}}"
BASE_BUDGET_PACKET_RMS_TARGET="${BUDGET_PACKET_RMS_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_PACKET_RMS_TARGET}}"

if [[ "${DRY_RUN:-0}" != "1" && ( "${APPEND_MANIFEST:-0}" != "1" || ! -f "${MANIFEST_PATH}" ) ]]; then
  mkdir -p "$(dirname "${MANIFEST_PATH}")"
  printf '%s\n' \
    'run_name,objective_type,sender_path,reader_path,packet_length,packet_proj_dim,t_sel,t_cand,receiver_inject_layer_indices,kd_schedule_type,kd_lambda_start,kd_lambda_end,kd_warmup_steps,budget_mode,budget_weight,budget_gate_target,budget_packet_rms_target,checkpoint_dir,checkpoint_path,validation_results_dir,test_results_dir,summary_path,predictions_path' \
    > "${MANIFEST_PATH}"
fi

should_run_diagnosis() {
  local objective_type="$1"
  if [[ "${RUN_SELECTOR}" == "all" ]]; then
    return 0
  fi
  local normalized_selector="${RUN_SELECTOR//,/ }"
  local selected
  for selected in ${normalized_selector}; do
    if [[ "${selected}" == "${objective_type}" ]]; then
      return 0
    fi
  done
  return 1
}

append_diagnosis_manifest_row() {
  local values=("$@")
  local first=1
  local value
  for value in "${values[@]}"; do
    if [[ "${first}" -eq 1 ]]; then
      first=0
    else
      printf ',' >> "${MANIFEST_PATH}"
    fi
    csv_escape "${value}" >> "${MANIFEST_PATH}"
  done
  printf '\n' >> "${MANIFEST_PATH}"
}

resolve_diagnosis_checkpoint_path() {
  local checkpoint_dir="$1"
  local candidate
  for candidate in \
    "${checkpoint_dir}/checkpoint_best.pt" \
    "${checkpoint_dir}/checkpoint_last.pt" \
    "${checkpoint_dir}/checkpoint_final.pt"; do
    if [[ -f "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  printf '%s\n' "${checkpoint_dir}/checkpoint_best.pt"
}

run_diagnosis_case() {
  local objective_type="$1"
  local packet_length="$2"
  local packet_proj_dim="$3"
  local t_sel="$4"
  local t_cand="$5"
  local kd_weight="$6"
  local kd_schedule_type="$7"
  local kd_lambda_start="$8"
  local kd_lambda_end="$9"
  local kd_warmup_steps="${10}"
  local budget_weight="${11}"
  local budget_mode="${12}"

  if ! should_run_diagnosis "${objective_type}"; then
    return 0
  fi

  local seed
  for seed in ${LLAMA_MISTRAL_V03_SEEDS}; do
    local run_name
    local checkpoint_dir
    local validation_results_dir
    local test_results_dir
    local predictions_path
    local summary_path
    local checkpoint_path
    run_name="$(normalize_run_name "${EXPERIMENT_PREFIX}_${objective_type}" "${seed}")"
    checkpoint_dir="${DIAGNOSIS_CHECKPOINT_ROOT}/${run_name}"
    validation_results_dir="${DIAGNOSIS_RESULTS_ROOT}/${run_name}/validation"
    test_results_dir="${DIAGNOSIS_RESULTS_ROOT}/${run_name}"
    predictions_path="${test_results_dir}/predictions.jsonl"
    summary_path="${test_results_dir}/summary.json"

    log_lm_v03 "stage2 diagnosis run=${run_name} objective=${objective_type}"

    if [[ "${EVAL_ONLY:-0}" != "1" ]]; then
      run_or_echo env \
        SEED="${seed}" \
        EXPERIMENT_NAME="${run_name}" \
        SENDER_PATH="${BASE_SENDER_PATH}" \
        READER_PATH="${BASE_READER_PATH}" \
        RECEIVER_INJECT_LAYER_INDICES="${BASE_RECEIVER_LAYERS}" \
        PACKET_LENGTH="${packet_length}" \
        PACKET_PROJ_DIM="${packet_proj_dim}" \
        T_SEL="${t_sel}" \
        T_CAND="${t_cand}" \
        KD_WEIGHT="${kd_weight}" \
        KD_SCHEDULE_TYPE="${kd_schedule_type}" \
        KD_LAMBDA_START="${kd_lambda_start}" \
        KD_LAMBDA_END="${kd_lambda_end}" \
        KD_WARMUP_STEPS="${kd_warmup_steps}" \
        BUDGET_WEIGHT="${budget_weight}" \
        BUDGET_MODE="${budget_mode}" \
        BUDGET_GATE_TARGET="${BASE_BUDGET_GATE_TARGET}" \
        BUDGET_PACKET_RMS_TARGET="${BASE_BUDGET_PACKET_RMS_TARGET}" \
        VALIDATION_RESULTS_DIR="${validation_results_dir}" \
        "${SCRIPT_DIR}/run_train_ce_kd.sh" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_dir}"
    fi

    checkpoint_path="$(resolve_diagnosis_checkpoint_path "${checkpoint_dir}")"
    if [[ "${TRAIN_ONLY:-0}" != "1" ]]; then
      run_or_echo env \
        SEED="${seed}" \
        EXPERIMENT_NAME="${run_name}" \
        SENDER_PATH="${BASE_SENDER_PATH}" \
        READER_PATH="${BASE_READER_PATH}" \
        RECEIVER_INJECT_LAYER_INDICES="${BASE_RECEIVER_LAYERS}" \
        PACKET_LENGTH="${packet_length}" \
        PACKET_PROJ_DIM="${packet_proj_dim}" \
        T_SEL="${t_sel}" \
        T_CAND="${t_cand}" \
        KD_WEIGHT="${kd_weight}" \
        KD_SCHEDULE_TYPE="${kd_schedule_type}" \
        KD_LAMBDA_START="${kd_lambda_start}" \
        KD_LAMBDA_END="${kd_lambda_end}" \
        KD_WARMUP_STEPS="${kd_warmup_steps}" \
        BUDGET_WEIGHT="${budget_weight}" \
        BUDGET_MODE="${budget_mode}" \
        BUDGET_GATE_TARGET="${BASE_BUDGET_GATE_TARGET}" \
        BUDGET_PACKET_RMS_TARGET="${BASE_BUDGET_PACKET_RMS_TARGET}" \
        PREDICTIONS_PATH="${predictions_path}" \
        SUMMARY_PATH="${summary_path}" \
        "${SCRIPT_DIR}/run_eval_cpmb.sh" \
        "${SENDER_MODEL_NAME_OR_PATH}" \
        "${RECEIVER_MODEL_NAME_OR_PATH}" \
        "${checkpoint_path}" \
        "${test_results_dir}"
    fi

    if [[ "${DRY_RUN:-0}" != "1" ]]; then
      append_diagnosis_manifest_row \
        "${run_name}" \
        "${objective_type}" \
        "${BASE_SENDER_PATH}" \
        "${BASE_READER_PATH}" \
        "${packet_length}" \
        "${packet_proj_dim}" \
        "${t_sel}" \
        "${t_cand}" \
        "${BASE_RECEIVER_LAYERS}" \
        "${kd_schedule_type}" \
        "${kd_lambda_start}" \
        "${kd_lambda_end}" \
        "${kd_warmup_steps}" \
        "${budget_mode}" \
        "${budget_weight}" \
        "${BASE_BUDGET_GATE_TARGET}" \
        "${BASE_BUDGET_PACKET_RMS_TARGET}" \
        "${checkpoint_dir}" \
        "${checkpoint_path}" \
        "${validation_results_dir}" \
        "${test_results_dir}" \
        "${summary_path}" \
        "${predictions_path}"
    fi
  done
}

run_diagnosis_case \
  "baseline" \
  "${BASE_PACKET_LENGTH}" \
  "${BASE_PACKET_PROJ_DIM}" \
  "${BASE_T_SEL}" \
  "${BASE_T_CAND}" \
  "${BASE_KD_WEIGHT}" \
  "${BASE_KD_SCHEDULE_TYPE}" \
  "${BASE_KD_LAMBDA_START}" \
  "${BASE_KD_LAMBDA_END}" \
  "${BASE_KD_WARMUP_STEPS}" \
  "${BASE_BUDGET_WEIGHT}" \
  "${BASE_BUDGET_MODE}"

run_diagnosis_case \
  "ce_only" \
  "${BASE_PACKET_LENGTH}" \
  "${BASE_PACKET_PROJ_DIM}" \
  "${BASE_T_SEL}" \
  "${BASE_T_CAND}" \
  "0.0" \
  "static" \
  "0.0" \
  "0.0" \
  "0" \
  "0.0" \
  "off"

run_diagnosis_case \
  "budget_off" \
  "${BASE_PACKET_LENGTH}" \
  "${BASE_PACKET_PROJ_DIM}" \
  "${BASE_T_SEL}" \
  "${BASE_T_CAND}" \
  "${BASE_KD_WEIGHT}" \
  "${BASE_KD_SCHEDULE_TYPE}" \
  "${BASE_KD_LAMBDA_START}" \
  "${BASE_KD_LAMBDA_END}" \
  "${BASE_KD_WARMUP_STEPS}" \
  "0.0" \
  "off"

run_diagnosis_case \
  "capacity_up_1" \
  "${CAPACITY_UP_PACKET_LENGTH:-64}" \
  "${CAPACITY_UP_PACKET_PROJ_DIM:-256}" \
  "${CAPACITY_UP_T_SEL:-256}" \
  "${CAPACITY_UP_T_CAND:-384}" \
  "${BASE_KD_WEIGHT}" \
  "${BASE_KD_SCHEDULE_TYPE}" \
  "${BASE_KD_LAMBDA_START}" \
  "${BASE_KD_LAMBDA_END}" \
  "${BASE_KD_WARMUP_STEPS}" \
  "${BASE_BUDGET_WEIGHT}" \
  "${BASE_BUDGET_MODE}"

log_lm_v03 "stage2 diagnosis manifest=${MANIFEST_PATH}"
log_lm_v03 "stage2 diagnosis results_root=${DIAGNOSIS_RESULTS_ROOT}"
