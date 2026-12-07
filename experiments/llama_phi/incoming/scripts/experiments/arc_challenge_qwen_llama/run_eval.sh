#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

PYTHON_EXEC="$(resolve_python_exec)"
SPLIT="${1:-${SPLIT:-test}}"
CHECKPOINT_PATH="${2:-${CHECKPOINT_PATH:-${ARC_CHECKPOINT_ROOT}/${ARC_EXP_NAME}/checkpoint_final.pt}}"
SENDER_MODEL_NAME_OR_PATH="${3:-${ARC_SENDER_MODEL_PATH}}"
RECEIVER_MODEL_NAME_OR_PATH="${4:-${ARC_RECEIVER_MODEL_PATH}}"
MODE="${MODE:-all}"
INPUT_PATH="${INPUT_PATH:-$(resolve_split_input_path "${SPLIT}")}"
PACKET_CACHE_DIR="${PACKET_CACHE_DIR:-$(resolve_split_sender_cache_dir "${SPLIT}")}"
OUTPUT_DIR="${OUTPUT_DIR:-${ARC_RESULTS_ROOT}/${ARC_EXP_NAME}_${SPLIT}}"

mkdir -p "${OUTPUT_DIR}"

run_mcqa_eval() {
  local mode="$1"
  local output_path="${OUTPUT_DIR}/${mode}_predictions.jsonl"
  local summary_path="${OUTPUT_DIR}/${mode}_summary.json"
  local args=(
    --mode "${mode}"
    --input_path "${INPUT_PATH}"
    --receiver_model_name_or_path "${RECEIVER_MODEL_NAME_OR_PATH}"
    --output_path "${output_path}"
    --summary_output_path "${summary_path}"
    --device "${DEVICE:-auto}"
    --seed "${ARC_SEED}"
  )

  if [[ -n "${MAX_SAMPLES:-}" ]]; then
    args+=(--max_samples "${MAX_SAMPLES}")
  fi

  if [[ "${mode}" == "packet_student" ]]; then
    args+=(
      --sender_model_name_or_path "${SENDER_MODEL_NAME_OR_PATH}"
      --checkpoint_path "${CHECKPOINT_PATH}"
      --packet_cache_dir "${PACKET_CACHE_DIR}"
      --max_receiver_input_length "${ARC_MAX_RECEIVER_INPUT_LENGTH}"
      --max_sender_input_length "${ARC_MAX_SENDER_INPUT_LENGTH}"
      --sender_path "${ARC_SENDER_PATH}"
      --reader_path "${ARC_READER_PATH}"
      --sender_layer_indices "${ARC_SENDER_LAYERS}"
      --receiver_inject_layer_indices "${ARC_RECEIVER_LAYERS}"
      --packet_length "${ARC_PACKET_LENGTH}"
      --packet_proj_dim "${ARC_PACKET_PROJ_DIM}"
      --t_sel "${ARC_T_SEL}"
      --t_cand "${ARC_T_CAND}"
      --candidate_pool_mode "${ARC_CANDIDATE_POOL_MODE}"
      --candidate_pool_start_ratio "${ARC_CANDIDATE_POOL_START_RATIO}"
      --candidate_pool_end_ratio "${ARC_CANDIDATE_POOL_END_RATIO}"
      --selection_window_size "${ARC_WINDOW_SIZE}"
      --selection_per_window_quota "${ARC_PER_WINDOW_QUOTA}"
      --redundancy_radius "${ARC_REDUNDANCY_RADIUS}"
      --tau_red "${ARC_TAU_RED}"
      --lambda_v "${ARC_LAMBDA_V}"
      --lambda_q "${ARC_LAMBDA_Q}"
      --lambda_r "${ARC_LAMBDA_R}"
      --eta_v "${ARC_ETA_V}"
      --eta_k "${ARC_ETA_K}"
      --eta_d "${ARC_ETA_D}"
      --sender_projection_rank "${ARC_SENDER_PROJECTION_RANK}"
      --packet_pooling_mode "${ARC_PACKET_POOLING_MODE}"
      --receiver_projection_rank "${ARC_RECEIVER_PROJECTION_RANK}"
      --receiver_use_token_gate "${ARC_RECEIVER_USE_TOKEN_GATE}"
    )
  elif [[ "${mode}" == "text_teacher" ]]; then
    args+=(--max_input_length "${ARC_BASELINE_MAX_INPUT_LENGTH}")
  else
    args+=(--max_input_length "${ARC_MAX_RECEIVER_INPUT_LENGTH}")
  fi

  log_arc "eval mode=${mode} split=${SPLIT} output=${output_path}"
  CPMB_PROMPT_STYLE="${CPMB_PROMPT_STYLE}" \
    "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/eval_arc_challenge_mcqa.py" "${args[@]}"
}

case "${MODE}" in
  no_comm|text_teacher)
    run_mcqa_eval "${MODE}"
    ;;
  packet_student)
    if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
      printf 'checkpoint does not exist: %s\n' "${CHECKPOINT_PATH}" >&2
      exit 1
    fi
    run_mcqa_eval packet_student
    ;;
  all)
    if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
      printf 'checkpoint does not exist for MODE=all: %s\n' "${CHECKPOINT_PATH}" >&2
      exit 1
    fi
    run_mcqa_eval no_comm
    run_mcqa_eval packet_student
    run_mcqa_eval text_teacher
    "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/compare_arc_challenge_results.py" \
      --no_comm_summary "${OUTPUT_DIR}/no_comm_summary.json" \
      --packet_student_summary "${OUTPUT_DIR}/packet_student_summary.json" \
      --text_teacher_summary "${OUTPUT_DIR}/text_teacher_summary.json" \
      --output_path "${OUTPUT_DIR}/comparison.json"
    ;;
  *)
    printf 'unknown MODE: %s\n' "${MODE}" >&2
    exit 1
    ;;
esac

log_arc "eval outputs written to ${OUTPUT_DIR}"
