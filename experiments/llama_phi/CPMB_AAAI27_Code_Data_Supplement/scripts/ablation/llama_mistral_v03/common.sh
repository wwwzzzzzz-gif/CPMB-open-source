#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

log_lm_v03() {
  printf '[llama_mistral_v03] %s\n' "$*"
}

require_non_empty_arg() {
  local value="$1"
  local name="$2"
  if [[ -z "${value}" ]]; then
    printf '%s is required.\n' "${name}" >&2
    exit 1
  fi
}

resolve_split_input_path() {
  local split="$1"
  case "${split}" in
    train)
      printf '%s\n' "${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc16384.jsonl}"
      ;;
    validation)
      printf '%s\n' "${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc16384.jsonl}"
      ;;
    test)
      printf '%s\n' "${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc16384.jsonl}"
      ;;
    *)
      printf 'unknown split: %s\n' "${split}" >&2
      exit 1
      ;;
  esac
}

resolve_split_sender_cache_dir() {
  local split="$1"
  case "${split}" in
    train)
      printf '%s\n' "${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/llama_mistral_v03/qasper_train}"
      ;;
    validation)
      printf '%s\n' "${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/llama_mistral_v03/qasper_validation}"
      ;;
    test)
      printf '%s\n' "${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/llama_mistral_v03/qasper_test}"
      ;;
    *)
      printf 'unknown split: %s\n' "${split}" >&2
      exit 1
      ;;
  esac
}

resolve_split_teacher_cache_dir() {
  local split="$1"
  case "${split}" in
    train)
      printf '%s\n' "${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/qasper_train}"
      ;;
    validation)
      printf '%s\n' "${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/qasper_validation}"
      ;;
    test)
      printf '%s\n' "${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/qasper_test}"
      ;;
    *)
      printf 'unknown split: %s\n' "${split}" >&2
      exit 1
      ;;
  esac
}

run_or_echo() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

format_context_tag() {
  local context_length="$1"
  if [[ "${context_length}" -ge 1000 ]]; then
    printf '%sk\n' "$((context_length / 1024))"
    return
  fi
  printf '%s\n' "${context_length}"
}

resolve_context_split_input_path() {
  local split="$1"
  local context_length="$2"
  printf '%s\n' "${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_${split}_trunc${context_length}.jsonl"
}

resolve_context_sender_cache_dir() {
  local split="$1"
  local context_length="$2"
  printf '%s\n' "${PROJECT_ROOT}/artifacts/cache/sender_states/llama_mistral_v03_ctx${context_length}/qasper_${split}"
}

resolve_context_teacher_cache_dir() {
  local split="$1"
  local context_length="$2"
  printf '%s\n' "${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03_ctx${context_length}/qasper_${split}"
}

normalize_run_name() {
  local base_name="$1"
  local seed="$2"
  printf '%s_seed%s\n' "${base_name}" "${seed}"
}

normalize_path_variant() {
  local path_variant="$1"
  case "${path_variant}" in
    simplified|simplified:legacy)
      printf 'simplified\n'
      ;;
    final_v2_legacy|final_v2:legacy)
      printf 'final_v2_legacy\n'
      ;;
    final_v2_final_v2|final_v2:final_v2)
      printf 'final_v2_final_v2\n'
      ;;
    *)
      printf 'unknown path_variant: %s\n' "${path_variant}" >&2
      return 1
      ;;
  esac
}

resolve_path_variant_sender_path() {
  local path_variant
  path_variant="$(normalize_path_variant "$1")"
  case "${path_variant}" in
    simplified)
      printf 'simplified\n'
      ;;
    final_v2_legacy|final_v2_final_v2)
      printf 'final_v2\n'
      ;;
    *)
      printf 'unknown path_variant sender path: %s\n' "${path_variant}" >&2
      return 1
      ;;
  esac
}

resolve_path_variant_reader_path() {
  local path_variant
  path_variant="$(normalize_path_variant "$1")"
  case "${path_variant}" in
    simplified|final_v2_legacy)
      printf 'legacy\n'
      ;;
    final_v2_final_v2)
      printf 'final_v2\n'
      ;;
    *)
      printf 'unknown path_variant reader path: %s\n' "${path_variant}" >&2
      return 1
      ;;
  esac
}

objective_requires_teacher_cache() {
  local objective_variant="$1"
  case "${objective_variant}" in
    ce)
      return 1
      ;;
    ce_kd_static|ce_kd_schedule|ce_kd_budget)
      return 0
      ;;
    *)
      printf 'unknown objective_variant: %s\n' "${objective_variant}" >&2
      return 1
      ;;
  esac
}

csv_escape() {
  local value="${1:-}"
  value="${value//\"/\"\"}"
  printf '"%s"' "${value}"
}

initialize_matrix_manifest() {
  local manifest_path="$1"
  mkdir -p "$(dirname "${manifest_path}")"
  printf '%s\n' \
    'experiment_group,run_name,source_kind,objective_variant,path_variant,sender_path,reader_path,packet_length,context_length,seed,checkpoint_dir,checkpoint_path,results_dir,summary_path' \
    > "${manifest_path}"
}

append_matrix_manifest_row() {
  local manifest_path="$1"
  shift
  local values=("$@")
  local first=1
  for value in "${values[@]}"; do
    if [[ "${first}" -eq 1 ]]; then
      first=0
    else
      printf ',' >> "${manifest_path}"
    fi
    csv_escape "${value}" >> "${manifest_path}"
  done
  printf '\n' >> "${manifest_path}"
}

run_cpmb_objective_train() {
  local objective_variant="$1"
  local sender_model_name_or_path="$2"
  local receiver_model_name_or_path="$3"
  local output_dir="$4"
  case "${objective_variant}" in
    ce)
      run_or_echo env \
        KD_WEIGHT="0.0" \
        KD_SCHEDULE_TYPE="static" \
        KD_LAMBDA_START="0.0" \
        KD_LAMBDA_END="0.0" \
        KD_WARMUP_STEPS="0" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_train_ce.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${output_dir}"
      ;;
    ce_kd_static)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-static}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-0}" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_train_ce_kd.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${output_dir}"
      ;;
    ce_kd_schedule)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-linear_warmup}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-0.0}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-500}" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_train_ce_kd.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${output_dir}"
      ;;
    ce_kd_budget)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-linear_warmup}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-0.0}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-500}" \
        BUDGET_WEIGHT="${BUDGET_WEIGHT:-0.1}" \
        BUDGET_MODE="${BUDGET_MODE:-gate_mean_packet_rms}" \
        BUDGET_GATE_TARGET="${BUDGET_GATE_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_GATE_TARGET}}" \
        BUDGET_PACKET_RMS_TARGET="${BUDGET_PACKET_RMS_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_PACKET_RMS_TARGET}}" \
        "${SCRIPT_DIR}/run_train_ce_kd.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${output_dir}"
      ;;
    *)
      printf 'unknown objective_variant: %s\n' "${objective_variant}" >&2
      return 1
      ;;
  esac
}

run_cpmb_objective_eval() {
  local objective_variant="$1"
  local sender_model_name_or_path="$2"
  local receiver_model_name_or_path="$3"
  local checkpoint_path="$4"
  local output_dir="$5"
  case "${objective_variant}" in
    ce)
      run_or_echo env \
        KD_WEIGHT="0.0" \
        KD_SCHEDULE_TYPE="static" \
        KD_LAMBDA_START="0.0" \
        KD_LAMBDA_END="0.0" \
        KD_WARMUP_STEPS="0" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_eval_cpmb.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${checkpoint_path}" \
        "${output_dir}"
      ;;
    ce_kd_static)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-static}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-0}" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_eval_cpmb.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${checkpoint_path}" \
        "${output_dir}"
      ;;
    ce_kd_schedule)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-linear_warmup}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-0.0}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-500}" \
        BUDGET_WEIGHT="0.0" \
        BUDGET_MODE="off" \
        "${SCRIPT_DIR}/run_eval_cpmb.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${checkpoint_path}" \
        "${output_dir}"
      ;;
    ce_kd_budget)
      run_or_echo env \
        KD_WEIGHT="${KD_WEIGHT:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-linear_warmup}" \
        KD_LAMBDA_START="${KD_LAMBDA_START:-0.0}" \
        KD_LAMBDA_END="${KD_LAMBDA_END:-${LLAMA_MISTRAL_V03_KD_LAMBDA_END}}" \
        KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-500}" \
        BUDGET_WEIGHT="${BUDGET_WEIGHT:-0.1}" \
        BUDGET_MODE="${BUDGET_MODE:-gate_mean_packet_rms}" \
        BUDGET_GATE_TARGET="${BUDGET_GATE_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_GATE_TARGET}}" \
        BUDGET_PACKET_RMS_TARGET="${BUDGET_PACKET_RMS_TARGET:-${LLAMA_MISTRAL_V03_BUDGET_PACKET_RMS_TARGET}}" \
        "${SCRIPT_DIR}/run_eval_cpmb.sh" \
        "${sender_model_name_or_path}" \
        "${receiver_model_name_or_path}" \
        "${checkpoint_path}" \
        "${output_dir}"
      ;;
    *)
      printf 'unknown objective_variant: %s\n' "${objective_variant}" >&2
      return 1
      ;;
  esac
}

LLAMA_MISTRAL_V03_SENDER_LAYERS="${SENDER_LAYER_INDICES:-12,16,20,24}"
LLAMA_MISTRAL_V03_RECEIVER_LAYERS="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
LLAMA_MISTRAL_V03_SENDER_PATH="${SENDER_PATH:-final_v2}"
LLAMA_MISTRAL_V03_READER_PATH="${READER_PATH:-final_v2}"
LLAMA_MISTRAL_V03_PACKET_LENGTH="${PACKET_LENGTH:-32}"
LLAMA_MISTRAL_V03_PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
LLAMA_MISTRAL_V03_T_SEL="${T_SEL:-192}"
LLAMA_MISTRAL_V03_T_CAND="${T_CAND:-288}"
LLAMA_MISTRAL_V03_CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
LLAMA_MISTRAL_V03_CANDIDATE_POOL_START_RATIO="${CANDIDATE_POOL_START_RATIO:-0.35}"
LLAMA_MISTRAL_V03_CANDIDATE_POOL_END_RATIO="${CANDIDATE_POOL_END_RATIO:-0.80}"
LLAMA_MISTRAL_V03_WINDOW_SIZE="${SELECTION_WINDOW_SIZE:-${W:-256}}"
LLAMA_MISTRAL_V03_PER_WINDOW_QUOTA="${SELECTION_PER_WINDOW_QUOTA:-${K_B:-1}}"
LLAMA_MISTRAL_V03_REDUNDANCY_RADIUS="${REDUNDANCY_RADIUS:-${R:-6}}"
LLAMA_MISTRAL_V03_TAU_RED="${TAU_RED:-0.90}"
LLAMA_MISTRAL_V03_LAMBDA_V="${LAMBDA_V:-0.55}"
LLAMA_MISTRAL_V03_LAMBDA_Q="${LAMBDA_Q:-0.30}"
LLAMA_MISTRAL_V03_LAMBDA_R="${LAMBDA_R:-0.15}"
LLAMA_MISTRAL_V03_ETA_V="${ETA_V:-0.45}"
LLAMA_MISTRAL_V03_ETA_K="${ETA_K:-0.20}"
LLAMA_MISTRAL_V03_ETA_D="${ETA_D:-0.35}"
LLAMA_MISTRAL_V03_SENDER_PROJECTION_RANK="${SENDER_PROJECTION_RANK:-${R_F:-64}}"
LLAMA_MISTRAL_V03_PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
LLAMA_MISTRAL_V03_RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
LLAMA_MISTRAL_V03_RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE:-1}"

# Keep the three budgets explicit and independent:
# 1. student sender understanding budget
# 2. teacher text-communication budget
# 3. text baseline budget
LLAMA_MISTRAL_V03_STUDENT_BUDGET="${STUDENT_MAX_SENDER_INPUT_LENGTH:-16384}"
LLAMA_MISTRAL_V03_TEACHER_BUDGET="${TEACHER_MAX_INPUT_LENGTH:-16384}"
LLAMA_MISTRAL_V03_TEXT_BASELINE_BUDGET="${BASELINE_MAX_INPUT_LENGTH:-16384}"
LLAMA_MISTRAL_V03_RECEIVER_MAX_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"

LLAMA_MISTRAL_V03_TOP_K="${TOP_K:-64}"
LLAMA_MISTRAL_V03_KD_TEMPERATURE="${KD_TEMPERATURE:-2.0}"
LLAMA_MISTRAL_V03_KD_SCHEDULE_TYPE="${KD_SCHEDULE_TYPE:-static}"
LLAMA_MISTRAL_V03_KD_LAMBDA_START="${KD_LAMBDA_START:-0.2}"
LLAMA_MISTRAL_V03_KD_LAMBDA_END="${KD_LAMBDA_END:-0.2}"
LLAMA_MISTRAL_V03_KD_WARMUP_STEPS="${KD_WARMUP_STEPS:-0}"
LLAMA_MISTRAL_V03_KD_INVALID_INDEX_POLICY="${KD_INVALID_INDEX_POLICY:-skip}"
LLAMA_MISTRAL_V03_BUDGET_WEIGHT="${BUDGET_WEIGHT:-0.0}"
LLAMA_MISTRAL_V03_BUDGET_MODE="${BUDGET_MODE:-off}"
LLAMA_MISTRAL_V03_BUDGET_GATE_TARGET="${BUDGET_GATE_TARGET:-0.30}"
LLAMA_MISTRAL_V03_BUDGET_PACKET_RMS_TARGET="${BUDGET_PACKET_RMS_TARGET:-1.0}"
LLAMA_MISTRAL_V03_SEED="${SEED:-42}"
LLAMA_MISTRAL_V03_SEEDS="${SEEDS:-42}"
LLAMA_MISTRAL_V03_BATCH_SIZE="${BATCH_SIZE:-1}"
LLAMA_MISTRAL_V03_GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-16}"
LLAMA_MISTRAL_V03_EPOCHS="${EPOCHS:-3}"
LLAMA_MISTRAL_V03_VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-500}"
LLAMA_MISTRAL_V03_CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-500}"
LLAMA_MISTRAL_V03_LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-10}"
LLAMA_MISTRAL_V03_MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS:-64}"
LLAMA_MISTRAL_V03_KEEP_LAST_N_CHECKPOINTS="${KEEP_LAST_N_CHECKPOINTS:-3}"
