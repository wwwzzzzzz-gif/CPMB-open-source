#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -z "${DKV_ROOT:-}" ]]; then
  if [[ -d "${PROJECT_ROOT}/../../D_KV" ]]; then
    DKV_ROOT="$(cd -- "${PROJECT_ROOT}/../../D_KV" && pwd)"
  else
    DKV_ROOT="${PROJECT_ROOT}/../../D_KV"
  fi
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export CPMB_PROMPT_STYLE="${CPMB_PROMPT_STYLE:-arc_challenge_fact_hint}"

ARC_EXPERIMENT_GROUP="${ARC_EXPERIMENT_GROUP:-arc_challenge_qwen_llama}"
ARC_DATA_DIR="${ARC_DATA_DIR:-${DKV_ROOT}/data/ARC-Challenge}"
ARC_PROCESSED_DIR="${ARC_PROCESSED_DIR:-${PROJECT_ROOT}/artifacts/data/processed/arc_challenge_fact_hint}"

ARC_SENDER_MODEL_PATH="${SENDER_MODEL_PATH:-${DKV_ROOT}/models/sender/Llama-3.1-8B-Instruct}"
ARC_RECEIVER_MODEL_PATH="${RECEIVER_MODEL_PATH:-${DKV_ROOT}/models/receiver/Qwen2.5-7B-Instruct}"

ARC_SENDER_CACHE_ROOT="${ARC_SENDER_CACHE_ROOT:-${PROJECT_ROOT}/artifacts/cache/sender_states/${ARC_EXPERIMENT_GROUP}}"
ARC_TEACHER_CACHE_ROOT="${ARC_TEACHER_CACHE_ROOT:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/${ARC_EXPERIMENT_GROUP}}"
ARC_CHECKPOINT_ROOT="${ARC_CHECKPOINT_ROOT:-${PROJECT_ROOT}/artifacts/checkpoints/train/${ARC_EXPERIMENT_GROUP}}"
ARC_RESULTS_ROOT="${ARC_RESULTS_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/${ARC_EXPERIMENT_GROUP}}"

ARC_SENDER_LAYERS="${SENDER_LAYER_INDICES:-12,16,20,24}"
ARC_RECEIVER_LAYERS="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
ARC_SENDER_PATH="${SENDER_PATH:-final_v2}"
ARC_READER_PATH="${READER_PATH:-final_v2}"
ARC_PACKET_LENGTH="${PACKET_LENGTH:-64}"
ARC_PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
ARC_T_SEL="${T_SEL:-64}"
ARC_T_CAND="${T_CAND:-96}"
ARC_CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
ARC_CANDIDATE_POOL_START_RATIO="${CANDIDATE_POOL_START_RATIO:-0.35}"
ARC_CANDIDATE_POOL_END_RATIO="${CANDIDATE_POOL_END_RATIO:-0.80}"
ARC_WINDOW_SIZE="${SELECTION_WINDOW_SIZE:-128}"
ARC_PER_WINDOW_QUOTA="${SELECTION_PER_WINDOW_QUOTA:-1}"
ARC_REDUNDANCY_RADIUS="${REDUNDANCY_RADIUS:-6}"
ARC_TAU_RED="${TAU_RED:-0.90}"
ARC_LAMBDA_V="${LAMBDA_V:-0.55}"
ARC_LAMBDA_Q="${LAMBDA_Q:-0.30}"
ARC_LAMBDA_R="${LAMBDA_R:-0.15}"
ARC_ETA_V="${ETA_V:-0.45}"
ARC_ETA_K="${ETA_K:-0.20}"
ARC_ETA_D="${ETA_D:-0.35}"
ARC_SENDER_PROJECTION_RANK="${SENDER_PROJECTION_RANK:-64}"
ARC_PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
ARC_RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
ARC_RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE:-1}"

ARC_MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-1024}"
ARC_MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-1024}"
ARC_TEACHER_MAX_INPUT_LENGTH="${TEACHER_MAX_INPUT_LENGTH:-1024}"
ARC_BASELINE_MAX_INPUT_LENGTH="${BASELINE_MAX_INPUT_LENGTH:-1024}"
ARC_TOP_K="${TOP_K:-64}"
ARC_KD_TEMPERATURE="${KD_TEMPERATURE:-2.0}"
ARC_KD_WEIGHT="${KD_WEIGHT:-0.2}"
ARC_CE_WEIGHT="${CE_WEIGHT:-1.0}"
ARC_BATCH_SIZE="${BATCH_SIZE:-1}"
ARC_GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
ARC_EPOCHS="${EPOCHS:-1}"
ARC_LEARNING_RATE="${LEARNING_RATE:-1e-4}"
ARC_VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-1000}"
ARC_CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-1000}"
ARC_LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-10}"
ARC_MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS:-8}"
ARC_KEEP_LAST_N_CHECKPOINTS="${KEEP_LAST_N_CHECKPOINTS:-2}"
ARC_SEED="${SEED:-42}"
ARC_EXP_NAME="${EXP_NAME:-arc_challenge_ce_kd_m64}"

log_arc() {
  printf '[arc_challenge_qwen_llama] %s\n' "$*"
}

require_non_empty_arg() {
  local value="$1"
  local name="$2"
  if [[ -z "${value}" ]]; then
    printf '%s is required.\n' "${name}" >&2
    exit 1
  fi
}

resolve_python_exec() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    printf '%s\n' "${PYTHON_BIN}"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    printf '%s\n' "${CONDA_PREFIX}/bin/python"
  elif command -v python >/dev/null 2>&1; then
    printf 'python\n'
  else
    printf 'python3\n'
  fi
}

resolve_split_input_path() {
  local split="$1"
  case "${split}" in
    train|validation|test)
      printf '%s\n' "${ARC_PROCESSED_DIR}/arc_challenge_${split}.jsonl"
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
    train|validation|test)
      printf '%s\n' "${ARC_SENDER_CACHE_ROOT}/arc_challenge_${split}"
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
    train|validation|test)
      printf '%s\n' "${ARC_TEACHER_CACHE_ROOT}/arc_challenge_${split}"
      ;;
    *)
      printf 'unknown split: %s\n' "${split}" >&2
      exit 1
      ;;
  esac
}
