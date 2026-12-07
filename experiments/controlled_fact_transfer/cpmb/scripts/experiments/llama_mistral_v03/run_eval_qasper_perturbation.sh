#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
CHECKPOINT_PATH="${3:-}"
PACKET_PERTURBATION_MODE="${4:-normal}"
OUTPUT_DIR="${5:-${PROJECT_ROOT}/artifacts/results/ce_only_test_suite/${PACKET_PERTURBATION_MODE}}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"
require_non_empty_arg "${RECEIVER_MODEL_NAME_OR_PATH}" "receiver_model_name_or_path"
require_non_empty_arg "${CHECKPOINT_PATH}" "checkpoint_path"

case "${PACKET_PERTURBATION_MODE}" in
  normal|shuffle|zero|random)
    ;;
  *)
    printf 'packet perturbation mode must be one of: normal, shuffle, zero, random.\n' >&2
    exit 1
    ;;
esac

TEST_INPUT_PATH="/root/autodl-tmp/CPMB/artifacts/data/truncated/qasper/qasper_test_trunc16384.jsonl"
TEST_PACKET_CACHE_DIR="/root/autodl-tmp/CPMB/artifacts/cache/sender_states/llama_mistral_v03/qasper_test"
PREDICTIONS_PATH="${OUTPUT_DIR}/predictions.jsonl"
SUMMARY_PATH="${OUTPUT_DIR}/summary.json"

mkdir -p "${OUTPUT_DIR}"

log_lm_v03 \
  "run_eval_qasper_perturbation mode=${PACKET_PERTURBATION_MODE} checkpoint=${CHECKPOINT_PATH} output=${OUTPUT_DIR}"

run_or_echo env \
USE_SENDER_CACHE_ONLY=1 \
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qasper_perturbation_${PACKET_PERTURBATION_MODE}}" \
SEED="${SEED:-42}" \
SENDER_PATH="final_v2" \
READER_PATH="final_v2" \
SENDER_LAYER_INDICES="12,16,20,24" \
RECEIVER_INJECT_LAYER_INDICES="10,18,26" \
PACKET_LENGTH="32" \
PACKET_PROJ_DIM="256" \
RECEIVER_PROJECTION_RANK="64" \
RECEIVER_USE_TOKEN_GATE="1" \
T_SEL="192" \
T_CAND="288" \
CANDIDATE_POOL_MODE="auto_band" \
CANDIDATE_POOL_START_RATIO="0.35" \
CANDIDATE_POOL_END_RATIO="0.8" \
W="256" \
K_B="1" \
R="6" \
TAU_RED="0.9" \
LAMBDA_V="0.55" \
LAMBDA_Q="0.3" \
LAMBDA_R="0.15" \
ETA_V="0.45" \
ETA_K="0.2" \
ETA_D="0.35" \
R_F="64" \
PACKET_POOLING_MODE="low_rank_v1" \
MAX_SENDER_INPUT_LENGTH="16384" \
MAX_RECEIVER_INPUT_LENGTH="4096" \
MAX_NEW_TOKENS="64" \
KD_WEIGHT="0.0" \
KD_SCHEDULE_TYPE="static" \
KD_LAMBDA_START="0.0" \
KD_LAMBDA_END="0.0" \
KD_WARMUP_STEPS="0" \
BUDGET_WEIGHT="0.0" \
BUDGET_MODE="off" \
PACKET_PERTURBATION_MODE="${PACKET_PERTURBATION_MODE}" \
SHUFFLE_SEED="${SHUFFLE_SEED:-42}" \
RANDOM_PACKET_STD="${RANDOM_PACKET_STD:-1.0}" \
RANDOM_PACKET_MODE="${RANDOM_PACKET_MODE:-match_rms}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
  "${TEST_INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${CHECKPOINT_PATH}" \
  "${TEST_PACKET_CACHE_DIR}" \
  "${PREDICTIONS_PATH}" \
  "${SUMMARY_PATH}"
