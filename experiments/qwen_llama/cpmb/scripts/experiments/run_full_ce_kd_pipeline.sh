#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

log() {
  printf '[run_full_ce_kd_pipeline.sh] %s\n' "$*"
}

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
TEACHER_MODEL_NAME_OR_PATH="${3:-${RECEIVER_MODEL_NAME_OR_PATH}}"
EXPERIMENT_NAME="${4:-cpmb_ce_kd}"

if [[ -z "${SENDER_MODEL_NAME_OR_PATH}" || -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'usage: %s <sender_model_name_or_path> <receiver_model_name_or_path> [teacher_model_name_or_path] [experiment_name]\n' "$0" >&2
  exit 1
fi

TRAIN_INPUT_PATH="${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl}"
VALIDATION_INPUT_PATH="${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl}"
TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl}"

TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_train}"
VALIDATION_SENDER_CACHE_DIR="${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_validation}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_test}"

TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_train}"
VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_validation}"
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_test}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/checkpoints/train/${EXPERIMENT_NAME}}"
TEST_RESULTS_DIR="${TEST_RESULTS_DIR:-${PROJECT_ROOT}/artifacts/results/test/${EXPERIMENT_NAME}}"
PREDICTIONS_PATH="${PREDICTIONS_PATH:-${TEST_RESULTS_DIR}/predictions.jsonl}"
SUMMARY_PATH="${SUMMARY_PATH:-${TEST_RESULTS_DIR}/predictions_summary.json}"

log "building sender train cache"
OVERWRITE="${OVERWRITE_SENDER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_packet_cache.sh" \
  "${TRAIN_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${TRAIN_SENDER_CACHE_DIR}"

log "building sender validation cache"
OVERWRITE="${OVERWRITE_SENDER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_packet_cache.sh" \
  "${VALIDATION_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${VALIDATION_SENDER_CACHE_DIR}"

log "building sender test cache"
OVERWRITE="${OVERWRITE_SENDER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_packet_cache.sh" \
  "${TEST_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${TEST_SENDER_CACHE_DIR}"

log "building teacher train cache"
OVERWRITE="${OVERWRITE_TEACHER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_teacher_cache.sh" \
  "${TRAIN_INPUT_PATH}" "${TEACHER_MODEL_NAME_OR_PATH}" "${TRAIN_TEACHER_CACHE_DIR}"

log "building teacher validation cache"
OVERWRITE="${OVERWRITE_TEACHER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_teacher_cache.sh" \
  "${VALIDATION_INPUT_PATH}" "${TEACHER_MODEL_NAME_OR_PATH}" "${VALIDATION_TEACHER_CACHE_DIR}"

log "building teacher test cache"
OVERWRITE="${OVERWRITE_TEACHER_CACHE:-0}" DEVICE="${DEVICE:-auto}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_teacher_cache.sh" \
  "${TEST_INPUT_PATH}" "${TEACHER_MODEL_NAME_OR_PATH}" "${TEST_TEACHER_CACHE_DIR}"

log "training CPMB CE+KD"
USE_SENDER_CACHE_ONLY=1 \
CE_WEIGHT="${CE_WEIGHT:-0.5}" \
KD_WEIGHT="${KD_WEIGHT:-1.0}" \
KD_TEMPERATURE="${KD_TEMPERATURE:-2.0}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR}" \
VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR}" \
VALIDATION_RESULTS_DIR="${VALIDATION_RESULTS_DIR:-${PROJECT_ROOT}/artifacts/results/validation/${EXPERIMENT_NAME}}" \
  "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
  "${TRAIN_INPUT_PATH}" \
  "${VALIDATION_INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${TRAIN_SENDER_CACHE_DIR}" \
  "${VALIDATION_SENDER_CACHE_DIR}" \
  "${OUTPUT_DIR}"

log "running CPMB CE+KD test eval"
USE_SENDER_CACHE_ONLY=1 \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
  "${TEST_INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${OUTPUT_DIR}/checkpoint_best.pt" \
  "${TEST_SENDER_CACHE_DIR}" \
  "${PREDICTIONS_PATH}" \
  "${SUMMARY_PATH}"

log "done"
