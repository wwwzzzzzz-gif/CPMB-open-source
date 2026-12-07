#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

log() {
  printf '[run_full_ce_pipeline.sh] %s\n' "$*"
}

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

SENDER_MODEL_NAME_OR_PATH="${1:-}"
RECEIVER_MODEL_NAME_OR_PATH="${2:-}"
EXPERIMENT_NAME="${3:-cpmb_ce}"

if [[ -z "${SENDER_MODEL_NAME_OR_PATH}" || -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'usage: %s <sender_model_name_or_path> <receiver_model_name_or_path> [experiment_name]\n' "$0" >&2
  exit 1
fi

TRAIN_INPUT_PATH="${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl}"
VALIDATION_INPUT_PATH="${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl}"
TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl}"

TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_train}"
VALIDATION_SENDER_CACHE_DIR="${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_validation}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_test}"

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

log "training CPMB CE"
USE_SENDER_CACHE_ONLY=1 \
CE_WEIGHT="${CE_WEIGHT:-1.0}" \
KD_WEIGHT=0.0 \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
VALIDATION_RESULTS_DIR="${VALIDATION_RESULTS_DIR:-${PROJECT_ROOT}/artifacts/results/validation/${EXPERIMENT_NAME}}" \
  "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
  "${TRAIN_INPUT_PATH}" \
  "${VALIDATION_INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${TRAIN_SENDER_CACHE_DIR}" \
  "${VALIDATION_SENDER_CACHE_DIR}" \
  "${OUTPUT_DIR}"

log "running CPMB CE test eval"
USE_SENDER_CACHE_ONLY=1 \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
  "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
  "${TEST_INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${RECEIVER_MODEL_NAME_OR_PATH}" \
  "${OUTPUT_DIR}/checkpoint_best.pt" \
  "${TEST_SENDER_CACHE_DIR}" \
  "${PREDICTIONS_PATH}" \
  "${SUMMARY_PATH}"

log "done"
