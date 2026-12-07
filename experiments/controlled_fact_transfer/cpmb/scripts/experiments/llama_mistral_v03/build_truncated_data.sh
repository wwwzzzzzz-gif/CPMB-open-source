#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SPLIT="${1:-train}"
SENDER_TOKENIZER_NAME_OR_PATH="${2:-}"

require_non_empty_arg "${SENDER_TOKENIZER_NAME_OR_PATH}" "sender_tokenizer_name_or_path"

case "${SPLIT}" in
  train)
    INPUT_PATH="${INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_train.jsonl}"
    OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc16384.jsonl}"
    ;;
  validation)
    INPUT_PATH="${INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_validation.jsonl}"
    OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc16384.jsonl}"
    ;;
  test)
    INPUT_PATH="${INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/qasper/qasper_test.jsonl}"
    OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc16384.jsonl}"
    ;;
  *)
    printf 'unknown split: %s\n' "${SPLIT}" >&2
    exit 1
    ;;
esac

log_lm_v03 \
  "build_truncated_data split=${SPLIT} input=${INPUT_PATH} output=${OUTPUT_PATH} max_total_tokens=${LLAMA_MISTRAL_V03_STUDENT_BUDGET}"

TOKENIZER_NAME="${SENDER_TOKENIZER_NAME_OR_PATH}" \
MAX_TOTAL_TOKENS="${LLAMA_MISTRAL_V03_STUDENT_BUDGET}" \
MAX_RECORDS="${MAX_RECORDS:-}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/truncate_contexts.sh" \
  "${INPUT_PATH}" \
  "${OUTPUT_PATH}" \
  "${SENDER_TOKENIZER_NAME_OR_PATH}" \
  "${LLAMA_MISTRAL_V03_STUDENT_BUDGET}"
