#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SPLIT="${1:-train}"
TEACHER_MODEL_NAME_OR_PATH="${2:-}"
INPUT_PATH="${3:-$(resolve_split_input_path "${SPLIT}")}"
OUTPUT_DIR="${4:-$(resolve_split_teacher_cache_dir "${SPLIT}")}"

require_non_empty_arg "${TEACHER_MODEL_NAME_OR_PATH}" "teacher_model_name_or_path"

log_lm_v03 \
  "build_teacher_cache split=${SPLIT} input=${INPUT_PATH} output=${OUTPUT_DIR} teacher_budget=${LLAMA_MISTRAL_V03_TEACHER_BUDGET} top_k=${LLAMA_MISTRAL_V03_TOP_K}"

DEVICE="${DEVICE:-auto}" \
TEACHER_MAX_INPUT_LENGTH="${LLAMA_MISTRAL_V03_TEACHER_BUDGET}" \
TOP_K="${LLAMA_MISTRAL_V03_TOP_K}" \
TEACHER_TEMPERATURE="${LLAMA_MISTRAL_V03_KD_TEMPERATURE}" \
OVERWRITE="${OVERWRITE:-0}" \
MAX_SAMPLES="${MAX_SAMPLES:-}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_teacher_cache.sh" \
  "${INPUT_PATH}" \
  "${TEACHER_MODEL_NAME_OR_PATH}" \
  "${OUTPUT_DIR}"
