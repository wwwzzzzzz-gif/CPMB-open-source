#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SPLIT="${1:-train}"
TEACHER_MODEL_NAME_OR_PATH="${2:-${ARC_RECEIVER_MODEL_PATH}}"
INPUT_PATH="${3:-$(resolve_split_input_path "${SPLIT}")}"
OUTPUT_DIR="${4:-$(resolve_split_teacher_cache_dir "${SPLIT}")}"

require_non_empty_arg "${TEACHER_MODEL_NAME_OR_PATH}" "teacher_model_name_or_path"

log_arc \
  "build_teacher_cache split=${SPLIT} input=${INPUT_PATH} output=${OUTPUT_DIR} teacher=${TEACHER_MODEL_NAME_OR_PATH} budget=${ARC_TEACHER_MAX_INPUT_LENGTH} top_k=${ARC_TOP_K}"

DEVICE="${DEVICE:-auto}" \
TEACHER_MAX_INPUT_LENGTH="${ARC_TEACHER_MAX_INPUT_LENGTH}" \
TOP_K="${ARC_TOP_K}" \
TEACHER_TEMPERATURE="${ARC_KD_TEMPERATURE}" \
OVERWRITE="${OVERWRITE:-0}" \
MAX_SAMPLES="${MAX_SAMPLES:-}" \
CPMB_PROMPT_STYLE="${CPMB_PROMPT_STYLE}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_teacher_cache.sh" \
  "${INPUT_PATH}" \
  "${TEACHER_MODEL_NAME_OR_PATH}" \
  "${OUTPUT_DIR}"
