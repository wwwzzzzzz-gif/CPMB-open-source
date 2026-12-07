#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

SPLIT="${1:-train}"
SENDER_MODEL_NAME_OR_PATH="${2:-${ARC_SENDER_MODEL_PATH}}"
INPUT_PATH="${3:-$(resolve_split_input_path "${SPLIT}")}"
OUTPUT_DIR="${4:-$(resolve_split_sender_cache_dir "${SPLIT}")}"

require_non_empty_arg "${SENDER_MODEL_NAME_OR_PATH}" "sender_model_name_or_path"

log_arc \
  "build_sender_cache split=${SPLIT} input=${INPUT_PATH} output=${OUTPUT_DIR} sender=${SENDER_MODEL_NAME_OR_PATH} budget=${ARC_MAX_SENDER_INPUT_LENGTH} layers=${ARC_SENDER_LAYERS}"

DEVICE="${DEVICE:-auto}" \
SENDER_LAYER_INDICES="${ARC_SENDER_LAYERS}" \
MAX_SENDER_INPUT_LENGTH="${ARC_MAX_SENDER_INPUT_LENGTH}" \
OVERWRITE="${OVERWRITE:-0}" \
MAX_SAMPLES="${MAX_SAMPLES:-}" \
CPMB_PROMPT_STYLE="${CPMB_PROMPT_STYLE}" \
  "${PROJECT_ROOT}/cpmb/scripts/data/build_packet_cache.sh" \
  "${INPUT_PATH}" \
  "${SENDER_MODEL_NAME_OR_PATH}" \
  "${OUTPUT_DIR}"
