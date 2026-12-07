#!/usr/bin/env bash
set -euo pipefail

SENDER_MODEL_PATH="${1:-${SENDER_MODEL_PATH:-}}"
RECEIVER_MODEL_PATH="${2:-${RECEIVER_MODEL_PATH:-}}"
CHECKPOINT_PATH="${3:-${CHECKPOINT_PATH:-}}"
if [[ -z "${SENDER_MODEL_PATH}" || -z "${RECEIVER_MODEL_PATH}" || -z "${CHECKPOINT_PATH}" ]]; then
  echo "Usage: $0 <sender_model_path> <receiver_model_path> <checkpoint_path>" >&2
  echo "Or set SENDER_MODEL_PATH, RECEIVER_MODEL_PATH, and CHECKPOINT_PATH." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/cpmb/src:${PYTHONPATH:-}"

: "${EXP_NAME:=hotpotqa_match_gate_m32_4096}"
: "${EXP_GROUP:=hotpotqa_longqa_v01}"
: "${SPLIT:=validation}"
: "${DATA_DIR:=${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_2_5k_1k_1k}"
: "${INPUT_PATH:=${DATA_DIR}/arc_challenge_${SPLIT}.jsonl}"
: "${CACHE_ROOT:=${PROJECT_ROOT}/artifacts/cache/sender_states/${EXP_GROUP}}"
: "${PACKET_CACHE_DIR:=${CACHE_ROOT}/arc_challenge_${SPLIT}}"
: "${OUTPUT_DIR:=${PROJECT_ROOT}/outputs/cpmb_results/${EXP_GROUP}/${EXP_NAME}/${SPLIT}/cpmb}"
: "${OUTPUT_PATH:=${OUTPUT_DIR}/predictions.jsonl}"
: "${SUMMARY_OUTPUT_PATH:=${OUTPUT_DIR}/summary.json}"

mkdir -p "${OUTPUT_DIR}"

python -m cpmb.eval.eval_cpmb \
  --experiment_name "${EXP_NAME}_${SPLIT}" \
  --test_input_path "${INPUT_PATH}" \
  --sender_model_name_or_path "${SENDER_MODEL_PATH}" \
  --receiver_model_name_or_path "${RECEIVER_MODEL_PATH}" \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --packet_cache_dir "${PACKET_CACHE_DIR}" \
  --use_sender_cache_only \
  --sender_path final_v2 \
  --reader_path final_v2 \
  --sender_layer_indices "${SENDER_LAYER_INDICES:-12,16,20,24}" \
  --receiver_inject_layer_indices "${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}" \
  --packet_length "${PACKET_LENGTH:-32}" \
  --packet_proj_dim "${PACKET_PROJ_DIM:-256}" \
  --packet_pooling_mode low_rank_v1 \
  --sender_projection_rank "${SENDER_PROJECTION_RANK:-64}" \
  --receiver_projection_rank "${RECEIVER_PROJECTION_RANK:-64}" \
  --receiver_use_token_gate "${RECEIVER_USE_TOKEN_GATE:-1}" \
  --match_gate_enabled "${MATCH_GATE_ENABLED:-1}" \
  --max_sender_input_length "${MAX_SENDER_INPUT_LENGTH:-4096}" \
  --max_receiver_input_length "${MAX_RECEIVER_INPUT_LENGTH:-4096}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-32}" \
  --max_samples "${MAX_SAMPLES:-1000}" \
  --device "${DEVICE:-auto}" \
  --output_path "${OUTPUT_PATH}" \
  --summary_output_path "${SUMMARY_OUTPUT_PATH}"
