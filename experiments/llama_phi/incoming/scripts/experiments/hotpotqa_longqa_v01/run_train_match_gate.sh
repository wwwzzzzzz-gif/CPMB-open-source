#!/usr/bin/env bash
set -euo pipefail

SENDER_MODEL_PATH="${1:-${SENDER_MODEL_PATH:-}}"
RECEIVER_MODEL_PATH="${2:-${RECEIVER_MODEL_PATH:-}}"
if [[ -z "${SENDER_MODEL_PATH}" || -z "${RECEIVER_MODEL_PATH}" ]]; then
  echo "Usage: $0 <sender_model_path> <receiver_model_path>" >&2
  echo "Or set SENDER_MODEL_PATH and RECEIVER_MODEL_PATH." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/cpmb/src:${PYTHONPATH:-}"

: "${EXP_NAME:=hotpotqa_match_gate_m32_4096}"
: "${EXP_GROUP:=hotpotqa_longqa_v01}"
: "${DATA_DIR:=${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_2_5k_1k_1k}"
: "${TRAIN_INPUT_PATH:=${DATA_DIR}/arc_challenge_train.jsonl}"
: "${VALIDATION_INPUT_PATH:=${DATA_DIR}/arc_challenge_validation.jsonl}"
: "${CACHE_ROOT:=${PROJECT_ROOT}/artifacts/cache/sender_states/${EXP_GROUP}}"
: "${TRAIN_PACKET_CACHE_DIR:=${CACHE_ROOT}/arc_challenge_train}"
: "${VALIDATION_PACKET_CACHE_DIR:=${CACHE_ROOT}/arc_challenge_validation}"
: "${OUTPUT_DIR:=${PROJECT_ROOT}/artifacts/checkpoints/train/${EXP_GROUP}/${EXP_NAME}}"
: "${VALIDATION_RESULTS_DIR:=${PROJECT_ROOT}/outputs/cpmb_results/${EXP_GROUP}/${EXP_NAME}/validation_during_train}"

: "${MAX_TRAIN_SAMPLES:=5000}"
: "${MAX_VALIDATION_SAMPLES:=1000}"
: "${MAX_STEPS:=5000}"
: "${BATCH_SIZE:=1}"
: "${GRAD_ACCUM_STEPS:=8}"
: "${LEARNING_RATE:=1e-4}"
: "${MAX_SENDER_INPUT_LENGTH:=4096}"
: "${MAX_RECEIVER_INPUT_LENGTH:=4096}"
: "${MAX_EVAL_NEW_TOKENS:=32}"
: "${VALIDATE_EVERY_STEPS:=500}"
: "${CHECKPOINT_EVERY_STEPS:=500}"
: "${LOG_EVERY_STEPS:=10}"

mkdir -p "${OUTPUT_DIR}" "${VALIDATION_RESULTS_DIR}"

python -m cpmb.train.train_cpmb \
  --experiment_name "${EXP_NAME}" \
  --train_input_path "${TRAIN_INPUT_PATH}" \
  --validation_input_path "${VALIDATION_INPUT_PATH}" \
  --sender_model_name_or_path "${SENDER_MODEL_PATH}" \
  --receiver_model_name_or_path "${RECEIVER_MODEL_PATH}" \
  --train_packet_cache_dir "${TRAIN_PACKET_CACHE_DIR}" \
  --validation_packet_cache_dir "${VALIDATION_PACKET_CACHE_DIR}" \
  --use_sender_cache_only \
  --output_dir "${OUTPUT_DIR}" \
  --validation_results_dir "${VALIDATION_RESULTS_DIR}" \
  --device "${DEVICE:-auto}" \
  --epochs 1 \
  --batch_size "${BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --weight_decay "${WEIGHT_DECAY:-0.01}" \
  --max_train_samples "${MAX_TRAIN_SAMPLES}" \
  --max_validation_samples "${MAX_VALIDATION_SAMPLES}" \
  --max_steps "${MAX_STEPS}" \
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
  --max_sender_input_length "${MAX_SENDER_INPUT_LENGTH}" \
  --max_receiver_input_length "${MAX_RECEIVER_INPUT_LENGTH}" \
  --max_eval_new_tokens "${MAX_EVAL_NEW_TOKENS}" \
  --ce_weight "${CE_WEIGHT:-1.0}" \
  --kd_weight "${KD_WEIGHT:-0.0}" \
  --kd_lambda_start "${KD_LAMBDA_START:-0.0}" \
  --kd_lambda_end "${KD_LAMBDA_END:-0.0}" \
  --binding_loss_weight "${BINDING_LOSS_WEIGHT:-0.05}" \
  --binding_negative_k "${BINDING_NEGATIVE_K:-2}" \
  --binding_negative_mode "${BINDING_NEGATIVE_MODE:-hard}" \
  --binding_loss_every_n_steps "${BINDING_LOSS_EVERY_N_STEPS:-2}" \
  --binding_score_reduction "${BINDING_SCORE_REDUCTION:-mean}" \
  --match_gate_enabled "${MATCH_GATE_ENABLED:-1}" \
  --match_loss_weight "${MATCH_LOSS_WEIGHT:-0.2}" \
  --match_negative_k "${MATCH_NEGATIVE_K:-4}" \
  --match_negative_mode "${MATCH_NEGATIVE_MODE:-hard}" \
  --match_loss_every_n_steps "${MATCH_LOSS_EVERY_N_STEPS:-1}" \
  --match_gate_detach_for_ce "${MATCH_GATE_DETACH_FOR_CE:-1}" \
  --match_gate_apply_step "${MATCH_GATE_APPLY_STEP:-400}" \
  --match_gate_warmup_steps "${MATCH_GATE_WARMUP_STEPS:-400}" \
  --match_detach_question_repr "${MATCH_DETACH_QUESTION_REPR:-0}" \
  --match_detach_packet_repr "${MATCH_DETACH_PACKET_REPR:-0}" \
  --checkpoint_every_steps "${CHECKPOINT_EVERY_STEPS}" \
  --validate_every_steps "${VALIDATE_EVERY_STEPS}" \
  --log_every_steps "${LOG_EVERY_STEPS}"
