#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"

DATASET="${DATASET:-hotpotqa_longqa}"
RUN_NAME="${RUN_NAME:-hotpotqa_budget_ablation_train}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/budget_ablation}"
RUN_DIR="${OUT_ROOT}/${DATASET}/${RUN_NAME}"
CHECKPOINT_ROOT="${RUN_DIR}/checkpoints"
mkdir -p "${CHECKPOINT_ROOT}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3}"
TRAIN_INPUT_PATH="${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_train.jsonl}"
VALIDATION_INPUT_PATH="${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_validation.jsonl}"
TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_train}"
VALIDATION_SENDER_CACHE_DIR="${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_validation}"
TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_train}"
VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_validation}"

SENDER_PATH="${SENDER_PATH:-final_v2}"
READER_PATH="${READER_PATH:-final_v2}"
SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
T_SEL="${T_SEL:-192}"
T_CAND="${T_CAND:-288}"
CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
PACKET_M_VALUES="${PACKET_M_VALUES:-4 8 16 32 64}"
PACKET_DZ_VALUES="${PACKET_DZ_VALUES:-64 128 256 512}"
RUN_BUDGET_AWARE="${RUN_BUDGET_AWARE:-1}"

train_variant() {
  local variant="$1"
  local slots="$2"
  local dim="$3"
  local budget_aware="$4"
  local output_dir="${CHECKPOINT_ROOT}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[budget_ablation_train] variant=%s M=%s dz=%s budget_aware=%s output=%s\n' \
    "${variant}" "${slots}" "${dim}" "${budget_aware}" "${output_dir}"

  printf '%q ' env PACKET_LENGTH="${slots}" PACKET_PROJ_DIM="${dim}" BUDGET_AWARE_TRAINING="${budget_aware}" \
    "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
    "${TRAIN_INPUT_PATH}" "${VALIDATION_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${RECEIVER_MODEL_NAME_OR_PATH}" \
    "${TRAIN_SENDER_CACHE_DIR}" "${VALIDATION_SENDER_CACHE_DIR}" "${output_dir}" > "${output_dir}/command.txt"
  printf '\n' >> "${output_dir}/command.txt"

  env OMP_NUM_THREADS="${OMP_NUM_THREADS_OVERRIDE:-1}" \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    SEED="${SEED}" \
    USE_SENDER_CACHE_ONLY=1 \
    TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR}" \
    VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR}" \
    SENDER_PATH="${SENDER_PATH}" \
    READER_PATH="${READER_PATH}" \
    SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES}" \
    RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES}" \
    PACKET_LENGTH="${slots}" \
    PACKET_PROJ_DIM="${dim}" \
    T_SEL="${T_SEL}" \
    T_CAND="${T_CAND}" \
    CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}" \
    PACKET_POOLING_MODE="${PACKET_POOLING_MODE}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}" \
    MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS:-16}" \
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}" \
    MAX_VALIDATION_SAMPLES="${MAX_VALIDATION_SAMPLES:-}" \
    MAX_STEPS="${MAX_STEPS:-}" \
    EPOCHS="${EPOCHS:-1}" \
    BATCH_SIZE="${BATCH_SIZE:-1}" \
    GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}" \
    LEARNING_RATE="${LEARNING_RATE:-1e-4}" \
    CE_WEIGHT="${CE_WEIGHT:-1.0}" \
    KD_WEIGHT="${KD_WEIGHT:-0.0}" \
    VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-0}" \
    CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-500}" \
    BUDGET_AWARE_TRAINING="${budget_aware}" \
    BUDGET_MASK_MIN_SLOTS="${BUDGET_MASK_MIN_SLOTS:-1}" \
    BUDGET_SLOT_DROPOUT_PROB="${BUDGET_SLOT_DROPOUT_PROB:-0.0}" \
    "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
      "${TRAIN_INPUT_PATH}" \
      "${VALIDATION_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${TRAIN_SENDER_CACHE_DIR}" \
      "${VALIDATION_SENDER_CACHE_DIR}" \
      "${output_dir}"
}

for m in ${PACKET_M_VALUES}; do
  train_variant "fixed_m${m}_d${PACKET_PROJ_DIM:-256}" "${m}" "${PACKET_PROJ_DIM:-256}" 0
done

for dz in ${PACKET_DZ_VALUES}; do
  train_variant "fixed_m${PACKET_LENGTH:-32}_d${dz}" "${PACKET_LENGTH:-32}" "${dz}" 0
done

if [[ "${RUN_BUDGET_AWARE}" == "1" ]]; then
  train_variant "budget_aware_m${PACKET_LENGTH:-32}_d${PACKET_PROJ_DIM:-256}" "${PACKET_LENGTH:-32}" "${PACKET_PROJ_DIM:-256}" 1
fi

printf '\n[budget_ablation_train] complete: %s\n' "${RUN_DIR}"
