#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

DATASET="${DATASET:-hotpotqa_longqa}"
SPLIT="${SPLIT:-test}"
MODE="${MODE:-eval_only}"
RUN_NAME="${RUN_NAME:-hotpotqa_longqa_sender_ablation_m32}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/sender_ablation}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3}"
CKPT="${CKPT:-${PROJECT_ROOT}/artifacts/checkpoints/train/hotpotqa_longqa_v01/hotpotqa_longqa_ce_m32_375step_train3k/checkpoint_final.pt}"

TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_test.jsonl}"
TRAIN_INPUT_PATH="${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_train.jsonl}"
VALIDATION_INPUT_PATH="${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_validation.jsonl}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_test}"
TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_train}"
VALIDATION_SENDER_CACHE_DIR="${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_validation}"
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_test}"
TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_train}"
VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_validation}"

MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS:-${MAX_NEW_TOKENS}}"

SENDER_PATH="${SENDER_PATH:-final_v2}"
READER_PATH="${READER_PATH:-final_v2}"
BASE_SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
PACKET_LENGTH="${PACKET_LENGTH:-32}"
PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
T_SEL="${T_SEL:-192}"
T_CAND="${T_CAND:-288}"
CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE:-1}"

RUN_DIR="${OUT_ROOT}/${DATASET}/${RUN_NAME}"
CHECKPOINT_ROOT="${RUN_DIR}/checkpoints"

if [[ "${MODE}" != "eval_only" && "${MODE}" != "retrain" && "${MODE}" != "eval_retrained" ]]; then
  printf 'MODE must be one of: eval_only, retrain, eval_retrained\n' >&2
  exit 1
fi

run_eval_variant() {
  local variant="$1"
  local sender_mode="$2"
  local layers="$3"
  local checkpoint="$4"
  local output_dir="${RUN_DIR}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[sender_ablation] mode=%s variant=%s sender_mode=%s layers=%s\n' \
    "${MODE}" "${variant}" "${sender_mode}" "${layers}"
  printf '[sender_ablation] checkpoint=%s\n' "${checkpoint}"
  printf '[sender_ablation] output=%s\n' "${output_dir}"

  local max_samples_env=()
  if [[ -n "${MAX_SAMPLES}" && "${MAX_SAMPLES}" != "all" ]]; then
    max_samples_env=(MAX_SAMPLES="${MAX_SAMPLES}")
  fi

  env \
    DATASET="${DATASET}" \
    SPLIT="${SPLIT}" \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    SEED="${SEED}" \
    TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR}" \
    USE_SENDER_CACHE_ONLY=1 \
    SENDER_PATH="${SENDER_PATH}" \
    READER_PATH="${READER_PATH}" \
    SENDER_LAYER_INDICES="${layers}" \
    RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES}" \
    PACKET_LENGTH="${PACKET_LENGTH}" \
    PACKET_PROJ_DIM="${PACKET_PROJ_DIM}" \
    T_SEL="${T_SEL}" \
    T_CAND="${T_CAND}" \
    CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}" \
    PACKET_POOLING_MODE="${PACKET_POOLING_MODE}" \
    SENDER_ABLATION_MODE="${sender_mode}" \
    SENDER_ABLATION_SEED="${SEED}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    "${max_samples_env[@]}" \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
      "${TEST_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${checkpoint}" \
      "${TEST_SENDER_CACHE_DIR}" \
      "${output_dir}/predictions.jsonl" \
      "${output_dir}/summary.json"
}

run_train_variant() {
  local variant="$1"
  local sender_mode="$2"
  local layers="$3"
  local output_dir="${CHECKPOINT_ROOT}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[sender_ablation] mode=%s variant=%s sender_mode=%s layers=%s\n' \
    "${MODE}" "${variant}" "${sender_mode}" "${layers}"
  printf '[sender_ablation] train_output=%s\n' "${output_dir}"

  env \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    SEED="${SEED}" \
    USE_SENDER_CACHE_ONLY=1 \
    TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR}" \
    VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR}" \
    SENDER_PATH="${SENDER_PATH}" \
    READER_PATH="${READER_PATH}" \
    SENDER_LAYER_INDICES="${layers}" \
    RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES}" \
    PACKET_LENGTH="${PACKET_LENGTH}" \
    PACKET_PROJ_DIM="${PACKET_PROJ_DIM}" \
    T_SEL="${T_SEL}" \
    T_CAND="${T_CAND}" \
    CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}" \
    PACKET_POOLING_MODE="${PACKET_POOLING_MODE}" \
    SENDER_ABLATION_MODE="${sender_mode}" \
    SENDER_ABLATION_SEED="${SEED}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS}" \
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}" \
    MAX_VALIDATION_SAMPLES="${MAX_VALIDATION_SAMPLES:-}" \
    MAX_STEPS="${MAX_STEPS:-}" \
    EPOCHS="${EPOCHS:-1}" \
    BATCH_SIZE="${BATCH_SIZE:-1}" \
    GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}" \
    LEARNING_RATE="${LEARNING_RATE:-1e-4}" \
    KD_WEIGHT="${KD_WEIGHT:-0.0}" \
    CE_WEIGHT="${CE_WEIGHT:-1.0}" \
    VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-0}" \
    CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-500}" \
    "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
      "${TRAIN_INPUT_PATH}" \
      "${VALIDATION_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${TRAIN_SENDER_CACHE_DIR}" \
      "${VALIDATION_SENDER_CACHE_DIR}" \
      "${output_dir}"
}

eval_only_variants=(
  "full:full:${BASE_SENDER_LAYER_INDICES}"
  "random_token:random_token:${BASE_SENDER_LAYER_INDICES}"
  "v_norm_only:v_norm_only:${BASE_SENDER_LAYER_INDICES}"
  "k_relevance_only:k_relevance_only:${BASE_SENDER_LAYER_INDICES}"
  "no_redundancy_removal:no_redundancy_removal:${BASE_SENDER_LAYER_INDICES}"
  "single_layer_l16:full:16"
  "no_cross_layer_fusion:no_cross_layer_fusion:${BASE_SENDER_LAYER_INDICES}"
  "mean_pooling:mean_pooling:${BASE_SENDER_LAYER_INDICES}"
)

if [[ "${INCLUDE_LAYER_GROUPS:-0}" == "1" ]]; then
  eval_only_variants+=(
    "layer_group_early:full:${LAYER_GROUP_EARLY:-12}"
    "layer_group_middle:full:${LAYER_GROUP_MIDDLE:-16,20}"
    "layer_group_late:full:${LAYER_GROUP_LATE:-24}"
    "layer_group_midlate:full:${LAYER_GROUP_MIDLATE:-20,24}"
  )
fi

if [[ -n "${SINGLE_LAYER_SWEEP:-}" ]]; then
  IFS=, read -ra single_layers <<<"${SINGLE_LAYER_SWEEP}"
  for layer in "${single_layers[@]}"; do
    eval_only_variants+=("single_layer_l${layer}:full:${layer}")
  done
fi

retrain_variants=(
  "full:full:${BASE_SENDER_LAYER_INDICES}"
  "random_token:random_token:${BASE_SENDER_LAYER_INDICES}"
  "v_norm_only:v_norm_only:${BASE_SENDER_LAYER_INDICES}"
  "no_redundancy_removal:no_redundancy_removal:${BASE_SENDER_LAYER_INDICES}"
  "single_layer_l16:full:16"
  "no_cross_layer_fusion:no_cross_layer_fusion:${BASE_SENDER_LAYER_INDICES}"
)

if [[ "${MODE}" == "eval_only" ]]; then
  for spec in "${eval_only_variants[@]}"; do
    IFS=: read -r variant sender_mode layers <<<"${spec}"
    run_eval_variant "${variant}" "${sender_mode}" "${layers}" "${CKPT}"
  done
  "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_sender_ablation.py" \
    --run_dir "${RUN_DIR}" \
    --metric "${PLOT_METRIC:-f1}"
elif [[ "${MODE}" == "retrain" ]]; then
  for spec in "${retrain_variants[@]}"; do
    IFS=: read -r variant sender_mode layers <<<"${spec}"
    run_train_variant "${variant}" "${sender_mode}" "${layers}"
  done
else
  for spec in "${retrain_variants[@]}"; do
    IFS=: read -r variant sender_mode layers <<<"${spec}"
    checkpoint="${CHECKPOINT_ROOT}/${variant}/checkpoint_final.pt"
    run_eval_variant "${variant}" "${sender_mode}" "${layers}" "${checkpoint}"
  done
  "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_sender_ablation.py" \
    --run_dir "${RUN_DIR}" \
    --metric "${PLOT_METRIC:-f1}"
fi

printf '\n[sender_ablation] done: %s\n' "${RUN_DIR}"
