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
RUN_NAME="${RUN_NAME:-hotpotqa_longqa_receiver_ablation_m32}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/receiver_ablation}"
TRAIN_SUBSET_MODE="${TRAIN_SUBSET_MODE:-random}"
TRAIN_SUBSET_SEED="${TRAIN_SUBSET_SEED:-${SEED}}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-3000}"
SELECTED_VARIANTS="${SELECTED_VARIANTS:-}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-${CPMB_MODEL_ROOT}/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-${CPMB_MODEL_ROOT}/Mistral-7B-Instruct-v0.3}"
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
SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
BASE_RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
PACKET_LENGTH="${PACKET_LENGTH:-32}"
PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
T_SEL="${T_SEL:-192}"
T_CAND="${T_CAND:-288}"
CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
BASE_RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
BASE_RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE:-1}"

EARLY_RECEIVER_LAYERS="${EARLY_RECEIVER_LAYERS:-4,8}"
MIDDLE_RECEIVER_LAYERS="${MIDDLE_RECEIVER_LAYERS:-12,16}"
LATE_RECEIVER_LAYERS="${LATE_RECEIVER_LAYERS:-24,28}"
MIDLATE_RECEIVER_LAYERS="${MIDLATE_RECEIVER_LAYERS:-${BASE_RECEIVER_INJECT_LAYER_INDICES}}"
SINGLE_LAYER_SWEEP="${SINGLE_LAYER_SWEEP:-${BASE_RECEIVER_INJECT_LAYER_INDICES}}"

RUN_DIR="${OUT_ROOT}/${DATASET}/${RUN_NAME}"
CHECKPOINT_ROOT="${RUN_DIR}/checkpoints"

if [[ "${MODE}" != "eval_only" && "${MODE}" != "retrain" && "${MODE}" != "eval_retrained" ]]; then
  printf 'MODE must be one of: eval_only, retrain, eval_retrained\n' >&2
  exit 1
fi

common_env=(
  DATASET="${DATASET}"
  SPLIT="${SPLIT}"
  SEED="${SEED}"
  TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR}"
  USE_SENDER_CACHE_ONLY=1
  SENDER_PATH="${SENDER_PATH}"
  READER_PATH="${READER_PATH}"
  SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES}"
  PACKET_LENGTH="${PACKET_LENGTH}"
  PACKET_PROJ_DIM="${PACKET_PROJ_DIM}"
  T_SEL="${T_SEL}"
  T_CAND="${T_CAND}"
  CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}"
  PACKET_POOLING_MODE="${PACKET_POOLING_MODE}"
  SENDER_ABLATION_MODE="${SENDER_ABLATION_MODE:-full}"
  SENDER_ABLATION_SEED="${SENDER_ABLATION_SEED:-${SEED}}"
  MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}"
  MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}"
)

run_eval_variant() {
  local variant="$1"
  local ablation_mode="$2"
  local layers="$3"
  local gate_mode="$4"
  local token_gate="$5"
  local kv_mapping="$6"
  local sharing="$7"
  local rank="$8"
  local checkpoint="$9"
  local is_retrain="${10:-0}"
  local output_dir="${RUN_DIR}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[receiver_ablation] mode=%s variant=%s ablation=%s layers=%s gate=%s kv=%s sharing=%s rank=%s\n' \
    "${MODE}" "${variant}" "${ablation_mode}" "${layers}" "${gate_mode}" "${kv_mapping}" "${sharing}" "${rank}"
  printf '[receiver_ablation] checkpoint=%s\n' "${checkpoint}"
  printf '[receiver_ablation] output=%s\n' "${output_dir}"

  local max_samples_env=(MAX_SAMPLES=)
  if [[ -n "${MAX_SAMPLES}" && "${MAX_SAMPLES}" != "all" ]]; then
    max_samples_env=(MAX_SAMPLES="${MAX_SAMPLES}")
  fi

  printf '%q ' \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
    "${TEST_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${RECEIVER_MODEL_NAME_OR_PATH}" \
    "${checkpoint}" "${TEST_SENDER_CACHE_DIR}" "${output_dir}/predictions.jsonl" "${output_dir}/summary.json" \
    > "${output_dir}/command.txt"
  printf '\n' >> "${output_dir}/command.txt"

  env \
    OMP_NUM_THREADS="${OMP_NUM_THREADS_OVERRIDE:-1}" \
    "${common_env[@]}" \
    "${max_samples_env[@]}" \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    ABLATION_NAME="${variant}" \
    RECEIVER_INJECT_LAYER_INDICES="${layers}" \
    RECEIVER_PROJECTION_RANK="${rank}" \
    RECEIVER_USE_TOKEN_GATE="${token_gate}" \
    RECEIVER_ABLATION_MODE="${ablation_mode}" \
    RECEIVER_GATE_MODE="${gate_mode}" \
    RECEIVER_KV_MAPPING="${kv_mapping}" \
    RECEIVER_ADAPTER_SHARING="${sharing}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    IS_EVAL_ONLY="$([[ "${is_retrain}" == "1" ]] && printf 0 || printf 1)" \
    IS_RETRAIN="${is_retrain}" \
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
  local ablation_mode="$2"
  local layers="$3"
  local gate_mode="$4"
  local token_gate="$5"
  local kv_mapping="$6"
  local sharing="$7"
  local rank="$8"
  local output_dir="${CHECKPOINT_ROOT}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[receiver_ablation] train variant=%s ablation=%s layers=%s gate=%s kv=%s sharing=%s rank=%s\n' \
    "${variant}" "${ablation_mode}" "${layers}" "${gate_mode}" "${kv_mapping}" "${sharing}" "${rank}"
  printf '[receiver_ablation] train_output=%s\n' "${output_dir}"

  env \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    SEED="${SEED}" \
    USE_SENDER_CACHE_ONLY=1 \
    TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR}" \
    VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR}" \
    SENDER_PATH="${SENDER_PATH}" \
    READER_PATH="${READER_PATH}" \
    SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES}" \
    RECEIVER_INJECT_LAYER_INDICES="${layers}" \
    PACKET_LENGTH="${PACKET_LENGTH}" \
    PACKET_PROJ_DIM="${PACKET_PROJ_DIM}" \
    T_SEL="${T_SEL}" \
    T_CAND="${T_CAND}" \
    CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}" \
    PACKET_POOLING_MODE="${PACKET_POOLING_MODE}" \
    RECEIVER_PROJECTION_RANK="${rank}" \
    RECEIVER_USE_TOKEN_GATE="${token_gate}" \
    RECEIVER_ABLATION_MODE="${ablation_mode}" \
    RECEIVER_GATE_MODE="${gate_mode}" \
    RECEIVER_KV_MAPPING="${kv_mapping}" \
    RECEIVER_ADAPTER_SHARING="${sharing}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS}" \
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES}" \
    TRAIN_SUBSET_MODE="${TRAIN_SUBSET_MODE}" \
    TRAIN_SUBSET_SEED="${TRAIN_SUBSET_SEED}" \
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
  "full:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "no_injection:no_receiver_injection:${BASE_RECEIVER_INJECT_LAYER_INDICES}:zero:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "gate_zero:gate_zero:${BASE_RECEIVER_INJECT_LAYER_INDICES}:zero:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "gate_one:gate_one:${BASE_RECEIVER_INJECT_LAYER_INDICES}:one:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "no_gate:no_gate:${BASE_RECEIVER_INJECT_LAYER_INDICES}:one:0:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "fixed_gate:fixed_gate:${BASE_RECEIVER_INJECT_LAYER_INDICES}:fixed:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "mean_packet_read:mean_packet_read:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "linear_add:linear_add:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "no_memory_bus:no_memory_bus:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
)

IFS=, read -ra single_layers <<<"${SINGLE_LAYER_SWEEP}"
for layer in "${single_layers[@]}"; do
  eval_only_variants+=("only_layer_${layer}:full:${layer}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}")
done

eval_only_variants+=(
  "layer_group_early:full:${EARLY_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_middle:full:${MIDDLE_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_late:full:${LATE_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_midlate:full:${MIDLATE_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
)

retrain_variants=(
  "full:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "only_layer_10:full:10:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "no_gate:no_gate:${BASE_RECEIVER_INJECT_LAYER_INDICES}:one:0:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "mean_packet_read:mean_packet_read:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "linear_add:linear_add:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "no_memory_bus:no_memory_bus:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_early:full:${EARLY_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_middle:full:${MIDDLE_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "layer_group_late:full:${LATE_RECEIVER_LAYERS}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
  "shared_adapter:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:shared:${BASE_RECEIVER_PROJECTION_RANK}"
  "rank16:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:16"
  "rank32:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:32"
  "rank128:full:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:separate:per_layer:128"
  "kv_shared_projection:kv_shared_projection:${BASE_RECEIVER_INJECT_LAYER_INDICES}:learned:${BASE_RECEIVER_USE_TOKEN_GATE}:shared:per_layer:${BASE_RECEIVER_PROJECTION_RANK}"
)

should_run_variant() {
  local variant="$1"
  if [[ -z "${SELECTED_VARIANTS}" ]]; then
    return 0
  fi
  local selected
  IFS=, read -ra selected <<<"${SELECTED_VARIANTS}"
  for selected in "${selected[@]}"; do
    if [[ "${selected}" == "${variant}" ]]; then
      return 0
    fi
  done
  return 1
}

if [[ "${MODE}" == "eval_only" ]]; then
  for spec in "${eval_only_variants[@]}"; do
    IFS=: read -r variant ablation layers gate token_gate kv sharing rank <<<"${spec}"
    should_run_variant "${variant}" || continue
    run_eval_variant "${variant}" "${ablation}" "${layers}" "${gate}" "${token_gate}" "${kv}" "${sharing}" "${rank}" "${CKPT}" 0
  done
  "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_receiver_ablation.py" \
    --run_dir "${RUN_DIR}" \
    --metric "${PLOT_METRIC:-cleaned_f1}"
elif [[ "${MODE}" == "retrain" ]]; then
  for spec in "${retrain_variants[@]}"; do
    IFS=: read -r variant ablation layers gate token_gate kv sharing rank <<<"${spec}"
    should_run_variant "${variant}" || continue
    run_train_variant "${variant}" "${ablation}" "${layers}" "${gate}" "${token_gate}" "${kv}" "${sharing}" "${rank}"
  done
else
  for spec in "${retrain_variants[@]}"; do
    IFS=: read -r variant ablation layers gate token_gate kv sharing rank <<<"${spec}"
    should_run_variant "${variant}" || continue
    checkpoint="${CHECKPOINT_ROOT}/${variant}/checkpoint_final.pt"
    run_eval_variant "${variant}" "${ablation}" "${layers}" "${gate}" "${token_gate}" "${kv}" "${sharing}" "${rank}" "${checkpoint}" 1
  done
  "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_receiver_ablation.py" \
    --run_dir "${RUN_DIR}" \
    --metric "${PLOT_METRIC:-cleaned_f1}"
fi

printf '\n[receiver_ablation] done: %s\n' "${RUN_DIR}"
