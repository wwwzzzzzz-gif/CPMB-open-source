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
SPLIT="${SPLIT:-validation}"
MODE="${MODE:-eval_only}"
RUN_NAME="${RUN_NAME:-hotpotqa_longqa_ce_m32_375step_train3k}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/sender_ablation}"
TRAIN_ROOT="${TRAIN_ROOT:-${PROJECT_ROOT}/artifacts/checkpoints/train/sender_ablation}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3}"
CKPT="${CKPT:-${PROJECT_ROOT}/artifacts/checkpoints/train/hotpotqa_longqa_v01/hotpotqa_longqa_ce_m32_375step_train3k/checkpoint_final.pt}"

TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_${SPLIT}.jsonl}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_${SPLIT}}"
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_${SPLIT}}"

TRAIN_INPUT_PATH="${TRAIN_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_train.jsonl}"
VALIDATION_INPUT_PATH="${VALIDATION_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_validation.jsonl}"
TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_train}"
VALIDATION_SENDER_CACHE_DIR="${VALIDATION_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_validation}"
TRAIN_TEACHER_CACHE_DIR="${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_train}"
VALIDATION_TEACHER_CACHE_DIR="${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_validation}"

MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS:-${MAX_NEW_TOKENS}}"

SENDER_PATH="${SENDER_PATH:-final_v2}"
READER_PATH="${READER_PATH:-final_v2}"
FULL_SENDER_LAYER_INDICES="${FULL_SENDER_LAYER_INDICES:-12,16,20,24}"
RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
PACKET_LENGTH="${PACKET_LENGTH:-32}"
PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
T_SEL="${T_SEL:-192}"
T_CAND="${T_CAND:-288}"
CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE:-1}"
METRIC="${METRIC:-f1}"
PREDICTION_CLEANER="${PREDICTION_CLEANER:-c2c_like}"

RUN_DIR="${OUT_ROOT}/${DATASET}/${RUN_NAME}_${MODE}"

if [[ "${MODE}" != "eval_only" && "${MODE}" != "retrain" && "${MODE}" != "eval_retrained" ]]; then
  printf 'MODE must be one of: eval_only, retrain, eval_retrained\n' >&2
  exit 1
fi

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    printf 'missing %s: %s\n' "${label}" "${path}" >&2
    exit 1
  fi
}

require_dir() {
  local path="$1"
  local label="$2"
  if [[ ! -d "${path}" ]]; then
    printf 'missing %s: %s\n' "${label}" "${path}" >&2
    exit 1
  fi
}

variant_mode() {
  case "$1" in
    full|single_layer_l16|single_layer_l20|layer_group_early|layer_group_middle|layer_group_late|layer_group_midlate|no_low_rank)
      printf 'full'
      ;;
    random_token|v_norm_only|k_relevance_only|no_k_guided|no_redundancy_removal|no_cross_layer_fusion|mean_pooling)
      printf '%s' "$1"
      ;;
    *)
      printf 'unknown variant: %s\n' "$1" >&2
      exit 1
      ;;
  esac
}

variant_layers() {
  case "$1" in
    single_layer_l16) printf '16' ;;
    single_layer_l20) printf '20' ;;
    layer_group_early) printf '12,16' ;;
    layer_group_middle) printf '16,20' ;;
    layer_group_late) printf '20,24' ;;
    layer_group_midlate) printf '16,20,24' ;;
    *) printf '%s' "${FULL_SENDER_LAYER_INDICES}" ;;
  esac
}

variant_pooling() {
  case "$1" in
    no_low_rank) printf 'simple' ;;
    *) printf '%s' "${PACKET_POOLING_MODE}" ;;
  esac
}

variant_candidate_pool_mode() {
  case "$1" in
    single_layer_l16|single_layer_l20|layer_group_early|layer_group_middle|layer_group_late|layer_group_midlate)
      printf 'manual'
      ;;
    *) printf '%s' "${CANDIDATE_POOL_MODE}" ;;
  esac
}

default_eval_variants=(
  full
  random_token
  v_norm_only
  k_relevance_only
  no_redundancy_removal
  single_layer_l16
  no_cross_layer_fusion
  mean_pooling
)
default_retrain_variants=(
  full
  random_token
  v_norm_only
  no_redundancy_removal
  single_layer_l16
  no_cross_layer_fusion
)

parse_variants() {
  local raw="$1"
  if [[ -n "${raw}" ]]; then
    # shellcheck disable=SC2206
    VARIANTS=(${raw//,/ })
  elif [[ "${MODE}" == "eval_only" ]]; then
    VARIANTS=("${default_eval_variants[@]}")
  else
    VARIANTS=("${default_retrain_variants[@]}")
  fi
}

run_eval_variant() {
  local variant="$1"
  local checkpoint="$2"
  local ablation_mode layers pooling pool_mode output_dir
  ablation_mode="$(variant_mode "${variant}")"
  layers="$(variant_layers "${variant}")"
  pooling="$(variant_pooling "${variant}")"
  pool_mode="$(variant_candidate_pool_mode "${variant}")"
  output_dir="${RUN_DIR}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[sender_ablation] mode=%s variant=%s output=%s\n' "${MODE}" "${variant}" "${output_dir}"
  printf '[sender_ablation] dataset=%s split=%s max_samples=%s eval_only=%s retrain=%s\n' \
    "${DATASET}" "${SPLIT}" "${MAX_SAMPLES}" \
    "$([[ "${MODE}" == "eval_only" ]] && printf true || printf false)" \
    "$([[ "${MODE}" == "retrain" ]] && printf true || printf false)"
  printf '[sender_ablation] checkpoint=%s\n' "${checkpoint}"
  printf '[sender_ablation] sender_ablation_mode=%s sender_layers=%s candidate_pool=%s packet_pooling=%s\n' \
    "${ablation_mode}" "${layers}" "${pool_mode}" "${pooling}"

  local max_samples_env=()
  if [[ -n "${MAX_SAMPLES}" && "${MAX_SAMPLES}" != "all" ]]; then
    max_samples_env=(MAX_SAMPLES="${MAX_SAMPLES}")
  fi

  env -u MAX_SAMPLES \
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
    CANDIDATE_POOL_MODE="${pool_mode}" \
    PACKET_POOLING_MODE="${pooling}" \
    SENDER_ABLATION_MODE="${ablation_mode}" \
    SENDER_ABLATION_SEED="${SEED}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    PACKET_PERTURBATION_MODE=normal \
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
  local ablation_mode layers pooling pool_mode output_dir validation_dir
  ablation_mode="$(variant_mode "${variant}")"
  layers="$(variant_layers "${variant}")"
  pooling="$(variant_pooling "${variant}")"
  pool_mode="$(variant_candidate_pool_mode "${variant}")"
  output_dir="${TRAIN_ROOT}/${DATASET}/${RUN_NAME}_${variant}"
  validation_dir="${OUT_ROOT}/${DATASET}/${RUN_NAME}_retrain_validation/${variant}"
  mkdir -p "${output_dir}" "${validation_dir}"

  printf '\n[sender_ablation] mode=retrain variant=%s output=%s\n' "${variant}" "${output_dir}"
  printf '[sender_ablation] sender_ablation_mode=%s sender_layers=%s candidate_pool=%s packet_pooling=%s\n' \
    "${ablation_mode}" "${layers}" "${pool_mode}" "${pooling}"

  env \
    USE_SENDER_CACHE_ONLY=1 \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    SEED="${SEED}" \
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
    CANDIDATE_POOL_MODE="${pool_mode}" \
    PACKET_POOLING_MODE="${pooling}" \
    SENDER_ABLATION_MODE="${ablation_mode}" \
    SENDER_ABLATION_SEED="${SEED}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_EVAL_NEW_TOKENS="${MAX_EVAL_NEW_TOKENS}" \
    VALIDATION_RESULTS_DIR="${validation_dir}" \
    MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}" \
    MAX_VALIDATION_SAMPLES="${MAX_VALIDATION_SAMPLES:-}" \
    MAX_STEPS="${MAX_STEPS:-}" \
    "${PROJECT_ROOT}/cpmb/scripts/train/run_cpmb_train.sh" \
      "${TRAIN_INPUT_PATH}" \
      "${VALIDATION_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${TRAIN_SENDER_CACHE_DIR}" \
      "${VALIDATION_SENDER_CACHE_DIR}" \
      "${output_dir}"
}

parse_variants "${VARIANTS:-}"

if [[ "${MODE}" == "eval_only" ]]; then
  require_file "${TEST_INPUT_PATH}" "TEST_INPUT_PATH"
  require_dir "${TEST_SENDER_CACHE_DIR}" "TEST_SENDER_CACHE_DIR"
  require_file "${CKPT}" "CKPT"
  for variant in "${VARIANTS[@]}"; do
    run_eval_variant "${variant}" "${CKPT}"
  done
elif [[ "${MODE}" == "retrain" ]]; then
  require_file "${TRAIN_INPUT_PATH}" "TRAIN_INPUT_PATH"
  require_file "${VALIDATION_INPUT_PATH}" "VALIDATION_INPUT_PATH"
  require_dir "${TRAIN_SENDER_CACHE_DIR}" "TRAIN_SENDER_CACHE_DIR"
  require_dir "${VALIDATION_SENDER_CACHE_DIR}" "VALIDATION_SENDER_CACHE_DIR"
  for variant in "${VARIANTS[@]}"; do
    run_train_variant "${variant}"
  done
elif [[ "${MODE}" == "eval_retrained" ]]; then
  require_file "${TEST_INPUT_PATH}" "TEST_INPUT_PATH"
  require_dir "${TEST_SENDER_CACHE_DIR}" "TEST_SENDER_CACHE_DIR"
  for variant in "${VARIANTS[@]}"; do
    retrained_ckpt="${TRAIN_ROOT}/${DATASET}/${RUN_NAME}_${variant}/checkpoint_final.pt"
    require_file "${retrained_ckpt}" "retrained checkpoint for ${variant}"
    run_eval_variant "${variant}" "${retrained_ckpt}"
  done
fi

printf '\n[sender_ablation] building tables and figures in %s\n' "${RUN_DIR}"
"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_sender_ablation.py" \
  --run_dir "${RUN_DIR}" \
  --dataset "${DATASET}" \
  --run_name "${RUN_NAME}" \
  --metric "${METRIC}" \
  --mode "${MODE}" \
  --prediction_cleaner "${PREDICTION_CLEANER}"

printf '[sender_ablation] done: %s\n' "${RUN_DIR}"
