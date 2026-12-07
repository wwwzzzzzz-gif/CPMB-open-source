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
RUN_NAME="${RUN_NAME:-hotpotqa_budget_ablation_eval}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/budget_ablation}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3}"
CKPT="${CKPT:-${PROJECT_ROOT}/artifacts/checkpoints/train/hotpotqa_longqa_v01/hotpotqa_longqa_ce_m32_375step_train3k/checkpoint_final.pt}"

TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_test.jsonl}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_test}"
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_test}"

SENDER_PATH="${SENDER_PATH:-final_v2}"
READER_PATH="${READER_PATH:-final_v2}"
SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
BASE_PACKET_LENGTH="${PACKET_LENGTH:-32}"
BASE_PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
T_SEL="${T_SEL:-192}"
T_CAND="${T_CAND:-288}"
CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE:-auto_band}"
PACKET_POOLING_MODE="${PACKET_POOLING_MODE:-low_rank_v1}"
RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
BUDGET_BYTES_PER_ELEMENT="${BUDGET_BYTES_PER_ELEMENT:-2}"

PACKET_M_VALUES="${PACKET_M_VALUES:-4 8 16 32}"
PACKET_DZ_VALUES="${PACKET_DZ_VALUES:-64 128 256}"
ISO_COST_VARIANTS="${ISO_COST_VARIANTS:-m16_d256 m32_d128}"
RUN_DIR="${OUT_ROOT}/${DATASET}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

common_env=(
  DATASET="${DATASET}"
  SPLIT="${SPLIT}"
  SEED="${SEED}"
  TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR}"
  USE_SENDER_CACHE_ONLY=1
  SENDER_PATH="${SENDER_PATH}"
  READER_PATH="${READER_PATH}"
  SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES}"
  RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES}"
  PACKET_LENGTH="${BASE_PACKET_LENGTH}"
  PACKET_PROJ_DIM="${BASE_PACKET_PROJ_DIM}"
  T_SEL="${T_SEL}"
  T_CAND="${T_CAND}"
  CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}"
  PACKET_POOLING_MODE="${PACKET_POOLING_MODE}"
  RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}"
  MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}"
  MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
  COMMUNICATION_BUDGET_MODE=eval_mask
  BUDGET_MASK_MODE=prefix
  BUDGET_BYTES_PER_ELEMENT="${BUDGET_BYTES_PER_ELEMENT}"
  TEXT_BASELINE_SCORE="${TEXT_BASELINE_SCORE:-}"
  FULL_BUDGET_SCORE="${FULL_BUDGET_SCORE:-}"
  NO_COMM_SCORE="${NO_COMM_SCORE:-}"
  FULL_KV_NUM_LAYERS="${FULL_KV_NUM_LAYERS:-32}"
  FULL_KV_NUM_KV_HEADS="${FULL_KV_NUM_KV_HEADS:-8}"
  FULL_KV_HEAD_DIM="${FULL_KV_HEAD_DIM:-128}"
)

run_variant() {
  local variant="$1"
  local slots="$2"
  local dim="$3"
  local output_dir="${RUN_DIR}/${variant}"
  mkdir -p "${output_dir}"

  local max_samples_env=(MAX_SAMPLES=)
  if [[ -n "${MAX_SAMPLES}" && "${MAX_SAMPLES}" != "all" ]]; then
    max_samples_env=(MAX_SAMPLES="${MAX_SAMPLES}")
  fi

  printf '\n[budget_ablation_eval] variant=%s requested_M=%s requested_dz=%s checkpoint=%s\n' \
    "${variant}" "${slots}" "${dim}" "${CKPT}"
  printf '[budget_ablation_eval] output=%s\n' "${output_dir}"

  printf '%q ' env "${common_env[@]}" "${max_samples_env[@]}" \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" ABLATION_NAME="${variant}" \
    EVAL_PACKET_SLOTS="${slots}" EVAL_PACKET_DIM="${dim}" \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
    "${TEST_INPUT_PATH}" "${SENDER_MODEL_NAME_OR_PATH}" "${RECEIVER_MODEL_NAME_OR_PATH}" \
    "${CKPT}" "${TEST_SENDER_CACHE_DIR}" "${output_dir}/predictions.jsonl" "${output_dir}/summary.json" \
    > "${output_dir}/command.txt"
  printf '\n' >> "${output_dir}/command.txt"

  env OMP_NUM_THREADS="${OMP_NUM_THREADS_OVERRIDE:-1}" \
    "${common_env[@]}" \
    "${max_samples_env[@]}" \
    EXPERIMENT_NAME="${RUN_NAME}_${variant}" \
    ABLATION_NAME="${variant}" \
    EVAL_PACKET_SLOTS="${slots}" \
    EVAL_PACKET_DIM="${dim}" \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
      "${TEST_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${CKPT}" \
      "${TEST_SENDER_CACHE_DIR}" \
      "${output_dir}/predictions.jsonl" \
      "${output_dir}/summary.json"
}

run_variant "full_budget_m${BASE_PACKET_LENGTH}_d${BASE_PACKET_PROJ_DIM}" "${BASE_PACKET_LENGTH}" "${BASE_PACKET_PROJ_DIM}"

for m in ${PACKET_M_VALUES}; do
  run_variant "slot_m${m}_d${BASE_PACKET_PROJ_DIM}" "${m}" "${BASE_PACKET_PROJ_DIM}"
done

for dz in ${PACKET_DZ_VALUES}; do
  run_variant "dim_m${BASE_PACKET_LENGTH}_d${dz}" "${BASE_PACKET_LENGTH}" "${dz}"
done

for combo in ${ISO_COST_VARIANTS}; do
  if [[ "${combo}" =~ ^m([0-9]+)_d([0-9]+)$ ]]; then
    run_variant "iso_${combo}" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
  else
    printf '[budget_ablation_eval] skip malformed ISO_COST_VARIANTS entry: %s\n' "${combo}" >&2
  fi
done

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/summarize_budget_ablation.py" "${RUN_DIR}"
"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_budget_ablation.py" "${RUN_DIR}" || true

printf '\n[budget_ablation_eval] complete: %s\n' "${RUN_DIR}"
