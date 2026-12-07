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
RUN_NAME="${RUN_NAME:-hotpotqa_longqa_ce_m32_375step_train3k}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/cpmb_results/packet_semantics_ablation}"

SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${RECEIVER_MODEL_NAME_OR_PATH:-/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3}"
CKPT="${CKPT:-${PROJECT_ROOT}/artifacts/checkpoints/train/hotpotqa_longqa_v01/hotpotqa_longqa_ce_m32_375step_train3k/checkpoint_final.pt}"

TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_test.jsonl}"
TEST_SENDER_CACHE_DIR="${TEST_SENDER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_test}"
TEST_TEACHER_CACHE_DIR="${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/llama_mistral_v03/hotpotqa_longqa_test}"

MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
MISMATCH_OFFSET="${MISMATCH_OFFSET:-1}"

SENDER_PATH="${SENDER_PATH:-final_v2}"
READER_PATH="${READER_PATH:-final_v2}"
SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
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

if [[ ! -f "${TEST_INPUT_PATH}" ]]; then
  printf 'missing TEST_INPUT_PATH: %s\n' "${TEST_INPUT_PATH}" >&2
  exit 1
fi
if [[ ! -d "${TEST_SENDER_CACHE_DIR}" ]]; then
  printf 'missing TEST_SENDER_CACHE_DIR: %s\n' "${TEST_SENDER_CACHE_DIR}" >&2
  exit 1
fi
if [[ ! -f "${CKPT}" ]]; then
  printf 'missing CKPT: %s\n' "${CKPT}" >&2
  exit 1
fi

run_variant() {
  local variant="$1"
  local mode="$2"
  local output_dir="${RUN_DIR}/${variant}"
  mkdir -p "${output_dir}"

  printf '\n[packet_semantics_ablation] variant=%s mode=%s output=%s\n' "${variant}" "${mode}" "${output_dir}"
  printf '[packet_semantics_ablation] checkpoint=%s\n' "${CKPT}"
  printf '[packet_semantics_ablation] command: PACKET_PERTURBATION_MODE=%s MAX_SAMPLES=%s %s %s %s %s %s %s %s %s\n' \
    "${mode}" "${MAX_SAMPLES}" \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
    "${TEST_INPUT_PATH}" \
    "${SENDER_MODEL_NAME_OR_PATH}" \
    "${RECEIVER_MODEL_NAME_OR_PATH}" \
    "${CKPT}" \
    "${TEST_SENDER_CACHE_DIR}" \
    "${output_dir}/predictions.jsonl" \
    "${output_dir}/summary.json"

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
    SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES}" \
    RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES}" \
    PACKET_LENGTH="${PACKET_LENGTH}" \
    PACKET_PROJ_DIM="${PACKET_PROJ_DIM}" \
    T_SEL="${T_SEL}" \
    T_CAND="${T_CAND}" \
    CANDIDATE_POOL_MODE="${CANDIDATE_POOL_MODE}" \
    PACKET_POOLING_MODE="${PACKET_POOLING_MODE}" \
    RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK}" \
    RECEIVER_USE_TOKEN_GATE="${RECEIVER_USE_TOKEN_GATE}" \
    MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH}" \
    MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH}" \
    MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    PACKET_PERTURBATION_MODE="${mode}" \
    SHUFFLE_SEED="${SEED}" \
    RANDOM_PACKET_MODE="${RANDOM_PACKET_MODE:-match_rms}" \
    RANDOM_PACKET_STD="${RANDOM_PACKET_STD:-1.0}" \
    MISMATCH_OFFSET="${MISMATCH_OFFSET}" \
    "${max_samples_env[@]}" \
    "${PROJECT_ROOT}/cpmb/scripts/eval/run_cpmb_eval.sh" \
      "${TEST_INPUT_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${RECEIVER_MODEL_NAME_OR_PATH}" \
      "${CKPT}" \
      "${TEST_SENDER_CACHE_DIR}" \
      "${output_dir}/predictions.jsonl" \
      "${output_dir}/summary.json"
}

run_variant full normal
run_variant zero zero
run_variant random random
run_variant mismatched mismatched
run_variant same_label_mismatched same_label_mismatched
run_variant hard_negative hard_negative

printf '\n[packet_semantics_ablation] building tables and figures in %s\n' "${RUN_DIR}"
"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/analysis/plot_packet_semantics_ablation.py" \
  --run_dir "${RUN_DIR}" \
  --dataset "${DATASET}" \
  --run_name "${RUN_NAME}" \
  --metric f1

printf '[packet_semantics_ablation] done: %s\n' "${RUN_DIR}"
