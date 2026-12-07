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

STAGE="${STAGE:-all}"
SAMPLE_SIZE="${SAMPLE_SIZE:-3000}"
TRAIN_SEED="${TRAIN_SEED:-42}"
SUBSET_SEED="${SUBSET_SEED:-$(${PYTHON_EXEC} -c 'import secrets; print(secrets.randbits(31))')}"
RUN_NAME="${RUN_NAME:-hotpotqa_receiver_layer10_random3000_seed${SUBSET_SEED}}"

RAW_TRAIN_PATH="${RAW_TRAIN_PATH:-${PROJECT_ROOT}/artifacts/data/raw/hotpotqa/distractor/converted_json/hotpot_train_v1.1.json}"
TEST_INPUT_PATH="${TEST_INPUT_PATH:-${PROJECT_ROOT}/artifacts/data/processed/hotpotqa_longqa/hotpotqa_test.jsonl}"
SENDER_MODEL_NAME_OR_PATH="${SENDER_MODEL_NAME_OR_PATH:-${CPMB_MODEL_ROOT}/Llama-3.1-8B-Instruct}"

SUBSET_ROOT="${SUBSET_ROOT:-${PROJECT_ROOT}/artifacts/data/sampled/hotpotqa_layer10/${RUN_NAME}}"
SUBSET_PATH="${SUBSET_PATH:-${SUBSET_ROOT}/hotpotqa_train_random${SAMPLE_SIZE}.jsonl}"
SUBSET_MANIFEST_PATH="${SUBSET_MANIFEST_PATH:-${SUBSET_ROOT}/subset_manifest.json}"
TRAIN_SENDER_CACHE_ROOT="${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_layer10_random"
TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR:-${TRAIN_SENDER_CACHE_ROOT}/${RUN_NAME}}"
KEEP_TRAIN_CACHE="${KEEP_TRAIN_CACHE:-0}"
RUN_DIR="${PROJECT_ROOT}/outputs/cpmb_results/receiver_ablation/hotpotqa_longqa/${RUN_NAME}"

if [[ "${STAGE}" != "all" && "${STAGE}" != "prepare" && "${STAGE}" != "train" && "${STAGE}" != "eval" ]]; then
  printf 'STAGE must be one of: all, prepare, train, eval\n' >&2
  exit 1
fi

printf '[layer10_random3000] run_name=%s subset_seed=%s train_seed=%s stage=%s\n' \
  "${RUN_NAME}" "${SUBSET_SEED}" "${TRAIN_SEED}" "${STAGE}"
printf '[layer10_random3000] subset=%s\n' "${SUBSET_PATH}"
printf '[layer10_random3000] fixed_test=%s\n' "${TEST_INPUT_PATH}"

if [[ "${STAGE}" == "all" || "${STAGE}" == "prepare" ]]; then
  "${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/scripts/data/sample_hotpotqa_train.py" \
    --input_path "${RAW_TRAIN_PATH}" \
    --output_path "${SUBSET_PATH}" \
    --manifest_path "${SUBSET_MANIFEST_PATH}" \
    --sample_size "${SAMPLE_SIZE}" \
    --seed "${SUBSET_SEED}"

  mkdir -p "${RUN_DIR}"
  cp "${SUBSET_MANIFEST_PATH}" "${RUN_DIR}/subset_manifest.json"

  SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}" \
  MAX_SENDER_INPUT_LENGTH="${MAX_SENDER_INPUT_LENGTH:-4096}" \
  MAX_SAMPLES="${SAMPLE_SIZE}" \
    "${PROJECT_ROOT}/cpmb/scripts/data/build_packet_cache.sh" \
      "${SUBSET_PATH}" \
      "${SENDER_MODEL_NAME_OR_PATH}" \
      "${TRAIN_SENDER_CACHE_DIR}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "train" ]]; then
  if [[ ! -f "${SUBSET_PATH}" || ! -f "${SUBSET_MANIFEST_PATH}" ]]; then
    printf 'Prepared subset is missing. Run STAGE=prepare first: %s\n' "${SUBSET_PATH}" >&2
    exit 1
  fi
  MODE=retrain \
  RUN_NAME="${RUN_NAME}" \
  SEED="${TRAIN_SEED}" \
  MAX_TRAIN_SAMPLES="${SAMPLE_SIZE}" \
  TRAIN_SUBSET_MODE=first \
  TRAIN_SUBSET_SEED="${SUBSET_SEED}" \
  SELECTED_VARIANTS=only_layer_10 \
  TRAIN_INPUT_PATH="${SUBSET_PATH}" \
  TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR}" \
    "${PROJECT_ROOT}/cpmb/scripts/experiments/llama_mistral_v03/run_receiver_ablation.sh"

  if [[ "${KEEP_TRAIN_CACHE}" == "0" && "${TRAIN_SENDER_CACHE_DIR}" == "${TRAIN_SENDER_CACHE_ROOT}/"* ]]; then
    printf '[layer10_random3000] removing temporary train cache: %s\n' "${TRAIN_SENDER_CACHE_DIR}"
    rm -rf "${TRAIN_SENDER_CACHE_DIR}"
  fi
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "eval" ]]; then
  checkpoint="${RUN_DIR}/checkpoints/only_layer_10/checkpoint_final.pt"
  if [[ ! -f "${checkpoint}" ]]; then
    printf 'Layer 10 checkpoint is missing. Run STAGE=train first: %s\n' "${checkpoint}" >&2
    exit 1
  fi
  MODE=eval_retrained \
  MAX_SAMPLES=all \
  RUN_NAME="${RUN_NAME}" \
  SEED="${TRAIN_SEED}" \
  MAX_TRAIN_SAMPLES="${SAMPLE_SIZE}" \
  TRAIN_SUBSET_MODE=first \
  TRAIN_SUBSET_SEED="${SUBSET_SEED}" \
  SELECTED_VARIANTS=only_layer_10 \
  TRAIN_INPUT_PATH="${SUBSET_PATH}" \
  TRAIN_SENDER_CACHE_DIR="${TRAIN_SENDER_CACHE_DIR}" \
  TEST_INPUT_PATH="${TEST_INPUT_PATH}" \
    "${PROJECT_ROOT}/cpmb/scripts/experiments/llama_mistral_v03/run_receiver_ablation.sh"

  summary_path="${RUN_DIR}/only_layer_10/summary.json"
  "${PYTHON_EXEC}" -c \
    'import json, sys; data=json.load(open(sys.argv[1])); summary=data.get("summary", data); print("[layer10_random3000] EM={:.4f} F1={:.4f} samples={}".format(float(summary.get("cleaned_exact_match", 0.0)), float(summary.get("cleaned_f1", 0.0)), int(summary.get("num_samples", 0))))' \
    "${summary_path}"
fi

printf '[layer10_random3000] done run_name=%s subset_seed=%s\n' "${RUN_NAME}" "${SUBSET_SEED}"
printf '[layer10_random3000] result=%s/only_layer_10/summary.json\n' "${RUN_DIR}"
