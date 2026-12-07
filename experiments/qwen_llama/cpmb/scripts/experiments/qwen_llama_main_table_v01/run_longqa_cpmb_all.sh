#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
RUNNER="${SCRIPT_DIR}/run.sh"
DATASETS=(hotpotqa_lb musique_lb qasper 2wiki)

export MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-4096}"
export MAX_RECEIVER_LENGTH="${MAX_RECEIVER_LENGTH:-4096}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
export PACKET_LENGTH="${PACKET_LENGTH:-32}"
export PACKET_PROJ_DIM="${PACKET_PROJ_DIM:-256}"
export SENDER_LAYER_INDICES="${SENDER_LAYER_INDICES:-12,16,20,24}"
export RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
export SENDER_PROJECTION_RANK="${SENDER_PROJECTION_RANK:-64}"
export RECEIVER_PROJECTION_RANK="${RECEIVER_PROJECTION_RANK:-64}"
export EPOCHS="${EPOCHS:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
export CE_WEIGHT="${CE_WEIGHT:-1.0}"
export KD_WEIGHT="${KD_WEIGHT:-0.0}"
export VALIDATE_EVERY_STEPS="${VALIDATE_EVERY_STEPS:-0}"
export CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-500}"
export SEED="${SEED:-42}"

for dataset in "${DATASETS[@]}"; do
  printf '\n==================================================\n'
  printf 'CPMB dataset=%s stage=cache\n' "${dataset}"
  printf '==================================================\n'
  "${RUNNER}" "${dataset}" cpmb cache

  printf '\n==================================================\n'
  printf 'CPMB dataset=%s stage=train\n' "${dataset}"
  printf '==================================================\n'
  "${RUNNER}" "${dataset}" cpmb train

  printf '\n==================================================\n'
  printf 'CPMB dataset=%s stage=eval\n' "${dataset}"
  printf '==================================================\n'
  "${RUNNER}" "${dataset}" cpmb eval

  summary="${PROJECT_ROOT}/outputs/main_table/qwen_llama_v01/${dataset}/cpmb/summary.json"
  "${PYTHON_BIN:-python}" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); print("[cpmb_result] dataset={} EM={:.4f} F1={:.4f} samples={}".format(sys.argv[2], d["exact_match"], d["token_f1"], d["total"]))' \
    "${summary}" "${dataset}"

  if [[ "${CLEAN_CACHE_AFTER_DATASET:-1}" == "1" ]]; then
    cache_dir="${PROJECT_ROOT}/artifacts/cache/main_table/qwen_llama_v01/${dataset}/cpmb_train"
    find "${cache_dir}" -maxdepth 1 -type f -name '*.pt' -delete
    rmdir "${cache_dir}" 2>/dev/null || true
    printf '[cpmb_cache] removed completed dataset cache: %s\n' "${cache_dir}"
  fi
done
