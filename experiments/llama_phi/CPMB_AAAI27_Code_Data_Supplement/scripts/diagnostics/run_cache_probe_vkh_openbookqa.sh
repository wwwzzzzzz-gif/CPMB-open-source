#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="$PWD/cpmb/src:${PYTHONPATH:-}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
else
  PYTHON_EXEC="python"
fi

# Set DATA_PATH to a local OpenBookQA JSONL directory or file before running.
"${PYTHON_EXEC}" -m cpmb.eval.cache_probe_vkh \
  --mode all \
  --model_name_or_path "${MODEL_PATH:-models/Llama-3.1-8B-Instruct}" \
  --dataset_name openbookqa \
  --dataset_path "${DATA_PATH:-artifacts/data/processed/openbookqa}" \
  --output_dir "${OUTPUT_DIR:-outputs/cache_probe_vkh_v01/openbookqa_llama}" \
  --split_train "${SPLIT_TRAIN:-train}" \
  --split_val "${SPLIT_VAL:-validation}" \
  --split_test "${SPLIT_TEST:-test}" \
  --max_length "${MAX_LENGTH:-2048}" \
  --max_samples_train "${MAX_SAMPLES_TRAIN:--1}" \
  --max_samples_val "${MAX_SAMPLES_VAL:--1}" \
  --max_samples_test "${MAX_SAMPLES_TEST:--1}" \
  --layers "${LAYERS:-0,4,8,12,16,20,24,28,31}" \
  --selection_m "${SELECTION_M:-32}" \
  --dedup_threshold "${DEDUP_THRESHOLD:-0.85}" \
  --probe_epochs "${PROBE_EPOCHS:-50}" \
  --probe_lr "${PROBE_LR:-1e-3}" \
  --probe_weight_decay "${PROBE_WEIGHT_DECAY:-1e-4}" \
  --batch_size "${BATCH_SIZE:-32}" \
  --feature_batch_size "${FEATURE_BATCH_SIZE:-1}" \
  --seed "${SEED:-42}" \
  --device "${DEVICE:-auto}" \
  --torch_dtype "${TORCH_DTYPE:-auto}"
