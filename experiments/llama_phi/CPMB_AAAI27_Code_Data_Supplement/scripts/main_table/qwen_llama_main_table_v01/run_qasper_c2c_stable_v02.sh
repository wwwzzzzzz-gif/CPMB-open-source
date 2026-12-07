#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
source ${CPMB_ROOT}/miniconda3/etc/profile.d/conda.sh
conda activate cpmb

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/cpmb/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export C2C_GRADIENT_CHECKPOINTING="${C2C_GRADIENT_CHECKPOINTING:-0}"

PYTHON=${CPMB_ROOT}/miniconda3/envs/cpmb/bin/python
SENDER=${CPMB_MODEL_ROOT}/Qwen2.5-7B-Instruct
RECEIVER=${CPMB_MODEL_ROOT}/Llama-3.1-8B-Instruct
TRAIN=artifacts/data/processed/qasper/qasper_train.jsonl
VALID=artifacts/data/processed/qasper/qasper_validation.jsonl
TRAIN_CACHE=artifacts/cache/main_table/qwen_llama_v01/qasper/c2c_train
VALID_CACHE=artifacts/cache/main_table/qwen_llama_v01/qasper/c2c_validation_stable_v02_200
CHECKPOINT_DIR=artifacts/checkpoints/main_table/qwen_llama_v01/qasper/c2c_stable_v02
OUTPUT_ROOT=outputs/main_table/qwen_llama_v01/qasper_c2c_stable_v02_prefix4096_cross_eval

for path in "${SENDER}" "${RECEIVER}"; do
  [[ -d "${path}" ]] || { printf 'Missing model: %s\n' "${path}" >&2; exit 2; }
done
for path in "${TRAIN}" "${VALID}"; do
  [[ -f "${path}" ]] || { printf 'Missing dataset: %s\n' "${path}" >&2; exit 2; }
done

available_kib="$(df --output=avail "${PROJECT_ROOT}" | tail -1 | tr -d ' ')"
required_kib=$((15 * 1024 * 1024))
if (( available_kib < required_kib )); then
  printf 'Insufficient disk: need at least 15 GiB free, available %.1f GiB\n' \
    "$("${PYTHON}" -c "print(${available_kib}/1024/1024)")" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_CACHE}/manifest.json" ]]; then
  printf '\n[stage] build Qasper train C2C sender K/V cache\n'
  "${PYTHON}" -m cpmb.train.build_c2c_question_kv_cache \
    --input_path "${TRAIN}" \
    --split train \
    --sender_model_name_or_path "${SENDER}" \
    --output_cache_dir "${TRAIN_CACHE}" \
    --sender_layer_indices 12,16,20,24 \
    --max_context_tokens 4096 \
    --max_sender_input_length 4096 \
    --dtype bf16
else
  printf '\n[stage] reuse train cache: %s\n' "${TRAIN_CACHE}"
fi

if [[ ! -f "${VALID_CACHE}/manifest.json" ]]; then
  printf '\n[stage] build fixed 200-sample validation C2C sender K/V cache\n'
  "${PYTHON}" -m cpmb.train.build_c2c_question_kv_cache \
    --input_path "${VALID}" \
    --split validation \
    --sender_model_name_or_path "${SENDER}" \
    --output_cache_dir "${VALID_CACHE}" \
    --sender_layer_indices 12,16,20,24 \
    --max_context_tokens 4096 \
    --max_sender_input_length 4096 \
    --max_samples 200 \
    --dtype bf16
else
  printf '\n[stage] reuse validation cache: %s\n' "${VALID_CACHE}"
fi

printf '\n[stage] train C2C v02 with EOS, shared prompt, K/V normalization, and validation\n'
"${PYTHON}" -m cpmb.train.train_c2c_qasper \
  --train_input_path "${TRAIN}" \
  --validation_input_path "${VALID}" \
  --sender_model_name_or_path "${SENDER}" \
  --receiver_model_name_or_path "${RECEIVER}" \
  --sender_kv_cache_dir "${TRAIN_CACHE}" \
  --sender_kv_cache_split train \
  --validation_sender_kv_cache_dir "${VALID_CACHE}" \
  --output_dir "${CHECKPOINT_DIR}" \
  --seed 42 \
  --sender_layer_indices 12,16,20,24 \
  --receiver_layer_indices 10,18,26 \
  --receiver_context_mode question_only \
  --fuser_rank 64 \
  --c2c_comm_ratio_to_cpmb 1.0 \
  --cpmb_slots 32 \
  --cpmb_latent_dim 256 \
  --c2c_token_selection_strategy uniform_stride \
  --normalize_kv 1 \
  --max_sender_input_length 4096 \
  --max_receiver_input_length 4096 \
  --epochs 3 \
  --batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-5 \
  --weight_decay 0.01 \
  --max_validation_samples 200 \
  --max_eval_new_tokens 32 \
  --validate_every_steps 0 \
  --validate_fusion_control 1 \
  --checkpoint_every_steps 0 \
  --bf16 1

CHECKPOINT="${CHECKPOINT_DIR}/checkpoint_best.pt"
if [[ ! -f "${CHECKPOINT}" ]]; then
  CHECKPOINT="${CHECKPOINT_DIR}/checkpoint_final.pt"
fi
printf '\n[stage] selected checkpoint: %s\n' "${CHECKPOINT}"

run_eval() {
  local dataset="$1"
  local input_path="$2"
  local output_dir="${OUTPUT_ROOT}/${dataset}"
  printf '\n[stage] evaluate %s\n' "${dataset}"
  "${PYTHON}" -m cpmb.eval.eval_c2c_qasper \
    --input_path "${input_path}" \
    --split test \
    --dataset "${dataset}" \
    --sender_model_name_or_path "${SENDER}" \
    --receiver_model_name_or_path "${RECEIVER}" \
    --checkpoint_path "${CHECKPOINT}" \
    --output_path "${output_dir}/predictions.jsonl" \
    --summary_output_path "${output_dir}/summary.native.json" \
    --sender_layer_indices 12,16,20,24 \
    --receiver_layer_indices 10,18,26 \
    --receiver_context_mode question_only \
    --cpmb_slots 32 \
    --cpmb_latent_dim 256 \
    --max_context_tokens 4096 \
    --max_sender_input_length 4096 \
    --max_receiver_input_length 4096 \
    --max_new_tokens 32 \
    --answer_postprocess 1

  "${PYTHON}" "${SCRIPT_DIR}/rescore_with_dataset.py" \
    --dataset_path "${input_path}" \
    --predictions_path "${output_dir}/predictions.jsonl" \
    --output_path "${output_dir}/predictions.scored.jsonl" \
    --summary_path "${output_dir}/summary.json" \
    --dataset "${dataset}" \
    --method c2c
}

run_eval hotpotqa_lb artifacts/data/processed/main_table_longqa/longbench_hotpotqa_test.jsonl
run_eval musique_lb artifacts/data/processed/main_table_longqa/longbench_musique_test.jsonl
run_eval qasper artifacts/data/processed/qasper/qasper_test.jsonl
run_eval 2wiki artifacts/data/processed/main_table_longqa/2wiki_dev_random1000_seed42.jsonl

"${PYTHON}" - "${OUTPUT_ROOT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for dataset in ("hotpotqa_lb", "musique_lb", "qasper", "2wiki"):
    summary = json.loads((root / dataset / "summary.json").read_text())
    metric = summary["metrics_by_cleaner"]["c2c_like"]
    print(
        f"[result] {dataset} samples={summary['total']} "
        f"c2c_like_EM={metric['exact_match']:.4f} "
        f"c2c_like_F1={metric['token_f1']:.4f}"
    )
PY

printf '\nValidation history: %s\n' "${CHECKPOINT_DIR}/validation_log.jsonl"
printf 'Final results: %s\n' "${OUTPUT_ROOT}"
