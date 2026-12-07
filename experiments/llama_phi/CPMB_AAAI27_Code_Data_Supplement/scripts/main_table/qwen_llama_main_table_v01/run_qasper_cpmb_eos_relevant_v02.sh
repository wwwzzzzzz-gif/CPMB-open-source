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

PYTHON=${CPMB_ROOT}/miniconda3/envs/cpmb/bin/python
SENDER=${CPMB_MODEL_ROOT}/Qwen2.5-7B-Instruct
RECEIVER=${CPMB_MODEL_ROOT}/Llama-3.1-8B-Instruct
TRAIN=artifacts/data/processed/qasper/qasper_train.jsonl
VALID=artifacts/data/processed/qasper/qasper_validation.jsonl
TRAIN_CACHE=artifacts/cache/main_table/qwen_llama_v01/qasper/cpmb_train_eos_relevant_v02
VALID_CACHE=artifacts/cache/main_table/qwen_llama_v01/qasper/cpmb_validation_eos_relevant_v02_200
CHECKPOINT_DIR=artifacts/checkpoints/main_table/qwen_llama_v01/qasper/cpmb_eos_relevant_v02
OUTPUT_ROOT=outputs/main_table/qwen_llama_v01/qasper_eos_relevant_v02_cross_eval

available_kib="$(df --output=avail "${PROJECT_ROOT}" | tail -1 | tr -d ' ')"
required_kib=$((90 * 1024 * 1024))
if (( available_kib < required_kib )); then
  printf 'Insufficient disk: need at least 90 GiB free, available %.1f GiB\n' \
    "$("${PYTHON}" -c "print(${available_kib}/1024/1024)")" >&2
  exit 1
fi

printf '\n[stage] build Qasper train sender cache\n'
"${PYTHON}" -m cpmb.data.packet_cache \
  --input_path "${TRAIN}" \
  --sender_model_name_or_path "${SENDER}" \
  --output_dir "${TRAIN_CACHE}" \
  --sender_layer_indices 12,16,20,24 \
  --max_sender_input_length 4096

printf '\n[stage] build fixed 200-sample Qasper validation sender cache\n'
"${PYTHON}" -m cpmb.data.packet_cache \
  --input_path "${VALID}" \
  --sender_model_name_or_path "${SENDER}" \
  --output_dir "${VALID_CACHE}" \
  --sender_layer_indices 12,16,20,24 \
  --max_sender_input_length 4096 \
  --max_samples 200

printf '\n[stage] train Qasper CPMB EOS + relevant-context v02\n'
"${PYTHON}" -m cpmb.train.train_cpmb \
  --experiment_name qasper_cpmb_eos_relevant_v02 \
  --train_input_path "${TRAIN}" \
  --validation_input_path "${VALID}" \
  --sender_model_name_or_path "${SENDER}" \
  --receiver_model_name_or_path "${RECEIVER}" \
  --train_packet_cache_dir "${TRAIN_CACHE}" \
  --validation_packet_cache_dir "${VALID_CACHE}" \
  --use_sender_cache_only \
  --output_dir "${CHECKPOINT_DIR}" \
  --sender_path final_v2 \
  --reader_path final_v2 \
  --seed 42 \
  --sender_layer_indices 12,16,20,24 \
  --receiver_inject_layer_indices 10,18,26 \
  --packet_length 32 \
  --packet_proj_dim 256 \
  --sender_projection_rank 64 \
  --packet_pooling_mode low_rank_v1 \
  --receiver_projection_rank 64 \
  --receiver_use_token_gate 1 \
  --max_sender_input_length 4096 \
  --max_receiver_input_length 4096 \
  --epochs 3 \
  --batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-5 \
  --ce_weight 1.0 \
  --kd_weight 0.0 \
  --max_validation_samples 200 \
  --max_eval_new_tokens 32 \
  --validate_every_steps 2590 \
  --checkpoint_every_steps 500 \
  --keep_last_n_checkpoints 2

CHECKPOINT="${CHECKPOINT_DIR}/checkpoint_best.pt"
if [[ ! -f "${CHECKPOINT}" ]]; then
  CHECKPOINT="${CHECKPOINT_DIR}/checkpoint_final.pt"
fi

run_eval() {
  local dataset="$1"
  local input_path="$2"
  printf '\n[stage] evaluate %s with %s\n' "${dataset}" "${CHECKPOINT}"
  "${PYTHON}" -m cpmb.eval.eval_longqa_transfer \
    --mode cpmb \
    --input_path "${input_path}" \
    --output_dir "${OUTPUT_ROOT}/${dataset}" \
    --sender_model_name_or_path "${SENDER}" \
    --receiver_model_name_or_path "${RECEIVER}" \
    --checkpoint_path "${CHECKPOINT}" \
    --sender_path final_v2 \
    --reader_path final_v2 \
    --seed 42 \
    --sender_layer_indices 12,16,20,24 \
    --receiver_inject_layer_indices 10,18,26 \
    --packet_length 32 \
    --packet_proj_dim 256 \
    --sender_projection_rank 64 \
    --packet_pooling_mode low_rank_v1 \
    --receiver_projection_rank 64 \
    --receiver_use_token_gate 1 \
    --max_sender_input_length 4096 \
    --max_receiver_input_length 4096 \
    --max_new_tokens 32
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
    answer_only = summary["metrics_by_cleaner"]["answer_only"]
    print(
        f"[result] {dataset} samples={summary['total']} "
        f"invalid={summary['invalid_count']} "
        f"answer_only_EM={answer_only['exact_match']:.4f} "
        f"answer_only_F1={answer_only['token_f1']:.4f}"
    )
PY
