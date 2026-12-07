#!/usr/bin/env bash
set -Eeuo pipefail
job=$1
root=/root/autodl-tmp/CPMB
cd "$root"
trap 'rc=$?; printf "failed (exit %s)\n" "$rc" > "$job/status"; exit "$rc"' ERR
step() { printf '%s\n' "$1" > "$job/status"; printf '[%s] %s\n' "$(date -Is)" "$1"; }
venv=/root/autodl-tmp/cpmb_packet_venv
venv=/root/autodl-tmp/cpmb_packet_venv
export PYTHON_BIN="$venv/bin/python"
export PYTHONPATH="$root/cpmb/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DATASET=hotpotqa_longqa SPLIT=test SEED=42
export SENDER_MODEL_NAME_OR_PATH=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
export RECEIVER_MODEL_NAME_OR_PATH=/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3
export TEST_INPUT_PATH="$root/artifacts/data/processed/hotpotqa_longqa/hotpotqa_test.jsonl"
export TEST_SENDER_CACHE_DIR="$root/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_test"
export CKPT="$root/artifacts/checkpoints/train/hotpotqa_longqa_v01/hotpotqa_longqa_ce_m32_375step_train3k/checkpoint_final.pt"
export SENDER_LAYER_INDICES=12,16,20,24 RECEIVER_INJECT_LAYER_INDICES=10,18,26
export MAX_SENDER_INPUT_LENGTH=4096 MAX_RECEIVER_INPUT_LENGTH=4096 MAX_NEW_TOKENS=16
export PACKET_LENGTH=32 PACKET_PROJ_DIM=256 MISMATCH_OFFSET=1
step full_eval
export OUT_ROOT="$job/results" RUN_NAME=hotpotqa_packet_semantics_full500_gen16 MAX_SAMPLES=500 DEVICE=cuda
bash cpmb/scripts/experiments/llama_mistral_v03/run_packet_semantics_ablation.sh
run="$OUT_ROOT/$DATASET/$RUN_NAME"
"$PYTHON_BIN" cpmb/scripts/analysis/rescore_packet_semantics_ablation.py --run_dir "$run" --prediction_cleaner c2c_like --skip_plots
for mode in full zero random mismatched same_label_mismatched hard_negative; do
  test "$(wc -l < "$run/$mode/predictions.jsonl")" -eq 500
done
step completed
