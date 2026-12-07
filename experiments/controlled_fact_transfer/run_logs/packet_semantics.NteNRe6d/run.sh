#!/usr/bin/env bash
set -Eeuo pipefail
job=$1
root=/root/autodl-tmp/CPMB
cd "$root"
trap 'rc=$?; printf "failed (exit %s)\n" "$rc" > "$job/status"; exit "$rc"' ERR
step() { printf '%s\n' "$1" > "$job/status"; printf '[%s] %s\n' "$(date -Is)" "$1"; }
venv=/root/autodl-tmp/cpmb_packet_venv
step setup
if [[ ! -x "$venv/bin/python" ]]; then
  /root/miniconda3/bin/python -m venv --system-site-packages "$venv"
fi
export PYTHON_BIN="$venv/bin/python"
"$PYTHON_BIN" -m pip install --disable-pip-version-check --retries 3 --timeout 25 --index-url https://pypi.org/simple 'transformers==4.44.2' 'accelerate==0.34.2' 'sentencepiece==0.2.0'
"$PYTHON_BIN" -c 'import torch, transformers; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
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
step sender_cache
MAX_SAMPLES=500 DEVICE=cuda bash cpmb/scripts/data/build_packet_cache.sh "$TEST_INPUT_PATH" "$SENDER_MODEL_NAME_OR_PATH" "$TEST_SENDER_CACHE_DIR"
"$PYTHON_BIN" -c 'import json, pathlib, sys, torch; data, cache = map(pathlib.Path, sys.argv[1:]); ids = [json.loads(s)["id"] for s in data.read_text().splitlines()]; assert len(set(ids)) == 500 and all((cache / (i + ".pt")).stat().st_size > 0 for i in ids); first = torch.load(cache / (ids[0] + ".pt"), map_location="cpu", weights_only=True); assert first["cache_version"] == "v2" and list(first["sender_layer_indices"]) == [12,16,20,24]; print("Verified 500 sender cache files; first entry is v2 with expected layers")' "$TEST_INPUT_PATH" "$TEST_SENDER_CACHE_DIR"
step smoke_eval
export OUT_ROOT="$job/results" RUN_NAME=hotpotqa_packet_semantics_smoke12_gen16 MAX_SAMPLES=12 DEVICE=cuda
bash cpmb/scripts/experiments/llama_mistral_v03/run_packet_semantics_ablation.sh
run="$OUT_ROOT/$DATASET/$RUN_NAME"
"$PYTHON_BIN" cpmb/scripts/analysis/rescore_packet_semantics_ablation.py --run_dir "$run" --prediction_cleaner c2c_like --skip_plots
for mode in full zero random mismatched same_label_mismatched hard_negative; do
  test "$(wc -l < "$run/$mode/predictions.jsonl")" -eq 12
done
step completed
