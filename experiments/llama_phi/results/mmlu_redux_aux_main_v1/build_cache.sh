#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="$root/results/mmlu_redux_aux_main_v1"
trap 'echo "failed:$?" > "$out/cache.status"' ERR
echo waiting_for_gpu > "$out/cache.status"
while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if (( free_mib >= 37888 )); then break; fi
    sleep 15
done
for split in train validation; do
    echo "cache_$split" > "$out/cache.status"
    "$root/venv/bin/python" -Bu -m cpmb.data.packet_cache --input_path "$root/main_table_data.DrRMFGnG/mmlu_redux_$split.jsonl" --output_dir "$out/cache/$split" --sender_model_name_or_path /root/autodl-tmp/models/Llama-3.1-8B-Instruct --device cuda --sender_layer_indices 12,16,20,24 --max_sender_input_length 2048
done
echo completed > "$out/cache.status"
