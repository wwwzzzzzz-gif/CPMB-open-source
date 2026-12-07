#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
export PYTHONPATH="$PWD/incoming/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="$PWD/results/openbookqa_main_v1"
trap 'echo "cache_failed:$?" > "$out/cache.status"' ERR
for split in train validation; do
    echo "cache_$split" > "$out/cache.status"
    venv/bin/python -Bu -m cpmb.data.packet_cache --input_path "$PWD/main_table_data.DrRMFGnG/openbookqa_$split.jsonl" --output_dir "$out/cache/$split" --sender_model_name_or_path /root/autodl-tmp/models/Llama-3.1-8B-Instruct --device cuda --sender_layer_indices 12,16,20,24 --max_sender_input_length 1024
done
echo completed > "$out/cache.status"
