#!/bin/bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
work=$1
trap 'echo "failed:$?" > "$work/status"' ERR
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
cmd=("$py" "$work/eval_llama_native_kv.py" --data "$PWD/artifacts/data/paired_fact_substitution/ruler_cpmb_paired_mcq_500.jsonl" --model /root/autodl-tmp/models/Llama-3.1-8B-Instruct)
echo smoke > "$work/status"
nice -n 10 "${cmd[@]}" --out "$work/smoke" --limit 8
echo formal > "$work/status"
nice -n 10 "${cmd[@]}" --out "$work/formal"
echo completed > "$work/status"
