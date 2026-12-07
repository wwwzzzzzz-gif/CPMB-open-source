#!/usr/bin/env bash
set -Eeuo pipefail
job=$(cd "$(dirname "$0")" && pwd)
phase=$1
root=/root/autodl-tmp/CPMB
cd "$root"
trap 'echo "failed:$?" > "$job/$phase.status"' ERR
echo running > "$job/$phase.status"
export PYTHONPATH="$root/cpmb/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
extra=()
if [[ "$phase" == debug ]]; then extra=(--debug); else [[ "$phase" == formal ]]; fi
/root/autodl-tmp/cpmb_packet_venv/bin/python "$job/eval_paired.py" \
 --data "$root/artifacts/data/paired_fact_substitution/ruler_cpmb_paired_500.jsonl" \
 --checkpoint /root/autodl-tmp/CPMB/artifacts/checkpoints/paired_fact_qasper_recovered/llama_mistral_cpmb_interface.original.pt \
 --setup /root/autodl-tmp/CPMB/artifacts/checkpoints/paired_fact_qasper_recovered/experiment_setup.json \
 --sender /root/autodl-tmp/models/Llama-3.1-8B-Instruct \
 --receiver /root/autodl-tmp/models/Mistral-7B-Instruct-v0.3 \
 --out "$job/$phase" "${extra[@]}"
echo completed > "$job/$phase.status"
