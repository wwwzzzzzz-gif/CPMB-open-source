#!/usr/bin/env bash
set -Eeuo pipefail
job=$(cd "$(dirname "$0")" && pwd)
phase=$1
root=/root/autodl-tmp/CPMB
cd "$root"
[[ "$phase" == debug || "$phase" == formal ]]
test ! -e "$job/$phase"
trap 'echo "failed:$?" > "$job/$phase.status"' ERR
echo running > "$job/$phase.status"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
extra=()
if [[ "$phase" == debug ]]; then extra=(--debug); fi
ckpt="$root/artifacts/checkpoints/paired_fact_qasper_recovered"
/root/autodl-tmp/cpmb_packet_venv/bin/python "$job/eval_paired_mcq.py" \
 --data "$root/artifacts/data/paired_fact_substitution/ruler_cpmb_paired_mcq_500.jsonl" \
 --checkpoint "$ckpt/llama_mistral_cpmb_interface.original.pt" --setup "$ckpt/experiment_setup.json" \
 --sender /root/autodl-tmp/models/Llama-3.1-8B-Instruct \
 --receiver /root/autodl-tmp/models/Mistral-7B-Instruct-v0.3 \
 --out "$job/$phase" "${extra[@]}"
echo completed > "$job/$phase.status"
