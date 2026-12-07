#!/usr/bin/env bash
set -Eeuo pipefail
job=$(cd "$(dirname "$0")" && pwd)
root=/root/autodl-tmp/CPMB
cd "$root"
phase=$1
[[ "$phase" == debug || "$phase" == formal ]]
test ! -e "$job/$phase"
trap 'printf "failed:%s\n" "$?" > "$job/$phase.status"' ERR
echo running > "$job/$phase.status"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
flags=()
if [[ "$phase" == debug ]]; then flags=(--debug); fi
ck="$root/artifacts/checkpoints/paired_fact_qasper_recovered"
/root/autodl-tmp/cpmb_packet_venv/bin/python "$job/train_eval.py" \
 --data /root/autodl-tmp/CPMB/artifacts/data/paired_fact_substitution/cpmb_paired_training_v1 --setup "$ck/experiment_setup.json" \
 --checkpoint "$ck/llama_mistral_cpmb_interface.original.pt" --out "$job/$phase" \
 --sender /root/autodl-tmp/models/Llama-3.1-8B-Instruct \
 --receiver /root/autodl-tmp/models/Mistral-7B-Instruct-v0.3 "${flags[@]}"
echo completed > "$job/$phase.status"
