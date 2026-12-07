#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
work=$1
data=$PWD/artifacts/data/paired_fact_substitution/cpmb_lead_swap_v1
trap 'echo "failed:$?" > "$work/status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
echo smoke > "$work/status"
nice -n 10 "$py" -u "$work/eval.py" "$data/smoke_8.jsonl" "$work/smoke"
echo formal > "$work/status"
nice -n 10 "$py" -u "$work/eval.py" "$data/test_500.jsonl" "$work/formal"
echo completed > "$work/status"
