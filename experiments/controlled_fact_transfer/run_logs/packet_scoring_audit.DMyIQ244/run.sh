#!/usr/bin/env bash
set -Eeuo pipefail
job=$(cd "$(dirname "$0")" && pwd)
cd /root/autodl-tmp/CPMB
phase=$1
[[ "$phase" == debug || "$phase" == formal ]]
test ! -e "$job/$phase"
trap 'echo "failed:$?" > "$job/$phase.status"' ERR
echo running > "$job/$phase.status"
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
flags=()
if [[ "$phase" == debug ]]; then flags=(--debug); fi
/root/autodl-tmp/cpmb_packet_venv/bin/python -u "$job/eval_content.py" --out "$job/$phase" "${flags[@]}"
echo completed > "$job/$phase.status"
