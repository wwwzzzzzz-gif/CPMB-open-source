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
flags=()
if [[ "$phase" == debug ]]; then flags=(--debug); fi
/root/autodl-tmp/cpmb_packet_venv/bin/python "$job/eval_boundary.py" --out "$job/$phase" "${flags[@]}"
echo completed > "$job/$phase.status"
