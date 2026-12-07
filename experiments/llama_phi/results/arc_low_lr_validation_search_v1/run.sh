#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
out="$PWD/results/arc_low_lr_validation_search_v1"
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
echo parallel_training > "$out/status"
bash "$out/lr3e5/run.sh" >"$out/lr3e5/run.log" 2>&1 &
p1=$!
bash "$out/lr5e5/run.sh" >"$out/lr5e5/run.log" 2>&1 &
p2=$!
echo "$p1 $p2" >"$out/training.pids"
wait "$p1"
wait "$p2"
echo validation_selection > "$out/status"
"$PWD/venv/bin/python" -Bu "$out/select_and_test.py"
