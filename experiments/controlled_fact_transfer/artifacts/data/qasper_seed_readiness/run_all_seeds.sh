#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
d=/root/autodl-tmp/CPMB/artifacts/data/qasper_seed_readiness
test "$(cat "$d/cache.status")" = completed
for seed in 42 43 44; do test ! -e "$d/runs/seed$seed"; done
test ! -e "$d/three_seed.status"
trap 'echo "failed:$?" > "$d/three_seed.status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
for seed in 42 43 44; do
  echo "seed$seed" > "$d/three_seed.status"
  "$py" "$d/run_seed.py" --mode formal --seed "$seed" > "$d/seed$seed.log" 2>&1
done
"$py" "$d/summarize_seeds.py"
echo completed > "$d/three_seed.status"
