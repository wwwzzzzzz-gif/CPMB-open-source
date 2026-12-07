#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
d=/root/autodl-tmp/CPMB/artifacts/data/qasper_seed_readiness
trap 'echo "failed:$?" > "$d/smoke.status"' ERR
echo running > "$d/smoke.status"
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHON_BIN=/root/autodl-tmp/cpmb_packet_venv/bin/python
test -f "$d/cache_size_estimate.json"
"$PYTHON_BIN" - "$d" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
rows={}
for split,n in (("train",16),("validation",2),("test",2)):
 with (p/"truncated"/f"qasper_{split}_trunc16384.jsonl").open() as f:
  for _ in range(n):
   r=json.loads(next(f)); rows[r["id"]]=r
r=json.loads((p/"longest_train_sample.jsonl").read_text())
rows[r["id"]]=r
(p/"smoke_cache_input.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows.values()))
PY
SENDER_LAYER_INDICES=12,16,20,24 MAX_SENDER_INPUT_LENGTH=16384 DEVICE=cuda bash cpmb/scripts/data/build_packet_cache.sh "$d/smoke_cache_input.jsonl" /root/autodl-tmp/models/Llama-3.1-8B-Instruct "$d/smoke_sender_cache"
"$PYTHON_BIN" "$d/run_seed.py" --mode smoke --seed 42
echo completed > "$d/smoke.status"
