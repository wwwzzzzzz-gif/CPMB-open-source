#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
d=/root/autodl-tmp/CPMB/artifacts/data/qasper_seed_readiness
trap 'echo "failed:$?" > "$d/cache.status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHON_BIN=/root/autodl-tmp/cpmb_packet_venv/bin/python
export SENDER_LAYER_INDICES=12,16,20,24 MAX_SENDER_INPUT_LENGTH=16384 DEVICE=cuda
mkdir -p "$d/cache"
for split in train validation test; do
  echo "$split" > "$d/cache.status"
  free=$(df -B1 --output=avail "$d" | tail -1)
  "$PYTHON_BIN" - "$d" "$split" "$free" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1])
s=sys.argv[2]
capacity=int(sys.argv[3])/2**30
size=json.loads((root/"cache_size_estimate.json").read_text())[s]["estimated_KV_GiB"]
required=size*1.003+12
print(f"{s}: available={capacity:.2f} GiB; expected payload={size:.2f} GiB; preflight minimum={required:.2f} GiB",flush=True)
if capacity<required: raise SystemExit("Insufficient headroom; stopped before writing this split")
PY
  source="$d/truncated/qasper_${split}_trunc16384.jsonl"
  bash cpmb/scripts/data/build_packet_cache.sh "$source" /root/autodl-tmp/models/Llama-3.1-8B-Instruct "$d/cache/$split"
  "$PYTHON_BIN" - "$source" "$d/cache/$split" <<'PY'
import json,pathlib,sys
data,cache=map(pathlib.Path,sys.argv[1:])
ids=[json.loads(l)["id"] for l in data.open()]
assert len(ids)==len(set(ids)) and all((cache/(i+".pt")).stat().st_size>0 for i in ids)
print(f"Verified {len(ids)} cache files",flush=True)
PY
done
echo completed > "$d/cache.status"
