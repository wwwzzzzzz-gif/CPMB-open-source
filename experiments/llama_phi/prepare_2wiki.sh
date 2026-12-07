#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
mkdir -p longbench
curl -fL --retry 4 --connect-timeout 15 -C - -o longbench/data.zip https://hf-mirror.com/datasets/THUDM/LongBench/resolve/main/data.zip
unzip -p longbench/data.zip data/2wikimqa.jsonl > longbench/2wikimqa.raw.jsonl
test "$(wc -l < longbench/2wikimqa.raw.jsonl)" -eq 200
unzip -p incoming/CPMB_machineB_recovered_assets_v02.zip '*/2wiki_manifest.json' > longbench/2wiki_reference_manifest.json
PYTHONPATH="$PWD/cpmb/src" venv/bin/python -B -m cpmb.data.preprocess_longqa_transfer \
 --dataset longbench_2wikimqa --input_path longbench/2wikimqa.raw.jsonl --output_path longbench/2wikimqa.prepared.jsonl --split test
venv/bin/python -B - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path("longbench/2wiki_reference_manifest.json").read_text())
rows = [json.loads(l) for l in Path("longbench/2wikimqa.prepared.jsonl").read_text().splitlines()]
assert len(rows) == 200
assert [r["id"] for r in rows] == manifest["ordered_sample_ids"]
print("200 ordered 2Wiki test IDs match the previous paper manifest")
PY
