#!/usr/bin/env bash
set -Eeuo pipefail
root=/root/autodl-tmp/CPMB
cd "$root"
d=/root/autodl-tmp/CPMB/artifacts/data/qasper_seed_readiness
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
trap 'echo "failed:$?" > "$d/prep.status"' ERR
echo running > "$d/prep.status"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for split in train validation test; do
  raw=$split
  [[ "$split" != validation ]] || raw=dev
  "$py" -u - "$d/raw/qasper-$raw-v0.3.json" "$d/processed/qasper_$split.jsonl" <<'PY'
import json,sys
from pathlib import Path
from cpmb.data.preprocess_qasper import convert_record_to_samples,write_samples
p=Path(sys.argv[1])
records=json.loads(p.read_text(encoding="utf-8"))
samples=[s for key,value in records.items() for s in convert_record_to_samples({**value,"id":key})]
assert len(samples)==len({s.sample_id for s in samples})>0
print("Processed",p.name,write_samples(samples,Path(sys.argv[2])))
PY
  "$py" -u cpmb/src/cpmb/data/truncate_contexts.py --input_path "$d/processed/qasper_$split.jsonl" --output_path "$d/truncated/qasper_${split}_trunc16384.jsonl" --tokenizer_name /root/autodl-tmp/models/Llama-3.1-8B-Instruct --max_total_tokens 16384 --pretty
done
cd "$d/truncated"
sha256sum *.jsonl > SHA256SUMS
wc -l *.jsonl
cat SHA256SUMS
echo completed > "$d/prep.status"
