#!/usr/bin/env bash
set -Eeuo pipefail
d=/root/autodl-tmp/CPMB/artifacts/data/qasper_seed_readiness
cd /root/autodl-tmp/CPMB
test "$(cat "$d/cache.status")" = completed
trap 'echo "failed:$?" > "$d/two_more.status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
for seed in 40 41; do
  echo "seed$seed" > "$d/two_more.status"
  "$py" "$d/run_seed_40_41.py" --mode formal --seed "$seed" > "$d/seed$seed.log" 2>&1
done
"$py" - "$d" <<'PY'
import sys,json,statistics
from pathlib import Path
d=Path(sys.argv[1])
ids=[json.loads(l)["id"] for l in (d/"truncated/qasper_test_trunc16384.jsonl").open()]
assert len(ids)==len(set(ids))==1451
scores={}
reference=None
for seed in (40,41,42,43,44):
    p=d/"runs"/f"seed{seed}"
    t=json.loads((p/"test_summary.json").read_text())
    setup=json.loads((p/"checkpoints/experiment_setup.json").read_text())["config"]
    launch=json.loads((p/"launch_manifest.json").read_text())
    assert t["config"]["seed"]==setup["seed"]==seed and setup["resume_from_checkpoint"] is None
    comparable={k:v for k,v in setup.items() if k not in {"seed","experiment_name","output_dir","validation_results_dir","sender_ablation_seed"}}
    signature=(comparable,launch["data_sha256"],launch["code_base_commit"])
    if reference is None: reference=signature
    assert signature==reference
    rows=[json.loads(l) for l in (p/"test_predictions.jsonl").open()]
    assert [r["id"] for r in rows]==ids
    assert t["summary"]["num_samples"]==len(ids)
    scores[seed]={k:t["summary"][k] for k in ("f1","exact_match")}
stats={}
for k in ("f1","exact_match"):
    vals=[v[k] for v in scores.values()]
    stats[k]={"mean":statistics.mean(vals),"sample_sd":statistics.stdev(vals)}
out=dict(seeds=scores,metrics=stats,n_seeds=5,test_samples=len(ids))
with (d/"five_seed_summary.json").open("x") as f: json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
PY
echo completed > "$d/two_more.status"
