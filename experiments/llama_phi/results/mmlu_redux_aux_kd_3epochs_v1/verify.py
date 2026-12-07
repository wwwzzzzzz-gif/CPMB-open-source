import json
import sys
from pathlib import Path
import torch

root=Path(sys.argv[1])
count=int(sys.argv[2])
step=int(sys.argv[3])
rows=[json.loads(line) for line in (root/"checkpoints/validation_log.jsonl").read_text().splitlines()]
if step == 9579:
    assert [(r["step"],r["validation_count"]) for r in rows] == [(3193,1058),(6386,1058),(9579,1058)]
best=max(rows,key=lambda r:r["validation_accuracy"])
for name, expected in (("checkpoint_best.pt",best["step"]),("checkpoint_final.pt",step)):
    state=torch.load(root/"checkpoints"/name,map_location="cpu",weights_only=True)
    assert state["step"]==expected
report={"best_step":best["step"],"best_epoch":best["epoch"],"best_validation_accuracy":best["validation_accuracy"],"final_step":step}
if count:
    ids=None
    values={}
    for m in ("cpmb","no_comm","text_comm"):
        q=[json.loads(line) for line in (root/f"{m}.jsonl").read_text().splitlines()]
        key=[(r["id"],r["gold"]) for r in q]
        d=json.loads((root/f"{m}.summary.json").read_text())
        assert len(key)==len(set(i for i,g in key))==d["total"]==count
        assert d["scoring_mode"]=="option_logprob"
        assert ids is None or ids==key
        ids=key
        values[m]=d["accuracy"]
    if root.name=="smoke":
        scores=[json.loads(line)["pred"] for line in (root/"validation/validation_step_16.jsonl").read_text().splitlines()]
        assert scores==[r["pred"] for r in map(json.loads,(root/"cpmb.jsonl").read_text().splitlines())]
    report["results"]=values
(root/"verified.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
