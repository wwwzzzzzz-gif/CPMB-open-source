import json
import sys
from pathlib import Path
import torch

base=Path(__file__).resolve().parent
root=base/sys.argv[1]
stage=root.name
final_step, epoch, nvalid=(16,1,8) if stage=="smoke" else (5595,5,299)
log=[json.loads(line) for line in (root/"checkpoints/validation_log.jsonl").read_text().splitlines()]
expect={16} if stage=="smoke" else {1119,2238,3357,4476,5595}
assert expect.issubset({r["step"] for r in log})
assert all(x["validation_count"]==nvalid for x in log)
best=max(log,key=lambda r:r["validation_accuracy"])
for n,e,s in (("checkpoint_best.pt",best["epoch"],best["step"]),("checkpoint_final.pt",epoch,final_step)):
    obj=torch.load(root/"checkpoints"/n,map_location="cpu",weights_only=True)
    assert (obj["epoch"],obj["step"])==(e,s)
setup=json.loads((root/"checkpoints/experiment_setup.json").read_text())["config"]
assert setup["kd_weight"]==1.0 and setup["kd_temperature"]==2.0 and setup["epochs"]==epoch
train=[json.loads(line) for line in (root/"checkpoints/train_log.jsonl").read_text().splitlines()]
assert train and all(x["lambda_kd_current"]==1.0 for x in train)
assert any(x["loss_kd"]>0 for x in train)
assert all(x.get("kd_valid_ratio")==1.0 for x in train)
report={"final_step":final_step,"epochs":epoch,"best_step":best["step"],"best_epoch":best["epoch"],"best_validation_accuracy":best["validation_accuracy"]}
gold=[(x["id"],x["answer"]) for x in map(json.loads,(base/"data"/("smoke_validation.jsonl" if stage=="smoke" else "test.jsonl")).read_text().splitlines())]
report["test_results"]={}
for mode in ("cpmb","no_comm","text_comm"):
    rows=[json.loads(line) for line in (root/f"{mode}.jsonl").read_text().splitlines()]
    assert [(x["id"],x["gold"]) for x in rows]==gold
    summary=json.loads((root/f"{mode}.summary.json").read_text())
    assert summary["total"]==len(gold) and summary["correct"]==sum(x["pred"]==x["gold"] for x in rows)
    report["test_results"][mode]={"accuracy":summary["accuracy"],"correct":summary["correct"],"total":summary["total"]}
(root/"verified.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
