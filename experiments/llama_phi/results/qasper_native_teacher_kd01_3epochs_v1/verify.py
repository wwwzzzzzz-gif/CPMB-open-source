import json,sys,statistics,re
from pathlib import Path
import torch
from cpmb.eval.metrics import compute_token_f1
root=Path(__file__).resolve().parent
stage=sys.argv[1]
d=root/stage
setup=json.loads((d/"checkpoints/experiment_setup.json").read_bytes())["config"]
assert setup["seed"]==42 and setup["kd_weight"]==0.1 and setup["kd_temperature"]==2
assert setup["learning_rate"]==0.00005 and setup["gradient_accumulation_steps"]==8
train=[json.loads(line) for line in (d/"checkpoints/train_log.jsonl").read_text().splitlines()]
assert train and all(r.get("kd_valid_ratio")==1 for r in train)
assert all(r.get("kd_skipped_positions")==0 and r.get("kd_out_of_range_positions")==0 for r in train)
assert any(r["loss_kd"]>0 for r in train)
expected=16 if stage=="smoke" else 7770
checkpoint=torch.load(d/"checkpoints/checkpoint_final.pt",map_location="cpu",weights_only=True)
assert checkpoint["step"]==expected
audit=json.loads((root/"train.supervision_audit.json").read_text())
assert audit["eos_supervised_rows"]==expected
val=[json.loads(line) for line in (d/"checkpoints/validation_log.jsonl").read_text().splitlines()]
if stage=="formal":assert [r["step"] for r in val]==[2590,5180,7770]
best=max(val,key=lambda r:r["validation_f1"])
q=torch.load(d/"checkpoints/checkpoint_best.pt",map_location="cpu",weights_only=True)
assert q["step"]==best["step"] or q["best_validation_f1"]==best["validation_f1"]
summary={"stage":stage,"final_step":expected,"eos_supervised_rows":audit["eos_supervised_rows"],"best_checkpoint_step":q["step"],"best_validation_f1":best["validation_f1"]}
pred=d/"cpmb.jsonl"
if pred.exists():
    rows=[json.loads(line) for line in pred.read_text().splitlines()]
    total=4 if stage=="smoke" else 1451
    refpath=Path("/root/autodl-tmp/CPMB_phi/qasper/truncated")/("qasper_validation_trunc16384.jsonl" if stage=="smoke" else "qasper_test_trunc16384.jsonl")
    gold=[json.loads(line) for line in refpath.read_text().splitlines()][:total]
    assert len(rows)==total and [(r["id"],r["gold_answer"]) for r in rows]==[(r["id"],r["answer"]) for r in gold]
    assert all(abs(compute_token_f1(r["prediction"],r["gold_answer"])-r["f1"])<1e-12 for r in rows)
    def first(t):
        for l in t.splitlines():
            l=re.sub(r"^answer\s*:\s*","",l.strip(),flags=re.I).strip()
            if l:return l
        return ""
    summary.update(test_count=total,f1=statistics.mean(r["f1"] for r in rows),firstline_f1=statistics.mean(compute_token_f1(first(r["prediction"]),r["gold_answer"]) for r in rows),mean_words=statistics.mean(len(r["prediction"].split()) for r in rows))
(d/"verified.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary),flush=True)
