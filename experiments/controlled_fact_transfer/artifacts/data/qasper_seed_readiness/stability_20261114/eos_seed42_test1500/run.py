import json, os, subprocess, hashlib, statistics, math, traceback, re
from pathlib import Path
import torch

root=Path.cwd()
out=Path(__file__).resolve().parent
st=out.parent
d=st.parent
old=d/"runs/seed42"
def status(s): (out/"status").write_text(s+"\n")
def read(p):
    with p.open() as f: return [json.loads(x) for x in f]
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    m=json.loads((old/"launch_manifest.json").read_text())
    args=m["eval_argv"]
    inp=Path(args[2])
    assert sha(inp)==m["data_sha256"]["test"]
    ck=st/"eos_seed42/checkpoints/checkpoint_step_1500.pt"
    info=torch.load(ck,map_location="cpu",weights_only=True)
    assert info["step"]==1500 and info["training_objective_config"]["supervise_answer_eos"] is True
    del info
    args[5]=str(ck)
    args[7]=str(out/"test_predictions.jsonl")
    args[8]=str(out/"test_summary.json")
    env=m["eval_env"]|dict(PYTHONPATH=str(root/"cpmb/src"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",PYTHONUNBUFFERED="1",EXPERIMENT_NAME="qasper_eos_seed42_step1500_test")
    assert env["MAX_NEW_TOKENS"]=="64" and env["SPLIT"]=="test"
    process_env=os.environ.copy()
    process_env.pop("MAX_SAMPLES",None)
    (out/"manifest.json").write_text(json.dumps(dict(argv=args,environment_overrides=env,input_sha256=sha(inp),checkpoint_sha256=sha(ck)),indent=2)+"\n")
    status("running")
    subprocess.run(args,env=process_env|env,check=True)
    new=read(Path(args[7])); baseline=read(old/"test_predictions.jsonl"); data=read(inp)
    assert len({r["id"] for r in new})==len(new)==len(baseline)==len(data)==1451
    assert [r["id"] for r in data]==[r["id"] for r in new]
    assert [(r["id"],r["gold_answer"]) for r in new]==[(r["id"],r["gold_answer"]) for r in baseline]
    report={}
    for tag,rows,summary in [("original",baseline,old/"test_summary.json"),("eos",new,Path(args[8]))]:
        met=json.loads(summary.read_text())["summary"]
        assert math.isclose(met["f1"],statistics.mean(r["f1"] for r in rows))
        ans=[r for r in rows if r["gold_answer"].strip().casefold()!="unanswerable"]
        ref=[r for r in rows if r["gold_answer"].strip().casefold()=="unanswerable"]
        starts=lambda r:bool(re.match(r"^unanswerable\b",r["prediction"].strip(),re.I))
        report[tag]=dict(f1=met["f1"],exact_match=met["exact_match"],n=len(rows),mean_words=statistics.mean(len(r["prediction"].split()) for r in rows),answerable_f1=statistics.mean(r["f1"] for r in ans),unanswerable_f1=statistics.mean(r["f1"] for r in ref),answerable_unanswerable_prefix=sum(map(starts,ans)),unanswerable_prefix=sum(map(starts,ref)),n_answerable=len(ans),n_unanswerable=len(ref))
    report["delta_f1"]=report["eos"]["f1"]-report["original"]["f1"]
    (out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    status("completed")
try:
    main()
except Exception:
    traceback.print_exc()
    status("failed")
    raise
