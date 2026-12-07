from pathlib import Path
import csv, json, os, re, statistics as stats, subprocess, sys
from cpmb.train.train_cpmb import build_arg_parser
from transformers import AutoTokenizer
from cpmb.data.input_builders import build_cpmb_receiver_prompt

HERE=Path(__file__).resolve().parent
DATA=HERE.parent
ROOT=DATA.parents[2]
PY=sys.executable
ENV=os.environ.copy() | {"PYTHONPATH":str(HERE/"src"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1"}
PILOT=(42,43,44)
STEPS=(500,1000,1500,2000)
REFUSAL=re.compile(r"^unanswerable\b",re.I)

def source(seed):
    return json.loads((DATA/"runs"/f"seed{seed}"/"launch_manifest.json").read_text())

def command(argv, run_dir, logfile, env=ENV):
    run_dir.mkdir(parents=True,exist_ok=True)
    (run_dir/"command.json").write_text(json.dumps({"argv":argv,"environment_overrides":{k:v for k,v in env.items() if os.environ.get(k)!=v}},indent=2)+"\n")
    with (run_dir/logfile).open("x") as log:
        subprocess.run(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

def status(message):
    print(message,flush=True)
    (HERE/"eos_only.status").write_text(message+"\n")

def preflight():
    manifest=source(40)
    model=manifest["eval_argv"][4]
    t=AutoTokenizer.from_pretrained(model,local_files_only=True)
    out={}
    for split in ("train","validation","test"):
        p=DATA/"truncated"/f"qasper_{split}_trunc16384.jsonl"
        with p.open() as f:
            n=0
            for line in f:
                row=json.loads(line)
                prompt=build_cpmb_receiver_prompt(row["question"])
                prefix=t.encode(prompt)
                answer=t.encode(prompt+row["answer"].strip())
                with_eos=t.encode(prompt+row["answer"].strip()+t.eos_token)
                assert answer[:len(prefix)]==prefix and len(answer)>len(prefix)
                assert with_eos==answer+[t.eos_token_id], row["id"]
                n+=1
        out[split]=n
    assert out=={"train":2590,"validation":1005,"test":1451}
    (HERE/"preflight.json").write_text(json.dumps({"counts":out,"eos_id":t.eos_token_id,"all_answer_boundaries_verified":True},indent=2)+"\n")

def train(name, seed, *, eos=False, order=None, aux=0.0, smoke=False):
    d=HERE/name
    argv=source(seed)["train_argv"].copy()
    argv[0:2]=[PY,str(HERE/"src/cpmb/train/train_cpmb.py")]
    updates={"experiment_name":name,"output_dir":str(d/"checkpoints"),"validation_results_dir":str(d/"validation"),"max_steps":"2000","keep_last_n_checkpoints":"4"}
    if smoke:
        updates.update(max_steps="16",max_train_samples="16",max_validation_samples="2",validate_every_steps="16",checkpoint_every_steps="16",log_every_steps="4",max_eval_new_tokens="4")
    for key,value in updates.items():
        flag="--"+key
        if flag in argv:
            argv[argv.index(flag)+1]=value
        else:
            argv.extend((flag,value))
    if eos: argv.append("--supervise_answer_eos")
    if order is not None: argv.extend(("--data_order_seed",str(order)))
    if aux: argv.extend(("--answerability_weight",str(aux)))
    build_arg_parser().parse_args(argv[2:])
    status(name)
    command(argv,d,"train.log")
    return d

def replay(seed, smoke=False):
    name=f"replay_seed{seed}"+("_smoke" if smoke else "")
    status(name)
    d=HERE/name
    m=source(seed)
    args=m["eval_argv"].copy()
    args[1]=str(HERE/"replay.sh")
    args[2]=str(DATA/"truncated/qasper_validation_trunc16384.jsonl")
    args[6]=str(DATA/"cache/validation")
    args[7]=str(d/"validation.jsonl")
    args[8]=str(d/"summary.json")
    env=ENV | m["eval_env"] | {"PYTHONPATH":str(HERE/"src"),"SPLIT":"validation","EXPERIMENT_NAME":name,"TEST_TEACHER_CACHE_DIR":str(ROOT/"artifacts/cache/teacher_logits/qasper_test")}
    if smoke: env["MAX_SAMPLES"]="2"
    command(args,d,"eval.log",env)
    return d/"validation.jsonl"

def metrics(path, historical=None, n=1005):
    def load(p): return [json.loads(l) for l in p.open()]
    rows=load(path)
    assert len(rows)==n==len({r["id"] for r in rows})
    if historical:
        old=load(historical)
        assert [(r["id"],r["gold_answer"],r["prediction"],r["f1"]) for r in rows]==[(r["id"],r["gold_answer"],r["prediction"],r["f1"]) for r in old], str(path)
    ans=[r for r in rows if r["gold_answer"].strip().casefold()!="unanswerable"]
    ref=[r for r in rows if r["gold_answer"].strip().casefold()=="unanswerable"]
    def refusal(r): return bool(REFUSAL.match(r["prediction"].strip()))
    def repeats(r):
        tokens=re.findall(r"\w+",r["prediction"].casefold())
        return any(tokens[i:i+w]==tokens[i+w:i+2*w]==tokens[i+2*w:i+3*w] for w in range(1,9) for i in range(len(tokens)-3*w+1))
    assert all(isinstance(r["generated_tokens"],int) for r in rows)
    return {"f1":stats.mean(r["f1"] for r in rows),"exact_match":stats.mean(r["exact_match"] for r in rows),
            "mean_tokens":stats.mean(r["generated_tokens"] for r in rows),"token_cap_rate":stats.mean(r["hit_token_cap"] for r in rows),
            "eos_rate":stats.mean(r["ended_with_eos"] for r in rows),"repetition_rate":stats.mean(map(repeats,rows)),
            "refusal_recall":stats.mean(map(refusal,ref)) if ref else None,"false_refusal_rate":stats.mean(map(refusal,ans)) if ans else None,
            "answerable_f1":stats.mean(r["f1"] for r in ans) if ans else None}

def compare(name,d,results):
    for step in STEPS:
        results.append({"run":name,"step":step,**metrics(d/"validation"/f"validation_step_{step}.jsonl")})
    save(results)

def save(results):
    if not results: return
    with (HERE/"eos_validation_metrics.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

def main():
    results=[]
    for seed in PILOT:
        d=HERE/f"replay_seed{seed}"
        path=d/"validation.jsonl"
        if not (d/"summary.json").is_file():
            path=replay(seed)
        historical=DATA/"runs"/f"seed{seed}"/"validation/validation_step_1500.jsonl"
        results.append({"run":f"baseline_seed{seed}","step":1500,**metrics(path,historical=historical)})
        save(results)
    for seed in PILOT:
        name=f"eos_seed{seed}"
        compare(name,train(name,seed,eos=True),results)
    records={r["run"]:r for r in results if r["step"]==1500}
    fields=("f1","mean_tokens","token_cap_rate","repetition_rate","refusal_recall","false_refusal_rate","answerable_f1")
    def summarize(prefix):
        by_seed={s:{k:records[f"{prefix}_seed{s}"][k] for k in fields} for s in PILOT}
        vals=[r["f1"] for r in by_seed.values()]
        return dict(by_seed=by_seed, mean_f1=stats.mean(vals), sample_sd_f1=stats.stdev(vals), range_f1=max(vals)-min(vals))
    baseline=summarize("baseline")
    eos=summarize("eos")
    report=dict(split="validation", primary_step=1500, seeds=PILOT, baseline=baseline, eos=eos,
                delta_mean_f1=eos["mean_f1"]-baseline["mean_f1"],
                delta_sample_sd_f1=eos["sample_sd_f1"]-baseline["sample_sd_f1"])
    (HERE/"eos_comparison_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    status("completed")

if __name__=="__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        status("failed: see eos_only.log and current run log")
        raise
