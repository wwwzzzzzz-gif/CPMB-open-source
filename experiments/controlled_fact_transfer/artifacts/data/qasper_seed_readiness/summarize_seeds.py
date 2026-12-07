import json, math, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
reference=[json.loads(l)["id"] for l in (root/"truncated/qasper_test_trunc16384.jsonl").open()]
assert len(reference)==len(set(reference))==1451
results={}
signature=None
for seed in (42,43,44):
    d=root/"runs"/f"seed{seed}"
    val=json.loads((d/"test_summary.json").read_text())
    setup=json.loads((d/"checkpoints/experiment_setup.json").read_text())["config"]
    manifest=json.loads((d/"launch_manifest.json").read_text())
    assert setup["seed"]==val["config"]["seed"]==seed and setup["resume_from_checkpoint"] is None
    assert manifest["independent_init"]
    cfg={k:v for k,v in setup.items() if k not in {"seed","experiment_name","output_dir","validation_results_dir","sender_ablation_seed"}}
    if signature is None: signature=cfg
    assert cfg==signature
    assert [json.loads(l)["id"] for l in (d/"test_predictions.jsonl").open()]==reference
    s=val["summary"]
    assert s["num_samples"]==1451
    results[seed]={k:s[k] for k in ("f1","exact_match")}
metrics={}
for metric in ("f1","exact_match"):
    values=[r[metric] for r in results.values()]
    mean,sd=statistics.mean(values),statistics.stdev(values)
    half=4.3026527297*sd/math.sqrt(len(values))
    metrics[metric]=dict(mean=mean,sample_sd=sd,t95_ci=[mean-half,mean+half])
result=dict(seeds=results,metrics=metrics,n_seeds=3,test_samples=1451,
            interval="Student t interval over independent training seeds, df=2; evaluation examples fixed")
with (root/"three_seed_summary.json").open("x") as f: json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
