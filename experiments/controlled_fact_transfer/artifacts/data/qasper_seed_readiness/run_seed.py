import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from cpmb.train.train_cpmb import build_arg_parser,build_train_config,validate_train_config

ROOT=Path("/root/autodl-tmp/CPMB")
DATA=ROOT/"artifacts/data/qasper_seed_readiness"
SETUP=ROOT/"artifacts/checkpoints/paired_fact_qasper_recovered/experiment_setup.json"
EXPECTED_TEST="db5220d6991b569db229ec45b01552a9cbaeaa3aedf4932ae22801593603d68f"
SEEDS=(42,43,44)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def build_argv(parser,cfg):
    args=[]
    by_name={a.dest:a for a in parser._actions if a.option_strings}
    unexpected=set(cfg)-set(by_name)
    if unexpected:
        raise ValueError(f"Unsupported historical options: {sorted(unexpected)}")
    for k,v in cfg.items():
        if v is None:continue
        action=by_name[k]
        if isinstance(action,argparse._StoreTrueAction):
            if v:args.append(action.option_strings[0])
        else:
            if isinstance(v,list):v=",".join(map(str,v))
            if isinstance(v,bool):v=int(v)
            args.extend((action.option_strings[0],str(v)))
    return args

def execute(argv):
    print(subprocess.list2cmdline(argv),flush=True)
    subprocess.run(argv,check=True,cwd=ROOT)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    a=p.parse_args()
    smoke=a.mode=="smoke"
    data={s:DATA/"truncated"/f"qasper_{s}_trunc16384.jsonl" for s in ("train","validation","test")}
    assert sha(data["test"])==EXPECTED_TEST
    cache={s:DATA/"cache"/s for s in data}
    if smoke:
        cache={s:DATA/"smoke_sender_cache" for s in data}
    for s,n in (("train",2590),("validation",1005),("test",1451)):
        ids=[json.loads(line)["id"] for line in data[s].open()]
        assert len(ids)==len(set(ids))==n
        for i in (ids[:16 if s=="train" else 2] if smoke else ids):
            if not (cache[s]/(i+".pt")).is_file():
                raise FileNotFoundError(cache[s]/(i+".pt"))
    out=DATA/"runs"/("smoke" if smoke else f"seed{a.seed}")
    out.mkdir(parents=True,exist_ok=False)
    hist=json.loads(SETUP.read_text())["config"]
    hist.update(seed=a.seed,experiment_name=f"qasper_16k_ce_only_{out.name}",device="cuda",
        train_input_path=data["train"],validation_input_path=data["validation"],
        train_packet_cache_dir=cache["train"],validation_packet_cache_dir=cache["validation"],
        train_teacher_cache_dir=None,validation_teacher_cache_dir=None,
        output_dir=out/"checkpoints",validation_results_dir=out/"validation",
        resume_from_checkpoint=None)
    if smoke:
        hist.update(epochs=1,max_steps=16,max_train_samples=16,max_validation_samples=2,
                    log_every_steps=4,checkpoint_every_steps=16,validate_every_steps=16,max_eval_new_tokens=4)
    parser=build_arg_parser()
    args=build_argv(parser,hist)
    validate_train_config(build_train_config(parser.parse_args(args)))
    train=[sys.executable,str(ROOT/"cpmb/src/cpmb/train/train_cpmb.py"),*args]
    eval_env=os.environ.copy()
    for k in ("sender_path","reader_path","sender_layer_indices","receiver_inject_layer_indices","packet_length",
              "packet_proj_dim","t_sel","t_cand","candidate_pool_mode","candidate_pool_start_ratio","candidate_pool_end_ratio",
              "selection_window_size","selection_per_window_quota","redundancy_radius","tau_red","lambda_v","lambda_q","lambda_r",
              "eta_v","eta_k","eta_d","sender_projection_rank","packet_pooling_mode","receiver_projection_rank",
              "receiver_use_token_gate","max_sender_input_length","max_receiver_input_length"):
        v=hist[k]
        if isinstance(v,list):v=",".join(map(str,v))
        if isinstance(v,bool):v=int(v)
        eval_env[k.upper()]=str(v)
    eval_env.update(SEED=str(a.seed),DEVICE="cuda",USE_SENDER_CACHE_ONLY="1",
        EXPERIMENT_NAME=hist["experiment_name"],MAX_NEW_TOKENS="4" if smoke else "64",
        DATASET="qasper",SPLIT="test",PYTHON_BIN=sys.executable,PACKET_PERTURBATION_MODE="normal")
    if smoke:eval_env["MAX_SAMPLES"]="2"
    else:eval_env.pop("MAX_SAMPLES",None)
    best=out/"checkpoints/checkpoint_best.pt"
    ev=["bash",str(ROOT/"cpmb/scripts/eval/run_cpmb_eval.sh"),str(data["test"]),
        hist["sender_model_name_or_path"],hist["receiver_model_name_or_path"],str(best),str(cache["test"]),
        str(out/"test_predictions.jsonl"),str(out/"test_summary.json")]
    (out/"launch_manifest.json").write_text(json.dumps(dict(setup_sha256=sha(SETUP),data_sha256={s:sha(f) for s,f in data.items()},
        code_base_commit="4b0d35a1ea44d028d1edcc638d95778a53aaa885",train_argv=train,eval_argv=ev,
        eval_env={k:v for k,v in eval_env.items() if k.isupper() and (k not in os.environ or os.environ[k]!=v)},
        independent_init=True,select="validation F1, existing trainer",test_f1_protocol="native evaluator; smoke uses only two samples and four generated tokens"),indent=2)+"\n")
    execute(train)
    assert best.is_file()
    subprocess.run(ev,check=True,cwd=ROOT,env=eval_env)
    pred=[json.loads(l) for l in (out/"test_predictions.jsonl").open()]
    assert len(pred)==(2 if smoke else 1451)
    print(f"Verified {len(pred)} test predictions",flush=True)

if __name__=="__main__":main()

