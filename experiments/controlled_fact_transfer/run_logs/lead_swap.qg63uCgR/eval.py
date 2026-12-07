import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT/"run_logs/paired_fact_mcq.z9AtEWfw"))
import eval_paired_mcq as e

VARIANTS = ("original", "target_swap", "irrelevant_swap")
EXPECTED = {
    "smoke_8.jsonl": ("4097282608fee190b98f65f968ccba0296485e2b3394b152539da36ab331d519",8),
    "test_500.jsonl": ("c25c4d7f4d774dba8c61a66da606249375e3bea85efbf0ad278e52c753de0595",500),
}

def infer(model, row, q):
    ids, labels = e.render_input(model.loaded_receiver_model.tokenizer, q["receiver_prompt"], model.loaded_receiver_model.device)
    no_comm, _ = e.forward_scores(model, ids, labels)
    conditions = {"CPMB":{}, "Full-Text":{}, "No-Comm":{}}
    diagnostics = {}
    for v in VARIANTS:
        doc = row["contexts"][v]
        sample = e.QASample("inference",q["question"],doc,"")
        output = model.build_packet_batch(e.cpmb_collate_fn([{"sample":sample}]))
        meta = output.packets[0].metadata
        packet = output.stacked_packet_tensor
        assert meta["prompt_was_truncated"] is False
        assert tuple(packet.shape)==(1,32,256) and torch.isfinite(packet).all()
        scores, layers = e.forward_scores(model,ids,labels,packet)
        conditions["CPMB"][v] = scores
        text_ids, text_labels = e.render_input(model.loaded_receiver_model.tokenizer, f"Document:\n{doc}\n\n"+q["receiver_prompt"],model.loaded_receiver_model.device)
        assert text_labels==labels
        conditions["Full-Text"][v],_ = e.forward_scores(model,text_ids,labels)
        conditions["No-Comm"][v] = no_comm
        diagnostics[v]=dict(packet_sha256=e.tensor_digest(packet.float()),injection_layers=layers,
            sender_truncated=False,full_text_tokens=text_ids.shape[1])
    return conditions,dict(receiver_input_sha256=e.tensor_digest(ids),variants=diagnostics)

def grade(row,q,condition,scores,diag):
    pred={v:max(e.LABELS,key=scores[v].__getitem__) for v in VARIANTS}
    gold=q["gold"]
    orig=pred["original"]==gold["original"]
    target=pred["target_swap"]==gold["target_swap"]
    irr=pred["irrelevant_swap"]==gold["irrelevant_swap"]
    sign=1 if gold["original"]=="A" else -1
    margin={v:sign*(s["A"]-s["B"]) for v,s in scores.items()}
    return dict(group_id=row["group_id"],question_id=q["question_id"],condition=condition,gold=gold,
        predictions=pred,scores=scores,original_correct=orig,target_correct=target,irrelevant_correct=irr,
        target_flip=pred["original"]!=pred["target_swap"],correct_follow=orig and target,reverse_follow=not orig and not target,
        irrelevant_flip=pred["original"]!=pred["irrelevant_swap"],irrelevant_correct_stable=orig and irr,
        target_margin=margin["original"]-margin["target_swap"],irrelevant_abs_margin=abs(margin["original"]-margin["irrelevant_swap"]),
        ties={v:s["A"]==s["B"] for v,s in scores.items()},diagnostics=diag if condition=="CPMB" else None)

def summarize(records, rows):
    ids=[r["group_id"] for r in rows]
    n=len(ids)
    rng=np.random.default_rng(42)
    bootstrap=rng.integers(n,size=(10000,n))
    result={}
    for condition in ("CPMB","Full-Text","No-Comm"):
        rr=[r for r in records if r["condition"]==condition]
        assert [(r["group_id"],r["question_id"]) for r in rr]==[(i,q) for i in ids for q in ("primary","complement")]
        groups={}
        for suffix,values in (("all",rr),("primary",rr[::2]),("complement",rr[1::2])):
            keys=("original_correct","target_correct","irrelevant_correct","target_flip","correct_follow","reverse_follow","irrelevant_flip","irrelevant_correct_stable")
            counts={k:sum(r[k] for r in values) for k in keys}
            counts["net_follow"]=counts["correct_follow"]-counts["reverse_follow"]
            def metric(vals):
                x=np.asarray(vals,dtype=np.float64).reshape(n,-1).mean(axis=1)
                return dict(mean=float(x.mean()),ci95=np.quantile(x[bootstrap].mean(axis=1),[.025,.975]).tolist())
            score=metric([int(r["correct_follow"])-int(r["reverse_follow"]) for r in values])
            groups[suffix]=dict(groups=n,questions=len(values),counts=counts,net_follow=score,
                target_margin=metric([r["target_margin"] for r in values]),
                irrelevant_abs_margin=metric([r["irrelevant_abs_margin"] for r in values]),
                direction_counts={key:sum(fn(r["target_margin"],0) for r in values) for key,fn in (("positive",float.__gt__),("zero",float.__eq__),("negative",float.__lt__))})
        result[condition]=groups
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    sha,n=EXPECTED[a.data.name]
    assert e.digest(a.data)==sha
    rows=list(map(json.loads,a.data.open()))
    assert len(rows)==len({r["group_id"] for r in rows})==n
    assert sum(r["questions"][0]["gold"]["original"]=="A" for r in rows)==n//2
    for r in rows:
        assert len(set(r["contexts"].values()))==3
        for q in r["questions"]:
            assert q["gold"]["original"]==q["gold"]["irrelevant_swap"]!=q["gold"]["target_swap"]
            assert all(r["options"][q["gold"][v]]==r["assignments"][v][q["target_project"]] for v in VARIANTS)
    cp=ROOT/"artifacts/checkpoints/paired_fact_qasper_recovered"
    checkpoint=cp/"llama_mistral_cpmb_interface.original.pt"
    assert e.digest(checkpoint)==e.CHECKPOINT_SHA
    setup=json.loads((cp/"experiment_setup.json").read_text())["config"]
    excluded={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
    params={k:v for k,v in setup.items() if k in inspect.signature(e.CPMBModel).parameters and k not in excluded}
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    model=e.CPMBModel("/root/autodl-tmp/models/Llama-3.1-8B-Instruct","/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3","cuda",**params)
    ckpt=model.load_trainable_checkpoint(str(checkpoint))
    assert ckpt["step"]==1500 and ckpt["epoch"]==1
    del ckpt
    model.eval()
    for lm in (model.loaded_sender_model.model,model.loaded_receiver_model.model): lm.eval()
    a.out.mkdir()
    e.dump(a.out/"manifest.json",dict(dataset_sha256=sha,checkpoint=str(checkpoint),checkpoint_sha256=e.CHECKPOINT_SHA,
        setup_sha256=e.digest(cp/"experiment_setup.json"),eval_sha256=e.digest(__file__),shared_scorer_sha256=e.digest(e.__file__),
        protocol="Frozen original low_rank_v1; identical receiver tokens across CPMB variants; Mistral A/B logits; group bootstrap"))
    records=[]
    with torch.inference_mode(), (a.out/"predictions.jsonl").open("x",buffering=1) as f:
        for i,row in enumerate(rows,1):
            for q in row["questions"]:
                conditions,diag=infer(model,row,q)
                assert len({v["packet_sha256"] for v in diag["variants"].values()})>1
                for condition,scores in conditions.items():
                    record=grade(row,q,condition,scores,diag)
                    f.write(json.dumps(record)+"\n")
                    records.append(record)
            if i==1 or i%20==0 or i==n: print(f"progress {i}/{n} groups",flush=True)
    report=summarize(records,rows)
    e.dump(a.out/"summary.json",report)
    for k,v in report.items(): print(k,v["all"],flush=True)
    if n==8:
        ft=report["Full-Text"]["all"]["counts"]
        assert ft["correct_follow"]>=14 and ft["irrelevant_correct_stable"]>=14
        assert report["No-Comm"]["all"]["counts"]["target_flip"]==0

if __name__=="__main__": main()
