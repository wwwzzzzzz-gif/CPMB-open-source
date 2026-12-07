import argparse
import hashlib
import inspect
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers

import mcq_protocol as mcq

SEED = 42
BATCH_PAIRS = 4
LR = 1e-4
PHASES = [("pilot_train", 1000), ("pilot_validation", 500),
          ("full_train", 3000), ("full_validation", 500), ("test", 1000)]
LABELS = ("A", "B")
CONTROL_NAMES = ("CPMB", "Swap", "Shared", "Full-Text", "No-Comm")

def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)

def checked_data(folder):
    manifest = json.loads((folder/"dataset_manifest.json").read_text())
    splits = {}
    for name,n in [("train",3000),("validation",500),("test",1000)]:
        path = folder/(name+".jsonl")
        assert mcq.digest(path) == manifest["splits"][name]["sha256"]
        records = [json.loads(l) for l in path.read_text().splitlines()]
        mcq.validate(records,n)
        splits[name] = records
    first = folder/"train_pilot_1000.jsonl"
    assert mcq.digest(first) == manifest["pilot"]["sha256"]
    pilot = [json.loads(l) for l in first.read_text().splitlines()]
    assert pilot == splits["train"][:1000]
    for name,records in splits.items():
        projects = set()
        for row in records:
            key, = re.findall(r"\bR-\d+\b",row["question"])
            a,b = row["context_a"],row["context_b"]
            assert a.count(key) == b.count(key) == 1 and key not in projects
            projects.add(key)
            line, = [x for x in a.splitlines() if key in x]
            assert a.replace(row["answer_a"],row["answer_b"],1) == b and line.count(row["answer_a"]) == 1
            assert row["answer_b"] not in a and row["answer_a"] not in b
        print(name,"pairs",len(records),"balanced labels",dict(Counter(r["gold_option_a"] for r in records)),flush=True)
    for left,right in (("train","validation"),("train","test"),("validation","test")):
        for extract in (lambda r: [r["pair_id"]], lambda r: re.findall(r"\bR-\d+\b",r["context_a"]),
                        lambda r: [r["answer_a"],r["answer_b"]]):
            assert not ({x for r in splits[left] for x in extract(r)} & {x for r in splits[right] for x in extract(r)})
    assert Counter(r["evaluation_group"] for r in splits["test"])=={"seen":500,"unseen":500}
    assert all(Counter(r["gold_option_a"] for r in splits["test"] if r["evaluation_group"]==g)=={"A":250,"B":250} for g in ("seen","unseen"))
    return splits,pilot,manifest

def receiver_logits(model, prompts, packet=None):
    lm = model.loaded_receiver_model
    tensors = [mcq.render_input(lm.tokenizer,p,lm.device)[0][0] for p in prompts]
    lens = torch.tensor([t.numel() for t in tensors],device=lm.device)
    ids = torch.nn.utils.rnn.pad_sequence(tensors,batch_first=True,padding_value=lm.tokenizer.pad_token_id)
    mask = torch.arange(ids.shape[1],device=lm.device)[None,:] < lens[:,None]
    hooks,state = [],{}
    if packet is not None:
        hooks,state,_ = model.receiver_packet_reader._register_hooks(packet)
    try:
        out = lm.model(input_ids=ids,attention_mask=mask.long(),use_cache=False,return_dict=True)
        logits = out.logits[torch.arange(ids.shape[0],device=lm.device),lens-1][:,[1098,1133]].float()
    finally:
        for hook in hooks:
            hook.remove()
    if packet is not None:
        assert sorted(state)==[10,18,26] and all(v["called"] for v in state.values())
    return logits

def build_packets(model, rows):
    entries = [{"sample":mcq.QASample("inference",r["question"],r["context_"+s],"")} for r in rows for s in "ab"]
    result = model.build_packet_batch(mcq.cpmb_collate_fn(entries))
    assert all(p.metadata["prompt_was_truncated"] is False for p in result.packets)
    return result.stacked_packet_tensor

def logits_to_pairs(logits):
    values = logits.detach().cpu().tolist()
    return [(dict(zip(LABELS,values[i])),dict(zip(LABELS,values[i+1]))) for i in range(0,len(values),2)]

def metric(group):
    n=len(group)
    counts={k:sum(r[k] for r in group) for k in ("a_correct","b_correct","correct_follow","reverse_follow")}
    delta=np.array([int(r["correct_follow"])-int(r["reverse_follow"]) for r in group])
    counts["net_follow"]=int(delta.sum())
    rng=np.random.default_rng(SEED)
    boot=np.concatenate([delta[rng.integers(n,size=(500,n))].mean(axis=1) for _ in range(20)])
    return dict(n=n,counts=counts,percent={k:100*v/n for k,v in counts.items()},
                net_ci95=(100*np.quantile(boot,[.025,.975])).tolist())

def controls(model, batch, include_controls):
    prompts=[r["receiver_prompt"] for r in batch]
    pair_prompts=[p for p in prompts for _ in range(2)]
    pack=build_packets(model,batch)
    correct=logits_to_pairs(receiver_logits(model,pair_prompts,pack))
    output=[("CPMB",correct)]
    if include_controls:
        # Input tokens and reader state are identical within each pair, so the
        # swapped outputs are exactly the cached scores in opposite order.
        output.append(("Swap",[(b,a) for a,b in correct]))
        # Use a deterministic independent bit to pick which packet both versions share.
        shared=[]
        for row,(a,b) in zip(batch,correct):
            bit=hashlib.sha256(row["pair_id"].encode()).digest()[0]&1
            chosen=(a,b)[bit]
            shared.append((chosen,chosen))
        output.append(("Shared",shared))
        full=[f"Document:\n{r['context_'+s]}\n\n{r['receiver_prompt']}" for r in batch for s in "ab"]
        output.append(("Full-Text",logits_to_pairs(receiver_logits(model,full))))
        no=[dict(zip(LABELS,x)) for x in receiver_logits(model,prompts).cpu().tolist()]
        output.append(("No-Comm",[(x,x) for x in no]))
    return output

def main():
    p=argparse.ArgumentParser()
    for name in ("data","setup","checkpoint","out","sender","receiver"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--debug",action="store_true")
    args=p.parse_args()
    splits,pilot,data_manifest=checked_data(args.data)
    assert mcq.digest(args.checkpoint)==mcq.CHECKPOINT_SHA
    args.out.mkdir(exist_ok=False,parents=True)
    cfg=json.loads(args.setup.read_text())["config"]
    exclude={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
    params={k:v for k,v in cfg.items() if k in inspect.signature(mcq.CPMBModel).parameters and k not in exclude}
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    model=mcq.CPMBModel(str(args.sender),str(args.receiver),"cuda",**params)
    model.load_trainable_checkpoint(str(args.checkpoint))
    model.eval()
    model.loaded_sender_model.model.eval()
    model.loaded_receiver_model.model.eval()
    tp=model.get_trainable_parameter_summary().__dict__
    assert tp["sender_backbone_trainable_parameters"]==tp["receiver_backbone_trainable_parameters"]==0
    assert tp["total_trainable_parameters"]==3933443
    trainables=model.trainable_parameters()
    optim=torch.optim.AdamW(trainables,lr=LR,weight_decay=.01)
    manifest=dict(data=data_manifest,checkpoint=str(args.checkpoint),checkpoint_sha256=mcq.CHECKPOINT_SHA,setup=str(args.setup),
                  setup_sha256=mcq.digest(args.setup),sender=str(args.sender),receiver=str(args.receiver),params=params,
                  trainable=tp,seed=SEED,batch_pairs=BATCH_PAIRS,lr=LR,epochs=[1,1],optimizer="AdamW",
                  phases=PHASES,selection="maximize validation net follow; then correct follows; then keep earlier",
                  loss="two-label cross entropy at assistant boundary, both versions per pair",
                  protocol="Mistral chat template; raw next-token logits for space-A=1098 and space-B=1133; exact ties choose A",
                  code="4b0d35a1ea44d028d1edcc638d95778a53aaa885",training_script_sha256=mcq.digest(__file__),
                  protocol_script_sha256=mcq.digest(mcq.__file__),torch=torch.__version__,transformers=transformers.__version__)
    atomic_json(args.out/"run_manifest.json",manifest)
    step=0
    completed=0
    total=sum(n for _,n in PHASES)
    def progress(phase,n,target):
        atomic_json(args.out/"progress.json",dict(phase=phase,done=n,total=target,overall_done=completed+n,overall_total=total))
        if n%100==0 or n==target:
            print(f"{phase}: {n}/{target} pairs; total {completed+n}/{total}",flush=True)
    def train(phase,records,verify=False):
        nonlocal step
        order=list(records)
        random.Random(SEED+step).shuffle(order)
        loss_sum=0.
        progress(phase,0,len(order))
        for i in range(0,len(order),BATCH_PAIRS):
            batch=order[i:i+BATCH_PAIRS]
            prompts=[r["receiver_prompt"] for r in batch for _ in "ab"]
            y=torch.tensor([LABELS.index(r["gold_option_"+s]) for r in batch for s in "ab"],device="cuda")
            optim.zero_grad(set_to_none=True)
            packets=build_packets(model,batch)
            scores=receiver_logits(model,prompts,packets)
            loss=F.cross_entropy(scores,y)
            assert torch.isfinite(loss)
            loss.backward()
            if step==0 or verify:
                groups=(model.sender_packet_builder.trainable_parameters(),model.receiver_packet_reader.trainable_parameters())
                norms=[sum(float(v.grad.detach().float().norm()) for v in g if v.grad is not None) for g in groups]
                assert all(math.isfinite(v) and v>0 for v in norms),norms
                print("Verified nonzero gradient norms, encoder/reader:",norms,flush=True)
            torch.nn.utils.clip_grad_norm_(trainables,1.0,error_if_nonfinite=True)
            optim.step()
            step+=1
            loss_sum+=float(loss)*len(batch)
            done=i+len(batch)
            if done%20==0 or done==len(order): progress(phase,done,len(order))
            if step%100==0 and not args.debug:
                tmp=args.out/"latest.tmp"
                model.save_trainable_checkpoint(str(tmp),optim,step,1,True,{"phase":phase,"pairs_done":done})
                tmp.replace(args.out/"latest.pt")
        return loss_sum/len(order)
    @torch.inference_mode()
    def evaluate(phase,records,include_controls=False):
        all_results={k:[] for k in (CONTROL_NAMES if include_controls else ("CPMB",))}
        progress(phase,0,len(records))
        with (args.out/(phase+"_predictions.jsonl")).open("x",encoding="utf-8") as f:
            for i in range(0,len(records),BATCH_PAIRS):
                batch=records[i:i+BATCH_PAIRS]
                for name,scores in controls(model,batch,include_controls):
                    for row,(a,b) in zip(batch,scores,strict=True):
                        rec=mcq.grade(row,name,a,b,{})
                        rec["evaluation_group"]=row["evaluation_group"]
                        all_results[name].append(rec)
                        f.write(json.dumps(rec)+"\n")
                f.flush()
                done=i+len(batch)
                if done%20==0 or done==len(records): progress(phase,done,len(records))
        result={}
        for name,group in all_results.items():
            assert [x["pair_id"] for x in group]==[x["pair_id"] for x in records]
            result[name]={"all":metric(group)}
            if include_controls and not args.debug:
                for subgroup in ("seen","unseen"):
                    subset=[x for x in group if x["evaluation_group"]==subgroup]
                    assert len(subset)==500
                    result[name][subgroup]=metric(subset)
        atomic_json(args.out/(phase+"_summary.json"),result)
        return result
    if args.debug:
        train("debug_train",pilot[:8],verify=True)
        result=evaluate("debug_eval",splits["validation"][:8],True)
        assert result["Full-Text"]["all"]["counts"]["correct_follow"]>=7
        atomic_json(args.out/"completed.json",result)
        return
    best=None
    validation={}
    for stage,dataset in [("pilot",pilot),("full",splits["train"])]:
        loss=train(stage+"_train",dataset)
        completed+=len(dataset)
        checkpoint=args.out/(stage+".pt")
        model.save_trainable_checkpoint(str(checkpoint),optim,step,1,True,{"stage":stage,"mean_loss":loss})
        result=evaluate(stage+"_validation",splits["validation"])["CPMB"]["all"]
        completed+=len(splits["validation"])
        key=(result["counts"]["net_follow"],result["counts"]["correct_follow"])
        if best is None or key>best[0]: best=(key,checkpoint)
        validation[stage]=dict(mean_loss=loss,metrics=result,checkpoint=str(checkpoint),updates=step)
        atomic_json(args.out/"validation_selection.json",dict(stages=validation,best=str(best[1])))
        print("Validation",stage,json.dumps(result),flush=True)
    model.load_trainable_checkpoint(str(best[1]))
    result=evaluate("test",splits["test"],True)
    table=["| Condition | Split | A accuracy | B accuracy | Correct follow | Reverse follow | Net follow | Net 95% CI |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for cond,subgroups in result.items():
        for subgroup,s in subgroups.items():
            counts,pct,n=s["counts"],s["percent"],s["n"]
            vals=[f"{counts[k]}/{n} ({pct[k]:.2f}%)" for k in ("a_correct","b_correct","correct_follow","reverse_follow","net_follow")]
            lo,hi=s["net_ci95"]
            table.append("| "+" | ".join([cond,subgroup,*vals,f"[{lo:.2f}%, {hi:.2f}%]"])+" |")
    (args.out/"test_summary.md").write_text("\n".join(table)+"\n")
    atomic_json(args.out/"completed.json",dict(best=str(best[1]),test=result))
    print("All stages complete",flush=True)

if __name__=="__main__":
    main()

