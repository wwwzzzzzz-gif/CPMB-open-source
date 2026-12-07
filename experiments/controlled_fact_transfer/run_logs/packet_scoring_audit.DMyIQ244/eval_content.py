import argparse
import hashlib
import inspect
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import boundary_protocol as bp
import rescore_packet_semantics_ablation as resc
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
from cpmb.eval.eval_cpmb import build_packet_replacement_plan, perturb_packet_tensor
from cpmb.models.cpmb_model import CPMBModel

def official(pred,gold):
    p,g=map(resc.normalize_answer,(pred,gold))
    special={"yes","no","noanswer"}
    if p!=g and (p in special or g in special):
        return 0.,0.
    n=sum((Counter(p.split()) & Counter(g.split())).values())
    f=2*n/(len(p.split())+len(g.split())) if n else 0.
    return float(p==g),f

def metric_audit(history,out):
    rows=[]
    for mode,group in history.items():
        for x in group:
            raw=x.get("raw_prediction",x["prediction"])
            clean=resc.clean_prediction(raw,"c2c_like")
            gold=x["gold_answer"]
            po,go=map(resc.normalize_answer,(raw,gold))
            overlap=sum((Counter(po.split()) & Counter(go.split())).values())
            em,f1=official(clean,gold)
            rows.append(dict(id=x["id"],condition=mode,old_clean_f1=resc.score(clean,gold)[1],
                official_clean_em=em,official_clean_f1=f1,official_raw_f1=official(raw,gold)[1],
                official_first_line_f1=official(resc.first_line(raw),gold)[1],
                raw_lexical_recall=overlap/max(1,len(go.split())),
                gold_span_present=bool(go and (" "+go+" ") in (" "+po+" "))))
    with (out/"generation_rescore.jsonl").open("x") as f:
        for row in rows: f.write(json.dumps(row)+"\n")
    keys=[k for k in rows[0] if k not in {"id","condition"}]
    means={m:{k:bp.mean([r[k] for r in rows if r["condition"]==m]) for k in keys} for m in history}
    bp.dump(out/"generation_rescore_summary.json",means)
    print("Generation rescore",json.dumps(means),flush=True)

def encoding(tok,s):
    base=build_cpmb_receiver_prompt(s.question)
    a=tok(base,add_special_tokens=True).input_ids
    b=tok(base+s.answer.strip(),add_special_tokens=True).input_ids
    assert b[:len(a)]==a and len(b)>len(a),(s.id,a[-4:],b[len(a)-4:len(a)+4])
    return b,len(a)

def get_logits(model,encodings,packets):
    lm=model.loaded_receiver_model
    dev=lm.device
    lens=[len(e[0]) for e in encodings]
    n=max(lens)
    ids=torch.tensor([e[0]+[lm.tokenizer.pad_token_id]*(n-len(e[0])) for e in encodings],device=dev)
    mask=torch.arange(n,device=dev)[None,:]<torch.tensor(lens,device=dev)[:,None]
    hooks,state=[],{}
    if packets is not None:
        hooks,state,_=model.receiver_packet_reader._register_hooks(packets)
    try:
        out=lm.model(input_ids=ids,attention_mask=mask.long(),use_cache=False,return_dict=True).logits
        slices=[out[i,st-1:len(seq)-1].float() for i,(seq,st) in enumerate(encodings)]
    finally:
        for h in hooks:h.remove()
    if packets is not None:
        assert sorted(state)==[10,18,26] and all(v["called"] for v in state.values())
    return slices

def contrasts(rows,out):
    groups={m:[r for r in rows if r["condition"]==m] for m in bp.MODES}
    assert all([r["id"] for r in g]==[r["id"] for r in groups["full"]] for g in groups.values())
    n=len(groups["full"])
    res={}
    rng=np.random.default_rng(42)
    idx=rng.integers(n,size=(10000,n))
    yn=[i for i,r in enumerate(groups["full"]) if r["yn_correct"] is not None]
    for m,g in groups.items():
        mean=bp.mean([r["gold_logprob_per_token"] for r in g])
        res[m]=dict(n=n,gold_logprob_per_token=mean,
                    first_gold_logprob=bp.mean([r["first_gold_logprob"] for r in g]),
                    yes_no_n=len(yn),yes_no_correct=sum(g[i]["yn_correct"] for i in yn),
                    yes_no_predicted_yes=sum(g[i]["yn_prediction"]=="yes" for i in yn),
                    yes_no_balanced_accuracy=bp.mean([bp.mean([g[i]["yn_correct"] for i in yn if g[i]["gold"].lower()==label]) for label in ("yes","no")]),
                    yes_no_signed_margin=bp.mean([g[i]["yn_signed_log_odds"] for i in yn]))
        delta=np.array([a["gold_logprob_per_token"]-b["gold_logprob_per_token"] for a,b in zip(groups["full"],g)])
        res[m]["full_minus_condition_gold_per_token"]=bp.mean(delta)
        res[m]["full_minus_condition_ci95"]=np.quantile(delta[idx].mean(1),[.025,.975]).tolist()
    bp.dump(out/"content_summary.json",res)
    print("Content summary",json.dumps(res),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--debug",action="store_true")
    a=ap.parse_args()
    a.out.mkdir(parents=True)
    history,_=bp.history_stats(a.out)
    metric_audit(history,a.out)
    cfg=json.loads((bp.OLD/"full/summary.json").read_text())["config"]
    dataset=CPMBTrainDataset(cfg["test_input_path"],cfg["test_packet_cache_dir"],require_sender_cache=True)
    assert len(dataset)==500
    ids=[s.id for s in dataset.samples]
    assert all([r["id"] for r in group]==ids for group in history.values())
    plans={m:build_packet_replacement_plan(samples=dataset.samples,mode=m,mismatch_offset=1) for m in bp.REPLACEMENTS}
    for m,plan in plans.items():
        assert all(s["source_id"]==r["packet_source_id"] and s["fallback_type"]==r["fallback_type"] for s,r in zip(plan,history[m]))
    pars={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters and k not in {"device","packet_cache_dir","use_sender_cache_only"}}
    assert bp.sha(cfg["checkpoint_path"])=="d871b2f7a9d431f5245eeb14a05386c989fbeb48201d1abdcbb5ef96686d4f3b"
    model=CPMBModel(**pars,device="cuda",packet_cache_dir=cfg["test_packet_cache_dir"],use_sender_cache_only=True)
    model.load_trainable_checkpoint(cfg["checkpoint_path"])
    model.eval();model.loaded_receiver_model.model.eval()
    tok=model.loaded_receiver_model.tokenizer
    seqs=[encoding(tok,s) for s in dataset.samples]
    yn={}
    for i,s in enumerate(dataset.samples):
        if resc.normalize_answer(s.answer) not in {"yes","no"}: continue
        base=build_cpmb_receiver_prompt(s.question)
        seq,k=seqs[i]
        groups={}
        for label in ("yes","no"):
            z=[]
            for v in (label,label.title()):
                c=tok(base+v,add_special_tokens=True).input_ids
                assert c[:k]==seq[:k] and len(c)==k+1,(s.id,v)
                z.append(c[-1])
            groups[label]=sorted(set(z))
        assert not set(groups["yes"])&set(groups["no"])
        yn[i]=groups
    assert len(yn)==33
    selected=sorted(set(range(8))|set(list(yn)[:8])) if a.debug else list(range(500))
    need=set(selected)|{plans[m][i]["source_index"] for i in selected for m in bp.REPLACEMENTS}
    bp.dump(a.out/"manifest.json",dict(checkpoint=cfg["checkpoint_path"],checkpoint_sha256=bp.sha(cfg["checkpoint_path"]),
        data_sha256=bp.sha(cfg["test_input_path"]),config=pars,scoring="teacher forced native prompt, gold tokens only, natural log probability per token, no EOS or newline scored; yes/no candidate masses sum lowercase/titlecase spellings",
        yes_no_ids={ids[i]:g for i,g in yn.items()},script_sha256=bp.sha(__file__),official_evaluator="https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py",
        bootstrap=dict(draws=10000,seed=42,unit="question")))
    rng=torch.Generator(device="cuda").manual_seed(42*1000003+42)
    rows=[]
    with torch.inference_mode(),(a.out/"content_predictions.jsonl").open("x") as f:
        packets={i:model.build_packet_batch(cpmb_collate_fn([dataset[i]])).stacked_packet_tensor[0] for i in sorted(need)}
        for k in range(0,len(selected),8):
            ix=selected[k:k+8]
            enc=[seqs[i] for i in ix]
            for mode in bp.MODES:
                pkt=[]
                for i in ix:
                    p=packets[plans[mode][i]["source_index"] if mode in plans else i]
                    if mode in {"zero","random"}:
                        p,_=perturb_packet_tensor(p,mode=mode,random_packet_std=1.,random_packet_mode="match_rms",random_generator=rng)
                    pkt.append(p)
                for i,(seq,start),l in zip(ix,enc,get_logits(model,enc,None if mode=="no_comm" else torch.stack(pkt))):
                    lp=l.log_softmax(-1)
                    vals=lp.gather(1,torch.tensor(seq[start:],device="cuda")[:,None]).flatten()
                    assert torch.isfinite(vals).all()
                    gold=dataset.samples[i].answer
                    r=dict(id=ids[i],condition=mode,gold=gold,gold_tokens=len(vals),gold_logprob_per_token=float(vals.mean()),
                        first_gold_logprob=float(vals[0]),yn_correct=None,yn_prediction=None)
                    if i in yn:
                        scores={x:float(torch.logsumexp(lp[0,ts],0)) for x,ts in yn[i].items()}
                        label=resc.normalize_answer(gold)
                        r.update(yn_prediction=max(scores,key=scores.get),yn_logprobs=scores,
                                 yn_signed_log_odds=scores[label]-scores["no" if label=="yes" else "yes"])
                        r["yn_correct"]=r["yn_prediction"]==label
                    rows.append(r);f.write(json.dumps(r)+"\n")
            f.flush()
            if (k+len(ix))%40==0 or k+len(ix)==len(selected):print("Progress",k+len(ix),"/",len(selected),flush=True)
    assert len(rows)==len(selected)*7
    contrasts(rows,a.out)

if __name__=="__main__":main()

