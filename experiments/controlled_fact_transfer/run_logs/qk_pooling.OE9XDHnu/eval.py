import hashlib, inspect, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
root=Path.cwd()
work=Path(sys.argv[1])
mode=sys.argv[2]
sys.path.insert(0,str(root/"run_logs/lead_swap.qg63uCgR"))
import eval as base
from cpmb.data.input_builders import build_cpmb_sender_prompt
e=base.e
src=root/"artifacts/data/paired_fact_substitution"
data=src/"cpmb_lead_swap_v1"
test=list(map(json.loads,(data/"test_500.jsonl").open()))
assert e.digest(data/"test_500.jsonl")==base.EXPECTED["test_500.jsonl"][0] and len(test)==500
if mode=="validation":
    sys.path.insert(0,str(data))
    import generate as g
    prior=[*test,*map(json.loads,(data/"smoke_8.jsonl").open())]
    names=sorted({f"{a} {b}" for a in g.FIRST for b in g.LAST}-{n for r in prior for n in r["people"]})
    projects=[f"R-{i}" for i in range(8820000,8830000)]
    rows=g.generate(80,2026111309,"qk_validation",names,projects)
    g.verify(rows)
    assert not ({p for r in prior for p in r["project_ids"]}&{p for r in rows for p in r["project_ids"]})
    (work/"validation_data.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    scales=(0,1,8,64,256,1024,4096)
else:
    rows=test
    scales=(0,1,json.loads((work/"selection.json").read_text())["scale"])
cp=root/"artifacts/checkpoints/paired_fact_qasper_recovered"
checkpoint=cp/"llama_mistral_cpmb_interface.original.pt"
assert e.digest(checkpoint)==e.CHECKPOINT_SHA
cfg=json.loads((cp/"experiment_setup.json").read_text())["config"]
skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
params={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
m=e.CPMBModel("/root/autodl-tmp/models/Llama-3.1-8B-Instruct","/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3","cuda",**params)
weights=m.load_trainable_checkpoint(str(checkpoint))
assert weights["step"]==1500
del weights
m.eval()
m.requires_grad_(False)
m.loaded_sender_model.model.eval()
m.loaded_receiver_model.model.eval()
enc=m.sender_packet_builder.packet_encoder
assert enc.packet_pooling_mode=="low_rank_v1" and enc.sender_ablation_mode=="full"
att=enc.low_rank_packet_pooler
capture={}
def hook(mod,args,out):
    capture["fused"]=out.fused_tokens
handle=enc.register_forward_hook(hook)
def linear(x,l):
    return F.linear(x,l.weight.float(),None if l.bias is None else l.bias.float())
def replay(fused,positions,span):
    qt=linear(enc.packet_queries[None].float(),enc.low_rank_query_proj)
    kv=linear(fused.float(),enc.low_rank_token_proj)
    w=att.in_proj_weight.float().chunk(3)
    biases=att.in_proj_bias.float().chunk(3)
    def heads(t): return t.reshape(1,t.shape[1],att.num_heads,-1).transpose(1,2)
    q,k,v=[heads(F.linear(x,y,z)) for x,y,z in zip((qt,kv,kv),w,biases)]
    logits=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
    idx=[i for i,p in enumerate(positions) if p in span]
    uniform=len(idx)/len(positions)
    for s in scales:
        probs=(s*logits).softmax(-1)
        out=(probs@v).transpose(1,2).reshape(1,32,-1)
        packet=linear(linear(out,att.out_proj),enc.low_rank_output_proj)
        spread=(packet-packet.mean(1,keepdim=True)).norm()/packet.norm().clamp_min(1e-12)
        evidence=probs[...,idx].sum(-1)
        yield s,packet,dict(selected=len(positions),fact_total=len(span),fact_selected=len(idx),uniform_mass=uniform,
            fact_mass=evidence.mean().item(),fact_mass_max=evidence.max().item(),
            normalized_entropy=(-(probs*probs.clamp_min(1e-30).log()).sum(-1).mean()/math.log(len(positions))).item(),
            slot_spread=spread.item(),qk_std=logits.std(dim=-1).mean().item())
def span_for(q,doc,meta):
    tok=m.loaded_sender_model.tokenizer
    prompt=build_cpmb_sender_prompt(q["question"],doc)
    assert prompt.endswith(doc)
    line=next(l for l in doc.splitlines() if q["target_project"] in l)
    lo=len(prompt)-len(doc)+doc.index(line)
    hi=lo+len(line)
    offsets=tok(prompt,return_offsets_mapping=True,add_special_tokens=False).offset_mapping
    offset=len(offsets)-meta["context_token_length"]
    span={i-offset for i,(a,b) in enumerate(offsets) if a<hi and b>lo}
    assert span and min(span)>=0 and max(span)<meta["context_token_length"]
    return span
records=[]
replay_err=[]
old={}
if mode=="test":
    p=root/"run_logs/lead_swap.qg63uCgR/formal/predictions.jsonl"
    old={(r["group_id"],r["question_id"]):r for r in map(json.loads,p.open()) if r["condition"]=="CPMB"}
with torch.inference_mode(), (work/f"{mode}_predictions.jsonl").open("x",buffering=1) as f:
    for i,row in enumerate(rows,1):
        for q in row["questions"]:
            lm=m.loaded_receiver_model
            ids,label_ids=e.render_input(lm.tokenizer,q["receiver_prompt"],lm.device)
            scores={"original":{},"replay1":{},"uniform":{},**{f"qk{s}":{} for s in scales if s>1}}
            evidence={key:{} for key in scores}
            original_hashes={}
            for variant in base.VARIANTS:
                doc=row["contexts"][variant]
                capture.clear()
                out=m.build_packet_batch(e.cpmb_collate_fn([{"sample":e.QASample("inference",q["question"],doc,"")}]))
                meta=out.packets[0].metadata
                actual=out.stacked_packet_tensor
                positions=meta["selected_token_positions"]
                assert not meta["prompt_was_truncated"] and len(positions)==capture["fused"].shape[1]
                span=span_for(q,doc,meta)
                scores["original"][variant],_=e.forward_scores(m,ids,label_ids,actual)
                original_hashes[variant]=e.tensor_digest(actual.float())
                for s,packet,diag in replay(capture["fused"],positions,span):
                    key={0:"uniform",1:"replay1"}.get(s,f"qk{s}")
                    assert packet.shape==actual.shape and torch.isfinite(packet).all()
                    scores[key][variant],_=e.forward_scores(m,ids,label_ids,packet.to(actual))
                    evidence[key][variant]=diag
                    if s==1:
                        evidence["original"][variant]=diag
                        error=((packet-actual.float()).norm()/actual.float().norm()).item()
                        replay_err.append(error)
                        assert error < .005,error
            for key,values in scores.items():
                r=base.grade(row,q,key,values,{})
                r["attention"]=evidence[key]
                if key=="original":
                    r["packet_hashes"]=original_hashes
                    if old:
                        prev=old[(row["group_id"],q["question_id"])]
                        r["matches_prior_scores"]=r["scores"]==prev["scores"]
                        r["matches_prior_choices"]=r["predictions"]==prev["predictions"]
                records.append(r)
                f.write(json.dumps(r)+"\n")
        if i==1 or i%20==0 or i==len(rows):
            print(mode,i,len(rows),flush=True)
handle.remove()
rng=np.random.default_rng(42)
n=len(rows)
ix=rng.integers(n,size=(10000,n))
def stats(v):
    x=np.asarray(v).reshape(n,2).mean(1)
    return dict(mean=float(x.mean()),ci=np.quantile(x[ix].mean(1),[.025,.975]).tolist())
result={}
for key in scores:
    rr=[r for r in records if r["condition"]==key]
    assert len(rr)==len({(r["group_id"],r["question_id"]) for r in rr})==2*n
    attns=[a for r in rr for a in r["attention"].values()]
    fields=("correct_follow","reverse_follow","target_flip","irrelevant_flip","original_correct","target_correct","irrelevant_correct_stable")
    result[key]=dict(n_groups=n,n_questions=2*n,counts={k:sum(r[k] for r in rr) for k in fields},
      net=stats([int(r["correct_follow"])-int(r["reverse_follow"]) for r in rr]),
      margin=stats([r["target_margin"] for r in rr]),
      direction=[sum(r["target_margin"]>0 for r in rr),sum(r["target_margin"]==0 for r in rr),sum(r["target_margin"]<0 for r in rr)],
      attention={k:float(np.mean([a[k] for a in attns])) for k in attns[0]},
      selected_evidence_fraction=float(np.mean([a["fact_selected"]/a["fact_total"] for a in attns])),
      margin_abs_irrelevant=float(np.mean([r["irrelevant_abs_margin"] for r in rr])))
    if key=="original" and old:
        result[key]["prior_agreement"]={k:sum(r[k] for r in rr) for k in ("matches_prior_scores","matches_prior_choices")}
for key in scores:
    rr=[r for r in records if r["condition"]==key]
    ref=[r for r in records if r["condition"]=="replay1"]
    result[key]["vs_replay1"]={
        "net":stats([int(a["correct_follow"])-int(a["reverse_follow"])-int(b["correct_follow"])+int(b["reverse_follow"]) for a,b in zip(rr,ref,strict=True)]),
        "margin":stats([a["target_margin"]-b["target_margin"] for a,b in zip(rr,ref,strict=True)])}
e.dump(work/f"{mode}_summary.json",dict(results=result,replay_relative_error=dict(median=float(np.median(replay_err)),max=max(replay_err)),
    scales=scales,dataset_sha=e.digest(work/"validation_data.jsonl" if mode=="validation" else data/"test_500.jsonl"),checkpoint_sha=e.CHECKPOINT_SHA,
    eval_sha=e.digest(__file__),setup_sha=e.digest(cp/"experiment_setup.json")))
if mode=="validation":
    candidates=[s for s in scales if s>1]
    chosen=max(candidates,key=lambda s:(result[f"qk{s}"]["margin"]["mean"],result[f"qk{s}"]["net"]["mean"],-s))
    e.dump(work/"selection.json",dict(scale=chosen,criterion="max validation mean signed target margin, ties net follow then smaller scale"))
print(mode,json.dumps(result),flush=True)
