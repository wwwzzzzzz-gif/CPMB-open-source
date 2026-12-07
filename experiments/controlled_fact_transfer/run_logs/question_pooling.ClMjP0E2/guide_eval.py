import sys,json,math,random,inspect
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
root=Path.cwd()
w=Path(sys.argv[1])
mode=sys.argv[2]
sys.path.insert(0,str(root/"run_logs/lead_swap.qg63uCgR"))
import eval as base
e=base.e
from cpmb.data.input_builders import build_cpmb_sender_prompt
src=root/"artifacts/data/paired_fact_substitution/cpmb_lead_swap_v1"
sys.path.insert(0,str(src))
import generate as g
test=list(map(json.loads,(src/"test_500.jsonl").open()))
assert e.digest(src/"test_500.jsonl")==base.EXPECTED["test_500.jsonl"][0]
validation=list(map(json.loads,(root/"run_logs/qk_pooling.OE9XDHnu/validation_data.jsonl").open()))
smoke=list(map(json.loads,(src/"smoke_8.jsonl").open()))
prior=test+validation+smoke
names=sorted({f"{a} {b}" for a in g.FIRST for b in g.LAST}-{n for r in prior for n in r["people"]})
projects=[f"R-{i}" for i in range(8860000,8870000)]
train=g.generate(240,2026111321,"pipeline_train",names,projects)
g.verify(train)
for attr in ("people","project_ids"):
    assert not {v for r in train for v in r[attr]} & {v for r in prior for v in r[attr]}
    assert not {v for r in validation for v in r[attr]} & {v for r in test for v in r[attr]}
splits={"train":train,"validation":validation,"test":test} if mode=="formal" else {"train":train[:4],"validation":smoke[:4],"test":smoke[4:]}
(w/"data_splits.json").write_text(json.dumps(splits))
cp=root/"artifacts/checkpoints/paired_fact_qasper_recovered"
ck=cp/"llama_mistral_cpmb_interface.original.pt"
assert e.digest(ck)==e.CHECKPOINT_SHA
cfg=json.loads((cp/"experiment_setup.json").read_text())["config"]
skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
params={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
m=e.CPMBModel("/root/autodl-tmp/models/Llama-3.1-8B-Instruct","/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3","cuda",**params)
m.load_trainable_checkpoint(str(ck))
m.eval()
m.requires_grad_(False)
for side in (m.loaded_sender_model,m.loaded_receiver_model): side.model.eval()
enc=m.sender_packet_builder.packet_encoder
assert enc.packet_pooling_mode=="low_rank_v1" and enc.sender_ablation_mode=="full"
att=enc.low_rank_packet_pooler
reader=m.receiver_packet_reader
import hashlib
sys.path.insert(0,str(root/"run_logs/paired_fact_adapt.IdkhWN0t"))
from train_eval import receiver_logits
from question_pooling import pool
variants=("original","target_swap","irrelevant_swap")
kinds=("original","guided")
features={}
@torch.no_grad()
def extract():
    for split,rows in splits.items():
        result=[]
        for i,row in enumerate(rows,1):
            for q in row["questions"]:
                names=[]
                for label in "AB":
                    tok=m.loaded_sender_model.tokenizer
                    ids=tok(" "+row["options"][label],add_special_tokens=False).input_ids
                    names.append(m.loaded_sender_model.model.get_input_embeddings()(torch.tensor(ids,device="cuda")).float().mean(0).cpu())
                rec=dict(group_id=row["group_id"],question_id=q["question_id"],names=torch.stack(names),prompt=q["receiver_prompt"],
                         gold=int(q["gold"]["original"]=="B"),original=[],guided=[], wrong_guided=[])
                cap={}
                h=enc.register_forward_hook(lambda mod,args,out: cap.update(fused=out.fused_tokens))
                try:
                    for v in variants if split=="test" else variants[:2]:
                        sample=e.QASample("inference",q["question"],row["contexts"][v],"")
                        pack=m.build_packet_batch(e.cpmb_collate_fn([{"sample":sample}]))
                        item=pack.packets[0]
                        assert not item.metadata["prompt_was_truncated"]
                        actual=pack.stacked_packet_tensor
                        altered,wrong,hit=pool(enc,cap["fused"],m.loaded_sender_model.tokenizer,q["question"],row["contexts"][v],item.metadata)
                        rec.setdefault("retrieval_hits",[]).append(hit)
                        if split=="test": rec["wrong_guided"].append(wrong[0].to(actual).cpu())
                        assert altered.shape==actual.shape==(1,32,256) and torch.isfinite(altered).all()
                        rec["original"].append(actual[0].cpu())
                        rec["guided"].append(altered[0].to(actual).cpu())
                finally: h.remove()
                for k in kinds+ (("wrong_guided",) if split=="test" else ()): rec[k]=torch.stack(rec[k])
                if split!="test": del rec["wrong_guided"]
                result.append(rec)
            if i==1 or i%40==0 or i==len(rows): print("extract",split,i,len(rows),flush=True)
        torch.save(result,w/(split+"_features.pt"))
        features[split]=result
extract()

def stats(x):
    z=np.asarray(x,dtype=float).reshape(-1,2).mean(1)
    ix=np.random.default_rng(42).integers(len(z),size=(5000,len(z)))
    return [float(z.mean()),*np.quantile(z[ix].mean(1),[.025,.975]).tolist()]
def metrics(s,rows):
    y=np.array([r["gold"] for r in rows])
    choice=s.argmax(-1)
    good=(choice[:,:2]==np.stack((y,1-y),1))
    c=good.all(1)
    rev=(~good).all(1)
    net=c.astype(int)-rev.astype(int)
    d=(1-2*y)*((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))
    result=dict(n=len(y),correct=int(c.sum()),reverse=int(rev.sum()),net=stats(net),margin=stats(d),
        direction=stats((d>0)+.5*(d==0)),accuracy=float(good.mean()))
    if s.shape[1]==3:
        result.update(irrelevant_flip=int((choice[:,0]!=choice[:,2]).sum()),
            irrelevant_correct_stable=int(((choice[:,0]==y)&(choice[:,2]==y)).sum()))
    return result,net
def write_json(name,value):
    (w/name).write_text(json.dumps(value,indent=2))
def probe_inputs(rows,key):
    return torch.stack([r[key][:2] for r in rows]).cuda().float(),torch.stack([r["names"] for r in rows]).cuda(),torch.tensor([[r["gold"],1-r["gold"]] for r in rows],device="cuda")
class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.doc=nn.Linear(256,64,bias=False)
        self.names=nn.Linear(4096,64,bias=False)
    def forward(self,x,n):
        d=self.doc(F.layer_norm(x,(256,)))
        q=self.names(F.layer_norm(n,(4096,)))
        s=torch.einsum("bvtd,bcd->bvtc",d,q)/8
        return torch.logsumexp(s,2)-math.log(s.shape[2])
def fit_probe(key):
    datasets={s:probe_inputs(rows,key) for s,rows in features.items()}
    torch.manual_seed(42)
    p=Probe().cuda()
    opt=torch.optim.AdamW(p.parameters(),lr=.001)
    best=None
    x,n,y=datasets["train"]
    for epoch in range(1,3 if mode=="smoke" else 17):
        for j in torch.randperm(len(x),device="cuda").split(24):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(p(x[j],n[j]).flatten(0,1),y[j].flatten()).backward()
            opt.step()
        with torch.no_grad():
            xv,nv,yv=datasets["validation"]
            val=F.cross_entropy(p(xv,nv).flatten(0,1),yv.flatten()).item()
        if best is None or val<best[0]: best=(val,epoch,{k:v.detach().clone() for k,v in p.state_dict().items()})
    p.load_state_dict(best[2])
    with torch.no_grad():
        scores={s:p(*datasets[s][:2]).cpu().numpy() for s in ("validation","test")}
    results={s:metrics(a,features[s]) for s,a in scores.items()}
    return best[1],results,scores
def batch(rows,key):
    count=rows[0][key].shape[0]
    packet=torch.cat([r[key] for r in rows]).cuda()
    prompts=[r["prompt"] for r in rows for _ in range(count)]
    return receiver_logits(m,prompts,packet).reshape(len(rows),count,2)
@torch.no_grad()
def eval_reader(rows,key):
    return torch.cat([batch(rows[i:i+8],key).cpu() for i in range(0,len(rows),8)]).numpy()
def spread(rows,key):
    z=torch.cat([r[key] for r in rows]).float()
    return float(((z-z.mean(1,keepdim=True)).square().mean((1,2)).sqrt()/z.square().mean((1,2)).sqrt()).median())
probe={}
frozen={}
net={}
preds={}
for key in kinds:
    epoch,result,scores=fit_probe(key)
    probe[key]=dict(epoch=epoch,**{s:a[0] for s,a in result.items()})
    for split,a in result.items(): net["probe",key,split]=a[1]
    frozen[key]={}
    for split in ("validation","test"):
        sc=eval_reader(features[split],key)
        frozen[key][split],net["frozen",key,split]=metrics(sc,features[split])
        preds["frozen_"+key+"_"+split]=sc
        preds["probe_"+key+"_"+split]=scores[split]
    print("frozen",key,probe[key],frozen[key],flush=True)
summary=dict(retrieval={split:dict(hits=sum(sum(r["retrieval_hits"]) for r in rows),total=sum(len(r["retrieval_hits"]) for r in rows)) for split,rows in features.items()},splits={k:len(v) for k,v in splits.items()},probe=probe,frozen=frozen,
    spread={k:spread(features["test"],k) for k in kinds},
    paired_difference={f"{a}_{s}":stats(net[a,"guided",s]-net[a,"original",s]) for a in ("probe","frozen") for s in ("validation","test")},
    checkpoint_sha=e.CHECKPOINT_SHA,test_data_sha=e.digest(src/"test_500.jsonl"))
write_json("stage1.json",summary)
# Use validation for the decision, and exercise the adapter path on smoke.
run_training=True
summary["adapter_triggered"]=run_training
reader=m.receiver_packet_reader
trainables=list(reader.adapters.parameters())
original={k:v.detach().cpu().clone() for k,v in reader.adapters.state_dict().items()}
if run_training:
    for p in trainables: p.requires_grad_(True)
    assert {id(p) for p in m.parameters() if p.requires_grad}=={id(p) for p in trainables}
    summary["adapter_parameters"]=sum(p.numel() for p in trainables)
    summary["adapter"]={}
    for key in kinds:
        reader.adapters.load_state_dict(original)
        opt=torch.optim.AdamW(trainables,lr=1e-4,weight_decay=.01)
        best=None
        rows=features["train"]
        for epoch in range(1,2 if mode=="smoke" else 5):
            order=random.Random(4200+epoch).sample(rows,len(rows))
            for i in range(0,len(order),4):
                block=order[i:i+4]
                y=torch.tensor([[r["gold"],1-r["gold"]] for r in block],device="cuda")
                opt.zero_grad(set_to_none=True)
                s=batch(block,key)
                loss=F.cross_entropy(s.flatten(0,1),y.flatten())
                assert torch.isfinite(loss)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(trainables,1.0,error_if_nonfinite=True)
                assert norm>0
                opt.step()
                if (i+4)%160==0: print("adapter",key,epoch,i+4,len(order),flush=True)
            val=eval_reader(features["validation"],key)
            metric,_=metrics(val,features["validation"])
            rank=(metric["net"][0],metric["margin"][0])
            if best is None or rank>best[0]:
                best=(rank,epoch,{k:v.detach().cpu().clone() for k,v in reader.adapters.state_dict().items()})
            print("validation",key,epoch,metric,flush=True)
        reader.adapters.load_state_dict(best[2])
        torch.save(best[2],w/(key+"_receiver_adapter.pt"))
        s=eval_reader(features["test"],key)
        met,n=metrics(s,features["test"])
        preds["adapted_"+key+"_test"]=s
        net["adapted",key,"test"]=n
        if key=="guided":
            wrong_scores=eval_reader(features["test"],"wrong_guided")
            wrong_met,wrong_net=metrics(wrong_scores,features["test"])
            preds["adapted_wrong_guided_test"]=wrong_scores
            summary["wrong_retrieval_control"]=dict(test=wrong_met,gain_with_correct_retrieval=stats(n-wrong_net))
        summary["adapter"][key]=dict(epoch=best[1],test=met,
            gain=stats(n-net["frozen",key,"test"]))
    summary["adapter"]["guided_vs_original"]=stats(net["adapted","guided","test"]-net["adapted","original","test"])
write_json("summary.json",summary)
with (w/"scores.jsonl").open("w") as f:
    for tag,s in preds.items():
        split=tag.rsplit("_",1)[1]
        for r,v in zip(features[split],s,strict=True):
            f.write(json.dumps(dict(condition=tag,group_id=r["group_id"],question_id=r["question_id"],gold_original="AB"[r["gold"]],scores=v.tolist()))+"\n")
print("done",json.dumps(summary),flush=True)
