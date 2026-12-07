import collections, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

root=Path.cwd()
out=Path(sys.argv[1])
smoke=sys.argv[2]=="smoke"
src=root/"run_logs/question_pooling.ClMjP0E2/formal"
ck=root/"artifacts/checkpoints/paired_fact_qasper_recovered/llama_mistral_cpmb_interface.original.pt"
assert hashlib.file_digest(ck.open("rb"),"sha256").hexdigest()=="33cb3faa98b81b78c3152d5a745113250e51087edfb862f2b5a8eba6663948ff"
states={"frozen":torch.load(ck,weights_only=True)["receiver_packet_adapters"]["adapters"],
        "adapted":torch.load(src/"guided_receiver_adapter.pt",weights_only=True)}
device="cuda"
rows={k:torch.load(src/(k+"_features.pt"),weights_only=True) for k in ("train","validation","test")}
if smoke: rows={k:v[:8] for k,v in rows.items()}
for k,v in rows.items():
    assert len({(r["group_id"],r["question_id"]) for r in v})==len(v)
    assert all(a["group_id"]==b["group_id"] and a["gold"]!=b["gold"] for a,b in zip(v[::2],v[1::2],strict=True))
assert not {r["group_id"] for r in rows["train"]}&{r["group_id"] for r in rows["test"]}
names={s:torch.stack([r["names"] for r in rr]).to(device) for s,rr in rows.items()}
gold={s:torch.tensor([r["gold"] for r in rr],device=device) for s,rr in rows.items()}
native={(r["group_id"],r["question_id"],r["condition"]):r["scores"] for r in map(json.loads,(src/"scores.jsonl").open())}
def native_scores(split,condition):
    return np.array([native[r["group_id"],r["question_id"],condition+"_"+split] for r in rows[split]])
def features(split,key):
    return torch.stack([r[key] for r in rows[split]]).to(device)
def projector(label,layer,branch):
    return states[label][f"{layer}.{branch}_down_proj.weight"].to(device)
def combine(x): return x-x.mean(-1,keepdim=True)
def ci(vals):
    x=np.asarray(vals,dtype=np.float64).reshape(-1,2).mean(1)
    idx=np.random.default_rng(42).integers(len(x),size=(10000,len(x)))
    return [float(x.mean()),*np.quantile(x[idx].mean(1),[.025,.975]).tolist()]
def metrics(s,split):
    y=gold[split].cpu().numpy()
    choice=s.argmax(-1)
    good=choice[:,:2]==np.stack((y,1-y),1)
    right,wrong=good.all(1),(~good).all(1)
    net=right.astype(int)-wrong.astype(int)
    d=(1-2*y)*((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))
    m=dict(n=len(y),correct=int(right.sum()),reverse=int(wrong.sum()),net=ci(net),margin=ci(d),direction=ci((d>0)+.5*(d==0)),accuracy=float(good.mean()))
    if s.shape[1]==3:
        m.update(irrelevant_flip=int((choice[:,0]!=choice[:,2]).sum()),irrelevant_correct_stable=int(((choice[:,0]==y)&(choice[:,2]==y)).sum()))
    return m,net
class Head(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.doc=nn.Linear(dim,64,bias=False)
        self.candidate=nn.Linear(4096,64,bias=False)
    def forward(self,x,n):
        a=self.doc(F.layer_norm(x,(x.shape[-1],)))
        b=self.candidate(F.layer_norm(n,(4096,)))
        logits=torch.einsum("bvtd,bcd->bvtc",a,b)/8
        return torch.logsumexp(logits,dim=2)-math.log(x.shape[2])
configs={"guided":("guided",None),"original":("original",None),"guided_shuffle":("guided",None)}
for stage in states:
    for l in (10,18,26):
        configs[f"{stage}_v{l}"]=("guided",projector(stage,l,"vz"))
for l in (10,18,26): configs[f"frozen_k{l}"]=("guided",projector("frozen",l,"kz"))
result={}
predictions={}
for key,(source,p) in configs.items():
    x={s:features(s,source) for s in rows}
    if p is not None: x={s:F.linear(z,p) for s,z in x.items()}
    y={s:torch.stack((g,1-g),1) for s,g in gold.items()}
    n=names
    result[key]={}
    for seed in ([42] if smoke else [42,43,44]):
        torch.manual_seed(seed)
        probe=Head(x["train"].shape[-1]).to(device)
        opt=torch.optim.AdamW(probe.parameters(),lr=.001,weight_decay=.01)
        train_x=x["train"]
        if key=="guided_shuffle":
            ids=(torch.arange(len(train_x),device=device)+2)%len(train_x)
            train_x=train_x[ids]
        best=None
        for epoch in range(1,3 if smoke else 17):
            for ids in torch.randperm(len(train_x),device=device).split(24):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(probe(train_x[ids],n["train"][ids]).flatten(0,1),y["train"][ids].flatten())
                loss.backward()
                opt.step()
            with torch.no_grad():
                v=probe(x["validation"],n["validation"])
                loss=F.cross_entropy(v.flatten(0,1),y["validation"].flatten()).item()
            if best is None or loss<best[0]:
                best=(loss,epoch,{k:t.detach().cpu().clone() for k,t in probe.state_dict().items()})
        probe.load_state_dict(best[2])
        with torch.no_grad():
            scores={s:probe(x[s],n[s]).cpu().numpy() for s in ("validation","test")}
            if key=="guided":
                scores["wrong"]=probe(features("test","wrong_guided"),n["test"]).cpu().numpy()
                scores["swapped"]=scores["test"][:,[1,0,2]]
                assert np.allclose(probe(x["test"],n["test"].flip(1)).cpu().numpy(),scores["test"][...,::-1],atol=2e-5)
                if seed==42: torch.save(best[2],out/"guided_readout_seed42.pt")
        predictions[key,seed]=scores
        result[key][seed]=dict(epoch=best[1],**{s:metrics(z,"validation" if s=="validation" else "test")[0] for s,z in scores.items()})
    print(key,{s:r["test"]["net"] for s,r in result[key].items()},flush=True)
comparisons={}
for seed in ([42] if smoke else [42,43,44]):
    guided=predictions["guided",seed]
    comparisons[seed]={k:ci(metrics(guided["test"],"test")[1]-metrics(z,"test")[1]) for k,z in {
      "original":predictions["original",seed]["test"],"wrong":guided["wrong"],"native":native_scores("test","frozen_guided")}.items()}
    for l in (10,18,26):
        for a in states:
            key=f"{a}_v{l}"
            comparisons[seed][key]=ci(metrics(guided["test"],"test")[1]-metrics(predictions[key,seed]["test"],"test")[1])
# Fuse a direct packet score with the original Mistral A/B logits, selecting its scale only on validation.
guided=predictions["guided",42]
scale_grid=(0.,1.,4.,16.,64.,256.)
def fusion(x,y,alpha):
    return x+alpha*(y-y.mean(-1,keepdims=True))
def validate(alpha):
    return metrics(fusion(native_scores("validation","frozen_guided"),guided["validation"],alpha),"validation")[0]["net"][0]
alpha=max(scale_grid,key=lambda a:(validate(a),-a))
fused=fusion(native_scores("test","frozen_guided"),guided["test"],alpha)
print("fusion alpha",alpha,metrics(fused,"test")[0],flush=True)
with (out/"summary.json").open("x") as f:
    json.dump(dict(counts={s:len(rr) for s,rr in rows.items()},results=result,paired_gain=comparisons,
        fusion=dict(alpha=alpha,validation_grid={a:validate(a) for a in scale_grid},test=metrics(fused,"test")[0])),f,indent=2)
with (out/"scores.jsonl").open("x") as f:
    for (key,seed),splits in predictions.items():
        for s,a in splits.items():
            for r,z in zip(rows["validation" if s=="validation" else "test"],a,strict=True):
                f.write(json.dumps(dict(group=r["group_id"],question=r["question_id"],condition=key,seed=seed,split=s,scores=z.tolist()))+"\n")
