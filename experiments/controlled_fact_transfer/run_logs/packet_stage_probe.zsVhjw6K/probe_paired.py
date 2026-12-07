import glob, hashlib, inspect, json, math, os, random, re, sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

work=Path(sys.argv[1])
data=work/"formal"
work=work/"paired_diagnostic"
work.mkdir()
checkpoint="/root/autodl-tmp/CPMB/artifacts/checkpoints/paired_fact_qasper_recovered/llama_mistral_cpmb_interface.original.pt"
stages=("v","fused","packet")
class Probe(nn.Module):
    def __init__(self,d,pool):
        super().__init__()
        self.doc=nn.Linear(d,64,bias=False)
        self.name=nn.Linear(4096,64,bias=False)
        self.pool=pool
    def forward(self,x,n,mask):
        d=self.doc(F.layer_norm(x,(x.shape[-1],)))
        q=self.name(F.layer_norm(n,(n.shape[-1],)))
        score=torch.einsum("bvtd,bcd->bvtc",d,q)/8
        count=mask.sum(2,keepdim=True)
        if self.pool=="mean": return (score*mask[...,None]).sum(2)/count
        return torch.logsumexp(score.masked_fill(~mask[...,None],-torch.inf),2)-count.log()
def batches(split,shuffle=False):
    files=sorted((data/split).glob("*.pt"))
    if shuffle: random.shuffle(files)
    for path in files:
        yield torch.load(path,map_location="cpu",weights_only=True)
def tensors(rows,key):
    sequences=[v for r in rows for v in r[key]]
    lengths=torch.tensor([len(v) for v in sequences],device="cuda")
    x=nn.utils.rnn.pad_sequence(sequences,batch_first=True).to("cuda",torch.float32)
    mask=(torch.arange(x.shape[1],device="cuda")[None,:]<lengths[:,None]).reshape(len(rows),2,-1)
    x=x.reshape(len(rows),2,*x.shape[1:])
    n=torch.stack([r["names"] for r in rows]).to("cuda")
    g=torch.tensor([[r["gold_a"],1-r["gold_a"]] for r in rows],device="cuda")
    return x,n,g,mask
def stats(values):
    d=torch.tensor(values,dtype=torch.float64)
    gen=torch.Generator().manual_seed(42)
    return [round(v,6) for v in d[torch.randint(len(d),(5000,len(d)),generator=gen)].mean(1).quantile(torch.tensor([.025,.975],dtype=d.dtype)).tolist()]
@torch.no_grad()
def assess(probe,key,split):
    results=[]
    loss=0.0
    for rows in batches(split):
        x,n,g,mask=tensors(rows,key)
        s=probe(x,n,mask)
        loss+=F.cross_entropy(s.flatten(0,1),g.flatten(),reduction="sum").item()
        pred=s.argmax(-1)
        orient=(1-2*g[:,0]) * ((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))
        for i,r in enumerate(rows):
            a,b=(pred[i]==g[i]).tolist()
            results.append(dict(pair_id=r["pair_id"],correct_a=a,correct_b=b,net=int(a and b)-int(not a and not b),margin=float(orient[i])))
    N=len(results)
    marg=[r["margin"] for r in results]
    net=[r["net"] for r in results]
    summary=dict(n=N,correct_a=sum(r["correct_a"] for r in results),correct_b=sum(r["correct_b"] for r in results),
        paired_correct=net.count(1),reverse=net.count(-1),net=sum(net)/N,net_ci=stats(net),
        direction_positive=sum(x>0 for x in marg),direction_negative=sum(x<0 for x in marg),
        margin=sum(marg)/N,margin_ci=stats(marg),loss=loss/(2*N))
    return summary,results
geometry={}
for k in stages:
    geom={}
    for split in ("test_seen","test_unseen"):
        rel=[]
        for rows in batches(split):
            x,_,_,mask=tensors(rows,k)
            x=(x*mask[...,None]).sum(2)/mask.sum(2,keepdim=True)
            a,b=x.unbind(1)
            diff=(a-b).square().mean(1).sqrt()
            scale=((a.square().mean(1)+b.square().mean(1))/2).sqrt()
            rel.extend((diff/scale.clamp_min(1e-12)).tolist())
        geom[split]=dict(mean_vector_relative_rms_median=float(torch.tensor(rel).median()))
    geometry[k]=geom
results={}
predictions=[]
sample=next(batches("train"))[0]
for key in stages:
    for pool in ("mean",):
        tag=f"{key}_{pool}"
        random.seed(123)
        torch.manual_seed(123)
        model=Probe(sample[key][0].shape[-1],pool).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        best=None
        for ep in range(1,9):
            for rows in batches("train",True):
                x,n,g,mask=tensors(rows,key)
                s=model(x,n,mask)
                direction=(1-2*g[:,0])*((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))
                loss=F.softplus(-direction).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            valid,_=assess(model,key,"validation")
            selection=valid["direction_negative"]-valid["direction_positive"]
            if best is None or selection<best[0]:
                best=(selection,ep,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
            if ep in (1,2,4,8,12): print("probe",tag,ep,valid,flush=True)
        model.load_state_dict(best[2])
        results[tag]={"best_epoch":best[1]}
        for split in ("validation","test_seen","test_unseen"):
            results[tag][split],rows=assess(model,key,split)
            predictions.extend(dict(stage=key,probe=pool,split=split,**r) for r in rows)
        print("result",tag,results[tag],flush=True)
(work/"summary.json").write_text(json.dumps(dict(geometry=geometry,probes=results,checkpoint=str(checkpoint)),indent=2))
with (work/"probe_predictions.jsonl").open("w") as f:
    for row in predictions: f.write(json.dumps(row)+"\n")
