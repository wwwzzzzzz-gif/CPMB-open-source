import sys,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
root=Path.cwd()
w=Path(sys.argv[1])
src=root/"run_logs/question_pooling.ClMjP0E2/formal"
def read(s): return torch.load(src/(s+"_features.pt"),weights_only=True)
def tensor(rows,key):
    return (torch.stack([r[key] for r in rows]).cuda(),torch.stack([r["names"] for r in rows]).cuda(),
        torch.tensor([r["gold"] for r in rows],device="cuda"))
def get(x,region):
    if region=="target": return x[:,:,:16].mean(2)
    if region=="contrast": return x[:,:,:16].mean(2)-x[:,:,16:].mean(2)
    return x.mean(2)
class Head(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.doc=nn.Linear(256,128,bias=False)
        self.name=nn.Linear(4096,128,bias=False)
        self.nl=nonlinear
    def forward(self,x,n):
        a=self.doc(x)
        b=self.name(n)
        if self.nl: a,b=F.gelu(a),F.gelu(b)
        return torch.einsum("bvd,bcd->bvc",a,b)/128**.5
def vals(sc,y):
    pred=sc.argmax(-1)
    good=pred[:,:2]==torch.stack((y,1-y),1)
    net=good.all(1).int()-(~good).all(1).int()
    d=(1-2*y)*((sc[:,0,0]-sc[:,0,1])-(sc[:,1,0]-sc[:,1,1]))
    return pred,good,net,d
def train_one(train,valid,region,objective,nonlinear,seed):
    x,n,y=train
    vx,vn,vy=valid
    x=get(x,region)
    vx=get(vx,region)
    mean=x.mean((0,1))
    scale=x.std((0,1)).clamp_min(1e-6)
    x=(x-mean)/scale
    vx=(vx-mean)/scale
    n=F.layer_norm(n,(4096,))
    vn=F.layer_norm(vn,(4096,))
    torch.manual_seed(seed)
    p=Head(nonlinear).cuda()
    opt=torch.optim.AdamW(p.parameters(),lr=.0005,weight_decay=.01)
    best=None
    for epoch in range(1,31):
        for ix in torch.randperm(len(y),device="cuda").split(32):
            sc=p(x[ix],n[ix])
            labels=torch.stack((y[ix],1-y[ix]),1)
            loss=F.cross_entropy(sc.flatten(0,1),labels.flatten())
            if objective:
                loss=loss+F.softplus(-vals(sc,y[ix])[3]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            sc=p(vx,vn)
            _,_,net,d=vals(sc,vy)
            rank=(float(net.float().mean()),float((d>0).float().mean()),-epoch)
            if best is None or rank>best[0]:
                best=(rank,epoch,{k:t.detach().cpu().clone() for k,t in p.state_dict().items()})
    return dict(rank=best[0],epoch=best[1],weights=best[2],mean=mean.cpu(),scale=scale.cpu(),seed=seed,region=region,objective=objective,nonlinear=nonlinear)
@torch.no_grad()
def score(z,state):
    x,n,y=z
    p=Head(state["nonlinear"]).cuda()
    p.load_state_dict(state["weights"])
    return p((get(x,state["region"])-state["mean"].cuda())/state["scale"].cuda(),F.layer_norm(n,(4096,)))
def metrics(sc,y):
    c,good,net,d=vals(sc,y)
    v=net.cpu().numpy().reshape(-1,2).mean(1)
    rng=np.random.default_rng(42)
    ix=rng.integers(len(v),size=(5000,len(v)))
    return dict(net=float(v.mean()),ci=np.quantile(v[ix].mean(1),[.025,.975]).tolist(),
        correct=int(good.all(1).sum()),reverse=int((~good).all(1).sum()),direction=float(((d>0).float()+.5*(d==0)).mean()),
        irrelevant_flip=int((c[:,0]!=c[:,2]).sum()) if sc.shape[1]==3 else None)
mode=sys.argv[2]
if mode=="select":
    train,valid=(tensor(read(s),"guided") for s in ("train","validation"))
    candidates=[]
    for region in ("target","contrast","all"):
        for objective in (False,True):
            for nl in (False,True):
                states=[train_one(train,valid,region,objective,nl,s) for s in (42,43,44)]
                rank=tuple(np.mean([state["rank"][i] for state in states]) for i in range(3))
                candidates.append((rank,states))
                print(region,objective,nl,rank,flush=True)
    selected=max(candidates,key=lambda x:x[0])
    torch.save(selected[1],w/"heads.pt")
    (w/"selection.json").write_text(json.dumps([dict(rank=r,region=s[0]["region"],objective=s[0]["objective"],nonlinear=s[0]["nonlinear"]) for r,s in candidates],indent=2))
    print("selected",selected[0],selected[1][0]["region"],selected[1][0]["objective"],selected[1][0]["nonlinear"],flush=True)
else:
    states=torch.load(w/"heads.pt",weights_only=False)
    rows=read("test") if mode=="old" else torch.load(w/"fresh_features.pt",weights_only=True)
    assert len(rows)==len({(r["group_id"],r["question_id"]) for r in rows})==1000
    x=tensor(rows,"guided")
    wrong=tensor(rows,"wrong_guided")
    base=tensor(rows,"original")
    by={str(s["seed"]):score(x,s) for s in states}
    by["ensemble"]=torch.stack(list(by.values())).mean(0)
    wrongs={str(s["seed"]):score(wrong,s) for s in states}
    wrongs["ensemble"]=torch.stack(list(wrongs.values())).mean(0)
    originals={str(s["seed"]):score(base,s) for s in states}
    originals["ensemble"]=torch.stack(list(originals.values())).mean(0)
    summaries={}
    with (w/(mode+"_scores.jsonl")).open("x") as f:
        for k,sc in by.items():
            tests=dict(correct=sc,wrong=wrongs[k],original=originals[k],swapped=sc[:,[1,0,2]])
            summaries[k]={key:metrics(z,x[2]) for key,z in tests.items()}
            for i,r in enumerate(rows):
                f.write(json.dumps(dict(seed=k,group=r["group_id"],question=r["question_id"],gold=r["gold"],
                    scores={key:z[i].tolist() for key,z in tests.items()}))+"\n")
    (w/(mode+"_summary.json")).write_text(json.dumps(summaries,indent=2))
    print(mode,summaries,flush=True)
