import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
w=Path(sys.argv[1])
data={k:torch.load(w/(k+"_features.pt"),weights_only=True) for k in ("train","validation","test")}
stages=("fused","random64","token64","value64","pooled64","mha64","packet")
def bootstrap(y):
    y=y.reshape(-1,2).mean(1)
    rng=np.random.default_rng(42)
    return [float(y.mean()),*np.quantile(y[rng.integers(len(y),size=(5000,len(y)))].mean(1),[.025,.975]).tolist()]
def meanvec(k,x,P):
    if k=="random64": x=x@P
    return x.mean(0)
def features(k,P):
    result={}
    for s,rows in data.items():
        X=torch.stack([torch.stack([meanvec(k,x,P) for x in r["fused" if k=="random64" else k]]) for r in rows]).cuda()
        N=torch.stack([r["names"] for r in rows]).cuda()
        sign=torch.tensor([1-2*r["gold"] for r in rows],device="cuda")
        result[s]=(X,N,sign)
    return result
class Probe(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.x=nn.Linear(d,64,bias=False)
        self.n=nn.Linear(4096,64,bias=False)
    def forward(self,X,N):
        xn=F.layer_norm(X,(X.shape[-1],))
        nn=F.layer_norm(N,(N.shape[-1],))
        return (self.x(xn[:,0]-xn[:,1])*self.n(nn[:,0]-nn[:,1])).sum(-1)/8
P=torch.linalg.qr(torch.randn(256,64,generator=torch.Generator().manual_seed(87))).Q
result={}
per={}
for k in stages:
    dataset=features(k,P)
    xx,test_names,ss=dataset["test"]
    geom=((xx[:,0]-xx[:,1]).square().mean(1).sqrt() / xx.square().mean((1,2)).sqrt().clamp_min(1e-12)).median().item()
    result[k]={"relative_mean_rms_median":geom}
    for control in (False,True):
        torch.manual_seed(123)
        model=Probe(xx.shape[-1]).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        x,n,s=dataset["train"]
        if control:
            gs=torch.randperm(len(s)//2,device="cuda")
            s=s.reshape(-1,2)[gs].flatten()
        best=None
        for epoch in range(1,13):
            for j in torch.randperm(len(x),device="cuda").split(24):
                loss=F.softplus(-s[j]*model(x[j],n[j])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                x1,n1,s1=dataset["validation"]
                d=model(x1,n1)*s1
                acc=((d>0).float()+.5*(d==0).float()).mean().item()
                if best is None or acc>best[0]:
                    best=(acc,epoch,{k:t.detach().clone() for k,t in model.state_dict().items()})
        model.load_state_dict(best[2])
        with torch.no_grad():
            d=model(xx,test_names)*ss
            wins=((d>0).float()+.5*(d==0).float()).cpu().numpy()
            result[k]["shuffled" if control else "trained"]={"direction":bootstrap(wins),"validation":best[0],"epoch":best[1]}
            if not control: per[k]=wins
    print(k,result[k],flush=True)
comp={a+"->"+b:bootstrap(per[b]-per[a]) for a,b in zip(stages[:-1],stages[1:]) if b!="random64" and a!="random64"}
comp["fused->token64"]=bootstrap(per["token64"]-per["fused"])
(w/"paired_probe_summary.json").write_text(json.dumps(dict(stages=result,comparisons=comp),indent=2))
