import json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
w=Path(sys.argv[1])
old=Path("run_logs/receiver_readout.Rl2zYr0K/formal/guided_readout_seed42.pt")
class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.doc=nn.Linear(256,64,bias=False)
        self.candidate=nn.Linear(4096,64,bias=False)
    def forward(self,x,n):
        d=self.doc(F.layer_norm(x,(256,)))
        c=self.candidate(F.layer_norm(n,(4096,)))
        z=torch.einsum("bvtd,bcd->bvtc",d,c)/8
        return torch.logsumexp(z,2)-math.log(x.shape[2])
model=Reference().cuda()
model.load_state_dict(torch.load(old,weights_only=True),strict=True)
def net(s,y):
    a=s.argmax(-1)
    c=a[:,:2]==np.stack((y,1-y),1)
    return c.all(1).astype(int)-(~c).all(1).astype(int)
def ci(x):
    x=x.reshape(-1,2).mean(1)
    ix=np.random.default_rng(42).integers(len(x),size=(10000,len(x)))
    return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975])]
report={}
with torch.inference_mode():
    for mode,file in (("old",Path("run_logs/question_pooling.ClMjP0E2/formal/test_features.pt")),("fresh",w/"fresh_features.pt")):
        rows=torch.load(file,weights_only=True)
        improved=[r for r in map(json.loads,(w/(mode+"_scores.jsonl")).open()) if r["seed"]=="42"]
        assert len(rows)==len(improved)==1000
        assert all((r["group_id"],r["question_id"],r["gold"])==(z["group"],z["question"],z["gold"]) for r,z in zip(rows,improved,strict=True))
        assert len({r["group_id"] for r in rows})==500 and all(a["group_id"]==b["group_id"] for a,b in zip(rows[::2],rows[1::2],strict=True))
        p=torch.cat([model(torch.stack([r["guided"] for r in rows[i:i+32]]).cuda(),torch.stack([r["names"] for r in rows[i:i+32]]).cuda()).cpu() for i in range(0,len(rows),32)]).numpy()
        y=np.array([r["gold"] for r in rows])
        before=net(p,y)
        after=net(np.array([r["scores"]["correct"] for r in improved]),y)
        report[mode]=dict(reference_seed42=ci(before),improved_seed42=ci(after),paired_gain=ci(after-before),
            retrieval_hits=sum(sum(r["retrieval_hits"]) for r in rows),retrieval_total=sum(len(r["retrieval_hits"]) for r in rows))
        print(mode,report[mode],flush=True)
(w/"reference_comparison.json").write_text(json.dumps(report,indent=2))
