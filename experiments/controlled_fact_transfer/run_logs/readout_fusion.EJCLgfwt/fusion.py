import hashlib, inspect, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
root=Path.cwd()
out=Path(sys.argv[1])
guided=root/"run_logs/question_pooling.ClMjP0E2/formal"
tuned=root/"run_logs/readout_tuning.9PUpXbb7"
sys.path[:0]=[str(root/"run_logs/lead_swap.qg63uCgR"),str(root/"run_logs/paired_fact_adapt.IdkhWN0t")]
import eval as base
from train_eval import receiver_logits
e=base.e
states=torch.load(tuned/"heads.pt",weights_only=True)
assert [s["seed"] for s in states]==[42,43,44] and all(s["region"]=="contrast" and not s["nonlinear"] for s in states)
source={"validation":guided/"validation_features.pt","old":guided/"test_features.pt","fresh":tuned/"fresh_features.pt"}
rows={k:torch.load(v,weights_only=True) for k,v in source.items()}
keys={s:[(r["group_id"],r["question_id"]) for r in rr] for s,rr in rows.items()}
for s,kk in keys.items():
    n=160 if s=="validation" else 1000
    assert len(kk)==len(set(kk))==n
    assert all(x[0]==y[0] and x[1]!=y[1] for x,y in zip(kk[::2],kk[1::2],strict=True))
saved={}
for r in map(json.loads,(guided/"scores.jsonl").open()):
    if r["condition"].startswith("frozen_guided_"):
        saved[r["condition"],r["group_id"],r["question_id"]]=r["scores"]
native={s:np.asarray([saved["frozen_guided_"+("validation" if s=="validation" else "test"),*k] for k in keys[s]]) for s in ("validation","old")}
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.doc=nn.Linear(256,128,bias=False)
        self.name=nn.Linear(4096,128,bias=False)
    def forward(self,x,n):
        return torch.einsum("bvd,bcd->bvc",self.doc(x),self.name(n))/128**.5
@torch.inference_mode()
def readout(rr,state,source):
    head=Head().cuda().eval()
    head.load_state_dict(state["weights"])
    scores=[]
    for i in range(0,len(rr),32):
        batch=rr[i:i+32]
        p=torch.stack([r[source] for r in batch]).cuda()
        x=p[:,:,:16].mean(2)-p[:,:,16:].mean(2)
        n=F.layer_norm(torch.stack([r["names"] for r in batch]).cuda(),(4096,))
        scores.append(head((x-state["mean"].cuda())/state["scale"].cuda(),n).cpu())
    return torch.cat(scores).numpy().astype(float)
head={}
for s,rr in rows.items():
    head[s]={}
    for state in states:
        h=head[s][str(state["seed"]) ]={"correct":readout(rr,state,"guided")}
        if s!="validation":
            h["wrong"]=readout(rr,state,"wrong_guided")
            h["swapped"]=h["correct"][:,[1,0,2]]
    head[s]["ensemble"]={k:np.mean([h[k] for h in head[s].values()],axis=0) for k in head[s]["42"]}
    if s!="validation":
        prior={(r["seed"],r["group"],r["question"]):r["scores"] for r in map(json.loads,(tuned/(s+"_scores.jsonl")).open())}
        for name,h in head[s].items():
            for cond,a in h.items():
                p=np.array([prior[name,*k][cond] for k in keys[s]])
                assert np.allclose(p,a,rtol=3e-5,atol=3e-5),(s,name,cond,np.max(abs(p-a)))
y={s:np.array([r["gold"] for r in rr]) for s,rr in rows.items()}
def contrast(z): return z-z.mean(-1,keepdims=True)
def measure(sc,s):
    pred=sc.argmax(-1)
    a,b=pred[:,0]==y[s],pred[:,1]==1-y[s]
    ok,rev=a&b,~a&~b
    return pred,ok,rev,ok.astype(int)-rev.astype(int)
grid=(0.,.125,.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.,float("inf"))
def fuse(a,b,w): return b if np.isinf(w) else a+w*contrast(b)
def val(w):
    return float(np.mean([measure(fuse(native["validation"],h["correct"],w),"validation")[3].mean() for k,h in head["validation"].items() if k!="ensemble"]))
finite=max(grid[:-1],key=lambda w:(val(w),-w))
best=max(grid,key=lambda w:(val(w),-w))
selection=dict(finite=finite,overall=str(best),grid={str(w):val(w) for w in grid})
(out/"selection.json").write_text(json.dumps(selection,indent=2))
print("selection",selection,flush=True)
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
m.loaded_receiver_model.model.eval()
@torch.inference_mode()
def score_native(rr):
    pieces=[]
    for i in range(0,len(rr),8):
        subset=rr[i:i+8]
        z=torch.cat([r["guided"] for r in subset]).cuda()
        prompts=[r["prompt"] for r in subset for _ in range(3)]
        pieces.append(receiver_logits(m,prompts,z).reshape(len(subset),3,2).cpu().numpy())
        if i%160==0: print("Mistral progress",i,len(rr),flush=True)
    return np.concatenate(pieces)
check=score_native(rows["old"][:32])
assert np.array_equal(check,native["old"][:32]),"saved baseline does not match replay"
native["fresh"]=score_native(rows["fresh"])
assert native["fresh"].shape==(1000,3,2)
def ci(net):
    a=np.asarray(net,dtype=float).reshape(-1,2).mean(1)
    rng=np.random.default_rng(42)
    ix=rng.integers(len(a),size=(10000,len(a)))
    return [float(a.mean()),*np.quantile(a[ix].mean(1),[.025,.975]).tolist()]
def summary(z,s):
    p,ok,rev,n=measure(z,s)
    return dict(net=ci(n),correct=int(ok.sum()),reverse=int(rev.sum()),irrelevant_flips=int((p[:,0]!=p[:,2]).sum()) if p.shape[1]==3 else None)
report={}
with (out/"scores.jsonl").open("x") as f:
    for s in ("old","fresh"):
        report[s]={"native":summary(native[s],s)}
        for name,h in head[s].items():
            ref=measure(h["correct"],s)[3]
            cond={"head":h["correct"],"fused":fuse(native[s],h["correct"],finite),
                  "wrong":fuse(native[s],h["wrong"],finite),"swapped":fuse(native[s],h["swapped"],finite)}
            report[s][name]={k:summary(z,s) for k,z in cond.items()}
            report[s][name]["fusion_minus_head"]=ci(measure(cond["fused"],s)[3]-ref)
            for key,i in zip(keys[s],range(len(keys[s])),strict=True):
                f.write(json.dumps(dict(split=s,seed=name,group=key[0],question=key[1],gold=int(y[s][i]),native=native[s][i].tolist(),scores={k:z[i].tolist() for k,z in cond.items()}))+"\n")
(out/"summary.json").write_text(json.dumps(dict(selection=selection,results=report,checkpoint_sha=e.CHECKPOINT_SHA,validated_saved_logits=32,counts={s:len(k) for s,k in keys.items()}),indent=2))
print("completed",flush=True)
