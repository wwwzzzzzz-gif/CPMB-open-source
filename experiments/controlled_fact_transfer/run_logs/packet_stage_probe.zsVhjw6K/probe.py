import glob, hashlib, inspect, json, math, os, random, re, sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

root = Path.cwd()
work = Path(sys.argv[1])
smoke = len(sys.argv) > 2
sys.path.insert(0, str(root/"run_logs/paired_fact_mcq.z9AtEWfw"))
import eval_paired_mcq as e

source = root/"artifacts/data/paired_fact_substitution/cpmb_paired_training_v1"
cp = root/"artifacts/checkpoints/paired_fact_qasper_recovered"
checkpoint = cp/"llama_mistral_cpmb_interface.original.pt"
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == "33cb3faa98b81b78c3152d5a745113250e51087edfb862f2b5a8eba6663948ff"
rng = random.Random(78)
splits = {}
manifest = json.loads((source/"dataset_manifest.json").read_text())
for k in ("train","validation","test"):
    p = source/(k+".jsonl")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["splits"][k]["sha256"]
    data = list(map(json.loads,p.open()))
    groups = {"test_"+t:[r for r in data if r["evaluation_group"]==t] for t in ("seen","unseen")} if k=="test" else {k:data}
    for name,rows in groups.items():
        n = ({"train":8,"validation":4}.get(name,4) if smoke else {"train":600,"validation":200}.get(name,400))
        splits[name] = [r for label in ("A","B") for r in rng.sample([x for x in rows if x["gold_option_a"]==label],n//2)]
        rng.shuffle(splits[name])
def ids(rows): return {r["pair_id"] for r in rows}
def projects(rows): return {x for r in rows for x in re.findall(r"R-\d+",r["context_a"])}
def names(rows): return {x for r in rows for x in r["options"].values()}
for i, a in enumerate(splits.values()):
    for b in list(splits.values())[i+1:]:
        assert not ids(a)&ids(b) and not projects(a)&projects(b)
assert not names(splits["test_seen"]+splits["test_unseen"])&names(splits["train"]+splits["validation"])
(work/"split_ids.json").write_text(json.dumps({k:sorted(ids(v)) for k,v in splits.items()},indent=2))
cfg=json.loads((cp/"experiment_setup.json").read_text())["config"]
skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
params={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
torch.backends.cuda.matmul.allow_tf32=False
m=e.CPMBModel("/root/autodl-tmp/models/Llama-3.1-8B-Instruct","/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3","cuda",**params)
m.load_trainable_checkpoint(str(checkpoint))
m.eval()
m.loaded_sender_model.model.eval()
m.requires_grad_(False)
sender=m.loaded_sender_model
encoder=m.sender_packet_builder.packet_encoder
capture={}
def collect(module,args,kwargs,out):
    v=kwargs["selected_layer_values"]
    capture.update(v=torch.cat([v[k] for k in sorted(v)],dim=-1), fused=out.fused_tokens[0], packet=out.packet[0])
hook=encoder.register_forward_hook(collect,with_kwargs=True)
def dump_features():
    for split,rows in splits.items():
        folder=work/split
        folder.mkdir()
        for lo in range(0,len(rows),16):
            chunk=[]
            for r in rows[lo:lo+16]:
                q=r["question"]
                assert r["options"][r["gold_option_a"]]==r["answer_a"] and r["options"][r["gold_option_b"]]==r["answer_b"]
                assert r["context_a"].replace(r["answer_a"],r["answer_b"],1)==r["context_b"]
                embeds=[]
                for label in "AB":
                    tokens=sender.tokenizer(" "+r["options"][label],add_special_tokens=False).input_ids
                    embed=sender.model.get_input_embeddings()(torch.tensor(tokens,device="cuda")).float().mean(0)
                    embeds.append(embed.cpu().clone())
                record=dict(pair_id=r["pair_id"],gold_a=int(r["gold_option_a"]=="B"),names=torch.stack(embeds))
                features=defaultdict(list)
                for v in "ab":
                    capture.clear()
                    p=m.build_packet_batch(e.cpmb_collate_fn([{"sample":e.QASample("inference",q,r["context_"+v],"")}]))
                    assert set(capture)=={"v","fused","packet"}
                    assert not p.packets[0].metadata["prompt_was_truncated"]
                    assert torch.equal(capture["packet"],p.stacked_packet_tensor[0])
                    for k,t in capture.items():
                        assert t.ndim==2 and torch.isfinite(t).all()
                        features[k].append(t.to(device="cpu",dtype=torch.float16))
                for k,v in features.items():
                    assert v[0].shape[-1]==v[1].shape[-1]
                    record[k]=v
                chunk.append(record)
            torch.save(chunk,folder/f"{lo:04d}.pt")
            if lo==0 or lo%64==0 or lo+16>=len(rows):
                print("extract",split,min(lo+16,len(rows)),len(rows),{k:[list(t.shape) for t in chunk[0][k]] for k in ("v","fused","packet")},flush=True)
with torch.inference_mode(): dump_features()
hook.remove()
capture.clear()
del hook, encoder, sender, m
torch.cuda.empty_cache()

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
    files=sorted((work/split).glob("*.pt"))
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
    for pool in ("mean","softmax"):
        tag=f"{key}_{pool}"
        random.seed(123)
        torch.manual_seed(123)
        model=Probe(sample[key][0].shape[-1],pool).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        best=None
        for ep in range(1,3 if smoke else 13):
            for rows in batches("train",True):
                x,n,g,mask=tensors(rows,key)
                loss=F.cross_entropy(model(x,n,mask).flatten(0,1),g.flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            valid,_=assess(model,key,"validation")
            if best is None or valid["loss"]<best[0]:
                best=(valid["loss"],ep,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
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
