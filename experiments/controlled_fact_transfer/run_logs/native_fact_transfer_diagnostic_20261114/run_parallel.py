from pathlib import Path
import json, sys, math, copy, random, inspect, os, time, subprocess
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
Q=ROOT/"run_logs/question_pooling.ClMjP0E2/formal"
T=ROOT/"run_logs/readout_tuning.9PUpXbb7"
EOS=ROOT/"artifacts/data/qasper_seed_readiness/stability_20261114"
SEED=42

def write(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2)+"\n")
    temp.replace(path)

def metric(scores, gold):
    a=np.asarray(scores)
    y=np.asarray(gold)
    assert len(a)%2==0 and a.shape==(len(y),a.shape[1],2) and np.isfinite(a).all()
    pred=a.argmax(-1)
    good=pred[:,:2]==np.stack((y,1-y),axis=1)
    follow=good.all(1)
    reverse=(~good).all(1)
    net=follow.astype(int)-reverse.astype(int)
    group=net.reshape(-1,2).mean(1)
    ix=np.random.default_rng(SEED).integers(len(group),size=(5000,len(group)))
    margin=(1-2*y)*((a[:,0,0]-a[:,0,1])-(a[:,1,0]-a[:,1,1]))
    return dict(n=len(y),correct=int(follow.sum()),reverse=int(reverse.sum()),net=float(net.mean()),
                ci=np.quantile(group[ix].mean(1),[.025,.975]).tolist(),
                direction=float((margin>0).mean()+.5*(margin==0).mean()),
                zero_margin=int((margin==0).sum()),mean_margin=float(margin.mean()),
                irrelevant_flips=int((pred[:,0]!=pred[:,2]).sum()) if a.shape[1]==3 else None)

def load():
    files={s:Q/(s+"_features.pt") for s in ("train","validation","test")}
    files["fresh"]=T/"fresh_features.pt"
    result={}
    ids={}
    for split,p in files.items():
        rows=torch.load(p,weights_only=True,map_location="cpu")
        keys=[(r["group_id"],r["question_id"]) for r in rows]
        assert len(keys)==len(set(keys))=={"train":480,"validation":160,"test":1000,"fresh":1000}[split]
        assert all(a[0]==b[0] and (a[1],b[1])==("primary","complement") for a,b in zip(keys[::2],keys[1::2],strict=True))
        ids[split]=set(keys)
        result[split]=dict(keys=keys,prompts=[r["prompt"] for r in rows], y=torch.tensor([r["gold"] for r in rows]),
                           names=torch.stack([r["names"] for r in rows]),
                           **{k:torch.stack([r[k] for r in rows]) for k in ("original","guided","wrong_guided") if k in rows[0]})
    for s,a in ids.items():
        for t,b in ids.items():
            if s!=t: assert not a&b
    return result

def view(packet,region):
    if region=="mean": return packet.mean(-2)
    if region=="contrast": return packet[...,:16,:].mean(-2)-packet[...,16:,:].mean(-2)
    return torch.cat((packet.mean(-2),packet[...,:16,:].mean(-2)-packet[...,16:,:].mean(-2)),dim=-1)

def margins(s,y):
    return (1-2*y)*((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))

def cpu_probe():
    torch.set_num_threads(2)
    data=load()
    report={}
    for kind in ("original","guided"):
        report[kind]={}
        for region in ("mean","contrast","combined"):
            train=data["train"]; valid=data["validation"]
            train_x=view(train[kind],region); mu=train_x.mean((0,1)); sd=train_x.std((0,1)).clamp_min(1e-6)
            x={s:(view(r[kind],region)-mu)/sd for s,r in data.items()}
            n={s:F.layer_norm(r["names"],(4096,)) for s,r in data.items()}
            for paired in (False,True):
                tag=f"{region}_{'pair' if paired else 'ce'}"
                trials=[]
                for seed in (42,43,44):
                    torch.manual_seed(seed)
                    doc=nn.Linear(mu.numel(),128,bias=False)
                    name=nn.Linear(4096,128,bias=False)
                    opt=torch.optim.AdamW([*doc.parameters(),*name.parameters()],lr=5e-4,weight_decay=.01)
                    def score(s,ix=None):
                        u,v=x[s],n[s]
                        if ix is not None:u,v=u[ix],v[ix]
                        return torch.einsum("bvd,bcd->bvc",doc(u),name(v))/math.sqrt(128)
                    best=None
                    for epoch in range(1,31):
                        for ix in torch.randperm(len(train["y"])).split(32):
                            y=train["y"][ix]
                            z=score("train",ix)
                            loss=F.cross_entropy(z.flatten(0,1),torch.stack((y,1-y),1).flatten())
                            if paired: loss=loss+F.softplus(1-margins(z,y)).mean()
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                        with torch.no_grad():
                            v=score("validation")
                            met=metric(v.numpy(),valid["y"])
                            rank=(met["net"],met["direction"],-epoch)
                        if best is None or rank>best[0]:
                            best=(rank,epoch,copy.deepcopy(doc.state_dict()),copy.deepcopy(name.state_dict()))
                    trials.append(best)
                report[kind][tag]={"validation_mean_single_head_net":float(np.mean([t[0][0] for t in trials])),
                                   "epochs":[t[1] for t in trials]}
                states=(trials,mu,sd,region)
                report[kind][tag]["selection_key"]=[float(np.mean([t[0][i] for t in trials])) for i in range(3)]
                if "selected" not in report[kind] or report[kind][tag]["selection_key"]>report[kind][report[kind]["selected"]]["selection_key"]:
                    report[kind]["selected"]=tag
                    selected=states
            trials,mu,sd,region=selected
            def predict(rr,k):
                z=(view(rr[k],region)-mu)/sd
                names=F.layer_norm(rr["names"],(4096,))
                return torch.stack([torch.einsum("bvd,bcd->bvc",F.linear(z,t[2]["weight"]),F.linear(names,t[3]["weight"]))/math.sqrt(128) for t in trials]).mean(0)
            report[kind]["selected_results"]={s:metric(predict(data[s],kind),data[s]["y"]) for s in ("validation","test","fresh")}
            write(OUT/"cpu_probe.json",report)
            print(kind,report[kind]["selected"],report[kind]["selected_results"],flush=True)

def wait_for_eos():
    while True:
        s=(EOS/"eos_only.status").read_text().strip()
        if s=="completed": return
        if s.startswith("failed"): raise RuntimeError("EOS job failed; no GPU was taken")
        if not Path("/proc", (EOS/"eos_only.pid").read_text().strip()).exists():
            raise RuntimeError("EOS progress needs checking; no GPU was taken")
        time.sleep(45)

def gpu():
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    sys.path[:0]=[str(ROOT/"run_logs/lead_swap.qg63uCgR"),str(ROOT/"run_logs/paired_fact_adapt.IdkhWN0t")]
    import eval as base
    from train_eval import receiver_logits
    e=base.e
    d=ROOT/"artifacts/checkpoints/paired_fact_qasper_recovered"
    ck=d/"llama_mistral_cpmb_interface.original.pt"
    assert e.digest(ck)==e.CHECKPOINT_SHA
    cfg=json.loads((d/"experiment_setup.json").read_text())["config"]
    skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
    kwargs={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
    m=e.CPMBModel(cfg["sender_model_name_or_path"],cfg["receiver_model_name_or_path"],"cuda",use_sender_cache_only=True,
                  packet_cache_dir=str(ROOT/"artifacts/data/qasper_seed_readiness/cache/train"),**kwargs)
    m.load_trainable_checkpoint(str(ck))
    m.eval().requires_grad_(False)
    m.loaded_receiver_model.model.eval()
    adapters=m.receiver_packet_reader.adapters
    params=list(adapters.parameters())
    initial=copy.deepcopy(adapters.state_dict())
    for p in params:p.requires_grad_(True)
    assert {id(p) for p in m.parameters() if p.requires_grad}=={id(p) for p in params}
    data=load()
    batchsize=4
    epochs=8
    train=data["train"]
    report={"checkpoint_sha256":e.CHECKPOINT_SHA,"epochs":epochs,"batch_size_questions":batchsize,"lr":3e-4,"seed":SEED,
            "conditions":{}}
    keys=("original","guided")
    conditions=[(kind,variant) for kind in keys for variant in ("paired","centered_paired")]
    def transform_train(k,mode):
        raw=train[k].float()
        center=raw.mean((0,1)) if mode=="centered_paired" else torch.zeros_like(raw[0,0])
        scale=raw.square().mean().sqrt()/(raw-center).square().mean().sqrt().clamp_min(1e-8) if mode=="centered_paired" else torch.tensor(1.)
        return center,scale
    def forward(rows,z,ix):
        prompts=[rows["prompts"][i] for i in ix for _ in range(z.shape[1])]
        p=z[ix].flatten(0,1).contiguous().cuda()
        return receiver_logits(m,prompts,p).reshape(len(ix),z.shape[1],2)
    def eval_set(rows,z):
        with torch.inference_mode():
            return torch.cat([forward(rows,z,list(range(i,min(i+8,len(z))))).cpu() for i in range(0,len(z),8)])
    for kind,mode in conditions:
        tag=f"{kind}_{mode}"
        (OUT/"gpu.status").write_text(tag+"\n")
        print(tag,flush=True)
        center,scale=transform_train(kind,mode)
        pack={s:(v[kind]-center)*scale for s,v in data.items()}
        adapters.load_state_dict(initial)
        opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=.01)
        best=None
        history=[]
        for ep in range(1,epochs+1):
            order=random.Random(4200+ep).sample(range(len(train["y"])),len(train["y"]))
            for i in range(0,len(order),batchsize):
                ix=order[i:i+batchsize]
                y=train["y"][ix].cuda()
                z=forward(train,pack["train"],ix)
                target=torch.stack((y,1-y),1)
                loss=F.cross_entropy(z.flatten(0,1),target.flatten())+F.softplus(1-margins(z,y)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                if i % 20 == 0:
                    torch.cuda.synchronize()
                    print(f"BENCH {tag} {ep} {i//batchsize+1} {time.time():.6f} {torch.cuda.max_memory_reserved()//2**20}",flush=True)
            val=metric(eval_set(data["validation"],pack["validation"]),data["validation"]["y"])
            history.append(val)
            rank=(val["net"],val["direction"],-ep)
            if best is None or rank>best[0]:
                best=(rank,ep,{k:v.detach().cpu().clone() for k,v in adapters.state_dict().items()})
            print(tag,ep,val,flush=True)
        torch.save(dict(adapter=best[2],center=center,scale=scale,kind=kind,epoch=best[1]),OUT/(tag+".pt"))
        report["conditions"][tag]=dict(epoch=best[1],validation=history[best[1]-1],history=history,training_center_scale=float(scale))
        write(OUT/"gpu_progress.json",report)
    selected=max(report["conditions"],key=lambda tag:(report["conditions"][tag]["validation"]["net"],
                                                      report["conditions"][tag]["validation"]["direction"]))
    report["selected"]=selected
    for tag in [*report["conditions"]]:
        st=torch.load(OUT/(tag+".pt"),weights_only=True)
        adapters.load_state_dict(st["adapter"])
        results={}
        with (OUT/(tag+"_scores.jsonl")).open("x") as f:
            for s in ("test","fresh"):
                rr=data[s]
                conds={"matched":st["kind"]}
                if st["kind"]=="guided":conds["second_rank"]="wrong_guided"
                for cond,k in conds.items():
                    z=eval_set(rr,(rr[k]-st["center"])*st["scale"])
                    results[f"{s}_{cond}"]=metric(z,rr["y"])
                    for (group,role),y,score in zip(rr["keys"],rr["y"],z,strict=True):
                        f.write(json.dumps(dict(split=s,condition=cond,group=group,question=role,gold=int(y),scores=score.tolist()))+"\n")
        report["conditions"][tag]["held_out"]=results
        write(OUT/"gpu_summary.json",report)
    (OUT/"gpu.status").write_text("completed\n")

if __name__=="__main__":
    phase=sys.argv[1]
    try:
        if phase=="cpu":
            cpu_probe()
            (OUT/"cpu.status").write_text("completed\n")
        elif phase=="gpu":
            gpu()
        else:
            raise ValueError(phase)
    except Exception:
        (OUT/(phase+".status")).write_text("failed: see log\n")
        raise
