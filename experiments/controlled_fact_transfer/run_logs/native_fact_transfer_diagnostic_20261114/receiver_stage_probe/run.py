import copy, hashlib, importlib.util, inspect, json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

root=Path.cwd()
out=Path(__file__).resolve().parent
parent=out.parent
spec=importlib.util.spec_from_file_location("prior",parent/"run.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
layers=(10,18,26)
splits=("train","validation","test","fresh")
kinds=("original","guided")
stages=("k_mean","k_contrast","v_mean","v_contrast","attention","gated","actual_added")
device="cuda"
ckdir=root/"artifacts/checkpoints/paired_fact_qasper_recovered"
checkpoint=ckdir/"llama_mistral_cpmb_interface.original.pt"

def write(path,obj):
    p=path.with_suffix(".tmp")
    p.write_text(json.dumps(obj,indent=2)+"\n")
    p.replace(path)

def extract(data):
    sys.path[:0]=[str(root/"run_logs/lead_swap.qg63uCgR")]
    from eval import e
    import eval_paired_mcq as mcq
    cfg=json.loads((ckdir/"experiment_setup.json").read_text())["config"]
    sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert sha==e.CHECKPOINT_SHA
    skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
    kw={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
    model=e.CPMBModel(cfg["sender_model_name_or_path"],cfg["receiver_model_name_or_path"],device,
        use_sender_cache_only=True,packet_cache_dir=str(root/"artifacts/data/qasper_seed_readiness/cache/train"),**kw)
    model.load_trainable_checkpoint(str(checkpoint))
    model.eval().requires_grad_(False)
    lm=model.loaded_receiver_model
    lm.model.eval()
    reader=model.receiver_packet_reader
    capture={}
    handles=[]
    positions=None
    def slot_hook(layer,prefix):
        def hook(module,inp,output):
            z=output.to(torch.float16).float()
            capture[layer,prefix+"_mean"]=z.mean(1).cpu()
            capture[layer,prefix+"_contrast"]=(z[:,:16].mean(1)-z[:,16:].mean(1)).cpu()
        return hook
    def adapter_hook(layer):
        def hook(module,inp,output):
            h=inp[0]
            ix=torch.arange(h.shape[0],device=h.device)
            v=output.delta_memory[ix,positions]
            capture[layer,"attention"]=v.float().cpu()
            capture[layer,"gated"]=(output.gate_values[ix,positions]*v).float().cpu()
            capture[layer,"actual_added"]=(output.updated_hidden_states[ix,positions].float()-h[ix,positions].float()).cpu()
        return hook
    for layer in layers:
        a=reader.adapters[str(layer)]
        handles.extend((a.kz_up_proj.register_forward_hook(slot_hook(layer,"k")),
                        a.vz_up_proj.register_forward_hook(slot_hook(layer,"v")),
                        a.register_forward_hook(adapter_hook(layer))))
    source_meta={"checkpoint_sha256":sha,"layers":layers,"stages":stages,"seeds":[42,43,44],"device":str(torch.cuda.get_device_name()),
                 "input":"saved original/guided packets; original Mistral chat prompt and A/B position; no model updates",
                 "probe":"per-stage feature mean/std (train only), linear 4096-to-64 on each side, dot product, paired versions CE, AdamW .001, 16 epochs, validation CE selection",
                 "comparison":"test is old exchange set; fresh is independent by document, name and project ID; probe diagnostic, not a fresh paper test"}
    write(out/"manifest.json",source_meta)
    feature={}
    try:
        with torch.inference_mode():
            for split in splits:
                rr=data[split]
                encoded=[mcq.render_input(lm.tokenizer,p,lm.device)[0][0] for p in rr["prompts"]]
                for kind in kinds:
                    (out/"status").write_text(f"extract {split} {kind}\n")
                    batches={k:[] for k in [(l,s) for l in layers for s in stages]}
                    logits=[]
                    packet=rr[kind][:,:2]
                    for start in range(0,len(encoded),12):
                        words=[ids for ids in encoded[start:start+12] for _ in range(2)]
                        ids=nn.utils.rnn.pad_sequence(words,batch_first=True,padding_value=lm.tokenizer.pad_token_id)
                        lens=torch.tensor([len(z) for z in words],device=ids.device)
                        positions=lens-1
                        mask=torch.arange(ids.shape[1],device=ids.device)[None,:]<lens[:,None]
                        p=packet[start:start+12].flatten(0,1).contiguous().cuda()
                        hook,state,_=reader._register_hooks(p)
                        capture.clear()
                        try:
                            z=lm.model(input_ids=ids,attention_mask=mask.long(),use_cache=False,return_dict=True)
                            scores=z.logits[torch.arange(len(words),device=ids.device),positions][:,[1098,1133]].float().cpu()
                        finally:
                            for h in hook:h.remove()
                        assert all(x["called"] for x in state.values()) and capture.keys()==batches.keys()
                        if start==0:
                            hook,_,_=reader._register_hooks(p)
                            try:
                                plain=lm.model(input_ids=ids,attention_mask=mask.long(),use_cache=False,return_dict=True).logits
                                assert torch.equal(scores,plain[torch.arange(len(words),device=ids.device),positions][:,[1098,1133]].float().cpu())
                            finally:
                                for h in hook:h.remove()
                        for k in batches:batches[k].append(capture[k].reshape(-1,2,4096))
                        logits.append(scores.reshape(-1,2,2))
                    feature[split,kind]={k:torch.cat(xs) for k,xs in batches.items()}
                    feature[split,kind]["mistral"]=torch.cat(logits)
                    print("extracted",split,kind,len(encoded),flush=True)
    finally:
        for h in handles:h.remove()
    return feature

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.x=nn.Linear(4096,64,bias=False)
        self.n=nn.Linear(4096,64,bias=False)
    def forward(self,x,n):
        return torch.einsum("bvd,bcd->bvc",self.x(x),self.n(n))/8

def probes(data,feat):
    report={}
    targets={s:torch.stack((r["y"],1-r["y"]),1).cuda() for s,r in data.items()}
    names={s:F.layer_norm(r["names"].cuda(),(4096,)) for s,r in data.items()}
    for kind in kinds:
        report[kind]={"mistral":{s:prior.metric(feat[s,kind]["mistral"],data[s]["y"]) for s in ("test","fresh")}}
        for l in layers:
            rr={}
            report[kind][str(l)]=rr
            for st in stages:
                (out/"status").write_text(f"probe {kind} {l} {st}\n")
                tr=feat["train",kind][l,st].cuda()
                mu=tr.mean((0,1))
                sd=tr.std((0,1)).clamp_min(1e-6)
                xs={s:(feat[s,kind][l,st].cuda()-mu)/sd for s in splits}
                rr[st]={}
                for shuffle in (False,True):
                    # Move both versions of each question together to a different group.
                    seed_scores={s:[] for s in ("test","fresh")}
                    per={}
                    tr_x=xs["train"].roll(2,0) if shuffle else xs["train"]
                    for seed in (42,43,44):
                        torch.manual_seed(seed)
                        p=Head().cuda()
                        opt=torch.optim.AdamW(p.parameters(),lr=.001,weight_decay=.01)
                        best=None
                        for epoch in range(1,17):
                            for ix in torch.randperm(len(tr_x),device=device).split(24):
                                loss=F.cross_entropy(p(tr_x[ix],names["train"][ix]).flatten(0,1),targets["train"][ix].flatten())
                                opt.zero_grad(set_to_none=True)
                                loss.backward()
                                opt.step()
                            with torch.no_grad():
                                val=F.cross_entropy(p(xs["validation"],names["validation"]).flatten(0,1),targets["validation"].flatten()).item()
                            if best is None or val<best[0]:best=(val,epoch,copy.deepcopy(p.state_dict()))
                        p.load_state_dict(best[2])
                        per[str(seed)]={"epoch":best[1]}
                        with torch.no_grad():
                            for s in seed_scores:
                                z=p(xs[s],names[s]).cpu()
                                seed_scores[s].append(z)
                                per[str(seed)][s]=prior.metric(z,data[s]["y"])
                    tag="shuffled_train" if shuffle else "matched_train"
                    ensemble={s:torch.stack(z).mean(0) for s,z in seed_scores.items()}
                    rr[st][tag]=dict(seeds=per,ensemble={s:prior.metric(z,data[s]["y"]) for s,z in ensemble.items()})
                    with (out/"scores.jsonl").open("a") as f:
                        for s,z in ensemble.items():
                            for (g,q),y,score in zip(data[s]["keys"],data[s]["y"],z,strict=True):
                                f.write(json.dumps(dict(packet=kind,layer=l,stage=st,train=tag,split=s,group=g,question=q,gold=int(y),scores=score.tolist()))+"\n")
                write(out/"summary.json",report)
                print(kind,l,st,[(tag,v["ensemble"]["fresh"]["net"]) for tag,v in rr[st].items()],flush=True)
    return report

if __name__=="__main__":
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        data=prior.load()
        probes(data,extract(data))
        (out/"status").write_text("completed\n")
    except Exception:
        (out/"status").write_text("failed: see run.log\n")
        raise
