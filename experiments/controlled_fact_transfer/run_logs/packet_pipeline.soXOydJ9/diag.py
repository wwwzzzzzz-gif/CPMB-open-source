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
test=random.Random(309).sample(test,200)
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
capture={}
def enc_hook(module,args,out): capture["fused"]=out.fused_tokens
def lin(x,layer): return F.linear(x,layer.weight.float(),None if layer.bias is None else layer.bias.float())
def rms(t): return t.float().square().mean().sqrt().item()
def mass(x): return float(x.abs().mean())
def replay(fused,indices,matched):
    qt=lin(enc.packet_queries[None].float(),enc.low_rank_query_proj)
    kv=lin(fused.float(),enc.low_rank_token_proj)
    weights=att.in_proj_weight.float().chunk(3)
    biases=att.in_proj_bias.float().chunk(3)
    inner=[F.linear(x,y,z) for x,y,z in zip((qt,kv,kv),weights,biases)]
    def heads(t): return t.reshape(1,t.shape[1],att.num_heads,-1).transpose(1,2)
    q,k,v=map(heads,inner)
    logits=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
    probs=logits.softmax(-1)
    def agg(p):
        return (p@v).transpose(1,2).reshape(1,32,-1)
    raw=agg(probs)
    low=lin(raw,att.out_proj)
    final=lin(low,enc.low_rank_output_proj)
    def masked(idx):
        ix=torch.zeros_like(logits,dtype=torch.bool)
        ix[...,idx]=True
        return lin(lin(agg(logits.masked_fill(~ix,-torch.inf).softmax(-1)),att.out_proj),enc.low_rank_output_proj)
    return dict(fused=fused,token64=kv,value64=inner[2],pooled64=raw,mha64=low,packet=final),masked(indices),masked(matched)
def evidence(q,doc,meta):
    tok=m.loaded_sender_model.tokenizer
    prompt=build_cpmb_sender_prompt(q["question"],doc)
    assert prompt.endswith(doc)
    line=next(l for l in doc.splitlines() if q["target_project"] in l)
    lo=len(prompt)-len(doc)+doc.index(line)
    offsets=tok(prompt,return_offsets_mapping=True,add_special_tokens=False).offset_mapping
    offset=len(offsets)-meta["context_token_length"]
    span={i-offset for i,(a,b) in enumerate(offsets) if a<lo+len(line) and b>lo}
    positions=meta["selected_token_positions"]
    indices=[i for i,p in enumerate(positions) if p in span]
    assert indices and len(indices)<=len(positions)//2
    return indices,span,positions

def traced(ids,labels,packet,gate_one=False):
    traces={}
    handles=[]
    def trace_hook(layer):
        def hook(mod,inputs,out):
            h=inputs[0][0,-1].float()
            d=out.delta_memory[0,-1].float()
            gate=out.gate_values[0,-1].float()
            updated=out.updated_hidden_states
            if gate_one:
                updated=inputs[0]+out.delta_memory
                out=replace(out,updated_hidden_states=updated)
            traces[layer]={"hidden":h,"read":d,"gate":gate,
                "inject":d if gate_one else gate*d,
                "added":updated[0,-1].float()-h,"after":updated[0,-1].float()}
            if gate_one: return out
        return hook
    for layer in e.LAYERS:
        handles.append(reader.adapters[str(layer)].register_forward_hook(trace_hook(layer)))
    hs=[]
    def norm_hook(mod,inp,out): hs.append(out[0,-1].float())
    lm=m.loaded_receiver_model.model
    handles.append(lm.model.norm.register_forward_hook(norm_hook))
    try:
        scores,_=e.forward_scores(m,ids,labels,packet)
    finally:
        for h in handles: h.remove()
    assert len(hs)==1 and len(traces)==3
    return scores,traces,hs[0]

def trace_delta(a,b):
    layers={}
    for l in e.LAYERS:
        x,y=a[1][l],b[1][l]
        layers[l]={k:dict(pair=rms(x[k]-y[k]),level=(rms(x[k])+rms(y[k]))/2) for k in x}
    return dict(layers=layers,final=rms(a[2]-b[2]))

stages=("fused","token64","value64","pooled64","mha64","packet")
features={}
rx=[]
diag=[]
handle=enc.register_forward_hook(enc_hook)
with torch.inference_mode():
    for split,rows in splits.items():
        store=[]
        for i,row in enumerate(rows,1):
            for q in row["questions"]:
                options=[]
                for label in "AB":
                    tok=m.loaded_sender_model.tokenizer
                    t=tok(" "+row["options"][label],add_special_tokens=False).input_ids
                    options.append(m.loaded_sender_model.model.get_input_embeddings()(torch.tensor(t,device="cuda")).float().mean(0).cpu())
                lm=m.loaded_receiver_model
                ids,label_ids=e.render_input(lm.tokenizer,q["receiver_prompt"],lm.device)
                rec=dict(group_id=row["group_id"],question_id=q["question_id"],gold=int(q["gold"]["original"]=="B"),names=torch.stack(options))
                rec.update({k:[] for k in stages})
                traces={k:[] for k in ("original","oracle","matched","gate1","oracle_gate1")}
                for variant in ("original","target_swap"):
                    doc=row["contexts"][variant]
                    pack=m.build_packet_batch(e.cpmb_collate_fn([{"sample":e.QASample("inference",q["question"],doc,"")}]))
                    actual=pack.stacked_packet_tensor
                    meta=pack.packets[0].metadata
                    assert not meta["prompt_was_truncated"]
                    ix,span,positions=evidence(q,doc,meta)
                    other=[j for j in range(len(positions)) if j not in ix]
                    matched=sorted(random.Random(row["group_id"]+q["question_id"]).sample(other,len(ix)))
                    z,oracle,control=replay(capture["fused"],ix,matched)
                    assert (z["packet"]-actual.float()).norm()/actual.float().norm() < .005
                    z["packet"]=actual
                    for key in stages:
                        rec[key].append(z[key][0].float().cpu())
                    diag.append(dict(split=split,selected=len(ix),total=len(span)))
                    if split=="test":
                        for key,p in (("original",actual),("oracle",oracle),("matched",control),("gate1",actual),("oracle_gate1",oracle)):
                            traces[key].append(traced(ids,label_ids,p.to(actual),gate_one=key in ("gate1","oracle_gate1")))
                store.append(rec)
                if split=="test":
                    for key,(a,b) in traces.items():
                        s={"original":a[0],"target_swap":b[0]}
                        pred=[max(e.LABELS,key=s[v].__getitem__) for v in s]
                        ga=q["gold"]["original"]
                        gb=q["gold"]["target_swap"]
                        signed=(1 if ga=="A" else -1)*((a[0]["A"]-a[0]["B"])-(b[0]["A"]-b[0]["B"]))
                        rx.append(dict(group_id=row["group_id"],question_id=q["question_id"],condition=key,scores=s,pred=pred,correct=pred==[ga,gb],reverse=pred==[gb,ga],margin=signed,trace=trace_delta(a,b)))
            if i==1 or i%20==0 or i==len(rows): print("extract",split,i,len(rows),flush=True)
        torch.save(store,w/(split+"_features.pt"))
        features[split]=store
handle.remove()
with (w/"receiver.jsonl").open("w") as f:
    for r in rx: f.write(json.dumps(r)+"\n")
(w/"evidence.json").write_text(json.dumps(diag))
del m,enc,att,reader,lm,side,handle,capture,traces,pack,actual
torch.cuda.empty_cache()

def ci(data):
    x=np.asarray(data,dtype=float).reshape(-1,2).mean(1)
    idx=np.random.default_rng(42).integers(len(x),size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(x[idx].mean(1),[.025,.975]).tolist()]
def test_scores(s,gold):
    pred=s.argmax(-1).cpu().numpy()
    g=gold.cpu().numpy()
    good=pred==g
    margin=((1-2*gold[:,0])*((s[:,0,0]-s[:,0,1])-(s[:,1,0]-s[:,1,1]))).cpu().numpy()
    return good,margin
class Probe(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.doc=nn.Linear(dim,64,bias=False)
        self.names=nn.Linear(4096,64,bias=False)
    def forward(self,x,n,mask):
        d=self.doc(F.layer_norm(x,(x.shape[-1],)))
        q=self.names(F.layer_norm(n,(n.shape[-1],)))
        scores=torch.einsum("bvtd,bcd->bvtc",d,q)/8
        return torch.logsumexp(scores.masked_fill(~mask[...,None],-torch.inf),2)-mask.sum(2,keepdim=True).log()
def load_stage(split,key):
    rows=features[split]
    seq=[v for r in rows for v in r[key]]
    lengths=torch.tensor([len(v) for v in seq],device="cuda")
    x=nn.utils.rnn.pad_sequence(seq,batch_first=True).to("cuda")
    mask=(torch.arange(x.shape[1],device="cuda")[None,:]<lengths[:,None]).reshape(len(rows),2,-1)
    x=x.reshape(len(rows),2,*x.shape[1:])
    names=torch.stack([r["names"] for r in rows]).cuda()
    gold=torch.tensor([[r["gold"],1-r["gold"]] for r in rows],device="cuda")
    return x,names,mask,gold
res={}
probe_rows={}
for key in stages:
    datasets={s:load_stage(s,key) for s in splits}
    train_x,train_n,train_mask,train_gold=datasets["train"]
    torch.manual_seed(42)
    probe=Probe(train_x.shape[-1]).cuda()
    opt=torch.optim.AdamW(probe.parameters(),lr=.001)
    best=None
    for epoch in range(1,3 if mode=="smoke" else 17):
        probe.train()
        for ix in torch.randperm(len(train_x),device="cuda").split(24):
            s=probe(train_x[ix],train_n[ix],train_mask[ix])
            loss=F.cross_entropy(s.flatten(0,1),train_gold[ix].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        probe.eval()
        with torch.no_grad():
            x,n,mask,y=datasets["validation"]
            val=F.cross_entropy(probe(x,n,mask).flatten(0,1),y.flatten()).item()
            if best is None or val<best[0]: best=(val,epoch,{k:t.detach().clone() for k,t in probe.state_dict().items()})
    probe.load_state_dict(best[2])
    with torch.no_grad():
        x,n,mask,y=datasets["test"]
        good,margin=test_scores(probe(x,n,mask),y)
        net=good.all(1).astype(int)-(~good).all(1).astype(int)
        probe_rows[key]=net.tolist()
        res[key]=dict(epoch=best[1],accuracy=float(good.mean()),correct=int(good.all(1).sum()),reverse=int((~good).all(1).sum()),net=ci(net),margin=ci(margin),positive=ci(margin>0))
    print("probe",key,res[key],flush=True)
comparisons={}
for a,b in zip(stages[:-1],stages[1:]):
    comparisons[a+"->"+b]=ci(np.asarray(probe_rows[b])-np.asarray(probe_rows[a]))
receiver={}
for key in ("original","oracle","matched","gate1","oracle_gate1"):
    rr=[r for r in rx if r["condition"]==key]
    assert len(rr)==len({(r["group_id"],r["question_id"]) for r in rr})==2*len(splits["test"])
    net=[int(r["correct"])-int(r["reverse"]) for r in rr]
    v=dict(net=ci(net),margin=ci([r["margin"] for r in rr]),correct=sum(r["correct"] for r in rr),reverse=sum(r["reverse"] for r in rr),
        final_median=float(np.median([r["trace"]["final"] for r in rr])))
    if key=="original":
        v["layers"]={l:{s:{field:float(np.median([r["trace"]["layers"][l][s][field] for r in rr])) for field in ("pair","level")}
                         for s in rr[0]["trace"]["layers"][l]} for l in e.LAYERS}
    receiver[key]=v
    print("receiver",key,v,flush=True)
(w/"summary.json").write_text(json.dumps(dict(probe=res,comparisons=comparisons,receiver=receiver,counts={k:len(v) for k,v in splits.items()},
 evidence={s:dict(full=sum(r["selected"]==r["total"] for r in diag if r["split"]==s),total=sum(r["split"]==s for r in diag)) for s in splits},
 checkpoint_sha=e.CHECKPOINT_SHA,test_data_sha=e.digest(src/"test_500.jsonl")),indent=2))
(w/"probe_net_per_question.json").write_text(json.dumps(probe_rows))
