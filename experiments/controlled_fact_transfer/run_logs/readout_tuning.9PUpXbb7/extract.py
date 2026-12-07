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
names=sorted(set(names)-{n for r in train for n in r["people"]})
projects=[f"R-{i}" for i in range(8900000,8910000)]
fresh_rows=g.generate(500,2026111348,"confirm_swap",names,projects)
g.verify(fresh_rows)
for attr in ("people","project_ids"):
    assert not {v for r in fresh_rows for v in r[attr]} & {v for r in prior+train for v in r[attr]}
(w/"fresh_500.jsonl").write_text("".join(json.dumps(r)+"\n" for r in fresh_rows))
splits={"fresh":fresh_rows}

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
import hashlib
sys.path.insert(0,str(root/"run_logs/paired_fact_adapt.IdkhWN0t"))
from train_eval import receiver_logits
from question_pooling import pool
variants=("original","target_swap","irrelevant_swap")
kinds=("original","guided")
features={}
@torch.no_grad()
def extract():
    for split,rows in splits.items():
        result=[]
        for i,row in enumerate(rows,1):
            for q in row["questions"]:
                names=[]
                for label in "AB":
                    tok=m.loaded_sender_model.tokenizer
                    ids=tok(" "+row["options"][label],add_special_tokens=False).input_ids
                    names.append(m.loaded_sender_model.model.get_input_embeddings()(torch.tensor(ids,device="cuda")).float().mean(0).cpu())
                rec=dict(group_id=row["group_id"],question_id=q["question_id"],names=torch.stack(names),prompt=q["receiver_prompt"],
                         gold=int(q["gold"]["original"]=="B"),original=[],guided=[], wrong_guided=[])
                cap={}
                h=enc.register_forward_hook(lambda mod,args,out: cap.update(fused=out.fused_tokens))
                try:
                    for v in variants if split=="fresh" else variants[:2]:
                        sample=e.QASample("inference",q["question"],row["contexts"][v],"")
                        pack=m.build_packet_batch(e.cpmb_collate_fn([{"sample":sample}]))
                        item=pack.packets[0]
                        assert not item.metadata["prompt_was_truncated"]
                        actual=pack.stacked_packet_tensor
                        altered,wrong,hit=pool(enc,cap["fused"],m.loaded_sender_model.tokenizer,q["question"],row["contexts"][v],item.metadata)
                        rec.setdefault("retrieval_hits",[]).append(hit)
                        if split=="fresh": rec["wrong_guided"].append(wrong[0].to(actual).cpu())
                        assert altered.shape==actual.shape==(1,32,256) and torch.isfinite(altered).all()
                        rec["original"].append(actual[0].cpu())
                        rec["guided"].append(altered[0].to(actual).cpu())
                finally: h.remove()
                for k in kinds+ (("wrong_guided",) if split=="fresh" else ()): rec[k]=torch.stack(rec[k])
                if split!="fresh": del rec["wrong_guided"]
                result.append(rec)
            if i==1 or i%40==0 or i==len(rows): print("extract",split,i,len(rows),flush=True)
        torch.save(result,w/(split+"_features.pt"))
        features[split]=result
extract()
