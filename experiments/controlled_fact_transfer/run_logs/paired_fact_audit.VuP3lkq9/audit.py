import sys,json,re,inspect
from pathlib import Path
from collections import Counter
import numpy as np
import torch
job=Path("/root/autodl-tmp/CPMB/run_logs/paired_fact_mcq.z9AtEWfw")
sys.path.insert(0,str(job))
import eval_paired_mcq as e
from cpmb.data.input_builders import build_cpmb_sender_prompt,build_cpmb_receiver_prompt
root=Path("/root/autodl-tmp/CPMB")
d=root/"artifacts/data/paired_fact_substitution/ruler_cpmb_paired_mcq_500.jsonl"
rows=[json.loads(l) for l in d.read_text(encoding="utf-8-sig").splitlines()]
cp= root/"artifacts/checkpoints/paired_fact_qasper_recovered"
formal=[json.loads(l) for l in (job/"formal/paired_predictions.jsonl").read_text().splitlines()]
def margin(x,side):
 s=x["scores_"+side]
 return s["A"]-s["B"]
for cond in e.CONDITIONS:
 group=[x for x in formal if x["condition"]==cond]
 signed=np.array([(margin(x,"a")-margin(x,"b"))*(1 if x["gold_option_a"]=="A" else -1) for x in group])
 print(cond,"signed margin change mean",signed.mean(),"positive/negative/zero",[sum(signed>0),sum(signed<0),sum(signed==0)],"abs change median",np.median(abs(signed)),"abs A margin median",np.median([abs(margin(x,"a")) for x in group]),flush=True)
baselines={x["pair_id"]:margin(x,"a") for x in formal if x["condition"]=="No-Comm"}
changes=np.array([abs(margin(x,s)-baselines[x["pair_id"]]) for x in formal if x["condition"]=="CPMB" for s in "ab"])
print("CPMB vs no packet absolute margin shift quantiles",np.quantile(changes,[0,.5,1]).tolist(),flush=True)
cfg=json.loads((cp/"experiment_setup.json").read_text())["config"]
skip={"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}
params={k:v for k,v in cfg.items() if k in inspect.signature(e.CPMBModel).parameters and k not in skip}
torch.backends.cuda.matmul.allow_tf32=False
m=e.CPMBModel("/root/autodl-tmp/models/Llama-3.1-8B-Instruct","/root/autodl-tmp/models/Mistral-7B-Instruct-v0.3","cuda",**params)
m.load_trainable_checkpoint(str(cp/"llama_mistral_cpmb_interface.original.pt"))
m.eval()
m.loaded_sender_model.model.eval()
m.loaded_receiver_model.model.eval()
tok=m.loaded_sender_model.tokenizer
rt=m.loaded_receiver_model.tokenizer
ct=Counter()
saved=[]
native=[]
out=Path(sys.argv[1])
with torch.inference_mode():
 for j,row in enumerate(rows):
  q=row["question"]
  target=re.search(r"\bR-\d+\b",q).group()
  packet_facts=[]
  native_margins=[]
  for s in "ab":
   ctx=row["context_"+s]
   name=row["answer_"+s]
   sample=e.QASample("inference",q,ctx,"")
   pack=m.build_packet_batch(e.cpmb_collate_fn([{"sample":sample}]))
   meta=pack.packets[0].metadata
   assert not meta["prompt_was_truncated"]
   prompt=build_cpmb_sender_prompt(q,ctx)
   offsets=tok(prompt,return_offsets_mapping=True,add_special_tokens=False).offset_mapping
   start=len(offsets)-meta["context_token_length"]
   prefix=len(prompt)-len(ctx.strip())
   line=next(x for x in ctx.strip().splitlines() if target in x)
   line_start=prefix+ctx.strip().index(line)
   name_start=line_start+line.index(name)
   def span(a,b):
    return {i-start for i,(l,r) in enumerate(offsets) if l<b and r>a}
   fact=span(line_start,line_start+len(line))
   name_ids=span(name_start,name_start+len(name))
   selected=set(meta["selected_token_positions"])
   assert name_ids and min(name_ids)>=0
   fact_info=dict(any_name=bool(name_ids & selected),all_name=name_ids<=selected,any_fact=bool(fact & selected),all_fact=fact<=selected,ctx_tokens=meta["context_token_length"],n_selected=len(selected),candidate_untruncated=not meta["selection_metadata"]["candidate_pool_was_truncated"],after_fact=sum(p>max(fact) for p in selected))
   ct.update(k for k,v in fact_info.items() if isinstance(v,bool) and v)
   packet_facts.append(fact_info)
   if j<40:
    native_prompt=build_cpmb_receiver_prompt(row["receiver_prompt"])
    ids=rt(native_prompt,add_special_tokens=True).input_ids
    candidates={}
    for label in e.LABELS:
     complete=rt(native_prompt+" "+label,add_special_tokens=True).input_ids
     assert complete[:len(ids)]==ids and len(complete)==len(ids)+1
     candidates[label]=complete[-1]
    tensor=torch.tensor([ids],device="cuda")
    scores,_=e.forward_scores(m,tensor,candidates,pack.stacked_packet_tensor)
    native_margins.append(scores["A"]-scores["B"])
  saved.append(dict(pair_id=row["pair_id"],a=packet_facts[0],b=packet_facts[1]))
  if native_margins:
   a,b=native_margins
   sign=1 if row["gold_option_a"]=="A" else -1
   native.append(dict(pair_id=row["pair_id"],a_margin=a,b_margin=b,signed_change=(a-b)*sign,correct=(a>=0)==(sign==1) and (b>=0)==(sign==-1),reverse=(a>=0)==(sign==-1) and (b>=0)==(sign==1)))
  if (j+1)%100==0: print("coverage progress",j+1,flush=True)
print("coverage counts out of 1000",ct,flush=True)
docs=[p[s] for p in saved for s in "ab"]
print("ctx tokens range",min(p["ctx_tokens"] for p in docs),max(p["ctx_tokens"] for p in docs),"selected count range",min(p["n_selected"] for p in docs),max(p["n_selected"] for p in docs),flush=True)
print("both names fully retained",sum(p["a"]["all_name"] and p["b"]["all_name"] for p in saved),flush=True)
print("native formatted MCQ subset",len(native),sum(p["correct"] for p in native),sum(p["reverse"] for p in native),flush=True)
(out/"audit.json").write_text(json.dumps(dict(counts=ct,coverage=saved,native_subset=native),indent=2))

