import json,os,sys,time,traceback,re,hashlib
from pathlib import Path
from datetime import datetime
import torch
from transformers import AutoModelForCausalLM
from cpmb.eval.model_wrappers import load_tokenizer,LoadedCausalLM,generate_text
from cpmb.eval.eval_baseline import build_prompt_and_metadata,set_global_seed
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.input_builders import build_gold_answer_text
from cpmb.eval.metrics import score_prediction,compute_token_f1

root=Path(__file__).resolve().parent
data=Path("/root/autodl-tmp/CPMB_phi/qasper/truncated/qasper_test_trunc16384.jsonl")
model_path="/root/autodl-tmp/models/Phi-3.5-mini-instruct"
def status(value):
 (root/"status").write_text(value+"\n")
def atomic(name,obj):
 p=root/(name+".tmp")
 p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
 p.replace(root/name)
def first_line(text):
 for l in text.splitlines():
  l=re.sub(r"^answer\s*:\s*","",l.strip(),flags=re.I).strip()
  if l:return l
 return ""
def run():
 set_global_seed(42)
 status("loading_model")
 tok=load_tokenizer(model_path)
 model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float16,trust_remote_code=True,local_files_only=True,attn_implementation="eager")
 model.to("cuda");model.eval()
 import importlib
 phi_module=importlib.import_module(type(model).__module__)
 for layer in model.model.layers:
  if type(layer.self_attn).__name__!="Phi3Attention":
   raise RuntimeError("Unexpected Phi attention class")
  layer.self_attn.__class__=phi_module.Phi3SdpaAttention
 attention_classes=sorted({type(layer.self_attn).__name__ for layer in model.model.layers})
 assert attention_classes==["Phi3SdpaAttention"],attention_classes
 loaded=LoadedCausalLM(tokenizer=tok,model=model,device="cuda")
 samples=load_jsonl_dataset(data)
 assert len(samples)==1451 and len({s.id for s in samples})==1451
 config=dict(model=model_path,attention_backend="sdpa",dtype="float16",seed=42,baseline_kind="text_comm",input=str(data),input_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),max_input_length=32768,max_new_tokens=64,greedy=True,eos_token_id=tok.eos_token_id,attention_classes=attention_classes)
 old=root/"config.json"
 if old.exists(): assert json.loads(old.read_bytes())==config
 else: atomic("config.json",config)
 status("preparing_prompts")
 prepared=[]
 for s in samples:
  prompt,metadata=build_prompt_and_metadata("text_comm",s.question,s.context,tok,32768)
  prepared.append((prompt,metadata))
 longest=max(range(len(samples)),key=lambda i:prepared[i][1]["prompt_token_length"])
 smoke_indices=list(dict.fromkeys([0,1,234,longest]))
 status("smoke")
 previous=Path("/root/autodl-tmp/CPMB_phi/results/formal_main_v2/text_comm.jsonl")
 oldrows={}
 if previous.is_file():
  with previous.open("rb") as h:
   for l in h:
    if l.endswith(b"\n"):
     v=json.loads(l);oldrows[v["id"]]=v
 smoke=[]
 start=time.time()
 for i in smoke_indices:
  prompt,meta=prepared[i]
  pred=generate_text(loaded,prompt,32768,64)
  row=dict(index=i,id=samples[i].id,tokens=meta["prompt_token_length"],prediction=pred)
  if samples[i].id in oldrows: row["matches_previous_eager_prediction"]=pred==oldrows[samples[i].id]["prediction"]
  smoke.append(row)
  print("smoke",i,row["tokens"],"seconds",round(time.time()-start),flush=True)
 atomic("smoke.json",smoke)
 status("evaluating")
 path=root/"text_comm.jsonl"
 existing=[]
 if path.exists():
  for l in path.read_bytes().splitlines():
   existing.append(json.loads(l))
  assert [v["id"] for v in existing]==[s.id for s in samples[:len(existing)]]
  assert all(v["gold_answer"]==build_gold_answer_text(s) for v,s in zip(existing,samples))
 with path.open("a",encoding="utf-8") as f:
  for i in range(len(existing),len(samples)):
   s=samples[i];prompt,meta=prepared[i]
   pred=generate_text(loaded,prompt,32768,64)
   gold=build_gold_answer_text(s)
   metric=score_prediction(pred,gold)
   row=dict(id=s.id,question=s.question,prediction=pred,gold_answer=gold,exact_match=metric.exact_match,f1=metric.f1,**meta,prompt_preview=prompt[:400],firstline_f1=compute_token_f1(first_line(pred),gold))
   f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
   existing.append(row)
   if (i+1)%10==0 or i+1==len(samples):
    progress=dict(completed=i+1,total=len(samples),f1=sum(r["f1"] for r in existing)/len(existing),firstline_f1=sum(r["firstline_f1"] for r in existing)/len(existing),updated=datetime.now().astimezone().isoformat(),run_seconds=time.time()-start)
    atomic("progress.json",progress)
    print(json.dumps(progress),flush=True)
 assert len(existing)==1451
 summary=dict(count=1451,f1=sum(r["f1"] for r in existing)/1451,exact_match=sum(r["exact_match"] for r in existing)/1451,firstline_f1=sum(r["firstline_f1"] for r in existing)/1451,config=config)
 atomic("text_comm.summary.json",summary)
 status("completed")
 print(json.dumps(summary),flush=True)
try:
 run()
except Exception as error:
 status("failed:"+type(error).__name__)
 traceback.print_exc()
 raise
