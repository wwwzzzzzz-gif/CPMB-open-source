import json,inspect,time,hashlib,math
from pathlib import Path
from dataclasses import replace
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.eval.model_wrappers import generate_text
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from arc_labels import parse_prediction
torch.set_grad_enabled(False);torch.manual_seed(42)
root=Path(__file__).resolve().parent
def save(name,x):(root/name).write_text(json.dumps(x,indent=2)+"\n")
def status(x):(root/"status").write_text(x+"\n")
sources=[(root/"lr3e5",0.25),(root/"lr3e5",0.5),(root/"lr3e5",1.0),(root/"lr5e5",0.25),(root/"lr5e5",0.5),(root/"lr5e5",1.0),(Path("/root/autodl-tmp/CPMB_phi/results/arc_challenge_kd05_3epochs_v1"),0.5)]
cfg=json.loads((sources[0][0]/"formal/checkpoints/experiment_setup.json").read_text())["config"]
reg=ReceiverPacketReader._register_hooks
ReceiverPacketReader._register_hooks=lambda self,z,*a,**kw:reg(self,z.to(torch.bfloat16),*a,**kw)
original=LowRankPacketAdapter.forward
scale=1.0
def scaled(self,hidden_states,packet_latents):
 out=original(self,hidden_states,packet_latents)
 if scale==1:return out
 updated=hidden_states if scale==0 else (hidden_states.float()+scale*(out.updated_hidden_states.float()-hidden_states.float())).to(hidden_states.dtype)
 norm=(updated-hidden_states).float().square().mean().sqrt()
 return replace(out,updated_hidden_states=updated,gate_values=None if out.gate_values is None else out.gate_values*scale,gate_summary=out.gate_summary*scale,injection_norm=norm,injection_hidden_ratio=norm/out.hidden_norm.clamp_min(1e-12))
LowRankPacketAdapter.forward=scaled
kwargs={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters}
kwargs["packet_cache_dir"]=cfg["validation_packet_cache_dir"]
model=CPMBModel(**kwargs);model.eval()
dataset=CPMBTrainDataset(input_path=cfg["validation_input_path"],packet_cache_dir=cfg["validation_packet_cache_dir"],require_sender_cache=True)
assert len(dataset)==299
batches=[cpmb_collate_fn([dataset[i]]) for i in range(len(dataset))]
results=[];baseline=None
def evaluate(split,batches,packets,key):
 rows=[]
 with (root/(key+".jsonl")).open("x") as f:
  for i,(batch,packet) in enumerate(zip(batches,packets)):
   outputs,_,_=model.generate(batch,max_receiver_input_length=1024,max_new_tokens=8,packet_output=packet)
   sample=batch.samples[0];pred=parse_prediction(outputs[0],{c["label"] for c in sample.choices})
   row={"id":sample.id,"gold":sample.answer,"pred":pred,"raw_output":outputs[0],"correct":pred==sample.answer}
   rows.append(row);f.write(json.dumps(row)+"\n");f.flush()
   if (i+1)%100==0:print(split,key,i+1,flush=True)
 return rows
last=None
for source,newscale in sources:
 checkpoint=source/"formal/checkpoints/checkpoint_best.pt"
 if source!=last:
  state=model.load_trainable_checkpoint(str(checkpoint));model.eval()
  packets=[model.build_packet_batch(b) for b in batches]
  last=source
  if baseline is None:
   scale=0.;status("validation_baseline")
   baseline=evaluate("validation",batches,packets,"validation_baseline")
   # Verify that disabling injection equals the same receiver without a bus.
   for b,row in zip(batches[:3],baseline[:3]):
    raw=generate_text(model.loaded_receiver_model,build_cpmb_receiver_prompt(b.questions[0]),1024,8)
    assert raw==row["raw_output"]
   results.append({"source":"no_comm","scale":0.,"correct":sum(x["correct"] for x in baseline),"count":299,"accuracy":sum(x["correct"] for x in baseline)/299})
 scale=newscale;key="validation_"+source.name+"_scale"+str(scale)
 status(key);rows=evaluate("validation",batches,packets,key)
 results.append({"source":str(source),"checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"scale":scale,"correct":sum(x["correct"] for x in rows),"count":299,"accuracy":sum(x["correct"] for x in rows)/299,"fixed_vs_no_comm":sum(x["correct"] and not b["correct"] for x,b in zip(rows,baseline)),"harmed_vs_no_comm":sum(not x["correct"] and b["correct"] for x,b in zip(rows,baseline))})
 save("validation_results.json",results)
# Predeclared highest validation accuracy, smaller injection scale, then listed order.
best=max(enumerate(results),key=lambda ix:(ix[1]["correct"],-ix[1]["scale"],-ix[0]))[1]
save("selection.json",{"selected":best,"rule":"highest validation accuracy, ties smaller injection then first listed","results":results,"selection_completed_unix":time.time()})
status("testing_selected")
if best["source"]!="no_comm":model.load_trainable_checkpoint(best["checkpoint"]);model.eval()
scale=best["scale"]
test=CPMBTrainDataset(input_path=cfg["train_input_path"].replace("train.jsonl","test.jsonl"),packet_cache_dir=cfg["validation_packet_cache_dir"].replace("validation","test"),require_sender_cache=True)
assert len(test)==1172
test_batches=[cpmb_collate_fn([test[i]]) for i in range(len(test))]
test_packets=[model.build_packet_batch(b) for b in test_batches]
rows=evaluate("test",test_batches,test_packets,"test_selected")
nc=[json.loads(l) for l in Path("/root/autodl-tmp/CPMB_phi/results/arc_challenge_3epochs_v1/formal/no_comm.jsonl").read_text().splitlines()]
assert [(x["id"],x["gold"]) for x in rows]==[(x["id"],x["gold"]) for x in nc]
fixed=sum(x["correct"] and b["pred"]!=b["gold"] for x,b in zip(rows,nc))
harmed=sum(not x["correct"] and b["pred"]==b["gold"] for x,b in zip(rows,nc))
correct=sum(x["correct"] for x in rows)
p=min(1.0,2*sum(math.comb(fixed+harmed,k) for k in range(min(fixed,harmed)+1))/(2**(fixed+harmed))) if fixed+harmed else 1.
save("summary.json",{"selected":best,"test_count":1172,"test_correct":correct,"test_accuracy":correct/1172,"no_comm_correct":sum(x["pred"]==x["gold"] for x in nc),"fixed_vs_no_comm":fixed,"harmed_vs_no_comm":harmed,"paired_mcnemar_p":p,"interpretation_scope":"exploratory, single seed; existing test results were known before this search"})
status("completed");print((root/"summary.json").read_text(),flush=True)
