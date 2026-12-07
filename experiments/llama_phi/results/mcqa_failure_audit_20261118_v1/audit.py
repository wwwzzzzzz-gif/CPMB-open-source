import inspect,json,random,sys,time,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt,build_openbookqa_text_comm_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from cpmb.eval.model_wrappers import generate_text
from cpmb.modules.packet_reader import ReceiverPacketReader

torch.set_grad_enabled(False)
register=ReceiverPacketReader._register_hooks
def hook(self,packet_batch,*args,**kwargs):
 return register(self,packet_batch.to(torch.bfloat16),*args,**kwargs)
ReceiverPacketReader._register_hooks=hook
out=Path(__file__).resolve().parent
report={}
for task,folder in [("mmlu","mmlu_redux_aux_3epochs_v1"),("arc","arc_challenge_3epochs_v1")]:
 start=time.time()
 root=Path("results")/folder/"formal"
 config=json.loads((root/"checkpoints/experiment_setup.json").read_text())["config"]
 fields=inspect.signature(CPMBModel).parameters
 kwargs={k:v for k,v in config.items() if k in fields}
 kwargs["packet_cache_dir"]=config["validation_packet_cache_dir"]
 model=CPMBModel(**kwargs)
 model.load_trainable_checkpoint(str(root/"checkpoints/checkpoint_best.pt"))
 model.eval()
 ds=CPMBTrainDataset(input_path=config["validation_input_path"],packet_cache_dir=config["validation_packet_cache_dir"],require_sender_cache=True)
 indices=random.Random(20261118).sample(range(len(ds)),128)
 batches=[cpmb_collate_fn([ds[i]]) for i in indices]
 packets=[]
 diagnostics=[]
 for batch in batches:
  po=model.build_packet_batch(batch)
  z=po.stacked_packet_tensor.detach()
  packets.append(z)
  zn=F.normalize(z[0].float(),dim=-1)
  cos=zn@zn.T
  diagnostics.append({"id":batch.sample_ids[0],"slot_cos":float((cos.sum()-cos.diag().sum())/(64*63)),"slot_relative_std":float(z[0].float().std(0).norm()/z[0].float().mean(0).norm().clamp_min(1e-9)),"selected":po.packets[0].metadata})
 def predict(batch,packet,mode):
  sample=batch.samples[0]
  if task=="arc":
   if mode in ("no_bus","full_text"):
    prompt=build_cpmb_receiver_prompt(batch.questions[0]) if mode=="no_bus" else build_openbookqa_text_comm_prompt(sample)
    text=generate_text(model.loaded_receiver_model,prompt,config["max_receiver_input_length"],8)
   else:
    reader=model.receiver_packet_reader
    result,_=reader.generate_batch(tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,questions=batch.questions,packet_batch=packet,max_input_length=config["max_receiver_input_length"],max_new_tokens=8)
    text=result[0]
   import re
   match=re.search(r"\b([A-E])\b",text.strip()) or re.search(r"\b([a-e])\b",text.strip())
   pred=match.group(1).upper() if match else ""
   if pred not in {c["label"] for c in sample.choices}: pred=""
   return pred,{"output":text}
  labels=[c["label"] for c in sample.choices]
  prompt=build_cpmb_receiver_prompt(batch.questions[0]) if mode!="full_text" else build_openbookqa_text_comm_prompt(sample)
  handles=[]
  if mode not in ("no_bus","full_text"):
   handles,_,_=model.receiver_packet_reader._register_hooks(packet.repeat_interleave(len(labels),0))
  try:
   loaded=model.loaded_receiver_model
   scores=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,prompts=[prompt],max_input_length=config["max_receiver_input_length"],option_labels=labels)[0].cpu().tolist()
  finally:
   for h in handles: h.remove()
  return labels[max(range(len(scores)),key=scores.__getitem__)],{"scores":dict(zip(labels,scores))}
 records=[]
 with (out/f"{task}.predictions.jsonl").open("x") as f:
  for i,(batch,z) in enumerate(zip(batches,packets)):
   gold=batch.answers[0].strip().upper()
   row={"id":batch.sample_ids[0],"gold":gold}
   for mode,packet in [("no_bus",None),("correct",z),("zero",torch.zeros_like(z)),("wrong",packets[(i+1)%len(packets)]),("full_text",None)]:
    pred,detail=predict(batch,packet,mode)
    row[mode]={"pred":pred,"correct":pred==gold,**detail}
   records.append(row)
   f.write(json.dumps(row)+"\n");f.flush()
   if (i+1)%16==0: print(task,i+1,round(time.time()-start),flush=True)
 stats={"n":len(records),"split":"validation","selection_seed":20261118,"accuracy":{mode:sum(r[mode]["correct"] for r in records)/len(records) for mode in ("no_bus","correct","zero","wrong","full_text")},"correct_wrong_same_pred":sum(r["correct"]["pred"]==r["wrong"]["pred"] for r in records),"correct_zero_same_pred":sum(r["correct"]["pred"]==r["zero"]["pred"] for r in records),"mean_slot_cos":statistics.mean(r["slot_cos"] for r in diagnostics),"mean_slot_relative_std":statistics.mean(r["slot_relative_std"] for r in diagnostics),"seconds":time.time()-start}
 report[task]=stats
 print(json.dumps(stats),flush=True)
 (out/f"{task}.packet_diagnostics.json").write_text(json.dumps(diagnostics,default=str,indent=2))
 (out/"summary.json").write_text(json.dumps(report,indent=2))
 del batches,packets,model,ds
 import gc;gc.collect();torch.cuda.empty_cache()
(out/"status").write_text("completed\n")
