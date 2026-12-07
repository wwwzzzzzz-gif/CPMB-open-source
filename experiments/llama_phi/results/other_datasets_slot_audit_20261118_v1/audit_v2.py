import argparse,inspect,json,random,statistics,hashlib,math
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.modules.packet_reader import ReceiverPacketReader
torch.set_grad_enabled(False)
p=argparse.ArgumentParser()
p.add_argument("--task",required=True,choices=["openbookqa","qasper"])
args=p.parse_args()
root=Path.cwd()
folder={"openbookqa":"openbookqa_3epochs_v1","qasper":"formal_main_v2"}[args.task]
r=root/"results"/folder
cfg=json.loads((r/"checkpoints/experiment_setup.json").read_bytes())["config"]
constructor={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters}
constructor["packet_cache_dir"]=cfg["validation_packet_cache_dir"]
checkpoint=r/"checkpoints/checkpoint_best.pt"
original=ReceiverPacketReader._register_hooks
def wrapped(self,z,*a,**k):
 return original(self,z.to(torch.bfloat16),*a,**k)
ReceiverPacketReader._register_hooks=wrapped
model=CPMBModel(**constructor)
model.load_trainable_checkpoint(str(checkpoint));model.eval()
ds=CPMBTrainDataset(input_path=cfg["validation_input_path"],packet_cache_dir=cfg["validation_packet_cache_dir"],require_sender_cache=True)
indices=random.Random(20261118).sample(range(min(len(ds),cfg["max_validation_samples"])),32)
details=[];means=[]
for k,i in enumerate(indices):
 b=cpmb_collate_fn([ds[i]])
 po=model.build_packet_batch(b)
 z=po.stacked_packet_tensor
 f=z[0].double()
 m=len(f)
 c=F.normalize(f,dim=-1)@F.normalize(f,dim=-1).T
 mask=~torch.eye(m,dtype=torch.bool,device=c.device)
 bf=z[0].to(torch.bfloat16).float()
 mean=f.mean(0)
 means.append(mean.cpu())
 attn_stats={}
 hooks=[]
 if args.task=="qasper":
  for layer_key,adapter in model.receiver_packet_reader.adapters.items():
   def observe(module,inputs,output,key=layer_key):
    hidden,packet=inputs
    dtype=module.q_down_proj.weight.dtype
    device=module.q_down_proj.weight.device
    h=hidden.to(device=device,dtype=dtype)
    z=packet.to(device=device,dtype=dtype)
    q=module.q_up_proj(module.q_down_proj(h)).to(dtype=hidden.dtype)
    keys=module.kz_up_proj(module.kz_down_proj(z)).to(dtype=hidden.dtype)
    prob=torch.softmax(module._split_heads(q)@module._split_heads(keys).transpose(-1,-2)/math.sqrt(module.head_dim),dim=-1)
    entropy=-(prob.float()*prob.float().clamp_min(1e-12).log()).sum(-1).mean()
    attn_stats[str(key)]={"packet_attention_entropy":float(entropy),"packet_attention_max_weight":float(prob.float().amax(-1).mean())}
   hooks.append(adapter.register_forward_hook(observe))
 o=model.receiver_packet_reader.forward_train_batch(tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,questions=b.questions,answers=b.answers,packet_batch=z,max_input_length=cfg["max_receiver_input_length"])
 injection={str(l):{n:v for n,v in j.items() if n in ("gate_value","packet_attention_entropy","packet_attention_max_weight","injection_norm","hidden_norm")} for l,j in o.injection_state.items()}
 detail={"id":b.sample_ids[0],"slots":m,"cos_mean":float(c[mask].mean()),"cos_min":float(c[mask].min()),"slot_relative_std":float(f.std(0).norm()/mean.norm().clamp_min(1e-12)),"unique_bf16_slots":len(torch.unique(bf,dim=0)),"injection":injection}
 for handle in hooks: handle.remove()
 for key,values in attn_stats.items():
  detail["injection"][key].update(values)
 details.append(detail)
 if (k+1)%8==0: print(args.task,k+1,flush=True)
c=F.normalize(torch.stack(means),dim=-1)@F.normalize(torch.stack(means),dim=-1).T
mask=~torch.eye(len(means),dtype=torch.bool)
report={"task":args.task,"model_pair":"Llama-3.1-8B-Instruct -> Phi-3.5-mini-instruct","checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"selection":"32 validation rows without replacement, seed 20261118","n":len(details),"packet_shape":list(z.shape),"mean_slot_cos":statistics.mean(d["cos_mean"] for d in details),"minimum_slot_cos":min(d["cos_min"] for d in details),"mean_relative_slot_std":statistics.mean(d["slot_relative_std"] for d in details),"mean_cross_sample_cos":float(c[mask].mean()),"mean_attention_entropy":statistics.mean(v["packet_attention_entropy"] for d in details for v in d["injection"].values() if "packet_attention_entropy" in v),"mean_max_attention_weight":statistics.mean(v["packet_attention_max_weight"] for d in details for v in d["injection"].values() if "packet_attention_max_weight" in v),"uniform_entropy":math.log(m),"uniform_attention_weight":1/m,"details":details}
dest=Path(__file__).resolve().parent/f"{args.task}.json"
dest.open("x").write(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k!="details"}),flush=True)
