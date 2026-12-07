import inspect,json,statistics,gc
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.modules.packet_reader import ReceiverPacketReader
torch.set_grad_enabled(False)
orig=ReceiverPacketReader._register_hooks
ReceiverPacketReader._register_hooks=lambda self,z,*a,**k:orig(self,z.to(torch.bfloat16),*a,**k)
report={}
for task,folder in [("mmlu","mmlu_redux_aux_3epochs_v1"),("arc","arc_challenge_3epochs_v1")]:
 root=Path("results")/folder/"formal"
 c=json.loads((root/"checkpoints/experiment_setup.json").read_text())["config"]
 args={k:v for k,v in c.items() if k in inspect.signature(CPMBModel).parameters}
 args["packet_cache_dir"]=c["validation_packet_cache_dir"]
 m=CPMBModel(**args);m.load_trainable_checkpoint(str(root/"checkpoints/checkpoint_best.pt"));m.eval()
 ds=CPMBTrainDataset(input_path=c["validation_input_path"],packet_cache_dir=c["validation_packet_cache_dir"],require_sender_cache=True)
 zs=[]; details=[]
 for i in range(16):
  b=cpmb_collate_fn([ds[i]])
  po=m.build_packet_batch(b);z=po.stacked_packet_tensor;zs.append(z[0].float().mean(0).cpu())
  v=z[0].float()
  bf=z.to(torch.bfloat16)[0]
  item={"id":b.sample_ids[0],"slot_variance_ratio":float(v.std(0).norm()/v.mean(0).norm().clamp_min(1e-9)),"unique_bf16_slots":len(torch.unique(bf.float(),dim=0)),"packet_mean_norm":float(v.mean(0).norm())}
  o=m.receiver_packet_reader.forward_train_batch(tokenizer=m.loaded_receiver_model.tokenizer,device=m.loaded_receiver_model.device,questions=b.questions,answers=b.answers,packet_batch=z,max_input_length=c["max_receiver_input_length"])
  item["injection"]={str(k):{n:v for n,v in j.items() if n in ("gate_value","packet_attention_entropy","packet_attention_max_weight","injection_norm","hidden_norm")} for k,j in o.injection_state.items()}
  details.append(item)
 zmat=F.normalize(torch.stack(zs),dim=-1);cs=zmat@zmat.T
 report[task]={"n":16,"cross_sample_packet_cos":float((cs.sum()-cs.diag().sum())/(16*15)),"packet_relative_across_sample_std":float(torch.stack(zs).std(0).norm()/torch.stack(zs).mean(0).norm().clamp_min(1e-9)),"unique_bf16_slots":[d["unique_bf16_slots"] for d in details],"examples":details[:3]}
 print(task,json.dumps(report[task]),flush=True)
 del m,ds;gc.collect();torch.cuda.empty_cache()
Path("results/mcqa_failure_audit_20261118_v1/slot_injection.json").write_text(json.dumps(report,indent=2))
