import json,inspect,math,random,time
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_openbookqa_receiver_text,build_openbookqa_sender_text,build_openbookqa_text_comm_prompt_from_fields,build_cpmb_receiver_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs as score_teacher
from option_scoring_grad import compute_causal_lm_option_logprobs as score_student
r=Path(__file__).resolve().parent;source=r.parent/'arc_challenge_kd05_3epochs_v1';start=time.time()
# A diagnostic gradient-only pilot. No optimizer steps or saved trained weights.
rows=[]
for line in (r/'teacher_statistics/train.jsonl').read_text().splitlines():
 try:rows.append(json.loads(line))
 except json.JSONDecodeError:break
helpful=[x for x in rows if x['helpful']];assert helpful,'No helpful examples completed yet'
cfg=json.loads((source/'formal/checkpoints/experiment_setup.json').read_text())['config'];args={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};args['packet_cache_dir']=cfg['train_packet_cache_dir'];torch.manual_seed(42)
reg=ReceiverPacketReader._register_hooks
def bf16(self,z,*a,**kw):return reg(self,z.to(torch.bfloat16),*a,**kw)
ReceiverPacketReader._register_hooks=bf16
model=CPMBModel(**args);ds=CPMBTrainDataset(input_path=r/'data/train.jsonl',packet_cache_dir=r/'cache/train',teacher_cache_dir=r/'teacher_cache',require_sender_cache=True,require_teacher_cache=True);index={s.id:i for i,s in enumerate(ds.samples)};rng=random.Random(4213);found=None
for row in helpful[:8]:
 s=ds.samples[index[row['id']]];labels=row['labels'];g=labels.index(row['gold'])
 for _ in range(3):
  j=rng.randrange(len(ds));donor=ds.samples[j]
  if donor.id==s.id or build_openbookqa_sender_text(donor).strip()==build_openbookqa_sender_text(s).strip():continue
  prompt=build_openbookqa_text_comm_prompt_from_fields(receiver_text=build_openbookqa_receiver_text(s),sender_text=build_openbookqa_sender_text(donor));ss=score_teacher(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[prompt],max_input_length=1024,option_labels=labels)[0].float();p=F.softmax(ss/2,dim=-1).detach();drop=row['full_probs_t2'][g]-float(p[g])
  if drop>=.05:found=(row,j,p,drop);break
 if found:break
assert found,'No active pair found for technical pilot'
row,j,negative_probs,drop=found;labels=row['labels'];b=cpmb_collate_fn([ds[index[row['id']]]]);nb=cpmb_collate_fn([ds[j]]);model.train();out=model(batch=b,max_receiver_input_length=1024,teacher_topk_batch=b.teacher_topk_entries,kd_weight=.5,kd_temperature=2,ce_weight=1,budget_weight=0)
nz=model.build_packet_batch(nb).stacked_packet_tensor;z=torch.cat([out.packet_batch.repeat_interleave(len(labels),0),nz.repeat_interleave(len(labels),0)],0);hs,_,_=model.receiver_packet_reader._register_hooks(z)
try:
 prompt=build_cpmb_receiver_prompt(b.questions[0]);ss=score_student(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[prompt,prompt],max_input_length=1024,option_labels=labels)
finally:
 for h in hs:h.remove()
p=F.softmax(ss.float()/2,dim=-1);target=torch.tensor(row['full_probs_t2'],device=p.device)-negative_probs.to(p.device);pair=4*F.mse_loss(p[0]-p[1],target);sp=list(model.sender_packet_builder.trainable_parameters());rp=list(model.receiver_packet_reader.trainable_parameters());gg=torch.autograd.grad(pair,sp+rp,allow_unused=True,retain_graph=True)
def norm(gs):return math.sqrt(sum(float(x.detach().float().square().sum()) for x in gs if x is not None))
grad={'sender_encoder':norm(gg[:len(sp)]),'receiver_bus':norm(gg[len(sp):])};assert all(math.isfinite(x) and x>0 for x in grad.values()),grad
loss=2*(out.loss+.1*pair);loss.backward();assert all(torch.isfinite(p.grad).all() for p in sp+rp if p.grad is not None)
report={'status':'passed','optimizer_steps':0,'id':row['id'],'donor_id':ds.samples[j].id,'teacher_gold_probability_drop_t2':drop,'base_loss':float(out.loss.detach()),'pair_loss_T2scaled':float(pair.detach()),'total_loss':float(loss.detach()),'pair_gradient_norms':grad,'parameter_summary':model.get_trainable_parameter_summary().__dict__,'seconds':time.time()-start,'completed_teacher_rows_at_pilot_start':len(rows),'scope':'technical gradient-only pilot; no model selection or formal result'};(r/'gradient_pilot.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
