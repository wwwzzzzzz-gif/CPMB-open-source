import json,sys,math,hashlib
from pathlib import Path
from dataclasses import replace
from functools import wraps
import torch
from cpmb.models.cpmb_model import CPMBModel
root=Path(__file__).resolve().parent;mapping=json.loads((root.parent/'training_auxiliary_map.json').read_text());weight=float(json.loads((root/'variant.json').read_text())['aux_weight']);stage=Path(sys.argv[sys.argv.index('--output_dir')+1]).parent.name;audit={'stage':stage,'aux_weight':weight,'training_forwards':0,'auxiliary_questions':0,'gradient_check':None,'sender_packet_reused':True,'auxiliary_targets':'all nonfinal official decomposition answers, earlier reference expansion training-only','training_map_sha256':hashlib.sha256((root.parent/'training_auxiliary_map.json').read_bytes()).hexdigest()};original=CPMBModel.forward;log=root/stage/'step_supervision.jsonl';log.parent.mkdir(parents=True,exist_ok=True)
@wraps(original)
def forward(self,*a,**kw):
 out=original(self,*a,**kw)
 if not self.training:return out
 batch=kw['batch'];assert len(batch.sample_ids)==1;sid=batch.sample_ids[0];assert sid in mapping;item=mapping[sid];assert item['final_question']==batch.questions[0];loss=out.loss.new_zeros(());count=0
 if weight>0:
  losses=[]
  for step in item['auxiliary_steps']:
   aux=self.receiver_packet_reader.forward_train_batch(tokenizer=self.loaded_receiver_model.tokenizer,device=self.loaded_receiver_model.device,questions=[step['question']],answers=[step['answer']],packet_batch=out.packet_batch,max_input_length=kw['max_receiver_input_length'],match_gate_scale=0.,match_gate_detach_for_ce=True);assert aux.loss.requires_grad and torch.isfinite(aux.loss);losses.append(aux.loss)
  loss=torch.stack(losses).mean();count=len(losses)
  if audit['gradient_check'] is None:
   sp=list(self.sender_packet_builder.trainable_parameters());rp=list(self.receiver_packet_reader.trainable_parameters());gg=torch.autograd.grad(loss,sp+rp,allow_unused=True,retain_graph=True);norm=lambda gs:math.sqrt(sum(float(g.detach().float().square().sum()) for g in gs if g is not None));check={'encoder':norm(gg[:len(sp)]),'reader':norm(gg[len(sp):])};assert all(math.isfinite(v) and v>0 for v in check.values()),check;audit['gradient_check']=check;print('AUXILIARY_GRADIENT_CHECK',check,flush=True)
 total=out.loss+weight*loss;assert torch.isfinite(total);audit['training_forwards']+=1;audit['auxiliary_questions']+=count;metrics=dict(out.metrics);metrics.update(loss_total=float(total.detach()),loss_base=float(out.loss.detach()),loss_intermediate=float(loss.detach()),intermediate_weight=weight,intermediate_question_count=count)
 with log.open('a') as f:f.write(json.dumps({'id':sid,'batch':audit['training_forwards'],'base_loss':float(out.loss.detach()),'intermediate_loss':float(loss.detach()),'aux_count':count,'total_loss':float(total.detach())})+'\n')
 return replace(out,loss=total,metrics=metrics)
CPMBModel.forward=forward
save=CPMBModel.save_trainable_checkpoint
@wraps(save)
def save_checkpoint(self,*a,**kw):
 extra=dict(kw.get('extra_state') or {});extra['intermediate_supervision']={'weight':weight,'map_sha256':audit['training_map_sha256'],'same_packet':True,'nonfinal_only':True,'training_only':True};kw['extra_state']=extra;return save(self,*a,**kw)
CPMBModel.save_trainable_checkpoint=save_checkpoint
def save_audit():(root/(stage+'.intermediate_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
