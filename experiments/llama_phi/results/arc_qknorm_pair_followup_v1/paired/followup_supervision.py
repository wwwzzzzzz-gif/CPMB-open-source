import json,sys,math,inspect
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
from functools import wraps
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from option_scoring_grad import compute_causal_lm_option_logprobs
arm=Path(__file__).resolve().parent;root=arm.parent;pairroot=Path('/root/autodl-tmp/CPMB_phi/results/arc_teacher_gain_pair_v1');pairs=json.loads((pairroot/'teacher_statistics/pairs.json').read_text());settings=json.loads((arm/'supervision.json').read_text());stage=Path(sys.argv[sys.argv.index('--output_dir')+1]).parent.name
negative_ds=CPMBTrainDataset(input_path=arm/'data/train.jsonl',packet_cache_dir=arm/'cache/train',require_sender_cache=True);index={s.id:i for i,s in enumerate(negative_ds.samples)}
audit={'stage':stage,'pair_weight':settings['pair_weight'],'training_forwards':0,'active_pair_batches':0,'gradient_check':None,'warm_start':str((arm/'initial_checkpoint.pt').resolve()),'fresh_optimizer':True,'loss_changes':'pair only; base CE and tokenKD unchanged','pairs_path':str(pairroot/'teacher_statistics/pairs.json')}
init=CPMBModel.__init__
@wraps(init)
def warm_init(self,*a,**kw):
 init(self,*a,**kw);self.load_trainable_checkpoint(str(arm/'initial_checkpoint.pt'));print('WARM_START_SAME_CHECKPOINT_FRESH_OPTIMIZER',audit['warm_start'],flush=True)
CPMBModel.__init__=warm_init
original=CPMBModel.forward
log=arm/stage/'paired_supervision_log.jsonl';log.parent.mkdir(exist_ok=True,parents=True)
def forward(self,*args,**kwargs):
 out=original(self,*args,**kwargs)
 if not self.training:return out
 batch=kwargs['batch'];assert len(batch.sample_ids)==1;sid=batch.sample_ids[0];info=pairs.get(sid);loss=out.loss.new_zeros(());active=False;donor=None
 if settings['pair_weight']>0 and info and info['active']:
  labels=info['labels'];assert labels==[c['label'] for c in batch.samples[0].choices];donor=info['selected']['donor_id'];assert donor in index and donor!=sid
  nb=cpmb_collate_fn([negative_ds[index[donor]]]);negative=self.build_packet_batch(nb).stacked_packet_tensor;z=torch.cat([out.packet_batch.repeat_interleave(len(labels),0),negative.repeat_interleave(len(labels),0)],0);hs,_,_=self.receiver_packet_reader._register_hooks(z)
  try:
   loaded=self.loaded_receiver_model;prompt=build_cpmb_receiver_prompt(batch.questions[0]);ss=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,prompts=[prompt,prompt],max_input_length=kwargs['max_receiver_input_length'],option_labels=labels)
  finally:
   for h in hs:h.remove()
  probs=F.softmax(ss.float()/2,dim=-1);target=torch.tensor(info['teacher_delta_probs_t2'],device=ss.device);loss=4*F.mse_loss(probs[0]-probs[1],target);assert loss.requires_grad and torch.isfinite(loss);active=True
  if audit['gradient_check'] is None:
   sp=list(self.sender_packet_builder.trainable_parameters());rp=list(self.receiver_packet_reader.trainable_parameters());gg=torch.autograd.grad(loss,sp+rp,allow_unused=True,retain_graph=True)
   norm=lambda gs:math.sqrt(sum(float(x.detach().float().square().sum()) for x in gs if x is not None));audit['gradient_check']={'sender_encoder':norm(gg[:len(sp)]),'receiver_bus':norm(gg[len(sp):])};assert all(math.isfinite(x) and x>0 for x in audit['gradient_check'].values()),audit['gradient_check'];print('PAIR_GRADIENT_CHECK',audit['gradient_check'],flush=True)
  audit['active_pair_batches']+=1
 total=out.loss+settings['pair_weight']*loss;assert torch.isfinite(total);audit['training_forwards']+=1;metrics=dict(out.metrics);metrics.update(loss_total=float(total.detach()),loss_pair=float(loss.detach()),pair_active=int(active),pair_weight=settings['pair_weight'])
 with log.open('a') as f:f.write(json.dumps({'id':sid,'donor_id':donor,'pair_active':active,'loss_pair':float(loss.detach()),'loss_base':float(out.loss.detach()),'loss_total':float(total.detach())})+'\n')
 return replace(out,loss=total,metrics=metrics)
CPMBModel.forward=forward
def save_audit():(arm/(stage+'.supervision_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
save=CPMBModel.save_trainable_checkpoint
@wraps(save)
def save_checkpoint(self,*a,**kw):
 extra=dict(kw.get('extra_state') or {});extra['followup_pair_objective']={'pair_weight':settings['pair_weight'],'warm_start':audit['warm_start'],'pair_sha256':__import__('hashlib').sha256((pairroot/'teacher_statistics/pairs.json').read_bytes()).hexdigest()};kw['extra_state']=extra;return save(self,*a,**kw)
CPMBModel.save_trainable_checkpoint=save_checkpoint
