import json,sys,math
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from option_scoring_grad import compute_causal_lm_option_logprobs
arm=Path(__file__).resolve().parent;root=arm.parent
variant=json.loads((arm/'variant.json').read_text());stats={x['id']:x for x in [json.loads(l) for l in (root/'teacher_statistics/train.jsonl').read_text().splitlines()]};pairs=json.loads((root/'teacher_statistics/pairs.json').read_text())
output=Path(sys.argv[sys.argv.index('--output_dir')+1]);stage=output.parent.name
negative_ds=CPMBTrainDataset(input_path=root/'data/train.jsonl',packet_cache_dir=root/'cache/train',require_sender_cache=True);index={s.id:i for i,s in enumerate(negative_ds.samples)}
audit={'variant':variant,'stage':stage,'training_forwards':0,'teacher_wrong_kd_disabled':0,'helpful_weighted':0,'active_pair_batches':0,'gradient_check':None,'donor_examples':[]}
original_forward=CPMBModel.forward
logpath=arm/stage/'paired_supervision_log.jsonl';logpath.parent.mkdir(exist_ok=True,parents=True)
def forward_supervised(self,*args,**kwargs):
 if not self.training:return original_forward(self,*args,**kwargs)
 batch=kwargs['batch'];assert len(batch.sample_ids)==1;sid=batch.sample_ids[0];s=stats[sid];configured=float(kwargs.get('kd_weight',.5));effective=0. if s['teacher_wrong'] else configured;kwargs['kd_weight']=effective
 out=original_forward(self,*args,**kwargs);weight=2. if s['helpful'] else 1.;pair_loss=out.loss.new_zeros(());pair_mse=pair_loss;pair_active=False;donor_id=None
 pairinfo=pairs.get(sid)
 if variant['pair_weight']>0 and pairinfo and pairinfo['active']:
  labels=pairinfo['labels'];assert labels==[c['label'] for c in batch.samples[0].choices]
  donor_id=pairinfo['selected']['donor_id'];nb=cpmb_collate_fn([negative_ds[index[donor_id]]]);negative_z=self.build_packet_batch(nb).stacked_packet_tensor
  z=torch.cat([out.packet_batch.repeat_interleave(len(labels),0),negative_z.repeat_interleave(len(labels),0)],0);hs,_,_=self.receiver_packet_reader._register_hooks(z)
  try:
   prompt=build_cpmb_receiver_prompt(batch.questions[0]);loaded=self.loaded_receiver_model;ss=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,prompts=[prompt,prompt],max_input_length=kwargs['max_receiver_input_length'],option_labels=labels)
  finally:
   for h in hs:h.remove()
  probs=F.softmax(ss.float()/2,dim=-1);delta=probs[0]-probs[1];target=torch.tensor(pairinfo['teacher_delta_probs_t2'],device=delta.device,dtype=torch.float32);pair_mse=F.mse_loss(delta,target);pair_loss=4*pair_mse
  assert pair_loss.requires_grad and torch.isfinite(pair_loss)
  pair_active=True
  if audit['gradient_check'] is None:
   sp=list(self.sender_packet_builder.trainable_parameters());rp=list(self.receiver_packet_reader.trainable_parameters());gg=torch.autograd.grad(pair_loss,sp+rp,allow_unused=True,retain_graph=True)
   def norm(gs):return math.sqrt(sum(float(x.detach().float().square().sum()) for x in gs if x is not None))
   check={'sender_encoder':norm(gg[:len(sp)]),'receiver_bus':norm(gg[len(sp):])};assert all(math.isfinite(x) and x>0 for x in check.values()),check;audit['gradient_check']=check;print('PAIR_GRADIENT_CHECK',check,flush=True)
  audit['active_pair_batches']+=1
  if len(audit['donor_examples'])<8:audit['donor_examples'].append({'id':sid,'donor_id':donor_id,'teacher_gold_probability_drop':pairinfo['selected']['gold_probability_drop']})
 total=weight*(out.loss+variant['pair_weight']*pair_loss);assert torch.isfinite(total)
 audit['training_forwards']+=1;audit['teacher_wrong_kd_disabled']+=int(s['teacher_wrong']);audit['helpful_weighted']+=int(s['helpful'])
 metrics=dict(out.metrics);metrics.update(loss_total=float(total.detach()),loss_base_unweighted=float(out.loss.detach()),loss_pair=float(pair_loss.detach()),loss_pair_mse=float(pair_mse.detach()),pair_weight=variant['pair_weight'],helpful_loss_weight=weight,teacher_helpful=int(s['helpful']),teacher_wrong=int(s['teacher_wrong']),configured_kd_weight=configured,effective_kd_weight=effective,lambda_kd_current=effective,pair_active=int(pair_active))
 record={'batch':audit['training_forwards'],'id':sid,'donor_id':donor_id,**{k:metrics[k] for k in ['loss_total','loss_base_unweighted','loss_pair','loss_pair_mse','pair_weight','helpful_loss_weight','teacher_helpful','teacher_wrong','configured_kd_weight','effective_kd_weight','pair_active']}}
 with logpath.open('a') as f:f.write(json.dumps(record)+'\n')
 return replace(out,loss=total,metrics=metrics)
CPMBModel.forward=forward_supervised
def save_audit():(arm/(stage+'.supervision_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
print('SUPERVISION_VARIANT',variant,stage,flush=True)

_save_original=CPMBModel.save_trainable_checkpoint
def save_supervised(self,*args,**kwargs):
    extra=dict(kwargs.get('extra_state') or {})
    extra['teacher_gain_paired_supervision']={'variant':variant,'teacher_statistics_path':str(root/'teacher_statistics/summary.json'),'train_statistics_sha256':__import__('hashlib').sha256((root/'teacher_statistics/train.jsonl').read_bytes()).hexdigest(),'pair_targets_sha256':__import__('hashlib').sha256((root/'teacher_statistics/pairs.json').read_bytes()).hexdigest()}
    kwargs['extra_state']=extra
    return _save_original(self,*args,**kwargs)
CPMBModel.save_trainable_checkpoint=save_supervised
