import json,math,random,os
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
from cpmb.modules.packet_encoder import FinalV2PacketEncoder
from cpmb.models.cpmb_model import CPMBModel
root=Path(__file__).resolve().parent
variant=json.loads((root/'variant.json').read_text())
mode=os.environ['CPMB_RUN_MODE']
audit={'variant':variant,'batches':0,'pool_calls':0,'gradient_check':None,'donors':[]}
original_encoder_init=FinalV2PacketEncoder.__init__
if variant['pool_normalization']:
 original_mha=torch.nn.MultiheadAttention.forward
 def cosine_forward(self,query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,average_attn_weights=True,is_causal=False):
  if not getattr(self,'_cpmb_cosine_pool',False):
   return original_mha(self,query,key,value,key_padding_mask=key_padding_mask,need_weights=need_weights,attn_mask=attn_mask,average_attn_weights=average_attn_weights,is_causal=is_causal)
  assert self.batch_first and self._qkv_same_embed_dim and key_padding_mask is None and attn_mask is None and not is_causal
  assert self.bias_k is None and self.bias_v is None and not self.add_zero_attn and self.dropout==0
  wq,wk,wv=self.in_proj_weight.chunk(3,dim=0)
  bq,bk,bv=self.in_proj_bias.chunk(3) if self.in_proj_bias is not None else (None,None,None)
  q=F.linear(query,wq,bq);k=F.linear(key,wk,bk);v=F.linear(value,wv,bv)
  batch,nt,d=q.shape;ns=k.shape[1];nh=self.num_heads;hd=d//nh
  split=lambda x:x.reshape(batch,-1,nh,hd).transpose(1,2)
  qh=F.normalize(split(q).float(),dim=-1,eps=1e-6)
  kh=F.normalize(split(k).float(),dim=-1,eps=1e-6)
  weights=torch.softmax((qh@kh.transpose(-1,-2))/variant['pool_temperature'],dim=-1)
  out=(weights.to(v.dtype)@split(v)).transpose(1,2).contiguous().reshape(batch,nt,d)
  out=self.out_proj(out)
  if audit['pool_calls']<4:
   audit.setdefault('pool_examples',[]).append({'normalized_entropy':float((-(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()/math.log(ns))) if ns>1 else 1.,'max_weight':float(weights.detach().amax(-1).mean()),'n_source_tokens':ns})
  audit['pool_calls']+=1
  result_weights=weights.mean(1) if average_attn_weights else weights
  return out,result_weights if need_weights else None
 torch.nn.MultiheadAttention.forward=cosine_forward
 def normalized_init(self,*args,**kwargs):
  original_encoder_init(self,*args,**kwargs)
  if self.low_rank_packet_pooler is not None:self.low_rank_packet_pooler._cpmb_cosine_pool=True
 FinalV2PacketEncoder.__init__=normalized_init
if variant['contrastive'] and mode=='train':
 from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
 from cpmb.data.input_builders import build_cpmb_receiver_prompt
 from option_scoring_grad import compute_causal_lm_option_logprobs
 import sys
 n=int(sys.argv[sys.argv.index('--max_train_samples')+1])
 negative_ds=CPMBTrainDataset(input_path=root/'data/train.jsonl',packet_cache_dir=root/'cache/train',require_sender_cache=True,max_samples=n)
 index={s.id:i for i,s in enumerate(negative_ds.samples)}
 rng=random.Random(420003)
 original_forward=CPMBModel.forward
 def forward_with_contrast(self,*args,**kwargs):
  output=original_forward(self,*args,**kwargs)
  if not self.training:return output
  batch=kwargs['batch'];assert len(batch.samples)==1
  pos=index[batch.sample_ids[0]]
  donor=rng.randrange(len(negative_ds)-1);donor+=donor>=pos
  while negative_ds.samples[donor].context.strip()==batch.samples[0].context.strip():
   donor=rng.randrange(len(negative_ds)-1);donor+=donor>=pos
  nb=cpmb_collate_fn([negative_ds[donor]])
  nz=self.build_packet_batch(nb).stacked_packet_tensor
  labels=[c['label'] for c in batch.samples[0].choices]
  z=torch.cat([output.packet_batch.repeat_interleave(len(labels),0),nz.repeat_interleave(len(labels),0)],0)
  handles,_,_=self.receiver_packet_reader._register_hooks(z)
  try:
   prompt=build_cpmb_receiver_prompt(batch.questions[0]);loaded=self.loaded_receiver_model
   scores=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,prompts=[prompt,prompt],max_input_length=kwargs['max_receiver_input_length'],option_labels=labels)
  finally:
   for h in handles:h.remove()
  gold=labels.index(batch.answers[0]);others=[j for j in range(len(labels)) if j!=gold]
  margins=scores[:,gold]-torch.logsumexp(scores[:,others],dim=-1)
  contrast=F.softplus(variant['contrast_margin']-(margins[0]-margins[1]))
  assert torch.isfinite(contrast) and scores.requires_grad
  if audit['gradient_check'] is None:
   sp=list(self.sender_packet_builder.trainable_parameters());rp=list(self.receiver_packet_reader.trainable_parameters())
   gs=torch.autograd.grad(contrast,sp+rp,allow_unused=True,retain_graph=True)
   def norm(g):return math.sqrt(sum(float(x.detach().float().square().sum()) for x in g if x is not None))
   check={'sender':norm(gs[:len(sp)]),'reader':norm(gs[len(sp):])}
   assert all(math.isfinite(x) and x>0 for x in check.values()),check
   audit['gradient_check']=check;print('[contrast_gradient_check]',check,flush=True)
  loss=output.loss+variant['contrast_weight']*contrast
  metrics=dict(output.metrics);metrics.update(loss_total=float(loss.detach()),loss_contrast=float(contrast.detach()),contrast_weight=variant['contrast_weight'],positive_gold_margin=float(margins[0].detach()),negative_gold_margin=float(margins[1].detach()),pool_normalization=variant['pool_normalization'])
  audit['batches']+=1
  if len(audit['donors'])<8:audit['donors'].append({'question_id':batch.sample_ids[0],'donor_id':nb.sample_ids[0],'selection':'random independent of gold label'})
  return replace(output,loss=loss,metrics=metrics)
 CPMBModel.forward=forward_with_contrast
def save_audit():
 stage=os.environ.get('CPMB_STAGE',mode)
 (root/('extension_audit_'+stage+'.json')).write_text(json.dumps(audit,indent=2)+'\n')
print('[variant]',variant,flush=True)
