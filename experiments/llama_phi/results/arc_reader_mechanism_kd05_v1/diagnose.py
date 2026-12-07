import inspect,json,math,time,hashlib,gc,collections
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import generate_text
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from arc_labels import parse_prediction
torch.set_grad_enabled(False);torch.manual_seed(42)
root=Path(__file__).resolve().parent
source=Path('/root/autodl-tmp/CPMB_phi/results/arc_challenge_kd05_3epochs_v1')
cfg=json.loads((source/'formal/checkpoints/experiment_setup.json').read_text())['config']
def save(name,obj):(root/name).write_text(json.dumps(obj,indent=2)+'\n')
def status(t):(root/'status').write_text(t+'\n')
cast_mode='bf16';reg=ReceiverPacketReader._register_hooks
def register(self,z,*args,**kwargs):
 z=z.to(torch.bfloat16) if cast_mode=='bf16' else z.float()
 return reg(self,z,*args,**kwargs)
ReceiverPacketReader._register_hooks=register
args={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};args['packet_cache_dir']=cfg['validation_packet_cache_dir']
model=CPMBModel(**args);model.eval()
ds=CPMBTrainDataset(input_path=cfg['validation_input_path'],packet_cache_dir=cfg['validation_packet_cache_dir'],require_sender_cache=True)
assert len(ds)==299
# Store all source packets on CPU, not full sender caches.
def slot_stats(t):
 v=t.detach().float().reshape(-1,t.shape[-1]);mean=v.mean(0)
 norm=mean.norm().clamp_min(1e-12)
 cos=F.normalize(v,dim=-1)@F.normalize(v,dim=-1).T
 n=len(v)
 return {'relative_slot_std':float((v-mean).square().mean().sqrt()/v.square().mean().sqrt().clamp_min(1e-12)),
 'mean_pairwise_cosine':float((cos.sum()-cos.diag().sum())/(n*(n-1))) if n>1 else 1.,
 'unique_slots':int(torch.unique(v,dim=0).shape[0]),'mean_norm':float(norm)}
pool_capture={};collect_pool=False
def pool_pre(module,args,kwargs):
 if collect_pool:
  pool_capture['q']=kwargs.get('query',args[0] if args else None).detach()
  pool_capture['k']=kwargs.get('key',args[1] if len(args)>1 else None).detach()
  pool_capture['v']=kwargs.get('value',args[2] if len(args)>2 else None).detach()
def pool_post(module,args,out):
 if collect_pool:pool_capture['out']=out[0].detach()
pool=model.sender_packet_builder.packet_encoder.low_rank_packet_pooler
h1=pool.register_forward_pre_hook(pool_pre,with_kwargs=True);h2=pool.register_forward_hook(pool_post)
reader_capture={};collect_reader=False
layer_features=collections.defaultdict(lambda:collections.defaultdict(list))
def make_receiver_hook(layer):
 def hook(adapter,inputs,out):
  if not collect_reader or str(layer) in reader_capture:return
  hidden,z=inputs;proj_dtype=adapter.q_down_proj.weight.dtype
  q=adapter.q_up_proj(adapter.q_down_proj(hidden.to(proj_dtype))).to(hidden.dtype)
  k=adapter.kz_up_proj(adapter.kz_down_proj(z.to(proj_dtype))).to(hidden.dtype)
  v=adapter.vz_up_proj(adapter.vz_down_proj(z.to(proj_dtype))).to(hidden.dtype)
  qh=adapter._split_heads(q)[:,:,-1:,:];kh=adapter._split_heads(k)
  logits=(qh@kh.transpose(-1,-2))/math.sqrt(adapter.head_dim)
  probs=torch.softmax(logits,dim=-1).float()
  entropy=-(probs*probs.clamp_min(1e-12).log()).sum(-1).mean()
  key=str(layer)
  reader_capture[key]={'gate_mean':float(out.gate_summary),'gate_answer':float(out.gate_values[0,-1,0]) if out.gate_values is not None else float(out.gate_summary),
   'attention_entropy_normalized':float(entropy/math.log(z.shape[1])),
   'attention_max_weight':float(probs.amax(-1).mean()),'uniform_max':1/z.shape[1],
   'attention_logits_std':float(logits.float().std(unbiased=False)),
   'key_stats':slot_stats(k[0]),'value_stats':slot_stats(v[0]),
   'injection_hidden_ratio':float(out.injection_hidden_ratio)}
  layer_features[key]['memory'].append(out.delta_memory[0,-1].float().cpu())
  layer_features[key]['injection'].append((out.updated_hidden_states[0,-1]-hidden[0,-1]).float().cpu())
 return hook
rhooks=[adapter.register_forward_hook(make_receiver_hook(layer)) for layer,adapter in model.receiver_packet_reader.adapters.items()]
started=time.time();all_report={}
for ckname in ['best','final']:
 checkpoint=source/'formal/checkpoints'/('checkpoint_'+ckname+'.pt')
 model.load_trainable_checkpoint(str(checkpoint));model.eval()
 d=root/ckname;d.mkdir();status(ckname+'_building_packets')
 all_packets=[];packet_diagnostics=[];means=[]
 collect_pool=True
 with (d/'packet_diagnostics.jsonl').open('x') as f:
  for i in range(len(ds)):
   b=cpmb_collate_fn([ds[i]]);po=model.build_packet_batch(b);z=po.stacked_packet_tensor.detach()
   # Need-weights recomputation observes the same trained sender pool; it does not replace actual packets.
   y,w=pool.forward(query=pool_capture['q'],key=pool_capture['k'],value=pool_capture['v'],need_weights=True,average_attn_weights=False)
   wf=w.float();n=w.shape[-1]
   item={'id':b.sample_ids[0],'dtype':str(z.dtype),'selected_tokens':int(po.packets[0].metadata['selected_token_count']),
    'float_packet':slot_stats(z[0]),'bf16_packet':slot_stats(z.to(torch.bfloat16)[0]),'fp16_packet':slot_stats(z.to(torch.float16)[0]),
    'quantization_relative_rms':float((z.float()-z.to(torch.bfloat16).float()).square().mean().sqrt()/z.float().square().mean().sqrt().clamp_min(1e-12)),
    'sender_attention_entropy_normalized':float((-(wf*wf.clamp_min(1e-12).log()).sum(-1).mean()/math.log(n))) if n>1 else 1.,
    'sender_attention_max':float(wf.amax(-1).mean()),'sender_uniform_max':1/n,
    'need_weights_recompute_max_output_error':float((y-pool_capture['out']).abs().max())}
   all_packets.append(z.cpu());means.append(z[0].float().mean(0).cpu());packet_diagnostics.append(item)
   f.write(json.dumps(item)+'\n');f.flush()
 collect_pool=False;pool_capture.clear()
 meanmat=torch.stack(means);cross=F.normalize(meanmat,dim=-1)@F.normalize(meanmat,dim=-1).T
 norm_means=meanmat.square().mean().sqrt().clamp_min(1e-12)
 crossstats={'cross_sample_mean_cosine':float((cross.sum()-cross.diag().sum())/(299*298)),
  'cross_sample_relative_std':float((meanmat-meanmat.mean(0)).square().mean().sqrt()/norm_means)}
 labels=[s.answer for s in ds.samples]
 same={};different={}
 for i,g in enumerate(labels):
  same[i]=next((j for j in list(range(i+1,len(ds)))+list(range(i)) if labels[j]==g),None)
  different[i]=next(j for j in list(range(i+1,len(ds)))+list(range(i)) if labels[j]!=g)
 conditions=['correct','same_label_packet','different_label_packet','mean_repeated_packet','zero_packet','no_bus'] if ckname=='best' else ['correct']
 records=[];layer_features.clear()
 for i in range(len(ds)):
  b=cpmb_collate_fn([ds[i]]);s=ds.samples[i];z=all_packets[i].to(model.loaded_receiver_model.device)
  row={'id':s.id,'gold':s.answer,'conditions':{}};reader_detail={}
  for condition in conditions:
   if condition=='same_label_packet' and same[i] is None:
    row['conditions'][condition]={'available':False,'reason':'no different validation sample with same label'}
    continue
   zz={'correct':z,'same_label_packet':all_packets[same[i]].to(z.device) if same[i] is not None else None,'different_label_packet':all_packets[different[i]].to(z.device),
       'mean_repeated_packet':z.mean(1,keepdim=True).expand_as(z).contiguous(),'zero_packet':torch.zeros_like(z),'no_bus':None}[condition]
   collect_reader=condition=='correct';reader_capture={}
   if zz is None:
    raw=generate_text(model.loaded_receiver_model,build_cpmb_receiver_prompt(b.questions[0]),1024,8)
   else:
    outputs,_=model.receiver_packet_reader.generate_batch(tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,questions=b.questions,packet_batch=zz,max_input_length=1024,max_new_tokens=8)
    raw=outputs[0]
   collect_reader=False
   if condition=='correct':reader_detail=reader_capture
   pred=parse_prediction(raw,{c['label'] for c in s.choices})
   result={'prediction':pred,'raw_output':raw,'correct':pred==s.answer}
   if condition in ['correct','same_label_packet','different_label_packet','no_bus']:
    opts=[c['label'] for c in s.choices];handles=[]
    if zz is not None:handles,_,_=model.receiver_packet_reader._register_hooks(zz.repeat_interleave(len(opts),0))
    try:
     scores=compute_causal_lm_option_logprobs(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[build_cpmb_receiver_prompt(b.questions[0])],max_input_length=1024,option_labels=opts)[0].float().cpu().tolist()
    finally:
     for h in handles:h.remove()
    scoresdict=dict(zip(opts,scores));goldscore=scoresdict[s.answer]
    result.update(candidate_log_scores=scoresdict,gold_margin=goldscore-max(v for k,v in scoresdict.items() if k!=s.answer))
   if condition=='same_label_packet':result['donor_id']=ds.samples[same[i]].id
   if condition=='different_label_packet':result['donor_id']=ds.samples[different[i]].id
   row['conditions'][condition]=result
  row['reader']=reader_detail
  if ckname=='best':
   assert row['conditions']['zero_packet']['raw_output']==row['conditions']['no_bus']['raw_output'],'zero packet differs from no injection'
  records.append(row)
  with (d/'predictions.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if (i+1)%25==0:
   status(ckname+'_evaluating_'+str(i+1)+'_of_299');print(ckname,i+1,'seconds',round(time.time()-started),flush=True)
 # Validate unchanged condition against the actual source checkpoint's validation predictions.
 state=torch.load(checkpoint,map_location='cpu',weights_only=True);step=state['step']
 old=[json.loads(l) for l in (source/'formal/validation'/('validation_step_'+str(step)+'.jsonl')).read_text().splitlines()]
 assert [x['id'] for x in old]==[x['id'] for x in records]
 assert all(parse_prediction(x['prediction'],{c['label'] for c in ds.samples[i].choices})==records[i]['conditions']['correct']['prediction'] for i,x in enumerate(old))
 summary={'checkpoint':str(checkpoint),'checkpoint_step':step,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'count':299,'packet_cross_sample':crossstats,'conditions':{},'reader_layers':{}}
 for c in conditions:
  pairs=[(b['conditions'][c],b) for b in records if b['conditions'][c].get('available',True)]
  xs=[x for x,b in pairs]
  entry={'correct':sum(x['correct'] for x in xs),'accuracy':sum(x['correct'] for x in xs)/len(xs),'count':len(xs),'unavailable':299-len(xs),'same_prediction_as_correct':sum(x['prediction']==b['conditions']['correct']['prediction'] for x,b in pairs)}
  if 'gold_margin' in xs[0]:entry['mean_gold_margin']=float(np.mean([x['gold_margin'] for x in xs]))
  if c!='correct' and 'gold_margin' in xs[0]:
   diffs=np.array([b['conditions']['correct']['gold_margin']-x['gold_margin'] for x,b in pairs])
   rng=np.random.default_rng(20261118);boot=diffs[rng.integers(0,len(diffs),size=(10000,len(diffs)))].mean(1)
   entry['correct_packet_margin_gain']=float(diffs.mean());entry['margin_gain_95pct_ci']=np.quantile(boot,[.025,.975]).tolist()
  summary['conditions'][c]=entry
 for layer in records[0]['reader']:
  rr=[x['reader'][layer] for x in records]
  summary['reader_layers'][layer]={k:float(np.mean([x[k] for x in rr])) for k in ['gate_mean','gate_answer','attention_entropy_normalized','attention_max_weight','attention_logits_std','injection_hidden_ratio']}
  summary['reader_layers'][layer]['mean_unique_projected_keys']=float(np.mean([x['key_stats']['unique_slots'] for x in rr]))
  summary['reader_layers'][layer]['mean_unique_projected_values']=float(np.mean([x['value_stats']['unique_slots'] for x in rr]))
 summary['sender']={k:float(np.mean([x[k] for x in packet_diagnostics])) for k in ['sender_attention_entropy_normalized','sender_attention_max','sender_uniform_max','quantization_relative_rms']}
 summary['packet']={dtype:{k:float(np.mean([x[dtype][k] for x in packet_diagnostics])) for k in ['relative_slot_std','mean_pairwise_cosine','unique_slots']} for dtype in ['float_packet','bf16_packet','fp16_packet']}
 # Compute gradients without any optimizer step, on a fixed diagnostic subset.
 status(ckname+'_gradient_diagnostic')
 encoder=model.sender_packet_builder.packet_encoder
 params={'sender_queries':encoder.packet_queries,'sender_query_projection':encoder.low_rank_query_proj.weight,'sender_token_projection':encoder.low_rank_token_proj.weight,'sender_output_projection':encoder.low_rank_output_proj.weight}
 for layer,adapter in model.receiver_packet_reader.adapters.items():
  for key in ['q_down_proj','kz_down_proj','vz_down_proj','token_gate_proj','mean_add_proj']:
   params['reader_'+str(layer)+'_'+key]=getattr(adapter,key).weight
 gradients=[]
 for i in range(16):
  b=cpmb_collate_fn([ds[i]])
  with torch.enable_grad():
   out=model(batch=b,max_receiver_input_length=1024,ce_weight=1.,kd_weight=0.,budget_weight=0.)
   gs=torch.autograd.grad(out.loss,list(params.values()),allow_unused=True)
  gradients.append({k:None if g is None else float(g.float().norm()) for k,g in zip(params,gs)})
 summary['ce_gradient_norms']={k:{'mean_norm':float(np.mean([x[k] for x in gradients if x[k] is not None])) if any(x[k] is not None for x in gradients) else None,'unused_count':sum(x[k] is None for x in gradients),'parameter_norm':float(p.float().norm())} for k,p in params.items()}
 torch.save({k:dict(v) for k,v in layer_features.items()},d/'reader_features.pt')
 (d/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');all_report[ckname]=summary
 print('CHECKPOINT_SUMMARY',ckname,json.dumps(summary),flush=True)
# A small numerical control: same trained reader, same packet, BF16 serialization vs FP32 packet.
model.load_trainable_checkpoint(str(source/'formal/checkpoints/checkpoint_best.pt'));model.eval()
precision=[]
for i in range(16):
 b=cpmb_collate_fn([ds[i]]);z=model.build_packet_batch(b).stacked_packet_tensor
 scores_by={}
 for mode in ['bf16','float32']:
  cast_mode=mode;opts=[c['label'] for c in ds.samples[i].choices]
  hs,_,_=model.receiver_packet_reader._register_hooks(z.repeat_interleave(len(opts),0))
  try:scores_by[mode]=compute_causal_lm_option_logprobs(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[build_cpmb_receiver_prompt(b.questions[0])],max_input_length=1024,option_labels=opts)[0].float().cpu().tolist()
  finally:
   for h in hs:h.remove()
 precision.append({'id':b.sample_ids[0],'scores':scores_by,'max_abs_score_difference':max(abs(a-b) for a,b in zip(scores_by['bf16'],scores_by['float32']))})
save('precision_control.json',precision)
save('summary.json',all_report)
status('completed');print('COMPLETED',time.time()-started,flush=True)
