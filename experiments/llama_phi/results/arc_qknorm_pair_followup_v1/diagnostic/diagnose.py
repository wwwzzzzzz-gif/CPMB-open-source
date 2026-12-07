import json,inspect,math,statistics,time,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
root=Path(__file__).resolve().parent;torch.set_grad_enabled(False)
cfg=json.loads((root/'formal/checkpoints/experiment_setup.json').read_text())['config'];kw={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};kw['packet_cache_dir']=cfg['validation_packet_cache_dir'];model=CPMBModel(**kw);ck=model.load_trainable_checkpoint(str(root/'initial_checkpoint.pt'));model.eval();loaded=model.loaded_receiver_model
ds=CPMBTrainDataset(input_path=cfg['validation_input_path'],packet_cache_dir=cfg['validation_packet_cache_dir'],require_sender_cache=True);assert len(ds)==299
pairs=json.loads((root.parent/'validation_teacher_pairs.json').read_text());ix={s.id:i for i,s in enumerate(ds.samples)};packets=[]
for i in range(len(ds)):packets.append(model.build_packet_batch(cpmb_collate_fn([ds[i]])).stacked_packet_tensor.detach().to('cpu'))
def compare(a,b):
 a=a.detach().float().reshape(-1);b=b.detach().float().reshape(-1);diff=a-b;den=(a.norm()+b.norm()).clamp_min(1e-12)/2
 return {'symmetric_relative_l2':float(diff.norm()/den),'rms_difference':float(diff.square().mean().sqrt()),'cosine':float(F.cosine_similarity(a[None],b[None])),'equal_fraction':float((a==b).float().mean()),'norm_correct':float(a.norm()),'norm_wrong':float(b.norm())}
def features(a,h,z,out=None):
 dt=a.q_down_proj.weight.dtype;hp=h.to(dtype=dt);zp=z.to(dtype=dt);pk=a.kz_up_proj(a.kz_down_proj(zp)).to(h.dtype);pv=a.vz_up_proj(a.vz_down_proj(zp)).to(h.dtype)
 if out is None:out=a.forward(h,z)
 gate=out.gate_values if out.gate_values is not None else out.gate_summary
 return {'K':pk.detach().cpu(),'V':pv.detach().cpu(),'K_normalized':F.normalize(a._split_heads(pk).float(),dim=-1).detach().cpu(),'attention_output':out.delta_memory[:,-1:,:].detach().cpu(),'gate_scaled_delta_before_add':(gate[:,-1:,:]*out.delta_memory[:,-1:,:] if gate.ndim else gate*out.delta_memory[:,-1:,:]).detach().cpu(),'realized_increment_after_add':(out.updated_hidden_states[:,-1:,:]-h[:,-1:,:]).detach().cpu(),'updated_hidden':out.updated_hidden_states[:,-1:,:].detach().cpu(),'gate':gate[:,-1:,:].detach().cpu() if gate.ndim else gate.detach().cpu(),'hidden':h.detach().cpu()}
capture={};enabled=False
def hook(k):
 def cb(a,ins,out):
  if enabled and k not in capture:
   h,z=ins;capture[k]=features(a,h,z,out)
 return cb
handles=[a.register_forward_hook(hook(str(k))) for k,a in model.receiver_packet_reader.adapters.items()]
limit=int(os.environ.get('CPMB_DIAGNOSTIC_LIMIT','299'));start=int(os.environ.get('CPMB_DIAGNOSTIC_START','0'));outdir=root if limit==299 and start==0 else root/('pilot_'+str(start)+'_'+str(limit));outdir.mkdir(exist_ok=True);records=[];started=time.time()
for i in range(start,min(limit,len(ds))):
 batch=cpmb_collate_fn([ds[i]]);sid=batch.sample_ids[0];donor=pairs[sid]['donor_id'];j=ix[donor];zs=[packets[i].to(device=loaded.device,dtype=torch.bfloat16),packets[j].to(device=loaded.device,dtype=torch.bfloat16)];prompt=build_cpmb_receiver_prompt(batch.questions[0]);encoded=loaded.tokenizer(prompt,return_tensors='pt');assert encoded['input_ids'].shape[1]<=1024;encoded={k:v.to(loaded.device) for k,v in encoded.items()};traces=[];raw_logits=[];candidate_scores=[];labels=[c['label'] for c in ds.samples[i].choices]
 for z in zs:
  capture={};enabled=True;hs,_,_=model.receiver_packet_reader._register_hooks(z)
  try:out=loaded.model(**encoded,use_cache=False,return_dict=True);raw_logits.append(out.logits[0,-1].detach().float().cpu())
  finally:
   enabled=False
   for h in hs:h.remove()
  assert set(capture)==set(str(k) for k in model.receiver_packet_reader.adapters);traces.append(capture)
  hs,_,_=model.receiver_packet_reader._register_hooks(z.repeat_interleave(len(labels),0))
  try:ss=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,prompts=[prompt],max_input_length=1024,option_labels=labels)[0].float().cpu();candidate_scores.append(ss)
  finally:
   for h in hs:h.remove()
 local={};actual={}
 for k,a in model.receiver_packet_reader.adapters.items():
  key=str(k);actual[key]={n:compare(traces[0][key][n],traces[1][key][n]) for n in traces[0][key] if n!='hidden'};h=traces[0][key]['hidden'].to(loaded.device);f0=features(a,h,zs[0]);f1=features(a,h,zs[1]);local[key]={n:compare(f0[n],f1[n]) for n in f0 if n not in ['hidden','updated_hidden']}
  assert torch.allclose(f0['attention_output'],traces[0][key]['attention_output'],atol=1e-4,rtol=1e-2),'Local same-hidden control does not reproduce correct attention'
  if i<4:
   p=outdir/'trace_examples';p.mkdir(exist_ok=True);torch.save({'id':sid,'donor_id':donor,'layer':key,'correct':traces[0][key],'wrong':traces[1][key],'local_correct':f0,'local_wrong':f1},p/(str(i)+'_'+key+'.pt'))
 gold=labels.index(batch.answers[0]);probs=[F.softmax(s/2,-1) for s in candidate_scores];preds=[labels[int(s.argmax())] for s in candidate_scores]
 row={'id':sid,'donor_id':donor,'gold':batch.answers[0],'packet':compare(zs[0],zs[1]),'actual_stages':actual,'same_hidden_local_stages':local,'correct_scores':dict(zip(labels,candidate_scores[0].tolist())),'wrong_scores':dict(zip(labels,candidate_scores[1].tolist())),'correct_pred':preds[0],'wrong_pred':preds[1],'probability_effect_l2':float((probs[0]-probs[1]).norm()),'gold_probability_effect':float(probs[0][gold]-probs[1][gold]),'teacher_helpful':pairs[sid]['helpful'],'logits':compare(raw_logits[0],raw_logits[1])};records.append(row)
 with (outdir/'stage_diagnostics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 if (i+1)%25==0:print('diagnostic',i+1,'/',len(ds),'seconds',round(time.time()-started),flush=True)
for h in handles:h.remove()
summary={'count':len(records),'checkpoint_step':ck['step'],'packet':{m:statistics.mean(x['packet'][m] for x in records) for m in records[0]['packet']},'candidate_same_prediction':sum(x['correct_pred']==x['wrong_pred'] for x in records),'correct_candidate_accuracy':statistics.mean(x['correct_pred']==x['gold'] for x in records),'wrong_candidate_accuracy':statistics.mean(x['wrong_pred']==x['gold'] for x in records),'mean_probability_effect_l2':statistics.mean(x['probability_effect_l2'] for x in records),'mean_gold_probability_effect':statistics.mean(x['gold_probability_effect'] for x in records),'stages':{},'elapsed_seconds':time.time()-started,'interpretation_scope':'Measured sensitivity only; tensor differences do not establish semantic decodability. Local controls hold receiver query hidden state fixed; actual traces include upstream changes. Candidate accuracy here is diagnostic; main reported metric remains generated-option accuracy.'}
for mode in ['actual_stages','same_hidden_local_stages']:
 summary['stages'][mode]={k:{n:{m:statistics.mean(x[mode][k][n][m] for x in records) for m in records[0][mode][k][n]} for n in records[0][mode][k]} for k in records[0][mode]}
summary['proceed_pair_training']=summary['packet']['symmetric_relative_l2']>1e-8 and any(x['V']['symmetric_relative_l2']>1e-8 for x in summary['stages']['same_hidden_local_stages'].values())
(outdir/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
