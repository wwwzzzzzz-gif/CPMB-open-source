import json,inspect,math,statistics,time,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.metrics import score_prediction
root=Path(__file__).resolve().parent;old=root.parent.parent/'musique_length_matched_v1';torch.set_grad_enabled(False)
cfg=json.loads((old/'formal/checkpoints/experiment_setup.json').read_text())['config'];kw={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};kw['packet_cache_dir']=cfg['validation_packet_cache_dir'];model=CPMBModel(**kw);checkpoint=model.load_trainable_checkpoint(str(root/'selected_checkpoint.pt'));model.eval();loaded=model.loaded_receiver_model
ds=CPMBTrainDataset(input_path=root/'data/validation.jsonl',packet_cache_dir=root/'cache/validation',require_sender_cache=False);assert len(ds)==240;gold=[json.loads(l) for l in (root/'data/validation.jsonl').read_text().splitlines()];assert [s.id for s in ds.samples]==[x['id'] for x in gold]
packets=[]
for i in range(len(ds)):packets.append(model.build_packet_batch(cpmb_collate_fn([ds[i]])).stacked_packet_tensor.detach().to('cpu',dtype=torch.bfloat16))
order=np.random.default_rng(4211).permutation(len(ds));donors={int(order[i]):int(order[(i+1)%len(ds)]) for i in range(len(ds))};assert all(i!=j for i,j in donors.items())
def compare(a,b):
 a=a.detach().float().reshape(-1);b=b.detach().float().reshape(-1);diff=a-b;den=(a.norm()+b.norm()).clamp_min(1e-12)/2
 return {'symmetric_relative_l2':float(diff.norm()/den),'rms_difference':float(diff.square().mean().sqrt()),'cosine':float(F.cosine_similarity(a[None],b[None])),'equal_fraction':float((a==b).float().mean()),'norm_correct':float(a.norm()),'norm_wrong':float(b.norm())}
def features(a,h,z,out=None):
 dt=a.q_down_proj.weight.dtype;hp=h.to(dtype=dt);zp=z.to(dtype=dt);pk=a.kz_up_proj(a.kz_down_proj(zp)).to(h.dtype);pv=a.vz_up_proj(a.vz_down_proj(zp)).to(h.dtype)
 if out is None:out=a.forward(h,z)
 gate=out.gate_values if out.gate_values is not None else out.gate_summary
 return {'K':pk.detach().cpu(),'V':pv.detach().cpu(),'K_normalized':F.normalize(a._split_heads(pk).float(),dim=-1).detach().cpu(),'attention_output':out.delta_memory[:,-1:,:].detach().cpu(),'gate_scaled_delta_before_add':(gate[:,-1:,:]*out.delta_memory[:,-1:,:] if gate.ndim else gate*out.delta_memory[:,-1:,:]).detach().cpu(),'realized_increment_after_add':(out.updated_hidden_states[:,-1:,:]-h[:,-1:,:]).detach().cpu(),'updated_hidden':out.updated_hidden_states[:,-1:,:].detach().cpu(),'gate':gate[:,-1:,:].detach().cpu() if gate.ndim else gate.detach().cpu(),'hidden':h.detach().cpu()}
capture={};enabled=False
handles=[]
def hook(k):
 def cb(a,inputs,out):
  if enabled and k not in capture:
   h,z=inputs;capture[k]=features(a,h,z,out)
 return cb
for k,a in model.receiver_packet_reader.adapters.items():handles.append(a.register_forward_hook(hook(str(k))))
limit=int(os.environ.get('CPMB_DIAGNOSTIC_LIMIT','240'));outdir=root if limit==240 else root/('pilot_'+str(limit));outdir.mkdir(exist_ok=True);rows=[];started=time.time()
for i in range(limit):
 batch=cpmb_collate_fn([ds[i]]);j=donors[i];zs=[packets[i].to(loaded.device),packets[j].to(loaded.device)];prompt=build_cpmb_receiver_prompt(batch.questions[0]);encoded=loaded.tokenizer(prompt,return_tensors='pt');encoded={k:v.to(loaded.device) for k,v in encoded.items()};traces=[];logits=[];pred=[]
 for z in zs:
  capture={};enabled=True;hs,_,_=model.receiver_packet_reader._register_hooks(z)
  try:o=loaded.model(**encoded,use_cache=False,return_dict=True);logits.append(o.logits[0,-1].detach().float().cpu())
  finally:
   enabled=False
   for h in hs:h.remove()
  traces.append(capture);p,_=model.receiver_packet_reader.generate_batch(tokenizer=loaded.tokenizer,device=loaded.device,questions=batch.questions,packet_batch=z,max_input_length=4096,max_new_tokens=64);pred.append(p[0])
 local={};actual={}
 for k,a in model.receiver_packet_reader.adapters.items():
  key=str(k);actual[key]={n:compare(traces[0][key][n],traces[1][key][n]) for n in traces[0][key] if n!='hidden'};h=traces[0][key]['hidden'].to(loaded.device);f0=features(a,h,zs[0]);f1=features(a,h,zs[1]);assert torch.allclose(f0['attention_output'],traces[0][key]['attention_output'],atol=1e-4,rtol=1e-2);local[key]={n:compare(f0[n],f1[n]) for n in f0 if n not in ['hidden','updated_hidden']}
 scores=[max(score_prediction(p,a).f1 for a in gold[i]['answers']) for p in pred];x=packets[i][0].float();relative_slot_std=float((x-x.mean(0)).square().mean().sqrt()/x.square().mean().sqrt().clamp_min(1e-12));row={'id':batch.sample_ids[0],'donor_id':ds.samples[j].id,'packet':compare(zs[0],zs[1]),'slot_relative_std':relative_slot_std,'actual_stages':actual,'same_hidden_local_stages':local,'correct_prediction':pred[0],'wrong_prediction':pred[1],'correct_f1':scores[0],'wrong_f1':scores[1],'logits':compare(logits[0],logits[1])};rows.append(row)
 with (outdir/'stage_diagnostics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 if (i+1)%20==0:print('diagnostic',i+1,'/',limit,'seconds',round(time.time()-started),flush=True)
for h in handles:h.remove()
summary={'count':len(rows),'checkpoint_step':checkpoint['step'],'mean_slot_relative_std':statistics.mean(x['slot_relative_std'] for x in rows),'correct_f1':statistics.mean(x['correct_f1'] for x in rows),'wrong_f1':statistics.mean(x['wrong_f1'] for x in rows),'identical_raw_predictions':sum(x['correct_prediction']==x['wrong_prediction'] for x in rows),'packet':{m:statistics.mean(x['packet'][m] for x in rows) for m in rows[0]['packet']},'stages':{},'elapsed_seconds':time.time()-started,'scope':'Independent240 synthetic-long validation, fixed original long-trained MuSiQue interface. Unrelated donor sensitivity diagnostic, not counterfactual semantic proof. Full hidden shape and BF16 wire dtype matched for local controls.'}
for mode in ['actual_stages','same_hidden_local_stages']:summary['stages'][mode]={k:{n:{m:statistics.mean(x[mode][k][n][m] for x in rows) for m in rows[0][mode][k][n]} for n in rows[0][mode][k]} for k in rows[0][mode]}
(outdir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
