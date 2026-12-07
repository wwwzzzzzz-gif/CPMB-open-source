import json,inspect,statistics
from pathlib import Path
import numpy as np
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from arc_labels import parse_prediction
torch.set_grad_enabled(False)
root=Path(__file__).resolve().parent
cfg=json.loads((root/'formal/checkpoints/experiment_setup.json').read_text())['config']
kwargs={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters}
kwargs['packet_cache_dir']=cfg['validation_packet_cache_dir']
model=CPMBModel(**kwargs);state=model.load_trainable_checkpoint(str(root/'formal/checkpoints/checkpoint_best.pt'));model.eval()
ds=CPMBTrainDataset(input_path=cfg['validation_input_path'],packet_cache_dir=cfg['validation_packet_cache_dir'],require_sender_cache=True);assert len(ds)==299
archived=[json.loads(l) for l in (root/'formal/validation'/('validation_step_'+str(state['step'])+'.jsonl')).read_text().splitlines()]
assert [x['id'] for x in archived]==[s.id for s in ds.samples]
packets=[];slots=[]
for i in range(len(ds)):
 po=model.build_packet_batch(cpmb_collate_fn([ds[i]]));z=po.stacked_packet_tensor.detach()
 x=z[0].float();mean=x.mean(0)
 slots.append(float((x-mean).square().mean().sqrt()/x.square().mean().sqrt().clamp_min(1e-12)))
 packets.append(z.cpu())
teacher_pairs=json.loads((root.parent/'teacher_statistics/validation_pairs.json').read_text());id_to_index={s.id:i for i,s in enumerate(ds.samples)}
results=[]
for i in range(len(ds)):
 b=cpmb_collate_fn([ds[i]]);donor=id_to_index[teacher_pairs[b.sample_ids[0]]['donor_id']]
 zs=[packets[i].to(model.loaded_receiver_model.device),packets[donor].to(model.loaded_receiver_model.device)]
 opts=[c['label'] for c in ds.samples[i].choices];scores=[]
 for z in zs:
  hs,_,_=model.receiver_packet_reader._register_hooks(z.repeat_interleave(len(opts),0))
  try:
   scores.append(compute_causal_lm_option_logprobs(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[build_cpmb_receiver_prompt(b.questions[0])],max_input_length=1024,option_labels=opts)[0].float().cpu().tolist())
  finally:
   for h in hs:h.remove()
 wrong,_=model.receiver_packet_reader.generate_batch(tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,questions=b.questions,packet_batch=zs[1],max_input_length=1024,max_new_tokens=8)
 pred=parse_prediction(archived[i]['prediction'],set(opts));wpred=parse_prediction(wrong[0],set(opts))
 if i<8:
  check,_=model.receiver_packet_reader.generate_batch(tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,questions=b.questions,packet_batch=zs[0],max_input_length=1024,max_new_tokens=8)
  assert check[0]==archived[i]['prediction'],'Validation reproduction failed'
 gold=opts.index(b.answers[0]);other=[j for j in range(len(opts)) if j!=gold]
 def margin(v):return v[gold]-max(v[j] for j in other)
 x={'id':b.sample_ids[0],'gold':b.answers[0],'correct_packet_pred':pred,'wrong_packet_pred':wpred,'wrong_donor_id':ds.samples[donor].id,'correct_scores':dict(zip(opts,scores[0])),'wrong_scores':dict(zip(opts,scores[1])),'margin_gain':margin(scores[0])-margin(scores[1])}
 p0=torch.softmax(torch.tensor(scores[0])/2,dim=-1).numpy();p1=torch.softmax(torch.tensor(scores[1])/2,dim=-1).numpy();target=np.array(teacher_pairs[b.sample_ids[0]]['teacher_delta_probs_t2']);x.update(pair_effect_mse=float(np.mean((p0-p1-target)**2)),teacher_effect_norm=float(np.linalg.norm(target)),student_effect_norm=float(np.linalg.norm(p0-p1)),teacher_helpful=teacher_pairs[b.sample_ids[0]]['helpful']);results.append(x)
 with (root/'mechanism_predictions.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 if (i+1)%50==0:print('mechanism',i+1,flush=True)
diff=np.array([x['margin_gain'] for x in results]);rng=np.random.default_rng(20261118)
ci=np.quantile(diff[rng.integers(0,299,size=(10000,299))].mean(1),[.025,.975]).tolist()
report={'count':299,'validation_correct':sum(x['correct_packet_pred']==x['gold'] for x in results),'wrong_packet_correct':sum(x['wrong_packet_pred']==x['gold'] for x in results),'same_prediction':sum(x['correct_packet_pred']==x['wrong_packet_pred'] for x in results),'correct_packet_margin_gain':float(diff.mean()),'margin_gain_95pct_ci':ci,'mean_slot_relative_std':statistics.mean(slots),'variant':json.loads((root/'variant.json').read_text())}
report.update(pair_effect_mse=statistics.mean(x['pair_effect_mse'] for x in results),mean_teacher_effect_norm=statistics.mean(x['teacher_effect_norm'] for x in results),mean_student_effect_norm=statistics.mean(x['student_effect_norm'] for x in results),validation_teacher_helpful_count=sum(x['teacher_helpful'] for x in results))
(root/'mechanism_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
