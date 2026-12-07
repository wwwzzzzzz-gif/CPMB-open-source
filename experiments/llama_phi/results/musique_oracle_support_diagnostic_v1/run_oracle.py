import json,inspect,time,statistics,hashlib,traceback,collections
from pathlib import Path
import numpy as np
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_sender_prompt
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;old=r.parent/'musique_length_matched_v1';torch.set_grad_enabled(False);torch.manual_seed(42);torch.cuda.manual_seed_all(42);started=time.time()
def save(n,x):
 p=r/n;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def status(s):(r/'status').write_text(s+'\n');print(time.strftime('%F %T %Z'),s,flush=True)
def metrics(pred,gold):
 ans=gold.get('answers') or [gold['answer']];scores=[score_prediction(pred,a) for a in ans];lines=[l.strip() for l in pred.splitlines() if l.strip()];line=lines[0] if lines else '';ls=[score_prediction(line,a) for a in ans]
 return {'prediction':pred,'gold_answer':gold['answer'],'answers':ans,'f1':max(x.f1 for x in scores),'exact_match':max(x.exact_match for x in scores),'first_nonempty_line':line,'firstline_f1':max(x.f1 for x in ls),'output_words':len(pred.split())}
try:
 status('loading_fixed_models');cfg=json.loads((r/'model_config.json').read_text());kw={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};kw['packet_cache_dir']=None;kw['use_sender_cache_only']=False;model=CPMBModel(**kw);checkpoint=model.load_trainable_checkpoint(str(r/'checkpoint.pt'));model.eval();loaded=model.loaded_receiver_model;reader=model.receiver_packet_reader;full=[json.loads(l) for l in (r/'data/full.jsonl').read_text().splitlines()];oracle=[json.loads(l) for l in (r/'data/oracle.jsonl').read_text().splitlines()];assert len(full)==len(oracle)==240;ds=CPMBTrainDataset(input_path=r/'data/oracle.jsonl',packet_cache_dir=None,require_sender_cache=False);baseline=[json.loads(l) for l in (old/('formal/validation/validation_step_'+str(checkpoint['step'])+'.jsonl')).read_text().splitlines()];assert [x['id'] for x in baseline]==[x['id'] for x in full]
 rows=[]
 def cpmb_predict(batch):
  z=model.build_packet_batch(batch).stacked_packet_tensor;assert z.shape==(1,32,256);pred,_=reader.generate_batch(tokenizer=loaded.tokenizer,device=loaded.device,questions=batch.questions,packet_batch=z,max_input_length=4096,max_new_tokens=64);return pred[0],z
 def text_predict(row):
  user='Answer the question with a short answer only. Do not explain or repeat the question.\n\nQuestion:\n'+row['question'].strip()+'\n\nContext:\n'+row['context'].strip();prompt=loaded.tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True);encoded=loaded.tokenizer(prompt,add_special_tokens=False,return_tensors='pt');n=encoded['input_ids'].shape[1];assert n<=32768,('No context truncation allowed in oracle diagnostic',row['id'],n);encoded={k:v.to(loaded.device) for k,v in encoded.items()}
  with torch.no_grad():out=loaded.model.generate(**encoded,max_new_tokens=64,do_sample=False,pad_token_id=loaded.tokenizer.pad_token_id,eos_token_id=[32007,32001,32000])
  return loaded.tokenizer.decode(out[0][n:],skip_special_tokens=True).strip(),n,int(out.shape[1]-n)
 # Reproduce two full-context predictions before changing the sender document.
 status('reproduce_original_checkpoint');fds=CPMBTrainDataset(input_path=r/'data/full.jsonl',packet_cache_dir=None,require_sender_cache=False,max_samples=2);checks=[]
 for i in range(2):
  pred,z=cpmb_predict(cpmb_collate_fn([fds[i]]));check={'id':full[i]['id'],'same_prediction':pred==baseline[i]['prediction'],'prediction':pred,'archived_prediction':baseline[i]['prediction']};checks.append(check);assert check['same_prediction'],'Original full-context CPMB reproduction failed'
 save('checkpoint_reproduction.json',{'step':checkpoint['step'],'checks':checks,'frozen_interface':True})
 status('running_240_pairs')
 for i,(g,og) in enumerate(zip(full,oracle)):
  begin=time.time();assert og['metadata']['original_id']==g['id'] and og['question']==g['question'] and og['answer']==g['answer'];sender_tokens=len(model.loaded_sender_model.tokenizer(build_cpmb_sender_prompt(og['question'],og['context']),add_special_tokens=False)['input_ids']);assert sender_tokens<=16384
  cp,z=cpmb_predict(cpmb_collate_fn([ds[i]]));ft_full,full_n,full_generated=text_predict(g);ft_oracle,oracle_n,oracle_generated=text_predict(og)
  conditions={'CPMB_full':metrics(baseline[i]['prediction'],g),'CPMB_oracle_support':metrics(cp,g),'FullText_full':metrics(ft_full,g),'FullText_oracle_support':metrics(ft_oracle,g)};assert abs(conditions['CPMB_full']['f1']-baseline[i]['f1'])<1e-10
  row={'id':g['id'],'source_id':g['metadata']['source_id'],'support_paragraph_count':og['metadata']['oracle_support_count'],'component_ids':g['metadata']['component_ids'],'oracle_sender_tokens':sender_tokens,'fulltext_full_prompt_tokens':full_n,'fulltext_oracle_prompt_tokens':oracle_n,'fulltext_full_generated_tokens':full_generated,'fulltext_oracle_generated_tokens':oracle_generated,'packet_shape':list(z.shape),'packet_slot_relative_std':float((z[0].float()-z[0].float().mean(0)).square().mean().sqrt()/z[0].float().square().mean().sqrt().clamp_min(1e-12)),'conditions':conditions,'elapsed_seconds':time.time()-begin};rows.append(row)
  with (r/'predictions.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if (i+1)%10==0 or i+1==240:
   elapsed=time.time()-started;progress={'completed':i+1,'total':240,'seconds':elapsed,'estimated_remaining_seconds':elapsed/(i+1)*(240-i-1),'running_f1':{n:statistics.mean(x['conditions'][n]['f1'] for x in rows) for n in conditions},'updated':time.strftime('%F %T %Z')};save('progress.json',progress);print('PROGRESS',json.dumps(progress),flush=True)
 assert len(rows)==240 and len({x['id'] for x in rows})==240
 summary={n:{'count':240,'f1':statistics.mean(x['conditions'][n]['f1'] for x in rows),'em':statistics.mean(x['conditions'][n]['exact_match'] for x in rows),'firstline_f1':statistics.mean(x['conditions'][n]['firstline_f1'] for x in rows),'mean_output_words':statistics.mean(x['conditions'][n]['output_words'] for x in rows)} for n in rows[0]['conditions']}
 parent=list(range(240))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 owners={}
 for i,x in enumerate(rows):
  for c in x['component_ids']:
   if c in owners:parent[find(i)]=find(owners[c])
   else:owners[c]=i
 groups=collections.defaultdict(list)
 for i in range(240):groups[find(i)].append(i)
 gi=[np.array(v) for v in groups.values()];gains={}
 for name,ref in [('CPMB_oracle_support','CPMB_full'),('FullText_oracle_support','FullText_full'),('CPMB_oracle_support','FullText_oracle_support')]:
  delta=np.array([x['conditions'][name]['f1']-x['conditions'][ref]['f1'] for x in rows]);rng=np.random.default_rng(4203);dist=[]
  for _ in range(10000):
   ix=np.concatenate([gi[j] for j in rng.integers(0,len(gi),size=len(gi))]);dist.append(float(delta[ix].mean()))
  gains[name+'_vs_'+ref]={'f1_gain':float(delta.mean()),'percentile95ci':np.quantile(dist,[.025,.975]).tolist(),'resamples':10000,'seed':4203,'group_count':len(gi),'unit':'connected validation questions sharing official component_ids'}
 report={'results':summary,'paired_gains':gains,'checkpoint':str((r/'checkpoint.pt').resolve()),'checkpoint_step':checkpoint['step'],'packet':[32,256],'count':240,'same_cpmb_answer_full_vs_oracle':sum(x['conditions']['CPMB_full']['prediction']==x['conditions']['CPMB_oracle_support']['prediction'] for x in rows),'oracle_mean_slot_relative_std':statistics.mean(x['packet_slot_relative_std'] for x in rows),'elapsed_seconds':time.time()-started,'protocol':json.loads((r/'protocol.json').read_text()),'scope':'Oracle diagnosis on existing validation, not formal test, no training, no achieved deployable evidence selector. Prompt fixed within each method, different between methods. Removing distractors also changes positions and context lengths.'};save('final_results.json',report);lines=['| Condition | Raw F1 | EM | First-line F1 (secondary) | n |','|---|---:|---:|---:|---:|']
 for n,v in summary.items():lines.append('| %s | %.6f | %.4f | %.6f | %d |'%(n,v['f1'],v['em'],v['firstline_f1'],v['count']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');status('completed');print(json.dumps(report,indent=2),flush=True)
except BaseException:
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
