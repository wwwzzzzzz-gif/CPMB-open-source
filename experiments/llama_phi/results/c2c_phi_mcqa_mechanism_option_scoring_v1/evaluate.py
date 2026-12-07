import os,sys,json,hashlib,random,math,traceback,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent;S=R.parent/'c2c_llama_phi_preparation_v1';sys.path.insert(0,str(R/'src'));os.environ['C2C_PHI_BACKEND']='eager';os.environ['C2C_NATIVE_STOPS']='0'
import phi_c2c_compat as compat
import torch
import cpmb.models.c2c_factprefix_model as core
from cpmb.data.train_dataset import CPMBTrainDataset
from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)
def sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def main(ds):
 torch.manual_seed(42);torch.cuda.manual_seed_all(42);folder=R/ds;folder.mkdir(exist_ok=False)
 cfg=json.loads((R/'configs'/(ds+'.json')).read_text());samples=CPMBTrainDataset(R/'data'/ds/'test.jsonl').samples;n=len(samples)
 original_fact=core.sample_fact_text;facts=[original_fact(s) for s in samples];order=list(range(n));rng=random.Random(42)
 for attempt in range(10000):
  rng.shuffle(order)
  if all(i!=j and facts[i]!=facts[j] for i,j in enumerate(order)):break
 else:raise RuntimeError('Could not construct distinct mismatched facts')
 mapping={s.id:order[i] for i,s in enumerate(samples)}
 write(folder/'mismatch_mapping.json',{'seed':42,'condition':'replace sender fact with another sample fact; keep current question/options/receiver prompt','rows':[{'id':s.id,'donor_id':samples[order[i]].id,'original_fact_sha256':sha(facts[i]),'donor_fact_sha256':sha(facts[order[i]]),'receiver_prompt_sha256':sha(core.build_c2c_receiver_prompt(s))} for i,s in enumerate(samples)]})
 checkpoint=S/'runs'/ds/'checkpoint_best.pt'
 model=core.C2CFactPrefixModel(sender_model_name_or_path=cfg['models']['sender'],receiver_model_name_or_path=cfg['models']['receiver'],device='cuda',sender_layer_indices=cfg['sender_layers'],receiver_layer_indices=cfg['receiver_layers'],fuser_rank=cfg['fuser_rank'],max_seq_len=cfg['max_sender_input_length'],c2c_target_comm_bytes_bf16=cfg['target_bf16_payload_bytes'],cpmb_slots=cfg['cpmb_slots'],cpmb_latent_dim=cfg['latent_dim'],sender_sees_receiver_text=True,torch_dtype_name=cfg['torch_dtype'])
 model.load_trainable_checkpoint(checkpoint);model.eval();conditions=['normal','disabled','mismatched_fact','full_text'];records={c:[] for c in conditions};progress={'status':'running','dataset':ds,'started_at':now(),'pid':os.getpid(),'done':0,'total':n,'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()};write(folder/'state.json',progress)
 def plain(prompt,labels):return compute_causal_lm_option_logprobs(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[prompt],max_input_length=cfg['max_sender_input_length'],option_labels=labels)
 try:
  with (folder/'predictions.jsonl').open('x') as out,torch.no_grad():
   for i,sample in enumerate(samples):
    labels=[x['label'] for x in sample.choices];gold=sample.answer.strip().upper();assert gold in labels;prompt=core.build_c2c_receiver_prompt(sample);tokenizer=model.loaded_receiver_model.tokenizer
    if i<3:
     prefix=tokenizer(prompt)['input_ids']
     for label in labels:
      full=tokenizer(prompt+label)['input_ids'];assert full[:len(prefix)]==prefix and len(full)>len(prefix), 'Unstable option scoring boundary'
    row={'id':sample.id,'gold':gold,'labels':labels,'receiver_prompt_sha256':sha(prompt),'mismatch_donor_id':samples[order[i]].id,'conditions':{}}
    for condition in conditions:
     model.disable_fusion=condition=='disabled';core.sample_fact_text=(lambda target: facts[mapping[target.id]]) if condition=='mismatched_fact' else original_fact
     if condition=='full_text':scores=plain(build_openbookqa_text_comm_prompt(sample),labels);metrics=None
     else:
      result=model.compute_option_scores([sample],option_labels=labels);scores=result.option_scores;metrics=result.metrics
     assert torch.isfinite(scores).all();values=scores[0].float().cpu().tolist();pred=labels[max(range(len(values)),key=values.__getitem__)]
     if condition=='disabled' and i<3:
      reference=plain(prompt,labels);error=float((reference-scores).abs().max());assert error==0, ('Disabled fusion not equivalent to plain Phi',error)
     entry={'prediction':pred,'correct':pred==gold,'option_scores':dict(zip(labels,values))};row['conditions'][condition]=entry;records[condition].append(entry)
    assert core.build_c2c_receiver_prompt(sample)==prompt;out.write(json.dumps(row,ensure_ascii=False)+chr(10));out.flush()
    if (i+1)%25==0 or i+1==n:
     progress.update({'done':i+1,'updated_at':now()});write(folder/'state.json',progress);print(ds,i+1,'/',n,flush=True)
  assert all(len(rows)==n for rows in records.values())
  results={c:{'correct':sum(x['correct'] for x in rows),'n':n,'accuracy':sum(x['correct'] for x in rows)/n} for c,rows in records.items()};pairs={}
  for c in ['normal','mismatched_fact','full_text']:
   a=records[c];off=records['disabled'];good=sum(x['correct'] and not y['correct'] for x,y in zip(a,off));bad=sum(not x['correct'] and y['correct'] for x,y in zip(a,off));discordant=good+bad;pval=min(1.,2*sum(math.comb(discordant,k) for k in range(min(good,bad)+1))/2**discordant) if discordant else 1.
   pairs[c+'_vs_disabled']={'corrected':good,'spoiled':bad,'answer_changed':sum(x['prediction']!=y['prediction'] for x,y in zip(a,off)),'accuracy_difference':(good-bad)/n,'mcnemar_exact_unadjusted_p':pval}
  old=json.loads((S/'runs'/ds/'formal/summary.json').read_text());summary={'dataset':ds,'n':n,'scoring':'same conditional option log-probability, labels and answer boundary across all4conditions','conditions':results,'paired':pairs,'previous_C2C_result':old,'checkpoint':str(checkpoint),'mismatch_interpretation':'sender-fact substitution, not a cross-question KV-cache swap','finished_at':now()};write(folder/'summary.json',summary);progress.update({'status':'complete','finished_at':now()});write(folder/'state.json',progress);compat.save_audit(ds+'_mechanism')
 except BaseException as exc:
  progress.update({'status':'failed','error':str(exc),'failed_at':now()});write(folder/'state.json',progress);raise
 finally:core.sample_fact_text=original_fact
if __name__=='__main__':main(sys.argv[1])
