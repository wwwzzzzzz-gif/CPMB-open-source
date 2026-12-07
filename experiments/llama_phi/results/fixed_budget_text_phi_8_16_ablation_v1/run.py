import json,time,os,re,traceback,importlib,hashlib,statistics,sys
from pathlib import Path
import torch
from cpmb.eval.model_wrappers import load_causal_lm
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from cpmb.data.input_builders import build_openbookqa_text_comm_prompt_from_fields
from cpmb.eval.metrics import score_prediction
from selector import select_fixed_budget_text,receiver_token_count
from arc_labels import parse_prediction
r=Path(__file__).resolve().parent;protocol=json.loads((r/'protocol.json').read_text());tasks=protocol['tasks'];loaded=None;started=time.time();completed={};bench={}
def save(name,x):
 p=r/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)

def status(s):(r/'status').write_text(s+'\n');print(time.strftime('%F %T %Z'),s,flush=True)

def backend(t):
 for layer in loaded.model.model.layers:layer.self_attn.__class__=phi.Phi3SdpaAttention if t['backend']=='sdpa' else phi.Phi3Attention
 loaded.model.eval()

def source(row,t):
 if t['kind']=='mcqa':return str(row.get('sender_input') or row.get('context') or ('Fact:\n'+str(row.get('fact1') or row.get('fact') or row.get('meta',{}).get('fact1','')))).strip()
 return row['context'].strip()

def render(row,t,text):
 if t['kind']=='mcqa':
  receiver=row.get('receiver_input') or 'Question:\n'+row['question'].strip()+'\n\nChoices:\n'+'\n'.join(c['label']+'. '+c['text'] for c in row['choices']);return build_openbookqa_text_comm_prompt_from_fields(receiver_text=receiver,sender_text=text)
 if t['template']=='original_raw_longqa':return 'Question:\n'+row['question'].strip()+'\n\nContext:\n'+text.strip()+'\n\nAnswer:\n'
 user='Answer the question with a short answer only. Do not explain or repeat the question.\n\nQuestion:\n'+row['question'].strip()+'\n\nContext:\n'+text.strip();return loaded.tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)

def predict(row,t,text):
 prompt=render(row,t,text);tok=loaded.tokenizer;special=t['template']!='existing_native_chat_short_answer';enc=tok(prompt,add_special_tokens=special,return_tensors='pt');n=enc['input_ids'].shape[1];assert n<=(1024 if t['kind']=='mcqa' and t['scoring']=='generate' else 2048 if t['kind']=='mcqa' else 32768);enc={k:v.to(loaded.device) for k,v in enc.items()};scores=None
 if t['scoring']=='option_logprob':
  labels=[c['label'] for c in row['choices']];ss=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=tok,device=loaded.device,prompts=[prompt],max_input_length=2048,option_labels=labels)[0];assert torch.isfinite(ss).all();scores=dict(zip(labels,ss.float().cpu().tolist()));pred=max(scores,key=scores.get);raw=''
 else:
  stops=tok.eos_token_id if t['kind']=='mcqa' else [32007,32001,32000]
  with torch.no_grad():out=loaded.model.generate(**enc,max_new_tokens=t['max_new_tokens'],do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=stops)
  raw=tok.decode(out[0][n:],skip_special_tokens=True).strip()
  if t['kind']=='mcqa':
   if t['name']=='ARC-C':pred=parse_prediction(raw,set(c['label'] for c in row['choices']))
   else:
    match=re.search(r'\b([ABCD])\b',raw) or re.search(r'\b([abcd])\b',raw);pred=match.group(1).upper() if match else ''
  else:pred=raw
 return {'prediction':pred,'raw_output':raw,'option_logprobs':scores,'prompt':prompt,'prompt_token_count':n,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}

def evaluate(row,t):
 begin=time.time();src=source(row,t);query=row['question']
 if t['kind']=='mcqa':query+='\n'+'\n'.join(c['text'] for c in row['choices'])
 selection=select_fixed_budget_text(source_text=src,query_text=query,tokenizer=loaded.tokenizer,budget=t['budget'],k1=1.2,b=.75);info=selection.to_dict();text=selection.selected_text;assert receiver_token_count(loaded.tokenizer,text)<=t['budget'];out=predict(row,t,text);out.update(id=row['id'],dataset=t['name'],selected_text=text,selection=info,source_sha256=hashlib.sha256(src.encode()).hexdigest(),elapsed_seconds=time.time()-begin)
 if t['kind']=='mcqa':out.update(gold=row['answer'].strip().upper(),pred=out['prediction'],correct=out['prediction']==row['answer'].strip().upper())
 else:
  answers=row.get('answers') or [row['answer']];assert all(isinstance(a,str) for a in answers);ms=[score_prediction(out['prediction'],a) for a in answers];out.update(gold_answer=row['answer'],answers=answers,f1=max(x.f1 for x in ms),exact_match=max(x.exact_match for x in ms),single_answer_f1=score_prediction(out['prediction'],row['answer']).f1)
 return out

def summary(t,rows):
 obj={'dataset':t['name'],'count':len(rows),'expected_count':t['count'],'budget':t['budget'],'metric':'accuracy' if t['kind']=='mcqa' else 'F1','mean_payload_tokens':statistics.mean(x['selection']['selected_receiver_tokens'] for x in rows),'max_payload_tokens':max(x['selection']['selected_receiver_tokens'] for x in rows),'mean_payload_utf8_bytes':statistics.mean(x['selection']['selected_utf8_bytes'] for x in rows),'full_message_fit_count':sum(x['selection']['full_message_fit'] for x in rows),'raw_predictions_path':str(r/t['name']/'predictions.jsonl'),'protocol':t}
 if t['kind']=='mcqa':obj.update(correct=sum(x['correct'] for x in rows),accuracy=statistics.mean(x['correct'] for x in rows),invalid=sum(not x['pred'] for x in rows))
 else:obj.update(f1=statistics.mean(x['f1'] for x in rows),exact_match=statistics.mean(x['exact_match'] for x in rows))
 return obj

import numpy as np,math,subprocess
old=r.parent/'fixed_budget_text_phi_sequential_v1'
try:
 torch.manual_seed(42);torch.cuda.manual_seed_all(42);status('waiting_for_gpu')
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<18000:time.sleep(10)
 status('loading_Phi_once');loaded=load_causal_lm(protocol['model'],device='cuda');loaded.model.eval();phi=importlib.import_module(type(loaded.model).__module__);assert all(type(l.self_attn).__name__=='Phi3Attention' for l in loaded.model.model.layers)
 save('environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'dtype':str(next(loaded.model.parameters()).dtype),'seed':42,'pid':os.getpid(),'model':protocol['model'],'tokenizer_sha256':hashlib.sha256((Path(protocol['model'])/'tokenizer.json').read_bytes()).hexdigest()})
 checks=[];datasets={}
 for t in tasks:
  backend(t);data=[json.loads(l) for l in Path(t['path']).read_text().splitlines()];reference=[json.loads(l) for l in (old/t['name']/'predictions.jsonl').read_text().splitlines()];assert len(data)==t['count'] and [x['id'] for x in data]==[x['id'] for x in reference];datasets[t['name']]=data;status('reproduce_original_'+t['name'])
  for i in range(4):
   x=evaluate(data[i],t);prior=reference[i];assert x['pred']==prior['pred'] and x['raw_output']==prior['raw_output'],'Original inference reproduction failed';assert x['selected_text']==prior['selected_text'];checks.append({'dataset':t['name'],'id':x['id'],'same_original_budget_prediction_and_raw_output':True,'same_original_selected_text':True})
 save('reproduction_checks.json',checks);allrows={};done=0
 for t0 in tasks:
  data=datasets[t0['name']];allrows[t0['name']]={}
  for budget in [8,16]:
   t=dict(t0,budget=budget);name=t['name'];key=name+'_B'+str(budget);status('evaluating_'+key);d=r/name/('B'+str(budget));d.mkdir(parents=True);rows=[];begin=time.time()
   with (d/'predictions.jsonl').open('x') as f:
    for i,row in enumerate(data):
     x=evaluate(row,t);assert x['selection']['selected_receiver_tokens']<=budget;f.write(json.dumps(x)+'\n');f.flush();rows.append(x)
     if (i+1)%25==0 or i+1==len(data):
      elapsed=time.time()-begin;progress={'dataset':name,'budget':budget,'condition_completed':i+1,'condition_total':len(data),'overall_completed':done+i+1,'overall_total':protocol['total_new_evaluations'],'condition_seconds':elapsed,'seconds_per_example':elapsed/(i+1),'updated':time.strftime('%F %T %Z')};save('progress.json',progress);print('PROGRESS',json.dumps(progress),flush=True)
   assert len(rows)==t['count'] and [x['id'] for x in rows]==[x['id'] for x in data] and len({x['id'] for x in rows})==len(rows);result=summary(t,rows);result['raw_predictions_path']=str(d/'predictions.jsonl');result['source_messages_changed_count']=sum(not x['selection']['full_message_fit'] for x in rows);save(name+'/B'+str(budget)+'/summary.json',result);completed[key]=result;save('completed_results.json',completed);allrows[name][budget]=rows;done+=len(rows);print('COMPLETED',key,result['correct'],result['accuracy'],flush=True)
 assert done==5502;status('verifying_and_comparing');table={};comparisons={};raw_p=[]
 for t in tasks:
  name=t['name'];data=datasets[name];full=[json.loads(l) for l in Path(t['reference']).read_text().splitlines()];oldrows=[json.loads(l) for l in (old/name/'predictions.jsonl').read_text().splitlines()];assert [x['id'] for x in full]==[x['id'] for x in data];golds=[x['answer'].strip().upper() for x in data];assert all(x['gold']==g for x,g in zip(full,golds));base_correct=[int(x['pred']==g) for x,g in zip(full,golds)];table[name]={'count':len(data),'Full_Text':{'correct':sum(base_correct),'accuracy':statistics.mean(base_correct)},'original_budget':{'budget':t['budget'],'correct':sum(x['pred']==g for x,g in zip(oldrows,golds)),'accuracy':statistics.mean(x['pred']==g for x,g in zip(oldrows,golds))}}
  for budget in [8,16]:
   rows=allrows[name][budget];assert all(x['gold']==g and x['correct']==(x['pred']==g) for x,g in zip(rows,golds));assert all(receiver_token_count(loaded.tokenizer,x['selected_text'])==x['selection']['selected_receiver_tokens']<=budget for x in rows);scores=np.array([int(x['pred']==g) for x,g in zip(rows,golds)]);delta=scores-np.array(base_correct);rng=np.random.default_rng(4211);boot=delta[rng.integers(0,len(rows),size=(10000,len(rows)))].mean(1);fixed=int((delta>0).sum());harmed=int((delta<0).sum());n=fixed+harmed;p=1. if n==0 else min(1.,2*math.fsum(math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)-n*math.log(2)) for k in range(min(fixed,harmed)+1)));key=name+'_B'+str(budget);comparisons[key]={'accuracy_gain_vs_FullText':float(delta.mean()),'percentile95ci':np.quantile(boot,[.025,.975]).tolist(),'resamples':10000,'seed':4211,'fixed':fixed,'harmed':harmed,'changed_predictions':sum(x['pred']!=y['pred'] for x,y in zip(rows,full)),'mcnemar_two_sided_p':p};raw_p.append((key,p));s=completed[key];table[name]['B'+str(budget)]={k:s[k] for k in ['correct','accuracy','source_messages_changed_count','mean_payload_tokens','full_message_fit_count','max_payload_tokens']}
  rows8=allrows[name][8];rows16=allrows[name][16];table[name]['B16_vs_B8_net_correct']=sum(x['correct'] for x in rows16)-sum(x['correct'] for x in rows8)
 previous=0.
 for i,(key,p) in enumerate(sorted(raw_p,key=lambda x:x[1])):adjusted=min(1.,max(previous,(len(raw_p)-i)*p));comparisons[key]['mcnemar_holm_adjusted_p_6comparisons']=adjusted;previous=adjusted
 for t in tasks:assert hashlib.sha256(Path(t['path']).read_bytes()).hexdigest()==t['sha256']
 report={'results':table,'paired_comparisons':comparisons,'count':5502,'all_samples_unique_and_covered':True,'reproduced_original_budget_predictions':len(checks),'elapsed_seconds':time.time()-started,'protocol':protocol,'scope':'All6prespecified8/16token text ablation results. Same frozen Phi and original templates/scorers as old32/64baseline. Original Full-Text and32/64artifacts unchanged. Accuracy, not F1. Different operating points, not unified equal-byte/latency or unchanged-CPMB equal-slot comparisons.'};save('final_results.json',report);lines=['| Dataset | n | Full-Text | Original32/64 | 8tokens | 16tokens |','|---|---:|---:|---:|---:|---:|']
 for name,x in table.items():lines.append('| %s | %d | %.4f | %.4f | %.4f | %.4f |'%(name,x['count'],x['Full_Text']['accuracy'],x['original_budget']['accuracy'],x['B8']['accuracy'],x['B16']['accuracy']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');status('completed');print(json.dumps(report,indent=2),flush=True)
except BaseException:
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
