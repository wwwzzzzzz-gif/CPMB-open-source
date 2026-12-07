import json,time,os,re,traceback,importlib,hashlib,statistics,sys
from pathlib import Path
import torch
from cpmb.eval.model_wrappers import load_causal_lm
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from cpmb.data.input_builders import build_openbookqa_text_comm_prompt_from_fields
from cpmb.eval.metrics import score_prediction
from selector import select_fixed_budget_text,receiver_token_count
from arc_labels import parse_prediction
r=Path(__file__).resolve().parent;protocol=json.loads((r/'protocol.json').read_text());torch.manual_seed(42);torch.cuda.manual_seed_all(42);tasks=protocol['tasks'];started=time.time();loaded=None;bench={};completed={}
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
try:
 status('waiting_for_model_memory')
 import subprocess
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<18000:time.sleep(15)
 status('loading_Phi_once');loaded=load_causal_lm(protocol['model'],device='cuda');loaded.model.eval();phi=importlib.import_module(type(loaded.model).__module__);assert all(type(l.self_attn).__name__=='Phi3Attention' for l in loaded.model.model.layers);tokenizer_identity={n:hashlib.sha256((Path(protocol['model'])/n).read_bytes()).hexdigest() for n in ['tokenizer.json','tokenizer_config.json','generation_config.json','config.json']};save('environment.json',{'model':protocol['model'],'torch':torch.__version__,'cuda':torch.version.cuda,'dtype':str(next(loaded.model.parameters()).dtype),'tokenizer_files':tokenizer_identity,'pid':os.getpid(),'seed':42})
 # Fixed smoke samples validate all seven paths; no prompt or scoring tuning based on scores.
 pilots={};reference_checks=[]
 for t in tasks:
  status('preflight_'+t['name']);backend(t);data=[json.loads(l) for l in Path(t['path']).read_text().splitlines()];ref=json.loads(Path(t['reference']).read_text().splitlines()[0]);raw=predict(data[0],t,source(data[0],t));expected=ref.get('raw_output',ref.get('prediction','')) if t['scoring']!='option_logprob' else ref['pred'];actual=raw['raw_output'] if t['scoring']!='option_logprob' else raw['prediction'];check={'dataset':t['name'],'uncompressed_prediction_matches_archived':actual==expected,'archived_path':t['reference'],'actual':actual,'expected':expected};reference_checks.append(check);save('uncompressed_reference_checks.json',reference_checks)
  if t['kind']=='mcqa':assert actual==expected,'Uncompressed MCQA reproduction failed: '+t['name']
  # Record long-QA numerical/template reproduction discrepancies explicitly; continue compressed eval with frozen documented template.
  rows=[]
  for row in data[:4]:rows.append(evaluate(row,t))
  pilots[t['name']]=rows;bench[t['name']]={'mean_seconds_per_sample':statistics.mean(x['elapsed_seconds'] for x in rows),'samples':4,'projected_formal_seconds':statistics.mean(x['elapsed_seconds'] for x in rows)*t['count']};d=r/t['name'];d.mkdir();(d/'pilot.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));save('benchmarks.json',bench)
 status('preflight_passed');save('preflight_passed.json',{'all7_selection_and_inference_paths_passed':True,'mcqa_original_uncompressed_predictions_reproduced':True,'longqa_reference_checks':reference_checks[3:],'estimated_formal_seconds':sum(x['projected_formal_seconds'] for x in bench.values()),'completed':time.time()})
 for ti,t in enumerate(tasks):
  status('running_'+t['name']);backend(t);d=r/t['name'];data=[json.loads(l) for l in Path(t['path']).read_text().splitlines()];rows=[];dsstart=time.time();assert len(data)==t['count'];out=d/'predictions.jsonl'
  with out.open('x') as f:
   for i,row in enumerate(data):
    value=pilots[t['name']][i] if i<4 else evaluate(row,t);f.write(json.dumps(value)+'\n');f.flush();rows.append(value)
    if (i+1)%10==0 or i+1==len(data):
     remaining=sum(x['projected_formal_seconds'] for name,x in bench.items() if name not in completed and name!=t['name'])+(len(data)-i-1)*bench[t['name']]['mean_seconds_per_sample'];progress={'dataset':t['name'],'dataset_completed':i+1,'dataset_total':len(data),'completed_datasets':list(completed),'overall_completed':sum(x['count'] for x in completed.values())+i+1,'overall_total':4802,'dataset_seconds':time.time()-dsstart,'estimated_remaining_seconds_from_pilot':remaining,'updated':time.strftime('%F %T %Z')};save('progress.json',progress);print('PROGRESS',json.dumps(progress),flush=True)
  assert [x['id'] for x in rows]==[x['id'] for x in data] and len(rows)==len(data);result=summary(t,rows);save(t['name']+'/summary.json',result);completed[t['name']]=result;save('completed_results.json',completed);print('COMPLETED_DATASET',json.dumps(result),flush=True)
 transfer=statistics.mean(completed[n]['f1'] for n in ['2Wiki','HotpotQA','MuSiQue']);final={'results':completed,'transfer_average':{'value':transfer,'datasets':['2Wiki','HotpotQA','MuSiQue'],'definition':'unweighted arithmetic mean of three dataset F1 values'},'count':sum(x['count'] for x in completed.values()),'elapsed_seconds':time.time()-started,'protocol':str(r/'protocol.json'),'implementation_origin':protocol['implementation_origin'],'scope':protocol['scope']};assert final['count']==4802;save('final_results.json',final);lines=['| Dataset | Budget | Metric | Score | n |','|---|---:|---|---:|---:|']
 for name,x in completed.items():lines.append('| %s | %d | %s | %.6f | %d |'%(name,x['budget'],x['metric'],x.get('accuracy',x.get('f1')),x['count']))
 lines.append('| Transfer Avg. | — | F1 | %.6f | 3 datasets |'%transfer);(r/'RESULTS.md').write_text('\n'.join(lines)+'\n');status('completed');print(json.dumps(final,indent=2),flush=True)
except BaseException:
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
