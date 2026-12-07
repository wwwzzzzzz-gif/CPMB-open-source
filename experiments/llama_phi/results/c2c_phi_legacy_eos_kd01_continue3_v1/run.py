import os,sys,json,subprocess,time,traceback
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'src'))
from cpmb.eval.metrics import compute_token_f1,compute_exact_match

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(payload,indent=2,ensure_ascii=False));temp.replace(path)
def score(ds):
 folder=P/'eval'/ds;rows=[json.loads(l) for l in (folder/'predictions.jsonl').read_text().splitlines() if l.strip()];refs={str(r['id']):r for r in [json.loads(l) for l in (P/'data'/ds/'test.jsonl').read_text().splitlines() if l.strip()]};seen=set();records=[]
 for r in rows:
  ident=str(r['id']);assert ident in refs and ident not in seen;seen.add(ident);ref=refs[ident];aliases=ref.get('answers') or [ref['answer']];raw=r['raw_prediction'];first=raw.strip().splitlines()[0] if raw.strip() else ''
  records.append({'id':ident,'gold_answers':aliases,'raw_prediction':raw,'firstline':first,'raw_f1':max(compute_token_f1(raw,a) for a in aliases),'firstline_f1':max(compute_token_f1(first,a) for a in aliases),'firstline_EM':max(compute_exact_match(first,a) for a in aliases)})
 assert len(records)==len(refs)==200 and seen==set(refs)
 (folder/'predictions.scored.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+chr(10) for r in records))
 result={'dataset':ds,'n':len(records),'raw_f1':sum(r['raw_f1'] for r in records)/len(records),'firstline_f1':sum(r['firstline_f1'] for r in records)/len(records),'firstline_EM':sum(r['firstline_EM'] for r in records)/len(records)};write(folder/'summary.json',result);return result

def main():
 command=json.loads((P/'commands.json').read_text());stages=[('train_3epochs',command['train'])]+[(ds,cmd) for ds,cmd in command['evals'].items()];state={'status':'running','started_at':now(),'pid':os.getpid(),'completed':[]};env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',C2C_PHI_BACKEND='sdpa',C2C_NATIVE_STOPS='1',C2C_GRADIENT_CHECKPOINTING='0');results=[]
 try:
  for name,cmd in stages:
   if name=='train_3epochs':
    saved=json.loads((P/'checkpoint/train_summary.json').read_text());assert saved['epochs']==3 and (P/'checkpoint/checkpoint_best.pt').exists();state['completed'].append({'stage':name,'reused_completed_training':True});write(P/'state.json',state);continue
   log=P/(name+'.log');state.update({'stage':name,'stage_started_at':now(),'log':str(log)});write(P/'state.json',state)
   with log.open('x') as out:
    stage_env=dict(env,C2C_CONTINUE_TRAIN='1' if name=='train_3epochs' else '0');proc=subprocess.Popen(cmd,cwd=P,env=stage_env,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);state['child_pid']=proc.pid;write(P/'state.json',state);ret=proc.wait()
   if ret:raise RuntimeError(name+' failed: '+str(ret))
   if name=='train_3epochs':
    training=json.loads((P/'checkpoint/train_summary.json').read_text());assert training['parameter_summary']['c2c_trainable_parameters']==3090438;assert training['epochs']==3;assert training['c2c_config']['fuser_type']=='legacy_low_rank'
   else:results.append(score(name))
   state['completed'].append({'stage':name,'finished_at':now()});write(P/'state.json',state)
  summary={'model_pair':'Llama -> Phi','fuser_rank':26,'trainable_parameters':3090438,'additional_epochs':3,'initial_epochs':1,'kd_weight':0.1,'eos_ce_weight':2.0,'seed':42,'checkpoint':str(P/'checkpoint/checkpoint_best.pt'),'scoring':'first nonempty leading line after strip; max-alias F1; original full-output F1 also retained','rows':results,'transfer_average_firstline_f1':sum(r['firstline_f1'] for r in results)/3,'finished_at':now()};write(P/'final_results.json',summary)
  lines=['# C2C rank26 Qasper 1 epoch迁移结果','','| Dataset | N | Full-output F1 | First-line F1 |','|---|---:|---:|---:|']+['| '+r['dataset']+' | '+str(r['n'])+' | '+format(r['raw_f1'],'.6f')+' | '+format(r['firstline_f1'],'.6f')+' |' for r in results];(P/'final_results.md').write_text(chr(10).join(lines)+chr(10));state.update({'status':'complete','finished_at':now()});write(P/'state.json',state)
 except BaseException as exc:
  state.update({'status':'failed','error':str(exc),'failed_at':now()});write(P/'state.json',state);traceback.print_exc();raise
if __name__=='__main__':main()
