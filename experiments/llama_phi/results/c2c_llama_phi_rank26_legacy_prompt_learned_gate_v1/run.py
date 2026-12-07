import os,sys,json,subprocess,traceback,fcntl,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'))
from cpmb.eval.metrics import compute_token_f1,compute_exact_match

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));temp.replace(path)
def score(stage):
 folder=Path(stage['folder']);ds=stage['dataset'];preds=[json.loads(l) for l in (folder/'predictions.jsonl').read_text().splitlines() if l.strip()];refs={str(x['id']):x for x in [json.loads(l) for l in (R/'data'/ds/'test.jsonl').read_text().splitlines() if l.strip()]};seen=set();rows=[]
 for x in preds:
  ident=str(x['id']);assert ident in refs and ident not in seen;seen.add(ident);ref=refs[ident];gold=ref.get('answers') or [ref['answer']];raw=x['raw_prediction'];first=raw.strip().splitlines()[0] if raw.strip() else ''
  rows.append({'id':ident,'gold_answers':gold,'raw_prediction':raw,'firstline':first,'firstline_f1':max(compute_token_f1(first,g) for g in gold),'raw_f1':max(compute_token_f1(raw,g) for g in gold),'firstline_EM':max(compute_exact_match(first,g) for g in gold)})
 assert len(rows)==len(refs)==200 and seen==set(refs)
 native=json.loads((folder/'summary.native.json').read_text());assert native['c2c_config']['force_gate']==stage['gate'] and native['c2c_config']['disable_fusion']==False
 (folder/'predictions.scored.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+chr(10) for row in rows))
 summary={'dataset':ds,'force_gate':stage['gate'],'n':200,'firstline_f1':sum(x['firstline_f1'] for x in rows)/200,'raw_f1':sum(x['raw_f1'] for x in rows)/200,'firstline_EM':sum(x['firstline_EM'] for x in rows)/200};write(folder/'summary.json',summary);return summary

def main():
 lock=(R/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (R/'state.json').exists():
  previous=json.loads((R/'state.json').read_text());assert previous['status']=='failed', 'Queue is not in failed state'
 plan=json.loads((R/'plan.json').read_text());assert hashlib.sha256(Path(plan['checkpoint']).read_bytes()).hexdigest()==plan['checkpoint_sha256'];state={'status':'running','started_at':now(),'pid':os.getpid(),'completed':[],'stage_count':len(plan['stages'])};results=[];env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',C2C_PHI_BACKEND='sdpa',C2C_NATIVE_STOPS='1')
 try:
  for index,stage in enumerate(plan['stages']):
   if (Path(stage['folder'])/'summary.native.json').exists():
    results.append(score(stage));state['completed'].append({'stage':stage['tag']+'_'+stage['dataset'],'finished_at':now(),'reused_existing_predictions':True});write(R/'state.json',state);continue
   name=stage['tag']+'_'+stage['dataset'];log=R/(name+'.log');state.update({'stage':name,'stage_index':index+1,'stage_started_at':now(),'log':str(log),'folder':stage['folder']});write(R/'state.json',state)
   with log.open('x') as out:
    child=subprocess.Popen(stage['command'],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT);state['child_pid']=child.pid;write(R/'state.json',state);ret=child.wait()
   if ret:raise RuntimeError(name+' failed with '+str(ret))
   results.append(score(stage));state['completed'].append({'stage':name,'finished_at':now()});write(R/'state.json',state)
  assert hashlib.sha256(Path(plan['checkpoint']).read_bytes()).hexdigest()==plan['checkpoint_sha256']
  write(R/'final_results.json',{'finished_at':now(),'checkpoint':plan['checkpoint'],'fuser_rank':26,'rows':results})
  lines=['# C2C rank26 旧提示词与学习门控对照','','| K/V门控 | 2Wiki首行F1 | HotpotQA首行F1 | MuSiQue首行F1 | 平均F1 |','|---|---:|---:|---:|---:|']
  for gate in [None]:
   subset=[x for x in results if x['force_gate']==gate];scores={x['dataset']:x['firstline_f1'] for x in subset};lines.append('| '+str(gate)+' | '+' | '.join(format(scores[d],'.6f') for d in ['2Wiki','HotpotQA','MuSiQue'])+' | '+format(sum(scores.values())/3,'.6f')+' |')
  (R/'final_results.md').write_text(chr(10).join(lines)+chr(10));state.update({'status':'complete','finished_at':now()});write(R/'state.json',state)
 except BaseException as exc:
  state.update({'status':'failed','failed_at':now(),'error':str(exc)});write(R/'state.json',state);traceback.print_exc();raise
if __name__=='__main__':main()
