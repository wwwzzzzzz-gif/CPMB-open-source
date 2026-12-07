import os,sys,json,subprocess,traceback,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent;PY='/root/autodl-tmp/CPMB_phi/venv/bin/python'
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,value):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False));tmp.replace(path)
def main():
 lock=(R/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 previous=json.loads((R/'state.json').read_text());assert previous['status']=='failed';completed_names={x['stage'] for x in previous['completed']}
 stages=[]
 for ds in ['ARC-C','MMLU-R-Aux']:
  stages += [(ds+'_teacher_cache',[PY,'-u',str(R/'teacher.py'),ds],R),(ds+'_pilot',[PY,'-u',str(R/'pilot.py'),ds],R)]
  for method in ['baseline','normalize','lexical_positions','option_kd']:
   job=R/'jobs'/ds/method;script=str(job/'task_runner.py');cfg=str(job/'config.json')
   stages += [(ds+'_'+method+'_train',[PY,'-u',script,'--config',cfg,'--mode','train'],job),(ds+'_'+method+'_test',[PY,'-u',script,'--config',cfg,'--mode','eval','--checkpoint',str(job/'runs'/ds/'checkpoint_best.pt')],job)]
 state={'status':'running','started_at':now(),'pid':os.getpid(),'stage_count':len(stages),'completed':previous['completed']};env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1');(R/'logs').mkdir(exist_ok=True)
 try:
  for index,(name,cmd,cwd) in enumerate(stages):
   if name in completed_names:continue
   log=R/'logs'/(str(index+1).zfill(2)+'_'+name+'.log');state.update({'stage':name,'stage_index':index+1,'stage_started_at':now(),'log':str(log),'working_directory':str(cwd)});write(R/'state.json',state)
   with log.open('x') as out:
    child=subprocess.Popen(cmd,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT);state['child_pid']=child.pid;write(R/'state.json',state);ret=child.wait()
   if ret:raise RuntimeError(name+' failed '+str(ret))
   if name.endswith('_pilot'):
    ds=name[:-len('_pilot')];assert json.loads((R/'checks'/(ds+'_pilot.json')).read_text())['passed']
   state['completed'].append({'stage':name,'finished_at':now()});write(R/'state.json',state)
  rows=[]
  for ds in ['ARC-C','MMLU-R-Aux']:
   baseline=None
   for method in ['baseline','normalize','lexical_positions','option_kd']:
    folder=R/'jobs'/ds/method/'runs'/ds;summary=json.loads((folder/'formal/summary.json').read_text());preds=[json.loads(l) for l in (folder/'formal/predictions.jsonl').read_text().splitlines() if l.strip()];assert len(preds)==summary['total']==(1172 if ds=='ARC-C' else 1079)
    row={'dataset':ds,'method':method,'summary':summary,'path':str(folder),'training':json.loads((folder/'training_complete.json').read_text())}
    if method=='baseline':baseline=preds
    else:
     assert [x['id'] for x in baseline]==[x['id'] for x in preds];row['vs_matched_baseline']={'corrected':sum(x['correct'] and not y['correct'] for x,y in zip(preds,baseline)),'spoiled':sum(not x['correct'] and y['correct'] for x,y in zip(preds,baseline)),'changed':sum(x['prediction']!=y['prediction'] for x,y in zip(preds,baseline))}
    rows.append(row)
  write(R/'final_results.json',{'finished_at':now(),'rows':rows,'teacher_statistics':{ds:json.loads((R/'teacher'/ds/'summary.json').read_text()) for ds in ['ARC-C','MMLU-R-Aux']}})
  lines=['# C2C MCQA三项独立改进实验','','| Dataset | Configuration | Test accuracy | Correct / N |','|---|---|---:|---:|']
  for row in rows:
   s=row['summary'];lines.append('| '+row['dataset']+' | '+row['method']+' | '+format(s['accuracy'],'.6f')+' | '+str(s['correct'])+' / '+str(s['total'])+' |')
  (R/'final_results.md').write_text(chr(10).join(lines)+chr(10));state.update({'status':'complete','finished_at':now()});write(R/'state.json',state)
 except BaseException as exc:
  state.update({'status':'failed','failed_at':now(),'error':str(exc)});write(R/'state.json',state);traceback.print_exc();raise
if __name__=='__main__':main()
