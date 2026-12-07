import os,sys,json,subprocess,traceback,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def save(s):(R/'state.json').write_text(json.dumps(s,indent=2))
def main():
 lock=(R/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);state={'status':'running','started_at':now(),'pid':os.getpid(),'completed':[]};save(state);results=[]
 try:
  for ds in ['ARC-C','MMLU-R-Aux']:
   state.update({'dataset':ds,'stage_started_at':now()});save(state)
   with (R/(ds+'.log')).open('x') as out:
    p=subprocess.Popen(['/root/autodl-tmp/CPMB_phi/venv/bin/python','-u',str(R/'evaluate.py'),ds],cwd=R,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1'));state['child_pid']=p.pid;save(state);ret=p.wait()
   if ret:raise RuntimeError(ds+' failed '+str(ret))
   results.append(json.loads((R/ds/'summary.json').read_text()));state['completed'].append(ds);save(state)
  (R/'final_results.json').write_text(json.dumps({'finished_at':now(),'rows':results},indent=2));lines=['# C2C MCQA机制对照与统一选项评分','','| Dataset | Normal C2C | Fusion disabled | Mismatched sender fact | Full-Text |','|---|---:|---:|---:|---:|']
  for row in results:lines.append('| '+row['dataset']+' | '+' | '.join(format(row['conditions'][c]['accuracy'],'.6f') for c in ['normal','disabled','mismatched_fact','full_text'])+' |')
  (R/'final_results.md').write_text(chr(10).join(lines)+chr(10));state.update({'status':'complete','finished_at':now()});save(state)
 except BaseException as exc:state.update({'status':'failed','error':str(exc),'failed_at':now()});save(state);traceback.print_exc();raise
if __name__=='__main__':main()
