import os,sys,json,subprocess,traceback,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path(__file__).resolve().parent
ROOT=Path('/root/autodl-tmp/CPMB_phi');sys.path.insert(0,str(ROOT/'incoming/src'))
from cpmb.eval.metrics import compute_token_f1

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(obj):(P/'state.json').write_text(json.dumps(obj,indent=2))
def main():
 state={'status':'running','started_at':now(),'pid':os.getpid(),'seed':43};write(state)
 try:
  cmd=json.loads((P/'command.json').read_text());env=dict(os.environ,PYTHONPATH=str(ROOT/'incoming/src'),PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
  with (P/'eval.log').open('x') as out:
   child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);state['child_pid']=child.pid;write(state);ret=child.wait()
  if ret:raise RuntimeError('Full-Text evaluation failed: '+str(ret))
  original=ROOT/'results/hotpotqa_qasper_eos_kd_transfer_chat_v1';data=[json.loads(l) for l in (original/'data.jsonl').read_text().splitlines() if l.strip()];refs={str(r['id']):r for r in data}
  previous=[json.loads(l) for l in (original/'formal/text_comm.jsonl').read_text().splitlines() if l.strip()];current=[json.loads(l) for l in (P/'text_comm.jsonl').read_text().splitlines() if l.strip()];assert len(current)==len(previous)==len(refs)==200;assert [r['id'] for r in previous]==[r['id'] for r in current];raw=[];first=[]
  for row in current:
   ref=refs[str(row['id'])];gold=ref.get('answers') or [ref['answer']];prediction=row['prediction'];line=prediction.strip().splitlines()[0] if prediction.strip() else '';raw.append(max(compute_token_f1(prediction,a) for a in gold));first.append(max(compute_token_f1(line,a) for a in gold))
  summary={'seed':43,'n':200,'full_output_f1':sum(raw)/200,'firstline_f1':sum(first)/200,'seed42_full_output_f1':sum(float(r['f1']) for r in previous)/200,'identical_outputs_to_seed42':sum(x['prediction']==y['prediction'] for x,y in zip(previous,current)),'only_changed_setting':'seed42 ->43; deterministic do_sample=False retained','finished_at':now()};(P/'comparison.json').write_text(json.dumps(summary,indent=2));state.update({'status':'complete','finished_at':now()});write(state)
 except BaseException as exc:
  state.update({'status':'failed','error':str(exc),'failed_at':now()});write(state);traceback.print_exc();raise
if __name__=='__main__':main()
