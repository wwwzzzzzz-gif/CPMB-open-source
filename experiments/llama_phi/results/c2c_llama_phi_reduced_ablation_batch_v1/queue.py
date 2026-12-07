import os,sys,json,subprocess,traceback,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent
PY='/root/autodl-tmp/CPMB_phi/venv/bin/python'
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,obj):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));tmp.replace(path)
def main():
 lock=(R/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (R/'state.json').exists():raise FileExistsError('Queue already started')
 plan=json.loads((R/'plan.json').read_text());stages=[]
 for v in plan['variants']:
  if v['name']=='sender8k':
   for split,cmd in zip(['train','validation'],json.loads((R/'cache_commands.json').read_text())):stages.append(('cache8k_'+split,cmd,R/'variants/sender8k'))
  p=R/'variants'/v['name'];stages.append((v['name'],[PY,str(p/'run.py')],p))
 state={'status':'running','started_at':now(),'pid':os.getpid(),'stage_count':len(stages),'completed':[]};env=dict(os.environ,PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',C2C_PHI_BACKEND='sdpa',C2C_NATIVE_STOPS='1',C2C_GRADIENT_CHECKPOINTING='0')
 try:
  for idx,(name,cmd,cwd) in enumerate(stages):
   state.update({'stage':name,'stage_index':idx+1,'stage_started_at':now(),'working_directory':str(cwd),'log':str(R/(name+'_supervisor.log'))});write(R/'state.json',state)
   with Path(state['log']).open('x') as out:
    child=subprocess.Popen(cmd,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT);state['child_pid']=child.pid;write(R/'state.json',state);ret=child.wait()
   if ret:raise RuntimeError(name+' failed: '+str(ret))
   state['completed'].append({'stage':name,'finished_at':now()});write(R/'state.json',state)
  baseline=json.loads((Path(plan['baseline'])/'final_results.json').read_text());rows=[{'variant':'baseline_rank26','config':{'rank':26,'parameters':3090438,'payload':16384,'max_sender':16384,'train_rows':2590},'results':baseline}]
  for v in plan['variants']:
   result=json.loads((R/'variants'/v['name']/'final_results.json').read_text());assert len(result['rows'])==3 and all(r['n']==200 for r in result['rows']);rows.append({'variant':v['name'],'config':v,'results':result})
  write(R/'final_results.json',{'finished_at':now(),'plan':plan,'rows':rows})
  lines=['# C2C 减配独立对照结果','','所有版本1 epoch、seed42、3个活跃融合层；同一组迁移题。首行评分，另保留完整输出F1。','','| 配置 | 2Wiki 首行F1 | HotpotQA 首行F1 | MuSiQue 首行F1 | Transfer Avg. |','|---|---:|---:|---:|---:|']
  for row in rows:
   result=row['results'];scores={r['dataset']:r['firstline_f1'] for r in result['rows']};lines.append('| '+row['variant']+' | '+' | '.join(format(scores[d],'.6f') for d in ['2Wiki','HotpotQA','MuSiQue'])+' | '+format(result['transfer_average_firstline_f1'],'.6f')+' |')
  (R/'final_results.md').write_text(chr(10).join(lines)+chr(10));state.update({'status':'complete','finished_at':now()});write(R/'state.json',state)
 except BaseException as exc:
  state.update({'status':'failed','failed_at':now(),'error':str(exc)});write(R/'state.json',state);traceback.print_exc();raise
if __name__=='__main__':main()
