import os,json,time,subprocess,traceback,statistics,shutil,collections
from pathlib import Path
import numpy as np
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;b=r.parents[1];old=r.parent/'musique_length_matched_v1';py=str(b/'venv/bin/python');base=json.loads((r/'base_args.json').read_text());env=dict(os.environ,PYTHONPATH=str(b/'incoming/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');commands=[]
def save(n,x):(r/n).write_text(json.dumps(x,indent=2)+'\n')
def status(s):(r/'status').write_text(s+'\n');print(time.strftime('%F %T %Z'),s,flush=True)
def waitmem(n=35000):
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<n:time.sleep(15)
def run(cmd,log,gpu=True):
 if gpu:waitmem()
 start=time.time();rec={'cmd':list(map(str,cmd)),'log':str(log),'start':start};commands.append(rec);save('commands.json',commands)
 with log.open('xb') as f:subprocess.run(list(map(str,cmd)),cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
 rec['end']=time.time();rec['seconds']=rec['end']-start;save('commands.json',commands)
def traincmd(name,stage):
 d=r/name;s=d/stage;s.mkdir();smoke=stage=='smoke';nt,nv,ep=(16,4,1) if smoke else (1600,240,3)
 return [py,'-Bu',d/'runtime.py','train']+base+['--experiment_name','musique_intermediate_'+name+'_'+stage,'--train_input_path',r/'smoke_train.jsonl' if smoke else d/'data/train.jsonl','--validation_input_path',d/'data/validation.jsonl','--max_train_samples',nt,'--max_validation_samples',nv,'--train_packet_cache_dir',d/'cache/train','--validation_packet_cache_dir',d/'cache/validation','--train_teacher_cache_dir',d/'teacher_cache','--output_dir',s/'checkpoints','--validation_results_dir',s/'validation','--epochs',ep,'--batch_size',1,'--gradient_accumulation_steps',8,'--ce_weight',1,'--learning_rate',.00002,'--weight_decay',.01,'--kd_weight',.1,'--kd_lambda_start',.1,'--kd_lambda_end',.1,'--kd_temperature',2,'--max_eval_new_tokens',64,'--validate_every_steps',nt,'--checkpoint_every_steps',nt,'--keep_last_n_checkpoints',2]
def verify(name,stage):
 d=r/name;run([py,'-B',d/'verify.py',stage],d/(stage+'.verify.log'),gpu=False)
 for n in ['supervision_audit','sender_audit','fixed_encoder_cache_audit']:
  p=d/('train.'+n+'.json')
  if p.exists():shutil.copy2(p,d/stage/(n+'.json'))
def score(pred,ref,out):
 rows=[json.loads(l) for l in pred.read_text().splitlines()];gold=[json.loads(l) for l in ref.read_text().splitlines()];assert len(rows)==len(gold) and [x['id'] for x in rows]==[x['id'] for x in gold]
 for x,g in zip(rows,gold):
  ans=g.get('answers') or [g['answer']];ms=[score_prediction(x['prediction'],a) for a in ans];x['f1']=max(m.f1 for m in ms);x['exact_match']=max(m.exact_match for m in ms);lines=[l.strip() for l in x['prediction'].splitlines() if l.strip()];x['firstline_f1']=max(score_prediction(lines[0] if lines else '',a).f1 for a in ans)
 out.write_text(''.join(json.dumps(x)+'\n' for x in rows));return {'count':len(rows),'f1':statistics.mean(x['f1'] for x in rows),'em':statistics.mean(x['exact_match'] for x in rows),'firstline_f1':statistics.mean(x['firstline_f1'] for x in rows),'source':str(out)}
try:
 if os.environ.get('CPMB_STEPS_SMOKE_ONLY')=='1':
  for name in ['continuation','intermediate']:
   status('smoke_'+name);run(traincmd(name,'smoke'),r/name/'smoke.log');verify(name,'smoke')
  (r/'smokes_complete').write_text('passed\n');status('smokes_passed');raise SystemExit(0)
 assert (r/'smokes_complete').exists();peaks={n:json.loads((r/n/'smoke/sender_audit.json').read_text())['peak_cuda_allocated_GiB'] for n in ['continuation','intermediate']};parallel=sum(peaks.values())+12<79;save('resource_plan.json',{'smoke_peak_GiB':peaks,'reserve_GiB':12,'parallel_training':parallel});assert shutil.disk_usage(b).free>12*1024**3
 if parallel:
  status('parallel_training_both_arms');waitmem(int((sum(peaks.values())+8)*1024));procs={};jobs={}
  for name in ['continuation','intermediate']:
   cmd=traincmd(name,'formal');f=(r/name/'formal.log').open('xb');p=subprocess.Popen(list(map(str,cmd)),cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);f.close();procs[name]=p;jobs[name]={'pid':p.pid,'start':time.time(),'cmd':list(map(str,cmd))};save('training_jobs.json',jobs)
  while any(p.poll() is None for p in procs.values()):
   failed=[n for n,p in procs.items() if p.poll() not in [None,0]]
   if failed:raise RuntimeError('training failed; other job preserved: '+','.join(failed))
   time.sleep(10)
  assert all(p.returncode==0 for p in procs.values())
  for name in procs:verify(name,'formal')
 else:
  for name in ['continuation','intermediate']:status('training_'+name);run(traincmd(name,'formal'),r/name/'formal.log');verify(name,'formal')
 # Confirm the actual shuffled training order, not merely equal nominal seed.
 orders={n:[json.loads(l)['id'] for l in (r/n/'formal/step_supervision.jsonl').read_text().splitlines()] for n in ['continuation','intermediate']};assert orders['continuation']==orders['intermediate'] and len(orders['continuation'])==4800;save('order_verified.json',{'same4800training_ids_in_same_order':True,'minibatches':4800,'optimizer_updates_each':600})
 initial=json.loads((old/'formal/verified.json').read_text())['best_validation_f1'];selection={'initial_validation_f1':initial,'arms':{},'recorded_before_test':time.time(),'rule':'within arm max initial and epoch validation F1, ties retain initial; method ties prefer original then continuation then intermediate; all tests predeclared secondary comparisons'};ranking=[('original',initial)]
 for name in ['continuation','intermediate']:
  x=json.loads((r/name/'formal/verified.json').read_text());use=x['best_validation_f1']>initial;path=r/name/('formal/checkpoints/checkpoint_best.pt' if use else 'initial_checkpoint.pt');(r/name/'selected_checkpoint.pt').symlink_to(path);selection['arms'][name]={'trained_best_validation_f1':x['best_validation_f1'],'selected_validation_f1':max(initial,x['best_validation_f1']),'selected_checkpoint':str(path.resolve()),'selected_new':use,'trained_best_step':x['best_step']};ranking.append((name,max(initial,x['best_validation_f1'])))
 selection['primary_selected_method']=max(ranking,key=lambda x:x[1])[0];save('selection.json',selection)
 for name in ['continuation','intermediate']:
  d=r/name;status('mechanism_'+name);run([py,'-Bu',d/'runtime.py','diagnose'],d/'mechanism.log');diag=json.loads((d/'summary.json').read_text());assert diag['count']==240 and abs(diag['correct_f1']-selection['arms'][name]['selected_validation_f1'])<1e-10
  status('test_'+name);out=d/'test';out.mkdir();run([py,'-Bu',d/'runtime.py','eval']+base+['--test_input_path',d/'data/test.jsonl','--max_samples',200,'--checkpoint_path',d/'selected_checkpoint.pt','--max_new_tokens',64,'--output_path',out/'predictions.jsonl','--summary_output_path',out/'raw_summary.json'],out/'run.log')
 paths={'original':old/'formal/cpmb.jsonl','continuation':r/'continuation/test/predictions.jsonl','intermediate':r/'intermediate/test/predictions.jsonl','No_Comm':r.parent/'musique_qasper_eos_kd_transfer_chat_v1/formal/no_comm.jsonl','Full_Text':r.parent/'musique_qasper_eos_kd_transfer_chat_v1/formal/text_comm.jsonl'};summary={};rows={};out=r/'scored';out.mkdir()
 for name,p in paths.items():
  summary[name]=score(p,old/'data/test.jsonl',out/(name+'.jsonl'));rows[name]=[json.loads(l) for l in (out/(name+'.jsonl')).read_text().splitlines()]
 manifest=json.loads((r.parent/'musique_task_adaptation_v1/data_manifest.json').read_text());groups=collections.defaultdict(list)
 for i,x in enumerate(rows['original']):groups[manifest['test_bootstrap_groups'][x['id']]].append(i)
 gi=[np.array(v) for v in groups.values()];gains={}
 for name,ref in [('intermediate','continuation'),('intermediate','original'),('intermediate','No_Comm'),('continuation','original')]:
  delta=np.array([x['f1']-y['f1'] for x,y in zip(rows[name],rows[ref])]);rng=np.random.default_rng(4203);dist=[]
  for _ in range(10000):
   ix=np.concatenate([gi[j] for j in rng.integers(0,len(gi),size=len(gi))]);dist.append(float(delta[ix].mean()))
  gains[name+'_vs_'+ref]={'f1_gain':float(delta.mean()),'percentile95ci':np.quantile(dist,[.025,.975]).tolist(),'resamples':10000,'seed':4203,'group_count':len(gi)}
 report={'results':summary,'paired_gains':gains,'selection':selection,'training_verified':{n:json.loads((r/n/'formal/verified.json').read_text()) for n in ['continuation','intermediate']},'mechanisms':{n:json.loads((r/n/'summary.json').read_text()) for n in ['continuation','intermediate']},'protocol':json.loads((r/'protocol.json').read_text()),'scope':'Extra3epoch matched-update continuation of original long MuSiQue checkpoint; same packet auxiliary nonfinal subquestions training-only. No intermediate answers at inference. Single-seed exploratory task adaptation, known200test, not Qasper-only transfer.'};save('final_results.json',report);lines=['| Method | F1 | EM | FirstlineF1 secondary | n |','|---|---:|---:|---:|---:|']
 for n,x in summary.items():lines.append('| %s | %.6f | %.4f | %.6f | %d |'%(n,x['f1'],x['em'],x['firstline_f1'],x['count']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');status('completed');print(json.dumps({'results':summary,'paired_gains':gains,'selection':selection},indent=2),flush=True)
except BaseException as e:
 if isinstance(e,SystemExit) and e.code==0:raise
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
