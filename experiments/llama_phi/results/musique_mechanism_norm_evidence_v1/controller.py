import os,json,time,subprocess,traceback,statistics,shutil,collections,hashlib
from pathlib import Path
import numpy as np
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;b=r.parents[1];old=r.parent/'musique_length_matched_v1';py=str(b/'venv/bin/python');base=json.loads((r/'base_args.json').read_text());env=dict(os.environ,PYTHONPATH=str(b/'incoming/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');commands=[]
def save(p,x):(r/p).write_text(json.dumps(x,indent=2)+'\n')
def status(s):(r/'status').write_text(s+'\n');print(time.strftime('%F %T %Z'),s,flush=True)
def run(cmd,log,extra=None,gpu=True):
 if gpu:
  while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<43000:time.sleep(15)
 rec={'command':list(map(str,cmd)),'log':str(log),'start':time.time()};commands.append(rec);save('commands.json',commands)
 with log.open('xb') as f:subprocess.run(list(map(str,cmd)),cwd=b,env=dict(env,**(extra or {})),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
 rec['end']=time.time();rec['seconds']=rec['end']-rec['start'];save('commands.json',commands)
def score(pred,ref,out,count=None):
 xs=[json.loads(l) for l in pred.read_text().splitlines()];gs=[json.loads(l) for l in ref.read_text().splitlines()];gs=gs[:count] if count else gs;assert len(xs)==len(gs) and [x['id'] for x in xs]==[x['id'] for x in gs]
 for x,g in zip(xs,gs):
  ms=[score_prediction(x['prediction'],a) for a in g.get('answers',[g['answer']])];x['single_answer_f1']=x['f1'];x['f1']=max(m.f1 for m in ms);x['exact_match']=max(m.exact_match for m in ms);assert 'packet_length' not in x or (x['packet_length']==32 and x['packet_dim']==256)
 out.write_text(''.join(json.dumps(x)+'\n' for x in xs));return {'count':len(xs),'f1':statistics.mean(x['f1'] for x in xs),'em':statistics.mean(x['exact_match'] for x in xs),'scored_path':str(out)}
def evalrun(name,checkpoint,split,count,stage):
 d=r/name;out=d/stage;out.mkdir(exist_ok=True);pred=out/'predictions.jsonl';run([py,'-Bu',d/'runtime.py','eval']+base+['--checkpoint_path',checkpoint,'--test_input_path',d/'data'/(split+'.jsonl'),'--max_samples',count,'--max_new_tokens',64,'--output_path',pred,'--summary_output_path',out/'raw_summary.json'],out/'run.log');result=score(pred,d/'data'/(split+'.jsonl'),out/'scored.jsonl',count);save(str(out.relative_to(r)/'summary.json'),result);return result
def train(name,stage):
 d=r/name;s=d/stage;s.mkdir();smoke=stage=='smoke';nt,nv,ep=(16,4,1) if smoke else (1600,240,3);interval=nt
 run([py,'-Bu',d/'runtime.py','train']+base+['--experiment_name','musique_'+name+'_'+stage,'--train_input_path',d/'data/train.jsonl','--validation_input_path',d/'data/validation.jsonl','--max_train_samples',nt,'--max_validation_samples',nv,'--train_packet_cache_dir',d/'cache/train','--validation_packet_cache_dir',d/'cache/validation','--train_teacher_cache_dir',d/'teacher_cache','--output_dir',s/'checkpoints','--validation_results_dir',s/'validation','--epochs',ep,'--batch_size',1,'--gradient_accumulation_steps',8,'--ce_weight',1,'--learning_rate',.00002,'--weight_decay',.01,'--kd_weight',.1,'--kd_lambda_start',.1,'--kd_lambda_end',.1,'--kd_temperature',2,'--max_eval_new_tokens',64,'--validate_every_steps',interval,'--checkpoint_every_steps',interval,'--keep_last_n_checkpoints',2],d/(stage+'.log'))
 run([py,'-B',d/'verify.py',stage],d/(stage+'.verify.log'),gpu=False)
 audit=json.loads((d/'train.normalization_audit.json').read_text());v=json.loads((d/'variant.json').read_text())
 if v['sender_norm']:assert audit['pool_calls']>0
 if v['reader_norm']:assert audit['reader_calls']>0 and audit['gradient_check'] is not None
 if not v['evidence_topk']:
  cache=json.loads((d/'train.fixed_encoder_cache_audit.json').read_text());assert cache['online_builds']==0 and cache['cached_builds']>0
 # Archive per-stage audits before another mode can write a same-named file.
 for n in ['normalization_audit','fixed_encoder_cache_audit','supervision_audit','sender_audit']:
  p=d/('train.'+n+'.json')
  if p.exists():shutil.copy2(p,s/(n+'.json'))
def finish_report(names,selection):
 refs={'long_baseline':old/'formal/cpmb.jsonl','No_Comm':r.parent/'musique_qasper_eos_kd_transfer_chat_v1/formal/no_comm.jsonl','Full_Text':r.parent/'musique_qasper_eos_kd_transfer_chat_v1/formal/text_comm.jsonl'};refs.update({n:r/n/'test/predictions.jsonl' for n in names});summary={};rows={};out=r/'scored';out.mkdir(exist_ok=True)
 for name,p in refs.items():
  summary[name]=score(p,old/'data/test.jsonl',out/(name+'.jsonl'));rows[name]=[json.loads(l) for l in (out/(name+'.jsonl')).read_text().splitlines()]
 manifest=json.loads((r.parent/'musique_task_adaptation_v1/data_manifest.json').read_text());groups=collections.defaultdict(list)
 for i,x in enumerate(rows['long_baseline']):groups[manifest['test_bootstrap_groups'][x['id']]].append(i)
 gix=[np.array(x) for x in groups.values()];gains={}
 for name in names:
  for ref in ['long_baseline','No_Comm','Full_Text']:
   delta=np.array([x['f1']-y['f1'] for x,y in zip(rows[name],rows[ref])]);rng=np.random.default_rng(4203);dist=[]
   for _ in range(10000):
    ix=np.concatenate([gix[j] for j in rng.integers(0,len(gix),size=len(gix))]);dist.append(float(delta[ix].mean()))
   gains[name+'_vs_'+ref]={'gain':float(delta.mean()),'percentile95ci':np.quantile(dist,[.025,.975]).tolist(),'seed':4203,'resamples':10000,'group_count':len(groups),'unit':'official component-connected test groups'}
 report={'results':summary,'paired_bootstrap':gains,'selection':selection,'diagnostic':str(r/'diagnostic/summary.json'),'ranker':json.loads((r/'ranker/summary.json').read_text()),'protocol':str(r/'protocol.json'),'scope':'Exploratory single-seed MuSiQue task adaptation; same known200LongBench test; support labels used only for training and validation analysis, never supplied to test selection; all test comparisons fixed before inspecting new test results. Not Qasper-only transfer.'};save('final_results.json',report);lines=['| Method | F1 | EM | n |','|---|---:|---:|---:|']
 for n,x in summary.items():lines.append('| %s | %.6f | %.2f%% | %d |'%(n,x['f1'],100*x['em'],x['count']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');print(json.dumps(report,indent=2),flush=True)
try:
 if os.environ.get('CPMB_PREP_SMOKE_ONLY')=='1':
  for n in ['sender_norm','reader_norm','both_norm']:train(n,'smoke')
  assert (r/'ranker/complete').exists();evalrun('evidence4',r/'evidence4/initial_checkpoint.pt','validation',4,'pilot');train('evidence4','smoke');(r/'smokes_complete').write_text('passed\n');raise SystemExit(0)
 assert (r/'smokes_complete').exists(),'Complete all training/selection smoke checks first'
 status('diagnostic240');run([py,'-Bu',r/'diagnostic/runtime.py','diagnose'],r/'diagnostic/formal.log');assert json.loads((r/'diagnostic/summary.json').read_text())['count']==240
 ranking=[{'name':'long_baseline','validation_f1':json.loads((old/'formal/verified.json').read_text())['best_validation_f1']}]
 for name in ['sender_norm','reader_norm','both_norm']:
  status('training_'+name);assert shutil.disk_usage(b).free>14*1024**3;train(name,'formal');j=json.loads((r/name/'formal/verified.json').read_text());ranking.append({'name':name,'validation_f1':j['best_validation_f1'],'best_step':j['best_step']})
 normalization={'ranking':ranking,'selected':max(ranking,key=lambda x:x['validation_f1']),'rule':'full240 alias-aware validation F1; ties retain earlier baseline; test not inspected'};save('normalization_selection.json',normalization)
 assert (r/'ranker/complete').exists();rankerhash=hashlib.sha256((r/'ranker/model.pt').read_bytes()).hexdigest();ev={}
 for name in ['evidence4','evidence8']:
  status('evidence_validation_'+name);ev[name]=evalrun(name,r/name/'initial_checkpoint.pt','validation',240,'initial')
 winner=max(ev,key=lambda n:ev[n]['f1']);evidence={'ranker_sha256':rankerhash,'validation':ev,'selected':winner,'rule':'higher initial interface validation F1, ties retain top4; no test-based selection'};save('evidence_selection.json',evidence)
 if not (r/winner/'smoke/verified.json').exists():status('evidence_smoke_'+winner);train(winner,'smoke')
 status('evidence_training_'+winner);assert shutil.disk_usage(b).free>14*1024**3;train(winner,'formal');trained=json.loads((r/winner/'formal/verified.json').read_text());use_new=trained['best_validation_f1']>ev[winner]['f1'];ck=r/winner/('formal/checkpoints/checkpoint_best.pt' if use_new else 'initial_checkpoint.pt');evidence.update(selected_checkpoint=str(ck.resolve()),selected_validation_f1=max(trained['best_validation_f1'],ev[winner]['f1']),trained_best_validation_f1=trained['best_validation_f1'],trained_best_step=trained['best_step']);save('evidence_selection.json',evidence)
 # Persist every selection decision before any new formal test output exists.
 selected={'normalization':normalization,'evidence':evidence,'recorded_before_test_unix':time.time()};save('selection.json',selected)
 for name in ['sender_norm','reader_norm','both_norm']:
  status('testing_'+name);evalrun(name,r/name/'formal/checkpoints/checkpoint_best.pt','test',200,'test');finish_partial={'name':name,'result':json.loads((r/name/'test/summary.json').read_text())};save('latest_test.json',finish_partial)
 status('testing_'+winner);evalrun(winner,ck,'test',200,'test');finish_report(['sender_norm','reader_norm','both_norm',winner],selected);status('completed')
except BaseException as e:
 if isinstance(e,SystemExit) and e.code==0:raise
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
