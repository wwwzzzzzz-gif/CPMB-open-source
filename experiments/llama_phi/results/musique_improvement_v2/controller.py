import os,json,subprocess,time,statistics,traceback,hashlib
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;project=Path('/root/autodl-tmp/CPMB_phi');src=project/'results/musique_task_adaptation_v1';py=project/'venv/bin/python'
env=dict(os.environ,PYTHONPATH=str(project/'incoming/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def status(x):(r/'controller_status').write_text(x+'\n')
def alive(pid):
 try:return Path('/proc/%d/stat'%pid).read_text().split()[2]!='Z'
 except FileNotFoundError:return False
def run(cmd,log):
 with log.open('xb') as f:subprocess.run([str(x) for x in cmd],env=env,cwd=project,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
 status('waiting_for_diagnosis_and_native_teacher')
 diag=json.loads((r/'diagnosis_job.json').read_text())['pid'];teacher=json.loads((r/'native_teacher_job.json').read_text())['pid']
 start=time.time()
 while not (r/'diagnostic_summary.json').exists() or alive(teacher):
  if not (r/'diagnostic_summary.json').exists() and not alive(diag):raise RuntimeError('diagnostic failed; inspect diagnosis.log')
  if time.time()-start>7200:raise RuntimeError('preparation timeout')
  time.sleep(15)
 assert len(list((r/'native_teacher_cache').glob('*.pt')))==1600
 assert '"written": 1600' in (r/'native_teacher.log').read_text()
 token=json.loads((r/'token_alignment_audit.json').read_text());assert all(v['counts']['teacher_prefix_mismatch']==v['counts']['answer_tokens_mismatch']==0 for v in token.values())
 order=['continued_control','normalized_pool','native_chat_only','native_chat_normalized_pool'];procs={};jobs={}
 status('training_four_variants')
 for name in order:
  d=r/name;log=(d/'run.log').open('xb');p=subprocess.Popen(['bash',str(d/'run.sh')],env=env,cwd=project,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();procs[name]=p;jobs[name]={'pid':p.pid,'started':time.strftime('%F %T %Z')};save('training_jobs.json',jobs)
 while any(p.poll() is None for p in procs.values()):
  for name,p in procs.items():
   if p.returncode is not None and p.returncode!=0:raise RuntimeError(name+' failed: '+str(p.returncode)+'; other independent jobs are preserved')
  time.sleep(15)
 assert all(p.returncode==0 for p in procs.values())
 scores=[{'name':'original_adaptation','validation_f1':json.loads((src/'formal/verified.json').read_text())['best_validation_f1'],'best_step':4800,'path':str(src)}]
 for name in order:
  d=r/name;assert (d/'status').read_text().strip()=='training_completed';verified=json.loads((d/'formal/verified.json').read_text());scores.append({'name':name,'validation_f1':verified['best_validation_f1'],'best_step':verified['best_step'],'path':str(d)})
 winner=max(enumerate(scores),key=lambda it:(it[1]['validation_f1'],-it[0]))[1];save('selection.json',{'selected':winner,'all_validation_results':scores,'selection_unix':time.time(),'rule':'highest validation F1; ties prefer original, continued control, normalized pool, native chat, combined'})
 if winner['name']!='original_adaptation':
  d=Path(winner['path']);cfg=json.loads((src/'formal/checkpoints/experiment_setup.json').read_text())['config'];cmd=[py,'-Bu',d/'runtime.py','eval']
  keys=['device','seed','sender_model_name_or_path','receiver_model_name_or_path','sender_path','reader_path','sender_layer_indices','receiver_inject_layer_indices','packet_length','packet_proj_dim','t_sel','t_cand','candidate_pool_mode','candidate_pool_start_ratio','candidate_pool_end_ratio','selection_window_size','selection_per_window_quota','redundancy_radius','tau_red','lambda_v','lambda_q','lambda_r','eta_v','eta_k','eta_d','sender_projection_rank','packet_pooling_mode','receiver_projection_rank','receiver_use_token_gate','max_sender_input_length','max_receiver_input_length','budget_weight']
  for k in keys:
   v=cfg[k];v=','.join(str(x) for x in v) if isinstance(v,list) else str(int(v)) if isinstance(v,bool) else str(v);cmd+=['--'+k,v]
  cmd+=['--test_input_path',d/'data/test.jsonl','--max_samples','200','--checkpoint_path',d/'formal/checkpoints/checkpoint_best.pt','--max_new_tokens','64','--output_path',d/'formal/cpmb.jsonl','--summary_output_path',d/'formal/cpmb.summary.json'];save('test_command.json',[str(x) for x in cmd]);status('testing_'+winner['name']);run(cmd,d/'test.log');run([py,'-B',d/'verify.py','formal'],d/'test_verify.log')
 else:d=src
 from cpmb.eval.metrics import score_prediction
 gold=[json.loads(l) for l in (src/'data/test.jsonl').read_text().splitlines()];manifest=json.loads((src/'data_manifest.json').read_text());conditions={'selected':d/'formal/cpmb.jsonl','original_adaptation':src/'formal/cpmb.jsonl','Qasper_transfer':project/'results/musique_qasper_eos_kd_transfer_chat_v1/formal/cpmb.jsonl','No_Comm':src/'formal/no_comm.jsonl','Full_Text':src/'formal/text_comm.jsonl'};values={};report={}
 for name,p in conditions.items():
  rows=[json.loads(l) for l in p.read_text().splitlines()];assert len(rows)==200 and [x['id'] for x in rows]==[g['id'] for g in gold]
  scored=[]
  for x,g in zip(rows,gold):
   ss=[score_prediction(x['prediction'],a) for a in g['answers']];scored.append(dict(x,f1=max(z.f1 for z in ss),exact_match=max(z.exact_match for z in ss),answers=g['answers']))
  values[name]=np.array([x['f1'] for x in scored]);report[name]={'f1':float(values[name].mean()),'exact_match':statistics.mean(x['exact_match'] for x in scored),'count':len(rows),'source':str(p)};(r/(name+'.scored.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in scored))
 group={}
 for i,g in enumerate(gold):group.setdefault(manifest['test_bootstrap_groups'][g['id']],[]).append(i)
 gs=list(group.values());rng=np.random.default_rng(4210);intervals={}
 for ref in ['original_adaptation','No_Comm','Full_Text']:
  delta=values['selected']-values[ref];boot=[]
  for _ in range(10000):
   ix=np.concatenate([gs[j] for j in rng.integers(0,len(gs),size=len(gs))]);boot.append(float(delta[ix].mean()))
  intervals[ref]={'gain':float(delta.mean()),'95ci':np.quantile(boot,[.025,.975]).tolist(),'resamples':10000,'seed':4210,'unit':'145 connected component-ID groups'}
 final={'selection':winner,'validation':scores,'test':report,'paired_bootstrap':intervals,'diagnostic':json.loads((r/'diagnostic_summary.json').read_text()),'scope':'single-seed exploratory task-adaptation correction on previously inspected test; validation-selected; no claim of guaranteed superiority; same 1600 train and240 validation; four arms each add3epochs from same adapted checkpoint'};save('final_results.json',final);status('completed');print(json.dumps(final,indent=2),flush=True)
except Exception:
 status('failed');(r/'controller_error.txt').write_text(traceback.format_exc());raise
