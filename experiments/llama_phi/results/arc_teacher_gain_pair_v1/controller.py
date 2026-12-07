import os,json,subprocess,time,traceback,math,hashlib
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;project=Path('/root/autodl-tmp/CPMB_phi');base=project/'results/arc_challenge_kd05_3epochs_v1';py=project/'venv/bin/python'
env=dict(os.environ,PYTHONPATH=str(project/'cpmb/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def status(x):(r/'status').write_text(x+'\n')
def alive(pid):
 try:return Path('/proc/%d/stat'%pid).read_text().split()[2]!='Z'
 except FileNotFoundError:return False
def run(cmd,path):
 with path.open('xb') as f:subprocess.run([str(x) for x in cmd],cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
 status('teacher_gain_statistics')
 pid=json.loads((r/'teacher_statistics_job.json').read_text())['pid'];start=time.time()
 while not (r/'teacher_stats_ready').exists():
  if not alive(pid):raise RuntimeError('Teacher statistics stopped: see teacher_statistics.log')
  if time.time()-start>10800:raise RuntimeError('Teacher statistics timeout')
  time.sleep(15)
 status('validation_teacher_pairs');run([py,'-Bu',r/'validation_teacher_pairs.py'],r/'validation_teacher_pairs.log')
 order=['weighted_only','pair01','pair03'];procs={};jobs={};status('training_three_arms')
 for name in order:
  d=r/name;f=(d/'run.log').open('xb');p=subprocess.Popen(['bash',str(d/'run.sh')],cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);f.close();procs[name]=p;jobs[name]={'pid':p.pid,'started':time.strftime('%F %T %Z')};save('training_jobs.json',jobs)
 while any(p.poll() is None for p in procs.values()):
  for name,p in procs.items():
   if p.returncode is not None and p.returncode!=0:raise RuntimeError(name+' training failed; other independent processes preserved')
  time.sleep(15)
 assert all(p.returncode==0 for p in procs.values())
 ranking=[]
 for name in order:
  x=json.loads((r/name/'formal/train_verified.json').read_text());ranking.append({'name':name,'validation_accuracy':x['best_validation_accuracy'],'best_step':x['best_step'],'best_epoch':x['best_epoch']})
 pair=max(enumerate(ranking[1:]),key=lambda it:(it[1]['validation_accuracy'],-it[0]))[1];b=json.loads((base/'formal/verified.json').read_text());baseline={'name':'baseline','validation_accuracy':b['best_validation_accuracy'],'best_step':b['best_step'],'best_epoch':b['best_epoch']};allrank=[baseline]+ranking;recommended=max(enumerate(allrank),key=lambda it:(it[1]['validation_accuracy'],-it[0]))[1];save('selection.json',{'selected_paired_arm':pair,'all_validation_results':allrank,'recommended_by_validation':recommended,'rule':'paired weight selected only by full299 validation accuracy; ties prefer0.1; overall ties retain baseline; predeclared test both weighted-only control and selected paired arm','selection_unix':time.time()})
 for name in ['baseline','weighted_only',pair['name']]:
  status('mechanism_'+name);run([py,'-Bu',r/name/'mechanism_wrapper.py'],r/name/'mechanism.log')
 for name in ['weighted_only',pair['name']]:
  status('test_'+name);d=r/name;cfg=json.loads((base/'formal/checkpoints/experiment_setup.json').read_text())['config'];cmd=[py,'-Bu',d/'wrapper.py','eval'];keys=['device','seed','sender_model_name_or_path','receiver_model_name_or_path','sender_path','reader_path','sender_layer_indices','receiver_inject_layer_indices','packet_length','packet_proj_dim','t_sel','t_cand','candidate_pool_mode','candidate_pool_start_ratio','candidate_pool_end_ratio','selection_window_size','selection_per_window_quota','redundancy_radius','tau_red','lambda_v','lambda_q','lambda_r','eta_v','eta_k','eta_d','sender_projection_rank','receiver_projection_rank','receiver_use_token_gate','packet_pooling_mode','max_sender_input_length']
  for k in keys:
   v=cfg[k];v=','.join(map(str,v)) if isinstance(v,list) else str(int(v)) if isinstance(v,bool) else str(v);cmd+=['--'+k,v]
  cmd+=['--checkpoint_path',d/'formal/checkpoints/checkpoint_best.pt','--use_sender_cache_only','--packet_cache_dir',d/'cache/test','--mode','cpmb','--scoring_mode','generate','--split','test','--model_name_or_path','/root/autodl-tmp/models/Phi-3.5-mini-instruct','--max_input_length','1024','--max_new_tokens','8','--max_samples','1172','--input_path',d/'data/test.jsonl','--output_path',d/'formal/cpmb.jsonl','--summary_output_path',d/'formal/cpmb.summary.json'];save(name+'/test_command.json',[str(x) for x in cmd]);run(cmd,d/'test.log')
 paths={'baseline':base/'formal/cpmb.jsonl','weighted_only':r/'weighted_only/formal/cpmb.jsonl','paired':r/pair['name']/'formal/cpmb.jsonl','no_comm':base/'formal/no_comm.jsonl','full_text':base/'formal/text_comm.jsonl'};rows={name:[json.loads(l) for l in path.read_text().splitlines()] for name,path in paths.items()}
 for name,xs in rows.items():assert len(xs)==1172 and [(x['id'],x['gold']) for x in xs]==[(x['id'],x['gold']) for x in rows['baseline']]
 report={'teacher_statistics':json.loads((r/'teacher_statistics/summary.json').read_text()),'selection':json.loads((r/'selection.json').read_text()),'test':{name:{'correct':sum(x['pred']==x['gold'] for x in xs),'count':len(xs),'accuracy':sum(x['pred']==x['gold'] for x in xs)/len(xs),'source':str(paths[name])} for name,xs in rows.items()},'mechanisms':{name:json.loads((r/name/'mechanism_summary.json').read_text()) for name in ['baseline','weighted_only',pair['name']]},'scope':'single seed exploratory modification to training objective, same frozen backbones and inference architecture; test1172 known historically, no new test-based tuning; generated option accuracy, not token F1'}
 rng=np.random.default_rng(4214)
 for ref in ['baseline','weighted_only','no_comm']:
  d=np.array([int(x['pred']==x['gold'])-int(y['pred']==y['gold']) for x,y in zip(rows['paired'],rows[ref])]);boot=d[rng.integers(0,1172,size=(10000,1172))].mean(1);fixed=int((d>0).sum());harmed=int((d<0).sum());n=fixed+harmed;report['paired_vs_'+ref]={'fixed':fixed,'harmed':harmed,'gain_accuracy':float(d.mean()),'bootstrap95ci':np.quantile(boot,[.025,.975]).tolist(),'resamples':10000,'bootstrap_seed':4214,'mcnemar_exact_p':min(1.,2*sum(math.comb(n,k) for k in range(min(fixed,harmed)+1))/(2**n)) if n else 1.}
 save('final_results.json',report);status('completed');print(json.dumps(report,indent=2),flush=True)
except Exception:
 status('failed');(r/'error.txt').write_text(traceback.format_exc());raise
