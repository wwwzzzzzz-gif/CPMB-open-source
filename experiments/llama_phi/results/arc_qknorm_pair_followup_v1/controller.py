import os,json,time,subprocess,traceback,math,hashlib,shutil
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;b=r.parents[1];source=b/'results/arc_reader_qknorm_v1/sender_reader';py=str(b/'venv/bin/python');env=dict(os.environ,PYTHONPATH=str(b/'cpmb/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');cfg=json.loads((source/'formal/checkpoints/experiment_setup.json').read_text())['config'];commands=[]
def save(p,x):(r/p).write_text(json.dumps(x,indent=2)+'\n')
def status(s):(r/'status').write_text(s+'\n');print(time.strftime('%F %T %Z'),s,flush=True)
def memory_wait():
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<26000:time.sleep(15)
def run(cmd,log,extraenv=None):
 memory_wait();entry={'command':list(map(str,cmd)),'log':str(log),'started':time.time()};commands.append(entry);save('commands.json',commands)
 with log.open('xb') as f:subprocess.run(list(map(str,cmd)),cwd=b,env=dict(env,**(extraenv or {})),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
 entry['finished']=time.time();save('commands.json',commands)
keys=['device','seed','sender_model_name_or_path','receiver_model_name_or_path','sender_path','reader_path','sender_layer_indices','receiver_inject_layer_indices','packet_length','packet_proj_dim','t_sel','t_cand','candidate_pool_mode','candidate_pool_start_ratio','candidate_pool_end_ratio','selection_window_size','selection_per_window_quota','redundancy_radius','tau_red','lambda_v','lambda_q','lambda_r','eta_v','eta_k','eta_d','sender_projection_rank','receiver_projection_rank','receiver_use_token_gate','packet_pooling_mode','max_sender_input_length']
def baseargs():
 a=[]
 for k in keys:
  v=cfg[k];v=','.join(map(str,v)) if isinstance(v,list) else str(int(v)) if isinstance(v,bool) else str(v);a+=['--'+k,v]
 return a
def train(name,stage):
 d=r/name;s=d/stage;s.mkdir();smoke=stage=='smoke';nt,nv,ep=(16,8,1) if smoke else (1119,299,3);val='smoke_validation' if smoke else 'validation';interval=16 if smoke else 400
 cmd=[py,'-Bu',d/'wrapper.py','train']+baseargs()+['--max_receiver_input_length',1024,'--experiment_name','arc_dualnorm_'+name+'_'+stage,'--train_input_path',r/'smoke_train.jsonl' if smoke else d/'data/train.jsonl','--validation_input_path',d/'data'/(val+'.jsonl'),'--max_train_samples',nt,'--max_validation_samples',nv,'--train_packet_cache_dir',d/'cache/train','--validation_packet_cache_dir',d/'cache/validation','--use_sender_cache_only','--output_dir',s/'checkpoints','--validation_results_dir',s/'validation','--epochs',ep,'--batch_size',1,'--gradient_accumulation_steps',4,'--learning_rate',.00002,'--weight_decay',.01,'--ce_weight',1,'--kd_weight',.5,'--kd_lambda_start',.5,'--kd_lambda_end',.5,'--kd_temperature',2,'--train_teacher_cache_dir',d/'teacher_cache','--budget_weight',0,'--max_eval_new_tokens',8,'--validate_every_steps',interval,'--checkpoint_every_steps',interval,'--keep_last_n_checkpoints',2]
 run(cmd,d/(stage+'.log'),{'CPMB_STAGE':stage});run([py,'-B',d/'train_verify.py',stage],d/(stage+'.verify.log'))
if os.environ.get('CPMB_FOLLOWUP_PILOT_ONLY')=='1':
 train('paired','smoke');raise SystemExit(0)
try:
 status('full299_stage_diagnostics');run([py,'-Bu',r/'diagnostic/wrapper.py','diagnose'],r/'diagnostic/formal.log');diag=json.loads((r/'diagnostic/diagnostic_summary.json').read_text());assert diag['count']==299
 if not diag['proceed_pair_training']:
  save('final_results.json',{'diagnostic':diag,'training':'not started: packet or V projection differences disappeared; implementation repair needed before behavioral supervision'});status('diagnosed_requires_mapping_repair');raise SystemExit(0)
 for name in ['continuation','paired']:
  status('smoke_'+name)
  if not (r/name/'smoke/train_verified.json').exists():train(name,'smoke')
  assert shutil.disk_usage(b).free>12*1024**3
  status('formal_training_'+name);train(name,'formal')
 ranking=[]
 oldvals=[json.loads(l) for l in (source/'formal/checkpoints/validation_log.jsonl').read_text().splitlines()];best=max(oldvals,key=lambda x:x['validation_accuracy']);ranking.append({'name':'original_double_norm','accuracy':best['validation_accuracy'],'step':best['step']})
 for name in ['continuation','paired']:
  x=json.loads((r/name/'formal/train_verified.json').read_text());ranking.append({'name':name,'accuracy':x['best_validation_accuracy'],'step':x['best_step']})
 chosen=max(ranking,key=lambda x:x['accuracy']);save('selection.json',{'selected':chosen,'validation':ranking,'rule':'full299 generated-option validation accuracy; ties keep original, then continuation, then paired; new-arm tests are predeclared secondary comparisons','selected_unix':time.time(),'test_used_for_selection':False})
 for name in ['continuation','paired']:
  d=r/name;status('post_training_mechanism_'+name);run([py,'-Bu',d/'wrapper.py','mechanism'],d/'mechanism.log')
  cmd=json.loads((source/'test_command.json').read_text());cmd[2]=str(d/'wrapper.py')
  for flag,value in [('--checkpoint_path',d/'formal/checkpoints/checkpoint_best.pt'),('--packet_cache_dir',d/'cache/test'),('--input_path',d/'data/test.jsonl'),('--output_path',d/'formal/cpmb.jsonl'),('--summary_output_path',d/'formal/cpmb.summary.json')]:cmd[cmd.index(flag)+1]=str(value)
  status('testing_'+name);run(cmd,d/'test.log')
 paths={'original_double_norm':source/'formal/cpmb.jsonl','continuation':r/'continuation/formal/cpmb.jsonl','paired':r/'paired/formal/cpmb.jsonl','no_comm':b/'results/arc_challenge_kd05_3epochs_v1/formal/no_comm.jsonl','full_text':b/'results/arc_challenge_kd05_3epochs_v1/formal/text_comm.jsonl'};rows={n:[json.loads(l) for l in p.read_text().splitlines()] for n,p in paths.items()}
 for name,xs in rows.items():assert len(xs)==1172 and [(x['id'],x['gold']) for x in xs]==[(x['id'],x['gold']) for x in rows['original_double_norm']]
 report={'test':{n:{'correct':sum(x['pred']==x['gold'] for x in xs),'n':1172,'accuracy':sum(x['pred']==x['gold'] for x in xs)/1172,'path':str(paths[n])} for n,xs in rows.items()},'selection':json.loads((r/'selection.json').read_text()),'initial_stage_diagnostic':str(r/'diagnostic/diagnostic_summary.json'),'post_training_mechanisms':{n:json.loads((r/n/'mechanism_summary.json').read_text()) for n in ['continuation','paired']},'scope':'Single seed exploratory continuation from original double-normalized best checkpoint; paired objective is sole difference between new arms; unrelated teacher-effect matching is not a controlled fact substitution proof; metric is generated-option accuracy, not F1; known test1172, no test-based retuning.'}
 for name,ref in [('paired','continuation'),('paired','original_double_norm'),('paired','no_comm'),('continuation','original_double_norm')]:
  delta=np.array([int(x['pred']==x['gold'])-int(y['pred']==y['gold']) for x,y in zip(rows[name],rows[ref])]);rng=np.random.default_rng(4219);boot=delta[rng.integers(0,1172,size=(10000,1172))].mean(1);fixed=int((delta>0).sum());harmed=int((delta<0).sum());n=fixed+harmed
  report[name+'_vs_'+ref]={'gain':float(delta.mean()),'bootstrap95ci':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_seed':4219,'resamples':10000,'fixed':fixed,'harmed':harmed,'mcnemar_exact_p':min(1.,2*sum(math.comb(n,k) for k in range(min(fixed,harmed)+1))/(2**n)) if n else 1.}
 save('final_results.json',report);lines=['| Method | Accuracy | Correct/1172 |','|---|---:|---:|']
 for n,x in report['test'].items():lines.append('| %s | %.4f%% | %d |'%(n,100*x['accuracy'],x['correct']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');status('completed');print(json.dumps(report,indent=2),flush=True)
except BaseException as e:
 if isinstance(e,SystemExit) and e.code==0:raise
 status('paused_error');(r/'error.txt').write_text(traceback.format_exc());raise
